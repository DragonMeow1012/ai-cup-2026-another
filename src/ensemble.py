"""Probability-level ensemble over multiple sources.

Supported inputs:
- One or more `--tx_ckpt` PyTorch checkpoints (Transformer / BiLSTM). For each we run
  inference and read out the *last visible* token's softmax for action / point and
  the sigmoid of the rally logit.
- Zero or more `--lgbm_dir` directories containing saved LightGBM models +
  `test_probs_{action,point,rally}.npy` produced by `src/lgbm.py`.

Weights are normalised within each head independently. We:
1. Compute weighted average of softmax probs per head.
2. Optionally re-tune per-class log-bias on the LB-honest val (last-position only)
   produced from the first transformer checkpoint's spec.
3. Write the final submission.

Calibration note: averaging soft probabilities is the right primitive for log-bias
threshold tuning to remain valid. We then take log(p) + bias and argmax.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import FeatureSpec, RallyDataset, build_test_rallies, build_training_pairs
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .utils import pick_gpu, set_seed


def tx_predict(ckpt_path: str, test_df: pd.DataFrame, device, tag: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)
    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)
    rallies, uids, L = build_test_rallies(test_df, spec)
    maxlen = max(int(L.max()) + 1, ck["maxlen"], 16)
    ds = RallyDataset(rallies, yR=np.zeros(len(rallies), dtype=np.float32),
                      L=L, maxlen=maxlen, has_label=False)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    pA_chunks = []; pP_chunks = []; pR_chunks = []
    with torch.no_grad():
        for batch in loader:
            feat = batch["feat"].to(device); player = batch["player"].to(device)
            Lb = batch["L"].to(device)
            la, lp, lr = model(feat, player, Lb)
            la = la.float(); lp = lp.float()
            la_p = F.softmax(la, dim=-1); lp_p = F.softmax(lp, dim=-1)
            idx = (Lb - 1).clamp(min=0)
            ar = torch.arange(la.size(0), device=device)
            pA_chunks.append(la_p[ar, idx].cpu().numpy())
            pP_chunks.append(lp_p[ar, idx].cpu().numpy())
            pR_chunks.append(torch.sigmoid(lr).cpu().numpy())
    print(f"[{tag}] tx ckpt loaded: {ckpt_path}")
    return (np.concatenate(pA_chunks, axis=0),
            np.concatenate(pP_chunks, axis=0),
            np.concatenate(pR_chunks, axis=0),
            uids, spec)


def tx_val_predict(ckpt_path: str, train_df: pd.DataFrame, seed: int, val_size: float,
                   device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)
    rallies, yR, L = build_training_pairs(train_df, spec, drop_end_marker=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    _, va_idx = train_test_split(idx, test_size=val_size, random_state=seed,
                                 stratify=strat)
    va = [rallies[i] for i in va_idx]
    maxlen = max(int(L[va_idx].max()) + 1, 16)
    ds = RallyDataset(va, yR[va_idx], L[va_idx], maxlen, has_label=True)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)
    pA, pP, pR, yA, yP, yR_ = [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            feat = batch["feat"].to(device); player = batch["player"].to(device)
            Lb = batch["L"].to(device)
            yAb = batch["yA"]; yPb = batch["yP"]; yRb = batch["yR"]
            la, lp, lr = model(feat, player, Lb)
            la = la.float(); lp = lp.float()
            la_p = F.softmax(la, dim=-1).cpu().numpy()
            lp_p = F.softmax(lp, dim=-1).cpu().numpy()
            L_np = Lb.cpu().numpy(); ya_np = yAb.numpy(); yp_np = yPb.numpy()
            for i in range(feat.size(0)):
                pos = max(0, L_np[i] - 1)
                if ya_np[i, pos] != -100:
                    pA.append(la_p[i, pos]); yA.append(ya_np[i, pos])
                if yp_np[i, pos] != -100:
                    pP.append(lp_p[i, pos]); yP.append(yp_np[i, pos])
            yR_.append(yRb.numpy())
            pR.append(torch.sigmoid(lr).cpu().numpy())
    return (np.asarray(pA), np.asarray(pP), np.concatenate(pR),
            np.asarray(yA), np.asarray(yP), np.concatenate(yR_), spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx_ckpt", nargs="*", default=[])
    ap.add_argument("--tx_w", nargs="*", type=float, default=None,
                    help="weights for each tx_ckpt (default uniform)")
    ap.add_argument("--lgbm_dir", nargs="*", default=[])
    ap.add_argument("--lgbm_w", nargs="*", type=float, default=None)
    ap.add_argument("--tx_lgbm_blend", type=float, default=0.5,
                    help="mixing weight for tx side (vs lgbm side). 1.0 = tx only")
    ap.add_argument("--blend_action", type=float, default=None,
                    help="per-head tx weight for action (overrides --tx_lgbm_blend)")
    ap.add_argument("--blend_point", type=float, default=None,
                    help="per-head tx weight for point  (overrides --tx_lgbm_blend)")
    ap.add_argument("--blend_rally", type=float, default=None,
                    help="per-head tx weight for rally  (overrides --tx_lgbm_blend)")
    ap.add_argument("--apply_k1_mask", action="store_true",
                    help="Restrict k=1 rallies to receive-only actions (EDA H.3)")
    ap.add_argument("--apply_zero_mask", action="store_true",
                    help="Mask actionId=0 (only 4 occurrences as next-stroke target)")
    ap.add_argument("--bias_train_path", default=None,
                    help="If given, use this train.csv to recompute LB-honest val biases")
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--sample", default="dataset/sample_submission_filled.csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    assert args.tx_ckpt or args.lgbm_dir, "need at least one source"

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    # --- TX side: per-ckpt test probs + per-ckpt val probs ---
    tx_pA_tests, tx_pP_tests, tx_pR_tests = [], [], []
    tx_pA_vals, tx_pP_vals, tx_pR_vals = [], [], []
    tx_yA = tx_yP = tx_yR = None; uids_ref = None; spec_ref = None
    for i, c in enumerate(args.tx_ckpt):
        pA_t, pP_t, pR_t, uids, spec = tx_predict(c, test_df, device, tag=f"tx{i}")
        if uids_ref is None:
            uids_ref = uids; spec_ref = spec
        tx_pA_tests.append(pA_t); tx_pP_tests.append(pP_t); tx_pR_tests.append(pR_t)
        pA_v, pP_v, pR_v, yA_v, yP_v, yR_v, _ = tx_val_predict(c, train_df, args.seed,
                                                                args.val_size, device)
        if tx_yA is None:
            tx_yA, tx_yP, tx_yR = yA_v, yP_v, yR_v
        tx_pA_vals.append(pA_v); tx_pP_vals.append(pP_v); tx_pR_vals.append(pR_v)

    tx_wA = np.array(args.tx_w) if args.tx_w else np.ones(len(args.tx_ckpt))
    tx_wA = tx_wA / tx_wA.sum() if tx_wA.sum() > 0 else tx_wA
    pA_tx_test = sum(w * p for w, p in zip(tx_wA, tx_pA_tests))
    pP_tx_test = sum(w * p for w, p in zip(tx_wA, tx_pP_tests))
    pR_tx_test = sum(w * p for w, p in zip(tx_wA, tx_pR_tests))
    if tx_pA_vals:
        pA_tx_val = sum(w * p for w, p in zip(tx_wA, tx_pA_vals))
        pP_tx_val = sum(w * p for w, p in zip(tx_wA, tx_pP_vals))
        pR_tx_val = sum(w * p for w, p in zip(tx_wA, tx_pR_vals))
    else:
        pA_tx_val = pP_tx_val = pR_tx_val = None

    # --- LGBM side ---
    if args.lgbm_dir:
        lg_wA = np.array(args.lgbm_w) if args.lgbm_w else np.ones(len(args.lgbm_dir))
        lg_wA = lg_wA / lg_wA.sum() if lg_wA.sum() > 0 else lg_wA
        pA_lg_test = pP_lg_test = pR_lg_test = None
        for w, d in zip(lg_wA, args.lgbm_dir):
            d = Path(d)
            pA = np.load(d / "test_probs_action.npy")
            pP = np.load(d / "test_probs_point.npy")
            pR = np.load(d / "test_probs_rally.npy")
            pA_lg_test = pA * w if pA_lg_test is None else pA_lg_test + pA * w
            pP_lg_test = pP * w if pP_lg_test is None else pP_lg_test + pP * w
            pR_lg_test = pR * w if pR_lg_test is None else pR_lg_test + pR * w
    else:
        pA_lg_test = pP_lg_test = pR_lg_test = None

    # --- Per-head blend ---
    tb = args.tx_lgbm_blend
    wA = args.blend_action if args.blend_action is not None else tb
    wP = args.blend_point if args.blend_point is not None else tb
    wR = args.blend_rally if args.blend_rally is not None else tb
    if pA_lg_test is not None and len(args.tx_ckpt) > 0:
        if pA_lg_test.shape[1] != pA_tx_test.shape[1]:
            raise ValueError(f"action dim mismatch tx={pA_tx_test.shape[1]} lgbm={pA_lg_test.shape[1]}")
        pA_blend = wA * pA_tx_test + (1 - wA) * pA_lg_test
        pP_blend = wP * pP_tx_test + (1 - wP) * pP_lg_test
        pR_blend = wR * pR_tx_test + (1 - wR) * pR_lg_test
    elif pA_lg_test is not None:
        pA_blend, pP_blend, pR_blend = pA_lg_test, pP_lg_test, pR_lg_test
    else:
        pA_blend, pP_blend, pR_blend = pA_tx_test, pP_tx_test, pR_tx_test

    # --- Post-hoc EDA-derived constraints ---
    if args.apply_k1_mask or args.apply_zero_mask:
        from .postproc import apply_k1_mask
        rally_lens = test_df.groupby("rally_uid").size().reindex(uids_ref).values
        action_classes = spec_ref.action_classes
        pA_blend = apply_k1_mask(pA_blend, rally_lens, action_classes,
                                 mask_zero=args.apply_zero_mask)
        print(f"[postproc] applied k=1 mask "
              f"({(rally_lens==1).sum()} rallies, ~{(rally_lens==1).mean()*100:.1f}%) "
              f"+ zero_mask={args.apply_zero_mask}")

    # --- Tune thresholds on TX val (if available) ---
    if pA_tx_val is not None:
        # for fair tuning, blend val probs the same way (but LGBM doesn't have val
        # predictions here; we just tune on tx side which is a good proxy).
        bA, f1A_tuned = threshold_optimize_per_class(pA_tx_val, tx_yA)
        bP, f1P_tuned = threshold_optimize_per_class(pP_tx_val, tx_yP)
        # Report val Final
        auc = auc_safe(tx_yR, pR_tx_val)
        f1A_raw = macro_f1_safe(tx_yA, pA_tx_val.argmax(1))
        f1P_raw = macro_f1_safe(tx_yP, pP_tx_val.argmax(1))
        print(f"[val/tx-blend] last-only: F1a={f1A_raw:.4f} F1p={f1P_raw:.4f} "
              f"AUC={auc:.4f} Final={final_score(f1A_raw,f1P_raw,auc):.4f} "
              f"|| tuned: F1a={f1A_tuned:.4f} F1p={f1P_tuned:.4f} "
              f"Final={final_score(f1A_tuned,f1P_tuned,auc):.4f}")
    else:
        bA = np.zeros(pA_blend.shape[1]); bP = np.zeros(pP_blend.shape[1])

    aA = (np.log(np.clip(pA_blend, 1e-9, 1)) + bA[None, :]).argmax(1)
    aP = (np.log(np.clip(pP_blend, 1e-9, 1)) + bP[None, :]).argmax(1)

    sub = pd.DataFrame({"rally_uid": uids_ref,
                        "actionId": (spec_ref.action_classes[aA]).astype(int) if spec_ref else aA.astype(int),
                        "pointId":  (spec_ref.point_classes [aP]).astype(int) if spec_ref else aP.astype(int),
                        "serverGetPoint": pR_blend.astype(float)})
    if args.sample:
        order = pd.read_csv(args.sample)[["rally_uid"]]
        sub = order.merge(sub, on="rally_uid", how="left")
    sub = sub[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    sub.to_csv(out / "submission.csv", index=False)
    np.save(out / "test_probs_action.npy", pA_blend)
    np.save(out / "test_probs_point.npy",  pP_blend)
    np.save(out / "test_probs_rally.npy",  pR_blend)
    np.save(out / "bias_action_lastonly.npy", bA)
    np.save(out / "bias_point_lastonly.npy",  bP)
    print(f"saved ensemble submission to {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
