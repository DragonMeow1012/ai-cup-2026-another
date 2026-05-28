"""Per-head ensemble with honest validation.

This is a more careful sibling of `src/ensemble.py`. It:
1. Loads a TX checkpoint and computes per-rally last-only val probabilities on the
   *shared* sklearn-stratified seed=42 val split.
2. Loads a LightGBM directory that already saved last-only val probabilities for
   the same split (use `src/lgbm.py` with --seed 42 and the aligned split — see
   exp05b/c).
3. Aligns the two val arrays by `rally_uid` (so the same rally is paired across
   sources).
4. For per-head weights `wA, wP, wR ∈ [0, 1]`, blends val probs, tunes per-class
   log-bias on the blended val probs, reports Final and stores biases.
5. Blends test probs with the same weights, applies the (TX-side) action_classes
   space, optionally applies EDA H.3 (k=1 receive mask) + H.11 (actionId=0 mask),
   adds tuned biases, and writes submission.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import RallyDataset, build_test_rallies, build_training_pairs
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .postproc import apply_k1_mask
from .utils import pick_gpu, set_seed


@torch.no_grad()
def tx_last_only_val(ckpt_path: str, train_df: pd.DataFrame, seed: int, val_size: float,
                     device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)
    rallies, yR, L, uids_arr = build_training_pairs(
        train_df, spec, drop_end_marker=True, return_uids=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    _, va_idx = train_test_split(idx, test_size=val_size, random_state=seed,
                                 stratify=strat)
    va_rallies = [rallies[i] for i in va_idx]
    va_uids = uids_arr[va_idx]
    maxlen = max(int(L[va_idx].max()) + 1, ck["maxlen"], 16)
    ds = RallyDataset(va_rallies, yR[va_idx], L[va_idx], maxlen, has_label=True)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)

    last_pA, last_pP, last_yA, last_yP = [], [], [], []
    last_L_arr = []; uids_emitted = []
    pR_all, yR_all = [], []
    cursor = 0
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
            uid = va_uids[cursor]
            cursor += 1
            if ya_np[i, pos] != -100:
                last_pA.append(la_p[i, pos]); last_yA.append(ya_np[i, pos])
                last_pP.append(lp_p[i, pos]); last_yP.append(yp_np[i, pos])
                last_L_arr.append(L_np[i])
                uids_emitted.append(uid)
        pR_all.append(torch.sigmoid(lr).cpu().numpy())
        yR_all.append(yRb.numpy())
    return (np.asarray(last_pA), np.asarray(last_pP),
            np.asarray(last_yA), np.asarray(last_yP),
            np.concatenate(pR_all), np.concatenate(yR_all),
            np.asarray(uids_emitted), np.asarray(last_L_arr), spec, va_uids)


@torch.no_grad()
def tx_test_last(ckpt_path: str, test_df: pd.DataFrame, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)
    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)
    rallies, uids, L = build_test_rallies(test_df, spec)
    maxlen = max(int(L.max()) + 1, ck["maxlen"], 16)
    ds = RallyDataset(rallies, yR=np.zeros(len(rallies), dtype=np.float32),
                      L=L, maxlen=maxlen, has_label=False)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    pA, pP, pR = [], [], []
    for batch in loader:
        feat = batch["feat"].to(device); player = batch["player"].to(device)
        Lb = batch["L"].to(device)
        la, lp, lr = model(feat, player, Lb)
        la = la.float(); lp = lp.float()
        la_p = F.softmax(la, dim=-1); lp_p = F.softmax(lp, dim=-1)
        idx = (Lb - 1).clamp(min=0)
        ar = torch.arange(la.size(0), device=device)
        pA.append(la_p[ar, idx].cpu().numpy())
        pP.append(lp_p[ar, idx].cpu().numpy())
        pR.append(torch.sigmoid(lr).cpu().numpy())
    return (np.concatenate(pA, axis=0), np.concatenate(pP, axis=0),
            np.concatenate(pR), uids, spec, L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx_ckpt", required=True)
    ap.add_argument("--lgbm_dir", required=True)
    ap.add_argument("--blend_action", type=float, default=0.7)
    ap.add_argument("--blend_point", type=float, default=0.3)
    ap.add_argument("--blend_rally", type=float, default=1.0)
    ap.add_argument("--apply_k1_mask", action="store_true")
    ap.add_argument("--apply_zero_mask", action="store_true")
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--sample", default="dataset/sample_submission_filled.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    print("[tx-val] computing last-only val probs...")
    pA_tx_val, pP_tx_val, yA_v, yP_v, pR_tx_val_all, yR_v_all, uids_tx_val, L_tx_val, spec, va_uids_tx = \
        tx_last_only_val(args.tx_ckpt, train_df, args.seed, args.val_size, device)
    # Align rally-level rally arrays — pR_tx_val_all has all val rallies (incl ones without action label, but
    # that's none in practice). Sort by va_uids_tx.
    pR_tx_val = pR_tx_val_all; yR_v = yR_v_all
    print(f"[tx-val] n_samples action/point: {len(pA_tx_val)}, rally={len(pR_tx_val)}")

    # LGBM last-only val probs from saved files
    lg = Path(args.lgbm_dir)
    pA_lg_val = np.load(lg / "val_lastonly_probs_action.npy")
    pP_lg_val = np.load(lg / "val_lastonly_probs_point.npy")
    pR_lg_val = np.load(lg / "val_lastonly_probs_rally.npy")
    yA_lg_val = np.load(lg / "val_lastonly_y_action.npy")
    yP_lg_val = np.load(lg / "val_lastonly_y_point.npy")
    yR_lg_val = np.load(lg / "val_lastonly_y_rally.npy")
    lg_uids = np.load(lg / "val_lastonly_uids.npy")
    print(f"[lg-val] loaded n={len(pA_lg_val)}")

    # Align by rally_uid — both should have the same val rallies
    tx_map = {u: i for i, u in enumerate(uids_tx_val)}
    lg_map = {int(u): i for i, u in enumerate(lg_uids)}
    common = sorted(set(tx_map.keys()) & set(lg_map.keys()))
    if len(common) != len(uids_tx_val) or len(common) != len(lg_uids):
        print(f"[warn] tx val n={len(uids_tx_val)}, lg val n={len(lg_uids)}, intersection n={len(common)}")
    tx_idx = np.array([tx_map[u] for u in common])
    lg_idx = np.array([lg_map[u] for u in common])
    pA_tx_v = pA_tx_val[tx_idx]; pP_tx_v = pP_tx_val[tx_idx]
    yA_v_c = yA_v[tx_idx]; yP_v_c = yP_v[tx_idx]
    L_tx_v = L_tx_val[tx_idx]
    pA_lg_v = pA_lg_val[lg_idx]; pP_lg_v = pP_lg_val[lg_idx]; pR_lg_v = pR_lg_val[lg_idx]
    yA_lg_c = yA_lg_val[lg_idx]; yP_lg_c = yP_lg_val[lg_idx]; yR_lg_c = yR_lg_val[lg_idx]
    # Sanity: targets must match
    assert np.array_equal(yA_v_c, yA_lg_c), "action targets mismatch between TX and LGBM val"
    assert np.array_equal(yP_v_c, yP_lg_c), "point targets mismatch between TX and LGBM val"
    # Also align rally-level
    tx_rally_uids = va_uids_tx
    tx_rally_map = {u: i for i, u in enumerate(tx_rally_uids)}
    rally_common = sorted(set(tx_rally_map.keys()) & set(int(u) for u in np.load(lg / "val_uids.npy")))
    pR_lg_val_alligned = np.load(lg / "val_lastonly_probs_rally.npy")  # already last-only
    # For rally we already have last-only on both sides
    pR_tx_v = pR_tx_val[np.array([tx_rally_map[u] for u in common])]
    yR_v_c = yR_v[np.array([tx_rally_map[u] for u in common])]

    # Blend val probs per head
    wA = args.blend_action; wP = args.blend_point; wR = args.blend_rally
    pA_blend_v = wA * pA_tx_v + (1 - wA) * pA_lg_v
    pP_blend_v = wP * pP_tx_v + (1 - wP) * pP_lg_v
    pR_blend_v = wR * pR_tx_v + (1 - wR) * pR_lg_v

    # Apply EDA masks on val too (so tuning sees same distribution)
    if args.apply_k1_mask or args.apply_zero_mask:
        pA_blend_v = apply_k1_mask(pA_blend_v, L_tx_v, spec.action_classes,
                                   mask_zero=args.apply_zero_mask)

    # Tune biases on blended val
    bA, f1A_t = threshold_optimize_per_class(pA_blend_v, yA_v_c)
    bP, f1P_t = threshold_optimize_per_class(pP_blend_v, yP_v_c)
    auc = auc_safe(yR_v_c, pR_blend_v)
    f1A_r = macro_f1_safe(yA_v_c, pA_blend_v.argmax(1))
    f1P_r = macro_f1_safe(yP_v_c, pP_blend_v.argmax(1))
    print(f"[ensemble val] wA={wA} wP={wP} wR={wR}  raw F1a={f1A_r:.4f} F1p={f1P_r:.4f} "
          f"AUC={auc:.4f} Final={final_score(f1A_r, f1P_r, auc):.4f}")
    print(f"[ensemble val] tuned: F1a={f1A_t:.4f} F1p={f1P_t:.4f} "
          f"Final={final_score(f1A_t, f1P_t, auc):.4f}")

    # Test side
    print("[tx-test] computing test probs...")
    pA_tx_t, pP_tx_t, pR_tx_t, test_uids, spec_t, L_test = tx_test_last(args.tx_ckpt, test_df, device)
    pA_lg_t = np.load(lg / "test_probs_action.npy")
    pP_lg_t = np.load(lg / "test_probs_point.npy")
    pR_lg_t = np.load(lg / "test_probs_rally.npy")
    pA_blend_t = wA * pA_tx_t + (1 - wA) * pA_lg_t
    pP_blend_t = wP * pP_tx_t + (1 - wP) * pP_lg_t
    pR_blend_t = wR * pR_tx_t + (1 - wR) * pR_lg_t

    if args.apply_k1_mask or args.apply_zero_mask:
        # Test-side known_len = number of test rows per rally
        rally_lens = test_df.groupby("rally_uid").size().reindex(test_uids).values
        pA_blend_t = apply_k1_mask(pA_blend_t, rally_lens, spec.action_classes,
                                   mask_zero=args.apply_zero_mask)
        print(f"[postproc test] applied k=1 mask "
              f"({(rally_lens==1).sum()}/{len(rally_lens)} rallies)")

    aA = (np.log(np.clip(pA_blend_t, 1e-9, 1)) + bA[None, :]).argmax(1)
    aP = (np.log(np.clip(pP_blend_t, 1e-9, 1)) + bP[None, :]).argmax(1)
    sub = pd.DataFrame({"rally_uid": test_uids,
                        "actionId": spec.action_classes[aA].astype(int),
                        "pointId":  spec.point_classes[aP].astype(int),
                        "serverGetPoint": pR_blend_t.astype(float)})
    if args.sample:
        order = pd.read_csv(args.sample)[["rally_uid"]]
        sub = order.merge(sub, on="rally_uid", how="left")
    sub = sub[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    sub.to_csv(out / "submission.csv", index=False)
    np.save(out / "test_probs_action.npy", pA_blend_t)
    np.save(out / "test_probs_point.npy",  pP_blend_t)
    np.save(out / "test_probs_rally.npy",  pR_blend_t)
    np.save(out / "bias_action_lastonly.npy", bA)
    np.save(out / "bias_point_lastonly.npy",  bP)
    json.dump({"wA": wA, "wP": wP, "wR": wR,
               "k1_mask": args.apply_k1_mask, "zero_mask": args.apply_zero_mask,
               "val_F1a_tuned": float(f1A_t), "val_F1p_tuned": float(f1P_t),
               "val_AUC": float(auc),
               "val_Final_tuned": float(final_score(f1A_t, f1P_t, auc))},
              open(out / "meta.json", "w"), indent=2)
    print(f"saved {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
