"""Multi-source per-head ensemble with grid search over blend weights.

Sources can be multiple Transformer checkpoints (each contributes softmax probs at
the last visible token) and zero or more LightGBM directories (each contributes
test_probs and aligned-val_lastonly_probs). All TX checkpoints must share the
same FeatureSpec (vocab + action/point class lists), which is true when they were
trained from the same `configs/transformer_exp02.yaml`.

Per-head weights:
- Action: weights for [tx0, tx1, ..., lg0, ...]
- Point:  same shape
- Rally:  same shape

The script:
1. Computes per-source last-only val probabilities on the shared seed=42 stratified
   val (rallies with effective_len >= 2 after end-marker drop).
2. Averages val probs with the given per-head weights.
3. Tunes per-class log-bias on the blended val.
4. Reports honest Final on val.
5. Applies the same per-head weights to test probs.
6. Optionally applies EDA H.3 / H.11 masks.
7. Writes a submission and saves blended test probs for further stacking.

For now we only expose a simple uniform-weighting and a small fixed grid for blend
direction, since exhaustive grid search over many sources is expensive. Users can
pass weights explicitly via --w_action, --w_point, --w_rally.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torch.nn.functional as F

from .data import RallyDataset, build_test_rallies, build_training_pairs
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .postproc import apply_k1_mask
from .utils import pick_gpu, set_seed


@torch.no_grad()
def tx_val_last(ckpt_path, train_df, seed, val_size, device):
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
    pA, pP = [], []; yA, yP = [], []; pR, yR_v = [], []; uids_e = []; L_e = []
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
            uid = int(va_uids[cursor]); cursor += 1
            if ya_np[i, pos] != -100:
                pA.append(la_p[i, pos]); yA.append(ya_np[i, pos])
                pP.append(lp_p[i, pos]); yP.append(yp_np[i, pos])
                L_e.append(L_np[i]); uids_e.append(uid)
        pR.append(torch.sigmoid(lr).cpu().numpy())
        yR_v.append(yRb.numpy())
    return (np.asarray(pA), np.asarray(pP), np.asarray(yA), np.asarray(yP),
            np.concatenate(pR), np.concatenate(yR_v),
            np.asarray(uids_e), np.asarray(L_e), va_uids, spec)


@torch.no_grad()
def tx_test_last(ckpt_path, test_df, device):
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


def normalise_weights(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 0 else w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx_ckpt", nargs="+", required=True)
    ap.add_argument("--lgbm_dir", nargs="*", default=[])
    ap.add_argument("--w_action", nargs="*", type=float, default=None,
                    help="weights for action head, ordered [tx..., lg...]; default uniform")
    ap.add_argument("--w_point", nargs="*", type=float, default=None)
    ap.add_argument("--w_rally", nargs="*", type=float, default=None)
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

    n_tx = len(args.tx_ckpt); n_lg = len(args.lgbm_dir)
    n_sources = n_tx + n_lg
    print(f"[sources] {n_tx} TX + {n_lg} LGBM = {n_sources}")

    # Compute val + test for each source
    tx_vals = []   # list of (pA, pP, yA, yP, pR, yR, uids_e, L_e, va_uids, spec)
    tx_tests = []  # (pA, pP, pR, uids, spec, L_test)
    for i, c in enumerate(args.tx_ckpt):
        print(f"[tx {i}] computing val + test for {c}")
        v = tx_val_last(c, train_df, args.seed, args.val_size, device)
        t = tx_test_last(c, test_df, device)
        tx_vals.append(v); tx_tests.append(t)
    # Align all TX val sets by intersection of action UIDs (should all be identical
    # because val_split_seed=42 is shared).
    if n_tx > 0:
        common_uids = set(int(u) for u in tx_vals[0][6])
        for v in tx_vals[1:]:
            common_uids &= set(int(u) for u in v[6])
        common_uids = sorted(common_uids)
        print(f"[align] tx-shared val n={len(common_uids)}")
        # Per-source aligned arrays
        tx_pA_v, tx_pP_v, tx_pR_v, tx_yA, tx_yP, tx_yR, tx_L = [], [], [], [], [], [], []
        for v in tx_vals:
            pA, pP, yA, yP, pR, yR_, uids_e, L_e, va_uids, _ = v
            uid_map = {int(u): i for i, u in enumerate(uids_e)}
            sel = np.array([uid_map[u] for u in common_uids])
            tx_pA_v.append(pA[sel])
            tx_pP_v.append(pP[sel])
            tx_yA.append(yA[sel]); tx_yP.append(yP[sel]); tx_L.append(L_e[sel])
            # rally is per-rally (1 per va_uid); map va_uids -> common_uids
            rally_map = {int(u): i for i, u in enumerate(va_uids)}
            rsel = np.array([rally_map[u] for u in common_uids])
            tx_pR_v.append(pR[rsel])
            tx_yR.append(yR_[rsel])
        # All targets must match across sources
        for j in range(1, n_tx):
            assert np.array_equal(tx_yA[0], tx_yA[j]), f"targets mismatch tx0 vs tx{j}"
        yA_v = tx_yA[0]; yP_v = tx_yP[0]; yR_v = tx_yR[0]; L_v = tx_L[0]
    else:
        common_uids = None
        yA_v = yP_v = yR_v = L_v = None

    # LGBM val arrays (aligned to common_uids)
    lg_pA_v, lg_pP_v, lg_pR_v = [], [], []
    lg_pA_t, lg_pP_t, lg_pR_t = [], [], []
    for i, d in enumerate(args.lgbm_dir):
        d = Path(d)
        if n_tx > 0:
            uids_lg = np.load(d / "val_lastonly_uids.npy")
            uid_map = {int(u): i for i, u in enumerate(uids_lg)}
            sel = np.array([uid_map[u] for u in common_uids])
            pA = np.load(d / "val_lastonly_probs_action.npy")[sel]
            pP = np.load(d / "val_lastonly_probs_point.npy")[sel]
            pR = np.load(d / "val_lastonly_probs_rally.npy")[sel]
            lg_pA_v.append(pA); lg_pP_v.append(pP); lg_pR_v.append(pR)
            yA_lg = np.load(d / "val_lastonly_y_action.npy")[sel]
            assert np.array_equal(yA_v, yA_lg), f"target mismatch tx vs lg{i}"
        lg_pA_t.append(np.load(d / "test_probs_action.npy"))
        lg_pP_t.append(np.load(d / "test_probs_point.npy"))
        lg_pR_t.append(np.load(d / "test_probs_rally.npy"))

    # Weights default = uniform across sources for each head
    if args.w_action is None:
        wA = np.ones(n_sources) / n_sources
    else:
        wA = normalise_weights(np.array(args.w_action))
    if args.w_point is None:
        wP = np.ones(n_sources) / n_sources
    else:
        wP = normalise_weights(np.array(args.w_point))
    if args.w_rally is None:
        # Default: rally weight only on TX (LGBM AUC is poor)
        wR = np.zeros(n_sources)
        if n_tx > 0:
            wR[:n_tx] = 1.0 / n_tx
    else:
        wR = normalise_weights(np.array(args.w_rally))
    print(f"[weights] action={wA} point={wP} rally={wR}")

    # Blend val
    def stack(parts):
        return np.stack(parts, axis=0) if parts else None
    val_pA_all = stack(tx_pA_v + lg_pA_v)  # (S, N, 19)
    val_pP_all = stack(tx_pP_v + lg_pP_v)
    val_pR_all = stack(tx_pR_v + lg_pR_v)
    pA_blend_v = (wA[:, None, None] * val_pA_all).sum(axis=0)
    pP_blend_v = (wP[:, None, None] * val_pP_all).sum(axis=0)
    pR_blend_v = (wR[:, None] * val_pR_all).sum(axis=0)

    # Use spec from first tx
    spec = tx_vals[0][-1]

    if args.apply_k1_mask or args.apply_zero_mask:
        pA_blend_v = apply_k1_mask(pA_blend_v, L_v, spec.action_classes,
                                   mask_zero=args.apply_zero_mask)

    bA, f1A_t = threshold_optimize_per_class(pA_blend_v, yA_v)
    bP, f1P_t = threshold_optimize_per_class(pP_blend_v, yP_v)
    auc = auc_safe(yR_v, pR_blend_v)
    f1A_r = macro_f1_safe(yA_v, pA_blend_v.argmax(1))
    f1P_r = macro_f1_safe(yP_v, pP_blend_v.argmax(1))
    print(f"[val] raw F1a={f1A_r:.4f} F1p={f1P_r:.4f} AUC={auc:.4f} "
          f"Final={final_score(f1A_r, f1P_r, auc):.4f}")
    print(f"[val] tuned: F1a={f1A_t:.4f} F1p={f1P_t:.4f} "
          f"Final={final_score(f1A_t, f1P_t, auc):.4f}")

    # Blend test
    # All TX test predictions should have identical rally_uids; use first TX's uids.
    test_uids = tx_tests[0][3] if n_tx > 0 else None
    test_pA_all = np.stack([t[0] for t in tx_tests] + lg_pA_t, axis=0)
    test_pP_all = np.stack([t[1] for t in tx_tests] + lg_pP_t, axis=0)
    test_pR_all = np.stack([t[2] for t in tx_tests] + lg_pR_t, axis=0)
    pA_blend_t = (wA[:, None, None] * test_pA_all).sum(axis=0)
    pP_blend_t = (wP[:, None, None] * test_pP_all).sum(axis=0)
    pR_blend_t = (wR[:, None] * test_pR_all).sum(axis=0)

    if args.apply_k1_mask or args.apply_zero_mask:
        rally_lens = test_df.groupby("rally_uid").size().reindex(test_uids).values
        pA_blend_t = apply_k1_mask(pA_blend_t, rally_lens, spec.action_classes,
                                   mask_zero=args.apply_zero_mask)

    aA = (np.log(np.clip(pA_blend_t, 1e-9, 1)) + bA[None, :]).argmax(1)
    aP = (np.log(np.clip(pP_blend_t, 1e-9, 1)) + bP[None, :]).argmax(1)
    sub = pd.DataFrame({"rally_uid": test_uids,
                        "actionId": spec.action_classes[aA].astype(int),
                        "pointId":  spec.point_classes [aP].astype(int),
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
    json.dump({"w_action": wA.tolist(), "w_point": wP.tolist(), "w_rally": wR.tolist(),
               "k1_mask": args.apply_k1_mask, "zero_mask": args.apply_zero_mask,
               "val_F1a_tuned": float(f1A_t), "val_F1p_tuned": float(f1P_t),
               "val_AUC": float(auc),
               "val_Final_tuned": float(final_score(f1A_t, f1P_t, auc)),
               "sources": list(args.tx_ckpt) + list(args.lgbm_dir)},
              open(out / "meta.json", "w"), indent=2)
    print(f"saved {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
