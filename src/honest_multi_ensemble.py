"""Multi-source ensemble where threshold biases are tuned on the HONEST val
(truncated to match test rally length distribution).

This is the corrected counterpart of `multi_ensemble.py`. The old script tuned
biases on the val whose label-set is rally-end strokes — which is precisely the
leak that made our 0.4976 val score map to a 0.2538 LB score. By tuning on the
truncated val instead, the resulting biases are aligned with the test target
distribution (continuation strokes, not rally-ends).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import (IGN, RallyDataset, build_test_rallies, build_training_pairs,
                   compute_length_distribution)
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .postproc import apply_k1_mask
from .utils import pick_gpu, set_seed


@torch.no_grad()
def tx_predict_pair(ckpt_path, train_df, test_df, seed, val_size, samples_per_rally,
                    test_csv, device):
    """Returns (val honest pA, pP, yA, yP, pR, yR, k) and (test pA, pP, pR, uids, spec, L_test)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)
    rallies, yR, L = build_training_pairs(train_df, spec, drop_end_marker=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    _, va_idx = train_test_split(idx, test_size=val_size, random_state=seed,
                                 stratify=strat)
    va_rallies = [rallies[i] for i in va_idx]
    yR_va = yR[va_idx].astype(np.float32); L_va = L[va_idx]
    test_dist = compute_length_distribution(test_csv, max_len=64)

    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)
    rng = np.random.default_rng(seed)
    maxlen = max(int(L_va.max()) + 1, ck["maxlen"], 16)
    F_dim = va_rallies[0]["feat"].shape[1]
    P_dim = va_rallies[0]["player"].shape[1]

    val_pA, val_pP, val_pR = [], [], []
    val_yA, val_yP, val_yR = [], [], []
    val_k = []

    for _ in range(samples_per_rally):
        N = len(va_rallies)
        feat_tn = np.zeros((N, maxlen, F_dim), dtype=np.int64)
        player_tn = np.zeros((N, maxlen, P_dim), dtype=np.int64)
        L_tn = np.zeros(N, dtype=np.int64)
        yA_tn = np.full(N, IGN, dtype=np.int64)
        yP_tn = np.full(N, IGN, dtype=np.int64)
        for i, r in enumerate(va_rallies):
            T = len(r["feat"])
            if T < 1:
                continue
            td = test_dist[:T].copy()
            s = td.sum()
            if s > 0:
                td = td / s
                k = int(rng.choice(T, p=td)) + 1
            else:
                k = T
            feat_tn[i, :k] = r["feat"][:k]
            player_tn[i, :k] = r["player"][:k]
            L_tn[i] = k
            yA_tn[i] = r["yA"][k - 1]
            yP_tn[i] = r["yP"][k - 1]

        bs = 256
        nb = (N + bs - 1) // bs
        for b in range(nb):
            lo, hi = b * bs, min(N, (b + 1) * bs)
            feat = torch.from_numpy(feat_tn[lo:hi]).long().to(device)
            player = torch.from_numpy(player_tn[lo:hi]).long().to(device)
            Lb = torch.from_numpy(L_tn[lo:hi]).long().to(device)
            la, lp, lr = model(feat, player, Lb)
            la = la.float(); lp = lp.float()
            la_p = F.softmax(la, dim=-1).cpu().numpy()
            lp_p = F.softmax(lp, dim=-1).cpu().numpy()
            lr_p = torch.sigmoid(lr).cpu().numpy()
            L_np = L_tn[lo:hi]
            for j in range(hi - lo):
                pos = max(0, L_np[j] - 1)
                ya = yA_tn[lo + j]; yp = yP_tn[lo + j]
                if ya != IGN:
                    val_pA.append(la_p[j, pos]); val_yA.append(ya)
                if yp != IGN:
                    val_pP.append(lp_p[j, pos]); val_yP.append(yp)
                val_pR.append(lr_p[j]); val_yR.append(yR_va[lo + j])
                val_k.append(L_np[j])

    # Test forward
    rallies_t, uids, L_test = build_test_rallies(test_df, spec)
    maxlen2 = max(int(L_test.max()) + 1, ck["maxlen"], 16)
    ds_test = RallyDataset(rallies_t, yR=np.zeros(len(rallies_t), dtype=np.float32),
                           L=L_test, maxlen=maxlen2, has_label=False)
    loader = DataLoader(ds_test, batch_size=256, shuffle=False)
    test_pA, test_pP, test_pR = [], [], []
    for batch in loader:
        feat = batch["feat"].to(device); player = batch["player"].to(device)
        Lb = batch["L"].to(device)
        la, lp, lr = model(feat, player, Lb)
        la = la.float(); lp = lp.float()
        la_p = F.softmax(la, dim=-1); lp_p = F.softmax(lp, dim=-1)
        idx_t = (Lb - 1).clamp(min=0)
        ar = torch.arange(la.size(0), device=device)
        test_pA.append(la_p[ar, idx_t].cpu().numpy())
        test_pP.append(lp_p[ar, idx_t].cpu().numpy())
        test_pR.append(torch.sigmoid(lr).cpu().numpy())
    test_pA = np.concatenate(test_pA, axis=0)
    test_pP = np.concatenate(test_pP, axis=0)
    test_pR = np.concatenate(test_pR)
    return (dict(pA=np.asarray(val_pA), pP=np.asarray(val_pP), pR=np.asarray(val_pR),
                 yA=np.asarray(val_yA), yP=np.asarray(val_yP), yR=np.asarray(val_yR),
                 k=np.asarray(val_k)),
            dict(pA=test_pA, pP=test_pP, pR=test_pR, uids=uids, spec=spec, L=L_test))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx_ckpt", nargs="+", required=True)
    ap.add_argument("--lgbm_dir", default=None,
                    help="Optional LGBM dir with test_probs_*.npy")
    ap.add_argument("--w_action", nargs="*", type=float, default=None)
    ap.add_argument("--w_point", nargs="*", type=float, default=None)
    ap.add_argument("--w_rally", nargs="*", type=float, default=None)
    ap.add_argument("--apply_k1_mask", action="store_true")
    ap.add_argument("--apply_zero_mask", action="store_true")
    ap.add_argument("--no_tune", action="store_true",
                    help="Submit raw argmax with no per-class bias tuning")
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--sample", default="dataset/sample_submission_filled.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--samples_per_rally", type=int, default=3)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    n_tx = len(args.tx_ckpt); n_lg = 1 if args.lgbm_dir else 0
    n_sources = n_tx + n_lg

    tx_vals, tx_tests = [], []
    for i, c in enumerate(args.tx_ckpt):
        print(f"[tx {i}] computing honest val + test for {c}")
        v, t = tx_predict_pair(c, train_df, test_df, args.seed, args.val_size,
                               args.samples_per_rally, args.test, device)
        tx_vals.append(v); tx_tests.append(t)

    # All TX models should share the same val ordering — confirmed by same seed.
    yA = tx_vals[0]["yA"]; yP = tx_vals[0]["yP"]; yR = tx_vals[0]["yR"]
    k = tx_vals[0]["k"]
    for j in range(1, n_tx):
        assert np.array_equal(tx_vals[j]["yA"], yA), f"yA mismatch tx0 vs tx{j}"

    # LGBM val side (use eligible-split saved last-only val probs as a proxy — not
    # truncated, but we apply biases to test only; this is a known limitation).
    lg_pA_t = lg_pP_t = lg_pR_t = None
    if args.lgbm_dir:
        d = Path(args.lgbm_dir)
        lg_pA_t = np.load(d / "test_probs_action.npy")
        lg_pP_t = np.load(d / "test_probs_point.npy")
        lg_pR_t = np.load(d / "test_probs_rally.npy")

    wA = np.array(args.w_action) if args.w_action else np.ones(n_sources)
    wP = np.array(args.w_point) if args.w_point else np.ones(n_sources)
    wR = np.array(args.w_rally) if args.w_rally else np.concatenate([
        np.ones(n_tx), np.zeros(n_lg)])
    wA = wA / wA.sum(); wP = wP / wP.sum()
    if wR.sum() > 0:
        wR = wR / wR.sum()

    # Honest val blend (TX only for val tuning since LGBM val is not truncated)
    tx_pA_v = np.stack([v["pA"] for v in tx_vals], axis=0)
    tx_pP_v = np.stack([v["pP"] for v in tx_vals], axis=0)
    tx_pR_v = np.stack([v["pR"] for v in tx_vals], axis=0)
    # Normalise TX-side weights independently (drop LGBM weight for val)
    wA_tx = wA[:n_tx] / max(wA[:n_tx].sum(), 1e-9)
    wP_tx = wP[:n_tx] / max(wP[:n_tx].sum(), 1e-9)
    wR_tx = wR[:n_tx] / max(wR[:n_tx].sum(), 1e-9)
    pA_v = (wA_tx[:, None, None] * tx_pA_v).sum(0)
    pP_v = (wP_tx[:, None, None] * tx_pP_v).sum(0)
    pR_v = (wR_tx[:, None] * tx_pR_v).sum(0)

    if args.apply_k1_mask or args.apply_zero_mask:
        pA_v = apply_k1_mask(pA_v, k, tx_vals[0]["pA"][0:0].size and None or
                             tx_tests[0]["spec"].action_classes,
                             mask_zero=args.apply_zero_mask)

    # Tune biases on the honest val blend
    if not args.no_tune:
        bA, f1A_t = threshold_optimize_per_class(pA_v, yA)
        bP, f1P_t = threshold_optimize_per_class(pP_v, yP)
    else:
        bA = np.zeros(pA_v.shape[1]); bP = np.zeros(pP_v.shape[1])
        f1A_t = macro_f1_safe(yA, pA_v.argmax(1))
        f1P_t = macro_f1_safe(yP, pP_v.argmax(1))

    auc = auc_safe(yR, pR_v)
    f1A_r = macro_f1_safe(yA, pA_v.argmax(1)); f1P_r = macro_f1_safe(yP, pP_v.argmax(1))
    print(f"[honest val] tx-side blend  raw F1a={f1A_r:.4f} F1p={f1P_r:.4f} "
          f"AUC={auc:.4f} Final={final_score(f1A_r, f1P_r, auc):.4f}")
    print(f"[honest val] {'NO-TUNE' if args.no_tune else 'tuned'}: "
          f"F1a={f1A_t:.4f} F1p={f1P_t:.4f} Final={final_score(f1A_t, f1P_t, auc):.4f}")

    # Test blend (include LGBM)
    spec = tx_tests[0]["spec"]
    test_uids = tx_tests[0]["uids"]
    src_pA = [t["pA"] for t in tx_tests] + ([lg_pA_t] if lg_pA_t is not None else [])
    src_pP = [t["pP"] for t in tx_tests] + ([lg_pP_t] if lg_pP_t is not None else [])
    src_pR = [t["pR"] for t in tx_tests] + ([lg_pR_t] if lg_pR_t is not None else [])
    pA_t = sum(w * p for w, p in zip(wA, src_pA))
    pP_t = sum(w * p for w, p in zip(wP, src_pP))
    pR_t = sum(w * p for w, p in zip(wR, src_pR))

    if args.apply_k1_mask or args.apply_zero_mask:
        rally_lens = test_df.groupby("rally_uid").size().reindex(test_uids).values
        pA_t = apply_k1_mask(pA_t, rally_lens, spec.action_classes,
                             mask_zero=args.apply_zero_mask)

    aA = (np.log(np.clip(pA_t, 1e-9, 1)) + bA[None, :]).argmax(1)
    aP = (np.log(np.clip(pP_t, 1e-9, 1)) + bP[None, :]).argmax(1)
    sub = pd.DataFrame({"rally_uid": test_uids,
                        "actionId": spec.action_classes[aA].astype(int),
                        "pointId":  spec.point_classes [aP].astype(int),
                        "serverGetPoint": pR_t.astype(float)})
    if args.sample:
        order = pd.read_csv(args.sample)[["rally_uid"]]
        sub = order.merge(sub, on="rally_uid", how="left")
    sub = sub[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    sub.to_csv(out / "submission.csv", index=False)
    np.save(out / "bias_action_used.npy", bA)
    np.save(out / "bias_point_used.npy",  bP)
    np.save(out / "test_probs_action.npy", pA_t)
    np.save(out / "test_probs_point.npy",  pP_t)
    np.save(out / "test_probs_rally.npy",  pR_t)
    json.dump({"n_tx": n_tx, "n_lg": n_lg, "no_tune": args.no_tune,
               "w_action": wA.tolist(), "w_point": wP.tolist(), "w_rally": wR.tolist(),
               "honest_val_F1a_tuned": float(f1A_t),
               "honest_val_F1p_tuned": float(f1P_t),
               "honest_val_AUC": float(auc),
               "honest_val_Final": float(final_score(f1A_t, f1P_t, auc))},
              open(out / "meta.json", "w"), indent=2)
    print(f"saved {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
