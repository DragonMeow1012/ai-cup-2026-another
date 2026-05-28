"""Re-evaluate any saved checkpoint on a *clean* val split.

Why this exists: exp01 was trained with `drop_end_marker=False` and its val score
includes label-polluted positions; that score is not directly comparable to exp02's
(`drop_end_marker=True`). This script re-runs both checkpoints over the same clean
val split (end-marker rows excluded) so we can pick the better starting point on the
basis of an honest, LB-style metric.

By default we also report a *last-position-only* F1 (mirroring LB inference) in
addition to the token-averaged F1.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import (DEFAULT_FEATURES, PLAYER_FEATURES, FeatureSpec, RallyDataset,
                   build_training_pairs, load_csvs)
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .postproc import RECEIVE_ACTION_IDS, apply_k1_mask
from .utils import pick_gpu, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--tag", default="reeval")
    ap.add_argument("--apply_k1_mask", action="store_true",
                    help="apply EDA H.3 receive-action mask on rallies with L=1")
    ap.add_argument("--apply_zero_mask", action="store_true",
                    help="zero out actionId=0 (4 samples in next-stroke labels)")
    args = ap.parse_args()
    set_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    spec = reload_spec(ckpt)

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    # Build pairs with end-marker dropped — this is the LB-honest val.
    rallies, yR, L = build_training_pairs(train_df, spec, drop_end_marker=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    _, va_idx = train_test_split(idx, test_size=args.val_size,
                                 random_state=args.seed, stratify=strat)
    va_rallies = [rallies[i] for i in va_idx]
    yR_va = yR[va_idx]; L_va = L[va_idx]
    maxlen = max(int(L_va.max()) + 1, ckpt["maxlen"], 16)
    ds = RallyDataset(va_rallies, yR_va, L_va, maxlen, has_label=True)
    loader = DataLoader(ds, batch_size=256, shuffle=False)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    model = build_arch(cfg, spec).to(device)
    # strict=False so checkpoints from before the action_mask buffer existed still load
    # (the buffer defaults to zeros which equals "no masking").
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    all_yA, all_yAprob = [], []  # all valid tokens
    all_yP, all_yPprob = [], []
    last_yA, last_yAprob = [], []  # last-position-only (LB style)
    last_yP, last_yPprob = [], []
    all_yR, all_yRp = [], []

    with torch.no_grad():
        for batch in loader:
            feat = batch["feat"].to(device)
            player = batch["player"].to(device)
            Lb = batch["L"].to(device)
            yAb = batch["yA"]; yPb = batch["yP"]; yRb = batch["yR"]
            la, lp, lr = model(feat, player, Lb)
            la = la.float(); lp = lp.float()
            la_p = torch.softmax(la, dim=-1)
            lp_p = torch.softmax(lp, dim=-1)
            la_p_np = la_p.cpu().numpy()
            lp_p_np = lp_p.cpu().numpy()
            yA_np = yAb.numpy(); yP_np = yPb.numpy(); L_np = Lb.cpu().numpy()
            valid = (yA_np != -100)
            all_yA.append(yA_np[valid]); all_yAprob.append(la_p_np[valid])
            valid_p = (yP_np != -100)
            all_yP.append(yP_np[valid_p]); all_yPprob.append(lp_p_np[valid_p])
            all_yR.append(yRb.numpy())
            all_yRp.append(torch.sigmoid(lr).cpu().numpy())
            # Last-position-only: position L-1 of each rally
            for i in range(feat.size(0)):
                pos = max(0, L_np[i] - 1)
                ya_i = yA_np[i, pos]; yp_i = yP_np[i, pos]
                if ya_i != -100:
                    last_yA.append(ya_i); last_yAprob.append(la_p_np[i, pos])
                if yp_i != -100:
                    last_yP.append(yp_i); last_yPprob.append(lp_p_np[i, pos])

    yA = np.concatenate(all_yA); yAprob = np.concatenate(all_yAprob, axis=0)
    yP = np.concatenate(all_yP); yPprob = np.concatenate(all_yPprob, axis=0)
    yR = np.concatenate(all_yR); yRp = np.concatenate(all_yRp)
    last_yA = np.asarray(last_yA); last_yAprob = np.asarray(last_yAprob)
    last_yP = np.asarray(last_yP); last_yPprob = np.asarray(last_yPprob)

    # Track last-position input lengths so we can apply the k=1 mask.
    # In the val set, position L-1 has input length = L. So a sample with L=1 is the
    # "k=1" case (only serve visible, predict receive).
    L_per_sample = np.array([L for L in L_va for _ in range(1)], dtype=np.int64)
    # Actually we want a parallel array to `last_yAprob`: per-rally L. Compute it.
    last_L = L_va.astype(np.int64)

    if args.apply_k1_mask or args.apply_zero_mask:
        last_yAprob = apply_k1_mask(last_yAprob, last_L[:len(last_yAprob)],
                                    spec.action_classes,
                                    mask_zero=args.apply_zero_mask)
        print(f"[postproc] applied k=1 mask "
              f"({(last_L==1).sum()} rallies in val), zero_mask={args.apply_zero_mask}")

    saved_biases = {}

    def report(tag, yA_, yAprob_, yP_, yPprob_, yR_=None, yRp_=None):
        yAp = yAprob_.argmax(axis=1)
        yPp = yPprob_.argmax(axis=1)
        f1A = macro_f1_safe(yA_, yAp); f1P = macro_f1_safe(yP_, yPp)
        bA, f1A_t = threshold_optimize_per_class(yAprob_, yA_)
        bP, f1P_t = threshold_optimize_per_class(yPprob_, yP_)
        auc = auc_safe(yR_, yRp_) if yR_ is not None else 0.5
        F_raw = final_score(f1A, f1P, auc)
        F_tuned = final_score(f1A_t, f1P_t, auc)
        print(f"[{tag}] F1a={f1A:.4f} F1p={f1P:.4f} AUC={auc:.4f} Final={F_raw:.4f} "
              f"||  tuned: F1a={f1A_t:.4f} F1p={f1P_t:.4f} Final={F_tuned:.4f}")
        saved_biases[tag] = (bA, bP, f1A_t, f1P_t, F_tuned)

    print(f"[{args.tag}] honest val (drop_end_marker=True, seed={args.seed}, "
          f"val_size={args.val_size}, n_rallies={len(va_idx)})")
    report("token-avg", yA, yAprob, yP, yPprob, yR, yRp)
    report("last-only", last_yA, last_yAprob, last_yP, last_yPprob, yR, yRp)

    out_dir = Path(args.ckpt).parent
    bA_t, bP_t, _, _, _ = saved_biases["last-only"]
    np.save(out_dir / "bias_action_lastonly.npy", bA_t)
    np.save(out_dir / "bias_point_lastonly.npy", bP_t)
    bA_t2, bP_t2, _, _, _ = saved_biases["token-avg"]
    np.save(out_dir / "bias_action_tokenavg.npy", bA_t2)
    np.save(out_dir / "bias_point_tokenavg.npy", bP_t2)
    print(f"saved biases to {out_dir}")


if __name__ == "__main__":
    main()
