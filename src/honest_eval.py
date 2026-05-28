"""Truly honest val eval — truncate val rallies to match test conditions exactly.

Why this exists
----------------
Public LB on our 0.4976 val score is **0.2538**. That ~0.24 gap exposes a
structural leak in our previous "last-only" honest eval:

- A train rally (after end-marker drop) has T_eff effective strokes.
- The last input position predicts stroke T_eff — the rally-ending stroke.
- EDA confirmed `sgp == (last_striker_is_server)` has 99.88% accuracy in train —
  the LAST stroke is the winner. So:
    * Action head learns to predict rally-end actions (mostly "block"=1, "smash"=3).
    * Point head learns to predict rally-end landings (mostly 9 = deep).
    * Rally head learns "last striker = winner".
- But the test rally is *truncated mid-rally*: the last visible stroke is NOT
  the winner, and the next stroke (our prediction target) is a *continuation*
  whose distribution is very different (e.g. "push"=10 dominates).

This file evaluates a checkpoint the way test actually runs: for each val rally,
take a *prefix* of length k ~ test_length_distribution and predict at position
k-1 (= the next, unseen continuation stroke).
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import (IGN, RallyDataset, build_training_pairs,
                   compute_length_distribution)
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .postproc import apply_k1_mask
from .utils import pick_gpu, set_seed


@torch.no_grad()
def honest_eval(ckpt_path: str, train_df: pd.DataFrame, test_csv: str,
                seed: int = 42, val_size: float = 0.10,
                samples_per_rally: int = 3, k_mode: str = "test_dist",
                use_test_dist: bool = True):
    """Returns metrics + arrays for tuning.

    samples_per_rally: how many (rally, k) draws per val rally. >1 averages out
    sampling noise. Each draw uses an independent random k.
    k_mode: "test_dist" (match test length distribution) or "uniform"
            (uniform on [1, T_eff_minus_1-1])."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)

    rallies, yR, L = build_training_pairs(train_df, spec, drop_end_marker=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    _, va_idx = train_test_split(idx, test_size=val_size, random_state=seed,
                                 stratify=strat)
    va_rallies = [rallies[i] for i in va_idx]
    yR_va = yR[va_idx]; L_va = L[va_idx]

    test_dist = compute_length_distribution(test_csv, max_len=64)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)
    rng = np.random.default_rng(seed)

    pA_all, pP_all, pR_all = [], [], []
    yA_all, yP_all, yR_all = [], [], []
    k_all = []

    maxlen = max(int(L_va.max()) + 1, ck["maxlen"], 16)
    F_dim = va_rallies[0]["feat"].shape[1]
    P_dim = va_rallies[0]["player"].shape[1]

    # Build batched tensors, truncating each rally to a sampled k
    for sample_i in range(samples_per_rally):
        N = len(va_rallies)
        feat_tn = np.zeros((N, maxlen, F_dim), dtype=np.int64)
        player_tn = np.zeros((N, maxlen, P_dim), dtype=np.int64)
        L_tn = np.zeros(N, dtype=np.int64)
        yA_tn = np.full(N, IGN, dtype=np.int64)
        yP_tn = np.full(N, IGN, dtype=np.int64)
        yR_tn = yR_va.astype(np.float32)
        k_tn = np.zeros(N, dtype=np.int64)

        skipped = 0
        for i, r in enumerate(va_rallies):
            T_eff_minus_1 = len(r["feat"])  # input length we built during training
            # Valid prediction positions are k-1 for k in [1, T_eff_minus_1].
            # Labels are stored at the same positions.
            max_k = T_eff_minus_1
            if max_k < 1:
                skipped += 1
                continue
            if k_mode == "test_dist":
                # Truncate test_dist to [1, max_k]
                td = test_dist[:max_k].copy()
                s = td.sum()
                if s > 0:
                    td = td / s
                    k = int(rng.choice(max_k, p=td)) + 1
                else:
                    k = max_k
            elif k_mode == "uniform":
                k = int(rng.integers(1, max_k + 1))
            else:
                raise ValueError(k_mode)
            feat_tn[i, :k] = r["feat"][:k]
            player_tn[i, :k] = r["player"][:k]
            L_tn[i] = k
            yA_tn[i] = r["yA"][k - 1]
            yP_tn[i] = r["yP"][k - 1]
            k_tn[i] = k

        # Forward in batches
        batch_size = 256
        n_batches = (N + batch_size - 1) // batch_size
        for b in range(n_batches):
            lo, hi = b * batch_size, min(N, (b + 1) * batch_size)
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
                yA_j = yA_tn[lo + j]
                yP_j = yP_tn[lo + j]
                if yA_j != IGN:
                    pA_all.append(la_p[j, pos])
                    yA_all.append(yA_j)
                if yP_j != IGN:
                    pP_all.append(lp_p[j, pos])
                    yP_all.append(yP_j)
                pR_all.append(lr_p[j])
                yR_all.append(yR_tn[lo + j])
                k_all.append(L_np[j])

    pA = np.asarray(pA_all); pP = np.asarray(pP_all); pR = np.asarray(pR_all)
    yA = np.asarray(yA_all); yP = np.asarray(yP_all); yR = np.asarray(yR_all)
    k = np.asarray(k_all)
    return {"pA": pA, "pP": pP, "pR": pR, "yA": yA, "yP": yP, "yR": yR, "k": k,
            "spec": spec}


def report(tag: str, out, apply_masks: bool):
    pA, pP, pR = out["pA"], out["pP"], out["pR"]
    yA, yP, yR = out["yA"], out["yP"], out["yR"]
    k = out["k"]; spec = out["spec"]
    if apply_masks:
        pA = apply_k1_mask(pA, k, spec.action_classes, mask_zero=True)
    yAp = pA.argmax(1); yPp = pP.argmax(1)
    f1A_raw = macro_f1_safe(yA, yAp)
    f1P_raw = macro_f1_safe(yP, yPp)
    auc = auc_safe(yR, pR)
    bA, f1A_t = threshold_optimize_per_class(pA, yA)
    bP, f1P_t = threshold_optimize_per_class(pP, yP)
    print(f"[{tag}]  n_a={len(yA)} n_p={len(yP)} n_r={len(yR)}")
    print(f"  raw  : F1a={f1A_raw:.4f} F1p={f1P_raw:.4f} AUC={auc:.4f} "
          f"Final={final_score(f1A_raw, f1P_raw, auc):.4f}")
    print(f"  tuned: F1a={f1A_t:.4f} F1p={f1P_t:.4f} AUC={auc:.4f} "
          f"Final={final_score(f1A_t, f1P_t, auc):.4f}")
    return {"raw": final_score(f1A_raw, f1P_raw, auc),
            "tuned": final_score(f1A_t, f1P_t, auc),
            "f1A_raw": f1A_raw, "f1P_raw": f1P_raw, "auc": auc,
            "f1A_tuned": f1A_t, "f1P_tuned": f1P_t,
            "bA": bA, "bP": bP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--samples_per_rally", type=int, default=3)
    ap.add_argument("--apply_masks", action="store_true")
    args = ap.parse_args()
    set_seed(args.seed)

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    print(f"[honest_eval] ckpt={args.ckpt}")
    print(f"[honest_eval] truncating val rallies to k ~ test_length_dist, "
          f"{args.samples_per_rally} samples per rally")
    out = honest_eval(args.ckpt, train_df, args.test,
                      seed=args.seed, val_size=args.val_size,
                      samples_per_rally=args.samples_per_rally,
                      k_mode="test_dist")
    report("test_dist", out, apply_masks=args.apply_masks)
    # Also report uniform-k for comparison
    out2 = honest_eval(args.ckpt, train_df, args.test,
                       seed=args.seed, val_size=args.val_size,
                       samples_per_rally=args.samples_per_rally,
                       k_mode="uniform")
    report("uniform", out2, apply_masks=args.apply_masks)


if __name__ == "__main__":
    main()
