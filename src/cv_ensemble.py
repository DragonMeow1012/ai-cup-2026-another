"""CV ensemble — train K fold models, average their predictions on test,
tune biases on the concatenated OOF predictions of all folds.

Why this works
---------------
With K fold models (each trained on K-1 folds, val on 1 fold), the union of held-out
folds equals the full training set, and each held-out prediction was produced by a
model that never saw that rally. So concatenating the K OOF arrays gives a complete,
leak-free view of train. Threshold biases tuned on this OOF distribution are more
robust than biases tuned on a single 10% val. Test predictions are simply the mean
of the K fold models' softmax outputs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from .data import RallyDataset, build_test_rallies, build_training_pairs
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .postproc import apply_k1_mask
from .utils import pick_gpu, set_seed


@torch.no_grad()
def fold_predict(ckpt_path, rallies, yR, L, va_idx, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; spec = reload_spec(ck)
    va_rallies = [rallies[i] for i in va_idx]
    maxlen = max(int(L[va_idx].max()) + 1, ck["maxlen"], 16)
    ds = RallyDataset(va_rallies, yR[va_idx], L[va_idx], maxlen, has_label=True)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model = build_arch(cfg, spec).to(device); model.eval()
    model.load_state_dict(ck["model"], strict=False)
    pA, pP, yA, yP, L_p = [], [], [], [], []
    pR, yR_v = [], []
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
                pP.append(lp_p[i, pos]); yP.append(yp_np[i, pos])
                L_p.append(L_np[i])
        pR.append(torch.sigmoid(lr).cpu().numpy()); yR_v.append(yRb.numpy())
    return (np.asarray(pA), np.asarray(pP), np.asarray(yA), np.asarray(yP),
            np.concatenate(pR), np.concatenate(yR_v), np.asarray(L_p), spec)


@torch.no_grad()
def test_predict(ckpt_path, test_df, device):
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
            np.concatenate(pR), uids, spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold_ckpts", nargs="+", required=True)
    ap.add_argument("--lgbm_dir", default=None,
                    help="Optional LGBM directory to blend with TX side")
    ap.add_argument("--tx_w", type=float, default=0.5,
                    help="TX weight when blending with LGBM (rest goes to LGBM)")
    ap.add_argument("--rally_tx_only", action="store_true",
                    help="Use TX only for rally head (LGBM AUC is weaker)")
    ap.add_argument("--apply_k1_mask", action="store_true")
    ap.add_argument("--apply_zero_mask", action="store_true")
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--sample", default="dataset/sample_submission_filled.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    # Rebuild the fold splits identically to training (matches src/train.py logic
    # when n_folds + fold_idx are set).
    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    spec = reload_spec(torch.load(args.fold_ckpts[0], map_location="cpu", weights_only=False))
    rallies, yR, L, uids = build_training_pairs(
        train_df, spec, drop_end_marker=True, return_uids=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    skf = StratifiedKFold(n_splits=int(args.n_folds), shuffle=True, random_state=args.seed)
    fold_splits = list(skf.split(idx, strat))

    if len(args.fold_ckpts) != len(fold_splits):
        raise ValueError(f"got {len(args.fold_ckpts)} ckpts vs {len(fold_splits)} fold splits")

    # OOF predictions
    oof_pA, oof_pP, oof_yA, oof_yP, oof_pR, oof_yR, oof_L = [], [], [], [], [], [], []
    oof_uids = []
    for i, ckpt in enumerate(args.fold_ckpts):
        _, va_idx = fold_splits[i]
        print(f"[fold {i}] eval ckpt {ckpt} on {len(va_idx)} held-out rallies")
        pA, pP, yA, yP, pR, yR_v, L_p, _ = fold_predict(ckpt, rallies, yR, L, va_idx, device)
        oof_pA.append(pA); oof_pP.append(pP); oof_yA.append(yA); oof_yP.append(yP)
        oof_pR.append(pR); oof_yR.append(yR_v); oof_L.append(L_p)
        oof_uids.append(uids[va_idx])
    pA_oof = np.concatenate(oof_pA); pP_oof = np.concatenate(oof_pP)
    yA_oof = np.concatenate(oof_yA); yP_oof = np.concatenate(oof_yP)
    pR_oof = np.concatenate(oof_pR); yR_oof = np.concatenate(oof_yR)
    L_oof = np.concatenate(oof_L); uids_oof = np.concatenate(oof_uids)
    print(f"[oof] total samples: action/point={len(pA_oof)} rally={len(pR_oof)}")

    # Test predictions: mean over fold models
    test_pA = test_pP = test_pR = None; test_uids = None
    for i, ckpt in enumerate(args.fold_ckpts):
        print(f"[test {i}] predicting...")
        pA_t, pP_t, pR_t, uids_t, _ = test_predict(ckpt, test_df, device)
        if test_uids is None:
            test_uids = uids_t; test_pA = pA_t; test_pP = pP_t; test_pR = pR_t
        else:
            test_pA = test_pA + pA_t; test_pP = test_pP + pP_t; test_pR = test_pR + pR_t
    test_pA /= len(args.fold_ckpts); test_pP /= len(args.fold_ckpts); test_pR /= len(args.fold_ckpts)

    # Optional LGBM blend
    if args.lgbm_dir is not None:
        d = Path(args.lgbm_dir)
        # Align LGBM val to OOF by rally_uid
        uids_lg = np.load(d / "val_lastonly_uids.npy")
        pA_lg_v = np.load(d / "val_lastonly_probs_action.npy")
        pP_lg_v = np.load(d / "val_lastonly_probs_point.npy")
        pR_lg_v = np.load(d / "val_lastonly_probs_rally.npy")
        yA_lg_v = np.load(d / "val_lastonly_y_action.npy")
        # Map OOF uids to LGBM val positions (only for uids in lg val ≈ 10%)
        lg_map = {int(u): k for k, u in enumerate(uids_lg)}
        # For OOF rallies that LGBM didn't see, we'll use OOF only. We blend only on
        # the intersection.
        oof_lg_idx = []
        lg_oof_idx = []
        for k, u in enumerate(uids_oof):
            if int(u) in lg_map:
                oof_lg_idx.append(k); lg_oof_idx.append(lg_map[int(u)])
        oof_lg_idx = np.array(oof_lg_idx); lg_oof_idx = np.array(lg_oof_idx)
        print(f"[blend] OOF n={len(uids_oof)}, LGBM val n={len(uids_lg)}, "
              f"intersection={len(oof_lg_idx)}")
        # For the intersection, blend
        w = args.tx_w
        pA_oof[oof_lg_idx] = w * pA_oof[oof_lg_idx] + (1 - w) * pA_lg_v[lg_oof_idx]
        pP_oof[oof_lg_idx] = w * pP_oof[oof_lg_idx] + (1 - w) * pP_lg_v[lg_oof_idx]
        if not args.rally_tx_only:
            pR_oof[oof_lg_idx] = w * pR_oof[oof_lg_idx] + (1 - w) * pR_lg_v[lg_oof_idx]
        # Test side: blend always
        pA_lg_t = np.load(d / "test_probs_action.npy")
        pP_lg_t = np.load(d / "test_probs_point.npy")
        pR_lg_t = np.load(d / "test_probs_rally.npy")
        test_pA = w * test_pA + (1 - w) * pA_lg_t
        test_pP = w * test_pP + (1 - w) * pP_lg_t
        if not args.rally_tx_only:
            test_pR = w * test_pR + (1 - w) * pR_lg_t

    # Apply EDA masks on OOF (for honest bias tuning) and on test
    if args.apply_k1_mask or args.apply_zero_mask:
        pA_oof = apply_k1_mask(pA_oof, L_oof, spec.action_classes,
                               mask_zero=args.apply_zero_mask)
        rally_lens = test_df.groupby("rally_uid").size().reindex(test_uids).values
        test_pA = apply_k1_mask(test_pA, rally_lens, spec.action_classes,
                                mask_zero=args.apply_zero_mask)
        print(f"[postproc] k=1 mask applied (oof k=1 n={(L_oof==1).sum()}, "
              f"test k=1 n={(rally_lens==1).sum()})")

    # Tune biases on OOF
    bA, f1A_t = threshold_optimize_per_class(pA_oof, yA_oof)
    bP, f1P_t = threshold_optimize_per_class(pP_oof, yP_oof)
    auc = auc_safe(yR_oof, pR_oof)
    f1A_r = macro_f1_safe(yA_oof, pA_oof.argmax(1))
    f1P_r = macro_f1_safe(yP_oof, pP_oof.argmax(1))
    print(f"[oof] raw F1a={f1A_r:.4f} F1p={f1P_r:.4f} AUC={auc:.4f} "
          f"Final={final_score(f1A_r, f1P_r, auc):.4f}")
    print(f"[oof] tuned: F1a={f1A_t:.4f} F1p={f1P_t:.4f} "
          f"Final={final_score(f1A_t, f1P_t, auc):.4f}")

    aA = (np.log(np.clip(test_pA, 1e-9, 1)) + bA[None, :]).argmax(1)
    aP = (np.log(np.clip(test_pP, 1e-9, 1)) + bP[None, :]).argmax(1)
    sub = pd.DataFrame({"rally_uid": test_uids,
                        "actionId": spec.action_classes[aA].astype(int),
                        "pointId":  spec.point_classes[aP].astype(int),
                        "serverGetPoint": test_pR.astype(float)})
    if args.sample:
        order = pd.read_csv(args.sample)[["rally_uid"]]
        sub = order.merge(sub, on="rally_uid", how="left")
    sub = sub[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    sub.to_csv(out / "submission.csv", index=False)
    np.save(out / "test_probs_action.npy", test_pA)
    np.save(out / "test_probs_point.npy",  test_pP)
    np.save(out / "test_probs_rally.npy",  test_pR)
    np.save(out / "bias_action_lastonly.npy", bA)
    np.save(out / "bias_point_lastonly.npy",  bP)
    json.dump({"n_folds": len(args.fold_ckpts),
               "lgbm_blend": (args.lgbm_dir is not None),
               "tx_w": args.tx_w,
               "rally_tx_only": args.rally_tx_only,
               "k1_mask": args.apply_k1_mask, "zero_mask": args.apply_zero_mask,
               "oof_F1a_tuned": float(f1A_t), "oof_F1p_tuned": float(f1P_t),
               "oof_AUC": float(auc),
               "oof_Final_tuned": float(final_score(f1A_t, f1P_t, auc))},
              open(out / "meta.json", "w"), indent=2)
    print(f"saved {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
