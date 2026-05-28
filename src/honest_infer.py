"""Inference using honest-tuned biases (or no biases) from honest_eval.

Usage:
  python -m src.honest_infer --ckpt <ckpt> --out <submission.csv>
                             [--bias_mode honest|raw|leaky]
                             [--lgbm_dir <dir>] [--tx_w 0.5]

bias_mode:
- honest: re-tune log-bias on the truncated test-distribution val (this script)
- raw:    no log-bias (argmax of softmax directly) — least overfit
- leaky:  the old last-only biases saved alongside the ckpt (for comparison)
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import RallyDataset, build_test_rallies
from .honest_eval import honest_eval, report
from .infer import build_arch, reload_spec
from .postproc import apply_k1_mask
from .utils import pick_gpu, set_seed


@torch.no_grad()
def tx_test_probs(ckpt_path: str, test_df: pd.DataFrame, device):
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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lgbm_dir", default=None)
    ap.add_argument("--tx_w", type=float, default=0.5,
                    help="TX vs LGBM blend on action/point heads (1.0=tx only)")
    ap.add_argument("--rally_tx_only", action="store_true", default=True)
    ap.add_argument("--bias_mode", choices=["honest", "raw", "leaky"], default="honest")
    ap.add_argument("--apply_masks", action="store_true",
                    help="Apply k=1 receive mask + actionId=0 mask")
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--sample", default="dataset/sample_submission_filled.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--samples_per_rally", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_seed(args.seed)

    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    # Get test probs
    print(f"[test] computing test probs for {args.ckpt}")
    pA_tx, pP_tx, pR_tx, uids, spec, L_test = tx_test_probs(args.ckpt, test_df, device)

    # Optional LGBM blend
    if args.lgbm_dir:
        d = Path(args.lgbm_dir)
        pA_lg = np.load(d / "test_probs_action.npy")
        pP_lg = np.load(d / "test_probs_point.npy")
        pR_lg = np.load(d / "test_probs_rally.npy")
        w = args.tx_w
        pA = w * pA_tx + (1 - w) * pA_lg
        pP = w * pP_tx + (1 - w) * pP_lg
        pR = pR_tx if args.rally_tx_only else w * pR_tx + (1 - w) * pR_lg
    else:
        pA, pP, pR = pA_tx, pP_tx, pR_tx

    # Get biases per mode
    if args.bias_mode == "honest":
        print("[bias] computing honest-tuned biases from truncated val...")
        out = honest_eval(args.ckpt, train_df, args.test, seed=args.seed,
                          samples_per_rally=args.samples_per_rally,
                          k_mode="test_dist")
        m = report("honest val", out, apply_masks=args.apply_masks)
        bA, bP = m["bA"], m["bP"]
    elif args.bias_mode == "raw":
        bA = np.zeros(pA.shape[1])
        bP = np.zeros(pP.shape[1])
    elif args.bias_mode == "leaky":
        ck_dir = Path(args.ckpt).parent
        if (ck_dir / "bias_action_lastonly.npy").exists():
            bA = np.load(ck_dir / "bias_action_lastonly.npy")
            bP = np.load(ck_dir / "bias_point_lastonly.npy")
        else:
            bA = np.load(ck_dir / "bias_action.npy")
            bP = np.load(ck_dir / "bias_point.npy")

    # Apply EDA masks if requested
    if args.apply_masks:
        rally_lens = test_df.groupby("rally_uid").size().reindex(uids).values
        pA = apply_k1_mask(pA, rally_lens, spec.action_classes, mask_zero=True)

    aA = (np.log(np.clip(pA, 1e-9, 1)) + bA[None, :]).argmax(1)
    aP = (np.log(np.clip(pP, 1e-9, 1)) + bP[None, :]).argmax(1)
    sub = pd.DataFrame({"rally_uid": uids,
                        "actionId": spec.action_classes[aA].astype(int),
                        "pointId":  spec.point_classes[aP].astype(int),
                        "serverGetPoint": pR.astype(float)})
    if args.sample:
        order = pd.read_csv(args.sample)[["rally_uid"]]
        sub = order.merge(sub, on="rally_uid", how="left")
    sub = sub[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"saved {args.out}")
    # Also save biases used
    np.save(Path(args.out).parent / "bias_action_used.npy", bA)
    np.save(Path(args.out).parent / "bias_point_used.npy", bP)


if __name__ == "__main__":
    main()
