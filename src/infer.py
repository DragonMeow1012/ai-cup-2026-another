"""Inference script. Loads a saved checkpoint and produces a submission CSV.

The submission must have columns `rally_uid,actionId,pointId,serverGetPoint`.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import FeatureSpec, RallyDataset, build_test_rallies, load_csvs
from .models import StrokeBiLSTM, StrokeTransformer
from .utils import pick_gpu


def reload_spec(ckpt) -> FeatureSpec:
    spec = FeatureSpec(cat_features=ckpt["spec_cat"], player_features=ckpt["spec_player"])
    spec.vocab = {k: np.array(v) for k, v in ckpt["vocab"].items()}
    spec.action_classes = np.array(ckpt["action_classes"])
    spec.point_classes = np.array(ckpt["point_classes"])
    spec.n_action = len(spec.action_classes)
    spec.n_point = len(spec.point_classes)
    return spec


def build_arch(cfg, spec):
    vocab_sizes = [spec.vocab_size(c) for c in spec.cat_features]
    player_vocab_sizes = [spec.vocab_size(c) for c in spec.player_features]
    arch = cfg["model"]["arch"]
    common = dict(vocab_sizes=vocab_sizes, player_vocab_sizes=player_vocab_sizes,
                  n_action=spec.n_action, n_point=spec.n_point)
    rest = {k: v for k, v in cfg["model"].items() if k != "arch"}
    if arch == "stroke_transformer":
        return StrokeTransformer(**common, **rest)
    if arch == "stroke_bilstm":
        return StrokeBiLSTM(**common, **rest)
    raise ValueError(arch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", default="dataset/test_new.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", default=None,
                    help="Use this CSV's rally_uid order for the submission. "
                         "If None, sort by rally_uid asc.")
    ap.add_argument("--bias_action", default=None)
    ap.add_argument("--bias_point", default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    spec = reload_spec(ckpt)
    maxlen = ckpt["maxlen"]

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    model = build_arch(cfg, spec).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    rallies, uids, L = build_test_rallies(test_df, spec)
    ds = RallyDataset(rallies, yR=np.zeros(len(rallies), dtype=np.float32),
                      L=L, maxlen=max(maxlen, int(L.max() + 1)), has_label=False)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    action_logits = []
    point_logits = []
    rally_probs = []
    last_pos = []
    with torch.no_grad():
        for batch in loader:
            feat = batch["feat"].to(device)
            player = batch["player"].to(device)
            Lb = batch["L"].to(device)
            la, lp, lr = model(feat, player, Lb)
            idx = (Lb - 1).clamp(min=0)
            la_last = la[torch.arange(la.size(0), device=la.device), idx]
            lp_last = lp[torch.arange(lp.size(0), device=lp.device), idx]
            action_logits.append(la_last.cpu().numpy())
            point_logits.append(lp_last.cpu().numpy())
            rally_probs.append(torch.sigmoid(lr).cpu().numpy())
    action_logits = np.concatenate(action_logits, axis=0)
    point_logits = np.concatenate(point_logits, axis=0)
    rally_probs = np.concatenate(rally_probs, axis=0)

    if args.bias_action and Path(args.bias_action).exists():
        biasA = np.load(args.bias_action)
        action_logits = action_logits + biasA[None, :]
    if args.bias_point and Path(args.bias_point).exists():
        biasP = np.load(args.bias_point)
        point_logits = point_logits + biasP[None, :]

    a_idx = action_logits.argmax(axis=1)
    p_idx = point_logits.argmax(axis=1)
    action_pred = spec.action_classes[a_idx]
    point_pred = spec.point_classes[p_idx]

    df = pd.DataFrame({"rally_uid": uids,
                       "actionId": action_pred.astype(int),
                       "pointId":  point_pred.astype(int),
                       "serverGetPoint": rally_probs.astype(float)})
    if args.sample:
        order = pd.read_csv(args.sample)[["rally_uid"]]
        df = order.merge(df, on="rally_uid", how="left")
    else:
        df = df.sort_values("rally_uid")
    df = df[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows to {args.out}")
    print(df.head())


if __name__ == "__main__":
    main()
