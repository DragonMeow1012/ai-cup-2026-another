"""Uniform / greedy model soup over multiple checkpoints (Wortsman et al. 2022).

For uniform soup we simply average the state_dicts of N checkpoints. They must
share the same architecture and have identical key sets.

For greedy soup we start with the strongest checkpoint, then greedily add each
remaining checkpoint if it improves last-only LB-honest val Final.
"""
from __future__ import annotations
import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import FeatureSpec, RallyDataset, build_training_pairs
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .infer import build_arch, reload_spec
from .utils import pick_gpu, set_seed


def average_state_dicts(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    avg = {}
    n = len(states)
    for k in states[0].keys():
        if states[0][k].dtype.is_floating_point:
            avg[k] = sum(s[k] for s in states) / n
        else:
            avg[k] = states[0][k]
    return avg


@torch.no_grad()
def eval_last_only(model, loader, device):
    last_yA, last_yAprob = [], []
    last_yP, last_yPprob = [], []
    yR, yRp = [], []
    for batch in loader:
        feat = batch["feat"].to(device); player = batch["player"].to(device)
        Lb = batch["L"].to(device)
        yAb = batch["yA"]; yPb = batch["yP"]; yRb = batch["yR"]
        la, lp, lr = model(feat, player, Lb)
        la = la.float(); lp = lp.float()
        pa = F.softmax(la, dim=-1).cpu().numpy()
        pp = F.softmax(lp, dim=-1).cpu().numpy()
        L_np = Lb.cpu().numpy(); ya_np = yAb.numpy(); yp_np = yPb.numpy()
        for i in range(feat.size(0)):
            pos = max(0, L_np[i] - 1)
            if ya_np[i, pos] != -100:
                last_yA.append(ya_np[i, pos]); last_yAprob.append(pa[i, pos])
            if yp_np[i, pos] != -100:
                last_yP.append(yp_np[i, pos]); last_yPprob.append(pp[i, pos])
        yR.append(yRb.numpy()); yRp.append(torch.sigmoid(lr).cpu().numpy())
    yA = np.asarray(last_yA); yAp = np.asarray(last_yAprob)
    yP = np.asarray(last_yP); yPp = np.asarray(last_yPprob)
    yR = np.concatenate(yR); yRp = np.concatenate(yRp)
    f1A_r = macro_f1_safe(yA, yAp.argmax(1))
    f1P_r = macro_f1_safe(yP, yPp.argmax(1))
    bA, f1A_t = threshold_optimize_per_class(yAp, yA)
    bP, f1P_t = threshold_optimize_per_class(yPp, yP)
    auc = auc_safe(yR, yRp)
    return {"f1A_raw": f1A_r, "f1P_raw": f1P_r, "auc": auc,
            "f1A_tuned": f1A_t, "f1P_tuned": f1P_t,
            "Final_raw": final_score(f1A_r, f1P_r, auc),
            "Final_tuned": final_score(f1A_t, f1P_t, auc),
            "bias_action": bA, "bias_point": bP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--mode", choices=["uniform", "greedy"], default="greedy")
    ap.add_argument("--train", default="dataset/train.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    # Load all checkpoints
    states: List[Dict[str, torch.Tensor]] = []
    cfgs = []
    for c in args.ckpts:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        states.append(ck["model"])
        cfgs.append(ck["cfg"])
    spec = reload_spec(torch.load(args.ckpts[0], map_location="cpu", weights_only=False))

    # Honest val with end-marker dropped (seed=42 default for stable comparison)
    train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    rallies, yR, L = build_training_pairs(train_df, spec, drop_end_marker=True)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int)
    _, va_idx = train_test_split(idx, test_size=args.val_size, random_state=args.seed,
                                 stratify=strat)
    va_rallies = [rallies[i] for i in va_idx]
    maxlen = max(int(L[va_idx].max()) + 1, 16)
    ds = RallyDataset(va_rallies, yR[va_idx], L[va_idx], maxlen, has_label=True)
    loader = DataLoader(ds, batch_size=256, shuffle=False)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    base_cfg = cfgs[0]
    model = build_arch(base_cfg, spec).to(device)
    model.eval()

    # Per-ckpt baseline
    per_ckpt = []
    for i, s in enumerate(states):
        model.load_state_dict(s, strict=False)
        m = eval_last_only(model, loader, device)
        print(f"[ckpt {i}] {args.ckpts[i]}  Final_tuned={m['Final_tuned']:.4f}  "
              f"F1a={m['f1A_tuned']:.4f} F1p={m['f1P_tuned']:.4f} AUC={m['auc']:.4f}")
        per_ckpt.append(m)

    if args.mode == "uniform":
        soup = average_state_dicts(states)
        model.load_state_dict(soup, strict=False)
        m = eval_last_only(model, loader, device)
        print(f"[uniform-soup] Final_tuned={m['Final_tuned']:.4f}  "
              f"F1a={m['f1A_tuned']:.4f} F1p={m['f1P_tuned']:.4f} AUC={m['auc']:.4f}")
        torch.save({"model": soup, "cfg": base_cfg,
                    "spec_cat": spec.cat_features, "spec_player": spec.player_features,
                    "n_action": spec.n_action, "n_point": spec.n_point,
                    "action_classes": spec.action_classes.tolist(),
                    "point_classes": spec.point_classes.tolist(),
                    "vocab": {k: v.tolist() for k, v in spec.vocab.items()},
                    "maxlen": maxlen}, out / "soup.pt")
        np.save(out / "bias_action_lastonly.npy", m["bias_action"])
        np.save(out / "bias_point_lastonly.npy", m["bias_point"])
        return

    # Greedy: sort ckpts by Final_tuned desc, accept addition only if improves
    order = sorted(range(len(states)), key=lambda i: -per_ckpt[i]["Final_tuned"])
    soup_ids = [order[0]]
    soup_state = deepcopy(states[order[0]])
    best_metric = per_ckpt[order[0]]["Final_tuned"]
    print(f"[greedy] start with ckpt {order[0]} Final={best_metric:.4f}")
    for j in order[1:]:
        candidate_states = [states[i] for i in soup_ids + [j]]
        cand = average_state_dicts(candidate_states)
        model.load_state_dict(cand, strict=False)
        m = eval_last_only(model, loader, device)
        if m["Final_tuned"] > best_metric + 1e-5:
            soup_ids.append(j); soup_state = cand
            best_metric = m["Final_tuned"]
            print(f"[greedy] accept ckpt {j}: Final={best_metric:.4f}")
        else:
            print(f"[greedy] reject ckpt {j}: would give Final={m['Final_tuned']:.4f}")
    model.load_state_dict(soup_state, strict=False)
    m_final = eval_last_only(model, loader, device)
    print(f"[greedy-soup] {len(soup_ids)} ckpts -> "
          f"Final_tuned={m_final['Final_tuned']:.4f} F1a={m_final['f1A_tuned']:.4f} "
          f"F1p={m_final['f1P_tuned']:.4f} AUC={m_final['auc']:.4f}")
    torch.save({"model": soup_state, "cfg": base_cfg,
                "spec_cat": spec.cat_features, "spec_player": spec.player_features,
                "n_action": spec.n_action, "n_point": spec.n_point,
                "action_classes": spec.action_classes.tolist(),
                "point_classes": spec.point_classes.tolist(),
                "vocab": {k: v.tolist() for k, v in spec.vocab.items()},
                "maxlen": maxlen,
                "soup_ids": soup_ids,
                "soup_ckpts": [args.ckpts[i] for i in soup_ids]},
               out / "soup.pt")
    np.save(out / "bias_action_lastonly.npy", m_final["bias_action"])
    np.save(out / "bias_point_lastonly.npy", m_final["bias_point"])
    json.dump({"soup_ids": soup_ids,
               "Final_tuned": m_final["Final_tuned"],
               "per_ckpt": [{"path": args.ckpts[i],
                             "Final_tuned": per_ckpt[i]["Final_tuned"]} for i in range(len(states))]},
              open(out / "meta.json", "w"), indent=2)


if __name__ == "__main__":
    main()
