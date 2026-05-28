"""Generic training loop for stroke prediction models.

Usage
-----
python -m src.train --config configs/transformer_v0.yaml [--subsample 0.01 ...]

The config drives: data paths, model hparams, loss choices, optimisation, and W&B settings.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .data import (DEFAULT_FEATURES, PLAYER_FEATURES, FeatureSpec, RallyDataset,
                   build_test_rallies, build_training_pairs, compute_length_distribution,
                   load_csvs)
from .evaluate import auc_safe, final_score, macro_f1_safe, threshold_optimize_per_class
from .losses import (FocalCE, LogitAdjustedCE, PolyLoss, SoftMacroF1Loss,
                     UncertaintyMTL, class_balanced_weights, inv_freq_weights)
from .models import StrokeBiLSTM, StrokeTransformer
from .utils import pick_gpu, set_seed, setup_wandb


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def make_loss(name: str, counts: np.ndarray, num_classes: int, kwargs: dict):
    name = name.lower()
    if name == "ce":
        w = inv_freq_weights(counts) if kwargs.get("balanced", True) else None
        return nn.CrossEntropyLoss(ignore_index=-100, weight=w,
                                   label_smoothing=kwargs.get("label_smoothing", 0.0))
    if name == "focal":
        w = class_balanced_weights(counts, beta=kwargs.get("beta", 0.999))
        return FocalCE(weight=w, gamma=kwargs.get("gamma", 1.5),
                       label_smoothing=kwargs.get("label_smoothing", 0.0))
    if name == "logit_adj":
        return LogitAdjustedCE(class_counts=counts, tau=kwargs.get("tau", 1.0))
    if name == "poly":
        w = inv_freq_weights(counts) if kwargs.get("balanced", True) else None
        return PolyLoss(weight=w, epsilon=kwargs.get("epsilon", 1.0))
    if name == "soft_f1":
        return SoftMacroF1Loss(num_classes=num_classes)
    raise ValueError(f"unknown loss {name}")


def build_model(cfg: Dict[str, Any], spec: FeatureSpec, device) -> nn.Module:
    vocab_sizes = [spec.vocab_size(c) for c in spec.cat_features]
    player_vocab_sizes = [spec.vocab_size(c) for c in spec.player_features]
    arch = cfg["model"]["arch"]
    if arch == "stroke_transformer":
        m = StrokeTransformer(
            vocab_sizes=vocab_sizes, player_vocab_sizes=player_vocab_sizes,
            n_action=spec.n_action, n_point=spec.n_point,
            **{k: v for k, v in cfg["model"].items() if k != "arch"},
        )
    elif arch == "stroke_bilstm":
        m = StrokeBiLSTM(
            vocab_sizes=vocab_sizes, player_vocab_sizes=player_vocab_sizes,
            n_action=spec.n_action, n_point=spec.n_point,
            **{k: v for k, v in cfg["model"].items() if k != "arch"},
        )
    else:
        raise ValueError(arch)
    return m.to(device)


def run_epoch(model, loader, opt, sched, losses, mtl, weights, device, train: bool,
              clip: float = 1.0, scaler=None):
    model.train(train)
    total = 0.0
    nb = 0
    allA, allAp, allAprob = [], [], []
    allP, allPp, allPprob = [], [], []
    allR, allRp = [], []
    for batch in loader:
        feat = batch["feat"].to(device, non_blocking=True)
        player = batch["player"].to(device, non_blocking=True)
        L = batch["L"].to(device, non_blocking=True)
        yA = batch["yA"].to(device, non_blocking=True)
        yP = batch["yP"].to(device, non_blocking=True)
        yR = batch["yR"].to(device, non_blocking=True)

        if train:
            opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler is not None):
            la, lp, lr = model(feat, player, L)
            la_flat = la.reshape(-1, la.size(-1))
            lp_flat = lp.reshape(-1, lp.size(-1))
            yA_flat = yA.reshape(-1)
            yP_flat = yP.reshape(-1)
            l_a = losses["action"](la_flat, yA_flat)
            l_p = losses["point"](lp_flat, yP_flat)
            l_r = losses["rally"](lr, yR)
            if mtl is not None:
                loss = mtl([l_a, l_p, l_r])
            else:
                loss = weights[0] * l_a + weights[1] * l_p + weights[2] * l_r

        if train:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
            if sched is not None:
                sched.step()

        total += float(loss.detach().cpu()) * feat.size(0)
        nb += feat.size(0)

        with torch.no_grad():
            mA = (yA_flat != -100)
            mP = (yP_flat != -100)
            yA_np = yA_flat[mA].detach().cpu().numpy()
            yP_np = yP_flat[mP].detach().cpu().numpy()
            la_p = torch.softmax(la_flat[mA].float(), dim=-1).detach().cpu().numpy()
            lp_p = torch.softmax(lp_flat[mP].float(), dim=-1).detach().cpu().numpy()
            allA.append(yA_np); allAp.append(la_p.argmax(-1)); allAprob.append(la_p)
            allP.append(yP_np); allPp.append(lp_p.argmax(-1)); allPprob.append(lp_p)
            allR.append(yR.detach().cpu().numpy())
            allRp.append(torch.sigmoid(lr).detach().cpu().numpy())

    yA = np.concatenate(allA) if allA else np.array([])
    yAp = np.concatenate(allAp) if allAp else np.array([])
    yAprob = np.concatenate(allAprob, axis=0) if allAprob else np.zeros((0, 1))
    yP = np.concatenate(allP) if allP else np.array([])
    yPp = np.concatenate(allPp) if allPp else np.array([])
    yPprob = np.concatenate(allPprob, axis=0) if allPprob else np.zeros((0, 1))
    yR = np.concatenate(allR) if allR else np.array([])
    yRp = np.concatenate(allRp) if allRp else np.array([])

    metrics = {
        "loss": total / max(nb, 1),
        "F1_action": macro_f1_safe(yA, yAp),
        "F1_point":  macro_f1_safe(yP, yPp),
        "AUC":       auc_safe(yR, yRp),
    }
    metrics["Final"] = final_score(metrics["F1_action"], metrics["F1_point"], metrics["AUC"])
    arrays = dict(yA=yA, yAp=yAp, yAprob=yAprob, yP=yP, yPp=yPp, yPprob=yPprob,
                  yR=yR, yRp=yRp)
    return metrics, arrays


def make_loaders(cfg, train_df, spec, seed):
    rallies, yR, L = build_training_pairs(
        train_df, spec,
        drop_end_marker=cfg["data"].get("drop_end_marker", True),
    )
    # Decouple the train/val split seed from the trainer seed so that multi-seed
    # ensembles can be honestly evaluated on a single shared val set.
    split_seed = cfg["data"].get("val_split_seed", 42)
    # K-fold support: if `data.fold_idx` and `data.n_folds` are given, use a
    # stratified k-fold split instead of the single train/val split. The val set is
    # the i-th fold; train is the rest. All k models share the same fold scheme so
    # OOF predictions concatenated across folds cover the full train with no leakage.
    fold_idx = cfg["data"].get("fold_idx", None)
    n_folds = cfg["data"].get("n_folds", None)
    if cfg["data"].get("maxlen", "auto") == "auto":
        maxlen = int(max(8, np.percentile(L, 99)))
    else:
        maxlen = int(cfg["data"]["maxlen"])
    maxlen = max(maxlen, 8)
    idx = np.arange(len(rallies))
    strat = (yR > 0.5).astype(int) if cfg["data"].get("stratify_serve", True) else None
    if fold_idx is not None and n_folds is not None:
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=int(n_folds), shuffle=True, random_state=split_seed)
        folds = list(skf.split(idx, strat))
        tr_idx, va_idx = folds[int(fold_idx)]
        print(f"[cv] fold {fold_idx}/{n_folds}: train_n={len(tr_idx)} val_n={len(va_idx)}")
    else:
        tr_idx, va_idx = train_test_split(idx, test_size=cfg["data"].get("val_size", 0.10),
                                          random_state=split_seed, stratify=strat)
    tr_rallies = [rallies[i] for i in tr_idx]
    va_rallies = [rallies[i] for i in va_idx]
    length_aug_prob = float(cfg["data"].get("length_aug_prob", 0.0))
    length_dist = None
    if length_aug_prob > 0:
        length_dist = compute_length_distribution(cfg["data"]["test_path"], max_len=maxlen)
        print(f"[length-aug] p={length_aug_prob} test-dist preview: "
              f"{[(k+1, float(p)) for k, p in enumerate(length_dist[:6])]}")
    ds_tr = RallyDataset(tr_rallies, yR[tr_idx], L[tr_idx], maxlen, has_label=True,
                         length_dist=length_dist, length_aug_prob=length_aug_prob,
                         length_aug_rng_seed=seed)
    ds_va = RallyDataset(va_rallies, yR[va_idx], L[va_idx], maxlen, has_label=True)
    bs = cfg["data"].get("batch_size", 128)
    nw = cfg["data"].get("num_workers", 2)
    pin = cfg["data"].get("pin_memory", True)
    tr_loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=nw,
                           pin_memory=pin, drop_last=False)
    va_loader = DataLoader(ds_va, batch_size=bs * 2, shuffle=False, num_workers=nw,
                           pin_memory=pin)
    # Class counts (on the train split only, on the SHIFTED labels).
    yA_all = np.concatenate([r["yA"] for r in tr_rallies])
    yP_all = np.concatenate([r["yP"] for r in tr_rallies])
    act_counts = np.bincount(yA_all[yA_all != -100], minlength=spec.n_action)
    pt_counts = np.bincount(yP_all[yP_all != -100], minlength=spec.n_point)
    return tr_loader, va_loader, maxlen, act_counts, pt_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsample", type=float, default=None,
                    help="Override data.subsample (fraction of rallies)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="Smoke-test mode: 1% subsample, 2 epochs, tiny model overrides.")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--fold_idx", type=int, default=None,
                    help="Override data.fold_idx for K-fold CV")
    ap.add_argument("--n_folds", type=int, default=None,
                    help="Override data.n_folds for K-fold CV")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.smoke:
        cfg.setdefault("data", {})["subsample"] = 0.01
        cfg.setdefault("optim", {})["epochs"] = 2
        if cfg["model"].get("arch") == "stroke_transformer":
            cfg["model"]["num_layers"] = min(cfg["model"].get("num_layers", 4), 2)
            cfg["model"]["d_model"] = min(cfg["model"].get("d_model", 192), 96)
            cfg["model"]["dim_ff"] = min(cfg["model"].get("dim_ff", 512), 256)
        elif cfg["model"].get("arch") == "stroke_bilstm":
            cfg["model"]["num_layers"] = min(cfg["model"].get("num_layers", 2), 1)
            cfg["model"]["hidden"] = min(cfg["model"].get("hidden", 192), 64)
    if args.subsample is not None:
        cfg["data"]["subsample"] = args.subsample
    if args.epochs is not None:
        cfg["optim"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.fold_idx is not None:
        cfg.setdefault("data", {})["fold_idx"] = args.fold_idx
    if args.n_folds is not None:
        cfg.setdefault("data", {})["n_folds"] = args.n_folds

    seed = cfg.get("seed", 42)
    set_seed(seed)

    gpu = pick_gpu(reserve=1)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[device] using {device}")

    train_df, test_df = load_csvs(cfg["data"]["train_path"], cfg["data"]["test_path"],
                                  subsample=cfg["data"].get("subsample", 1.0), seed=seed)
    spec = FeatureSpec(
        cat_features=cfg["data"].get("cat_features", DEFAULT_FEATURES),
        player_features=cfg["data"].get("player_features", PLAYER_FEATURES),
    ).fit(train_df)
    tr_loader, va_loader, maxlen, act_counts, pt_counts = make_loaders(cfg, train_df, spec, seed)
    print(f"[data] N_train={len(tr_loader.dataset)}  N_val={len(va_loader.dataset)}  maxlen={maxlen}")

    cfg["model"]["max_len"] = max(cfg["model"].get("max_len", 64), maxlen)
    model = build_model(cfg, spec, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {cfg['model']['arch']} #params={n_params/1e6:.2f}M")

    L_action = make_loss(cfg["loss"]["action"]["name"], act_counts, spec.n_action,
                         cfg["loss"]["action"].get("kwargs", {})).to(device)
    L_point = make_loss(cfg["loss"]["point"]["name"], pt_counts, spec.n_point,
                        cfg["loss"]["point"].get("kwargs", {})).to(device)
    L_rally = nn.BCEWithLogitsLoss()

    use_mtl = cfg["loss"].get("mtl", "fixed") == "uncertainty"
    mtl = UncertaintyMTL(3).to(device) if use_mtl else None
    weights = cfg["loss"].get("weights", [0.4, 0.4, 0.2])

    params = list(model.parameters()) + (list(mtl.parameters()) if mtl else [])
    opt_cfg = cfg["optim"]
    opt = torch.optim.AdamW(params, lr=opt_cfg["lr"], weight_decay=opt_cfg.get("weight_decay", 0.01),
                            betas=opt_cfg.get("betas", (0.9, 0.95)))
    epochs = opt_cfg["epochs"]
    total_steps = max(1, epochs * len(tr_loader))
    warmup = int(opt_cfg.get("warmup_ratio", 0.05) * total_steps)
    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda) if opt_cfg.get("scheduler", "cosine") == "cosine" else None
    scaler = torch.amp.GradScaler("cuda") if opt_cfg.get("amp", True) else None

    use_wandb = (not args.no_wandb) and cfg.get("wandb", {}).get("enabled", True)
    run = None
    if use_wandb:
        try:
            run = setup_wandb(
                project=cfg["wandb"].get("project", f"{Path(os.getcwd()).name}_plan_v1"),
                run_name=cfg["wandb"].get("run_name", "stroke_tx"),
                group=cfg["wandb"].get("group", None),
                tags=cfg["wandb"].get("tags", []),
                config=cfg,
            )
        except Exception as e:
            print(f"[wandb] init failed -> disable. ({e})")
            use_wandb = False

    out_dir = Path(args.out_dir or cfg.get("out_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_metric = -1.0
    best_arrays = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tr_m, _ = run_epoch(model, tr_loader, opt, sched,
                            {"action": L_action, "point": L_point, "rally": L_rally},
                            mtl, weights, device, train=True,
                            clip=opt_cfg.get("clip", 1.0), scaler=scaler)
        va_m, va_a = run_epoch(model, va_loader, None, None,
                               {"action": L_action, "point": L_point, "rally": L_rally},
                               mtl, weights, device, train=False, scaler=scaler)
        elapsed = time.time() - t0
        print(f"[ep {ep:03d}] tr_loss={tr_m['loss']:.4f} va_loss={va_m['loss']:.4f} "
              f"F1a={va_m['F1_action']:.4f} F1p={va_m['F1_point']:.4f} AUC={va_m['AUC']:.4f} "
              f"Final={va_m['Final']:.4f}  ({elapsed:.0f}s)")
        if use_wandb:
            import wandb
            wandb.log({**{f"train/{k}": v for k, v in tr_m.items()},
                       **{f"test/{k}": v for k, v in va_m.items()}, "epoch": ep})
        if va_m["Final"] > best_metric:
            best_metric = va_m["Final"]
            best_arrays = va_a
            torch.save({"model": model.state_dict(),
                        "cfg": cfg,
                        "spec_cat": spec.cat_features,
                        "spec_player": spec.player_features,
                        "n_action": spec.n_action,
                        "n_point": spec.n_point,
                        "action_classes": spec.action_classes.tolist(),
                        "point_classes": spec.point_classes.tolist(),
                        "vocab": {k: v.tolist() for k, v in spec.vocab.items()},
                        "maxlen": maxlen}, best_path)

    # Post-hoc per-class threshold optimisation on best epoch's val outputs.
    if best_arrays is not None and len(best_arrays["yA"]) > 0:
        biasA, f1A_tuned = threshold_optimize_per_class(best_arrays["yAprob"], best_arrays["yA"])
        biasP, f1P_tuned = threshold_optimize_per_class(best_arrays["yPprob"], best_arrays["yP"])
        tuned_final = final_score(f1A_tuned, f1P_tuned, auc_safe(best_arrays["yR"], best_arrays["yRp"]))
        print(f"[tuned] F1a={f1A_tuned:.4f} F1p={f1P_tuned:.4f} Final={tuned_final:.4f}")
        np.save(out_dir / "bias_action.npy", biasA)
        np.save(out_dir / "bias_point.npy", biasP)
        if use_wandb:
            import wandb
            wandb.run.summary["metric/Final_best_raw"] = best_metric
            wandb.run.summary["metric/Final_best_tuned"] = tuned_final
            wandb.run.summary["metric/F1_action_tuned"] = f1A_tuned
            wandb.run.summary["metric/F1_point_tuned"] = f1P_tuned

    print(f"[done] best Final = {best_metric:.4f}")
    if run is not None:
        import wandb; wandb.finish()
    return best_metric


if __name__ == "__main__":
    main()
