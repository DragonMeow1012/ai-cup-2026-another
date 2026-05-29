"""
官方 baseline 校準器
====================
忠實複刻 `baseline code.py` 的 MultiTaskLSTM(11 特徵、含結束標記當 label、emb16/hidden128/1層),
但把「預測對象」從 test_new.csv 換成『以 match 為單位 hold out + 截斷成 test-like prefix』的本地評估集,
用官方 metric 算 Final。

目的:驗收 honesteval —— baseline 在此 eval 的 Final 必須 ≈ 0.29(LB 實測)。
若 ≈0.29 → eval 可信;否則調整 eval 協定直到對齊。

用法:
  python -m src.run_baseline --folds 5 --epochs 3
  python -m src.run_baseline --single --epochs 3            # 單 fold 快速檢查
  python -m src.run_baseline --folds 5 --drop_end_marker    # 優化#1
"""
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src import honesteval as H

FEATURES = ["sex", "handId", "strengthId", "spinId", "pointId", "actionId",
            "positionId", "strikeId", "scoreSelf", "scoreOther", "strikeNumber"]
PAD = 0


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class RallyDS(Dataset):
    def __init__(self, X, yA, yP, yR, L):
        self.X = torch.tensor(X, dtype=torch.long)
        self.yA = torch.tensor(yA, dtype=torch.long)
        self.yP = torch.tensor(yP, dtype=torch.long)
        self.yR = torch.tensor(yR, dtype=torch.float32)
        self.L = torch.tensor(L, dtype=torch.long)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.yA[i], self.yP[i], self.yR[i], self.L[i]


class MultiTaskLSTM(nn.Module):
    def __init__(self, ntok, n_act, n_pt, emb=16, hidden=128, layers=1, drop=0.2):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n + 1, emb, padding_idx=PAD) for n in ntok])
        self.lstm = nn.LSTM(len(ntok) * emb, hidden, num_layers=layers, batch_first=True,
                            dropout=drop if layers > 1 else 0.0, bidirectional=False)
        self.drop = nn.Dropout(drop)
        self.act_head = nn.Linear(hidden, n_act)
        self.pt_head = nn.Linear(hidden, n_pt)
        self.rly_head = nn.Linear(hidden, 1)
    def forward(self, X, lengths):
        es = [emb(X[:, :, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(es, dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.lstm(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=X.size(1))
        o = self.drop(o)
        mask = (X[:, :, 0] != PAD).float().unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = (o * mask).sum(dim=1) / denom
        return self.act_head(o), self.pt_head(o), self.rly_head(pooled).squeeze(1)


def pad2d(a, m):
    out = np.full((m, a.shape[1]), PAD, dtype=np.int64); out[:len(a)] = a; return out
def pad1d(a, m):
    out = np.full((m,), -1, dtype=np.int64); out[:len(a)] = a; return out


def run_fold(train_df, eval_set, epochs=3, batch=64, lr=1e-3, device="cuda", seed=42):
    """忠實複刻 baseline 訓練流程(input = rally[:-1], label = rally[1:])。
    train_df 可含或不含結束標記(由呼叫端決定 = 優化#1 toggle)。"""
    set_seed(seed)
    cats = {c: pd.Categorical(train_df[c]).categories for c in FEATURES}

    def encode(df):
        outs = []
        for col in FEATURES:
            codes = pd.Categorical(df[col], categories=cats[col]).codes + 1
            outs.append(np.asarray(codes, dtype=np.int64))
        return np.stack(outs, axis=1)

    Xl, yAl, yPl, yRl, Ll = [], [], [], [], []
    for _, g in train_df.groupby("rally_uid"):
        g = g.sort_values("strikeNumber")
        if len(g) < 2:
            continue
        X = encode(g)[:-1]
        yAl.append(g["actionId"].values[1:].astype(np.int64))
        yPl.append(g["pointId"].values[1:].astype(np.int64))
        Xl.append(X); yRl.append(int(g["serverGetPoint"].iloc[0])); Ll.append(len(X))

    MAXLEN = max(Ll)
    X_all = np.stack([pad2d(s, MAXLEN) for s in Xl])
    yA_all = np.stack([pad1d(s, MAXLEN) for s in yAl])
    yP_all = np.stack([pad1d(s, MAXLEN) for s in yPl])
    yR_all = np.array(yRl, dtype=np.float32)
    L_all = np.array(Ll, dtype=np.int64)

    act_classes = np.sort(train_df["actionId"].unique()); n_act = len(act_classes)
    pt_classes = np.sort(train_df["pointId"].unique()); n_pt = len(pt_classes)
    a2i = {v: i for i, v in enumerate(act_classes)}
    p2i = {v: i for i, v in enumerate(pt_classes)}
    yA_all = np.vectorize(lambda v: a2i.get(v, -1))(yA_all)
    yP_all = np.vectorize(lambda v: p2i.get(v, -1))(yP_all)

    act_counts = np.bincount(yA_all[yA_all != -1].ravel(), minlength=n_act) + 1
    pt_counts = np.bincount(yP_all[yP_all != -1].ravel(), minlength=n_pt) + 1
    act_w = torch.tensor(1.0 / act_counts, dtype=torch.float32); act_w = act_w * (n_act / act_w.sum())
    pt_w = torch.tensor(1.0 / pt_counts, dtype=torch.float32); pt_w = pt_w * (n_pt / pt_w.sum())

    ds = RallyDS(X_all, yA_all, yP_all, yR_all, L_all)
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    ntok = [len(cats[c]) + 1 for c in FEATURES]
    model = MultiTaskLSTM(ntok, n_act, n_pt).to(device)
    ce_a = nn.CrossEntropyLoss(ignore_index=-1, weight=act_w.to(device))
    ce_p = nn.CrossEntropyLoss(ignore_index=-1, weight=pt_w.to(device))
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for Xb, yAb, yPb, yRb, Lb in loader:
            Xb, yAb, yPb, yRb, Lb = [t.to(device) for t in (Xb, yAb, yPb, yRb, Lb)]
            opt.zero_grad()
            la, lp, lr_ = model(Xb, Lb)
            loss = (0.4 * ce_a(la.view(-1, la.size(-1)), yAb.view(-1)) +
                    0.4 * ce_p(lp.view(-1, lp.size(-1)), yPb.view(-1)) +
                    0.2 * bce(lr_, yRb))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

    # ---- 在 eval prefix 上推論(每 rally 取最後位置 = 預測下一拍)----
    model.eval()
    pa, pp, ss, paP, ppP = [], [], [], [], []
    sm = nn.Softmax(dim=-1)
    with torch.no_grad():
        for prefix in eval_set["prefixes"]:
            Xg = encode(prefix)
            Xp = pad2d(Xg, MAXLEN)
            X_t = torch.tensor(Xp[None, ...], dtype=torch.long, device=device)
            T = len(Xg)
            L_t = torch.tensor([max(1, T)], dtype=torch.long, device=device)
            la, lp, lr_ = model(X_t, L_t)
            last = T - 1
            pa.append(int(act_classes[int(la[0, last].argmax())]))
            pp.append(int(pt_classes[int(lp[0, last].argmax())]))
            ss.append(float(torch.sigmoid(lr_).item()))
            paP.append(sm(la[0, last]).cpu().numpy())
            ppP.append(sm(lp[0, last]).cpu().numpy())
    return (np.array(pa), np.array(pp), np.array(ss),
            np.array(paP), np.array(ppP), act_classes, pt_classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop_end_marker", action="store_true",
                    help="優化#1:訓練時剝除結束標記(actionId=0&pointId=0)垃圾 label")
    ap.add_argument("--no_terminal_target", action="store_true",
                    help="eval 不把結束拍當預測標的(舊版行為,對照用)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_raw, te_raw = H.load_data()
    ks, probs = H.test_prefix_pmf(te_raw)
    tr_real = H.strip_end_marker(tr_raw)  # 訓練 toggle 用

    train_src = tr_real if args.drop_end_marker else tr_raw
    incl_term = not args.no_terminal_target
    print(f"[cfg] drop_end_marker={args.drop_end_marker} include_terminal_target={incl_term} "
          f"epochs={args.epochs} device={device}")

    folds = H.match_folds(tr_raw, n_splits=args.folds, seed=args.seed)
    if args.single:
        folds = folds[:1]

    results = []
    for fi, (tr_m, ho_m) in enumerate(folds):
        train_df = train_src[train_src["match"].isin(tr_m)]      # 訓練集(含/不含結束標記)
        holdout_full = tr_raw[tr_raw["match"].isin(ho_m)]        # 評估用完整 rally(含結束拍)
        eval_set = H.build_eval_set(holdout_full, ks, probs, seed=args.seed + fi,
                                    include_terminal_target=incl_term)
        pa, pp, ss, _, _, _, _ = run_fold(train_df, eval_set, epochs=args.epochs, device=device, seed=args.seed)
        m = H.official_metric(eval_set["y_action"], pa, eval_set["y_point"], pp,
                              eval_set["y_sgp"], ss)
        results.append(m)
        term_frac = eval_set["is_terminal"].mean() if len(eval_set["is_terminal"]) else 0.0
        print(f"[fold {fi}] n={m['n']} term={term_frac:.2f} F1a={m['F1_action']:.4f} "
              f"F1p={m['F1_point']:.4f} AUC={m['AUC']:.4f} Final={m['Final']:.4f}")

    arr = {k: np.array([r[k] for r in results]) for k in ["F1_action", "F1_point", "AUC", "Final"]}
    print("\n=== honest-eval 結果 ===")
    for k in ["F1_action", "F1_point", "AUC", "Final"]:
        print(f"{k:10s}: {arr[k].mean():.4f} +/- {arr[k].std():.4f}")
    print(f"\n錨點: LB baseline = 0.29 | 本地估計 Final = {arr['Final'].mean():.4f}")


if __name__ == "__main__":
    main()
