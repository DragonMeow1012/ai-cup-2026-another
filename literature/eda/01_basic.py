"""基本資料統計"""
import pandas as pd
import numpy as np
import json
import os

OUT_DIR = "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/literature/eda"
os.makedirs(OUT_DIR, exist_ok=True)

train = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/train.csv")
test  = pd.read_csv("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/dataset/test_new.csv")

print("=" * 70)
print("Train shape:", train.shape, "Test shape:", test.shape)
print("Train cols:", train.columns.tolist())
print("Test cols :", test.columns.tolist())
print("Train rallies:", train.rally_uid.nunique())
print("Test rallies :", test.rally_uid.nunique())
print()

# dtype / missing
print("--- Train dtypes ---")
print(train.dtypes)
print("--- Train NA per col ---")
print(train.isna().sum())
print("--- Test  NA per col ---")
print(test.isna().sum())

# value ranges
print()
print("--- Train describe (int cols) ---")
print(train.describe().T[['min','max','mean','std']])
print()
print("--- Test  describe ---")
print(test.describe().T[['min','max','mean','std']])

# 各 categorical 欄位的 unique 數
print()
cat_cols = ['sex','match','numberGame','strikeNumber','serverGetPoint',
            'gamePlayerId','gamePlayerOtherId','strikeId','handId',
            'strengthId','spinId','pointId','actionId','positionId']
print("--- Train unique counts ---")
for c in cat_cols:
    if c in train.columns:
        u = sorted(train[c].dropna().unique().tolist())
        print(f"  {c:20s} n_unique={len(u):4d}  values={u[:25]}{'...' if len(u)>25 else ''}")

print()
print("--- Test  unique counts ---")
for c in cat_cols:
    if c in test.columns:
        u = sorted(test[c].dropna().unique().tolist())
        print(f"  {c:20s} n_unique={len(u):4d}  values={u[:25]}{'...' if len(u)>25 else ''}")
