"""用 Python file.write() 寫乾淨狀態(繞過 shell stdout 的 tabnine 汙染)。"""
import os, glob, numpy as np

OUT = "/tmp/clean_result.txt"
lines = []
cache_dir = "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/experiments/oof_cache"
files = sorted(glob.glob(cache_dir + "/*"))
lines.append("cache files: " + repr([os.path.basename(f) for f in files]))
for f in files:
    sz = os.path.getsize(f)
    lines.append(f"  {os.path.basename(f)}: {sz} bytes")
    if f.endswith(".npz"):
        try:
            d = np.load(f)
            lines.append("    keys: " + repr(list(d.keys())))
            lines.append("    n rows: " + str(len(d["yA"])))
        except Exception as e:
            lines.append("    LOAD FAIL: " + repr(e))
# any running python build proc
procs = []
for pid in os.listdir("/proc"):
    if pid.isdigit():
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cl = fh.read().replace(b"\x00", b" ").decode("utf-8", "ignore")
            if "experiment" in cl and "build" in cl:
                procs.append(f"{pid}: {cl.strip()}")
        except Exception:
            pass
lines.append("running build procs: " + (repr(procs) if procs else "NONE"))

with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
