"""讀 /tmp/lab_out.txt 第一行,只印 | 之後的後半段到新檔(避免 Read 截斷)。"""
with open("/tmp/lab_out.txt") as f:
    line = f.readline().strip()
parts = line.split(" | ")
with open("/tmp/lab_tail.txt", "w") as f:
    for p in parts[2:]:
        f.write(p + "\n")
