with open("web/app.js", "r", encoding="utf-8") as f:
    text = f.read()

lines = text.splitlines()
total = 0
for i, line in enumerate(lines, 1):
    bt_count = 0
    idx = 0
    while idx < len(line):
        if line[idx] == "`":
            if idx == 0 or line[idx - 1] != "\\":
                bt_count += 1
        idx += 1
    if bt_count > 0:
        total += bt_count
        clean_str = line.strip()[:60].encode("ascii", "replace").decode("ascii")
        print(f"Line {i:3d} (Count {bt_count}, Total {total}): {clean_str}")

print(f"\nTotal unescaped backticks: {total} (Even: {total % 2 == 0})")
