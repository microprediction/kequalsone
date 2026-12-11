"""Keep only non-Warp rows of a canonical predictions CSV (backup at <csv>.bak_prefix32)."""
import csv
import shutil
import sys

p = sys.argv[1]
shutil.copy(p, p + ".bak_prefix32")
rows = list(csv.reader(open(p + ".bak_prefix32")))
keep = [rows[0]] + [r for r in rows[1:] if not r[2].startswith("Warp-")]
with open(p, "w", newline="") as fh:
    csv.writer(fh).writerows(keep)
print(p, "kept", len(keep) - 1, "of", len(rows) - 1)
