from __future__ import annotations

import re
from collections import defaultdict

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)

h = nb.cells[40].outputs[1]["data"]["text/html"]
names = re.findall(r"row_heading[^>]*>([^<]+)</th>", h)
vals = re.findall(r'class="data row\d+ col0"[^>]*>([^<]+)</td>', h)
print("TOP OVERALL")
for name, val in list(zip(names, vals, strict=False))[:15]:
    print(f"  {name}: {val}")

for output in nb.cells[40].outputs:
    html = output.get("data", {}).get("text/html", "")
    if html and "best_feature" in html:
        fams = re.findall(r"row_heading[^>]*>([^<]+)</th>", html)
        bests = re.findall(r'class="data row\d+ col1"[^>]*>([^<]+)</td>', html)
        imps = re.findall(r'class="data row\d+ col2"[^>]*>([^<]+)</td>', html)
        print("FAMILY BEST")
        for fam, best, imp in list(zip(fams, bests, imps, strict=False))[:12]:
            print(f"  {fam}: {best} ({imp})")
        break

compare_html = None
for output in nb.cells[41].outputs:
    html = output.get("data", {}).get("text/html", "")
    if "balanced_accuracy" in html:
        compare_html = html
        break
if compare_html:
    rows = re.findall(r"row_heading[^>]*>([^<]+)</th>", compare_html)
    data = re.findall(r'class="data row(\d+) col(\d+)"[^>]*>([^<]+)</td>', compare_html)
    grid: dict[int, dict[int, str]] = defaultdict(dict)
    for row, col, value in data:
        grid[int(row)][int(col)] = value
    print("COMPARE")
    for i, name in enumerate(rows):
        print(name, grid.get(i))
