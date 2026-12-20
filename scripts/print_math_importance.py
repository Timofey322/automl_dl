from __future__ import annotations

import re

import nbformat as nbf

nb = nbf.read("notebooks/EDA.ipynb", as_version=4)

print("BUILD STREAM")
for output in nb.cells[37].outputs:
    if output.get("output_type") == "stream":
        print(output.get("text", ""))

print("TOP OVERALL")
html = nb.cells[41].outputs[1]["data"]["text/html"]
names = re.findall(r"row_heading[^>]*>([^<]+)</th>", html)
vals = re.findall(r'class="data row\d+ col0"[^>]*>([^<]+)</td>', html)
for name, val in list(zip(names, vals, strict=False))[:20]:
    print(f"  {name}: {val}")

print("FAMILY BEST (math-related highlighted if any)")
for output in nb.cells[41].outputs:
    html = output.get("data", {}).get("text/html", "")
    if "best_feature" in html:
        fams = re.findall(r"row_heading[^>]*>([^<]+)</th>", html)
        bests = re.findall(r'class="data row\d+ col1"[^>]*>([^<]+)</td>', html)
        imps = re.findall(r'class="data row\d+ col2"[^>]*>([^<]+)</td>', html)
        for fam, best, imp in zip(fams, bests, imps, strict=False):
            marker = " *" if fam in {
                "entropy",
                "cumulant",
                "jb",
                "pacf",
                "varratio",
                "fft",
                "hurst",
                "fractal",
                "ks",
                "mi",
                "copula",
                "hilbert",
            } else ""
            print(f"  {fam}: {best} ({imp}){marker}")
        break
