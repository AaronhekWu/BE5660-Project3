"""Reorder the thebibliography entries of main.tex by first citation and check the keys.

PNAS numbers references in order of first appearance. This script rewrites the
\\bibitem list in that order and fails if a key is cited but undefined or defined
but never cited.  python analysis/order_refs.py
"""
import re
import sys
from pathlib import Path

tex = Path(__file__).resolve().parents[1] / "main.tex"
s = tex.read_text(encoding="utf-8")
head, rest = s.split("\\begin{thebibliography}", 1)
bib, tail = rest.split("\\end{thebibliography}", 1)
opening, body = bib.split("\n", 1)
items = re.findall(r"(\\bibitem\{([^}]+)\}.*?)(?=\n\\bibitem\{|\s*$)", body, flags=re.S)
entries = {key: text.strip() for text, key in items}
order = []
for group in re.findall(r"\\cite\{([^}]+)\}", head):
    for key in (k.strip() for k in group.split(",")):
        if key not in order:
            order.append(key)
missing = [k for k in order if k not in entries]
unused = [k for k in entries if k not in order]
if missing or unused:
    sys.exit(f"undefined: {missing}\nuncited: {unused}")
new = head + "\\begin{thebibliography}" + opening + "\n" + "\n".join(entries[k] for k in order) + "\n\\end{thebibliography}" + tail
tex.write_text(new, encoding="utf-8")
print(f"{len(order)} references ordered by first citation")
