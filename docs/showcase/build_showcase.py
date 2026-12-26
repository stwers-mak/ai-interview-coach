from __future__ import annotations

import base64
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
template = (ROOT / "template.html").read_text(encoding="utf-8")
used: list[str] = []


def inline(match: re.Match[str]) -> str:
    name = match.group(1)
    path = ASSETS / name
    if not path.is_file():
        raise FileNotFoundError(path)
    used.append(name)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'src="data:image/jpeg;base64,{encoded}"'


html = re.sub(r'src="assets/([^"]+\.jpg)"', inline, template)
if "assets/" in html:
    raise RuntimeError("Found unresolved local asset reference")
out = ROOT / "index.html"
out.write_text(html, encoding="utf-8", newline="\n")
print(f"built {out}")
print(f"assets={len(used)} unique={len(set(used))} bytes={out.stat().st_size}")
