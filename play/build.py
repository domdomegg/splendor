"""Assemble the self-contained play page: WASM engine + policy weights + UI
inlined into a single index.html that works from file:// or any static host.

Prereqs:
  wasm-pack build crates/splendor-wasm --target no-modules --release
  .venv/bin/python python/export_weights.py [ckpt] play/weights.bin

Usage: python3 play/build.py
"""

import base64
import json
import pathlib

root = pathlib.Path(__file__).resolve().parents[1]
play = root / "play"
pkg = root / "crates/splendor-wasm/pkg"

glue = (pkg / "splendor_wasm.js").read_text()
wasm_b64 = base64.b64encode((pkg / "splendor_wasm_bg.wasm").read_bytes()).decode()
weights_b64 = base64.b64encode((play / "weights.bin").read_bytes()).decode()
meta = json.loads((play / "weights.json").read_text())

html = (play / "template.html").read_text()
html = html.replace("/*__GLUE__*/", glue)
html = html.replace("__WASM_B64__", wasm_b64)
html = html.replace("__WEIGHTS_B64__", weights_b64)
html = html.replace("__META_JSON__", json.dumps(meta))

out = play / "index.html"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, model: {meta['source']})")

# Variant for hosts that provide their own document skeleton (e.g. Claude
# artifacts): same content with the outer document tags stripped.
artifact = html
for tag in ['<!doctype html>', '<html lang="en">', "<head>", "</head>", "<body>", "</body>", "</html>"]:
    artifact = artifact.replace(tag, "", 1)
(play / "artifact.html").write_text(artifact.strip() + "\n")
print(f"wrote {play / 'artifact.html'}")
