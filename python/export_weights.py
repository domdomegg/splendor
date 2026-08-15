"""Export a PPO checkpoint's policy weights as raw little-endian f32 for the
browser play UI (the JS forward pass reads them in this exact order).

Usage: .venv/bin/python python/export_weights.py [ckpt] [out.bin]
"""

import json
import sys

import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "python/ppo_mlp_h512.pt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "play/weights.bin"

ORDER = [
    "trunk.0.weight", "trunk.0.bias",
    "trunk.2.weight", "trunk.2.bias",
    "pi.weight", "pi.bias",
]

ckpt = torch.load(CKPT, weights_only=True)
sd = ckpt["state_dict"]
buf = b"".join(sd[k].numpy().astype("<f4").tobytes() for k in ORDER)
with open(OUT, "wb") as f:
    f.write(buf)
meta = {
    "obs_len": ckpt["obs_len"],
    "hidden": ckpt["hidden"],
    "num_actions": ckpt["num_actions"],
    "source": CKPT,
}
with open(OUT.replace(".bin", ".json"), "w") as f:
    json.dump(meta, f)
print(f"wrote {OUT} ({len(buf):,} bytes) from {CKPT} (hidden={ckpt['hidden']})")
