"""Assemble a Hugging Face model folder (LOCAL ONLY, nothing is uploaded) from a fine-tuned Timestral-28M checkpoint.

    python build_hf_release.py training/runs/ft_s0 hf_release/<model-name>

Copies config.json + model.safetensors, keeps Mistral's LICENSE (modified MIT: the attribution notice must travel with
derivatives, and its revenue restriction applies to derivatives too), writes README.md from card_template.md, and checks that the
folder loads and gives the same quantiles as the source checkpoint. Upload is a separate, explicit step the owner takes.
"""
import os
import shutil
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in ("config.json", "model.safetensors"):
    shutil.copy(os.path.join(src, f), os.path.join(dst, f))
if not os.path.exists(os.path.join(dst, "LICENSE")):
    sys.exit("LICENSE missing: copy mistralai/Timestral-28M's LICENSE into the folder first")
tpl = os.path.join(os.path.dirname(os.path.abspath(__file__)), "card_template.md")
shutil.copy(tpl, os.path.join(dst, "README.md"))

from timestral.loading import load_model  # noqa: E402

a, b = load_model(src), load_model(dst)
x = torch.randn(2, 128)
m = torch.ones(2, 128, dtype=torch.bool)
with torch.no_grad():
    qa = a.predict_block(x, m, torch.arange(2), 1)
    qb = b.predict_block(x, m, torch.arange(2), 1)
assert torch.allclose(qa, qb), "packaged folder does not reproduce the source checkpoint"
print("ok:", dst, sorted(os.listdir(dst)), f"{os.path.getsize(os.path.join(dst, 'model.safetensors')) / 1e6:.0f} MB")
