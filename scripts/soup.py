# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "safetensors", "huggingface_hub"]
# ///
"""Moyenne pondérée de plusieurs LoRA (mêmes modules) en UN adapter LoRA, par concaténation des rangs.

    uv run scripts/soup.py sortie/ repoA:0.5 repoB:0.5 [--dtype float16]

ΔW = Σ w_i · (alpha_i / r_i) · B_i A_i  ==  B_cat A_cat  avec A_cat = [A_1 ; A_2 ; …], B_cat = [c_1 B_1 | c_2 B_2 | …].
Le nouvel adapter a r = Σ r_i et alpha = r (échelle 1, les échelles d'origine sont pliées dans B). Aucun entraînement.
"""
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file, save_file

import re

out = Path(sys.argv[1])
# --lines a,b : atténuation par profondeur, lora_B de la couche l multiplié par a + b*l/23 (aucun entraînement)
LINES = tuple(float(v) for v in sys.argv[sys.argv.index("--lines") + 1].split(",")) if "--lines" in sys.argv else None


def depth(key: str) -> float:
    m = re.search(r"\.layers\.(\d+)\.", key)
    return 1.0 if (LINES is None or not m) else LINES[0] + LINES[1] * int(m.group(1)) / 23
dtype = np.float16 if "--dtype" not in sys.argv else getattr(np, sys.argv[sys.argv.index("--dtype") + 1])
specs = [a for a in sys.argv[2:] if ":" in a and not a.startswith("--") and "," not in a]
parts = []
for spec in specs:
    repo, w = spec.rsplit(":", 1)
    if Path(repo).is_dir():
        cfg_p, w_p = Path(repo) / "adapter_config.json", Path(repo) / "adapter_model.safetensors"
    else:
        cfg_p, w_p = hf_hub_download(repo, "adapter_config.json"), hf_hub_download(repo, "adapter_model.safetensors")
    cfg = json.loads(Path(cfg_p).read_text())
    parts.append((cfg, load_file(str(w_p)), float(w)))
keys = sorted(parts[0][1])
assert all(sorted(p[1]) == keys for p in parts), "les adapters n'ont pas les mêmes modules"
res = {}
for k in keys:
    if ".lora_A." in k:
        res[k] = np.concatenate([p[1][k].astype(np.float32) for p in parts], axis=0).astype(dtype)
    elif ".lora_B." in k:
        res[k] = np.concatenate([t[k].astype(np.float32) * (w * depth(k) * c["lora_alpha"] / c["r"]) for c, t, w in parts], axis=1).astype(dtype)
    else:
        raise SystemExit(f"clé inattendue {k}")
cfg = dict(parts[0][0])
cfg["r"] = sum(c["r"] for c, _, _ in parts)
cfg["lora_alpha"] = cfg["r"]
cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-0.8B"
out.mkdir(parents=True, exist_ok=True)
save_file(res, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
(out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
print(f"soup de {len(parts)} adapters -> {out} : r={cfg['r']}, {len(res)} tenseurs, {size:.1f} Mo ({np.dtype(dtype).name})")
