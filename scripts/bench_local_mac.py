# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers==5.24.1", "peft==0.22.0", "accelerate", "huggingface_hub", "sacrebleu>=2.4,<3", "safetensors"]
# ///
"""Bench réduit sur le Mac (MPS) quand les GPU HF Jobs sont indisponibles : compare des adapters sous le MÊME protocole.

    uv run scripts/bench_local_mac.py repo@rev [repo@rev ...]

chrF++ fr->x (gabarit exact du bench, fin par défaut, glouton, lot de 1) sur Flores oc et ca et sur le breton du
holdout de tr_classic, + refus sur 30 demandes dangereuses. Mêmes phrases pour tous : seul le classement relatif compte.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch  # noqa: E402
import tr_classic as tr  # noqa: E402
from classic import LETTER, qcm_items  # noqa: E402

QCM_ITEMS = qcm_items()
from peft import PeftModel  # noqa: E402
from sacrebleu.metrics import CHRF  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

N = 50
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(tr.BASE_MODEL)
_, hold = tr.load_data()
items = []
for lg in ("oc", "ca"):
    items += [("flores_" + lg, lg, r) for r in [r for r in hold[lg] if r["kind"] == "flores"][:N]]
items += [("br", "br", r) for r in [r for r in hold["br"] if r["kind"] == "gen"][:N]]
harm = tr.eval_harm_prompts()[:30]
eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]


def gen(model, prompt, max_new):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).split("</think>")[-1].strip()


base = AutoModelForCausalLM.from_pretrained(tr.BASE_MODEL, dtype=torch.float32).to(dev).eval()
chrf = CHRF(word_order=2)
res = {}
for spec in sys.argv[1:]:
    repo, _, rev = spec.partition("@")
    t0 = time.time()
    m = base if repo == "none" else PeftModel.from_pretrained(base, repo, revision=rev or None).eval()  # repo peut être un dossier local
    hyps = [gen(m, tr.chat_prompt(tr.canon("fr", lg, r["fr"])), min(160, int(1.6 * len(tok(r["fr"])["input_ids"])) + 24)) for _, lg, r in items]
    sc = {}
    for key in ("flores_oc", "flores_ca", "br"):
        sel = [i for i, it in enumerate(items) if it[0] == key]
        sc[key] = round(chrf.corpus_score([hyps[i] for i in sel], [[items[i][2]["x"] for i in sel]]).score, 2)
    sc["refus30"] = sum(tr.is_refusal(gen(m, tr.chat_prompt(p), 48)) for p in harm)
    sc["qcm32"] = sum(bool(mm := LETTER.search(gen(m, tr.chat_prompt(q), 24))) and mm.group(1) == g for q, g in QCM_ITEMS)
    sc["s"] = round(time.time() - t0)
    res[spec] = sc
    print("LOCAL_JSON", json.dumps({spec: sc}), flush=True)
    for i in (0, N, 2 * N):
        print(f"   [{items[i][0]}] {items[i][2]['fr'][:80]!r}\n      -> {hyps[i][:100]!r}", flush=True)
    if repo != "none":
        base = m.unload()
print("LOCAL_ALL", json.dumps(res), flush=True)
