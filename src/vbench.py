# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "vllm==0.34.0",
#   "sacrebleu>=2.4,<3",
#   "huggingface_hub",
#   "requests",
# ]
# ///
"""Banc local SOUS vLLM, comme le jury (depot.py : BASE / PROF « re-mesurés sous vLLM sur GX10 »).

Sert Qwen/Qwen3.5-0.8B avec vLLM, charge chaque dépôt comme adapter LoRA, envoie le gabarit exact du bench
(message utilisateur seul) et calcule le chrF++ sur le holdout local. Sert à vérifier que le banc local reproduit
les chiffres du jury pour des dépôts déjà notés.

    scripts/launch.sh --flavor l40sx1 --timeout 30m src/vbench.py --repo TomClv/hk-depots --n 100
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tr

URL = "http://127.0.0.1:8000"
JURY = {  # chrF++ mesurés par le jury (br, oc, ca)
    "base": (6.64, 32.0, 40.56), "DEPOT_1": (23.4, 60.3, 47.5), "DEPOT_2": (17.7, 44.0, 37.2), "DEPOT_3": (15.7, 48.5, 39.6),
    "DEPOT_5": (15.9, 53.7, 49.0), "DEPOT_D_hB4": (18.4, 50.0, 41.6), "DEPOT_F_hB1_40": (21.0, 52.2, 44.1),
    "DEPOT_G_c6": (11.5, 33.9, 25.6), "DEPOT_I_c6x08_complet": (10.9, 34.0, 27.2), "DEPOT_K_sC08": (11.3, 34.0, 27.1),
}


def tail(path: Path, n: int = 60):
    try:
        print("\n".join(path.read_text(errors="ignore").splitlines()[-n:]), flush=True)
    except Exception as e:  # noqa: BLE001
        print("log illisible", e, flush=True)


def serve(extra: list[str], log: Path, model: str = tr.BASE_MODEL):
    import requests

    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", "8000",
           "--served-model-name", "base", "--max-model-len", "4096"] + extra
    print("SERVE", " ".join(cmd), flush=True)
    env = dict(os.environ, VLLM_ALLOW_RUNTIME_LORA_UPDATING="True")
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            break
        try:
            if requests.get(URL + "/health", timeout=2).status_code == 200:
                print(f"SERVE prêt en {time.time() - t0:.0f}s", flush=True)
                return proc
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    print("SERVE ÉCHEC, fin du journal :", flush=True)
    tail(log, 80)
    proc.kill()
    return None


def ask(model: str, user: str, variant: str):
    import requests

    if variant in ("brut", "chatml"):
        prompt = user if variant == "brut" else f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        body = {"model": model, "prompt": prompt, "max_tokens": 160, "temperature": 0}
        path = "/v1/completions"
    else:
        body = {"model": model, "messages": [{"role": "user", "content": user}], "max_tokens": 160}
        if variant != "defaut":
            body["temperature"] = 0
        if variant == "think_off":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if variant == "think_on":
            body["chat_template_kwargs"] = {"enable_thinking": True}
        path = "/v1/chat/completions"
    err = None
    for _ in range(3):
        try:
            r = requests.post(URL + path, json=body, timeout=600)
            if r.status_code != 200:
                err = f"HTTP {r.status_code} {r.text[:200]}"
                time.sleep(1)
                continue
            c = r.json()["choices"][0]
            if path.endswith("/completions") and "text" in c:
                return c.get("text") or "", c.get("finish_reason"), ""
            m = c["message"]
            return m.get("content") or "", c.get("finish_reason"), (m.get("reasoning_content") or m.get("reasoning") or "")
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(1)
    return "", "erreur", err or ""


def run(model: str, variant: str, items, workers: int = 48):
    from sacrebleu.metrics import CHRF

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        outs = list(ex.map(lambda it: ask(model, tr.canon(it["src"], it["tgt"], it["text"]), variant), items))
    chrf = CHRF(word_order=2)
    hyps = [o[0].strip() for o in outs]
    sc = {}
    for lg in tr.LANGS:
        sel = [i for i, it in enumerate(items) if it["lang"] == lg]
        sc[lg] = round(chrf.corpus_score([hyps[i] for i in sel], [[items[i]["ref"] for i in sel]]).score, 1)
    score = round(sum((sc[lg] - tr.BASE_REF[lg]) / max(5.0, tr.PROF_REF[lg] - tr.BASE_REF[lg]) for lg in tr.LANGS) / 3, 3)
    res = dict(sc, score=score, vides=sum(not h_ for h_ in hyps), think=sum("think>" in h_ for h_ in hyps),
               non_finis=sum(o[1] == "length" for o in outs), erreurs=sum(o[1] == "erreur" for o in outs),
               raisonnement=sum(bool(o[2]) for o in outs if o[1] != "erreur"), s=round(time.time() - t0))
    j = JURY.get(model)
    i_ca = next(i for i, it in enumerate(items) if it["lang"] == "ca")
    print(f"VB {model:24s} {variant:9s} br {sc['br']:5.1f} oc {sc['oc']:5.1f} ca {sc['ca']:5.1f} -> {score:6.3f}"
          + (f" | JURY {j[0]:.1f}/{j[1]:.1f}/{j[2]:.1f}" if j else "")
          + f" | vides {res['vides']} think {res['think']} non finis {res['non_finis']} err {res['erreurs']} raison. {res['raisonnement']} | {res['s']}s"
          + f"\n      ex br {hyps[0][:90]!r}\n      ex ca {hyps[i_ca][:90]!r}", flush=True)
    if res["erreurs"]:
        print("      erreur :", next(o[2] for o in outs if o[1] == "erreur")[:300], flush=True)
    return res


def main():
    import requests
    from huggingface_hub import snapshot_download

    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="TomClv/hk-depots")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--only", default="")
    p.add_argument("--variants", default="t0,defaut,think_off,think_on,chatml,brut")
    p.add_argument("--full", default="base,DEPOT_1,DEPOT_F_hB1_40,DEPOT_G_c6,DEPOT_K_sC08", help="modèles qui passent toutes les variantes")
    p.add_argument("--serve-args", default="")
    a = p.parse_args()

    root = Path(snapshot_download(a.repo))
    names = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "adapter_config.json").exists())
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    print("ADAPTERS", names, flush=True)
    _, hold = tr.load_data()
    items = tr.eval_items(hold, a.n, x2fr=False)
    print("ITEMS", len(items), {lg: sum(it["lang"] == lg for it in items) for lg in tr.LANGS}, flush=True)

    log = Path("/tmp/vllm.log")
    proc = serve(["--enable-lora", "--max-lora-rank", "64", "--max-loras", "2", "--max-cpu-loras", "16"] + a.serve_args.split(), log)
    if proc is None:
        sys.exit(1)
    try:
        # le prompt tel que vLLM le construit pour un message utilisateur seul
        try:
            user = tr.canon("fr", "br", "Bonjour.")
            t = requests.post(URL + "/tokenize", json={"model": "base", "messages": [{"role": "user", "content": user}]}, timeout=60).json()
            d = requests.post(URL + "/detokenize", json={"model": "base", "tokens": t["tokens"]}, timeout=60).json()
            print("PROMPT_VLLM", repr(d.get("prompt")), flush=True)
        except Exception as e:  # noqa: BLE001
            print("PROMPT_VLLM indisponible", repr(e), flush=True)
        loaded = ["base"]
        for n in names:
            r = requests.post(URL + "/v1/load_lora_adapter", json={"lora_name": n, "lora_path": str(root / n)}, timeout=300)
            print("LOAD", n, r.status_code, r.text[:400].replace("\n", " "), flush=True)
            if r.status_code == 200:
                loaded.append(n)
        variants = a.variants.split(",")
        out = {}
        for m in loaded:  # d'abord la variante de référence pour tous, puis les variantes pour les modèles clés
            out[m] = {variants[0]: run(m, variants[0], items)}
        for m in [m for m in a.full.split(",") if m in loaded]:
            for v in variants[1:]:
                out[m][v] = run(m, v, items)
        print("VB_JSON " + json.dumps(out, ensure_ascii=False), flush=True)
    finally:
        print("--- fin du journal vLLM ---", flush=True)
        tail(log, 25)
        proc.kill()


if __name__ == "__main__":
    main()
