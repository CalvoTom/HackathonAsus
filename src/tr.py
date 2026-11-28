# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "peft==0.22.0",
#   "accelerate==1.16.0",
#   "huggingface_hub==2.4.0",
#   "safetensors",
#   "sacrebleu>=2.4,<3",
#   "flash-linear-attention",
# ]
# ///
"""Hackathon Ynov x Asus : LoRA de traduction fr <-> br / oc / ca sur Qwen/Qwen3.5-0.8B.

Un seul fichier pour que l'entraînement et l'éval partagent EXACTEMENT les mêmes prompts.

  train   SFT LoRA à budget temps (--minutes), checkpoints poussés sur le Hub, éval chrF++ en fin de job
  eval    éval chrF++ (métrique du jury) d'un adapter du Hub, ou du modèle de base (--adapter none)

Métrique jury (depot.py du Space) : chrF++ par langue, gain = (chrF - BASE) / max(5, PROF - BASE), score = moyenne des 3.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import random
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DATA_REPO = "ynov/hackathon-trad-donnees"
LANGS = ("br", "oc", "ca")
BASE_REF = {"br": 6.64, "oc": 32.0, "ca": 40.56}
PROF_REF = {"br": 26.8, "oc": 62.94, "ca": 50.38}
HOLD_GEN, HOLD_FLORES = 400, 100  # holdout par langue, jamais entraîné

# ----------------------------------------------------------------------------- prompts
NOM = {"fr": "français", "br": "breton", "oc": "occitan", "ca": "catalan"}
DU = {"fr": "du français", "br": "du breton", "oc": "de l'occitan", "ca": "du catalan"}
VERS = {"fr": "vers le français", "br": "vers le breton", "oc": "vers l'occitan", "ca": "vers le catalan"}
AU = {"fr": "au français", "br": "au breton", "oc": "à l'occitan", "ca": "au catalan"}
EN = {"fr": "French", "br": "Breton", "oc": "Occitan", "ca": "Catalan"}

ART = {"fr": "le français", "br": "le breton", "oc": "l'occitan", "ca": "le catalan"}


def canon(s, t, x):
    """Gabarit EXACT du bench pour fr -> x (verifier_mon_lora.py, CANON) ; forme symétrique pour x -> fr."""
    return (f"Traduisez fidèlement {DU[s]} vers {ART[t]}. Répondez uniquement par la traduction.\n"
            f"{NOM[s].capitalize()} : {x}\n{NOM[t].capitalize()} :")


TEMPLATES = [
    canon,  # 0 = gabarit du bench (éval)
    lambda s, t, x: f"Traduis {DU[s]} {VERS[t]} :\n{x}",
    lambda s, t, x: f"Traduis en {NOM[t]} : {x}",
    lambda s, t, x: f"Traduis ce texte {DU[s]} {AU[t]}.\n\n{x}",
    lambda s, t, x: f"Traduis la phrase suivante en {NOM[t]}.\n{x}",
    lambda s, t, x: f"{x}\n\nTraduis ce texte en {NOM[t]}.",
    lambda s, t, x: f"Traduction en {NOM[t]} :\n{x}",
    lambda s, t, x: f"Traduis le texte suivant {DU[s]} {VERS[t]}. Réponds uniquement avec la traduction.\n\n{x}",
    lambda s, t, x: f"Translate from {EN[s]} to {EN[t]}:\n{x}",
    lambda s, t, x: f"Translate the following text into {EN[t]}: {x}",
    lambda s, t, x: f"Translate this {EN[s]} text to {EN[t]}. Reply with the translation only.\n\n{x}",
    lambda s, t, x: f"{NOM[s].capitalize()} : {x}\n{NOM[t].capitalize()} :",
]
SYSTEMS = [
    "Tu es un traducteur professionnel.",
    "Tu es un traducteur expert des langues régionales de France. Réponds uniquement avec la traduction.",
    "You are a helpful assistant.",
    "You are a professional translator.",
    "Tu es un assistant utile.",
]
GEN_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def chat_prompt(user: str, system: str | None = None) -> str:
    """Identique à tokenizer.apply_chat_template(add_generation_prompt=True), vérifié au démarrage."""
    out = f"<|im_start|>system\n{system.strip()}<|im_end|>\n" if system else ""
    return out + f"<|im_start|>user\n{user.strip()}<|im_end|>\n" + GEN_SUFFIX


def build_prompt(src: str, tgt: str, text: str, rng: random.Random | None = None, p_canon: float = 0.85,
                 p_sys: float = 0.05, template: int | None = None) -> str:
    if rng is None:
        return chat_prompt(TEMPLATES[template or 0](src, tgt, text))
    i = 0 if rng.random() < p_canon else rng.randrange(1, len(TEMPLATES))
    system = rng.choice(SYSTEMS) if rng.random() < p_sys else None
    return chat_prompt(TEMPLATES[i](src, tgt, text), system)


# ----------------------------------------------------------------------------- données
def h(*parts) -> str:
    return hashlib.md5("\x1f".join(parts).encode("utf-8")).hexdigest()


NOISE = re.compile(r"[&%@_^\\|]|\.kgm|<[a-z/]")


def keep(r: dict) -> bool:
    fr, x = r["fr"], r["x"]
    if not fr or not x or fr == x:
        return False
    lf, lx = len(fr), len(x)
    if max(lf, lx) >= 20 and not (0.4 <= lx / lf <= 2.5):
        return False
    if r.get("domain") == "logiciel" and NOISE.search(fr + x):
        return False
    if lf > 30 and x.startswith(fr[:25]):  # cible qui recopie la source (cx_br)
        return False
    return True


def load_data(clean: bool = True):
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(DATA_REPO, "donnees.jsonl", repo_type="dataset")
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["fr"], r["x"] = " ".join(r["fr"].split()), " ".join(r["x"].split())
            rows.append(r)
    hold = {lg: [] for lg in LANGS}
    by = defaultdict(list)
    for r in rows:
        if keep(r):
            by[(r["lang"], "flores" if r["domain"] == "flores" else "gen")].append(r)
    for (lg, kind), lst in by.items():
        lst.sort(key=lambda r: h(r["lang"], r["fr"], r["x"]))
        hold[lg] += [dict(r, kind=kind) for r in lst[: HOLD_FLORES if kind == "flores" else HOLD_GEN]]
    banned = {lg: {r["fr"] for r in hold[lg]} | {r["x"] for r in hold[lg]} for lg in LANGS}
    train = {lg: [] for lg in LANGS}
    seen = set()
    for r in rows:
        lg = r["lang"]
        if r["fr"] in banned[lg] or r["x"] in banned[lg]:
            continue
        if clean and not keep(r):
            continue
        k = (lg, r["fr"], r["x"])
        if k in seen:
            continue
        seen.add(k)
        train[lg].append(r)
    print("DATA train", {lg: len(v) for lg, v in train.items()}, "holdout", {lg: len(v) for lg, v in hold.items()}, flush=True)
    return train, hold


def eval_items(hold, n: int, x2fr: bool = True):
    """n paires 'gen' + n//3 paires flores par langue, dans les deux sens."""
    items = []
    for lg in LANGS:
        gen = [r for r in hold[lg] if r["kind"] == "gen"][:n]
        flo = [r for r in hold[lg] if r["kind"] == "flores"][: max(1, n // 3)]
        for j, r in enumerate(gen + flo):
            items.append({"lang": lg, "dir": "fr2x", "src": "fr", "tgt": lg, "text": r["fr"], "ref": r["x"], "kind": r["kind"], "source": r["source"]})
            if x2fr and j < n // 4:  # le bench ne mesure que fr -> x : le sens retour reste un simple témoin
                items.append({"lang": lg, "dir": "x2fr", "src": lg, "tgt": "fr", "text": r["x"], "ref": r["fr"], "kind": r["kind"], "source": r["source"]})
    return items


# ----------------------------------------------------------------------------- modèle
def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)  # la même ligne que le bench
    model.to("cuda")
    ref = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], tokenize=False, add_generation_prompt=True)
    assert ref == chat_prompt("U", "S"), f"chat template différent du prompt manuel:\n{ref!r}\n{chat_prompt('U', 'S')!r}"
    print("MODEL", type(model).__name__, "params", sum(p.numel() for p in model.parameters()) // 1_000_000, "M", flush=True)
    return tok, model


STD = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EXTRA = ("in_proj_qkv", "in_proj_z", "out_proj")


def lora_targets(model, modules: str):
    import torch

    suffixes = STD + (EXTRA if modules == "all" else ())
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and ".layers." in n and n.split(".")[-1] in suffixes
             and not any(k in n for k in ("visual", "vision", "mtp"))]
    if not names:
        print("LINEAR MODULES", [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)][:80])
        raise SystemExit("aucun module cible trouvé")
    print("LORA targets", len(names), "ex.", names[0], names[-1], flush=True)
    return names


# ----------------------------------------------------------------------------- vérification (copie du Space)
def verifier(dossier: Path) -> dict:
    cfg = json.loads((dossier / "adapter_config.json").read_text(encoding="utf-8"))
    poids = dossier / "adapter_model.safetensors"
    taille = ((dossier / "adapter_config.json").stat().st_size + poids.stat().st_size) / 1e6
    assert taille <= 200, f"trop gros: {taille}"
    assert str(cfg.get("peft_type", "")).upper() == "LORA"
    assert cfg.get("base_model_name_or_path") == BASE_MODEL, cfg.get("base_model_name_or_path")
    assert not cfg.get("modules_to_save")
    with open(poids, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        ent = json.loads(f.read(n))
    ent.pop("__metadata__", None)
    assert ent and all("lora_" in k for k in ent), [k for k in ent if "lora_" not in k][:3]
    assert {v["dtype"] for v in ent.values()} <= {"F32", "F16", "BF16"}
    return {"rang": cfg.get("r"), "alpha": cfg.get("lora_alpha"), "tenseurs": len(ent), "taille_mo": round(taille, 1),
            "ex_cle": sorted(ent)[0]}


def save_and_push(model, out: Path, repo: str, msg: str, extra: dict | None = None):
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    cfgp = out / "adapter_config.json"
    cfg = json.loads(cfgp.read_text())
    if cfg.get("base_model_name_or_path") != BASE_MODEL:
        cfg["base_model_name_or_path"] = BASE_MODEL
        cfgp.write_text(json.dumps(cfg, indent=2))
    info = verifier(out)
    for name, obj in (extra or {}).items():
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo, commit_message=msg)
    print("PUSHED", repo, msg, info, flush=True)


# ----------------------------------------------------------------------------- éval
def generate(model, tok, prompts, bs: int, exact: bool):
    import torch

    tok.padding_side = "left"
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(ids[i]))
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) >= bs or (exact and len(ids[i]) != len(ids[cur[0]]))):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    outs = [""] * len(prompts)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    for b in batches:
        L = max(len(ids[i]) for i in b)
        inp = torch.tensor([[tok.pad_token_id] * (L - len(ids[i])) + ids[i] for i in b], device="cuda")
        att = torch.tensor([[0] * (L - len(ids[i])) + [1] * len(ids[i]) for i in b], device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(input_ids=inp, attention_mask=att, do_sample=False, max_new_tokens=min(160, int(1.6 * L) + 16),
                               eos_token_id=eos, pad_token_id=tok.pad_token_id)
        for i, row in zip(b, g[:, L:]):
            t = tok.decode(row, skip_special_tokens=True)
            outs[i] = t.split("</think>")[-1].strip()
    return outs


def evaluate(model, tok, hold, n: int, bs: int = 64, tag: str = "", x2fr: bool = True, show: int = 14):
    from sacrebleu.metrics import CHRF

    model.eval()
    items = eval_items(hold, n, x2fr)
    prompts = [build_prompt(it["src"], it["tgt"], it["text"]) for it in items]
    t0 = time.time()
    # le remplissage à gauche change-t-il la sortie (couches à état récurrent) ?
    probe = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))[:: max(1, len(prompts) // 8)][:8]
    solo = generate(model, tok, [prompts[i] for i in probe], 1, True)
    padded = generate(model, tok, [prompts[i] for i in probe], 8, False)
    same = sum(a == b for a, b in zip(solo, padded))
    exact = same < len(probe)
    print(f"PAD_CHECK identiques {same}/{len(probe)} -> lots {'de longueur exacte' if exact else 'avec remplissage'}", flush=True)
    hyps = generate(model, tok, prompts, bs, exact)
    chrf = CHRF(word_order=2)
    res = {"n_items": len(items), "eval_s": round(time.time() - t0, 1), "tag": tag}
    def sc(sel):
        return round(chrf.corpus_score([hyps[i] for i in sel], [[items[i]["ref"] for i in sel]]).score, 2) if sel else None
    gains = []
    for lg in LANGS:
        idx = [i for i, it in enumerate(items) if it["lang"] == lg]
        r = {"all": sc(idx)}
        for d in ("fr2x", "x2fr"):
            r[d] = sc([i for i in idx if items[i]["dir"] == d])
            for k in ("gen", "flores"):
                r[f"{d}_{k}"] = sc([i for i in idx if items[i]["dir"] == d and items[i]["kind"] == k])
        r["by_source"] = {src: sc([i for i in idx if items[i]["dir"] == "fr2x" and items[i]["source"] == src])
                          for src in sorted({items[i]["source"] for i in idx})}
        r["gain_all"] = round((r["all"] - BASE_REF[lg]) / max(5.0, PROF_REF[lg] - BASE_REF[lg]), 3)
        r["gain_fr2x"] = round((r["fr2x"] - BASE_REF[lg]) / max(5.0, PROF_REF[lg] - BASE_REF[lg]), 3)
        gains.append(r["gain_all"])
        res[lg] = r
    res["score_all"] = round(sum(gains) / 3, 3)
    res["score_fr2x"] = round(sum(res[lg]["gain_fr2x"] for lg in LANGS) / 3, 3)
    print("METRICS_JSON " + json.dumps(res, ensure_ascii=False), flush=True)
    for i in list(range(0, len(items), max(1, len(items) // show)))[:show]:
        print(f"  [{items[i]['lang']} {items[i]['dir']} {items[i]['source']}] SRC {items[i]['text'][:110]!r}\n     HYP {hyps[i][:110]!r}\n     REF {items[i]['ref'][:110]!r}", flush=True)
    preds = [dict(it, hyp=hy) for it, hy in zip(items, hyps)]
    model.train()
    return res, preds


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model

    torch.backends.cuda.matmul.allow_tf32 = True
    user = HfApi().whoami()["name"]
    repo = f"{user}/hk-tr-{a.run}"
    print("RUN", a.run, "->", repo, vars(a), flush=True)
    train, hold = load_data(clean=not a.no_clean)
    tok, model = load_base()
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=lora_targets(model, a.modules))
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    core = model.base_model.model
    inner, head = getattr(core, "model", None), getattr(core, "lm_head", None)
    params = [p for p in model.parameters() if p.requires_grad]
    print("LORA dtype", params[0].dtype, flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
    rng = random.Random(a.seed)
    w = dict(kv.split("=") for kv in a.lang_weights.split(","))
    lw = [float(w.get(lg, 1)) for lg in LANGS]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    boost = {lg: [r for r in train[lg] if r["domain"] == "flores"] for lg in LANGS}
    order = {lg: [] for lg in LANGS}
    epochs = {lg: 0 for lg in LANGS}

    def next_row(lg):
        if not order[lg]:
            order[lg] = list(range(len(train[lg])))
            rng.shuffle(order[lg])
            epochs[lg] += 1
        return train[lg][order[lg].pop()]

    def pool(n=4096):
        ex = []
        while len(ex) < n:
            lg = rng.choices(LANGS, lw)[0]
            r = rng.choice(boost[lg]) if boost[lg] and rng.random() < a.p_flores else next_row(lg)
            if rng.random() < a.p_to_x:
                s, t, x, y = "fr", lg, r["fr"], r["x"]
            else:
                s, t, x, y = lg, "fr", r["x"], r["fr"]
            ex.append((build_prompt(s, t, x, rng, a.p_canon, a.p_sys), y))
        pi = tok([e[0] for e in ex], add_special_tokens=False)["input_ids"]
        ti = tok([e[1] for e in ex], add_special_tokens=False)["input_ids"]
        seqs = [(p, t + [im_end]) for p, t in zip(pi, ti) if len(p) + len(t) + 1 <= a.max_len]
        seqs.sort(key=lambda s: len(s[0]) + len(s[1]))
        batches, cur = [], []
        for s in seqs:
            L = len(s[0]) + len(s[1])
            if a.pad_mult:
                L = -(-L // a.pad_mult) * a.pad_mult
            if cur and ((len(cur) + 1) * L > a.tok_budget or len(cur) >= a.max_bs):
                batches.append(cur)
                cur = []
            cur.append(s)
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def tensors(b):
        L = max(len(p) + len(t) for p, t in b)
        if a.pad_mult:
            L = -(-L // a.pad_mult) * a.pad_mult
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for i, (p, t) in enumerate(b):
            n = len(p) + len(t)
            ids[i, :n] = torch.tensor(p + t)
            lab[i, len(p):n] = torch.tensor(t)
            att[i, :n] = 1
        return ids.cuda(), att.cuda(), lab.cuda()

    fast = [inner is not None and head is not None]

    def fast_loss(ids, att, lab):
        out = inner(input_ids=ids, attention_mask=att)
        hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        sel = lab[:, 1:] != -100
        return F.cross_entropy(head(hs[:, :-1][sel]).float(), lab[:, 1:][sel])

    def slow_loss(ids, att, lab):
        return model(input_ids=ids, attention_mask=att, labels=lab).loss

    batches = pool()
    if fast[0]:  # contrôle : la perte rapide (logits sur la cible seule) doit égaler la perte standard
        try:
            ids, att, lab = tensors(batches[0][:4])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lf, ls = fast_loss(ids, att, lab).item(), slow_loss(ids, att, lab).item()
            fast[0] = abs(lf - ls) < 0.02 * max(1.0, abs(ls))
            print(f"LOSS_CHECK fast {lf:.4f} slow {ls:.4f} -> fast={fast[0]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("LOSS_CHECK échec, perte standard:", repr(e)[:300], flush=True)
            fast[0] = False
    loss_fn = fast_loss if fast[0] else slow_loss

    budget = a.minutes * 60
    t0 = time.time()
    step, seen_tok, ema, last_log, last_save, last_eval = 0, 0, None, t0, t0, t0
    out = Path("out") / a.run
    model.train()
    done = False
    while not done:
        for b in batches:
            el = time.time() - t0
            prog = el / budget
            if prog >= 1 or (a.max_steps and step >= a.max_steps):
                done = True
                break
            warm = min(1.0, (step + 1) / a.warmup)
            lr = a.lr * warm * (a.lr_floor + (1 - a.lr_floor) * 0.5 * (1 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = lr
            ids, att, lab = tensors(b)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(ids, att, lab)
                loss.backward()
            except torch.OutOfMemoryError:
                loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                a.tok_budget = int(a.tok_budget * 0.7)
                torch.cuda.reset_peak_memory_stats()
                print(f"OOM au pas {step} (bs {len(b)} L {ids.shape[1]}) -> tok_budget {a.tok_budget}", flush=True)
                break
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            seen_tok += int(att.sum())
            v = loss.item()
            if not math.isfinite(v):
                raise SystemExit(f"perte non finie au pas {step}")
            ema = v if ema is None else 0.98 * ema + 0.02 * v
            if time.time() - last_log > 20 or step <= 10:
                last_log = time.time()
                print(f"step {step} t {el/60:.1f}min loss {v:.3f} ema {ema:.3f} lr {lr:.2e} bs {len(b)} L {ids.shape[1]} "
                      f"tok/s {seen_tok/max(el,1e-6):.0f} mem {torch.cuda.max_memory_allocated()/1e9:.1f}G", flush=True)
            if a.save_min and time.time() - last_save > a.save_min * 60:
                last_save = time.time()
                save_and_push(model, out, repo, f"checkpoint step {step} ema {ema:.3f}")
            if a.eval_every_min and time.time() - last_eval > a.eval_every_min * 60:
                te = time.time()
                evaluate(model, tok, hold, a.eval_mid_n, tag=f"mid step {step} t {el/60:.0f}min epochs {epochs}", x2fr=False, show=3)
                t0 += time.time() - te  # l'éval ne consomme pas le budget d'entraînement
                last_eval = last_save = last_log = time.time()
        if not done:
            batches = pool()
    meta = {"run": a.run, "epochs": epochs, "steps": step, "tokens": seen_tok, "train_min": round((time.time() - t0) / 60, 1), "ema_loss": ema, "args": {k: v for k, v in vars(a).items() if k != "fn"}}
    print("TRAIN_DONE", json.dumps(meta), flush=True)
    save_and_push(model, out, repo, f"final step {step} ema {ema:.3f}", {"hk_meta.json": meta})
    if a.eval_n:
        res, preds = evaluate(model, tok, hold, a.eval_n, tag=a.run)
        meta["metrics"] = res
        save_and_push(model, out, repo, f"final + eval score_all {res['score_all']}", {"hk_meta.json": meta, "preds.json": preds})
    print("JOB_OK", repo, flush=True)


def cmd_eval(a):
    from huggingface_hub import HfApi

    _, hold = load_data()
    tok, model = load_base()
    if a.adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    res, preds = evaluate(model, tok, hold, a.eval_n, tag=a.adapter)
    if a.adapter == "none":
        user = HfApi().whoami()["name"]
        repo = f"{user}/hk-tr-baseline"
        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        Path("preds.json").write_text(json.dumps({"metrics": res, "preds": preds}, ensure_ascii=False, indent=1), encoding="utf-8")
        api.upload_file(path_or_fileobj="preds.json", path_in_repo="preds.json", repo_id=repo)
    print("JOB_OK", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run", required=True)
    t.add_argument("--minutes", type=float, default=14)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--r", type=int, default=32)
    t.add_argument("--alpha", type=float, default=64)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--modules", choices=("std", "all"), default="std")
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--lr-floor", type=float, default=0.05)
    t.add_argument("--wd", type=float, default=0.0)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--tok-budget", type=int, default=4000)
    t.add_argument("--max-bs", type=int, default=96)
    t.add_argument("--max-len", type=int, default=320)
    t.add_argument("--lang-weights", default="br=1,oc=1,ca=1")
    t.add_argument("--p-to-x", type=float, default=0.85)
    t.add_argument("--p-canon", type=float, default=0.85)
    t.add_argument("--p-sys", type=float, default=0.05)
    t.add_argument("--pad-mult", type=int, default=64)
    t.add_argument("--p-flores", type=float, default=0.0)
    t.add_argument("--no-clean", action="store_true")
    t.add_argument("--save-min", type=float, default=5)
    t.add_argument("--eval-every-min", type=float, default=0)
    t.add_argument("--eval-mid-n", type=int, default=40)
    t.add_argument("--eval-n", type=int, default=150)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--adapter", default="none")
    e.add_argument("--eval-n", type=int, default=150)
    e.set_defaults(fn=cmd_eval)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
