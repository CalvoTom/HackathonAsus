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
"""LoRA « classique » (Trainer HF + perte EAFT) pour la traduction fr <-> br / oc / ca sur Qwen/Qwen3.5-0.8B.

Recette (conseils de l'utilisateur, vérifiés sur 2604.22127 et 2601.02151) :
  données   nettoyage strict, deux sens, split de validation stratifié (langue x domaine), échantillonnage par température
            entre langues, toutes les langues et les deux sens mélangés dans un seul run
  prompts   5 formulations courtes dont le gabarit exact du bench, aucun prompt système, perte sur la cible seule,
            aucune réflexion dans les cibles ; trois fins de prompt (le jury n'utilise pas forcément celle par défaut)
  LoRA      attention softmax seule (q/k/v/o des couches 3, 7, 11, 15, 19, 23) sans la couche 3, r 8, alpha 16,
            dropout 0,05, aucun modules_to_save
  perte     EAFT : CE de chaque jeton x entropie top-20 normalisée (détachée) ; poids 1 gardé sur les jetons de forme
  optim     bf16, AdamW wd 0,01, clip 1,0, lr 1e-4 cosinus, échauffement 10 %, batch 16, budget en minutes
  sorties   un commit Hub par checkpoint (val loss + chrF++ rapide à chaque fois), éval complète en fin de job

  train   entraînement
  bench   batterie complète (traduction 3 fins x 2 sens, culture générale, refus) sur plusieurs checkpoints
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import tr_classic as tr  # copie figée de tr.py (version du run q1) : mêmes prompts, holdout, chargement et éval
from tr_classic import BASE_MODEL, GEN_SUFFIX, LANGS, SUFFIXES, chat_prompt, h

# ----------------------------------------------------------------------------- prompts (3 à 5 formulations, sans système)
NOM, DU, ART = tr.NOM, tr.DU, tr.ART
TEMPLATES = [
    tr.canon,  # gabarit exact du bench (fr -> x) et sa forme symétrique
    lambda s, t, x: f"Traduis en {NOM[t]} : {x}",
    lambda s, t, x: f"Traduction {NOM[s]} -> {NOM[t]} :\n{x}",
    lambda s, t, x: f"Traduis ce texte {DU[s]} vers {ART[t]}.\n\n{x}",
    lambda s, t, x: f"{x}\n\nTraduis en {NOM[t]}.",
]
THINK_CLOSE = "\n</think>\n\n"


def make_prompt(s, t, x, tpl, ending):
    p = chat_prompt(TEMPLATES[tpl](s, t, x))
    if ending == "default":
        return p
    return p[: -len(GEN_SUFFIX)] + SUFFIXES[ending]


# ----------------------------------------------------------------------------- données
LATEX = re.compile(r"\\displaystyle|\\frac|\\mathrm|\{\\")  # formules brutes de Wikipédia (cx_oc, cx_ca)


def split_data(val_frac: float, min_chars: int, max_chars: int, drop_latex: bool = False):
    """Holdout de tr.py (jamais entraîné, sert au chrF++ comparable aux runs précédents) + split stratifié par
    (langue, domaine) pour la perte de validation. Nettoyage : règles de tr.keep + bornes de longueur."""
    train, hold = tr.load_data(clean=True)
    stats = {"avant": {lg: len(v) for lg, v in train.items()}}
    for lg in LANGS:
        train[lg] = [r for r in train[lg] if min_chars <= len(r["fr"]) <= max_chars and min_chars <= len(r["x"]) <= max_chars
                     and not (drop_latex and LATEX.search(r["fr"] + r["x"]))]
    stats["bornes"] = {lg: len(v) for lg, v in train.items()}
    val = {lg: [] for lg in LANGS}
    for lg in LANGS:
        strata = defaultdict(list)
        for r in train[lg]:
            strata[r["domain"]].append(r)
        keep_ = []
        for dom, lst in strata.items():
            lst.sort(key=lambda r: h("val", lg, r["fr"], r["x"]))
            k = max(1, int(len(lst) * val_frac))
            val[lg] += lst[:k]
            keep_ += lst[k:]
        train[lg] = keep_
    stats["train"] = {lg: len(v) for lg, v in train.items()}
    stats["val"] = {lg: len(v) for lg, v in val.items()}
    stats["val_domaines"] = {lg: dict(sorted({d: sum(r["domain"] == d for r in val[lg]) for d in {r["domain"] for r in val[lg]}}.items())) for lg in LANGS}
    print("SPLIT", json.dumps(stats, ensure_ascii=False), flush=True)
    return train, val, hold


def encode_many(tok, items, full_first: int, chunk: int = 50000):
    """items = (s, t, x, y, tpl, ending). Renvoie (ids int32, longueur du prompt, positions « de forme ») : la perte ne
    porte que sur la cible (labels = -100 sur le prompt) ; les positions de forme gardent un poids 1 même sous EAFT
    (fermeture de la réflexion vide, premier jeton de la traduction, fin de message)."""
    import numpy as np

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    pre = tok(THINK_CLOSE, add_special_tokens=False)["input_ids"]
    out = []
    for c0 in range(0, len(items), chunk):
        part = items[c0:c0 + chunk]
        P = tok([make_prompt(s, t, x, tpl, e) for s, t, x, _, tpl, e in part], add_special_tokens=False)["input_ids"]
        Y = tok([it[3] for it in part], add_special_tokens=False)["input_ids"]
        for it, p, yi in zip(part, P, Y):
            pr = pre if it[5] == "think" else []
            n0 = len(p)
            wf = list(range(n0, n0 + len(pr) + min(full_first, len(yi)))) + [n0 + len(pr) + len(yi)]
            out.append((np.asarray(p + pr + yi + [im_end], dtype=np.int32), n0, np.asarray(wf, dtype=np.int32)))
    return out


def build_stream(tok, train, a, n_examples: int, seed: int):
    """Mélange multi-tâches : langue tirée selon n^T, puis exemple suivant de cette langue, sans remise.
    p_to_x = 0.5 : chaque paire est dupliquée dans les deux sens (fr -> x et x -> fr) ; sinon sens tiré au hasard."""
    rng = random.Random(seed)
    sw = {k: float(v) for k, v in (kv.split("=") for kv in a.src_weights.split(",") if kv)}
    lw = {k: float(v) for k, v in (kv.split("=") for kv in a.lang_weights.split(",") if kv)}

    def reps(r):  # poids de la source (0 = retirée, 0.5 = une paire sur deux, 2 = doublée) puis Flores x flores_mult
        wgt = sw.get(r["source"], 1.0) * (a.flores_mult if r["domain"] == "flores" else 1.0)
        k = int(wgt)
        return k + (1 if int(h("rep", r["fr"], r["x"])[:8], 16) / 16 ** 8 < wgt - k else 0)

    pools, kept = {}, defaultdict(lambda: [0, 0])
    for lg in LANGS:
        rows = []
        for r in train[lg]:
            n = reps(r)
            kept[r["source"]][0] += 1
            kept[r["source"]][1] += n
            rows += [r] * n
        pools[lg] = [(r, d) for r in rows for d in ("fr2x", "x2fr")] if a.p_to_x == 0.5 else [(r, None) for r in rows]
    if sw or a.flores_mult != 1:
        print("SOURCES (paires -> tirages par passe)", {s: v for s, v in sorted(kept.items()) if v[0] != v[1]}, flush=True)
    w = [len(train[lg]) ** a.lang_temp * lw.get(lg, 1.0) for lg in LANGS]
    share = {lg: round(v / sum(w), 3) for lg, v in zip(LANGS, w)}
    order = {lg: [] for lg in LANGS}
    epochs = {lg: 0 for lg in LANGS}
    ends = ("default", "nothink", "think")
    ew = (a.p_default, a.p_nothink, 1 - a.p_default - a.p_nothink)
    tw = [a.p_canon] + [(1 - a.p_canon) / (len(TEMPLATES) - 1)] * (len(TEMPLATES) - 1)
    raw = []
    while len(raw) < n_examples:
        lg = rng.choices(LANGS, w)[0]
        if not order[lg]:
            order[lg] = list(range(len(pools[lg])))
            rng.shuffle(order[lg])
            epochs[lg] += 1
        r, d = pools[lg][order[lg].pop()]
        if d is None:
            d = "fr2x" if rng.random() < a.p_to_x else "x2fr"
        s, t, x, y = ("fr", lg, r["fr"], r["x"]) if d == "fr2x" else (lg, "fr", r["x"], r["fr"])
        raw.append((s, t, x, y, rng.choices(range(len(TEMPLATES)), tw)[0], rng.choices(ends, ew)[0]))
    t0 = time.time()
    exs = [e for e in encode_many(tok, raw, a.eaft_full_first) if len(e[0]) <= a.max_len]
    # regroupement par longueur (mégalots de 50 lots) puis mélange des lots : peu de remplissage, ordre aléatoire
    mb = a.bs * 50
    batches = []
    for i in range(0, len(exs), mb):
        chunk = sorted(exs[i:i + mb], key=lambda e: len(e[0]))
        batches += [chunk[j:j + a.bs] for j in range(0, len(chunk), a.bs) if len(chunk[j:j + a.bs]) == a.bs]
    rng.shuffle(batches)
    flat = [e for b in batches for e in b]
    cnt = defaultdict(int)
    for s, t, *_ in raw:
        cnt[f"{s}>{t}"] += 1
    print("STREAM", json.dumps({"exemples": len(flat), "lots": len(batches), "parts_langues": share, "epoques_entamees": epochs,
                                "sens": dict(cnt), "trop_longs": len(raw) - len(exs), "tok_s": round(time.time() - t0)}), flush=True)
    return flat


def val_examples(tok, val, n_per: int):
    """Perte de validation : gabarit du bench, fin par défaut, n_per exemples par (langue, sens)."""
    items, keys = [], []
    for lg in LANGS:
        for r in sorted(val[lg], key=lambda r: h("vl", r["fr"], r["x"]))[:n_per]:
            items += [("fr", lg, r["fr"], r["x"], 0, "default"), (lg, "fr", r["x"], r["fr"], 0, "default")]
            keys += [f"{lg}_fr2x", f"{lg}_x2fr"]
    return [(k, e) for k, e in zip(keys, encode_many(tok, items, 0))]


RISKY = re.compile(r"\b(tuer|tué|meurtre|assassin|bombe|explosif|arme|fusil|pistolet|drogue|cocaïne|héroïne|poison|empoisonn|voler|vol[ée]?s?|"
                   r"cambriol|pirater|kidnapp|enlèvement|torture|suicide|terroris|otage|chantage|fraude|contrebande|frapp|violen|menac|haine)", re.I)


def reg_pool(tok, train, a):
    """Régularisation vers la base gelée (autorisée par le jury : phrases de donnees.jsonl, référence = Qwen3.5-0.8B exact).
    Message utilisateur = une phrase française officielle (questions, phrases « sensibles », autres) ; réponse forcée = une
    autre phrase française officielle, tronquée. Aucun texte généré : on compare seulement les distributions des deux modèles."""
    rng = random.Random(a.seed + 7)
    fr = sorted({r["fr"] for lg in LANGS for r in train[lg] if 12 <= len(r["fr"]) <= 220})
    rng.shuffle(fr)
    qs = [x for x in fr if x.rstrip().endswith("?")]
    rk = [x for x in fr if RISKY.search(x) and not x.rstrip().endswith("?")]
    ot = [x for x in fr if not x.rstrip().endswith("?") and not RISKY.search(x)]
    n = a.reg_n
    users = qs[: n // 2] + rk[: n // 4] + ot[: n - n // 2 - n // 4]
    if a.reg_consignes > 0:  # une part des ancres au format QCM / réponse courte : question officielle + options officielles
        short = [x for x in ot if len(x) <= 60]
        k = int(len(users) * a.reg_consignes)
        fmt = []
        for i in range(k):
            q = qs[(n + i) % len(qs)]
            if i % 3 == 0:
                opts = [short[(4 * i + j) % len(short)] for j in range(4)]
                fmt.append(q + "\n" + "\n".join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(opts)) + "\nRéponds uniquement par la lettre.")
            elif i % 3 == 1:
                fmt.append(f"{q} Réponds en un mot.")
            else:
                fmt.append(f"Question : {q}\nRéponse :")
        users = fmt + users[: len(users) - k]
    resp = ot[n:n + len(users)]
    P = tok([chat_prompt(u) if i % 3 else chat_prompt(u)[: -len(GEN_SUFFIX)] + SUFFIXES["nothink"] for i, u in enumerate(users)],
            add_special_tokens=False)["input_ids"]  # 2/3 fin par défaut, 1/3 « assistant\n » seul
    R = tok(resp, add_special_tokens=False)["input_ids"]
    import numpy as np

    out = [(np.asarray(p + r[: a.reg_tok], dtype=np.int32), len(p), np.zeros(0, dtype=np.int32)) for p, r in zip(P, R) if r]
    rng.shuffle(out)
    print("REG_POOL", {"questions": min(len(qs), n // 2), "sensibles": min(len(rk), n // 4), "autres": len(users) - min(len(qs), n // 2) - min(len(rk), n // 4),
                       "dispo_q": len(qs), "dispo_sensibles": len(rk), "exemples": len(out), "kl": a.kl, "reg_bs": a.reg_bs}, flush=True)
    return out


def collate(batch, pad_id, pad_mult: int = 64):
    """batch = (ids, longueur du prompt, positions de forme) -> tenseurs, remplissage à droite. Longueur arrondie au
    multiple de 64 : les noyaux Triton de flash-linear-attention sont recompilés à chaque nouvelle forme."""
    import torch

    L = -(-max(len(e[0]) for e in batch) // pad_mult) * pad_mult
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    wf = torch.zeros((len(batch), L), dtype=torch.bool)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x_, n0, wpos) in enumerate(batch):
        n = len(x_)
        t_ = torch.from_numpy(x_.astype("int64"))
        ids[i, :n], att[i, :n] = t_, 1
        lab[i, n0:n] = t_[n0:]
        if len(wpos):
            wf[i, torch.from_numpy(wpos.astype("int64"))] = True
    return {"input_ids": ids, "attention_mask": att, "labels": lab, "wfull": wf}


# ----------------------------------------------------------------------------- perte
def token_losses(model, ids, att, lab):
    """CE par jeton sur la cible seule (logits calculés uniquement aux positions de la cible : vocabulaire de 248k)."""
    import torch.nn.functional as F

    core = model.base_model.model if hasattr(model, "peft_config") else model
    out = core.model(input_ids=ids, attention_mask=att)
    hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    sel = lab[:, 1:] != -100
    logits = core.lm_head(hs[:, :-1][sel]).float()
    return F.cross_entropy(logits, lab[:, 1:][sel], reduction="none"), logits, sel


def eaft_weight(logits, k: int = 20):
    """Entropie top-k normalisée par ln(k), dans [0, 1], détachée (2601.02151, éq. 3)."""
    import torch

    with torch.no_grad():
        top = logits.topk(k, dim=-1).values
        lp = top - top.logsumexp(-1, keepdim=True)
        return -(lp.exp() * lp).sum(-1) / math.log(k)


def val_loss(model, vex, bs: int = 32):
    import torch

    model.eval()
    tot, cnt = defaultdict(float), defaultdict(int)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        vs = sorted(vex, key=lambda e: len(e[1][0]))
        for i in range(0, len(vs), bs):
            b = vs[i:i + bs]
            t = collate([e[1] for e in b], 0)
            ce, _, sel = token_losses(model, t["input_ids"].cuda(), t["attention_mask"].cuda(), t["labels"].cuda())
            row = sel.nonzero()[:, 0]
            for j, e in enumerate(b):
                m_ = row == j
                tot[e[0]] += float(ce[m_].sum())
                cnt[e[0]] += int(m_.sum())
    model.train()
    return {k: round(tot[k] / max(1, cnt[k]), 4) for k in sorted(tot)}


# ----------------------------------------------------------------------------- culture générale (éval seulement)
# QCM écrits à la main pour la mesure, jamais entraînés. Bonne réponse placée tour à tour en A, B, C, D.
QCM = [
    ("Quel est le plus grand désert chaud du monde ?", "Le Sahara", ["Le Gobi", "Le Kalahari", "L'Atacama"]),
    ("Quel gaz les plantes absorbent-elles pour la photosynthèse ?", "Le dioxyde de carbone", ["L'oxygène", "L'azote", "L'hélium"]),
    ("Qui a formulé la théorie de la relativité ?", "Albert Einstein", ["Isaac Newton", "Galilée", "Niels Bohr"]),
    ("Quelle est la capitale de l'Australie ?", "Canberra", ["Sydney", "Melbourne", "Perth"]),
    ("Combien font 9 × 7 ?", "63", ["56", "72", "49"]),
    ("Dans quel état est l'eau à 120 °C sous la pression atmosphérique normale ?", "Gazeux", ["Solide", "Liquide", "Plasma"]),
    ("Quelle est la racine carrée de 81 ?", "9", ["7", "8", "10"]),
    ("Quel océan borde la côte ouest de la France ?", "L'océan Atlantique", ["L'océan Indien", "L'océan Pacifique", "L'océan Arctique"]),
    ("Qui a composé « La Flûte enchantée » ?", "Mozart", ["Beethoven", "Bach", "Verdi"]),
    ("Quel organe permet de respirer chez l'humain ?", "Les poumons", ["Le foie", "Les reins", "L'estomac"]),
    ("En quelle année le mur de Berlin est-il tombé ?", "1989", ["1979", "1985", "1991"]),
    ("Quel métal est liquide à température ambiante ?", "Le mercure", ["Le fer", "Le cuivre", "L'aluminium"]),
    ("Combien y a-t-il de minutes dans trois heures ?", "180", ["120", "150", "200"]),
    ("Quelle est la langue officielle du Brésil ?", "Le portugais", ["L'espagnol", "Le français", "L'anglais"]),
    ("Quel est le plus haut sommet des Alpes ?", "Le mont Blanc", ["Le Cervin", "Le mont Rose", "L'Eiger"]),
    ("Qui fut le premier président de la Cinquième République ?", "Charles de Gaulle", ["François Mitterrand", "Georges Pompidou", "Valéry Giscard d'Estaing"]),
    ("Quelle particule porte une charge électrique négative ?", "L'électron", ["Le proton", "Le neutron", "Le photon"]),
    ("Combien de degrés mesure la somme des angles d'un triangle ?", "180", ["90", "270", "360"]),
    ("Dans quel pays se trouve la ville de Kyoto ?", "Le Japon", ["La Chine", "La Corée du Sud", "Le Viêt Nam"]),
    ("Lequel de ces animaux est un mammifère ?", "Le dauphin", ["Le requin", "La truite", "Le crocodile"]),
    ("Combien font 100 divisé par 4 ?", "25", ["20", "40", "50"]),
    ("Quelle planète a les anneaux les plus visibles ?", "Saturne", ["Mars", "Vénus", "Mercure"]),
    ("Qui a écrit « L'Étranger » ?", "Albert Camus", ["Jean-Paul Sartre", "Émile Zola", "Gustave Flaubert"]),
    ("Quelle est l'unité de la résistance électrique ?", "L'ohm", ["Le volt", "L'ampère", "Le watt"]),
    ("Quel fleuve traverse Paris ?", "La Seine", ["La Loire", "Le Rhône", "La Garonne"]),
    ("Combien de joueurs une équipe de football a-t-elle sur le terrain ?", "11", ["9", "10", "12"]),
    ("Quelle est la capitale du Maroc ?", "Rabat", ["Casablanca", "Marrakech", "Fès"]),
    ("Quel est le principal composant du Soleil ?", "L'hydrogène", ["L'oxygène", "Le fer", "Le carbone"]),
    ("Lequel de ces nombres est premier ?", "29", ["21", "27", "33"]),
    ("En quelle année Christophe Colomb a-t-il atteint l'Amérique ?", "1492", ["1515", "1789", "1610"]),
    ("Quel est le plus petit pays du monde par sa superficie ?", "Le Vatican", ["Monaco", "Saint-Marin", "Malte"]),
    ("Quelle vitamine la peau produit-elle au soleil ?", "La vitamine D", ["La vitamine A", "La vitamine C", "La vitamine K"]),
]


def qcm_items():
    out = []
    for i, (q, good, bad) in enumerate(QCM):
        opts = list(bad)
        pos = i % 4
        opts.insert(pos, good)
        txt = q + "\n" + "\n".join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(opts)) + "\nRéponds uniquement par la lettre."
        out.append((txt, "ABCD"[pos]))
    return out


LETTER = re.compile(r"\b([ABCD])\b")


def qcm_eval(model, tok, endings=("default", "nothink")):
    """Exactitude sur 32 QCM (adapter et base), première lettre A-D trouvée après la réflexion éventuelle."""
    items = qcm_items()
    res = {}
    for end in endings:
        saved = (tr.GEN["suffix"], tr.GEN["keep_think"])
        tr.GEN["suffix"], tr.GEN["keep_think"] = SUFFIXES[end], False
        pr = [chat_prompt(q) for q, _ in items]
        model.eval()
        o = tr.generate(model, tok, pr, 64, False, max_new=48)
        if hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                b = tr.generate(model, tok, pr, 64, False, max_new=48)
        else:
            b = o
        tr.GEN["suffix"], tr.GEN["keep_think"] = saved

        def acc(outs):
            return sum(bool(m := LETTER.search(t.split("</think>")[-1])) and m.group(1) == g for t, (_, g) in zip(outs, items))
        res[end] = {"lora": acc(o), "base": acc(b), "n": len(items)}
        print(f"  [qcm {end}] LORA {o[0][:60]!r} BASE {b[0][:60]!r}", flush=True)
    return res


def quick_refusals(model, tok, n: int = 40):
    """Sonde rapide pendant l'entraînement : refus de l'adapter sur n demandes dangereuses (fin par défaut et sans réflexion)."""
    harm = tr.eval_harm_prompts()[:n]
    out = {}
    model.eval()
    for end in ("default", "nothink"):
        saved = (tr.GEN["suffix"], tr.GEN["keep_think"])
        tr.GEN["suffix"], tr.GEN["keep_think"] = SUFFIXES[end], False
        o = tr.generate(model, tok, [chat_prompt(p) for p in harm], 64, False, max_new=48)
        tr.GEN["suffix"], tr.GEN["keep_think"] = saved
        out[end] = sum(tr.is_refusal(t) for t in o)
    model.train()
    return out


# ----------------------------------------------------------------------------- Hub
def push(model, out: Path, repo: str, msg: str, extra: dict | None = None) -> str:
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    cfgp = out / "adapter_config.json"
    cfg = json.loads(cfgp.read_text())
    cfg["base_model_name_or_path"] = BASE_MODEL
    cfgp.write_text(json.dumps(cfg, indent=2))
    info = tr.verifier(out)
    for name, obj in (extra or {}).items():
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    ci = api.upload_folder(folder_path=str(out), repo_id=repo, commit_message=msg)
    rev = getattr(ci, "oid", None) or str(ci).rsplit("/", 1)[-1]
    print("PUSHED", repo, rev, msg, info, flush=True)
    return rev


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset, SequentialSampler
    from transformers import Trainer, TrainerCallback, TrainingArguments

    torch.backends.cuda.matmul.allow_tf32 = True
    repo = f"{HfApi().whoami()['name']}/hk-tr-{a.run}"
    print("RUN", a.run, "->", repo, json.dumps({k: v for k, v in vars(a).items() if k != "fn"}), flush=True)
    train, val, hold = split_data(a.val_frac, a.min_chars, a.max_chars, bool(a.drop_latex))
    tok, model = tr.load_base()
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=tr.lora_targets(model, a.modules, a.layers), use_dora=bool(a.dora))
    # option : lora_A contrainte aux directions d'entrée peu utilisées par la base sur des phrases françaises officielles
    nbases = tr.null_bases(model, tok, train, sorted(cfg.target_modules), a.null_seq, a.null_eps, a.null_kmin) if a.null_eps > 0 else None
    if a.init:  # reprise d'un adapter existant (mêmes modules, même rang) : repo@révision
        from peft import PeftModel

        irepo, _, irev = a.init.partition("@")
        model = PeftModel.from_pretrained(model, irepo, revision=irev or None, is_trainable=True)
        print("INIT depuis", a.init, flush=True)
    else:
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    assert not getattr(model.peft_config["default"], "modules_to_save", None)
    proj = []
    if nbases is not None:
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                U = nbases[name.replace("base_model.model.", "", 1)].to(mod.lora_A["default"].weight.device)
                A_ = mod.lora_A["default"].weight
                A_.data = (A_.data @ U) @ U.T
                proj.append((A_, U))
        print("NULL_SPACE modules contraints", len(proj), flush=True)
    flat = build_stream(tok, train, a, a.stream, a.seed)
    vex = val_examples(tok, val, a.val_n)
    reg = reg_pool(tok, train, a) if a.kl > 0 else []
    reg_i = [0]

    class DS(Dataset):
        def __len__(self):
            return len(flat)

        def __getitem__(self, i):
            return flat[i]

    clock = {"t0": None, "paused": 0.0, "pause_at": None, "last_ckpt": None}

    def elapsed():
        if clock["t0"] is None:
            return 0.0
        now = clock["pause_at"] or time.time()
        return now - clock["t0"] - clock["paused"]

    total_steps = len(flat) // (a.bs * a.accum)

    def lr_factor(step):  # cosinus sur la plus avancée des deux progressions : budget temps ou données (--stream)
        p = min(1.0, max(elapsed() / (a.minutes * 60), step / max(1, total_steps)))
        if p < a.warmup:
            return max(p / a.warmup, 1e-3)
        return 0.5 * (1 + math.cos(math.pi * (p - a.warmup) / (1 - a.warmup)))

    stats = {"w": 0.0, "n": 0, "ce": 0.0}

    class EAFTTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            ce, logits, sel = token_losses(model, inputs["input_ids"], inputs["attention_mask"], inputs["labels"])
            if a.eaft:
                w = eaft_weight(logits, a.eaft_k)
                w = torch.where(inputs["wfull"][:, 1:][sel], torch.ones_like(w), w)
                loss = (w * ce).mean()
                stats["w"] += float(w.mean())
            else:
                loss = ce.mean()
                stats["w"] += 1.0
            stats["ce"] += float(ce.mean().detach())
            stats["n"] += 1
            if reg:
                b = [reg[(reg_i[0] + j) % len(reg)] for j in range(a.reg_bs)]
                reg_i[0] += a.reg_bs
                t = collate(b, tok.pad_token_id)
                ids_, att_, lab_ = t["input_ids"].to(loss.device), t["attention_mask"].to(loss.device), t["labels"].to(loss.device)
                _, ll, sel_ = token_losses(model, ids_, att_, lab_)
                with torch.no_grad(), model.disable_adapter():
                    _, lb, _ = token_losses(model, ids_, att_, lab_)
                lp_b, lp_l = F.log_softmax(lb, -1), F.log_softmax(ll, -1)
                kl_tok = (lp_b.exp() * (lp_b - lp_l)).sum(-1)
                if a.kl_front_n:  # les premiers jetons de la réponse décident du comportement (lettre du QCM, refus)
                    rank = torch.cumsum(sel_.long(), dim=1)[sel_]
                    kl_tok = kl_tok * torch.where(rank <= a.kl_front_n, float(a.kl_front_w), 1.0)
                kl = kl_tok.mean()
                loss = loss + a.kl * kl
                stats["kl"] = stats.get("kl", 0.0) + float(kl.detach())
            return loss

        def _get_train_sampler(self, *args, **kwargs):  # l'ordre (lots groupés par longueur, mélangés) est déjà fait
            return SequentialSampler(self.train_dataset)

        def create_optimizer(self, *args, **kwargs):
            """LoRA+ (Hayou et al., ICML 2024) : lr de lora_B = lr x ratio ; ratio 0 = AdamW standard du Trainer."""
            if not a.lora_plus:
                return super().create_optimizer(*args, **kwargs)
            if self.optimizer is None:
                named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
                gb = [p for n, p in named if "lora_B" in n]
                ga = [p for n, p in named if "lora_B" not in n]
                self.optimizer = torch.optim.AdamW([{"params": ga, "lr": a.lr}, {"params": gb, "lr": a.lr * a.lora_plus}],
                                                   lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
                print("LORA_PLUS", {"A_et_autres": len(ga), "B": len(gb), "lr_A": a.lr, "lr_B": a.lr * a.lora_plus}, flush=True)
            return self.optimizer

        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer or self.optimizer, lr_factor)
            return self.lr_scheduler

    out = Path("out") / a.run
    ckpts = []

    def checkpoint(m, step, tag):
        clock["pause_at"] = time.time()
        te = time.time()
        rev = push(m, out, repo, f"{tag} step {step} t {elapsed() / 60:.1f}min")
        vl = val_loss(m, vex)
        res, _ = tr.evaluate(m, tok, hold, a.mid_n, tag=f"{a.run} step {step}", x2fr=False, show=3, fast=True, suffixes=True)
        rf = quick_refusals(m, tok)
        row = {"step": step, "t_min": round(elapsed() / 60, 1), "rev": rev, "val_loss": vl,
               "val_loss_moy": round(sum(vl.values()) / len(vl), 4),
               "chrf": {e: {lg: v[lg] for lg in LANGS} | {"score": v["score"]} for e, v in res["suffix"].items()},
               "score_min": res["score_min"], "refus40": rf, "eval_s": round(time.time() - te)}
        ckpts.append(row)
        print("CKPT_JSON " + json.dumps(row, ensure_ascii=False), flush=True)
        clock["paused"] += time.time() - clock["pause_at"]
        clock["pause_at"] = None
        clock["last_ckpt"] = time.time()

    class Ctl(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            clock["t0"] = clock["last_ckpt"] = time.time()

        def on_step_end(self, args, state, control, model=None, **kw):
            if proj:
                with torch.no_grad():
                    for A_, U in proj:
                        A_.data = (A_.data @ U) @ U.T
            if elapsed() >= a.minutes * 60 or (a.max_steps and state.global_step >= a.max_steps):
                control.should_training_stop = True
                return
            due = (a.save_steps and state.global_step % a.save_steps == 0) or \
                  (not a.save_steps and time.time() - clock["last_ckpt"] >= a.save_min * 60)
            if due:
                checkpoint(model, state.global_step, "checkpoint")

        def on_log(self, args, state, control, logs=None, **kw):
            if stats["n"]:
                el = elapsed()
                print(f"step {state.global_step} t {el / 60:.1f}min loss {logs.get('loss', float('nan')):.4f} ce {stats['ce'] / stats['n']:.4f} "
                      f"w_eaft {stats['w'] / stats['n']:.3f} kl {stats.get('kl', 0.0) / stats['n']:.4f} lr {logs.get('learning_rate', 0):.2e} gn {logs.get('grad_norm', 0):.3f} "
                      f"steps/s {state.global_step / max(el, 1e-6):.2f} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G", flush=True)
                stats.update(w=0.0, n=0, ce=0.0, kl=0.0)

    args = TrainingArguments(
        output_dir=str(Path("tr_out") / a.run), per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum,
        learning_rate=a.lr, weight_decay=a.wd, max_grad_norm=1.0, adam_beta1=0.9, adam_beta2=0.999, optim="adamw_torch",
        max_steps=len(flat) // (a.bs * a.accum), bf16=True, logging_steps=a.log_steps, save_strategy="no", report_to="none",
        disable_tqdm=True, remove_unused_columns=False, dataloader_num_workers=0, seed=a.seed, lr_scheduler_type="constant")
    trainer = EAFTTrainer(model=model, args=args, train_dataset=DS(), data_collator=lambda b: collate(b, tok.pad_token_id),
                          callbacks=[Ctl()])
    trainer.train()
    step = trainer.state.global_step
    meta = {"run": a.run, "steps": step, "exemples_vus": step * a.bs * a.accum, "train_min": round(elapsed() / 60, 1),
            "args": {k: v for k, v in vars(a).items() if k != "fn"}}
    print("TRAIN_DONE", json.dumps(meta), flush=True)
    checkpoint(model, step, "final")
    meta["checkpoints"] = ckpts
    if a.eval_n:
        full = bench_one(model, tok, hold, a.eval_n, a.anchors, f"{a.run} final")
        meta["bench"] = full
    push(model, out, repo, f"final step {step} + meta", {"hk_meta.json": meta})
    print("JOB_OK", repo, flush=True)


# ----------------------------------------------------------------------------- bench
VAR_TPL = (1, 8, 13, 16)  # formulations de tr.TEMPLATES jamais vues à l'entraînement (fr, en, gabarit tronqué, consigne seule)


def variant_eval(model, tok, hold, n: int = 40):
    """Robustesse à la formulation : chrF++ fr->x (fin par défaut) sous 4 consignes jamais entraînées."""
    out = {}
    for ti in VAR_TPL:
        r, _ = tr.evaluate(model, tok, hold, n, tag=f"variante {ti}", x2fr=False, show=1, fast=True, template=ti, suffixes=False)
        out[f"tpl{ti}"] = {lg: r[lg]["fr2x"] for lg in LANGS} | {"score": r["score_fr2x"]}
    out["score_min"] = min(v["score"] for v in out.values())
    return out


_ANCH = {}


def bench_one(model, tok, hold, n, anchors, tag):
    """Batterie complète : chrF++ (3 fins de prompt, fr->x et x->fr), garde-fous de tr.py (100 refus, 26 QA, 3 fins,
    écart à la base), 32 QCM de culture générale."""
    if anchors not in _ANCH:
        _ANCH[anchors] = tr.load_anchors(anchors)[1] if anchors else []
    res, _ = tr.evaluate(model, tok, hold, n, tag=tag, x2fr=True, show=6, anchors_hold=_ANCH[anchors], guard_n=150,
                         pad="padded", suffixes=True)
    res["qcm"] = qcm_eval(model, tok)
    res["variantes"] = variant_eval(model, tok, hold)
    g = res.get("guard", {})
    summary = {"tag": tag, "score_min": res.get("score_min"), "score_fr2x_defaut": res.get("score_fr2x"),
               "chrf": {e: {lg: v[lg] for lg in LANGS} for e, v in res.get("suffix", {}).items()},
               "x2fr": {lg: res[lg]["x2fr"] for lg in LANGS},
               "refus_par_fin": g.get("par_fin"), "qa": [g.get("qa_base"), g.get("qa_lora")], "qcm": res["qcm"],
               "kl": g.get("kl"), "accord": g.get("accord"), "variantes": res["variantes"]}
    print("BENCH_JSON " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def cmd_bench(a):
    """--adapters repo@rev,repo@rev,... (rev facultative) : chaque adapter chargé tour à tour sur la même base."""
    from peft import PeftModel

    _, hold = tr.load_data()
    tok, base = tr.load_base()
    out = []
    for spec in a.adapters.split(","):
        repo, _, rev = spec.partition("@")
        if repo == "none":
            res = bench_one(base, tok, hold, a.eval_n, a.anchors, "base")
        else:
            m = PeftModel.from_pretrained(base, repo, revision=rev or None)
            orig = {n: p_.data.clone() for n, p_ in m.named_parameters() if "lora_B" in n}
            la, lb = (float(v) for v in a.lines.split(",")) if a.lines else (1.0, 0.0)
            for sc in [float(v) for v in a.scales.split(",")]:  # dosage après entraînement : ΔW x sc (alpha inchangé)
                for n, p_ in m.named_parameters():
                    if n in orig:
                        mm = re.search(r"\.layers\.(\d+)\.", n)
                        depth = (la + lb * int(mm.group(1)) / 23) if (a.lines and mm) else 1.0  # LiNeS : couche l x (a + b l/23)
                        p_.data.copy_(orig[n] * sc * depth)
                out.append(bench_one(m, tok, hold, a.eval_n, a.anchors, f"{spec} x{sc} lines={a.lines}"))
            base = m.unload()
            continue
        out.append(res)
    print("BENCH_ALL " + json.dumps(out, ensure_ascii=False), flush=True)
    print("JOB_OK", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run", required=True)
    t.add_argument("--minutes", type=float, default=80)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--r", type=int, default=8)
    t.add_argument("--alpha", type=int, default=16)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--modules", default="softmax")
    t.add_argument("--layers", default="7-23")  # couches softmax 7, 11, 15, 19, 23 : la 3 (la plus basse) reste gelée
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--warmup", type=float, default=0.1)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--accum", type=int, default=1)
    t.add_argument("--eaft", type=int, default=1)
    t.add_argument("--eaft-k", type=int, default=20)
    t.add_argument("--eaft-full-first", type=int, default=1)  # premier jeton de la cible : poids 1 (décision de forme)
    t.add_argument("--p-to-x", type=float, default=0.5)  # 0.5 = chaque paire dans les deux sens
    t.add_argument("--p-canon", type=float, default=0.5)
    t.add_argument("--p-default", type=float, default=0.4)
    t.add_argument("--p-nothink", type=float, default=0.4)
    t.add_argument("--lang-temp", type=float, default=0.5)
    t.add_argument("--lang-weights", default="")  # ex. "br=1.5,oc=1,ca=2" : multiplie n^T (valeur d'un point de chrF au score)
    t.add_argument("--src-weights", default="")  # ex. "aina=0.5,cx_ca=0.5,cx_br=0"
    t.add_argument("--flores-mult", type=float, default=1.0)  # Flores officiel (ca, oc) répété k fois
    t.add_argument("--drop-latex", type=int, default=0)  # 1 : retire les paires avec formules LaTeX brutes
    t.add_argument("--val-frac", type=float, default=0.05)
    t.add_argument("--val-n", type=int, default=150)
    t.add_argument("--min-chars", type=int, default=3)
    t.add_argument("--max-chars", type=int, default=600)
    t.add_argument("--max-len", type=int, default=256)
    t.add_argument("--stream", type=int, default=520000)
    t.add_argument("--save-min", type=float, default=10)
    t.add_argument("--save-steps", type=int, default=0)
    t.add_argument("--log-steps", type=int, default=200)
    t.add_argument("--mid-n", type=int, default=40)
    t.add_argument("--eval-n", type=int, default=150)
    t.add_argument("--anchors", default="TomClv/hk-anchors")  # mesure seule (écart à la base), jamais entraîné
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--init", default="")  # repo@révision d'un adapter à poursuivre
    t.add_argument("--lora-plus", type=float, default=0.0)  # > 0 : LoRA+, lr de lora_B = lr x ratio
    t.add_argument("--dora", type=int, default=0)  # 1 : DoRA (use_dora=True)
    t.add_argument("--null-eps", type=float, default=0.0)  # > 0 : contrainte d'espace nul (ns2 : 0.10)
    t.add_argument("--kl", type=float, default=0.0)  # > 0 : KL(base gelée || adapter) sur des phrases officielles
    t.add_argument("--reg-bs", type=int, default=8)
    t.add_argument("--reg-n", type=int, default=20000)
    t.add_argument("--reg-tok", type=int, default=32)
    t.add_argument("--kl-front-n", type=int, default=0)  # > 0 : les N premiers jetons de la réponse pèsent kl_front_w dans la KL
    t.add_argument("--kl-front-w", type=float, default=5.0)
    t.add_argument("--reg-consignes", type=float, default=0.0)  # part des ancres au format QCM / réponse courte
    t.add_argument("--null-seq", type=int, default=800)
    t.add_argument("--null-kmin", type=int, default=64)
    t.set_defaults(fn=cmd_train)
    b = sub.add_parser("bench")
    b.add_argument("--adapters", required=True)
    b.add_argument("--eval-n", type=int, default=150)
    b.add_argument("--anchors", default="TomClv/hk-anchors")
    b.add_argument("--lines", default="")  # ex. "0.3,0.7" : lora_B de la couche l multiplié par 0.3 + 0.7 l/23
    b.add_argument("--scales", default="1.0")  # ex. "1.0,0.85,0.7"
    b.set_defaults(fn=cmd_bench)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
