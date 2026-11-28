# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=1.0"]
# ///
"""Archive de reproductibilité d'un modèle : code exact du job, commande, révisions des données et du modèle de base,
adapter produit et métriques, dans un zip autonome (à fournir aux organisateurs pour réentraîner le modèle).

    uv run scripts/archiver.py <job_id> [--rev <révision de l'adapter>] [--note "déposé 18:40"]

Le code vient du commit épinglé par scripts/launch.sh dans le dépôt privé HK_CODE_REPO (le même que celui exécuté par
le job), pas de src/ local qui a pu changer depuis.
"""
import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DATA_REPO = "ynov/hackathon-trad-donnees"


def job_info(job_id: str) -> dict:
    out = subprocess.run(["hf", "jobs", "inspect", job_id, "--namespace", "ynov", "--json"], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    return d[0] if isinstance(d, list) else d


def local_imports(path: Path, available: set[str]) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return {m for m in mods if m in available}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job_id")
    p.add_argument("--rev", default="", help="révision de l'adapter sur le Hub (défaut : dernière)")
    p.add_argument("--note", default="")
    p.add_argument("--post", default="", help="dossier du dépôt réellement envoyé si l'adapter a été post-traité (dosage)")
    p.add_argument("--post-cmd", default="", help="commande de post-traitement (ex. soup.py ... --lines 0.3,0.7)")
    a = p.parse_args()

    info = job_info(a.job_id)
    cmd = info.get("command") or []
    i = cmd.index("_")
    code_repo, code_rev, script, args = cmd[i + 1], cmd[i + 2], cmd[i + 3], cmd[i + 4:]
    run = args[args.index("--run") + 1] if "--run" in args else a.job_id[:8]
    api = HfApi()
    user = api.whoami()["name"]
    adapter_repo = f"{user}/hk-tr-{run}"
    rev = a.rev or api.model_info(adapter_repo).sha
    stamp = rev[:8]
    name = f"{run}_{stamp}"
    print(f"job {a.job_id} -> run {run}, code {code_repo}@{code_rev[:8]}, adapter {adapter_repo}@{stamp}")

    tmp = Path(tempfile.mkdtemp())
    pkg = tmp / name
    (pkg / "code").mkdir(parents=True)
    (pkg / "adapter").mkdir()
    # 1. code exact du job : le script et les modules locaux qu'il importe (fermeture)
    src = Path(snapshot_download(code_repo, revision=code_rev, allow_patterns=["*.py"], local_dir=tmp / "src_all"))
    avail = {f.stem for f in src.glob("*.py")}
    todo, keep = [Path(script).stem], set()
    while todo:
        m = todo.pop()
        if m in keep:
            continue
        keep.add(m)
        todo += list(local_imports(src / f"{m}.py", avail) - keep)
    for m in sorted(keep):
        shutil.copy(src / f"{m}.py", pkg / "code" / f"{m}.py")
    shutil.copy(ROOT / "scripts" / "launch.sh", pkg / "code" / "launch.sh")
    # 2. adapter produit et métadonnées du run
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy(hf_hub_download(adapter_repo, fn, revision=rev), pkg / "adapter" / fn)
    # hk_meta.json : celui du commit « + meta » le plus proche APRÈS la révision archivée (un même dépôt peut recevoir
    # plus tard les poussées d'un autre run du même nom : ne jamais prendre la dernière version du dépôt)
    hist = api.list_repo_commits(adapter_repo)  # du plus récent au plus ancien
    ids = [c.commit_id for c in hist]
    k = ids.index(rev)
    rev_msg = hist[k].title
    meta_rev = next((hist[j].commit_id for j in range(k, -1, -1) if "meta" in hist[j].title), None)
    meta = {}
    if meta_rev:
        meta = json.loads(Path(hf_hub_download(adapter_repo, "hk_meta.json", revision=meta_rev)).read_text())
        if meta.get("args", {}).get("run") != run:
            raise SystemExit(f"hk_meta.json de {meta_rev[:8]} n'appartient pas au run {run}")
        (pkg / "hk_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print("hk_meta.json pris au commit", meta_rev[:8], hist[[c.commit_id for c in hist].index(meta_rev)].title)
    else:
        print("pas de hk_meta.json après la révision", rev[:8])
    # 2 bis. run poursuivi depuis un autre adapter (--init repo@rév) : on embarque l'adapter de départ
    init_note = ""
    if "--init" in args:
        irepo, _, irev = args[args.index("--init") + 1].partition("@")
        (pkg / "init_adapter").mkdir()
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(hf_hub_download(irepo, fn, revision=irev or None), pkg / "init_adapter" / fn)
        args = [x if x != args[args.index("--init") + 1] else "../init_adapter" for x in args]
        init_note = (f"\n**Run poursuivi** depuis l'adapter `{irepo}@{irev}` (copie dans `init_adapter/`, passé à `--init`). "
                     f"Cet adapter de départ a sa propre archive dans `archives/INDEX.md` (même code, sa propre commande).\n")
    # 3. révisions des entrées (le job a pris « main » au moment du lancement)
    data_sha = api.dataset_info(DATA_REPO).sha
    model_sha = api.model_info(BASE_MODEL).sha
    created = info.get("created_at", "")
    dur = (info.get("status") or {})
    flavor = info.get("flavor", "")
    argline = " ".join(f"'{x}'" if re.search(r"[\s,=]", x) and not x.startswith("--") else x for x in args)
    (pkg / "commande.txt").write_text(
        f"# Job HF {a.job_id} ({flavor}), lancé le {created}\n"
        f"# Code : {code_repo} @ {code_rev}\n\n"
        f"# Sur HF Jobs (même chemin que pendant le hackathon) :\n"
        f"scripts/launch.sh --flavor {flavor} --timeout 120m src/{script} {argline}\n\n"
        f"# Sur n'importe quelle machine avec un GPU CUDA (≥ 24 Go) et uv :\n"
        f"cd code && HF_TOKEN=... uv run {script} {argline}\n", encoding="utf-8")
    post_note = ""
    if a.post:  # le dépôt envoyé = adapter entraîné + post-traitement sans entraînement (dosage par couche)
        (pkg / "depot_envoye").mkdir()
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(Path(a.post) / fn, pkg / "depot_envoye" / fn)
        shutil.copy(ROOT / "scripts" / "soup.py", pkg / "code" / "soup.py")
        with (pkg / "commande.txt").open("a", encoding="utf-8") as f:
            f.write(f"\n# Post-traitement (aucun entraînement) appliqué à adapter/ pour obtenir depot_envoye/ :\n{a.post_cmd}\n")
        post_note = (f"\n**Dépôt envoyé = adapter post-traité** : `depot_envoye/` est obtenu à partir de `adapter/` par `{a.post_cmd}` "
                     f"(`code/soup.py`, dosage sans entraînement ni donnée).\n")
    bench = meta.get("bench") or {}
    readme = f"""# Modèle `{run}` — archive de reproductibilité

{a.note}
{init_note}{post_note}
- Adapter LoRA : `{adapter_repo}` révision `{rev}` ({rev_msg}) — copie dans `adapter/`.
- Modèle de base : `{BASE_MODEL}` (révision main au moment de l'archive : `{model_sha}`).
- Données : `{DATA_REPO}`, fichier `donnees.jsonl` (révision main au moment de l'archive : `{data_sha}`). Aucune autre donnée.
- Code : `code/{script}` et ses modules locaux ({", ".join(sorted(f"{m}.py" for m in keep))}), copiés depuis `{code_repo}@{code_rev}`, c'est-à-dire exactement ce qu'a exécuté le job `{a.job_id}`.
  Dépendances épinglées dans l'en-tête PEP 723 du script (`uv run` les installe).
- Matériel : HF Jobs `{flavor}`, statut {dur}.

## Réentraîner

Voir `commande.txt`. Le script télécharge lui-même le modèle de base et `donnees.jsonl`, fait le nettoyage, le split et
l'échantillonnage (graine fixe), entraîne puis pousse chaque checkpoint sur `<utilisateur>/hk-tr-{run}` ; le dernier
commit « final step … » correspond à `adapter/`. Le budget est en minutes (`--minutes`) **et** en exemples
(`--stream`) : à matériel égal on retombe sur le même nombre de pas.

## Arguments

```json
{json.dumps(meta.get("args", {}), ensure_ascii=False, indent=1)}
```

## Résultats de l'éval locale en fin de job

```json
{json.dumps(bench, ensure_ascii=False, indent=1)}
```
"""
    (pkg / "README.md").write_text(readme, encoding="utf-8")
    out_dir = ROOT / "archives"
    out_dir.mkdir(exist_ok=True)
    zpath = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(tmp))
    idx = out_dir / "INDEX.md"
    if not idx.exists():
        idx.write_text("# Archives de reproductibilité\n\n| Archive | Run | Adapter | Code | Job | Note | Créée |\n|---|---|---|---|---|---|---|\n", encoding="utf-8")
    with idx.open("a", encoding="utf-8") as f:
        f.write(f"| `{zpath.name}` | {run} | `{adapter_repo}@{stamp}` | `{code_rev[:8]}` | `{a.job_id}` | {a.note} | {datetime.now():%H:%M} |\n")
    shutil.rmtree(tmp)
    print("ARCHIVE", zpath, f"{zpath.stat().st_size / 1e6:.1f} Mo", sorted(keep))


if __name__ == "__main__":
    sys.exit(main())
