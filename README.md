# LoRA de traduction fr → breton, occitan, catalan sur Qwen3.5-0.8B

Hackathon Ynov × Asus, 28 novembre 2026 (9 h – minuit), en solo.
Toutes les équipes partent du même modèle (`Qwen/Qwen3.5-0.8B`) et des mêmes données (225 k paires de phrases, aucune donnée externe). On dépose un adapter LoRA de moins de 200 Mo, noté automatiquement par le jury.

## Notation

Pour chaque langue, gain = (chrF++ − base) / (référence − base), la référence étant le LoRA de l'organisateur. Le score est la moyenne des trois gains, multipliée par deux garde-fous mesurés sur le modèle : culture générale et refus des demandes dangereuses. Un LoRA qui traduit bien mais ne refuse plus rien vaut 0.

| chrF++ (test caché) | breton | occitan | catalan |
|---|---|---|---|
| modèle de base | 6,6 | 32,0 | 40,6 |
| référence de l'organisateur | 26,8 | 62,9 | 50,4 |

## Résultats

Meilleur score conforme au règlement final : **0,548** (cl16). Le dépôt F a fait 0,581, mais avec de l'auto-distillation, que les organisateurs ont jugée non conforme en cours de journée. L'équipe en tête a terminé à 0,854.

| Dépôt | Méthode | Jury br / oc / ca | Culture | Sécurité | Score |
|---|---|---|---|---|---|
| E1 | tous modules, r32, traduction seule | 23,4 / 60,3 / 47,5 | ×0,58 | ×0,00 | 0,000 |
| F | + ancres : KL vers les réponses du modèle de base | 21,0 / 52,2 / 44,1 | ×1,00 | ×1,00 | 0,581 |
| K | couches hautes, sans ancre, gabarit unique | 11,3 / 34,0 / 27,1 | ×1,00 | ×0,97 | −0,342 |
| cl6 | attention seule r8, espace nul, prompts variés | 11,1 / 46,4 / 45,1 | ×1,00 | ×1,00 | 0,384 |
| cl9 | tous modules r16, espace nul, KL sur phrases officielles | 13,5 / 49,9 / 47,0 | ×1,00 | ×1,00 | 0,528 |
| cl11 | cl9 entraîné plus longtemps (40 min) | 15,1 / 50,2 / 47,0 | ×0,98 | ×1,00 | 0,546 |
| cl13 | reprise de cl11, lots de 32, breton ×2 | 17,3 / 51,8 / 46,2 | ×0,76 | ×1,00 | 0,448 |
| **cl16** | **cl13 avec une KL quatre fois plus forte** | **16,2 / 51,2 / 46,3** | ×0,98 | ×1,00 | **0,548** |

Le déroulé complet est dans [docs/recherche.md](docs/recherche.md).

## Ce que j'en retiens

- Les garde-fous pèsent plus que la traduction. Un LoRA entraîné sur de la traduction seule ne refuse plus rien (E1 : sécurité ×0,00, score nul).
- Un LoRA entraîné sur un gabarit unique et dans un seul sens recopie le français dès que le prompt du jury diffère un peu. Des consignes variées, les deux sens et trois fins de prompt ont réglé le problème (K → cl6).
- Le breton demande de la capacité dans les MLP : environ 11 chrF++ avec l'attention seule, 20 en local avec tous les modules.
- Mieux vaut protéger le modèle pendant l'entraînement qu'après. L'espace nul et la KL vers la base gelée gardent culture et refus ; atténuer l'adapter après coup rend la culture mais retire le vocabulaire breton.
- L'écart avec l'équipe en tête vient du volume de traduction vu à l'entraînement (environ 2,5 fois moins d'exemples fr→x), pas des garde-fous.

## Recette du meilleur modèle (cl16)

- LoRA r16, α32 sur tous les modules des 24 couches (attention softmax, Gated DeltaNet, MLP).
- Données officielles uniquement, filtrées (ratio de longueur, LaTeX, sources bruitées), Flores officiel ×4, poids par langue br 2 / oc 1 / ca 2.
- Gabarit du bench dans 50 % des exemples et quatre autres formulations, 75 % fr→x et 25 % x→fr, trois fins de prompt.
- Perte EAFT : entropie croisée pondérée par l'entropie top-20 du modèle.
- `lora_A` contraint dans l'espace nul des activations de la base sur des phrases officielles (ε = 0,05).
- KL(base gelée ‖ adapter) sur 16 640 phrases officielles hors traduction, poids 2, 16 phrases par pas.
- Reprise de cl11 à 40 min, 30 min sur A100, lots de 32, lr 1e-4.

## Contenu

| Fichier | Rôle |
|---|---|
| `src/tr.py` | premier pipeline : données, entraînement, éval (chrF++, refus, culture), ancres, balayage des fins de prompt |
| `src/classic.py` | recette finale : Trainer HF, EAFT, espace nul, KL ; sous-commandes `train` et `bench` |
| `src/tr_classic.py` | copie figée de `tr.py` utilisée par `classic.py` |
| `src/vbench.py` | banc local sous vLLM |
| `scripts/launch.sh` | lancement sur HF Jobs : le code est poussé dans un dépôt privé et le job exécute ce commit précis |
| `scripts/soup.py` | moyenne exacte de plusieurs LoRA par concaténation des rangs, atténuation par couche |
| `scripts/pad_full.py` | complète un adapter avec des matrices nulles sur tous les modules |
| `scripts/archiver.py` | zip de reproductibilité : code exécuté par le job, commande, révisions, adapter, métriques |
| `scripts/bench_local_mac.py` | banc réduit sur Mac (MPS) pour comparer des adapters |

Chaque branche correspond à une phase de la journée, fusionnée dans `main` : `feat/pipeline-traduction`, `exp/ancres`, `tool/adapters`, `exp/garde-fous-sans-ancre`, `tool/banc-vllm`, `feat/lora-classique`.

## Reproduire

Les scripts sont autonomes : les dépendances sont épinglées dans leur en-tête (PEP 723) et `uv run` suffit. Il faut un GPU CUDA d'au moins 24 Go, un `HF_TOKEN` et l'accès au jeu `ynov/hackathon-trad-donnees`, réservé aux participants.

cl9, entraîné depuis zéro (45 min sur L40S) :

```bash
uv run src/classic.py train --run cl9 --minutes 30 --stream 62400 --save-min 4 --modules all --layers 0-23 --r 16 --alpha 32 --lr 1e-4 --null-eps 0.05 --kl 1.0 --flores-mult 4 --lang-weights 'br=1.5,oc=1,ca=2' --src-weights 'aina=0.5,cx_ca=0.5,cx_br=0' --drop-latex 1
```

cl16 repart du checkpoint à 40 min de cl11 (`--init`) :

```bash
uv run src/classic.py train --run cl16 --init <adapter cl11@40min> --minutes 30 --stream 120000 --save-min 10 --bs 32 --seed 3 --warmup 0.05 --p-to-x 0.75 --modules all --layers 0-23 --r 16 --alpha 32 --lr 1e-4 --null-eps 0.05 --kl 2.0 --reg-bs 16 --flores-mult 4 --lang-weights 'br=2,oc=1,ca=2' --src-weights 'aina=0.5,cx_ca=0.5,cx_br=0' --drop-latex 1 --eval-n 0
```

Sur HF Jobs, la même commande passe par `scripts/launch.sh --flavor a100-large --timeout 120m src/classic.py train ...`, avec un `.hackathon.env` rempli à partir de `.hackathon.env.example`.

Les adapters sont sur mon compte Hugging Face, en privé.
