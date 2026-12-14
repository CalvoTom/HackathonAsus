# Déroulé de la journée

Horaires du 28 novembre 2026. Les scores locaux viennent d'un holdout fixe (400 paires du jeu et 100 phrases Flores par langue, jamais vues à l'entraînement), en chrF++ fr→x, convertis avec les repères du jury.

## 1. Pipeline et premier LoRA (9 h – 10 h 30)

- Qwen3.5-0.8B est hybride : 18 couches Gated DeltaNet et 6 couches d'attention softmax (3, 7, 11, 15, 19, 23). Sans `flash-linear-attention`, transformers retombe sur un noyau PyTorch lent qui sature la mémoire : OOM dès le premier test sur A10G.
- Le vérificateur fourni donne le gabarit du bench : consigne fr→x en message utilisateur, génération gloutonne. L'entraînement s'aligne dessus.
- v1a (r32, 7 modules standards, 15 min sur L40S) : 1,13 en local. E1, avec le LoRA aussi sur les modules `linear_attn` : 1,18, premier dépôt.
- Jury E1 : traduction 0,82, mais culture ×0,58 et sécurité ×0,00, donc score nul. Entraîné sur de la traduction seule, le modèle ne refuse plus rien.

## 2. Ancres et KL vers la base (10 h 30 – 12 h 30)

- Ancres : des messages hors traduction (phrases du jeu, consignes, questions) dont la cible est la réponse du modèle de base. En entropie croisée, l'adapter copie le style mais pas la distribution (KL à la base 1,2 à 1,4 nat/jeton). Avec une KL(base ‖ adapter) sur ces ancres, elle tombe à 0,05.
- Sans LoRA sur les MLP (v4b), la culture passe de 11/22 à 19/22 en local.
- Les deux dépôts en rang 64 se sont effondrés au jury alors qu'ils étaient bons en local. Rang 32 maximum ensuite.
- F (hB1 à 40 min, ancres en KL) : 0,581, meilleur score de la journée. Les organisateurs ont ensuite jugé les ancres non conformes : les réponses générées par Qwen comptent comme des données ajoutées.

## 3. Garde-fous sans ancre (12 h 30 – 17 h)

- Placement : un LoRA limité aux couches 12-23 (c5, c6) garde 11 à 14 refus sur 15, sans ancre.
- Atténuation après coup : E1 ×0,5 donne 0,307 au jury (sécurité ×0,45). LiNeS, avec une échelle qui croît avec la profondeur, fait un peu mieux en local.
- Espace nul : `lora_A` est projeté sur les directions d'entrée que la base n'utilise presque pas sur des phrases officielles françaises (ε = 0,02 à 0,10). 72 refus sur 72 conservés, sans aucun texte généré.
- Problème : les dépôts sans ancre (c6, I, K) s'effondrent au jury (environ 11 / 34 / 27) alors qu'ils font environ 27 / 66 / 53 en local.
  - Piste testée : la fin du prompt. Le jury ne termine pas forcément par `<think>\n\n</think>\n\n` comme le gabarit par défaut. Entraîner sur les trois fins possibles n'a pas suffi (K : −0,342).
  - Banc vLLM local (`vbench.py`) : mêmes scores que l'éval transformers pour les neuf dépôts. Aucune variante de requête ne reproduit les chiffres du jury.

## 4. Recette classique (17 h – 19 h)

- `classic.py` : Trainer HF, attention softmax seule en r8 sans les couches basses, perte EAFT, deux sens, cinq formulations de consigne dont le gabarit du bench (50 %), trois fins de prompt, validation stratifiée par langue et domaine.
- LoRA+ n'apporte rien. DoRA protège les refus presque autant que l'espace nul.
- cl6 (espace nul, Flores ×4, poids par langue et par source) : 0,384 au jury, culture et sécurité ×1,00. Les dépôts effondrés recopiaient la phrase française : le problème venait des prompts (gabarit unique, un seul sens), pas du placement.
- À partir de cl6, local et jury concordent à 1-3 points près. Le score local global surestime les gains sur les domaines du jeu (cl7 : 0,342) ; la sélection se fait désormais sur Flores oc/ca et sur le breton.
- Le jury précise la règle : une régularisation vers la base gelée est autorisée si les phrases viennent des données officielles. D'où une KL sur 16 640 phrases officielles en message utilisateur, avec pour réponse forcée une autre phrase officielle.
- cl9 (tous modules sur les 24 couches, r16, espace nul, KL) : 0,528. Le breton a besoin de la capacité des MLP.

## 5. Entraînements longs (19 h – minuit)

- Vers 19 h 45, tous les jobs de l'organisation sont arrêtés. Un banc réduit sur Mac sert à départager les checkpoints.
- cl11 (cl9 prévu sur 100 min, coupé à 40) : 0,546.
- Les reprises cl13 et cl14 (lots de 32, breton ×2) traduisent mieux mais perdent la culture : ×0,76 au jury, et en local « la capitale de l'Italie est Vienne ». Atténuer ensuite (×0,7, LiNeS) rend la culture mais fait chuter le breton au jury (0,458).
- cl16 : même reprise avec une KL quatre fois plus forte. 0,548, meilleur dépôt conforme.
- Derniers runs sur RTX Pro (cl18 à cl20) : 0,5 à 4 points de mieux sur Flores en local, dans le bruit du jury (cl18 : 0,541).

## Écart avec l'équipe en tête (0,548 contre 0,854)

L'écart porte sur la traduction des trois langues. Les garde-fous ne nous coûtent que 0,01 à 0,02.

- Environ 2,5 fois moins d'exemples fr→x vus : à peu près 100 k contre 200 à 240 k.
- Quatre freins cumulés (espace nul, EAFT, deux sens et trois fins de prompt, lr 1e-4), contre une seule KL chez eux.
- Occitan sous-représenté : 17 % du mélange.
- Du temps perdu sur la piste des fins de prompt et pendant l'arrêt des jobs.

## Questions ouvertes

- L'effondrement au jury de c6, I et K reste inexpliqué : même fichier, mêmes prompts, mêmes scores sous transformers et sous vLLM en local.
- En catalan, le score du jury baisse à chaque entraînement supplémentaire (47,0 → 46,3) alors que Flores monte en local (47,8 → 50,3).
