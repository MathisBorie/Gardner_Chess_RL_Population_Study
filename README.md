# Échecs de Gardner 5×5 : contre qui entraîner l'agent ?

Projet du cours INF8250AE (apprentissage par renforcement, Polytechnique Montréal).
Mathis Borie, Thomas Chanu, Zakariya Boumenad, Rahim Ouedraogo.

**▶ [Jouer contre nos IA](https://mathisborie.github.io/Gardner_Chess_RL_Population_Study/)** (dans le navigateur, rien à installer) ·
**[Rapport (PDF)](rapport/rapport.pdf)**

[![Jouer contre nos IA](docs/capture.png)](https://mathisborie.github.io/Gardner_Chess_RL_Population_Study/)

Nous entraînons des agents PPO aux échecs de Gardner ([Pgx](https://github.com/sotetsuk/pgx), JAX) avec un budget
fixe de 8 M demi-coups, et nous comparons les adversaires d'entraînement. Les agents sont classés par un tournoi
Elo de 362 896 parties (aléatoire = 0, 5 graines par population).

| Population | Contre qui l'agent s'entraîne | Elo à 8 M | écart à SP |
|---|---|---|---|
| SP | lui-même (self-play) | 551 ± 34 | — |
| SP_SAUV | lui-même, et 25 % du temps ses sauvegardes | **583 ± 23** | +32 |
| POP | les autres membres d'une population de 4 | 244 ± 60 | **−307** |
| POP_STAB | population de 4 stabilisée | 519 ± 28 | −32 |
| AIDES | lui-même, ses sauvegardes et 3 aides qui cherchent ses faiblesses | 512 ± 70 | −39 |
| AIDES_NEUFS | comme AIDES, aides repartant de zéro | 519 ± 34 | −32 |
| AIDES_2 | comme AIDES, avec 2 aides | 543 ± 23 | −8 |
| AIDES_SP | comme AIDES, sans les sauvegardes | 558 ± 10 | +7 |
| AIDES_SEULS | uniquement contre ses aides | 394 ± 26 | **−157** |
| SP + recherche (32 simulations) | — | **820 ± 57** | |
| *Modèle AlphaZero de Pgx (référence)* | — | *558* | |

- La population naïve s'effondre ; stabilisée, elle reste derrière le self-play, car chaque membre ne reçoit
  qu'un quart des données.
- Consacrer 25 % des parties à ses sauvegardes (SP_SAUV) donne la meilleure moyenne, sans que l'écart soit
  significatif sur 5 graines. Les aides n'apportent rien à ce budget.
- Ce qui rapporte le plus, c'est la recherche au moment de jouer : +245 Elo en moyenne, sans réentraîner.
- Avec AlphaZero à la place de PPO, le classement s'inverse : POP_STAB passe devant SP, même à mini-lots égaux
  (478 contre 393 avec des mini-lots de 512).

Les noms SP, SP_SAUV, POP… sont ceux du rapport. Dans le code et les fichiers JSON bruts, les versions gardent leur
nom historique (A, B, C…) : la correspondance est dans un seul fichier, [`outils/noms.py`](outils/noms.py).

| Rapport | SP | SP_SAUV | POP | POP_STAB | AIDES | AIDES_NEUFS | AIDES_2 | AIDES_SP | AIDES_SEULS |
|---|---|---|---|---|---|---|---|---|---|
| **Code** | A | B | C | C_STAB | PRINC | PRINCN | PRINC2 | PRINC_SP | PRINC_AIDES |

Un suffixe donne l'algorithme quand ce n'est pas PPO : `_AZ` (AlphaZero), `_NC` (PPO sans clip), `_A2C`.

## Organisation du dépôt

```
.
├── ppo/                      §5  Quelle distribution d'adversaires ? (PPO)
│   ├── SP/                       un dossier par population, un sous-dossier par run :
│   │   ├── SP_b8M_s0_gpu/          <population>_b<budget>_s<graine>[_gpu]
│   │   └── …
│   ├── SP_SAUV/  POP/  POP_STAB/  AIDES/  AIDES_NEUFS/  AIDES_2/  AIDES_SP/  AIDES_SEULS/
│   ├── recherche_au_jeu/     §7  la recherche MCTS au moment de jouer
│   └── rapport_intermediaire/
├── alphazero/                §8  la recherche pendant l'entraînement
│   ├── SP/  SP_SAUV/  POP/  POP_STAB/  AIDES_SP/
│   ├── mini_lots/                croisement des tailles de mini-lots
│   ├── convergence_32M_64M/      runs longs (32 M et 64 M)
│   ├── autres_variantes/
│   └── analyse_az.py
├── tournoi/                  §6  tournoi et classement Elo
│   ├── resultats/                elo.json, parties, tableaux croisés
│   ├── placements/               agents ajoutés après coup sur l'échelle commune
│   └── analyse_elo.py, placement_rapide.py, tableau_croise.py…
├── resultats_negatifs/
│   ├── ppo_sans_clip/            PPO sans clip (_NC)
│   └── a2c/                      étude A2C
├── essais_preliminaires/
│   ├── mini_etude/               self-play / sauvegardes / population à budget égal
│   └── campagne_cpu/         §9 et annexe : 28 variantes sur les CPU de Kaggle
├── rapport/                      rapport LaTeX, figures et tableaux (figures.py)
├── outils/                   §4  boîte à outils partagée (voir ci-dessous)
├── calcul/
│   ├── kaggle/                   pilote des noyaux Kaggle (pilote.py, etat.json)
│   └── modal/                    lancement sur GPU Modal (gpu_modal.py)
├── jouer/                        jouer en local, export des poids vers le site
├── docs/                         le site GitHub Pages
├── notebooks/                    prise en main : JAX et Pgx, PPO pédagogique
└── notes/                        documents de travail (comptes rendus, rapport proposé par Zakariya…)
```

`outils/` contient ce qui sert partout : réseau, jeu, adversaires, matchs, recherche MCTS, Elo, le moteur
d'entraînement (`ligue.py`), le moteur de tournoi (`tournoi_elo.py`), les chemins (`chemins.py`) et les noms
(`noms.py`). Les scripts ne codent aucun chemin en dur : `outils.chemins.taches("B_b8M_s*_gpu")` retrouve les runs de
SP_SAUV où qu'ils soient rangés.

[`notes/reorganisation_zakaria.md`](notes/reorganisation_zakaria.md) décrit la première réorganisation
(`experiences/` → dossiers numérotés). La seconde a renommé les dossiers selon le rapport :

| Avant | Maintenant |
|---|---|
| `1_mini_etude/` | `essais_preliminaires/mini_etude/` |
| `2_campagne_cpu/` | `essais_preliminaires/campagne_cpu/` |
| `3_versions_gpu/resultats/{modal,kaggle_gpu}/<code>_b8M_s<g>_gpu` | `ppo/<POPULATION>/<POPULATION>_b8M_s<g>_gpu` |
| `6_alphazero/resultats/modal/<code>_AZ_…` | `alphazero/<POPULATION>/…` (mini-lots, 32 M/64 M et autres à part) |
| `3_versions_gpu/rapport_versions.py` | `ppo/rapport_intermediaire/` |
| `4_tournoi_elo/` | `tournoi/` |
| `5_mcts_au_jeu/` | `ppo/recherche_au_jeu/` |
| `6_alphazero/` | `alphazero/` |
| `7_jouer/` | `jouer/` |
| `8_a2c/` | `resultats_negatifs/a2c/` |
| `2_campagne_cpu/{pilote.py, etat.json, PASSATION.md}` | `calcul/kaggle/` |
| `3_versions_gpu/gpu_modal.py` | `calcul/modal/` |

## Reproduire

```bash
pip install -e ".[tout]"      # outils/ + jax, flax, optax, pgx 2.6.0, mctx, dm-haiku, reportlab, modal
```

Entraîner une population (ici SP_SAUV, dont le nom dans le code est B, graine 0, points de contrôle à 1, 2 et 4 M) :

```bash
python -m outils.ligue train --var B --budget 8e6 --graine 0 --points 1e6 2e6 4e6 --out runs/SP_SAUV_s0
```

```bash
python -m outils.ligue liste  # toutes les versions et variantes
```

Sur GPU, les campagnes passent par `calcul/modal/gpu_modal.py` (Modal) et `calcul/kaggle/pilote.py` (Kaggle) ;
les runs rapatriés sont rangés d'eux-mêmes dans `ppo/<POPULATION>/` ou `alphazero/<POPULATION>/`.

Analyses, figures et rapport :

```bash
python tournoi/analyse_elo.py --fig tournoi/fig
```

```bash
python ppo/recherche_au_jeu/analyse_mcts.py --fig ppo/recherche_au_jeu/fig
```

```bash
python alphazero/analyse_az.py --fig alphazero/fig
```

```bash
python rapport/figures.py
```

```bash
cd rapport && latexmk -pdf rapport.tex
```

Jouer en local, ou régénérer le site :

```bash
python jouer/jouer.py
```

```bash
python jouer/export_web/exporter.py && node jouer/export_web/tests/test.mjs
```
