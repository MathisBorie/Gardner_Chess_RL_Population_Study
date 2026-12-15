"""Chemins du dépôt : l'arborescence suit les sections du rapport (rapport/rapport.tex).

Les dossiers de runs portent les noms du rapport (ppo/SP/SP_b8M_s0_gpu) ; les scripts, eux, désignent un run par son
nom de code (A_b8M_s0_gpu) : `taches` et `tache` font la traduction (outils/noms.py).
"""
import json
import os
import pathlib

from outils import noms

RACINE = pathlib.Path(__file__).resolve().parents[1]

OUTILS = RACINE / "outils"
RAPPORT = RACINE / "rapport"                                 # rapport final LaTeX
PPO = RACINE / "ppo"                                         # § Les populations : un dossier par population
RECHERCHE_AU_JEU = PPO / "recherche_au_jeu"                  # § Brancher un arbre de recherche derrière nos réseaux PPO
ALPHAZERO = RACINE / "alphazero"                             # § Les populations sur d'autres algorithmes : AlphaZero
TOURNOI = RACINE / "tournoi"                                 # § Le tournoi
NEGATIFS = RACINE / "resultats_negatifs"                     # § Autres résultats négatifs : sans clip, A2C
SANS_CLIP = NEGATIFS / "ppo_sans_clip"
A2C = NEGATIFS / "a2c"
ESSAIS = RACINE / "essais_preliminaires"                     # annexe « Essais préliminaires »
MINI_ETUDE = ESSAIS / "mini_etude"                           # étude préliminaire A / B / C
CAMPAGNE_CPU = ESSAIS / "campagne_cpu"                       # campagne exploratoire sur CPU (Kaggle), 28 variantes
CALCUL = RACINE / "calcul"                                   # annexe « Moyens de calcul » : lanceurs Kaggle et Modal
KAGGLE = CALCUL / "kaggle"
MODAL = CALCUL / "modal"
JOUER = RACINE / "jouer"                                     # appli locale + export vers le site
DOCS = RACINE / "docs"                                       # site GitHub Pages
NOTES = RACINE / "notes"                                     # documents de travail (revue, rapport proposé…)

LIGUE = OUTILS / "ligue.py"
AGENTS = JOUER / "agents"
ELO = TOURNOI / "resultats" / "elo.json"

# modèle AlphaZero de Pgx (gardner_chess_v0.ckpt), téléchargé à la demande ; dossier ignoré par git
BASELINES = pathlib.Path(os.environ.get("DOSSIER_PGX", RACINE / "baselines"))

# dossiers qui reçoivent les runs des campagnes GPU (un run = un dossier <population>_b<budget>_s<graine>_gpu)
DOSSIERS_RUNS_GPU = [*(d for d in sorted(PPO.iterdir()) if d.is_dir() and d.name in noms.CODE),
                     *(d for d in sorted(ALPHAZERO.iterdir()) if d.is_dir() and d.name in noms.CODE),
                     ALPHAZERO / "mini_lots", ALPHAZERO / "autres_variantes", SANS_CLIP, MODAL]


MINI_LOTS = {"A_AZ_MB", "A_AZ_MB512", "C_MB_AZ", "C_STAB_AZ_MB2048", "C_STAB_AZ_2048"}   # § La comparaison est-elle juste ?


def dossier_run_gpu(tid):
    """Dossier local d'un run d'après son nom de code : 'C_STAB_AZ_b8M_s0_gpu' -> alphazero/POP_STAB/POP_STAB_AZ_b8M_s0_gpu."""
    var = noms.variante_du_run(tid) or tid
    if var in noms.POPULATIONS:
        d = PPO / noms.rapport(var)
    elif var.endswith("_AZ") and var[:-3] in noms.POPULATIONS:
        d = ALPHAZERO / noms.rapport(var[:-3])
    elif var in MINI_LOTS:
        d = ALPHAZERO / "mini_lots"
    elif "_AZ" in var:
        d = ALPHAZERO / "autres_variantes"
    elif var.endswith("_NC"):
        d = SANS_CLIP
    elif "_A2C" in var:
        d = A2C / "resultats" / "runs"
    else:
        d = MODAL
    return d / noms.run_rapport(tid)


# ----------------------------------------------------------------------------- résultats bruts des runs
# Avant les réorganisations, tous les runs étaient sous experiences/runs_kaggle/<noyau>/<tâche>/ (noyau = ligue-0XX pour
# un noyau Kaggle, « modal » pour les runs GPU Modal, « tournoi » pour le tournoi Elo). Ces fonctions les parcourent
# tous, dans le même ordre qu'avant, et les désignent par leur ancien nom (nom de code).
def _origine_kaggle_gpu():
    """{nom de code du run: noyau} pour les runs GPU lancés sur Kaggle (ligue-059, ligue-060), d'après leurs bilans."""
    res = {}
    for f in sorted((KAGGLE / "noyaux").glob("*/bilan.json")):
        for t in json.loads(f.read_text()):
            res[t["id"]] = f.parent.name
    return res


def _index():
    """[(clé « noyau/nom de code », dossier actuel)] triée : tous les runs et tâches rapatriés."""
    res = []
    origine = _origine_kaggle_gpu()
    for d in DOSSIERS_RUNS_GPU:
        for p in d.iterdir() if d.is_dir() else []:
            if p.is_dir() and (noms.variante_du_run(p.name) or p.name.startswith("SMOKE")):
                c = noms.run_code(p.name)
                res.append((f"{origine.get(c, 'modal')}/{c}", p))
    for parent in [CAMPAGNE_CPU / "resultats", ALPHAZERO / "convergence_32M_64M", TOURNOI / "placements"]:
        for k in sorted(parent.glob("*-0*")):
            for p in k.iterdir():
                res.append((f"{k.name}/{noms.run_code(p.name)}", p))
    for p in (TOURNOI / "resultats").iterdir():
        res.append((f"tournoi/{p.name}", p))
    return sorted(res)


def taches(motif="*", fichier=None, noyau="*"):
    """Équivalent trié de glob("runs_kaggle/<noyau>/<motif>[/<fichier>]"), motif en noms de code : chemins (str).

    taches("A_b8M_s*_gpu")                -> les dossiers des runs SP à 8 M (ppo/SP/SP_b8M_s*_gpu)
    taches("*", "resume.json")            -> les resume.json de tous les runs
    taches("A_b8M_s*_gpu", noyau="modal") -> seulement ceux lancés sur Modal
    """
    import fnmatch
    res = []
    for cle, p in _index():
        k, nom = cle.split("/", 1)
        if not (fnmatch.fnmatchcase(k, noyau) and fnmatch.fnmatchcase(nom, motif)):
            continue
        if fichier is None:
            res.append(str(p))
        else:
            res += [str(q) for q in sorted(p.glob(fichier))]
    return res


def tache(chemin):
    """'ligue-039/TOURNOI_6_12' (ancien chemin sous runs_kaggle/, nom de code) -> dossier actuel."""
    for cle, p in _index():
        if cle == chemin:
            return p
    raise FileNotFoundError(chemin)


def nom_code(dossier):
    """Nom de code d'un dossier de run, quel que soit son nom sur le disque : '.../SP_A2C_b8M_s0_gpu' -> 'A_A2C_b8M_s0_gpu'."""
    return noms.run_code(pathlib.Path(dossier).name)


def lister_runs(dossier, motif="*"):
    """Dossiers de `dossier` dont le nom de code correspond au glob `motif`, triés par nom de code (chemins str).

    Marche que les runs portent le nom du rapport (dans le dépôt) ou le nom de code (sorties brutes de Kaggle/Modal)."""
    import fnmatch
    res = [(nom_code(p), str(p)) for p in pathlib.Path(dossier).iterdir() if p.is_dir()]
    return [p for n, p in sorted(res) if fnmatch.fnmatchcase(n, motif)]
