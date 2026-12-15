"""Noms des populations : nom du code (variantes de outils/ligue.py) <-> nom du rapport (rapport/rapport.tex).

Le code, les journaux et les résultats bruts des tournois (elo*.json, resultats*.json, ancres.json…) gardent les noms
du code : A, B, C_STAB, PRINC_SP… Tout ce qu'on lit (dossiers, figures, site, appli) porte les noms du rapport :
SP, SP_SAUV, POP_STAB, AIDES_SP… Ce module est la seule table de correspondance.

    >>> rapport("C_STAB_AZ")            # suffixe d'algorithme gardé
    'POP_STAB_AZ'
    >>> code("AIDES_SP_NC")
    'PRINC_SP_NC'
    >>> run_rapport("PRINC_SP_b8M_s3_gpu")
    'AIDES_SP_b8M_s3_gpu'
    >>> agent_rapport("C_STAB_s2@8M+M32x8")
    'POP_STAB_s2@8M+M32x8'
    >>> fiche_agent("B_s2@1M")["population"], fiche_agent("pgx")["population"]
    ('SP_SAUV', None)
"""
import re

# populations du rapport (sections 4 et 5)
POPULATIONS = {
    "A": "SP",                    # self-play
    "B": "SP_SAUV",               # self-play + 16 sauvegardes
    "C": "POP",                   # population de 4 membres
    "C_STAB": "POP_STAB",         # POP + MB + PBT + ADAPT + MOY
    "PRINC": "AIDES",             # principal + 3 aides copiées, pool PFSP
    "PRINCN": "AIDES_NEUFS",      # aides repartant de poids aléatoires
    "PRINC2": "AIDES_2",          # deux aides seulement
    "PRINC_SP": "AIDES_SP",       # AIDES sans les blocs contre le pool
    "PRINC_AIDES": "AIDES_SEULS",  # le principal ne joue que contre ses aides
}
# essais préliminaires (annexe « Essais préliminaires ») qui ont un nom dans le rapport ; les autres gardent le leur
ESSAIS = {
    "B50": "SP_SAUV50", "BPFSP": "SP_SAUV_PFSP", "AZ": "SP_PGX", "BAZ": "SP_SAUV_PGX", "C_MB": "POP_MB",
    "C_PBT": "POP_PBT", "C_ADAPT": "POP_ADAPT", "C_MOY": "POP_MOY", "C_EMA": "POP_EMA", "C_STAB_SM": "POP_STAB_SM",
    "CENT": "POP_ENT", "PRINCMIX": "AIDES_MIX",
}
NOM = {**POPULATIONS, **ESSAIS}
CODE = {v: k for k, v in NOM.items()}
assert len(CODE) == len(NOM)

# description courte de chaque population, telle que le rapport la présente (site, appli, légendes)
DESCRIPTION = {
    "SP": "self-play",
    "SP_SAUV": "self-play + 16 sauvegardes de l'agent",
    "POP": "population de 4 membres",
    "POP_STAB": "population de 4 stabilisée (MB, PBT, ADAPT, MOY)",
    "AIDES": "un principal + 3 aides, sauvegardes",
    "AIDES_NEUFS": "comme AIDES, aides repartant de zéro",
    "AIDES_2": "comme AIDES, avec 2 aides",
    "AIDES_SP": "comme AIDES, sans les sauvegardes",
    "AIDES_SEULS": "le principal ne joue que contre ses aides",
}

# suffixes d'algorithme ou de réglage ajoutés au nom de la population (gardés tels quels)
ALGORITHMES = {"": "PPO", "_AZ": "AlphaZero", "_NC": "PPO sans clip", "_A2C": "A2C", "_A2C_ENT": "A2C, entropie 0,05"}

_RUN = re.compile(r"^(?P<var>.+?)_b(?P<budget>[\d.]+M)_s(?P<graine>\d+)(?P<reste>(_gpu)?)$")
_AGENT = re.compile(r"^(?P<var>.+?)_s(?P<graine>\d+)@(?P<reste>.*)$")


def _traduire(nom, table):
    """Plus long préfixe de `nom` présent dans `table` (seul ou suivi de « _ »), remplacé ; sinon nom inchangé."""
    for k in sorted(table, key=len, reverse=True):
        if nom == k or nom.startswith(k + "_"):
            return table[k] + nom[len(k):]
    return nom


def rapport(var):
    """Nom de variante du code -> nom du rapport : 'C_STAB_AZ' -> 'POP_STAB_AZ', 'HOF' -> 'HOF'."""
    return _traduire(var, NOM)


def code(nom):
    """Nom du rapport -> nom de variante du code : 'POP_STAB_AZ' -> 'C_STAB_AZ'."""
    return _traduire(nom, CODE)


def variante_du_run(run):
    """'C_STAB_AZ_b8M_s0_gpu' -> 'C_STAB_AZ' ; None si ce n'est pas un dossier de run."""
    m = _RUN.match(run)
    return m["var"] if m else None


def run_rapport(run):
    """Dossier de run : 'C_STAB_AZ_b8M_s0_gpu' -> 'POP_STAB_AZ_b8M_s0_gpu' (les autres noms ne changent pas)."""
    m = _RUN.match(run)
    return f"{rapport(m['var'])}_b{m['budget']}_s{m['graine']}{m['reste']}" if m else run


def run_code(run):
    """Inverse de run_rapport : 'POP_STAB_AZ_b8M_s0_gpu' -> 'C_STAB_AZ_b8M_s0_gpu'."""
    m = _RUN.match(run)
    return f"{code(m['var'])}_b{m['budget']}_s{m['graine']}{m['reste']}" if m else run


def agent_rapport(nom):
    """Joueur du tournoi : 'C_STAB_s2@8M+M32x8' -> 'POP_STAB_s2@8M+M32x8' (références inchangées : 'pgx', 'glouton'…)."""
    m = _AGENT.match(nom)
    return f"{rapport(m['var'])}_s{m['graine']}@{m['reste']}" if m else nom


def fiche_agent(nom):
    """Joueur du tournoi -> ce qu'on affiche : 'C_STAB_s2@8M' -> population POP_STAB, graine 2, budget 8M, description.

    Les références (« pgx », « glouton »…) n'ont pas de population (None)."""
    m = _AGENT.match(nom)
    if not m:
        return dict(population=None, graine=None, budget=None, description=None)
    pop = rapport(m["var"])
    return dict(population=pop, graine=int(m["graine"]), budget=m["reste"], description=DESCRIPTION.get(pop))


def population_et_algorithme(var):
    """'C_STAB_AZ' -> ('POP_STAB', 'AlphaZero') ; 'PRINC_SP_NC' -> ('AIDES_SP', 'PPO sans clip')."""
    for suf in sorted(ALGORITHMES, key=len, reverse=True):
        if suf and var.endswith(suf) and var[: -len(suf)] in NOM:
            return NOM[var[: -len(suf)]], ALGORITHMES[suf]
    return rapport(var), "PPO"


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=False)
    print("\n".join(f"{k:14s} {v}" for k, v in NOM.items()))
