"""
Etape 2 — Classification gauche/droite des partis
Mappe titulaire-soutien vers un bord politique simplifie.
"""

import pandas as pd
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_DIR / "data" / "corpus_joined.parquet"
OUTPUT_PATH = PROJECT_DIR / "data" / "corpus_classified.parquet"

# --- Dictionnaire de classification des partis individuels ---
# Categories : gauche, droite, extreme_gauche, extreme_droite, ecologiste, autre
PARTY_MAP = {
    # --- GAUCHE ---
    "Parti socialiste": "gauche",
    "Parti socialiste unifié": "gauche",
    "Mouvement des radicaux de gauche": "gauche",
    "Radicaux de gauche": "gauche",
    "Mouvement de la gauche radicale": "gauche",
    "Socialiste": "gauche",
    "socialiste": "gauche",
    "socialistes": "gauche",
    "Parti radical-socialiste": "gauche",
    "Fédération de la gauche démocrate et socialiste": "gauche",
    "Convention des institutions républicaines": "gauche",
    "Mouvement des citoyens": "gauche",
    "Union démocratique bretonne": "gauche",
    "Parti socialiste démocrate": "gauche",
    "Choisir la cause des femmes": "gauche",
    "Union démocratique du travail": "gauche",
    "Mouvement démocratique et socialiste de France": "gauche",

    # --- EXTREME GAUCHE ---
    "Parti communiste français": "extreme_gauche",
    "Lutte ouvrière": "extreme_gauche",
    "Ligue communiste révolutionnaire": "extreme_gauche",
    "Ligue communiste": "extreme_gauche",
    "Parti des travailleurs": "extreme_gauche",
    "Alliance européenne des travailleurs": "extreme_gauche",
    "Nouveau parti anticapitaliste": "extreme_gauche",
    "Organisation communiste des travailleurs": "extreme_gauche",

    # --- DROITE ---
    "Rassemblement pour la République": "droite",
    "Union pour la démocratie française": "droite",
    "Républicains indépendants": "droite",
    "Parti républicain": "droite",
    "Centre des démocrates sociaux": "droite",
    "Centre national des indépendants et paysans": "droite",
    "Centre national des indépendants": "droite",
    "Union des républicains de progrès": "droite",
    "Union des démocrates pour la République": "droite",
    "Union des démocrates pour la Ve République": "droite",
    "Centre Démocratie et Progrès": "droite",
    "Mouvement réformateur": "droite",
    "Réformateurs": "droite",
    "Parti radical": "droite",
    "Fédération des républicains de progrès": "droite",
    "Mouvement pour le socialisme par la participation": "droite",
    "Union des jeunes pour le progrès": "droite",
    "Centre féminin d'études et d'information Femmes Avenir": "droite",
    "Nouveau contrat social": "droite",
    "Progrès et liberté": "droite",
    "Mouvement des démocrates": "droite",
    "Centre démocrate": "droite",
    "Centre démocrate et républicain": "droite",
    "Radicaux-socialistes": "droite",  # post-scission 1972, branche droite
    "centre indépendant": "droite",
    "indépendants": "droite",
    "Démocratie chrétienne": "droite",
    "Union des gaullistes de progrès": "droite",
    "giscardien de progrès": "droite",
    "gaulliste": "droite",
    "divers droite": "droite",
    "Parti des forces nouvelles": "extreme_droite",

    # Gauche supplementaire
    "Comités Juquin": "extreme_gauche",
    "Comités communistes pour l'autogestion": "extreme_gauche",
    "Comités d'initiative pour une nouvelle politique à gauche": "gauche",
    "Front progressiste": "gauche",
    "Fédération socialiste": "gauche",
    "Radical de gauche": "gauche",
    "Solidarité écologie gauche alternative": "ecologiste",
    "Parti communiste réunionnais": "extreme_gauche",
    "communistes": "extreme_gauche",
    "sans étiquette": "autre",
    "sans parti politique": "autre",
    "Parti du ras le bol": "autre",

    # Partis Ve Republique initiale (1958-1968)
    "Union pour la nouvelle République": "droite",  # UNR, gaulliste
    "Parti socialiste Section française de l'Internationale ouvrière": "gauche",  # SFIO
    "Mouvement républicain populaire": "droite",  # MRP, centriste-chretien
    "Républicain indépendant": "droite",
    "Union pour la nouvelle République;Républicains sociaux": "droite",
    "Rassemblement démocratique": "gauche",  # radicaux
    "Comité d'action pour la Ve République": "droite",
    "Union pour la nouvelle République;Convention républicaine": "droite",
    "Indépendants et paysans": "droite",
    "Progrès et démocratie moderne": "droite",  # centristes
    "Union pour la nouvelle République;Républicain social": "droite",
    "Union pour la nouvelle République-Union démocratique du travail": "droite",
    "Union pour la nouvelle République;Indépendants et paysans": "droite",
    "Républicains sociaux": "droite",
    "Convention républicaine": "droite",
    "Républicain social": "droite",
    "Union démocratique du travail": "droite",
    "Mouvement Technique et démocratie": "autre",
    "républicain": "autre",

    # --- EXTREME DROITE ---
    "Front national": "extreme_droite",
    "Action royaliste": "extreme_droite",

    # --- ECOLOGISTE ---
    "Verts": "ecologiste",
    "Génération écologie": "ecologiste",
    "Ecologie les Verts": "ecologiste",
    "Ecologie occitane": "ecologiste",
    "Aix écologie": "ecologiste",
    "Les Verts": "ecologiste",
    "Mouvement d'écologie politique": "ecologiste",

    # --- AUTRE / INCLASSABLE ---
    "non mentionné": "non_mentionne",
    "indépendant": "autre",
    "libre": "autre",
    "apolitique": "autre",
    "hors des partis": "autre",
}

# Mapping bord simplifie pour la regression binaire
BORD_BINAIRE = {
    "gauche": "gauche",
    "extreme_gauche": "gauche",
    "droite": "droite",
    "extreme_droite": "droite",
    "ecologiste": None,       # exclu de la regression binaire
    "non_mentionne": None,
    "autre": None,
}


def classify_party(soutien: str) -> str:
    """
    Classe un label titulaire-soutien (possiblement composite avec ';')
    vers une categorie politique.
    """
    if pd.isna(soutien) or soutien == "non mentionné":
        return "non_mentionne"

    # Lookup direct
    if soutien in PARTY_MAP:
        return PARTY_MAP[soutien]

    # Label composite : splitter sur ';' et classifier chaque composant
    parts = [p.strip() for p in soutien.split(";")]
    categories = set()
    for part in parts:
        cat = PARTY_MAP.get(part)
        if cat and cat not in ("non_mentionne", "autre"):
            categories.add(cat)

    if len(categories) == 1:
        return categories.pop()
    elif len(categories) > 1:
        # Coalition mixte — prendre la categorie majoritaire
        cat_counts = Counter(PARTY_MAP.get(p, "autre") for p in parts)
        cat_counts.pop("autre", None)
        cat_counts.pop("non_mentionne", None)
        if cat_counts:
            return cat_counts.most_common(1)[0][0]
    return "autre"


def main():
    df = pd.read_parquet(INPUT_PATH)
    print(f"Documents charges: {len(df)}")

    # Classification detaillee
    df["categorie_politique"] = df["titulaire-soutien"].apply(classify_party)

    # Bord binaire
    df["bord"] = df["categorie_politique"].map(BORD_BINAIRE)

    # --- Stats ---
    print("\n=== Repartition par categorie politique ===")
    cat_counts = df["categorie_politique"].value_counts()
    for cat, n in cat_counts.items():
        print(f"  {cat:<20} {n:>5} ({100*n/len(df):.1f}%)")

    print("\n=== Repartition bord binaire ===")
    bord_counts = df["bord"].value_counts(dropna=False)
    for bord, n in bord_counts.items():
        label = bord if bord else "exclu (None)"
        print(f"  {label:<20} {n:>5} ({100*n/len(df):.1f}%)")

    print("\n=== Par annee et bord ===")
    ct = pd.crosstab(df["year"], df["bord"], dropna=False)
    print(ct.to_string())

    # Documents non classes
    non_classes = df[df["categorie_politique"] == "autre"]
    if len(non_classes) > 0:
        print(f"\n=== Soutiens non classes ({len(non_classes)}) ===")
        for s, c in non_classes["titulaire-soutien"].value_counts().head(20).items():
            print(f"  {c:>3}  {s}")

    # Sauvegarde
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSauvegarde: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
