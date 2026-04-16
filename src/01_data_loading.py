"""
Etape 1 — Chargement et jointure des donnees
Concatene les pages OCR par document, joint avec les metadonnees CSV,
et sauvegarde un DataFrame propre en parquet.
"""

import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# --- Chemins ---
PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "archelect_search-2.csv"
TEXT_DIR = PROJECT_DIR / "arkindex_archelec" / "text_files"
OUTPUT_PATH = PROJECT_DIR / "data" / "corpus_joined.parquet"

YEARS = ["1958", "1962", "1967", "1968", "1973", "1978", "1981", "1988", "1993"]


def load_metadata(csv_path: Path) -> pd.DataFrame:
    """Charge le CSV de metadonnees et extrait l'annee depuis la date."""
    df = pd.read_csv(csv_path, dtype=str)
    df["year"] = df["date"].str[:4]
    # Garder uniquement les legislatives
    df = df[df["contexte-election"] == "législatives"].copy()
    return df


def load_texts(text_dir: Path, years: list[str]) -> pd.DataFrame:
    """
    Charge tous les fichiers texte PF et concatene les pages
    appartenant au meme document.

    Convention de nommage :
      EL{code}_L_{year}_{month}_{dept}_{circo}_{tour}_PF_{page}.txt

    Un document = toutes les pages partageant le meme prefixe avant _PF_.
    L'id de jointure avec le CSV = prefixe + _PF_01 (premiere page).
    """
    documents = defaultdict(list)

    for year in years:
        leg_dir = text_dir / year / "legislatives"
        if not leg_dir.exists():
            continue
        for fpath in sorted(leg_dir.iterdir()):
            fname = fpath.stem  # sans .txt
            if "_PF_" not in fname:
                continue
            # Extraire le prefixe du document et le numero de page
            prefix, page_str = fname.rsplit("_PF_", 1)
            try:
                page_num = int(page_str)
            except ValueError:
                continue
            documents[prefix].append((page_num, fpath))

    print(f"  {len(documents)} documents uniques a reconstituer")
    rows = []
    for prefix, pages in tqdm(documents.items(), desc="  Concatenation"):
        # Trier par numero de page et concatener
        pages.sort(key=lambda x: x[0])
        texte_complet = ""
        for _, fpath in pages:
            texte_complet += fpath.read_text(encoding="utf-8", errors="replace")

        # L'id CSV correspond a la premiere page
        csv_id = f"{prefix}_PF_01"
        rows.append({
            "id_doc": prefix,
            "csv_id": csv_id,
            "n_pages": len(pages),
            "texte_complet": texte_complet,
        })

    return pd.DataFrame(rows)


def join_data(df_meta: pd.DataFrame, df_texts: pd.DataFrame) -> pd.DataFrame:
    """Joint les textes avec les metadonnees via l'id."""
    df = df_texts.merge(
        df_meta,
        left_on="csv_id",
        right_on="id",
        how="inner",
    )

    # Colonnes utiles
    cols_to_keep = [
        "id_doc", "csv_id", "n_pages", "texte_complet",
        "year", "date", "contexte-tour", "departement", "departement-nom",
        "departement-insee", "identifiant de circonscription",
        "titulaire-nom", "titulaire-prenom", "titulaire-sexe",
        "titulaire-age", "titulaire-age-tranche", "titulaire-profession",
        "titulaire-soutien",
    ]
    cols_available = [c for c in cols_to_keep if c in df.columns]
    df = df[cols_available].copy()

    # Ajouter le nombre de mots
    df["n_mots"] = df["texte_complet"].str.split().str.len()

    return df


def main():
    print("Chargement des metadonnees CSV...")
    df_meta = load_metadata(CSV_PATH)
    print(f"  {len(df_meta)} entrees legislatives dans le CSV")

    print("Chargement et concatenation des textes OCR...")
    df_texts = load_texts(TEXT_DIR, YEARS)
    print(f"  {len(df_texts)} documents reconstitues")

    print("Jointure textes <-> metadonnees...")
    df = join_data(df_meta, df_texts)
    print(f"  {len(df)} documents avec metadonnees")

    # Stats rapides
    print("\n--- Resume ---")
    print(df.groupby("year").agg(
        n_docs=("id_doc", "count"),
        mots_moyen=("n_mots", "mean"),
        mots_total=("n_mots", "sum"),
    ).to_string())

    print(f"\nSoutiens uniques: {df['titulaire-soutien'].nunique()}")
    print(f"Non mentionnes: {(df['titulaire-soutien'] == 'non mentionné').sum()}")

    # Sauvegarde
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSauvegarde: {OUTPUT_PATH}")
    print(f"Taille: {OUTPUT_PATH.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
