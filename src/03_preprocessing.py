"""
Etape 3 — Nettoyage OCR et preprocessing
Nettoie les artefacts OCR, normalise le texte, tokenise.
"""

import pandas as pd
import re
import unicodedata
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_DIR / "data" / "corpus_quality.parquet"
OUTPUT_PATH = PROJECT_DIR / "data" / "corpus_clean.parquet"


def clean_text(text: str) -> str:
    """Nettoie un texte OCR de profession de foi."""
    # Supprimer l'en-tete Sciences Po / CEVIPOF
    text = re.sub(r"Sciences Po\s*/\s*fonds CEVIPOF", "", text)

    # Supprimer les symboles de cases a cocher
    text = re.sub(r"[☐☒□■▪▫◻◼]", "", text)

    # Supprimer les mentions d'imprimerie en fin de texte
    # Pattern : "Imp..." ou "IMPRIMERIE..." suivi de texte jusqu'a la fin de ligne
    text = re.sub(
        r"(?:IMP(?:RIMERIE)?|Imp(?:rimerie)?|I\.M\.P\.|I\.C\.A\.)"
        r"[^\n]{0,100}$",
        "",
        text,
        flags=re.MULTILINE,
    )

    # Supprimer "Vu, le Candidat" / "Vu : les Candidats" en fin
    text = re.sub(r"Vu\s*[:,]?\s*l[ea]s?\s*[Cc]andidats?\.?\s*$", "", text, flags=re.MULTILINE)

    # Supprimer "REPUBLIQUE FRANÇAISE - LIBERTE - EGALITE - FRATERNITE"
    text = re.sub(
        r"R[ÉE]PUBLIQUE\s+FRAN[ÇC]AISE\s*[-–—]\s*LIBERT[ÉE]\s*[-–—]\s*[ÉE]GALIT[ÉE]\s*[-–—]?\s*FRATERNIT[ÉE]?",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Normaliser les espaces multiples et sauts de ligne
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)

    return text.strip()


def normalize_text(text: str) -> str:
    """Normalise le texte pour l'analyse (minuscules, ponctuation simplifiee)."""
    # Minuscules
    text = text.lower()

    # Normaliser les apostrophes et tirets
    text = re.sub(r"['ʼ`´']", "'", text)
    text = re.sub(r"[–—]", "-", text)

    # Supprimer la ponctuation sauf apostrophes et tirets internes aux mots
    text = re.sub(r"[^\w\s'-]", " ", text)

    # Normaliser les espaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text: str) -> list[str]:
    """Tokenisation simple par espaces apres normalisation."""
    return text.split()


def main():
    df = pd.read_parquet(INPUT_PATH)
    print(f"Documents charges: {len(df)}")

    # Filtrer les documents de mauvaise qualite OCR
    if "quality_keep" in df.columns:
        n_before = len(df)
        df = df[df["quality_keep"]].reset_index(drop=True)
        print(f"Filtre qualite OCR: {n_before - len(df)} documents exclus, {len(df)} retenus")

    # Nettoyage
    print("Nettoyage OCR...")
    df["texte_clean"] = df["texte_complet"].apply(clean_text)

    # Normalisation
    print("Normalisation...")
    df["texte_normalise"] = df["texte_clean"].apply(normalize_text)

    # Tokenisation
    print("Tokenisation...")
    df["tokens"] = df["texte_normalise"].apply(tokenize)
    df["n_tokens"] = df["tokens"].apply(len)

    # Stats
    print(f"\n--- Comparaison avant/apres nettoyage ---")
    print(f"Mots avant (moyenne): {df['n_mots'].mean():.0f}")
    print(f"Tokens apres (moyenne): {df['n_tokens'].mean():.0f}")
    print(f"Reduction moyenne: {100*(1 - df['n_tokens'].mean()/df['n_mots'].mean()):.1f}%")

    print(f"\nDistribution tokens par annee:")
    print(df.groupby("year")["n_tokens"].describe()[["count", "mean", "min", "50%", "max"]].to_string())

    # Verification : afficher un exemple avant/apres
    idx = df.sample(1, random_state=42).index[0]
    print(f"\n--- Exemple (index {idx}) ---")
    print(f"AVANT (200 premiers chars):")
    print(f"  {df.loc[idx, 'texte_complet'][:200]}")
    print(f"\nAPRES nettoyage (200 premiers chars):")
    print(f"  {df.loc[idx, 'texte_clean'][:200]}")
    print(f"\nAPRES normalisation (200 premiers chars):")
    print(f"  {df.loc[idx, 'texte_normalise'][:200]}")

    # Sauvegarde (sans la colonne tokens pour la taille du parquet)
    # On garde tokens en list dans le parquet
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSauvegarde: {OUTPUT_PATH}")
    print(f"Taille: {OUTPUT_PATH.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
