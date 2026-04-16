"""
Etape 2b - Evaluation de la qualite des donnees OCR

Calcule pour chaque document plusieurs indicateurs de qualite :
  - % de mots reconnus (dans le vocabulaire FastText)
  - Longueur en tokens
  - % de tokens courts (1-2 caracteres)
  - Ratio de caracteres non-alphabetiques
  - Score de qualite agrege

Produit :
  - Un DataFrame enrichi avec les scores de qualite par document
  - Des visualisations comparant la qualite par annee
  - Un filtre automatique pour exclure les documents trop degrades
"""

import pandas as pd
import numpy as np
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_DIR / "data" / "corpus_classified.parquet"
OUTPUT_PATH = PROJECT_DIR / "data" / "corpus_quality.parquet"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Dictionnaire leger de mots francais tres courants (~250 mots)
COMMON_WORDS = set("""
le la les de des du un une et en à au aux ce ces son ses nos vos mes ton
sa ma mon leur leurs se ne pas que qui il elle on nous vous ils elles je tu
est sont être avoir fait par pour sur avec dans plus mais ou où donc car ni si
tout tous toute toutes très bien aussi comme même sans sous entre vers chez
cette cet dont peut après avant encore autre autres peu puis
été faire dit lors non oui quand quel quelle quels quelles
ont sera avons notre votre faut doit déjà depuis
ainsi jusqu chaque ceux celles celui celle alors
pays france français politique national gouvernement état président
parti gauche droite candidat élection député vote électeurs
travail emploi chômage social famille école impôt europe liberté
sécurité immigration économie budget développement réforme
peuple nation république commune département région
homme femme enfant jeune avenir projet programme
droit droits loi justice paix guerre défense
prix logement santé éducation culture
nouveau nouveaux nouvelle nouvelles grand grande grands
premier première chaque plusieurs
année années mois jour temps vie monde
moins autant assez trop beaucoup
candidat candidats candidate ans monsieur madame
""".split())

YEAR_ORDER = ["1958", "1962", "1967", "1968", "1973", "1978", "1981", "1988", "1993"]
BORD_COLORS = {"gauche": "#E53935", "droite": "#1E88E5"}


def compute_quality_metrics(text: str) -> dict:
    """
    Calcule plusieurs indicateurs de qualite pour un texte OCR.
    """
    if not text or len(text) < 10:
        return {
            "n_chars": 0,
            "n_tokens": 0,
            "pct_known_words": 0.0,
            "pct_short_tokens": 0.0,
            "pct_non_alpha_chars": 1.0,
            "mean_token_length": 0.0,
            "quality_score": 0.0,
        }

    n_chars = len(text)
    text_lower = text.lower()

    # Tokens alphabetiques uniquement
    tokens = re.findall(r"[a-zàâäéèêëïîôùûüÿçœæ]+", text_lower)
    n_tokens = len(tokens)

    if n_tokens == 0:
        return {
            "n_chars": n_chars,
            "n_tokens": 0,
            "pct_known_words": 0.0,
            "pct_short_tokens": 0.0,
            "pct_non_alpha_chars": 1.0,
            "mean_token_length": 0.0,
            "quality_score": 0.0,
        }

    # % mots connus (dans la liste des mots francais courants)
    known = sum(1 for t in tokens if t in COMMON_WORDS)
    pct_known = known / n_tokens

    # % tokens courts (1-2 chars) - indicateur de fragmentation OCR
    short = sum(1 for t in tokens if len(t) <= 2)
    pct_short = short / n_tokens

    # % caracteres non-alphabetiques (bruit OCR : chiffres, symboles)
    alpha_chars = sum(1 for c in text_lower if c.isalpha() or c.isspace())
    pct_non_alpha = 1 - (alpha_chars / n_chars)

    # Longueur moyenne des tokens
    mean_len = np.mean([len(t) for t in tokens])

    # Score de qualite agrege (entre 0 et 1)
    # Plus % mots connus est haut, meilleur c'est
    # Plus % tokens courts / caracteres non-alpha est haut, moins bon c'est
    quality_score = (
        0.6 * pct_known +
        0.2 * (1 - pct_short) +
        0.1 * (1 - pct_non_alpha) +
        0.1 * min(mean_len / 5, 1.0)  # longueur moyenne idealement >= 5
    )

    return {
        "n_chars": n_chars,
        "n_tokens": n_tokens,
        "pct_known_words": pct_known,
        "pct_short_tokens": pct_short,
        "pct_non_alpha_chars": pct_non_alpha,
        "mean_token_length": mean_len,
        "quality_score": quality_score,
    }


def plot_quality_distributions(df: pd.DataFrame):
    """Fig : distribution de la qualite par annee."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Boxplot of % known words by year
    ax = axes[0, 0]
    data_box = [df[df["year"] == y]["pct_known_words"].values * 100 for y in YEAR_ORDER if y in df["year"].unique()]
    labels = [y for y in YEAR_ORDER if y in df["year"].unique()]
    bp = ax.boxplot(data_box, labels=labels, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#90CAF9")
    ax.set_ylabel("% known words")
    ax.set_title("Distribution of recognized-word rate by election", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # 2. Median quality score by year
    ax = axes[0, 1]
    median_quality = df.groupby("year")["quality_score"].median().reindex(YEAR_ORDER)
    mean_quality = df.groupby("year")["quality_score"].mean().reindex(YEAR_ORDER)
    x = range(len(YEAR_ORDER))
    ax.plot(x, median_quality.values, marker="o", color="#1E88E5", linewidth=2, label="Median")
    ax.plot(x, mean_quality.values, marker="s", color="#E53935", linewidth=2, label="Mean", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_ORDER)
    ax.set_ylabel("Quality score")
    ax.set_title("Quality score by election", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 3. Document length by year
    ax = axes[1, 0]
    data_box = [df[df["year"] == y]["n_tokens"].values for y in YEAR_ORDER if y in df["year"].unique()]
    bp = ax.boxplot(data_box, labels=labels, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#A5D6A7")
    ax.set_ylabel("Number of tokens")
    ax.set_title("Document length by election", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # 4. Quality score histograms per year
    ax = axes[1, 1]
    for i, year in enumerate(YEAR_ORDER):
        if year not in df["year"].unique():
            continue
        subset = df[df["year"] == year]["quality_score"]
        ax.hist(subset, bins=30, alpha=0.4, label=year, density=True)
    ax.set_xlabel("Quality score")
    ax.set_ylabel("Density")
    ax.set_title("Quality score distribution by election", fontweight="bold")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle("OCR quality assessment by election", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "15_data_quality.png", dpi=150)
    plt.close()
    print("  -> 15_data_quality.png")


def plot_quality_vs_politics(df: pd.DataFrame):
    """Fig : verifier que la qualite n'est pas correlee avec le bord politique."""
    df_bord = df[df["bord"].notna()].copy()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(YEAR_ORDER))
    width = 0.35

    for i, bord in enumerate(["gauche", "droite"]):
        means = []
        for year in YEAR_ORDER:
            subset = df_bord[(df_bord["year"] == year) & (df_bord["bord"] == bord)]
            means.append(subset["quality_score"].mean() if len(subset) > 0 else 0)
        offset = width * (i - 0.5)
        ax.bar([xi + offset for xi in x], means, width=width,
               color=BORD_COLORS[bord], label=bord, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_ORDER)
    ax.set_ylabel("Mean quality score")
    ax.set_title("OCR quality by political side and election\n(checking the absence of systematic bias)",
                 fontweight="bold")
    ax.legend(labels=["Left", "Right"])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "16_quality_vs_politics.png", dpi=150)
    plt.close()
    print("  -> 16_quality_vs_politics.png")


def main():
    print("Chargement du corpus classifie...")
    df = pd.read_parquet(INPUT_PATH)
    print(f"  {len(df)} documents")

    # Calculer les metriques de qualite
    print("\nCalcul des metriques de qualite...")
    metrics = []
    for text in tqdm(df["texte_complet"], desc="  Documents"):
        m = compute_quality_metrics(text)
        metrics.append(m)

    df_metrics = pd.DataFrame(metrics)
    df = pd.concat([df.reset_index(drop=True), df_metrics], axis=1)

    # Stats par annee
    print("\n" + "=" * 80)
    print("QUALITE PAR ANNEE")
    print("=" * 80)
    print(f"{'Année':<8} {'Docs':>6} {'Score méd.':>12} {'% mots connus':>15} {'% courts':>10} {'Tokens méd.':>12}")
    print("-" * 75)
    for year in YEAR_ORDER:
        subset = df[df["year"] == year]
        if len(subset) == 0:
            continue
        print(
            f"{year:<8} {len(subset):>6} "
            f"{subset['quality_score'].median():>12.3f} "
            f"{subset['pct_known_words'].median()*100:>14.1f}% "
            f"{subset['pct_short_tokens'].median()*100:>9.1f}% "
            f"{subset['n_tokens'].median():>12.0f}"
        )

    # Detection des documents de tres mauvaise qualite
    print("\n" + "=" * 80)
    print("DETECTION DES DOCUMENTS DE MAUVAISE QUALITE")
    print("=" * 80)

    # Seuils : documents avec tres peu de mots connus OU trop courts
    threshold_known = 0.25  # moins de 25% de mots connus
    threshold_short = 0.50  # plus de 50% de tokens courts
    threshold_length = 50   # moins de 50 tokens

    bad_quality = df[
        (df["pct_known_words"] < threshold_known) |
        (df["pct_short_tokens"] > threshold_short) |
        (df["n_tokens"] < threshold_length)
    ]
    good_quality = df[~df.index.isin(bad_quality.index)]

    print(f"\nSeuils d'exclusion :")
    print(f"  - % mots connus < {threshold_known*100}%")
    print(f"  - % tokens courts > {threshold_short*100}%")
    print(f"  - Nombre de tokens < {threshold_length}")
    print(f"\nDocuments exclus : {len(bad_quality)} ({100*len(bad_quality)/len(df):.1f}%)")
    print(f"Documents retenus : {len(good_quality)} ({100*len(good_quality)/len(df):.1f}%)")

    print(f"\nExclusions par annee :")
    for year in YEAR_ORDER:
        n_total = len(df[df["year"] == year])
        n_bad = len(bad_quality[bad_quality["year"] == year])
        if n_total > 0:
            print(f"  {year}: {n_bad}/{n_total} exclus ({100*n_bad/n_total:.1f}%)")

    # Ajouter une colonne "keep" pour filtrage
    df["quality_keep"] = ~df.index.isin(bad_quality.index)

    # Verification : la qualite est-elle correlee avec le bord politique ?
    print("\n" + "=" * 80)
    print("VERIFICATION : biais qualite entre gauche et droite ?")
    print("=" * 80)
    df_bord = df[df["bord"].notna()]
    if len(df_bord) > 0:
        for bord in ["gauche", "droite"]:
            subset = df_bord[df_bord["bord"] == bord]
            print(f"  {bord:<8}: score qualite median = {subset['quality_score'].median():.3f}")

    # Visualisations
    print("\nGeneration des figures...")
    plot_quality_distributions(df)
    plot_quality_vs_politics(df)

    # Sauvegarde
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSauvegarde : {OUTPUT_PATH}")
    print(f"Taille : {OUTPUT_PATH.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
