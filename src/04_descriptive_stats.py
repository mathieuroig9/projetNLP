"""
Etape 4 — Statistiques descriptives
Distributions, frequences des mots-cibles, visualisations.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_DIR / "data" / "corpus_clean.parquet"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

MOTS_CIBLES = ["europe", "immigration", "sécurité", "emploi", "chômage",
               "famille", "école", "impôt", "social", "liberté"]

# Racines/prefixes pour matcher les variantes de chaque mot-cible
MOTS_CIBLES_PATTERNS = {
    "europe": ["europ"],
    "immigration": ["immigr", "étranger", "étrangèr"],
    "sécurité": ["sécurit", "securit", "sûret"],
    "emploi": ["emploi", "travail"],
    "chômage": ["chômag", "chomag", "chômeu", "chomeu"],
    "famille": ["famil", "familial", "familiau"],
    "école": ["école", "ecole", "scolair", "éducat", "educat", "enseignem"],
    "impôt": ["impôt", "impot", "fiscal", "fiscalit"],
    "social": ["social", "sociaux", "sociale"],
    "liberté": ["liberté", "liberte"],
}

YEAR_ORDER = ["1958", "1962", "1967", "1968", "1973", "1978", "1981", "1988", "1993"]
BORD_COLORS = {"gauche": "#E53935", "droite": "#1E88E5"}
CAT_COLORS = {
    "extreme_gauche": "#B71C1C",
    "gauche": "#E53935",
    "ecologiste": "#43A047",
    "droite": "#1E88E5",
    "extreme_droite": "#0D47A1",
    "non_mentionne": "#9E9E9E",
    "autre": "#BDBDBD",
}


def plot_docs_per_year_and_bord(df):
    """Fig 1 : nombre de documents par annee et bord politique."""
    df_bord = df[df["bord"].notna()].copy()
    ct = pd.crosstab(df_bord["year"], df_bord["bord"])
    ct = ct.reindex(YEAR_ORDER)[["gauche", "droite"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ct.plot(kind="bar", ax=ax, color=[BORD_COLORS["gauche"], BORD_COLORS["droite"]],
            edgecolor="white", width=0.7)
    ax.set_xlabel("Election")
    ax.set_ylabel("Number of documents")
    ax.set_title("Number of professions de foi by election and political side")
    ax.legend(title="Side", labels=["Left", "Right"])
    ax.set_xticklabels(YEAR_ORDER, rotation=0)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_docs_par_annee_bord.png", dpi=150)
    plt.close()
    print("  -> 01_docs_par_annee_bord.png")


def plot_docs_per_year_and_categorie(df):
    """Fig 2 : repartition detaillee par categorie politique."""
    cat_order = ["extreme_gauche", "gauche", "ecologiste",
                 "autre", "non_mentionne", "droite", "extreme_droite"]
    ct = pd.crosstab(df["year"], df["categorie_politique"])
    ct = ct.reindex(YEAR_ORDER).reindex(columns=cat_order, fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    ct.plot(kind="bar", stacked=True, ax=ax,
            color=[CAT_COLORS[c] for c in cat_order],
            edgecolor="white", width=0.7)
    ax.set_xlabel("Election")
    ax.set_ylabel("Number of documents")
    ax.set_title("Distribution by political family and election")
    # Translate category names for legend
    legend_map = {"extreme_gauche": "Far left", "gauche": "Left", "ecologiste": "Ecologist",
                  "autre": "Other", "non_mentionne": "Unlabeled", "droite": "Right",
                  "extreme_droite": "Far right"}
    handles, labels_old = ax.get_legend_handles_labels()
    ax.legend(handles, [legend_map.get(l, l) for l in labels_old],
              title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_xticklabels(YEAR_ORDER, rotation=0)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_docs_par_annee_categorie.png", dpi=150)
    plt.close()
    print("  -> 02_docs_par_annee_categorie.png")


def plot_word_length_distribution(df):
    """Fig 3 : distribution de la longueur des textes par bord."""
    df_bord = df[df["bord"].notna()].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogramme par bord
    for bord in ["gauche", "droite"]:
        subset = df_bord[df_bord["bord"] == bord]
        axes[0].hist(subset["n_tokens"], bins=50, alpha=0.6,
                     label=bord, color=BORD_COLORS[bord])
    axes[0].set_xlabel("Nombre de tokens")
    axes[0].set_ylabel("Fréquence")
    axes[0].set_title("Distribution de la longueur des textes")
    axes[0].legend()

    # Boxplot par annee et bord
    data_for_box = []
    labels = []
    positions = []
    pos = 0
    for year in YEAR_ORDER:
        for bord in ["gauche", "droite"]:
            subset = df_bord[(df_bord["year"] == year) & (df_bord["bord"] == bord)]
            if len(subset) > 0:
                data_for_box.append(subset["n_tokens"].values)
                labels.append(f"{year}\n{bord}")
                positions.append(pos)
            pos += 1
        pos += 0.5

    bp = axes[1].boxplot(data_for_box, positions=positions, widths=0.8,
                         patch_artist=True, showfliers=False)
    colors = [BORD_COLORS["gauche"], BORD_COLORS["droite"]] * 5
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylabel("Nombre de tokens")
    axes[1].set_title("Longueur par élection et bord")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_longueur_textes.png", dpi=150)
    plt.close()
    print("  -> 03_longueur_textes.png")


def plot_target_word_frequencies(df):
    """Fig 4 : frequence des mots-cibles par bord et par annee."""
    df_bord = df[df["bord"].notna()].copy()

    # Compter les occurrences de chaque mot-cible (par prefixe) dans chaque document
    freq_data = []
    for _, row in df_bord.iterrows():
        tokens = list(row["tokens"]) if row["tokens"] is not None and len(row["tokens"]) > 0 else []
        n_total = len(tokens) if len(tokens) > 0 else 1
        for mot in MOTS_CIBLES:
            patterns = MOTS_CIBLES_PATTERNS[mot]
            count = sum(1 for t in tokens if any(t.startswith(p) for p in patterns))
            freq_data.append({
                "year": row["year"],
                "bord": row["bord"],
                "mot": mot,
                "freq": count / n_total * 10000,  # frequence pour 10 000 mots
            })

    df_freq = pd.DataFrame(freq_data)
    df_agg = df_freq.groupby(["year", "bord", "mot"])["freq"].mean().reset_index()

    fig, axes = plt.subplots(2, 5, figsize=(20, 8), sharey=False)
    axes = axes.flatten()

    for i, mot in enumerate(MOTS_CIBLES):
        ax = axes[i]
        for bord in ["gauche", "droite"]:
            subset = df_agg[(df_agg["mot"] == mot) & (df_agg["bord"] == bord)]
            subset = subset.set_index("year").reindex(YEAR_ORDER)
            ax.plot(YEAR_ORDER, subset["freq"], marker="o",
                    color=BORD_COLORS[bord], label=bord, linewidth=2)
        ax.set_title(f'"{mot}"', fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
        if i == 0:
            ax.set_ylabel("Fréq. / 10 000 mots")
        if i == 0:
            ax.legend(fontsize=8)

    plt.suptitle("Fréquence des mots-cibles par bord politique et élection", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_frequence_mots_cibles.png", dpi=150)
    plt.close()
    print("  -> 04_frequence_mots_cibles.png")


def plot_gender_distribution(df):
    """Fig 5 : repartition par sexe et annee."""
    ct = pd.crosstab(df["year"], df["titulaire-sexe"])
    ct = ct.reindex(YEAR_ORDER)

    fig, ax = plt.subplots(figsize=(8, 5))
    if "femme" in ct.columns and "homme" in ct.columns:
        ct_pct = ct[["femme", "homme"]].div(ct[["femme", "homme"]].sum(axis=1), axis=0) * 100
        ct_pct.plot(kind="bar", stacked=True, ax=ax,
                    color=["#F48FB1", "#64B5F6"], edgecolor="white", width=0.7)
        ax.set_ylabel("Pourcentage")
        ax.set_title("Répartition par sexe des candidat·e·s")
        ax.set_xticklabels(YEAR_ORDER, rotation=0)
        ax.legend(title="Sexe")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_repartition_sexe.png", dpi=150)
    plt.close()
    print("  -> 05_repartition_sexe.png")


def print_summary_table(df):
    """Tableau recapitulatif."""
    df_bord = df[df["bord"].notna()].copy()

    print("\n" + "=" * 80)
    print("TABLEAU RECAPITULATIF")
    print("=" * 80)

    summary = df.groupby("year").agg(
        total_docs=("id_doc", "count"),
        docs_gauche=("bord", lambda x: (x == "gauche").sum()),
        docs_droite=("bord", lambda x: (x == "droite").sum()),
        docs_exclus=("bord", lambda x: x.isna().sum()),
        tokens_moyen=("n_tokens", "mean"),
        tokens_median=("n_tokens", "median"),
    ).reindex(YEAR_ORDER)
    summary["pct_gauche"] = (summary["docs_gauche"] / (summary["docs_gauche"] + summary["docs_droite"]) * 100).round(1)

    print(summary.to_string())

    print(f"\nTotal documents: {len(df)}")
    print(f"Documents avec bord: {len(df_bord)} ({100*len(df_bord)/len(df):.1f}%)")
    print(f"Gauche: {(df_bord['bord']=='gauche').sum()}, Droite: {(df_bord['bord']=='droite').sum()}")


def main():
    df = pd.read_parquet(INPUT_PATH)
    print(f"Documents charges: {len(df)}\n")

    print("Generation des figures...")
    plot_docs_per_year_and_bord(df)
    plot_docs_per_year_and_categorie(df)
    plot_word_length_distribution(df)
    plot_target_word_frequencies(df)
    plot_gender_distribution(df)

    print_summary_table(df)


if __name__ == "__main__":
    main()
