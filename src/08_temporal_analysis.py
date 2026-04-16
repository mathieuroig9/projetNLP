"""
Etape 8 — Evolution temporelle de ||beta||_2
Repete la regression par election (1973, 1978, 1981, 1988, 1993)
et trace l'evolution de la polarisation dans le temps.
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_PATH = PROJECT_DIR / "data" / "alc_embeddings.pkl"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

MOTS_CIBLES = ["europe", "immigration", "sécurité", "emploi", "chômage",
               "famille", "école", "impôt", "social", "liberté"]

YEAR_ORDER = ["1958", "1962", "1967", "1968", "1973", "1978", "1981", "1988", "1993"]
N_PERMUTATIONS = 500


def compute_T_and_pvalue(df_bord: pd.DataFrame, n_perms: int = N_PERMUTATIONS) -> dict:
    """Calcule T = ||beta||_2 et p-value par permutation."""
    emb_g = np.stack(df_bord[df_bord["bord"] == "gauche"]["embedding"].values)
    emb_d = np.stack(df_bord[df_bord["bord"] == "droite"]["embedding"].values)

    if len(emb_g) < 5 or len(emb_d) < 5:
        return None

    beta = emb_d.mean(axis=0) - emb_g.mean(axis=0)
    T_obs = np.linalg.norm(beta)

    # Permutation test
    embeddings = np.stack(df_bord["embedding"].values)
    bords = df_bord["bord"].values
    T_perms = np.zeros(n_perms)

    for b in range(n_perms):
        perm_idx = np.random.permutation(len(bords))
        bords_perm = bords[perm_idx]
        mask_d = bords_perm == "droite"
        mask_g = bords_perm == "gauche"
        if mask_d.sum() == 0 or mask_g.sum() == 0:
            continue
        beta_perm = embeddings[mask_d].mean(axis=0) - embeddings[mask_g].mean(axis=0)
        T_perms[b] = np.linalg.norm(beta_perm)

    p_value = (1 + np.sum(T_perms >= T_obs)) / (n_perms + 1)

    return {
        "T_obs": T_obs,
        "p_value": p_value,
        "n_gauche": len(emb_g),
        "n_droite": len(emb_d),
    }


def main():
    print("Chargement des embeddings ALC...")
    with open(EMBEDDINGS_PATH, "rb") as f:
        alc_results = pickle.load(f)

    # Stocker les resultats par mot et par annee
    temporal_results = {mot: {} for mot in MOTS_CIBLES}

    print("\n" + "=" * 80)
    print("EVOLUTION TEMPORELLE DE ||beta||_2")
    print("=" * 80)

    for mot in MOTS_CIBLES:
        df_mot = alc_results[mot]
        df_bord = df_mot[df_mot["bord"].notna()]
        print(f"\n--- {mot.upper()} ---")

        for year in YEAR_ORDER:
            df_year = df_bord[df_bord["year"] == year]
            n_g = (df_year["bord"] == "gauche").sum()
            n_d = (df_year["bord"] == "droite").sum()

            if n_g < 5 or n_d < 5:
                print(f"  {year}: trop peu de données (G:{n_g}, D:{n_d})")
                continue

            result = compute_T_and_pvalue(df_year)
            if result:
                temporal_results[mot][year] = result
                stars = "***" if result["p_value"] < 0.001 else "**" if result["p_value"] < 0.01 else "*" if result["p_value"] < 0.05 else "ns"
                print(f"  {year}: T={result['T_obs']:.4f}  p={result['p_value']:.4f} {stars}  (G:{result['n_gauche']}, D:{result['n_droite']})")

    # --- Figure 11 : Evolution of ||beta||_2 by election, 8 target words ---
    mots_display = ["europe", "immigration", "sécurité", "emploi",
                    "chômage", "famille", "école", "impôt"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.flatten()

    for i, mot in enumerate(mots_display):
        ax = axes[i]
        data = temporal_results.get(mot, {})
        if not data:
            ax.set_visible(False)
            continue

        years = [y for y in YEAR_ORDER if y in data]
        T_vals = [data[y]["T_obs"] for y in years]
        p_vals = [data[y]["p_value"] for y in years]

        colors = ["#E53935" if p < 0.05 else "#BDBDBD" for p in p_vals]

        ax.plot(years, T_vals, marker="o", color="#1E88E5", linewidth=2, zorder=2)
        for y, t, c in zip(years, T_vals, colors):
            ax.scatter(y, t, color=c, s=80, zorder=3, edgecolors="white")

        ax.set_title(f'"{mot}"', fontweight="bold", fontsize=13)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
        if i % 4 == 0:
            ax.set_ylabel(r"$\|\beta\|_2$", fontsize=11)

    plt.suptitle(r"Temporal evolution of left/right polarization $\|\beta\|_2$",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "11_temporal_beta.png", dpi=150)
    plt.close()
    print("\n  -> 11_temporal_beta.png")

    # --- Figure 12 : Heatmap annee x mot ---
    matrix = np.zeros((len(YEAR_ORDER), len(MOTS_CIBLES)))
    for j, mot in enumerate(MOTS_CIBLES):
        for i, year in enumerate(YEAR_ORDER):
            if year in temporal_results[mot]:
                matrix[i, j] = temporal_results[mot][year]["T_obs"]

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix, aspect="auto", cmap="Reds", interpolation="nearest")
    ax.set_xticks(range(len(MOTS_CIBLES)))
    ax.set_xticklabels(MOTS_CIBLES, rotation=30, ha="right")
    ax.set_yticks(range(len(YEAR_ORDER)))
    ax.set_yticklabels(YEAR_ORDER)
    ax.set_title(r"Polarization $\|\beta\|_2$ by target word and election")

    # Annoter les valeurs
    for i in range(len(YEAR_ORDER)):
        for j in range(len(MOTS_CIBLES)):
            val = matrix[i, j]
            if val > 0:
                color = "white" if val > matrix.max() * 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label=r"$\|\beta\|_2$")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "12_heatmap_polarisation.png", dpi=150)
    plt.close()
    print("  -> 12_heatmap_polarisation.png")

    # --- Tableau recapitulatif ---
    print("\n\n" + "=" * 80)
    print("TABLEAU RECAPITULATIF — ||β||₂ PAR ANNEE")
    print("=" * 80)
    header = f"{'Mot-cible':<15}" + "".join(f"{y:>10}" for y in YEAR_ORDER)
    print(header)
    print("-" * len(header))
    for mot in MOTS_CIBLES:
        row = f"{mot:<15}"
        for year in YEAR_ORDER:
            if year in temporal_results[mot]:
                r = temporal_results[mot][year]
                stars = "*" if r["p_value"] < 0.05 else ""
                row += f"{r['T_obs']:>9.3f}{stars}"
            else:
                row += f"{'—':>10}"
        print(row)

    # Sauvegarder
    with open(PROJECT_DIR / "data" / "temporal_results.pkl", "wb") as f:
        pickle.dump(temporal_results, f)
    print(f"\nRésultats sauvegardés: data/temporal_results.pkl")


if __name__ == "__main__":
    main()
