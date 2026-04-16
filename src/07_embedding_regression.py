"""
Etape 7 — Embedding Regression + Test par permutation
Pour chaque mot-cible :
  Yi = alpha + beta * 1(Droite_i) + epsilon_i
  T = ||beta||_2
Test par permutation pour la significativite.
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

N_PERMUTATIONS = 1000


def load_alc_embeddings() -> dict:
    with open(EMBEDDINGS_PATH, "rb") as f:
        return pickle.load(f)


def embedding_regression(df_mot: pd.DataFrame) -> dict:
    """
    Regression : Y_i = alpha + beta * 1(Droite_i) + epsilon_i
    Ou Y_i est l'embedding ALC (dim 300) du mot-cible pour le document i.

    beta = mean(Y_droite) - mean(Y_gauche)
    T = ||beta||_2
    """
    df_bord = df_mot[df_mot["bord"].notna()].copy()
    if len(df_bord) == 0:
        return None

    emb_gauche = np.stack(df_bord[df_bord["bord"] == "gauche"]["embedding"].values)
    emb_droite = np.stack(df_bord[df_bord["bord"] == "droite"]["embedding"].values)

    if len(emb_gauche) == 0 or len(emb_droite) == 0:
        return None

    alpha = emb_gauche.mean(axis=0)  # mean gauche = reference
    beta = emb_droite.mean(axis=0) - emb_gauche.mean(axis=0)
    T_obs = np.linalg.norm(beta)

    return {
        "alpha": alpha,
        "beta": beta,
        "T_obs": T_obs,
        "n_gauche": len(emb_gauche),
        "n_droite": len(emb_droite),
        "df_bord": df_bord,
    }


def permutation_test(df_bord: pd.DataFrame, T_obs: float,
                     n_perms: int = N_PERMUTATIONS) -> dict:
    """
    Test par permutation :
    H0 : l'appartenance a un bord n'affecte pas l'embedding.
    Permuter les etiquettes gauche/droite, recalculer T, construire
    la distribution nulle.
    """
    embeddings = np.stack(df_bord["embedding"].values)
    bords = df_bord["bord"].values.copy()
    n_droite = (bords == "droite").sum()

    T_perms = np.zeros(n_perms)

    for b in tqdm(range(n_perms), desc="    Permutations", leave=False):
        # Permuter les labels
        perm_idx = np.random.permutation(len(bords))
        bords_perm = bords[perm_idx]

        mask_d = bords_perm == "droite"
        mask_g = bords_perm == "gauche"

        beta_perm = embeddings[mask_d].mean(axis=0) - embeddings[mask_g].mean(axis=0)
        T_perms[b] = np.linalg.norm(beta_perm)

    # p-value empirique
    p_value = (1 + np.sum(T_perms >= T_obs)) / (n_perms + 1)

    return {
        "T_perms": T_perms,
        "p_value": p_value,
    }


def plot_permutation_tests(results: dict):
    """Fig 9 : permutation null distributions for 6 target words."""
    # Use the same 6 words as in fig 06 for consistency
    mots_display = ["europe", "immigration", "chômage", "famille", "école", "impôt"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    axes = axes.flatten()

    for i, mot in enumerate(mots_display):
        ax = axes[i]
        if mot not in results:
            ax.set_visible(False)
            continue

        r = results[mot]
        T_obs = r["T_obs"]
        T_perms = r["T_perms"]
        p_val = r["p_value"]

        ax.hist(T_perms, bins=40, alpha=0.7, color="#90CAF9", edgecolor="white",
                density=True)
        ax.axvline(T_obs, color="#E53935", linewidth=2, linestyle="--",
                   label=f"T obs = {T_obs:.3f}")
        ax.set_title(f'"{mot}" (p={p_val:.4f})', fontweight="bold", fontsize=12)
        ax.set_xlabel(r"$\|\beta\|_2$", fontsize=11)
        if i % 3 == 0:
            ax.set_ylabel("Density", fontsize=11)
        ax.legend(fontsize=9)

    plt.suptitle(r"Permutation test — Null distribution of $\|\beta\|_2$", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_permutation_tests.png", dpi=150)
    plt.close()
    print("  -> 09_permutation_tests.png")


def plot_beta_norms(results: dict):
    """Fig 10 : barplot des normes de beta par mot-cible."""
    mots = []
    T_vals = []
    p_vals = []
    significant = []

    for mot in MOTS_CIBLES:
        if mot in results:
            mots.append(mot)
            T_vals.append(results[mot]["T_obs"])
            p_vals.append(results[mot]["p_value"])
            significant.append(results[mot]["p_value"] < 0.05)

    # Trier par T decroissant
    order = np.argsort(T_vals)[::-1]
    mots = [mots[i] for i in order]
    T_vals = [T_vals[i] for i in order]
    significant = [significant[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#E53935" if s else "#BDBDBD" for s in significant]
    bars = ax.bar(range(len(mots)), T_vals, color=colors, edgecolor="white")

    ax.set_xticks(range(len(mots)))
    ax.set_xticklabels(mots, rotation=30, ha="right")
    ax.set_ylabel(r"$\|\beta\|_2$ (polarization)")
    ax.set_title("Left/right polarization intensity by target word")

    # Add p-values
    for j, (bar, mot) in enumerate(zip(bars, mots)):
        p = results[mot]["p_value"]
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                stars, ha="center", va="bottom", fontsize=10)

    ax.legend(handles=[
        plt.Rectangle((0,0), 1, 1, fc="#E53935", label="Significant (p<0.05)"),
        plt.Rectangle((0,0), 1, 1, fc="#BDBDBD", label="Not significant"),
    ], loc="upper right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_beta_norms.png", dpi=150)
    plt.close()
    print("  -> 10_beta_norms.png")


def main():
    print("Chargement des embeddings ALC...")
    alc_results = load_alc_embeddings()

    results = {}

    print("\n" + "=" * 80)
    print("EMBEDDING REGRESSION + TEST PAR PERMUTATION")
    print("=" * 80)

    for mot in MOTS_CIBLES:
        df_mot = alc_results[mot]
        print(f"\n--- {mot.upper()} ---")

        # Regression
        reg = embedding_regression(df_mot)
        if reg is None:
            print("  Pas assez de données")
            continue

        print(f"  n_gauche={reg['n_gauche']}, n_droite={reg['n_droite']}")
        print(f"  T_obs = ||beta||_2 = {reg['T_obs']:.4f}")

        # Test par permutation
        perm = permutation_test(reg["df_bord"], reg["T_obs"])
        print(f"  p-value = {perm['p_value']:.4f}")

        results[mot] = {
            "T_obs": reg["T_obs"],
            "beta": reg["beta"],
            "alpha": reg["alpha"],
            "n_gauche": reg["n_gauche"],
            "n_droite": reg["n_droite"],
            "T_perms": perm["T_perms"],
            "p_value": perm["p_value"],
        }

    # Tableau recapitulatif
    print("\n\n" + "=" * 80)
    print("RECAPITULATIF")
    print("=" * 80)
    print(f"{'Mot-cible':<15} {'||β||₂':>10} {'p-value':>10} {'Signif.':>10} {'n_G':>6} {'n_D':>6}")
    print("-" * 60)
    for mot in MOTS_CIBLES:
        if mot in results:
            r = results[mot]
            stars = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else "ns"
            print(f"{mot:<15} {r['T_obs']:>10.4f} {r['p_value']:>10.4f} {stars:>10} {r['n_gauche']:>6} {r['n_droite']:>6}")

    # Visualisations
    print("\nGénération des figures...")
    plot_permutation_tests(results)
    plot_beta_norms(results)

    # Sauvegarder les résultats
    with open(PROJECT_DIR / "data" / "regression_results.pkl", "wb") as f:
        pickle.dump(results, f)
    print(f"\nRésultats sauvegardés: data/regression_results.pkl")


if __name__ == "__main__":
    main()
