"""
Analyse par categories politiques fines
1) Comparaisons par paires : PCF/PS, RPR/FN, PS/RPR, PCF/FN
2) Positionnement de toutes les categories sur l'axe d-hat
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

# Paires de comparaison
PAIRES = [
    ("extreme_gauche", "gauche", "PCF vs PS"),
    ("droite", "extreme_droite", "RPR/UDF vs FN"),
    ("gauche", "droite", "PS vs RPR/UDF"),
    ("extreme_gauche", "extreme_droite", "PCF vs FN"),
]

# Ordre du spectre politique pour la partie 2
SPECTRE_ORDER = ["extreme_gauche", "gauche", "ecologiste", "droite", "extreme_droite"]
SPECTRE_LABELS = ["Far left\n(PCF, LO)", "Left\n(PS, MRG)", "Ecologists\n(Verts, GE)",
                  "Right\n(RPR, UDF)", "Far right\n(FN)"]
SPECTRE_COLORS = ["#B71C1C", "#E53935", "#43A047", "#1E88E5", "#0D47A1"]

N_PERMUTATIONS = 500


def compute_T(emb_a, emb_b):
    """Calcule T = ||mean(b) - mean(a)||_2"""
    beta = emb_b.mean(axis=0) - emb_a.mean(axis=0)
    return np.linalg.norm(beta), beta


def permutation_test(emb_a, emb_b, T_obs, n_perms=N_PERMUTATIONS):
    """Test par permutation."""
    all_emb = np.vstack([emb_a, emb_b])
    n_a = len(emb_a)
    T_perms = np.zeros(n_perms)
    for b in range(n_perms):
        perm = np.random.permutation(len(all_emb))
        beta_perm = all_emb[perm[n_a:]].mean(axis=0) - all_emb[perm[:n_a]].mean(axis=0)
        T_perms[b] = np.linalg.norm(beta_perm)
    p_value = (1 + np.sum(T_perms >= T_obs)) / (n_perms + 1)
    return p_value


def main():
    print("Chargement des embeddings ALC...")
    with open(EMBEDDINGS_PATH, "rb") as f:
        alc_results = pickle.load(f)

    # =====================================================================
    # PARTIE 1 : Comparaisons par paires
    # =====================================================================
    print("\n" + "=" * 90)
    print("PARTIE 1 : COMPARAISONS PAR PAIRES")
    print("=" * 90)

    paire_results = {}

    for cat_a, cat_b, label in PAIRES:
        paire_results[label] = {}
        print(f"\n--- {label} ---")
        print(f"{'Mot-cible':<15} {'||β||₂':>10} {'p-value':>10} {'Signif.':>8} {'n_A':>6} {'n_B':>6}")
        print("-" * 60)

        for mot in MOTS_CIBLES:
            df_mot = alc_results[mot]
            emb_a_rows = df_mot[df_mot["categorie_politique"] == cat_a]
            emb_b_rows = df_mot[df_mot["categorie_politique"] == cat_b]

            if len(emb_a_rows) < 10 or len(emb_b_rows) < 10:
                print(f"{mot:<15} {'—':>10} {'—':>10} {'':>8} {len(emb_a_rows):>6} {len(emb_b_rows):>6}")
                continue

            emb_a = np.stack(emb_a_rows["embedding"].values)
            emb_b = np.stack(emb_b_rows["embedding"].values)

            T_obs, beta = compute_T(emb_a, emb_b)
            p_val = permutation_test(emb_a, emb_b, T_obs)
            stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"

            paire_results[label][mot] = {"T": T_obs, "p": p_val, "n_a": len(emb_a), "n_b": len(emb_b)}
            print(f"{mot:<15} {T_obs:>10.4f} {p_val:>10.4f} {stars:>8} {len(emb_a):>6} {len(emb_b):>6}")

    # Figure : heatmap of pairs (drop the 2 least polarized target words)
    mots_display = [m for m in MOTS_CIBLES if m not in ("social", "liberté")]
    fig, ax = plt.subplots(figsize=(11, 5))
    paire_labels = [label for _, _, label in PAIRES]
    matrix = np.zeros((len(paire_labels), len(mots_display)))
    annot = [['' for _ in mots_display] for _ in paire_labels]

    for i, label in enumerate(paire_labels):
        for j, mot in enumerate(mots_display):
            if mot in paire_results[label]:
                r = paire_results[label][mot]
                matrix[i, j] = r["T"]
                stars = "***" if r["p"] < 0.001 else "**" if r["p"] < 0.01 else "*" if r["p"] < 0.05 else ""
                annot[i][j] = f"{r['T']:.2f}{stars}"
            else:
                annot[i][j] = "—"

    im = ax.imshow(matrix, aspect="auto", cmap="OrRd", interpolation="nearest")
    ax.set_xticks(range(len(mots_display)))
    ax.set_xticklabels(mots_display, rotation=30, ha="right")
    ax.set_yticks(range(len(paire_labels)))
    ax.set_yticklabels(paire_labels)
    ax.set_title(r"Polarization $\|\beta\|_2$ by pair of political families and target word",
                 fontsize=13, fontweight="bold")

    for i in range(len(paire_labels)):
        for j in range(len(mots_display)):
            color = "white" if matrix[i, j] > matrix.max() * 0.55 else "black"
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=9, color=color)

    plt.colorbar(im, ax=ax, label=r"$\|\beta\|_2$")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "13_paires_heatmap.png", dpi=150)
    plt.close()
    print("\n  -> 13_paires_heatmap.png")

    # =====================================================================
    # PARTIE 2 : Positionnement sur le spectre politique
    # =====================================================================
    print("\n\n" + "=" * 90)
    print("PARTIE 2 : POSITIONNEMENT SUR LE SPECTRE POLITIQUE")
    print("=" * 90)

    # Pour chaque mot-cible, calculer l'axe d-hat (gauche globale vs droite globale)
    # en utilisant le bord binaire pour definir l'axe, puis projeter les categories fines

    # Grille 2x4 avec les 8 mots les plus interessants (on retire social et liberte,
    # les moins polarises sur l'axe binaire gauche/droite)
    MOTS_SPECTRE = ["europe", "immigration", "sécurité", "emploi",
                    "chômage", "famille", "école", "impôt"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()

    for idx, mot in enumerate(MOTS_SPECTRE):
        ax = axes[idx]
        df_mot = alc_results[mot]

        # Axe de reference : gauche binaire vs droite binaire
        emb_g = df_mot[df_mot["bord"] == "gauche"]
        emb_d = df_mot[df_mot["bord"] == "droite"]

        if len(emb_g) < 10 or len(emb_d) < 10:
            ax.set_visible(False)
            continue

        centroid_g = np.stack(emb_g["embedding"].values).mean(axis=0)
        centroid_d = np.stack(emb_d["embedding"].values).mean(axis=0)
        d = centroid_d - centroid_g
        d_hat = d / np.linalg.norm(d)

        # Projeter chaque categorie
        projections = {}
        counts = {}
        for cat in SPECTRE_ORDER:
            subset = df_mot[df_mot["categorie_politique"] == cat]
            if len(subset) < 5:
                continue
            centroid = np.stack(subset["embedding"].values).mean(axis=0)
            projections[cat] = centroid @ d_hat
            counts[cat] = len(subset)

        if len(projections) < 3:
            ax.set_visible(False)
            continue

        # Vérifier la monotonie
        proj_vals = [projections[c] for c in SPECTRE_ORDER if c in projections]
        is_monotone = all(proj_vals[i] <= proj_vals[i+1] for i in range(len(proj_vals)-1))

        # Plot
        cats_present = [c for c in SPECTRE_ORDER if c in projections]
        x_vals = [projections[c] for c in cats_present]
        colors = [SPECTRE_COLORS[SPECTRE_ORDER.index(c)] for c in cats_present]
        labels = [SPECTRE_LABELS[SPECTRE_ORDER.index(c)] for c in cats_present]

        ax.scatter(x_vals, [0]*len(x_vals), c=colors, s=260, zorder=3, edgecolors="white", linewidth=2)

        # Labels au-dessus et en-dessous alternés
        for k, (x, label, cat) in enumerate(zip(x_vals, labels, cats_present)):
            y_off = 0.18 if k % 2 == 0 else -0.18
            va = "bottom" if k % 2 == 0 else "top"
            ax.annotate(label, (x, 0), (x, y_off),
                       ha="center", va=va, fontsize=10,
                       fontweight="bold",
                       color=SPECTRE_COLORS[SPECTRE_ORDER.index(cat)])
            # Nombre de docs
            ax.text(x, -0.3 if k % 2 == 0 else 0.3, f"n={counts[cat]}",
                   ha="center", va="center", fontsize=8, color="gray")

        # Ligne horizontale
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_xlim(min(x_vals) - 0.35, max(x_vals) + 0.35)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])

        mono_label = "monotonic" if is_monotone else "non-monotonic"
        ax.set_title(f'"{mot}" ({mono_label})', fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("← left | right →", fontsize=10)

        print(f"  {mot}: {' < '.join(f'{c}({projections[c]:.3f})' for c in cats_present)} — {'MONOTONE' if is_monotone else 'NON-MONOTONE'}")

    plt.suptitle(r"Projection of political family centroids onto the binary left--right axis $\hat{d} = \mu_R - \mu_L$",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "14_spectre_politique.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  -> 14_spectre_politique.png")

    # Sauvegarder
    with open(PROJECT_DIR / "data" / "fine_categories_results.pkl", "wb") as f:
        pickle.dump({"paires": paire_results}, f)
    print(f"\nRésultats sauvegardés: data/fine_categories_results.pkl")


if __name__ == "__main__":
    main()
