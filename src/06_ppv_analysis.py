"""
Etape 6 — Analyse PPV et projection directionnelle
Pour chaque mot-cible :
  - Calcule les centroides gauche/droite des embeddings ALC
  - Identifie les plus proches voisins (PPV) par bord
  - Calcule l'axe directionnel d-hat (difference des centroides)
  - Projette les embeddings sur cet axe
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from gensim.models import KeyedVectors
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_PATH = PROJECT_DIR / "data" / "alc_embeddings.pkl"
FASTTEXT_PATH = PROJECT_DIR / "data" / "fasttext_vectors_frwiki.vec"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

MOTS_CIBLES = ["europe", "immigration", "sécurité", "emploi", "chômage",
               "famille", "école", "impôt", "social", "liberté"]

BORD_COLORS = {"gauche": "#E53935", "droite": "#1E88E5"}
YEAR_ORDER = ["1958", "1962", "1967", "1968", "1973", "1978", "1981", "1988", "1993"]


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------

def load_alc_embeddings() -> dict:
    with open(EMBEDDINGS_PATH, "rb") as f:
        return pickle.load(f)


import re as _re

_FRENCH_WORD_RE = _re.compile(
    r"^[a-zàâäéèêëïîôùûüÿçœæ][a-zàâäéèêëïîôùûüÿçœæ'\-]{1,30}$"
)

def is_valid_french_word(word: str) -> bool:
    """Filtre strict : ne garde que des mots francais plausibles en minuscules."""
    return bool(_FRENCH_WORD_RE.match(word.lower())) and len(word) >= 3


def load_fasttext_top(path: Path, n_words: int = 200000) -> KeyedVectors:
    """Charge les vecteurs FastText en filtrant les mots francais valides."""
    print(f"Chargement des vecteurs FastText (filtre francais)...")
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().split()
        n_total, dim = int(header[0]), int(header[1])

    kv = KeyedVectors(vector_size=dim)
    words = []
    vectors = []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        for i, line in enumerate(f):
            if i >= n_words:
                break
            parts = line.rstrip().split(" ")
            word = parts[0]
            if is_valid_french_word(word):
                words.append(word)
                vectors.append(np.array(parts[1:], dtype=np.float32))

    kv.add_vectors(words, vectors)
    print(f"  {len(kv)} mots francais valides charges (sur {min(n_words, n_total)} parcourus)")
    return kv


# ---------------------------------------------------------------------------
# Analyse PPV
# ---------------------------------------------------------------------------

def compute_centroids(df_mot: pd.DataFrame) -> dict:
    """Calcule le centroide des embeddings ALC par bord."""
    centroids = {}
    for bord in ["gauche", "droite"]:
        subset = df_mot[df_mot["bord"] == bord]
        if len(subset) == 0:
            continue
        embs = np.stack(subset["embedding"].values)
        centroids[bord] = embs.mean(axis=0)
    return centroids


def find_nearest_words(centroid: np.ndarray, kv: KeyedVectors,
                       top_n: int = 20) -> list[tuple[str, float]]:
    """Trouve les mots FastText les plus proches d'un centroide ALC."""
    # Similarité cosinus : normaliser les deux côtés
    centroid_norm = centroid / np.linalg.norm(centroid)
    # Normaliser chaque vecteur du vocabulaire (L2)
    norms = np.linalg.norm(kv.vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # eviter division par 0
    vectors_norm = kv.vectors / norms
    sims = vectors_norm @ centroid_norm
    top_indices = np.argsort(sims)[::-1][:top_n]
    return [(kv.index_to_key[i], float(sims[i])) for i in top_indices]


def ppv_analysis(alc_results: dict, kv: KeyedVectors):
    """Analyse PPV pour chaque mot-cible."""
    print("\n" + "=" * 80)
    print("ANALYSE DES PLUS PROCHES VOISINS PAR BORD POLITIQUE")
    print("=" * 80)

    ppv_data = {}

    for mot in MOTS_CIBLES:
        df_mot = alc_results[mot]
        if len(df_mot) == 0:
            continue

        df_bord = df_mot[df_mot["bord"].notna()]
        centroids = compute_centroids(df_bord)

        if "gauche" not in centroids or "droite" not in centroids:
            continue

        ppv_gauche = find_nearest_words(centroids["gauche"], kv)
        ppv_droite = find_nearest_words(centroids["droite"], kv)

        words_gauche = set(w for w, _ in ppv_gauche[:15])
        words_droite = set(w for w, _ in ppv_droite[:15])
        overlap = words_gauche & words_droite
        unique_gauche = words_gauche - words_droite
        unique_droite = words_droite - words_gauche

        ppv_data[mot] = {
            "centroids": centroids,
            "ppv_gauche": ppv_gauche,
            "ppv_droite": ppv_droite,
            "overlap": overlap,
            "unique_gauche": unique_gauche,
            "unique_droite": unique_droite,
        }

        print(f"\n--- {mot.upper()} ---")
        print(f"  Docs gauche: {len(df_bord[df_bord['bord']=='gauche'])}, "
              f"droite: {len(df_bord[df_bord['bord']=='droite'])}")

        print(f"\n  PPV GAUCHE (top 10):")
        for w, s in ppv_gauche[:10]:
            marker = " *" if w in unique_gauche else ""
            print(f"    {w:<25} {s:.4f}{marker}")

        print(f"\n  PPV DROITE (top 10):")
        for w, s in ppv_droite[:10]:
            marker = " *" if w in unique_droite else ""
            print(f"    {w:<25} {s:.4f}{marker}")

        print(f"\n  Overlap (top 15): {len(overlap)}/15")
        print(f"  Termes distinctifs gauche: {unique_gauche}")
        print(f"  Termes distinctifs droite: {unique_droite}")

    return ppv_data


# ---------------------------------------------------------------------------
# Projection directionnelle
# ---------------------------------------------------------------------------

def directional_projection(alc_results: dict) -> dict:
    """
    Pour chaque mot-cible, calcule l'axe d-hat (difference normalisee
    des centroides droite - gauche) et projette chaque embedding dessus.
    """
    projections = {}

    for mot in MOTS_CIBLES:
        df_mot = alc_results[mot]
        df_bord = df_mot[df_mot["bord"].notna()].copy()
        if len(df_bord) == 0:
            continue

        centroids = compute_centroids(df_bord)
        if "gauche" not in centroids or "droite" not in centroids:
            continue

        # Axe directionnel : droite - gauche, normalise
        d = centroids["droite"] - centroids["gauche"]
        d_hat = d / np.linalg.norm(d)

        # Projeter chaque embedding sur d-hat
        embeddings = np.stack(df_bord["embedding"].values)
        proj = embeddings @ d_hat

        df_bord = df_bord.copy()
        df_bord["projection"] = proj

        projections[mot] = {
            "d_hat": d_hat,
            "d_norm": np.linalg.norm(d),
            "df": df_bord,
        }

    return projections


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_ppv_comparison(ppv_data: dict):
    """Fig 6 : termes distinctifs gauche vs droite par mot-cible."""
    n_mots = len(ppv_data)
    fig, axes = plt.subplots(2, 5, figsize=(22, 10))
    axes = axes.flatten()

    for i, mot in enumerate(MOTS_CIBLES):
        ax = axes[i]
        if mot not in ppv_data:
            ax.set_visible(False)
            continue

        data = ppv_data[mot]
        # Top 10 par bord avec scores
        words_g = [w for w, _ in data["ppv_gauche"][:10]]
        scores_g = [s for _, s in data["ppv_gauche"][:10]]
        words_d = [w for w, _ in data["ppv_droite"][:10]]
        scores_d = [s for _, s in data["ppv_droite"][:10]]

        y = range(10)
        ax.barh(y, scores_g, height=0.4, align="edge",
                color=BORD_COLORS["gauche"], alpha=0.7, label="gauche")
        ax.barh([yi + 0.4 for yi in y], scores_d, height=0.4, align="edge",
                color=BORD_COLORS["droite"], alpha=0.7, label="droite")

        # Labels
        for yi, wg, wd in zip(y, words_g, words_d):
            ax.text(-0.01, yi + 0.15, wg, ha="right", va="center", fontsize=6,
                    color=BORD_COLORS["gauche"])
            ax.text(-0.01, yi + 0.55, wd, ha="right", va="center", fontsize=6,
                    color=BORD_COLORS["droite"])

        ax.set_title(f'"{mot}"', fontweight="bold")
        ax.set_yticks([])
        ax.set_xlim(-0.15, max(max(scores_g), max(scores_d)) * 1.1)
        if i == 0:
            ax.legend(fontsize=7)

    plt.suptitle("Plus proches voisins des embeddings ALC par bord politique",
                 fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_ppv_comparison.png", dpi=150)
    plt.close()
    print("  -> 06_ppv_comparison.png")


def plot_projections(projections: dict):
    """Fig 7 : distribution des projections sur l'axe d-hat par bord."""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for i, mot in enumerate(MOTS_CIBLES):
        ax = axes[i]
        if mot not in projections:
            ax.set_visible(False)
            continue

        df = projections[mot]["df"]
        d_norm = projections[mot]["d_norm"]

        for bord in ["gauche", "droite"]:
            subset = df[df["bord"] == bord]
            ax.hist(subset["projection"], bins=40, alpha=0.5,
                    color=BORD_COLORS[bord], label=bord, density=True)

        ax.axvline(0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(f'"{mot}" (||d||={d_norm:.2f})', fontweight="bold",
                     fontsize=9)
        ax.set_xlabel("← gauche | droite →", fontsize=7)
        if i == 0:
            ax.legend(fontsize=7)

    plt.suptitle("Projection des embeddings ALC sur l'axe directionnel d-hat",
                 fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_projections_dhat.png", dpi=150)
    plt.close()
    print("  -> 07_projections_dhat.png")


def plot_projections_by_year(projections: dict):
    """Fig 8 : projections par annee pour chaque mot-cible."""
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    axes = axes.flatten()

    for i, mot in enumerate(MOTS_CIBLES):
        ax = axes[i]
        if mot not in projections:
            ax.set_visible(False)
            continue

        df = projections[mot]["df"]

        # Moyenne de projection par annee et bord
        means = df.groupby(["year", "bord"])["projection"].mean().unstack()
        means = means.reindex(YEAR_ORDER)

        for bord in ["gauche", "droite"]:
            if bord in means.columns:
                ax.plot(YEAR_ORDER, means[bord], marker="o",
                        color=BORD_COLORS[bord], label=bord, linewidth=2)

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(f'"{mot}"', fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        if i == 0:
            ax.legend(fontsize=7)
            ax.set_ylabel("Projection moyenne")

    plt.suptitle("Projection moyenne sur d-hat par élection et bord", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_projections_par_annee.png", dpi=150)
    plt.close()
    print("  -> 08_projections_par_annee.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Charger les embeddings ALC
    print("Chargement des embeddings ALC...")
    alc_results = load_alc_embeddings()

    # Charger FastText (top 100k pour la recherche de PPV)
    kv = load_fasttext_top(FASTTEXT_PATH, n_words=100000)

    # Analyse PPV
    ppv_data = ppv_analysis(alc_results, kv)

    # Projection directionnelle
    print("\n\nCalcul des projections directionnelles...")
    projections = directional_projection(alc_results)

    for mot in MOTS_CIBLES:
        if mot in projections:
            df = projections[mot]["df"]
            d_norm = projections[mot]["d_norm"]
            mean_g = df[df["bord"] == "gauche"]["projection"].mean()
            mean_d = df[df["bord"] == "droite"]["projection"].mean()
            print(f"  {mot:<15} ||d||={d_norm:.3f}  "
                  f"proj_gauche={mean_g:.4f}  proj_droite={mean_d:.4f}  "
                  f"ecart={mean_d - mean_g:.4f}")

    # Visualisations
    print("\nGeneration des figures...")
    plot_ppv_comparison(ppv_data)
    plot_projections(projections)
    plot_projections_by_year(projections)

    # Sauvegarder les projections pour l'etape 7
    proj_save = {}
    for mot, data in projections.items():
        proj_save[mot] = {
            "d_hat": data["d_hat"],
            "d_norm": data["d_norm"],
            "df": data["df"].drop(columns=["embedding"]),  # alleger
        }
    with open(PROJECT_DIR / "data" / "projections.pkl", "wb") as f:
        pickle.dump(proj_save, f)
    print(f"\nProjections sauvegardees: data/projections.pkl")


if __name__ == "__main__":
    main()
