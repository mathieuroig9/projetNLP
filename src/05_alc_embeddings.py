"""
Etape 5 — Embeddings ALC (A La Carte)
Charge FastText FR 300d, calcule la matrice de transformation A
sur le corpus Archelec, puis extrait les embeddings contextuels
pour les mots-cibles dans chaque document.

Reference : Khodak et al. (2018) — A La Carte Embedding
"""

import numpy as np
import pandas as pd
from pathlib import Path
from gensim.models import KeyedVectors
from tqdm import tqdm
import pickle
import time

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_DIR / "data" / "corpus_clean.parquet"
FASTTEXT_PATH = PROJECT_DIR / "data" / "fasttext_vectors_frwiki.vec"
MATRIX_A_PATH = PROJECT_DIR / "data" / "matrix_A_frwiki.npy"
EMBEDDINGS_PATH = PROJECT_DIR / "data" / "alc_embeddings.pkl"

EMBEDDING_DIM = 300
CONTEXT_WINDOW = 5  # mots de chaque cote

MOTS_CIBLES = ["europe", "immigration", "sécurité", "emploi", "chômage",
               "famille", "école", "impôt", "social", "liberté"]

# Variantes pour capturer les formes flechies des mots-cibles
MOTS_CIBLES_VARIANTES = {
    "europe": ["europe", "européen", "européens", "européenne", "européennes"],
    "immigration": ["immigration", "immigré", "immigrés", "immigrée", "immigrées",
                     "immigrer", "étranger", "étrangers", "étrangère", "étrangères"],
    "sécurité": ["sécurité", "sécuritaire", "sécuritaires", "sûreté"],
    "emploi": ["emploi", "emplois", "travail", "travailleur", "travailleurs",
               "travailleuse", "travailleuses"],
    "chômage": ["chômage", "chômeur", "chômeurs", "chômeuse", "chômeuses"],
    "famille": ["famille", "familles", "familial", "familiale", "familiaux",
                "familiales"],
    "école": ["école", "écoles", "scolaire", "scolaires", "éducation",
              "enseignement"],
    "impôt": ["impôt", "impôts", "fiscal", "fiscale", "fiscaux", "fiscales",
              "fiscalité"],
    "social": ["social", "sociale", "sociaux", "sociales"],
    "liberté": ["liberté", "libertés"],
}


# ---------------------------------------------------------------------------
# Etape 5a — Chargement de FastText
# ---------------------------------------------------------------------------

def load_fasttext(path: Path, vocab: set[str] | None = None) -> KeyedVectors:
    """
    Charge les vecteurs FastText .vec en ne gardant que les mots du vocabulaire
    (pour economiser la memoire).
    """
    if vocab is not None:
        print(f"  Chargement filtre ({len(vocab)} mots du vocabulaire)...")
        # Lire le header pour connaitre le nombre de vecteurs
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline().split()
            n_total, dim = int(header[0]), int(header[1])

        # Charger uniquement les mots du vocabulaire
        kv = KeyedVectors(vector_size=dim)
        words = []
        vectors = []

        with open(path, "r", encoding="utf-8") as f:
            f.readline()  # skip header
            for line in tqdm(f, total=n_total, desc="  FastText"):
                parts = line.rstrip().split(" ")
                word = parts[0]
                if word in vocab:
                    words.append(word)
                    vectors.append(np.array(parts[1:], dtype=np.float32))

        kv.add_vectors(words, vectors)
        print(f"  {len(kv)} vecteurs charges sur {n_total} disponibles")
        return kv
    else:
        print("  Chargement complet (peut prendre du temps)...")
        return KeyedVectors.load_word2vec_format(str(path), binary=False)


def get_corpus_vocabulary(df: pd.DataFrame) -> set[str]:
    """Extrait le vocabulaire unique du corpus."""
    vocab = set()
    for tokens in df["tokens"]:
        if tokens is not None:
            vocab.update(tokens)
    return vocab


# ---------------------------------------------------------------------------
# Etape 5b — Calcul de la matrice de transformation A
# ---------------------------------------------------------------------------

def compute_context_vector(tokens: list[str], position: int, window: int,
                           kv: KeyedVectors) -> np.ndarray | None:
    """
    Calcule le vecteur de contexte moyen autour de la position donnee.
    Retourne None si aucun mot du contexte n'a d'embedding.
    """
    start = max(0, position - window)
    end = min(len(tokens), position + window + 1)

    context_vectors = []
    for i in range(start, end):
        if i == position:
            continue
        word = tokens[i]
        if word in kv:
            context_vectors.append(kv[word])

    if not context_vectors:
        return None
    return np.mean(context_vectors, axis=0)


def compute_matrix_A(df: pd.DataFrame, kv: KeyedVectors,
                     window: int = CONTEXT_WINDOW,
                     max_tokens: int | None = None) -> np.ndarray:
    """
    Calcule la matrice de transformation A par regression :
        A = (sum v_w c_w^T) (sum c_w c_w^T)^{-1}

    Ou v_w est l'embedding FastText du mot cible w, et c_w est la
    moyenne des embeddings du contexte autour de w.

    Cela garantit que A * c_contexte vit dans le meme espace que
    les embeddings FastText, permettant la recherche de PPV.

    Args:
        df: DataFrame avec colonne 'tokens'
        kv: KeyedVectors FastText
        window: taille de la fenetre de contexte
        max_tokens: nombre max de tokens a traiter (None = tous)
    """
    dim = kv.vector_size
    # Accumulation du produit croise v_w * c_w^T
    VC = np.zeros((dim, dim), dtype=np.float64)
    # Accumulation de la covariance c_w * c_w^T
    CC = np.zeros((dim, dim), dtype=np.float64)
    n = 0

    total_tokens = df["n_tokens"].sum()
    if max_tokens:
        total_tokens = min(total_tokens, max_tokens)

    token_count = 0
    pbar = tqdm(total=total_tokens, desc="  Matrice A")

    for tokens in df["tokens"]:
        if tokens is None:
            continue
        tokens_list = list(tokens)
        for pos in range(len(tokens_list)):
            if max_tokens and token_count >= max_tokens:
                break

            target_word = tokens_list[pos]
            # On a besoin que le mot cible ait un embedding connu
            if target_word not in kv:
                token_count += 1
                if token_count % 50000 == 0:
                    pbar.update(50000)
                continue

            c = compute_context_vector(tokens_list, pos, window, kv)
            if c is not None:
                v = kv[target_word]
                VC += np.outer(v, c)
                CC += np.outer(c, c)
                n += 1

            token_count += 1
            if token_count % 50000 == 0:
                pbar.update(50000)

        if max_tokens and token_count >= max_tokens:
            break

    pbar.close()
    print(f"  {n} paires (mot, contexte) accumulees sur {token_count} tokens")

    # Regularisation pour stabilite numerique
    CC += 1e-5 * np.eye(dim)

    # A = VC * CC^{-1}  (regression)
    A = VC @ np.linalg.inv(CC)

    return A


# ---------------------------------------------------------------------------
# Etape 5c — Extraction des embeddings ALC contextuels
# ---------------------------------------------------------------------------

def get_alc_embedding(tokens: list[str], target_positions: list[int],
                      A: np.ndarray, kv: KeyedVectors,
                      window: int = CONTEXT_WINDOW) -> np.ndarray | None:
    """
    Calcule l'embedding ALC d'un mot-cible dans un document.

    Pour chaque occurrence du mot-cible, on calcule le vecteur de contexte
    moyen, on le transforme par A, puis on moyenne sur toutes les occurrences.
    """
    embeddings = []
    for pos in target_positions:
        c = compute_context_vector(tokens, pos, window, kv)
        if c is not None:
            alc_vec = A @ c
            embeddings.append(alc_vec)

    if not embeddings:
        return None
    return np.mean(embeddings, axis=0)


def extract_alc_embeddings(df: pd.DataFrame, A: np.ndarray,
                           kv: KeyedVectors) -> dict:
    """
    Pour chaque document et chaque mot-cible, calcule l'embedding ALC.

    Retourne un dict:
        {mot_cible: DataFrame avec colonnes [id_doc, year, bord, embedding]}
    """
    results = {mot: [] for mot in MOTS_CIBLES}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Embeddings ALC"):
        tokens = list(row["tokens"]) if row["tokens"] is not None else []
        if not tokens:
            continue

        for mot_cible in MOTS_CIBLES:
            variantes = MOTS_CIBLES_VARIANTES[mot_cible]
            # Trouver toutes les positions du mot-cible et variantes
            positions = [i for i, t in enumerate(tokens) if t in variantes]

            if not positions:
                continue

            emb = get_alc_embedding(tokens, positions, A, kv)
            if emb is not None:
                results[mot_cible].append({
                    "id_doc": row["id_doc"],
                    "year": row["year"],
                    "bord": row["bord"],
                    "categorie_politique": row["categorie_politique"],
                    "n_occurrences": len(positions),
                    "embedding": emb,
                })

    # Convertir en DataFrames
    for mot in MOTS_CIBLES:
        results[mot] = pd.DataFrame(results[mot])
        print(f"  {mot}: {len(results[mot])} documents avec embedding")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()

    # Charger le corpus
    print("Chargement du corpus...")
    df = pd.read_parquet(INPUT_PATH)
    print(f"  {len(df)} documents, {df['n_tokens'].sum():,} tokens")

    # Vocabulaire du corpus
    print("\nExtraction du vocabulaire...")
    vocab = get_corpus_vocabulary(df)
    # Ajouter les mots-cibles et variantes
    for variantes in MOTS_CIBLES_VARIANTES.values():
        vocab.update(variantes)
    print(f"  {len(vocab):,} mots uniques")

    # Charger FastText (filtre sur le vocabulaire)
    print("\nChargement de FastText...")
    kv = load_fasttext(FASTTEXT_PATH, vocab=vocab)

    # Verifier la couverture
    n_in = sum(1 for w in vocab if w in kv)
    print(f"  Couverture vocabulaire: {n_in}/{len(vocab)} ({100*n_in/len(vocab):.1f}%)")

    # Couverture des mots-cibles
    print("\n  Couverture des mots-cibles:")
    for mot, variantes in MOTS_CIBLES_VARIANTES.items():
        found = [v for v in variantes if v in kv]
        missing = [v for v in variantes if v not in kv]
        print(f"    {mot}: {len(found)}/{len(variantes)} "
              f"{'OK' if not missing else 'MANQUANT: ' + str(missing)}")

    # Calculer la matrice A (ou charger si deja calculee)
    if MATRIX_A_PATH.exists():
        print(f"\nChargement de la matrice A depuis {MATRIX_A_PATH}...")
        A = np.load(MATRIX_A_PATH)
    else:
        print("\nCalcul de la matrice de transformation A...")
        A = compute_matrix_A(df, kv)
        np.save(MATRIX_A_PATH, A)
        print(f"  Matrice A sauvegardee: {MATRIX_A_PATH}")

    print(f"  Forme de A: {A.shape}")
    print(f"  Norme de A: {np.linalg.norm(A):.2f}")

    # Extraire les embeddings ALC
    print("\nExtraction des embeddings ALC contextuels...")
    alc_results = extract_alc_embeddings(df, A, kv)

    # Sauvegarder
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(alc_results, f)
    print(f"\nEmbeddings sauvegardes: {EMBEDDINGS_PATH}")
    print(f"  Taille: {EMBEDDINGS_PATH.stat().st_size / 1e6:.1f} Mo")

    elapsed = time.time() - t0
    print(f"\nTemps total: {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
