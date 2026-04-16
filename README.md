# How Extreme Are Extremes?

Measuring Lexical Polarization Across the French Political Spectrum (1958–1993)

This repository contains the code and the report for an NLP project applying the *à la carte* (ALC) embedding regression framework of Rodriguez, Spirling, and Stewart (2022) to the **Archelec** corpus of French legislative *professions de foi* covering nine elections between 1958 and 1993.

## Pipeline

The `src/` folder contains the full analytical pipeline:

| Script | Purpose |
|---|---|
| `01_data_loading.py` | Load raw OCR text files, join with metadata CSV |
| `02_party_classification.py` | Map `titulaire-soutien` to 7 political categories + binary left/right |
| `02b_data_quality.py` | Per-document OCR quality scoring and filtering |
| `03_preprocessing.py` | OCR artifact removal, normalization, tokenization |
| `04_descriptive_stats.py` | Corpus statistics and visualizations |
| `05_alc_embeddings.py` | Load FastText + pre-computed A, extract ALC embeddings per document × target word |
| `06_ppv_analysis.py` | Nearest neighbors & directional projection |
| `07_embedding_regression.py` | Regression + permutation tests |
| `08_temporal_analysis.py` | Per-election polarization evolution |
| `11_fine_categories.py` | Fine-grained party comparisons (PCF/PS, RPR/FN, etc.) + political spectrum projection |

## External data required

The following large files are not included in the repository and must be downloaded separately:

- **Archelec corpus** (text files for 1958–1993): Internet Archive OCR (`djvu.txt`) for 1958–1968, Arkindex transcriptions for 1973–1993
- **Archelec metadata**: `archelect_search-2.csv` from archelec.sciencespo.fr/explorer
- **FastText French Wikipedia vectors**: `fasttext_vectors_frwiki.vec` from [alcembeddings.org](https://alcembeddings.org/alcdata)
- **Pre-computed A matrix**: `fasttext_transform_frwiki_25.rds` from the same source

## Report

The LaTeX source of the report is in `rapport/main.tex`, using the `neurips_2026.sty` style file. Figures are in `rapport/img/` and their generating scripts produce them under `figures/`.

## References

- Rodriguez, P. L., Spirling, A., & Stewart, B. M. (2023). Embedding regression: Models for context-specific description and inference. *American Political Science Review*.
- Khodak, M., Saunshi, N., Liang, Y., Ma, T., Stewart, B., & Arora, S. (2018). A la carte embedding. *ACL*.
- Wirsching, E., Rodriguez, P. L., Spirling, A., & Stewart, B. M. (2023). Multilanguage word embeddings for social scientists. *Political Analysis*.
