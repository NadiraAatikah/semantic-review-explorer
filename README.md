\# Semantic Review Explorer



Compare dense semantic embeddings (`all-MiniLM-L6-v2`) against a TF-IDF keyword baseline for product review search, ranking deltas, and 2D PCA exploration.



\## What It Does

\- \*\*Side-by-side retrieval:\*\* Ranks reviews using normalized cosine similarity on 384-dimensional embeddings (`sentence-transformers`) vs. `TfidfVectorizer` (`scikit-learn`).

\- \*\*Rank delta visibility:\*\* Highlights reviews that jump up in semantic search even when exact keywords are absent.

\- \*\*CSV support:\*\* Uses a built-in sample review set by default or accepts an uploaded CSV (`review` column or first text column).

\- \*\*2D PCA map:\*\* Projects embeddings into 2D with Plotly to inspect clusters and query similarity.



\## Sample Findings (`search\_demo.py`)

| Query | TF-IDF Top Match | Embeddings Top Match (`all-MiniLM-L6-v2`) |

| --- | --- | --- |

| `charging cable stopped working` | `0.632` — \*Cord stopped charging my phone after a week.\* | `0.769` — \*Cord stopped charging my phone after a week.\* |

| `power drains way too fast` | `0.000` (zero lexical overlap) | `0.336` — \*Battery dies in two hours even when idle.\* |



\## Quickstart (Windows)

```cmd

python -m venv .venv

.venv\\Scripts\\activate

pip install -r requirements.txt

streamlit run app.py



