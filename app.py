import pandas as pd
import plotly.express as px
import streamlit as st
from sentence_transformers import SentenceTransformer, util
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Semantic Review Explorer", layout="wide")
st.title("Semantic Review Explorer")
st.caption("Compare dense embeddings (all-MiniLM-L6-v2) against TF-IDF keyword search.")

DEFAULT_REVIEWS = [
    "Battery dies in two hours even when idle.",
    "Cord stopped charging my phone after a week.",
    "Photos look crisp at night, very happy with camera.",
    "Screen freezes every time I open the app.",
    "Runs out of juice before noon on light use.",
    "Earbuds disconnect randomly during calls.",
    "USB-C port feels loose and refuses to hold the cable.",
    "Great speakers and loud volume for the price.",
    "Overheats during video calls and drops to 10% fast.",
    "Face unlock barely works indoors.",
    "Charger brick gets scorching hot.",
    "Lightweight build and comfortable in one hand.",
]


@st.cache_resource
def load_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def compute_embeddings(texts: tuple[str, ...]):
    model = load_model()
    emb = model.encode(list(texts), convert_to_tensor=True, normalize_embeddings=True)
    return emb


uploaded = st.file_uploader("Upload a reviews CSV (uses a `review` or first text column)", type="csv")
if uploaded is not None:
    df = pd.read_csv(uploaded)
    text_col = "review" if "review" in df.columns else df.columns[0]
    reviews = df[text_col].dropna().astype(str).tolist()
else:
    reviews = DEFAULT_REVIEWS

query = st.text_input("Search query", value="power drains way too fast")
top_k = st.slider("Top K results", min_value=1, max_value=min(10, len(reviews)), value=min(5, len(reviews)))

if not reviews or not query.strip():
    st.stop()

review_emb = compute_embeddings(tuple(reviews))
model = load_model()
query_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)

emb_hits = util.semantic_search(query_emb, review_emb, top_k=len(reviews))[0]
emb_scores = {hit["corpus_id"]: hit["score"] for hit in emb_hits}
emb_ranks = {hit["corpus_id"]: idx + 1 for idx, hit in enumerate(emb_hits)}

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(reviews)
tfidf_scores_arr = cosine_similarity(vectorizer.transform([query]), tfidf_matrix)[0]
tfidf_order = tfidf_scores_arr.argsort()[::-1]
tfidf_ranks = {int(idx): rank + 1 for rank, idx in enumerate(tfidf_order)}

rows = []
for idx, text in enumerate(reviews):
    rows.append(
        {
            "review": text,
            "emb_score": round(float(emb_scores[idx]), 4),
            "emb_rank": emb_ranks[idx],
            "tfidf_score": round(float(tfidf_scores_arr[idx]), 4),
            "tfidf_rank": tfidf_ranks[idx],
            "rank_delta_vs_tfidf": tfidf_ranks[idx] - emb_ranks[idx],
        }
    )

results_df = pd.DataFrame(rows).sort_values("emb_score", ascending=False).reset_index(drop=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Embeddings (Semantic)")
    st.dataframe(
        results_df[["emb_rank", "emb_score", "rank_delta_vs_tfidf", "review"]].head(top_k),
        width="stretch",
        hide_index=True,
    )

with col2:
    st.subheader("TF-IDF (Keyword Baseline)")
    tfidf_df = results_df.sort_values("tfidf_score", ascending=False).reset_index(drop=True)
    st.dataframe(
        tfidf_df[["tfidf_rank", "tfidf_score", "review"]].head(top_k),
        width="stretch",
        hide_index=True,
    )

if len(reviews) >= 3:
    st.subheader("2D PCA Map of Review Embeddings")
    coords = PCA(n_components=2, random_state=42).fit_transform(review_emb.cpu().numpy())
    plot_df = pd.DataFrame(
        {
            "pc1": coords[:, 0],
            "pc2": coords[:, 1],
            "review": reviews,
            "similarity": [float(emb_scores[i]) for i in range(len(reviews))],
        }
    )
    fig = px.scatter(
        plot_df,
        x="pc1",
        y="pc2",
        color="similarity",
        hover_data={"review": True, "similarity": ":.3f", "pc1": False, "pc2": False},
    )
    st.plotly_chart(fig, width="stretch")
