from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

reviews = [
    "Battery dies in two hours even when idle.",
    "Cord stopped charging my phone after a week.",
    "Photos look crisp at night, very happy with camera.",
    "Screen freezes every time I open the app.",
    "Runs out of juice before noon on light use.",
    "Earbuds disconnect randomly during calls.",
]

queries = [
    "charging cable stopped working",
    "power drains way too fast",
]

# 1. Keyword baseline: TF-IDF + cosine similarity
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_reviews = vectorizer.fit_transform(reviews)

# 2. Semantic engine: dense embeddings + cosine similarity
model = SentenceTransformer("all-MiniLM-L6-v2")
review_embeddings = model.encode(reviews, convert_to_tensor=True, normalize_embeddings=True)

for q in queries:
    print("=" * 65)
    print(f"QUERY: {q}")

    tfidf_scores = cosine_similarity(vectorizer.transform([q]), tfidf_reviews)[0]
    best_tfidf = tfidf_scores.argmax()
    print(f"  TF-IDF top match    ({tfidf_scores[best_tfidf]:.3f}): {reviews[best_tfidf]}")

    q_emb = model.encode(q, convert_to_tensor=True, normalize_embeddings=True)
    hits = util.semantic_search(q_emb, review_embeddings, top_k=1)[0]
    best_hit = hits[0]
    print(f"  Embeddings top match ({best_hit['score']:.3f}): {reviews[best_hit['corpus_id']]}")
