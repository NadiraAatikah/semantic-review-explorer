from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The battery dies way too fast overnight.",
    "Power drains completely even when I'm not using it.",
    "I love the camera quality in low light.",
]

embeddings = model.encode(sentences, convert_to_tensor=True)

print("Shape of embeddings:", embeddings.shape)
print("Battery vs Power Drain:", round(util.cos_sim(embeddings[0], embeddings[1]).item(), 4))
print("Battery vs Camera:", round(util.cos_sim(embeddings[0], embeddings[2]).item(), 4))