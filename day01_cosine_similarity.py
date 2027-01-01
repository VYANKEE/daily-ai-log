"""Day 1 (1 Jan 2027): Cosine similarity from scratch.

RAG retrieval ranks text chunks by how close their embedding
vectors point in the same direction as the query vector.
Formula: cos(a, b) = (a . b) / (|a| * |b|)
"""
import math


def cosine_similarity(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def top_k(query, chunks, k=2):
    scored = [(name, cosine_similarity(query, vec)) for name, vec in chunks.items()]
    return sorted(scored, key=lambda item: item[1], reverse=True)[:k]


if __name__ == "__main__":
    # Toy 3-D vectors; real embeddings have hundreds of dimensions.
    chunks = {
        "kyc_rules": [0.9, 0.1, 0.0],
        "loan_policy": [0.2, 0.9, 0.1],
        "holiday_list": [0.0, 0.1, 0.9],
    }
    query = [0.8, 0.3, 0.0]
    for name, score in top_k(query, chunks):
        print(f"{name}: {score:.3f}")
