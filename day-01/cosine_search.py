import numpy as np


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return float(dot_product / (norm_a * norm_b + 1e-10))


def semantic_search(query_vec: np.ndarray, doc_vecs: dict, top_k: int = 2):
    scored = [
        (doc_id, round(cosine_similarity(query_vec, vec), 4))
        for doc_id, vec in doc_vecs.items()
    ]
    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


if __name__ == "__main__":
    # Toy 3D embeddings: [tech_score, finance_score, food_score]
    docs = {
        "doc_1_mlops": np.array([0.92, 0.10, 0.02]),
        "doc_2_fintech": np.array([0.45, 0.88, 0.05]),
        "doc_3_recipe": np.array([0.05, 0.02, 0.95]),
    }

    query = np.array([0.85, 0.20, 0.01])  # "deploying ML pipelines"
    results = semantic_search(query, docs, top_k=2)

    print("Top Matches:", results)