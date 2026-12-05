import tiktoken

# o200k_base is the BPE tokenizer used by modern GPT-4o class models
enc = tiktoken.get_encoding("o200k_base")


def analyze_tokens(label: str, text: str, price_per_1m: float = 2.50):
    tokens = enc.encode(text)
    num_tokens = len(tokens)
    chars_per_token = round(len(text) / num_tokens, 2)
    cost_10k_calls = (num_tokens * 10_000 / 1_000_000) * price_per_1m

    print(f"[{label}]")
    print(f"  Tokens: {num_tokens} | Chars/Token: {chars_per_token} | Cost (10k calls): ${cost_10k_calls:.2f}")
    print(f"  First 6 tokens: {[enc.decode([t]) for t in tokens[:6]]}\n")


if __name__ == "__main__":
    samples = {
        "Plain English": "Production RAG systems require chunking, embeddings, and strict latency budgets.",
        "JSON Payload": '{"pipeline": "rag", "chunk_size": 512, "overlap": 50, "top_k": 5}',
        "Python Code": "def cosine_sim(a, b): return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))",
    }

    for label, text in samples.items():
        analyze_tokens(label, text)