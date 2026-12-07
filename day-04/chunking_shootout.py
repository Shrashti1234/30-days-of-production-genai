import re
import tiktoken

enc = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def fixed_char_chunker(text: str, chunk_size: int = 140, overlap: int = 20):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size].strip())
        start += chunk_size - overlap
    return chunks


def token_aware_sentence_chunker(text: str, max_tokens: int = 30, overlap_sentences: int = 1):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], []

    for sent in sentences:
        candidate = " ".join(current + [sent])
        if current and count_tokens(candidate) > max_tokens:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] + [sent] if overlap_sentences else [sent]
        else:
            current.append(sent)

    if current:
        chunks.append(" ".join(current))
    return chunks


if __name__ == "__main__":
    doc = (
        "Retrieval-Augmented Generation grounds LLMs in external knowledge. "
        "Naive fixed-character chunking slices right through sentences and key metrics. "
        "When a chunk cuts off a critical negation or number, retrieval accuracy drops sharply. "
        "Token-aware sentence chunking respects natural boundaries and stays within token budgets. "
        "Adding a 1-sentence overlap preserves cross-boundary context for downstream embeddings."
    )

    fixed = fixed_char_chunker(doc, chunk_size=140, overlap=20)
    smart = token_aware_sentence_chunker(doc, max_tokens=30, overlap_sentences=1)

    print(f"=== Fixed-Char Chunking ({len(fixed)} chunks) ===")
    for i, c in enumerate(fixed, 1):
        print(f"  [{i}] ({count_tokens(c)} tok): {c}")

    print(f"\n=== Token-Aware Sentence Chunking ({len(smart)} chunks) ===")
    for i, c in enumerate(smart, 1):
        print(f"  [{i}] ({count_tokens(c)} tok): {c}")