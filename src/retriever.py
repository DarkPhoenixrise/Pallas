

import json
import re
import chromadb
import ollama

from rank_bm25 import BM25Okapi

# ==========================================================
# Configuration
# ==========================================================

CHROMA_PATH = "./chroma_storage"
COLLECTION_NAME = "my_documents"

EMBED_MODEL = "nomic-embed-text"
QUERY_EXPANSION_MODEL = "llama3"

TOP_K_VECTOR = 10
TOP_K_BM25 = 10

RRF_K = 60

CHUNKS_JSON = "documents/chunks.json"

DEBUG = True


# ==========================================================
# Tokenizer
# ==========================================================

def tokenize(text):
    """
    Better tokenizer than .split().
    Removes punctuation while preserving words and numbers.
    """
    return re.findall(r"\b\w+\b", text.lower())


# ==========================================================
# Load BM25 Documents
# ==========================================================

with open(CHUNKS_JSON, "r", encoding="utf-8") as f:
    chunk_records = json.load(f)

documents = [record["text"] for record in chunk_records]

tokenized_documents = [tokenize(doc) for doc in documents]

bm25 = BM25Okapi(tokenized_documents)


# ==========================================================
# Chroma
# ==========================================================

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection(COLLECTION_NAME)


# ==========================================================
# Query Expansion
# ==========================================================

def expand_query(question):

    prompt = f"""
You are an expert search assistant.

Rewrite the user's question into a concise semantic search query.

Keep:
- important keywords
- article numbers
- section numbers
- names
- technical terms

Question:
{question}

Search Query:
"""

    response = ollama.generate(
        model=QUERY_EXPANSION_MODEL,
        prompt=prompt,
        stream=False
    )

    expanded = response["response"].strip()

    if DEBUG:
        print("\nExpanded Query:")
        print(expanded)
        print()

    return expanded


# ==========================================================
# Vector Search
# ==========================================================

def vector_search(query, top_k=TOP_K_VECTOR):

    embedding = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=query
    )["embedding"]

    results = collection.query(
      query_embeddings=[embedding],
      n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for rank, (doc, meta, dist) in enumerate(
        zip(docs, metas, distances)
    ):

        retrieved.append({
            "text": doc,
            "metadata": meta,
            "retrieval_method": "vector",
            "vector_distance": dist,
            "rank": rank
        })

    return retrieved


# ==========================================================
# BM25 Search
# ==========================================================

def bm25_search(query, top_k=TOP_K_BM25):

    tokens = tokenize(query)

    scores = bm25.get_scores(tokens)

    ranked = sorted(
        zip(scores, chunk_records),
        key=lambda x: x[0],
        reverse=True
    )

    retrieved = []

    for rank, (score, record) in enumerate(ranked[:top_k]):

        retrieved.append({
            "text": record["text"],
            "metadata": record["metadata"],
            "retrieval_method": "bm25",
            "bm25_score": score,
            "rank": rank
        })

    return retrieved


# ==========================================================
# Reciprocal Rank Fusion
# ==========================================================

def reciprocal_rank_fusion(*result_lists):

    fused_scores = {}

    for results in result_lists:

        for rank, result in enumerate(results):

            chunk_id = result["metadata"]["chunk_number"]

            if chunk_id not in fused_scores:

                fused_scores[chunk_id] = {
                    "score": 0.0,
                    "result": result
                }

            fused_scores[chunk_id]["score"] += 1 / (RRF_K + rank + 1)

    fused = sorted(
        fused_scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return [x["result"] for x in fused]


# ==========================================================
# Hybrid Retrieval
# ==========================================================

def retrieve(
    question,
    top_k_vector=TOP_K_VECTOR,
    top_k_bm25=TOP_K_BM25
):

    # Expand query
    expanded_query = expand_query(question)

    # Vector search using original question
    vector_original = vector_search(
        question,
        top_k_vector
    )

    # Vector search using expanded query
    vector_expanded = vector_search(
        expanded_query,
        top_k_vector
    )

    # Merge both vector searches
    vector_results = reciprocal_rank_fusion(
        vector_original,
        vector_expanded
    )

    # BM25 search
    bm25_results = bm25_search(
        question,
        top_k_bm25
    )

    # Final hybrid retrieval
    fused_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results
    )

    if DEBUG:

        print("=" * 70)
        print("Hybrid Retrieval Results")
        print("=" * 70)

        for i, result in enumerate(fused_results[:10], start=1):

            print(
                f"{i}. "
                f"Chunk {result['metadata']['chunk_number']} | "
                f"{result['retrieval_method']}"
            )

        print()

    return fused_results