
import os
import json
import chromadb
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_PATH = "./chroma_storage"
COLLECTION_NAME = "my_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBED_MODEL = "nomic-embed-text"

# Number of chunks to process at once
BATCH_SIZE = 200

CHUNKS_JSON = "documents/chunks.json"


def load_document(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def split_into_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            ";",
            ",",
            " ",
            ""
        ]
    )

    chunks = splitter.split_text(text)

    # Remove duplicate chunks while preserving order
    chunks = list(dict.fromkeys(chunk.strip() for chunk in chunks))

    return chunks


def save_chunks_json(chunks):

    chunk_records = []

    for i, chunk in enumerate(chunks):

        chunk_records.append({
            "id": f"chunk_{i}",
            "text": chunk,
            "metadata": {
                "document": "cleaned_input",
                "chunk_number": i,
                "length": len(chunk)
            }
        })

    os.makedirs(os.path.dirname(CHUNKS_JSON), exist_ok=True)

    with open(CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(chunk_records, f, ensure_ascii=False, indent=2)

    print(f"Saved chunk metadata to {CHUNKS_JSON}")


def get_collection():

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
        print("Old collection deleted.")
    except Exception:
        pass

    return client.create_collection(COLLECTION_NAME)


def embed(text):

    response = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=text
    )

    return response["embedding"]


def ingest():

    cleaned_file = "documents/cleaned_input.txt"

    print("Loading cleaned document...")
    text = load_document(cleaned_file)

    print("Splitting document...")
    chunks = split_into_chunks(text)

    print(f"{len(chunks)} chunks created.\n")

    # Save chunks for BM25 and future retrieval methods
    save_chunks_json(chunks)

    collection = get_collection()

    total = len(chunks)

    for start in range(0, total, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total)

        batch_chunks = chunks[start:end]

        ids = []
        docs = []
        embeddings = []
        metadatas = []

        print(f"Processing batch {start+1}-{end} of {total}")

        for i, chunk in enumerate(batch_chunks, start=start):

            embedding = embed(chunk)

            ids.append(f"chunk_{i}")
            docs.append(chunk)
            embeddings.append(embedding)

            metadatas.append({
                "document": "cleaned_input",
                "chunk_number": i,
                "length": len(chunk)
            })

        collection.add(
            ids=ids,
            documents=docs,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"✓ Stored {end}/{total} chunks\n")

    print("=" * 60)
    print("Finished!")
    print(f"Stored {total} chunks.")
    print("=" * 60)


if __name__ == "__main__":
    ingest()