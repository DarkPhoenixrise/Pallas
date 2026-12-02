
from retriever import retrieve
from generator import generate_answer
from critic import review_answer

# ==========================================================
# Configuration
# ==========================================================

MAX_REWRITES = 1
MAX_RETRIEVAL_EXPANSIONS = 1

ACCEPT = "accept"
REWRITE = "rewrite"
RETRIEVE_MORE = "retrieve_more"

DEBUG = True


# ==========================================================
# Main Pipeline
# ==========================================================

def ask(question):

    retrieval_expansions = 0
    rewrites = 0

    top_k_vector = 10
    top_k_bm25 = 10

    while True:

        if DEBUG:
            print("\n" + "=" * 70)
            print("Retrieving relevant chunks...")
            print("=" * 70)

        retrieved_chunks = retrieve(
            question,
            top_k_vector=top_k_vector,
            top_k_bm25=top_k_bm25
        )

        if DEBUG:
            print("\nGenerating answer...\n")

        generated = generate_answer(
            question,
            retrieved_chunks
        )

        if DEBUG:
            print("\nReviewing answer...\n")

        review = review_answer(generated)

        if DEBUG:
            print("=" * 70)
            print(f"Decision   : {review['decision']}")
            print(f"Confidence : {review['confidence']}")
            print(f"Summary    : {review['summary']}")
            print("=" * 70)

        # --------------------------------------------------
        # ACCEPT
        # --------------------------------------------------

        if review["decision"] == ACCEPT:

            return generated["answer"]

        # --------------------------------------------------
        # RETRIEVE MORE
        # --------------------------------------------------

        elif review["decision"] == RETRIEVE_MORE:

            if retrieval_expansions >= MAX_RETRIEVAL_EXPANSIONS:

                if DEBUG:
                    print("\nMaximum retrieval expansions reached.")

                return generated["answer"]

            retrieval_expansions += 1

            top_k_vector *= 2
            top_k_bm25 *= 2

            if DEBUG:
                print("\nRetrieving additional context...\n")

            continue

        # --------------------------------------------------
        # REWRITE
        # --------------------------------------------------

        elif review["decision"] == REWRITE:

            if rewrites >= MAX_REWRITES:

                if DEBUG:
                    print("\nMaximum rewrites reached.")

                return generated["answer"]

            rewrites += 1

            if DEBUG:
                print("\nRewriting answer...\n")

            rewritten = generate_answer(
                question,
                retrieved_chunks,
                review["rewrite_instructions"]
            )

            if DEBUG:
                print("\nReviewing rewritten answer...\n")

            second_review = review_answer(rewritten)

            if DEBUG:
                print("=" * 70)
                print(f"Second Decision   : {second_review['decision']}")
                print(f"Confidence        : {second_review['confidence']}")
                print("=" * 70)

            return rewritten["answer"]

        # --------------------------------------------------
        # UNKNOWN DECISION
        # --------------------------------------------------

        else:

            if DEBUG:
                print("\nUnknown decision returned by critic.")

            return generated["answer"]


# ==========================================================
# CLI
# ==========================================================

def main():

    print("=" * 70)
    print("Advanced Hybrid RAG Assistant")
    print("Type 'exit' to quit.")
    print("=" * 70)

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:
            break

        answer = ask(question)

        print("\nAssistant:\n")
        print(answer)


if __name__ == "__main__":
    main()