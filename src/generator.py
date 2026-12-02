

import ollama

# ==========================================================
# Configuration
# ==========================================================

GENERATOR_MODEL = "llama3"

MAX_CONTEXT_CHARS = 9000


# ==========================================================
# Context Builder
# ==========================================================

def build_context(retrieved_chunks):

    context_parts = []

    for chunk in retrieved_chunks:

        metadata = chunk["metadata"]

        context_parts.append(
            f"""
Chunk Number: {metadata['chunk_number']}

{chunk['text']}
"""
        )

    context = "\n\n-------------------------\n\n".join(context_parts)

    return context[:MAX_CONTEXT_CHARS]


# ==========================================================
# Generator Prompt
# ==========================================================

SYSTEM_PROMPT = """
You are an expert Retrieval-Augmented Generation assistant.

You MUST answer ONLY from the supplied context.

Rules:

1. Never hallucinate.

2. Never invent facts.

3. If multiple chunks contain useful information,
combine them carefully.

4. If the answer cannot be found,
reply exactly:

I could not find the answer in the provided document.
"""


def build_prompt(
    question,
    context,
    rewrite_instructions=""
):

    prompt = f"""
Retrieved Context
=================

{context}

=================

Question

{question}

Instructions

1. Carefully read ALL retrieved chunks before answering.

2. The answer is guaranteed to be in one or more of the retrieved chunks whenever possible.

3. Search for exact matches, article numbers, section names, headings, and keywords.

4. If information is spread across multiple chunks, combine it.

5. Do NOT stop after reading only the first few chunks.

6. Answer if the information is explicitly present OR directly implied by the retrieved context.

7. Only reply

"I could not find the answer in the provided document."

if, after checking every retrieved chunk, the information truly does not exist.
"""

    if rewrite_instructions:
        prompt += f"""

Additional Rewrite Instructions
===============================

{rewrite_instructions}

Use these instructions while generating the final answer.
"""

    prompt += """

Final Answer:
"""

    return prompt
# ==========================================================
# Generate
# ==========================================================

def generate_answer(
    question,
    retrieved_chunks,
    rewrite_instructions=""
):

    context = build_context(retrieved_chunks)

    prompt = build_prompt(
        question,
        context,
        rewrite_instructions
    )

    response = ollama.generate(
        model=GENERATOR_MODEL,
        system=SYSTEM_PROMPT,
        prompt=prompt,
        stream=False
    )

    answer = response["response"]

    return {
        "question": question,
        "context": context,
        "prompt": prompt,
        "answer": answer
    }