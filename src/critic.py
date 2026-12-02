
import json
import ollama

# ==========================================================
# Configuration
# ==========================================================

CRITIC_MODEL = "qwen3:8b"

SYSTEM_PROMPT = """
You are an expert evaluator for a Retrieval-Augmented Generation (RAG) system.

You MUST evaluate the generated answer ONLY using the retrieved context.

Never use outside knowledge.

Return ONLY valid JSON.

Possible decisions:

1. accept
The answer is completely supported by the retrieved context.

2. rewrite
The retrieved context contains enough information,
but the answer is incomplete, poorly written,
or contains unsupported statements.

3. retrieve_more
The retrieved context itself is insufficient to answer the question.

Never return anything except JSON.
"""


def build_prompt(generator_output):

    return f"""
Question
========

{generator_output["question"]}

Retrieved Context
=================

{generator_output["context"]}

Generated Answer
================

{generator_output["answer"]}

Evaluate the answer.

Return ONLY JSON in this format.

{{
    "decision":"accept | rewrite | retrieve_more",
    "confidence":0.0,
    "summary":"...",
    "missing_points":[
        ...
    ],
    "unsupported_claims":[
        ...
    ],
    "rewrite_instructions":"..."
}}
"""


def default_response():

    return {
        "decision": "rewrite",
        "confidence": 0,
        "summary": "Critic failed to generate valid JSON.",
        "missing_points": [],
        "unsupported_claims": [],
        "rewrite_instructions": ""
    }


def review_answer(generator_output):

    prompt = build_prompt(generator_output)

    response = ollama.generate(
        model=CRITIC_MODEL,
        system=SYSTEM_PROMPT,
        prompt=prompt,
        stream=False
    )

    text = response["response"].strip()

    try:

        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1:
            return default_response()

        text = text[start:end+1]

        result = json.loads(text)

        required = [
            "decision",
            "confidence",
            "summary",
            "missing_points",
            "unsupported_claims",
            "rewrite_instructions"
        ]

        for field in required:

            if field not in result:
                return default_response()

        return result

    except Exception:

        return default_response()