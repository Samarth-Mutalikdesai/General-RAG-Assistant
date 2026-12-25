import os
import re
import time
import torch
import numpy as np
import unicodedata

def advanced_retrieve(query, k=5):

    query_vector = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_vector = np.array(
        query_vector,
        dtype="float32"
    )

    k = min(k, advanced_index.ntotal)

    scores, indices = advanced_index.search(
        query_vector, k
    )

    results = []

    for i, idx in enumerate(indices[0]):

        chunk = advanced_chunks[idx]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": float(scores[0][i])
        })

    return results


def tokenize_text(text):

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()

    return re.findall(r"\w+", text)


def bm25_retrieve(query, k=5):

    query_tokens = tokenize_text(query)

    scores = bm25.get_scores(query_tokens)

    indices = np.argsort(-scores)[:k]

    results = []

    for idx in indices:

        chunk = advanced_chunks[idx]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": float(scores[idx])
        })

    return results


def hybrid_retrieve(query, k=5, candidate_k=10):

    faiss_results = advanced_retrieve(
        query, k=candidate_k
    )

    bm25_results = bm25_retrieve(
        query, k=candidate_k
    )

    combined = {}

    for results in [faiss_results, bm25_results]:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id not in combined:

                combined[chunk_id] = {
                    **result,
                    "rrf_score": 0.0
                }

            combined[chunk_id]["rrf_score"] += (
                1 / (60 + rank)
            )

    ranked_results = sorted(
        combined.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return ranked_results[:k]


def rerank_results(query, results, k=3):

    if not results:
        return []

    pairs = [
        [query, result["text"]]
        for result in results
    ]

    scores = reranker.predict(pairs)

    ranked_results = []

    for result, score in zip(results, scores):

        ranked_results.append({
            **result,
            "rerank_score": float(score)
        })

    ranked_results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return ranked_results[:k]


def final_retrieve(query, k=3):

    candidates = hybrid_retrieve(
        query,
        k=10,
        candidate_k=15
    )

    results = rerank_results(
        query,
        candidates,
        k=k
    )

    return results


def build_context(results):

    context_parts = []

    for i, result in enumerate(results, start=1):

        context_parts.append(
            f"[Source {i}]\n"
            f"Document: {result['source']}\n"
            f"Page: {result['page']}\n"
            f"Content: {result['text']}"
        )

    return "\n\n".join(context_parts)


def ask_advanced_rag(question, k=3):

    start = time.time()

    # Step 1: Retrieve and rerank
    results = final_retrieve(question, k=k)

    # Step 2: Build context
    context = build_context(results)

    # Step 3: Prepare prompt
    messages = [
        {
            "role": "system",
            "content": (
                "You are a document question-answering assistant. "
                "Answer only using the provided context. "
                "Do not invent information. "
                "Cite supporting sources using [Source 1], "
                "[Source 2], etc. "
                "If the answer is unavailable, say: "
                "The information is not available in the documents. "
                "Keep your answer clear and concise."
            )
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            )
        }
    ]

    # Step 4: Generate prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(llm.device)

    # Step 5: Generate answer
    with torch.inference_mode():

        outputs = llm.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            use_cache=True
        )

    # Step 6: Decode answer
    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return {
        "question": question,
        "answer": answer.strip(),
        "sources": results,
        "response_time": round(time.time() - start, 2)
    }


def display_response(response):

    print("=" * 70)

    print("QUESTION:")
    print(response["question"])

    print("\nANSWER:")
    print(response["answer"])

    print("\nRETRIEVED SOURCES:")

    for i, source in enumerate(
        response["sources"], start=1
    ):

        print(
            f"[Source {i}] "
            f"{source['source']} | "
            f"Page {source['page']}"
        )

    print(
        "\nResponse time:",
        response["response_time"],
        "seconds"
    )

    print("=" * 70)


