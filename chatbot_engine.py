
import os
import re
import json
import time
import shutil
import torch
import numpy as np
import faiss

from pypdf import PdfReader
from rank_bm25 import BM25Okapi



def upload_and_index(file_path):

    global advanced_chunks
    global advanced_index
    global advanced_embeddings
    global bm25

    if file_path is None:
        return "Please upload a PDF."

    filename = os.path.basename(file_path)

    if not filename.lower().endswith(".pdf"):
        return "Only PDF files are supported."

    destination = os.path.join(
        DOCUMENT_PATH, filename
    )

    if os.path.exists(destination):
        return "Document already exists."

    reader = PdfReader(file_path)

    new_chunks = []

    chunk_size = 150
    overlap = 30

    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        text = re.sub(
            r"\s+",
            " ",
            page.extract_text() or ""
        ).strip()

        words = text.split()

        start = 0

        while start < len(words):

            end = min(
                start + chunk_size,
                len(words)
            )

            new_chunks.append({
                "chunk_id": (
                    len(advanced_chunks)
                    + len(new_chunks) + 1
                ),
                "source": filename,
                "page": page_number,
                "text": " ".join(words[start:end])
            })

            if end == len(words):
                break

            start = end - overlap

    if not new_chunks:
        return "No readable text found in PDF."

    new_embeddings = np.array(
        model.encode(
            [c["text"] for c in new_chunks],
            normalize_embeddings=True,
            show_progress_bar=True
        ),
        dtype="float32"
    )

    updated_index = faiss.clone_index(
        advanced_index
    )

    updated_index.add(new_embeddings)

    updated_chunks = (
        advanced_chunks + new_chunks
    )

    updated_bm25 = BM25Okapi([
        tokenize_text(c["text"])
        for c in updated_chunks
    ])

    updated_embeddings = np.vstack([
        advanced_embeddings,
        new_embeddings
    ])

    assert (
        len(updated_chunks)
        == updated_index.ntotal
        == len(updated_embeddings)
    )

    # Save updated database
    np.save(
        os.path.join(
            VECTOR_PATH,
            "advanced_embeddings.npy"
        ),
        updated_embeddings
    )

    faiss.write_index(
        updated_index,
        os.path.join(
            VECTOR_PATH,
            "advanced_faiss.index"
        )
    )

    with open(
        os.path.join(
            VECTOR_PATH,
            "advanced_chunks.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            updated_chunks,
            f,
            ensure_ascii=False,
            indent=2
        )

    shutil.copy2(file_path, destination)

    # Update runtime database
    advanced_chunks = updated_chunks
    advanced_index = updated_index
    advanced_embeddings = updated_embeddings
    bm25 = updated_bm25

    # Update RAG engine
    rag_engine.advanced_chunks = advanced_chunks
    rag_engine.advanced_index = advanced_index
    rag_engine.bm25 = bm25

    return (
        "Document indexed successfully!\n"
        f"Document: {filename}\n"
        f"Pages: {len(reader.pages)}\n"
        f"New chunks: {len(new_chunks)}\n"
        f"Total chunks: {len(advanced_chunks)}\n"
        f"Total vectors: {advanced_index.ntotal}"
    )


def get_database_stats():

    documents = len([
        f for f in os.listdir(DOCUMENT_PATH)
        if f.lower().endswith(".pdf")
    ])

    return (
        "### Database Statistics\n"
        f"- Documents: {documents}\n"
        f"- Chunks: {len(advanced_chunks)}\n"
        f"- Vectors: {advanced_index.ntotal}\n"
        f"- Dimensions: {advanced_index.d}\n"
        f"- Device: {device.upper()}"
    )


def process_uploaded_pdf(file_path):

    try:

        status = upload_and_index(file_path)

        return status, get_database_stats()

    except Exception as e:

        return (
            f"Error: {str(e)}",
            get_database_stats()
        )


def detect_intent(message):

    normalized = re.sub(
        r"[^\w\s]",
        "",
        message.lower()
    ).strip()

    normalized = " ".join(normalized.split())

    greetings = {
        "hi", "hello", "hey", "hii",
        "good morning", "good afternoon",
        "good evening", "hey there"
    }

    thanks = {
        "thanks", "thank you",
        "thank you so much"
    }

    farewells = {
        "bye", "goodbye", "see you"
    }

    if normalized in greetings:
        return "greeting"

    if normalized in thanks:
        return "thanks"

    if normalized in farewells:
        return "farewell"

    return "document_question"


def rewrite_query(question, history, max_turns=3):

    question = question.strip()

    if not history or not question:
        return question

    followup_words = {
        "type", "types", "advantages",
        "disadvantages", "examples",
        "applications", "features",
        "uses", "benefits", "limitations",
        "working", "architecture",
        "definition", "more", "details"
    }

    normalized = question.lower().strip(" ?.!")

    is_followup = (
        normalized in followup_words

        or bool(re.search(
            r"\b(it|its|he|his|she|her|they|their|"
            r"there|this|that|these|those|them)\b",
            normalized
        ))

        or normalized.startswith((
            "explain first",
            "explain second",
            "explain third",
            "explain the first",
            "explain the second",
            "explain the third",
            "tell me more",
            "give more",
            "give examples",
            "explain more"
        ))
    )

    if not is_followup:
        return question

    clean_history = []

    for item in history:

        content = item.get("content")

        if not isinstance(content, str):
            continue

        if item["role"] == "user":

            if detect_intent(content) == "document_question":

                clean_history.append({
                    "role": "user",
                    "content": content
                })

        elif item["role"] == "assistant":

            verified = (
                "**Verification Status:** Verified" in content

                or "**Verification Status:** Corrected and verified"
                in content
            )

            if verified:

                clean_history.append({
                    "role": "assistant",
                    "content": content.split("\n\n---")[0]
                    .split("\n\n**Verification Status:**")[0]
                })

    if not clean_history:
        return question

    conversation = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in clean_history[-max_turns * 2:]
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite follow-up questions into standalone "
                "search questions using the conversation history. "
                "Resolve missing subjects and pronouns. "
                "Do not answer the question. "
                "Do not invent information. "
                "Return only the rewritten question.\n\n"

                "Previous: What is statistical learning?\n"
                "Follow-up: types\n"
                "Output: What are the types of statistical learning?\n\n"

                "Previous: What is machine learning?\n"
                "Follow-up: advantages\n"
                "Output: What are the advantages of machine learning?"
            )
        },
        {
            "role": "user",
            "content": (
                f"Conversation:\n{conversation}\n\n"
                f"Follow-up: {question}\n"
                "Standalone question:"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(llm.device)

    with torch.inference_mode():

        outputs = llm.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            use_cache=True
        )

    rewritten = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    rewritten = re.sub(
        r"^(Output|Standalone question|Rewritten question):\s*",
        "",
        rewritten,
        flags=re.IGNORECASE
    ).strip()

    if not rewritten or rewritten.lower() == question.lower():

        previous_questions = [
            item["content"]
            for item in clean_history
            if item["role"] == "user"
        ]

        if previous_questions:

            rewritten = (
                f"{previous_questions[-1]} "
                f"Follow-up: {question}"
            )

    return rewritten or question


def chatbot_response(message, history=None):

    if not message.strip():
        return "Please enter a question."

    response = ask_verified_rag(message)

    answer = response["answer"]
    status = response["status"]

    status_labels = {
        "VERIFIED": "Verified",
        "CORRECTED AND VERIFIED": "Corrected and verified",
        "ABSTAINED": "Information unavailable",
        "VERIFICATION FAILED": "Insufficient verified evidence"
    }

    output = answer

    # Extract citations from final answer
    citations = sorted(set(
        int(n) for n in re.findall(
            r"\[Source\s+(\d+)\]",
            answer,
            flags=re.IGNORECASE
        )
    ))

    cited_sources = []

    for number in citations:

        if 1 <= number <= len(response["sources"]):

            source = response["sources"][number - 1]

            cited_sources.append(
                f"- [Source {number}] "
                f"{source['source']} | "
                f"Page {source['page']}"
            )

    if cited_sources:

        output += "\n\n---\n"
        output += "**Cited Sources:**\n\n"
        output += "\n".join(cited_sources)

    output += (
        f"\n\n**Verification Status:** "
        f"{status_labels.get(status, status)}"
    )

    output += (
        f"\n\n**Processing Time:** "
        f"{response['response_time']} seconds"
    )

    return output


def respond(message, history):

    history = list(history or [])

    message = message.strip()

    if not message:
        return "", history

    start_time = time.time()

    intent = detect_intent(message)

    if intent == "greeting":

        answer = (
            "Hello! I am your General RAG Assistant. "
            "Upload a PDF or ask me a question "
            "about your indexed documents."
        )

    elif intent == "thanks":

        answer = (
            "You're welcome! Feel free "
            "to ask another question."
        )

    elif intent == "farewell":

        answer = "Goodbye! Have a great day."

    else:

        standalone_question = rewrite_query(
            message,
            history
        )

        print("Original:", message)
        print("Rewritten:", standalone_question)

        answer = chatbot_response(
            standalone_question,
            history
        )

    total_time = round(
        time.time() - start_time, 2
    )

    answer += (
        f"\n\n**Total Processing Time:** "
        f"{total_time} seconds"
    )

    history.append({
        "role": "user",
        "content": message
    })

    history.append({
        "role": "assistant",
        "content": answer
    })

    return "", history
