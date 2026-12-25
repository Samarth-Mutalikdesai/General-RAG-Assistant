
import os
import json
import torch
import numpy as np
import faiss
import gradio as gr

from rank_bm25 import BM25Okapi

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)

import rag_engine
import verification_engine
import chatbot_engine


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_PATH = os.path.dirname(
    os.path.abspath(__file__)
)

DOCUMENT_PATH = os.path.join(
    PROJECT_PATH, "documents"
)

VECTOR_PATH = os.path.join(
    PROJECT_PATH, "vector_database"
)

MODEL_PATH = os.path.join(
    PROJECT_PATH, "models"
)

for path in [
    DOCUMENT_PATH,
    VECTOR_PATH,
    MODEL_PATH
]:
    os.makedirs(path, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device.upper())


# ==========================================
# 2. LOAD AI MODELS
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device=device,
    cache_folder=MODEL_PATH
)

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device=device,
    cache_dir=MODEL_PATH
)

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    cache_dir=MODEL_PATH
)

llm = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    cache_dir=MODEL_PATH,
    torch_dtype=(
        torch.float16
        if device == "cuda"
        else torch.float32
    ),
    device_map="auto"
)

llm.eval()

nli_tokenizer = AutoTokenizer.from_pretrained(
    "cross-encoder/nli-deberta-v3-small",
    cache_dir=MODEL_PATH
)

nli_model = AutoModelForSequenceClassification.from_pretrained(
    "cross-encoder/nli-deberta-v3-small",
    cache_dir=MODEL_PATH
).to(device)

nli_model.eval()

print("All AI models loaded!")


# ==========================================
# 3. INITIALIZE OR RESTORE DATABASE
# ==========================================

chunks_path = os.path.join(
    VECTOR_PATH, "advanced_chunks.json"
)

embeddings_path = os.path.join(
    VECTOR_PATH, "advanced_embeddings.npy"
)

index_path = os.path.join(
    VECTOR_PATH, "advanced_faiss.index"
)

dimension = model.get_sentence_embedding_dimension()

database_files = [
    chunks_path,
    embeddings_path,
    index_path
]

existing = [
    os.path.exists(path)
    for path in database_files
]

if all(existing):

    with open(chunks_path, "r", encoding="utf-8") as f:
        advanced_chunks = json.load(f)

    advanced_embeddings = np.load(embeddings_path)

    advanced_index = faiss.read_index(index_path)

elif any(existing):

    raise RuntimeError(
        "Incomplete vector database. "
        "Restore the missing database files."
    )

else:

    advanced_chunks = []

    advanced_embeddings = np.empty(
        (0, dimension),
        dtype="float32"
    )

    advanced_index = faiss.IndexFlatIP(dimension)

    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump([], f)

    np.save(
        embeddings_path,
        advanced_embeddings
    )

    faiss.write_index(
        advanced_index,
        index_path
    )

assert (
    len(advanced_chunks)
    == len(advanced_embeddings)
    == advanced_index.ntotal
)

assert (
    advanced_index.d
    == dimension
    == advanced_embeddings.shape[1]
)

tokenize_text = rag_engine.tokenize_text

bm25 = (
    BM25Okapi([
        tokenize_text(chunk["text"])
        for chunk in advanced_chunks
    ])
    if advanced_chunks
    else None
)


# ==========================================
# 4. CONNECT RAG ENGINE
# ==========================================

rag_dependencies = {
    "model": model,
    "advanced_chunks": advanced_chunks,
    "advanced_index": advanced_index,
    "bm25": bm25,
    "reranker": reranker,
    "tokenizer": tokenizer,
    "llm": llm
}

for name, value in rag_dependencies.items():
    setattr(rag_engine, name, value)


# ==========================================
# 5. CONNECT VERIFICATION ENGINE
# ==========================================

verification_dependencies = {
    "model": model,
    "device": device,
    "nli_model": nli_model,
    "nli_tokenizer": nli_tokenizer,
    "tokenizer": tokenizer,
    "llm": llm,
    "build_context": rag_engine.build_context,
    "ask_advanced_rag": rag_engine.ask_advanced_rag
}

for name, value in verification_dependencies.items():
    setattr(verification_engine, name, value)


# ==========================================
# 6. CONNECT CHATBOT ENGINE
# ==========================================

chatbot_dependencies = {
    "PROJECT_PATH": PROJECT_PATH,
    "DOCUMENT_PATH": DOCUMENT_PATH,
    "VECTOR_PATH": VECTOR_PATH,
    "device": device,
    "model": model,
    "advanced_chunks": advanced_chunks,
    "advanced_index": advanced_index,
    "advanced_embeddings": advanced_embeddings,
    "bm25": bm25,
    "tokenize_text": tokenize_text,
    "tokenizer": tokenizer,
    "llm": llm,
    "rag_engine": rag_engine,
    "ask_verified_rag": verification_engine.ask_verified_rag
}

for name, value in chatbot_dependencies.items():
    setattr(chatbot_engine, name, value)


# ==========================================
# 7. HANDLE EMPTY DATABASE
# ==========================================

def safe_respond(message, history):

    history = list(history or [])

    if not message.strip():
        return "", history

    intent = chatbot_engine.detect_intent(message)

    if (
        chatbot_engine.advanced_index.ntotal == 0
        and intent == "document_question"
    ):

        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": "Please upload and index a PDF first."
        })

        return "", history

    return chatbot_engine.respond(message, history)


# ==========================================
# 8. GRADIO APPLICATION
# ==========================================

with gr.Blocks() as demo:

    gr.Markdown("# General RAG Assistant")

    gr.Markdown(
        "Document question answering with hybrid retrieval, "
        "reranking, conversational memory and NLI verification."
    )

    with gr.Row():

        with gr.Column(scale=1):

            gr.Markdown("## Document Management")

            pdf_upload = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                type="filepath"
            )

            upload_button = gr.Button(
                "Index Document",
                variant="primary"
            )

            upload_status = gr.Textbox(
                label="Indexing Status",
                lines=6,
                interactive=False
            )

            database_stats = gr.Markdown(
                chatbot_engine.get_database_stats()
            )

            refresh_button = gr.Button(
                "Refresh Statistics"
            )

        with gr.Column(scale=3):

            chatbot = gr.Chatbot(
                label="General RAG Assistant",
                height=500
            )

            with gr.Row():

                message = gr.Textbox(
                    placeholder="Ask about your documents...",
                    show_label=False,
                    scale=5
                )

                send_button = gr.Button(
                    "Send",
                    variant="primary"
                )

            clear_button = gr.Button("Clear Chat")

    upload_button.click(
        fn=chatbot_engine.process_uploaded_pdf,
        inputs=pdf_upload,
        outputs=[upload_status, database_stats],
        concurrency_id="rag_engine",
        concurrency_limit=1
    )

    refresh_button.click(
        fn=chatbot_engine.get_database_stats,
        outputs=database_stats,
        concurrency_id="rag_engine",
        concurrency_limit=1
    )

    send_button.click(
        fn=safe_respond,
        inputs=[message, chatbot],
        outputs=[message, chatbot],
        concurrency_id="rag_engine",
        concurrency_limit=1
    )

    message.submit(
        fn=safe_respond,
        inputs=[message, chatbot],
        outputs=[message, chatbot],
        concurrency_id="rag_engine",
        concurrency_limit=1
    )

    clear_button.click(
        fn=lambda: ("", []),
        outputs=[message, chatbot]
    )

if __name__ == "__main__":

    demo.queue(default_concurrency_limit=1)

    demo.launch(share=False)
