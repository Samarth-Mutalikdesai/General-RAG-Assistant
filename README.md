# General RAG Assistant

An AI-powered document question-answering system built using
Retrieval-Augmented Generation (RAG), hybrid retrieval,
cross-encoder reranking, conversational memory, and
NLI-based answer verification.

## Features

- Dynamic PDF uploading and indexing
- Semantic search using FAISS
- Keyword-based retrieval using BM25
- Hybrid search using Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Local LLM-based answer generation
- Conversational memory and query rewriting
- NLI-based factual support verification
- Automatic source citation assignment
- Answer regeneration and abstention
- Interactive Gradio interface
- Persistent vector database
- CPU and GPU support

## System Architecture

User Question
    |
Conversational Query Rewriting
    |
Hybrid Retrieval (FAISS + BM25)
    |
Reciprocal Rank Fusion
    |
Cross-Encoder Reranking
    |
Context Construction
    |
Qwen LLM Answer Generation
    |
NLI Evidence Verification
    |
Citation Assignment / Regeneration / Abstention
    |
Final Answer

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| Reranker | ms-marco-MiniLM-L-6-v2 |
| Language Model | Qwen2.5-1.5B-Instruct |
| Verification Model | nli-deberta-v3-small |
| Deep Learning Framework | PyTorch |
| PDF Processing | PyPDF |
| User Interface | Gradio |

## Project Structure

    General-RAG-Assistant/
    ├── app.py
    ├── rag_engine.py
    ├── verification_engine.py
    ├── chatbot_engine.py
    ├── requirements.txt
    ├── metrics.json
    ├── .gitignore
    └── README.md

The documents, models and vector database directories
are created automatically during application startup.

## Installation

Clone the repository and navigate to the project folder.

Create a virtual environment:

    python -m venv venv

Activate the environment on Windows:

    venv\Scripts\activate

On Linux or macOS:

    source venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Launch the application:

    python app.py

The required AI models are downloaded on the first run.
An internet connection and sufficient storage are required.
A CUDA-compatible GPU is recommended for faster inference.

The standalone application has passed syntax validation.
Clean-environment runtime testing is still pending.

## How to Use

1. Launch the application.
2. Upload a text-based PDF document.
3. Click Index Document.
4. Enter a question about the indexed documents.
5. View the generated answer and cited sources.
6. Ask follow-up questions using conversational memory.

## Performance Evaluation

The system was evaluated using 12 manually designed questions,
including 9 answerable and 3 unanswerable questions.

| Evaluation Metric | Result |
|---|---:|
| Document Retrieval Hit@5 | 88.89% |
| Mean Reciprocal Rank | 0.8889 |
| Keyword Match Rate | 44.44% |
| Verification Success Rate | 44.44% |
| Strict Abstention Success Rate | 66.67% |
| Average Response Time | 4.83 seconds |
| Minimum Response Time | 1.44 seconds |
| Maximum Response Time | 12.96 seconds |

The evaluation was conducted using the Colab implementation
with GPU acceleration.

These results represent a small experimental evaluation,
not a comprehensive benchmark of factual accuracy.

## Limitations

- Small language model may produce incomplete answers.
- Strict verification may reject correct answers.
- NLI verification does not guarantee factual correctness.
- Scanned PDFs without extractable text are unsupported.
- Database writes are not fully crash-safe.
- Evaluation uses a limited manually designed question set.
- Standalone deployment requires additional runtime testing.

## Future Improvements

- Larger or more capable language models
- Improved evidence extraction and claim verification
- OCR support for scanned documents
- Larger evaluation datasets
- Support for additional document formats
- Crash-safe database persistence
- Production-ready deployment

## Author

Samarth Mutalikdesai

BCA Student | Python Developer | AI/ML Enthusiast

Former AI/ML Intern at IIIT Dharwad

Former Google Student Ambassador
