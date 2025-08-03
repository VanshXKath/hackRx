# HackRx 6.0 - Intelligent Document Retrieval System

Welcome to the **HackRx 6.0** AI-powered document retrieval system! This repository provides a FastAPI-based API for extracting answers from large PDF documents using text chunking, semantic search with sentence transformers, and LLM-powered answer generation via Groq.

---

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Setup & Installation](#setup--installation)
- [Environment Configuration](#environment-configuration)
- [Running Locally](#running-locally)
- [Exposing Your API via Ngrok](#exposing-your-api-via-ngrok)
- [Testing the API](#testing-the-api)
- [HackRx Submission Guidelines](#hackrx-submission-guidelines)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [References](#references)
- [License](#license)

---

## Features

- Download and parse large PDF documents from URLs.
- Clean and chunk text with semantic-aware sentence splitting.
- Produce vector embeddings with fast SentenceTransformers models.
- Perform efficient semantic search using FAISS index.
- Generate concise, accurate answers using Groq LLM API with prompt engineering.
- Async concurrency and caching for fast performance.
- Secure API with Bearer token authentication.

---

## Prerequisites

- Python 3.9+ (3.10+ recommended)
- pip package manager
- (Optional) CUDA-enabled GPU to accelerate embeddings
- Ngrok (optional, to expose local server publicly)
- Groq API key (provided by HackRx)

---

## Setup & Installation

### 1. Clone the repo

```sh
git clone https://github.com/Bhanu-partap-13/hackrxgemini
cd hackrx_project_folder
```

### 2. Create and activate a virtual environment

#### Windows PowerShell

```sh
python -m venv hackrx_env
.\hackrx_env\Scripts\Activate.ps1
```

#### Linux/MacOS

```sh
python3 -m venv hackrx_env
source hackrx_env/bin/activate
```

### 3. Install dependencies

```sh
pip install -r requirements.txt
```

**Key libraries installed:**

- `# Core Framework`
``fastapi==0.104.1`
``uvicorn==0.24.0`
``pydantic==2.5.0`

#### AI/ML Models - Primary
``google-generativeai==0.8.3``
``groq==0.4.1``

#### Advanced Document Processing
``PyMuPDF==1.23.14``
``python-docx==1.1.0``
``mammoth==1.9.1  # Updated to latest version (was 1.7.2)``
``unstructured==0.11.8``

#### Vector Search & Embeddings
``sentence-transformers==2.2.2``
``faiss-cpu==1.7.4``
``numpy==1.24.3``
``torch>=2.0.0``

#### Async & Networking
`aiohttp==3.9.1`
`aiofiles==23.2.0`
`httpx==0.25.2`

#### Text Processing & NLP
`spacy==3.7.2`
`en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl`
`regex==2023.10.3`
`ftfy==6.1.3`

#### Caching & Performance
`redis==5.0.1`
`diskcache==5.6.3`
`orjson==3.9.10`

#### Utilities
`python-dotenv==1.0.0`
`python-multipart==0.0.6`
`tenacity==8.2.3`
`loguru==0.7.2``


### 4. Download NLTK tokenizer models (Run once)

In a python shell or script, run:

```python
import nltk
nltk.download('punkt')
```

---

## Environment Configuration

Create a `.env` file in your project root directory with your Groq API key:

```env
# API Keys
GEMINI_API_KEY=your key
GROQ_API_KEY=your key


# Server Configuration
HOST=0.0.0.0
PORT=8000
WORKERS=1

# Model Configuration - OPTIMIZED
GEMINI_MODEL=gemini-1.5-flash
GROQ_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Performance Settings - OPTIMIZED
MAX_CONTEXT_CHARS=600000
MAX_CONCURRENT_GEMINI=3
MAX_CONCURRENT_GROQ=5

# Rate Limiting - NEW
GEMINI_RPM_LIMIT=15
GEMINI_TPM_LIMIT=200000
REQUEST_DELAY=0.5

# Cache Settings
CACHE_DIR=./cache
MAX_MEMORY_CACHE_SIZE=524288000
MAX_MEMORY_CACHE_ITEMS=100
CACHE_TTL=3600

# Competition Settings
DISABLE_CACHE_FOR_COMPETITION=true
```

Replace `<your_groq_api_key_here>` with your actual API key received from the HackRx Groq platform.

---

## Running Locally

Start your FastAPI server using uvicorn:

```sh
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2 --loop uvloop --reload
```
- OR
```sh
python main.py
```
- `--workers` specifies parallel worker instances (choose based on CPU cores).
- `--loop uvloop` for improved async performance (Linux/Mac recommended).

Your API will be accessible at:
`http://localhost:8000`

---

## Exposing Your API via Ngrok

To make your local API publicly accessible (for HackRx evaluation or testing):

1. Download and install [ngrok](https://ngrok.com/).
2. Launch ngrok to forward your local port:

```sh
ngrok http 8000
```

3. Copy the **HTTP** URL generated (e.g., `http://abcd1234.ngrok.io`).

> **Important:** Use HTTP URL during testing to avoid TLS `BAD_DECRYPT` errors. HTTPS tunnels may cause TLS handshake issues without proper cert setup.

4. Update your test script or HackRx submission to point to this ngrok URL.

---

## Testing the API

Use the provided `test_api.py` or tools like Postman with this sample POST request:

- **Endpoint:**
  `http://localhost:8000/api/v1/hackrx/run`

- **Headers:**
  Authorization: Bearer <YOUR_TOKEN_HERE>
  Content-Type: application/json

- **Body:**
  ```json
  {
    "documents": "<URL_of_policy_pdf>",
    "questions": [
      "What is the grace period for premium payment?",
      "Does the policy cover maternity expenses?"
    ]
  }
  ```

Replace `<URL_of_policy_pdf>` with your desired document URL.

---

## HackRx Submission Guidelines

- Your API endpoint **must accept POST** at `/api/v1/hackrx/run` with JSON body containing `documents` (PDF URL) and `questions` (array of strings).
- Use the exact **Bearer token** given in the code for authentication.
- Return an array of answers corresponding to questions in the response.
- Ensure your FastAPI server is always running and accessible (via ngrok or publicly hosted).
- Follow API contract precisely for smooth HackRx evaluation.

---

## Project Structure

```
.
├── main.py                # FastAPI entrypoint & API endpoint
├──utils.py
├──quick_test.py
├──models.py
├──verify_all
├──accuracy_evaluator
├──cache_manager
├──config.py
├── document_processor.py  # PDF download & text chunking
├── vector_store.py        # Embeddings & FAISS search
├── gemini_service.py        # LLM answer generation via Gemini
├── comprehensive_tester.py            # Sample testing script
├── requirements.txt       # Python dependencies
└── .env                   # Environment variables (api keys)

```

---

## Troubleshooting

- **Invalid Token:** Make sure the Authorization header token exactly matches the one in `main.py`.
- **Slow Response Times:** Use in-memory caching and run with multiple uvicorn workers. Consider GPU acceleration.
- **TLS Errors with ngrok:** Use the HTTP ngrok forwarding URL during testing.
- **NLTK Errors:** Make sure `nltk` is installed and `'punkt'` tokenizer is downloaded.
- **Timeouts:** Increase uvicorn worker counts or adjust timeouts as needed.

---

## References

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Uvicorn Server](https://www.uvicorn.org/)
- [Ngrok Docs](https://ngrok.com/docs)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS Library](https://github.com/facebookresearch/faiss)
- [Groq.ai API Docs](https://docs.groq.ai/)
- [NLTK Tokenizer](https://www.nltk.org/api/nltk.tokenize.html)

---

## Github Family

Feel free to raise issues or contribute improvements!
Happy coding and good luck with HackRx 6.0 🎉
