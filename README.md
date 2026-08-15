# PortNav AI: Intelligent Navigation and Support System for APACS

### RAG • LangChain • FAISS • Sentence Transformers • Ollama • Flask

PortNav AI is an AI-powered **Retrieval-Augmented Generation (RAG)** assistant developed for the **Chennai Port Authority APACS portal**. It provides intelligent navigation and user support for registration, pass services, document requirements, application tracking, and transaction complaints.

The original application is implemented with Python and Flask and integrates FAISS semantic search, Sentence Transformer embeddings, and an Ollama-hosted LLM. The system also supports English/Hindi query handling and responsive web UI components.

---

## Project Overview

| Item | Details |
|---|---|
| **Project** | PortNav AI: Intelligent Navigation and Support System for APACS |
| **Duration** | 1 Month |
| **Platform** | Python, Flask, LangChain, FAISS, Sentence Transformers, Ollama, HTML, CSS, JavaScript |
| **Domain** | Maritime / Port Services / Conversational AI |
| **Architecture** | Retrieval-Augmented Generation (RAG) |

---

## Problem Statement

Users accessing a port-authority portal may need to understand procedures for registration, pass applications, required documents, application tracking, and transaction complaints. Information may be distributed across manuals, forms, and portal workflows, making navigation time-consuming.

**Problem addressed:**

> How can an AI-based assistant provide users with relevant, context-aware guidance for APACS services while grounding responses in the available APACS information?

---

## Objectives

PortNav AI is designed to:

- Help users navigate APACS services
- Answer registration-related questions
- Provide guidance for pass services
- Explain document requirements
- Assist with application tracking
- Provide transaction-complaint guidance
- Retrieve relevant information from APACS documentation
- Generate context-aware answers
- Support English and Hindi queries
- Provide a responsive web interface

---

# System Architecture

```text
                    User Query
                        │
                        ▼
              Flask Web Application
                        │
                        ▼
                 Query Processing
                        │
                        ▼
          Sentence Transformer Embedding
                        │
                        ▼
                 FAISS Semantic Search
                        │
                        ▼
             Relevant APACS Context
                        │
                        ▼
                Ollama-hosted LLM
                        │
                        ▼
               Context-aware Answer
                        │
                        ▼
                      User
```

---

# RAG Pipeline

The system follows a Retrieval-Augmented Generation workflow.

```text
APACS Documents
      │
      ▼
Document Loading
      │
      ▼
Text Processing / Chunking
      │
      ▼
Sentence Transformer Embeddings
      │
      ▼
FAISS Vector Store
      │
      │
      └──────────────┐
                     │
User Query ──────────┘
      │
      ▼
Query Embedding
      │
      ▼
Semantic Retrieval
      │
      ▼
Relevant APACS Chunks
      │
      ▼
Ollama LLM
      │
      ▼
Final Response
```

The retrieval stage supplies domain-specific context to the language model instead of relying solely on the model's pretrained knowledge.

---

# Core Technologies

| Technology | Purpose |
|---|---|
| **Python** | Core programming language |
| **Flask** | Web application backend |
| **LangChain** | RAG/application orchestration |
| **FAISS** | Vector similarity search |
| **Sentence Transformers** | Text embeddings |
| **Ollama** | Local LLM hosting |
| **HTML** | Web interface |
| **CSS** | UI styling |
| **JavaScript** | Client-side interaction |

---

# Key Features

## 1. Retrieval-Augmented Generation

The application retrieves relevant APACS information before generating an answer.

```text
Question
   ↓
Embedding
   ↓
FAISS Retrieval
   ↓
Relevant Context
   ↓
LLM
   ↓
Answer
```

This provides a domain-specific grounding mechanism for APACS questions.

## 2. Semantic Search

FAISS is used to retrieve semantically relevant document chunks.

The query is converted into an embedding and compared with the indexed document embeddings.

This enables meaning-based retrieval rather than relying only on exact keyword matches.

## 3. Sentence Transformer Embeddings

Sentence Transformers convert APACS text and user queries into vector representations.

```text
APACS text
   ↓
Sentence Transformer
   ↓
Embedding Vector
   ↓
FAISS
```

## 4. Ollama-hosted LLM

The retrieved APACS context is provided to an LLM hosted through Ollama, which generates the final natural-language response.

## 5. APACS Workflow Assistance

The assistant is designed to support:

- Registration
- Pass services
- Document requirements
- Application tracking
- Transaction complaints
- General APACS portal navigation

## 6. Bilingual Query Handling

The application supports query handling in:

- English
- Hindi

---

# Hallucination Control and Response Grounding

A key design goal is to ground APACS-specific responses in the project's knowledge base.

The intended flow is:

```text
User Question
      ↓
Retrieve relevant APACS information
      ↓
Provide retrieved context to LLM
      ↓
Generate response from available context
```

RAG reduces reliance on unsupported general knowledge, but it does not mathematically guarantee that an LLM can never hallucinate. Therefore, retrieval inspection and response evaluation are included in the project.

---

# Evaluation and Diagnostics

The repository includes utilities for testing and diagnosing the RAG pipeline:

```text
check_environment.py
check_faq_chunks.py
check_vector_store.py
diagnose_vector_store.py
evaluate_rag.py
```

These scripts support checking:

- Environment configuration
- Retrieved chunks
- Vector-store behavior
- RAG responses
- Retrieval quality
- Response-grounding behavior

---

# Project Structure

```text
PortNav-AI/
│
├── assets/
│   ├── Backimg.jpg
│   ├── captain_priyachi.png
│   └── pass_status_image.jpg
│
├── knowledge_base/
│   └── APACS_User_Manual.pdf
│
├── static/
│   ├── css/
│   │   ├── chatbot.css
│   │   ├── login.css
│   │   └── style.css
│   ├── js/
│   │   ├── app.js
│   │   ├── chatbot.js
│   │   └── login.js
│   └── pdfs/
│       ├── passreqapplicationform.pdf
│       └── rfid_manual.pdf
│
├── templates/
│   ├── Transaction_complaint.html
│   ├── admin_login.html
│   ├── admin_messages.html
│   ├── application_form.html
│   ├── chatbot.html
│   ├── contact_us.html
│   ├── footer.html
│   ├── home.html
│   ├── index.html
│   ├── my_complaints.html
│   ├── navbar.html
│   ├── pass_status.html
│   └── user_registration.html
│
├── app.py
├── check_environment.py
├── check_faq_chunks.py
├── check_vector_store.py
├── diagnose_vector_store.py
├── evaluate_rag.py
├── ingest.py
├── requirements.txt
└── .gitignore
```

Generated/runtime files such as vector stores, Flask session data, local databases, Python caches, and backup files are excluded through `.gitignore`.

---

# Main Components

### `app.py`

Main Flask application responsible for application routes and integration of the web interface with the AI/RAG functionality.

### `ingest.py`

Handles the knowledge-ingestion workflow:

```text
Source Documents
      ↓
Document Loading
      ↓
Text Processing
      ↓
Chunking
      ↓
Embeddings
      ↓
FAISS Vector Store
```

### `check_environment.py`

Checks the project environment and required configuration.

### `check_faq_chunks.py`

Inspects retrieved FAQ/document chunks.

### `check_vector_store.py`

Checks vector-store configuration and contents.

### `diagnose_vector_store.py`

Provides diagnostic support for retrieval/vector-store issues.

### `evaluate_rag.py`

Used to evaluate the RAG pipeline and responses.

---

# Example Use Cases

### Registration

```text
How do I register on the APACS portal?
```

### Pass Application

```text
What documents are required for a pass application?
```

### Application Status

```text
How can I check my application status?
```

### Transaction Complaint

```text
How can I raise a transaction complaint?
```

### Document Guidance

```text
Which documents are required for this application?
```

### Hindi Queries

Users can submit supported queries in Hindi as well as English.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/Priyadarshini2/PortNav-AI.git
cd PortNav-AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Windows:

```cmd
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Ollama Configuration

PortNav AI uses an Ollama-hosted LLM for response generation.

Install Ollama locally and ensure that the model configured in the application is available.

Check installed models with:

```bash
ollama list
```

If the required model is not available, download it using the appropriate Ollama command.

After configuring Ollama, start the Flask application:

```bash
python app.py
```

The Ollama-based setup runs locally, so no Ollama API key is stored in this repository.

---

# Groq Configuration (Optional)

PortNav AI can also be configured to use Groq for LLM-based response generation during local development.

The local Groq startup script is intentionally **not included in the GitHub repository**. Configure the Groq API key manually in the local environment.

### Windows PowerShell

#### Step 1: Obtain a Groq API Key

Create a Groq API key from the Groq developer console.

#### Step 2: Set the API Key

Open PowerShell in the project directory and run:

```powershell
$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"
```

Replace `YOUR_GROQ_API_KEY` with your actual key.

#### Step 3: Verify the Environment Variable

Run:

```powershell
if ($env:GROQ_API_KEY) {
    Write-Host "GROQ_API_KEY is configured."
} else {
    Write-Host "GROQ_API_KEY is not configured."
}
```

Do not share or commit the displayed key.

#### Step 4: Start the Application

After configuring the API key:

```powershell
python app.py
```

#### Step 5: Access the Application

Open the local Flask URL displayed in the terminal, commonly:

```text
http://127.0.0.1:5000
```

### Security

The API key must remain local and must never be committed to GitHub.

The local Groq startup script is excluded through `.gitignore`.

---

# Build / Refresh the Knowledge Base

Run:

```bash
python ingest.py
```

The ingestion workflow creates the searchable representation of the APACS source material.

```text
APACS Documents
      ↓
ingest.py
      ↓
Text Processing
      ↓
Embeddings
      ↓
FAISS Vector Store
```

Generated vector-store files are excluded from Git and can be recreated locally.

---

# Run the Application

Start Flask:

```bash
python app.py
```

Then open the local URL displayed by Flask, commonly:

```text
http://127.0.0.1:5000
```

---

# Security

No API keys, passwords, tokens, or other secrets should be committed to the repository.

The `.gitignore` excludes local configuration and runtime files such as:

- `.env`
- `.env.*`
- Local databases
- Flask session data
- Generated vector stores
- Local Groq startup scripts

If an external LLM provider is used during development, credentials should be supplied through environment variables or another secure configuration mechanism.

Never commit real API keys, passwords, or access tokens to GitHub.

---

# Limitations

The system is designed specifically around the APACS domain and the available source material.

Response quality depends on:

- Quality of source documents
- Text chunking
- Embedding quality
- Retrieval accuracy
- Prompt design
- LLM behavior
- Knowledge-base coverage

PortNav AI should be considered an **AI assistance and navigation system**, not a replacement for official authority or human decision-making.

For official decisions, users should rely on the applicable Chennai Port Authority/APACS procedures and authorities.

---

# Future Enhancements

Potential improvements include:

- Improved retrieval evaluation
- Reranking of retrieved chunks
- Expanded APACS knowledge sources
- Improved multilingual retrieval
- Hindi-specific response optimization
- Conversation memory
- Source citations in responses
- Confidence/relevance scoring
- Automated knowledge-base updates
- More extensive hallucination testing
- Docker deployment
- Cloud deployment
- Production monitoring
- Enhanced authentication and role-based access

---

# Project Highlights

PortNav AI demonstrates practical implementation of:

- Retrieval-Augmented Generation
- Semantic search
- Vector databases
- Text embeddings
- Local LLM integration
- Flask application development
- Conversational AI
- Domain-specific knowledge retrieval
- Multilingual query handling
- RAG evaluation and diagnostics
- Front-end and back-end integration

---

# Resume Alignment

**PortNav AI: Intelligent Navigation and Support System for APACS**

**Platform:** Python, Flask, LangChain, FAISS, Sentence Transformers, Ollama, HTML, CSS, JavaScript

**Duration:** 1 Month

**Description:** Developed an AI-powered Retrieval-Augmented Generation (RAG) assistant for the Chennai Port Authority APACS portal, enabling intelligent navigation and user support for registration, pass services, document requirements, application tracking, and transaction complaints. Built a Flask-based web application integrating FAISS semantic search, Sentence Transformer embeddings, and an Ollama-hosted LLM to deliver accurate, context-aware responses. Implemented bilingual (English/Hindi) query handling, responsive UI components, and modular workflow-based assistance to enhance user experience and streamline access to APACS services.

---

## Author

**Priyadarshini Behera**

**Project:** PortNav AI: Intelligent Navigation and Support System for APACS

**Technologies:** Python • Flask • LangChain • FAISS • Sentence Transformers • Ollama • HTML • CSS • JavaScript
