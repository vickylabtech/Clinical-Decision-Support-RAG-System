# Clinical Decision Support RAG System

A portfolio project demonstrating a Retrieval-Augmented Generation (RAG) system for retrieving and answering drug-information questions using FDA-regulated DailyMed Structured Product Labeling (SPL) documents.

The system combines document ingestion, section-aware chunking, semantic retrieval, reranking, and LLM-based answer generation with source references.

**Project status:** Working prototype. Not clinically validated or approved for clinical use.

## 1. Problem Statement

Drug labels contain important information about contraindications, warnings, dosage, drug interactions, adverse reactions, and special populations.

Finding relevant information across lengthy regulatory documents can be time-consuming.

This project explores how RAG can make drug-label information more accessible by retrieving relevant evidence before generating an answer.

## 2. Architecture

### Document Ingestion Pipeline

DailyMed SPL XML documents  
→ XML Loading  
→ SPL Parsing and Metadata Extraction  
→ Section-Aware Chunking  
→ Nomic Embeddings  
→ Local Qdrant Vector Database

### Query Pipeline

User Question  
→ Query Router  
→ Drug Identification  
→ Document Resolution using SET ID and Version  
→ Semantic Retrieval  
→ Cross-Encoder Reranking  
→ Groq LLM  
→ Evidence-Grounded Answer with Source References

The application uses document metadata to restrict retrieval to the selected drug documents.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Document Source | DailyMed SPL XML |
| XML Processing | ElementTree |
| Text Chunking | LangChain Text Splitters |
| Embedding Model | Nomic Embed Text v1.5 |
| Vector Database | Qdrant (Local Persistent Storage) |
| Reranking | Sentence Transformers CrossEncoder |
| LLM | Groq API |
| Backend | FastAPI |
| Frontend | Streamlit |
| Testing | Pytest |

## 4. Project Structure

```text
clinical-decision-support-rag/
│
├── app/
│   ├── api/                 # FastAPI endpoints and security
│   ├── embedding/           # Embedding generation
│   ├── generation/          # Groq LLM integration
│   ├── ingestion/           # XML parsing and chunking
│   ├── models/              # Data models
│   ├── pipeline/            # Query orchestration
│   ├── retrieval/           # Retrieval and reranking
│   ├── routing/             # Query intent classification
│   ├── ui/                  # Streamlit application
│   └── vectorstore/         # Qdrant integration
│
├── tests/                   # Automated tests
├── data/                    # Local data and vector database
│
├── run_drug_ingestion.py
├── validate_spl_metadata.py
├── inspect_indexed_documents.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## 5. Setup Instructions

### Prerequisites

- Python 3.12
- Groq API key
- DailyMed SPL XML documents

### Step 1: Clone the Repository

```bash
git clone https://github.com/vickylabtech/clinical-decision-support-rag.git

cd clinical-decision-support-rag
```

### Step 2: Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

### Step 3: Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip

.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### Step 4: Configure Environment Variables

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Add your own credentials:

```env
GROQ_API_KEY=your_groq_api_key
API_ACCESS_TOKEN=your_secure_access_token
LOG_LEVEL=INFO
```

Never commit the actual `.env` file.

### Step 5: Add DailyMed XML Documents

Place the downloaded SPL XML files inside:

```text
data/
└── raw/
    └── dailymed_xml/
        ├── drug_1.xml
        ├── drug_2.xml
        └── ...
```

### Step 6: Run the Ingestion Pipeline

```powershell
.\.venv\Scripts\python.exe run_drug_ingestion.py
```

This processes the XML documents, extracts metadata, creates chunks and embeddings, stores them in Qdrant, and generates the document catalogue.

The ingestion script uses:

- `data/qdrant/` for local vector storage.
- `data/processed/spl_document_catalog.json` for the document catalogue.

Stop the running API and UI before rebuilding the local Qdrant index.

## 6. Running the Application

Start the backend and frontend in separate terminals.

### Terminal 1: FastAPI

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

### Terminal 2: Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py
```

The Streamlit interface communicates with the FastAPI backend running locally on port 8000.

## 7. Example Questions

The following drug-information questions illustrate the intended use cases:

- What are the contraindications of Metformin?
- What are the warnings and precautions associated with Warfarin?
- Which drugs decrease Warfarin exposure and anticoagulant effect?
- What are the contraindications described in the Cetirizine label?
- What are the renal dosage considerations for Metformin?

Answers are generated using retrieved document evidence and displayed with source metadata.

## 8. Testing

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The current test suite contains 15 passing tests covering query routing and orchestration.

## 9. Current Scope and Limitations

- The current prototype supports single-drug question answering.
- Multi-drug comparison is recognized but its comparison workflow is not implemented.
- Patient-specific clinical recommendations are not supported.
- Retrieval relevance and ranking require further evaluation.
- The indexed document collection is limited and can be expanded through the ingestion pipeline.
- Citation validation checks source-reference consistency; it does not independently establish semantic support for every generated claim.
- The system has not undergone clinical validation or regulatory assessment.

This project is an engineering demonstration and must not be used as a substitute for official prescribing information or professional clinical judgment.

## 10. Future Improvements

- Improve retrieval precision and ranking.
- Expand the DailyMed document collection.
- Improve query routing and handling of complex questions.
- Strengthen evidence-level citation validation.
- Add systematic retrieval and answer-quality evaluation.
- Evaluate performance across more drug labels and clinical question types.

## Disclaimer

This is an educational and portfolio project. It is not a clinically validated Clinical Decision Support System and must not be used to make patient-care decisions.
