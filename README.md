# Legal RAG Faithfulness Evaluator

LLM-as-judge faithfulness evaluation harness for the **Qanun** Bangladeshi legal RAG pipeline.

## Architecture

```
legal-rag-evaluator/
├── backend/                    # FastAPI evaluation engine
│   └── app/
│       ├── api/                # REST endpoints
│       ├── core/               # Config & settings
│       ├── services/           # Judge LLMs, embeddings, Qdrant
│       ├── models/             # Pydantic schemas
│       └── utils/              # Scoring, metrics
├── frontend/                   # React dashboard
│   └── src/
│       ├── components/         # UI components
│       ├── pages/              # Dashboard pages
│       └── hooks/              # API hooks
├── data/
│   ├── samples/                # 150 annotated Bangla–English QA pairs
│   └── results/                # Evaluation outputs (JSON/CSV)
└── scripts/                    # Batch eval runners
```

## Stack

| Layer | Tech |
|-------|------|
| Judge LLMs | Gemini 2.5 Flash, GPT-4.1 |
| Embeddings | Qwen (text-embedding-v3) |
| Vector DB | Qdrant |
| Backend | FastAPI + asyncio |
| Frontend | React + Recharts |
| Data | 150 annotated Bangla–English legal Q&A pairs |

## Quick Start

```bash
# 1. Install backend deps
cd backend && pip install -r requirements.txt

# 2. Set env vars
cp .env.example .env   # fill in API keys

# 3. Run backend
uvicorn app.main:app --reload --port 8000

# 4. Install & run frontend
cd ../frontend && npm install && npm run dev

# 5. Run batch evaluation (150 samples)
cd .. && python scripts/run_batch_eval.py --samples data/samples/annotated_qa.json
```

## Evaluation Metrics

- **Faithfulness Score** (0–1): entailment of answer w.r.t. retrieved clauses  
- **Precision / Recall** over annotated binary labels  
- **Cross-lingual mismatch flag**: Bangla source → English answer grounding gap  
- **Judge Agreement**: Gemini vs GPT-4.1 score delta  
