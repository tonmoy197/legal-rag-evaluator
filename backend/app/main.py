from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.eval import router as eval_router
from app.api.health import router as health_router
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title="Legal RAG Faithfulness Evaluator",
    description="LLM-as-judge harness for the Qanun Bangladeshi legal RAG pipeline",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(eval_router)


@app.on_event("startup")
async def startup():
    print(f"✅  Legal RAG Evaluator started")
    print(f"   Active judges : {settings.active_judge_models}")
    print(f"   Qanun API     : {settings.qanun_api_base_url}")
    print(f"   Qdrant        : {settings.qdrant_url}/{settings.qdrant_collection}")
