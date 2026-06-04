"""
Agentic Marketing Command Center — FastAPI server.

Endpoints:
  POST /command          Run a marketing command through the multi-agent system
  GET  /campaigns        List all campaigns in memory
  POST /campaigns        Create/update a campaign
  POST /ingest           Add documents to the RAG knowledge base
  GET  /sessions/{id}    Get session history and agent output log
  GET  /health           Health check
"""

import os
import uuid
import openai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from marketing_command_center import (
    OrchestratorAgent, RAGPipeline, SEED_DOCS, MemoryStore, OPENAI_API_KEY
)
from marketing_command_center.models import (
    CommandRequest, CommandResponse, IngestRequest, CampaignUpsertRequest
)
from marketing_command_center.rag import Document

app = FastAPI(
    title="Agentic Marketing Command Center",
    description="Multi-agent LLM system for end-to-end marketing workflow automation",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable is not set. "
        "Set it before starting the server."
    )

_client = openai.OpenAI(api_key=OPENAI_API_KEY)
_rag = RAGPipeline(top_k=3)
_rag.ingest(SEED_DOCS)
_memory = MemoryStore()
_orchestrator = OrchestratorAgent(_client, _rag, _memory)


app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=FileResponse)
def root():
    return "static/index.html"

@app.get("/health")
def health():
    return {"status": "ok", "docs_in_rag": len(_rag._docs)}


@app.post("/command", response_model=CommandResponse)
def command(req: CommandRequest):
    session_id = req.session_id or str(uuid.uuid4())
    try:
        result = _orchestrator.run(session_id, req.query)
    except openai.APIError as e:
        raise HTTPException(status_code=502, detail=f"LLM API error: {e}")
    return CommandResponse(**result)


@app.get("/campaigns")
def list_campaigns():
    return {"campaigns": _memory.list_campaigns()}


@app.post("/campaigns")
def upsert_campaign(req: CampaignUpsertRequest):
    _memory.upsert_campaign(req.campaign_id, req.data)
    return {"status": "ok", "campaign": _memory.get_campaign(req.campaign_id)}


@app.post("/ingest")
def ingest_doc(req: IngestRequest):
    doc = Document(id=req.id, content=req.content, metadata=req.metadata)
    _rag.ingest([doc])
    return {"status": "ok", "total_docs": len(_rag._docs)}


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    return {
        "history": _memory.get_history(session_id, last_n=50),
        "agent_outputs": _memory.get_agent_outputs(session_id),
    }
