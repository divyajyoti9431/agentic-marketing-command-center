# 🎯 Agentic Marketing Command Center

A production-grade **multi-agent AI system** that automates end-to-end marketing workflows. Built with GPT-4o, FastAPI, and a custom RAG pipeline — no LangChain, no bloat.

## 🎬 Demo

[![Demo Video](https://img.shields.io/badge/▶%20Watch%20Demo-FF0000?style=for-the-badge&logo=github)](https://github.com/divyajyoti9431/agentic-marketing-command-center/releases/download/v1.0.0/demo.mp4)

> Full walkthrough: multi-agent routing, live RAG retrieval, and synthesized marketing outputs.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────┐
│         Orchestrator Agent          │  ← GPT-4o function calling
│   (routes, coordinates, synthesizes)│
└────────┬────────┬────────┬──────────┘
         │        │        │
         ▼        ▼        ▼
   ┌─────────┐ ┌──────────┐ ┌─────────┐
   │ Content │ │Analytics │ │   SEO   │
   │  Agent  │ │  Agent   │ │  Agent  │
   └────┬────┘ └────┬─────┘ └────┬────┘
        │           │             │
        └───────────┴─────────────┘
                    │
             ┌──────▼──────┐
             │  RAG Pipeline│  ← TF-IDF + Cosine Similarity
             │  (8 docs)    │
             └─────────────┘
                    │
             ┌──────▼──────┐
             │Memory Layer  │  ← Session history + Campaign state
             └─────────────┘
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **Multi-Agent Orchestration** | GPT-4o uses function calling to intelligently route queries to specialist agents |
| **RAG Pipeline** | TF-IDF vectorization + cosine similarity over a seeded marketing knowledge base |
| **Memory Layer** | Per-session conversation history + persistent campaign state |
| **Content Agent** | Ad copy, email campaigns, social posts, landing pages |
| **Analytics Agent** | KPI diagnosis, budget optimization, A/B test recommendations |
| **SEO Agent** | Keyword gaps, on-page optimization, 30-day quick-win plans |
| **Web UI** | Dark-mode dashboard with live agent status, RAG doc viewer, campaign tracker |
| **REST API** | FastAPI with Swagger UI at `/docs` |

---

## 🚀 Quick Start

### 1. Clone & install
```bash
git clone https://github.com/divyajyoti9431/agentic-marketing-command-center
cd agentic-marketing-command-center
pip install -r requirements.txt
```

### 2. Set your OpenAI key
```powershell
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-proj-..."
```

### 3. Run the API server
```bash
python -m uvicorn api:app --port 8001 --reload
```
Open **http://localhost:8001** for the web UI, or **http://localhost:8001/docs** for Swagger.

### 4. Run the CLI demo
```bash
python demo.py --preset   # auto-runs 4 preset marketing scenarios
python demo.py            # interactive REPL
```

---

## 📁 Project Structure

```
agentic-marketing-command-center/
├── marketing_command_center/
│   ├── agents.py       # Orchestrator + Content/Analytics/SEO agents
│   ├── rag.py          # TF-IDF RAG pipeline + 8-doc knowledge base
│   ├── memory.py       # Session memory + campaign state store
│   ├── config.py       # Model config + agent system prompts
│   └── models.py       # Pydantic API models
├── static/
│   └── index.html      # Web UI dashboard
├── api.py              # FastAPI server (5 endpoints)
├── demo.py             # Colorized CLI demo
└── requirements.txt
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/command` | Run a marketing query through the multi-agent system |
| `GET` | `/campaigns` | List all campaigns |
| `POST` | `/campaigns` | Create / update a campaign |
| `POST` | `/ingest` | Add documents to the RAG knowledge base |
| `GET` | `/sessions/{id}` | Get session history and agent output log |
| `GET` | `/health` | Health check |

### Example request
```bash
curl -X POST http://localhost:8001/command \
  -H "Content-Type: application/json" \
  -d '{"query": "Write a LinkedIn ad targeting CMOs", "session_id": "demo-1"}'
```

---

## 🧠 RAG Knowledge Base

The pipeline is pre-seeded with 8 marketing documents:

| Doc | Type |
|-----|------|
| Brand Voice Guidelines | `brand` |
| Persona — Marketing Manager (Maya) | `persona` |
| Persona — CMO (David) | `persona` |
| Q1 2026 Campaign Results | `analytics` |
| Competitor Intelligence | `competitive` |
| SEO Strategy 2026 | `seo` |
| Email Playbook | `playbook` |
| 2026 Budget Allocation | `budget` |

Add your own docs via `POST /ingest`.

---

## 🛠️ Tech Stack

- **LLM**: GPT-4o (OpenAI)
- **Orchestration**: Function calling for intelligent agent routing
- **RAG**: scikit-learn TF-IDF + NumPy cosine similarity
- **API**: FastAPI + Uvicorn
- **UI**: Vanilla HTML/CSS/JS (no framework dependencies)
- **Memory**: In-memory session store (swap for Redis/Postgres in production)

---

## 📋 Role Alignment

Built as a prototype for the **Agentic Marketing Command Center** AI/ML Engineer role:

- ✅ Multi-agent architecture (perception, planning, execution)
- ✅ RAG pipeline (chunking, embedding, retrieval)
- ✅ LLM-driven workflows with memory handling
- ✅ End-to-end AI application with API layer
- ✅ Human-in-the-loop via web UI

---

## 📄 License

MIT
