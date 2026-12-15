# PolicyMind AI — Stage 5 Local RAG Intelligence Engine Guide

PolicyMind AI uses a **100% free, local, offline-capable Retrieval-Augmented Generation (RAG)** stack optimized for **Windows 11 laptops with 8 GB RAM**. No paid APIs, OpenAI, or cloud LLM services are used.

---

## 1. Local Technology Stack

| Component | Technology | Default Model / Path | RAM Footprint |
| --- | --- | --- | --- |
| Local LLM | **Ollama** | `qwen2.5:1.5b` (configurable) | ~1.2–1.6 GB |
| Local Embeddings | **Sentence Transformers** | `all-MiniLM-L6-v2` (CPU) | ~90–150 MB |
| Persistent Vector DB | **ChromaDB** (`PersistentClient`) | `storage/vector_db/` | Disk-backed |
| PDF Extraction | **PyMuPDF** (`fitz`) | `storage/uploads/policies/` | Page-by-page |
| Metadata & Memory | **SQLite** (WAL mode) | `storage/database/policymind.db` | Minimal |
| Backend API | **Python + FastAPI** | `http://127.0.0.1:8000` | Lightweight |

---

## 2. Windows 11 Setup Instructions (8 GB RAM)

### Step A — Install and Run Ollama Locally

1. Download and install Ollama for Windows from: `https://ollama.com/download/windows`
2. Open **Windows PowerShell** and verify Ollama is installed:
   ```powershell
   ollama --version
   ```
3. Pull the lightweight local model (recommended for 8 GB RAM):
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
4. Verify the model is available and responds locally:
   ```powershell
   ollama list
   ollama run qwen2.5:1.5b "Reply with Ready."
   ```
   *(Press `Ctrl+D` or type `/bye` to exit the interactive prompt. Keep Ollama running in the system tray, or run `ollama serve` in a terminal.)*

### Step B — Set Up Python Virtual Environment & Dependencies

From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Step C — Configure Environment Variables

Copy `.env.example` to `.env` and verify the local AI values:

```powershell
Copy-Item .env.example .env
```

Default `.env` values tuned for 8 GB RAM:
```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:1.5b
EMBEDDING_MODEL=all-MiniLM-L6-v2
OLLAMA_TIMEOUT_SECONDS=90
OLLAMA_NUM_CTX=2048
OLLAMA_MAX_TOKENS=512
RAG_TOP_K=5
RAG_MIN_RELEVANCE=0.24
```

> **Note:** `OLLAMA_BASE_URL` is strictly restricted to loopback (`127.0.0.1` / `localhost`) to keep all company policy data 100% local.

### Step D — Initialize Database & Start FastAPI

```powershell
python -m backend.database.init_db
python run.py
```

Open `http://127.0.0.1:8000` in your browser (interactive FastAPI OpenAPI docs are available at `http://127.0.0.1:8000/docs`).

---

## 3. Stage 5 AI Engine API Reference

All endpoints require a valid authenticated session cookie (`policymind_session`). Cookie-authenticated `POST` / `DELETE` requests include header `X-Requested-With: PolicyMind-Client`.

### Employee & HR Authenticated Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/ai/health` | AI engine readiness. Employees receive high-level status only (zero internal vector paths); HR receives full Ollama, Embedding, and ChromaDB diagnostics. |
| `POST` | `/api/ai/search` | Active-only, role- and department-filtered policy excerpt search. Excludes archived and unapproved drafts. |
| `POST` | `/api/ai/sources` | Returns verified citations (`policy_title`, `version`, `page_number`, `section_heading`, `excerpt`) matching a query. |
| `POST` | `/api/ai/ask` | Full local RAG pipeline with conversation memory, prompt-injection defense, strict grounding, and verified source citations. Returns HTTP `503` (never fabricates) if Ollama or the model is unavailable. |
| `GET` | `/api/ai/conversations` | Lists the authenticated user's own conversation threads. |
| `GET` | `/api/ai/conversations/{id}` | Retrieves messages and citations for a conversation owned by the current user. |
| `DELETE` | `/api/ai/conversations/{id}` | Deletes a conversation owned by the current user. |

### HR / Admin-Only Endpoints (`403` for Employees)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/ai/knowledge-base/status` | Full policy, version, chunk, and ChromaDB vector store statistics. |
| `GET` | `/api/ai/indexing-status` | Indexing status, progress, SHA-256 hash, and errors per policy (`?policy_id=` optional). |
| `GET` | `/api/ai/hr/diagnostics` | Full diagnostics for Ollama, model availability, embeddings, ChromaDB health, failed PDFs, and actionable alerts. |
| `POST` | `/api/ai/hr/historical-search` | Authorized HR search across both active and archived policy versions (`include_archived: true`). |

### Example `POST /api/ai/ask` Request & Response

Request:
```json
{
  "question": "What is the remote work policy?",
  "conversation_id": null
}
```

Response:
```json
{
  "conversation_id": "conv_a1b2c3d4e5f60718",
  "question": "What is the remote work policy?",
  "used_followup_context": false,
  "answer": "Hybrid employees collaborate in-office on Tuesdays and Wednesdays and may work remotely on Mondays, Thursdays, and Fridays, with core hours from 10:00 AM to 3:00 PM local office time...",
  "formatted_response": "Answer:\n...\n\nSource:\nNorthstar Technologies Company Policy Handbook\nVersion: 1.0\nPage: 3\nSection: 3.1 Standard Hybrid Schedule",
  "grounded": true,
  "citations": [
    {
      "policy_title": "Northstar Technologies Company Policy Handbook",
      "policy_code": "POL-NOTE-250F",
      "version": "1.0",
      "page_number": 3,
      "section_heading": "3.1 Standard Hybrid Schedule",
      "reference": "Northstar Technologies Company Policy Handbook (Version 1.0, Page 3, Section: 3.1 Standard Hybrid Schedule)"
    }
  ],
  "model_used": "qwen2.5:1.5b",
  "active_only": true
}
```

Unsupported / Out-of-Policy Question Response:
```json
{
  "answer": "I couldn't find this information in the approved company policies. Please contact your HR department.",
  "grounded": false,
  "citations": []
}
```

---

## 4. Security, Grounding & Troubleshooting

- **Pre-LLM Access Control**: Policies support `access_scope` (`all_employees`, `department_only`, `hr_only`). Filtering runs in SQLite before ChromaDB retrieval and before any excerpt reaches Ollama.
- **Active-Only Version Isolation**: Employees only search the active approved version (`policies.active_version_id`). Archived and pending-approval drafts are strictly excluded.
- **Prompt Injection Defense**: PDF chunks are sanitized and isolated inside `<approved_policy_excerpt>` data fences so malicious directives inside PDFs are ignored.
- **Zero Fabrication When Offline**: If Ollama is stopped or `qwen2.5:1.5b` is missing, `/api/ai/ask` returns HTTP `503` (`OLLAMA_UNAVAILABLE` / `OLLAMA_MODEL_NOT_FOUND`) with exact recovery instructions for HR—never a fabricated response and never a cloud API fallback.
