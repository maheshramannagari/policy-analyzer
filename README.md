# PolicyMind AI

**Your Company's Knowledge. One Intelligent Assistant.**

PolicyMind AI is a local-first, 100% free and open-source enterprise company policy platform designed for Windows 11 laptops with 8 GB RAM. HR administrators manage company accounts and policy PDFs, while employees receive accurate, private policy answers through a dedicated workspace.

---

## Stage 1 Scope (Completed)

- Organised, modular project architecture for Frontend, FastAPI Backend, SQLite Database, and future AI/PDF/Vector modules.
- Persistent SQLite database (`storage/database/policymind.db`) with `users`, `sessions`, `password_reset_requests`, and `auth_audit_logs`.
- Cryptographically secure authentication (`scrypt` salted password hashing, SHA-256 hashed session tokens, `HttpOnly` session cookies, CSRF protection, and login rate limiting).
- Secure one-time **Initial HR Admin Setup** flow (automatically locked once the first HR Admin is created).
- Enterprise **Emerald (`#0F5C45`), Pure White (`#FFFFFF`), and Tangerine (`#F28C28`)** two-column login page with Show/Hide Password, Remember Me, and HR-verified Forgot Password recovery.
- Role-based access control and automatic redirection:
  - **HR / Admin** → `/hr-dashboard` (Company directory, create Employee/HR accounts, issue 15-minute reset codes, audit logs).
  - **Employee** → `/employee-dashboard` (Calm dark-charcoal workspace prepared for the Stage 2/3 AI Policy Assistant).

---

## Project Structure

```text
policymind-ai/
├── backend/
│   ├── api/
│   │   ├── auth_routes.py         # Setup, Login, Logout, Me, Forgot/Reset/Change Password
│   │   └── user_routes.py         # HR-only User Directory, Account Creation, Reset Codes
│   ├── auth/
│   │   ├── dependencies.py        # Session verification, CSRF check, RBAC guards
│   │   └── security.py            # scrypt hashing, token hashing, validation
│   ├── config/
│   │   └── settings.py            # Environment & path configuration
│   ├── database/
│   │   ├── connection.py          # SQLite WAL connection manager
│   │   └── init_db.py             # Idempotent schema initialization
│   ├── ai_engine/                 # Stage 3: Local Ollama LLM orchestration
│   ├── pdf_processing/            # Stage 2: PyMuPDF extraction & chunking
│   ├── vector_store/              # Stage 2: Sentence Transformers + ChromaDB
│   └── main.py                    # FastAPI app entry point & page routing
├── frontend/
│   ├── assets/                    # Brand hero artwork
│   ├── css/
│   │   ├── tokens.css             # Brand color tokens (Emerald, White, Tangerine & Dark Chat)
│   │   ├── login.css              # Two-column login layout & animations
│   │   └── dashboard.css          # HR light dashboard + Employee dark workspace
│   ├── js/
│   │   ├── api.js                 # Reusable fetch & CSRF client
│   │   ├── login.js               # Login, Initial Admin Setup & Password Recovery
│   │   ├── hr-dashboard.js        # HR directory & account provisioning
│   │   └── employee-dashboard.js  # Employee workspace & password update
│   └── pages/
│       ├── login.html
│       ├── hr-dashboard.html
│       └── employee-dashboard.html
├── storage/
│   ├── database/                  # SQLite database (policymind.db)
│   ├── uploads/policies/          # Stage 2: Uploaded HR policy PDFs
│   └── vector_db/                 # Stage 2: Persistent ChromaDB index
├── run.py                         # Windows 11 single-worker FastAPI launcher
├── requirements.txt               # 100% free & open-source Python dependencies
├── .env.example                   # Environment configuration template
└── README.md
```

---

## Running on Windows 11 (8 GB RAM)

### 1. Prerequisites

- **Python 3.11 or 3.12** (installed from [python.org](https://www.python.org/downloads/windows/) with *"Add python.exe to PATH"* checked).
- **PowerShell** or **Windows Terminal**.

### 2. Create a Virtual Environment

Open PowerShell inside the project root folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

### 3. Install Stage 1 Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

The default values in `.env` run cleanly on `http://127.0.0.1:8000` with SQLite stored at `storage/database/policymind.db`.

### 5. Initialize the SQLite Database

```powershell
python -m backend.database.init_db
```

### 6. Start PolicyMind AI

```powershell
python run.py
```

Open your browser to:

**`http://127.0.0.1:8000`**

### 7. First-Run Setup & Role Verification

1. On first visit, PolicyMind AI automatically detects that no HR Admin exists and displays the **Create Primary HR Admin** setup form.
2. Create your initial HR Admin account (for example, `HR-001`) with a strong password. You will be signed in and redirected to **`/hr-dashboard`**.
3. Click **Add Team Member** in the HR dashboard to create an **Employee** account (for example, `EMP-101`).
4. Sign out and sign back in with the Employee Company ID—you will be routed automatically to the dark-themed **`/employee-dashboard`**.
5. Test **Forgot password?** from the login page: submit a reset request, sign in as HR Admin to click **Issue Reset Code**, and redeem that one-time 15-minute code on the login page.

---

## Upcoming Stages (Not Started Yet)

- **Stage 2**: HR Policy PDF Upload (`PyMuPDF`), text chunking, local embeddings (`Sentence Transformers`), and persistent `ChromaDB` indexing.
- **Stage 3**: Employee AI Policy Chat powered by local `Ollama` (`llama3.2:3b` / `phi3:mini` tuned for 8 GB RAM) inside the dark-charcoal chat interface.
