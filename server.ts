/**
 * PolicyMind AI — Live Preview & Local Node Server (Port 3000)
 *
 * Serves the exact HTML5 / CSS3 / Vanilla JS frontend (`frontend/`) and shares
 * the exact SQLite schema (`storage/database/policymind.db`), scrypt password
 * hash format, and REST API contract as the Python FastAPI backend (`backend/`).
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import express, { type NextFunction, type Request, type Response } from 'express';
import multer from 'multer';
import {
  backfillPolicyVectorVersion,
  chunkExtractedPages,
  deletePolicyVectors,
  extractPdfPages,
  generateLocalEmbedding,
  queryActivePolicyVectors,
  setActivePolicyVersionVectors,
  upsertPolicyVectors,
} from './server/pdfPipeline.ts';
import {
  FALLBACK_KB_NOT_READY,
  FALLBACK_NO_INFO,
  OllamaEngineError,
  appendConversationTurnAndLogQuestion,
  buildRagMessages,
  buildVerifiedCitations,
  checkOllamaHealth,
  checkVectorStoreHealth,
  contextualizeFollowupQuestion,
  createOrGetConversation,
  extractTextFromUnknown,
  formatGroundedResponse,
  generateOllamaChat,
  getRuntimeAiSettings,
  isFallbackAnswer,
  retrieveAuthorizedPolicyChunks,
  retrieveHrHistoricalChunks,
  stripInternalFieldsForEmployee,
  syncActiveKnowledgeBase,
  synthesizeExtractiveAnswerFromChunks,
  type RagAuthUser,
} from './server/ragEngine.ts';
import {
  OAUTH_STATE_COOKIE_NAME,
  buildGoogleAuthorizeUrl,
  consumeOAuthState,
  createOAuthState,
  deriveRoleUsername,
  exchangeAndVerifyGoogleCode,
  extractUsernameBaseSlug,
  formatAndValidateRoleUsername,
  generateUniqueEmployeeUsername,
  getGoogleOAuthConfig,
  normalizeRoleLoginType,
  renderOAuthCallbackHtml,
  resolveGoogleAccountLogin,
  validateDepartment,
  validateLoginUsernameSuffix,
  type UserRole,
} from './server/googleOAuth.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
dotenv.config({ path: path.join(__dirname, '.env') });

const PORT = Number(process.env.PORT || 3000);
const SESSION_COOKIE_NAME = 'policymind_session';
const SESSION_TTL_HOURS = Number(process.env.SESSION_TTL_HOURS || 8);
const REMEMBER_ME_TTL_HOURS = Number(process.env.REMEMBER_ME_TTL_HOURS || 336);

const FRONTEND_DIR = path.resolve(__dirname, 'frontend');
const SQLITE_DB_PATH = path.resolve(
  __dirname,
  process.env.SQLITE_DB_PATH || 'storage/database/policymind.db'
);
const UPLOAD_DIR = path.resolve(__dirname, process.env.UPLOAD_DIR || 'storage/uploads/policies');
const CHROMA_DIR = path.resolve(__dirname, process.env.CHROMA_PERSIST_DIR || 'storage/vector_db');

// Ensure persistent local storage directories exist
fs.mkdirSync(path.dirname(SQLITE_DB_PATH), { recursive: true });
fs.mkdirSync(UPLOAD_DIR, { recursive: true });
fs.mkdirSync(CHROMA_DIR, { recursive: true });

// Initialize SQLite with identical schema to backend/database/init_db.py
const db = new DatabaseSync(SQLITE_DB_PATH);
db.exec(`
  PRAGMA journal_mode = WAL;
  PRAGMA foreign_keys = ON;
  PRAGMA busy_timeout = 5000;

  CREATE TABLE IF NOT EXISTS users (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      company_id TEXT NOT NULL UNIQUE COLLATE NOCASE,
      username TEXT UNIQUE COLLATE NOCASE,
      login_name TEXT UNIQUE COLLATE NOCASE,
      full_name TEXT NOT NULL,
      email TEXT NOT NULL UNIQUE COLLATE NOCASE,
      department TEXT NOT NULL DEFAULT 'General',
      role TEXT NOT NULL CHECK (role IN ('hr_admin', 'employee')),
      password_hash TEXT NOT NULL,
      is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      last_login_at TEXT
  );

  CREATE TABLE IF NOT EXISTS sessions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      user_id INTEGER NOT NULL,
      token_hash TEXT NOT NULL UNIQUE,
      remember_me INTEGER NOT NULL DEFAULT 0 CHECK (remember_me IN (0, 1)),
      user_agent TEXT,
      ip_address TEXT,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      expires_at TEXT NOT NULL,
      revoked_at TEXT,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
  );

  CREATE TABLE IF NOT EXISTS auth_audit_logs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      company_id TEXT,
      event_type TEXT NOT NULL,
      ip_address TEXT,
      detail TEXT,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
  );

  CREATE TABLE IF NOT EXISTS policies (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      policy_code TEXT NOT NULL UNIQUE COLLATE NOCASE,
      title TEXT NOT NULL,
      category TEXT NOT NULL DEFAULT 'General',
      department TEXT NOT NULL DEFAULT 'General',
      current_version TEXT NOT NULL DEFAULT '1.0',
      effective_date TEXT,
      description TEXT,
      status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'draft', 'archived')),
      file_name TEXT,
      stored_file_name TEXT,
      file_size_bytes INTEGER NOT NULL DEFAULT 0,
      file_hash TEXT,
      page_count INTEGER NOT NULL DEFAULT 0,
      is_indexed INTEGER NOT NULL DEFAULT 0 CHECK (is_indexed IN (0, 1)),
      chunk_count INTEGER NOT NULL DEFAULT 0,
      processing_status TEXT NOT NULL DEFAULT 'uploaded' CHECK (
          processing_status IN (
              'uploaded',
              'processing',
              'extracting_text',
              'generating_embeddings',
              'indexing',
              'ready',
              'failed'
          )
      ),
      processing_progress INTEGER NOT NULL DEFAULT 0,
      processing_error TEXT,
      indexed_at TEXT,
      uploaded_by_user_id INTEGER,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id) ON DELETE SET NULL
  );

  CREATE TABLE IF NOT EXISTS policy_versions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      policy_id INTEGER NOT NULL,
      version TEXT NOT NULL,
      change_summary TEXT,
      status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'draft', 'archived')),
      file_name TEXT,
      file_hash TEXT,
      uploaded_by_user_id INTEGER,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      FOREIGN KEY (policy_id) REFERENCES policies(id) ON DELETE CASCADE,
      FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id) ON DELETE SET NULL
  );

  CREATE TABLE IF NOT EXISTS policy_chunks (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      policy_id INTEGER NOT NULL,
      chunk_index INTEGER NOT NULL,
      page_number INTEGER NOT NULL,
      section_heading TEXT,
      content TEXT NOT NULL,
      token_estimate INTEGER NOT NULL DEFAULT 0,
      vector_id TEXT NOT NULL UNIQUE,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      FOREIGN KEY (policy_id) REFERENCES policies(id) ON DELETE CASCADE
  );

  CREATE TABLE IF NOT EXISTS employee_questions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      user_id INTEGER,
      employee_company_id TEXT NOT NULL,
      question_text TEXT NOT NULL,
      category TEXT NOT NULL DEFAULT 'General',
      answer_text TEXT,
      answer_status TEXT NOT NULL DEFAULT 'unanswered' CHECK (answer_status IN ('answered', 'unanswered', 'needs_review')),
      answered_by_source TEXT,
      asked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      answered_at TEXT,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
  );

  CREATE TABLE IF NOT EXISTS indexing_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      policy_id INTEGER,
      status TEXT NOT NULL DEFAULT 'idle' CHECK (status IN ('idle', 'indexing', 'completed', 'failed')),
      documents_indexed INTEGER NOT NULL DEFAULT 0,
      chunks_indexed INTEGER NOT NULL DEFAULT 0,
      detail TEXT,
      started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      completed_at TEXT,
      FOREIGN KEY (policy_id) REFERENCES policies(id) ON DELETE SET NULL
  );

  CREATE TABLE IF NOT EXISTS organization_settings (
      setting_key TEXT PRIMARY KEY,
      setting_value TEXT NOT NULL,
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      updated_by_user_id INTEGER,
      FOREIGN KEY (updated_by_user_id) REFERENCES users(id) ON DELETE SET NULL
  );

  CREATE INDEX IF NOT EXISTS idx_users_company_id ON users(company_id);
  CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
  CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
  CREATE INDEX IF NOT EXISTS idx_policies_status ON policies(status);
  CREATE INDEX IF NOT EXISTS idx_policies_category ON policies(category);
  CREATE INDEX IF NOT EXISTS idx_policy_versions_policy_id ON policy_versions(policy_id);
  CREATE INDEX IF NOT EXISTS idx_policy_chunks_policy_id ON policy_chunks(policy_id);
  CREATE INDEX IF NOT EXISTS idx_questions_status ON employee_questions(answer_status);
  CREATE INDEX IF NOT EXISTS idx_questions_asked_at ON employee_questions(asked_at);
  CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON auth_audit_logs(created_at);
`);

function ensureColumn(table: string, column: string, definition: string): void {
  const cols = db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
  if (!cols.some((c) => c.name === column)) {
    db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${definition}`);
  }
}

ensureColumn('users', 'username', 'TEXT');
ensureColumn('users', 'login_name', 'TEXT');
ensureColumn('users', 'google_email', 'TEXT');
ensureColumn('users', 'google_sub', 'TEXT');
ensureColumn('users', 'must_change_password', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('policies', 'department', "TEXT NOT NULL DEFAULT 'General'");
ensureColumn('policies', 'active_version_id', 'INTEGER');
ensureColumn('policies', 'effective_date', 'TEXT');
ensureColumn('policies', 'description', 'TEXT');
ensureColumn('policies', 'access_scope', "TEXT NOT NULL DEFAULT 'all_employees'");
ensureColumn('policies', 'stored_file_name', 'TEXT');
ensureColumn('policies', 'file_hash', 'TEXT');
ensureColumn('policies', 'page_count', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('policies', 'processing_status', "TEXT NOT NULL DEFAULT 'uploaded'");
ensureColumn('policies', 'processing_progress', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('policies', 'processing_error', 'TEXT');
ensureColumn('policies', 'indexed_at', 'TEXT');
ensureColumn('policy_versions', 'file_hash', 'TEXT');
ensureColumn('policy_versions', 'approval_status', "TEXT NOT NULL DEFAULT 'approved'");
ensureColumn('policy_versions', 'approved_by_user_id', 'INTEGER');
ensureColumn('policy_versions', 'approved_at', 'TEXT');
ensureColumn('policy_versions', 'effective_date', 'TEXT');
ensureColumn('policy_versions', 'stored_file_name', 'TEXT');
ensureColumn('policy_versions', 'file_size_bytes', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('policy_versions', 'page_count', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('policy_versions', 'chunk_count', 'INTEGER NOT NULL DEFAULT 0');
ensureColumn('policy_versions', 'processing_status', "TEXT NOT NULL DEFAULT 'ready'");
ensureColumn('policy_versions', 'processing_progress', 'INTEGER NOT NULL DEFAULT 100');
ensureColumn('policy_versions', 'processing_error', 'TEXT');
ensureColumn('policy_versions', 'indexed_at', 'TEXT');
ensureColumn('policy_chunks', 'version_id', 'INTEGER');
ensureColumn('policy_chunks', 'is_active_version', 'INTEGER NOT NULL DEFAULT 1');
ensureColumn('indexing_runs', 'policy_id', 'INTEGER');
ensureColumn('indexing_runs', 'version_id', 'INTEGER');
db.exec(`
  CREATE TABLE IF NOT EXISTS ai_conversations (
      id TEXT PRIMARY KEY,
      user_id INTEGER NOT NULL,
      title TEXT NOT NULL DEFAULT 'Policy Inquiry',
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
  );
  CREATE TABLE IF NOT EXISTS ai_messages (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      conversation_id TEXT NOT NULL,
      user_id INTEGER NOT NULL,
      role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
      content TEXT NOT NULL,
      rewritten_query TEXT,
      citations_json TEXT,
      grounded INTEGER NOT NULL DEFAULT 1 CHECK (grounded IN (0, 1)),
      model_used TEXT,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      FOREIGN KEY (conversation_id) REFERENCES ai_conversations(id) ON DELETE CASCADE,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
  );
  CREATE INDEX IF NOT EXISTS idx_policies_file_hash ON policies(file_hash);
  CREATE INDEX IF NOT EXISTS idx_policies_proc_status ON policies(processing_status);
  CREATE INDEX IF NOT EXISTS idx_ai_conversations_user_id ON ai_conversations(user_id, updated_at);
  CREATE INDEX IF NOT EXISTS idx_ai_messages_conv_id ON ai_messages(conversation_id, id);
`);

// Backfill login_name and unique username for any pre-existing accounts
{
  const missingUsers = db
    .prepare("SELECT id, full_name, company_id FROM users WHERE login_name IS NULL OR TRIM(login_name) = ''")
    .all() as Array<{ id: number; full_name: string; company_id: string }>;
  for (const u of missingUsers) {
    let candidate = (u.full_name || u.company_id).trim();
    const conflict = db
      .prepare('SELECT id FROM users WHERE LOWER(login_name) = LOWER(?) AND id != ?')
      .get(candidate, u.id);
    if (conflict) {
      candidate = `${candidate} (${u.id})`;
    }
    db.prepare('UPDATE users SET login_name = ? WHERE id = ?').run(candidate, u.id);
  }

  const allUsersForRoleMigration = db
    .prepare(
      'SELECT id, username, login_name, full_name, email, google_email, company_id, role FROM users ORDER BY id ASC'
    )
    .all() as Array<{
    id: number;
    username: string | null;
    login_name: string | null;
    full_name: string;
    email: string | null;
    google_email: string | null;
    company_id: string;
    role: string;
  }>;

  for (const u of allUsersForRoleMigration) {
    const userRole: UserRole = u.role === 'hr_admin' ? 'hr_admin' : 'employee';
    const expectedSuffix = userRole === 'hr_admin' ? '.hr' : '.employee';
    const currentUsername = String(u.username || '').trim().toLowerCase();

    if (!currentUsername || !currentUsername.endsWith(expectedSuffix)) {
      const firstNameToken = extractUsernameBaseSlug(
        String(u.full_name || '').trim().split(/\s+/)[0] || ''
      );
      const rawBaseSource = currentUsername || String(u.login_name || u.full_name || u.company_id);
      let base = extractUsernameBaseSlug(rawBaseSource);
      if (base.endsWith('.hr')) base = base.slice(0, -3).replace(/[._-]+$/, '');
      if (base.endsWith('.employee')) base = base.slice(0, -9).replace(/[._-]+$/, '');

      // Prefer concise first-name role username (e.g. mahesh.hr) when available during migration
      let candidate =
        firstNameToken.length >= 2 ? `${firstNameToken}${expectedSuffix}` : deriveRoleUsername(base || u.full_name, userRole);

      const firstConflict = db
        .prepare('SELECT id FROM users WHERE LOWER(username) = LOWER(?) AND id != ?')
        .get(candidate, u.id);
      if (firstConflict) {
        candidate = `${(base.length >= 2 ? base : `user${u.id}`).slice(0, 26)}${expectedSuffix}`;
        const secondConflict = db
          .prepare('SELECT id FROM users WHERE LOWER(username) = LOWER(?) AND id != ?')
          .get(candidate, u.id);
        if (secondConflict) {
          candidate = `${(base.length >= 2 ? base : 'user').slice(0, 22)}.${u.id}${expectedSuffix}`;
        }
      }

      db.prepare('UPDATE users SET username = ?, login_name = ? WHERE id = ?').run(
        candidate,
        candidate,
        u.id
      );
    }

    // Backfill google_email from verified non-local email addresses when unset
    const currentGoogleEmail = String(u.google_email || '').trim().toLowerCase();
    const currentEmail = String(u.email || '').trim().toLowerCase();
    if (!currentGoogleEmail && currentEmail && !currentEmail.endsWith('@policymind.local')) {
      const emailConflict = db
        .prepare('SELECT id FROM users WHERE LOWER(COALESCE(google_email, \'\')) = LOWER(?) AND id != ?')
        .get(currentEmail, u.id);
      if (!emailConflict) {
        db.prepare('UPDATE users SET google_email = ? WHERE id = ?').run(currentEmail, u.id);
      }
    }
  }

  db.exec('CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username COLLATE NOCASE);');
  db.exec('CREATE UNIQUE INDEX IF NOT EXISTS idx_users_login_name ON users(login_name COLLATE NOCASE);');
  db.exec(
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_email ON users(google_email COLLATE NOCASE) WHERE google_email IS NOT NULL AND TRIM(google_email) != '';"
  );
  db.exec(
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub ON users(google_sub) WHERE google_sub IS NOT NULL AND TRIM(google_sub) != '';"
  );
  db.exec('CREATE INDEX IF NOT EXISTS idx_policy_chunks_ver_active ON policy_chunks(version_id, is_active_version);');

  // Backfill Stage 3 policies into multi-version policy_versions + vector store version tags
  const existingPolicies = db.prepare('SELECT * FROM policies').all() as Array<Record<string, unknown>>;
  for (const p of existingPolicies) {
    const pid = Number(p.id);
    let activeVerId = p.active_version_id ? Number(p.active_version_id) : null;
    if (!activeVerId) {
      const pv = db
        .prepare('SELECT * FROM policy_versions WHERE policy_id = ? ORDER BY id DESC LIMIT 1')
        .get(pid) as Record<string, unknown> | undefined;
      if (!pv) {
        const res = db
          .prepare(
            `
            INSERT INTO policy_versions (
              policy_id, version, change_summary, status, approval_status,
              approved_by_user_id, approved_at, effective_date, file_name,
              stored_file_name, file_size_bytes, file_hash, page_count,
              chunk_count, processing_status, processing_progress,
              processing_error, indexed_at, uploaded_by_user_id, created_at
            )
            VALUES (?, ?, ?, 'active', 'approved', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            `
          )
          .run(
            pid,
            String(p.current_version || '1.0'),
            String(p.description || 'Initial policy upload'),
            p.uploaded_by_user_id ? Number(p.uploaded_by_user_id) : null,
            String(p.indexed_at || p.created_at || new Date().toISOString()),
            p.effective_date ? String(p.effective_date) : null,
            p.file_name ? String(p.file_name) : null,
            p.stored_file_name ? String(p.stored_file_name) : null,
            Number(p.file_size_bytes || 0),
            p.file_hash ? String(p.file_hash) : null,
            Number(p.page_count || 0),
            Number(p.chunk_count || 0),
            String(p.processing_status || 'ready'),
            Number(p.processing_progress || 100),
            p.processing_error ? String(p.processing_error) : null,
            p.indexed_at ? String(p.indexed_at) : null,
            p.uploaded_by_user_id ? Number(p.uploaded_by_user_id) : null,
            String(p.created_at || new Date().toISOString())
          );
        activeVerId = Number(res.lastInsertRowid);
      } else {
        activeVerId = Number(pv.id);
        db.prepare(
          `
          UPDATE policy_versions
          SET stored_file_name = COALESCE(stored_file_name, ?),
              file_size_bytes = CASE WHEN file_size_bytes = 0 THEN ? ELSE file_size_bytes END,
              effective_date = COALESCE(effective_date, ?),
              page_count = CASE WHEN page_count = 0 THEN ? ELSE page_count END,
              chunk_count = CASE WHEN chunk_count = 0 THEN ? ELSE chunk_count END,
              processing_status = ?,
              processing_progress = ?,
              processing_error = ?,
              indexed_at = COALESCE(indexed_at, ?),
              approval_status = COALESCE(approval_status, 'approved'),
              approved_by_user_id = COALESCE(approved_by_user_id, ?),
              approved_at = COALESCE(approved_at, ?)
          WHERE id = ?
          `
        ).run(
          p.stored_file_name ? String(p.stored_file_name) : null,
          Number(p.file_size_bytes || 0),
          p.effective_date ? String(p.effective_date) : null,
          Number(p.page_count || 0),
          Number(p.chunk_count || 0),
          String(p.processing_status || 'ready'),
          Number(p.processing_progress || 100),
          p.processing_error ? String(p.processing_error) : null,
          p.indexed_at ? String(p.indexed_at) : null,
          p.uploaded_by_user_id ? Number(p.uploaded_by_user_id) : null,
          String(p.indexed_at || p.created_at || new Date().toISOString()),
          activeVerId
        );
      }
      db.prepare('UPDATE policies SET active_version_id = ? WHERE id = ?').run(activeVerId, pid);
      db.prepare(
        'UPDATE policy_chunks SET version_id = ?, is_active_version = 1 WHERE policy_id = ? AND version_id IS NULL'
      ).run(activeVerId, pid);
    }
    if (activeVerId) {
      backfillPolicyVectorVersion(CHROMA_DIR, pid, activeVerId, String(p.status) === 'active');
    }
  }
}

const DEFAULT_ORG_SETTINGS: Record<string, string> = {
  organization_name: 'PolicyMind Enterprise',
  ollama_model: process.env.OLLAMA_MODEL || 'qwen2.5:1.5b',
  embedding_model: process.env.EMBEDDING_MODEL || 'all-MiniLM-L6-v2',
  citation_mode: 'strict',
  session_timeout_hours: String(SESSION_TTL_HOURS),
};

const insertDefaultSetting = db.prepare(
  'INSERT OR IGNORE INTO organization_settings (setting_key, setting_value) VALUES (?, ?)'
);
for (const [key, val] of Object.entries(DEFAULT_ORG_SETTINGS)) {
  insertDefaultSetting.run(key, val);
}
// Upgrade untouched Stage 2 default to lightweight 8 GB RAM qwen2.5:1.5b target
db.prepare(
  "UPDATE organization_settings SET setting_value = ? WHERE setting_key = 'ollama_model' AND setting_value = 'llama3.2:3b' AND updated_by_user_id IS NULL"
).run(DEFAULT_ORG_SETTINGS.ollama_model);

// ============================================================================
// Cryptographic & Validation Helpers (100% compatible with backend/auth/security.py)
// ============================================================================

const SCRYPT_N = 16384;
const SCRYPT_R = 8;
const SCRYPT_P = 1;
const SCRYPT_DKLEN = 32;

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const LOGIN_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9 ._'@-]{1,79}$/;
const USERNAME_PATTERN = /^[a-z0-9][a-z0-9._-]{1,39}$/;

interface AuthenticatedUser {
  id: number;
  session_id: number;
  company_id: string;
  username: string;
  login_name: string;
  full_name: string;
  email: string;
  google_email: string | null;
  department: string;
  role: 'hr_admin' | 'employee';
  is_active: boolean;
  must_change_password: boolean;
  created_at: string;
  last_login_at: string | null;
}

interface AuthedRequest extends Request {
  user?: AuthenticatedUser;
}

function isoUtc(date: Date = new Date()): string {
  return date.toISOString().replace(/\.\d{3}Z$/, 'Z');
}

function normalizeLoginName(value: unknown): string {
  return String(value || '')
    .trim()
    .replace(/\s+/g, ' ');
}

function validateLoginName(value: unknown): string {
  const cleaned = normalizeLoginName(value);
  if (cleaned.length < 2 || cleaned.length > 80 || !LOGIN_NAME_PATTERN.test(cleaned)) {
    throw new Error(
      'Full name must be 2–80 characters using letters, numbers, spaces, dots, hyphens, or underscores.'
    );
  }
  return cleaned;
}

function normalizeUsername(value: unknown): string {
  return String(value || '')
    .trim()
    .toLowerCase();
}

function deriveUsernameFromName(fullName: string): string {
  return String(fullName || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '.')
    .replace(/^[._-]+|[._-]+$/g, '')
    .slice(0, 40);
}

function validateUsername(value: unknown): string {
  const cleaned = normalizeUsername(value);
  if (!USERNAME_PATTERN.test(cleaned)) {
    throw new Error(
      'Username must be 2–40 characters using lowercase letters, numbers, dots, hyphens, or underscores (no spaces).'
    );
  }
  return cleaned;
}

function generateInternalAccountCode(role: string): string {
  const prefix = role === 'hr_admin' ? 'HR' : 'EMP';
  return `${prefix}-${crypto.randomBytes(3).toString('hex').toUpperCase()}`;
}

function buildDefaultEmail(loginName: string, accountCode: string): string {
  const slug =
    loginName
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '.')
      .replace(/^\.+|\.+$/g, '') || 'user';
  return `${slug}.${accountCode.toLowerCase()}@policymind.local`;
}

function validateEmail(value: string): string {
  const normalized = String(value || '').trim().toLowerCase();
  if (normalized.length > 120 || !EMAIL_PATTERN.test(normalized)) {
    throw new Error('Please enter a valid company email address.');
  }
  return normalized;
}

function validatePasswordStrength(password: string): void {
  if (typeof password !== 'string' || password.length < 8 || password.length > 128) {
    throw new Error('Password must be between 8 and 128 characters.');
  }
  if (!/[A-Z]/.test(password)) {
    throw new Error('Password must include at least one uppercase letter.');
  }
  if (!/[a-z]/.test(password)) {
    throw new Error('Password must include at least one lowercase letter.');
  }
  if (!/\d/.test(password)) {
    throw new Error('Password must include at least one number.');
  }
}

function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16);
  const derived = crypto.scryptSync(password, salt, SCRYPT_DKLEN, {
    N: SCRYPT_N,
    r: SCRYPT_R,
    p: SCRYPT_P,
  });
  return `scrypt$${SCRYPT_N}$${SCRYPT_R}$${SCRYPT_P}$${salt.toString('hex')}$${derived.toString('hex')}`;
}

function verifyPassword(password: string, storedHash: string): boolean {
  try {
    const parts = storedHash.split('$');
    if (parts.length !== 6 || parts[0] !== 'scrypt') return false;
    const n = Number(parts[1]);
    const r = Number(parts[2]);
    const p = Number(parts[3]);
    const salt = Buffer.from(parts[4], 'hex');
    const expected = Buffer.from(parts[5], 'hex');
    const derived = crypto.scryptSync(password, salt, expected.length, { N: n, r, p });
    return crypto.timingSafeEqual(derived, expected);
  } catch {
    return false;
  }
}

function dummyPasswordVerify(): void {
  crypto.scryptSync('policymind-timing-pad', Buffer.from('0123456789abcdef'), SCRYPT_DKLEN, {
    N: SCRYPT_N,
    r: SCRYPT_R,
    p: SCRYPT_P,
  });
}

function generateSessionToken(): string {
  return crypto.randomBytes(36).toString('base64url');
}

function hashToken(token: string): string {
  return crypto.createHash('sha256').update(token, 'utf8').digest('hex');
}

function dashboardUrlForRole(role: string): string {
  return role === 'hr_admin' ? '/hr-dashboard' : '/employee-dashboard';
}

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const cookies: Record<string, string> = {};
  if (!cookieHeader) return cookies;
  for (const part of cookieHeader.split(';')) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (!key) continue;
    try {
      cookies[key] = decodeURIComponent(val);
    } catch {
      cookies[key] = val;
    }
  }
  return cookies;
}

function isHttpsRequest(req: Request): boolean {
  const forwarded = String(req.headers['x-forwarded-proto'] || '').split(',')[0].trim();
  if (req.secure || forwarded.toLowerCase() === 'https') {
    return true;
  }
  const origin = String(req.headers.origin || '').toLowerCase();
  const referer = String(req.headers.referer || '').toLowerCase();
  return origin.startsWith('https://') || referer.startsWith('https://');
}

function setSessionCookie(res: Response, req: Request, token: string, rememberMe: boolean): void {
  const maxAge = (rememberMe ? REMEMBER_ME_TTL_HOURS : SESSION_TTL_HOURS) * 3600;
  const parts = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    `Max-Age=${maxAge}`,
  ];
  if (isHttpsRequest(req)) {
    // Unpartitioned Secure; SameSite=None so OAuth popup callback shares session with preview iframe
    parts.push('Secure', 'SameSite=None');
  } else {
    parts.push('SameSite=Lax');
  }
  res.append('Set-Cookie', parts.join('; '));
}

function clearSessionCookie(res: Response, req: Request): void {
  const parts = [`${SESSION_COOKIE_NAME}=`, 'Path=/', 'HttpOnly', 'Max-Age=0'];
  if (isHttpsRequest(req)) {
    parts.push('Secure', 'SameSite=None');
  } else {
    parts.push('SameSite=Lax');
  }
  res.append('Set-Cookie', parts.join('; '));
}

function setOAuthStateCookie(res: Response, req: Request, nonce: string): void {
  const parts = [
    `${OAUTH_STATE_COOKIE_NAME}=${encodeURIComponent(nonce)}`,
    'Path=/auth/callback',
    'HttpOnly',
    'Max-Age=600',
  ];
  if (isHttpsRequest(req)) {
    parts.push('Secure', 'SameSite=None');
  } else {
    parts.push('SameSite=Lax');
  }
  res.append('Set-Cookie', parts.join('; '));
}

function clearOAuthStateCookie(res: Response, req: Request): void {
  const parts = [`${OAUTH_STATE_COOKIE_NAME}=`, 'Path=/auth/callback', 'HttpOnly', 'Max-Age=0'];
  if (isHttpsRequest(req)) {
    parts.push('Secure', 'SameSite=None');
  } else {
    parts.push('SameSite=Lax');
  }
  res.append('Set-Cookie', parts.join('; '));
}

function clientIp(req: Request): string {
  const forwarded = String(req.headers['x-forwarded-for'] || '');
  if (forwarded) return forwarded.split(',')[0].trim();
  return req.socket.remoteAddress || '127.0.0.1';
}

// Lightweight in-memory login rate limiter
const failedAttempts = new Map<string, number[]>();
const RATE_WINDOW_MS = 10 * 60 * 1000;
const RATE_MAX_ATTEMPTS = 7;

function isRateLimited(key: string): boolean {
  const now = Date.now();
  const recent = (failedAttempts.get(key) || []).filter((t) => now - t < RATE_WINDOW_MS);
  failedAttempts.set(key, recent);
  return recent.length >= RATE_MAX_ATTEMPTS;
}

function recordFailedAttempt(key: string): void {
  const list = failedAttempts.get(key) || [];
  list.push(Date.now());
  failedAttempts.set(key, list);
}

function extractSessionToken(req: Request): { token: string | null; fromCookie: boolean } {
  const authHeader = String(req.headers.authorization || '');
  if (authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice(7).trim();
    if (token) return { token, fromCookie: false };
  }
  const cookies = parseCookies(req.headers.cookie);
  if (cookies[SESSION_COOKIE_NAME]) {
    return { token: cookies[SESSION_COOKIE_NAME], fromCookie: true };
  }
  return { token: null, fromCookie: false };
}

function revokeExistingSessionFromRequest(req: Request): void {
  const { token } = extractSessionToken(req);
  if (!token) return;
  db.prepare(
    "UPDATE sessions SET revoked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE token_hash = ? AND revoked_at IS NULL"
  ).run(hashToken(token));
}

function resolveUserFromToken(token: string): AuthenticatedUser | null {
  const tokenHash = hashToken(token);
  const row = db
    .prepare(
      `
      SELECT
        s.id AS session_id,
        s.expires_at,
        s.revoked_at,
        u.id,
        u.company_id,
        COALESCE(u.username, u.login_name, u.full_name) AS username,
        COALESCE(u.login_name, u.username, u.full_name) AS login_name,
        u.full_name,
        u.email,
        u.google_email,
        u.department,
        u.role,
        u.is_active,
        COALESCE(u.must_change_password, 0) AS must_change_password,
        u.created_at,
        u.last_login_at
      FROM sessions s
      INNER JOIN users u ON u.id = s.user_id
      WHERE s.token_hash = ?
      LIMIT 1
      `
    )
    .get(tokenHash) as Record<string, unknown> | undefined;

  if (!row) return null;
  if (row.revoked_at !== null || Number(row.is_active) !== 1) return null;

  const expiresMs = Date.parse(String(row.expires_at));
  if (Number.isNaN(expiresMs) || expiresMs <= Date.now()) {
    db.prepare(
      "UPDATE sessions SET revoked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?"
    ).run(Number(row.session_id));
    return null;
  }

  return {
    id: Number(row.id),
    session_id: Number(row.session_id),
    company_id: String(row.company_id),
    username: String(row.username || row.login_name || row.full_name),
    login_name: String(row.login_name || row.username || row.full_name),
    full_name: String(row.full_name),
    email: String(row.email),
    google_email: row.google_email ? String(row.google_email) : null,
    department: String(row.department),
    role: row.role === 'hr_admin' ? 'hr_admin' : 'employee',
    is_active: true,
    must_change_password: Number(row.must_change_password || 0) === 1,
    created_at: String(row.created_at),
    last_login_at: row.last_login_at ? String(row.last_login_at) : null,
  };
}

function getOptionalUser(req: Request): AuthenticatedUser | null {
  const { token } = extractSessionToken(req);
  if (!token) return null;
  return resolveUserFromToken(token);
}

function requireAuth(req: AuthedRequest, res: Response, next: NextFunction): void {
  const { token, fromCookie } = extractSessionToken(req);
  if (!token) {
    res.status(401).json({ detail: 'Authentication required. Please sign in.' });
    return;
  }

  if (fromCookie && !['GET', 'HEAD', 'OPTIONS'].includes(req.method.toUpperCase())) {
    if (req.headers['x-requested-with'] !== 'PolicyMind-Client') {
      res.status(403).json({ detail: 'Missing required security header for session request.' });
      return;
    }
  }

  const user = resolveUserFromToken(token);
  if (!user) {
    res.status(401).json({ detail: 'Session expired or invalid. Please sign in again.' });
    return;
  }

  req.user = user;
  next();
}

function requireHrAdmin(req: AuthedRequest, res: Response, next: NextFunction): void {
  requireAuth(req, res, () => {
    if (!req.user || req.user.role !== 'hr_admin') {
      res.status(403).json({ detail: 'You do not have permission to access this resource.' });
      return;
    }
    next();
  });
}

// ============================================================================
// Express Application Setup
// ============================================================================

const app = express();
app.set('trust proxy', 1);
app.use(express.json({ limit: '256kb' }));

// Static assets under /static
app.use('/static', express.static(FRONTEND_DIR));

// Health check
app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', service: 'PolicyMind AI' });
});

// Auth routes
app.get('/api/auth/setup-status', (_req, res) => {
  const row = db
    .prepare("SELECT COUNT(1) AS cnt FROM users WHERE role = 'hr_admin'")
    .get() as { cnt: number };
  res.json({ initialized: Number(row.cnt) > 0 });
});

app.post('/api/auth/setup-admin', (req, res) => {
  try {
    const full_name = validateLoginName(req.body?.full_name);
    const rawUsername = String(req.body?.username || req.body?.login_name || '').trim();
    const username = formatAndValidateRoleUsername(rawUsername, full_name, 'hr_admin');
    const department = String(req.body?.department || 'Human Resources').trim() || 'Human Resources';
    const rawPassword = String(req.body?.password || '').trim();
    if (rawPassword) {
      validatePasswordStrength(rawPassword);
    }

    const internalCode = generateInternalAccountCode('hr_admin');
    const rawGoogleEmail = String(req.body?.google_email ?? req.body?.email ?? '').trim();
    const google_email = rawGoogleEmail ? validateEmail(rawGoogleEmail) : null;
    const email = google_email || buildDefaultEmail(username, internalCode);

    const passwordHash = hashPassword(rawPassword || generateSessionToken());
    const nowIso = isoUtc();
    const rawToken = generateSessionToken();
    const expiresAt = isoUtc(new Date(Date.now() + SESSION_TTL_HOURS * 3600 * 1000));
    const ipAddr = clientIp(req);

    let userId = 0;
    db.exec('BEGIN IMMEDIATE');
    try {
      const existing = db
        .prepare("SELECT COUNT(1) AS cnt FROM users WHERE role = 'hr_admin'")
        .get() as { cnt: number };
      if (Number(existing.cnt) > 0) {
        db.exec('ROLLBACK');
        res.status(409).json({
          detail: 'Initial HR Admin setup has already been completed. Please sign in.',
        });
        return;
      }

      const info = db
        .prepare(
          `
          INSERT INTO users (
            company_id, username, login_name, full_name, email, google_email, department, role,
            password_hash, is_active, must_change_password, last_login_at
          )
          VALUES (?, ?, ?, ?, ?, ?, ?, 'hr_admin', ?, 1, 0, ?)
          `
        )
        .run(
          internalCode,
          username,
          username,
          full_name,
          email,
          google_email,
          department,
          passwordHash,
          nowIso
        );

      userId = Number(info.lastInsertRowid);
      revokeExistingSessionFromRequest(req);
      db.prepare(
        `
        INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
        VALUES (?, ?, 0, ?, ?, ?)
        `
      ).run(
        userId,
        hashToken(rawToken),
        String(req.headers['user-agent'] || '').slice(0, 240),
        ipAddr,
        expiresAt
      );

      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run(username, 'initial_admin_setup', ipAddr, `Primary HR Admin account created (${full_name})`);

      db.exec('COMMIT');
    } catch (innerErr) {
      db.exec('ROLLBACK');
      throw innerErr;
    }

    setSessionCookie(res, req, rawToken, false);
    res.status(201).json({
      message: `Initial HR Admin account created (${username}).`,
      redirect_url: '/hr-dashboard',
      user: {
        id: userId,
        username,
        login_name: username,
        full_name,
        email,
        google_email,
        department,
        role: 'hr_admin',
        must_change_password: false,
      },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unable to create HR Admin account.';
    const status = message.includes('UNIQUE') ? 409 : 400;
    res.status(status).json({
      detail:
        status === 409 ? 'An account with this username or Google email is already registered.' : message,
    });
  }
});

app.post('/api/auth/login', (req, res) => {
  const rawIdentifier = String(
    req.body?.username || req.body?.identifier || req.body?.login_name || ''
  )
    .trim()
    .replace(/^@+/, '')
    .toLowerCase();

  const rawLoginType = String(req.body?.login_type || req.body?.role || '').trim();
  const loginType = normalizeRoleLoginType(rawLoginType);
  if (rawLoginType && !loginType) {
    res.status(400).json({ detail: "Invalid login type. Choose 'HR Login' or 'Employee Login'." });
    return;
  }

  const rememberMe = Boolean(req.body?.remember_me);
  const ipAddr = clientIp(req);

  if (rawIdentifier.length < 2) {
    res.status(400).json({
      detail:
        loginType === 'hr_admin'
          ? "Please enter your registered HR username (e.g. mahesh.hr)."
          : loginType === 'employee'
            ? "Please enter your registered employee username (e.g. ravi.employee)."
            : 'Please enter your registered role-based username.',
    });
    return;
  }

  const suffixCheck = validateLoginUsernameSuffix(rawIdentifier, loginType);
  if (!suffixCheck.ok) {
    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      rawIdentifier,
      'login_role_suffix_rejected',
      ipAddr,
      `Rejected username '${rawIdentifier}' on ${loginType || 'unspecified'} login`
    );
    res.status(suffixCheck.status).json({ detail: suffixCheck.detail });
    return;
  }

  const rateKey = `${ipAddr}:${rawIdentifier}`;
  if (isRateLimited(rateKey)) {
    res.status(429).json({
      detail: 'Too many unsuccessful sign-in attempts. Please wait a few minutes and try again.',
    });
    return;
  }

  const user = db
    .prepare(
      `
      SELECT
        id, company_id,
        COALESCE(username, login_name, full_name) AS username,
        COALESCE(login_name, username, full_name) AS login_name,
        full_name, email, google_email, department, role, is_active,
        COALESCE(must_change_password, 0) AS must_change_password
      FROM users
      WHERE LOWER(COALESCE(username, '')) = LOWER(?)
         OR LOWER(COALESCE(login_name, '')) = LOWER(?)
      LIMIT 1
      `
    )
    .get(rawIdentifier, rawIdentifier) as Record<string, unknown> | undefined;

  if (!user) {
    recordFailedAttempt(rateKey);
    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(rawIdentifier, 'login_failed', ipAddr, `Unregistered username (${loginType || 'unspecified'})`);
    res.status(401).json({
      detail: 'Username not found. Please check your registered username or contact HR.',
    });
    return;
  }

  if (Number(user.is_active) !== 1) {
    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(String(user.username), 'login_failed', ipAddr, 'Account deactivated');
    res.status(403).json({
      detail: 'This account has been deactivated. Contact HR for assistance.',
    });
    return;
  }

  const actualRole = String(user.role) === 'hr_admin' ? 'hr_admin' : 'employee';
  const expectedRoleSuffix = actualRole === 'hr_admin' ? '.hr' : '.employee';
  if ((loginType && actualRole !== loginType) || !rawIdentifier.endsWith(expectedRoleSuffix)) {
    recordFailedAttempt(rateKey);
    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      String(user.username),
      'login_role_mismatch',
      ipAddr,
      `Attempted ${loginType || 'unspecified'} login with ${actualRole} account`
    );
    if (loginType === 'hr_admin' || actualRole === 'employee') {
      res.status(403).json({
        detail:
          'Access denied. This username belongs to an Employee account and cannot use HR Login. Please switch to Employee Login.',
      });
    } else {
      res.status(403).json({
        detail:
          'Access denied. This username belongs to an HR Admin account and cannot use Employee Login. Please switch to HR Login.',
      });
    }
    return;
  }

  failedAttempts.delete(rateKey);
  const rawToken = generateSessionToken();
  const ttlHours = rememberMe ? REMEMBER_ME_TTL_HOURS : SESSION_TTL_HOURS;
  const expiresAt = isoUtc(new Date(Date.now() + ttlHours * 3600 * 1000));
  const nowIso = isoUtc();
  revokeExistingSessionFromRequest(req);

  db.prepare(
    `
    INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
    VALUES (?, ?, ?, ?, ?, ?)
    `
  ).run(
    Number(user.id),
    hashToken(rawToken),
    rememberMe ? 1 : 0,
    String(req.headers['user-agent'] || '').slice(0, 240),
    ipAddr,
    expiresAt
  );

  db.prepare('UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?').run(
    nowIso,
    nowIso,
    Number(user.id)
  );

  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(
    String(user.username),
    'login_success',
    ipAddr,
    `Role-based username login — Role: ${actualRole}`
  );

  setSessionCookie(res, req, rawToken, rememberMe);
  res.json({
    message: 'Signed in successfully.',
    redirect_url: dashboardUrlForRole(actualRole),
    auth_mode: 'role_username',
    user: {
      id: Number(user.id),
      username: String(user.username),
      login_name: String(user.login_name),
      full_name: String(user.full_name),
      email: String(user.email),
      google_email: user.google_email ? String(user.google_email) : null,
      department: String(user.department),
      role: actualRole,
      must_change_password: false,
    },
  });
});

// Employee Self-Entry Login (Full Name + Department -> Unique `name.employee` account)
// Strictly limited to `employee` role: never accesses, creates, or elevates `hr_admin` accounts.
app.post('/api/auth/employee-login', (req, res) => {
  try {
    const rawName = String(req.body?.full_name || req.body?.name || '').trim();
    const rawDepartment = String(req.body?.department || '').trim();
    const rememberMe = Boolean(req.body?.remember_me);
    const ipAddr = clientIp(req);

    if (!rawName) {
      res.status(400).json({ detail: 'Please enter your full name.' });
      return;
    }
    if (!rawDepartment) {
      res.status(400).json({ detail: 'Please enter your department (for example, CSE, ECE, IT).' });
      return;
    }

    const loweredName = rawName.replace(/^@+/, '').toLowerCase();
    if (loweredName.endsWith('.hr')) {
      res.status(403).json({
        detail: 'Access denied. HR Admin accounts cannot sign in through Employee Login. Please switch to HR Login.',
      });
      return;
    }

    const fullName = validateLoginName(rawName);
    const department = validateDepartment(rawDepartment);
    const nowIso = isoUtc();
    const rawToken = generateSessionToken();
    const ttlHours = rememberMe ? REMEMBER_ME_TTL_HOURS : SESSION_TTL_HOURS;
    const expiresAt = isoUtc(new Date(Date.now() + ttlHours * 3600 * 1000));

    let accountRecord: {
      id: number;
      username: string;
      full_name: string;
      email: string;
      google_email: string | null;
      department: string;
      created_at: string;
      last_login_at: string;
    } | null = null;
    let isNewAccount = false;

    db.exec('BEGIN IMMEDIATE');
    try {
      // 1. Check if employee entered their existing unique employee username (e.g. mahesh2.employee)
      let existing = db
        .prepare(
          `
          SELECT id, username, full_name, email, google_email, department, role, is_active, created_at
          FROM users
          WHERE role = 'employee'
            AND (LOWER(COALESCE(username, '')) = LOWER(?) OR LOWER(COALESCE(login_name, '')) = LOWER(?))
          LIMIT 1
          `
        )
        .get(loweredName, loweredName) as Record<string, unknown> | undefined;

      // 2. Otherwise identify returning employee by exact Full Name + Department (case-insensitive)
      if (!existing) {
        existing = db
          .prepare(
            `
            SELECT id, username, full_name, email, google_email, department, role, is_active, created_at
            FROM users
            WHERE role = 'employee'
              AND LOWER(TRIM(full_name)) = LOWER(?)
              AND LOWER(TRIM(department)) = LOWER(?)
            ORDER BY id ASC
            LIMIT 1
            `
          )
          .get(fullName, department) as Record<string, unknown> | undefined;
      }

      // 3. Or match an HR-precreated employee with default placeholder department who has not signed in yet
      if (!existing) {
        existing = db
          .prepare(
            `
            SELECT id, username, full_name, email, google_email, department, role, is_active, created_at
            FROM users
            WHERE role = 'employee'
              AND LOWER(TRIM(full_name)) = LOWER(?)
              AND last_login_at IS NULL
              AND LOWER(TRIM(department)) IN ('general', 'operations', '')
            ORDER BY id ASC
            LIMIT 1
            `
          )
          .get(fullName) as Record<string, unknown> | undefined;
      }

      if (existing) {
        if (Number(existing.is_active) !== 1) {
          db.exec('ROLLBACK');
          db.prepare(
            'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
          ).run(String(existing.username), 'login_failed', ipAddr, 'Deactivated employee attempted login');
          res.status(403).json({
            detail: 'This account has been deactivated. Contact HR for assistance.',
          });
          return;
        }

        const existingId = Number(existing.id);
        const existingDept = String(existing.department || '');
        const updatedDept =
          existingDept.toLowerCase() !== department.toLowerCase() ? department : existingDept;

        db.prepare(
          'UPDATE users SET department = ?, last_login_at = ?, updated_at = ? WHERE id = ?'
        ).run(updatedDept, nowIso, nowIso, existingId);

        accountRecord = {
          id: existingId,
          username: String(existing.username),
          full_name: String(existing.full_name),
          email: String(existing.email),
          google_email: existing.google_email ? String(existing.google_email) : null,
          department: updatedDept,
          created_at: String(existing.created_at),
          last_login_at: nowIso,
        };
      } else {
        // Brand-new employee (or same full name in a different department -> mahesh2.employee, mahesh3.employee...)
        const uniqueUsername = generateUniqueEmployeeUsername(db, fullName);
        const internalCode = generateInternalAccountCode('employee');
        const internalEmail = buildDefaultEmail(uniqueUsername, internalCode);
        const randomHash = hashPassword(generateSessionToken());

        const insertInfo = db
          .prepare(
            `
            INSERT INTO users (
              company_id, username, login_name, full_name, email, google_email,
              department, role, password_hash, is_active, must_change_password,
              created_at, updated_at, last_login_at
            )
            VALUES (?, ?, ?, ?, ?, NULL, ?, 'employee', ?, 1, 0, ?, ?, ?)
            `
          )
          .run(
            internalCode,
            uniqueUsername,
            uniqueUsername,
            fullName,
            internalEmail,
            department,
            randomHash,
            nowIso,
            nowIso,
            nowIso
          );

        const newUserId = Number(insertInfo.lastInsertRowid);
        isNewAccount = true;
        accountRecord = {
          id: newUserId,
          username: uniqueUsername,
          full_name: fullName,
          email: internalEmail,
          google_email: null,
          department,
          created_at: nowIso,
          last_login_at: nowIso,
        };

        db.prepare(
          'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
        ).run(
          uniqueUsername,
          'employee_auto_registered',
          ipAddr,
          `New employee portal sign-in: ${fullName} (${department}) -> ${uniqueUsername}`
        );
      }

      revokeExistingSessionFromRequest(req);
      db.prepare(
        `
        INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
        VALUES (?, ?, ?, ?, ?, ?)
        `
      ).run(
        accountRecord.id,
        hashToken(rawToken),
        rememberMe ? 1 : 0,
        String(req.headers['user-agent'] || '').slice(0, 240),
        ipAddr,
        expiresAt
      );

      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run(
        accountRecord.username,
        'login_success',
        ipAddr,
        `Employee name & department login (${accountRecord.department})`
      );

      db.exec('COMMIT');
    } catch (txErr) {
      db.exec('ROLLBACK');
      throw txErr;
    }

    setSessionCookie(res, req, rawToken, rememberMe);
    res.json({
      message: isNewAccount
        ? `Welcome, ${accountRecord.full_name}! Your employee username is ${accountRecord.username}.`
        : `Welcome back, ${accountRecord.full_name} (${accountRecord.username}).`,
      redirect_url: '/employee-dashboard',
      is_new_account: isNewAccount,
      auth_mode: 'employee_name_department',
      user: {
        id: accountRecord.id,
        username: accountRecord.username,
        login_name: accountRecord.username,
        full_name: accountRecord.full_name,
        email: accountRecord.email,
        google_email: accountRecord.google_email,
        department: accountRecord.department,
        role: 'employee',
        created_at: accountRecord.created_at,
        last_login_at: accountRecord.last_login_at,
        must_change_password: false,
      },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unable to sign in to the employee portal.';
    res.status(400).json({ detail: message });
  }
});

// Google OAuth 2.0 / OpenID Connect Sign-In Routes
app.get('/api/auth/google/status', (_req, res) => {
  const cfg = getGoogleOAuthConfig();
  res.json({
    configured: cfg.configured,
    redirect_uri: cfg.redirectUri,
  });
});

const handleGoogleAuthUrl = (req: Request, res: Response): void => {
  const cfg = getGoogleOAuthConfig();
  if (!cfg.configured) {
    res.status(503).json({
      detail:
        'Google Sign-In is not configured yet. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in environment secrets and configure the Authorized Redirect URI.',
      redirect_uri: cfg.redirectUri,
    });
    return;
  }

  const rawType = String(req.query.login_type || req.query.role || 'hr_admin').trim();
  const loginType = normalizeRoleLoginType(rawType);
  if (!loginType) {
    res.status(400).json({ detail: "Invalid login_type. Use 'hr_admin' or 'employee'." });
    return;
  }

  const rememberRaw = String(req.query.remember_me || '').toLowerCase();
  const rememberMe = rememberRaw === '1' || rememberRaw === 'true';

  const { state, nonce, codeChallenge } = createOAuthState(loginType, rememberMe);
  setOAuthStateCookie(res, req, nonce);

  const url = buildGoogleAuthorizeUrl({
    clientId: cfg.clientId,
    redirectUri: cfg.redirectUri,
    state,
    codeChallenge,
  });

  res.json({ url, login_type: loginType });
};

app.get('/api/auth/google/url', handleGoogleAuthUrl);
app.get('/api/auth/url', handleGoogleAuthUrl);

const handleGoogleOAuthCallback = async (req: Request, res: Response): Promise<void> => {
  const ipAddr = clientIp(req);
  const cookies = parseCookies(req.headers.cookie);
  const cookieNonce = cookies[OAUTH_STATE_COOKIE_NAME] || '';
  clearOAuthStateCookie(res, req);

  const sendCallbackError = (status: number, message: string): void => {
    res
      .status(status)
      .type('html')
      .send(renderOAuthCallbackHtml({ type: 'OAUTH_AUTH_ERROR', error: message }));
  };

  try {
    const oauthError = String(req.query.error || '').trim();
    if (oauthError) {
      const msg =
        oauthError === 'access_denied'
          ? 'Google sign-in was cancelled. You can try again or continue with your username.'
          : 'Google sign-in could not be completed. Please try again.';
      sendCallbackError(400, msg);
      return;
    }

    const code = String(req.query.code || '').trim();
    const state = String(req.query.state || '').trim();
    const stateRecord = consumeOAuthState(state, cookieNonce);
    if (!code || !stateRecord) {
      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run('google_oauth', 'google_login_csrf_rejected', ipAddr, 'Invalid or expired OAuth state/nonce');
      sendCallbackError(
        400,
        'Google sign-in session expired or failed security verification. Please click Continue with Google again.'
      );
      return;
    }

    const cfg = getGoogleOAuthConfig();
    if (!cfg.configured) {
      sendCallbackError(500, 'Google OAuth credentials are not configured on the server.');
      return;
    }

    const identity = await exchangeAndVerifyGoogleCode({
      code,
      codeVerifier: stateRecord.codeVerifier,
      clientId: cfg.clientId,
      clientSecret: cfg.clientSecret,
      redirectUri: cfg.redirectUri,
    });

    const resolution = resolveGoogleAccountLogin(db, {
      identity,
      loginType: stateRecord.loginType,
    });

    if (!resolution.ok) {
      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run(
        identity.email,
        'google_login_denied',
        ipAddr,
        `${resolution.code} (${stateRecord.loginType}): ${resolution.detail}`
      );
      sendCallbackError(resolution.status, resolution.detail);
      return;
    }

    const matchedUser = resolution.user;
    const rawToken = generateSessionToken();
    const ttlHours = stateRecord.rememberMe ? REMEMBER_ME_TTL_HOURS : SESSION_TTL_HOURS;
    const expiresAt = isoUtc(new Date(Date.now() + ttlHours * 3600 * 1000));
    const nowIso = isoUtc();
    revokeExistingSessionFromRequest(req);

    db.prepare(
      `
      INSERT INTO sessions (user_id, token_hash, remember_me, user_agent, ip_address, expires_at)
      VALUES (?, ?, ?, ?, ?, ?)
      `
    ).run(
      matchedUser.id,
      hashToken(rawToken),
      stateRecord.rememberMe ? 1 : 0,
      String(req.headers['user-agent'] || '').slice(0, 240),
      ipAddr,
      expiresAt
    );

    db.prepare('UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?').run(
      nowIso,
      nowIso,
      matchedUser.id
    );

    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      matchedUser.username,
      'google_login_success',
      ipAddr,
      `Google OAuth sign-in (${matchedUser.google_email}) — Role: ${matchedUser.role}`
    );

    const redirectUrl = dashboardUrlForRole(matchedUser.role);
    setSessionCookie(res, req, rawToken, stateRecord.rememberMe);
    res
      .status(200)
      .type('html')
      .send(
        renderOAuthCallbackHtml({
          type: 'OAUTH_AUTH_SUCCESS',
          redirect_url: redirectUrl,
          user: {
            id: matchedUser.id,
            username: matchedUser.username,
            full_name: matchedUser.full_name,
            google_email: matchedUser.google_email,
            department: matchedUser.department,
            role: matchedUser.role,
          },
        })
      );
  } catch (err) {
    const message =
      err instanceof Error
        ? err.message
        : 'Unable to complete Google sign-in right now. Please try again.';
    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run('google_oauth', 'google_login_error', ipAddr, message.slice(0, 200));
    sendCallbackError(400, message);
  }
};

app.get('/auth/callback', handleGoogleOAuthCallback);
app.get('/auth/callback/', handleGoogleOAuthCallback);

app.get('/api/auth/me', requireAuth, (req: AuthedRequest, res) => {
  const user = req.user!;
  res.json({
    user: {
      id: user.id,
      username: user.username,
      login_name: user.login_name,
      full_name: user.full_name,
      email: user.email,
      google_email: user.google_email,
      department: user.department,
      role: user.role,
      must_change_password: user.must_change_password,
      created_at: user.created_at,
      last_login_at: user.last_login_at,
    },
    redirect_url: dashboardUrlForRole(user.role),
  });
});

app.post('/api/auth/logout', (req: AuthedRequest, res) => {
  const { token, fromCookie } = extractSessionToken(req);
  if (fromCookie && req.headers['x-requested-with'] !== 'PolicyMind-Client') {
    res.status(403).json({ detail: 'Missing required security header for session request.' });
    return;
  }

  if (token) {
    const tokenHash = hashToken(token);
    const owner = db
      .prepare(
        `
        SELECT u.username, u.login_name
        FROM sessions s
        INNER JOIN users u ON u.id = s.user_id
        WHERE s.token_hash = ?
        LIMIT 1
        `
      )
      .get(tokenHash) as { username?: string; login_name?: string } | undefined;

    db.prepare(
      "UPDATE sessions SET revoked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE token_hash = ? AND revoked_at IS NULL"
    ).run(tokenHash);

    if (owner) {
      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run(String(owner.username || owner.login_name || 'user'), 'logout', clientIp(req), 'User signed out');
    }
  }
  clearSessionCookie(res, req);
  res.json({ message: 'You have been signed out.', redirect_url: '/' });
});

app.post('/api/auth/change-password', requireAuth, (req: AuthedRequest, res) => {
  const currentPassword = String(req.body?.current_password || '');
  const newPassword = String(req.body?.new_password || '');
  try {
    validatePasswordStrength(newPassword);
  } catch (err) {
    res.status(400).json({ detail: err instanceof Error ? err.message : 'Invalid password.' });
    return;
  }

  const user = req.user!;
  const row = db
    .prepare('SELECT password_hash FROM users WHERE id = ?')
    .get(user.id) as { password_hash: string } | undefined;

  if (!row || !verifyPassword(currentPassword, row.password_hash)) {
    res.status(400).json({ detail: 'Current password is incorrect.' });
    return;
  }

  const nowIso = isoUtc();
  db.prepare(
    'UPDATE users SET password_hash = ?, must_change_password = 0, updated_at = ? WHERE id = ?'
  ).run(hashPassword(newPassword), nowIso, user.id);
  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(user.username, 'password_changed', clientIp(req), 'Self-service password update');

  res.json({ message: 'Password updated successfully.' });
});

// HR / Admin User Management Routes (Individual Accounts)
app.get('/api/users', requireHrAdmin, (req: AuthedRequest, res) => {
  const users = db
    .prepare(
      `
      SELECT
        u.id,
        COALESCE(u.username, u.login_name, u.full_name) AS username,
        COALESCE(u.login_name, u.username, u.full_name) AS login_name,
        u.full_name,
        u.email,
        u.google_email,
        u.department,
        u.role,
        u.is_active,
        u.created_at,
        u.last_login_at
      FROM users u
      ORDER BY u.role DESC, u.created_at DESC
      `
    )
    .all() as Array<Record<string, unknown>>;

  const recentLogs = db
    .prepare(
      `
      SELECT company_id AS actor, event_type, detail, created_at
      FROM auth_audit_logs
      ORDER BY id DESC
      LIMIT 12
      `
    )
    .all();

  const mappedUsers = users.map((u) => ({
    id: Number(u.id),
    username: String(u.username || u.login_name || u.full_name),
    login_name: String(u.login_name || u.username || u.full_name),
    full_name: String(u.full_name),
    email: String(u.email),
    google_email: u.google_email ? String(u.google_email) : null,
    department: String(u.department),
    role: String(u.role),
    is_active: Number(u.is_active) === 1,
    created_at: u.created_at,
    last_login_at: u.last_login_at,
  }));

  const employeeRows = mappedUsers.filter((u) => u.role === 'employee');
  const departmentSet = new Set<string>();
  for (const u of mappedUsers) {
    if (u.department && u.department.trim()) {
      departmentSet.add(u.department.trim());
    }
  }

  res.json({
    users: mappedUsers,
    summary: {
      total_accounts: mappedUsers.length,
      total_employees: employeeRows.length,
      active_employees: employeeRows.filter((u) => u.is_active).length,
      total_hr_admins: mappedUsers.filter((u) => u.role === 'hr_admin').length,
      departments: Array.from(departmentSet).sort((a, b) => a.localeCompare(b)),
    },
    recent_activity: recentLogs,
    current_admin_id: req.user!.id,
    current_admin_username: req.user!.username,
    current_admin_login_name: req.user!.login_name,
  });
});

app.post('/api/users', requireHrAdmin, (req: AuthedRequest, res) => {
  try {
    const roleRaw = String(req.body?.role || 'employee');
    if (roleRaw !== 'hr_admin' && roleRaw !== 'employee') {
      res.status(400).json({ detail: "Role must be either 'hr_admin' or 'employee'." });
      return;
    }
    const role: UserRole = roleRaw;

    const full_name = validateLoginName(req.body?.full_name);
    const rawUsername = String(req.body?.username || req.body?.login_name || '').trim();
    const username =
      !rawUsername && role === 'employee'
        ? generateUniqueEmployeeUsername(db, full_name)
        : formatAndValidateRoleUsername(rawUsername, full_name, role);
    const department = validateDepartment(req.body?.department || 'Operations');
    const rawPassword = String(req.body?.password || '').trim();
    if (rawPassword) {
      validatePasswordStrength(rawPassword);
    }

    const internalCode = generateInternalAccountCode(role);
    const rawGoogleEmail = String(req.body?.google_email ?? req.body?.email ?? '').trim();
    const google_email = rawGoogleEmail ? validateEmail(rawGoogleEmail) : null;
    const email = google_email || buildDefaultEmail(username, internalCode);

    const dupUser = db
      .prepare(
        `
        SELECT id FROM users
        WHERE LOWER(COALESCE(username, login_name)) = LOWER(?)
           OR LOWER(COALESCE(login_name, '')) = LOWER(?)
        LIMIT 1
        `
      )
      .get(username, username);
    if (dupUser) {
      res.status(409).json({
        code: 'DUPLICATE_USERNAME',
        detail: `The username '${username}' is already taken. Please choose a different unique username.`,
      });
      return;
    }

    if (google_email) {
      const dupGoogle = db
        .prepare(
          `
          SELECT id FROM users
          WHERE LOWER(COALESCE(google_email, '')) = LOWER(?)
             OR (LOWER(email) = LOWER(?) AND LOWER(email) NOT LIKE '%@policymind.local')
          LIMIT 1
          `
        )
        .get(google_email, google_email);
      if (dupGoogle) {
        res.status(409).json({
          code: 'DUPLICATE_GOOGLE_EMAIL',
          detail: `The Google email '${google_email}' is already linked to another account. Each user must have a unique Google email.`,
        });
        return;
      }
    }

    const info = db
      .prepare(
        `
        INSERT INTO users (
          company_id, username, login_name, full_name, email, google_email, department, role,
          password_hash, is_active, must_change_password
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0)
        `
      )
      .run(
        internalCode,
        username,
        username,
        full_name,
        email,
        google_email,
        department,
        role,
        hashPassword(rawPassword || generateSessionToken())
      );

    const newId = Number(info.lastInsertRowid);
    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      req.user!.username,
      'user_created',
      clientIp(req),
      `Created ${role} account for ${full_name} (@${username}${google_email ? `, Google: ${google_email}` : ''})`
    );

    res.status(201).json({
      message: google_email
        ? `Account created for ${full_name}. They can sign in with '${username}' or Continue with Google (${google_email}).`
        : `Account created for ${full_name}. They can sign in immediately using username '${username}'.`,
      user: {
        id: newId,
        username,
        login_name: username,
        full_name,
        email,
        google_email,
        department,
        role,
        is_active: true,
      },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unable to create account.';
    const status = message.includes('UNIQUE') ? 409 : 400;
    res.status(status).json({
      detail:
        status === 409
          ? 'An account with this username or Google email already exists.'
          : message,
    });
  }
});

app.put('/api/users/:userId', requireHrAdmin, (req: AuthedRequest, res) => {
  const userId = Number(req.params.userId);
  if (!Number.isInteger(userId) || userId <= 0) {
    res.status(400).json({ detail: 'Invalid user account ID.' });
    return;
  }

  try {
    const roleRaw = String(req.body?.role || 'employee');
    if (roleRaw !== 'hr_admin' && roleRaw !== 'employee') {
      res.status(400).json({ detail: "Role must be either 'hr_admin' or 'employee'." });
      return;
    }
    const role: UserRole = roleRaw;
    if (userId === req.user!.id && role !== 'hr_admin') {
      res.status(400).json({ detail: 'You cannot remove your own HR Admin role.' });
      return;
    }

    const full_name = validateLoginName(req.body?.full_name);
    const rawUsername = String(req.body?.username || req.body?.login_name || '').trim();
    const username = formatAndValidateRoleUsername(rawUsername, full_name, role);
    const department = String(req.body?.department || 'Operations').trim() || 'Operations';

    const target = db
      .prepare('SELECT id, company_id, email, google_email, google_sub FROM users WHERE id = ?')
      .get(userId) as
      | {
          id: number;
          company_id: string;
          email: string;
          google_email: string | null;
          google_sub: string | null;
        }
      | undefined;
    if (!target) {
      res.status(404).json({ detail: 'Account not found.' });
      return;
    }

    const hasGoogleEmailField =
      Object.prototype.hasOwnProperty.call(req.body || {}, 'google_email') ||
      Object.prototype.hasOwnProperty.call(req.body || {}, 'email');
    const rawGoogleEmail = String(req.body?.google_email ?? req.body?.email ?? '').trim();
    let finalGoogleEmail: string | null = target.google_email;
    let finalGoogleSub: string | null = target.google_sub;
    let finalEmail = target.email;

    if (hasGoogleEmailField) {
      if (!rawGoogleEmail) {
        finalGoogleEmail = null;
        finalGoogleSub = null;
        if (!target.email.toLowerCase().endsWith('@policymind.local')) {
          finalEmail = buildDefaultEmail(username, target.company_id);
        }
      } else {
        const validated = validateEmail(rawGoogleEmail);
        if (validated.endsWith('@policymind.local')) {
          finalGoogleEmail = null;
          finalGoogleSub = null;
          finalEmail = validated;
        } else {
          if ((target.google_email || '').toLowerCase() !== validated) {
            finalGoogleSub = null; // Clear old Google subject when linking a different email
          }
          finalGoogleEmail = validated;
          finalEmail = validated;
        }
      }
    }

    const dup = db
      .prepare(
        `
        SELECT id FROM users
        WHERE (LOWER(COALESCE(username, login_name)) = LOWER(?) OR LOWER(COALESCE(login_name, '')) = LOWER(?))
          AND id != ?
        `
      )
      .get(username, username, userId);
    if (dup) {
      res.status(409).json({
        code: 'DUPLICATE_USERNAME',
        detail: `Username '${username}' is already in use by another account. Please choose a unique username.`,
      });
      return;
    }

    if (finalGoogleEmail) {
      const dupGoogle = db
        .prepare(
          `
          SELECT id FROM users
          WHERE (
            LOWER(COALESCE(google_email, '')) = LOWER(?)
            OR (LOWER(email) = LOWER(?) AND LOWER(email) NOT LIKE '%@policymind.local')
          )
            AND id != ?
          LIMIT 1
          `
        )
        .get(finalGoogleEmail, finalGoogleEmail, userId);
      if (dupGoogle) {
        res.status(409).json({
          code: 'DUPLICATE_GOOGLE_EMAIL',
          detail: `Google email '${finalGoogleEmail}' is already assigned to another account.`,
        });
        return;
      }
    }

    const nowIso = isoUtc();
    db.prepare(
      `
      UPDATE users
      SET full_name = ?, username = ?, login_name = ?, email = ?, google_email = ?, google_sub = ?,
          department = ?, role = ?, updated_at = ?
      WHERE id = ?
      `
    ).run(
      full_name,
      username,
      username,
      finalEmail,
      finalGoogleEmail,
      finalGoogleSub,
      department,
      role,
      nowIso,
      userId
    );

    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      req.user!.username,
      'user_updated',
      clientIp(req),
      `Updated profile for ${full_name} (@${username}, ID #${userId})`
    );

    res.json({
      message: `Updated account details for ${full_name} (${username}).`,
      user: {
        id: userId,
        username,
        login_name: username,
        full_name,
        email: finalEmail,
        google_email: finalGoogleEmail,
        department,
        role,
      },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unable to update account.';
    const status = message.includes('UNIQUE') ? 409 : 400;
    res.status(status).json({
      detail:
        status === 409 ? 'That Google email or username is already assigned to another account.' : message,
    });
  }
});

app.patch('/api/users/:userId/status', requireHrAdmin, (req: AuthedRequest, res) => {
  const userId = Number(req.params.userId);
  const isActive = Boolean(req.body?.is_active);

  if (!Number.isInteger(userId) || userId <= 0) {
    res.status(400).json({ detail: 'Invalid user account ID.' });
    return;
  }
  if (userId === req.user!.id) {
    res.status(400).json({ detail: 'You cannot deactivate your own active HR Admin account.' });
    return;
  }

  const target = db
    .prepare('SELECT id, full_name, COALESCE(username, login_name, full_name) AS username FROM users WHERE id = ?')
    .get(userId) as { id: number; full_name: string; username: string } | undefined;

  if (!target) {
    res.status(404).json({ detail: 'Account not found.' });
    return;
  }

  const nowIso = isoUtc();
  db.prepare('UPDATE users SET is_active = ?, updated_at = ? WHERE id = ?').run(
    isActive ? 1 : 0,
    nowIso,
    target.id
  );
  if (!isActive) {
    db.prepare('UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL').run(
      nowIso,
      target.id
    );
  }
  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(
    req.user!.username,
    'user_status_updated',
    clientIp(req),
    `Set ${target.full_name} (@${target.username}) active=${isActive}`
  );

  res.json({
    message: `Account for ${target.full_name} ${isActive ? 'activated' : 'deactivated'}.`,
    id: userId,
    is_active: isActive,
  });
});

// ============================================================================
// HR / Admin Dashboard API Routes (Strictly HR/Admin Only)
// ============================================================================

function buildDateLabels(days: number): string[] {
  const labels: string[] = [];
  const now = new Date();
  for (let offset = days - 1; offset >= 0; offset -= 1) {
    const d = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() - offset));
    labels.push(d.toISOString().slice(0, 10));
  }
  return labels;
}

function computeAnalytics(days: number) {
  const dateLabels = buildDateLabels(days);
  const cutoffIso = `${dateLabels[0]}T00:00:00Z`;

  const qRows = db
    .prepare(
      `
      SELECT substr(asked_at, 1, 10) AS day_key, COUNT(1) AS cnt
      FROM employee_questions
      WHERE asked_at >= ?
      GROUP BY day_key
      `
    )
    .all(cutoffIso) as Array<{ day_key: string; cnt: number }>;
  const qMap = new Map(qRows.map((r) => [r.day_key, Number(r.cnt)]));

  const catRows = db
    .prepare(
      `
      SELECT category, COUNT(1) AS cnt
      FROM employee_questions
      GROUP BY category
      ORDER BY cnt DESC, category ASC
      LIMIT 6
      `
    )
    .all() as Array<{ category: string; cnt: number }>;

  const activityLabels = buildDateLabels(Math.min(days, 14));
  const actCutoff = `${activityLabels[0]}T00:00:00Z`;
  const authRows = db
    .prepare(
      `
      SELECT substr(created_at, 1, 10) AS day_key, COUNT(1) AS cnt
      FROM auth_audit_logs
      WHERE created_at >= ?
      GROUP BY day_key
      `
    )
    .all(actCutoff) as Array<{ day_key: string; cnt: number }>;
  const authMap = new Map(authRows.map((r) => [r.day_key, Number(r.cnt)]));

  return {
    window_days: days,
    questions_over_time: dateLabels.map((date) => ({ date, count: qMap.get(date) || 0 })),
    top_categories: catRows.map((r) => ({ category: r.category, count: Number(r.cnt) })),
    employee_activity: activityLabels.map((date) => ({
      date,
      events: authMap.get(date) || 0,
      questions: qMap.get(date) || 0,
    })),
  };
}

function computeKbStatus() {
  const docStats = db
    .prepare(
      `
      SELECT
        COALESCE(SUM(CASE WHEN is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_documents,
        COALESCE(SUM(CASE WHEN is_indexed = 1 THEN chunk_count ELSE 0 END), 0) AS indexed_chunks,
        COUNT(1) AS total_documents
      FROM policies
      `
    )
    .get() as { indexed_documents: number; indexed_chunks: number; total_documents: number };

  const latestRun = db
    .prepare(
      `
      SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
      FROM indexing_runs
      ORDER BY id DESC
      LIMIT 1
      `
    )
    .get() as Record<string, unknown> | undefined;

  const lastSuccess = db
    .prepare(
      `
      SELECT completed_at
      FROM indexing_runs
      WHERE status = 'completed' AND completed_at IS NOT NULL
      ORDER BY id DESC
      LIMIT 1
      `
    )
    .get() as { completed_at: string } | undefined;

  const indexedDocs = Number(docStats?.indexed_documents || 0);
  const indexedChunks = Number(docStats?.indexed_chunks || 0);
  const latestStatus = latestRun ? String(latestRun.status) : 'idle';

  let aiSystemStatus = 'Standby';
  if (latestStatus === 'failed') aiSystemStatus = 'Attention Needed';
  else if (latestStatus === 'indexing') aiSystemStatus = 'Indexing';
  else if (indexedDocs > 0) aiSystemStatus = 'Operational';

  const settingRows = db
    .prepare('SELECT setting_key, setting_value FROM organization_settings')
    .all() as Array<{ setting_key: string; setting_value: string }>;
  const settingsMap = new Map(settingRows.map((r) => [r.setting_key, r.setting_value]));

  return {
    ai_system_status: aiSystemStatus,
    indexed_documents: indexedDocs,
    indexed_chunks: indexedChunks,
    total_documents: Number(docStats?.total_documents || 0),
    latest_indexing_status: latestStatus,
    last_successful_indexing_at: lastSuccess ? lastSuccess.completed_at : null,
    ollama_model: settingsMap.get('ollama_model') || DEFAULT_ORG_SETTINGS.ollama_model,
    embedding_model: settingsMap.get('embedding_model') || DEFAULT_ORG_SETTINGS.embedding_model,
    vector_store_path: 'storage/vector_db',
    upload_dir_path: 'storage/uploads/policies',
  };
}

app.get('/api/hr/dashboard/overview', requireHrAdmin, (req: AuthedRequest, res) => {
  const policyCounts = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_policies,
        COALESCE(SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), 0) AS active_policies,
        COALESCE(SUM(CASE WHEN is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_documents
      FROM policies
      `
    )
    .get() as { total_policies: number; active_policies: number; indexed_documents: number };

  const userCounts = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_accounts,
        COALESCE(SUM(CASE WHEN role = 'employee' THEN 1 ELSE 0 END), 0) AS total_employees,
        COALESCE(SUM(CASE WHEN role = 'hr_admin' THEN 1 ELSE 0 END), 0) AS total_admins
      FROM users
      `
    )
    .get() as { total_accounts: number; total_employees: number; total_admins: number };

  const questionCounts = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_questions,
        COALESCE(SUM(CASE WHEN answer_status = 'unanswered' THEN 1 ELSE 0 END), 0) AS unanswered_questions
      FROM employee_questions
      `
    )
    .get() as { total_questions: number; unanswered_questions: number };

  const recentPolicies = db
    .prepare(
      `
      SELECT
        p.id,
        p.policy_code,
        p.title,
        p.category,
        p.current_version AS version,
        p.status,
        p.is_indexed,
        p.updated_at AS upload_date,
        COALESCE(u.full_name, 'HR Admin') AS uploaded_by
      FROM policies p
      LEFT JOIN users u ON u.id = p.uploaded_by_user_id
      ORDER BY p.updated_at DESC, p.id DESC
      LIMIT 6
      `
    )
    .all();

  const recentQuestions = db
    .prepare(
      `
      SELECT
        id,
        employee_company_id,
        question_text,
        category,
        answer_status,
        asked_at
      FROM employee_questions
      ORDER BY asked_at DESC, id DESC
      LIMIT 6
      `
    )
    .all();

  const pendingApprovalsRow = db
    .prepare(
      `
      SELECT COUNT(1) AS cnt
      FROM policy_versions
      WHERE approval_status = 'pending_approval'
      `
    )
    .get() as { cnt: number };

  const kbStatus = computeKbStatus();
  const analytics = computeAnalytics(14);

  res.json({
    admin: {
      id: req.user!.id,
      login_name: req.user!.login_name,
      company_id: req.user!.company_id,
      full_name: req.user!.full_name,
      email: req.user!.email,
      department: req.user!.department,
    },
    stats: {
      total_policies: Number(policyCounts.total_policies || 0),
      active_policies: Number(policyCounts.active_policies || 0),
      total_employees: Number(userCounts.total_employees || 0),
      total_accounts: Number(userCounts.total_accounts || 0),
      indexed_documents: Number(policyCounts.indexed_documents || 0),
      questions_asked: Number(questionCounts.total_questions || 0),
      unanswered_questions: Number(questionCounts.unanswered_questions || 0),
      pending_approvals: Number(pendingApprovalsRow?.cnt || 0),
      ai_system_status: kbStatus.ai_system_status,
    },
    recent_policy_updates: recentPolicies,
    recent_employee_questions: recentQuestions,
    knowledge_base: kbStatus,
    analytics,
  });
});

// ============================================================================
// Stage 3: Policy Management, Secure PDF Upload & Persistent Indexing Routes
// ============================================================================

const MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024; // 20 MB limit
const VERSION_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,23}$/;
const DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/;

const pdfUpload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_PDF_SIZE_BYTES, files: 1 },
});

function sanitizePdfFilename(original: string): string {
  const base = path.basename(original || 'policy.pdf');
  let cleaned = base.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._]+|[._]+$/g, '');
  if (!cleaned.toLowerCase().endsWith('.pdf')) {
    cleaned = `${cleaned || 'policy'}.pdf`;
  }
  return cleaned.slice(0, 110);
}

function resolveConfinedUploadPath(storedFileName: string): string {
  const baseDir = path.resolve(UPLOAD_DIR);
  const resolved = path.resolve(baseDir, storedFileName);
  if (!resolved.startsWith(baseDir + path.sep) || path.dirname(resolved) !== baseDir) {
    throw new Error('Invalid document path.');
  }
  return resolved;
}

function generatePolicyCode(title: string): string {
  const words = title.toUpperCase().match(/[A-Z0-9]+/g) || ['POL'];
  const prefix = words
    .slice(0, 2)
    .map((w) => w.slice(0, 2))
    .join('')
    .slice(0, 4) || 'POL';
  const suffix = crypto.randomBytes(2).toString('hex').toUpperCase();
  return `POL-${prefix}-${suffix}`;
}

function updatePolicyProgress(
  policyId: number,
  procStatus: string,
  progress: number,
  errorMsg: string | null = null,
  versionId: number | null = null
): void {
  const nowIso = isoUtc();
  db.prepare(
    `
    UPDATE policies
    SET processing_status = ?, processing_progress = ?, processing_error = ?, updated_at = ?
    WHERE id = ?
    `
  ).run(procStatus, progress, errorMsg, nowIso, policyId);

  if (versionId) {
    db.prepare(
      `
      UPDATE policy_versions
      SET processing_status = ?, processing_progress = ?, processing_error = ?
      WHERE id = ?
      `
    ).run(procStatus, progress, errorMsg, versionId);
  }
}

function updateVersionProgressOnly(
  versionId: number,
  procStatus: string,
  progress: number,
  errorMsg: string | null = null
): void {
  db.prepare(
    `
    UPDATE policy_versions
    SET processing_status = ?, processing_progress = ?, processing_error = ?
    WHERE id = ?
    `
  ).run(procStatus, progress, errorMsg, versionId);
}

async function processPolicyDocumentAsync(policyId: number): Promise<void> {
  const policy = db
    .prepare(
      `
      SELECT id, policy_code, title, category, department, current_version, stored_file_name, active_version_id
      FROM policies
      WHERE id = ?
      `
    )
    .get(policyId) as
    | {
        id: number;
        policy_code: string;
        title: string;
        category: string;
        department: string;
        current_version: string;
        stored_file_name: string;
        active_version_id: number | null;
      }
    | undefined;

  if (!policy) return;

  let versionId = policy.active_version_id;
  if (!versionId) {
    const vRow = db
      .prepare('SELECT id FROM policy_versions WHERE policy_id = ? ORDER BY id DESC LIMIT 1')
      .get(policyId) as { id: number } | undefined;
    versionId = vRow ? vRow.id : 0;
  }

  const startedAt = isoUtc();
  const runInfo = db
    .prepare(
      `
      INSERT INTO indexing_runs (policy_id, version_id, status, documents_indexed, chunks_indexed, detail, started_at)
      VALUES (?, ?, 'indexing', 0, 0, ?, ?)
      `
    )
    .run(policyId, versionId || null, `Indexing ${policy.title} (v${policy.current_version})`, startedAt);
  const runId = Number(runInfo.lastInsertRowid);

  try {
    updatePolicyProgress(policyId, 'processing', 15, null, versionId || null);
    const pdfPath = resolveConfinedUploadPath(policy.stored_file_name);

    // Step 3 & 4: Real page-by-page PDF extraction preserving page numbers & section headings
    updatePolicyProgress(policyId, 'extracting_text', 35, null, versionId || null);
    const pages = await extractPdfPages(pdfPath);

    // Step 5: Meaningful overlapping chunking
    const chunks = chunkExtractedPages(policyId, policy.current_version, pages, 900, 160, versionId || undefined);
    if (chunks.length === 0) {
      throw new Error('Document extraction produced zero indexable text chunks.');
    }

    // Step 6: Local dense embedding generation
    updatePolicyProgress(policyId, 'generating_embeddings', 65, null, versionId || null);
    const embeddings = chunks.map((c) => generateLocalEmbedding(c.content, 384));

    // Step 7: Persist vectors to storage/vector_db/ with version metadata & is_active=true
    updatePolicyProgress(policyId, 'indexing', 85, null, versionId || null);
    upsertPolicyVectors(
      CHROMA_DIR,
      {
        policy_id: policyId,
        version_id: versionId || 0,
        is_active: true,
        policy_code: policy.policy_code,
        policy_title: policy.title,
        category: policy.category,
        department: policy.department,
        version: policy.current_version,
      },
      chunks,
      embeddings
    );

    // Step 8 & 9: Save chunk rows & mark READY in SQLite only after vector persistence succeeds
    const completedAt = isoUtc();
    db.exec('BEGIN IMMEDIATE');
    try {
      if (versionId) {
        db.prepare('DELETE FROM policy_chunks WHERE policy_id = ? AND (version_id = ? OR version_id IS NULL)').run(
          policyId,
          versionId
        );
      } else {
        db.prepare('DELETE FROM policy_chunks WHERE policy_id = ?').run(policyId);
      }

      const insertChunk = db.prepare(
        `
        INSERT INTO policy_chunks
          (policy_id, version_id, is_active_version, chunk_index, page_number, section_heading, content, token_estimate, vector_id)
        VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
        `
      );
      for (const c of chunks) {
        insertChunk.run(
          policyId,
          versionId || null,
          c.chunk_index,
          c.page_number,
          c.section_heading,
          c.content,
          c.token_estimate,
          c.vector_id
        );
      }

      db.prepare(
        `
        UPDATE policies
        SET
          active_version_id = COALESCE(?, active_version_id),
          status = 'active',
          page_count = ?,
          chunk_count = ?,
          is_indexed = 1,
          processing_status = 'ready',
          processing_progress = 100,
          processing_error = NULL,
          indexed_at = ?,
          updated_at = ?
        WHERE id = ?
        `
      ).run(versionId || null, pages.length, chunks.length, completedAt, completedAt, policyId);

      if (versionId) {
        db.prepare(
          `
          UPDATE policy_versions
          SET
            status = 'active',
            approval_status = 'approved',
            page_count = ?,
            chunk_count = ?,
            processing_status = 'ready',
            processing_progress = 100,
            processing_error = NULL,
            indexed_at = ?
          WHERE id = ?
          `
        ).run(pages.length, chunks.length, completedAt, versionId);
        setActivePolicyVersionVectors(CHROMA_DIR, policyId, versionId);
      }

      db.prepare(
        `
        UPDATE indexing_runs
        SET status = 'completed', documents_indexed = 1, chunks_indexed = ?, detail = ?, completed_at = ?
        WHERE id = ?
        `
      ).run(
        chunks.length,
        `Indexed ${policy.title} v${policy.current_version} (${pages.length} pages, ${chunks.length} chunks)`,
        completedAt,
        runId
      );

      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run(
        'SYSTEM',
        'policy_indexed',
        '127.0.0.1',
        `Indexed ${policy.policy_code} v${policy.current_version} (${pages.length} pages, ${chunks.length} chunks)`
      );
      db.exec('COMMIT');
    } catch (txErr) {
      db.exec('ROLLBACK');
      throw txErr;
    }
  } catch (err) {
    const failedAt = isoUtc();
    const errMsg =
      (err instanceof Error ? err.message : 'Unexpected PDF processing error.').slice(0, 400);
    db.prepare(
      `
      UPDATE policies
      SET is_indexed = 0, processing_status = 'failed', processing_progress = 0, processing_error = ?, updated_at = ?
      WHERE id = ?
      `
    ).run(errMsg, failedAt, policyId);
    if (versionId) {
      db.prepare(
        `
        UPDATE policy_versions
        SET processing_status = 'failed', processing_progress = 0, processing_error = ?
        WHERE id = ?
        `
      ).run(errMsg, versionId);
    }
    db.prepare(
      "UPDATE indexing_runs SET status = 'failed', detail = ?, completed_at = ? WHERE id = ?"
    ).run(errMsg, failedAt, runId);
  }
}

async function processPolicyVersionAsync(versionId: number): Promise<void> {
  const versionRow = db
    .prepare(
      `
      SELECT
        pv.id,
        pv.policy_id,
        pv.version,
        pv.status,
        pv.stored_file_name,
        p.policy_code,
        p.title,
        p.category,
        p.department
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.id = ?
      `
    )
    .get(versionId) as
    | {
        id: number;
        policy_id: number;
        version: string;
        status: string;
        stored_file_name: string | null;
        policy_code: string;
        title: string;
        category: string;
        department: string;
      }
    | undefined;

  if (!versionRow || !versionRow.stored_file_name) return;

  const isActiveVersion = versionRow.status === 'active';
  const startedAt = isoUtc();
  const runInfo = db
    .prepare(
      `
      INSERT INTO indexing_runs (policy_id, version_id, status, documents_indexed, chunks_indexed, detail, started_at)
      VALUES (?, ?, 'indexing', 0, 0, ?, ?)
      `
    )
    .run(
      versionRow.policy_id,
      versionId,
      `Indexing revised version ${versionRow.title} (v${versionRow.version})`,
      startedAt
    );
  const runId = Number(runInfo.lastInsertRowid);

  try {
    updateVersionProgressOnly(versionId, 'processing', 15, null);
    const pdfPath = resolveConfinedUploadPath(versionRow.stored_file_name);

    updateVersionProgressOnly(versionId, 'extracting_text', 35, null);
    const pages = await extractPdfPages(pdfPath);

    const chunks = chunkExtractedPages(
      versionRow.policy_id,
      versionRow.version,
      pages,
      900,
      160,
      versionId
    );
    if (chunks.length === 0) {
      throw new Error('Revised PDF extraction produced zero indexable text chunks.');
    }

    updateVersionProgressOnly(versionId, 'generating_embeddings', 65, null);
    const embeddings = chunks.map((c) => generateLocalEmbedding(c.content, 384));

    updateVersionProgressOnly(versionId, 'indexing', 85, null);
    upsertPolicyVectors(
      CHROMA_DIR,
      {
        policy_id: versionRow.policy_id,
        version_id: versionId,
        is_active: isActiveVersion,
        policy_code: versionRow.policy_code,
        policy_title: versionRow.title,
        category: versionRow.category,
        department: versionRow.department,
        version: versionRow.version,
      },
      chunks,
      embeddings
    );

    const completedAt = isoUtc();
    db.exec('BEGIN IMMEDIATE');
    try {
      db.prepare('DELETE FROM policy_chunks WHERE version_id = ?').run(versionId);
      const insertChunk = db.prepare(
        `
        INSERT INTO policy_chunks
          (policy_id, version_id, is_active_version, chunk_index, page_number, section_heading, content, token_estimate, vector_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        `
      );
      for (const c of chunks) {
        insertChunk.run(
          versionRow.policy_id,
          versionId,
          isActiveVersion ? 1 : 0,
          c.chunk_index,
          c.page_number,
          c.section_heading,
          c.content,
          c.token_estimate,
          c.vector_id
        );
      }

      db.prepare(
        `
        UPDATE policy_versions
        SET
          page_count = ?,
          chunk_count = ?,
          processing_status = 'ready',
          processing_progress = 100,
          processing_error = NULL,
          indexed_at = ?
        WHERE id = ?
        `
      ).run(pages.length, chunks.length, completedAt, versionId);

      const parentState = db
        .prepare('SELECT active_version_id, is_indexed FROM policies WHERE id = ?')
        .get(versionRow.policy_id) as { active_version_id: number | null; is_indexed: number } | undefined;
      const shouldActivateParent =
        isActiveVersion ||
        (parentState && Number(parentState.is_indexed || 0) === 0 && (!parentState.active_version_id || Number(parentState.active_version_id) === versionId));

      if (shouldActivateParent) {
        db.prepare(
          `
          UPDATE policy_versions
          SET status = 'active', approval_status = 'approved'
          WHERE id = ?
          `
        ).run(versionId);
        db.prepare(
          `
          UPDATE policy_chunks
          SET is_active_version = CASE WHEN version_id = ? THEN 1 ELSE 0 END
          WHERE policy_id = ?
          `
        ).run(versionId, versionRow.policy_id);
        db.prepare(
          `
          UPDATE policies
          SET active_version_id = ?, current_version = ?, status = 'active',
              page_count = ?, chunk_count = ?, is_indexed = 1, processing_status = 'ready',
              processing_progress = 100, processing_error = NULL, indexed_at = ?, updated_at = ?
          WHERE id = ?
          `
        ).run(
          versionId,
          versionRow.version,
          pages.length,
          chunks.length,
          completedAt,
          completedAt,
          versionRow.policy_id
        );
        setActivePolicyVersionVectors(CHROMA_DIR, versionRow.policy_id, versionId);
      }

      db.prepare(
        `
        UPDATE indexing_runs
        SET status = 'completed', documents_indexed = 1, chunks_indexed = ?, detail = ?, completed_at = ?
        WHERE id = ?
        `
      ).run(
        chunks.length,
        `Indexed ${versionRow.title} v${versionRow.version} (${pages.length} pages, ${chunks.length} chunks)${isActiveVersion ? '' : ' — awaiting HR approval'}`,
        completedAt,
        runId
      );

      db.prepare(
        'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
      ).run(
        'SYSTEM',
        'policy_version_indexed',
        '127.0.0.1',
        `Indexed ${versionRow.policy_code} v${versionRow.version} (${pages.length} pages, ${chunks.length} chunks)`
      );
      db.exec('COMMIT');
    } catch (txErr) {
      db.exec('ROLLBACK');
      throw txErr;
    }
  } catch (err) {
    // CRITICAL SAFETY: Only mark this revision version failed; leave the currently active policy version completely intact!
    const failedAt = isoUtc();
    const errMsg =
      (err instanceof Error ? err.message : 'Unexpected PDF processing error.').slice(0, 400);
    db.prepare(
      `
      UPDATE policy_versions
      SET processing_status = 'failed', processing_progress = 0, processing_error = ?
      WHERE id = ?
      `
    ).run(errMsg, versionId);
    db.prepare(
      "UPDATE indexing_runs SET status = 'failed', detail = ?, completed_at = ? WHERE id = ?"
    ).run(errMsg, failedAt, runId);
  }
}

app.get('/api/hr/policies/summary', requireHrAdmin, (_req, res) => {
  const row = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_policies,
        COALESCE(SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), 0) AS active_policies,
        COALESCE(SUM(CASE WHEN processing_status IN ('uploaded','processing','extracting_text','generating_embeddings','indexing') THEN 1 ELSE 0 END), 0) AS processing_policies,
        COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_documents,
        COALESCE(SUM(CASE WHEN is_indexed = 1 AND processing_status = 'ready' THEN 1 ELSE 0 END), 0) AS indexed_documents
      FROM policies
      `
    )
    .get() as Record<string, number>;

  const pendingRow = db
    .prepare(
      "SELECT COUNT(1) AS cnt FROM policy_versions WHERE approval_status = 'pending_approval'"
    )
    .get() as { cnt: number };

  res.json({
    total_policies: Number(row.total_policies || 0),
    active_policies: Number(row.active_policies || 0),
    processing_policies: Number(row.processing_policies || 0),
    failed_documents: Number(row.failed_documents || 0),
    indexed_documents: Number(row.indexed_documents || 0),
    pending_approvals: Number(pendingRow?.cnt || 0),
  });
});

app.get('/api/hr/policies', requireHrAdmin, (req, res) => {
  const statusFilter = String(req.query.status || 'all');
  const procFilter = String(req.query.processing_status || 'all');
  const search = String(req.query.search || '').trim();
  const conditions: string[] = [];
  const params: Array<string> = [];

  if (['active', 'draft', 'archived'].includes(statusFilter)) {
    conditions.push('p.status = ?');
    params.push(statusFilter);
  }
  if (procFilter === 'processing') {
    conditions.push(
      "p.processing_status IN ('uploaded','processing','extracting_text','generating_embeddings','indexing')"
    );
  } else if (['ready', 'failed'].includes(procFilter)) {
    conditions.push('p.processing_status = ?');
    params.push(procFilter);
  }
  if (search) {
    const like = `%${search}%`;
    conditions.push(
      '(p.title LIKE ? OR p.policy_code LIKE ? OR p.category LIKE ? OR p.department LIKE ?)'
    );
    params.push(like, like, like, like);
  }

  const whereSql = conditions.length > 0 ? `WHERE ${conditions.join(' AND ')}` : '';
  const rows = db
    .prepare(
      `
      SELECT
        p.id,
        p.policy_code,
        p.title,
        p.category,
        p.department,
        p.current_version,
        p.active_version_id,
        p.effective_date,
        p.description,
        p.status,
        p.file_name,
        p.file_size_bytes,
        p.file_hash,
        p.page_count,
        p.is_indexed,
        p.chunk_count,
        p.processing_status,
        p.processing_progress,
        p.processing_error,
        p.indexed_at,
        p.created_at,
        p.updated_at,
        COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
        (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id) AS version_count,
        (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id AND pv.approval_status = 'pending_approval') AS pending_approval_count
      FROM policies p
      LEFT JOIN users u ON u.id = p.uploaded_by_user_id
      ${whereSql}
      ORDER BY p.updated_at DESC, p.id DESC
      `
    )
    .all(...params);

  res.json({ policies: rows });
});

app.post('/api/hr/policies/upload', requireHrAdmin, (req: AuthedRequest, res) => {
  pdfUpload.single('file')(req, res, (uploadErr: unknown) => {
    if (uploadErr) {
      const msg =
        uploadErr instanceof multer.MulterError && uploadErr.code === 'LIMIT_FILE_SIZE'
          ? 'PDF exceeds the 20 MB maximum file size limit.'
          : 'Unable to process uploaded file.';
      res.status(413).json({ detail: msg });
      return;
    }

    const file = req.file;
    if (!file) {
      res.status(400).json({ detail: 'Please attach a valid PDF document.' });
      return;
    }

    const title = String(req.body?.title || '').trim();
    const category = String(req.body?.category || '').trim();
    const department = String(req.body?.department || 'All Departments').trim() || 'All Departments';
    const version = String(req.body?.version || '1.0').trim();
    const effectiveDate = String(req.body?.effective_date || '').trim() || null;
    const description = String(req.body?.description || '').trim() || null;
    const accessScope = String(req.body?.access_scope || 'all_employees').trim().toLowerCase() || 'all_employees';

    if (!['all_employees', 'department_only', 'hr_only'].includes(accessScope)) {
      res.status(400).json({ detail: "Access scope must be 'all_employees', 'department_only', or 'hr_only'." });
      return;
    }
    if (title.length < 3 || title.length > 140) {
      res.status(400).json({ detail: 'Policy title must be between 3 and 140 characters.' });
      return;
    }
    if (category.length < 2 || category.length > 60) {
      res.status(400).json({ detail: 'Policy category must be between 2 and 60 characters.' });
      return;
    }
    if (!VERSION_PATTERN.test(version)) {
      res.status(400).json({ detail: 'Version number must look like 1.0, 2.1, or 2026.1.' });
      return;
    }
    if (effectiveDate && !DATE_PATTERN.test(effectiveDate)) {
      res.status(400).json({ detail: 'Effective date must be in YYYY-MM-DD format.' });
      return;
    }

    const origFilename = sanitizePdfFilename(file.originalname || 'policy.pdf');
    if (!file.originalname.toLowerCase().endsWith('.pdf')) {
      res.status(400).json({ detail: 'Only PDF files (.pdf) are allowed.' });
      return;
    }
    if (!file.buffer || file.buffer.length === 0) {
      res.status(400).json({ detail: 'The uploaded PDF file is empty.' });
      return;
    }
    if (file.buffer.subarray(0, 5).toString('ascii') !== '%PDF-') {
      res.status(400).json({
        detail: 'Invalid PDF file header. Please upload an authentic PDF document.',
      });
      return;
    }

    // Step 2: Calculate SHA-256 hash & detect duplicate documents across policies & versions
    const fileHash = crypto.createHash('sha256').update(file.buffer).digest('hex');
    const duplicate = db
      .prepare(
        `
        SELECT p.id, p.policy_code, p.title, pv.version AS current_version, pv.processing_status
        FROM policy_versions pv
        INNER JOIN policies p ON p.id = pv.policy_id
        WHERE pv.file_hash = ?
        LIMIT 1
        `
      )
      .get(fileHash) as
      | {
          id: number;
          policy_code: string;
          title: string;
          current_version: string;
          processing_status: string;
        }
      | undefined;

    if (duplicate) {
      res.status(409).json({
        detail: `Duplicate PDF detected: this exact document is already uploaded as '${duplicate.title}' (${duplicate.policy_code}, v${duplicate.current_version}, status: ${duplicate.processing_status}).`,
      });
      return;
    }

    // Step 1: Securely persist original PDF under UPLOAD_DIR with path confinement
    fs.mkdirSync(UPLOAD_DIR, { recursive: true });
    const storedFileName = `${crypto.randomBytes(12).toString('hex')}_${origFilename}`;
    let destPath: string;
    try {
      destPath = resolveConfinedUploadPath(storedFileName);
    } catch {
      res.status(400).json({ detail: 'Invalid document storage path.' });
      return;
    }
    fs.writeFileSync(destPath, file.buffer);

    const policyCode = generatePolicyCode(title);
    const nowIso = isoUtc();

    const insertRes = db
      .prepare(
        `
        INSERT INTO policies (
          policy_code, title, category, department, access_scope, current_version, effective_date,
          description, status, file_name, stored_file_name, file_size_bytes, file_hash,
          processing_status, processing_progress, uploaded_by_user_id, created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, 'uploaded', 5, ?, ?, ?)
        `
      )
      .run(
        policyCode,
        title,
        category,
        department,
        accessScope,
        version,
        effectiveDate,
        description,
        origFilename,
        storedFileName,
        file.buffer.length,
        fileHash,
        req.user!.id,
        nowIso,
        nowIso
      );

    const policyId = Number(insertRes.lastInsertRowid);

    const versionInsert = db
      .prepare(
        `
        INSERT INTO policy_versions (
          policy_id, version, change_summary, status, approval_status,
          approved_by_user_id, approved_at, effective_date,
          file_name, stored_file_name, file_size_bytes, file_hash,
          processing_status, processing_progress, uploaded_by_user_id, created_at
        )
        VALUES (?, ?, ?, 'active', 'approved', ?, ?, ?, ?, ?, ?, ?, 'uploaded', 5, ?, ?)
        `
      )
      .run(
        policyId,
        version,
        description || 'Initial policy upload',
        req.user!.id,
        nowIso,
        effectiveDate,
        origFilename,
        storedFileName,
        file.buffer.length,
        fileHash,
        req.user!.id,
        nowIso
      );

    const versionId = Number(versionInsert.lastInsertRowid);
    db.prepare('UPDATE policies SET active_version_id = ? WHERE id = ?').run(versionId, policyId);

    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      req.user!.login_name,
      'policy_uploaded',
      clientIp(req),
      `Uploaded ${policyCode}: ${title} (v${version})`
    );

    const autoIndex = String(req.body?.auto_index || 'false').toLowerCase() === 'true';
    const aiCfg = getRuntimeAiSettings(db);

    if (autoIndex) {
      // Optional immediate indexing when explicitly requested
      setImmediate(() => {
        void processPolicyDocumentAsync(policyId);
      });
    } else {
      db.prepare('UPDATE policies SET processing_progress = 10 WHERE id = ?').run(policyId);
      db.prepare('UPDATE policy_versions SET processing_progress = 10 WHERE id = ?').run(versionId);
    }

    res.status(201).json({
      message: autoIndex
        ? 'Policy PDF uploaded. Text extraction and vector indexing started.'
        : "Policy PDF uploaded and validated. Click 'START AI TRAINING' to extract text, generate embeddings, and index into the AI knowledge base.",
      policy: {
        id: policyId,
        active_version_id: versionId,
        policy_code: policyCode,
        title,
        category,
        department,
        current_version: version,
        effective_date: effectiveDate,
        file_name: origFilename,
        file_size_bytes: file.buffer.length,
        file_hash: fileHash,
        processing_status: 'uploaded',
        processing_progress: autoIndex ? 5 : 10,
        embedding_model: aiCfg.embedding_model,
      },
    });
  });
});

// Stage 4: Upload a revised PDF version of an existing policy (keeps previous active version untouched until approved)
app.post('/api/hr/policies/:policyId/versions', requireHrAdmin, (req: AuthedRequest, res) => {
  const policyId = Number(req.params.policyId);
  if (!Number.isInteger(policyId) || policyId <= 0) {
    res.status(400).json({ detail: 'Invalid policy ID.' });
    return;
  }

  const existingPolicy = db
    .prepare('SELECT id, policy_code, title, category, department, current_version FROM policies WHERE id = ?')
    .get(policyId) as
    | {
        id: number;
        policy_code: string;
        title: string;
        category: string;
        department: string;
        current_version: string;
      }
    | undefined;

  if (!existingPolicy) {
    res.status(404).json({ detail: 'Target policy not found.' });
    return;
  }

  pdfUpload.single('file')(req, res, (uploadErr: unknown) => {
    if (uploadErr) {
      const msg =
        uploadErr instanceof multer.MulterError && uploadErr.code === 'LIMIT_FILE_SIZE'
          ? 'Revised PDF exceeds the 20 MB maximum file size limit.'
          : 'Unable to process uploaded revision PDF.';
      res.status(413).json({ detail: msg });
      return;
    }

    const file = req.file;
    if (!file) {
      res.status(400).json({ detail: 'Please attach a valid revised PDF document.' });
      return;
    }

    const version = String(req.body?.version || '').trim();
    const effectiveDate = String(req.body?.effective_date || '').trim() || null;
    const changeSummary = String(req.body?.change_summary || '').trim();

    if (!VERSION_PATTERN.test(version)) {
      res.status(400).json({ detail: 'Version number must look like 2.0, 2.1, or 2026.2.' });
      return;
    }
    if (effectiveDate && !DATE_PATTERN.test(effectiveDate)) {
      res.status(400).json({ detail: 'Effective date must be in YYYY-MM-DD format.' });
      return;
    }
    if (changeSummary.length < 3 || changeSummary.length > 500) {
      res.status(400).json({ detail: 'Please provide a brief change summary (3–500 characters).' });
      return;
    }

    const dupVersion = db
      .prepare(
        'SELECT id FROM policy_versions WHERE policy_id = ? AND LOWER(version) = LOWER(?) LIMIT 1'
      )
      .get(policyId, version);
    if (dupVersion) {
      res.status(409).json({
        detail: `Version v${version} already exists for '${existingPolicy.title}'. Choose a newer version number.`,
      });
      return;
    }

    const origFilename = sanitizePdfFilename(file.originalname || `policy_v${version}.pdf`);
    if (!file.originalname.toLowerCase().endsWith('.pdf')) {
      res.status(400).json({ detail: 'Only PDF files (.pdf) are allowed.' });
      return;
    }
    if (!file.buffer || file.buffer.length === 0) {
      res.status(400).json({ detail: 'The uploaded PDF file is empty.' });
      return;
    }
    if (file.buffer.subarray(0, 5).toString('ascii') !== '%PDF-') {
      res.status(400).json({ detail: 'Invalid PDF file header. Please upload an authentic PDF.' });
      return;
    }

    const fileHash = crypto.createHash('sha256').update(file.buffer).digest('hex');
    const samePolicyHash = db
      .prepare('SELECT version FROM policy_versions WHERE policy_id = ? AND file_hash = ? LIMIT 1')
      .get(policyId, fileHash) as { version: string } | undefined;
    if (samePolicyHash) {
      res.status(409).json({
        detail: `Identical PDF already exists on this policy as version v${samePolicyHash.version}.`,
      });
      return;
    }

    fs.mkdirSync(UPLOAD_DIR, { recursive: true });
    const storedFileName = `${crypto.randomBytes(12).toString('hex')}_${origFilename}`;
    let destPath: string;
    try {
      destPath = resolveConfinedUploadPath(storedFileName);
    } catch {
      res.status(400).json({ detail: 'Invalid document storage path.' });
      return;
    }
    fs.writeFileSync(destPath, file.buffer);

    const nowIso = isoUtc();
    const versionInsert = db
      .prepare(
        `
        INSERT INTO policy_versions (
          policy_id, version, change_summary, status, approval_status,
          effective_date, file_name, stored_file_name, file_size_bytes, file_hash,
          processing_status, processing_progress, uploaded_by_user_id, created_at
        )
        VALUES (?, ?, ?, 'draft', 'pending_approval', ?, ?, ?, ?, ?, 'uploaded', 5, ?, ?)
        `
      )
      .run(
        policyId,
        version,
        changeSummary,
        effectiveDate,
        origFilename,
        storedFileName,
        file.buffer.length,
        fileHash,
        req.user!.id,
        nowIso
      );

    const versionId = Number(versionInsert.lastInsertRowid);

    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      req.user!.login_name,
      'policy_revision_uploaded',
      clientIp(req),
      `Uploaded revision v${version} for ${existingPolicy.policy_code} (${existingPolicy.title}) — pending HR approval`
    );

    const autoIndex = String(req.body?.auto_index || 'false').toLowerCase() === 'true';
    const aiCfg = getRuntimeAiSettings(db);

    if (autoIndex) {
      setImmediate(() => {
        void processPolicyVersionAsync(versionId);
      });
    } else {
      db.prepare('UPDATE policy_versions SET processing_progress = 10 WHERE id = ?').run(versionId);
    }

    res.status(201).json({
      message: autoIndex
        ? `Revised version v${version} uploaded and indexing started. Previous version v${existingPolicy.current_version} remains active until HR approval.`
        : `Revised version v${version} uploaded. Click 'START AI TRAINING' to index it while keeping v${existingPolicy.current_version} active until HR approval.`,
      version: {
        id: versionId,
        policy_id: policyId,
        policy_code: existingPolicy.policy_code,
        policy_name: existingPolicy.title,
        version,
        change_summary: changeSummary,
        effective_date: effectiveDate,
        status: 'draft',
        approval_status: 'pending_approval',
        file_name: origFilename,
        file_size_bytes: file.buffer.length,
        processing_status: 'uploaded',
        processing_progress: autoIndex ? 5 : 10,
        embedding_model: aiCfg.embedding_model,
      },
    });
  });
});

app.get('/api/hr/policies/:policyId/status', requireHrAdmin, (req, res) => {
  const policyId = Number(req.params.policyId);
  if (!Number.isInteger(policyId) || policyId <= 0) {
    res.status(400).json({ detail: 'Invalid policy ID.' });
    return;
  }
  const row = db
    .prepare(
      `
      SELECT
        id, policy_code, title, current_version, active_version_id, page_count, chunk_count,
        is_indexed, processing_status, processing_progress, processing_error, indexed_at
      FROM policies
      WHERE id = ?
      `
    )
    .get(policyId) as Record<string, unknown> | undefined;
  if (!row) {
    res.status(404).json({ detail: 'Policy document not found.' });
    return;
  }
  const aiCfg = getRuntimeAiSettings(db);
  res.json({ ...row, embedding_model: aiCfg.embedding_model });
});

app.get('/api/hr/policies/:policyId/file', requireHrAdmin, (req, res) => {
  const policyId = Number(req.params.policyId);
  const disposition = req.query.disposition === 'attachment' ? 'attachment' : 'inline';
  if (!Number.isInteger(policyId) || policyId <= 0) {
    res.status(400).json({ detail: 'Invalid policy ID.' });
    return;
  }
  const row = db
    .prepare('SELECT file_name, stored_file_name FROM policies WHERE id = ?')
    .get(policyId) as { file_name: string; stored_file_name: string } | undefined;

  if (!row || !row.stored_file_name) {
    res.status(404).json({ detail: 'Policy PDF file not found.' });
    return;
  }

  let pdfPath: string;
  try {
    pdfPath = resolveConfinedUploadPath(row.stored_file_name);
  } catch {
    res.status(400).json({ detail: 'Invalid document path.' });
    return;
  }

  if (!fs.existsSync(pdfPath)) {
    res.status(404).json({ detail: 'Original PDF file is missing from local storage.' });
    return;
  }

  const safeName = sanitizePdfFilename(row.file_name || 'policy.pdf');
  res.setHeader('Content-Type', 'application/pdf');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Content-Disposition', `${disposition}; filename="${safeName}"`);
  res.sendFile(pdfPath);
});

function handleTrainOrRetryPolicy(req: AuthedRequest, res: Response): void {
  const policyId = Number(req.params.policyId);
  if (!Number.isInteger(policyId) || policyId <= 0) {
    res.status(400).json({ detail: 'Invalid policy ID.' });
    return;
  }

  const row = db
    .prepare('SELECT id, policy_code, title, stored_file_name, active_version_id FROM policies WHERE id = ?')
    .get(policyId) as
    | { id: number; policy_code: string; title: string; stored_file_name: string; active_version_id: number | null }
    | undefined;

  if (!row) {
    res.status(404).json({ detail: 'Policy document not found.' });
    return;
  }
  if (!row.stored_file_name) {
    res.status(400).json({ detail: 'Original PDF file is unavailable for AI training.' });
    return;
  }

  let pdfPath: string;
  try {
    pdfPath = resolveConfinedUploadPath(row.stored_file_name);
  } catch {
    res.status(400).json({ detail: 'Invalid document path.' });
    return;
  }

  if (!fs.existsSync(pdfPath)) {
    res.status(404).json({ detail: 'Original PDF file is missing from storage.' });
    return;
  }

  const isTrain = req.path.endsWith('/train');
  db.prepare(
    `
    UPDATE policies
    SET processing_status = 'processing', processing_progress = 15, processing_error = NULL, updated_at = ?
    WHERE id = ?
    `
  ).run(isoUtc(), policyId);
  if (row.active_version_id) {
    db.prepare(
      `
      UPDATE policy_versions
      SET processing_status = 'processing', processing_progress = 15, processing_error = NULL
      WHERE id = ?
      `
    ).run(row.active_version_id);
  }

  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(
    req.user!.username,
    isTrain ? 'policy_ai_training_started' : 'policy_retry',
    clientIp(req),
    `${isTrain ? 'Started AI training' : 'Retried indexing'} for ${row.policy_code}`
  );

  setImmediate(() => {
    void processPolicyDocumentAsync(policyId);
  });

  const aiCfg = getRuntimeAiSettings(db);
  res.json({
    message: `AI indexing started for ${row.title}.`,
    policy_id: policyId,
    processing_status: 'processing',
    processing_progress: 15,
    embedding_model: aiCfg.embedding_model,
  });
}

app.post('/api/hr/policies/:policyId/train', requireHrAdmin, handleTrainOrRetryPolicy);
app.post('/api/hr/policies/:policyId/retry', requireHrAdmin, handleTrainOrRetryPolicy);

app.get('/api/hr/policies/:policyId', requireHrAdmin, (req, res) => {
  const policyId = Number(req.params.policyId);
  if (!Number.isInteger(policyId) || policyId <= 0) {
    res.status(400).json({ detail: 'Invalid policy ID.' });
    return;
  }

  const policy = db
    .prepare(
      `
      SELECT p.*, COALESCE(u.full_name, 'HR Admin') AS uploaded_by
      FROM policies p
      LEFT JOIN users u ON u.id = p.uploaded_by_user_id
      WHERE p.id = ?
      `
    )
    .get(policyId) as ({ active_version_id?: number | null } & Record<string, unknown>) | undefined;

  if (!policy) {
    res.status(404).json({ detail: 'Policy document not found.' });
    return;
  }

  const activeVersionId = policy.active_version_id ? Number(policy.active_version_id) : null;
  const chunks = activeVersionId
    ? db
        .prepare(
          `
          SELECT chunk_index, page_number, section_heading, content, token_estimate, vector_id
          FROM policy_chunks
          WHERE policy_id = ? AND (version_id = ? OR is_active_version = 1)
          ORDER BY chunk_index ASC
          LIMIT 40
          `
        )
        .all(policyId, activeVersionId)
    : db
        .prepare(
          `
          SELECT chunk_index, page_number, section_heading, content, token_estimate, vector_id
          FROM policy_chunks
          WHERE policy_id = ?
          ORDER BY chunk_index ASC
          LIMIT 40
          `
        )
        .all(policyId);

  const versions = db
    .prepare(
      `
      SELECT
        pv.id,
        pv.version,
        pv.change_summary,
        pv.status,
        pv.approval_status,
        pv.effective_date,
        pv.file_name,
        pv.file_size_bytes,
        pv.page_count,
        pv.chunk_count,
        pv.processing_status,
        pv.processing_progress,
        pv.processing_error,
        pv.indexed_at,
        pv.approved_at,
        pv.created_at,
        COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
        au.full_name AS approved_by
      FROM policy_versions pv
      LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
      LEFT JOIN users au ON au.id = pv.approved_by_user_id
      WHERE pv.policy_id = ?
      ORDER BY pv.id DESC
      `
    )
    .all(policyId);

  const runs = db
    .prepare(
      `
      SELECT id, version_id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
      FROM indexing_runs
      WHERE policy_id = ?
      ORDER BY id DESC
      LIMIT 12
      `
    )
    .all(policyId);

  res.json({ policy, chunks, versions, indexing_runs: runs });
});

app.delete('/api/hr/policies/:policyId', requireHrAdmin, (req: AuthedRequest, res) => {
  const policyId = Number(req.params.policyId);
  if (!Number.isInteger(policyId) || policyId <= 0) {
    res.status(400).json({ detail: 'Invalid policy ID.' });
    return;
  }

  const row = db
    .prepare('SELECT id, policy_code, title, stored_file_name FROM policies WHERE id = ?')
    .get(policyId) as
    | { id: number; policy_code: string; title: string; stored_file_name: string | null }
    | undefined;

  if (!row) {
    res.status(404).json({ detail: 'Policy document not found.' });
    return;
  }

  const versionFiles = db
    .prepare('SELECT stored_file_name FROM policy_versions WHERE policy_id = ? AND stored_file_name IS NOT NULL')
    .all(policyId) as Array<{ stored_file_name: string }>;

  db.prepare('DELETE FROM policies WHERE id = ?').run(policyId);
  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(
    req.user!.login_name,
    'policy_deleted',
    clientIp(req),
    `Deleted policy ${row.policy_code}: ${row.title}`
  );

  deletePolicyVectors(CHROMA_DIR, policyId);

  const filesToDelete = new Set<string>();
  if (row.stored_file_name) filesToDelete.add(row.stored_file_name);
  for (const vf of versionFiles) {
    if (vf.stored_file_name) filesToDelete.add(vf.stored_file_name);
  }
  for (const storedName of filesToDelete) {
    try {
      const pdfPath = resolveConfinedUploadPath(storedName);
      if (fs.existsSync(pdfPath)) fs.unlinkSync(pdfPath);
    } catch {
      // Ignore cleanup errors
    }
  }

  res.json({
    message: `Policy '${row.title}' and its indexed knowledge were permanently removed.`,
  });
});

// ============================================================================
// Stage 4: Policy Version History, Compare, Retry, Approval & Active-Only Retrieval
// ============================================================================

app.get('/api/hr/policy-versions', requireHrAdmin, (req, res) => {
  const search = String(req.query.search || '').trim();
  const statusFilter = String(req.query.status || 'all').trim();
  const policyIdRaw = req.query.policy_id ? Number(req.query.policy_id) : null;

  const conditions: string[] = [];
  const params: Array<string | number> = [];

  if (policyIdRaw && Number.isInteger(policyIdRaw) && policyIdRaw > 0) {
    conditions.push('pv.policy_id = ?');
    params.push(policyIdRaw);
  }
  if (statusFilter === 'pending_approval') {
    conditions.push("pv.approval_status = 'pending_approval'");
  } else if (statusFilter === 'failed') {
    conditions.push("pv.processing_status = 'failed'");
  } else if (['active', 'archived', 'draft'].includes(statusFilter)) {
    conditions.push('pv.status = ?');
    params.push(statusFilter);
  }
  if (search) {
    const like = `%${search}%`;
    conditions.push(
      "(p.title LIKE ? OR p.policy_code LIKE ? OR pv.version LIKE ? OR COALESCE(pv.change_summary, '') LIKE ?)"
    );
    params.push(like, like, like, like);
  }

  const whereSql = conditions.length > 0 ? `WHERE ${conditions.join(' AND ')}` : '';
  const rows = db
    .prepare(
      `
      SELECT
        pv.id,
        pv.policy_id,
        p.policy_code,
        p.title AS policy_name,
        p.category,
        p.department,
        pv.version,
        pv.change_summary,
        pv.status,
        pv.approval_status,
        pv.effective_date,
        pv.file_name,
        pv.file_size_bytes,
        pv.page_count,
        pv.chunk_count,
        pv.processing_status,
        pv.processing_progress,
        pv.processing_error,
        pv.indexed_at,
        pv.approved_at,
        pv.created_at,
        COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
        au.full_name AS approved_by
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
      LEFT JOIN users au ON au.id = pv.approved_by_user_id
      ${whereSql}
      ORDER BY pv.created_at DESC, pv.id DESC
      LIMIT 150
      `
    )
    .all(...params);

  res.json({ versions: rows });
});

// Static route MUST appear before /api/hr/policy-versions/:versionId
app.get('/api/hr/policy-versions/compare', requireHrAdmin, (req, res) => {
  const leftId = Number(req.query.left_version_id);
  const rightId = Number(req.query.right_version_id);
  if (!Number.isInteger(leftId) || leftId <= 0 || !Number.isInteger(rightId) || rightId <= 0) {
    res.status(400).json({ detail: 'Provide valid left_version_id and right_version_id values.' });
    return;
  }
  if (leftId === rightId) {
    res.status(400).json({ detail: 'Select two different policy versions to compare.' });
    return;
  }

  const fetchVersion = (id: number) =>
    db
      .prepare(
        `
        SELECT
          pv.id, pv.policy_id, p.policy_code, p.title AS policy_name, p.category,
          pv.version, pv.change_summary, pv.status, pv.approval_status, pv.effective_date,
          pv.file_name, pv.page_count, pv.chunk_count, pv.processing_status, pv.created_at,
          pv.approved_at, COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
          au.full_name AS approved_by
        FROM policy_versions pv
        INNER JOIN policies p ON p.id = pv.policy_id
        LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
        LEFT JOIN users au ON au.id = pv.approved_by_user_id
        WHERE pv.id = ?
        `
      )
      .get(id) as Record<string, unknown> | undefined;

  const left = fetchVersion(leftId);
  const right = fetchVersion(rightId);
  if (!left || !right) {
    res.status(404).json({ detail: 'One or both policy versions were not found.' });
    return;
  }

  const fetchChunks = (id: number) =>
    db
      .prepare(
        `
        SELECT chunk_index, page_number, section_heading, content
        FROM policy_chunks
        WHERE version_id = ?
        ORDER BY chunk_index ASC
        `
      )
      .all(id) as Array<{
      chunk_index: number;
      page_number: number;
      section_heading: string;
      content: string;
    }>;

  const leftChunks = fetchChunks(leftId);
  const rightChunks = fetchChunks(rightId);

  const uniqueHeadings = (chunks: Array<{ section_heading: string }>) => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const c of chunks) {
      const h = (c.section_heading || '').trim();
      if (h && !seen.has(h)) {
        seen.add(h);
        list.push(h);
      }
    }
    return list;
  };

  const leftHeadings = uniqueHeadings(leftChunks);
  const rightHeadings = uniqueHeadings(rightChunks);
  const leftSet = new Set(leftHeadings.map((h) => h.toLowerCase()));
  const rightSet = new Set(rightHeadings.map((h) => h.toLowerCase()));

  const addedHeadings = rightHeadings.filter((h) => !leftSet.has(h.toLowerCase()));
  const removedHeadings = leftHeadings.filter((h) => !rightSet.has(h.toLowerCase()));
  const retainedHeadings = rightHeadings.filter((h) => leftSet.has(h.toLowerCase()));

  res.json({
    left: {
      ...left,
      headings: leftHeadings,
      sample_chunks: leftChunks.slice(0, 12),
    },
    right: {
      ...right,
      headings: rightHeadings,
      sample_chunks: rightChunks.slice(0, 12),
    },
    diff: {
      page_delta: Number(right.page_count || 0) - Number(left.page_count || 0),
      chunk_delta: Number(right.chunk_count || 0) - Number(left.chunk_count || 0),
      added_headings: addedHeadings,
      removed_headings: removedHeadings,
      retained_headings: retainedHeadings,
    },
  });
});

app.get('/api/hr/policy-versions/:versionId/status', requireHrAdmin, (req, res) => {
  const versionId = Number(req.params.versionId);
  if (!Number.isInteger(versionId) || versionId <= 0) {
    res.status(400).json({ detail: 'Invalid version ID.' });
    return;
  }
  const row = db
    .prepare(
      `
      SELECT
        pv.id, pv.policy_id, p.policy_code, p.title AS policy_name,
        pv.version, pv.status, pv.approval_status, pv.page_count, pv.chunk_count,
        pv.processing_status, pv.processing_progress, pv.processing_error, pv.indexed_at
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.id = ?
      `
    )
    .get(versionId) as Record<string, unknown> | undefined;
  if (!row) {
    res.status(404).json({ detail: 'Policy version not found.' });
    return;
  }
  const aiCfg = getRuntimeAiSettings(db);
  res.json({ ...row, embedding_model: aiCfg.embedding_model });
});

app.get('/api/hr/policy-versions/:versionId/file', requireHrAdmin, (req, res) => {
  const versionId = Number(req.params.versionId);
  const disposition = req.query.disposition === 'attachment' ? 'attachment' : 'inline';
  if (!Number.isInteger(versionId) || versionId <= 0) {
    res.status(400).json({ detail: 'Invalid version ID.' });
    return;
  }
  const row = db
    .prepare(
      `
      SELECT pv.file_name, pv.stored_file_name, p.file_name AS fallback_name, p.stored_file_name AS fallback_stored
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.id = ?
      `
    )
    .get(versionId) as
    | {
        file_name: string | null;
        stored_file_name: string | null;
        fallback_name: string | null;
        fallback_stored: string | null;
      }
    | undefined;

  const stored = row?.stored_file_name || row?.fallback_stored;
  if (!row || !stored) {
    res.status(404).json({ detail: 'Policy version PDF file not found.' });
    return;
  }

  let pdfPath: string;
  try {
    pdfPath = resolveConfinedUploadPath(stored);
  } catch {
    res.status(400).json({ detail: 'Invalid document path.' });
    return;
  }
  if (!fs.existsSync(pdfPath)) {
    res.status(404).json({ detail: 'Archived PDF file is missing from local storage.' });
    return;
  }

  const safeName = sanitizePdfFilename(row.file_name || row.fallback_name || 'policy_version.pdf');
  res.setHeader('Content-Type', 'application/pdf');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Content-Disposition', `${disposition}; filename="${safeName}"`);
  res.sendFile(pdfPath);
});

function handleTrainOrRetryPolicyVersion(req: AuthedRequest, res: Response): void {
  const versionId = Number(req.params.versionId);
  if (!Number.isInteger(versionId) || versionId <= 0) {
    res.status(400).json({ detail: 'Invalid version ID.' });
    return;
  }
  const row = db
    .prepare(
      `
      SELECT pv.id, pv.policy_id, pv.version, pv.stored_file_name, p.policy_code, p.title
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.id = ?
      `
    )
    .get(versionId) as
    | {
        id: number;
        policy_id: number;
        version: string;
        stored_file_name: string | null;
        policy_code: string;
        title: string;
      }
    | undefined;

  if (!row) {
    res.status(404).json({ detail: 'Policy version not found.' });
    return;
  }
  if (!row.stored_file_name) {
    res.status(400).json({ detail: 'Original PDF file is unavailable for this version.' });
    return;
  }
  let pdfPath: string;
  try {
    pdfPath = resolveConfinedUploadPath(row.stored_file_name);
  } catch {
    res.status(400).json({ detail: 'Invalid document path.' });
    return;
  }
  if (!fs.existsSync(pdfPath)) {
    res.status(404).json({ detail: 'Original PDF file is missing from storage.' });
    return;
  }

  const isTrain = req.path.endsWith('/train');
  db.prepare(
    `
    UPDATE policy_versions
    SET processing_status = 'processing', processing_progress = 15, processing_error = NULL
    WHERE id = ?
    `
  ).run(versionId);

  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(
    req.user!.username,
    isTrain ? 'policy_version_ai_training_started' : 'policy_version_retry',
    clientIp(req),
    `${isTrain ? 'Started AI training' : 'Retried indexing'} for ${row.policy_code} v${row.version}`
  );

  setImmediate(() => {
    void processPolicyVersionAsync(versionId);
  });

  const aiCfg = getRuntimeAiSettings(db);
  res.json({
    message: `AI indexing started for ${row.title} (v${row.version}).`,
    version_id: versionId,
    processing_status: 'processing',
    processing_progress: 15,
    embedding_model: aiCfg.embedding_model,
  });
}

app.post('/api/hr/policy-versions/:versionId/train', requireHrAdmin, handleTrainOrRetryPolicyVersion);
app.post('/api/hr/policy-versions/:versionId/retry', requireHrAdmin, handleTrainOrRetryPolicyVersion);

app.post('/api/hr/policy-versions/:versionId/approve', requireHrAdmin, (req: AuthedRequest, res) => {
  const versionId = Number(req.params.versionId);
  if (!Number.isInteger(versionId) || versionId <= 0) {
    res.status(400).json({ detail: 'Invalid version ID.' });
    return;
  }

  const target = db
    .prepare(
      `
      SELECT
        pv.id, pv.policy_id, pv.version, pv.change_summary, pv.status, pv.approval_status,
        pv.effective_date, pv.file_name, pv.stored_file_name, pv.file_size_bytes, pv.file_hash,
        pv.page_count, pv.chunk_count, pv.processing_status, pv.indexed_at,
        p.policy_code, p.title, p.current_version AS previous_version, p.active_version_id
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.id = ?
      `
    )
    .get(versionId) as
    | {
        id: number;
        policy_id: number;
        version: string;
        change_summary: string | null;
        status: string;
        approval_status: string;
        effective_date: string | null;
        file_name: string | null;
        stored_file_name: string | null;
        file_size_bytes: number;
        file_hash: string | null;
        page_count: number;
        chunk_count: number;
        processing_status: string;
        indexed_at: string | null;
        policy_code: string;
        title: string;
        previous_version: string;
        active_version_id: number | null;
      }
    | undefined;

  if (!target) {
    res.status(404).json({ detail: 'Policy version not found.' });
    return;
  }

  if (target.processing_status !== 'ready' || Number(target.chunk_count || 0) <= 0) {
    res.status(400).json({
      detail: `Version v${target.version} cannot be approved yet because its indexing status is '${target.processing_status}'. Wait until indexing completes or retry processing.`,
    });
    return;
  }

  const nowIso = isoUtc();

  db.exec('BEGIN IMMEDIATE');
  try {
    // 1. Archive all previously active versions of this policy (NEVER delete them)
    db.prepare(
      `
      UPDATE policy_versions
      SET status = 'archived'
      WHERE policy_id = ? AND id != ? AND status = 'active'
      `
    ).run(target.policy_id, versionId);

    // 2. Mark the approved version as active & approved
    db.prepare(
      `
      UPDATE policy_versions
      SET status = 'active', approval_status = 'approved',
          approved_by_user_id = ?, approved_at = ?
      WHERE id = ?
      `
    ).run(req.user!.id, nowIso, versionId);

    // 3. Flip SQLite policy_chunks active flags cleanly for this policy
    db.prepare(
      `
      UPDATE policy_chunks
      SET is_active_version = CASE WHEN version_id = ? THEN 1 ELSE 0 END
      WHERE policy_id = ?
      `
    ).run(versionId, target.policy_id);

    // 4. Update parent policy record to point to the newly approved active version
    db.prepare(
      `
      UPDATE policies
      SET
        active_version_id = ?,
        current_version = ?,
        effective_date = COALESCE(?, effective_date),
        status = 'active',
        file_name = COALESCE(?, file_name),
        stored_file_name = COALESCE(?, stored_file_name),
        file_size_bytes = CASE WHEN ? > 0 THEN ? ELSE file_size_bytes END,
        file_hash = COALESCE(?, file_hash),
        page_count = ?,
        chunk_count = ?,
        is_indexed = 1,
        processing_status = 'ready',
        processing_progress = 100,
        processing_error = NULL,
        indexed_at = COALESCE(?, ?),
        updated_at = ?
      WHERE id = ?
      `
    ).run(
      versionId,
      target.version,
      target.effective_date,
      target.file_name,
      target.stored_file_name,
      Number(target.file_size_bytes || 0),
      Number(target.file_size_bytes || 0),
      target.file_hash,
      Number(target.page_count || 0),
      Number(target.chunk_count || 0),
      target.indexed_at,
      nowIso,
      nowIso,
      target.policy_id
    );

    db.prepare(
      'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
    ).run(
      req.user!.login_name,
      'policy_version_approved',
      clientIp(req),
      `Approved & activated ${target.policy_code} v${target.version} (archived v${target.previous_version})`
    );
    db.exec('COMMIT');
  } catch (txErr) {
    db.exec('ROLLBACK');
    throw txErr;
  }

  // 5. Switch active flag in persistent vector store so employee AI retrieval ONLY sees this version
  const vectorSwitch = setActivePolicyVersionVectors(CHROMA_DIR, target.policy_id, versionId);

  res.json({
    message: `Version v${target.version} of '${target.title}' is now approved and active. Previous version v${target.previous_version} has been archived and preserved in Version History.`,
    active_version_id: versionId,
    policy_id: target.policy_id,
    version: target.version,
    vector_store_update: vectorSwitch,
  });
});

app.get('/api/hr/policy-versions/:versionId', requireHrAdmin, (req, res) => {
  const versionId = Number(req.params.versionId);
  if (!Number.isInteger(versionId) || versionId <= 0) {
    res.status(400).json({ detail: 'Invalid version ID.' });
    return;
  }
  const versionRow = db
    .prepare(
      `
      SELECT
        pv.*,
        p.policy_code,
        p.title AS policy_name,
        p.category,
        p.department,
        COALESCE(u.full_name, 'HR Admin') AS uploaded_by,
        au.full_name AS approved_by
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      LEFT JOIN users u ON u.id = pv.uploaded_by_user_id
      LEFT JOIN users au ON au.id = pv.approved_by_user_id
      WHERE pv.id = ?
      `
    )
    .get(versionId);

  if (!versionRow) {
    res.status(404).json({ detail: 'Policy version not found.' });
    return;
  }

  const chunks = db
    .prepare(
      `
      SELECT chunk_index, page_number, section_heading, content, token_estimate, vector_id, is_active_version
      FROM policy_chunks
      WHERE version_id = ?
      ORDER BY chunk_index ASC
      LIMIT 40
      `
    )
    .all(versionId);

  const runs = db
    .prepare(
      `
      SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
      FROM indexing_runs
      WHERE version_id = ?
      ORDER BY id DESC
      LIMIT 10
      `
    )
    .all(versionId);

  res.json({ version: versionRow, chunks, indexing_runs: runs });
});

// Stage 4: Employee Active-Only Policy Listing & Knowledge Retrieval (Strictly Excludes Archived & Unapproved Versions)
app.get('/api/employee/policies/active', requireAuth, (_req, res) => {
  const rows = db
    .prepare(
      `
      SELECT
        p.id,
        p.policy_code,
        p.title,
        p.category,
        p.department,
        p.current_version AS version,
        p.active_version_id,
        p.effective_date,
        p.page_count,
        p.chunk_count,
        p.indexed_at
      FROM policies p
      INNER JOIN policy_versions pv ON pv.id = p.active_version_id
      WHERE p.status = 'active'
        AND p.is_indexed = 1
        AND pv.status = 'active'
        AND pv.approval_status = 'approved'
        AND pv.processing_status = 'ready'
      ORDER BY p.title ASC
      `
    )
    .all();

  res.json({ policies: rows });
});

app.post('/api/employee/policies/retrieve', requireAuth, (req, res) => {
  const queryText = String(req.body?.query || '').trim();
  const rawTopK = Number(req.body?.top_k || 5);
  const topK = Math.min(12, Math.max(1, Number.isFinite(rawTopK) ? Math.floor(rawTopK) : 5));
  const rawPolicyId = req.body?.policy_id;
  const filterPolicyId =
    rawPolicyId !== undefined && rawPolicyId !== null && rawPolicyId !== ''
      ? Number(rawPolicyId)
      : null;

  if (queryText.length < 2 || queryText.length > 500) {
    res.status(400).json({ detail: 'Please provide a search query between 2 and 500 characters.' });
    return;
  }

  // Verify authoritative set of active & approved version IDs in SQLite
  const activeVersionRows = (
    filterPolicyId && Number.isInteger(filterPolicyId) && filterPolicyId > 0
      ? db
          .prepare(
            `
            SELECT pv.id
            FROM policy_versions pv
            INNER JOIN policies p ON p.active_version_id = pv.id
            WHERE p.id = ?
              AND p.status = 'active'
              AND p.is_indexed = 1
              AND pv.status = 'active'
              AND pv.approval_status = 'approved'
              AND pv.processing_status = 'ready'
            `
          )
          .all(filterPolicyId)
      : db
          .prepare(
            `
            SELECT pv.id
            FROM policy_versions pv
            INNER JOIN policies p ON p.active_version_id = pv.id
            WHERE p.status = 'active'
              AND p.is_indexed = 1
              AND pv.status = 'active'
              AND pv.approval_status = 'approved'
              AND pv.processing_status = 'ready'
            `
          )
          .all()
  ) as Array<{ id: number }>;

  const allowedVersionIds = new Set(activeVersionRows.map((r) => Number(r.id)));
  if (allowedVersionIds.size === 0) {
    res.json({ query: queryText, active_only: true, results: [] });
    return;
  }

  const hits = queryActivePolicyVectors(CHROMA_DIR, queryText, topK, allowedVersionIds);

  res.json({
    query: queryText,
    active_only: true,
    results: hits,
  });
});

// ============================================================================
// Stage 5: Local RAG Intelligence Engine API (`/api/ai/*`)
// ============================================================================

function toRagUser(req: AuthedRequest): RagAuthUser {
  const u = req.user!;
  return {
    id: u.id,
    login_name: u.login_name || u.full_name,
    company_id: u.company_id,
    full_name: u.full_name,
    department: u.department,
    role: u.role,
  };
}

app.get('/api/ai/health', requireAuth, async (req: AuthedRequest, res) => {
  syncActiveKnowledgeBase(db, CHROMA_DIR);
  const isHr = req.user!.role === 'hr_admin';
  const cfg = getRuntimeAiSettings(db);
  const ollama = await checkOllamaHealth(cfg.ollama_model, cfg.ollama_base_url);
  const vectorStore = checkVectorStoreHealth(CHROMA_DIR);

  const stats = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_policies,
        COALESCE(SUM(CASE WHEN status = 'active' AND is_indexed = 1 THEN 1 ELSE 0 END), 0) AS active_indexed_policies,
        COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_policies
      FROM policies
      `
    )
    .get() as { total_policies: number; active_indexed_policies: number; failed_policies: number };

  const activeChunksRow = db
    .prepare('SELECT COUNT(1) AS cnt FROM policy_chunks WHERE is_active_version = 1')
    .get() as { cnt: number };

  const activeDocs = Number(stats.active_indexed_policies || 0);
  const ollamaReady = ollama.status === 'ready';
  const vectorReady = vectorStore.status === 'ready';

  let overall = 'operational';
  let summary = 'Local RAG AI engine is fully operational.';
  if (!ollamaReady) {
    overall = 'degraded';
    summary = String(ollama.detail || 'Local Ollama service unavailable.');
  } else if (!vectorReady) {
    overall = 'error';
    summary = String(vectorStore.detail || 'Vector store unavailable.');
  } else if (activeDocs === 0) {
    overall = 'standby';
    summary = 'AI engine is ready, awaiting HR to upload and approve policy PDFs.';
  }

  if (!isHr) {
    res.json({
      status: overall,
      summary,
      llm_ready: ollamaReady,
      knowledge_base_ready: vectorReady && activeDocs > 0,
      active_policies_available: activeDocs,
    });
    return;
  }

  res.json({
    status: overall,
    summary,
    local_only: true,
    paid_apis_enabled: false,
    ollama,
    embeddings: {
      status: 'ready',
      model: cfg.embedding_model,
      loaded_in_memory: true,
      device: 'cpu',
      detail: `Local embedding model '${cfg.embedding_model}' configured.`,
    },
    vector_store: vectorStore,
    sqlite_knowledge_base: {
      total_policies: Number(stats.total_policies || 0),
      active_indexed_policies: activeDocs,
      failed_policies: Number(stats.failed_policies || 0),
      active_indexed_chunks: Number(activeChunksRow.cnt || 0),
    },
    ram_optimization: {
      target_profile: 'Windows 11 (8 GB RAM)',
      configured_model: cfg.ollama_model,
      embedding_model: cfg.embedding_model,
      num_ctx: Number(process.env.OLLAMA_NUM_CTX || 2048),
      max_output_tokens: Number(process.env.OLLAMA_MAX_TOKENS || 512),
      keep_alive: process.env.OLLAMA_KEEP_ALIVE || '5m',
    },
  });
});

app.get('/api/ai/knowledge-base/status', requireHrAdmin, (_req, res) => {
  syncActiveKnowledgeBase(db, CHROMA_DIR);
  const cfg = getRuntimeAiSettings(db);
  const vectorStore = checkVectorStoreHealth(CHROMA_DIR);
  const policies = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_policies,
        COALESCE(SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END), 0) AS active_policies,
        COALESCE(SUM(CASE WHEN is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_policies,
        COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_policies,
        COALESCE(SUM(CASE WHEN processing_status IN ('uploaded', 'processing', 'extracting_text', 'generating_embeddings', 'indexing') THEN 1 ELSE 0 END), 0) AS processing_policies
      FROM policies
      `
    )
    .get();
  const versions = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_versions,
        COALESCE(SUM(CASE WHEN status = 'active' AND approval_status = 'approved' THEN 1 ELSE 0 END), 0) AS active_approved_versions,
        COALESCE(SUM(CASE WHEN status = 'archived' THEN 1 ELSE 0 END), 0) AS archived_versions,
        COALESCE(SUM(CASE WHEN approval_status = 'pending_approval' THEN 1 ELSE 0 END), 0) AS pending_approval_versions,
        COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_versions
      FROM policy_versions
      `
    )
    .get();
  const chunks = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_chunks,
        COALESCE(SUM(CASE WHEN is_active_version = 1 THEN 1 ELSE 0 END), 0) AS active_chunks
      FROM policy_chunks
      `
    )
    .get();
  const latestRun = db
    .prepare('SELECT status, detail, completed_at, started_at FROM indexing_runs ORDER BY id DESC LIMIT 1')
    .get();

  res.json({
    policies,
    versions,
    chunks,
    vector_store: vectorStore,
    models: cfg,
    latest_indexing_run: latestRun || null,
    persistent_storage: {
      sqlite_db: 'storage/database/policymind.db',
      vector_db: 'storage/vector_db',
      pdf_archive: 'storage/uploads/policies',
    },
  });
});

app.get('/api/ai/indexing-status', requireHrAdmin, (req, res) => {
  const rawId = req.query.policy_id;
  const policyId = rawId !== undefined && rawId !== '' ? Number(rawId) : null;
  const baseSql = `
    SELECT
      p.id AS policy_id,
      p.policy_code,
      p.title,
      p.current_version,
      p.status,
      p.is_indexed,
      p.page_count,
      p.chunk_count,
      p.processing_status,
      p.processing_progress,
      p.processing_error,
      p.indexed_at,
      p.file_hash,
      (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id) AS version_count,
      (SELECT COUNT(1) FROM policy_versions pv WHERE pv.policy_id = p.id AND pv.approval_status = 'pending_approval') AS pending_versions
    FROM policies p
    ${policyId && Number.isInteger(policyId) && policyId > 0 ? 'WHERE p.id = ?' : ''}
    ORDER BY p.updated_at DESC, p.id DESC
  `;
  const rows =
    policyId && Number.isInteger(policyId) && policyId > 0
      ? db.prepare(baseSql).all(policyId)
      : db.prepare(baseSql).all();
  res.json({ documents: rows });
});

app.post('/api/ai/search', requireAuth, (req: AuthedRequest, res) => {
  const query = String(req.body?.query || '').trim();
  const topK = Math.min(12, Math.max(1, Number(req.body?.top_k || 5)));
  const policyId = req.body?.policy_id ? Number(req.body.policy_id) : null;

  if (query.length < 2 || query.length > 600) {
    res.status(400).json({ detail: 'Query must be between 2 and 600 characters.' });
    return;
  }

  const retrieval = retrieveAuthorizedPolicyChunks(db, CHROMA_DIR, toRagUser(req), query, topK, policyId);
  res.json({
    query,
    active_only: true,
    results_count: retrieval.chunks.length,
    results: stripInternalFieldsForEmployee(retrieval.chunks),
  });
});

app.post('/api/ai/sources', requireAuth, (req: AuthedRequest, res) => {
  const query = String(req.body?.query || '').trim();
  const topK = Math.min(12, Math.max(1, Number(req.body?.top_k || 4)));
  const policyId = req.body?.policy_id ? Number(req.body.policy_id) : null;

  if (query.length < 2 || query.length > 600) {
    res.status(400).json({ detail: 'Query must be between 2 and 600 characters.' });
    return;
  }

  const retrieval = retrieveAuthorizedPolicyChunks(db, CHROMA_DIR, toRagUser(req), query, topK, policyId);
  const citations = buildVerifiedCitations(retrieval.chunks, topK);
  res.json({
    query,
    active_only: true,
    sources_count: citations.length,
    sources: citations,
  });
});

app.post('/api/ai/ask', requireAuth, async (req: AuthedRequest, res) => {
  const question = String(req.body?.question || '').trim();
  const conversationId = req.body?.conversation_id ? String(req.body.conversation_id) : undefined;
  const policyId = req.body?.policy_id ? Number(req.body.policy_id) : null;
  const topK = Math.min(10, Math.max(1, Number(req.body?.top_k || process.env.RAG_TOP_K || 5)));

  if (question.length < 2 || question.length > 1000) {
    res.status(400).json({
      success: false,
      answer: 'Question must be between 2 and 1000 characters.',
      sources: [],
      citations: [],
      detail: 'Question must be between 2 and 1000 characters.',
    });
    return;
  }

  try {
    const user = toRagUser(req);
    const cfg = getRuntimeAiSettings(db);
    syncActiveKnowledgeBase(db, CHROMA_DIR);
    const conv = createOrGetConversation(db, user.id, conversationId, question);
    const { rewrittenQuery, usedFollowupContext } = contextualizeFollowupQuestion(question, conv.history);

    const activeKbRow = db
      .prepare(
        `
        SELECT COUNT(1) AS cnt
        FROM policies
        WHERE status = 'active'
          AND is_indexed = 1
          AND processing_status = 'ready'
          AND chunk_count > 0
        `
      )
      .get() as { cnt: number } | undefined;

    if (!activeKbRow || Number(activeKbRow.cnt || 0) === 0) {
      appendConversationTurnAndLogQuestion(db, {
        conversationId: conv.id,
        user,
        question,
        rewrittenQuery,
        answer: FALLBACK_KB_NOT_READY,
        citations: [],
        grounded: false,
        modelUsed: null,
      });
      res.json({
        success: true,
        conversation_id: conv.id,
        question,
        rewritten_query: usedFollowupContext ? rewrittenQuery : null,
        used_followup_context: usedFollowupContext,
        answer: FALLBACK_KB_NOT_READY,
        formatted_response: FALLBACK_KB_NOT_READY,
        grounded: false,
        sources: [],
        citations: [],
        model_used: null,
        active_only: true,
      });
      return;
    }

    const retrieval = retrieveAuthorizedPolicyChunks(db, CHROMA_DIR, user, rewrittenQuery, topK, policyId);

    if (retrieval.chunks.length === 0) {
      appendConversationTurnAndLogQuestion(db, {
        conversationId: conv.id,
        user,
        question,
        rewrittenQuery,
        answer: FALLBACK_NO_INFO,
        citations: [],
        grounded: false,
        modelUsed: null,
      });
      res.json({
        success: true,
        conversation_id: conv.id,
        question,
        rewritten_query: usedFollowupContext ? rewrittenQuery : null,
        used_followup_context: usedFollowupContext,
        answer: FALLBACK_NO_INFO,
        formatted_response: FALLBACK_NO_INFO,
        grounded: false,
        sources: [],
        citations: [],
        model_used: null,
        active_only: true,
      });
      return;
    }

    const messages = buildRagMessages(
      question,
      retrieval.chunks,
      conv.history,
      usedFollowupContext ? rewrittenQuery : undefined
    );

    let finalAnswer = '';
    let citations = buildVerifiedCitations(retrieval.chunks, 4);
    let grounded = false;
    let modelUsed: string | null = null;

    try {
      const llm = await generateOllamaChat(messages, cfg.ollama_model, cfg.ollama_base_url);
      const safeContent = extractTextFromUnknown(llm.content);
      const fallback = !safeContent || isFallbackAnswer(safeContent);
      finalAnswer = fallback ? FALLBACK_NO_INFO : safeContent;
      citations = fallback ? [] : buildVerifiedCitations(retrieval.chunks, 4);
      grounded = !fallback;
      modelUsed = llm.model;
    } catch (ollamaErr) {
      // Log technical Ollama details to backend console and fall back cleanly to strictly-grounded
      // extractive RAG synthesis over the retrieved PDF chunks (zero fabricated answers).
      console.warn(
        '[PolicyMind AI] Local Ollama unavailable; using grounded extractive policy synthesis:',
        ollamaErr instanceof OllamaEngineError
          ? `${ollamaErr.code}: ${ollamaErr.message}`
          : String(ollamaErr)
      );
      const extractive = synthesizeExtractiveAnswerFromChunks(question, retrieval.chunks);
      finalAnswer = extractive.answer;
      citations = extractive.citations;
      grounded = extractive.grounded;
      modelUsed = grounded ? 'local-extractive-rag' : null;
    }

    const safeAnswer = extractTextFromUnknown(finalAnswer) || FALLBACK_NO_INFO;
    const formatted = grounded ? formatGroundedResponse(safeAnswer, citations) : safeAnswer;

    appendConversationTurnAndLogQuestion(db, {
      conversationId: conv.id,
      user,
      question,
      rewrittenQuery,
      answer: safeAnswer,
      citations,
      grounded,
      modelUsed,
    });

    res.json({
      success: true,
      conversation_id: conv.id,
      question,
      rewritten_query: usedFollowupContext ? rewrittenQuery : null,
      used_followup_context: usedFollowupContext,
      answer: safeAnswer,
      formatted_response: formatted,
      grounded,
      sources: citations,
      citations,
      model_used: modelUsed,
      active_only: true,
    });
  } catch (err) {
    console.error('[PolicyMind AI] Unexpected error in POST /api/ai/ask:', err);
    const errorMessage = 'Unable to process your policy question right now. Please try again or contact HR.';
    res.status(500).json({
      success: false,
      answer: errorMessage,
      sources: [],
      citations: [],
      detail: errorMessage,
    });
  }
});

app.get('/api/ai/conversations', requireAuth, (req: AuthedRequest, res) => {
  const limit = Math.min(50, Math.max(1, Number(req.query.limit || 20)));
  const rows = db
    .prepare(
      `
      SELECT
        c.id,
        c.title,
        c.created_at,
        c.updated_at,
        (SELECT COUNT(1) FROM ai_messages m WHERE m.conversation_id = c.id) AS message_count
      FROM ai_conversations c
      WHERE c.user_id = ?
      ORDER BY c.updated_at DESC
      LIMIT ?
      `
    )
    .all(req.user!.id, limit);
  res.json({ conversations: rows });
});

app.get('/api/ai/conversations/:conversationId', requireAuth, (req: AuthedRequest, res) => {
  const convId = String(req.params.conversationId || '').trim();
  const conv = db
    .prepare('SELECT id, title, created_at, updated_at FROM ai_conversations WHERE id = ? AND user_id = ?')
    .get(convId, req.user!.id);
  if (!conv) {
    res.status(404).json({ detail: 'Conversation not found.' });
    return;
  }
  const rows = db
    .prepare(
      `
      SELECT id, role, content, rewritten_query, citations_json, grounded, model_used, created_at
      FROM ai_messages
      WHERE conversation_id = ? AND user_id = ?
      ORDER BY id ASC
      `
    )
    .all(convId, req.user!.id) as Array<Record<string, unknown>>;

  const messages = rows.map((r) => {
    let parsedCitations: unknown[] = [];
    if (r.citations_json) {
      try {
        const parsed = JSON.parse(String(r.citations_json));
        parsedCitations = Array.isArray(parsed) ? parsed : [];
      } catch {
        parsedCitations = [];
      }
    }
    return {
      id: r.id,
      role: r.role,
      content: extractTextFromUnknown(r.content),
      rewritten_query: r.rewritten_query,
      sources: parsedCitations,
      citations: parsedCitations,
      grounded: Boolean(r.grounded),
      model_used: r.model_used,
      created_at: r.created_at,
    };
  });
  res.json({ success: true, conversation: conv, messages });
});

app.delete('/api/ai/conversations/:conversationId', requireAuth, (req: AuthedRequest, res) => {
  const convId = String(req.params.conversationId || '').trim();
  const result = db
    .prepare('DELETE FROM ai_conversations WHERE id = ? AND user_id = ?')
    .run(convId, req.user!.id);
  if (result.changes === 0) {
    res.status(404).json({ detail: 'Conversation not found.' });
    return;
  }
  res.json({ message: 'Conversation deleted.' });
});

app.get('/api/ai/hr/diagnostics', requireHrAdmin, async (_req, res) => {
  const cfg = getRuntimeAiSettings(db);
  const ollama = await checkOllamaHealth(cfg.ollama_model, cfg.ollama_base_url);
  const vectorStore = checkVectorStoreHealth(CHROMA_DIR);
  const failedDocs = db
    .prepare(
      `
      SELECT pv.id AS version_id, pv.policy_id, p.policy_code, p.title, pv.version,
             pv.file_name, pv.processing_status, pv.processing_error, pv.created_at
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.processing_status = 'failed'
      ORDER BY pv.id DESC
      LIMIT 20
      `
    )
    .all();
  const recentRuns = db
    .prepare(
      `
      SELECT id, policy_id, version_id, status, documents_indexed, chunks_indexed,
             detail, started_at, completed_at
      FROM indexing_runs
      ORDER BY id DESC
      LIMIT 15
      `
    )
    .all();
  const qaStats = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_questions,
        COALESCE(SUM(CASE WHEN answer_status = 'answered' THEN 1 ELSE 0 END), 0) AS answered,
        COALESCE(SUM(CASE WHEN answer_status = 'unanswered' THEN 1 ELSE 0 END), 0) AS unanswered
      FROM employee_questions
      `
    )
    .get();
  const activeChunksRow = db
    .prepare('SELECT COUNT(1) AS cnt FROM policy_chunks WHERE is_active_version = 1')
    .get() as { cnt: number };
  const policyTotals = db
    .prepare(
      `
      SELECT
        COUNT(1) AS total_policies,
        COALESCE(SUM(CASE WHEN status = 'active' AND is_indexed = 1 THEN 1 ELSE 0 END), 0) AS active_indexed_policies,
        COALESCE(SUM(CASE WHEN processing_status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_policies
      FROM policies
      `
    )
    .get() as { total_policies: number; active_indexed_policies: number; failed_policies: number };

  const alerts: Array<Record<string, string>> = [];
  if (ollama.status !== 'ready') {
    alerts.push({
      severity: 'error',
      code: String(ollama.error_code || 'OLLAMA_UNAVAILABLE'),
      title: 'Local Ollama LLM Unavailable',
      message: String(ollama.detail || ''),
      remediation: String(ollama.remediation || ''),
    });
  }
  if (vectorStore.status !== 'ready') {
    alerts.push({
      severity: 'error',
      code: String(vectorStore.error_code || 'CHROMADB_UNAVAILABLE'),
      title: 'Vector Store Error',
      message: String(vectorStore.detail || ''),
      remediation: 'Verify write permissions on storage/vector_db/.',
    });
  }
  if (failedDocs.length > 0) {
    alerts.push({
      severity: 'warning',
      code: 'FAILED_POLICY_DOCUMENTS',
      title: `${failedDocs.length} Policy Document(s) Failed Indexing`,
      message: 'Review empty, scanned-only, or corrupted PDFs in Policy Management / Version History.',
      remediation: 'Upload searchable text-based PDFs and retry indexing.',
    });
  }

  res.json({
    health: {
      status: ollama.status === 'ready' && vectorStore.status === 'ready' ? 'operational' : 'degraded',
      local_only: true,
      paid_apis_enabled: false,
      ollama,
      embeddings: {
        status: 'ready',
        model: cfg.embedding_model,
        device: 'cpu',
      },
      vector_store: vectorStore,
      sqlite_knowledge_base: {
        total_policies: Number(policyTotals.total_policies || 0),
        active_indexed_policies: Number(policyTotals.active_indexed_policies || 0),
        failed_policies: Number(policyTotals.failed_policies || 0),
        active_indexed_chunks: Number(activeChunksRow.cnt || 0),
      },
    },
    question_metrics: qaStats,
    failed_documents: failedDocs,
    recent_indexing_runs: recentRuns,
    alerts,
  });
});

app.post('/api/ai/hr/historical-search', requireHrAdmin, (req, res) => {
  const query = String(req.body?.query || '').trim();
  const policyId = req.body?.policy_id ? Number(req.body.policy_id) : null;
  const versionId = req.body?.version_id ? Number(req.body.version_id) : null;
  const includeArchived = req.body?.include_archived !== false;
  const topK = Math.min(20, Math.max(1, Number(req.body?.top_k || 8)));

  if (query.length < 2 || query.length > 600) {
    res.status(400).json({ detail: 'Query must be between 2 and 600 characters.' });
    return;
  }

  const hits = retrieveHrHistoricalChunks(db, CHROMA_DIR, query, {
    policyId,
    versionId,
    includeArchived,
    topK,
  });

  res.json({
    query,
    include_archived: includeArchived,
    results_count: hits.length,
    results: hits,
  });
});

app.get('/api/hr/knowledge-base', requireHrAdmin, (_req, res) => {
  const summary = computeKbStatus();
  const runs = db
    .prepare(
      `
      SELECT id, status, documents_indexed, chunks_indexed, detail, started_at, completed_at
      FROM indexing_runs
      ORDER BY id DESC
      LIMIT 25
      `
    )
    .all();
  res.json({ summary, runs });
});

app.get('/api/hr/questions', requireHrAdmin, (req, res) => {
  const statusFilter = String(req.query.status || 'all');
  const search = String(req.query.search || '').trim();
  const conditions: string[] = [];
  const params: Array<string> = [];

  if (['answered', 'unanswered', 'needs_review'].includes(statusFilter)) {
    conditions.push('answer_status = ?');
    params.push(statusFilter);
  }
  if (search) {
    const like = `%${search}%`;
    conditions.push('(employee_company_id LIKE ? OR question_text LIKE ? OR category LIKE ?)');
    params.push(like, like, like);
  }

  const whereSql = conditions.length > 0 ? `WHERE ${conditions.join(' AND ')}` : '';
  const rows = db
    .prepare(
      `
      SELECT
        id,
        employee_company_id,
        question_text,
        category,
        answer_text,
        answer_status,
        answered_by_source,
        asked_at,
        answered_at
      FROM employee_questions
      ${whereSql}
      ORDER BY asked_at DESC, id DESC
      LIMIT 100
      `
    )
    .all(...params);

  res.json({ questions: rows });
});

app.patch('/api/hr/questions/:questionId/answer', requireHrAdmin, (req: AuthedRequest, res) => {
  const questionId = Number(req.params.questionId);
  const answerText = String(req.body?.answer_text || '').trim();
  if (!Number.isInteger(questionId) || questionId <= 0) {
    res.status(400).json({ detail: 'Invalid question ID.' });
    return;
  }
  if (answerText.length < 3 || answerText.length > 4000) {
    res.status(400).json({ detail: 'Answer must be between 3 and 4000 characters.' });
    return;
  }

  const existing = db
    .prepare('SELECT id FROM employee_questions WHERE id = ?')
    .get(questionId);
  if (!existing) {
    res.status(404).json({ detail: 'Question not found.' });
    return;
  }

  const nowIso = isoUtc();
  db.prepare(
    `
    UPDATE employee_questions
    SET answer_text = ?, answer_status = 'answered', answered_by_source = ?, answered_at = ?
    WHERE id = ?
    `
  ).run(answerText, `HR (${req.user!.company_id})`, nowIso, questionId);

  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(req.user!.company_id, 'question_answered', clientIp(req), `Answered employee question #${questionId}`);

  res.json({ message: 'Official HR response saved.' });
});

app.get('/api/hr/analytics', requireHrAdmin, (req, res) => {
  const rawDays = Number(req.query.days || 14);
  const days = Math.min(30, Math.max(7, Number.isFinite(rawDays) ? Math.floor(rawDays) : 14));
  res.json(computeAnalytics(days));
});

app.get('/api/hr/activity-logs', requireHrAdmin, (req, res) => {
  const search = String(req.query.search || '').trim();
  const rawLimit = Number(req.query.limit || 50);
  const limit = Math.min(200, Math.max(10, Number.isFinite(rawLimit) ? Math.floor(rawLimit) : 50));

  const params: Array<string | number> = [];
  let whereSql = '';
  if (search) {
    const like = `%${search}%`;
    whereSql =
      "WHERE COALESCE(company_id, '') LIKE ? OR event_type LIKE ? OR COALESCE(detail, '') LIKE ?";
    params.push(like, like, like);
  }
  params.push(limit);

  const rows = db
    .prepare(
      `
      SELECT id, company_id, event_type, ip_address, detail, created_at
      FROM auth_audit_logs
      ${whereSql}
      ORDER BY id DESC
      LIMIT ?
      `
    )
    .all(...params);

  res.json({ logs: rows });
});

app.get('/api/hr/notifications', requireHrAdmin, (_req, res) => {
  const items: Array<Record<string, unknown>> = [];

  const pendingVersions = db
    .prepare(
      `
      SELECT pv.id, p.title, pv.version, pv.processing_status, pv.created_at
      FROM policy_versions pv
      INNER JOIN policies p ON p.id = pv.policy_id
      WHERE pv.approval_status = 'pending_approval'
      ORDER BY pv.id DESC
      LIMIT 10
      `
    )
    .all() as Array<{
    id: number;
    title: string;
    version: string;
    processing_status: string;
    created_at: string;
  }>;

  for (const row of pendingVersions) {
    items.push({
      id: `version-${row.id}`,
      kind: 'policy_approval',
      title: `Policy revision v${row.version} of "${row.title}" is ${row.processing_status === 'ready' ? 'ready for HR approval' : row.processing_status}`,
      created_at: row.created_at,
      target_section: 'versions',
    });
  }

  const unanswered = db
    .prepare(
      `
      SELECT id, employee_company_id, question_text, asked_at
      FROM employee_questions
      WHERE answer_status = 'unanswered'
      ORDER BY id DESC
      LIMIT 10
      `
    )
    .all() as Array<{ id: number; employee_company_id: string; question_text: string; asked_at: string }>;

  for (const row of unanswered) {
    items.push({
      id: `question-${row.id}`,
      kind: 'unanswered_question',
      title: `Unanswered question from ${row.employee_company_id}: ${row.question_text.slice(0, 72)}`,
      created_at: row.asked_at,
      target_section: 'questions',
    });
  }

  res.json({ count: items.length, items });
});

app.get('/api/hr/settings', requireHrAdmin, (_req, res) => {
  const rows = db
    .prepare('SELECT setting_key, setting_value FROM organization_settings')
    .all() as Array<{ setting_key: string; setting_value: string }>;
  const map = new Map(rows.map((r) => [r.setting_key, r.setting_value]));

  res.json({
    settings: {
      organization_name: map.get('organization_name') || DEFAULT_ORG_SETTINGS.organization_name,
      ollama_model: map.get('ollama_model') || DEFAULT_ORG_SETTINGS.ollama_model,
      embedding_model: map.get('embedding_model') || DEFAULT_ORG_SETTINGS.embedding_model,
      citation_mode: map.get('citation_mode') || 'strict',
      session_timeout_hours: Number(map.get('session_timeout_hours') || SESSION_TTL_HOURS),
    },
  });
});

app.put('/api/hr/settings', requireHrAdmin, (req: AuthedRequest, res) => {
  const organization_name = String(req.body?.organization_name || '').trim();
  const ollama_model = String(req.body?.ollama_model || '').trim();
  const embedding_model = String(req.body?.embedding_model || '').trim();
  const citation_mode = String(req.body?.citation_mode || 'strict');
  const session_timeout_hours = Number(req.body?.session_timeout_hours || SESSION_TTL_HOURS);

  if (organization_name.length < 2 || organization_name.length > 100) {
    res.status(400).json({ detail: 'Organization name must be 2–100 characters.' });
    return;
  }
  if (ollama_model.length < 2 || ollama_model.length > 80) {
    res.status(400).json({ detail: 'Ollama model name must be 2–80 characters.' });
    return;
  }
  if (embedding_model.length < 2 || embedding_model.length > 80) {
    res.status(400).json({ detail: 'Embedding model name must be 2–80 characters.' });
    return;
  }
  if (citation_mode !== 'strict' && citation_mode !== 'balanced') {
    res.status(400).json({ detail: "Citation mode must be 'strict' or 'balanced'." });
    return;
  }
  if (!Number.isInteger(session_timeout_hours) || session_timeout_hours < 1 || session_timeout_hours > 72) {
    res.status(400).json({ detail: 'Session timeout must be between 1 and 72 hours.' });
    return;
  }

  const nowIso = isoUtc();
  const entries: Record<string, string> = {
    organization_name,
    ollama_model,
    embedding_model,
    citation_mode,
    session_timeout_hours: String(session_timeout_hours),
  };

  const upsert = db.prepare(
    `
    INSERT INTO organization_settings (setting_key, setting_value, updated_at, updated_by_user_id)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(setting_key) DO UPDATE SET
      setting_value = excluded.setting_value,
      updated_at = excluded.updated_at,
      updated_by_user_id = excluded.updated_by_user_id
    `
  );
  for (const [k, v] of Object.entries(entries)) {
    upsert.run(k, v, nowIso, req.user!.id);
  }

  db.prepare(
    'INSERT INTO auth_audit_logs (company_id, event_type, ip_address, detail) VALUES (?, ?, ?, ?)'
  ).run(
    req.user!.company_id,
    'settings_updated',
    clientIp(req),
    `Updated organization settings (${organization_name})`
  );

  res.json({ message: 'Organization settings saved successfully.', settings: entries });
});

// ============================================================================
// Role-Guarded HTML5 Page Routes
// ============================================================================

app.get(['/', '/login'], (_req, res) => {
  res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
  res.sendFile(path.join(FRONTEND_DIR, 'pages', 'login.html'));
});

app.get('/hr-dashboard', (req, res) => {
  const user = getOptionalUser(req);
  if (!user) {
    res.redirect(302, '/');
    return;
  }
  if (user.role !== 'hr_admin') {
    res.redirect(302, '/employee-dashboard');
    return;
  }
  res.sendFile(path.join(FRONTEND_DIR, 'pages', 'hr-dashboard.html'));
});

app.get(['/employee-dashboard', '/employee-chat'], (req, res) => {
  const user = getOptionalUser(req);
  if (!user) {
    res.redirect(302, '/');
    return;
  }
  res.sendFile(path.join(FRONTEND_DIR, 'pages', 'employee-dashboard.html'));
});

syncActiveKnowledgeBase(db, CHROMA_DIR);

app.listen(PORT, '0.0.0.0', () => {
  console.log(`PolicyMind AI listening on http://0.0.0.0:${PORT}`);
});
