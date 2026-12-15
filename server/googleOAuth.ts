/**
 * PolicyMind AI — Role-Based Username Rules & Google OAuth 2.0 / OIDC Helpers
 *
 * Security guarantees:
 * - Role-based username suffixes (`.hr` for HR Admin, `.employee` for Employee)
 *   are enforced on account creation, update, and login.
 * - Google OAuth 2.0 / OpenID Connect uses server-side code exchange + PKCE +
 *   browser-bound single-use state/nonce CSRF verification.
 * - Google Sign-In NEVER auto-registers accounts or escalates roles. Only
 *   pre-registered, active SQLite accounts whose role matches the requested
 *   login portal are granted a session.
 */

import crypto from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';

export type UserRole = 'hr_admin' | 'employee';

export const OAUTH_STATE_COOKIE_NAME = 'oauth_state_nonce';
const OAUTH_STATE_TTL_MS = 10 * 60 * 1000;
const OAUTH_STATE_MAX_ENTRIES = 1000;

const GOOGLE_AUTH_ENDPOINT = 'https://accounts.google.com/o/oauth2/v2/auth';
const GOOGLE_TOKEN_ENDPOINT = 'https://oauth2.googleapis.com/token';
const GOOGLE_TOKENINFO_ENDPOINT = 'https://oauth2.googleapis.com/tokeninfo';
const GOOGLE_USERINFO_ENDPOINT = 'https://openidconnect.googleapis.com/v1/userinfo';
const VALID_GOOGLE_ISSUERS = new Set(['https://accounts.google.com', 'accounts.google.com']);

const ROLE_SUFFIX_MAP: Record<UserRole, string> = {
  hr_admin: '.hr',
  employee: '.employee',
};

const OPPOSITE_SUFFIX_MAP: Record<UserRole, string> = {
  hr_admin: '.employee',
  employee: '.hr',
};

const BASE_SLUG_PATTERN = /^[a-z0-9][a-z0-9._-]{0,29}$/;

export interface OAuthStateRecord {
  nonceHash: string;
  loginType: UserRole;
  rememberMe: boolean;
  codeVerifier: string;
  expiresAt: number;
}

const globalForOAuth = globalThis as typeof globalThis & {
  __policymindOAuthStates?: Map<string, OAuthStateRecord>;
};

const oauthStateStore =
  globalForOAuth.__policymindOAuthStates ?? new Map<string, OAuthStateRecord>();
globalForOAuth.__policymindOAuthStates = oauthStateStore;

function sha256Hex(value: string): string {
  return crypto.createHash('sha256').update(value, 'utf8').digest('hex');
}

function sha256Base64Url(value: string): string {
  return crypto.createHash('sha256').update(value, 'utf8').digest('base64url');
}

function purgeExpiredStates(): void {
  const now = Date.now();
  for (const [key, entry] of oauthStateStore.entries()) {
    if (entry.expiresAt <= now) {
      oauthStateStore.delete(key);
    }
  }
}

export function getAppUrl(): string {
  const configured = String(process.env.APP_URL || '').trim().replace(/\/+$/, '');
  if (configured) return configured;
  const port = Number(process.env.PORT || 3000);
  return `http://localhost:${port}`;
}

export function getGoogleRedirectUri(): string {
  return `${getAppUrl()}/auth/callback`;
}

export function getGoogleOAuthConfig(): {
  clientId: string;
  clientSecret: string;
  redirectUri: string;
  configured: boolean;
} {
  const clientId = String(process.env.GOOGLE_CLIENT_ID || '').trim();
  const clientSecret = String(process.env.GOOGLE_CLIENT_SECRET || '').trim();
  const redirectUri = getGoogleRedirectUri();
  return {
    clientId,
    clientSecret,
    redirectUri,
    configured: Boolean(clientId && clientSecret),
  };
}

export function normalizeRoleLoginType(raw: unknown): UserRole | '' {
  const value = String(raw || '')
    .trim()
    .toLowerCase();
  if (value === 'hr' || value === 'admin' || value === 'hr_admin') {
    return 'hr_admin';
  }
  if (value === 'employee' || value === 'staff') {
    return 'employee';
  }
  return '';
}

export function extractUsernameBaseSlug(value: string): string {
  return String(value || '')
    .trim()
    .replace(/^@+/, '')
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '.')
    .replace(/\.{2,}/g, '.')
    .replace(/^[._-]+|[._-]+$/g, '')
    .slice(0, 30);
}

/**
 * Automatically derives a role-based username (`name.hr` or `name.employee`)
 * from a person's full name.
 */
export function deriveRoleUsername(fullName: string, role: UserRole): string {
  const suffix = ROLE_SUFFIX_MAP[role];
  let base = extractUsernameBaseSlug(fullName);
  if (base.endsWith('.hr')) base = base.slice(0, -3).replace(/[._-]+$/, '');
  if (base.endsWith('.employee')) base = base.slice(0, -9).replace(/[._-]+$/, '');
  if (!base || base.length < 2) {
    base = role === 'hr_admin' ? 'hr.admin' : 'employee';
  }
  return `${base.slice(0, 30)}${suffix}`;
}

/**
 * Validates and normalizes a department name.
 * Department names are non-unique and may be shared by any number of employees.
 */
export function validateDepartment(value: unknown): string {
  const cleaned = String(value || '')
    .trim()
    .replace(/\s+/g, ' ');
  if (cleaned.length < 2 || cleaned.length > 60) {
    throw new Error('Department must be between 2 and 60 characters (for example, CSE, ECE, IT, Engineering).');
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9 &/.,_-]{1,59}$/.test(cleaned)) {
    throw new Error(
      'Department may contain letters, numbers, spaces, &, /, hyphens, underscores, or periods.'
    );
  }
  return cleaned;
}

/**
 * Generates a guaranteed-unique employee username in SQLite:
 *   Mahesh       -> mahesh.employee
 *   Ravi         -> ravi.employee
 *   Kiran Kumar  -> kiran.kumar.employee
 *   2nd Mahesh   -> mahesh2.employee
 *   3rd Mahesh   -> mahesh3.employee
 */
export function generateUniqueEmployeeUsername(db: DatabaseSync, fullName: string): string {
  let base = extractUsernameBaseSlug(fullName);
  if (base.endsWith('.hr')) base = base.slice(0, -3).replace(/[._-]+$/, '');
  if (base.endsWith('.employee')) base = base.slice(0, -9).replace(/[._-]+$/, '');
  if (!base || base.length < 2) {
    base = 'employee';
  }
  base = base.slice(0, 26);

  const checkStmt = db.prepare(
    `
    SELECT id FROM users
    WHERE LOWER(COALESCE(username, '')) = LOWER(?)
       OR LOWER(COALESCE(login_name, '')) = LOWER(?)
    LIMIT 1
    `
  );

  const firstCandidate = `${base}.employee`;
  if (!checkStmt.get(firstCandidate, firstCandidate)) {
    return firstCandidate;
  }

  for (let n = 2; n <= 9999; n += 1) {
    const candidate = `${base}${n}.employee`;
    if (!checkStmt.get(candidate, candidate)) {
      return candidate;
    }
  }

  const randomSuffix = crypto.randomBytes(3).toString('hex');
  return `${base.slice(0, 20)}${randomSuffix}.employee`;
}

/**
 * Normalizes and validates a role-based username for account creation or update.
 * - Auto-appends `.hr` (for `hr_admin`) or `.employee` (for `employee`) when omitted.
 * - Rejects mismatched role suffixes (e.g. `.employee` on an HR account or `.hr` on an Employee account).
 */
export function formatAndValidateRoleUsername(
  rawUsername: unknown,
  fullName: string,
  role: UserRole
): string {
  const expectedSuffix = ROLE_SUFFIX_MAP[role];
  const forbiddenSuffix = OPPOSITE_SUFFIX_MAP[role];
  const raw = String(rawUsername || '')
    .trim()
    .replace(/^@+/, '')
    .toLowerCase();

  if (!raw) {
    return deriveRoleUsername(fullName, role);
  }

  if (/\s/.test(raw)) {
    throw new Error(
      `Username cannot contain spaces. Use a format like 'name${expectedSuffix}'.`
    );
  }

  if (raw.endsWith(forbiddenSuffix)) {
    if (role === 'hr_admin') {
      throw new Error(
        "Invalid HR username suffix. HR Admin usernames must end with '.hr' (not '.employee')."
      );
    }
    throw new Error(
      "Invalid Employee username suffix. Employee usernames must end with '.employee' (not '.hr')."
    );
  }

  const baseRaw = raw.endsWith(expectedSuffix)
    ? raw.slice(0, -expectedSuffix.length)
    : raw;

  if (!baseRaw || baseRaw.length < 2 || !BASE_SLUG_PATTERN.test(baseRaw)) {
    throw new Error(
      `Username base must be 2–30 characters using lowercase letters, numbers, dots, hyphens, or underscores (e.g. mahesh${expectedSuffix}).`
    );
  }

  if (baseRaw.endsWith('.hr') || baseRaw.endsWith('.employee')) {
    throw new Error(
      `Username cannot contain nested role suffixes. Use a clean format like 'name${expectedSuffix}'.`
    );
  }

  return `${baseRaw}${expectedSuffix}`;
}

/**
 * Enforces role-suffix rules during username-only login.
 */
export function validateLoginUsernameSuffix(
  username: string,
  loginType: UserRole | ''
): { ok: true } | { ok: false; status: number; detail: string } {
  const cleaned = String(username || '').trim().toLowerCase();

  if (loginType === 'hr_admin') {
    if (cleaned.endsWith('.employee')) {
      return {
        ok: false,
        status: 403,
        detail:
          "Access denied. Employee usernames ('.employee') cannot use HR Login. Please switch to Employee Login.",
      };
    }
    if (!cleaned.endsWith('.hr')) {
      return {
        ok: false,
        status: 403,
        detail:
          "HR Login accepts only '.hr' usernames (for example, mahesh.hr). Please enter your registered HR username.",
      };
    }
    return { ok: true };
  }

  if (loginType === 'employee') {
    if (cleaned.endsWith('.hr')) {
      return {
        ok: false,
        status: 403,
        detail:
          "Access denied. HR usernames ('.hr') cannot use Employee Login. Please switch to HR Login.",
      };
    }
    if (!cleaned.endsWith('.employee')) {
      return {
        ok: false,
        status: 403,
        detail:
          "Employee Login accepts only '.employee' usernames (for example, ravi.employee). Please enter your registered employee username.",
      };
    }
    return { ok: true };
  }

  if (!cleaned.endsWith('.hr') && !cleaned.endsWith('.employee')) {
    return {
      ok: false,
      status: 400,
      detail:
        "Please enter a valid role-based username ending with '.hr' (HR) or '.employee' (Employee).",
    };
  }

  return { ok: true };
}

export function createOAuthState(
  loginType: UserRole,
  rememberMe: boolean
): { state: string; nonce: string; codeChallenge: string } {
  purgeExpiredStates();
  while (oauthStateStore.size >= OAUTH_STATE_MAX_ENTRIES) {
    const oldestKey = oauthStateStore.keys().next().value;
    if (!oldestKey) break;
    oauthStateStore.delete(oldestKey);
  }

  const state = crypto.randomBytes(24).toString('base64url');
  const nonce = crypto.randomBytes(24).toString('base64url');
  const codeVerifier = crypto.randomBytes(32).toString('base64url');
  const codeChallenge = sha256Base64Url(codeVerifier);

  oauthStateStore.set(state, {
    nonceHash: sha256Hex(nonce),
    loginType,
    rememberMe,
    codeVerifier,
    expiresAt: Date.now() + OAUTH_STATE_TTL_MS,
  });

  return { state, nonce, codeChallenge };
}

export function consumeOAuthState(
  incomingState: string,
  cookieNonce: string
): OAuthStateRecord | null {
  purgeExpiredStates();
  const stateKey = String(incomingState || '').trim();
  const nonceVal = String(cookieNonce || '').trim();
  if (!stateKey || !nonceVal) return null;

  const entry = oauthStateStore.get(stateKey);
  oauthStateStore.delete(stateKey);
  if (!entry || entry.expiresAt <= Date.now()) {
    return null;
  }

  const incomingHash = Buffer.from(sha256Hex(nonceVal), 'utf8');
  const expectedHash = Buffer.from(entry.nonceHash, 'utf8');
  if (incomingHash.length !== expectedHash.length) return null;
  if (!crypto.timingSafeEqual(incomingHash, expectedHash)) return null;

  return entry;
}

export function buildGoogleAuthorizeUrl(params: {
  clientId: string;
  redirectUri: string;
  state: string;
  codeChallenge: string;
}): string {
  const query = new URLSearchParams({
    client_id: params.clientId,
    redirect_uri: params.redirectUri,
    response_type: 'code',
    scope: 'openid email profile',
    access_type: 'online',
    prompt: 'select_account',
    state: params.state,
    code_challenge: params.codeChallenge,
    code_challenge_method: 'S256',
  });
  return `${GOOGLE_AUTH_ENDPOINT}?${query.toString()}`;
}

export interface VerifiedGoogleIdentity {
  email: string;
  sub: string;
  name: string;
}

export type FetchLike = (
  input: string | URL,
  init?: RequestInit
) => Promise<{ ok: boolean; status: number; json: () => Promise<unknown> }>;

/**
 * Exchanges an authorization code at Google's token endpoint and verifies
 * the returned identity (audience, issuer, and `email_verified === true`).
 */
export async function exchangeAndVerifyGoogleCode(params: {
  code: string;
  codeVerifier: string;
  clientId: string;
  clientSecret: string;
  redirectUri: string;
  fetchImpl?: FetchLike;
}): Promise<VerifiedGoogleIdentity> {
  const fetcher: FetchLike = params.fetchImpl ?? (globalThis.fetch as unknown as FetchLike);

  const tokenBody = new URLSearchParams({
    code: params.code,
    client_id: params.clientId,
    client_secret: params.clientSecret,
    redirect_uri: params.redirectUri,
    grant_type: 'authorization_code',
    code_verifier: params.codeVerifier,
  });

  const tokenRes = await fetcher(GOOGLE_TOKEN_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: tokenBody.toString(),
  });

  const tokenJson = (await tokenRes.json().catch(() => ({}))) as Record<string, unknown>;
  if (!tokenRes.ok || tokenJson.error) {
    throw new Error('Unable to verify your Google sign-in token. Please try again.');
  }

  const idToken = typeof tokenJson.id_token === 'string' ? tokenJson.id_token : '';
  const accessToken = typeof tokenJson.access_token === 'string' ? tokenJson.access_token : '';

  if (idToken) {
    const infoUrl = `${GOOGLE_TOKENINFO_ENDPOINT}?id_token=${encodeURIComponent(idToken)}`;
    const infoRes = await fetcher(infoUrl, { method: 'GET' });
    const claims = (await infoRes.json().catch(() => ({}))) as Record<string, unknown>;

    if (!infoRes.ok || claims.error || claims.error_description) {
      throw new Error('Google ID token verification failed. Please sign in again.');
    }

    const aud = String(claims.aud || '');
    const iss = String(claims.iss || '');
    const emailVerified = claims.email_verified === true || claims.email_verified === 'true';
    const email = String(claims.email || '')
      .trim()
      .toLowerCase();
    const sub = String(claims.sub || '').trim();
    const name = String(claims.name || '').trim();

    if (aud !== params.clientId) {
      throw new Error('Google token audience mismatch. Sign-in rejected.');
    }
    if (!VALID_GOOGLE_ISSUERS.has(iss)) {
      throw new Error('Invalid Google token issuer. Sign-in rejected.');
    }
    if (!email || !sub || !emailVerified) {
      throw new Error('Your Google account must have a verified email address to sign in.');
    }

    return { email, sub, name };
  }

  if (accessToken) {
    const userRes = await fetcher(GOOGLE_USERINFO_ENDPOINT, {
      method: 'GET',
      headers: { Authorization: `Bearer ${accessToken}` },
    });
    const profile = (await userRes.json().catch(() => ({}))) as Record<string, unknown>;
    const emailVerified = profile.email_verified === true || profile.email_verified === 'true';
    const email = String(profile.email || '')
      .trim()
      .toLowerCase();
    const sub = String(profile.sub || '').trim();
    const name = String(profile.name || '').trim();

    if (!userRes.ok || !email || !sub || !emailVerified) {
      throw new Error('Your Google account must have a verified email address to sign in.');
    }

    return { email, sub, name };
  }

  throw new Error('Google did not return a verifiable identity token.');
}

export interface MatchedGoogleUser {
  id: number;
  company_id: string;
  username: string;
  login_name: string;
  full_name: string;
  email: string;
  google_email: string;
  department: string;
  role: UserRole;
}

export type GoogleLoginResolution =
  | { ok: true; user: MatchedGoogleUser }
  | { ok: false; status: number; code: string; detail: string };

/**
 * Matches a verified Google identity against pre-registered SQLite accounts.
 * - NEVER auto-creates users.
 * - NEVER elevates roles based on the selected tab or Google profile.
 * - Enforces active account status, strict role matching, and unique google_sub binding.
 */
export function resolveGoogleAccountLogin(
  db: DatabaseSync,
  params: {
    identity: VerifiedGoogleIdentity;
    loginType: UserRole;
  }
): GoogleLoginResolution {
  const verifiedEmail = params.identity.email.trim().toLowerCase();
  const verifiedSub = params.identity.sub.trim();

  const row = db
    .prepare(
      `
      SELECT
        id, company_id,
        COALESCE(username, login_name, full_name) AS username,
        COALESCE(login_name, username, full_name) AS login_name,
        full_name, email, google_email, google_sub, department, role, is_active
      FROM users
      WHERE LOWER(COALESCE(google_email, '')) = LOWER(?)
         OR (
           LOWER(email) = LOWER(?)
           AND LOWER(email) NOT LIKE '%@policymind.local'
         )
      LIMIT 1
      `
    )
    .get(verifiedEmail, verifiedEmail) as Record<string, unknown> | undefined;

  if (!row) {
    return {
      ok: false,
      status: 403,
      code: 'GOOGLE_ACCOUNT_NOT_REGISTERED',
      detail: 'Your Google account is not registered. Please contact HR.',
    };
  }

  const userId = Number(row.id);

  if (Number(row.is_active) !== 1) {
    return {
      ok: false,
      status: 403,
      code: 'ACCOUNT_DISABLED',
      detail: 'This account has been deactivated. Contact HR for assistance.',
    };
  }

  const actualRole: UserRole = row.role === 'hr_admin' ? 'hr_admin' : 'employee';
  if (actualRole !== params.loginType) {
    if (params.loginType === 'hr_admin') {
      return {
        ok: false,
        status: 403,
        code: 'ROLE_MISMATCH',
        detail:
          'Access denied. This Google account belongs to an Employee and cannot use HR Login. Please switch to Employee Login.',
      };
    }
    return {
      ok: false,
      status: 403,
      code: 'ROLE_MISMATCH',
      detail:
        'Access denied. This Google account belongs to an HR Admin and cannot use Employee Login. Please switch to HR Login.',
    };
  }

  const existingSub = row.google_sub ? String(row.google_sub).trim() : '';
  if (existingSub && existingSub !== verifiedSub) {
    return {
      ok: false,
      status: 403,
      code: 'GOOGLE_SUB_MISMATCH',
      detail:
        'This Google account identity does not match the linked account record. Please contact HR.',
    };
  }

  const subConflict = db
    .prepare('SELECT id FROM users WHERE google_sub = ? AND id != ? LIMIT 1')
    .get(verifiedSub, userId);
  if (subConflict) {
    return {
      ok: false,
      status: 409,
      code: 'GOOGLE_SUB_CONFLICT',
      detail: 'This Google account is already linked to another user. Please contact HR.',
    };
  }

  // Persist verified google_email and google_sub link securely on the matched account
  if (!existingSub || String(row.google_email || '').toLowerCase() !== verifiedEmail) {
    db.prepare(
      `
      UPDATE users
      SET google_email = ?, google_sub = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
      WHERE id = ?
      `
    ).run(verifiedEmail, verifiedSub, userId);
  }

  return {
    ok: true,
    user: {
      id: userId,
      company_id: String(row.company_id),
      username: String(row.username),
      login_name: String(row.login_name),
      full_name: String(row.full_name),
      email: String(row.email),
      google_email: verifiedEmail,
      department: String(row.department),
      role: actualRole,
    },
  };
}

export function renderOAuthCallbackHtml(payload: {
  type: 'OAUTH_AUTH_SUCCESS' | 'OAUTH_AUTH_ERROR';
  redirect_url?: string;
  error?: string;
  user?: Record<string, unknown>;
}): string {
  const safeJson = JSON.stringify(payload).replace(/</g, '\\u003c');
  const isSuccess = payload.type === 'OAUTH_AUTH_SUCCESS';
  const titleText = isSuccess ? 'Sign-In Verified' : 'Sign-In Denied';
  const bodyText = isSuccess
    ? 'Authentication complete. Returning to PolicyMind AI...'
    : String(payload.error || 'Google sign-in could not be completed.');
  const escapedBody = bodyText
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>PolicyMind AI — ${titleText}</title>
    <style>
      body {
        margin: 0;
        min-height: 100vh;
        display: grid;
        place-items: center;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background: #0f5c45;
        color: #ffffff;
        padding: 24px;
      }
      .card {
        max-width: 420px;
        width: 100%;
        background: #ffffff;
        color: #102a21;
        border-radius: 16px;
        padding: 28px;
        box-shadow: 0 24px 48px rgba(4, 24, 18, 0.35);
        text-align: center;
      }
      .title {
        margin: 0 0 10px 0;
        font-size: 1.15rem;
        font-weight: 700;
        color: ${isSuccess ? '#0f5c45' : '#b42318'};
      }
      .msg {
        margin: 0;
        font-size: 0.92rem;
        line-height: 1.5;
        color: #425750;
      }
      .btn {
        margin-top: 18px;
        display: inline-block;
        padding: 10px 18px;
        border-radius: 8px;
        background: #f28c28;
        color: #ffffff;
        text-decoration: none;
        font-weight: 600;
        font-size: 0.88rem;
      }
    </style>
  </head>
  <body>
    <div class="card">
      <h1 class="title">${titleText}</h1>
      <p class="msg">${escapedBody}</p>
      ${
        isSuccess && payload.redirect_url
          ? `<a class="btn" href="${payload.redirect_url}">Continue to PolicyMind AI</a>`
          : `<a class="btn" href="/login">Return to Sign In</a>`
      }
    </div>
    <script>
      (function () {
        var payload = ${safeJson};
        try {
          if (window.opener && !window.opener.closed) {
            window.opener.postMessage(payload, window.location.origin);
            window.close();
            return;
          }
        } catch (_err) {
          // Cross-origin or opener unavailable; fall back to direct navigation
        }
        if (payload.type === 'OAUTH_AUTH_SUCCESS' && payload.redirect_url) {
          window.location.replace(payload.redirect_url);
        }
      })();
    </script>
  </body>
</html>`;
}
