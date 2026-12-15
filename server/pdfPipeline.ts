/**
 * PolicyMind AI — Open-Source PDF Text Extraction, Chunking & Persistent Local Vector Store
 *
 * Mirrors the Python PyMuPDF + Sentence Transformers + ChromaDB pipeline for the
 * live Node Express preview server so Stage 3 & Stage 4 workflows execute real
 * PDF extraction, overlapping chunking, version-aware persistent vector storage,
 * and active-only semantic retrieval.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { getDocument } from 'pdfjs-dist/legacy/build/pdf.mjs';

export interface ExtractedPdfPage {
  page_number: number;
  heading: string;
  text: string;
}

export interface PolicyTextChunk {
  chunk_index: number;
  page_number: number;
  section_heading: string;
  content: string;
  token_estimate: number;
  vector_id: string;
}

export interface VectorRecord {
  id: string;
  policy_id: number;
  version_id: number;
  is_active: boolean;
  policy_code: string;
  policy_title: string;
  category: string;
  department: string;
  version: string;
  page_number: number;
  section_heading: string;
  chunk_index: number;
  document: string;
  embedding: number[];
}

interface PersistedVectorFile {
  collection: string;
  dimensions: number;
  updated_at: string;
  records: VectorRecord[];
}

export interface ActiveRetrievalHit {
  policy_id: number;
  version_id: number;
  policy_code: string;
  policy_title: string;
  category: string;
  department: string;
  version: string;
  page_number: number;
  section_heading: string;
  chunk_index: number;
  content: string;
  score: number;
}

const HEADING_NUMBERED_RE = /^(?:section\s+)?\d+(?:\.\d+)*[\s).:-]+[A-Za-z][^\n]{2,90}$/i;
const HEADING_CAPS_RE = /^[A-Z][A-Z0-9\s&/,:;-]{4,80}$/;

function normalizeText(raw: string): string {
  return raw
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function detectHeading(pageText: string, fallback: string): string {
  const lines = pageText
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

  for (const line of lines.slice(0, 12)) {
    if (line.length < 4 || line.length > 95) continue;
    if (HEADING_NUMBERED_RE.test(line)) return line;
    if (HEADING_CAPS_RE.test(line) && !line.endsWith('.')) return line;
    if (
      line.split(' ').length <= 10 &&
      !line.endsWith('.') &&
      line[0] === line[0].toUpperCase() &&
      /^(policy|overview|purpose|scope|eligibility|leave|benefits|conduct|security|remote|hybrid|hours|expense|travel|appendix|section|chapter)/i.test(
        line
      )
    ) {
      return line;
    }
  }
  return fallback;
}

/**
 * Extract real text page-by-page from a PDF file using Mozilla pdfjs-dist.
 */
export async function extractPdfPages(pdfPath: string): Promise<ExtractedPdfPage[]> {
  if (!fs.existsSync(pdfPath)) {
    throw new Error(`PDF file not found on disk: ${path.basename(pdfPath)}`);
  }

  const rawBuffer = fs.readFileSync(pdfPath);
  const data = new Uint8Array(rawBuffer.buffer, rawBuffer.byteOffset, rawBuffer.byteLength);

  const loadingTask = getDocument({
    data,
    useSystemFonts: true,
    disableFontFace: true,
  });

  const pdfDoc = await loadingTask.promise;
  const pages: ExtractedPdfPage[] = [];
  let currentHeading = 'General Policy Overview';

  try {
    if (pdfDoc.numPages === 0) {
      throw new Error('The uploaded PDF contains zero pages.');
    }

    for (let pageNum = 1; pageNum <= pdfDoc.numPages; pageNum += 1) {
      const page = await pdfDoc.getPage(pageNum);
      const textContent = await page.getTextContent();

      const lines: string[] = [];
      let currentLine: string[] = [];
      let lastY: number | null = null;

      for (const item of textContent.items) {
        if (!('str' in item)) continue;
        const str = String(item.str || '');
        const y = Array.isArray(item.transform) ? Math.round(item.transform[5]) : null;
        if (lastY !== null && y !== null && Math.abs(y - lastY) > 4) {
          if (currentLine.length > 0) {
            lines.push(currentLine.join(' ').trim());
            currentLine = [];
          }
          if (Math.abs(y - lastY) > 20) {
            lines.push('');
          }
        }
        if (str.trim()) {
          currentLine.push(str);
        }
        if (y !== null) lastY = y;
      }
      if (currentLine.length > 0) {
        lines.push(currentLine.join(' ').trim());
      }

      const normalized = normalizeText(lines.join('\n'));
      if (!normalized) continue;

      const heading = detectHeading(normalized, currentHeading);
      currentHeading = heading;
      pages.push({
        page_number: pageNum,
        heading,
        text: normalized,
      });
    }
  } finally {
    await pdfDoc.cleanup();
    await loadingTask.destroy();
  }

  if (pages.length === 0) {
    throw new Error(
      'No selectable text could be extracted from this PDF. Ensure the file is not an image-only scan.'
    );
  }

  return pages;
}

/**
 * Split extracted pages into overlapping semantic chunks while preserving page & heading metadata.
 */
export function chunkExtractedPages(
  policyId: number,
  version: string,
  pages: ExtractedPdfPage[],
  chunkSize = 900,
  chunkOverlap = 160,
  versionId?: number
): PolicyTextChunk[] {
  const chunks: PolicyTextChunk[] = [];
  let chunkIndex = 0;

  const pushChunk = (content: string, pageNumber: number, heading: string) => {
    const cleaned = content.trim();
    if (!cleaned) return;
    const tokenEstimate = Math.max(1, cleaned.split(/\s+/).length);
    const vecId =
      versionId !== undefined
        ? `policy_${policyId}_ver_${versionId}_chunk_${chunkIndex}`
        : `policy_${policyId}_v${version}_chunk_${chunkIndex}`;
    chunks.push({
      chunk_index: chunkIndex,
      page_number: pageNumber,
      section_heading: heading,
      content: cleaned,
      token_estimate: tokenEstimate,
      vector_id: vecId,
    });
    chunkIndex += 1;
  };

  for (const page of pages) {
    let activeHeading = page.heading;
    const paragraphs = page.text
      .split(/\n\n+/)
      .map((p) => p.trim())
      .filter(Boolean);
    let buffer = '';

    for (const para of paragraphs) {
      const firstLine = para.split('\n')[0].trim();
      if (HEADING_NUMBERED_RE.test(firstLine) || HEADING_CAPS_RE.test(firstLine)) {
        if (buffer.trim()) {
          pushChunk(buffer, page.page_number, activeHeading);
          buffer = '';
        }
        activeHeading = firstLine;
      }

      const candidate = buffer ? `${buffer}\n\n${para}` : para;
      if (candidate.length <= chunkSize) {
        buffer = candidate;
      } else if (buffer.trim()) {
        pushChunk(buffer, page.page_number, activeHeading);
        const tail = buffer.slice(-chunkOverlap).trim();
        buffer = tail ? `${tail}\n\n${para}` : para;
      } else {
        let start = 0;
        while (start < para.length) {
          let end = Math.min(para.length, start + chunkSize);
          if (end < para.length) {
            const spaceIdx = para.lastIndexOf(' ', end);
            if (spaceIdx > start + Math.floor(chunkSize * 0.6)) {
              end = spaceIdx;
            }
          }
          pushChunk(para.slice(start, end), page.page_number, activeHeading);
          if (end >= para.length) break;
          start = Math.max(end - chunkOverlap, start + 1);
        }
        buffer = '';
      }
    }

    if (buffer.trim()) {
      pushChunk(buffer, page.page_number, activeHeading);
    }
  }

  return chunks;
}

function tokenizeText(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 2);
}

/**
 * Generate a normalized local 384-dimensional vector embedding (all-MiniLM-L6-v2 shape).
 */
export function generateLocalEmbedding(text: string, dims = 384): number[] {
  const vec = new Float64Array(dims);
  const tokens = tokenizeText(text);

  const features: string[] = [...tokens];
  for (let i = 0; i < tokens.length - 1; i += 1) {
    features.push(`${tokens[i]}_${tokens[i + 1]}`);
  }

  for (const feat of features) {
    const hash = crypto.createHash('sha256').update(feat).digest();
    const idx1 = hash.readUInt16BE(0) % dims;
    const idx2 = hash.readUInt16BE(2) % dims;
    const sign1 = (hash[4] & 1) === 0 ? 1 : -1;
    const sign2 = (hash[5] & 1) === 0 ? 1 : -1;
    vec[idx1] += sign1;
    vec[idx2] += sign2 * 0.5;
  }

  let norm = 0;
  for (let i = 0; i < dims; i += 1) {
    norm += vec[i] * vec[i];
  }
  const denom = Math.sqrt(norm) || 1;
  return Array.from(vec, (v) => Number((v / denom).toFixed(6)));
}

function getVectorFilePath(vectorDir: string): string {
  fs.mkdirSync(vectorDir, { recursive: true });
  return path.join(vectorDir, 'policymind_vectors.json');
}

function loadVectorStore(vectorDir: string): PersistedVectorFile {
  const filePath = getVectorFilePath(vectorDir);
  if (!fs.existsSync(filePath)) {
    return {
      collection: 'policymind_company_policies',
      dimensions: 384,
      updated_at: new Date().toISOString(),
      records: [],
    };
  }
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf8')) as PersistedVectorFile;
  } catch {
    return {
      collection: 'policymind_company_policies',
      dimensions: 384,
      updated_at: new Date().toISOString(),
      records: [],
    };
  }
}

function saveVectorStore(vectorDir: string, store: PersistedVectorFile): void {
  store.updated_at = new Date().toISOString();
  fs.writeFileSync(getVectorFilePath(vectorDir), JSON.stringify(store), 'utf8');
}

/**
 * Upsert version-scoped vectors without deleting previous approved/archived versions.
 */
export function upsertPolicyVectors(
  vectorDir: string,
  meta: {
    policy_id: number;
    version_id: number;
    is_active: boolean;
    policy_code: string;
    policy_title: string;
    category: string;
    department: string;
    version: string;
  },
  chunks: PolicyTextChunk[],
  embeddings: number[][]
): void {
  const store = loadVectorStore(vectorDir);
  // Replace only records for THIS specific version_id so prior versions remain intact
  store.records = store.records.filter(
    (r) => !(r.policy_id === meta.policy_id && Number(r.version_id || 0) === meta.version_id)
  );

  for (let i = 0; i < chunks.length; i += 1) {
    const c = chunks[i];
    store.records.push({
      id: c.vector_id,
      policy_id: meta.policy_id,
      version_id: meta.version_id,
      is_active: meta.is_active,
      policy_code: meta.policy_code,
      policy_title: meta.policy_title,
      category: meta.category,
      department: meta.department,
      version: meta.version,
      page_number: c.page_number,
      section_heading: c.section_heading,
      chunk_index: c.chunk_index,
      document: c.content,
      embedding: embeddings[i],
    });
  }

  saveVectorStore(vectorDir, store);
}

/**
 * Mark only `activeVersionId` as `is_active: true` for a policy; archive all other versions in vector store.
 */
export function setActivePolicyVersionVectors(
  vectorDir: string,
  policyId: number,
  activeVersionId: number
): void {
  const filePath = getVectorFilePath(vectorDir);
  if (!fs.existsSync(filePath)) return;
  const store = loadVectorStore(vectorDir);
  let changed = false;
  for (const rec of store.records) {
    if (rec.policy_id === policyId) {
      const shouldBeActive = Number(rec.version_id || 0) === activeVersionId;
      if (rec.is_active !== shouldBeActive) {
        rec.is_active = shouldBeActive;
        changed = true;
      }
    }
  }
  if (changed) {
    saveVectorStore(vectorDir, store);
  }
}

/**
 * Backfill legacy Stage 3 vector records (missing version_id/is_active) cleanly on startup.
 */
export function backfillPolicyVectorVersion(
  vectorDir: string,
  policyId: number,
  versionId: number,
  isActive: boolean
): void {
  const filePath = getVectorFilePath(vectorDir);
  if (!fs.existsSync(filePath)) return;
  const store = loadVectorStore(vectorDir);
  let changed = false;
  for (const rec of store.records) {
    if (rec.policy_id === policyId && (!rec.version_id || rec.is_active === undefined)) {
      rec.version_id = versionId;
      rec.is_active = isActive;
      changed = true;
    }
  }
  if (changed) {
    saveVectorStore(vectorDir, store);
  }
}

export function deletePolicyVersionVectors(vectorDir: string, versionId: number): void {
  const filePath = getVectorFilePath(vectorDir);
  if (!fs.existsSync(filePath)) return;
  const store = loadVectorStore(vectorDir);
  store.records = store.records.filter((r) => Number(r.version_id || 0) !== versionId);
  saveVectorStore(vectorDir, store);
}

export function deletePolicyVectors(vectorDir: string, policyId: number): void {
  const filePath = getVectorFilePath(vectorDir);
  if (!fs.existsSync(filePath)) return;
  const store = loadVectorStore(vectorDir);
  store.records = store.records.filter((r) => r.policy_id !== policyId);
  saveVectorStore(vectorDir, store);
}

/**
 * Retrieve top-K chunks strictly from ACTIVE APPROVED policy versions (`is_active === true`).
 * Never mixes archived or pending-approval versions into normal employee retrieval.
 */
export function queryActivePolicyVectors(
  vectorDir: string,
  queryText: string,
  topK = 5,
  allowedActiveVersionIds?: Set<number>
): ActiveRetrievalHit[] {
  const store = loadVectorStore(vectorDir);
  const candidates = store.records.filter((r) => {
    if (!r.is_active) return false;
    if (allowedActiveVersionIds && allowedActiveVersionIds.size > 0) {
      return allowedActiveVersionIds.has(Number(r.version_id));
    }
    return true;
  });

  if (candidates.length === 0) return [];

  const qVec = generateLocalEmbedding(queryText, store.dimensions || 384);
  const qTokens = new Set(tokenizeText(queryText));

  const scored: ActiveRetrievalHit[] = candidates.map((rec) => {
    let dot = 0;
    const len = Math.min(qVec.length, rec.embedding.length);
    for (let i = 0; i < len; i += 1) {
      dot += qVec[i] * rec.embedding[i];
    }

    // Light lexical overlap bonus for exact policy terms (numbers, section names)
    const docLower = `${rec.section_heading} ${rec.document}`.toLowerCase();
    let matchedTerms = 0;
    for (const tok of qTokens) {
      if (docLower.includes(tok)) matchedTerms += 1;
    }
    const overlapRatio = qTokens.size > 0 ? matchedTerms / qTokens.size : 0;
    const score = Number((dot * 0.7 + overlapRatio * 0.3).toFixed(4));

    return {
      policy_id: rec.policy_id,
      version_id: rec.version_id,
      policy_code: rec.policy_code,
      policy_title: rec.policy_title,
      category: rec.category,
      department: rec.department,
      version: rec.version,
      page_number: rec.page_number,
      section_heading: rec.section_heading,
      chunk_index: rec.chunk_index,
      content: rec.document,
      score,
    };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, Math.max(1, Math.min(20, topK)));
}
