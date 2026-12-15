/**
 * PolicyMind AI — Stage 3: Policy Management & PDF Upload Controller
 *
 * Manages:
 * - Policy Management KPI cards, table view, document cards view, live polling
 * - Drag-and-drop & file-picker PDF upload with real multi-stage backend tracking
 * - Enterprise modals: Inline PDF Viewer, Document Details + Extracted Chunks,
 *   Indexing Status + Retry Processing + Safe Two-Step Delete
 *
 * Security: Uses DOM creation + textContent exclusively (zero untrusted innerHTML).
 * Avoids window.alert / window.confirm / window.open for iframe compatibility.
 */

(() => {
  const api = window.PolicyMindAPI;

  const MAX_PDF_BYTES = 20 * 1024 * 1024; // 20 MB

  const PROCESSING_STEPS = [
    { key: 'uploaded', label: 'Uploaded & Validated' },
    { key: 'processing', label: 'Processing & SHA-256 Hashing' },
    { key: 'extracting_text', label: 'Extracting Text (Page & Headings)' },
    { key: 'generating_embeddings', label: 'Generating Local Embeddings' },
    { key: 'indexing', label: 'Indexing into Vector Store' },
    { key: 'ready', label: 'Ready in AI Knowledge Base' },
  ];

  const STEP_ORDER = {
    uploaded: 0,
    processing: 1,
    extracting_text: 2,
    generating_embeddings: 3,
    indexing: 4,
    ready: 5,
    failed: -1,
  };

  const ACTIVE_PROCESSING_STATES = new Set([
    'processing',
    'extracting_text',
    'generating_embeddings',
    'indexing',
  ]);

  let callbacks = {
    showNotice: () => {},
    clearNotice: () => {},
    handleApiError: () => {},
    navigateTo: () => {},
    onPolicyDataChanged: () => {},
  };

  // View state
  let currentFilter = 'all';
  let currentViewMode = 'table'; // 'table' | 'cards'
  let loadedPolicies = [];
  let selectedFile = null;
  let selectedFilePreviewUrl = null;
  let listPollTimer = null;
  let uploadPollTimer = null;
  let modalPollTimer = null;
  let versionPollTimer = null;
  let activeUploadPolicyId = null;
  let activeModalPolicyId = null;
  let pendingDeletePolicyId = null;
  let pendingApproveVersionId = null;
  let versionStatusFilter = 'all';
  let versionPolicyFilterId = '';
  let loadedVersions = [];
  let isInitialized = false;

  // =========================================================================
  // Formatting & Safe UI Helpers
  // =========================================================================

  function formatDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso.length === 10 ? `${iso}T00:00:00` : iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    });
  }

  function formatDateTime(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  }

  function formatFileSize(bytes) {
    if (!bytes || bytes <= 0) return '0 KB';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function statusLabelText(status) {
    const map = {
      uploaded: 'Uploaded',
      processing: 'Processing',
      extracting_text: 'Extracting Text',
      generating_embeddings: 'Generating Embeddings',
      indexing: 'Indexing Knowledge',
      ready: 'Ready',
      failed: 'Failed',
    };
    return map[status] || status || 'Uploaded';
  }

  function statusTone(status) {
    if (status === 'ready') return 'ok';
    if (status === 'failed') return 'error';
    if (status === 'uploaded' || ACTIVE_PROCESSING_STATES.has(status)) return 'warn';
    return 'muted';
  }

  function makeStatusSpan(text, tone) {
    const span = document.createElement('span');
    span.className = `status-label status-label--${tone}`;
    span.textContent = text;
    return span;
  }

  function createActionBtn(label, className, onClick) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = className;
    btn.textContent = label;
    btn.addEventListener('click', onClick);
    return btn;
  }

  function stopListPolling() {
    if (listPollTimer) {
      clearTimeout(listPollTimer);
      listPollTimer = null;
    }
  }

  function stopUploadPolling() {
    if (uploadPollTimer) {
      clearTimeout(uploadPollTimer);
      uploadPollTimer = null;
    }
  }

  function stopModalPolling() {
    if (modalPollTimer) {
      clearTimeout(modalPollTimer);
      modalPollTimer = null;
    }
  }

  function stopVersionPolling() {
    if (versionPollTimer) {
      clearTimeout(versionPollTimer);
      versionPollTimer = null;
    }
  }

  function suggestNextVersion(currentVer) {
    const raw = String(currentVer || '1.0').trim();
    const m = raw.match(/^(\d+)(?:\.(\d+))?/);
    if (!m) return '2.0';
    const major = Number(m[1]) || 1;
    return `${major + 1}.0`;
  }

  // =========================================================================
  // POLICY MANAGEMENT VIEW (KPIs + Table + Document Cards + Polling)
  // =========================================================================

  async function loadSummaryStats() {
    try {
      const data = await api.getHrPolicySummary();
      const s = data.summary || data || {};
      const setVal = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = String(v ?? 0);
      };
      setVal('pmStatTotal', s.total_policies);
      setVal('pmStatActive', s.active_policies);
      setVal('pmStatProcessing', s.processing_policies);
      setVal('pmStatFailed', s.failed_documents ?? s.failed_policies);
      setVal('pmStatIndexed', s.indexed_documents ?? s.indexed_policies);
    } catch (err) {
      callbacks.handleApiError(err, 'Failed to load policy summary metrics.');
    }
  }

  function buildStatusCellContent(policy) {
    const wrap = document.createElement('div');
    wrap.className = 'inline-progress';

    const topRow = document.createElement('div');
    topRow.style.display = 'flex';
    topRow.style.alignItems = 'center';
    topRow.style.justifyContent = 'space-between';
    topRow.style.gap = '8px';

    const pStatus = policy.processing_status || (policy.is_indexed ? 'ready' : 'uploaded');
    topRow.appendChild(makeStatusSpan(statusLabelText(pStatus), statusTone(pStatus)));

    const pct = document.createElement('span');
    pct.className = 'cell-mono cell-muted';
    pct.style.fontSize = '0.73rem';
    pct.textContent = `${policy.processing_progress ?? (pStatus === 'ready' ? 100 : 0)}%`;
    topRow.appendChild(pct);
    wrap.appendChild(topRow);

    if (ACTIVE_PROCESSING_STATES.has(pStatus)) {
      const track = document.createElement('div');
      track.className = 'inline-progress-track';
      const fill = document.createElement('div');
      fill.className = 'inline-progress-fill';
      fill.style.width = `${Math.max(8, Math.min(100, policy.processing_progress || 10))}%`;
      track.appendChild(fill);
      wrap.appendChild(track);
    } else if (pStatus === 'ready') {
      const sub = document.createElement('span');
      sub.className = 'cell-muted';
      sub.style.fontSize = '0.74rem';
      sub.textContent = `${policy.page_count || 0} pages · ${policy.chunk_count || 0} chunks`;
      wrap.appendChild(sub);
    } else if (pStatus === 'failed' && policy.processing_error) {
      const errText = document.createElement('span');
      errText.style.fontSize = '0.74rem';
      errText.style.color = 'var(--pm-error)';
      errText.textContent =
        policy.processing_error.length > 52
          ? `${policy.processing_error.slice(0, 52)}...`
          : policy.processing_error;
      wrap.appendChild(errText);
    }

    return wrap;
  }

  function renderPoliciesTable(rows) {
    const tbody = document.getElementById('policiesTableBody');
    if (!tbody) return;
    tbody.textContent = '';

    if (rows.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 8;
      const box = document.createElement('div');
      box.className = 'empty-state';
      const title = document.createElement('div');
      title.className = 'empty-state-title';
      title.textContent = 'No policy documents match this view';
      const desc = document.createElement('div');
      desc.className = 'empty-state-desc';
      desc.textContent =
        'Upload a company policy PDF to extract pages, generate local embeddings, and index it into PolicyMind AI.';
      box.append(title, desc);
      td.appendChild(box);
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    rows.forEach((p) => {
      const tr = document.createElement('tr');

      // 1. Policy Name (+ code & department subline)
      const tdName = document.createElement('td');
      const nameDiv = document.createElement('div');
      nameDiv.style.fontWeight = '600';
      nameDiv.style.color = 'var(--pm-ink-900)';
      nameDiv.textContent = p.title;
      const metaDiv = document.createElement('div');
      metaDiv.className = 'cell-muted';
      metaDiv.style.fontSize = '0.76rem';
      metaDiv.textContent = `${p.policy_code} · ${p.department || 'Company-Wide'}`;
      tdName.append(nameDiv, metaDiv);

      // 2. Category
      const tdCat = document.createElement('td');
      tdCat.textContent = p.category || 'General';

      // 3. Version (+ pending approval indicator)
      const tdVer = document.createElement('td');
      const verSpan = document.createElement('div');
      verSpan.className = 'cell-mono';
      verSpan.style.fontWeight = '600';
      verSpan.textContent = `v${p.current_version}`;
      tdVer.appendChild(verSpan);
      if (Number(p.pending_approval_count || 0) > 0) {
        const pendBtn = document.createElement('button');
        pendBtn.type = 'button';
        pendBtn.className = 'version-pending-note';
        pendBtn.textContent = `${p.pending_approval_count} pending approval`;
        pendBtn.addEventListener('click', () => {
          callbacks.navigateTo('versions', { policyId: p.id });
        });
        tdVer.appendChild(pendBtn);
      } else if (Number(p.version_count || 0) > 1) {
        const countSpan = document.createElement('div');
        countSpan.className = 'cell-muted';
        countSpan.style.fontSize = '0.73rem';
        countSpan.textContent = `${p.version_count} versions`;
        tdVer.appendChild(countSpan);
      }

      // 4. Upload Date
      const tdUpload = document.createElement('td');
      tdUpload.className = 'cell-muted tabular-nums';
      tdUpload.textContent = formatDate(p.created_at);

      // 5. Effective Date
      const tdEffective = document.createElement('td');
      tdEffective.className = 'cell-muted tabular-nums';
      tdEffective.textContent = p.effective_date ? formatDate(p.effective_date) : 'Immediate';

      // 6. Uploaded By
      const tdBy = document.createElement('td');
      tdBy.className = 'cell-muted';
      tdBy.textContent = p.uploaded_by || 'HR Admin';

      // 7. Processing Status
      const tdStatus = document.createElement('td');
      tdStatus.appendChild(buildStatusCellContent(p));

      // 8. Actions
      const tdActions = document.createElement('td');
      tdActions.style.textAlign = 'right';
      const actionGroup = document.createElement('div');
      actionGroup.className = 'action-group';
      actionGroup.style.justifyContent = 'flex-end';
      actionGroup.style.flexWrap = 'wrap';

      actionGroup.appendChild(
        createActionBtn('Update Policy', 'btn-tangerine btn-sm', () => openUpdatePolicyModal(p))
      );

      if (p.file_name || p.stored_file_name) {
        actionGroup.appendChild(
          createActionBtn('View', 'btn-outline btn-sm', () => openPdfViewerModal(p))
        );
      }

      actionGroup.appendChild(
        createActionBtn('Details', 'btn-outline btn-sm', () => openDetailsModal(p.id))
      );

      if (p.file_name || p.stored_file_name) {
        const dlLink = document.createElement('a');
        dlLink.className = 'btn-outline btn-sm';
        dlLink.href = api.getHrPolicyFileUrl(p.id, 'attachment');
        dlLink.textContent = 'Download';
        dlLink.setAttribute('download', p.file_name || `${p.policy_code}.pdf`);
        actionGroup.appendChild(dlLink);
      }

      const pStatus = p.processing_status || (p.is_indexed ? 'ready' : 'uploaded');
      if (pStatus === 'uploaded') {
        actionGroup.appendChild(
          createActionBtn('Start AI Training', 'btn-tangerine btn-sm', () =>
            triggerStartTraining(p.id, { trackInModal: true })
          )
        );
      } else {
        actionGroup.appendChild(
          createActionBtn(
            pStatus === 'failed' ? 'Retry / Status' : 'Indexing',
            pStatus === 'failed' ? 'btn-tangerine btn-sm' : 'btn-outline btn-sm',
            () => openIndexingModal(p.id)
          )
        );
      }

      tdActions.appendChild(actionGroup);
      tr.append(tdName, tdCat, tdVer, tdUpload, tdEffective, tdBy, tdStatus, tdActions);
      tbody.appendChild(tr);
    });
  }

  function renderPoliciesCards(rows) {
    const grid = document.getElementById('policiesCardsGrid');
    if (!grid) return;
    grid.textContent = '';

    if (rows.length === 0) {
      const box = document.createElement('div');
      box.className = 'card empty-state';
      box.style.gridColumn = '1 / -1';
      const t = document.createElement('div');
      t.className = 'empty-state-title';
      t.textContent = 'No policy documents found';
      const d = document.createElement('div');
      d.className = 'empty-state-desc';
      d.textContent = 'Upload your first company policy PDF to populate the searchable document library.';
      box.append(t, d);
      grid.appendChild(box);
      return;
    }

    rows.forEach((p) => {
      const card = document.createElement('article');
      card.className = 'doc-card';

      const top = document.createElement('div');

      const headerRow = document.createElement('div');
      headerRow.style.display = 'flex';
      headerRow.style.alignItems = 'center';
      headerRow.style.justifyContent = 'space-between';
      headerRow.style.gap = '10px';
      headerRow.style.marginBottom = '10px';

      const codeSpan = document.createElement('span');
      codeSpan.className = 'cell-mono cell-muted';
      codeSpan.style.fontSize = '0.76rem';
      codeSpan.textContent = `${p.policy_code} · v${p.current_version}`;

      const pStatus = p.processing_status || (p.is_indexed ? 'ready' : 'uploaded');
      headerRow.append(codeSpan, makeStatusSpan(statusLabelText(pStatus), statusTone(pStatus)));

      const title = document.createElement('h3');
      title.className = 'doc-card-title';
      title.textContent = p.title;

      const meta = document.createElement('div');
      meta.className = 'doc-card-meta';
      meta.textContent = `${p.category} · ${p.department || 'Company-Wide'} · Effective ${
        p.effective_date ? formatDate(p.effective_date) : 'Immediate'
      }`;

      const statsLine = document.createElement('div');
      statsLine.className = 'doc-card-meta';
      statsLine.style.marginTop = '8px';
      statsLine.textContent = `Uploaded ${formatDate(p.created_at)} by ${p.uploaded_by} · ${
        p.page_count || 0
      } pages · ${p.chunk_count || 0} chunks`;

      top.append(headerRow, title, meta, statsLine);

      if (ACTIVE_PROCESSING_STATES.has(pStatus)) {
        const track = document.createElement('div');
        track.className = 'inline-progress-track';
        track.style.marginTop = '10px';
        const fill = document.createElement('div');
        fill.className = 'inline-progress-fill';
        fill.style.width = `${Math.max(8, Math.min(100, p.processing_progress || 10))}%`;
        track.appendChild(fill);
        top.appendChild(track);
      } else if (pStatus === 'failed' && p.processing_error) {
        const errP = document.createElement('p');
        errP.style.margin = '8px 0 0';
        errP.style.fontSize = '0.78rem';
        errP.style.color = 'var(--pm-error)';
        errP.textContent = p.processing_error;
        top.appendChild(errP);
      }

      const actions = document.createElement('div');
      actions.className = 'doc-card-actions';

      actions.appendChild(
        createActionBtn('Update Policy', 'btn-tangerine btn-sm', () => openUpdatePolicyModal(p))
      );

      if (p.file_name || p.stored_file_name) {
        actions.appendChild(createActionBtn('View PDF', 'btn-emerald btn-sm', () => openPdfViewerModal(p)));
      }
      actions.appendChild(createActionBtn('Details', 'btn-outline btn-sm', () => openDetailsModal(p.id)));
      if (p.file_name || p.stored_file_name) {
        const dl = document.createElement('a');
        dl.className = 'btn-outline btn-sm';
        dl.href = api.getHrPolicyFileUrl(p.id, 'attachment');
        dl.textContent = 'Download';
        dl.setAttribute('download', p.file_name || `${p.policy_code}.pdf`);
        actions.appendChild(dl);
      }
      if (pStatus === 'uploaded') {
        actions.appendChild(
          createActionBtn('Start AI Training', 'btn-tangerine btn-sm', () =>
            triggerStartTraining(p.id, { trackInModal: true })
          )
        );
      } else {
        actions.appendChild(
          createActionBtn(
            pStatus === 'failed' ? 'Retry' : 'Status',
            pStatus === 'failed' ? 'btn-tangerine btn-sm' : 'btn-outline btn-sm',
            () => openIndexingModal(p.id)
          )
        );
      }

      card.append(top, actions);
      grid.appendChild(card);
    });
  }

  function applyPolicyViewMode() {
    const tableCard = document.getElementById('policiesTableContainer');
    const cardsGrid = document.getElementById('policiesCardsGrid');
    if (tableCard) tableCard.hidden = currentViewMode !== 'table';
    if (cardsGrid) cardsGrid.hidden = currentViewMode !== 'cards';

    document.querySelectorAll('[data-policy-view-mode]').forEach((btn) => {
      btn.classList.toggle('is-active', btn.getAttribute('data-policy-view-mode') === currentViewMode);
    });
  }

  async function loadPoliciesView({ silent = false } = {}) {
    stopListPolling();

    const tbody = document.getElementById('policiesTableBody');
    if (!silent && tbody) {
      tbody.textContent = '';
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 8;
      td.className = 'cell-muted';
      td.textContent = 'Loading company policies...';
      tr.appendChild(td);
      tbody.appendChild(tr);
    }

    const searchInput = document.getElementById('policySearchInput');
    const search = searchInput ? searchInput.value.trim() : '';

    const params = { search };
    if (currentFilter === 'active') {
      params.status = 'active';
    } else if (['processing', 'ready', 'failed'].includes(currentFilter)) {
      params.processing_status = currentFilter;
    }

    try {
      const [listData] = await Promise.all([api.getHrPolicies(params), loadSummaryStats()]);
      loadedPolicies = listData.policies || [];
      renderPoliciesTable(loadedPolicies);
      renderPoliciesCards(loadedPolicies);
      applyPolicyViewMode();

      const hasInFlight = loadedPolicies.some((p) =>
        ACTIVE_PROCESSING_STATES.has(p.processing_status)
      );
      if (hasInFlight) {
        listPollTimer = setTimeout(() => {
          const policiesView = document.getElementById('view-policies');
          if (policiesView && !policiesView.hidden) {
            loadPoliciesView({ silent: true });
          }
        }, 1200);
      }
    } catch (err) {
      callbacks.handleApiError(err, 'Failed to load policy management list.');
    }
  }

  // =========================================================================
  // UPLOAD NEW POLICY VIEW (Drag & Drop + Validation + Real-Time Pipeline)
  // =========================================================================

  function setSelectedFile(file) {
    const fileBar = document.getElementById('selectedPdfBar');
    const fileNameEl = document.getElementById('selectedPdfName');
    const fileSizeEl = document.getElementById('selectedPdfSize');
    const formErrorEl = document.getElementById('uploadFormError');

    const previewWrap = document.getElementById('localPdfPreviewWrap');
    const previewFrame = document.getElementById('localPdfPreviewFrame');
    const previewMeta = document.getElementById('localPdfPreviewMeta');

    if (formErrorEl) {
      formErrorEl.hidden = true;
      formErrorEl.textContent = '';
    }

    const revokePreview = () => {
      if (selectedFilePreviewUrl) {
        URL.revokeObjectURL(selectedFilePreviewUrl);
        selectedFilePreviewUrl = null;
      }
      if (previewFrame) previewFrame.removeAttribute('src');
      if (previewWrap) previewWrap.hidden = true;
    };

    if (!file) {
      selectedFile = null;
      revokePreview();
      if (fileBar) fileBar.hidden = true;
      const input = document.getElementById('policyPdfInput');
      if (input) input.value = '';
      return;
    }

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      selectedFile = null;
      revokePreview();
      if (fileBar) fileBar.hidden = true;
      showUploadError('Only valid PDF (.pdf) documents are accepted.');
      return;
    }

    if (file.size === 0) {
      selectedFile = null;
      revokePreview();
      if (fileBar) fileBar.hidden = true;
      showUploadError('The selected PDF file is empty.');
      return;
    }

    if (file.size > MAX_PDF_BYTES) {
      selectedFile = null;
      revokePreview();
      if (fileBar) fileBar.hidden = true;
      showUploadError('File exceeds the 20 MB maximum upload limit.');
      return;
    }

    selectedFile = file;
    if (fileNameEl) fileNameEl.textContent = file.name;
    if (fileSizeEl) fileSizeEl.textContent = `${formatFileSize(file.size)} · PDF Document`;
    if (fileBar) fileBar.hidden = false;

    revokePreview();
    if (previewWrap && previewFrame && typeof URL !== 'undefined' && URL.createObjectURL) {
      selectedFilePreviewUrl = URL.createObjectURL(file);
      previewFrame.src = selectedFilePreviewUrl;
      if (previewMeta) previewMeta.textContent = `${file.name} (${formatFileSize(file.size)})`;
      previewWrap.hidden = false;
    }

    // Auto-fill title from filename if title input is currently empty
    const titleInput = document.getElementById('upPolicyTitle');
    if (titleInput && !titleInput.value.trim()) {
      const cleanName = file.name
        .replace(/\.pdf$/i, '')
        .replace(/[_-]+/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
      titleInput.value = cleanName;
    }
  }

  function showUploadError(msg) {
    const el = document.getElementById('uploadFormError');
    if (!el) return;
    el.hidden = false;
    el.textContent = msg;
  }

  function renderPipelineTracker(statusObj) {
    const idleBox = document.getElementById('uploadPipelineIdle');
    const liveBox = document.getElementById('uploadPipelineLive');
    if (!idleBox || !liveBox) return;

    if (!statusObj) {
      idleBox.hidden = false;
      liveBox.hidden = true;
      return;
    }

    idleBox.hidden = true;
    liveBox.hidden = false;

    const pStatus = statusObj.processing_status || 'uploaded';
    const progress = Math.max(0, Math.min(100, Number(statusObj.processing_progress || 0)));

    const titleEl = document.getElementById('pipelineDocTitle');
    const badgeEl = document.getElementById('pipelineStatusText');
    const pctEl = document.getElementById('pipelineProgressPct');
    const fillEl = document.getElementById('pipelineProgressFill');
    const stepsList = document.getElementById('pipelineStepsList');
    const errorBox = document.getElementById('pipelineErrorBox');
    const resultActions = document.getElementById('pipelineResultActions');
    const metricsLine = document.getElementById('pipelineMetricsLine');
    const trainCtaBox = document.getElementById('startAiTrainingBox');
    const trainBtn = document.getElementById('startAiTrainingBtn');
    const readyCard = document.getElementById('aiReadyStatusCard');

    if (titleEl) {
      titleEl.textContent = `${statusObj.title || 'Policy Document'} (${statusObj.policy_code || ''})`;
    }
    if (badgeEl) {
      badgeEl.textContent = '';
      badgeEl.appendChild(makeStatusSpan(statusLabelText(pStatus), statusTone(pStatus)));
    }
    if (pctEl) pctEl.textContent = `${progress}%`;

    if (fillEl) {
      fillEl.style.width = `${progress}%`;
      fillEl.className = 'progress-fill';
      if (pStatus === 'ready') fillEl.classList.add('progress-fill--ready');
      if (pStatus === 'failed') fillEl.classList.add('progress-fill--failed');
    }

    if (metricsLine) {
      if (pStatus === 'uploaded') {
        metricsLine.textContent =
          'PDF uploaded and stored locally. Click START AI TRAINING below to extract text, build overlapping chunks, generate embeddings, and index into ChromaDB.';
      } else if (pStatus === 'ready' && Number(statusObj.chunk_count || 0) > 0) {
        metricsLine.textContent = `Indexed ${statusObj.page_count || 0} pages into ${
          statusObj.chunk_count || 0
        } searchable chunks (persisted locally).`;
      } else if (pStatus === 'failed') {
        metricsLine.textContent =
          'Document preserved on disk. Review the error below and retry AI training.';
      } else {
        metricsLine.textContent =
          'Running local PDF extraction, overlapping chunking, local embeddings, and ChromaDB indexing...';
      }
    }

    if (trainCtaBox) {
      trainCtaBox.hidden = pStatus !== 'uploaded';
      if (trainBtn && pStatus === 'uploaded') {
        trainBtn.disabled = false;
        trainBtn.textContent = 'START AI TRAINING';
      }
    }

    const isVerifiedReady = pStatus === 'ready' && Number(statusObj.chunk_count || 0) > 0;
    if (readyCard) {
      readyCard.hidden = !isVerifiedReady;
      if (isVerifiedReady) {
        const setReadyText = (id, val) => {
          const el = document.getElementById(id);
          if (el) el.textContent = val;
        };
        setReadyText('readyPolicyName', statusObj.title || 'Policy Document');
        setReadyText('readyPolicyVersion', `v${statusObj.current_version || '1.0'}`);
        setReadyText('readyPagesCount', String(statusObj.page_count || 0));
        setReadyText('readyChunksCount', String(statusObj.chunk_count || 0));
        setReadyText('readyEmbeddingModel', statusObj.embedding_model || 'all-MiniLM-L6-v2');
        setReadyText(
          'readyIndexedAt',
          statusObj.indexed_at ? formatDateTime(statusObj.indexed_at) : formatDateTime(new Date().toISOString())
        );
      }
    }

    if (stepsList) {
      stepsList.textContent = '';
      const currentIdx = STEP_ORDER[pStatus] ?? 0;

      PROCESSING_STEPS.forEach((step, idx) => {
        const li = document.createElement('li');
        li.className = 'pipeline-step';

        let stateLabel = 'Waiting';
        if (pStatus === 'failed') {
          if (progress >= idx * 20 && idx < 5) {
            li.classList.add(idx === Math.floor(progress / 20) ? 'is-failed' : 'is-done');
            stateLabel = idx === Math.floor(progress / 20) ? 'Failed' : 'Done';
          }
        } else if (pStatus === 'uploaded') {
          if (idx === 0) {
            li.classList.add('is-done');
            stateLabel = 'Completed';
          } else {
            stateLabel = 'Awaiting Start';
          }
        } else if (pStatus === 'ready' || idx < currentIdx) {
          li.classList.add('is-done');
          stateLabel = 'Completed';
        } else if (idx === currentIdx) {
          li.classList.add('is-active');
          stateLabel = 'In Progress';
        }

        const left = document.createElement('span');
        left.textContent = `${idx + 1}. ${step.label}`;
        const right = document.createElement('span');
        right.className = 'cell-mono';
        right.style.fontSize = '0.74rem';
        right.textContent = stateLabel;

        li.append(left, right);
        stepsList.appendChild(li);
      });
    }

    if (errorBox) {
      if (pStatus === 'failed' && statusObj.processing_error) {
        errorBox.hidden = false;
        errorBox.textContent = statusObj.processing_error;
      } else {
        errorBox.hidden = true;
        errorBox.textContent = '';
      }
    }

    if (resultActions) {
      resultActions.textContent = '';
      if (isVerifiedReady) {
        resultActions.appendChild(
          createActionBtn('Inspect Extracted Chunks', 'btn-emerald btn-sm', () =>
            openDetailsModal(statusObj.id)
          )
        );
        resultActions.appendChild(
          createActionBtn('View Policy Management', 'btn-outline btn-sm', () =>
            callbacks.navigateTo('policies')
          )
        );
      } else if (pStatus === 'failed') {
        resultActions.appendChild(
          createActionBtn('Retry AI Training', 'btn-tangerine btn-sm', () =>
            triggerRetryPolicy(statusObj.id, { trackInUploadPanel: true })
          )
        );
      }
    }
  }

  async function pollUploadStatus(policyId) {
    stopUploadPolling();
    activeUploadPolicyId = policyId;
    try {
      const data = await api.getHrPolicyStatus(policyId);
      const st = data.status || data;
      renderPipelineTracker(st);

      if (ACTIVE_PROCESSING_STATES.has(st.processing_status)) {
        uploadPollTimer = setTimeout(() => pollUploadStatus(policyId), 650);
      } else {
        callbacks.onPolicyDataChanged();
        if (st.processing_status === 'ready' && Number(st.chunk_count || 0) > 0) {
          callbacks.showNotice(
            'success',
            `AI STATUS: READY — "${st.title}" (${st.page_count} pages, ${st.chunk_count} chunks) is now indexed in the persistent company policy knowledge base.`
          );
        } else if (st.processing_status === 'failed') {
          callbacks.showNotice(
            'error',
            `Indexing failed for "${st.title}": ${st.processing_error || 'Unable to process PDF.'}`
          );
        }
      }
    } catch (err) {
      callbacks.handleApiError(err, 'Unable to read live indexing status.');
    }
  }

  async function handleUploadSubmit(e) {
    e.preventDefault();
    callbacks.clearNotice();

    const formErrorEl = document.getElementById('uploadFormError');
    const transferWrap = document.getElementById('pdfUploadTransferWrap');
    const transferPct = document.getElementById('pdfUploadTransferPct');
    const transferFill = document.getElementById('pdfUploadTransferFill');

    if (formErrorEl) {
      formErrorEl.hidden = true;
      formErrorEl.textContent = '';
    }

    const title = document.getElementById('upPolicyTitle').value.trim();
    const category = document.getElementById('upPolicyCategory').value.trim();
    const department = document.getElementById('upPolicyDepartment').value.trim();
    const version = document.getElementById('upPolicyVersion').value.trim() || '1.0';
    const effectiveDate = document.getElementById('upPolicyEffectiveDate').value.trim();
    const description = document.getElementById('upPolicyDescription').value.trim();

    if (title.length < 3) {
      showUploadError('Please enter a policy title (at least 3 characters).');
      return;
    }
    if (!selectedFile) {
      showUploadError('Please drop or select a valid PDF policy document to upload.');
      return;
    }

    const submitBtn = document.getElementById('uploadPolicySubmitBtn');
    submitBtn.disabled = true;
    submitBtn.textContent = 'Uploading PDF...';
    if (transferWrap) transferWrap.hidden = false;
    if (transferPct) transferPct.textContent = '10%';
    if (transferFill) transferFill.style.width = '10%';

    try {
      const formData = new FormData();
      formData.append('title', title);
      formData.append('category', category || 'General');
      formData.append('department', department || 'Company-Wide');
      formData.append('version', version);
      formData.append('effective_date', effectiveDate);
      formData.append('description', description);
      formData.append('auto_index', 'false');
      formData.append('file', selectedFile, selectedFile.name);

      const res = await api.uploadPolicyPdf(formData, (pct) => {
        if (transferPct) transferPct.textContent = `${pct}%`;
        if (transferFill) transferFill.style.width = `${pct}%`;
      });
      const policy = res.policy;
      activeUploadPolicyId = policy.id;

      // Reset form inputs for next upload while displaying START AI TRAINING step
      e.target.reset();
      const verInput = document.getElementById('upPolicyVersion');
      if (verInput) verInput.value = '1.0';
      const deptInput = document.getElementById('upPolicyDepartment');
      if (deptInput) deptInput.value = 'Company-Wide';
      setSelectedFile(null);

      callbacks.onPolicyDataChanged();
      callbacks.showNotice(
        'info',
        res.message || "Policy PDF uploaded. Click 'START AI TRAINING' to index it into the AI knowledge base."
      );
      renderPipelineTracker(policy);
    } catch (err) {
      if (err && err.status === 409) {
        showUploadError(err.message || 'This exact PDF has already been uploaded (duplicate SHA-256).');
      } else {
        showUploadError((err && err.message) || 'PDF upload failed. Please check the file and try again.');
      }
      if (err && (err.status === 401 || err.status === 403)) {
        callbacks.handleApiError(err);
      }
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = 'Upload Policy PDF';
      if (transferWrap) {
        setTimeout(() => {
          transferWrap.hidden = true;
        }, 500);
      }
    }
  }

  async function loadUploadView() {
    const effInput = document.getElementById('upPolicyEffectiveDate');
    if (effInput && !effInput.value) {
      effInput.value = new Date().toISOString().slice(0, 10);
    }

    try {
      const data = await api.getHrKnowledgeBase();
      const s = data.summary || {};
      const setSpec = (id, val) => {
        const el = document.getElementById(id);
        if (el && val) el.textContent = val;
      };
      setSpec('uploadSpecDir', s.upload_dir_path);
      setSpec('uploadSpecChroma', s.vector_store_path);
      setSpec('uploadSpecEmbed', s.embedding_model);
    } catch (_err) {
      // Non-critical spec banner
    }
  }

  // =========================================================================
  // START AI TRAINING, RETRY & DELETE OPERATIONS
  // =========================================================================

  async function triggerStartTraining(policyId, { trackInUploadPanel = false, trackInModal = false } = {}) {
    callbacks.clearNotice();
    const trainBtn = document.getElementById('startAiTrainingBtn');
    if (trackInUploadPanel && trainBtn) {
      trainBtn.disabled = true;
      trainBtn.textContent = 'STARTING AI TRAINING...';
    }
    try {
      const res = await api.trainHrPolicy(policyId);
      callbacks.showNotice('info', res.message || 'AI indexing started.');
      if (trackInUploadPanel) {
        pollUploadStatus(policyId);
      }
      if (trackInModal) {
        openIndexingModal(policyId);
      }
      const policiesView = document.getElementById('view-policies');
      if (policiesView && !policiesView.hidden) {
        loadPoliciesView({ silent: true });
      }
    } catch (err) {
      if (trackInUploadPanel && trainBtn) {
        trainBtn.disabled = false;
        trainBtn.textContent = 'START AI TRAINING';
      }
      callbacks.handleApiError(err, 'Failed to start AI training.');
    }
  }

  async function triggerRetryPolicy(policyId, { trackInUploadPanel = false, trackInModal = false } = {}) {
    callbacks.clearNotice();
    try {
      const res = await api.retryHrPolicy(policyId);
      callbacks.showNotice('info', res.message || 'Policy reprocessing started.');
      if (trackInUploadPanel) {
        pollUploadStatus(policyId);
      }
      if (trackInModal) {
        openIndexingModal(policyId);
      }
      const policiesView = document.getElementById('view-policies');
      if (policiesView && !policiesView.hidden) {
        loadPoliciesView({ silent: true });
      }
    } catch (err) {
      callbacks.handleApiError(err, 'Failed to trigger policy retry.');
    }
  }

  async function executeDeletePolicy(policyId) {
    callbacks.clearNotice();
    try {
      const res = await api.deleteHrPolicy(policyId);
      closeModal();
      callbacks.showNotice('success', res.message || 'Policy document deleted permanently.');
      callbacks.onPolicyDataChanged();
      if (activeUploadPolicyId === policyId) {
        activeUploadPolicyId = null;
        renderPipelineTracker(null);
      }
      const policiesView = document.getElementById('view-policies');
      if (policiesView && !policiesView.hidden) {
        loadPoliciesView();
      }
    } catch (err) {
      callbacks.handleApiError(err, 'Failed to delete policy document.');
    }
  }

  // =========================================================================
  // ENTERPRISE MODALS (PDF Viewer · Details & Chunks · Indexing Status)
  // =========================================================================

  function openModalShell({ title, subtitle, wide = false }) {
    stopModalPolling();
    pendingDeletePolicyId = null;

    const backdrop = document.getElementById('policyModalBackdrop');
    const dialog = document.getElementById('policyModalDialog');
    const titleEl = document.getElementById('policyModalTitle');
    const subEl = document.getElementById('policyModalSubtitle');
    const bodyEl = document.getElementById('policyModalBody');
    const footerEl = document.getElementById('policyModalFooter');

    if (!backdrop || !dialog) return null;

    dialog.classList.toggle('pm-modal--wide', wide);
    titleEl.textContent = title;
    subEl.textContent = subtitle || '';
    bodyEl.textContent = '';
    footerEl.textContent = '';

    backdrop.hidden = false;
    return { bodyEl, footerEl };
  }

  function closeModal() {
    stopModalPolling();
    activeModalPolicyId = null;
    pendingDeletePolicyId = null;
    const backdrop = document.getElementById('policyModalBackdrop');
    const bodyEl = document.getElementById('policyModalBody');
    if (bodyEl) bodyEl.textContent = '';
    if (backdrop) backdrop.hidden = true;
  }

  function openPdfViewerModal(policy) {
    activeModalPolicyId = policy.id;
    const shell = openModalShell({
      title: policy.title,
      subtitle: `${policy.policy_code} · v${policy.current_version} · ${policy.file_name || 'Policy PDF'}`,
      wide: true,
    });
    if (!shell) return;

    const iframe = document.createElement('iframe');
    iframe.className = 'pdf-viewer-frame';
    iframe.title = `${policy.title} PDF Preview`;
    iframe.src = api.getHrPolicyFileUrl(policy.id, 'inline');
    shell.bodyEl.appendChild(iframe);

    const leftInfo = document.createElement('span');
    leftInfo.className = 'cell-muted';
    leftInfo.style.fontSize = '0.8rem';
    leftInfo.textContent = `${policy.page_count || 0} pages · ${formatFileSize(policy.file_size_bytes)}`;

    const rightBtns = document.createElement('div');
    rightBtns.className = 'action-group';
    const dlLink = document.createElement('a');
    dlLink.className = 'btn-tangerine btn-sm';
    dlLink.href = api.getHrPolicyFileUrl(policy.id, 'attachment');
    dlLink.setAttribute('download', policy.file_name || `${policy.policy_code}.pdf`);
    dlLink.textContent = 'Download Original PDF';
    rightBtns.append(
      dlLink,
      createActionBtn('Close', 'btn-outline btn-sm', closeModal)
    );

    shell.footerEl.append(leftInfo, rightBtns);
  }

  function buildKvCard(label, value, isMono = false) {
    const box = document.createElement('div');
    box.className = 'detail-kv';
    const k = document.createElement('span');
    k.className = 'detail-k';
    k.textContent = label;
    const v = document.createElement('span');
    v.className = isMono ? 'detail-v cell-mono' : 'detail-v';
    v.textContent = value || '—';
    box.append(k, v);
    return box;
  }

  async function openDetailsModal(policyId) {
    activeModalPolicyId = policyId;
    const shell = openModalShell({
      title: 'Policy Document Details',
      subtitle: 'Loading document metadata and extracted chunks from SQLite...',
      wide: false,
    });
    if (!shell) return;

    const loadingP = document.createElement('p');
    loadingP.className = 'cell-muted';
    loadingP.textContent = 'Fetching full policy record...';
    shell.bodyEl.appendChild(loadingP);

    try {
      const data = await api.getHrPolicyDetail(policyId);
      const p = data.policy;
      const chunks = data.chunks || data.chunks_preview || [];
      const versions = data.versions || [];

      document.getElementById('policyModalTitle').textContent = p.title;
      document.getElementById('policyModalSubtitle').textContent =
        `${p.policy_code} · v${p.current_version} · ${p.category} · ${p.department || 'Company-Wide'}`;

      shell.bodyEl.textContent = '';

      // Metadata grid
      const grid = document.createElement('div');
      grid.className = 'detail-meta-grid';
      grid.append(
        buildKvCard('Processing Status', `${statusLabelText(p.processing_status)} (${p.processing_progress}%)`),
        buildKvCard('Effective Date', p.effective_date ? formatDate(p.effective_date) : 'Immediate'),
        buildKvCard('Uploaded On', formatDateTime(p.created_at)),
        buildKvCard('Uploaded By', p.uploaded_by),
        buildKvCard('Pages & Indexed Chunks', `${p.page_count || 0} pages · ${p.chunk_count || 0} chunks`),
        buildKvCard('Original File', `${p.file_name || 'N/A'} (${formatFileSize(p.file_size_bytes)})`),
        buildKvCard('Indexed At', p.indexed_at ? formatDateTime(p.indexed_at) : 'Pending'),
        buildKvCard('SHA-256 Hash', p.file_hash ? `${p.file_hash.slice(0, 20)}...` : '—', true),
        buildKvCard('Registry Status', p.status ? p.status.toUpperCase() : 'ACTIVE')
      );
      shell.bodyEl.appendChild(grid);

      if (p.description) {
        const descCard = document.createElement('div');
        descCard.className = 'detail-kv';
        const dk = document.createElement('span');
        dk.className = 'detail-k';
        dk.textContent = 'Policy Description';
        const dv = document.createElement('span');
        dv.className = 'detail-v';
        dv.style.fontWeight = '400';
        dv.textContent = p.description;
        descCard.append(dk, dv);
        shell.bodyEl.appendChild(descCard);
      }

      if (p.processing_error) {
        const errDiv = document.createElement('div');
        errDiv.className = 'pipeline-error-box';
        errDiv.textContent = `Last Processing Error: ${p.processing_error}`;
        shell.bodyEl.appendChild(errDiv);
      }

      // Extracted Chunks Preview (proves page numbers + section headings are preserved)
      const chunksHeading = document.createElement('div');
      chunksHeading.style.display = 'flex';
      chunksHeading.style.alignItems = 'center';
      chunksHeading.style.justifyContent = 'space-between';
      const chTitle = document.createElement('h4');
      chTitle.style.margin = '0';
      chTitle.style.fontFamily = 'var(--pm-font-display)';
      chTitle.style.fontSize = '0.96rem';
      chTitle.textContent = `Extracted Knowledge Chunks (${chunks.length} of ${p.chunk_count || 0} shown)`;
      chunksHeading.appendChild(chTitle);
      shell.bodyEl.appendChild(chunksHeading);

      if (chunks.length === 0) {
        const emptyChunks = document.createElement('p');
        emptyChunks.className = 'cell-muted';
        emptyChunks.style.margin = '0';
        emptyChunks.textContent = 'No extracted chunks available yet.';
        shell.bodyEl.appendChild(emptyChunks);
      } else {
        const list = document.createElement('div');
        list.className = 'chunk-preview-list';
        chunks.forEach((ch) => {
          const item = document.createElement('div');
          item.className = 'chunk-preview-item';
          const head = document.createElement('div');
          head.className = 'chunk-preview-head';
          const left = document.createElement('span');
          left.textContent = `Chunk #${ch.chunk_index + 1} · Page ${ch.page_number} · ${
            ch.section_heading || 'Document Content'
          }`;
          const right = document.createElement('span');
          right.className = 'cell-mono cell-muted';
          const chunkBody = ch.content || ch.chunk_text || '';
          right.textContent = ch.token_estimate
            ? `~${ch.token_estimate} tokens`
            : `${chunkBody.length} chars`;
          head.append(left, right);

          const body = document.createElement('p');
          body.className = 'chunk-preview-text';
          body.textContent = chunkBody;

          item.append(head, body);
          list.appendChild(item);
        });
        shell.bodyEl.appendChild(list);
      }

      // Version history summary
      if (versions.length > 0) {
        const verHead = document.createElement('h4');
        verHead.style.margin = '4px 0 0';
        verHead.style.fontFamily = 'var(--pm-font-display)';
        verHead.style.fontSize = '0.94rem';
        verHead.textContent = `Version History (${versions.length})`;
        shell.bodyEl.appendChild(verHead);

        versions.forEach((v) => {
          const vRow = document.createElement('div');
          vRow.className = 'detail-kv';
          vRow.style.flexDirection = 'row';
          vRow.style.justifyContent = 'space-between';
          vRow.style.alignItems = 'center';
          vRow.style.flexWrap = 'wrap';
          vRow.style.gap = '10px';
          const left = document.createElement('span');
          left.className = 'detail-v';
          left.textContent = `v${v.version} (${String(v.status || '').toUpperCase()} · ${String(v.approval_status || 'approved').replace(/_/g, ' ')}) — ${v.change_summary || 'Policy upload'}`;
          const right = document.createElement('div');
          right.className = 'action-group';
          const metaSpan = document.createElement('span');
          metaSpan.className = 'detail-k';
          metaSpan.textContent = `${v.uploaded_by} · ${formatDateTime(v.created_at)}`;
          right.appendChild(metaSpan);
          if (v.processing_status === 'ready' && v.status !== 'active') {
            right.appendChild(
              createActionBtn('Approve & Activate', 'btn-tangerine btn-sm', async () => {
                await executeApproveVersion(v.id, p.title, v.version);
                openDetailsModal(p.id);
              })
            );
          }
          vRow.append(left, right);
          shell.bodyEl.appendChild(vRow);
        });
      }

      // Footer Actions
      const leftFooter = document.createElement('div');
      leftFooter.className = 'action-group';
      attachTwoStepDeleteButton(leftFooter, p);

      const rightFooter = document.createElement('div');
      rightFooter.className = 'action-group';
      rightFooter.appendChild(
        createActionBtn('Update Existing Policy', 'btn-tangerine btn-sm', () => openUpdatePolicyModal(p))
      );
      if (p.file_name || p.stored_file_name) {
        rightFooter.appendChild(
          createActionBtn('View PDF', 'btn-emerald btn-sm', () => openPdfViewerModal(p))
        );
        const dl = document.createElement('a');
        dl.className = 'btn-outline btn-sm';
        dl.href = api.getHrPolicyFileUrl(p.id, 'attachment');
        dl.setAttribute('download', p.file_name || `${p.policy_code}.pdf`);
        dl.textContent = 'Download PDF';
        rightFooter.appendChild(dl);
      }
      rightFooter.appendChild(
        createActionBtn('Indexing Status', 'btn-outline btn-sm', () => openIndexingModal(p.id))
      );
      rightFooter.appendChild(createActionBtn('Close', 'btn-outline btn-sm', closeModal));

      shell.footerEl.append(leftFooter, rightFooter);
    } catch (err) {
      closeModal();
      callbacks.handleApiError(err, 'Unable to load policy document details.');
    }
  }

  function attachTwoStepDeleteButton(container, policy) {
    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'btn-danger-outline';
    deleteBtn.textContent = 'Delete Policy';
    deleteBtn.addEventListener('click', () => {
      if (pendingDeletePolicyId !== policy.id) {
        pendingDeletePolicyId = policy.id;
        deleteBtn.textContent = 'Confirm Permanent Delete?';
        return;
      }
      deleteBtn.disabled = true;
      deleteBtn.textContent = 'Deleting...';
      executeDeletePolicy(policy.id);
    });
    container.appendChild(deleteBtn);
  }

  async function openIndexingModal(policyId) {
    activeModalPolicyId = policyId;
    const shell = openModalShell({
      title: 'Indexing Pipeline Status',
      subtitle: 'Real-time extraction, embedding, and vector store status from SQLite',
      wide: false,
    });
    if (!shell) return;

    const renderIndexingState = async () => {
      try {
        const data = await api.getHrPolicyDetail(policyId);
        const p = data.policy;
        const runs = data.indexing_runs || [];

        if (activeModalPolicyId !== policyId) return;

        document.getElementById('policyModalTitle').textContent = `Indexing Status — ${p.title}`;
        document.getElementById('policyModalSubtitle').textContent =
          `${p.policy_code} · v${p.current_version} · ${p.file_name || 'PDF Document'}`;

        shell.bodyEl.textContent = '';

        // Progress summary
        const head = document.createElement('div');
        head.className = 'pipeline-progress-head';
        const statusWrap = document.createElement('div');
        statusWrap.appendChild(makeStatusSpan(statusLabelText(p.processing_status), statusTone(p.processing_status)));
        const pct = document.createElement('span');
        pct.className = 'cell-mono';
        pct.style.fontWeight = '700';
        pct.textContent = `${p.processing_progress || 0}%`;
        head.append(statusWrap, pct);

        const track = document.createElement('div');
        track.className = 'progress-track';
        const fill = document.createElement('div');
        fill.className = 'progress-fill';
        if (p.processing_status === 'ready') fill.classList.add('progress-fill--ready');
        if (p.processing_status === 'failed') fill.classList.add('progress-fill--failed');
        fill.style.width = `${Math.max(0, Math.min(100, p.processing_progress || 0))}%`;
        track.appendChild(fill);

        shell.bodyEl.append(head, track);

        // Step list
        const ul = document.createElement('ul');
        ul.className = 'pipeline-steps';
        const currentIdx = STEP_ORDER[p.processing_status] ?? 0;
        PROCESSING_STEPS.forEach((step, idx) => {
          const li = document.createElement('li');
          li.className = 'pipeline-step';
          let lbl = 'Pending';
          if (p.processing_status === 'failed') {
            if (idx === Math.floor((p.processing_progress || 0) / 20)) {
              li.classList.add('is-failed');
              lbl = 'Failed';
            } else if (idx < Math.floor((p.processing_progress || 0) / 20)) {
              li.classList.add('is-done');
              lbl = 'Completed';
            }
          } else if (p.processing_status === 'ready' || idx < currentIdx) {
            li.classList.add('is-done');
            lbl = 'Completed';
          } else if (idx === currentIdx) {
            li.classList.add('is-active');
            lbl = 'Running';
          }
          const l = document.createElement('span');
          l.textContent = `${idx + 1}. ${step.label}`;
          const r = document.createElement('span');
          r.className = 'cell-mono';
          r.style.fontSize = '0.75rem';
          r.textContent = lbl;
          li.append(l, r);
          ul.appendChild(li);
        });
        shell.bodyEl.appendChild(ul);

        if (p.processing_error) {
          const errBox = document.createElement('div');
          errBox.className = 'pipeline-error-box';
          errBox.textContent = p.processing_error;
          shell.bodyEl.appendChild(errBox);
        }

        // Indexing runs log
        if (runs.length > 0) {
          const runHead = document.createElement('h4');
          runHead.style.margin = '4px 0 0';
          runHead.style.fontFamily = 'var(--pm-font-display)';
          runHead.style.fontSize = '0.94rem';
          runHead.textContent = 'Indexing Runs Log';
          shell.bodyEl.appendChild(runHead);

          runs.forEach((run) => {
            const rItem = document.createElement('div');
            rItem.className = 'detail-kv';
            const top = document.createElement('div');
            top.style.display = 'flex';
            top.style.justifyContent = 'space-between';
            top.style.alignItems = 'center';
            const idLbl = document.createElement('span');
            idLbl.className = 'cell-mono';
            idLbl.style.fontSize = '0.78rem';
            idLbl.textContent = `Run #${run.id} · ${run.chunks_indexed} chunks`;
            top.append(
              idLbl,
              makeStatusSpan(
                run.status === 'completed' ? 'Completed' : run.status === 'failed' ? 'Failed' : 'Running',
                run.status === 'completed' ? 'ok' : run.status === 'failed' ? 'error' : 'warn'
              )
            );
            const msg = document.createElement('span');
            msg.className = 'detail-k';
            msg.textContent = `${run.detail || run.notes || ''} · ${formatDateTime(run.completed_at || run.started_at)}`;
            rItem.append(top, msg);
            shell.bodyEl.appendChild(rItem);
          });
        }

        // Footer
        shell.footerEl.textContent = '';
        const left = document.createElement('div');
        left.className = 'action-group';
        attachTwoStepDeleteButton(left, p);

        const right = document.createElement('div');
        right.className = 'action-group';
        if (p.processing_status === 'uploaded') {
          right.appendChild(
            createActionBtn('START AI TRAINING', 'btn-tangerine btn-sm', () =>
              triggerStartTraining(p.id, { trackInModal: true })
            )
          );
        } else if (p.processing_status === 'failed' || p.processing_status === 'ready') {
          right.appendChild(
            createActionBtn(
              p.processing_status === 'failed' ? 'Retry AI Training' : 'Re-Index Document',
              p.processing_status === 'failed' ? 'btn-tangerine btn-sm' : 'btn-outline btn-sm',
              () => triggerRetryPolicy(p.id, { trackInModal: true })
            )
          );
        }
        right.appendChild(
          createActionBtn('View Details & Chunks', 'btn-emerald btn-sm', () => openDetailsModal(p.id))
        );
        right.appendChild(createActionBtn('Close', 'btn-outline btn-sm', closeModal));
        shell.footerEl.append(left, right);

        if (ACTIVE_PROCESSING_STATES.has(p.processing_status)) {
          modalPollTimer = setTimeout(renderIndexingState, 750);
        } else {
          callbacks.onPolicyDataChanged();
        }
      } catch (err) {
        closeModal();
        callbacks.handleApiError(err, 'Failed to load indexing status.');
      }
    };

    renderIndexingState();
  }

  // =========================================================================
  // STAGE 4: UPDATE EXISTING POLICY (REVISED PDF UPLOAD + LIVE APPROVAL)
  // =========================================================================

  function openUpdatePolicyModal(policy) {
    activeModalPolicyId = policy.id;
    const shell = openModalShell({
      title: `Update Existing Policy — ${policy.title}`,
      subtitle: `${policy.policy_code} · Current active version: v${policy.current_version}`,
      wide: false,
    });
    if (!shell) return;

    let revFile = null;

    const infoBanner = document.createElement('div');
    infoBanner.className = 'modal-info-banner';
    infoBanner.textContent = `Previous version v${policy.current_version} will stay active for employees and remain preserved in Policy Version History until this new revision finishes indexing and is explicitly approved by HR.`;
    shell.bodyEl.appendChild(infoBanner);

    const errBox = document.createElement('div');
    errBox.className = 'pipeline-error-box';
    errBox.hidden = true;
    shell.bodyEl.appendChild(errBox);

    const form = document.createElement('form');
    form.style.display = 'flex';
    form.style.flexDirection = 'column';
    form.style.gap = '14px';

    const grid = document.createElement('div');
    grid.className = 'form-grid-2';

    const verField = document.createElement('div');
    verField.className = 'form-field';
    const verLabel = document.createElement('label');
    verLabel.setAttribute('for', 'revVersionInput');
    verLabel.textContent = 'New Version Number';
    const verInput = document.createElement('input');
    verInput.id = 'revVersionInput';
    verInput.type = 'text';
    verInput.className = 'form-control';
    verInput.value = suggestNextVersion(policy.current_version);
    verInput.placeholder = 'e.g. 2.0, 2.1';
    verInput.required = true;
    verField.append(verLabel, verInput);

    const dateField = document.createElement('div');
    dateField.className = 'form-field';
    const dateLabel = document.createElement('label');
    dateLabel.setAttribute('for', 'revEffectiveDateInput');
    dateLabel.textContent = 'Effective Date';
    const dateInput = document.createElement('input');
    dateInput.id = 'revEffectiveDateInput';
    dateInput.type = 'date';
    dateInput.className = 'form-control';
    dateInput.value = new Date().toISOString().slice(0, 10);
    dateField.append(dateLabel, dateInput);

    grid.append(verField, dateField);

    const sumField = document.createElement('div');
    sumField.className = 'form-field';
    const sumLabel = document.createElement('label');
    sumLabel.setAttribute('for', 'revSummaryInput');
    sumLabel.textContent = 'Change Summary';
    const sumInput = document.createElement('textarea');
    sumInput.id = 'revSummaryInput';
    sumInput.className = 'textarea-control';
    sumInput.placeholder = 'Describe what changed in this revision (e.g. Updated annual leave allowance and remote stipend)...';
    sumInput.required = true;
    sumField.append(sumLabel, sumInput);

    const hiddenFile = document.createElement('input');
    hiddenFile.type = 'file';
    hiddenFile.accept = 'application/pdf,.pdf';
    hiddenFile.hidden = true;

    const drop = document.createElement('div');
    drop.className = 'pdf-dropzone';
    drop.style.padding = '22px 18px';
    drop.tabIndex = 0;
    drop.setAttribute('role', 'button');
    const dropTitle = document.createElement('div');
    dropTitle.className = 'dropzone-title';
    dropTitle.style.fontSize = '0.96rem';
    dropTitle.textContent = 'Drop revised Policy PDF here or click to browse';
    const dropSub = document.createElement('div');
    dropSub.className = 'dropzone-sub';
    dropSub.textContent = 'Valid PDF only · Max 20 MB';
    drop.append(dropTitle, dropSub);

    const fileBar = document.createElement('div');
    fileBar.className = 'selected-file-bar';
    fileBar.hidden = true;
    const fileInfo = document.createElement('div');
    fileInfo.className = 'selected-file-info';
    const fileNameSpan = document.createElement('span');
    fileNameSpan.className = 'selected-file-name';
    const fileSizeSpan = document.createElement('span');
    fileSizeSpan.className = 'selected-file-size';
    fileInfo.append(fileNameSpan, fileSizeSpan);
    const clearBtn = createActionBtn('Remove', 'btn-outline btn-sm', () => {
      revFile = null;
      hiddenFile.value = '';
      fileBar.hidden = true;
    });
    fileBar.append(fileInfo, clearBtn);

    const setRevFile = (f) => {
      errBox.hidden = true;
      if (!f) return;
      if (!f.name.toLowerCase().endsWith('.pdf')) {
        errBox.hidden = false;
        errBox.textContent = 'Only PDF (.pdf) documents are allowed for policy revisions.';
        return;
      }
      if (f.size === 0 || f.size > MAX_PDF_BYTES) {
        errBox.hidden = false;
        errBox.textContent = 'PDF file must be non-empty and under 20 MB.';
        return;
      }
      revFile = f;
      fileNameSpan.textContent = f.name;
      fileSizeSpan.textContent = `${formatFileSize(f.size)} · Revised PDF`;
      fileBar.hidden = false;
    };

    drop.addEventListener('click', () => hiddenFile.click());
    drop.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        hiddenFile.click();
      }
    });
    ['dragenter', 'dragover'].forEach((evt) => {
      drop.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        drop.classList.add('is-dragover');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      drop.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        drop.classList.remove('is-dragover');
      });
    });
    drop.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        setRevFile(e.dataTransfer.files[0]);
      }
    });
    hiddenFile.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) setRevFile(e.target.files[0]);
    });

    form.append(grid, sumField, hiddenFile, drop, fileBar);
    shell.bodyEl.appendChild(form);

    const submitBtn = document.createElement('button');
    submitBtn.type = 'button';
    submitBtn.className = 'btn-tangerine btn-sm';
    submitBtn.textContent = 'Upload Revised PDF';

    const leftFooter = document.createElement('span');
    leftFooter.className = 'cell-muted';
    leftFooter.style.fontSize = '0.8rem';
    leftFooter.textContent = 'Step 1: Upload PDF · Step 2: START AI TRAINING · Step 3: Approve.';

    const rightFooter = document.createElement('div');
    rightFooter.className = 'action-group';
    rightFooter.append(createActionBtn('Cancel', 'btn-outline btn-sm', closeModal), submitBtn);
    shell.footerEl.append(leftFooter, rightFooter);

    submitBtn.addEventListener('click', async () => {
      errBox.hidden = true;
      const versionVal = verInput.value.trim();
      const effectiveVal = dateInput.value.trim();
      const summaryVal = sumInput.value.trim();

      if (!versionVal) {
        errBox.hidden = false;
        errBox.textContent = 'Please enter a new version number (e.g. 2.0).';
        return;
      }
      if (summaryVal.length < 3) {
        errBox.hidden = false;
        errBox.textContent = 'Please enter a short summary describing the policy changes.';
        return;
      }
      if (!revFile) {
        errBox.hidden = false;
        errBox.textContent = 'Please select or drop the revised PDF document.';
        return;
      }

      submitBtn.disabled = true;
      submitBtn.textContent = 'Uploading Revision...';
      try {
        const fd = new FormData();
        fd.append('version', versionVal);
        fd.append('effective_date', effectiveVal);
        fd.append('change_summary', summaryVal);
        fd.append('auto_index', 'false');
        fd.append('file', revFile, revFile.name);

        const res = await api.uploadPolicyRevision(policy.id, fd);
        callbacks.onPolicyDataChanged();
        openVersionProgressModal(res.version.id, policy);
      } catch (err) {
        errBox.hidden = false;
        errBox.textContent = (err && err.message) || 'Failed to upload revised policy PDF.';
        submitBtn.disabled = false;
        submitBtn.textContent = 'Upload Revised PDF';
      }
    });
  }

  function openVersionProgressModal(versionId, parentPolicy) {
    const shell = openModalShell({
      title: `Policy Revision — ${parentPolicy.title}`,
      subtitle: 'Start AI training to index this revision safely before HR approval.',
      wide: false,
    });
    if (!shell) return;

    const renderTick = async () => {
      try {
        const st = await api.getHrPolicyVersionStatus(versionId);
        document.getElementById('policyModalTitle').textContent = `${st.policy_name} — v${st.version}`;
        document.getElementById('policyModalSubtitle').textContent =
          `${st.policy_code} · Status: ${String(st.status).toUpperCase()} · Approval: ${String(st.approval_status).replace(/_/g, ' ')}`;

        shell.bodyEl.textContent = '';

        const banner = document.createElement('div');
        banner.className = 'modal-info-banner';
        if (st.status === 'active') {
          banner.textContent = `Version v${st.version} is now APPROVED and ACTIVE. Employees will retrieve answers exclusively from this version.`;
        } else if (st.processing_status === 'uploaded') {
          banner.textContent = `Revised PDF v${st.version} uploaded and saved locally. Click "START AI TRAINING" below to extract text, generate embeddings, and index it while keeping the previous version active for employees.`;
        } else if (st.processing_status === 'ready') {
          banner.textContent = `AI STATUS: READY for revision v${st.version} (${st.page_count} pages, ${st.chunk_count} chunks · ${st.embedding_model || 'all-MiniLM-L6-v2'}). Click "Approve & Activate v${st.version}" below to switch employees to this version and archive the previous version.`;
        } else if (st.processing_status === 'failed') {
          banner.textContent = `Revision v${st.version} failed to index. Your previous active version remains 100% active and unaffected for employees.`;
        } else {
          banner.textContent = `Indexing revision v${st.version} in the background. The previous active version remains live for employees until HR approves this update.`;
        }
        shell.bodyEl.appendChild(banner);

        const head = document.createElement('div');
        head.className = 'pipeline-progress-head';
        const statusWrap = document.createElement('div');
        statusWrap.appendChild(makeStatusSpan(statusLabelText(st.processing_status), statusTone(st.processing_status)));
        const pct = document.createElement('span');
        pct.className = 'cell-mono';
        pct.style.fontWeight = '700';
        pct.textContent = `${st.processing_progress || 0}%`;
        head.append(statusWrap, pct);

        const track = document.createElement('div');
        track.className = 'progress-track';
        const fill = document.createElement('div');
        fill.className = 'progress-fill';
        if (st.processing_status === 'ready') fill.classList.add('progress-fill--ready');
        if (st.processing_status === 'failed') fill.classList.add('progress-fill--failed');
        fill.style.width = `${Math.max(0, Math.min(100, st.processing_progress || 0))}%`;
        track.appendChild(fill);
        shell.bodyEl.append(head, track);

        if (st.processing_status === 'uploaded') {
          const cta = document.createElement('div');
          cta.className = 'train-cta-box';
          const trainRevBtn = document.createElement('button');
          trainRevBtn.type = 'button';
          trainRevBtn.className = 'btn-train-hero';
          trainRevBtn.textContent = 'START AI TRAINING';
          trainRevBtn.addEventListener('click', async () => {
            trainRevBtn.disabled = true;
            trainRevBtn.textContent = 'STARTING AI TRAINING...';
            try {
              await api.trainHrPolicyVersion(st.id);
              renderTick();
            } catch (err) {
              trainRevBtn.disabled = false;
              trainRevBtn.textContent = 'START AI TRAINING';
              callbacks.handleApiError(err, 'Failed to start AI training for revision.');
            }
          });
          cta.appendChild(trainRevBtn);
          shell.bodyEl.appendChild(cta);
        }

        if (st.processing_error) {
          const errDiv = document.createElement('div');
          errDiv.className = 'pipeline-error-box';
          errDiv.textContent = st.processing_error;
          shell.bodyEl.appendChild(errDiv);
        }

        shell.footerEl.textContent = '';
        const left = document.createElement('div');
        left.className = 'action-group';
        left.appendChild(
          createActionBtn('Open Version History', 'btn-outline btn-sm', () => {
            closeModal();
            callbacks.navigateTo('versions', { policyId: st.policy_id });
          })
        );

        const right = document.createElement('div');
        right.className = 'action-group';
        if (st.processing_status === 'ready' && st.status !== 'active') {
          const approveBtn = createActionBtn(
            `Approve & Activate v${st.version}`,
            'btn-tangerine btn-sm',
            async () => {
              approveBtn.disabled = true;
              approveBtn.textContent = 'Activating...';
              const ok = await executeApproveVersion(st.id, st.policy_name, st.version);
              if (ok) {
                closeModal();
              } else {
                approveBtn.disabled = false;
                approveBtn.textContent = `Approve & Activate v${st.version}`;
              }
            }
          );
          right.appendChild(approveBtn);
        } else if (st.processing_status === 'failed') {
          right.appendChild(
            createActionBtn('Retry AI Training', 'btn-tangerine btn-sm', async () => {
              await api.retryHrPolicyVersion(st.id);
              renderTick();
            })
          );
        }
        right.appendChild(createActionBtn('Close', 'btn-outline btn-sm', closeModal));
        shell.footerEl.append(left, right);

        if (ACTIVE_PROCESSING_STATES.has(st.processing_status)) {
          modalPollTimer = setTimeout(renderTick, 650);
        } else {
          callbacks.onPolicyDataChanged();
          const policiesView = document.getElementById('view-policies');
          if (policiesView && !policiesView.hidden) loadPoliciesView({ silent: true });
        }
      } catch (err) {
        closeModal();
        callbacks.handleApiError(err, 'Failed to read revision indexing status.');
      }
    };

    renderTick();
  }

  async function executeApproveVersion(versionId, policyName, versionLabel) {
    callbacks.clearNotice();
    try {
      const res = await api.approveHrPolicyVersion(versionId);
      callbacks.showNotice(
        'success',
        res.message || `Version v${versionLabel} of "${policyName}" is now active.`
      );
      callbacks.onPolicyDataChanged();
      const policiesView = document.getElementById('view-policies');
      if (policiesView && !policiesView.hidden) loadPoliciesView({ silent: true });
      const versionsView = document.getElementById('view-versions');
      if (versionsView && !versionsView.hidden) loadVersionsView({ silent: true });
      return true;
    } catch (err) {
      callbacks.handleApiError(err, 'Unable to approve and activate policy version.');
      return false;
    }
  }

  // =========================================================================
  // STAGE 4: POLICY VERSION HISTORY VIEW + COMPARE + ARCHIVED PDF ACCESS
  // =========================================================================

  function populateCompareDropdowns(versions) {
    const leftSel = document.getElementById('compareLeftSelect');
    const rightSel = document.getElementById('compareRightSelect');
    if (!leftSel || !rightSel) return;

    const prevLeft = leftSel.value;
    const prevRight = rightSel.value;

    leftSel.textContent = '';
    rightSel.textContent = '';

    const defL = document.createElement('option');
    defL.value = '';
    defL.textContent = 'Select baseline version...';
    leftSel.appendChild(defL);

    const defR = document.createElement('option');
    defR.value = '';
    defR.textContent = 'Select revised version...';
    rightSel.appendChild(defR);

    versions.forEach((v) => {
      const label = `${v.policy_name} · v${v.version} (${String(v.status).toUpperCase()})`;
      const o1 = document.createElement('option');
      o1.value = String(v.id);
      o1.textContent = label;
      leftSel.appendChild(o1);

      const o2 = document.createElement('option');
      o2.value = String(v.id);
      o2.textContent = label;
      rightSel.appendChild(o2);
    });

    if (prevLeft && versions.some((v) => String(v.id) === prevLeft)) leftSel.value = prevLeft;
    if (prevRight && versions.some((v) => String(v.id) === prevRight)) rightSel.value = prevRight;

    // Auto-select two versions from the same policy if nothing chosen yet
    if (!leftSel.value && !rightSel.value && versions.length >= 2) {
      const byPolicy = new Map();
      for (const v of versions) {
        if (!byPolicy.has(v.policy_id)) byPolicy.set(v.policy_id, []);
        byPolicy.get(v.policy_id).push(v);
      }
      for (const list of byPolicy.values()) {
        if (list.length >= 2) {
          rightSel.value = String(list[0].id); // newest
          leftSel.value = String(list[1].id); // previous
          break;
        }
      }
    }
  }

  function renderVersionsTable(rows) {
    const tbody = document.getElementById('versionsTableBody');
    if (!tbody) return;
    tbody.textContent = '';

    if (rows.length === 0) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 8;
      const box = document.createElement('div');
      box.className = 'empty-state';
      const title = document.createElement('div');
      title.className = 'empty-state-title';
      title.textContent = 'No policy versions match this filter';
      const desc = document.createElement('div');
      desc.className = 'empty-state-desc';
      desc.textContent =
        'Upload a new policy or revise an existing policy from Policy Management to track version history.';
      box.append(title, desc);
      td.appendChild(box);
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    rows.forEach((v) => {
      const tr = document.createElement('tr');

      // 1. Policy Name + summary
      const tdName = document.createElement('td');
      const nameDiv = document.createElement('div');
      nameDiv.style.fontWeight = '600';
      nameDiv.style.color = 'var(--pm-ink-900)';
      nameDiv.textContent = v.policy_name;
      const sumDiv = document.createElement('div');
      sumDiv.className = 'cell-muted';
      sumDiv.style.fontSize = '0.76rem';
      sumDiv.textContent = `${v.policy_code} · ${v.change_summary || 'Policy upload'}`;
      tdName.append(nameDiv, sumDiv);

      // 2. Version
      const tdVer = document.createElement('td');
      tdVer.className = 'cell-mono';
      tdVer.style.fontWeight = '600';
      tdVer.textContent = `v${v.version}`;

      // 3. Upload Date
      const tdUpload = document.createElement('td');
      tdUpload.className = 'cell-muted tabular-nums';
      tdUpload.textContent = formatDate(v.created_at);

      // 4. Effective Date
      const tdEff = document.createElement('td');
      tdEff.className = 'cell-muted tabular-nums';
      tdEff.textContent = v.effective_date ? formatDate(v.effective_date) : 'Immediate';

      // 5. Approval Status
      const tdApproval = document.createElement('td');
      const appr = v.approval_status || (v.status === 'active' ? 'approved' : 'pending_approval');
      const apprLabel =
        appr === 'approved' ? 'Approved' : appr === 'rejected' ? 'Rejected' : 'Pending Approval';
      const apprTone = appr === 'approved' ? 'ok' : appr === 'rejected' ? 'error' : 'warn';
      tdApproval.appendChild(makeStatusSpan(apprLabel, apprTone));
      if (v.approved_by) {
        const byLine = document.createElement('div');
        byLine.className = 'cell-muted';
        byLine.style.fontSize = '0.73rem';
        byLine.style.marginTop = '3px';
        byLine.textContent = `By ${v.approved_by}`;
        tdApproval.appendChild(byLine);
      }

      // 6. Active/Archived + Processing Status
      const tdState = document.createElement('td');
      const stateWrap = document.createElement('div');
      stateWrap.style.display = 'flex';
      stateWrap.style.flexDirection = 'column';
      stateWrap.style.gap = '4px';

      const lifecycleRow = document.createElement('div');
      lifecycleRow.style.display = 'flex';
      lifecycleRow.style.gap = '6px';
      lifecycleRow.style.flexWrap = 'wrap';
      const lcTone = v.status === 'active' ? 'ok' : v.status === 'archived' ? 'muted' : 'warn';
      const lcLabel =
        v.status === 'active' ? 'Active' : v.status === 'archived' ? 'Archived' : 'Draft';
      lifecycleRow.appendChild(makeStatusSpan(lcLabel, lcTone));

      const pStatus = v.processing_status || 'ready';
      if (pStatus !== 'ready') {
        lifecycleRow.appendChild(makeStatusSpan(statusLabelText(pStatus), statusTone(pStatus)));
      }
      stateWrap.appendChild(lifecycleRow);

      const metaLine = document.createElement('span');
      metaLine.className = 'cell-muted';
      metaLine.style.fontSize = '0.73rem';
      if (pStatus === 'ready') {
        metaLine.textContent = `${v.page_count || 0} pages · ${v.chunk_count || 0} chunks`;
      } else if (pStatus === 'failed') {
        metaLine.style.color = 'var(--pm-error)';
        metaLine.textContent = (v.processing_error || 'Indexing failed').slice(0, 48);
      } else {
        metaLine.textContent = `Indexing ${v.processing_progress || 0}%...`;
      }
      stateWrap.appendChild(metaLine);
      tdState.appendChild(stateWrap);

      // 7. Uploaded By
      const tdBy = document.createElement('td');
      tdBy.className = 'cell-muted';
      tdBy.textContent = v.uploaded_by || 'HR Admin';

      // 8. Actions
      const tdActions = document.createElement('td');
      tdActions.style.textAlign = 'right';
      const group = document.createElement('div');
      group.className = 'action-group';
      group.style.justifyContent = 'flex-end';
      group.style.flexWrap = 'wrap';

      if (pStatus === 'uploaded') {
        group.appendChild(
          createActionBtn('Start AI Training', 'btn-tangerine btn-sm', async () => {
            try {
              const res = await api.trainHrPolicyVersion(v.id);
              callbacks.showNotice('info', res.message || 'AI training started for policy revision.');
              loadVersionsView({ silent: true });
            } catch (err) {
              callbacks.handleApiError(err, 'Failed to start AI training for revision.');
            }
          })
        );
      } else if (pStatus === 'ready' && v.status !== 'active') {
        const approveBtn = document.createElement('button');
        approveBtn.type = 'button';
        approveBtn.className = 'btn-tangerine btn-sm';
        approveBtn.textContent = v.status === 'archived' ? 'Restore & Activate' : 'Approve & Activate';
        approveBtn.addEventListener('click', async () => {
          if (pendingApproveVersionId !== v.id) {
            pendingApproveVersionId = v.id;
            approveBtn.textContent = `Confirm Activate v${v.version}?`;
            return;
          }
          pendingApproveVersionId = null;
          approveBtn.disabled = true;
          approveBtn.textContent = 'Activating...';
          await executeApproveVersion(v.id, v.policy_name, v.version);
        });
        group.appendChild(approveBtn);
      } else if (pStatus === 'failed') {
        group.appendChild(
          createActionBtn('Retry', 'btn-tangerine btn-sm', async () => {
            try {
              const res = await api.retryHrPolicyVersion(v.id);
              callbacks.showNotice('info', res.message || 'Version re-indexing started.');
              loadVersionsView({ silent: true });
            } catch (err) {
              callbacks.handleApiError(err, 'Failed to retry version indexing.');
            }
          })
        );
      }

      group.appendChild(
        createActionBtn('View PDF', 'btn-outline btn-sm', () => openVersionPdfModal(v))
      );
      group.appendChild(
        createActionBtn('Details', 'btn-outline btn-sm', () => openVersionDetailsModal(v.id))
      );

      const dl = document.createElement('a');
      dl.className = 'btn-outline btn-sm';
      dl.href = api.getHrPolicyVersionFileUrl(v.id, 'attachment');
      dl.setAttribute('download', v.file_name || `${v.policy_code}_v${v.version}.pdf`);
      dl.textContent = 'Download';
      group.appendChild(dl);

      tdActions.appendChild(group);
      tr.append(tdName, tdVer, tdUpload, tdEff, tdApproval, tdState, tdBy, tdActions);
      tbody.appendChild(tr);
    });
  }

  async function loadVersionsView({ policyId = undefined, silent = false } = {}) {
    stopVersionPolling();
    pendingApproveVersionId = null;

    const policySel = document.getElementById('versionPolicyFilter');
    if (policyId !== undefined) {
      versionPolicyFilterId = policyId ? String(policyId) : '';
    }

    const tbody = document.getElementById('versionsTableBody');
    if (!silent && tbody) {
      tbody.textContent = '';
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 8;
      td.className = 'cell-muted';
      td.textContent = 'Loading policy version history...';
      tr.appendChild(td);
      tbody.appendChild(tr);
    }

    try {
      // Populate policy dropdown filter
      if (policySel) {
        const pList = await api.getHrPolicies({});
        const policies = pList.policies || [];
        policySel.textContent = '';
        const allOpt = document.createElement('option');
        allOpt.value = '';
        allOpt.textContent = 'All Policies';
        policySel.appendChild(allOpt);
        policies.forEach((p) => {
          const opt = document.createElement('option');
          opt.value = String(p.id);
          opt.textContent = `${p.title} (${p.policy_code})`;
          policySel.appendChild(opt);
        });
        policySel.value = versionPolicyFilterId;
      }

      const searchEl = document.getElementById('versionSearchInput');
      const search = searchEl ? searchEl.value.trim() : '';
      const data = await api.getHrPolicyVersions({
        policy_id: versionPolicyFilterId || undefined,
        status: versionStatusFilter,
        search,
      });

      loadedVersions = data.versions || [];
      renderVersionsTable(loadedVersions);
      populateCompareDropdowns(loadedVersions);

      const hasInFlight = loadedVersions.some((v) =>
        ACTIVE_PROCESSING_STATES.has(v.processing_status)
      );
      if (hasInFlight) {
        versionPollTimer = setTimeout(() => {
          const view = document.getElementById('view-versions');
          if (view && !view.hidden) loadVersionsView({ silent: true });
        }, 1200);
      }
    } catch (err) {
      callbacks.handleApiError(err, 'Failed to load policy version history.');
    }
  }

  function openVersionPdfModal(versionObj) {
    const shell = openModalShell({
      title: `${versionObj.policy_name} — v${versionObj.version}`,
      subtitle: `${versionObj.policy_code} · ${String(versionObj.status).toUpperCase()} · ${versionObj.file_name || 'Policy PDF'}`,
      wide: true,
    });
    if (!shell) return;

    const iframe = document.createElement('iframe');
    iframe.className = 'pdf-viewer-frame';
    iframe.title = `${versionObj.policy_name} v${versionObj.version} PDF Preview`;
    iframe.src = api.getHrPolicyVersionFileUrl(versionObj.id, 'inline');
    shell.bodyEl.appendChild(iframe);

    const leftInfo = document.createElement('span');
    leftInfo.className = 'cell-muted';
    leftInfo.style.fontSize = '0.8rem';
    leftInfo.textContent = `${versionObj.page_count || 0} pages · ${formatFileSize(versionObj.file_size_bytes)} · Uploaded ${formatDate(versionObj.created_at)}`;

    const rightBtns = document.createElement('div');
    rightBtns.className = 'action-group';
    const dlLink = document.createElement('a');
    dlLink.className = 'btn-tangerine btn-sm';
    dlLink.href = api.getHrPolicyVersionFileUrl(versionObj.id, 'attachment');
    dlLink.setAttribute('download', versionObj.file_name || `${versionObj.policy_code}_v${versionObj.version}.pdf`);
    dlLink.textContent = 'Download Version PDF';
    rightBtns.append(dlLink, createActionBtn('Close', 'btn-outline btn-sm', closeModal));
    shell.footerEl.append(leftInfo, rightBtns);
  }

  async function openVersionDetailsModal(versionId) {
    const shell = openModalShell({
      title: 'Policy Version Details',
      subtitle: 'Loading version metadata and extracted chunks...',
      wide: false,
    });
    if (!shell) return;

    const loadingP = document.createElement('p');
    loadingP.className = 'cell-muted';
    loadingP.textContent = 'Loading version record...';
    shell.bodyEl.appendChild(loadingP);

    try {
      const data = await api.getHrPolicyVersionDetail(versionId);
      const v = data.version;
      const chunks = data.chunks || [];

      document.getElementById('policyModalTitle').textContent = `${v.policy_name} — v${v.version}`;
      document.getElementById('policyModalSubtitle').textContent =
        `${v.policy_code} · ${v.category} · ${String(v.status).toUpperCase()} (${String(v.approval_status || '').replace(/_/g, ' ')})`;

      shell.bodyEl.textContent = '';

      const grid = document.createElement('div');
      grid.className = 'detail-meta-grid';
      grid.append(
        buildKvCard('Lifecycle Status', String(v.status || 'draft').toUpperCase()),
        buildKvCard('Approval Status', String(v.approval_status || 'pending_approval').replace(/_/g, ' ').toUpperCase()),
        buildKvCard('Approved By', v.approved_by ? `${v.approved_by} (${formatDate(v.approved_at)})` : 'Not approved yet'),
        buildKvCard('Effective Date', v.effective_date ? formatDate(v.effective_date) : 'Immediate'),
        buildKvCard('Uploaded By', `${v.uploaded_by} · ${formatDateTime(v.created_at)}`),
        buildKvCard('Indexing Status', `${statusLabelText(v.processing_status)} (${v.page_count || 0} pages · ${v.chunk_count || 0} chunks)`)
      );
      shell.bodyEl.appendChild(grid);

      if (v.change_summary) {
        shell.bodyEl.appendChild(buildKvCard('Change Summary', v.change_summary));
      }

      if (v.processing_error) {
        const errBox = document.createElement('div');
        errBox.className = 'pipeline-error-box';
        errBox.textContent = `Indexing Error: ${v.processing_error}`;
        shell.bodyEl.appendChild(errBox);
      }

      const chHead = document.createElement('h4');
      chHead.style.margin = '4px 0 0';
      chHead.style.fontFamily = 'var(--pm-font-display)';
      chHead.style.fontSize = '0.96rem';
      chHead.textContent = `Version Chunks (${chunks.length} shown)`;
      shell.bodyEl.appendChild(chHead);

      if (chunks.length === 0) {
        const emptyP = document.createElement('p');
        emptyP.className = 'cell-muted';
        emptyP.textContent = 'No extracted chunks available for this version yet.';
        shell.bodyEl.appendChild(emptyP);
      } else {
        const list = document.createElement('div');
        list.className = 'chunk-preview-list';
        chunks.forEach((ch) => {
          const item = document.createElement('div');
          item.className = 'chunk-preview-item';
          const head = document.createElement('div');
          head.className = 'chunk-preview-head';
          const l = document.createElement('span');
          l.textContent = `Chunk #${ch.chunk_index + 1} · Page ${ch.page_number} · ${ch.section_heading || 'Document Content'}`;
          const r = document.createElement('span');
          r.className = 'cell-mono cell-muted';
          r.textContent = ch.is_active_version ? 'ACTIVE IN AI' : 'ARCHIVED / INACTIVE';
          head.append(l, r);
          const body = document.createElement('p');
          body.className = 'chunk-preview-text';
          body.textContent = ch.content || '';
          item.append(head, body);
          list.appendChild(item);
        });
        shell.bodyEl.appendChild(list);
      }

      const leftF = document.createElement('div');
      leftF.className = 'action-group';
      const dl = document.createElement('a');
      dl.className = 'btn-outline btn-sm';
      dl.href = api.getHrPolicyVersionFileUrl(v.id, 'attachment');
      dl.setAttribute('download', v.file_name || `${v.policy_code}_v${v.version}.pdf`);
      dl.textContent = 'Download Version PDF';
      leftF.append(
        createActionBtn('View PDF', 'btn-emerald btn-sm', () => openVersionPdfModal(v)),
        dl
      );

      const rightF = document.createElement('div');
      rightF.className = 'action-group';
      if (v.processing_status === 'ready' && v.status !== 'active') {
        rightF.appendChild(
          createActionBtn('Approve & Activate Version', 'btn-tangerine btn-sm', async () => {
            const ok = await executeApproveVersion(v.id, v.policy_name, v.version);
            if (ok) closeModal();
          })
        );
      } else if (v.processing_status === 'failed') {
        rightF.appendChild(
          createActionBtn('Retry Indexing', 'btn-tangerine btn-sm', async () => {
            await api.retryHrPolicyVersion(v.id);
            closeModal();
            loadVersionsView({ silent: true });
          })
        );
      }
      rightF.appendChild(createActionBtn('Close', 'btn-outline btn-sm', closeModal));
      shell.footerEl.append(leftF, rightF);
    } catch (err) {
      closeModal();
      callbacks.handleApiError(err, 'Failed to load policy version details.');
    }
  }

  async function openCompareVersionsModal(leftId, rightId) {
    if (!leftId || !rightId) {
      callbacks.showNotice('error', 'Select two different policy versions to compare.');
      return;
    }
    if (String(leftId) === String(rightId)) {
      callbacks.showNotice('error', 'Choose two distinct versions to compare side by side.');
      return;
    }

    const shell = openModalShell({
      title: 'Policy Version Comparison',
      subtitle: 'Comparing document structure, headings, and page counts...',
      wide: true,
    });
    if (!shell) return;

    try {
      const data = await api.compareHrPolicyVersions(leftId, rightId);
      const { left, right, diff } = data;

      document.getElementById('policyModalTitle').textContent =
        `Compare: v${left.version} vs v${right.version}`;
      document.getElementById('policyModalSubtitle').textContent =
        `${left.policy_name} (${left.policy_code}) — Side-by-Side Revision Diff`;

      shell.bodyEl.textContent = '';

      // Summary delta banner
      const deltaBar = document.createElement('div');
      deltaBar.className = 'detail-meta-grid';
      const fmtDelta = (n) => (n > 0 ? `+${n}` : String(n));
      deltaBar.append(
        buildKvCard('Page Count Delta', `${left.page_count} → ${right.page_count} (${fmtDelta(diff.page_delta)} pages)`),
        buildKvCard('Chunk Count Delta', `${left.chunk_count} → ${right.chunk_count} (${fmtDelta(diff.chunk_delta)} chunks)`),
        buildKvCard('Section Heading Changes', `+${diff.added_headings.length} added · -${diff.removed_headings.length} removed · ${diff.retained_headings.length} retained`)
      );
      shell.bodyEl.appendChild(deltaBar);

      // Side-by-side metadata cards
      const grid = document.createElement('div');
      grid.className = 'compare-grid';

      const buildCol = (vObj, label) => {
        const col = document.createElement('div');
        col.className = 'compare-col';
        const title = document.createElement('strong');
        title.textContent = `${label}: ${vObj.policy_name} v${vObj.version}`;
        const meta = document.createElement('span');
        meta.className = 'cell-muted';
        meta.style.fontSize = '0.8rem';
        meta.textContent = `Status: ${String(vObj.status).toUpperCase()} · Approval: ${String(vObj.approval_status || '').replace(/_/g, ' ')} · Effective: ${vObj.effective_date || 'Immediate'}`;
        const sum = document.createElement('div');
        sum.style.fontSize = '0.83rem';
        sum.textContent = `Summary: ${vObj.change_summary || '—'}`;
        const headTitle = document.createElement('span');
        headTitle.className = 'detail-k';
        headTitle.textContent = `Extracted Section Headings (${(vObj.headings || []).length})`;
        const list = document.createElement('div');
        list.className = 'diff-section-list';
        (vObj.headings || []).forEach((h) => {
          const item = document.createElement('div');
          item.className = 'diff-item diff-item--retained';
          item.textContent = h;
          list.appendChild(item);
        });
        col.append(title, meta, sum, headTitle, list);
        return col;
      };

      grid.append(buildCol(left, 'Baseline'), buildCol(right, 'Revised'));
      shell.bodyEl.appendChild(grid);

      // Added & Removed Section Diffs
      if (diff.added_headings.length > 0 || diff.removed_headings.length > 0) {
        const diffTitle = document.createElement('h4');
        diffTitle.style.margin = '4px 0 0';
        diffTitle.style.fontFamily = 'var(--pm-font-display)';
        diffTitle.textContent = 'Detected Structural Differences';
        shell.bodyEl.appendChild(diffTitle);

        const diffList = document.createElement('div');
        diffList.className = 'diff-section-list';
        diff.added_headings.forEach((h) => {
          const d = document.createElement('div');
          d.className = 'diff-item diff-item--added';
          d.textContent = `+ Added in v${right.version}: ${h}`;
          diffList.appendChild(d);
        });
        diff.removed_headings.forEach((h) => {
          const d = document.createElement('div');
          d.className = 'diff-item diff-item--removed';
          d.textContent = `- Removed since v${left.version}: ${h}`;
          diffList.appendChild(d);
        });
        shell.bodyEl.appendChild(diffList);
      }

      const leftF = document.createElement('span');
      leftF.className = 'cell-muted';
      leftF.style.fontSize = '0.8rem';
      leftF.textContent = 'Both original PDFs remain preserved in local storage.';
      const rightF = document.createElement('div');
      rightF.className = 'action-group';
      rightF.appendChild(createActionBtn('Close', 'btn-outline btn-sm', closeModal));
      shell.footerEl.append(leftF, rightF);
    } catch (err) {
      closeModal();
      callbacks.handleApiError(err, 'Failed to compare policy versions.');
    }
  }

  // =========================================================================
  // EVENT BINDINGS & INITIALIZATION
  // =========================================================================

  function bindEvents() {
    if (isInitialized) return;
    isInitialized = true;

    // Filter segmented buttons on Policy Management view
    document.querySelectorAll('[data-policy-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        currentFilter = btn.getAttribute('data-policy-filter');
        document.querySelectorAll('[data-policy-filter]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        loadPoliciesView();
      });
    });

    // View mode toggle (Table vs Document Cards)
    document.querySelectorAll('[data-policy-view-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        currentViewMode = btn.getAttribute('data-policy-view-mode');
        applyPolicyViewMode();
      });
    });

    const searchInput = document.getElementById('policySearchInput');
    if (searchInput) {
      let searchDebounce = null;
      searchInput.addEventListener('input', () => {
        clearTimeout(searchDebounce);
        searchDebounce = setTimeout(() => loadPoliciesView({ silent: true }), 180);
      });
    }

    const refreshBtn = document.getElementById('refreshPoliciesBtn');
    if (refreshBtn) {
      refreshBtn.addEventListener('click', () => loadPoliciesView());
    }

    // Stage 4: Policy Version History controls
    document.querySelectorAll('[data-version-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        versionStatusFilter = btn.getAttribute('data-version-filter');
        document.querySelectorAll('[data-version-filter]').forEach((b) => b.classList.remove('is-active'));
        btn.classList.add('is-active');
        loadVersionsView();
      });
    });

    const verPolicySel = document.getElementById('versionPolicyFilter');
    if (verPolicySel) {
      verPolicySel.addEventListener('change', () => {
        versionPolicyFilterId = verPolicySel.value;
        loadVersionsView();
      });
    }

    const verSearch = document.getElementById('versionSearchInput');
    if (verSearch) {
      let verDebounce = null;
      verSearch.addEventListener('input', () => {
        clearTimeout(verDebounce);
        verDebounce = setTimeout(() => loadVersionsView({ silent: true }), 180);
      });
    }

    const refreshVersionsBtn = document.getElementById('refreshVersionsBtn');
    if (refreshVersionsBtn) {
      refreshVersionsBtn.addEventListener('click', () => loadVersionsView());
    }

    const compareBtn = document.getElementById('compareVersionsBtn');
    if (compareBtn) {
      compareBtn.addEventListener('click', () => {
        const leftId = document.getElementById('compareLeftSelect').value;
        const rightId = document.getElementById('compareRightSelect').value;
        openCompareVersionsModal(leftId, rightId);
      });
    }

    // Drag & drop PDF dropzone
    const dropzone = document.getElementById('pdfDropzone');
    const fileInput = document.getElementById('policyPdfInput');
    const clearFileBtn = document.getElementById('clearSelectedPdfBtn');

    if (dropzone && fileInput) {
      dropzone.addEventListener('click', () => fileInput.click());
      dropzone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          fileInput.click();
        }
      });

      ['dragenter', 'dragover'].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.add('is-dragover');
        });
      });

      ['dragleave', 'drop'].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.remove('is-dragover');
        });
      });

      dropzone.addEventListener('drop', (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length > 0) {
          setSelectedFile(files[0]);
        }
      });

      fileInput.addEventListener('change', (e) => {
        const files = e.target.files;
        if (files && files.length > 0) {
          setSelectedFile(files[0]);
        }
      });
    }

    const replaceFileBtn = document.getElementById('replaceSelectedPdfBtn');
    if (replaceFileBtn && fileInput) {
      replaceFileBtn.addEventListener('click', () => fileInput.click());
    }

    if (clearFileBtn) {
      clearFileBtn.addEventListener('click', () => setSelectedFile(null));
    }

    const startAiTrainingBtn = document.getElementById('startAiTrainingBtn');
    if (startAiTrainingBtn) {
      startAiTrainingBtn.addEventListener('click', () => {
        if (activeUploadPolicyId) {
          triggerStartTraining(activeUploadPolicyId, { trackInUploadPanel: true });
        }
      });
    }

    const uploadForm = document.getElementById('policyUploadForm');
    if (uploadForm) {
      uploadForm.addEventListener('submit', handleUploadSubmit);
    }

    // Modal close events
    const closeBtn = document.getElementById('policyModalCloseBtn');
    const backdrop = document.getElementById('policyModalBackdrop');
    if (closeBtn) closeBtn.addEventListener('click', closeModal);
    if (backdrop) {
      backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) closeModal();
      });
    }
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && backdrop && !backdrop.hidden) {
        closeModal();
      }
    });
  }

  window.PolicyMindPolicyManager = {
    init(cbs) {
      callbacks = { ...callbacks, ...(cbs || {}) };
      bindEvents();
    },
    loadPoliciesView,
    loadUploadView,
    loadVersionsView,
    openDetailsModal,
    openIndexingModal,
    openUpdatePolicyModal,
    openModalShell,
    closeModal,
    stopPolling() {
      stopListPolling();
      stopVersionPolling();
    },
  };
})();
