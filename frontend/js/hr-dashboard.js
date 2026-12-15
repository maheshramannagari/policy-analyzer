/**
 * PolicyMind AI — Complete HR / Admin Dashboard Controller
 *
 * Connects every sidebar route, KPI card, chart, quick action, notification,
 * search bar, and settings form to the FastAPI/SQLite backend.
 * Uses safe DOM creation (`textContent`) exclusively to prevent XSS.
 */

(() => {
  const api = window.PolicyMindAPI;
  const charts = window.PolicyMindCharts;

  const VALID_ROUTES = [
    'overview',
    'policies',
    'upload-policy',
    'versions',
    'employees',
    'knowledge-base',
    'questions',
    'analytics',
    'activity-logs',
    'settings',
  ];

  const ROUTE_LABELS = {
    overview: 'Overview',
    policies: 'Policy Management',
    'upload-policy': 'Upload New Policy',
    versions: 'Policy Version History',
    employees: 'Employee Management',
    'knowledge-base': 'AI Knowledge Base',
    questions: 'Employee Questions',
    analytics: 'Usage Analytics',
    'activity-logs': 'Activity Logs',
    settings: 'Settings',
  };

  // Application state
  let currentAdmin = null;
  let activeRoute = 'overview';
  let cachedOverview = null;
  let allEmployees = [];
  let empRoleFilter = 'all';
  let empDeptFilter = 'all';
  let empSearchTerm = '';
  let empAutoRefreshTimer = null;
  let policyStatusFilter = 'all';
  let questionStatusFilter = 'all';
  let analyticsDays = 14;

  // Header & Chrome DOM
  const headerCurrentDate = document.getElementById('headerCurrentDate');
  const sidebarCollapseBtn = document.getElementById('sidebarCollapseBtn');
  const mobileMenuBtn = document.getElementById('mobileMenuBtn');
  const sidebarBackdrop = document.getElementById('sidebarBackdrop');

  const globalSearchInput = document.getElementById('globalSearchInput');
  const globalSearchResults = document.getElementById('globalSearchResults');
  const notificationsBtn = document.getElementById('notificationsBtn');
  const notificationsPanel = document.getElementById('notificationsPanel');
  const notificationsList = document.getElementById('notificationsList');
  const notifBadge = document.getElementById('notifBadge');

  const profileMenuBtn = document.getElementById('profileMenuBtn');
  const profileDropdown = document.getElementById('profileDropdown');
  const profileAvatar = document.getElementById('profileAvatar');
  const profileNameDisplay = document.getElementById('profileNameDisplay');
  const dropdownAdminName = document.getElementById('dropdownAdminName');
  const dropdownAdminMeta = document.getElementById('dropdownAdminMeta');

  const globalNotice = document.getElementById('globalNotice');
  const globalNoticeText = document.getElementById('globalNoticeText');

  // Utilities
  function handleApiError(err, fallbackMsg) {
    if (err && err.status === 401) {
      window.location.href = '/login';
      return;
    }
    if (err && err.status === 403) {
      window.location.href = '/employee-dashboard';
      return;
    }
    showNotice('error', (err && err.message) || fallbackMsg || 'Unable to load data from server.');
  }

  function showNotice(type, message) {
    globalNotice.hidden = false;
    globalNotice.className = `global-notice global-notice--${type}`;
    globalNoticeText.textContent = message;
  }

  function clearNotice() {
    globalNotice.hidden = true;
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

  function formatShortDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    });
  }

  function capitalize(str) {
    if (!str) return '';
    return str.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function renderTableEmptyRow(tbody, colSpan, title, desc) {
    tbody.textContent = '';
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = colSpan;
    const box = document.createElement('div');
    box.className = 'empty-state';
    const t = document.createElement('div');
    t.className = 'empty-state-title';
    t.textContent = title;
    const d = document.createElement('div');
    d.className = 'empty-state-desc';
    d.textContent = desc;
    box.append(t, d);
    td.appendChild(box);
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function renderTableLoading(tbody, colSpan, label) {
    tbody.textContent = '';
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = colSpan;
    td.className = 'cell-muted';
    td.textContent = label || 'Loading...';
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function makeStatusSpan(text, tone) {
    const span = document.createElement('span');
    span.className = `status-label status-label--${tone}`;
    span.textContent = text;
    return span;
  }

  // =========================================================================
  // Sidebar Collapse / Mobile Drawer & Routing
  // =========================================================================

  function closeMobileNav() {
    document.body.classList.remove('mobile-nav-open');
    sidebarBackdrop.hidden = true;
  }

  sidebarCollapseBtn.addEventListener('click', () => {
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    sidebarCollapseBtn.setAttribute('aria-expanded', String(!collapsed));
    sidebarCollapseBtn.setAttribute('aria-label', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
    sidebarCollapseBtn.title = collapsed ? 'Expand sidebar' : 'Collapse sidebar';
  });

  mobileMenuBtn.addEventListener('click', () => {
    const open = document.body.classList.toggle('mobile-nav-open');
    sidebarBackdrop.hidden = !open;
  });

  sidebarBackdrop.addEventListener('click', closeMobileNav);

  function closeHeaderPopovers() {
    notificationsPanel.hidden = true;
    notificationsBtn.setAttribute('aria-expanded', 'false');
    profileDropdown.hidden = true;
    profileMenuBtn.setAttribute('aria-expanded', 'false');
    globalSearchResults.hidden = true;
  }

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.popover-anchor') && !e.target.closest('.header-search-wrap')) {
      closeHeaderPopovers();
    }
  });

  function navigateTo(route, options = {}) {
    const target = VALID_ROUTES.includes(route) ? route : 'overview';
    activeRoute = target;
    if (window.location.hash !== `#${target}`) {
      window.history.replaceState(null, '', `#${target}`);
    }

    document.querySelectorAll('.side-link[data-route]').forEach((btn) => {
      btn.classList.toggle('is-active', btn.getAttribute('data-route') === target);
    });

    VALID_ROUTES.forEach((r) => {
      const view = document.getElementById(`view-${r}`);
      if (view) view.hidden = r !== target;
    });

    closeMobileNav();
    closeHeaderPopovers();

    if (window.PolicyMindPolicyManager && target !== 'policies' && target !== 'versions') {
      window.PolicyMindPolicyManager.stopPolling();
    }

    if (target === 'overview') {
      loadOverview();
    } else if (target === 'policies') {
      if (window.PolicyMindPolicyManager) {
        window.PolicyMindPolicyManager.loadPoliciesView();
      }
    } else if (target === 'upload-policy') {
      if (window.PolicyMindPolicyManager) {
        window.PolicyMindPolicyManager.loadUploadView();
      }
    } else if (target === 'versions') {
      if (window.PolicyMindPolicyManager) {
        window.PolicyMindPolicyManager.loadVersionsView({ policyId: options.policyId });
      }
    } else if (target === 'employees') {
      loadEmployees().then(() => {
        if (options.openAddEmployee) {
          document.getElementById('createEmployeeCard').hidden = false;
          document.getElementById('empNewFullName').focus();
        }
      });
    } else if (target === 'knowledge-base') {
      loadKnowledgeBase();
    } else if (target === 'questions') {
      if (options.statusFilter) {
        questionStatusFilter = options.statusFilter;
        document.querySelectorAll('[data-question-status]').forEach((b) => {
          b.classList.toggle('is-active', b.getAttribute('data-question-status') === questionStatusFilter);
        });
      }
      loadQuestions();
    } else if (target === 'analytics') {
      loadAnalytics(analyticsDays);
    } else if (target === 'activity-logs') {
      loadActivityLogs();
    } else if (target === 'settings') {
      loadSettings();
    }
  }

  document.querySelectorAll('[data-route]').forEach((el) => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      navigateTo(el.getAttribute('data-route'));
    });
  });

  document.querySelectorAll('[data-jump-route]').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(btn.getAttribute('data-jump-route')));
  });

  window.addEventListener('hashchange', () => {
    const hashRoute = window.location.hash.replace(/^#/, '');
    if (VALID_ROUTES.includes(hashRoute) && hashRoute !== activeRoute) {
      navigateTo(hashRoute);
    }
  });

  // Quick Action buttons & Header Upload CTA
  document.getElementById('headerUploadPolicyBtn').addEventListener('click', () => {
    navigateTo('upload-policy');
  });
  document.getElementById('qaUploadPolicy').addEventListener('click', () => {
    navigateTo('upload-policy');
  });
  document.getElementById('qaAddEmployee').addEventListener('click', () => {
    navigateTo('employees', { openAddEmployee: true });
  });
  document.getElementById('qaViewHistory').addEventListener('click', () => {
    navigateTo('versions');
  });
  document.getElementById('qaUnanswered').addEventListener('click', () => {
    navigateTo('questions', { statusFilter: 'unanswered' });
  });
  document.getElementById('overviewKbBtn').addEventListener('click', () => {
    navigateTo('knowledge-base');
  });

  // =========================================================================
  // Header: Notifications, Profile Dropdown, Global Search
  // =========================================================================

  async function loadNotifications() {
    try {
      const data = await api.getHrNotifications();
      const items = data.items || [];
      if (items.length > 0) {
        notifBadge.hidden = false;
        notifBadge.textContent = String(items.length);
      } else {
        notifBadge.hidden = true;
      }

      notificationsList.textContent = '';
      if (items.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'dropdown-empty';
        empty.textContent = 'All caught up. No pending policy approvals or unanswered questions.';
        notificationsList.appendChild(empty);
        return;
      }

      items.forEach((item) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'dropdown-item-btn';
        const title = document.createElement('strong');
        title.textContent = item.title;
        const meta = document.createElement('span');
        meta.className = 'cell-muted';
        meta.textContent = formatDateTime(item.created_at);
        btn.append(title, meta);
        btn.addEventListener('click', () => navigateTo(item.target_section || 'overview'));
        notificationsList.appendChild(btn);
      });
    } catch (err) {
      if (err && (err.status === 401 || err.status === 403)) handleApiError(err);
    }
  }

  notificationsBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const willOpen = notificationsPanel.hidden;
    closeHeaderPopovers();
    notificationsPanel.hidden = !willOpen;
    notificationsBtn.setAttribute('aria-expanded', String(willOpen));
    if (willOpen) loadNotifications();
  });

  document.getElementById('refreshNotifBtn').addEventListener('click', () => loadNotifications());

  profileMenuBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const willOpen = profileDropdown.hidden;
    closeHeaderPopovers();
    profileDropdown.hidden = !willOpen;
    profileMenuBtn.setAttribute('aria-expanded', String(willOpen));
  });

  document.querySelectorAll('[data-profile-jump]').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(btn.getAttribute('data-profile-jump')));
  });

  document.getElementById('openEmployeeViewBtn').addEventListener('click', () => {
    window.location.href = '/employee-dashboard';
  });

  globalSearchInput.addEventListener('input', () => {
    const q = globalSearchInput.value.trim().toLowerCase();
    globalSearchResults.textContent = '';
    if (!q) {
      globalSearchResults.hidden = true;
      return;
    }

    const matches = [];
    Object.entries(ROUTE_LABELS).forEach(([route, label]) => {
      if (label.toLowerCase().includes(q)) {
        matches.push({ title: label, meta: 'Dashboard Section', action: () => navigateTo(route) });
      }
    });

    allEmployees.forEach((u) => {
      const loginName = u.login_name || u.full_name;
      if (
        loginName.toLowerCase().includes(q) ||
        u.full_name.toLowerCase().includes(q) ||
        (u.email || '').toLowerCase().includes(q) ||
        (u.department || '').toLowerCase().includes(q)
      ) {
        matches.push({
          title: `${u.full_name} (@${loginName})`,
          meta: `${u.department} · ${u.role === 'hr_admin' ? 'HR Admin' : 'Employee'}`,
          action: () => {
            navigateTo('employees');
            document.getElementById('empSearchInput').value = loginName;
            empSearchTerm = loginName;
            renderEmployeesTable();
          },
        });
      }
    });

    if (cachedOverview && Array.isArray(cachedOverview.recent_policy_updates)) {
      cachedOverview.recent_policy_updates.forEach((p) => {
        if ((p.title || '').toLowerCase().includes(q) || (p.policy_code || '').toLowerCase().includes(q)) {
          matches.push({
            title: p.title,
            meta: `Policy ${p.version} · ${capitalize(p.status)}`,
            action: () => navigateTo('policies'),
          });
        }
      });
    }

    if (matches.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'dropdown-empty';
      empty.textContent = `No matches for "${globalSearchInput.value.trim()}"`;
      globalSearchResults.appendChild(empty);
    } else {
      matches.slice(0, 8).forEach((m) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'search-result-btn';
        const t = document.createElement('span');
        t.className = 'search-result-title';
        t.textContent = m.title;
        const meta = document.createElement('span');
        meta.className = 'search-result-meta';
        meta.textContent = m.meta;
        btn.append(t, meta);
        btn.addEventListener('click', () => {
          globalSearchInput.value = '';
          globalSearchResults.hidden = true;
          m.action();
        });
        globalSearchResults.appendChild(btn);
      });
    }
    globalSearchResults.hidden = false;
  });

  // =========================================================================
  // VIEW 1: OVERVIEW LOADER
  // =========================================================================

  async function loadOverview() {
    try {
      const data = await api.getHrOverview();
      cachedOverview = data;

      const s = data.stats;
      document.getElementById('kpiTotalPolicies').textContent = String(s.total_policies);
      document.getElementById('kpiActivePolicies').textContent = String(s.active_policies);
      document.getElementById('kpiTotalEmployees').textContent = String(s.total_employees);
      document.getElementById('kpiTotalAccountsFoot').textContent = `${s.total_accounts} total accounts (incl. HR)`;
      document.getElementById('kpiIndexedDocs').textContent = String(s.indexed_documents);
      document.getElementById('kpiQuestionsAsked').textContent = String(s.questions_asked);
      document.getElementById('kpiUnansweredFoot').textContent =
        s.unanswered_questions > 0
          ? `${s.unanswered_questions} awaiting HR review`
          : 'All questions up to date';
      document.getElementById('kpiAiStatus').textContent = s.ai_system_status;
      document.getElementById('kpiAiModelFoot').textContent = `Model target: ${data.knowledge_base.ollama_model}`;

      // Knowledge Base Status Strip
      const kb = data.knowledge_base;
      document.getElementById('kbOverviewDocs').textContent = String(kb.indexed_documents);
      document.getElementById('kbOverviewChunks').textContent = String(kb.indexed_chunks);
      document.getElementById('kbOverviewStatus').textContent = capitalize(kb.latest_indexing_status);
      document.getElementById('kbOverviewLastTime').textContent = kb.last_successful_indexing_at
        ? formatDateTime(kb.last_successful_indexing_at)
        : 'Not run yet';

      // A. Recent Policy Updates
      const policiesBody = document.getElementById('overviewPoliciesBody');
      const recentPolicies = data.recent_policy_updates || [];
      if (recentPolicies.length === 0) {
        renderTableEmptyRow(
          policiesBody,
          5,
          'No policies uploaded yet',
          'Policy updates will appear here automatically once documents are added in the Policy Upload stage.'
        );
      } else {
        policiesBody.textContent = '';
        recentPolicies.forEach((p) => {
          const tr = document.createElement('tr');
          const tdName = document.createElement('td');
          tdName.style.fontWeight = '600';
          tdName.textContent = p.title;
          const tdVer = document.createElement('td');
          tdVer.className = 'cell-mono';
          tdVer.textContent = `v${p.version}`;
          const tdDate = document.createElement('td');
          tdDate.className = 'cell-muted tabular-nums';
          tdDate.textContent = formatShortDate(p.upload_date);
          const tdStatus = document.createElement('td');
          const tone = p.status === 'active' ? 'ok' : p.status === 'draft' ? 'warn' : 'muted';
          tdStatus.appendChild(makeStatusSpan(capitalize(p.status), tone));
          const tdBy = document.createElement('td');
          tdBy.className = 'cell-muted';
          tdBy.textContent = p.uploaded_by;
          tr.append(tdName, tdVer, tdDate, tdStatus, tdBy);
          policiesBody.appendChild(tr);
        });
      }

      // B. Recent Employee Questions
      const questionsBody = document.getElementById('overviewQuestionsBody');
      const recentQuestions = data.recent_employee_questions || [];
      if (recentQuestions.length === 0) {
        renderTableEmptyRow(
          questionsBody,
          4,
          'No employee questions yet',
          'Questions asked by employees through the AI Policy Assistant will appear here in real time.'
        );
      } else {
        questionsBody.textContent = '';
        recentQuestions.forEach((q) => {
          const tr = document.createElement('tr');
          const tdEmp = document.createElement('td');
          tdEmp.className = 'cell-mono';
          tdEmp.textContent = q.employee_company_id;
          const tdQ = document.createElement('td');
          tdQ.textContent = q.question_text;
          const tdDate = document.createElement('td');
          tdDate.className = 'cell-muted tabular-nums';
          tdDate.textContent = formatShortDate(q.asked_at);
          const tdStatus = document.createElement('td');
          const tone = q.answer_status === 'answered' ? 'ok' : 'warn';
          tdStatus.appendChild(makeStatusSpan(capitalize(q.answer_status), tone));
          tr.append(tdEmp, tdQ, tdDate, tdStatus);
          questionsBody.appendChild(tr);
        });
      }

      // D. Render Charts
      charts.renderLineAreaChart(
        document.getElementById('chartQuestionsOverTime'),
        data.analytics.questions_over_time
      );
      charts.renderHorizontalBarChart(
        document.getElementById('chartTopCategories'),
        data.analytics.top_categories
      );
      charts.renderActivityBarChart(
        document.getElementById('chartEmployeeActivity'),
        data.analytics.employee_activity
      );
    } catch (err) {
      handleApiError(err, 'Failed to load dashboard overview.');
    }
  }

  // =========================================================================
  // VIEW 2 & 3: POLICY MANAGEMENT & UPLOAD NEW POLICY
  // Handled by /static/js/policy-manager.js (window.PolicyMindPolicyManager)
  // =========================================================================

  // =========================================================================
  // VIEW 4: POLICY VERSION HISTORY
  // Handled by /static/js/policy-manager.js (window.PolicyMindPolicyManager)
  // =========================================================================

  // =========================================================================
  // VIEW 5: EMPLOYEE MANAGEMENT (Individual Name/Password Accounts)
  // =========================================================================

  function openEditEmployeeModal(user) {
    const pm = window.PolicyMindPolicyManager;
    if (!pm || !pm.openModalShell) return;

    const shell = pm.openModalShell({
      title: `Edit Account — ${user.full_name}`,
      subtitle: `Internal Account #${user.id} · Existing password is never viewable`,
      wide: false,
    });
    if (!shell) return;

    const errBox = document.createElement('div');
    errBox.className = 'pipeline-error-box';
    errBox.hidden = true;
    shell.bodyEl.appendChild(errBox);

    const grid = document.createElement('div');
    grid.className = 'form-grid-2';

    const makeField = (id, labelText, val, type = 'text') => {
      const wrap = document.createElement('div');
      wrap.className = 'form-field';
      const lbl = document.createElement('label');
      lbl.setAttribute('for', id);
      lbl.textContent = labelText;
      const inp = document.createElement('input');
      inp.id = id;
      inp.type = type;
      inp.className = 'form-control';
      inp.value = val || '';
      wrap.append(lbl, inp);
      return { wrap, inp };
    };

    const fName = makeField('editEmpFullName', 'Full Name', user.full_name);
    const fLogin = makeField('editEmpLoginName', 'Role Username (.hr / .employee)', user.username || user.login_name || '');
    const fDept = makeField('editEmpDept', 'Department', user.department);
    const linkedGoogleEmail =
      user.google_email ||
      (user.email && !String(user.email).toLowerCase().endsWith('@policymind.local') ? user.email : '');
    const fEmail = makeField('editEmpEmail', 'Verified Google Email (Optional)', linkedGoogleEmail, 'email');
    fEmail.inp.placeholder = 'e.g. name@gmail.com';

    const roleWrap = document.createElement('div');
    roleWrap.className = 'form-field';
    const roleLbl = document.createElement('label');
    roleLbl.setAttribute('for', 'editEmpRole');
    roleLbl.textContent = 'Account Role';
    const roleSel = document.createElement('select');
    roleSel.id = 'editEmpRole';
    roleSel.className = 'form-control';
    [
      { v: 'employee', t: 'Employee (.employee)' },
      { v: 'hr_admin', t: 'HR / Admin (.hr)' },
    ].forEach((opt) => {
      const o = document.createElement('option');
      o.value = opt.v;
      o.textContent = opt.t;
      if (user.role === opt.v) o.selected = true;
      roleSel.appendChild(o);
    });
    if (currentAdmin && user.id === currentAdmin.id) {
      roleSel.disabled = true;
    }
    roleSel.addEventListener('change', () => {
      const currentVal = fLogin.inp.value.trim().toLowerCase();
      if (currentVal) {
        const base = currentVal.replace(/\.(hr|employee)$/i, '');
        fLogin.inp.value = `${base}${roleSel.value === 'hr_admin' ? '.hr' : '.employee'}`;
      }
    });
    roleWrap.append(roleLbl, roleSel);

    grid.append(fName.wrap, fLogin.wrap, fDept.wrap, fEmail.wrap, roleWrap);
    shell.bodyEl.appendChild(grid);

    const saveBtn = document.createElement('button');
    saveBtn.type = 'button';
    saveBtn.className = 'btn-tangerine btn-sm';
    saveBtn.textContent = 'Save Changes';

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'btn-outline btn-sm';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.addEventListener('click', () => pm.closeModal());

    saveBtn.addEventListener('click', async () => {
      errBox.hidden = true;
      saveBtn.disabled = true;
      saveBtn.textContent = 'Saving...';
      try {
        const cleanUsername = fLogin.inp.value.trim().toLowerCase();
        const cleanGoogleEmail = fEmail.inp.value.trim().toLowerCase();
        const res = await api.updateUser(user.id, {
          full_name: fName.inp.value.trim(),
          username: cleanUsername,
          login_name: cleanUsername,
          department: fDept.inp.value.trim(),
          google_email: cleanGoogleEmail,
          role: roleSel.value,
        });
        pm.closeModal();
        showNotice('success', res.message || 'Employee details updated.');
        await loadEmployees();
      } catch (err) {
        errBox.hidden = false;
        errBox.textContent = (err && err.message) || 'Unable to update employee account.';
        saveBtn.disabled = false;
        saveBtn.textContent = 'Save Changes';
      }
    });

    const leftNote = document.createElement('span');
    leftNote.className = 'cell-muted';
    leftNote.style.fontSize = '0.8rem';
    leftNote.textContent = 'Changes take effect immediately in SQLite.';
    const rightGroup = document.createElement('div');
    rightGroup.className = 'action-group';
    rightGroup.append(cancelBtn, saveBtn);
    shell.footerEl.append(leftNote, rightGroup);
  }

  function updateEmployeeSummaryAndDeptOptions(summary) {
    const employeesOnly = allEmployees.filter((u) => u.role === 'employee');
    const adminsOnly = allEmployees.filter((u) => u.role === 'hr_admin');
    const deptSet = new Set();
    allEmployees.forEach((u) => {
      if (u.department && String(u.department).trim()) {
        deptSet.add(String(u.department).trim());
      }
    });
    const departments =
      summary && Array.isArray(summary.departments)
        ? summary.departments
        : Array.from(deptSet).sort((a, b) => a.localeCompare(b));

    const totalEl = document.getElementById('empStatTotal');
    const activeEl = document.getElementById('empStatActive');
    const deptsEl = document.getElementById('empStatDepts');
    const adminsEl = document.getElementById('empStatAdmins');

    if (totalEl) {
      totalEl.textContent = String(
        summary && typeof summary.total_employees === 'number'
          ? summary.total_employees
          : employeesOnly.length
      );
    }
    if (activeEl) {
      activeEl.textContent = String(
        summary && typeof summary.active_employees === 'number'
          ? summary.active_employees
          : employeesOnly.filter((u) => u.is_active).length
      );
    }
    if (deptsEl) {
      deptsEl.textContent = String(departments.length);
    }
    if (adminsEl) {
      adminsEl.textContent = String(
        summary && typeof summary.total_hr_admins === 'number'
          ? summary.total_hr_admins
          : adminsOnly.length
      );
    }

    const deptSelect = document.getElementById('empDeptFilter');
    if (deptSelect) {
      const prevValue = empDeptFilter;
      deptSelect.textContent = '';
      const allOpt = document.createElement('option');
      allOpt.value = 'all';
      allOpt.textContent = 'All Departments';
      deptSelect.appendChild(allOpt);
      departments.forEach((dept) => {
        const opt = document.createElement('option');
        opt.value = dept;
        opt.textContent = dept;
        deptSelect.appendChild(opt);
      });
      if (prevValue !== 'all' && departments.includes(prevValue)) {
        deptSelect.value = prevValue;
      } else {
        empDeptFilter = 'all';
        deptSelect.value = 'all';
      }
    }
  }

  function renderEmployeesTable() {
    const tbody = document.getElementById('employeesTableBody');
    const q = empSearchTerm.trim().toLowerCase();
    const filtered = allEmployees.filter((u) => {
      if (empRoleFilter !== 'all' && u.role !== empRoleFilter) return false;
      if (
        empDeptFilter !== 'all' &&
        String(u.department || '').trim().toLowerCase() !== empDeptFilter.toLowerCase()
      ) {
        return false;
      }
      if (!q) return true;
      const uname = (u.username || u.login_name || u.full_name || '').toLowerCase();
      return (
        uname.includes(q) ||
        (u.full_name || '').toLowerCase().includes(q) ||
        (u.google_email || '').toLowerCase().includes(q) ||
        (u.email || '').toLowerCase().includes(q) ||
        (u.department || '').toLowerCase().includes(q)
      );
    });

    if (filtered.length === 0) {
      renderTableEmptyRow(tbody, 8, 'No matching accounts', 'Try clearing your filters or add a new employee.');
      return;
    }

    tbody.textContent = '';
    filtered.forEach((user) => {
      const tr = document.createElement('tr');
      const username = user.username || user.login_name || user.full_name;

      const tdLoginName = document.createElement('td');
      const loginDiv = document.createElement('div');
      loginDiv.className = 'cell-mono';
      loginDiv.style.fontWeight = '600';
      loginDiv.style.color = 'var(--pm-ink-900)';
      loginDiv.textContent = username;
      const acctIdDiv = document.createElement('div');
      acctIdDiv.className = 'cell-muted';
      acctIdDiv.style.fontSize = '0.73rem';
      acctIdDiv.textContent = `Account #${user.id}`;
      tdLoginName.append(loginDiv, acctIdDiv);

      const tdIdentity = document.createElement('td');
      const nameDiv = document.createElement('div');
      nameDiv.style.fontWeight = '600';
      nameDiv.textContent = user.full_name;
      const emailDiv = document.createElement('div');
      emailDiv.className = 'cell-muted';
      const linkedGoogle =
        user.google_email ||
        (user.email && !String(user.email).toLowerCase().endsWith('@policymind.local') ? user.email : null);
      emailDiv.textContent = linkedGoogle ? `Google: ${linkedGoogle}` : 'No Google email linked';
      tdIdentity.append(nameDiv, emailDiv);

      const tdDept = document.createElement('td');
      tdDept.textContent = user.department;

      const tdRole = document.createElement('td');
      tdRole.textContent = user.role === 'hr_admin' ? 'HR / Admin' : 'Employee';

      const tdStatus = document.createElement('td');
      if (!user.is_active) {
        tdStatus.appendChild(makeStatusSpan('Inactive', 'err'));
      } else {
        tdStatus.appendChild(makeStatusSpan('Active', 'ok'));
      }

      const tdCreated = document.createElement('td');
      tdCreated.className = 'cell-muted tabular-nums';
      tdCreated.textContent = user.created_at ? formatDate(user.created_at) : '—';

      const tdLogin = document.createElement('td');
      tdLogin.className = 'cell-muted tabular-nums';
      tdLogin.textContent = user.last_login_at ? formatDateTime(user.last_login_at) : 'Never';

      const tdActions = document.createElement('td');
      const wrap = document.createElement('div');
      wrap.className = 'row-actions';
      wrap.style.flexWrap = 'wrap';

      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'btn-outline btn-sm';
      editBtn.textContent = 'Edit';
      editBtn.addEventListener('click', () => openEditEmployeeModal(user));
      wrap.appendChild(editBtn);

      if (currentAdmin && user.id !== currentAdmin.id) {
        const toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'btn-outline btn-sm';
        toggleBtn.textContent = user.is_active ? 'Deactivate' : 'Activate';
        toggleBtn.addEventListener('click', async () => {
          try {
            const res = await api.updateUserStatus(user.id, !user.is_active);
            showNotice('success', res.message);
            await loadEmployees();
          } catch (err) {
            handleApiError(err, 'Unable to update account status.');
          }
        });
        wrap.appendChild(toggleBtn);
      }

      tdActions.appendChild(wrap);
      tr.append(tdLoginName, tdIdentity, tdDept, tdRole, tdStatus, tdCreated, tdLogin, tdActions);
      tbody.appendChild(tr);
    });
  }

  async function loadEmployees(silent = false) {
    const tbody = document.getElementById('employeesTableBody');
    if (!silent) {
      renderTableLoading(tbody, 8, 'Loading employee directory...');
    }
    try {
      const data = await api.listUsers();
      allEmployees = data.users || [];
      updateEmployeeSummaryAndDeptOptions(data.summary || null);
      renderEmployeesTable();
    } catch (err) {
      if (!silent) {
        handleApiError(err, 'Failed to load company directory.');
      }
    }
  }

  // Keep HR Employee Directory automatically up to date as new employees log in
  if (!empAutoRefreshTimer) {
    empAutoRefreshTimer = setInterval(() => {
      const empView = document.getElementById('view-employees');
      if (empView && !empView.hidden && document.visibilityState === 'visible') {
        loadEmployees(true);
      }
    }, 15000);
  }

  let empUsernameManuallyEdited = false;
  const empNewFullNameEl = document.getElementById('empNewFullName');
  const empNewUsernameEl = document.getElementById('empNewLoginName');
  const empNewRoleEl = document.getElementById('empNewRole');

  function suggestEmpUsername(name, role) {
    const suffix = role === 'hr_admin' ? '.hr' : '.employee';
    let base = String(name || '')
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '.')
      .replace(/\.{2,}/g, '.')
      .replace(/^[._-]+|[._-]+$/g, '')
      .slice(0, 30);
    if (base.endsWith('.hr')) base = base.slice(0, -3).replace(/[._-]+$/, '');
    if (base.endsWith('.employee')) base = base.slice(0, -9).replace(/[._-]+$/, '');
    return base ? `${base}${suffix}` : '';
  }

  function syncRoleUsernameSuggestion() {
    if (!empNewUsernameEl) return;
    const role = empNewRoleEl ? empNewRoleEl.value : 'employee';
    const expectedSuffix = role === 'hr_admin' ? '.hr' : '.employee';
    empNewUsernameEl.placeholder = role === 'hr_admin' ? 'e.g. mahesh.hr' : 'e.g. ravi.employee';

    if (!empUsernameManuallyEdited && empNewFullNameEl) {
      empNewUsernameEl.value = suggestEmpUsername(empNewFullNameEl.value, role);
    } else if (empNewUsernameEl.value.trim()) {
      const current = empNewUsernameEl.value.trim().toLowerCase();
      const base = current.replace(/\.(hr|employee)$/i, '');
      if (base) {
        empNewUsernameEl.value = `${base}${expectedSuffix}`;
      }
    }
  }

  if (empNewFullNameEl && empNewUsernameEl) {
    empNewUsernameEl.addEventListener('input', () => {
      empUsernameManuallyEdited = empNewUsernameEl.value.trim().length > 0;
    });
    empNewFullNameEl.addEventListener('input', () => {
      if (!empUsernameManuallyEdited) {
        const role = empNewRoleEl ? empNewRoleEl.value : 'employee';
        empNewUsernameEl.value = suggestEmpUsername(empNewFullNameEl.value, role);
      }
    });
  }

  if (empNewRoleEl) {
    empNewRoleEl.addEventListener('change', syncRoleUsernameSuggestion);
  }

  document.getElementById('toggleAddEmployeeBtn').addEventListener('click', () => {
    const card = document.getElementById('createEmployeeCard');
    card.hidden = !card.hidden;
    if (!card.hidden && empNewFullNameEl) empNewFullNameEl.focus();
  });

  document.getElementById('closeCreateEmployeeBtn').addEventListener('click', () => {
    document.getElementById('createEmployeeCard').hidden = true;
  });

  document.getElementById('createEmployeeForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    clearNotice();
    const loginNameInput = document.getElementById('empNewLoginName');
    const loginNameHint = document.getElementById('empLoginNameHint');
    const emailInput = document.getElementById('empNewEmail');
    if (loginNameInput) loginNameInput.classList.remove('field-highlight-error');
    if (emailInput) emailInput.classList.remove('field-highlight-error');

    const fullName = document.getElementById('empNewFullName').value.trim();
    const role = document.getElementById('empNewRole').value;
    const rawUsername = (loginNameInput ? loginNameInput.value.trim() : '').toLowerCase();
    const googleEmail = (emailInput ? emailInput.value.trim() : '').toLowerCase();

    if (!fullName) {
      showNotice('error', 'Please enter the account holder full name.');
      return;
    }

    const btn = document.getElementById('createEmployeeSubmitBtn');
    btn.disabled = true;
    try {
      const res = await api.createUser({
        full_name: fullName,
        username: rawUsername || suggestEmpUsername(fullName, role),
        login_name: rawUsername || suggestEmpUsername(fullName, role),
        google_email: googleEmail,
        department: document.getElementById('empNewDept').value.trim() || 'Operations',
        role,
      });
      e.target.reset();
      empUsernameManuallyEdited = false;
      document.getElementById('empNewDept').value = 'Operations';
      if (loginNameInput) loginNameInput.placeholder = 'e.g. ravi.employee';
      if (loginNameHint) {
        loginNameHint.textContent =
          'Automatically formatted as name.employee for Employee or name.hr for HR Admin.';
        loginNameHint.style.color = '';
      }
      document.getElementById('createEmployeeCard').hidden = true;
      showNotice('success', res.message);
      await loadEmployees();
    } catch (err) {
      const code = err && err.data && err.data.code;
      if (err && err.status === 409 && code === 'DUPLICATE_GOOGLE_EMAIL' && emailInput) {
        emailInput.classList.add('field-highlight-error');
        emailInput.focus();
      } else if (err && err.status === 409 && loginNameInput) {
        loginNameInput.classList.add('field-highlight-error');
        loginNameInput.focus();
        if (loginNameHint) {
          loginNameHint.textContent =
            'That username is already registered — please choose another unique username.';
          loginNameHint.style.color = 'var(--pm-error)';
        }
      }
      handleApiError(err, 'Unable to create account.');
    } finally {
      btn.disabled = false;
    }
  });

  document.querySelectorAll('[data-emp-role]').forEach((btn) => {
    btn.addEventListener('click', () => {
      empRoleFilter = btn.getAttribute('data-emp-role');
      document.querySelectorAll('[data-emp-role]').forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      renderEmployeesTable();
    });
  });

  document.getElementById('empSearchInput').addEventListener('input', (e) => {
    empSearchTerm = e.target.value;
    renderEmployeesTable();
  });

  const empDeptFilterEl = document.getElementById('empDeptFilter');
  if (empDeptFilterEl) {
    empDeptFilterEl.addEventListener('change', (e) => {
      empDeptFilter = e.target.value || 'all';
      renderEmployeesTable();
    });
  }

  document.getElementById('refreshEmployeesBtn').addEventListener('click', () => loadEmployees());

  // =========================================================================
  // VIEW 6: AI KNOWLEDGE BASE
  // =========================================================================

  async function loadKnowledgeBase() {
    const tbody = document.getElementById('kbRunsBody');
    renderTableLoading(tbody, 6, 'Checking knowledge base status...');
    try {
      const [data, diag] = await Promise.all([
        api.getHrKnowledgeBase(),
        api.getAiHrDiagnostics().catch(() => null),
      ]);
      const s = data.summary;
      document.getElementById('kbDetailDocs').textContent = String(s.indexed_documents);
      document.getElementById('kbDetailChunks').textContent = String(s.indexed_chunks);
      document.getElementById('kbDetailStatus').textContent = capitalize(s.latest_indexing_status);
      document.getElementById('kbDetailLastTime').textContent = s.last_successful_indexing_at
        ? formatDateTime(s.last_successful_indexing_at)
        : 'Not run yet';

      if (diag && diag.health) {
        const h = diag.health;
        const ollamaEl = document.getElementById('diagOllamaStatus');
        const modelEl = document.getElementById('diagOllamaModel');
        const embEl = document.getElementById('diagEmbeddingModel');
        const vecEl = document.getElementById('diagActiveVectors');
        const alertsBox = document.getElementById('diagAlertsBox');
        if (ollamaEl) ollamaEl.textContent = capitalize(String(h.ollama?.status || 'unknown').replace(/_/g, ' '));
        if (modelEl) modelEl.textContent = String(h.ollama?.configured_model || s.ollama_model || 'qwen2.5:1.5b');
        if (embEl) embEl.textContent = String(h.embeddings?.model || s.embedding_model || 'all-MiniLM-L6-v2');
        if (vecEl) vecEl.textContent = String(h.vector_store?.active_vectors ?? s.indexed_chunks ?? 0);

        if (alertsBox) {
          alertsBox.textContent = '';
          const alerts = diag.alerts || [];
          if (alerts.length === 0) {
            const okBanner = document.createElement('div');
            okBanner.className = 'inline-notice is-success';
            okBanner.textContent = 'All local RAG subsystems (Ollama, Embeddings, Persistent Vector Store, SQLite) are healthy.';
            alertsBox.appendChild(okBanner);
          } else {
            alerts.forEach((al) => {
              const box = document.createElement('div');
              box.className = `inline-notice ${al.severity === 'error' ? 'is-error' : 'is-warn'}`;
              box.style.marginBottom = '8px';
              const strong = document.createElement('strong');
              strong.textContent = `${al.title}: `;
              const msgSpan = document.createElement('span');
              msgSpan.textContent = al.message || '';
              box.append(strong, msgSpan);
              if (al.remediation) {
                const rem = document.createElement('div');
                rem.style.marginTop = '4px';
                rem.style.fontSize = '0.84rem';
                rem.textContent = `Action: ${al.remediation}`;
                box.appendChild(rem);
              }
              alertsBox.appendChild(box);
            });
          }
        }
      }

      const runs = data.runs || [];
      if (runs.length === 0) {
        renderTableEmptyRow(
          tbody,
          6,
          'No indexing runs yet',
          'Once policy PDFs are uploaded and vectorized into ChromaDB, every indexing run will be logged here.'
        );
        return;
      }

      tbody.textContent = '';
      runs.forEach((r) => {
        const tr = document.createElement('tr');
        const tdId = document.createElement('td');
        tdId.className = 'cell-mono';
        tdId.textContent = `#${r.id}`;
        const tdStatus = document.createElement('td');
        const tone = r.status === 'completed' ? 'ok' : r.status === 'failed' ? 'err' : 'warn';
        tdStatus.appendChild(makeStatusSpan(capitalize(r.status), tone));
        const tdDocs = document.createElement('td');
        tdDocs.className = 'tabular-nums';
        tdDocs.textContent = String(r.documents_indexed);
        const tdChunks = document.createElement('td');
        tdChunks.className = 'tabular-nums';
        tdChunks.textContent = String(r.chunks_indexed);
        const tdDetail = document.createElement('td');
        tdDetail.className = 'cell-muted';
        tdDetail.textContent = r.detail || '—';
        const tdTime = document.createElement('td');
        tdTime.className = 'cell-muted tabular-nums';
        tdTime.textContent = formatDateTime(r.completed_at || r.started_at);
        tr.append(tdId, tdStatus, tdDocs, tdChunks, tdDetail, tdTime);
        tbody.appendChild(tr);
      });
    } catch (err) {
      handleApiError(err, 'Failed to load AI Knowledge Base status.');
    }
  }

  document.getElementById('refreshKbBtn').addEventListener('click', () => loadKnowledgeBase());

  const hrHistForm = document.getElementById('hrHistoricalSearchForm');
  if (hrHistForm) {
    hrHistForm.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const qInput = document.getElementById('hrHistQueryInput');
      const archToggle = document.getElementById('hrHistIncludeArchived');
      const outBox = document.getElementById('hrHistResultsBox');
      const query = (qInput?.value || '').trim();
      if (query.length < 2 || !outBox) return;

      outBox.textContent = 'Searching policy knowledge base...';
      try {
        const resp = await api.hrHistoricalSearch({
          query,
          include_archived: Boolean(archToggle?.checked),
          top_k: 6,
        });
        outBox.textContent = '';
        const hits = resp.results || [];
        if (hits.length === 0) {
          outBox.textContent = 'No matching policy excerpts found for this query.';
          return;
        }
        hits.forEach((h) => {
          const item = document.createElement('div');
          item.style.padding = '10px 12px';
          item.style.border = '1px solid var(--border-subtle)';
          item.style.borderRadius = '10px';
          item.style.marginBottom = '8px';
          item.style.background = '#FFFFFF';

          const head = document.createElement('div');
          head.style.display = 'flex';
          head.style.justifyContent = 'space-between';
          head.style.gap = '8px';
          head.style.marginBottom = '4px';

          const titleEl = document.createElement('strong');
          titleEl.textContent = `${h.policy_title} — v${h.version} (Page ${h.page_number}, ${h.section_heading || 'General'})`;

          const statusTone = h.version_status === 'active' ? 'ok' : 'warn';
          head.append(titleEl, makeStatusSpan(capitalize(h.version_status || 'active'), statusTone));

          const body = document.createElement('p');
          body.style.margin = '0';
          body.style.fontSize = '0.88rem';
          body.style.color = 'var(--text-secondary)';
          body.textContent = String(h.content || '').slice(0, 320);

          item.append(head, body);
          outBox.appendChild(item);
        });
      } catch (err) {
        outBox.textContent = err.message || 'Historical search failed.';
      }
    });
  }

  // =========================================================================
  // VIEW 7: EMPLOYEE QUESTIONS
  // =========================================================================

  async function loadQuestions() {
    const tbody = document.getElementById('questionsTableBody');
    renderTableLoading(tbody, 6, 'Loading employee questions...');
    try {
      const search = document.getElementById('questionSearchInput').value.trim();
      const data = await api.getHrQuestions({ status: questionStatusFilter, search });
      const rows = data.questions || [];
      if (rows.length === 0) {
        renderTableEmptyRow(
          tbody,
          6,
          questionStatusFilter === 'unanswered' ? 'No unanswered questions' : 'No employee questions recorded yet',
          'Questions submitted by employees in the AI chat workspace will appear here for HR visibility.'
        );
        return;
      }

      tbody.textContent = '';
      rows.forEach((q) => {
        const tr = document.createElement('tr');
        const tdEmp = document.createElement('td');
        tdEmp.className = 'cell-mono';
        tdEmp.textContent = q.employee_company_id;
        const tdText = document.createElement('td');
        tdText.textContent = q.question_text;
        const tdCat = document.createElement('td');
        tdCat.textContent = q.category;
        const tdDate = document.createElement('td');
        tdDate.className = 'cell-muted tabular-nums';
        tdDate.textContent = formatShortDate(q.asked_at);
        const tdStatus = document.createElement('td');
        tdStatus.appendChild(
          makeStatusSpan(capitalize(q.answer_status), q.answer_status === 'answered' ? 'ok' : 'warn')
        );
        const tdAction = document.createElement('td');
        tdAction.style.textAlign = 'right';
        if (q.answer_status !== 'answered') {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn-outline btn-sm';
          btn.textContent = 'Record HR Answer';
          btn.addEventListener('click', () => openInlineAnswerForm(tr, q));
          tdAction.appendChild(btn);
        } else {
          const src = document.createElement('span');
          src.className = 'cell-muted';
          src.textContent = q.answered_by_source || 'Answered';
          tdAction.appendChild(src);
        }
        tr.append(tdEmp, tdText, tdCat, tdDate, tdStatus, tdAction);
        tbody.appendChild(tr);
      });
    } catch (err) {
      handleApiError(err, 'Failed to load employee questions.');
    }
  }

  function openInlineAnswerForm(anchorRow, question) {
    const existing = anchorRow.nextElementSibling;
    if (existing && existing.dataset.answerRow === String(question.id)) {
      existing.remove();
      return;
    }

    const tr = document.createElement('tr');
    tr.dataset.answerRow = String(question.id);
    const td = document.createElement('td');
    td.colSpan = 6;

    const form = document.createElement('form');
    form.style.display = 'flex';
    form.style.gap = '10px';
    form.style.alignItems = 'center';

    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'form-control';
    input.style.flex = '1';
    input.placeholder = 'Enter official HR policy answer...';
    input.required = true;

    const saveBtn = document.createElement('button');
    saveBtn.type = 'submit';
    saveBtn.className = 'btn-tangerine btn-sm';
    saveBtn.textContent = 'Save Answer';

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'btn-outline btn-sm';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.addEventListener('click', () => tr.remove());

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      saveBtn.disabled = true;
      try {
        const res = await api.answerHrQuestion(question.id, input.value.trim());
        showNotice('success', res.message);
        await loadQuestions();
        loadNotifications();
      } catch (err) {
        handleApiError(err, 'Failed to save answer.');
        saveBtn.disabled = false;
      }
    });

    form.append(input, saveBtn, cancelBtn);
    td.appendChild(form);
    tr.appendChild(td);
    anchorRow.after(tr);
    input.focus();
  }

  document.querySelectorAll('[data-question-status]').forEach((btn) => {
    btn.addEventListener('click', () => {
      questionStatusFilter = btn.getAttribute('data-question-status');
      document.querySelectorAll('[data-question-status]').forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      loadQuestions();
    });
  });

  document.getElementById('questionSearchInput').addEventListener('input', () => loadQuestions());
  document.getElementById('refreshQuestionsBtn').addEventListener('click', () => loadQuestions());

  // =========================================================================
  // VIEW 8: USAGE ANALYTICS
  // =========================================================================

  async function loadAnalytics(days = 14) {
    analyticsDays = days;
    try {
      const data = await api.getHrAnalytics(days);
      charts.renderLineAreaChart(
        document.getElementById('analyticsChartQuestions'),
        data.questions_over_time
      );
      charts.renderHorizontalBarChart(
        document.getElementById('analyticsChartCategories'),
        data.top_categories
      );
      charts.renderActivityBarChart(
        document.getElementById('analyticsChartActivity'),
        data.employee_activity
      );
    } catch (err) {
      handleApiError(err, 'Failed to load usage analytics.');
    }
  }

  document.querySelectorAll('[data-analytics-days]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const d = Number(btn.getAttribute('data-analytics-days')) || 14;
      document.querySelectorAll('[data-analytics-days]').forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      loadAnalytics(d);
    });
  });

  // =========================================================================
  // VIEW 9: ACTIVITY LOGS
  // =========================================================================

  async function loadActivityLogs() {
    const tbody = document.getElementById('logsTableBody');
    renderTableLoading(tbody, 5, 'Loading activity logs...');
    try {
      const search = document.getElementById('logsSearchInput').value.trim();
      const data = await api.getHrActivityLogs({ search, limit: 80 });
      const logs = data.logs || [];
      if (logs.length === 0) {
        renderTableEmptyRow(tbody, 5, 'No matching audit entries', 'Security and administrative events will be logged here.');
        return;
      }

      tbody.textContent = '';
      logs.forEach((log) => {
        const tr = document.createElement('tr');
        const tdTime = document.createElement('td');
        tdTime.className = 'cell-muted tabular-nums';
        tdTime.textContent = formatDateTime(log.created_at);
        const tdId = document.createElement('td');
        tdId.className = 'cell-mono';
        tdId.textContent = log.company_id || 'SYSTEM';
        const tdEv = document.createElement('td');
        tdEv.style.fontWeight = '600';
        tdEv.textContent = capitalize(log.event_type);
        const tdDetail = document.createElement('td');
        tdDetail.textContent = log.detail || '—';
        const tdIp = document.createElement('td');
        tdIp.className = 'cell-mono cell-muted';
        tdIp.textContent = log.ip_address || '—';
        tr.append(tdTime, tdId, tdEv, tdDetail, tdIp);
        tbody.appendChild(tr);
      });
    } catch (err) {
      handleApiError(err, 'Failed to load activity logs.');
    }
  }

  document.getElementById('logsSearchInput').addEventListener('input', () => loadActivityLogs());
  document.getElementById('refreshLogsBtn').addEventListener('click', () => loadActivityLogs());

  // =========================================================================
  // VIEW 10: SETTINGS
  // =========================================================================

  async function loadSettings() {
    try {
      const data = await api.getHrSettings();
      const s = data.settings;
      document.getElementById('setOrgName').value = s.organization_name || '';
      document.getElementById('setOllamaModel').value = s.ollama_model || '';
      document.getElementById('setEmbeddingModel').value = s.embedding_model || '';
      document.getElementById('setCitationMode').value = s.citation_mode || 'strict';
      document.getElementById('setSessionHours').value = String(s.session_timeout_hours || 8);
    } catch (err) {
      handleApiError(err, 'Failed to load organization settings.');
    }
  }

  document.getElementById('orgSettingsForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    clearNotice();
    const btn = document.getElementById('saveSettingsBtn');
    btn.disabled = true;
    try {
      const res = await api.updateHrSettings({
        organization_name: document.getElementById('setOrgName').value.trim(),
        ollama_model: document.getElementById('setOllamaModel').value.trim(),
        embedding_model: document.getElementById('setEmbeddingModel').value.trim(),
        citation_mode: document.getElementById('setCitationMode').value,
        session_timeout_hours: Number(document.getElementById('setSessionHours').value),
      });
      showNotice('success', res.message);
    } catch (err) {
      handleApiError(err, 'Failed to save organization settings.');
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById('hrChangePasswordForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    clearNotice();
    const btn = document.getElementById('hrChangePwBtn');
    btn.disabled = true;
    try {
      const res = await api.changePassword({
        current_password: document.getElementById('hrCurrentPassword').value,
        new_password: document.getElementById('hrNewPassword').value,
      });
      e.target.reset();
      showNotice('success', res.message);
    } catch (err) {
      handleApiError(err, 'Failed to update password.');
    } finally {
      btn.disabled = false;
    }
  });

  // =========================================================================
  // LOGOUT
  // =========================================================================

  async function handleLogout() {
    try {
      await api.logout();
    } finally {
      window.location.href = '/login';
    }
  }

  document.getElementById('sidebarLogoutBtn').addEventListener('click', handleLogout);
  document.getElementById('profileLogoutBtn').addEventListener('click', handleLogout);

  // =========================================================================
  // BOOTSTRAP & AUTHENTICATION GUARD
  // =========================================================================

  async function init() {
    headerCurrentDate.textContent = new Date().toLocaleDateString(undefined, {
      weekday: 'long',
      year: 'numeric',
      month: 'long',
      day: 'numeric',
    });

    try {
      const me = await api.getCurrentUser();
      if (!me || !me.user) {
        window.location.href = '/login';
        return;
      }
      if (me.user.role !== 'hr_admin') {
        window.location.href = '/employee-dashboard';
        return;
      }

      currentAdmin = me.user;
      const initials = currentAdmin.full_name
        .split(/\s+/)
        .map((w) => w[0])
        .join('')
        .slice(0, 2)
        .toUpperCase();
      profileAvatar.textContent = initials || 'HR';
      profileNameDisplay.textContent = currentAdmin.full_name;
      dropdownAdminName.textContent = currentAdmin.full_name;
      dropdownAdminMeta.textContent = `@${currentAdmin.login_name || currentAdmin.full_name} · ${currentAdmin.email}`;

      // Initialize Stage 3 Policy Management & PDF Upload controller
      if (window.PolicyMindPolicyManager) {
        window.PolicyMindPolicyManager.init({
          showNotice,
          clearNotice,
          handleApiError,
          navigateTo,
          onPolicyDataChanged: () => {
            cachedOverview = null;
            loadNotifications();
          },
        });
      }

      // Preload directory for header search & notifications
      api.listUsers().then((d) => {
        allEmployees = d.users || [];
      }).catch(() => {});
      loadNotifications();

      const initialHash = window.location.hash.replace(/^#/, '');
      navigateTo(VALID_ROUTES.includes(initialHash) ? initialHash : 'overview');
    } catch (_err) {
      window.location.href = '/login';
    }
  }

  init();
})();
