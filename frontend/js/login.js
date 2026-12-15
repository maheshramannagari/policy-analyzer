/**
 * PolicyMind AI — HR & Employee Portal Login Controller
 *
 * - HR Login: Registered `.hr` username OR Continue with Google (OAuth 2.0 / OIDC)
 * - Employee Login: Full Name + Department (direct portal entry with automatic unique
 *   `name.employee` / `name2.employee` usernames) OR Continue with Google (if configured)
 */

(() => {
  const api = window.PolicyMindAPI;

  // DOM References
  const cardLoading = document.getElementById('cardLoading');
  const authHeader = document.getElementById('authHeader');
  const authKicker = document.getElementById('authKicker');
  const authTitle = document.getElementById('authTitle');
  const authSubtitle = document.getElementById('authSubtitle');

  const alertBanner = document.getElementById('alertBanner');
  const alertIcon = document.getElementById('alertIcon');
  const alertMessage = document.getElementById('alertMessage');

  const portalSelectView = document.getElementById('portalSelectView');
  const selectHrPortalBtn = document.getElementById('selectHrPortalBtn');
  const selectEmployeePortalBtn = document.getElementById('selectEmployeePortalBtn');
  const backToPortalSelectBtn = document.getElementById('backToPortalSelectBtn');
  const setupBackToPortalSelectBtn = document.getElementById('setupBackToPortalSelectBtn');

  const loginForm = document.getElementById('loginForm');
  const setupAdminForm = document.getElementById('setupAdminForm');

  const hrLoginFields = document.getElementById('hrLoginFields');
  const employeeLoginFields = document.getElementById('employeeLoginFields');
  const empLoginFullNameInput = document.getElementById('empLoginFullName');
  const empLoginDepartmentInput = document.getElementById('empLoginDepartment');
  const empUsernamePreviewChip = document.getElementById('empUsernamePreviewChip');

  const loginSubmitBtn = document.getElementById('loginSubmitBtn');
  const googleAuthSection = document.getElementById('googleAuthSection');
  const googleSignInBtn = document.getElementById('googleSignInBtn');
  const googleSignInHint = document.getElementById('googleSignInHint');
  const loginSecurityNotice = document.getElementById('loginSecurityNotice');
  const setupSubmitBtn = document.getElementById('setupSubmitBtn');

  const tabHrLogin = document.getElementById('tabHrLogin');
  const tabEmployeeLogin = document.getElementById('tabEmployeeLogin');
  const loginUsernameInput = document.getElementById('loginName');

  const setupFullNameInput = document.getElementById('setupFullName');
  const setupUsernameInput = document.getElementById('setupUsername');
  const setupGoogleEmailInput = document.getElementById('setupGoogleEmail');
  const heroVisualImg = document.getElementById('heroVisualImg');

  let selectedLoginType = 'hr_admin';
  let isSystemInitialized = true;
  let googleOAuthConfigured = false;
  let setupUsernameEdited = false;
  let activeOAuthPopup = null;
  let popupCloseTimer = null;

  function suggestRoleUsername(fullName, role) {
    const suffix = role === 'hr_admin' ? '.hr' : '.employee';
    let base = String(fullName || '')
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '.')
      .replace(/\.{2,}/g, '.')
      .replace(/^[._-]+|[._-]+$/g, '')
      .slice(0, 26);
    if (base.endsWith('.hr')) base = base.slice(0, -3).replace(/[._-]+$/, '');
    if (base.endsWith('.employee')) base = base.slice(0, -9).replace(/[._-]+$/, '');
    return base ? `${base}${suffix}` : '';
  }

  // Resilient image fallback
  if (heroVisualImg) {
    heroVisualImg.addEventListener('error', () => {
      const frame = heroVisualImg.parentElement;
      if (!frame) return;
      heroVisualImg.remove();
      const fallback = document.createElement('div');
      fallback.className = 'visual-fallback';
      const heading = document.createElement('strong');
      heading.textContent = 'PolicyMind AI Knowledge Architecture';
      const sub = document.createElement('span');
      sub.textContent = 'Structured HR Policy Vault · Role-Based Access';
      fallback.append(heading, sub);
      frame.prepend(fallback);
    });
  }

  function showAlert(type, message) {
    alertBanner.hidden = false;
    alertBanner.className = `alert-banner alert-banner--${type}`;
    alertMessage.textContent = message;
    alertIcon.textContent = type === 'success' ? '✓' : type === 'error' ? '!' : 'i';
  }

  function clearAlert() {
    alertBanner.hidden = true;
    alertMessage.textContent = '';
  }

  function setButtonLoading(button, isLoading, loadingText, darkSpinner = false) {
    if (!button) return;
    if (isLoading) {
      if (!button.dataset.originalHtml) {
        button.dataset.originalHtml = button.innerHTML;
      }
      button.disabled = true;
      button.textContent = '';
      const spinner = document.createElement('span');
      spinner.className = darkSpinner ? 'spinner spinner--dark' : 'spinner';
      spinner.setAttribute('aria-hidden', 'true');
      const label = document.createElement('span');
      label.textContent = loadingText;
      button.append(spinner, label);
    } else {
      button.disabled = false;
      if (button.dataset.originalHtml) {
        button.innerHTML = button.dataset.originalHtml;
        delete button.dataset.originalHtml;
      }
    }
  }

  function cleanupOAuthPopupState() {
    if (popupCloseTimer) {
      clearInterval(popupCloseTimer);
      popupCloseTimer = null;
    }
    activeOAuthPopup = null;
    setButtonLoading(googleSignInBtn, false);
  }

  function syncGoogleSectionVisibility() {
    if (!googleAuthSection) return;
    // Employee Login displays Continue with Google only if Google OAuth is configured.
    // HR Login preserves Google Sign-In availability.
    if (selectedLoginType === 'employee') {
      googleAuthSection.hidden = !googleOAuthConfigured;
    } else {
      googleAuthSection.hidden = false;
    }
  }

  function setLoginType(loginType) {
    selectedLoginType = loginType === 'employee' ? 'employee' : 'hr_admin';
    const isHr = selectedLoginType === 'hr_admin';

    if (tabHrLogin) {
      tabHrLogin.classList.toggle('is-active', isHr);
      tabHrLogin.setAttribute('aria-selected', String(isHr));
    }
    if (tabEmployeeLogin) {
      tabEmployeeLogin.classList.toggle('is-active', !isHr);
      tabEmployeeLogin.setAttribute('aria-selected', String(!isHr));
    }

    if (hrLoginFields) hrLoginFields.hidden = !isHr;
    if (employeeLoginFields) employeeLoginFields.hidden = isHr;

    const submitText = document.getElementById('loginSubmitText');
    if (submitText) {
      submitText.textContent = isHr ? 'Continue with Username' : 'Continue';
    }

    if (authKicker && authTitle && authSubtitle && !loginForm.hidden) {
      if (isHr) {
        authKicker.textContent = 'HR / Admin Portal';
        authTitle.textContent = 'HR Login';
        authSubtitle.textContent =
          'Sign in with your registered HR username (.hr) or authorized Google account.';
      } else {
        authKicker.textContent = 'Employee Policy Portal';
        authTitle.textContent = 'Employee Login';
        authSubtitle.textContent =
          'Enter your full name and department to access the PolicyMind AI chatbot directly.';
      }
    }

    if (googleSignInHint) {
      googleSignInHint.textContent = isHr
        ? 'Uses your HR-registered Google account to access the HR Dashboard.'
        : 'Uses your registered employee Google account to open the AI Policy Chatbot.';
    }

    if (loginSecurityNotice) {
      loginSecurityNotice.textContent = '';
      const strong = document.createElement('strong');
      if (isHr) {
        strong.textContent = 'Access Safeguard: ';
        loginSecurityNotice.append(
          strong,
          'HR Login enforces registered .hr usernames and server-verified Google OAuth 2.0 against pre-registered HR accounts.'
        );
      } else {
        strong.textContent = 'Security Notice: ';
        loginSecurityNotice.append(
          strong,
          "Name-and-department-only login does not verify a person's identity. Do not use it to protect confidential company information without proper authentication."
        );
      }
    }

    syncGoogleSectionVisibility();
    clearAlert();

    if (!loginForm.hidden) {
      if (isHr && loginUsernameInput) {
        loginUsernameInput.focus();
      } else if (!isHr && empLoginFullNameInput) {
        empLoginFullNameInput.focus();
      }
    }
  }

  function openSelectedPortal(portalType) {
    if (portalType === 'hr_admin') {
      if (!isSystemInitialized) {
        switchView('setup');
        return;
      }
      selectedLoginType = 'hr_admin';
      switchView('login');
      return;
    }
    selectedLoginType = 'employee';
    switchView('login');
  }

  if (selectHrPortalBtn) {
    selectHrPortalBtn.addEventListener('click', () => openSelectedPortal('hr_admin'));
  }
  if (selectEmployeePortalBtn) {
    selectEmployeePortalBtn.addEventListener('click', () => openSelectedPortal('employee'));
  }
  if (backToPortalSelectBtn) {
    backToPortalSelectBtn.addEventListener('click', () => switchView('select'));
  }
  if (setupBackToPortalSelectBtn) {
    setupBackToPortalSelectBtn.addEventListener('click', () => switchView('select'));
  }

  document.querySelectorAll('[data-login-type]').forEach((tab) => {
    tab.addEventListener('click', () => {
      const targetType = tab.getAttribute('data-login-type');
      if (targetType === 'hr_admin' && !isSystemInitialized) {
        switchView('setup');
        return;
      }
      setLoginType(targetType);
    });
  });

  // Live preview of generated `name.employee` format on Employee Login
  if (empLoginFullNameInput && empUsernamePreviewChip) {
    empLoginFullNameInput.addEventListener('input', () => {
      const raw = empLoginFullNameInput.value.trim();
      if (!raw) {
        empUsernamePreviewChip.textContent = 'name.employee';
        return;
      }
      if (raw.toLowerCase().endsWith('.employee')) {
        empUsernamePreviewChip.textContent = raw.toLowerCase();
      } else {
        empUsernamePreviewChip.textContent =
          suggestRoleUsername(raw, 'employee') || 'name.employee';
      }
    });
  }

  function switchView(view) {
    clearAlert();
    cardLoading.hidden = true;
    authHeader.hidden = false;
    if (portalSelectView) portalSelectView.hidden = view !== 'select';
    loginForm.hidden = view !== 'login';
    setupAdminForm.hidden = view !== 'setup';

    if (view === 'select') {
      authKicker.textContent = 'Welcome to PolicyMind AI';
      authTitle.textContent = 'Choose Your Login Portal';
      authSubtitle.textContent =
        'Select HR Login or Employee Login below to access your PolicyMind AI workspace.';
    } else if (view === 'login') {
      setLoginType(selectedLoginType);
    } else if (view === 'setup') {
      authKicker.textContent = 'First-Time Organization Setup';
      authTitle.textContent = 'Create Primary HR Admin';
      authSubtitle.textContent =
        'No HR administrator exists yet. Register the primary HR account (.hr) to unlock the HR dashboard.';
      if (setupFullNameInput) setupFullNameInput.focus();
    }
  }

  // Auto-suggest role-based `.hr` username from HR Full Name during initial setup
  if (setupFullNameInput && setupUsernameInput) {
    setupUsernameInput.addEventListener('input', () => {
      setupUsernameEdited = setupUsernameInput.value.trim().length > 0;
    });
    setupFullNameInput.addEventListener('input', () => {
      if (!setupUsernameEdited) {
        setupUsernameInput.value = suggestRoleUsername(setupFullNameInput.value, 'hr_admin');
      }
    });
  }

  // Form Submission: HR Username Login OR Employee Full Name + Department Login
  loginForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    clearAlert();

    const rememberMe = Boolean(document.getElementById('rememberMe')?.checked);

    if (selectedLoginType === 'hr_admin') {
      const username = (loginUsernameInput ? loginUsernameInput.value : '').trim().toLowerCase();
      if (!username) {
        showAlert('error', 'Please enter your registered HR username (e.g. mahesh.hr).');
        return;
      }
      if (!username.endsWith('.hr')) {
        showAlert(
          'error',
          username.endsWith('.employee')
            ? "Access denied. Employee usernames ('.employee') cannot use HR Login. Please switch to Employee Login."
            : "HR Login accepts only '.hr' usernames (for example, mahesh.hr)."
        );
        return;
      }

      setButtonLoading(loginSubmitBtn, true, 'Verifying HR username...');
      try {
        const result = await api.login({
          username,
          login_type: 'hr_admin',
          remember_me: rememberMe,
        });
        showAlert('success', `Welcome, ${result.user.full_name}. Opening your HR dashboard...`);
        window.location.href = result.redirect_url;
      } catch (err) {
        setButtonLoading(loginSubmitBtn, false);
        showAlert('error', err.message);
      }
      return;
    }

    // Employee Login: Full Name + Department -> Direct Employee Portal Entry
    const fullName = (empLoginFullNameInput ? empLoginFullNameInput.value : '').trim();
    const department = (empLoginDepartmentInput ? empLoginDepartmentInput.value : '').trim();

    if (!fullName) {
      showAlert('error', 'Please enter your full name.');
      if (empLoginFullNameInput) empLoginFullNameInput.focus();
      return;
    }
    if (!department) {
      showAlert('error', 'Please enter your department (for example, CSE, ECE, IT).');
      if (empLoginDepartmentInput) empLoginDepartmentInput.focus();
      return;
    }

    setButtonLoading(loginSubmitBtn, true, 'Opening employee portal...');
    try {
      const result = await api.employeeLogin({
        full_name: fullName,
        department,
        remember_me: rememberMe,
      });
      showAlert('success', result.message || 'Opening your employee portal...');
      window.location.href = result.redirect_url;
    } catch (err) {
      setButtonLoading(loginSubmitBtn, false);
      showAlert('error', err.message);
    }
  });

  // Continue with Google (Popup OAuth 2.0 / OpenID Connect)
  window.addEventListener('message', (event) => {
    if (event.origin !== window.location.origin) return;
    if (activeOAuthPopup && event.source !== activeOAuthPopup) return;
    const data = event.data;
    if (!data || typeof data !== 'object') return;

    if (data.type === 'OAUTH_AUTH_SUCCESS' && data.redirect_url) {
      cleanupOAuthPopupState();
      const displayName = (data.user && data.user.full_name) || 'back';
      showAlert('success', `Welcome, ${displayName}. Opening your workspace...`);
      window.location.href = data.redirect_url;
    } else if (data.type === 'OAUTH_AUTH_ERROR') {
      cleanupOAuthPopupState();
      showAlert('error', data.error || 'Google sign-in could not be completed.');
    }
  });

  if (googleSignInBtn) {
    googleSignInBtn.addEventListener('click', async () => {
      clearAlert();
      const rememberMe = Boolean(document.getElementById('rememberMe')?.checked);
      setButtonLoading(googleSignInBtn, true, 'Opening Google Sign-In...', true);

      try {
        const data = await api.getGoogleAuthUrl(selectedLoginType, rememberMe);
        const width = 560;
        const height = 680;
        const left = Math.max(0, Math.round(window.screenX + (window.outerWidth - width) / 2));
        const top = Math.max(0, Math.round(window.screenY + (window.outerHeight - height) / 2));

        const popup = window.open(
          data.url,
          'policymind_google_oauth',
          `width=${width},height=${height},left=${left},top=${top},resizable=yes,scrollbars=yes`
        );

        if (!popup) {
          setButtonLoading(googleSignInBtn, false);
          showAlert(
            'error',
            'Popup blocked by your browser. Please allow popups for this site and click Continue with Google again.'
          );
          return;
        }

        activeOAuthPopup = popup;
        popup.focus();

        if (popupCloseTimer) clearInterval(popupCloseTimer);
        popupCloseTimer = setInterval(async () => {
          if (!activeOAuthPopup || activeOAuthPopup.closed) {
            cleanupOAuthPopupState();
            try {
              const me = await api.getCurrentUser();
              if (me && me.redirect_url) {
                window.location.href = me.redirect_url;
              }
            } catch (_unauth) {
              // User closed the popup or login was denied
            }
          }
        }, 450);
      } catch (err) {
        cleanupOAuthPopupState();
        showAlert('error', err.message);
      }
    });
  }

  // Initial HR Admin Setup submission
  setupAdminForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    clearAlert();

    const fullName = setupFullNameInput ? setupFullNameInput.value.trim() : '';
    const username = setupUsernameInput
      ? setupUsernameInput.value.trim().toLowerCase()
      : suggestRoleUsername(fullName, 'hr_admin');
    const googleEmail = setupGoogleEmailInput ? setupGoogleEmailInput.value.trim().toLowerCase() : '';

    const payload = {
      full_name: fullName,
      username,
      google_email: googleEmail || undefined,
      department: document.getElementById('setupDepartment').value.trim() || 'Human Resources',
    };

    if (!payload.full_name || !payload.username) {
      showAlert(
        'error',
        'Please enter both your HR full name and HR username (e.g. mahesh.hr) to complete initial setup.'
      );
      return;
    }

    setButtonLoading(setupSubmitBtn, true, 'Creating HR Admin...');
    try {
      const result = await api.setupInitialAdmin(payload);
      isSystemInitialized = true;
      showAlert('success', 'HR Admin account created. Opening your HR dashboard...');
      window.location.href = result.redirect_url;
    } catch (err) {
      setButtonLoading(setupSubmitBtn, false);
      showAlert('error', err.message);
      if (err.status === 409) {
        isSystemInitialized = true;
        setTimeout(() => {
          selectedLoginType = 'hr_admin';
          switchView('login');
        }, 1200);
      }
    }
  });

  // Bootstrap page state: always display the Main Login Selection (HR Login + Employee Login)
  // immediately without auto-redirecting to HR Login or any dashboard.
  async function init() {
    try {
      const [status, googleStatus] = await Promise.all([
        api.getSetupStatus(),
        api.getGoogleAuthStatus().catch(() => ({ configured: false })),
      ]);
      isSystemInitialized = Boolean(status && status.initialized);
      googleOAuthConfigured = Boolean(googleStatus && googleStatus.configured);

      const urlRole = (new URLSearchParams(window.location.search).get('role') || '')
        .trim()
        .toLowerCase();
      if (urlRole === 'employee') {
        openSelectedPortal('employee');
        return;
      }
      if (urlRole === 'hr' || urlRole === 'hr_admin') {
        openSelectedPortal('hr_admin');
        return;
      }

      switchView('select');
    } catch (_err) {
      cardLoading.hidden = true;
      authHeader.hidden = false;
      if (portalSelectView) portalSelectView.hidden = false;
      showAlert('error', 'Unable to connect to the PolicyMind AI backend. Please verify the server is running.');
    }
  }

  init();
})();
