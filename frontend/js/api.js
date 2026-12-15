/**
 * PolicyMind AI — Reusable Frontend API Client
 *
 * Handles JSON and multipart PDF upload requests, CSRF header injection for
 * HttpOnly session cookies, and consistent error extraction.
 */

window.PolicyMindAPI = (() => {
  const CSRF_HEADER = { 'X-Requested-With': 'PolicyMind-Client' };

  function buildQuery(params = {}) {
    const entries = Object.entries(params).filter(
      ([, v]) => v !== undefined && v !== null && String(v) !== ''
    );
    if (entries.length === 0) return '';
    return `?${new URLSearchParams(entries.map(([k, v]) => [k, String(v)])).toString()}`;
  }

  function extractReadableError(value, depth = 0) {
    if (depth > 5 || value === null || value === undefined) return '';
    if (typeof value === 'string') {
      const cleaned = value.trim();
      return cleaned === '[object Object]' ? '' : cleaned;
    }
    if (typeof value === 'number' || typeof value === 'boolean') {
      return String(value);
    }
    if (Array.isArray(value)) {
      return value
        .map((item) => extractReadableError(item, depth + 1))
        .filter(Boolean)
        .join('; ')
        .trim();
    }
    if (typeof value === 'object') {
      const keys = ['message', 'detail', 'answer', 'error', 'msg', 'text', 'reason'];
      for (const key of keys) {
        if (value[key] !== undefined && value[key] !== null) {
          const nested = extractReadableError(value[key], depth + 1);
          if (nested) return nested;
        }
      }
    }
    return '';
  }

  async function request(path, options = {}) {
    const isFormData = options.body instanceof FormData;
    const headers = {
      ...CSRF_HEADER,
      ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
      ...(options.headers || {}),
    };

    const config = {
      method: options.method || 'GET',
      credentials: 'include',
      headers,
    };

    if (options.body !== undefined) {
      config.body = isFormData ? options.body : JSON.stringify(options.body);
    }

    const response = await fetch(path, config);
    const contentType = response.headers.get('content-type') || '';
    const isJson = contentType.includes('application/json');
    let data = null;
    if (isJson) {
      try {
        data = await response.json();
      } catch {
        data = null;
      }
    } else {
      try {
        const rawText = (await response.text()).trim();
        if (rawText) data = { message: rawText };
      } catch {
        data = null;
      }
    }

    if (!response.ok) {
      const message =
        extractReadableError(data) ||
        `Request failed (${response.status}). Please try again.`;
      const error = new Error(message);
      error.status = response.status;
      error.data = data;
      throw error;
    }

    return data;
  }

  function uploadMultipartWithProgress(path, formData, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', path, true);
      xhr.withCredentials = true;
      xhr.setRequestHeader('X-Requested-With', 'PolicyMind-Client');

      if (xhr.upload && typeof onProgress === 'function') {
        xhr.upload.addEventListener('progress', (event) => {
          if (event.lengthComputable && event.total > 0) {
            const pct = Math.min(100, Math.max(1, Math.round((event.loaded / event.total) * 100)));
            onProgress(pct, event.loaded, event.total);
          }
        });
      }

      xhr.addEventListener('load', () => {
        let data = null;
        try {
          data = xhr.responseText ? JSON.parse(xhr.responseText) : null;
        } catch {
          data = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          if (typeof onProgress === 'function') onProgress(100, 1, 1);
          resolve(data);
          return;
        }
        const message =
          extractReadableError(data) ||
          `Upload failed (${xhr.status}). Please try again.`;
        const error = new Error(message);
        error.status = xhr.status;
        error.data = data;
        reject(error);
      });

      xhr.addEventListener('error', () => {
        reject(new Error('Network error while uploading the policy PDF. Please try again.'));
      });

      xhr.addEventListener('abort', () => {
        reject(new Error('PDF upload was cancelled.'));
      });

      xhr.send(formData);
    });
  }

  return {
    // Authentication
    getSetupStatus() {
      return request('/api/auth/setup-status');
    },
    setupInitialAdmin(payload) {
      return request('/api/auth/setup-admin', { method: 'POST', body: payload });
    },
    login(payload) {
      return request('/api/auth/login', { method: 'POST', body: payload });
    },
    employeeLogin(payload) {
      return request('/api/auth/employee-login', { method: 'POST', body: payload });
    },
    getGoogleAuthStatus() {
      return request('/api/auth/google/status');
    },
    getGoogleAuthUrl(loginType, rememberMe = false) {
      return request(
        `/api/auth/google/url${buildQuery({
          login_type: loginType,
          remember_me: rememberMe ? '1' : '0',
        })}`
      );
    },
    getCurrentUser() {
      return request('/api/auth/me');
    },
    logout() {
      return request('/api/auth/logout', { method: 'POST' });
    },
    changePassword(payload) {
      return request('/api/auth/change-password', {
        method: 'POST',
        body: payload,
      });
    },

    // HR Employee & Account Management (by unique internal userId)
    listUsers() {
      return request('/api/users');
    },
    createUser(payload) {
      return request('/api/users', { method: 'POST', body: payload });
    },
    updateUser(userId, payload) {
      return request(`/api/users/${encodeURIComponent(userId)}`, {
        method: 'PUT',
        body: payload,
      });
    },
    updateUserStatus(userId, isActive) {
      return request(`/api/users/${encodeURIComponent(userId)}/status`, {
        method: 'PATCH',
        body: { is_active: isActive },
      });
    },

    // HR Dashboard & Analytics (HR/Admin Only)
    getHrOverview() {
      return request('/api/hr/dashboard/overview');
    },
    getHrPolicies(params) {
      return request(`/api/hr/policies${buildQuery(params)}`);
    },
    getHrPolicySummary() {
      return request('/api/hr/policies/summary');
    },
    uploadPolicyPdf(formData, onProgress) {
      if (typeof onProgress === 'function') {
        return uploadMultipartWithProgress('/api/hr/policies/upload', formData, onProgress);
      }
      return request('/api/hr/policies/upload', {
        method: 'POST',
        body: formData,
      });
    },
    uploadPolicyRevision(policyId, formData, onProgress) {
      const url = `/api/hr/policies/${encodeURIComponent(policyId)}/versions`;
      if (typeof onProgress === 'function') {
        return uploadMultipartWithProgress(url, formData, onProgress);
      }
      return request(url, {
        method: 'POST',
        body: formData,
      });
    },
    getHrPolicyDetail(policyId) {
      return request(`/api/hr/policies/${encodeURIComponent(policyId)}`);
    },
    getHrPolicyStatus(policyId) {
      return request(`/api/hr/policies/${encodeURIComponent(policyId)}/status`);
    },
    trainHrPolicy(policyId) {
      return request(`/api/hr/policies/${encodeURIComponent(policyId)}/train`, {
        method: 'POST',
      });
    },
    retryHrPolicy(policyId) {
      return request(`/api/hr/policies/${encodeURIComponent(policyId)}/retry`, {
        method: 'POST',
      });
    },
    deleteHrPolicy(policyId) {
      return request(`/api/hr/policies/${encodeURIComponent(policyId)}`, {
        method: 'DELETE',
      });
    },
    getHrPolicyFileUrl(policyId, disposition = 'inline') {
      return `/api/hr/policies/${encodeURIComponent(policyId)}/file?disposition=${encodeURIComponent(disposition)}`;
    },

    // Stage 4: Policy Version History, Compare, Train, Retry & Approval
    getHrPolicyVersions(params) {
      return request(`/api/hr/policy-versions${buildQuery(params)}`);
    },
    getHrPolicyVersionDetail(versionId) {
      return request(`/api/hr/policy-versions/${encodeURIComponent(versionId)}`);
    },
    getHrPolicyVersionStatus(versionId) {
      return request(`/api/hr/policy-versions/${encodeURIComponent(versionId)}/status`);
    },
    trainHrPolicyVersion(versionId) {
      return request(`/api/hr/policy-versions/${encodeURIComponent(versionId)}/train`, {
        method: 'POST',
      });
    },
    retryHrPolicyVersion(versionId) {
      return request(`/api/hr/policy-versions/${encodeURIComponent(versionId)}/retry`, {
        method: 'POST',
      });
    },
    approveHrPolicyVersion(versionId) {
      return request(`/api/hr/policy-versions/${encodeURIComponent(versionId)}/approve`, {
        method: 'POST',
      });
    },
    compareHrPolicyVersions(leftVersionId, rightVersionId) {
      return request(
        `/api/hr/policy-versions/compare${buildQuery({
          left_version_id: leftVersionId,
          right_version_id: rightVersionId,
        })}`
      );
    },
    getHrPolicyVersionFileUrl(versionId, disposition = 'inline') {
      return `/api/hr/policy-versions/${encodeURIComponent(versionId)}/file?disposition=${encodeURIComponent(disposition)}`;
    },

    // Employee Active-Only Policy Access
    getEmployeeActivePolicies() {
      return request('/api/employee/policies/active');
    },
    retrieveEmployeePolicies(query, topK = 5) {
      return request('/api/employee/policies/retrieve', {
        method: 'POST',
        body: { query, top_k: topK },
      });
    },

    getHrKnowledgeBase() {
      return request('/api/hr/knowledge-base');
    },
    getHrQuestions(params) {
      return request(`/api/hr/questions${buildQuery(params)}`);
    },
    answerHrQuestion(questionId, answerText) {
      return request(`/api/hr/questions/${encodeURIComponent(questionId)}/answer`, {
        method: 'PATCH',
        body: { answer_text: answerText },
      });
    },
    getHrAnalytics(days = 14) {
      return request(`/api/hr/analytics${buildQuery({ days })}`);
    },
    getHrActivityLogs(params) {
      return request(`/api/hr/activity-logs${buildQuery(params)}`);
    },
    getHrNotifications() {
      return request('/api/hr/notifications');
    },
    getHrSettings() {
      return request('/api/hr/settings');
    },
    updateHrSettings(payload) {
      return request('/api/hr/settings', { method: 'PUT', body: payload });
    },

    // Stage 5: Local RAG AI Intelligence Engine
    getAiHealth() {
      return request('/api/ai/health');
    },
    getAiKnowledgeBaseStatus() {
      return request('/api/ai/knowledge-base/status');
    },
    getAiIndexingStatus(policyId) {
      return request(`/api/ai/indexing-status${buildQuery({ policy_id: policyId })}`);
    },
    getAiHrDiagnostics() {
      return request('/api/ai/hr/diagnostics');
    },
    hrHistoricalSearch(payload) {
      return request('/api/ai/hr/historical-search', { method: 'POST', body: payload });
    },
    searchAiPolicies(payload) {
      return request('/api/ai/search', { method: 'POST', body: payload });
    },
    getAiSources(payload) {
      return request('/api/ai/sources', { method: 'POST', body: payload });
    },
    askAiPolicy(payload) {
      return request('/api/ai/ask', { method: 'POST', body: payload });
    },
    listAiConversations(limit = 20) {
      return request(`/api/ai/conversations${buildQuery({ limit })}`);
    },
    getAiConversation(conversationId) {
      return request(`/api/ai/conversations/${encodeURIComponent(conversationId)}`);
    },
    deleteAiConversation(conversationId) {
      return request(`/api/ai/conversations/${encodeURIComponent(conversationId)}`, {
        method: 'DELETE',
      });
    },
  };
})();
