/**
 * PolicyMind AI — Employee AI Policy Chatbot Controller
 *
 * Connects every individual employee account directly to the shared Stage 5
 * local RAG knowledge base while isolating conversation history per user_id
 * in SQLite. Uses strict `textContent` DOM rendering to prevent XSS.
 */

(() => {
  const api = window.PolicyMindAPI;

  // State
  let currentUser = null;
  let conversations = [];
  let activeConversationId = null;
  let isSending = false;

  // DOM Elements
  const chatSidebar = document.getElementById('chatSidebar');
  const chatBackdrop = document.getElementById('chatBackdrop');
  const mobileSidebarBtn = document.getElementById('mobileSidebarBtn');

  const empAvatar = document.getElementById('empAvatar');
  const empSidebarName = document.getElementById('empSidebarName');
  const empSidebarMeta = document.getElementById('empSidebarMeta');
  const hrSwitchLink = document.getElementById('hrSwitchLink');

  const empGreeting = document.getElementById('empGreeting');
  const activeChatTitle = document.getElementById('activeChatTitle');
  const conversationList = document.getElementById('conversationList');

  const chatScrollArea = document.getElementById('chatScrollArea');
  const chatWelcome = document.getElementById('chatWelcome');
  const chatMessages = document.getElementById('chatMessages');

  const chatComposerForm = document.getElementById('chatComposerForm');
  const chatInput = document.getElementById('chatInput');
  const chatSendBtn = document.getElementById('chatSendBtn');

  const newChatBtn = document.getElementById('newChatBtn');
  const topbarNewChatBtn = document.getElementById('topbarNewChatBtn');

  function initialsFor(name) {
    const parts = String(name || '')
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (parts.length === 0) return 'PM';
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function formatShortTime(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    return d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
  }

  function formatConvDate(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    const now = new Date();
    const sameDay =
      d.getFullYear() === now.getFullYear() &&
      d.getMonth() === now.getMonth() &&
      d.getDate() === now.getDate();
    if (sameDay) {
      return d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
    }
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  }

  function closeMobileSidebar() {
    if (chatSidebar) chatSidebar.classList.remove('is-open');
    if (chatBackdrop) chatBackdrop.hidden = true;
  }

  function openMobileSidebar() {
    if (chatSidebar) chatSidebar.classList.add('is-open');
    if (chatBackdrop) chatBackdrop.hidden = false;
  }

  if (mobileSidebarBtn) {
    mobileSidebarBtn.addEventListener('click', () => {
      if (chatSidebar.classList.contains('is-open')) {
        closeMobileSidebar();
      } else {
        openMobileSidebar();
      }
    });
  }
  if (chatBackdrop) {
    chatBackdrop.addEventListener('click', closeMobileSidebar);
  }

  function scrollToBottom() {
    if (!chatScrollArea) return;
    requestAnimationFrame(() => {
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    });
  }

  function updateComposerState() {
    const hasText = chatInput.value.trim().length > 0;
    chatSendBtn.disabled = isSending || !hasText;
  }

  function autoResizeTextarea() {
    chatInput.style.height = 'auto';
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 160)}px`;
  }

  chatInput.addEventListener('input', () => {
    autoResizeTextarea();
    updateComposerState();
  });

  chatInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (!chatSendBtn.disabled) {
        chatComposerForm.requestSubmit();
      }
    }
  });

  /**
   * Safely extract readable plain text from any string, nested object, array, or null value.
   * Never converts a JavaScript object into "[object Object]".
   */
  function extractReadableText(value, depth = 0) {
    if (depth > 6 || value === null || value === undefined) return '';
    if (typeof value === 'string') {
      const trimmed = value.trim();
      return trimmed === '[object Object]' ? '' : trimmed;
    }
    if (typeof value === 'number' || typeof value === 'boolean') {
      return String(value);
    }
    if (Array.isArray(value)) {
      return value
        .map((item) => extractReadableText(item, depth + 1))
        .filter(Boolean)
        .join('\n')
        .trim();
    }
    if (typeof value === 'object') {
      const keys = ['answer', 'content', 'text', 'response', 'message', 'detail', 'data', 'result', 'output', 'error'];
      for (const key of keys) {
        if (value[key] !== undefined && value[key] !== null) {
          const nested = extractReadableText(value[key], depth + 1);
          if (nested) return nested;
        }
      }
    }
    return '';
  }

  /**
   * Normalize verified policy sources from either `sources` or `citations` without
   * exposing raw objects or internal metadata.
   */
  function normalizeSources(rawList) {
    if (!Array.isArray(rawList)) return [];
    const seen = new Set();
    const cleaned = [];
    rawList.forEach((entry) => {
      if (!entry) return;
      if (typeof entry === 'string') {
        const text = entry.trim();
        if (!text || text === '[object Object]' || seen.has(text)) return;
        seen.add(text);
        cleaned.push({ policy_title: text, version: '', page_number: null, section_heading: '' });
        return;
      }
      if (typeof entry !== 'object') return;
      const title =
        extractReadableText(entry.policy_title || entry.document || entry.title || entry.file_name) ||
        'Company Policy';
      const version = extractReadableText(entry.version);
      const rawPage = entry.page_number !== undefined ? entry.page_number : entry.page;
      const pageNum = Number.isFinite(Number(rawPage)) && Number(rawPage) > 0 ? Number(rawPage) : null;
      const section = extractReadableText(entry.section_heading || entry.section);
      const key = `${title}|${version}|${pageNum || ''}|${section}`;
      if (seen.has(key)) return;
      seen.add(key);
      cleaned.push({
        policy_title: title,
        version,
        page_number: pageNum,
        section_heading: section,
      });
    });
    return cleaned;
  }

  /**
   * Render plain text safely into clean paragraphs and bullet lists using `textContent`.
   */
  function renderFormattedBody(container, rawValue) {
    const text = extractReadableText(rawValue);
    if (!text) return;

    const lines = text.split(/\r?\n/);
    let currentList = null;

    lines.forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) {
        currentList = null;
        return;
      }

      const bulletMatch = line.match(/^[-•*]\s+(.*)$/);
      if (bulletMatch) {
        if (!currentList) {
          currentList = document.createElement('ul');
          currentList.className = 'chat-msg-list';
          container.appendChild(currentList);
        }
        const li = document.createElement('li');
        li.textContent = bulletMatch[1];
        currentList.appendChild(li);
      } else {
        currentList = null;
        const p = document.createElement('p');
        p.className = 'chat-msg-para';
        p.textContent = line;
        container.appendChild(p);
      }
    });
  }

  function createMessageNode({ role, content, citations = [], created_at = null, isError = false }) {
    const row = document.createElement('article');
    row.className = `chat-row chat-row--${role}`;

    if (role === 'assistant') {
      const mark = document.createElement('div');
      mark.className = 'chat-assistant-badge';
      mark.setAttribute('aria-hidden', 'true');
      mark.textContent = 'AI';
      row.appendChild(mark);
    }

    const bubble = document.createElement('div');
    bubble.className = `chat-bubble chat-bubble--${role}${isError ? ' chat-bubble--error' : ''}`;

    const body = document.createElement('div');
    body.className = 'chat-bubble-body';
    const safeText =
      extractReadableText(content) ||
      (isError
        ? 'Unable to process your policy question right now. Please try again.'
        : "I couldn't find this information in the uploaded company policy. Please contact HR for clarification.");
    renderFormattedBody(body, safeText);
    bubble.appendChild(body);

    const sources = normalizeSources(citations);
    if (role === 'assistant' && sources.length > 0) {
      const srcBlock = document.createElement('div');
      srcBlock.className = 'chat-citations';

      const srcTitle = document.createElement('div');
      srcTitle.className = 'chat-citations-title';
      srcTitle.textContent = sources.length === 1 ? 'Verified Policy Source' : 'Verified Policy Sources';
      srcBlock.appendChild(srcTitle);

      const srcList = document.createElement('ul');
      srcList.className = 'chat-citations-list';
      sources.forEach((c) => {
        const item = document.createElement('li');
        item.className = 'chat-citation-item';

        const docName = document.createElement('strong');
        docName.textContent = c.policy_title;

        const metaParts = [];
        if (c.version) metaParts.push(`v${c.version}`);
        if (c.page_number) metaParts.push(`Page ${c.page_number}`);
        if (c.section_heading) metaParts.push(c.section_heading);

        const meta = document.createElement('span');
        meta.className = 'chat-citation-meta';
        meta.textContent = metaParts.join(' · ');

        item.append(docName, meta);
        srcList.appendChild(item);
      });
      srcBlock.appendChild(srcList);
      bubble.appendChild(srcBlock);
    }

    if (created_at) {
      const timeEl = document.createElement('div');
      timeEl.className = 'chat-msg-time tabular-nums';
      timeEl.textContent = formatShortTime(created_at);
      bubble.appendChild(timeEl);
    }

    row.appendChild(bubble);
    return row;
  }

  function createThinkingNode() {
    const row = document.createElement('div');
    row.id = 'chatThinkingRow';
    row.className = 'chat-row chat-row--assistant';

    const mark = document.createElement('div');
    mark.className = 'chat-assistant-badge';
    mark.setAttribute('aria-hidden', 'true');
    mark.textContent = 'AI';

    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble chat-bubble--assistant chat-bubble--thinking';
    bubble.textContent = 'Searching approved company policies...';

    row.append(mark, bubble);
    return row;
  }

  function showThreadView() {
    chatWelcome.hidden = true;
    chatMessages.hidden = false;
  }

  function startNewConversation() {
    activeConversationId = null;
    activeChatTitle.textContent = 'New Policy Conversation';
    chatMessages.textContent = '';
    chatMessages.hidden = true;
    chatWelcome.hidden = false;
    renderConversationSidebar();
    closeMobileSidebar();
    chatInput.focus();
  }

  function renderConversationSidebar() {
    conversationList.textContent = '';

    if (!Array.isArray(conversations) || conversations.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'chat-history-empty';
      empty.textContent = 'Your private policy conversations will appear here.';
      conversationList.appendChild(empty);
      return;
    }

    conversations.forEach((conv) => {
      const wrap = document.createElement('div');
      wrap.className = `chat-history-item${conv.id === activeConversationId ? ' is-active' : ''}`;

      const selectBtn = document.createElement('button');
      selectBtn.type = 'button';
      selectBtn.className = 'chat-history-select';
      selectBtn.addEventListener('click', () => loadConversation(conv.id));

      const titleSpan = document.createElement('span');
      titleSpan.className = 'chat-history-title';
      titleSpan.textContent = conv.title || 'Policy Inquiry';

      const timeSpan = document.createElement('span');
      timeSpan.className = 'chat-history-time tabular-nums';
      timeSpan.textContent = formatConvDate(conv.updated_at || conv.created_at);

      selectBtn.append(titleSpan, timeSpan);

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'chat-history-delete';
      delBtn.setAttribute('aria-label', `Delete conversation ${conv.title || ''}`);
      delBtn.title = 'Delete conversation';
      delBtn.textContent = '×';
      delBtn.addEventListener('click', async (event) => {
        event.stopPropagation();
        await deleteConversation(conv.id);
      });

      wrap.append(selectBtn, delBtn);
      conversationList.appendChild(wrap);
    });
  }

  async function refreshConversationList() {
    try {
      const data = await api.listAiConversations(30);
      conversations = Array.isArray(data.conversations) ? data.conversations : [];
      renderConversationSidebar();
    } catch (err) {
      if (err && err.status === 401) {
        window.location.href = '/login';
      }
    }
  }

  async function loadConversation(conversationId) {
    if (!conversationId) return;
    try {
      const data = await api.getAiConversation(conversationId);
      const conv = data.conversation;
      const msgs = Array.isArray(data.messages) ? data.messages : [];

      activeConversationId = conv.id;
      activeChatTitle.textContent = conv.title || 'Policy Conversation';
      chatMessages.textContent = '';

      if (msgs.length === 0) {
        chatMessages.hidden = true;
        chatWelcome.hidden = false;
      } else {
        showThreadView();
        msgs.forEach((m) => {
          chatMessages.appendChild(
            createMessageNode({
              role: m.role === 'user' ? 'user' : 'assistant',
              content: extractReadableText(m.content !== undefined ? m.content : m.answer),
              citations: Array.isArray(m.sources)
                ? m.sources
                : Array.isArray(m.citations)
                  ? m.citations
                  : [],
              created_at: m.created_at,
            })
          );
        });
        scrollToBottom();
      }

      renderConversationSidebar();
      closeMobileSidebar();
      chatInput.focus();
    } catch (err) {
      if (err && err.status === 401) {
        window.location.href = '/login';
      }
    }
  }

  async function deleteConversation(conversationId) {
    try {
      await api.deleteAiConversation(conversationId);
      conversations = conversations.filter((c) => c.id !== conversationId);
      if (activeConversationId === conversationId) {
        startNewConversation();
      } else {
        renderConversationSidebar();
      }
    } catch (err) {
      if (err && err.status === 401) {
        window.location.href = '/login';
      }
    }
  }

  async function sendQuestion(rawQuestion) {
    const question = String(rawQuestion || '').trim();
    if (!question || isSending) return;

    isSending = true;
    chatInput.value = '';
    autoResizeTextarea();
    updateComposerState();

    showThreadView();
    const nowIso = new Date().toISOString();
    chatMessages.appendChild(
      createMessageNode({
        role: 'user',
        content: question,
        created_at: nowIso,
      })
    );

    const thinkingNode = createThinkingNode();
    chatMessages.appendChild(thinkingNode);
    scrollToBottom();

    try {
      const payload = { question };
      if (activeConversationId) {
        payload.conversation_id = activeConversationId;
      }

      const result = await api.askAiPolicy(payload);
      thinkingNode.remove();

      if (result && result.conversation_id) {
        activeConversationId = result.conversation_id;
      }
      if (activeChatTitle.textContent === 'New Policy Conversation') {
        activeChatTitle.textContent =
          question.length > 56 ? `${question.slice(0, 53)}...` : question;
      }

      const isFailure = Boolean(result && result.success === false);
      const answerText =
        extractReadableText(result && result.answer !== undefined ? result.answer : result) ||
        (isFailure
          ? 'Unable to process your policy question right now. Please try again or contact HR.'
          : "I couldn't find this information in the uploaded company policy. Please contact HR for clarification.");
      const sourcesList =
        result && Array.isArray(result.sources)
          ? result.sources
          : result && Array.isArray(result.citations)
            ? result.citations
            : [];

      chatMessages.appendChild(
        createMessageNode({
          role: 'assistant',
          content: answerText,
          citations: isFailure ? [] : sourcesList,
          created_at: new Date().toISOString(),
          isError: isFailure,
        })
      );
      scrollToBottom();
      await refreshConversationList();
    } catch (err) {
      thinkingNode.remove();
      if (err && err.status === 401) {
        window.location.href = '/login';
        return;
      }
      const message =
        extractReadableText(err && err.data ? err.data : null) ||
        extractReadableText(err && err.message ? err.message : err) ||
        'Unable to reach the PolicyMind AI engine right now. Please try again.';
      chatMessages.appendChild(
        createMessageNode({
          role: 'assistant',
          content: message,
          created_at: new Date().toISOString(),
          isError: true,
        })
      );
      scrollToBottom();
    } finally {
      isSending = false;
      updateComposerState();
      chatInput.focus();
    }
  }

  chatComposerForm.addEventListener('submit', (event) => {
    event.preventDefault();
    sendQuestion(chatInput.value);
  });

  document.querySelectorAll('[data-starter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const prompt = btn.getAttribute('data-starter');
      if (prompt) sendQuestion(prompt);
    });
  });

  if (newChatBtn) newChatBtn.addEventListener('click', startNewConversation);
  if (topbarNewChatBtn) topbarNewChatBtn.addEventListener('click', startNewConversation);

  async function handleLogout() {
    try {
      await api.logout();
    } finally {
      window.location.href = '/login';
    }
  }

  document.getElementById('empTopbarLogoutBtn').addEventListener('click', handleLogout);
  document.getElementById('empSidebarLogoutBtn').addEventListener('click', handleLogout);

  async function init() {
    try {
      const me = await api.getCurrentUser();
      if (!me || !me.user) {
        window.location.href = '/login';
        return;
      }

      currentUser = me.user;
      const username = currentUser.username || currentUser.login_name || '';

      empAvatar.textContent = initialsFor(currentUser.full_name);
      empSidebarName.textContent = currentUser.full_name;
      empSidebarMeta.textContent = `@${username} · ${currentUser.department}`;
      empGreeting.textContent = `Hi, ${currentUser.full_name}`;

      if (currentUser.role === 'hr_admin' && hrSwitchLink) {
        hrSwitchLink.hidden = false;
      }

      await refreshConversationList();
      chatInput.focus();
    } catch (_err) {
      window.location.href = '/login';
    }
  }

  init();
})();
