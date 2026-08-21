/**
 * app.js — ATLAS AI Knowledge Navigation Chatbot Logic
 * Full integration with AtlasTransformer model backend & interactive UI.
 */

document.addEventListener('DOMContentLoaded', () => {
  // DOM Elements
  const welcomeScreen = document.getElementById('welcomeScreen');
  const conversationStream = document.getElementById('conversationStream');
  const messagesContainer = document.getElementById('messagesContainer');
  const chatInput = document.getElementById('chatInput');
  const btnSend = document.getElementById('btnSend');
  const btnNewChat = document.getElementById('btnNewChat');
  const tokenEstimate = document.getElementById('tokenEstimate');
  const modelBadgeBtn = document.getElementById('modelBadgeBtn');
  const modelMenuPopup = document.getElementById('modelMenuPopup');
  const currentModelLabel = document.getElementById('currentModelLabel');
  const mobileMenuBtn = document.getElementById('mobileMenuBtn');
  const sidebar = document.getElementById('sidebar');
  const sidebarOverlay = document.getElementById('sidebarOverlay');
  const btnThemeToggle = document.getElementById('btnThemeToggle');
  const recentItems = document.querySelectorAll('.recent-item');
  const actionCards = document.querySelectorAll('.atlas-card');
  const toggleChips = document.querySelectorAll('.toggle-chip');

  // Application State
  const state = {
    currentModel: 'Atlas-1',
    messages: [],
    isGenerating: false,
    activeTools: new Set(),
    activeChatId: null,
    generationParams: {
      max_new_tokens: 256,
      temperature: 0.7,
      top_p: 0.9,
      frequency_penalty: 0.0,
      presence_penalty: 0.0,
      stop_sequences: '',
    },
  };

  // -------------------------------------------------------------------------
  // Input State & Token Estimation
  // -------------------------------------------------------------------------
  function updateInputState() {
    if (!chatInput || !btnSend) return;
    const text = chatInput.value.trim();
    const hasText = text.length > 0;

    btnSend.disabled = !hasText || state.isGenerating;

    // Estimate tokens (~3.8 characters per token in English)
    const estimatedCount = hasText ? Math.max(1, Math.ceil(text.length / 3.8)) : 0;
    if (tokenEstimate) {
      tokenEstimate.textContent = `${estimatedCount} tokens`;
    }

    // Auto-adjust height
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + 'px';
  }

  // Bind all input events
  if (chatInput) {
    chatInput.addEventListener('input', updateInputState);
    chatInput.addEventListener('keyup', updateInputState);
    chatInput.addEventListener('change', updateInputState);
    chatInput.addEventListener('paste', () => setTimeout(updateInputState, 10));

    // Keyboard shortcut: Enter to send, Shift+Enter for newline
    chatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const text = chatInput.value.trim();
        if (text.length > 0 && !state.isGenerating) {
          handleUserSubmit(text);
        }
      }
    });
  }

  // Initial update
  updateInputState();

  // -------------------------------------------------------------------------
  // Model Selector & Generation Settings (Tune) Panel
  // -------------------------------------------------------------------------
  const modelTuneBtn = document.getElementById('modelTuneBtn');
  const modelSettingsPanel = document.getElementById('modelSettingsPanel');
  const sliderMaxTokens = document.getElementById('sliderMaxTokens');
  const valMaxTokens = document.getElementById('valMaxTokens');
  const sliderTemperature = document.getElementById('sliderTemperature');
  const valTemperature = document.getElementById('valTemperature');
  const lblPrecise = document.getElementById('lblPrecise');
  const lblBalanced = document.getElementById('lblBalanced');
  const lblCreative = document.getElementById('lblCreative');
  const sliderTopP = document.getElementById('sliderTopP');
  const valTopP = document.getElementById('valTopP');
  const sliderFreqPenalty = document.getElementById('sliderFreqPenalty');
  const valFreqPenalty = document.getElementById('valFreqPenalty');
  const sliderPresPenalty = document.getElementById('sliderPresPenalty');
  const valPresPenalty = document.getElementById('valPresPenalty');
  const inputStopSequences = document.getElementById('inputStopSequences');
  const btnResetParams = document.getElementById('btnResetParams');

  // Tune Button Toggle
  if (modelTuneBtn && modelSettingsPanel) {
    modelTuneBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (modelMenuPopup) modelMenuPopup.classList.remove('open');
      const isOpen = modelSettingsPanel.classList.toggle('open');
      modelTuneBtn.classList.toggle('active', isOpen);
    });
  }

  // Model Selection Dropdown Toggle
  if (modelBadgeBtn && modelMenuPopup) {
    modelBadgeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (modelSettingsPanel) {
        modelSettingsPanel.classList.remove('open');
        if (modelTuneBtn) modelTuneBtn.classList.remove('active');
      }
      modelMenuPopup.classList.toggle('open');
    });

    document.querySelectorAll('.model-option').forEach(option => {
      option.addEventListener('click', (e) => {
        e.stopPropagation();
        document.querySelectorAll('.model-option').forEach(o => o.classList.remove('active'));
        option.classList.add('active');
        const modelTitle = option.querySelector('.option-title').textContent.split(' ')[0];
        state.currentModel = modelTitle;
        if (currentModelLabel) currentModelLabel.textContent = modelTitle;
        modelMenuPopup.classList.remove('open');
      });
    });
  }

  // Close floating popups when clicking outside
  document.addEventListener('click', (e) => {
    if (modelMenuPopup && !e.target.closest('#modelSelector')) {
      modelMenuPopup.classList.remove('open');
    }
    if (modelSettingsPanel && !e.target.closest('#modelSettingsDropdown')) {
      modelSettingsPanel.classList.remove('open');
      if (modelTuneBtn) modelTuneBtn.classList.remove('active');
    }
  });

  // Slider 1: Max Tokens
  if (sliderMaxTokens && valMaxTokens) {
    sliderMaxTokens.addEventListener('input', () => {
      const val = parseInt(sliderMaxTokens.value, 10);
      valMaxTokens.textContent = val.toLocaleString();
      state.generationParams.max_new_tokens = val;
    });
  }

  // Slider 2: Temperature
  if (sliderTemperature && valTemperature) {
    sliderTemperature.addEventListener('input', () => {
      const val = parseFloat(sliderTemperature.value);
      valTemperature.textContent = val.toFixed(2);
      state.generationParams.temperature = val;

      if (lblPrecise && lblBalanced && lblCreative) {
        lblPrecise.classList.toggle('active', val < 0.35);
        lblBalanced.classList.toggle('active', val >= 0.35 && val <= 1.05);
        lblCreative.classList.toggle('active', val > 1.05);
      }
    });
  }

  // Slider 3: Top P
  if (sliderTopP && valTopP) {
    sliderTopP.addEventListener('input', () => {
      const val = parseFloat(sliderTopP.value);
      valTopP.textContent = val.toFixed(2);
      state.generationParams.top_p = val;
    });
  }

  // Slider 4: Frequency Penalty
  if (sliderFreqPenalty && valFreqPenalty) {
    sliderFreqPenalty.addEventListener('input', () => {
      const val = parseFloat(sliderFreqPenalty.value);
      valFreqPenalty.textContent = val.toFixed(2);
      state.generationParams.frequency_penalty = val;
    });
  }

  // Slider 5: Presence Penalty
  if (sliderPresPenalty && valPresPenalty) {
    sliderPresPenalty.addEventListener('input', () => {
      const val = parseFloat(sliderPresPenalty.value);
      valPresPenalty.textContent = val.toFixed(2);
      state.generationParams.presence_penalty = val;
    });
  }

  // Stop Sequences Input
  if (inputStopSequences) {
    inputStopSequences.addEventListener('input', () => {
      state.generationParams.stop_sequences = inputStopSequences.value;
    });
  }

  // Reset Parameters Button
  if (btnResetParams) {
    btnResetParams.addEventListener('click', () => {
      if (sliderMaxTokens) { sliderMaxTokens.value = 2048; sliderMaxTokens.dispatchEvent(new Event('input')); }
      if (sliderTemperature) { sliderTemperature.value = 0.7; sliderTemperature.dispatchEvent(new Event('input')); }
      if (sliderTopP) { sliderTopP.value = 0.9; sliderTopP.dispatchEvent(new Event('input')); }
      if (sliderFreqPenalty) { sliderFreqPenalty.value = 0.0; sliderFreqPenalty.dispatchEvent(new Event('input')); }
      if (sliderPresPenalty) { sliderPresPenalty.value = 0.0; sliderPresPenalty.dispatchEvent(new Event('input')); }
      if (inputStopSequences) { inputStopSequences.value = ''; state.generationParams.stop_sequences = ''; }
    });
  }

  // -------------------------------------------------------------------------
  // Tool Chips Toggle
  // -------------------------------------------------------------------------
  toggleChips.forEach(chip => {
    chip.addEventListener('click', () => {
      chip.classList.toggle('active');
      const toolName = chip.textContent.trim();
      if (chip.classList.contains('active')) {
        state.activeTools.add(toolName);
      } else {
        state.activeTools.delete(toolName);
      }
    });
  });

  // -------------------------------------------------------------------------
  // Theme Toggle
  // -------------------------------------------------------------------------
  if (btnThemeToggle) {
    btnThemeToggle.addEventListener('click', () => {
      document.body.classList.toggle('dark-contrast');
      if (window.AtlasCartography) {
        window.AtlasCartography.redraw();
      }
    });
  }

  // -------------------------------------------------------------------------
  // Mobile Sidebar Drawer Toggle
  // -------------------------------------------------------------------------
  if (mobileMenuBtn && sidebar && sidebarOverlay) {
    mobileMenuBtn.addEventListener('click', () => {
      sidebar.classList.toggle('open');
      sidebarOverlay.classList.toggle('open');
    });

    sidebarOverlay.addEventListener('click', () => {
      sidebar.classList.remove('open');
      sidebarOverlay.classList.remove('open');
    });
  }

  // -------------------------------------------------------------------------
  // Conversation History & Session Storage (localStorage)
  // -------------------------------------------------------------------------
  const STORAGE_KEY = 'atlas_ai_conversations_v1';
  const recentList = document.getElementById('recentList');

  function getStoredSessions() {
    try {
      const data = localStorage.getItem(STORAGE_KEY);
      return data ? JSON.parse(data) : [];
    } catch (e) {
      return [];
    }
  }

  function saveStoredSessions(sessions) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch (e) {
      console.warn('Storage quota notice:', e);
    }
  }

  function renderSidebarHistory() {
    if (!recentList) return;
    const sessions = getStoredSessions();
    recentList.innerHTML = '';

    if (sessions.length === 0) {
      recentList.innerHTML = `
        <li class="recent-item" style="opacity: 0.6; cursor: default;">
          <span class="chat-title">No past expeditions yet</span>
        </li>
      `;
      return;
    }

    sessions.forEach(session => {
      const li = document.createElement('li');
      li.className = `recent-item ${state.activeChatId === session.id ? 'active' : ''}`;
      li.dataset.chatId = session.id;

      li.innerHTML = `
        <svg class="chat-bullet-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75">
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
        </svg>
        <span class="chat-title">${escapeHtml(session.title || 'Untitled Exploration')}</span>
        <span class="chat-time">${session.timeStr || 'Recent'}</span>
      `;

      li.addEventListener('click', () => {
        loadConversation(session.id);
      });

      recentList.appendChild(li);
    });
  }

  function loadConversation(chatId) {
    const sessions = getStoredSessions();
    const target = sessions.find(s => s.id === chatId);
    if (!target) return;

    state.activeChatId = target.id;
    state.messages = [...target.messages];

    welcomeScreen.style.display = 'none';
    conversationStream.classList.add('active');
    messagesContainer.innerHTML = '';

    // Re-render all past message bubbles
    state.messages.forEach(msg => {
      renderMessageBubble(msg.role, msg.content, false);
    });

    renderSidebarHistory();
    scrollToBottom();
  }

  function persistCurrentSession() {
    if (!state.activeChatId || state.messages.length === 0) return;
    const sessions = getStoredSessions();
    const existingIdx = sessions.findIndex(s => s.id === state.activeChatId);

    const firstUserMsg = state.messages.find(m => m.role === 'user');
    const title = firstUserMsg ? firstUserMsg.content.substring(0, 32) + (firstUserMsg.content.length > 32 ? '...' : '') : 'Exploration';

    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const sessionObj = {
      id: state.activeChatId,
      title: title,
      messages: state.messages,
      updatedAt: Date.now(),
      timeStr: timeStr
    };

    if (existingIdx >= 0) {
      sessions[existingIdx] = sessionObj;
    } else {
      sessions.unshift(sessionObj);
    }

    saveStoredSessions(sessions);
    renderSidebarHistory();
  }

  // Initial Sidebar History Render
  renderSidebarHistory();

  // -------------------------------------------------------------------------
  // Navigation & Reset (New Conversation)
  // -------------------------------------------------------------------------
  if (btnNewChat) {
    btnNewChat.addEventListener('click', () => {
      resetToWelcome();
    });
  }

  function resetToWelcome() {
    state.messages = [];
    state.activeChatId = null;
    messagesContainer.innerHTML = '';
    conversationStream.classList.remove('active');
    welcomeScreen.style.display = 'flex';
    chatInput.value = '';
    updateInputState();
    renderSidebarHistory();
  }

  // -------------------------------------------------------------------------
  // Action Cards Click (Explore, Learn, Create, Analyze)
  // -------------------------------------------------------------------------
  actionCards.forEach(card => {
    card.addEventListener('click', () => {
      const prompt = card.dataset.prompt;
      if (prompt) {
        handleUserSubmit(prompt);
      }
    });
  });

  // -------------------------------------------------------------------------
  // Send Button Click
  // -------------------------------------------------------------------------
  if (btnSend) {
    btnSend.addEventListener('click', () => {
      const text = chatInput.value.trim();
      if (text.length > 0 && !state.isGenerating) {
        handleUserSubmit(text);
      }
    });
  }

  // -------------------------------------------------------------------------
  // Main Message Submission & Response Generation
  // -------------------------------------------------------------------------
  function handleUserSubmit(userText) {
    if (!userText) return;

    // Create session ID if starting a new conversation
    if (!state.activeChatId) {
      state.activeChatId = 'atlas_' + Date.now();
    }

    // Transition from Welcome Screen to Active Stream
    welcomeScreen.style.display = 'none';
    conversationStream.classList.add('active');

    // 1. Render User Bubble
    state.messages.push({ role: 'user', content: userText });
    renderMessageBubble('user', userText, false);
    persistCurrentSession();

    chatInput.value = '';
    updateInputState();
    scrollToBottom();

    // 2. Trigger Atlas Assistant Generation
    state.isGenerating = true;
    if (btnSend) btnSend.disabled = true;

    generateAtlasResponse(userText);
  }

  function renderMessageBubble(role, content, isStreaming = false) {
    const row = document.createElement('div');
    row.className = `message-row ${role}`;

    if (role === 'user') {
      row.innerHTML = `<div class="user-bubble">${escapeHtml(content)}</div>`;
      messagesContainer.appendChild(row);
      return row;
    }

    // Atlas Assistant Identity & Editorial Block
    const assistantBlock = document.createElement('div');
    assistantBlock.className = 'message-row assistant';
    
    assistantBlock.innerHTML = `
      <div class="assistant-identity-header">
        <div class="assistant-badge">
          <svg class="assistant-emblem-small" viewBox="0 0 100 100" fill="none">
            <circle cx="50" cy="50" r="44" stroke="#c5a059" stroke-width="2" stroke-dasharray="2 3"/>
            <polygon points="50,10 54,42 50,50 46,42" fill="#c5a059"/>
            <polygon points="50,90 54,58 50,50 46,58" fill="#c5a059" opacity="0.7"/>
            <polygon points="10,50 42,46 50,50 42,54" fill="#c5a059" opacity="0.7"/>
            <polygon points="90,50 58,46 50,50 58,54" fill="#c5a059"/>
            <path d="M50 26L36 68H42L46 56H54L58 68H64L50 26ZM47 50L50 38L53 50H47Z" fill="#c5a059"/>
          </svg>
          <span class="assistant-name">ATLAS</span>
        </div>
        <span class="model-meta-tag">${state.currentModel} // KV-Cached</span>
      </div>

      <div class="assistant-body">
        ${formatMarkdown(content)}
      </div>

      <div class="assistant-actions-footer">
        <div class="action-btns-group">
          <button class="btn-msg-action btn-copy-msg" title="Copy response">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
              <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
            </svg>
          </button>
          <button class="btn-msg-action" title="Good navigation response">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
              <path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path>
            </svg>
          </button>
        </div>
      </div>
    `;

    messagesContainer.appendChild(assistantBlock);
    attachCopyHandlers(assistantBlock);
    return assistantBlock;
  }

  // -------------------------------------------------------------------------
  // Live Model Inference & Generation Execution
  // -------------------------------------------------------------------------
  async function generateAtlasResponse(query) {
    const assistantBlock = renderMessageBubble('assistant', '', true);
    const bodyContainer = assistantBlock.querySelector('.assistant-body');
    const metaTag = assistantBlock.querySelector('.model-meta-tag');

    bodyContainer.innerHTML = `
      <div class="nav-pulse-indicator">
        <span>🧭 Generating with Atlas Transformer...</span>
        <span class="nav-dots">
          <span class="nav-dot"></span>
          <span class="nav-dot"></span>
          <span class="nav-dot"></span>
        </span>
      </div>
    `;
    scrollToBottom();

    // Controller with generous timeout for CPU inference (15 minutes)
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 900000);

    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          prompt: query,
          messages: state.messages,
          model: state.currentModel.toLowerCase(),
          max_new_tokens: state.generationParams.max_new_tokens,
          temperature: state.generationParams.temperature,
          top_p: state.generationParams.top_p,
          frequency_penalty: state.generationParams.frequency_penalty,
          presence_penalty: state.generationParams.presence_penalty,
          stop_sequences: state.generationParams.stop_sequences,
        }),
      });

      clearTimeout(timeoutId);

      if (response.ok) {
        const data = await response.json();
        let responseText = data.response || '*(Empty response generated by model)*';

        if (metaTag) {
          metaTag.textContent = `${data.model.toUpperCase()} // ${data.speed} tok/s (${data.gen_tokens} tok in ${data.time}s)`;
        }

        streamResponseText(responseText, bodyContainer, assistantBlock);
      } else {
        const errorData = await response.json().catch(() => ({}));
        const errorMsg = errorData.error || `HTTP ${response.status} ${response.statusText}`;
        const errorText = `⚠️ **Inference Error (${response.status})**\n\n\`\`\`\n${errorMsg}\n\`\`\``;
        if (metaTag) metaTag.textContent = 'ERROR';
        streamResponseText(errorText, bodyContainer, assistantBlock);
      }
    } catch (err) {
      clearTimeout(timeoutId);
      const isAbort = err.name === 'AbortError';
      const errorMsg = isAbort
        ? 'Generation timed out on CPU (exceeded 15 minutes). Try reducing Max New Tokens or switching to Fast/Debug mode.'
        : 'Could not connect to the Atlas Inference Server: ' + err.message + '. Make sure python apps/serve_ui.py is running.';

      const errorText = `⚠️ **Backend Connection Error**\n\n${errorMsg}`;
      if (metaTag) metaTag.textContent = 'OFFLINE / ERROR';
      streamResponseText(errorText, bodyContainer, assistantBlock);
    }
  }

  function streamResponseText(text, bodyEl, blockEl) {
    let charIdx = 0;
    const speedMs = 12;

    function step() {
      charIdx += 4;
      if (charIdx < text.length) {
        bodyEl.innerHTML = formatMarkdown(text.substring(0, charIdx) + ' ▌');
        scrollToBottom();
        setTimeout(step, speedMs);
      } else {
        bodyEl.innerHTML = formatMarkdown(text);
        state.messages.push({ role: 'assistant', content: text });
        persistCurrentSession();
        state.isGenerating = false;
        updateInputState();
        attachCopyHandlers(blockEl);
        scrollToBottom();
      }
    }

    setTimeout(step, 100);
  }

  // -------------------------------------------------------------------------
  // Markdown & Syntax Formatter
  // -------------------------------------------------------------------------
  function formatMarkdown(text) {
    if (!text) return '';

    // Code blocks with language header and copy button
    text = text.replace(/```([a-zA-Z]*)\n([\s\S]*?)```/g, (match, lang, code) => {
      const language = lang || 'python';
      return `
        <div class="code-block-wrapper">
          <div class="code-header">
            <span>${language}</span>
            <button class="btn-copy-code" data-code="${escapeAttr(code.trim())}">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
              <span>Copy</span>
            </button>
          </div>
          <pre class="code-content"><code>${escapeHtml(code.trim())}</code></pre>
        </div>
      `;
    });

    // Headers
    text = text.replace(/^### (.*$)/gim, '<h3>$1</h3>');
    text = text.replace(/^## (.*$)/gim, '<h2>$1</h2>');
    text = text.replace(/^# (.*$)/gim, '<h1>$1</h1>');

    // Bold and Italic
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');

    // Blockquotes
    text = text.replace(/^\> (.*$)/gim, '<blockquote>$1</blockquote>');

    // Inline code
    text = text.replace(/\`([^\`]+)\`/g, '<code style="background: rgba(197, 160, 89, 0.14); padding: 2px 6px; border-radius: 4px; font-family: var(--font-mono); font-size: 0.88em;">$1</code>');

    // Lists
    text = text.replace(/^\* (.*$)/gim, '<li>$1</li>');
    text = text.replace(/^[0-9]+\. (.*$)/gim, '<li>$1</li>');

    // Paragraphs
    const paragraphs = text.split(/\n\n+/);
    return paragraphs.map(p => {
      if (p.startsWith('<div') || p.startsWith('<h') || p.startsWith('<blockquote') || p.startsWith('<details') || p.startsWith('<li')) {
        return p;
      }
      return `<p>${p.replace(/\n/g, '<br>')}</p>`;
    }).join('');
  }

  function attachCopyHandlers(container) {
    container.querySelectorAll('.btn-copy-code').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const code = btn.dataset.code;
        if (code) {
          navigator.clipboard.writeText(code).then(() => {
            const span = btn.querySelector('span');
            if (span) {
              const originalText = span.textContent;
              span.textContent = 'Copied!';
              setTimeout(() => { span.textContent = originalText; }, 2000);
            }
          });
        }
      });
    });

    const btnCopyMsg = container.querySelector('.btn-copy-msg');
    if (btnCopyMsg) {
      btnCopyMsg.addEventListener('click', () => {
        const bodyText = container.querySelector('.assistant-body').innerText;
        navigator.clipboard.writeText(bodyText).then(() => {
          btnCopyMsg.style.color = 'var(--gold-400)';
          setTimeout(() => { btnCopyMsg.style.color = ''; }, 1500);
        });
      });
    }
  }

  function scrollToBottom() {
    const scrollArea = document.getElementById('workspaceScroll');
    if (scrollArea) {
      scrollArea.scrollTo({
        top: scrollArea.scrollHeight,
        behavior: 'smooth'
      });
    }
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function escapeAttr(str) {
    return str.replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
});
