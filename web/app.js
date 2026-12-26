/* 追问 · AI 面试训练室 — front-end controller */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const state = {
    health: null,
    samples: [],
    selectedSample: null,
    currentSession: null,
    currentId: null,
    es: null,
    esId: null,
    actionLock: false,
    refreshTimer: null,
    refreshInFlight: false,
    refreshAgain: false,
    roomToken: 0,
    routeTimer: null,
    historySessions: [],
    historyOffset: 0,
    historyHasMore: false,
    historyToken: 0,
  };

  const els = {
    providerPill: $('#provider-pill'),
    providerText: $('#provider-text'),
    jd: $('#jd-input'),
    resume: $('#resume-input'),
    jdCount: $('#jd-count'),
    resumeCount: $('#resume-count'),
    setupForm: $('#setup-form'),
    setupError: $('#setup-error'),
    startBtn: $('#start-btn'),
    startBtnText: $('#start-btn-text'),
    sampleButtons: $('#sample-buttons'),
    historyList: $('#history-list'),
    historyMore: $('#history-more'),
    historyMoreWrap: $('#history-more-wrap'),
    quotaText: $('#quota-text'),
    quotaFill: $('#quota-fill'),
    quotaBar: $('.quota-bar'),
    quotaNote: $('#quota-note'),
    toastRegion: $('#toast-region'),
    dialog: $('#app-dialog'),
    dialogMark: $('#dialog-mark'),
    dialogTitle: $('#dialog-title'),
    dialogText: $('#dialog-text'),
    dialogConfirm: $('#dialog-confirm'),
    reportContent: $('#report-content'),
    roomStatusPill: $('#room-status-pill'),
    roomStatusText: $('#room-status-text'),
    roomRole: $('#room-role'),
    roomSub: $('#room-sub'),
    progressStage: $('#progress-stage'),
    progressCount: $('#progress-count'),
    progressTrack: $('#progress-track'),
    progressFill: $('#progress-fill'),
    progressNote: $('#progress-note'),
    roomModelMeta: $('#room-model-meta'),
    messageList: $('#message-list'),
    traceList: $('#trace-list'),
    adaptivePanel: $('#adaptive-panel'),
    roomError: $('#room-error'),
    composerWaiting: $('#composer-waiting'),
    composerWaitingText: $('#composer-waiting-text'),
    answerArea: $('#answer-area'),
    answerInput: $('#answer-input'),
    answerCount: $('#answer-count'),
    answerError: $('#answer-error'),
    btnSend: $('#btn-send'),
    btnSkip: $('#btn-skip'),
    btnFinish: $('#btn-finish'),
    completedActions: $('#completed-actions'),
    failedActions: $('#failed-actions'),
    failedMessage: $('#failed-message'),
  };

  // ------------------------------------------------------------------ utils
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

  function fmtNumber(n) {
    return Number(n || 0).toLocaleString('en-US');
  }

  function fmtDate(iso, short = false) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const opts = short
      ? { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false }
      : { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false };
    return new Intl.DateTimeFormat('zh-CN', opts).format(d).replace(/\//g, '.');
  }

  function fmtClock(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    return d.toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  function scoreText(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
    return Number(value).toFixed(1);
  }

  const ADAPTIVE_ACTIONS = {
    probe_followup: '追问细节',
    next_question: '了解新的能力点',
    switch_competency: '换个方向考察',
    raise_difficulty: '加深一些难度',
    wrap_up: '收束，进入复盘',
  };

  const ADAPTIVE_COVERAGE = {
    unseen: '还没聊到',
    thin: '有一些具体信息',
    sufficient: '有较具体的证据',
    contradicted: '说法需要核对',
  };

  function adaptiveActionLabel(action) {
    return ADAPTIVE_ACTIONS[action] || action || '下一步安排';
  }

  function adaptiveCoverageLabel(status) {
    return ADAPTIVE_COVERAGE[status] || status || '还没聊到';
  }

  function safeClassToken(value) {
    return String(value || '').replace(/[^a-z0-9_-]/gi, '');
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function toast(message, type = 'info', ms = 2700) {
    const node = document.createElement('div');
    node.className = `toast${type === 'error' ? ' is-error' : ''}`;
    node.textContent = message;
    els.toastRegion.appendChild(node);
    setTimeout(() => node.remove(), ms);
  }

  async function api(path, options = {}) {
    const init = { ...options, headers: { ...(options.headers || {}) } };
    if (init.body && typeof init.body !== 'string') {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(init.body);
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (error) {
      const wrapped = new Error('无法连接到本地服务，请确认训练室服务仍在运行。');
      wrapped.cause = error;
      throw wrapped;
    }
    const raw = await res.text();
    let data = null;
    if (raw) {
      try { data = JSON.parse(raw); } catch { data = { detail: raw }; }
    }
    if (!res.ok) {
      const detail = data && data.detail ? data.detail : `请求失败（${res.status}）`;
      const err = new Error(typeof detail === 'string' ? detail : '请求参数不合法，请检查后重试。');
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function confirmDialog({ title, text, confirmLabel = '确认', cancelLabel = '再想想', mark = '?' }) {
    return new Promise((resolve) => {
      els.dialogMark.textContent = mark;
      els.dialogTitle.textContent = title;
      els.dialogText.textContent = text;
      els.dialogConfirm.textContent = confirmLabel;
      const cancel = els.dialog.querySelector('button[value="cancel"]');
      if (cancel) cancel.textContent = cancelLabel;
      els.dialog.returnValue = 'cancel';
      const onClose = () => {
        els.dialog.removeEventListener('close', onClose);
        resolve(els.dialog.returnValue === 'ok');
      };
      els.dialog.addEventListener('close', onClose);
      if (typeof els.dialog.showModal === 'function') els.dialog.showModal();
      else resolve(window.confirm(`${title}\n\n${text}`));
    });
  }

  // ---------------------------------------------------------------- routing
  function setHash(hash) {
    if (window.location.hash !== hash) window.history.pushState(null, '', hash);
  }

  function switchView(name) {
    for (const view of ['home', 'room', 'report']) {
      const node = document.getElementById(`view-${view}`);
      if (node) node.hidden = view !== name;
    }
  }

  function closeEvents() {
    if (state.es) {
      try { state.es.close(); } catch { /* already closed */ }
    }
    state.es = null;
    state.esId = null;
  }

  async function handleLocation() {
    const hash = window.location.hash || '#home';
    let match = hash.match(/^#room=(.+)$/);
    if (match) {
      await openRoom(decodeURIComponent(match[1]));
      return;
    }
    match = hash.match(/^#report=(.+)$/);
    if (match) {
      await openReport(decodeURIComponent(match[1]));
      return;
    }
    showHome();
  }

  function scheduleRoute() {
    clearTimeout(state.routeTimer);
    state.routeTimer = setTimeout(() => { handleLocation(); }, 0);
  }

  // ------------------------------------------------------------------- home
  async function loadHealth() {
    try {
      const health = await api('/api/health');
      state.health = health;
      els.providerText.textContent = health.provider === 'deepseek' ? 'AI 面试官在线' : '离线练习模式';
      els.providerPill.classList.toggle('is-offline', health.provider !== 'deepseek');
      els.providerPill.classList.remove('is-error');
      const used = Number(health.daily_used || 0);
      const limit = Number(health.daily_limit || 0);
      els.quotaText.textContent = `${used} / ${limit}`;
      const pct = limit > 0 ? Math.min(100, Math.round((used / limit) * 100)) : 0;
      els.quotaFill.style.width = `${pct}%`;
      els.quotaBar.classList.toggle('is-low', limit > 0 && used / limit >= 0.8);
      if (health.provider === 'deepseek') {
        els.quotaNote.textContent = `今日已用 ${used} 次 AI 辅助，剩余 ${Math.max(0, limit - used)} 次。每次回答、追问与复盘都会计入，每次练习通常用 6–10 次。`;
      } else if (used >= limit) {
        els.quotaNote.textContent = '今日 AI 练习额度已用完，仍可继续离线练习，记录不受影响。';
      } else {
        els.quotaNote.textContent = '当前是离线练习模式，不消耗 AI 额度，可以放心多练几轮。';
      }
    } catch (error) {
      state.health = null;
      els.providerText.textContent = '服务暂未连接';
      els.providerPill.classList.add('is-error');
      els.quotaText.textContent = '— / —';
      els.quotaNote.textContent = '暂时无法读取练习状态，请稍后刷新。';
    }
  }

  function updateCounter(input, counterEl, max = 8000) {
    const len = input.value.length;
    counterEl.textContent = `${fmtNumber(len)} / ${fmtNumber(max)}`;
    counterEl.classList.toggle('is-near', len > max * 0.9 && len <= max);
    counterEl.classList.toggle('is-over', len > max);
  }

  function clearSetupError() {
    els.setupError.hidden = true;
    els.setupError.textContent = '';
  }

  function showSetupError(message) {
    els.setupError.textContent = message;
    els.setupError.hidden = false;
  }

  function syncSampleButtons() {
    $$('.sample-btn[data-sample-id]', els.sampleButtons).forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.sampleId === state.selectedSample);
    });
  }

  function fillSample(sample, { scroll = false } = {}) {
    state.selectedSample = sample.id;
    els.jd.value = sample.jd_text;
    els.resume.value = sample.resume_text;
    updateCounter(els.jd, els.jdCount);
    updateCounter(els.resume, els.resumeCount);
    clearSetupError();
    syncSampleButtons();
    // Let the user see the loaded text if they picked a sample far below.
    if (scroll && window.matchMedia('(max-width: 680px)').matches) {
      els.setupForm.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  function renderSamples() {
    els.sampleButtons.innerHTML = '';
    for (const sample of state.samples) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-btn';
      btn.dataset.sampleId = sample.id;
      btn.textContent = sample.title || sample.id;
      btn.title = sample.subtitle || sample.title || '';
      btn.addEventListener('click', () => fillSample(sample, { scroll: true }));
      els.sampleButtons.appendChild(btn);
    }
    const clearBtn = document.createElement('button');
    clearBtn.type = 'button';
    clearBtn.className = 'sample-btn';
    clearBtn.textContent = '清空自己写';
    clearBtn.addEventListener('click', () => {
      state.selectedSample = null;
      els.jd.value = '';
      els.resume.value = '';
      updateCounter(els.jd, els.jdCount);
      updateCounter(els.resume, els.resumeCount);
      clearSetupError();
      syncSampleButtons();
      els.jd.focus();
    });
    els.sampleButtons.appendChild(clearBtn);
    syncSampleButtons();
  }

  async function loadSampleData({ autoSelectFirst = false } = {}) {
    try {
      const data = await api('/api/samples');
      state.samples = data.samples || [];
      renderSamples();
      if (autoSelectFirst && state.samples.length && !els.jd.value.trim() && !els.resume.value.trim() && !state.selectedSample) {
        fillSample(state.samples[0]);
      }
    } catch (error) {
      state.samples = [];
      els.sampleButtons.innerHTML = '<span class="field-hint">示范材料暂时无法读取，可以直接粘贴自己的 JD 和经历。</span>';
    }
  }

  function markSampleDirty() {
    if (!state.selectedSample) return;
    const sample = state.samples.find((s) => s.id === state.selectedSample);
    if (!sample) return;
    if (sample.jd_text !== els.jd.value || sample.resume_text !== els.resume.value) {
      state.selectedSample = null;
      syncSampleButtons();
    }
  }

  async function startInterview(event) {
    event.preventDefault();
    clearSetupError();
    const jd = els.jd.value.trim();
    const resume = els.resume.value.trim();
    if (jd.length < 30) {
      showSetupError('目标岗位 JD 还太短：请至少粘贴 30 个字，包含这个岗位真正要负责的事。');
      els.jd.focus();
      return;
    }
    if (resume.length < 30) {
      showSetupError('经历与简历要点还太短：请至少写 30 个字，讲清你真正做过什么。');
      els.resume.focus();
      return;
    }
    if (jd.length > 8000 || resume.length > 8000) {
      showSetupError('每份材料最多 8,000 字，请精简后再开始。');
      return;
    }
    if (els.startBtn.disabled) return;
    els.startBtn.disabled = true;
    els.startBtnText.textContent = '正在进入面试室…';
    try {
      const created = await api('/api/sessions', { method: 'POST', body: { jd_text: jd, resume_text: resume } });
      setHash(`#room=${encodeURIComponent(created.id)}`);
      state.currentSession = created;
      state.currentId = created.id;
      switchView('room');
      window.scrollTo({ top: 0, behavior: 'auto' });
      renderRoom(created);
      connectEvents(created.id);
      loadHealth();
      focusRoomHeading();
    } catch (error) {
      showSetupError(error.message || '创建练习失败，请稍后重试。');
    } finally {
      els.startBtn.disabled = false;
      els.startBtnText.textContent = '开始模拟面试';
    }
  }

  function focusRoomHeading() {
    setTimeout(() => {
      const heading = els.roomRole;
      if (heading && !document.getElementById('view-room').hidden) {
        heading.setAttribute('tabindex', '-1');
        heading.focus({ preventScroll: true });
      }
    }, 80);
  }

  const HISTORY_PAGE = 12;

  async function loadHistory({ append = false } = {}) {
    if (append && (!state.historyHasMore || !state.historyOffset)) return;
    const token = ++state.historyToken;
    const offset = append ? state.historyOffset : 0;
    if (els.historyMore) {
      els.historyMore.disabled = true;
      els.historyMore.textContent = '正在读取…';
    }
    try {
      // Ask for one extra row so the UI knows whether an older page exists.
      const data = await api(`/api/sessions?limit=${HISTORY_PAGE + 1}&offset=${offset}`);
      if (token !== state.historyToken) return;
      const rows = data.sessions || [];
      const page = rows.slice(0, HISTORY_PAGE);
      state.historySessions = append ? state.historySessions.concat(page) : page;
      state.historyOffset = state.historySessions.length;
      state.historyHasMore = rows.length > HISTORY_PAGE;
      renderHistory(state.historySessions);
    } catch (error) {
      if (token !== state.historyToken) return;
      if (append) {
        toast(`更早的记录读取失败：${error.message}`, 'error');
      } else {
        state.historySessions = [];
        state.historyOffset = 0;
        state.historyHasMore = false;
        els.historyList.innerHTML = `<div class="empty-state">练习记录读取失败：${esc(error.message)}</div>`;
      }
    } finally {
      if (token === state.historyToken && els.historyMore) {
        els.historyMore.disabled = false;
        els.historyMore.textContent = '加载更早的记录';
        els.historyMore.hidden = !state.historyHasMore;
        if (els.historyMoreWrap) els.historyMoreWrap.hidden = !state.historyHasMore;
      }
    }
  }

  function renderHistory(sessions) {
    if (!sessions.length) {
      els.historyList.innerHTML = '<div class="empty-state">还没有练习记录。先在准备台贴入岗位和经历，开始第一场。</div>';
      return;
    }
    els.historyList.innerHTML = sessions.map((s) => {
      const isDone = s.status === 'completed';
      const isFailed = s.status === 'failed';
      const markClass = isDone ? ' done' : isFailed ? ' failed' : '';
      const mark = isDone ? '复' : isFailed ? '!' : (s.status === 'active' ? '问' : '析');
      const statusClass = isDone ? 'st-done' : isFailed ? 'st-failed' : 'st-active';
      const actionLabel = isDone ? '查看复盘' : isFailed ? '查看记录' : '继续练习';
      const metaBits = [fmtDate(s.updated_at || s.created_at, true), s.status_label];
      if (!isDone && s.status !== 'failed' && s.role_title) metaBits.push('进行中');
      if (isDone && s.overall_score != null) metaBits.push(`${scoreText(s.overall_score)} / 5${s.is_partial ? ' · 部分' : ''}`);
      return `
        <article class="history-card">
          <span class="history-mark${markClass}" aria-hidden="true">${mark}</span>
          <div class="history-main">
            <h3 class="history-title" title="${esc(s.role_title)}">${esc(s.role_title)}</h3>
            <div class="history-meta">
              <span class="history-status ${statusClass}">${esc(s.status_label)}</span>
              <span>${esc(fmtDate(s.updated_at || s.created_at, true))}</span>
              ${isDone && s.overall_score != null ? `<span>${scoreText(s.overall_score)} / 5${s.is_partial ? ' · 提前复盘' : ''}</span>` : ''}
            </div>
          </div>
          <div class="history-actions">
            <button class="history-open" type="button" data-history-open="${esc(s.id)}">${actionLabel}</button>
            <button class="icon-btn" type="button" title="删除这条记录" aria-label="删除记录：${esc(s.role_title)}" data-history-delete="${esc(s.id)}">×</button>
          </div>
        </article>`;
    }).join('');
  }

  async function onHistoryClick(event) {
    const openBtn = event.target.closest('[data-history-open]');
    if (openBtn) {
      const id = openBtn.dataset.historyOpen;
      const session = await fetchSessionSafe(id);
      if (!session) return;
      if (session.status === 'completed') {
        setHash(`#report=${encodeURIComponent(id)}`);
        showReport(session);
      } else {
        setHash(`#room=${encodeURIComponent(id)}`);
        openRoom(id);
      }
      return;
    }
    const deleteBtn = event.target.closest('[data-history-delete]');
    if (deleteBtn) {
      const id = deleteBtn.dataset.historyDelete;
      const ok = await confirmDialog({
        title: '删除这条练习记录？',
        text: '删除后，这轮面试的对话、回答和复盘报告都会从本机移除，无法恢复。',
        confirmLabel: '确认删除',
        mark: '删',
      });
      if (!ok) return;
      try {
        await api(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
        toast('练习记录已删除');
        await loadHistory();
        await loadHealth();
      } catch (error) {
        toast(error.message || '删除失败', 'error');
      }
    }
  }

  function showHome() {
    closeEvents();
    switchView('home');
    state.currentSession = null;
    state.currentId = null;
    loadHistory();
    loadHealth();
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  function goHome() {
    setHash('#home');
    showHome();
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  // ------------------------------------------------------------------- SSE
  function scheduleRefresh(sessionId, immediate = false) {
    clearTimeout(state.refreshTimer);
    const delay = immediate ? 0 : 90;
    state.refreshTimer = setTimeout(async () => {
      if (state.currentId !== sessionId) return;
      if (state.refreshInFlight) {
        state.refreshAgain = true;
        return;
      }
      state.refreshInFlight = true;
      try {
        const session = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
        if (state.currentId !== sessionId) return;
        state.currentSession = session;
        if (session.status === 'completed') {
          closeEvents();
          if (document.getElementById('view-room').hidden) return;
          setHash(`#report=${encodeURIComponent(sessionId)}`);
          showReport(session);
          return;
        }
        if (session.status === 'failed') closeEvents();
        if (!document.getElementById('view-room').hidden) renderRoom(session);
      } catch (error) {
        if (state.currentId === sessionId && !document.getElementById('view-room').hidden) {
          els.roomError.textContent = `刷新进度失败：${error.message || '请检查本地服务'}`;
          els.roomError.hidden = false;
        }
      } finally {
        state.refreshInFlight = false;
        if (state.refreshAgain) {
          state.refreshAgain = false;
          scheduleRefresh(sessionId, true);
        }
      }
    }, delay);
  }

  function handleRoomEvent(event, sessionId) {
    if (state.currentId !== sessionId) return;
    const type = event.type || '';
    const payload = event.payload || {};
    if (type === 'session.status' && payload.status === 'completed') {
      closeEvents();
      scheduleRefresh(sessionId, true);
      return;
    }
    if (type === 'session.status' && payload.status === 'failed') {
      closeEvents();
      scheduleRefresh(sessionId, true);
      return;
    }
    if (type === 'session.failed' && state.currentSession) {
      // Let the next snapshot carry the persisted error state.
      scheduleRefresh(sessionId, true);
      return;
    }
    scheduleRefresh(sessionId);
  }

  function connectEvents(sessionId) {
    if (!('EventSource' in window)) {
      // Polling fallback for old/limited runtimes.
      clearInterval(state._pollTimer);
      state._pollTimer = setInterval(async () => {
        if (state.currentId !== sessionId || document.getElementById('view-room').hidden) {
          clearInterval(state._pollTimer);
          return;
        }
        try {
          const session = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
          if (state.currentId !== sessionId) return;
          state.currentSession = session;
          if (session.status === 'completed') {
            clearInterval(state._pollTimer);
            setHash(`#report=${encodeURIComponent(sessionId)}`);
            showReport(session);
          } else {
            renderRoom(session);
            if (session.status === 'failed') clearInterval(state._pollTimer);
          }
        } catch { /* keep polling while the server recovers */ }
      }, 1200);
      return;
    }
    if (state.es && state.esId === sessionId && state.es.readyState !== 2) return;
    closeEvents();
    const es = new EventSource(`/api/sessions/${encodeURIComponent(sessionId)}/events`);
    state.es = es;
    state.esId = sessionId;
    es.onmessage = (ev) => {
      try {
        const event = JSON.parse(ev.data);
        handleRoomEvent(event, sessionId);
      } catch { /* malformed keepalive/message is ignored */ }
    };
    es.onerror = () => {
      if (state.es !== es || state.currentId !== sessionId) return;
      const status = state.currentSession && state.currentSession.status;
      if (status === 'completed' || status === 'failed') {
        closeEvents();
        return;
      }
      // EventSource reconnects automatically; a fresh snapshot heals any missed message.
      scheduleRefresh(sessionId);
    };
  }

  async function fetchSessionSafe(id) {
    try {
      return await api(`/api/sessions/${encodeURIComponent(id)}`);
    } catch (error) {
      toast(error.status === 404 ? '这条练习记录不存在或已被删除。' : (error.message || '读取练习失败'), 'error');
      if (error.status === 404) goHome();
      return null;
    }
  }

  // ------------------------------------------------------------------- room
  async function openRoom(id, initial = null) {
    const token = ++state.roomToken;
    clearTimeout(state.refreshTimer);
    closeEvents();
    state.currentId = id;
    switchView('room');
    if (initial) {
      state.currentSession = initial;
      renderRoom(initial);
    }
    const session = initial || await fetchSessionSafe(id);
    if (!session || token !== state.roomToken) return;
    state.currentSession = session;
    if (session.status === 'completed') {
      setHash(`#report=${encodeURIComponent(id)}`);
      showReport(session);
      return;
    }
    renderRoom(session);
    if (session.status !== 'failed') connectEvents(id);
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  function roomSubtitle(session) {
    const p = session.progress || {};
    if (session.status === 'active') {
      if (p.current_is_followup) return '面试官正在顺着你的回答追问。把刚才说的例子讲得更具体。';
      return `当前聚焦：${p.current_competency || '真实项目与个人贡献'}`;
    }
    if (session.status === 'evaluating') return '面试官正在回看你的回答，判断是否继续追问。';
    if (session.status === 'synthesizing') return '正在汇总整场证据，生成逐题复盘与训练建议。';
    if (session.status === 'failed') return '本轮未能顺利完成，已保存已有的对话记录。';
    if (session.status === 'completed') return '本场问答已结束，复盘报告已经生成。';
    return '面试官正在拆解岗位要求与你的经历亮点。';
  }

  function agentStates(session) {
    const trace = session.trace || [];
    const had = (name) => trace.some((t) => t.agent === name || (name === 'analyst' && t.agent === 'job_analyst'));
    const status = session.status;
    return {
      analyst: status === 'preparing' ? 'is-active' : (had('analyst') ? 'is-done' : ''),
      interviewer: status === 'active' ? 'is-active' : (had('interviewer') ? 'is-done' : ''),
      evaluator: status === 'evaluating' ? 'is-active' : (had('evaluator') ? 'is-done' : ''),
      coach: status === 'synthesizing' ? 'is-active' : (status === 'completed' || had('coach') ? 'is-done' : ''),
    };
  }

  function renderMessage(m) {
    const isCandidate = m.role === 'user';
    const isSkip = m.kind === 'skip';
    const isQuestion = m.kind === 'question';
    const meta = m.meta || {};
    if (isQuestion) {
      const tag = m.is_followup ? `第 ${m.main_index} 题 · 追问` : `第 ${m.main_index} 题`;
      const comp = meta.competency ? `<span>${esc(meta.competency)}</span>` : '';
      const reason = meta.probe_reason ? `<p class="msg-reason">${m.is_followup ? '追问依据' : '为什么问这道'}：<b>${esc(meta.probe_reason)}</b></p>` : '';
      return `
        <article class="msg interviewer">
          <span class="msg-avatar" aria-hidden="true">问</span>
          <div class="msg-body">
            <div class="msg-meta"><span class="msg-tag${m.is_followup ? ' followup' : ''}">${tag}</span>${comp}<span>面试官</span></div>
            <div class="msg-bubble">${esc(m.content)}</div>
            ${reason}
          </div>
        </article>`;
    }
    if (isCandidate) {
      const label = isSkip ? '已跳过' : '你的回答';
      return `
        <article class="msg candidate${isSkip ? ' skipped' : ''}">
          <span class="msg-avatar" aria-hidden="true">答</span>
          <div class="msg-body">
            <div class="msg-meta"><span>${label}</span></div>
            <div class="msg-bubble">${esc(isSkip ? '这题先跳过，不计入有效回答。' : m.content)}</div>
          </div>
        </article>`;
    }
    return `
      <article class="msg interviewer">
        <span class="msg-avatar" aria-hidden="true">问</span>
        <div class="msg-body"><div class="msg-meta"><span>面试官</span></div><div class="msg-bubble">${esc(m.content)}</div></div>
      </article>`;
  }

  function renderAdaptiveInspector(session) {
    const panel = els.adaptivePanel;
    if (!panel) return;
    const ad = session.pipeline_mode === 'adaptive' && session.adaptive ? session.adaptive : null;
    if (!ad) {
      panel.hidden = true;
      panel.innerHTML = '';
      return;
    }
    panel.hidden = false;
    const budget = ad.budget || {};
    const targets = Array.isArray(ad.targets) ? ad.targets : [];
    const timeline = Array.isArray(ad.strategy && ad.strategy.timeline) ? ad.strategy.timeline : [];
    const last = timeline.length ? timeline[timeline.length - 1] : null;
    const maxCalls = Number(budget.max_calls || 0);
    const calls = Number(budget.calls || 0);
    const pct = maxCalls > 0 ? Math.max(0, Math.min(100, Math.round((calls / maxCalls) * 100))) : 0;
    const coverage = targets.map((t) => {
      const status = (t.coverage && t.coverage.status) || 'unseen';
      const label = (t.coverage && t.coverage.label) || adaptiveCoverageLabel(status);
      return `<span class="adaptive-cov is-${safeClassToken(status)}"><i aria-hidden="true"></i><span>${esc(t.label)}</span><em>${esc(label)}</em></span>`;
    }).join('');
    const failures = Number(ad.evaluation_failures && ad.evaluation_failures.length || 0);
    const fallbacks = Number(ad.fallback_count || 0);
    let note = '只看考察方向与证据缺口，面试中不提前亮分。';
    if (budget.exhausted) note = '调用预算已耗尽：按已有证据收束，不再调用模型。';
    else if (budget.soft_warned) note = '已到策略软上限：接下来优先收束，保留未验证的缺口。';
    else if (failures > 0) note = `${failures} 次评估未写入证据账本，不计分，也不触发追问。`;
    else if (fallbacks > 0) note = `已触发 ${fallbacks} 次确定性回退，策略仍受规则守卫约束。`;
    const decision = last
      ? `<p class="adaptive-decision"><b>${esc(adaptiveActionLabel(last.action))}${last.fallback ? ' · 规则回退' : ''}</b><span>${esc(last.reason || last.question_goal || '')}</span></p>`
      : `<p class="adaptive-decision"><b>建立证据账本</b><span>${session.status === 'preparing' ? '先拆解岗位能力点，再选择第一个考察方向。' : '等待新的回答进入账本。'}</span></p>`;
    panel.innerHTML = `
      <div class="adaptive-panel-head">
        <span><i class="adaptive-signal" aria-hidden="true"></i>自适应策略</span>
        <b>${maxCalls ? `${calls} / ${maxCalls} 次调用` : `${calls} 次调用`}</b>
      </div>
      <div class="adaptive-budget-track" role="img" aria-label="调用预算使用 ${pct}%"><i style="width:${pct}%"></i></div>
      ${decision}
      ${coverage ? `<div class="adaptive-coverage" aria-label="能力覆盖情况">${coverage}</div>` : ''}
      <p class="adaptive-panel-note">${esc(note)}</p>`;
  }

  function renderRoom(session) {
    if (!session) return;
    const status = session.status;
    const p = session.progress || {};
    const analysis = session.analysis || {};
    const total = Number(p.total_main || 5);
    const answered = Number(p.answered_main || 0);
    const active = status === 'active';

    els.roomRole.textContent = analysis.role_title || (status === 'preparing' ? '正在准备你的面试…' : session.status_label || '模拟面试');
    els.roomSub.textContent = roomSubtitle(session);
    els.roomStatusText.textContent = session.status_label || '处理中';
    els.roomStatusPill.className = `room-status-pill${active ? ' is-active' : status === 'completed' ? ' is-done' : status === 'failed' ? ' is-failed' : ''}`;
    els.roomModelMeta.textContent = session.pipeline_mode === 'adaptive' ? '顺着你的回答 · 即时追问' : '结构化面试 · 即时追问';

    const stages = { preparing: '准备中', evaluating: '评估中', synthesizing: '生成复盘中', completed: '已完成', failed: '已中断' };
    let stageText = stages[status] || (active ? `第 ${p.current_main || 1} 题${p.current_is_followup ? ' · 追问' : ''}` : '');
    els.progressStage.textContent = stageText;
    els.progressCount.textContent = `${answered} / ${total}`;
    const pct = total > 0 ? Math.min(100, Math.round((answered / total) * 100)) : 0;
    els.progressFill.style.width = `${pct}%`;
    els.progressTrack.setAttribute('aria-valuenow', String(answered));
    els.progressTrack.setAttribute('aria-valuemax', String(total));
    const adaptiveMode = session.pipeline_mode === 'adaptive';
    if (status === 'preparing') els.progressNote.textContent = '先让面试官读懂岗位与经历，通常只需要几秒。';
    else if (status === 'evaluating') els.progressNote.textContent = adaptiveMode ? '正在回看你的回答，看看有没有值得再追问的具体细节。' : '先看回答里的证据，再决定是追问一层，还是进入下一题。';
    else if (status === 'synthesizing') els.progressNote.textContent = '正在整理你的四维表现和逐题建议，复盘生成后会自动打开。';
    else if (status === 'active' && p.current_is_followup) els.progressNote.textContent = '这道题只再追问一层，把刚才没讲清的关键细节补上。';
    else if (status === 'active') els.progressNote.textContent = adaptiveMode ? '每一题都会顺着你的回答往下问：先想清楚，再给出具体例子。' : '每题尽量讲清：你做了什么、为什么这样做、结果怎么验证。';
    else if (status === 'completed') els.progressNote.textContent = '完整复盘已生成，包含四维表现与逐题改写。';
    else els.progressNote.textContent = '可以回到准备台重新开始一轮。';

    // Messages
    const messages = session.messages || [];
    let html = messages.map(renderMessage).join('');
    if (status === 'preparing') {
      const text = (session.trace || []).length ? '正在提炼考察重点，准备第一个问题…' : '正在阅读岗位与经历，准备第一个问题…';
      html = `<article class="msg interviewer pending"><span class="msg-avatar" aria-hidden="true">问</span><div class="msg-body"><div class="msg-meta"><span>面试官</span></div><div class="msg-bubble"><span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>${text}</div></div></article>`;
    } else if (status === 'evaluating') {
      html += `<article class="msg interviewer pending"><span class="msg-avatar" aria-hidden="true">评</span><div class="msg-body"><div class="msg-meta"><span>评估中</span></div><div class="msg-bubble"><span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>正在回看你的回答，判断是否需要追问…</div></div></article>`;
    } else if (status === 'synthesizing') {
      html += `<article class="msg interviewer pending"><span class="msg-avatar" aria-hidden="true">析</span><div class="msg-body"><div class="msg-meta"><span>复盘教练</span></div><div class="msg-bubble"><span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>正在汇总四维表现，逐题整理改写建议…</div></div></article>`;
    }
    if (!html) html = '<div class="trace-empty">还没有对话。</div>';
    els.messageList.innerHTML = html;
    els.messageList.scrollTop = els.messageList.scrollHeight;

    // Composer / controls
    const showAnswer = active && Boolean(session.can_answer);
    els.answerArea.hidden = !showAnswer;
    const terminal = status === 'completed' || status === 'failed';
    els.completedActions.hidden = status !== 'completed';
    els.failedActions.hidden = status !== 'failed';
    els.composerWaiting.hidden = showAnswer || terminal;
    if (!showAnswer && !terminal) {
      if (status === 'preparing') els.composerWaitingText.textContent = '面试官正在准备题目，请稍候…';
      else if (status === 'evaluating') els.composerWaitingText.textContent = '正在评估你的回答，下一题马上来…';
      else if (status === 'synthesizing') els.composerWaitingText.textContent = '正在生成复盘，完成后会自动打开…';
    }
    if (status === 'failed') {
      const message = session.error || '本轮处理出现错误，未能完成。';
      els.failedMessage.textContent = message;
      els.roomError.textContent = message;
      els.roomError.hidden = false;
    } else {
      els.roomError.hidden = true;
      els.roomError.textContent = '';
    }
    els.answerInput.disabled = !showAnswer || state.actionLock;
    els.btnSend.disabled = !showAnswer || state.actionLock;
    els.btnSkip.hidden = !session.can_skip;
    const divider = $('.action-divider');
    if (divider) divider.hidden = !session.can_skip;
    els.btnFinish.disabled = !session.can_finish || state.actionLock;
    els.btnSkip.disabled = state.actionLock;

    // Multi-agent roster states
    const states = agentStates(session);
    $$('.agent-chip').forEach((chip) => {
      chip.classList.remove('is-active', 'is-done');
      const key = chip.dataset.agent;
      if (states[key]) chip.classList.add(states[key]);
    });
    renderAdaptiveInspector(session);

    // Trace (newest first)
    const trace = (session.trace || []).slice().reverse();
    if (!trace.length) {
      els.traceList.innerHTML = '<div class="trace-empty">还没有幕后记录。面试开始后，你会在这里看到每一步判断与追问依据。</div>';
    } else {
      els.traceList.innerHTML = trace.map((t) => `
        <article class="trace-item" data-agent="${esc(t.agent)}">
          <div class="trace-head"><span class="trace-agent"><i></i>${esc(t.label || 'Agent')}</span><span class="trace-time">${fmtClock(t.created_at)}${t.duration_ms != null ? ` · ${t.duration_ms}ms` : ''}</span></div>
          <p class="trace-summary">${esc(t.summary || '')}</p>
          ${(t.bullets && t.bullets.length) ? `<ul class="trace-bullets">${t.bullets.map((b) => `<li>${esc(b)}</li>`).join('')}</ul>` : ''}
        </article>`).join('');
      els.traceList.scrollTop = 0;
    }
  }

  // ----------------------------------------------------------- room actions
  function showAnswerError(message) {
    els.answerError.textContent = message;
    els.answerError.hidden = !message;
  }

  function updateAnswerCounter() {
    const len = els.answerInput.value.length;
    els.answerCount.textContent = `${fmtNumber(len)} / 4,000`;
    if (len > 0) showAnswerError('');
  }

  async function submitAnswer() {
    if (state.actionLock) return;
    const session = state.currentSession;
    if (!session || !session.can_answer) return;
    const text = els.answerInput.value.trim();
    if (!text) {
      showAnswerError('先写下你的回答，再提交。哪怕只有两三句话，也比空白更有帮助。');
      els.answerInput.focus();
      return;
    }
    if (text.length > 4000) {
      showAnswerError('单次回答最多 4,000 字，请精简后提交。');
      return;
    }
    showAnswerError('');
    state.actionLock = true;
    els.btnSend.disabled = true;
    els.btnSkip.disabled = true;
    els.btnFinish.disabled = true;
    els.answerInput.disabled = true;
    try {
      const updated = await api(`/api/sessions/${encodeURIComponent(session.id)}/answers`, { method: 'POST', body: { text } });
      state.actionLock = false;
      els.answerInput.value = '';
      updateAnswerCounter();
      state.currentSession = updated;
      renderRoom(updated);
      if (updated.status === 'active') els.answerInput.focus();
      connectEvents(session.id);
    } catch (error) {
      state.actionLock = false;
      renderRoom(state.currentSession || session);
      showAnswerError(error.message || '提交失败，请稍后重试。');
      els.answerInput.focus();
    }
  }

  async function skipQuestion() {
    if (state.actionLock || !state.currentSession || !state.currentSession.can_skip) return;
    const ok = await confirmDialog({
      title: '跳过这道题？',
      mark: '跳',
      text: '跳过后，这个主问题会记为未作答：不计入四维均分，也不会得到针对本题的示范回答。',
      confirmLabel: '跳过这题',
      cancelLabel: '继续作答',
    });
    if (!ok) return;
    await roomAction('skip', {}, '跳过失败，请重试。');
  }

  async function finishEarly() {
    if (state.actionLock || !state.currentSession || !state.currentSession.can_finish) return;
    const ok = await confirmDialog({
      title: '提前结束并生成复盘？',
      mark: '终',
      text: '结束后不会再有新的问题。教练只基于已经作答的内容生成部分复盘；未作答的题会如实留空，不会编造示范。',
      confirmLabel: '结束并生成复盘',
      cancelLabel: '继续练习',
    });
    if (!ok) return;
    await roomAction('finish', null, '结束本轮失败，请重试。');
  }

  async function roomAction(action, body, errorText) {
    const session = state.currentSession;
    if (!session) return;
    state.actionLock = true;
    els.btnSend.disabled = true;
    els.btnSkip.disabled = true;
    els.btnFinish.disabled = true;
    els.answerInput.disabled = true;
    try {
      const updated = await api(`/api/sessions/${encodeURIComponent(session.id)}/${action}`, { method: 'POST', body: body || undefined });
      state.actionLock = false;
      state.currentSession = updated;
      renderRoom(updated);
      connectEvents(session.id);
    } catch (error) {
      state.actionLock = false;
      renderRoom(state.currentSession || session);
      showAnswerError(error.message || errorText);
      if (action === 'finish') toast(error.message || errorText, 'error');
    }
  }

  // ------------------------------------------------------------------ report
  async function openReport(id) {
    const token = ++state.roomToken;
    clearTimeout(state.refreshTimer);
    closeEvents();
    const session = await fetchSessionSafe(id);
    if (!session || token !== state.roomToken) return;
    if (session.status === 'completed') {
      showReport(session);
    } else {
      setHash(`#room=${encodeURIComponent(id)}`);
      openRoom(id, session);
    }
  }

  function highlightedBetter(text) {
    return esc(text || '').replace(/\[请补真实数据\]/g, '<mark title="这里需要你补上真实数据，不能照背">[请补真实数据]</mark>');
  }

  function adaptiveReportHtml(report) {
    if (!report || report.pipeline_mode !== 'adaptive' || !report.strategy) return '';
    const strategy = report.strategy || {};
    const summary = strategy.summary || {};
    const timeline = Array.isArray(strategy.timeline) ? strategy.timeline : [];
    const ledger = report.ledger || {};
    const coverage = Array.isArray(ledger.coverage) ? ledger.coverage : (Array.isArray(strategy.coverage) ? strategy.coverage : []);
    const claims = Array.isArray(ledger.claims) ? ledger.claims : [];
    const openProbes = Array.isArray(ledger.open_probes) ? ledger.open_probes : [];
    const contradictions = Array.isArray(ledger.contradictions) ? ledger.contradictions : [];
    const count = Number((summary.action_counts || {}).probe_followup || 0);
    const failures = Number(summary.evaluation_failures || report.stats && report.stats.evaluation_failures || 0);
    const coveredCount = coverage.filter((t) => Number(t.best_strength || 0) > 0 || Number((t.evidence_ids || []).length) > 0).length;
    const targetMap = Object.fromEntries(coverage.map((t) => [t.id, t.competency_label || t.label || adaptiveCoverageLabel(t.status)]));

    const coverageHtml = coverage.map((t) => {
      const rawStatus = (t.status || 'unseen');
      const title = t.competency_label || '能力点';
      const evidenceCount = Array.isArray(t.evidence_ids) ? t.evidence_ids.length : 0;
      const confirm = Number(t.positive_turns || 0);
      const asked = Number(t.main_asked || 0) + Number(t.followups_asked || 0);
      const answered = Number(t.main_answered || 0) + Number(t.followups_answered || 0);
      const skipped = Number(t.skipped_turns || 0);
      const nonSub = Number(t.non_substantive_answers || 0);
      const boundaryOnly = Number(t.boundary_only_answers || 0);
      // 没展开具体做法不等于没聊到，更不是短板；用中性样式展示“回应过”。
      const triedOnly = rawStatus === 'unseen' && answered > 0 && nonSub >= answered;
      const status = triedOnly ? 'tried' : rawStatus;
      const label = triedOnly ? (boundaryOnly > 0 ? '只说明了边界，还没展开做法' : '回应过，暂时还没展开具体做法') : (t.label || adaptiveCoverageLabel(status));
      let detail = '这一项本轮还没问到';
      if (answered > 0) {
        if (nonSub >= answered && nonSub > 0) detail = boundaryOnly > 0 ? '回应了边界情况 · 还没展开具体做法' : '回应过 · 还没有形成可展开的回答';
        else detail = `已回答 ${answered} 次 · ${confirm > 0 || evidenceCount > 0 ? `${Math.max(confirm, 1)} 次拿出了具体信息` : '暂时还没有具体证据'}`;
      } else if (skipped > 0) detail = `已跳过 ${skipped} 次`;
      else if (asked > 0) detail = `已提问 ${asked} 次 · 还没有听到你的回答`;
      return `
        <article class="adaptive-target is-${safeClassToken(status)}" data-coverage=${esc(rawStatus)}>
          <div class="adaptive-target-head"><span class="adaptive-status-dot" aria-hidden="true"></span><b>${esc(title)}</b></div>
          <div class="adaptive-target-meta"><span class="adaptive-status-label">${esc(label)}</span><span>${esc(detail)}</span></div>
        </article>`;
    }).join('');

    const timelineHtml = timeline.map((d, i) => {
      const action = d.action || '';
      const target = d.target_competency_id ? targetMap[d.target_competency_id] : '';
      return `
        <li class="adaptive-step is-${safeClassToken(action)}${d.fallback ? ' is-fallback' : ''}">
          <span class="adaptive-step-num">${String(i + 1).padStart(2, '0')}</span>
          <div class="adaptive-step-body">
            <div class="adaptive-step-head"><b>${esc(adaptiveActionLabel(action))}</b>${target ? `<span>${esc(target)}</span>` : ''}</div>
            <p>${esc(d.reason || d.question_goal || '')}</p>
          </div>
        </li>`;
    }).join('');

    const claimsHtml = claims.map((c) => `
      <li class="adaptive-claim">
        <div class="adaptive-claim-meta"><span>${esc(targetMap[c.competency_id] || '相关能力点')}</span><span>第 ${esc(c.main_index || '—')} 题 · ${c.is_followup ? '追问后补充' : '首次回答'}</span></div>
        <p class="adaptive-claim-quote">“${esc(c.quote || c.claim || '')}”</p>
        ${c.missing ? `<p class="adaptive-claim-missing">还可以补充：${esc(c.missing)}</p>` : ''}
      </li>`).join('');

    const probeHtml = openProbes.map((p) => `
      <li><span>${esc(targetMap[p.competency_id] || '能力点')}</span><p>${esc(p.target_gap || '这里还可以再补一个具体例子。')}</p></li>`).join('');
    const notes = [];
    if (failures > 0) notes.push(`有 ${failures} 次回答暂未完成分析，没有计入评分。`);
    const unscoredCount = Number(report.stats && report.stats.non_substantive_turns || 0);
    if (unscoredCount > 0) notes.push(`有 ${unscoredCount} 次回应还没有展开具体做法，先不计分，也不当成短板；可先看下面的通用参考答法。`);
    if (contradictions.length > 0) notes.push(`有 ${contradictions.length} 处前后说法需要再核对。`);

    return `
      <section class="report-block adaptive-report" id="adaptive-report">
        <div class="report-block-head">
          <div><p class="eyebrow">INTERVIEW PATH · 提问路径</p><h2>这场面试，为什么这样问</h2></div>
          <p>不是照固定模板问到底：每次先看你上一轮拿出的证据，再决定追问、换个能力点，或收束进入复盘。</p>
        </div>
        <div class="adaptive-summary-grid">
          <div><b>${esc(summary.total_decisions ?? timeline.length)}</b><span>次回答安排</span></div>
          <div><b>${count}</b><span>次追着缺口继续问</span></div>
          ${coveredCount > 0 ? `<div><b>${coveredCount}<small> / ${coverage.length || '—'}</small></b><span>个能力点已有具体信息</span></div>` : '<div><b>—</b><span>暂不统计能力点证据</span></div>'}
          <div><b>${openProbes.length}</b><span>处细节还值得补</span></div>
        </div>
        ${notes.length ? `<p class="adaptive-accounting">${esc(notes.join(' '))}</p>` : ''}
        <div class="adaptive-report-grid">
          <div class="adaptive-ledger-col">
            <h3>能力点聊到了哪一步</h3>
            <p class="adaptive-col-note">看的是你实际拿出了哪些具体事实，不是答了多少句。</p>
            <div class="adaptive-targets">${coverageHtml || '<p class="dim-empty">本轮还没有记录能力点。</p>'}</div>
            ${probeHtml ? `<div class="adaptive-open-probes"><h4>接下来还可以补什么</h4><ul>${probeHtml}</ul></div>` : ''}
          </div>
          <div class="adaptive-timeline-col">
            <h3>每一题为什么这样问</h3>
            <p class="adaptive-col-note">每道主问题最多追问一次，优先补最影响可信度的细节。</p>
            <ol class="adaptive-timeline">${timelineHtml || '<li class="trace-empty">还没有提问记录。</li>'}</ol>
          </div>
        </div>
        <details class="adaptive-claims"${claims.length ? '' : ' hidden'}>
          <summary><span>已记录 ${claims.length} 条可回查原话 · 查看线索与待补细节</span><i aria-hidden="true">⌄</i></summary>
          <ul class="adaptive-claim-list">${claimsHtml}</ul>
        </details>
      </section>`;
  }

  function renderReport(session) {
    const report = session.report;
    if (!report) {
      els.reportContent.innerHTML = '<div class="empty-state">报告还没有生成完成，请稍候。</div>';
      return;
    }
    const role = report.role_title || '模拟面试复盘';
    const overall = report.overall || {};
    const stats = report.stats || {};
    const dimensions = report.dimensions || [];
    const dimMap = Object.fromEntries(dimensions.map((d) => [d.key || d.dimension || d.label, d]));
    const hasScore = overall.score !== null && overall.score !== undefined && overall.score !== '' && Number.isFinite(Number(overall.score));
    const score = hasScore ? Number(overall.score) : 0;
    const pct = Math.max(0, Math.min(100, (score / 5) * 100));
    const generated = fmtDate(report.generated_at);
    const partial = report.is_partial || session.is_partial;
    const adaptiveHtml = adaptiveReportHtml(report);

    const dimHtml = dimensions.map((d) => {
      const evidence = (d.evidence || []).map((e) => {
        const from = e.main_index ? `第 ${e.main_index} 题${e.is_followup ? '追问' : ''}` : '你的回答';
        return `<blockquote>“${esc(e.quote)}”<span>${esc(from)} · 原话</span></blockquote>`;
      }).join('');
      const missing = Number(d.missing_evidence_count || 0);
      const num = Number(d.score);
      const width = Number.isFinite(num) ? Math.max(0, Math.min(100, (num / 5) * 100)) : 0;
      return `
        <article class="dimension-card">
          <div class="dim-header"><h3>${esc(d.label)}</h3><span class="dim-score">${scoreText(d.score)}<small> / 5</small></span></div>
          <p class="dim-question">${esc(d.question || '')}</p>
          <div class="score-bar" aria-hidden="true"><i style="width:${width}%"></i></div>
          <div class="dim-evidence">${evidence || '<p class="dim-empty">这一项还缺少能引用你原话的具体例子，下一轮可以补一个真实片段。</p>'}${missing > 0 && evidence ? `<p class="dim-empty">另有 ${missing} 次回答没有留下可逐字引用的原话。</p>` : ''}</div>
        </article>`;
    }).join('');

    const strengthsFallback = hasScore
      ? '这轮还没有稳定发挥的做法。先挑下面一两条改进项，在下一轮里试一试。'
      : '这一轮先不急着提炼亮点；看懂下面的参考答法，下一次用自己的真实经历完整讲一题。';
    const strengths = (report.strengths || []).map((s) => `<li><span class="check" aria-hidden="true">✓</span><span>${esc(s)}</span></li>`).join('') || `<li><span class="check" aria-hidden="true">✓</span><span>${esc(strengthsFallback)}</span></li>`;
    const improvements = (report.priority_improvements || []).map((item, i) => `
      <article class="improvement-card">
        <div class="improvement-head"><span class="improve-num">0${i + 1}</span><h3>${esc(item.title || '')}</h3></div>
        <p><b>为什么：</b>${esc(item.why || '')}</p>
        <p><b>下次怎么做：</b>${esc(item.next_action || '')}</p>
      </article>`).join('');

    const labelByKey = { evidence: '证据', depth: '深度', structure: '结构', credibility: '可信度' };
    const unscoredReasons = {
      boundary: '你诚实说明了没做过或不确定，这次不计分，也不会把它当成能力短板。',
      non_answer: '这次回应还没有展开具体做法，先不计分，也不当成短板；可以先看下面的通用参考答法。',
      evaluation_failed: '评估服务这次没有完成，所以暂不计分；你的回应已经保留。',
    };
    const questions = (report.questions || []).map((q, i) => {
      const skipped = Boolean(q.skipped);
      const unscored = Boolean(q.unscored) || skipped;
      const answers = q.answers || [];
      const avg = q.average_score;
      const tags = Object.entries(q.score_summary || {}).map(([k, v]) => `<span class="evidence-chip">${esc(labelByKey[k] || k)} <b>${scoreText(v)}</b></span>`).join('');
      const evidenceChips = (q.evidence || []).map((e) => `<span class="evidence-chip"><b>${esc(e.label || labelByKey[e.dimension] || e.dimension)}</b> “${esc(e.quote)}”</span>`).join('');
      const reference = q.reference_answer
        ? `<div class="better-box reference-box"><div class="better-head"><b>参考答法</b><span>通用示例 · 不是你的经历</span></div><p class="better-text">${esc(q.reference_answer)}</p></div>`
        : '';
      let body = '';
      if (skipped) {
        body = `<p class="skipped-note">这道题这次跳过了，不计入评分。先看通用参考答法，下一轮再选一个自己真实做过的小例子，按“当时要解决什么—我做了什么—结果怎样”讲一遍，不必勉强编答案。</p>
          <p class="gap-line"><b>一句话结论：</b>${esc(q.headline || '这题先跳过了')}</p>
          <p class="gap-line"><b>下一步怎么练：</b>${esc(q.main_gap || '')}</p>
          ${reference}`;
      } else if (unscored) {
        body = `
          ${answers.length ? `<div><span class="q-section-label">你的回应 · 不计分</span><div class="q-answer-block q-answer-unscored">${answers.map((a) => esc(a)).join('\n\n')}</div></div>` : ''}
          <p class="unscored-note">${esc(unscoredReasons[q.unscored_reason] || '这次回应还没有展开具体做法，先不计分。')}</p>
          <p class="gap-line"><b>一句话结论：</b>${esc(q.headline || '')}</p>
          <p class="gap-line"><b>下一步怎么练：</b>${esc(q.main_gap || '')}</p>
          ${reference}`;
      } else {
        const better = q.better_answer
          ? `<div class="better-box"><div class="better-head"><b>换一种更清楚的说法</b><span>只重组你已经讲过的事实与数字</span></div><p class="better-text">${esc(q.better_answer)}</p></div>`
          : reference;
        body = `
          <div><span class="q-section-label">你的回答</span><div class="q-answer-block">${answers.map((a) => esc(a)).join('\n\n')}</div></div>
          ${evidenceChips ? `<div><span class="q-section-label">回答里的原话</span><div class="q-evidence">${evidenceChips}</div></div>` : ''}
          <p class="gap-line"><b>一句话结论：</b>${esc(q.headline || '')}</p>
          <p class="gap-line"><b>下一步怎么练：</b>${esc(q.main_gap || '')}</p>
          ${better}`;
      }
      const summarySub = skipped
        ? '已跳过 · 不计入评分'
        : unscored
          ? (q.unscored_reason === 'boundary' ? '说明了边界 · 本次不计分' : '本次回应不计分 · 先看参考答法')
          : `已作答 ${answers.length} 次${tags ? ' · ' + tags : ''}`;
      const scoreCell = unscored ? '—<small> 未评分</small>' : `${scoreText(avg)}<small> / 5</small>`;
      return `
        <details class="question-card"${i === 0 ? ' open' : ''}>
          <summary>
            <span class="q-number" aria-hidden="true">${String(q.main_index || i + 1).padStart(2, '0')}</span>
            <span class="q-summary-main">
              <span class="q-summary-title">${esc(q.question || '')}</span>
              <span class="q-summary-sub">${summarySub}</span>
            </span>
            <span class="q-score">${scoreCell}</span>
            <span class="q-chevron" aria-hidden="true">⌄</span>
          </summary>
          <div class="q-body">${body}</div>
        </details>`;
    }).join('');

    const plan = (report.next_training_plan || []).map((item) => `<li><span class="plan-box" aria-hidden="true"></span><span>${esc(item)}</span></li>`).join('');
    els.reportContent.innerHTML = `
      <section class="report-cover">
        <div class="report-title-row">
          <div>
            <p class="eyebrow">INTERVIEW DEBRIEF · 复盘</p>
            <h1 class="report-title" id="report-role">${esc(role)}</h1>
            <div class="report-meta">
              <span>${esc(generated)} 生成</span>
              ${Number(stats.answered_turns || 0) > 0 ? `<i></i><span>${stats.answered_turns} 次有效作答</span>` : ''}
              ${Number(stats.non_substantive_turns || 0) > 0 ? `<i></i><span>${stats.non_substantive_turns} 次回应未计分</span>` : ''}
            </div>
          </div>
          ${partial ? '<span class="partial-badge">提前结束 · 部分复盘</span>' : ''}
        </div>
        <div class="score-layout">
          <div class="score-dial${hasScore ? '' : ' is-unscored'}" style="--score-pct:${pct}">
            <div class="score-dial-inner"><span class="score-number">${scoreText(overall.score)}${hasScore ? '<small>/ 5</small>' : ''}</span><span class="score-caption">${hasScore ? '综合表现 · 本轮评分' : '本轮尚未评分'}</span></div>
          </div>
          <div class="score-copy">
            <h2>${esc(overall.band_label || '本轮反馈')}</h2>
            <p class="band-hint">${esc(overall.band_hint || '')}</p>
            <p class="overall-summary">${esc(overall.summary || '')}</p>
            <div class="report-stats">
              ${Number(stats.answered_turns || 0) > 0 ? `<div><b>${stats.answered_turns}</b><span>次有效作答</span></div>` : ''}
              <div><b>${stats.main_questions ?? 0}</b><span>道主问题</span></div>
              ${Number(stats.non_substantive_turns || 0) > 0 ? `<div><b>${stats.non_substantive_turns}</b><span>次未计分回应</span></div>` : ''}
              ${Number(stats.skipped_turns || 0) > 0 || Number(stats.non_substantive_turns || 0) === 0 ? `<div><b>${stats.skipped_turns ?? 0}</b><span>次跳过</span></div>` : ''}
            </div>
          </div>
        </div>
      </section>

      ${adaptiveHtml}

      <section class="report-block">
        <div class="report-block-head">
          <div><p class="eyebrow">FOUR DIMENSIONS</p><h2>四个维度，拆开看</h2></div>
          <p>分数来自你实际作答的内容，跳过的不计入；引用只取你回答里的原话。</p>
        </div>
        <div class="dimensions-grid">${dimHtml}</div>
      </section>

      <div class="two-col-report">
        <section class="report-block">
          <div class="report-block-head"><div><p class="eyebrow">WHAT WORKED</p><h2>值得保留的做法</h2></div></div>
          <ul class="strength-list">${strengths}</ul>
        </section>
        <section class="report-block">
          <div class="report-block-head"><div><p class="eyebrow">NEXT EDGE</p><h2>下一步最值得练的地方</h2></div></div>
          <div class="improvement-list">${improvements || '<p class="gap-line">这轮还没有形成可评分的回答，先不写针对性批评；可以直接看下面每题的参考答法。</p>'}</div>
        </section>
      </div>

      <section class="report-block">
        <div class="report-block-head">
          <div><p class="eyebrow">QUESTION BY QUESTION</p><h2>把每一题，重新讲清楚</h2></div>
          <p>点击题目展开：你当时说的、一句话结论与下一步练法；没形成有效回答的题不计分，只给通用参考答法。</p>
        </div>
        <div class="questions-stack">${questions}</div>
      </section>

      <section class="report-block">
        <div class="report-block-head">
          <div><p class="eyebrow">NEXT PRACTICE</p><h2>下一次练习，只做这几件事</h2></div>
          <p>不用一次改所有问题，先把最能提升可信度的一两件事练熟。</p>
        </div>
        <ul class="plan-list">${plan || '<li><span class="plan-box" aria-hidden="true"></span><span>先完成一轮完整作答，再生成训练清单。</span></li>'}</ul>
      </section>

    `;
  }

  async function showReport(session) {
    closeEvents();
    state.currentId = session.id;
    state.currentSession = session;
    switchView('report');
    renderReport(session);
    window.scrollTo({ top: 0, behavior: 'auto' });
    // Make the title focusable for keyboard/screen-reader orientation.
    const heading = $('#report-role');
    if (heading) {
      heading.setAttribute('tabindex', '-1');
      setTimeout(() => heading.focus({ preventScroll: true }), 40);
    }
  }

  async function copyMarkdown() {
    const id = state.currentId;
    if (!id) return;
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(id)}/report.md`);
      if (!res.ok) {
        let message = `复制失败（${res.status}）`;
        try { const data = await res.json(); if (data.detail) message = data.detail; } catch { /* ignore */ }
        throw new Error(message);
      }
      const markdown = await res.text();
      let copied = false;
      if (navigator.clipboard && window.isSecureContext) {
        try { await navigator.clipboard.writeText(markdown); copied = true; } catch { copied = false; }
      }
      if (!copied) {
        const ta = document.createElement('textarea');
        ta.value = markdown;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.select();
        try { copied = document.execCommand('copy'); } catch { copied = false; }
        ta.remove();
      }
      if (!copied) throw new Error('浏览器没有允许写入剪贴板，请打开报告后手动复制或打印为 PDF。');
      toast('已复制 Markdown 复盘，可直接粘贴到笔记里');
    } catch (error) {
      toast(error.message || '复制失败，请重试', 'error');
    }
  }

  function printReport() {
    const closed = $$('.question-card').filter((d) => !d.open);
    closed.forEach((d) => { d.open = true; });
    const restore = () => closed.forEach((d) => { d.open = false; });
    window.addEventListener('afterprint', restore, { once: true });
    window.print();
    // Fallback for browsers that do not emit afterprint after closing the dialog.
    setTimeout(restore, 1500);
  }

  // ------------------------------------------------------------------- init
  function bindEvents() {
    els.providerPill.addEventListener('click', async () => {
      await loadHealth();
      toast(state.health ? (state.health.provider === 'deepseek' ? 'AI 面试官已在线，可以开始练习。' : '当前是离线练习模式，不消耗额度。') : '服务暂未连接，请稍后刷新。', state.health ? 'info' : 'error');
    });
    const brand = document.querySelector('[data-nav="home"]');
    if (brand) brand.addEventListener('click', (event) => { event.preventDefault(); goHome(); });
    $('#nav-desk').addEventListener('click', goHome);
    $('#room-back').addEventListener('click', goHome);
    $('#report-back').addEventListener('click', goHome);
    $('#btn-room-home').addEventListener('click', goHome);
    $('#btn-failed-home').addEventListener('click', goHome);
    $('#btn-failed-retry').addEventListener('click', goHome);
    $('#btn-open-report').addEventListener('click', () => {
      if (!state.currentId) return;
      setHash(`#report=${encodeURIComponent(state.currentId)}`);
      openReport(state.currentId);
    });

    els.setupForm.addEventListener('submit', startInterview);
    els.jd.addEventListener('input', () => { updateCounter(els.jd, els.jdCount); markSampleDirty(); clearSetupError(); });
    els.resume.addEventListener('input', () => { updateCounter(els.resume, els.resumeCount); markSampleDirty(); clearSetupError(); });
    els.historyList.addEventListener('click', onHistoryClick);
    if (els.historyMore) els.historyMore.addEventListener('click', () => loadHistory({ append: true }));

    els.answerInput.addEventListener('input', updateAnswerCounter);
    els.answerInput.addEventListener('keydown', (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        submitAnswer();
      }
    });
    els.btnSend.addEventListener('click', submitAnswer);
    els.btnSkip.addEventListener('click', skipQuestion);
    els.btnFinish.addEventListener('click', finishEarly);
    $('#btn-copy-md').addEventListener('click', copyMarkdown);
    $('#btn-print').addEventListener('click', printReport);

    window.addEventListener('hashchange', scheduleRoute);
    window.addEventListener('popstate', scheduleRoute);
  }

  async function init() {
    bindEvents();
    updateCounter(els.jd, els.jdCount);
    updateCounter(els.resume, els.resumeCount);
    updateAnswerCounter();
    await Promise.all([loadHealth(), loadSampleData({ autoSelectFirst: true }), loadHistory()]);
    await handleLocation();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
