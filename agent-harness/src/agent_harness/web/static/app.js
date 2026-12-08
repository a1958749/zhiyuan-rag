/* agent-harness web UI: plain JavaScript, no build step. */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const STORE = 'harness.chats.v1';
  const COND_TEXT = {
    'A2': 'Agent · 全部 3 个检索工具（混合检索、精确查找、读原文）',
    'A1': 'Agent · 只用混合检索',
    'R0': '单次 RAG 基线 · 检索一次、装箱、回答一次',
  };
  const KB_ACCEPT = '.md,.mdx,.txt,.rst,.py,.js,.jsx,.ts,.tsx,.java,.go,.rs,.c,.cpp,.h,.cs,.rb,.php,.sh,.ps1,.sql,.json,.yaml,.yml,.toml,.ini,.cfg,.csv,.ipynb,.html,.htm,.pdf';
  const EXAMPLES = [
    { tag: 'A2', q: 'How do I persist a FAISS vector store to disk with LangChain and load it again later?' },
    { tag: 'A2', q: 'What is the difference between load_qa_chain and RetrievalQA, and when should I use each?' },
    { tag: 'A2', q: 'How can I add memory to a LangChain agent so it remembers previous messages?' },
    { tag: 'R0', q: 'How do I set chunk_size and chunk_overlap in RecursiveCharacterTextSplitter?' },
  ];
  const STATUS = {
    answered: ['success', '已回答'], abstained: ['warning', '证据不足，拒答'],
    invalid_citations: ['destructive', '引用不合法'], no_answer: ['destructive', '没有答案'],
    budget_exhausted: ['warning', '达到调用上限'], model_error: ['destructive', '模型出错'],
    rate_limited: ['warning', '被限流'], truncated: ['destructive', '输出被截断'],
  };

  const state = { chats: load(), activeId: null, condition: 'A2', busy: false, info: null,
    kb: { active: 'freshstack-langchain', label: 'FreshStack LangChain', builtin: true, enabled: false } };

  // ------------------------------------------------------------------ storage
  function load() {
    try { return JSON.parse(localStorage.getItem(STORE)) || []; } catch (e) { return []; }
  }
  function save() {
    try { localStorage.setItem(STORE, JSON.stringify(state.chats.slice(0, 50))); } catch (e) { /* quota: ignore */ }
  }
  const activeChat = () => state.chats.find((c) => c.id === state.activeId) || null;

  // ------------------------------------------------------------------ utils
  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function el(tag, cls, html) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html != null) node.innerHTML = html;
    return node;
  }
  const fmtK = (n) => (n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n || 0));
  const fmtS = (s) => (s == null ? '' : Number(s).toFixed(1) + 's');
  function shortSource(source, docId) {
    const raw = source || docId || '';
    const parts = raw.split(/[\\/]/).filter(Boolean);
    return parts.slice(-2).join('/') || raw;
  }
  function argsText(args) {
    if (!args) return '';
    const vals = Object.entries(args).map(([k, v]) => `${k}=${typeof v === 'string' ? JSON.stringify(v) : v}`);
    const text = vals.join(', ');
    return text.length > 160 ? text.slice(0, 159) + '…' : text;
  }

  // ------------------------------------------------------------------ markdown (small, escape-first)
  function inline(text, cites) {
    let s = esc(text);
    s = s.replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`);
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>');
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\[doc:([^\]\s]+)\]/g, (_, id) => {
      const raw = id.replace(/&amp;/g, '&').replace(/&#39;/g, "'").replace(/&quot;/g, '"');
      if (!cites.has(raw)) cites.set(raw, cites.size + 1);
      return `<button class="cite" data-doc="${esc(raw)}" title="${esc(raw)}">${cites.get(raw)}</button>`;
    });
    s = s.replace(/\[INSUFFICIENT_EVIDENCE\]/g, '<span class="abstain">[证据不足]</span>');
    return s;
  }

  function markdown(src, cites) {
    const lines = String(src || '').replace(/\r/g, '').split('\n');
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      const fence = line.match(/^\s*```(\S*)/);
      if (fence) {
        const buf = [];
        i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
        i++;
        out.push(`<pre><code>${esc(buf.join('\n'))}</code></pre>`);
        continue;
      }
      const h = line.match(/^(#{1,4})\s+(.*)/);
      if (h) { out.push(`<h${h[1].length}>${inline(h[2], cites)}</h${h[1].length}>`); i++; continue; }
      if (/^\s*([-*+]|\d+[.)])\s+/.test(line)) {
        const ordered = /^\s*\d+[.)]/.test(line);
        const items = [];
        while (i < lines.length && /^\s*([-*+]|\d+[.)])\s+/.test(lines[i])) {
          let item = lines[i].replace(/^\s*([-*+]|\d+[.)])\s+/, '');
          i++;
          while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*([-*+]|\d+[.)])\s+/.test(lines[i])) item += ' ' + lines[i++].trim();
          items.push(`<li>${inline(item, cites)}</li>`);
        }
        out.push(ordered ? `<ol>${items.join('')}</ol>` : `<ul>${items.join('')}</ul>`);
        continue;
      }
      if (/^\s*>/.test(line)) {
        const buf = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''));
        out.push(`<blockquote>${inline(buf.join(' '), cites)}</blockquote>`);
        continue;
      }
      if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
        const row = (l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const head = row(line);
        i += 2;
        const body = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) body.push(row(lines[i++]));
        out.push('<table><thead><tr>' + head.map((c) => `<th>${inline(c, cites)}</th>`).join('') + '</tr></thead><tbody>' +
          body.map((r) => '<tr>' + r.map((c) => `<td>${inline(c, cites)}</td>`).join('') + '</tr>').join('') + '</tbody></table>');
        continue;
      }
      if (!line.trim()) { i++; continue; }
      const buf = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,4}\s|[-*+]\s|\d+[.)]\s|>|\|)/.test(lines[i])) buf.push(lines[i++]);
      if (!buf.length) buf.push(lines[i++]);
      out.push(`<p>${inline(buf.join('\n'), cites).replace(/\n/g, '<br>')}</p>`);
    }
    return out.join('');
  }

  // ------------------------------------------------------------------ sidebar & chrome
  function renderHistory() {
    const nav = $('history');
    nav.innerHTML = '';
    if (!state.chats.length) { nav.appendChild(el('div', 'history-empty', '还没有提问记录')); return; }
    for (const chat of state.chats) {
      const btn = el('button', 'history-item' + (chat.id === state.activeId ? ' active' : ''));
      const last = chat.turns[chat.turns.length - 1];
      btn.innerHTML = `<span class="h-text">${esc(chat.title)}</span><span class="h-cond">${esc(last ? last.condition : '')}</span>`;
      btn.title = chat.title;
      btn.onclick = () => { if (!state.busy) openChat(chat.id); closeSidebar(); };
      nav.appendChild(btn);
    }
  }

  function renderConditions() {
    const box = $('cond-picker');
    box.innerHTML = '';
    for (const id of Object.keys(COND_TEXT)) {
      const b = el('button', 'cond', esc(id));
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', String(id === state.condition));
      b.title = COND_TEXT[id];
      b.onclick = () => { state.condition = id; renderConditions(); };
      box.appendChild(b);
    }
    $('cond-hint').textContent = `${state.condition}：${COND_TEXT[state.condition]}`;
  }

  function renderLedger(ledger) {
    if (!ledger) return;
    const cost = ledger.cost ? ` · ¥${Number(ledger.cost).toFixed(3)}` : '';
    $('ledger').textContent = `累计 ${ledger.model_calls} 次调用 · 输入 ${fmtK(ledger.input_tokens)} · 输出 ${fmtK(ledger.output_tokens)}${cost}` +
      (ledger.rate_limited ? ` · 限流 ${ledger.rate_limited} 次` : '');
  }

  function renderExamples() {
    const box = $('examples');
    box.innerHTML = '';
    $('hero-title').textContent = state.kb.builtin ? '有什么想问 LangChain 的？' : `有什么想问「${state.kb.active}」的？`;
    if (!state.kb.builtin) {
      box.appendChild(el('div', 'kb-hint', `正在使用你上传的知识库「${esc(state.kb.active)}」。答案里的引用可以点开看原文。`));
      return;
    }
    for (const ex of EXAMPLES) {
      const b = el('button', 'example', `<small>${esc(ex.tag)}</small>${esc(ex.q)}`);
      b.type = 'button';
      b.onclick = () => { state.condition = ex.tag; renderConditions(); $('input').value = ex.q; autoGrow(); $('input').focus(); };
      box.appendChild(b);
    }
  }

  async function loadInfo() {
    try {
      const res = await fetch('/api/info');
      const info = await res.json();
      state.info = info;
      $('model-line').innerHTML = `<span class="dot"></span>${esc(info.model)}`;
      $('model-line').title = `${info.model} @ ${info.base_url}\n工具：${info.tools.map((t) => t.name).join(', ')}`;
      renderLedger(info.ledger);
      if (info.kb) { state.kb = info.kb; renderExamples(); }
      if (info.warnings && info.warnings.length) showBanner(info.warnings.join('\n'));
      loadKbs();
    } catch (e) {
      $('model-line').innerHTML = '<span class="dot bad"></span>服务未连接';
      showBanner('连不上 harness 服务。请确认终端里的 harness serve 还在运行。');
    }
  }

  function showBanner(text) { const b = $('banner'); b.textContent = text; b.hidden = !text; }

  // ------------------------------------------------------------------ knowledge bases
  function kbStatus(text, kind) {
    const box = $('kb-status');
    box.hidden = !text;
    box.className = 'kb-status' + (kind ? ' ' + kind : '');
    box.textContent = text || '';
  }

  async function loadKbs() {
    try {
      const res = await fetch('/api/kb');
      const data = await res.json();
      const select = $('kb-select');
      select.innerHTML = '';
      if (!data.enabled) { $('kb-upload').hidden = true; select.disabled = true; }
      const bases = data.bases && data.bases.length ? data.bases : [{ name: state.kb.active, label: state.kb.label, builtin: true }];
      for (const b of bases) {
        const opt = document.createElement('option');
        opt.value = b.name;
        opt.textContent = b.builtin ? b.label : `${b.name}（${b.files} 个文件 · ${b.chunks} 块）`;
        select.appendChild(opt);
      }
      select.value = data.active || state.kb.active;
    } catch (e) { /* the page still works on the default corpus */ }
  }

  async function activateKb(name) {
    if (state.busy) return;
    setBusy(true);
    kbStatus('切换知识库中…');
    try {
      const res = await fetch('/api/kb/activate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.status);
      const info = await (await fetch('/api/info')).json();
      state.kb = info.kb;
      renderExamples();
      newChatAfterSwitch();
      kbStatus(state.kb.builtin ? '' : `已切换到「${state.kb.active}」`, 'ok');
      await loadKbs();
    } catch (e) {
      kbStatus('切换失败：' + (e.message || e), 'err');
      await loadKbs();
    }
    setBusy(false);
  }

  function newChatAfterSwitch() {
    state.activeId = null;
    $('thread').innerHTML = '';
    $('hero').hidden = false;
    $('topbar-title').textContent = '';
    renderHistory();
  }

  function readBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result).split(',')[1] || '');
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
  }

  const KB_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$/;
  let pendingFiles = [];

  function pickKbFiles(files) {
    if (!files.length) return;
    pendingFiles = files;
    const names = files.map((f) => f.name);
    $('kb-picked').textContent = `已选 ${files.length} 个文件：${names.slice(0, 3).join('、')}${names.length > 3 ? ' …' : ''}`;
    const input = $('kb-name-input');
    input.value = state.kb.builtin ? 'my-docs' : state.kb.active;
    $('kb-name').hidden = false;
    $('kb-upload').hidden = true;
    kbStatus('');
    input.focus();
    input.select();
  }

  function closeKbName() {
    pendingFiles = [];
    $('kb-name').hidden = true;
    $('kb-upload').hidden = false;
  }

  function submitKbName(event) {
    event.preventDefault();
    const name = $('kb-name-input').value.trim();
    if (!KB_NAME_RE.test(name) || name === 'freshstack-langchain') {
      kbStatus('名称只能用字母、数字、. _ -，以字母或数字开头，最多 40 个字符', 'err');
      $('kb-name-input').focus();
      return;
    }
    const files = pendingFiles;
    closeKbName();
    uploadKb(files, name);
  }

  async function uploadKb(files, name) {
    if (!files.length || !name) return;
    try {
      kbStatus(`读取 ${files.length} 个文件…`);
      const payload = { name, files: [] };
      for (const f of files) payload.files.push({ name: f.name, data: await readBase64(f) });
      kbStatus('上传中…');
      const res = await fetch('/api/kb/upload', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.status);
      kbStatus(`已上传 ${data.saved.length} 个文件，正在建立索引…`);
      for (;;) {
        await new Promise((r) => setTimeout(r, 1200));
        const st = await (await fetch(`/api/kb/status?name=${encodeURIComponent(name)}`)).json();
        if (st.state === 'building') continue;
        if (st.state === 'error') throw new Error(st.message);
        const skipped = st.skipped && st.skipped.length ? `，跳过 ${st.skipped.length} 个（${st.skipped.map((x) => x.file).join(', ')}）` : '';
        kbStatus(`建库完成：${st.files} 个文件 · ${st.chunks} 块 · ${st.seconds}s${skipped}`, 'ok');
        break;
      }
      await loadKbs();
      await activateKb(name);
    } catch (e) {
      kbStatus('建库失败：' + (e.message || e), 'err');
    }
  }

  // ------------------------------------------------------------------ thread rendering
  function openChat(id) {
    state.activeId = id;
    const chat = activeChat();
    $('thread').innerHTML = '';
    $('hero').hidden = !!chat;
    $('topbar-title').textContent = chat ? chat.title : '';
    if (chat) for (const turn of chat.turns) mountTurn(turn).finish();
    renderHistory();
    scrollBottom(true);
  }

  function newChat() {
    if (state.busy) return;
    state.activeId = null;
    $('thread').innerHTML = '';
    $('hero').hidden = false;
    $('topbar-title').textContent = '';
    renderHistory();
    $('input').focus();
  }

  function scrollBottom(force) {
    const sc = $('scroll');
    if (force || sc.scrollHeight - sc.scrollTop - sc.clientHeight < 160) sc.scrollTop = sc.scrollHeight;
  }

  /** Builds one question/answer block; returns hooks used while streaming and when done. */
  function mountTurn(turn) {
    const root = el('div', 'turn');
    const q = el('div', 'question');
    q.appendChild(el('div', 'question-bubble')).textContent = turn.question;
    root.appendChild(q);

    const answer = el('div', 'answer');
    const head = el('div', 'answer-head');
    head.innerHTML = `<span class="avatar"><svg viewBox="0 0 24 24" width="15" height="15"><path fill="none" stroke="currentColor" stroke-width="2" d="M12 2l8.66 5v10L12 22l-8.66-5V7z"/></svg></span>` +
      `<span class="cond-tag">${esc(turn.condition)}</span><span class="status-line"></span>`;
    const statusLine = head.querySelector('.status-line');
    const steps = el('div', 'steps open');
    const toggle = el('button', 'step-toggle');
    toggle.type = 'button';
    const timeline = el('div', 'timeline');
    toggle.onclick = () => steps.classList.toggle('open');
    steps.append(toggle, timeline);
    const body = el('div', 'answer-body');
    const tail = el('div');
    answer.append(head, steps, body, tail);
    root.appendChild(answer);
    $('thread').appendChild(root);

    let stream = '';
    let pending = false;
    const counts = { tools: 0, models: 0 };
    const docSources = {};

    function setToggle(running) {
      const label = running
        ? (counts.tools ? `正在检索 · 已调用 ${counts.tools} 次工具` : (turn.condition === 'R0' ? '正在检索并装箱…' : '正在思考…'))
        : `检索过程 · ${counts.tools} 次工具调用 · ${counts.models} 次模型调用`;
      toggle.innerHTML = `<svg class="chev" viewBox="0 0 24 24" width="14" height="14"><path d="M9 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>` +
        `<svg viewBox="0 0 24 24" width="16" height="16"><circle cx="11" cy="11" r="6.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M16 16l4.5 4.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>` +
        `<span>${esc(label)}</span>`;
    }

    function docChip(id, cited) {
      const b = el('button', 'doc-chip' + (cited ? ' cited' : ''), esc(shortSource(docSources[id], id)));
      b.title = id;
      b.dataset.doc = id;
      return b;
    }

    function addEvent(ev) {
      let item = null;
      if (ev.kind === 'model_call') {
        counts.models++;
        const u = ev.usage || {};
        const next = ev.tool_calls && ev.tool_calls.length ? `→ 调用 ${ev.tool_calls.join(', ')}` : (ev.content_chars ? '→ 生成答案' : '');
        item = el('div', 'tl-item model', `<div class="tl-title"><span class="tl-name">模型 #${counts.models}</span>` +
          `<span class="tl-args">${esc(next)}</span><span class="tl-meta">${fmtS(ev.latency)} · ${fmtK(u.input_tokens)}↑ ${fmtK(u.output_tokens)}↓</span></div>`);
        if (ev.tool_calls && ev.tool_calls.length) stream = ''; // text before a tool call is not the answer
      } else if (ev.kind === 'tool_call') {
        const ok = ev.outcome === 'ok';
        if (ev.executed) counts.tools++;
        (ev.results || []).forEach((r) => { if (r.doc_id) docSources[r.doc_id] = r.source; });
        if (ev.document) docSources[ev.document.doc_id] = ev.document.source;
        const badge = ok ? '' : `<span class="tl-badge ${ev.outcome === 'duplicate' || ev.outcome === 'budget' ? 'warn' : 'err'}">${esc(ev.outcome)}</span>`;
        const extra = ev.truncated ? '<span class="tl-badge">已截断，保留 doc_id</span>' : '';
        item = el('div', 'tl-item ' + (ok ? 'ok' : (ev.outcome === 'duplicate' ? 'warn' : 'err')),
          `<div class="tl-title"><span class="tl-name">${esc(ev.name)}</span><span class="tl-args">${esc(argsText(ev.arguments))}</span>${badge}${extra}` +
          `<span class="tl-meta">${ev.duration_seconds != null ? fmtS(ev.duration_seconds) : ''}${ev.doc_ids ? ' · ' + ev.doc_ids.length + ' 篇' : ''}</span></div>`);
        const ids = ev.doc_ids || [];
        if (ids.length) {
          const box = el('div', 'tl-results');
          ids.slice(0, 12).forEach((id) => box.appendChild(docChip(id)));
          if (ids.length > 12) box.appendChild(el('span', 'tl-badge', `+${ids.length - 12}`));
          item.appendChild(box);
        } else if (ev.text) {
          item.appendChild(el('div', 'tl-args', esc(ev.text)));
        }
      } else if (ev.kind === 'context') {
        const text = ev.event === 'compaction' ? `上下文压缩（${esc(ev.strategy)}）：${fmtK(ev.before_tokens)} → ${fmtK(ev.after_tokens)} token，遮蔽 ${ev.masked_messages} 条旧结果`
          : ev.event === 'force_final' ? `要求模型基于已有证据作答（${esc(ev.reason)}）`
          : ev.event === 'retrieve_first' ? '未检索就作答，退回要求先检索证据' : esc(ev.event);
        if (ev.event === 'retrieve_first') stream = '';
        item = el('div', 'tl-item warn', `<div class="tl-title"><span class="tl-name">上下文</span><span class="tl-args">${text}</span></div>`);
      } else if (ev.kind === 'validation') {
        const text = ev.ok ? (ev.abstained ? '声明证据不足（允许）' : `引用校验通过 · ${(ev.cited || []).length} 个引用`)
          : `引用校验未通过：${esc(ev.reason)}${(ev.unknown || []).length ? '（未取回过的：' + esc(ev.unknown.join(', ')) + '）' : ''}`;
        item = el('div', 'tl-item ' + (ev.ok ? 'ok' : 'err'), `<div class="tl-title"><span class="tl-name">校验</span><span class="tl-args">${text}</span></div>`);
        if (!ev.ok) stream = '';
      }
      if (item) timeline.appendChild(item);
      setToggle(!turn.result && !turn.error);
    }

    function paint(text, live) {
      const cites = new Map();
      body.innerHTML = markdown(text, cites);
      if (live) body.classList.add('cursor'); else body.classList.remove('cursor');
      return cites;
    }

    function onText(delta) {
      stream += delta;
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; paint(stream, true); scrollBottom(); });
    }

    function finish() {
      steps.classList.remove('open');
      statusLine.innerHTML = '';
      tail.innerHTML = '';
      setToggle(false);
      if (turn.error) {
        body.innerHTML = stream ? markdown(stream, new Map()) : '';
        body.classList.remove('cursor');
        tail.appendChild(el('div', 'alert', `<div class="alert-title">这次没有拿到答案</div><div class="alert-detail">${esc(turn.error)}</div>`));
        return;
      }
      const r = turn.result;
      if (!r) return;
      const cites = paint(r.answer || '', false);
      // mark cited docs in the timeline
      timeline.querySelectorAll('.doc-chip').forEach((chip) => { if (cites.has(chip.dataset.doc)) chip.classList.add('cited'); });
      if (cites.size) {
        const grid = el('div', 'sources');
        for (const [id, n] of cites) {
          const info = (r.sources || {})[id] || {};
          const card = el('button', 'source-card', `<div class="source-top"><span class="source-num">${n}</span>` +
            `<span class="source-name">${esc(shortSource(info.source || docSources[id], id))}</span></div>` +
            `<div class="source-preview">${esc(info.preview || id)}</div>`);
          card.type = 'button';
          card.dataset.doc = id;
          card.title = id;
          grid.appendChild(card);
        }
        tail.appendChild(grid);
      }
      const [tone, label] = STATUS[r.status] || ['warning', r.status];
      const u = r.usage || {};
      const meta = el('div', 'meta', `<span class="badge ${tone}">${esc(label)}</span>` +
        `<span>模型 ${r.model_calls} 次</span><span>工具 ${(r.tool_calls || []).length} 次</span>` +
        `<span>输入 ${fmtK(u.input_tokens)} · 输出 ${fmtK(u.output_tokens)}</span>` +
        `<span>模型耗时 ${fmtS(r.latency_seconds)}${r.wait_seconds ? ' · 等待 ' + fmtS(r.wait_seconds) : ''}</span>` +
        (r.repairs ? `<span>引用修复 ${r.repairs} 次</span>` : '') +
        (r.compactions ? `<span>压缩 ${r.compactions} 次</span>` : '') +
        (r.stop_reason && r.stop_reason !== 'final_answer' ? `<span>停止：${esc(r.stop_reason)}</span>` : ''));
      const copy = el('button', 'copy-btn', '复制答案');
      copy.type = 'button';
      copy.onclick = () => navigator.clipboard && navigator.clipboard.writeText(r.answer || '').then(() => { copy.textContent = '已复制'; setTimeout(() => (copy.textContent = '复制答案'), 1200); });
      meta.appendChild(copy);
      if (r.trace_path) {
        const t = el('button', 'copy-btn', 'trace');
        t.type = 'button';
        t.title = r.trace_path + '\n点击复制路径，可用 harness replay 回放';
        t.onclick = () => navigator.clipboard && navigator.clipboard.writeText(r.trace_path).then(() => { t.textContent = '路径已复制'; setTimeout(() => (t.textContent = 'trace'), 1200); });
        meta.appendChild(t);
      }
      tail.appendChild(meta);
    }

    // replay stored events when re-opening a chat
    (turn.events || []).forEach((ev) => addEvent(ev));
    setToggle(!turn.result && !turn.error);
    if (!turn.result && !turn.error) statusLine.innerHTML = '<span class="pulse"></span>运行中';

    return {
      event(ev) { turn.events.push(ev); addEvent(ev); scrollBottom(); },
      text: onText,
      finish() { finish(); scrollBottom(); },
      streamText: () => stream,
    };
  }

  // ------------------------------------------------------------------ asking
  async function ask(question) {
    if (state.busy || !question.trim()) return;
    let chat = activeChat();
    if (!chat) {
      chat = { id: Date.now().toString(36), title: question.slice(0, 60), turns: [] };
      state.chats.unshift(chat);
      state.activeId = chat.id;
      $('topbar-title').textContent = chat.title;
    } else {
      state.chats = [chat, ...state.chats.filter((c) => c !== chat)];
    }
    $('hero').hidden = true;
    const turn = { question, condition: state.condition, events: [], result: null, error: null };
    chat.turns.push(turn);
    renderHistory();
    const view = mountTurn(turn);
    scrollBottom(true);
    setBusy(true);

    try {
      const res = await fetch('/api/ask', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, condition: turn.condition }),
      });
      if (!res.ok || !res.body) {
        let msg = `HTTP ${res.status}`;
        try { msg = (await res.json()).error || msg; } catch (e) { /* not JSON */ }
        throw new Error(msg);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, cut);
          buf = buf.slice(cut + 2);
          let type = 'message', data = '';
          for (const line of block.split('\n')) {
            if (line.startsWith('event:')) type = line.slice(6).trim();
            else if (line.startsWith('data:')) data += line.slice(5).trim();
          }
          if (!data) continue;
          const payload = JSON.parse(data);
          if (type === 'trace') view.event(payload);
          else if (type === 'text') view.text(payload.delta);
          else if (type === 'done') { turn.result = payload; renderLedger(payload.ledger); }
          else if (type === 'error') turn.error = payload.message;
        }
      }
      if (!turn.result && !turn.error) turn.error = '连接提前结束，没有收到结果。';
    } catch (e) {
      turn.error = String(e.message || e);
    }
    view.finish();
    setBusy(false);
    save();
    renderHistory();
  }

  function setBusy(busy) {
    state.busy = busy;
    $('send').classList.toggle('busy', busy);
    $('send').disabled = busy;
    $('new-chat').disabled = busy;
  }

  // ------------------------------------------------------------------ evidence drawer
  let drawerDoc = null;
  async function openDoc(docId, offset) {
    const drawer = $('drawer');
    if (!offset) {
      drawerDoc = { id: docId, next: null };
      $('drawer-id').textContent = docId;
      $('drawer-body').textContent = '读取中…';
      $('drawer-source').textContent = '';
      $('drawer-more').hidden = true;
      drawer.classList.add('open');
      drawer.setAttribute('aria-hidden', 'false');
      $('scrim').classList.add('show');
    }
    try {
      const res = await fetch(`/api/doc?id=${encodeURIComponent(docId)}&offset=${offset || 0}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.status);
      if (drawerDoc.id !== docId) return;
      if (!offset) $('drawer-body').textContent = data.text; else $('drawer-body').textContent += data.text;
      const src = data.source || '';
      $('drawer-source').textContent = src;
      if (/^https?:\/\//.test(src)) $('drawer-source').href = src; else $('drawer-source').removeAttribute('href');
      drawerDoc.next = data.next_offset;
      $('drawer-more').hidden = data.next_offset == null;
      $('drawer-more').textContent = `继续读取（已读 ${data.next_offset ?? data.total_chars} / ${data.total_chars} 字符）`;
    } catch (e) {
      $('drawer-body').textContent = '读取失败：' + (e.message || e);
    }
  }
  function closeDrawer() {
    $('drawer').classList.remove('open');
    $('drawer').setAttribute('aria-hidden', 'true');
    if (!$('sidebar').classList.contains('open')) $('scrim').classList.remove('show');
  }
  function closeSidebar() {
    $('sidebar').classList.remove('open');
    if (!$('drawer').classList.contains('open')) $('scrim').classList.remove('show');
  }

  // ------------------------------------------------------------------ wiring
  function autoGrow() {
    const t = $('input');
    t.style.height = 'auto';
    t.style.height = Math.min(t.scrollHeight, 220) + 'px';
  }

  $('composer').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = $('input').value;
    if (!text.trim() || state.busy) return;
    $('input').value = '';
    autoGrow();
    ask(text.trim());
  });
  $('input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('composer').requestSubmit(); }
  });
  $('input').addEventListener('input', autoGrow);
  $('new-chat').onclick = () => { newChat(); closeSidebar(); };
  $('clear-history').onclick = () => {
    if (state.busy || !state.chats.length) return;
    if (!confirm('清空浏览器里保存的全部提问记录？（trace 文件不受影响）')) return;
    state.chats = [];
    save();
    newChat();
  };
  $('theme-toggle').onclick = () => {
    const dark = document.documentElement.classList.toggle('dark');
    try { localStorage.setItem('harness.theme', dark ? 'dark' : 'light'); } catch (e) { /* ignore */ }
  };
  $('open-sidebar').onclick = () => { $('sidebar').classList.add('open'); $('scrim').classList.add('show'); };
  $('close-sidebar').onclick = closeSidebar;
  $('scrim').onclick = () => { closeDrawer(); closeSidebar(); };
  $('drawer-close').onclick = closeDrawer;
  $('kb-file').accept = KB_ACCEPT;
  $('kb-upload').onclick = () => { if (!state.busy) $('kb-file').click(); };
  $('kb-file').onchange = () => { const files = Array.from($('kb-file').files || []); $('kb-file').value = ''; pickKbFiles(files); };
  $('kb-name').onsubmit = submitKbName;
  $('kb-cancel').onclick = () => { closeKbName(); kbStatus(''); };
  $('kb-name-input').onkeydown = (e) => { if (e.key === 'Escape') { closeKbName(); kbStatus(''); } };
  $('kb-select').onchange = () => { const name = $('kb-select').value; if (name !== state.kb.active) activateKb(name); };
  $('drawer-more').onclick = () => drawerDoc && drawerDoc.next != null && openDoc(drawerDoc.id, drawerDoc.next);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { closeDrawer(); closeSidebar(); } });
  $('thread').addEventListener('click', (e) => {
    const target = e.target.closest('[data-doc]');
    if (target) openDoc(target.dataset.doc, 0);
  });

  renderConditions();
  renderExamples();
  renderHistory();
  loadInfo();
  $('input').focus();
})();
