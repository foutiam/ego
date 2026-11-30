/* Operator-marked behaviors on the continuous recording clock. */
'use strict';
(() => {
  const el = id => document.getElementById(id);
  const presets = [
    ['正常', 'normal', 'normal'], ['抓取', 'grasp', 'attempt'],
    ['搬运', 'carry', 'attempt'], ['放置', 'place', 'attempt'],
    ['物体交互', 'attempt', 'attempt'], ['空场参考', 'reference', 'reference'],
    ['掌姿参考', 'hand_identity', 'hand_identity'], ['同步参考', 'sync', 'sync']
  ];
  const drafts = [];
  let session = null, manifest = null, ready = false, busy = false, polling = false;
  let version = 0, drag = null, pastSignature = '', notice = '';

  function node(tag, text, className) {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (className) item.className = className;
    if (tag === 'button') item.type = 'button';
    return item;
  }
  const entries = () => manifest?.segments || [];
  const active = () => entries().find(row => row.id === manifest.active_id);
  const nameOf = row => row.label || row.key;
  const clock = t => Number.isFinite(t) ? t.toFixed(2) + ' s' : '—';
  function interval(row) {
    return clock(row.start_s) + ' – ' + (row.status === 'recording' ? '进行中' : clock(row.end_s));
  }
  function suggest(prefix) {
    const names = [...entries().map(nameOf), ...drafts.map(draft => draft.input.value.trim())];
    let next = 1;
    for (const name of names) {
      const match = /^(.*?)[\s_-]+(\d+)$/.exec(name);
      if (match && match[1].toLowerCase() === prefix.toLowerCase()) next = Math.max(next, Number(match[2]) + 1);
    }
    return prefix + ' ' + String(next).padStart(2, '0');
  }
  function saveDrafts() {
    if (!session) return;
    try {
      sessionStorage.setItem('behavior-drafts:' + session, JSON.stringify(drafts.map(d => [d.task, d.input.value])));
    } catch (_) { /* Drafts remain available in this tab. */ }
  }
  function follow(cell) {
    const track = el('behaviorTrack');
    const end = cell.getBoundingClientRect().right - track.getBoundingClientRect().right;
    if (end > 0) track.scrollLeft += end + 4;
  }
  function removeDraft(draft) {
    drafts.splice(drafts.indexOf(draft), 1);
    draft.cell.remove();
    saveDrafts();
  }
  function draggable(item, source) {
    item.draggable = true;
    item.addEventListener('dragstart', event => {
      drag = {source, session};
      event.dataTransfer.effectAllowed = 'move';
      event.dataTransfer.setData('text/plain', item.textContent);
    });
    item.addEventListener('dragend', () => { drag = null; el('behaviorDrop').classList.remove('over'); });
  }
  function addDraft(task, label, focus = false) {
    const cell = node('div', '', 'behavior-cell behavior-draft');
    const field = node('label', '待开始 · 段名');
    const input = node('input');
    input.maxLength = 64;
    input.placeholder = '输入行为 ID';
    input.value = label;
    field.append(input);
    const actions = node('div', '', 'toolbar');
    const start = node('button', '开始本段', 'small');
    const remove = node('button', '移除', 'small quiet');
    actions.append(start, remove);
    cell.append(field, actions);
    const draft = {task, input, start, remove, cell};
    drafts.push(draft);
    el('behaviorDrafts').append(cell);
    start.onclick = () => mark(draft);
    remove.onclick = () => { removeDraft(draft); render(); };
    input.oninput = () => { notice = ''; saveDrafts(); render(); };
    input.onkeydown = event => {
      if (event.key === 'Enter' && !event.isComposing && !event.repeat) {
        event.preventDefault();
        if (!start.disabled) mark(draft);
      }
    };
    draggable(cell, draft);
    render();
    follow(cell);
    if (focus) input.focus({preventScroll:true});
    return draft;
  }
  for (const preset of presets) {
    const button = node('button', '＋ ' + preset[0], 'small');
    button.title = '添加' + preset[0] + '分段';
    button.onclick = () => { addDraft(preset[2], suggest(preset[1])); saveDrafts(); };
    draggable(button, preset);
    el('behaviorPresets').append(button);
  }
  const custom = node('button', '＋ 自定义', 'small custom');
  custom.onclick = () => { addDraft('attempt', '', true); saveDrafts(); };
  el('behaviorPresets').append(custom);
  const drop = el('behaviorDrop');
  drop.ondragover = event => {
    if (drag && drag.session === session && session && ready && !busy) {
      event.preventDefault();
      drop.classList.add('over');
    }
  };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = event => {
    event.preventDefault();
    drop.classList.remove('over');
    if (!drag || drag.session !== session || !session || !ready || busy) return;
    const source = drag.source;
    drag = null;
    const draft = Array.isArray(source) ? addDraft(source[2], suggest(source[1])) : source;
    if (drafts.includes(draft)) mark(draft);
  };

  function render() {
    const rows = entries().filter(row => !row.deleted);
    const current = active();
    const blocked = !session || !ready || busy || recordStartPending || recordStopPending;
    const signature = JSON.stringify(rows.map(r => [r.id,r.status,r.label,r.start_s,r.end_s]));
    if (signature !== pastSignature) {
      pastSignature = signature;
      const cells = rows.map(row => {
        const running = row.status === 'recording';
        const cell = node('div', '', 'behavior-cell' + (running ? ' active' : ''));
        cell.append(node('strong', nameOf(row)), node('small', interval(row)));
        if (running) {
          const end = node('button', '结束本段', 'small');
          end.onclick = () => mark(null);
          cell.append(end);
        }
        return cell;
      });
      el('behaviorPast').replaceChildren(...cells);
      if (cells.length && current) follow(cells[cells.length - 1]);
    }
    const end = el('behaviorPast').querySelector('button');
    if (end) end.disabled = blocked;
    for (const draft of drafts) {
      draft.start.disabled = blocked || !draft.input.value.trim();
      draft.input.disabled = draft.remove.disabled = busy;
    }
    drop.hidden = !session;
    el('guidedProgress').textContent = rows.length ? '已结束 ' + rows.filter(r => r.status === 'recorded').length + ' 段' : '';
    const status = el('guidedStatus');
    status.classList.toggle('error', Boolean(notice));
    const text = notice || (current ? '当前行为 · ' + nameOf(current) :
      session ? (ready ? '录制中 · 等待开始段落' : '正在读取当前分段…') : drafts.length ? '录制开始后可标记段落' : '');
    if (status.textContent !== text) status.textContent = text;
  }
  function accept(result) {
    ready = Boolean(result.recording && result.session_id === session);
    manifest = ready ? result.manifest : null;
  }
  async function poll() {
    if (!session || polling || busy) return;
    const id = session, before = version;
    polling = true;
    try {
      const result = await api('/api/guided?id=' + encodeURIComponent(id));
      if (id === session && before === version) {
        if (!ready) notice = '';
        accept(result);
        render();
      }
    } catch (error) {
      if (id === session && before === version) { ready = false; notice = error.message; render(); }
    } finally {
      polling = false;
    }
  }
  async function mark(draft) {
    if (busy || !ready || !session || recordStopPending || recordStartPending) return;
    const id = session, current = active();
    const label = draft?.input.value.trim();
    if (draft && !label) { draft.input.focus(); return; }
    if (draft && entries().some(row => !row.deleted && nameOf(row) === label)) {
      notice = '本次录制已有这个行为 ID，请修改后再开始。';
      render(); draft.input.focus(); return;
    }
    if (!draft && !current) return;
    let request = {session_id:id};
    if (draft) {
      const previous = entries().filter(r => r.task_id === draft.task);
      Object.assign(request, {mode:'interaction', task_id:draft.task, number:1 + Math.max(0, ...previous.map(r => r.number)),
        label, previous_segment_id:current?.id});
    } else {
      request.segment_id = current.id;
    }
    version++;
    busy = true; notice = ''; render();
    try {
      const result = await post(draft ? '/api/guided/begin' : '/api/guided/end', request);
      if (session !== id) return;
      accept(result);
      if (draft && active()?.label === label) removeDraft(draft);
      else if (draft) notice = '当前段落已变更，请核对后再开始。';
    } catch (error) {
      if (id === session) { ready = false; notice = error.message; }
    } finally {
      busy = false;
      if (session === id) render();
      if (!ready) poll();
    }
  }
  function syncRecorder(id) {
    id = id || null;
    if (session !== id) {
      const previous = session;
      if (previous) {
        el('behaviorDrafts').replaceChildren(); drafts.length = 0;
        try { sessionStorage.removeItem('behavior-drafts:' + previous); } catch (_) {}
      }
      session = id; version++; manifest = null; ready = false; notice = '';
      if (id) {
        try {
          const saved = JSON.parse(sessionStorage.getItem('behavior-drafts:' + id) || '[]');
          if (!drafts.length && Array.isArray(saved)) {
            for (const item of saved) {
              if (Array.isArray(item) && item.length === 2 && item.every(v => typeof v === 'string')) addDraft(...item);
            }
          }
        } catch (_) {}
        saveDrafts();
        poll();
      }
    }
    render();
  }
  window.addEventListener('beforeunload', event => {
    if (session) { event.preventDefault(); event.returnValue = ''; }
  });

  let archiveId = null, archiveRows = [], selected = null, removed = null, archiveVersion = 0;
  function renderArchive() {
    const rows = archiveRows.filter(r => !r.deleted);
    el('behaviorArchive').hidden = !rows.length && !removed && !el('archiveStatus').textContent;
    el('behaviorArchiveTitle').textContent = '本次录制的行为分段 · ' + rows.length + ' 段';
    el('archiveUndo').hidden = !removed;
    el('archiveCells').replaceChildren(...rows.map(row => {
      const button = node('button', '', 'behavior-cell');
      button.setAttribute('aria-pressed', String(row.id === selected));
      button.append(node('strong', nameOf(row)), node('small', interval(row)));
      if (row.status === 'interrupted') button.append(node('small', '录制中断'));
      button.onclick = () => {
        selected = row.id;
        renderArchive();
        const index = reviewSegments.findIndex(item => item.guidedSegmentId === row.id);
        if (reviewSessionId === archiveId && !el('reviewContent').hidden && index >= 0) {
          el('reviewSegment').value = String(index);
          chooseReviewSegment();
        }
      };
      return button;
    }));
    const row = rows.find(r => r.id === selected && r.status === 'recorded');
    el('archiveEdit').hidden = !row;
    if (row) { el('archiveLabel').value = row.label || ''; el('archiveLabel').placeholder = row.key; el('archiveOutcome').value = row.operator_outcome || ''; }
  }
  async function openArchive(id) {
    const run = ++archiveVersion;
    if (archiveId !== id) {
      selected = removed = null;
      archiveRows = []; el('archiveStatus').textContent = ''; renderArchive();
    }
    archiveId = id;
    if (!id) return;
    try {
      const result = await api('/api/guided?id=' + encodeURIComponent(id));
      if (run !== archiveVersion) return;
      archiveRows = result.manifest?.segments || [];
      el('archiveStatus').textContent = ''; renderArchive();
    } catch (error) {
      if (run === archiveVersion) { el('archiveStatus').textContent = error.message; renderArchive(); }
    }
  }
  async function editArchive(action, rowId, data) {
    if (!rowId || !archiveId || archiveId !== selectedSessionId) return;
    const id = archiveId;
    const form = el('archiveEdit');
    if (form.dataset.saving) return;
    form.dataset.saving = 'true';
    try {
      await post('/api/guided/' + action, {session_id:id, segment_id:rowId, ...data});
      if (id !== archiveId || id !== selectedSessionId) return;
      if (action === 'select') {
        removed = data.deleted ? rowId : null;
        selected = data.deleted ? null : rowId;
      }
      await loadSessionDetail(id);
    } catch (error) {
      if (id === archiveId) el('archiveStatus').textContent = error.message;
    } finally { delete form.dataset.saving; }
  }
  el('archiveEdit').onsubmit = event => {
    event.preventDefault();
    editArchive('annotate', selected, {label:el('archiveLabel').value.trim(), outcome:el('archiveOutcome').value});
  };
  el('archiveRemove').onclick = () => editArchive('select', selected, {deleted:true});
  el('archiveUndo').onclick = () => editArchive('select', removed, {deleted:false});
  window.guidedCapture = {syncRecorder, openArchive};
  syncRecorder(state?.recording?.session_id);
  setInterval(poll, 1500);
})();
