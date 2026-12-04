/* Capture sessions and their handoff to the Ego workflow. */
(function (global) {
  'use strict';

  const captureURL = new URL('/ego-capture/?layout=workspace', location.href);
  let loading;
  let mounted;

  function create(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  async function fetchCatalog() {
    const response = await fetch('/api/recordings', { cache: 'no-store' });
    if (!response.ok) throw Error('录制目录读取失败（' + response.status + '）');
    return response.json();
  }

  async function discover() {
    if (loading) return loading;
    loading = fetchCatalog();
    try {
      return await loading;
    } finally {
      loading = null;
    }
  }

  function fitCaptureFrame(frame) {
    let observer;
    frame.addEventListener('load', () => {
      observer?.disconnect();
      const document = frame.contentDocument;
      const content = document?.body;
      if (!content) return;
      function resize() {
        const height = Math.ceil(content.getBoundingClientRect().height) + (frame.offsetHeight - frame.clientHeight);
        if (height > 0 && frame.clientWidth > 0) {
          frame.style.height = height + 'px';
        }
      }
      resize();
      if (typeof ResizeObserver !== 'undefined') {
        observer = new ResizeObserver(resize);
        observer.observe(content);
      }
    });
  }

  function render(parent) {
    if (mounted?.parentElement === parent) return mounted;

    const section = create('section', null, 'ego-capture-workspace');
    section.setAttribute('aria-labelledby', 'egoCaptureTitle');

    const heading = create('header', null, 'ego-capture-heading');
    const title = create('h2', '采集与处理');
    title.id = 'egoCaptureTitle';
    const intro = create('div', null, 'ego-capture-intro');
    intro.append(title);
    heading.append(intro);

    const layout = create('div', null, 'ego-capture-layout');
    const frame = create('iframe', null, 'ego-capture-screen');
    frame.title = '采集与处理 · 设备、录制、复核、整理与交接';
    fitCaptureFrame(frame);
    const params = new URLSearchParams(location.search);
    const session = params.get('captureSession');
    if (session && params.get('contactReview') === '1') {
      captureURL.searchParams.set('session', session);
      captureURL.searchParams.set('contactReview', '1');
    }
    frame.src = captureURL.href;
    const feedback = create('div', null, 'ego-capture-feedback');
    feedback.setAttribute('role', 'status');
    feedback.hidden = true;
    let feedbackTimer;

    layout.append(frame);
    section.append(heading, layout, feedback);
    parent.appendChild(section);
    mounted = section;

    global.addEventListener('message', async event => {
      if (event.origin !== location.origin || event.source !== frame.contentWindow) return;
      if (event.data?.type === 'ego-capture-feedback' && typeof event.data.message === 'string') {
        feedback.textContent = event.data.message;
        feedback.hidden = false;
        clearTimeout(feedbackTimer);
        feedbackTimer = setTimeout(() => { feedback.hidden = true; }, 4000);
        return;
      }
      if (event.data?.type === 'ego-capture-session-updated') {
        await global.REVIEW_UI?.refreshPreparedCatalog?.().catch(() => {});
      }
      if (event.data?.type === 'ego-capture-open-workflow') {
        const {sessionId, clip} = event.data;
        const id = /^[a-z0-9_-]{1,96}$/i;
        if (typeof sessionId !== 'string' || typeof clip !== 'string' || !id.test(sessionId) || !id.test(clip)) return;
        try {
          await global.EgoWorkspace?.openRecording(sessionId, clip);
        } catch (error) {
          frame.contentWindow.postMessage({type:'ego-capture-workflow-error', sessionId, clip, message:error.message}, location.origin);
        }
      }
    });

    return section;
  }

  global.EgoRecordingLibrary = { render, discover };
})(window);


/* Keep the recording interface mounted when moving between the two views. */
(function (global) {
  'use strict';

  const capture = document.getElementById('captureWorkspace');
  const workflow = document.getElementById('workflowWorkspace');
  if (!capture || !workflow) return;

  const captureLink = document.getElementById('workbenchCaptureLink');
  const workflowLink = document.getElementById('workbenchWorkflowLink');
  const recordingSelect = document.getElementById('workflowRecording');
  const recordingStatus = document.getElementById('workflowRecordingStatus');
  const review = global.REVIEW_UI;
  let recordings = [];
  let captureMounted = false;
  let fitWorkflowWhenShown = document.body.dataset.workspace === 'capture';

  function refreshRecordingPicker() {
    const listed = review?.getPreparedRecordings?.() || [];
    if(JSON.stringify(listed)!==JSON.stringify(recordings)){
      recordings = listed;
      fillRecordingPicker();
    }
    const current = review?.getPreparedRecordingId?.();
    if (current) recordingSelect.value = current;
    const selected = recordings.find(row => row.sessionId === current);
    recordingSelect.title = selected?.sessionId || '';
    recordingStatus.textContent = selected?.clipCount ? '' : selected
      ? '该录制没有已对齐片段。' : '请选择录制来源。';
  }

  function fillRecordingPicker(){
  recordingSelect.replaceChildren();
  recordingSelect.disabled=false;
  const labels = new Map();
  for (const recording of recordings) {
    const label = recording.label || recording.sessionId;
    labels.set(label, (labels.get(label) || 0) + 1);
  }
  for (const recording of recordings) {
    const option = document.createElement('option');
    option.value = recording.sessionId;
    const label = recording.label || recording.sessionId;
    const name = labels.get(label) > 1 ? label + ' · ' + recording.sessionId : label;
    option.textContent = recording.clipCount ? name : name + ' · 无片段';
    option.title = recording.sessionId;
    recordingSelect.appendChild(option);
  }
  if (!recordings.length) {
    const option = document.createElement('option');
    option.textContent = '暂无已准备片段';
    recordingSelect.appendChild(option);
    recordingSelect.disabled = true;
  }
  }
  fillRecordingPicker();
  refreshRecordingPicker();
  global.addEventListener('review-clip-changing', refreshRecordingPicker);
  global.addEventListener('review-catalog-updated', refreshRecordingPicker);

  function workspaceURL(showCapture) {
    const address = new URL(location.href);
    if (showCapture) address.searchParams.set('view', 'capture');
    else address.searchParams.delete('view');
    return address;
  }

  function showCurrentWorkspace() {
    const showCapture = new URL(location.href).searchParams.get('view') === 'capture';
    document.body.dataset.workspace = showCapture ? 'capture' : 'workflow';
    capture.hidden = !showCapture;
    workflow.hidden = showCapture;
    for (const [link, active] of [[captureLink, showCapture], [workflowLink, !showCapture]]) {
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    captureLink.href = workspaceURL(true).href;
    workflowLink.href = workspaceURL(false).href;
    global.dispatchEvent(new Event('ego-workspace-changed'));

    if (showCapture) {
      review?.pausePlayback?.();
      if (!captureMounted) {
        global.EgoRecordingLibrary.render(capture);
        captureMounted = true;
      }
    } else if (fitWorkflowWhenShown) {
      fitWorkflowWhenShown = false;
      requestAnimationFrame(() => global.EGO_PIPELINE_UI?.fit?.());
    }
  }

  function navigate(showCapture) {
    const destination = workspaceURL(showCapture);
    if (destination.href !== location.href) history.pushState(null, '', destination.href);
    showCurrentWorkspace();
  }

  for (const [link, targetCapture] of [[captureLink, true], [workflowLink, false]]) {
    link.addEventListener('click', event => {
      if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigate(targetCapture);
      window.scrollTo(0, 0);
    });
  }

  recordingSelect.addEventListener('change', async () => {
    const chosen = recordings.find(row => row.sessionId === recordingSelect.value);
    if (chosen && !chosen.clipCount) {
      recordingStatus.textContent = '该录制还没有已对齐的片段，请先在「采集与处理」中登记并对齐片段。';
      const current = review?.getPreparedRecordingId?.();
      if (current) recordingSelect.value = current;
      return;
    }
    await review?.selectPreparedRecording?.(recordingSelect.value);
    refreshRecordingPicker();
  });

  global.EgoWorkspace = {
    preparedClipCount(sessionId) {
      return recordings.find(row => row.sessionId === sessionId)?.clipCount || 0;
    },
    async openRecording(sessionId, clip) {
      await review?.refreshPreparedCatalog?.();
      refreshRecordingPicker();
      if (!recordings.some(row => row.sessionId === sessionId)
          || (clip && !review.getPreparedClipIds(sessionId).includes(clip))) {
        throw Error('工作流目录中找不到该录制的所选片段。');
      }
      navigate(false);
      global.EGO_PIPELINE_UI?.setStage?.('input');
      window.scrollTo(0, 0);
      await review?.selectPreparedRecording?.(sessionId, clip);
      refreshRecordingPicker();
    },
  };
  global.addEventListener('popstate', showCurrentWorkspace);
  showCurrentWorkspace();
})(window);
