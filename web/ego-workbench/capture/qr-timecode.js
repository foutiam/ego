(() => {
  'use strict';

  const TICK_MS = 40;
  const MAX_RTT_MS = 120;
  const MAX_AGE_MS = 6500;

  function displayId() {
    const bytes = new Uint8Array(4);
    if (window.crypto?.getRandomValues) window.crypto.getRandomValues(bytes);
    else for (let index = 0; index < bytes.length; index++) bytes[index] = Math.floor(Math.random() * 256);
    return Array.from(bytes, value => value.toString(16).padStart(2, '0')).join('');
  }

  function create({display, status, stamp, retry, onSync}) {
    const id = displayId();
    const code = new QRCode(display, {width:420, height:420, correctLevel:QRCode.CorrectLevel.M});
    let anchor = null;
    let issue = '';
    let lastTime = -1;
    let active = false;
    let generation = 0;
    let requestId = 0;
    let pending, syncTimer, drawTimer;

    function updateStatus(message, canRetry = false) {
      if (status.textContent !== message) status.textContent = message;
      if (retry) retry.hidden = !canRetry;
    }

    function measure() {
      return new Promise(resolve => {
        const request = new XMLHttpRequest();
        request.open('GET', './qr-clock?probe=' + id + '-' + ++requestId);
        request.timeout = 1600;
        const begin = performance.now();
        let headersAt = null;
        pending = request;
        request.onreadystatechange = () => {
          if (request.readyState === 2 && headersAt === null) headersAt = performance.now();
        };
        const finish = result => {
          if (pending === request) pending = null;
          resolve(result);
        };
        request.onload = () => {
          const end = headersAt ?? performance.now();
          if (request.status !== 200) {
            finish({issue:'采集时钟返回错误（HTTP ' + request.status + '）。'});
            return;
          }
          let hostMonoMs, tapsActive, tapPhase;
          try { ({hostMonoMs, tapsActive, tapPhase} = JSON.parse(request.responseText)); }
          catch { /* Report malformed or missing time from this endpoint. */ }
          if (!Number.isSafeInteger(hostMonoMs) || hostMonoMs <= 0) {
            finish({issue:'采集时钟返回的时间无效。'});
          } else if (end - begin > MAX_RTT_MS) {
            finish({issue:'手机与电脑之间延迟过高（' + Math.ceil(end - begin) +
              ' ms）。请保持同一 Wi-Fi，靠近接入点后重试。'});
          } else {
            finish({offset:hostMonoMs - (begin + end) / 2, rtt:end - begin, measured:end, tapsActive, tapPhase});
          }
        };
        request.onerror = () => finish({issue:'手机无法访问采集时钟。请确认与电脑连接到同一 Wi-Fi。'});
        request.ontimeout = () => finish({issue:'采集时钟响应超时。请确认与电脑连接到同一 Wi-Fi。'});
        request.onabort = () => finish(null);
        request.send();
      });
    }

    async function synchronize(token) {
      let best = null, recent = null;
      for (let index = 0; index < 3 && token === generation; index++) {
        const sample = await measure();
        if (token !== generation || !sample) return;
        if (sample.issue) {
          issue = sample.issue;
          continue;
        }
        recent = sample;
        if (onSync) onSync(sample.tapsActive, sample.tapPhase);
        if (!best || sample.rtt < best.rtt) best = sample;
        if (!anchor || performance.now() - anchor.measured > MAX_AGE_MS || sample.rtt <= anchor.rtt) {
          anchor = sample;
        }
        draw();
      }
      if (token !== generation) return;
      if (best) {
        anchor = best;
        issue = '';
      }
      const collecting = recent?.tapPhase === 'index' || recent?.tapPhase === 'other';
      syncTimer = setTimeout(() => synchronize(token), collecting ? 800 : anchor ? 2200 : 650);
    }

    function blank() {
      display.dataset.ready = 'false';
      if (stamp) stamp.textContent = '';
    }

    function draw() {
      const now = performance.now();
      if (document.hidden || !anchor || now - anchor.measured > MAX_AGE_MS) {
        blank();
        updateStatus(issue || '正在连接采集时钟…', Boolean(issue));
        return;
      }
      const time = Math.floor((now + anchor.offset) / TICK_MS) * TICK_MS;
      if (time <= lastTime) return;
      const payload = 'EGO1:' + id + ':' + time + ':' + Math.ceil(anchor.rtt);
      code.makeCode(payload);
      display.dataset.ready = 'true';
      if (stamp) stamp.textContent = payload;
      updateStatus(stamp ? '采集时钟已连接 · 网络往返 ' + anchor.rtt.toFixed(1) + ' ms' : '采集时钟已连接');
      lastTime = time;
    }

    function setActive(value) {
      if (active === value) return;
      active = value;
      const token = ++generation;
      clearTimeout(syncTimer);
      clearInterval(drawTimer);
      if (pending) pending.abort();
      anchor = null;
      issue = '';
      blank();
      if (active) {
        updateStatus('正在连接采集时钟…');
        void synchronize(token);
        drawTimer = setInterval(draw, TICK_MS);
      }
    }

    blank();
    if (retry) retry.addEventListener('click', () => {
      setActive(false);
      setActive(!document.hidden);
    });
    // 2026-12-01 tap sync: a finger tap on this page as host-monotonic time (same clock as the QR code), or null
    // while the clock is not connected / too old
    function tapTime(now) {
      if (!anchor || now - anchor.measured > MAX_AGE_MS) return null;
      return {hostMonoMs:Math.round((now + anchor.offset) * 1000) / 1000, rttMs:Math.round(anchor.rtt * 1000) / 1000};
    }
    return {setActive, tapTime, id};
  }

  function tapLogger(clock, target, board, note, receipt, boardNote) {
    const queue = [];
    let seq = 0, sending = false, busyUntil = 0, active = false, phase = null;
    let latestTap = 0, flash;
    const prompts = {
      index:'用食指点下就抬。',
      other:'换其他手指，轮流点这里。',
      review:'校准完成，请在电脑上保存。',
      retry:'这轮已结束，请在电脑上重试。'
    };

    function feedback(text, level) {
      if (receipt.textContent !== text) receipt.textContent = text;
      receipt.dataset.level = level;
    }

    function activity(value, nextPhase) {
      if (typeof value !== 'boolean') return;
      if (value && !active) feedback('', '');
      active = value;
      phase = nextPhase || null;
      target.setAttribute('aria-disabled', String(!active));
      const text = prompts[phase] || (active ? '点下就抬。' : '在电脑上开始校准');
      if (note.textContent !== text) note.textContent = text;
    }

    async function flush() {
      if (sending || !queue.length) return;
      const now = performance.now();
      while (queue.length && now - queue[0].queuedAt > 6000) {
        if (queue.shift().seq === latestTap) feedback('电脑未确认收到，请重试。', 'warning');
      }
      if (!queue.length) return;

      sending = true;
      const batch = queue.slice(0, 32);
      const taps = batch.map(({queuedAt, ...row}) => row);
      const includesLatest = () => batch.some(row => row.mode === 'tap' && row.seq === latestTap);
      const removeBatch = () => {
        const last = batch[batch.length - 1].seq;
        while (queue.length && queue[0].seq <= last) queue.shift();
      };
      const request = new AbortController();
      const timeout = setTimeout(() => request.abort(), 2200);
      try {
        const response = await fetch('./qr-touch', {method:'POST', signal:request.signal,
          headers:{'Content-Type':'application/json'}, body:JSON.stringify({taps, page:'qr-timecode', pageId:clock.id})});
        if (!response.ok) {
          if (response.status >= 500 || response.status === 408 || response.status === 429) {
            throw new Error('tap receiver temporarily unavailable');
          }
          removeBatch();
          if (includesLatest()) feedback('电脑未接受点按（HTTP ' + response.status + '）。', 'warning');
          return;
        }
        const result = await response.json();
        const accepted = result.stored === batch.length;
        removeBatch();
        if (includesLatest()) {
          feedback(accepted ? '电脑已收到' : '电脑已结束采集，请重新开始。', accepted ? 'ok' : 'warning');
        }
        if (boardNote && batch.some(row => row.mode === 'board')) {
          boardNote.textContent = accepted ? '点按已记录' : '等待电脑开始采集';
        }
      } catch {
        if (includesLatest()) feedback('电脑暂未确认，正在重试…', 'warning');
      } finally {
        clearTimeout(timeout);
        sending = false;
      }
    }

    function capture(event, mode) {
      if (event.isPrimary === false || (event.pointerType === 'mouse' && event.button !== 0)
          || (event.touches && event.touches.length !== 1)) return;
      const now = performance.now();
      if (now < busyUntil) return;
      busyUntil = now + 75;
      if (mode === 'tap') {
        target.dataset.pressed = 'true';
        clearTimeout(flash);
        flash = setTimeout(() => { target.dataset.pressed = 'false'; }, 200);
        if (!active) {
          feedback(prompts[phase] || '先在电脑点「开始校准」。', 'warning');
          return;
        }
      }
      const stamp = event.timeStamp > 1e12 ? event.timeStamp - performance.timeOrigin : event.timeStamp;
      const tap = clock.tapTime(Math.abs(now - stamp) < 1000 ? stamp : now);
      if (!tap) {
        const message = '等待采集电脑时钟，连接后再点。';
        if (mode === 'tap') feedback(message, 'warning');
        else boardNote.textContent = message;
        return;
      }
      const row = {...tap, seq:++seq, mode, phase, queuedAt:now};
      queue.push(row);
      if (queue.length > 32) queue.shift();
      if (mode === 'tap') {
        latestTap = row.seq;
        feedback('点按已触发，正在发送…', 'pending');
      }
      void flush();
    }

    const eventName = window.PointerEvent ? 'pointerdown' : 'touchstart';
    target.addEventListener(eventName, event => capture(event, 'tap'), {passive:true});
    target.addEventListener('click', event => {
      if (event.detail === 0) capture(event, 'tap');
    });
    board.addEventListener(eventName, event => capture(event, 'board'), {passive:true});
    setInterval(flush, 250);
    return activity;
  }

  window.EgoQrClock = {create};
  const display = document.getElementById('qr');
  if (display) {
    let tapActivity;
    const clock = create({display, status:document.getElementById('status'),
      stamp:document.getElementById('stamp'), retry:document.getElementById('retry'),
      onSync: (value, phase) => tapActivity?.(value, phase)});
    const screen = document.getElementById('phoneDisplay');
    const clockPanel = document.getElementById('clockPanel');
    const boardPanel = document.getElementById('boardPanel');
    const boardImage = document.getElementById('boardImage');
    const tapPanel = document.getElementById('tapPanel');
    document.getElementById('tapSwap').addEventListener('click', () => {
      screen.dataset.tapSide = screen.dataset.tapSide === 'left' ? 'right' : 'left';
    });
    const buttons = Array.from(document.querySelectorAll('[data-display-mode]'));
    let mode = 'qr';
    // the clock also runs in board mode (taps on the board are timed by it; 2026-12-01 tap sync)
    const update = () => clock.setActive(!document.hidden);
    tapActivity = tapLogger(clock, document.getElementById('tapTarget'), document.getElementById('boardArt'),
      document.getElementById('tapStatus'), document.getElementById('tapFeedback'),
      document.getElementById('tapNote'));
    for (const button of buttons) {
      button.addEventListener('click', () => {
        mode = button.dataset.displayMode;
        screen.dataset.mode = mode;
        clockPanel.hidden = mode === 'board';
        boardPanel.hidden = mode !== 'board' && mode !== 'both';
        tapPanel.hidden = mode !== 'tap';
        if (!boardPanel.hidden && !boardImage.hasAttribute('src')) {
          boardImage.src = location.pathname.startsWith('/ego-capture/') ? './api/exo/board.png' : './qr-board.png';
        }
        for (const choice of buttons) choice.setAttribute('aria-pressed', String(choice === button));
        update();
      });
    }
    boardImage?.addEventListener('error', () => {
      boardImage.removeAttribute('src');
      document.getElementById('boardNote').textContent = '标定板加载失败，请刷新页面或核对工作台提供的手机地址。';
    });
    document.addEventListener('visibilitychange', update);
    window.addEventListener('pageshow', update);
    // ?mode=board | qr | both opens that display mode directly (links from the capture page, 2026-11-30).
    const wanted = new URLSearchParams(location.search).get('mode');
    buttons.find(button => button.dataset.displayMode === wanted)?.click();
    update();
  }
})();

