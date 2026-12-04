/* 打开 iPad 标定板 / 同步二维码页面 (2026-11-30): off by default; opened by hand (calibration cards, live QR panel) or
   automatically when the live recording view is shown. POST /api/phone-page/start starts (or
   reuses) the read-only QR listener on this computer's LAN address (ego_capture.phone_page; 8793 itself stays on
   127.0.0.1) and returns the page URL; each .phone-page box shows the URL, a QR code for the iPad / phone to scan, and
   the 标定板 / 同步二维码 mode links. Uses app.js api / post and the QRCode renderer (qr-renderer.js). */
(() => {
  'use strict';
  const boxes = [...document.querySelectorAll('.phone-page')];
  if (!boxes.length) return;

  function link(href, text) {
    const a = document.createElement('a');
    a.href = href; a.target = '_blank'; a.rel = 'noopener'; a.textContent = text;
    return a;
  }

  function render(state, message = '') {
    for (const box of boxes) {
      const out = box.querySelector('.phone-page-out');
      const status = box.querySelector('.phone-page-status');
      status.textContent = message;
      out.replaceChildren();
      out.hidden = !state?.url;
      if (!state?.url) continue;
      const row = document.createElement('p');
      row.className = 'phone-page-links';
      const url = document.createElement('code');
      url.className = 'phone-page-url';
      const tap = state.tapUrl || new URL('?mode=tap', state.url).href;
      const forTap = box.dataset.phoneMode === 'tap';
      const primary = forTap ? tap : state.boardUrl;
      url.textContent = forTap ? tap : state.url;
      row.append(url, ' · ', link(primary, forTap ? '点按校准' : '标定板模式'));
      if (!forTap) row.append(' · ', link(state.qrUrl, '同步二维码模式'), ' · ', link(tap, '点按校准'));
      const code = document.createElement('div');
      code.className = 'phone-page-qr';
      code.setAttribute('aria-label', forTap ? '用 iPad 扫码打开点按校准' : '用 iPad / 手机扫码打开标定板页面');
      code.style.cssText = 'background:#fff;padding:8px;display:inline-block;border-radius:6px';
      const hint = document.createElement('p');
      hint.className = 'muted';
      hint.textContent = forTap ? '用 iPad 扫码，保持和电脑在同一局域网。' : '用 iPad / 手机扫码，保持和电脑在同一局域网。';
      out.append(row, code, hint);
      if (window.QRCode) new window.QRCode(code, { text: primary, width: 164, height: 164, correctLevel: window.QRCode.CorrectLevel.M });
      else code.textContent = primary;
    }
  }

  let lastStateKey;
  let opening = false;

  function update(state) {
    const key = JSON.stringify([state?.url, state?.enabled, state?.error]);
    if (key === lastStateKey) return;
    lastStateKey = key;
    const message = state?.url ? '手机页面已就绪' : state?.enabled ? state.error || '等待局域网' : '';
    render(state, message);
    window.dispatchEvent(new CustomEvent('phone-page-ready', { detail: state }));
  }

  async function refresh() {
    if (opening || document.hidden) return;
    try {
      const state = await api('/api/phone-page');
      if (!opening) update(state);
    } catch { /* Keep the last address during a brief failure of the local service. */ }
  }

  async function open(button) {
    opening = true;
    lastStateKey = undefined;
    for (const b of document.querySelectorAll('.phone-page-open')) b.disabled = true;
    render(null, '正在打开…');
    try {
      update(await post('/api/phone-page/start', {}));
    } catch (error) {
      render(null, '打开失败：' + error.message);
    } finally {
      opening = false;
      for (const b of document.querySelectorAll('.phone-page-open')) b.disabled = false;
      button?.focus?.({ preventScroll: true });
    }
  }

  for (const button of document.querySelectorAll('.phone-page-open')) button.addEventListener('click', () => open(button));
  refresh();
  window.setInterval(refresh, 3000);
  document.addEventListener('visibilitychange', refresh);
  // Off by default (2026-11-30): opened by hand next to the calibration cards, and automatically when the live
  // recording view (#live, where #liveQrPanel is) is shown.
  const live = document.getElementById('live');
  let autoOpened = false;
  const onLive = () => { if (live && !live.hidden && !autoOpened) { autoOpened = true; open(null); } };
  if (live && window.MutationObserver) new MutationObserver(onLive).observe(live, { attributes: true, attributeFilter: ['hidden'] });
  onLive();
})();
