(() => {
  'use strict';
  const grip = document.getElementById('sidebarResize');
  const layout = document.querySelector('.layout');
  if (!grip || !layout) return;
  const key = 'review-sidebar-width-v1';
  const minimum = 180;
  const defaultWidth = 260;
  let desired = defaultWidth;
  try {
    const saved = Number(localStorage.getItem(key));
    if (Number.isFinite(saved) && saved >= minimum && saved <= 600) desired = saved;
  } catch (_) {}
  let dragging = false;
  const maximum = () => Math.max(minimum, Math.min(600, window.innerWidth - 420));
  function render() {
    const width = Math.round(Math.max(minimum, Math.min(maximum(), desired)));
    layout.style.setProperty('--library-width', width + 'px');
    grip.setAttribute('aria-valuenow', String(width));
    grip.setAttribute('aria-valuemax', String(maximum()));
    return width;
  }
  function save() { try { localStorage.setItem(key, String(desired)); } catch (_) {} }
  function fromPointer(event) {
    const parent = grip.parentElement;
    const left = parent?.classList.contains('pipeline-graph-layout') ? parent.getBoundingClientRect().left : layout.getBoundingClientRect().left;
    desired = Math.max(minimum, Math.min(maximum(), event.clientX - left));
    render();
  }
  grip.addEventListener('pointerdown', event => {
    if (event.button !== 0 || window.innerWidth <= 760) return;
    dragging = true;
    grip.dataset.dragging = 'true';
    document.body.classList.add('sidebar-dragging');
    grip.setPointerCapture(event.pointerId);
    fromPointer(event);
    event.preventDefault();
  });
  grip.addEventListener('pointermove', event => { if (dragging) fromPointer(event); });
  function finish(event) {
    if (!dragging) return;
    dragging = false;
    delete grip.dataset.dragging;
    document.body.classList.remove('sidebar-dragging');
    if (grip.hasPointerCapture(event.pointerId)) grip.releasePointerCapture(event.pointerId);
    save();
  }
  grip.addEventListener('pointerup', finish);
  grip.addEventListener('pointercancel', finish);
  grip.addEventListener('keydown', event => {
    let width = render();
    if (event.key === 'ArrowLeft') width -= event.shiftKey ? 40 : 10;
    else if (event.key === 'ArrowRight') width += event.shiftKey ? 40 : 10;
    else if (event.key === 'Home') width = minimum;
    else if (event.key === 'End') width = maximum();
    else return;
    desired = Math.max(minimum, Math.min(maximum(), width));
    render(); save();
    event.preventDefault(); event.stopPropagation();
  });
  window.addEventListener('resize', render);
  render();
})();
