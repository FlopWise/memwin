// Only progressive enhancement: the page is complete without this file.
(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.documentElement.classList.add('js');
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const text = document.getElementById(b.dataset.copy).innerText;
    try { await navigator.clipboard.writeText(text); } catch (e) { return; }
    const old = b.textContent; b.textContent = 'copied';
    setTimeout(() => (b.textContent = old), reduced ? 0 : 1200);
  }));
})();
