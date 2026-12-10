(() => {
  const header = document.querySelector('.solpi-header');
  const links = Array.from(document.querySelectorAll('.solpi-header .site-nav a[href^="#"]'));
  const targets = links.map(a => document.getElementById(a.getAttribute('href').slice(1)));
  let pending = false;
  function mark() {
    pending = false;
    const line = (header ? header.offsetHeight : 0) + 40;
    let current = -1;
    targets.forEach((t, i) => { if (t && t.getBoundingClientRect().top <= line) current = i; });
    links.forEach((a, i) => {
      if (i === current) a.setAttribute('aria-current', 'true');
      else a.removeAttribute('aria-current');
    });
    const active = links[current];
    const nav = active && active.parentElement;
    if (nav && nav.scrollWidth > nav.clientWidth) {
      const left = active.offsetLeft - nav.offsetLeft;
      if (left < nav.scrollLeft || left + active.offsetWidth > nav.scrollLeft + nav.clientWidth) {
        nav.scrollTo({ left: Math.max(0, left - 20) });
      }
    }
  }
  if (links.length) {
    window.addEventListener('scroll', () => { if (!pending) { pending = true; requestAnimationFrame(mark); } }, { passive: true });
    window.addEventListener('resize', mark);
    mark();
  }

  function reveal(id) {
    const target = id && document.getElementById(id);
    const row = target && target.closest('details.solpi-appendix');
    if (row && !row.open) { row.open = true; return target; }
    return null;
  }
  document.addEventListener('click', event => {
    const a = event.target.closest && event.target.closest('a[href^="#"]');
    if (!a) return;
    const id = decodeURIComponent(a.getAttribute('href').slice(1));
    const target = reveal(id);
    if (target && location.hash === '#' + id) { event.preventDefault(); target.scrollIntoView(); }
  });
  if (location.hash) reveal(decodeURIComponent(location.hash.slice(1)));

  const lone = [...document.querySelectorAll('.story figure.movie .frame')]
    .filter(f => f.querySelector('video') && !f.querySelector(':scope > .zoom-hit'));
  if (lone.length && window.HTMLDialogElement) {
    const dialog = document.createElement('dialog');
    dialog.className = 'frame-zoom';
    dialog.setAttribute('aria-label', 'Enlarged video');
    const close = document.createElement('button');
    close.type = 'button'; close.className = 'frame-zoom-close'; close.setAttribute('aria-label', 'Close'); close.textContent = '\u00d7';
    dialog.append(close);
    document.body.append(dialog);
    let current = null, holder = null;
    const open = frame => {
      const box = frame.getBoundingClientRect();
      holder = document.createElement('div');
      holder.className = 'frame-zoom-holder';
      holder.style.height = box.height + 'px';
      frame.replaceWith(holder);
      frame.classList.add('is-zoomed');
      frame.style.width = `min(96vw, calc(90vh * ${(box.width / box.height).toFixed(4)}))`;
      dialog.append(frame);
      current = frame;
      dialog.showModal();
    };
    dialog.addEventListener('close', () => {
      if (!current) return;
      current.classList.remove('is-zoomed');
      current.style.width = '';
      holder.replaceWith(current);
      current.querySelector('.solpi-zoom-corner')?.focus({ preventScroll: true });
      current = holder = null;
    });
    close.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
    for (const frame of lone) {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'solpi-zoom-corner'; b.setAttribute('aria-label', 'Enlarge video');
      b.innerHTML = '<svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" ' +
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5L9 7M2.5 13.5L7 9"/></svg>';
      b.addEventListener('click', event => { event.stopPropagation(); open(frame); });
      frame.append(b);
    }
  }
})();
