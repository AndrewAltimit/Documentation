// Site behaviour. Everything here enhances pages that already work without it.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const root = document.documentElement;
const { base, v, math } = window.SITE;
const asset = (path) => `${base}${path}?v=${v}`;

/* ---------- Theme ---------- */
function setTheme(theme) {
  root.dataset.theme = theme;
  dispatchEvent(new CustomEvent('themechange', { detail: theme }));
}
$('[data-action="theme"]')?.addEventListener('click', () => {
  const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('theme', next); } catch { /* private mode */ }
  setTheme(next);
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
  let saved = null;
  try { saved = localStorage.getItem('theme'); } catch { /* private mode */ }
  if (!saved) setTheme(e.matches ? 'dark' : 'light');
});

/* ---------- Mobile navigation ---------- */
const menuBtn = $('[data-action="menu"]');
function toggleMenu(open) {
  document.body.classList.toggle('menu-open', open);
  menuBtn?.setAttribute('aria-expanded', String(open));
  if (open) $('.sidebar a')?.focus();
}
if ($('.sidebar')) {
  menuBtn?.addEventListener('click', () => toggleMenu(!document.body.classList.contains('menu-open')));
  $('.scrim')?.addEventListener('click', () => toggleMenu(false));
  addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && document.body.classList.contains('menu-open')) { toggleMenu(false); menuBtn.focus(); }
  });
  const here = $('.sidebar [aria-current="page"]');
  if (here) $('.sidebar').scrollTop = here.offsetTop - innerHeight / 2.5;
} else if (menuBtn) {
  menuBtn.addEventListener('click', () => { location.href = `${base}/docs/index.html`; });
}

/* ---------- Prose: headings, contents list, code, tables ---------- */
const prose = $('.prose');
if (prose) {
  const heads = $$('h2[id], h3[id]', prose).filter((h) => !h.closest('.lab, .section-map'));
  const label = (h) => h.textContent.trim();
  const item = (h) => {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = `#${h.id}`;
    a.textContent = label(h);
    if (h.tagName === 'H3') a.className = 'is-h3';
    li.append(a);
    return li;
  };

  if (heads.length >= 3) {
    const toc = $('.toc');
    const title = document.createElement('p');
    title.textContent = 'On this page';
    const ul = document.createElement('ul');
    const items = heads.map(item);
    ul.append(...items);
    toc.append(title, ul);
    toc.hidden = false;

    // Highlight the last heading above the fold line; open only its h2 group.
    const groups = [];
    let g = -1;
    heads.forEach((h, i) => { if (h.tagName === 'H2') g += 1; groups[i] = g; });
    let current = -1;
    const spy = () => {
      let i = heads.findIndex((h) => h.getBoundingClientRect().top > 130) - 1;
      if (i === -2) i = heads.length - 1;
      if (innerHeight + scrollY >= root.scrollHeight - 4) i = heads.length - 1;
      i = Math.max(i, 0);
      if (i === current) return;
      current = i;
      items.forEach((li, k) => {
        li.classList.toggle('is-open', groups[k] === groups[i]);
        li.firstChild.classList.toggle('is-active', k === i);
      });
      const a = items[i].firstChild;
      if (a.offsetTop < toc.scrollTop + 40 || a.offsetTop > toc.scrollTop + toc.clientHeight - 80) {
        toc.scrollTop = a.offsetTop - toc.clientHeight / 2;
      }
    };
    let queued = false;
    addEventListener('scroll', () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; spy(); });
    }, { passive: true });
    spy();

    const inline = document.createElement('details');
    inline.className = 'toc-inline';
    inline.innerHTML = '<summary>On this page</summary>';
    const ul2 = document.createElement('ul');
    ul2.append(...heads.filter((h) => h.tagName === 'H2').map(item));
    inline.append(ul2);
    prose.before(inline);
  }

  $$('h2[id], h3[id], h4[id]', prose).forEach((h) => {
    const a = document.createElement('a');
    a.className = 'anchor';
    a.href = `#${h.id}`;
    a.textContent = '#';
    a.setAttribute('aria-label', `Link to "${label(h)}"`);
    h.append(a);
  });

  $$('table', prose).forEach((t) => {
    if (t.closest('.tablewrap, .lab') || t.classList.contains('rouge-table')) return;
    const wrap = document.createElement('div');
    wrap.className = 'tablewrap';
    wrap.tabIndex = 0;
    wrap.setAttribute('role', 'region');
    wrap.setAttribute('aria-label', 'Table');
    t.replaceWith(wrap);
    wrap.append(t);
  });
}

/* ---------- Mermaid, drawn in the page's own colours ---------- */
const diagrams = $$('div.language-mermaid, pre > code.language-mermaid').map((node) => {
  const source = (node.matches('code') ? node : $('code', node)).textContent.trim();
  const holder = document.createElement('div');
  holder.className = 'mermaid';
  holder.textContent = source;
  (node.matches('code') ? node.parentNode : node).replaceWith(holder);
  return { holder, source };
});
async function drawDiagrams() {
  const { default: mermaid } = await import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs');
  const css = getComputedStyle(document.body);
  const c = (name) => css.getPropertyValue(name).trim();
  const dark = root.dataset.theme === 'dark';
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: 'base',
    fontFamily: '"Source Sans 3 Variable", "Segoe UI", sans-serif',
    flowchart: { curve: 'basis', padding: 14 },
    themeVariables: {
      darkMode: dark, background: c('--bg'), fontSize: '15px',
      primaryColor: c('--surface'), primaryTextColor: c('--ink'), primaryBorderColor: c('--line-2'),
      secondaryColor: c('--surface'), tertiaryColor: c('--bg'), tertiaryBorderColor: c('--line-2'), tertiaryTextColor: c('--ink'),
      lineColor: c('--ink-2'), textColor: c('--ink'), titleColor: c('--ink'), edgeLabelBackground: c('--bg'),
      clusterBkg: c('--bg'), clusterBorder: c('--line-2'),
      noteBkgColor: c('--mark'), noteTextColor: c('--ink'), noteBorderColor: c('--line-2'),
      actorBkg: c('--surface'), actorBorder: c('--accent'), actorTextColor: c('--ink'), actorLineColor: c('--line-2'),
      signalColor: c('--ink-2'), signalTextColor: c('--ink'), labelBoxBkgColor: c('--surface'), labelTextColor: c('--ink'), loopTextColor: c('--ink'),
      activationBkgColor: c('--line'), sequenceNumberColor: c('--bg'),
      pie1: c('--c1'), pie2: c('--c2'), pie3: c('--c3'), pie4: c('--c4'), pie5: c('--c5'), pie6: c('--c6'), pie7: c('--c7'), pie8: c('--c8'),
      git0: c('--c1'), git1: c('--c2'), git2: c('--c3'), git3: c('--c4'), git4: c('--c5'), git5: c('--c6'), git6: c('--c7'), git7: c('--c8'),
      cScale0: c('--surface'), cScale1: c('--surface'), cScale2: c('--surface'), cScale3: c('--surface'),
    },
  });
  await document.fonts?.ready;
  for (const { holder, source } of diagrams) {
    holder.removeAttribute('data-processed');
    holder.textContent = source;
    try {
      await mermaid.run({ nodes: [holder] });
      const drawn = $('svg', holder);
      drawn?.style.setProperty('--vb', drawn.viewBox.baseVal.width);
    } catch (e) { console.error('mermaid:', source.slice(0, 80), e.message); }
  }
}
if (diagrams.length) {
  drawDiagrams();
  addEventListener('themechange', drawDiagrams);
}

/* ---------- Copy buttons ---------- */
$$('.prose pre').forEach((pre) => {
  const box = document.createElement('div');
  box.className = 'codebox';
  pre.replaceWith(box);
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'copy';
  btn.textContent = 'Copy';
  btn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(pre.innerText.replace(/\n$/, '')); btn.textContent = 'Copied'; } catch { btn.textContent = 'Press Ctrl+C'; }
    setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
  });
  box.append(btn, pre);
});

/* ---------- Math ---------- */
if (math) {
  window.MathJax = {
    tex: { inlineMath: [['\\(', '\\)']], displayMath: [['$$', '$$'], ['\\[', '\\]']], processEscapes: true, processEnvironments: true },
    options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'svg'], ignoreHtmlClass: 'nomath|lab__view' },
    svg: { fontCache: 'global' },
  };
  const s = document.createElement('script');
  s.src = 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js';
  s.async = true;
  // Inline formulas wider than the column get their own scrolling line.
  s.onload = () => window.MathJax.startup.promise.then(() => {
    $$('mjx-container:not([display])').forEach((m) => {
      const box = m.closest('p, li, dd, figcaption, blockquote') || m.parentElement;
      if (!m.closest('.tablewrap') && m.getBoundingClientRect().width > box.clientWidth) m.classList.add('is-wide');
    });
  });
  document.head.append(s);
}

/* ---------- Labs: loaded as they approach the viewport ---------- */
const labs = $$('[data-lab]');
if (labs.length) {
  const io = new IntersectionObserver((entries) => entries.forEach(async (e) => {
    if (!e.isIntersecting) return;
    io.unobserve(e.target);
    const id = e.target.dataset.lab;
    try {
      const [{ mount }, mod] = await Promise.all([import(asset('/assets/js/lab-kit.js')), import(asset(`/assets/js/labs/${id}.js`))]);
      mount(e.target, mod.default);
    } catch (err) {
      console.error(`lab ${id}:`, err);
      const w = $('.lab__wait', e.target);
      if (w) w.textContent = 'This interactive figure failed to load.';
    }
  }), { rootMargin: '500px' });
  labs.forEach((l) => io.observe(l));
}

/* ---------- Search ---------- */
const searchBtn = $('[data-action="search"]');
const loadSearch = () => import(asset('/assets/js/search.js'));
searchBtn?.addEventListener('click', (e) => {
  if (e.ctrlKey || e.metaKey) return;
  e.preventDefault();
  loadSearch().then((m) => m.open());
});
addEventListener('keydown', (e) => {
  const typing = e.target.closest?.('input, textarea, select, [contenteditable]');
  if ((e.key === 'k' && (e.ctrlKey || e.metaKey)) || (e.key === '/' && !typing)) {
    e.preventDefault();
    loadSearch().then((m) => m.open());
  }
});
const searchPage = $('[data-search-page]');
if (searchPage) loadSearch().then((m) => m.attach(searchPage, new URLSearchParams(location.search).get('q') || ''));

// Phones: figures keep readable labels and scroll sideways instead of shrinking.
$$('.fig > svg[viewBox]').forEach((v) => v.style.setProperty('--vb', v.viewBox.baseVal.width));
