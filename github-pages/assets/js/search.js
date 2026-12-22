// Search over /search-index.json: titles, headings (with exact anchors),
// descriptions and each page's most characteristic words.
const { base, v } = window.SITE;
let index;
const load = () => (index ??= fetch(`${base}/search-index.json?v=${v}`).then((r) => r.json()));
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function field(text, term) {
  const i = text.indexOf(term);
  if (i < 0) return 0;
  const start = i === 0 || /[^a-z0-9]/.test(text[i - 1]);
  const end = i + term.length === text.length || /[^a-z0-9]/.test(text[i + term.length]);
  return start ? (end ? 1 : 0.75) : term.length > 3 ? 0.3 : 0;
}

function query(pages, q) {
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
  const phrase = terms.join(' ');
  const hits = [];
  for (const p of pages) {
    p.lt ??= p.t.toLowerCase();
    p.ld ??= p.d.toLowerCase();
    p.lh ??= p.h.map(([, h]) => h.toLowerCase());
    let score = 0;
    let best = null;
    let bestScore = 0;
    const ok = terms.every((t) => {
      const inTitle = field(p.lt, t) * 12;
      const inDesc = field(p.ld, t) * 4;
      const inWords = field(p.k, t) * 3;
      let inHead = 0;
      for (const h of p.lh) inHead = Math.max(inHead, field(h, t) * 6);
      score += inTitle + inDesc + inWords + inHead;
      return inTitle || inDesc || inWords || inHead;
    });
    if (!ok) continue;
    p.lh.forEach((h, i) => {
      const s = terms.reduce((a, t) => a + field(h, t), 0) + (h.includes(phrase) ? 1 : 0) - h.length / 400;
      if (s > bestScore) { bestScore = s; best = p.h[i]; }
    });
    if (p.lt.includes(phrase)) score += 10;
    if (p.lt.split(': ').pop() === phrase) score += 15;
    // Jump to a heading only when it says more than the title already does.
    const titleHit = terms.every((t) => field(p.lt, t) >= 0.75);
    hits.push({ p, score, head: !titleHit && bestScore >= terms.length * 0.7 ? best : null });
  }
  return hits.sort((a, b) => b.score - a.score);
}

const highlight = (text, terms) => {
  const safe = terms.map((t) => esc(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  return esc(text).replace(new RegExp(`(${safe.join('|')})(?![a-z]*;)`, 'gi'), '<mark>$1</mark>');
};

export async function attach(host, initial = '', limit = 60) {
  host.innerHTML = `<div class="search-field"><svg class="icon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 5 5"/></svg><input type="search" role="combobox" aria-expanded="true" aria-controls="search-list" aria-label="Search the notebook" autocomplete="off" spellcheck="false" placeholder="Search pages and headings"></div><p class="search-empty" role="status"></p><ul class="search-results" id="search-list" role="listbox"></ul>`;
  const input = host.querySelector('input');
  const list = host.querySelector('ul');
  const note = host.querySelector('.search-empty');
  input.value = initial;
  input.focus();
  let active = 0;
  const pages = await load();

  const select = (i) => {
    const rows = [...list.children];
    if (!rows.length) return;
    active = (i + rows.length) % rows.length;
    rows.forEach((r, k) => r.setAttribute('aria-selected', String(k === active)));
    input.setAttribute('aria-activedescendant', rows[active].id);
    rows[active].scrollIntoView({ block: 'nearest' });
  };
  const render = () => {
    const q = input.value.trim();
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    const hits = q ? query(pages, q) : [];
    list.innerHTML = hits.slice(0, limit).map(({ p, head }, i) => {
      const url = `${base}${p.u}${head ? `#${head[0]}` : ''}`;
      const sub = head ? highlight(head[1], terms) : highlight(p.d.length > 130 ? `${p.d.slice(0, 127)}...` : p.d, terms);
      return `<li role="option" id="sr-${i}"><a href="${esc(url)}" tabindex="-1"><small>${esc(p.s)}</small><b>${highlight(p.t, terms)}</b><span>${sub}</span></a></li>`;
    }).join('');
    note.hidden = hits.length > 0;
    note.textContent = q ? `Nothing matches "${q}". Try fewer or shorter words.` : `${pages.length} pages. Try "raft", "event horizon" or "kv cache".`;
    list.scrollTop = 0;
    select(0);
  };
  input.addEventListener('input', render);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); select(active + 1); }
    if (e.key === 'ArrowUp') { e.preventDefault(); select(active - 1); }
    if (e.key === 'Enter') list.children[active]?.querySelector('a').click();
  });
  render();
}

let dialog;
export function open() {
  if (dialog?.open) return;
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.className = 'search-dialog';
    dialog.setAttribute('aria-label', 'Search');
    dialog.addEventListener('click', (e) => { if (e.target === dialog || e.target.closest('a')) dialog.close(); });
    document.body.append(dialog);
  }
  dialog.showModal();
  attach(dialog, '', 14);
}
