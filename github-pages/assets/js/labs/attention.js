// Scaled dot-product attention, softmax(Q Kᵀ / √d_k) V, on a sentence you type.
// Nothing here is trained. Each word gets a 24-number embedding made of readable
// features (part of speech, a word-identity code, a position code), and each head's
// W_Q, W_K, W_V are small matrices set by hand to do one job that real heads are
// known to do. Everything after that is the ordinary computation.
const DK = 8;
const DM = 24;
const F = { one: 0, noun: 1, animate: 2, verb: 3, pron: 4, adj: 5, func: 6, bos: 7 }; // 8-15 identity, 16-23 position
const FEATURES = ['noun', 'animate', 'verb', 'pronoun', 'adjective', 'function word'];
const THETA = [1.3, 0.7, 0.35, 0.15];
const words = (s) => new Set(s.split(' '));
const PRON = words('it he she they them him her this that who which itself himself herself i you we');
const FUNC = words("the a an on in of to and or because but so if then than with by for from at as was is are were be been not n't too very when while into over under his their its my your would could will did didn't has have had just");
const ANIM = words('cat cats dog dogs mouse mice animal animals man woman boy girl child children bird birds fox wolf horse teacher doctor student queen king nurse robot engineer people person friend alice bob anna tom');
const VERB = words('sat slept chased ate ran saw cross crossed fit read wrote liked likes loves loved jumped broke fell went bit barked sees chases eats runs sleeps walked gave took said knew thanked helped called met made opened closed barks');
const ADJ = words('old red big small tired hungry lazy quick brown warm cold hot fast slow happy sad green blue heavy empty broken full new young tall wet angry little large long short black white wide');

const zeros = (r, c) => Array.from({ length: r }, () => new Array(c).fill(0));
const matVec = (M, x) => M.map((row) => row.reduce((s, w, i) => s + w * x[i], 0));
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

function identity(word, rng) {
  let h = 2166136261;
  for (const ch of word) h = Math.imul(h ^ ch.codePointAt(0), 16777619);
  const r = rng(h);
  const v = Array.from({ length: 8 }, () => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r()));
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
}
function embed(word, pos, rng) {
  const x = new Array(DM).fill(0);
  const w = word.toLowerCase().replace(/[^\p{L}\p{N}']/gu, '');
  x[F.one] = 1;
  if (word === '<s>') x[F.bos] = 1;
  else if (PRON.has(w)) x[F.pron] = 1;
  else if (FUNC.has(w)) x[F.func] = 1;
  else if (ADJ.has(w)) x[F.adj] = 1;
  else if (VERB.has(w)) x[F.verb] = 1;
  else { x[F.noun] = 1; if (ANIM.has(w)) x[F.animate] = 1; }
  identity(w || word, rng).forEach((v, i) => { x[8 + i] = v; });
  THETA.forEach((t, i) => { x[16 + 2 * i] = Math.cos(t * pos); x[17 + 2 * i] = Math.sin(t * pos); });
  return x;
}
const G = 3.6; // gain: G²/√8 is about 4.6, a confident but not one-hot softmax
function heads() {
  const make = () => ({ Q: zeros(DK, DM), K: zeros(DK, DM) });
  const prev = make(), ref = make(), syn = make(), same = make();
  THETA.forEach((t, i) => { // query = position code rotated back by one step
    const a = 16 + 2 * i, r = 2 * i, g = 3;
    prev.K[r][a] = prev.K[r + 1][a + 1] = g;
    prev.Q[r][a] = prev.Q[r + 1][a + 1] = g * Math.cos(t);
    prev.Q[r][a + 1] = g * Math.sin(t); prev.Q[r + 1][a] = -g * Math.sin(t);
  });
  ref.Q[0][F.pron] = G; ref.K[0][F.noun] = 0.45 * G; ref.K[0][F.animate] = 0.55 * G;
  ref.Q[1][F.one] = G; ref.Q[1][F.pron] = -G; ref.K[1][F.bos] = G;
  syn.Q[0][F.verb] = G; syn.K[0][F.noun] = G;
  syn.Q[1][F.noun] = G; syn.K[1][F.adj] = G;
  syn.Q[2][F.one] = G; syn.Q[2][F.verb] = syn.Q[2][F.noun] = -0.6 * G; syn.K[2][F.bos] = G;
  for (let i = 0; i < 8; i++) { same.Q[i][8 + i] = same.K[i][8 + i] = 4.2; }
  return { ref, syn, prev, same };
}
const HEADS = heads();

export default function (lab) {
  const [left, right] = lab.row(2);
  const m = lab.canvas({ parent: left, aspect: 1, minHeight: 300, maxHeight: 430, label: 'Attention weights: one row per query token, one column per key token' });
  const d = lab.canvas({ parent: right, aspect: 1, minHeight: 370, maxHeight: 430, label: 'Keys, scores and weights for the selected query token' });

  const box = document.createElement('label');
  box.className = 'lab__ctl';
  box.style.cssText = 'flex:1 1 100%;max-width:none';
  box.innerHTML = '<span>Sentence (up to 12 words)</span><input type="text" maxlength="110" autocomplete="off" spellcheck="false">';
  const input = box.querySelector('input');
  input.value = 'The old cat slept on the red mat because it was tired';
  lab.controls.append(box);
  const head = lab.select({ label: 'Head', value: 'ref', options: [['ref', '1: pronoun looks for its noun'], ['syn', '2: verb to noun, noun to adjective'], ['prev', '3: previous token'], ['same', '4: same word']] });
  const causal = lab.toggle({ label: 'Causal mask', value: true });
  const scale = lab.toggle({ label: 'Divide by √d_k', value: true });
  const outW = lab.readout('Strongest link');
  const outV = lab.readout('Head output (features copied by W_V)');

  let toks, X, sel = 10;
  const parse = () => {
    toks = ['<s>', ...input.value.trim().split(/\s+/).filter(Boolean).slice(0, 12)];
    X = toks.map((w, i) => embed(w, i, lab.rng));
    sel = Math.min(sel, toks.length - 1);
  };
  input.addEventListener('input', () => { parse(); lab.redraw(); });
  parse();

  const geom = () => { const L = 78, T = 66, c = Math.min((m.w - L - 20) / toks.length, (m.h - T - 4) / toks.length); return { L, T, c }; };
  m.pointer({ onDown(x, y) { const { T, c } = geom(); const r = Math.floor((y - T) / c); if (r < 0 || r >= toks.length) return false; sel = r; return true; } });

  const cut = (w, n = 9) => (w.length > n ? `${w.slice(0, n - 1)}…` : w);
  lab.draw(() => {
    const c = lab.colors;
    const { Q, K } = HEADS[head.value];
    const q = X.map((x) => matVec(Q, x)), k = X.map((x) => matVec(K, x));
    const logits = q.map((qi, i) => k.map((kj, j) => (causal.value && j > i ? -Infinity : dot(qi, kj) / (scale.value ? Math.sqrt(DK) : 1))));
    const A = logits.map((row) => { const top = Math.max(...row); const e = row.map((s) => Math.exp(s - top)); const z = e.reduce((s, x) => s + x, 0); return e.map((x) => x / z); });

    let ctx = m.clear();
    const { L, T, c: s } = geom();
    toks.forEach((w, j) => {
      ctx.save(); ctx.translate(L + (j + 0.5) * s + 4, T - 6); ctx.rotate(-Math.PI / 3); m.text(cut(w), 0, 0, { color: c.ink2, size: 12.5 }); ctx.restore();
      m.text(cut(w), L - 8, T + (j + 0.5) * s, { align: 'right', base: 'middle', size: 13, weight: j === sel ? 700 : 400, color: j === sel ? c.accent : c.ink });
    });
    A.forEach((row, i) => row.forEach((a, j) => {
      const x = L + j * s, y = T + i * s;
      if (causal.value && j > i) { ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x + 4, y + s - 4); ctx.lineTo(x + s - 4, y + 4); ctx.stroke(); return; }
      ctx.fillStyle = lab.mix(c.surface, c.c1, a); ctx.fillRect(x + 1, y + 1, s - 2, s - 2);
    }));
    ctx.strokeStyle = c.accent; ctx.lineWidth = 2; ctx.strokeRect(L, T + sel * s, s * toks.length, s);

    ctx = d.clear();
    const rowH = Math.min((d.h - 74) / toks.length, 27), cell = Math.min(15, (d.w - 190) / DK), x0 = 78, xs = x0 + cell * DK + 46, xb = xs + 10;
    const colour = (v) => lab.mix(c.surface, v >= 0 ? c.c1 : c.c2, Math.min(Math.abs(v) / 4, 1));
    const cells = (v, y) => v.forEach((z, i) => { ctx.fillStyle = colour(z); ctx.fillRect(x0 + i * cell, y - cell / 2, cell - 1.5, cell - 1.5); });
    d.text('query', x0, 14, { color: c.ink2, size: 12.5 });
    d.text(cut(toks[sel]), x0 - 8, 32, { align: 'right', base: 'middle', weight: 700, color: c.accent });
    cells(q[sel], 32);
    d.text('keys', x0, 62, { color: c.ink2, size: 12.5 });
    d.text('score', xs, 62, { color: c.ink2, size: 12.5, align: 'right' });
    d.text('weight', xb, 62, { color: c.ink2, size: 12.5 });
    toks.forEach((w, j) => {
      const y = 74 + (j + 0.4) * rowH, off = causal.value && j > sel;
      d.text(cut(w), x0 - 8, y, { align: 'right', base: 'middle', color: off ? c.ink3 : c.ink });
      if (off) { d.text('masked', x0, y, { base: 'middle', color: c.ink3, size: 12.5 }); return; }
      cells(k[j], y);
      const v = logits[sel][j];
      d.text((Math.abs(v) < 0.005 ? 0 : v).toFixed(1).replace('-', '−'), xs, y, { align: 'right', base: 'middle' });
      const bw = A[sel][j] * (d.w - xb - 36);
      ctx.fillStyle = c.c1; ctx.fillRect(xb, y - 6, Math.max(bw, 1), 12);
      if (A[sel][j] >= 0.005) d.text(A[sel][j].toFixed(2), xb + bw + 5, y, { base: 'middle', size: 12.5, color: c.ink2 });
    });

    const best = A[sel].indexOf(Math.max(...A[sel]));
    outW(`${toks[sel]} → ${toks[best]} (${A[sel][best].toFixed(2)})`);
    const out = FEATURES.map((n, f) => [n, A[sel].reduce((t, a, j) => t + a * X[j][f + 1], 0)]).sort((a, b) => b[1] - a[1]).slice(0, 2);
    outV(out.map(([n, v]) => `${n} ${v.toFixed(2)}`).join(', '));
  });
}
