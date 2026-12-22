// Hierarchical Navigable Small World search over 2D points, following Malkov & Yashunin
// (2016): exponentially distributed levels, beam search per layer (their Algorithm 2) and
// either nearest-neighbour or diversity-heuristic link selection (Algorithms 3 and 4).
// Every distance evaluation is counted, so the readouts are measurements, not estimates.
const N = 600, K = 5, EFC = 40;

function makePoints(rng) {
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const centres = [[0.2, 0.27, 0.075], [0.5, 0.2, 0.06], [0.8, 0.3, 0.075], [0.33, 0.72, 0.085], [0.68, 0.75, 0.075], [0.9, 0.8, 0.04]];
  const pts = [];
  while (pts.length < N) {
    const c = centres[Math.floor(rng() * centres.length)];
    const p = rng() < 0.12 ? [rng(), rng()] : [c[0] + c[2] * gauss(), c[1] + 1.4 * c[2] * gauss()];
    if (p[0] > 0.015 && p[0] < 0.985 && p[1] > 0.02 && p[1] < 0.98) pts.push(p);
  }
  return pts;
}

function searchLayer(ix, q, entry, ef, layer, log) {
  const D = (i) => { log.evals++; return Math.hypot((ix.pts[i][0] - q[0]) * 2, ix.pts[i][1] - q[1]); };
  const seen = new Set(entry.map((e) => e.i));
  const open = [...entry], best = [...entry].sort((a, b) => a.d - b.d);
  while (open.length) {
    let m = 0;
    for (let j = 1; j < open.length; j++) if (open[j].d < open[m].d) m = j;
    const c = open.splice(m, 1)[0];
    if (best.length >= ef && c.d > best[best.length - 1].d) break;
    const scored = [];
    for (const i of ix.links[layer][c.i] || []) {
      if (seen.has(i)) continue;
      seen.add(i);
      const e = { i, d: D(i) };
      scored.push(i);
      if (best.length < ef || e.d < best[best.length - 1].d) {
        open.push(e);
        let at = best.length;
        while (at && best[at - 1].d > e.d) at--;
        best.splice(at, 0, e);
        if (best.length > ef) best.pop();
      }
    }
    log.steps?.push({ at: c.i, layer, scored, best: best.slice(0, K).map((b) => b.i) });
  }
  return best;
}

function build(pts, M, diverse) {
  const rng = (() => { let a = 7; return () => { a = (a * 48271) % 2147483647; return a / 2147483647; }; })();
  const ix = { pts, links: [], top: 0, entry: 0 };
  const dist = (a, b) => Math.hypot((pts[a][0] - pts[b][0]) * 2, pts[a][1] - pts[b][1]);
  const choose = (cand, m) => {
    if (!diverse) return cand.slice(0, m).map((c) => c.i);
    const out = [];
    for (const c of cand) { if (out.length === m) break; if (out.every((o) => dist(c.i, o) > c.d)) out.push(c.i); }
    return out;
  };
  const log = { evals: 0 };
  pts.forEach((p, i) => {
    const level = Math.min(5, Math.floor(-Math.log(rng()) / Math.log(Math.max(M, 3))));
    while (ix.links.length <= level) ix.links.push({});
    for (let l = 0; l <= level; l++) ix.links[l][i] = [];
    if (!i) { ix.top = level; return; }
    let ep = [{ i: ix.entry, d: dist(i, ix.entry) }];
    for (let l = ix.top; l > level; l--) ep = searchLayer(ix, p, [ep[0]], 1, l, log);
    for (let l = Math.min(level, ix.top); l >= 0; l--) {
      ep = searchLayer(ix, p, ep, EFC, l, log);
      const cap = l ? M : 2 * M;
      for (const j of choose(ep, M)) {
        ix.links[l][i].push(j);
        const back = ix.links[l][j];
        back.push(i);
        if (back.length > cap) ix.links[l][j] = choose(back.map((x) => ({ i: x, d: dist(j, x) })).sort((a, b) => a.d - b.d), cap);
      }
    }
    if (level > ix.top) { ix.top = level; ix.entry = i; }
  });
  return ix;
}

function search(ix, q, ef, steps) {
  const e = ix.pts[ix.entry];
  const log = { evals: 1, steps };
  let ep = [{ i: ix.entry, d: Math.hypot((e[0] - q[0]) * 2, e[1] - q[1]) }];
  for (let l = ix.top; l > 0; l--) ep = searchLayer(ix, q, [ep[0]], 1, l, log);
  ep = searchLayer(ix, q, [ep[0]], ef, 0, log);
  return { ids: ep.slice(0, K).map((x) => x.i), evals: log.evals };
}
const exact = (pts, q) => pts.map((p, i) => ({ i, d: Math.hypot((p[0] - q[0]) * 2, p[1] - q[1]) })).sort((a, b) => a.d - b.d).slice(0, K).map((x) => x.i);
const overlap = (a, b) => a.filter((x) => b.includes(x)).length;

export default function (lab) {
  const s = lab.canvas({ aspect: 0.54, minHeight: 330, maxHeight: 480, drag: true, label: 'Points joined by a proximity graph, with the path of a greedy search towards a query point' });
  const pts = makePoints(lab.rng(11));
  const rq = lab.rng(5);
  const queries = Array.from({ length: 300 }, () => { const p = pts[Math.floor(rq() * N)]; return [lab.clamp(p[0] + (rq() - 0.5) * 0.1, 0, 1), lab.clamp(p[1] + (rq() - 0.5) * 0.16, 0, 1)]; });
  const truth = queries.map((q) => exact(pts, q));
  let q = [0.73, 0.73], ix, avg, steps, found, right;
  const M = lab.slider({ label: 'Links per point, M', min: 2, max: 8, step: 1, value: 2, onInput: rebuild });
  const ef = lab.slider({ label: 'Beam width, ef', min: K, max: 60, step: 1, value: 5, onInput: measure });
  const prog = lab.slider({ label: 'Search progress', min: 0, max: 100, step: 1, value: 100, format: (v) => `${v}%` });
  const rule = lab.select({ label: 'Which links to keep', options: [['diverse', 'Spread out (HNSW heuristic)'], ['near', 'Nearest only']], onChange: rebuild });
  lab.legend([['c1', 'Path through the graph'], ['c2', 'Point compared with the query'], ['c3', 'True nearest 5 (filled when found)']]);
  const oWork = lab.readout('This query'), oHit = lab.readout('Found'), oRecall = lab.readout('Recall@5, 300 queries'), oEvals = lab.readout('Mean comparisons');

  function run() { steps = []; found = search(ix, q, ef.value, steps); right = exact(pts, q); }
  function measure() {
    let hit = 0, evals = 0;
    queries.forEach((x, j) => { const r = search(ix, x, ef.value); hit += overlap(r.ids, truth[j]); evals += r.evals; });
    avg = [hit / (K * queries.length), evals / queries.length];
    run();
  }
  function rebuild() { ix = build(pts, M.value, rule.value === 'diverse'); measure(); }
  const move = (x, y) => { q = [lab.clamp((x - 8) / (s.w - 16), 0, 1), lab.clamp((y - 8) / (s.h - 16), 0, 1)]; run(); };
  s.pointer({ onDown: move, onMove: move });
  rebuild();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const P = (p) => [8 + p[0] * (s.w - 16), 8 + p[1] * (s.h - 16)];
    const tag = (t, x, y, align) => {
      s.font(14, 650); ctx.textAlign = align; ctx.strokeStyle = c.surface; ctx.lineWidth = 5; ctx.strokeText(t, x, y);
      s.text(t, x, y, { align, size: 14, weight: 650 });
    };
    const seg = (a, b) => { ctx.moveTo(...P(pts[a])); ctx.lineTo(...P(pts[b])); };
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.globalAlpha = 0.75; ctx.beginPath();
    for (const i in ix.links[0]) for (const j of ix.links[0][i]) seg(+i, j);
    ctx.stroke(); ctx.globalAlpha = 1;
    pts.forEach((p) => s.dot(...P(p), 2, c.ink3, false));
    const upto = Math.max(1, Math.round((prog.value / 100) * steps.length)), shown = steps.slice(0, upto);
    shown.forEach((t) => t.scored.forEach((i) => s.dot(...P(pts[i]), 3.2, c.c2, false)));
    // Each expanded node is joined to the node whose link first reached it.
    const parent = {};
    ctx.strokeStyle = c.c1;
    shown.forEach((t) => {
      if (parent[t.at] != null && parent[t.at] !== t.at) { ctx.lineWidth = t.layer ? 3.5 : 2; ctx.beginPath(); seg(parent[t.at], t.at); ctx.stroke(); }
      t.scored.forEach((i) => { parent[i] = t.at; });
    });
    shown.forEach((t) => s.dot(...P(pts[t.at]), 4, c.c1, false));
    const e = P(pts[ix.entry]);
    s.dot(...e, 6, c.c1);
    tag('entry', e[0] - 12, e[1] - 10, 'right');
    const got = prog.value === 100 ? found.ids : shown[upto - 1].best;
    right.forEach((i) => { if (got.includes(i)) s.dot(...P(pts[i]), 6, c.c3, false); ctx.strokeStyle = c.c3; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(...P(pts[i]), 7.5, 0, 7); ctx.stroke(); });
    const [x, y] = P(q);
    ctx.strokeStyle = c.ink; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x - 8, y); ctx.lineTo(x + 8, y); ctx.moveTo(x, y - 8); ctx.lineTo(x, y + 8); ctx.stroke();
    tag('query', x + (x < 60 ? 12 : -12), y + (y > s.h - 34 ? -14 : 24), x < 60 ? 'left' : 'right');
    const evals = 1 + shown.reduce((a, t) => a + t.scored.length, 0);
    oWork(`${evals} of ${N} points compared`);
    oHit(`${overlap(got, right)} of ${K}`);
    oRecall(`${(100 * avg[0]).toFixed(1)}%`);
    oEvals(`${avg[1].toFixed(0)} (exact: ${N})`);
  });
}
export { build, search, exact, makePoints, overlap };
