// How a ComfyUI-style executor decides what to re-run.
// Each node's cache key is its class, its own widget values and, recursively, the same for every ancestor
// (CacheKeySetInputSignature in comfy_execution/caching.py). A node runs only if an output needs it and its
// key is not already cached. Here keys are real strings built that way; the previous run is the cache.
const NODES = {
  ckpt: { name: 'Load Checkpoint', at: [0, 1.2], widgets: ['ckpt'] },
  pos: { name: 'CLIP Text Encode', sub: 'positive', at: [1, 0], in: ['ckpt'], widgets: ['prompt'] },
  neg: { name: 'CLIP Text Encode', sub: 'negative', at: [1, 1.2], in: ['ckpt'], widgets: ['negative'] },
  lat: { name: 'Empty Latent', at: [1, 2.4], widgets: ['size'] },
  ks: { name: 'KSampler', at: [2, 1.2], in: ['ckpt', 'pos', 'neg', 'lat'], widgets: ['seed', 'steps'] },
  vae: { name: 'VAE Decode', at: [3, 1.2], in: ['ks', 'ckpt'], widgets: [] },
  save: { name: 'Save Image', at: [3, 2.4], in: ['vae'], widgets: ['prefix'] },
};
const ORDER = ['ckpt', 'pos', 'neg', 'lat', 'ks', 'vae', 'save'];
const EDITS = [['prompt', 'Positive prompt'], ['negative', 'Negative prompt'], ['seed', 'Seed'], ['steps', 'Steps'], ['size', 'Image size'], ['prefix', 'Filename prefix'], ['ckpt', 'Checkpoint']];

export function key(id, w) {
  const n = NODES[id];
  return `${n.name}(${n.widgets.map((k) => `${k}=${w[k]}`).join()})[${(n.in || []).map((d) => key(d, w)).join('|')}]`;
}
export const plan = (cache, w) => ORDER.filter((id) => cache[id] !== key(id, w));

export default function (lab) {
  const s = lab.canvas({ aspect: 0.44, minHeight: 330, maxHeight: 400, label: 'Text-to-image graph with nodes marked as cached, stale or executed' });
  const w = { prompt: 1, negative: 1, seed: 1, steps: 1, size: 1, prefix: 1, ckpt: 1 };
  const cache = {};
  ORDER.forEach((id) => { cache[id] = key(id, w); });
  let ran = new Set(), edited = null;
  const which = lab.select({ label: 'Widget to change', options: EDITS, value: 'prompt' });
  const change = () => { w[which.value]++; edited = which.value; ran = new Set(); };
  lab.button('Change it', change);
  lab.button('Run', () => { ran = new Set(plan(cache, w)); ORDER.forEach((id) => { cache[id] = key(id, w); }); edited = null; }, { primary: true });
  lab.legend([['c1', 'Cached, will be skipped'], ['c2', 'Stale, will run'], ['c3', 'Ran just now']]);
  const out = lab.readout('Next run executes');
  change();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const stale = new Set(plan(cache, w));
    const phone = s.w < 560;
    const nw = phone ? Math.min(150, s.w * 0.46) : Math.min(172, s.w * 0.205), nh = phone ? 42 : 58;
    // On a phone the graph is laid out top to bottom in two columns.
    const small = { ckpt: [0, 0], pos: [0, 1], neg: [1, 1], lat: [1, 0], ks: [0, 2], vae: [0, 3], save: [1, 3] };
    const place = (id) => (phone
      ? [4 + small[id][0] * (s.w - nw - 8), 8 + small[id][1] * ((s.h - nh - 16) / 3)]
      : [4 + (NODES[id].at[0] * (s.w - nw - 8)) / 3, 8 + (NODES[id].at[1] * (s.h - nh - 36)) / 2.4]);
    // Links that would pass behind another node take a detour: along the bottom edge, or down the gutter on a phone.
    const link = (d, id) => {
      const [x1, y1] = place(d), [x2, y2] = place(id);
      const mid = nh / 2, gutter = s.w / 2 + (d === 'ckpt' ? -5 : 5);
      if (phone && ((d === 'ckpt' && (id === 'ks' || id === 'vae')) || d === 'lat')) return [[d === 'ckpt' ? x1 + nw : x1, y1 + mid], [gutter, y1 + mid], [gutter, y2 + mid + (d === 'ckpt' ? 7 : -7)], [x2 + nw, y2 + mid + (d === 'ckpt' ? 7 : -7)]];
      if (phone) return y1 === y2 ? [[x1 + nw, y1 + mid], [x2, y2 + mid]] : [[x1 + nw / 2, y1 + nh], [x2 + nw / 2, y2]];
      if (x1 === x2) return [[x1 + nw / 2, y1 + nh], [x2 + nw / 2, y2]];
      if (d === 'ckpt' && id === 'vae') return [[x1 + nw / 2, y1 + nh], [x1 + nw / 2, s.h - 8], [x2 - 14, s.h - 8], [x2 - 14, y2 + mid + 14], [x2, y2 + mid + 14]];
      if (d === 'ckpt' && id === 'ks') { const y = y1 - 16; return [[x1 + nw / 2, y1], [x1 + nw / 2, y], [x2 - 14, y], [x2 - 14, y2 + mid - 14], [x2, y2 + mid - 14]]; }
      return null;
    };
    ORDER.forEach((id) => (NODES[id].in || []).forEach((d) => {
      ctx.strokeStyle = stale.has(d) ? c.c2 : c.ink3;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      const pts = link(d, id);
      if (pts) {
        ctx.moveTo(...pts[0]);
        for (let i = 1; i < pts.length - 1; i++) ctx.arcTo(...pts[i], ...pts[i + 1], 7);
        ctx.lineTo(...pts[pts.length - 1]);
      } else {
        const [x1, y1] = place(d), [x2, y2] = place(id), a = [x1 + nw, y1 + nh / 2], b = [x2, y2 + nh / 2], m = (a[0] + b[0]) / 2;
        ctx.moveTo(...a); ctx.bezierCurveTo(m, a[1], m, b[1], ...b);
      }
      ctx.stroke();
    }));
    ORDER.forEach((id) => {
      const [x, y] = place(id), n = NODES[id];
      const col = stale.has(id) ? c.c2 : ran.has(id) ? c.c3 : c.c1;
      ctx.fillStyle = lab.mix(c.bg, col, 0.16);
      ctx.strokeStyle = col;
      ctx.lineWidth = n.widgets.includes(edited) ? 3.5 : 1.6;
      ctx.beginPath(); ctx.roundRect(x, y, nw, nh, 6); ctx.fill(); ctx.stroke();
      const state = stale.has(id) ? 'stale' : ran.has(id) ? 'ran' : 'cached';
      s.text(n.name, x + nw / 2, y + nh / 2 - 4, { align: 'center', size: phone ? 12.5 : 14, weight: 650 });
      s.text(n.sub ? `${n.sub}, ${state}` : state, x + nw / 2, y + nh / 2 + 14, { align: 'center', size: 12, color: c.ink2 });
    });
    const names = ORDER.filter((id) => stale.has(id)).map((id) => (NODES[id].sub ? `Text Encode (${NODES[id].sub})` : NODES[id].name));
    out(names.length ? `${names.length} of 7: ${names.join(', ')}` : 'nothing, everything is cached');
  });
}
