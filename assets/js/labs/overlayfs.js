// overlayfs semantics as Docker uses them: a merged view over an upper
// (writable) directory and read-only lower layers.
//   lookup   topmost layer holding the name wins; a whiteout hides it
//   write    if the winner is in a lower layer, copy the whole file up first
//   delete   drop the upper copy; leave a whiteout if any lower layer has the name
// Sizes are in bytes. Reflinks and metacopy are not modelled.
const MB = 1048576;
const FILES = ['sh', 'data.db', 'app.py', 'build.tar'];
const GONE = -1;
const START = () => [
  { name: 'Base layer', f: { sh: MB, 'data.db': 512 * MB } },
  { name: 'App layer', f: { 'app.py': 4096, 'build.tar': 120 * MB } },
];
export const lookup = (stack, name) => { // stack is bottom to top
  for (let i = stack.length - 1; i >= 0; i--) if (name in stack[i].f) return { layer: i, size: stack[i].f[name] };
  return null;
};
export const visible = (hit) => !!hit && hit.size !== GONE;
export const size = (layer) => Object.values(layer.f).reduce((a, b) => a + Math.max(b, 0), 0);
export function append(stack, name) {
  const top = stack.length - 1, hit = lookup(stack, name);
  const copied = visible(hit) && hit.layer !== top ? hit.size : 0;
  stack[top].f[name] = (visible(hit) ? hit.size : 0) + 1;
  return copied;
}
export function remove(stack, name) {
  const top = stack.length - 1;
  delete stack[top].f[name];
  if (visible(lookup(stack, name))) stack[top].f[name] = GONE;
}
const human = (b) => (b >= MB ? `${+(b / MB).toFixed(1)} MB` : b >= 1024 ? `${+(b / 1024).toFixed(1)} kB` : `${b} B`);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 330, maxHeight: 400, label: 'Files in each image layer, the writable layer, and the merged view the container sees' });
  let stack, note;
  const pick = lab.select({ label: 'File', options: FILES, value: 'data.db' });
  const upper = () => stack[stack.length - 1];
  lab.button('Append 1 byte', () => {
    const f = pick.value, was = visible(lookup(stack, f));
    const n = append(stack, f);
    note = !was ? `${f}: created in the writable layer` : n ? `${f}: ${human(n)} copied up to change 1 byte` : `${f}: already in the writable layer, 1 byte written`;
  }, { primary: true });
  lab.button('Delete', () => {
    const f = pick.value;
    if (!visible(lookup(stack, f))) { note = `${f}: no such file`; return; }
    remove(stack, f);
    note = upper().f[f] === GONE ? `${f}: hidden by a whiteout, lower bytes remain` : `${f}: removed, nothing below to hide`;
  });
  lab.button('Commit', () => {
    if (!Object.keys(upper().f).length) { note = 'Nothing to commit: the writable layer is empty'; return; }
    if (stack.length > 4) { note = 'Enough layers for this picture: press Reset'; return; }
    upper().name = `Commit ${stack.length - 2}`;
    stack.push({ name: 'Writable layer', f: {} });
    note = 'The writable layer became a read-only image layer';
  });
  const reset = () => { stack = [...START(), { name: 'Writable layer', f: {} }]; note = 'Nothing written yet'; };
  lab.button('Reset', reset);
  const last = lab.readout('Last operation');
  const wr = lab.readout('Writable layer');
  const img = lab.readout('Image');
  const vis = lab.readout('Container sees');
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), wide = s.w > 520;
    const L = wide ? 118 : 0, gap = 6, colW = (s.w - L) / FILES.length;
    const rows = [{ name: 'Merged view', merged: true }, ...stack.map((l, i) => ({ ...l, i })).reverse()];
    const top = 26, rowH = (s.h - top) / rows.length;
    const label = wide ? 0 : 17, boxH = Math.min(rowH - label - 8, 48);
    FILES.forEach((f, k) => s.text(f, L + colW * (k + 0.5), 16, { align: 'center', weight: f === pick.value ? 700 : 400, color: f === pick.value ? c.accent : c.ink }));
    rows.forEach((r, n) => {
      const y = top + n * rowH + label;
      const writable = r.i === stack.length - 1;
      s.text(wide || r.merged || writable ? r.name : `${r.name} (read-only)`, 0, wide ? y + boxH / 2 - 1 : y - 5, { base: wide ? 'middle' : 'alphabetic', weight: 650, size: 13 });
      FILES.forEach((f, k) => {
        const hit = lookup(stack, f);
        const x = L + colW * k + gap / 2, w = colW - gap;
        const val = r.merged ? (visible(hit) ? hit.size : undefined) : r.f[f];
        ctx.lineWidth = 1.4;
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.roundRect(x, y, w, boxH, 5);
        if (val === undefined) { ctx.setLineDash([3, 4]); ctx.strokeStyle = c.line; ctx.stroke(); return; }
        const wins = r.merged || (hit.layer === r.i);
        const col = r.merged ? c.accent : val === GONE ? c.c2 : writable ? c.c2 : c.c1;
        ctx.globalAlpha = wins ? 0.2 : 0.05; ctx.fillStyle = col; ctx.fill();
        ctx.globalAlpha = wins ? 1 : 0.45; ctx.strokeStyle = col; ctx.stroke();
        ctx.globalAlpha = 1; ctx.setLineDash([]);
        const two = !wins && boxH > 34;
        s.text(val === GONE ? 'whiteout' : human(val), x + w / 2, y + boxH / 2 - (two ? 7 : 0), { align: 'center', base: 'middle', color: wins ? c.ink : c.ink2, size: 12.5, weight: wins ? 600 : 400 });
        if (two) s.text('hidden', x + w / 2, y + boxH / 2 + 9, { align: 'center', base: 'middle', color: c.ink2, size: 12 });
      });
    });
    last(note);
    wr(human(size(upper())));
    img(human(stack.slice(0, -1).reduce((a, l) => a + size(l), 0)));
    vis(human(FILES.reduce((a, f) => { const h = lookup(stack, f); return a + (visible(h) ? h.size : 0); }, 0)));
  });
}
