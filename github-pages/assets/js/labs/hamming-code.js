// The [7,4] Hamming code with parity bits at positions 1, 2, 4, and the [8,4]
// extension with one overall parity bit (SEC-DED). Check k covers the positions
// whose binary expansion contains k, so the failed checks add up to the position.
export const CHECKS = [1, 2, 4];
export function encode([a, b, c, d], ext) {
  const w = [0, 0, 0, a, 0, b, c, d]; // index = position, data at 3, 5, 6, 7
  CHECKS.forEach((k) => { for (let p = 1; p <= 7; p++) if (p & k && p !== k) w[k] ^= w[p]; });
  if (ext) w[8] = w.reduce((x, y) => x ^ y, 0);
  return w;
}
export function decode(r, ext) {
  const fails = CHECKS.filter((k) => { let x = 0; for (let p = 1; p <= 7; p++) if (p & k) x ^= r[p]; return x; });
  const syndrome = fails.reduce((x, y) => x + y, 0), out = [...r];
  if (!ext) { if (syndrome) out[syndrome] ^= 1; return { fails, syndrome, out, fix: syndrome }; }
  const odd = r.reduce((x, y) => x ^ y, 0);
  if (!odd) return { fails, syndrome, out, fix: 0, odd, detected: syndrome > 0 };
  const fix = syndrome || 8; out[fix] ^= 1;
  return { fails, syndrome, out, fix, odd };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, height: 330, label: 'Sent word, received word, the parity checks and the decoded word' });
  const v = lab.canvas({ parent: right, height: 330, label: 'Three overlapping circles, one per parity check, with the seven bits in their regions' });
  let msg = [1, 0, 1, 1], flips = new Set([5]);
  const pick = lab.select({ label: 'Message (4 data bits)', options: Array.from({ length: 16 }, (_, i) => i.toString(2).padStart(4, '0')), value: '1011', onChange: (x) => { msg = [...x].map(Number); } });
  const rnd = lab.rng(7);
  const noise = (n) => () => { const all = Array.from({ length: ext.value ? 8 : 7 }, (_, i) => i + 1); flips = new Set(); while (flips.size < n) flips.add(all[Math.floor(rnd() * all.length)]); };
  lab.button('Clear errors', () => flips.clear());
  lab.button('One random error', noise(1));
  lab.button('Two random errors', noise(2));
  const ext = lab.toggle({ label: 'Add an overall parity bit', onChange: () => flips.delete(8) });
  const syn = lab.readout('Syndrome'), act = lab.readout('Decoder'), res = lab.readout('Outcome');
  const geom = () => { const n = ext.value ? 8 : 7, x0 = 78, u = Math.min((s.w - x0) / n, 40); return { n, x0, u }; };
  const spots = () => { const R = Math.min(v.w * 0.27, 88), cx = v.w / 2, cy = 152, d = R * 0.62; const C = { 1: [cx - d * 0.9, cy - d * 0.55], 2: [cx + d * 0.9, cy - d * 0.55], 4: [cx, cy + d] }; const far = 1.35; const at = { 7: [cx, cy - 2] }; CHECKS.forEach((k) => { at[k] = [cx + (C[k][0] - cx) * far * 1.25, cy + (C[k][1] - cy) * far * 1.25]; }); [[3, 4], [5, 2], [6, 1]].forEach(([p, opp]) => { at[p] = [cx - (C[opp][0] - cx) * 0.95, cy - (C[opp][1] - cy) * 0.95]; }); return { R, C, at }; };
  const flip = (p) => { if (flips.has(p)) flips.delete(p); else flips.add(p); };
  s.pointer({ onDown(x, y) { const { n, x0, u } = geom(), p = Math.floor((x - x0) / u) + 1; if (y < 74 || y > 122 || p < 1 || p > n) return false; flip(p); return true; } });
  v.pointer({ onDown(x, y) { const { at } = spots(); const hit = Object.entries(at).find(([, [a, b]]) => Math.hypot(a - x, b - y) < 20); if (!hit) return false; flip(+hit[0]); return true; } });

  lab.draw(() => {
    const c = lab.colors, sent = encode(msg, ext.value), got = sent.map((b, i) => b ^ (flips.has(i) ? 1 : 0)), d = decode(got, ext.value);
    let ctx = s.clear();
    const { n, x0, u } = geom();
    const cell = (cv, x, y, w, bit, { bg = c.surface, border = c.line2, width = 1, color = c.ink } = {}) => { cv.ctx.fillStyle = bg; cv.ctx.fillRect(x + 2, y, w - 4, 34); cv.ctx.strokeStyle = border; cv.ctx.lineWidth = width; cv.ctx.strokeRect(x + 2, y, w - 4, 34); cv.text(bit, x + w / 2, y + 18, { align: 'center', base: 'middle', size: 17, weight: 650, color }); };
    s.text('position', 0, 16, { color: c.ink2, size: 12.5 });
    s.text('sent', 0, 48, { base: 'middle' }); s.text('received', 0, 98, { base: 'middle' }); s.text('decoded', 0, 290, { base: 'middle' });
    for (let p = 1; p <= n; p++) {
      const x = x0 + (p - 1) * u, parity = CHECKS.includes(p) || p === 8;
      s.text(p, x + u / 2, 16, { align: 'center', color: c.ink2, size: 12.5 });
      cell(s, x, 30, u, sent[p], { bg: parity ? lab.mix(c.bg, c.c4, 0.2) : c.surface });
      cell(s, x, 80, u, got[p], flips.has(p) ? { bg: lab.mix(c.bg, c.c2, 0.28), border: c.c2, width: 2.5 } : { bg: c.bg, border: c.ink2 });
      cell(s, x, 273, u, d.out[p], d.out[p] !== sent[p] ? { bg: lab.mix(c.bg, c.c2, 0.28), border: c.c2, width: 2.5 } : d.fix === p ? { bg: lab.mix(c.bg, c.c3, 0.25), border: c.c3, width: 2.5 } : {});
    }
    s.text('click a received bit to flip it', x0 + 2, 132, { color: c.ink2, size: 12.5 });
    CHECKS.forEach((k, i) => {
      const y = 156 + i * 28, bad = d.fails.includes(k);
      s.text(`check ${k}`, 0, y, { base: 'middle', color: bad ? c.c2 : c.ink, weight: bad ? 700 : 400 });
      ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x0 + 7 * u, y); ctx.stroke();
      for (let p = 1; p <= 7; p++) if (p & k) s.dot(x0 + (p - 0.5) * u, y, 6, bad ? c.c2 : c.ink3);
    });
    const y = 246;
    s.text(ext.value ? `overall parity ${d.odd ? 'odd: fails' : 'even: holds'}` : 'the dots of each check must sum to even', x0 + 2, y, { color: ext.value && d.odd ? c.c2 : c.ink2, size: 12.5 });

    ctx = v.clear();
    const { R, C, at } = spots();
    CHECKS.forEach((k) => { const bad = d.fails.includes(k); ctx.beginPath(); ctx.arc(...C[k], R, 0, 7); ctx.fillStyle = bad ? c.c2 : c.c1; ctx.globalAlpha = bad ? 0.2 : 0.07; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = bad ? c.c2 : c.ink3; ctx.lineWidth = bad ? 2.6 : 1.4; ctx.stroke(); });
    Object.entries(at).forEach(([p, [x, y2]]) => {
      const e = flips.has(+p), f = d.fix === +p;
      ctx.beginPath(); ctx.arc(x, y2, 15, 0, 7); ctx.fillStyle = e ? lab.mix(c.bg, c.c2, 0.4) : c.bg; ctx.fill(); ctx.strokeStyle = f ? c.c3 : e ? c.c2 : c.line2; ctx.lineWidth = f ? 3.5 : 1.5; ctx.stroke();
      v.text(got[p], x, y2 + 1, { align: 'center', base: 'middle', size: 16, weight: 650 });
      v.text(p, x + 19, y2 - 11, { size: 12, color: c.ink2 });
    });
    [[1, 'right', -R * 0.72, -R * 0.82], [2, 'left', R * 0.72, -R * 0.82], [4, 'left', R * 0.78, R * 0.75]].forEach(([k, align, a, b]) => v.text(`check ${k}`, C[k][0] + a, C[k][1] + b, { align, size: 12.5, color: d.fails.includes(k) ? c.c2 : c.ink2, weight: d.fails.includes(k) ? 700 : 400 }));
    v.text(d.fix ? (d.fix === 8 ? 'all three checks hold: bit 8 itself is wrong' : 'green ring: the only bit in exactly the failed checks') : d.detected ? 'parity even but checks fail: two errors' : 'every circle has even parity', v.w / 2, 318, { align: 'center', color: c.ink2, size: 12.5 });

    syn(`${CHECKS.slice().reverse().map((k) => +d.fails.includes(k)).join('')}₂ = ${d.syndrome}`);
    act(d.detected ? 'double error detected, no correction' : d.fix ? `flips bit ${d.fix}` : 'accepts the word');
    const right2 = d.out.every((b, i) => b === sent[i]);
    res(right2 ? (flips.size ? 'corrected' : 'no error') : d.detected ? 'flagged, data not trusted' : 'wrong word, and no warning');
  });
}
