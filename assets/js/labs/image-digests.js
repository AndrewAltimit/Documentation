// A miniature OCI image with real content addressing. Each blob is a string;
// its digest is SHA-256 of the bytes. The manifest embeds the config and layer
// digests, so a change climbs only when someone rewrites the parent object.
// A signature is modelled as "this identity signed this manifest digest".
const K = [];
const H0 = [];
{ // constants: fractional parts of cube / square roots of the first primes (FIPS 180-4)
  const frac = (x) => ((x - Math.floor(x)) * 4294967296) | 0;
  for (let n = 2; K.length < 64; n++) {
    let prime = true;
    for (let d = 2; d * d <= n; d++) if (n % d === 0) { prime = false; break; }
    if (!prime) continue;
    if (H0.length < 8) H0.push(frac(Math.sqrt(n)));
    K.push(frac(Math.cbrt(n)));
  }
}
export function sha256(str) {
  const src = new TextEncoder().encode(str), n = src.length;
  const m = new Uint8Array((((n + 8) >> 6) + 1) * 64);
  m.set(src); m[n] = 0x80;
  const dv = new DataView(m.buffer);
  dv.setUint32(m.length - 4, n * 8);
  const h = [...H0], w = new Int32Array(64), rot = (x, r) => (x >>> r) | (x << (32 - r));
  for (let o = 0; o < m.length; o += 64) {
    for (let i = 0; i < 64; i++) {
      if (i < 16) { w[i] = dv.getInt32(o + i * 4); continue; }
      const a = w[i - 15], b = w[i - 2];
      w[i] = w[i - 16] + (rot(a, 7) ^ rot(a, 18) ^ (a >>> 3)) + w[i - 7] + (rot(b, 17) ^ rot(b, 19) ^ (b >>> 10));
    }
    let [a, b, c, d, e, f, g, k] = h;
    for (let i = 0; i < 64; i++) {
      const t1 = (k + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const t2 = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      k = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    [a, b, c, d, e, f, g, k].forEach((v, i) => { h[i] = (h[i] + v) | 0; });
  }
  return h.map((v) => (v >>> 0).toString(16).padStart(8, '0')).join('');
}
const BASE = { config: '{"User":"10001","Cmd":["python","app.py"]}', layers: ['debian base files', 'python runtime', 'print("hello")'] };
const manifest = (img) => JSON.stringify({ config: sha256(img.config), layers: img.layers.map(sha256) });
export function scenario(kind) {
  const img = { config: BASE.config, layers: [...BASE.layers] };
  if (kind === 'none') return { img, manifest: manifest(img), signed: true };
  if (kind === 'blob') { const m = manifest(img); img.layers[2] = 'print("pwned")'; return { img, manifest: m, signed: true }; }
  if (kind === 'push') { img.layers[2] = 'print("pwned")'; return { img, manifest: manifest(img), signed: false }; }
  img.layers[0] = 'debian base files, patched'; // rebuilt and signed by the real pipeline
  return { img, manifest: manifest(img), signed: true };
}
const PIN = sha256(manifest(BASE));
/** Would each pull policy run the image? Returns [tag, digest, signature] as [ok, reason]. */
export function verdicts(r) {
  const m = JSON.parse(r.manifest);
  const whole = r.img.layers.every((l, i) => sha256(l) === m.layers[i]) && sha256(r.img.config) === m.config;
  const pinned = sha256(r.manifest) === PIN;
  const bad = [false, 'layer digest mismatch'];
  return [
    whole ? [true, 'any valid image runs'] : bad,
    !pinned ? [true, 'old, pinned image runs'] : whole ? [true, 'manifest matches the pin'] : bad,
    !whole ? bad : r.signed ? [true, 'signed by your pipeline'] : [false, 'no trusted signature'],
  ];
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.5, minHeight: 400, maxHeight: 420, label: 'Digest tree of a small image and the verdict of three pull policies' });
  const pick = lab.select({ label: 'What happened in the registry', value: 'push', options: [
    ['none', 'Nothing: image as built'], ['blob', 'Layer bytes corrupted in storage'], ['push', 'Attacker pushes a new image to the tag'], ['patch', 'You rebuild on a patched base'],
  ] });
  const out = lab.readout('Tag now resolves to');
  const pin = lab.readout('Pinned digest');
  pin(`sha256:${PIN.slice(0, 12)}`);

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), wide = s.w > 560;
    const r = scenario(pick.value), md = sha256(r.manifest);
    const objs = [['Config', r.img.config, BASE.config], ...r.img.layers.map((l, i) => [`Layer ${i + 1}`, l, BASE.layers[i]])];
    const cell = (x, y, w, h, title, digest, changed) => {
      ctx.beginPath(); ctx.roundRect(x, y, w, h, 5);
      const col = changed ? c.c2 : c.c1;
      ctx.globalAlpha = 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
      s.text(title, x + w / 2, y + 18, { align: 'center', weight: 650 });
      s.font(12, 400, '"JetBrains Mono Variable", Consolas, monospace');
      ctx.fillStyle = c.ink; ctx.textAlign = 'center'; ctx.fillText(digest, x + w / 2, y + 36);
      s.text(changed ? 'changed' : 'same', x + w / 2, y + 53, { align: 'center', color: c.ink2, size: 12 });
    };
    const gap = 8, w = (s.w - gap * 3) / 4, chars = w > 125 ? 12 : 8, mw = Math.min(260, s.w * 0.7), mx = (s.w - mw) / 2, y2 = 104;
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1.5;
    objs.forEach((o, i) => { const x = i * (w + gap) + w / 2; ctx.beginPath(); ctx.moveTo(s.w / 2, 62); ctx.lineTo(s.w / 2, 83); ctx.lineTo(x, 83); ctx.lineTo(x, y2); ctx.stroke(); });
    cell(mx, 2, mw, 60, 'Manifest', `sha256:${md.slice(0, 12)}`, md !== PIN);
    objs.forEach(([t, now, was], i) => cell(i * (w + gap), y2, w, 60, t, sha256(now).slice(0, chars), now !== was));
    s.text('How the host asks for the image', 0, 200, { weight: 650 });
    const names = [['By tag', 'app:1.4.2'], ['By digest', 'app@sha256:...'], ['By tag, signature required', 'cosign verify']];
    verdicts(r).forEach(([ok, why], i) => {
      const danger = ok && pick.value === 'push' && i === 0;
      const y = 214 + i * 60;
      ctx.beginPath(); ctx.roundRect(0.7, y, s.w - 1.4, 50, 5); ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2; ctx.stroke();
      s.text(names[i][0], 12, y + 21, { weight: 650 });
      s.text(names[i][1], 12, y + 39, { color: c.ink2, size: 12 });
      const x = wide ? s.w * 0.45 : s.w - 12, al = wide ? 'left' : 'right';
      const word = danger ? 'RUNS THE ATTACK' : ok ? 'Runs' : 'Refused';
      s.text(word, x, y + 21, { weight: 700, align: al, color: danger ? c.c2 : ok ? c.c3 : c.ink });
      s.text(danger ? 'the tag is all it checked' : why, x, y + 39, { color: c.ink2, size: 12, align: al });
    });
    out(`sha256:${md.slice(0, 12)}`);
  });
}
