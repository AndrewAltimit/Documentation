// Encrypts a small picture with real AES-128 (FIPS 197) in ECB, CBC or CTR mode (SP 800-38A)
// and shows the resulting bytes as pixels. Four bytes per pixel, so a block covers 4 x 1 pixels.
const W = 192, H = 128, BLOCK = 16;

// ---- AES-128, straight from the specification (slow and not constant-time: for display only)
const xt = (a) => ((a << 1) ^ (a & 0x80 ? 0x11b : 0)) & 255;
const mul = (a, b) => { let r = 0; for (; b; b >>= 1, a = xt(a)) if (b & 1) r ^= a; return r; };
const S = new Uint8Array(256), Si = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let inv = 0;
  if (i) for (let j = 1; j < 256; j++) if (mul(i, j) === 1) { inv = j; break; }
  let s = inv ^ 0x63;
  for (let k = 1; k < 5; k++) s ^= ((inv << k) | (inv >> (8 - k))) & 255;
  S[i] = s; Si[s] = i;
}
const M = [1, 2, 3, 9, 11, 13, 14].reduce((o, k) => { o[k] = Uint8Array.from({ length: 256 }, (_, x) => mul(x, k)); return o; }, {});
export function expandKey(key) {
  const w = new Uint8Array(176); w.set(key);
  for (let i = 16, rc = 1; i < 176; i += 4) {
    let t = [...w.slice(i - 4, i)];
    if (i % 16 === 0) { t = [S[t[1]] ^ rc, S[t[2]], S[t[3]], S[t[0]]]; rc = xt(rc); }
    for (let j = 0; j < 4; j++) w[i + j] = w[i - 16 + j] ^ t[j];
  }
  return w;
}
const t = new Uint8Array(16);
export function encryptBlock(w, b) {
  for (let i = 0; i < 16; i++) b[i] ^= w[i];
  for (let r = 1; r <= 10; r++) {
    for (let i = 0; i < 16; i++) t[i] = S[b[(i + 4 * (i % 4)) % 16]]; // SubBytes and ShiftRows
    for (let c = 0; c < 16; c += 4) for (let i = 0; i < 4; i++) {
      const [x0, x1, x2, x3] = [t[c + i], t[c + ((i + 1) % 4)], t[c + ((i + 2) % 4)], t[c + ((i + 3) % 4)]];
      b[c + i] = (r < 10 ? M[2][x0] ^ M[3][x1] ^ x2 ^ x3 : x0) ^ w[16 * r + c + i];
    }
  }
  return b;
}
export function decryptBlock(w, b) {
  for (let r = 10; r >= 1; r--) {
    for (let i = 0; i < 16; i++) t[i] = b[i] ^ w[16 * r + i];
    if (r < 10) {
      for (let c = 0; c < 16; c += 4) for (let i = 0; i < 4; i++) b[c + i] = M[14][t[c + i]] ^ M[11][t[c + ((i + 1) % 4)]] ^ M[13][t[c + ((i + 2) % 4)]] ^ M[9][t[c + ((i + 3) % 4)]];
      t.set(b);
    }
    for (let i = 0; i < 16; i++) b[(i + 4 * (i % 4)) % 16] = Si[t[i]];
  }
  for (let i = 0; i < 16; i++) b[i] ^= w[i];
  return b;
}
export function run(mode, w, iv, data, decrypt = false) {
  const out = new Uint8Array(data.length);
  let prev = Uint8Array.from(iv);
  const ctr = Uint8Array.from(iv);
  for (let p = 0; p < data.length; p += BLOCK) {
    const b = data.slice(p, p + BLOCK);
    if (mode === 'ctr') {
      const ks = encryptBlock(w, Uint8Array.from(ctr));
      for (let i = 0; i < 16; i++) b[i] ^= ks[i];
      for (let i = 15; i >= 0; i--) { ctr[i]++; if (ctr[i]) break; } // big-endian increment, with carry
    } else if (decrypt) {
      const c = Uint8Array.from(b);
      decryptBlock(w, b);
      if (mode === 'cbc') { for (let i = 0; i < 16; i++) b[i] ^= prev[i]; prev = c; }
    } else {
      if (mode === 'cbc') for (let i = 0; i < 16; i++) b[i] ^= prev[i];
      encryptBlock(w, b);
      prev = b;
    }
    out.set(b, p);
  }
  return out;
}

function picture(second) {
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const x = cv.getContext('2d', { willReadFrequently: true });
  x.fillStyle = '#f2ead8'; x.fillRect(0, 0, W, H);
  x.font = 'bold 25px Arial, sans-serif'; x.textAlign = 'center';
  if (second) {
    x.fillStyle = '#2b6cb0'; x.beginPath(); x.moveTo(96, 14); x.lineTo(150, 84); x.lineTo(42, 84); x.fill();
    x.fillStyle = '#1d2433'; x.fillText('SITE NORTH', 96, 114);
  } else {
    x.strokeStyle = '#1d2433'; x.lineWidth = 9; x.beginPath(); x.arc(96, 40, 19, Math.PI, 0); x.lineTo(115, 54); x.moveTo(77, 40); x.lineTo(77, 54); x.stroke();
    x.fillStyle = '#c8452d'; x.fillRect(62, 48, 68, 42);
    x.fillStyle = '#f2ead8'; x.fillRect(92, 60, 8, 18);
    x.fillStyle = '#1d2433'; x.fillText('TOP SECRET', 96, 116);
  }
  return Uint8Array.from(x.getImageData(0, 0, W, H).data);
}

export default function (lab) {
  const w = expandKey(Uint8Array.from({ length: 16 }, (_, i) => (i * 37 + 11) & 255));
  const iv = Uint8Array.from({ length: 16 }, (_, i) => (i < 12 ? (i * 91 + 5) & 255 : 0));
  const box = { x: 40, y: 44, w: 112, h: 50 }; // tampered region in image pixels; x and w are multiples of 4
  const base = [picture(false), picture(true)];
  const [l, r] = lab.row(2);
  const opts = { aspect: 0.75, minHeight: 200, maxHeight: 360 };
  const left = lab.canvas({ ...opts, parent: l, label: 'The plaintext picture' });
  const right = lab.canvas({ ...opts, parent: r, label: 'The result of the chosen cipher mode, shown as pixels' });
  const mode = lab.select({ label: 'Mode', options: [['ecb', 'ECB'], ['cbc', 'CBC'], ['ctr', 'CTR']], value: 'ecb', onChange: update });
  const view = lab.select({ label: 'Show', options: [['ct', 'Ciphertext'], ['tamper', 'After tampering'], ['reuse', 'XOR, same IV twice']], value: 'ct', onChange: update });
  const noise = lab.slider({ label: 'Noisy pixels', min: 0, max: 100, step: 1, value: 0, format: (v) => `${v}%`, onInput: update });
  const rep = lab.readout('Repeated ciphertext blocks');
  const verdict = lab.readout('Reading');
  const buf = [0, 1].map(() => { const c = document.createElement('canvas'); c.width = W; c.height = H; return c; });
  const show = (c, d) => { const im = new ImageData(W, H); im.data.set(d); for (let i = 3; i < im.data.length; i += 4) im.data[i] = 255; c.getContext('2d').putImageData(im, 0, 0); };
  let repeated = 0;

  function noisy(src, seed) {
    const rnd = lab.rng(seed), q = noise.value / 100, d = Uint8Array.from(src);
    for (let i = 0; i < d.length; i += 4) if (rnd() < q) { const k = Math.floor(rnd() * 3); d[i + k] += d[i + k] > 127 ? -1 : 1; }
    return d;
  }
  function update() {
    const m = mode.value, p = noisy(base[0], 1), c = run(m, w, iv, p);
    const seen = new Set(), n = c.length / BLOCK;
    for (let i = 0; i < c.length; i += BLOCK) seen.add(c.subarray(i, i + BLOCK).join());
    repeated = 100 * (1 - seen.size / n);
    let a = p, out = c;
    if (view.value === 'tamper') {
      const x = Uint8Array.from(c);
      for (let y = box.y; y < box.y + box.h; y++) for (let i = (y * W + box.x) * 4; i < (y * W + box.x + box.w) * 4; i++) if (i % 4 < 3) x[i] ^= 0x80;
      out = run(m, w, iv, x, true);
    } else if (view.value === 'reuse') {
      a = noisy(base[1], 2);
      out = run(m, w, iv, a).map((v, i) => v ^ c[i]);
    }
    show(buf[0], a); show(buf[1], out);
  }
  update();

  const TEXT = {
    ct: { ecb: 'equal blocks stay equal, so the shape shows', cbc: 'no visible structure', ctr: 'no visible structure' },
    tamper: { ecb: 'altered blocks become noise; no error raised', cbc: 'noise, then attacker-chosen flips at the right edge; no error', ctr: 'exactly the flips the attacker chose; no error' },
    reuse: { ecb: 'black wherever the two pictures agree', cbc: 'black up to the first difference, noise after', ctr: 'cipher cancels: both pictures leak' },
  };
  lab.draw(() => {
    const v = view.value, M2 = mode.value.toUpperCase();
    [[left, buf[0], v === 'reuse' ? 'Second plaintext' : 'Plaintext'], [right, buf[1], { ct: `AES-${M2} ciphertext`, tamper: `AES-${M2} decryption, tampered`, reuse: `AES-${M2}: ciphertext 1 XOR 2` }[v]]].forEach(([s, img, title], k) => {
      const ctx = s.clear();
      s.text(title, s.w / 2, 16, { align: 'center', weight: 600 });
      const z = Math.min(s.w / W, (s.h - 26) / H), x0 = (s.w - W * z) / 2;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, x0, 26, W * z, H * z);
      ctx.strokeStyle = lab.colors.line2; ctx.lineWidth = 1; ctx.strokeRect(x0, 26, W * z, H * z);
      if (v === 'tamper' && k === 0) { ctx.setLineDash([6, 5]); ctx.lineWidth = 2; ctx.strokeStyle = '#1d2433'; ctx.strokeRect(x0 + box.x * z, 26 + box.y * z, box.w * z, box.h * z); ctx.setLineDash([]); }
    });
    rep(`${repeated.toFixed(1)}%`);
    const hidden = v === 'ct' && mode.value === 'ecb' && noise.value > 40; // the eye loses the shape; the repeats remain
    verdict(hidden ? 'shape hidden by noise, but blocks still repeat' : TEXT[v][mode.value]);
  });
}
