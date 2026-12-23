// CIDR calculator: the 32 address bits, the prefix boundary, and the block the
// prefix defines, optionally split into equal subnets. Arithmetic is done with
// ordinary numbers (exact up to 2^53) rather than signed 32-bit operators.
const parse = (s) => {
  const o = s.trim().split('.');
  if (o.length !== 4 || o.some((x) => !/^\d{1,3}$/.test(x) || +x > 255)) return null;
  return o.reduce((n, x) => n * 256 + +x, 0);
};
const dotted = (n) => [24, 16, 8, 0].map((k) => Math.floor(n / 2 ** k) % 256).join('.');

export default function (lab) {
  const s = lab.canvas({ height: 400, label: 'The 32 bits of an IPv4 address with the prefix boundary, and the address block split into subnets' });
  let ip = parse('10.0.37.200');
  const box = document.createElement('label');
  box.className = 'lab__ctl';
  const cap = document.createElement('span');
  cap.textContent = 'IPv4 address';
  const field = document.createElement('input');
  Object.assign(field, { type: 'text', value: dotted(ip), inputMode: 'decimal', spellcheck: false, maxLength: 15 });
  box.append(cap, field);
  lab.controls.append(box);
  field.addEventListener('input', () => { const v = parse(field.value); field.setAttribute('aria-invalid', v === null); if (v !== null) { ip = v; lab.redraw(); } });
  const pre = lab.slider({ label: 'Prefix length', min: 8, max: 32, step: 1, value: 20, format: (v) => `/${v}`, onInput: limit });
  const split = lab.slider({ label: 'Split into', min: 0, max: 5, step: 1, value: 2, format: (v) => (v ? `${2 ** v} × /${pre.value + v}` : 'no split'), onInput: limit });
  function limit() { split.value = Math.min(split.value, 32 - pre.value); }
  const net = lab.readout('Network'), mask = lab.readout('Mask'), last = lab.readout('Last address'), use = lab.readout('Usable on a LAN');

  let cells = [];
  s.pointer({
    onDown(x, y) {
      const i = cells.findIndex((c) => x >= c[0] && x < c[0] + c[2] && y >= c[1] && y < c[1] + c[3]);
      if (i < 0) return false;
      const v = 2 ** (31 - i);
      ip += Math.floor(ip / v) % 2 ? -v : v;
      field.value = dotted(ip); field.setAttribute('aria-invalid', false);
      return true;
    },
  });

  lab.draw(() => {
    const ctx = s.clear(), c = lab.colors, p = pre.value, k = split.value;
    const narrow = s.w < 620, rows = narrow ? 2 : 1, per = 32 / rows;
    const gap = 10, cw = Math.min(26, (s.w - 8 - gap * (4 / rows - 1)) / per), ch = 28;
    const full = cw * per + gap * (4 / rows - 1), x0 = (s.w - full) / 2;
    cells = [];
    const key = (color, label, x) => { ctx.fillStyle = color; ctx.globalAlpha = 0.35; ctx.fillRect(x, 6, 12, 12); ctx.globalAlpha = 1; s.text(label, x + 17, 17, { color: c.ink2 }); return x + 17 + ctx.measureText(label).width + 16; };
    let kx = key(c.c1, `network (${p})`, x0);
    if (k) kx = key(c.c2, `subnet (${k})`, kx);
    key(c.ink3, `host (${32 - p - k})`, kx);
    for (let i = 0; i < 32; i++) {
      const row = Math.floor(i / per), j = i % per;
      const x = x0 + j * cw + Math.floor(j / 8) * gap, y = 32 + row * 62;
      cells.push([x, y, cw, ch]);
      const col = i < p ? c.c1 : i < p + k ? c.c2 : c.ink3;
      ctx.globalAlpha = i < p + k ? 0.28 : 0.12; ctx.fillStyle = col; ctx.fillRect(x + 0.5, y, cw - 1, ch); ctx.globalAlpha = 1;
      s.text(String(Math.floor(ip / 2 ** (31 - i)) % 2), x + cw / 2, y + ch / 2 + 1, { align: 'center', base: 'middle', weight: i < p ? 650 : 400 });
      if (i % 8 === 3) s.text(dotted(ip).split('.')[i >> 3], x + cw, y + ch + 18, { align: 'center', size: 15, weight: 650 });
    }
    // The block as a line of addresses.
    const size = 2 ** (32 - p), base = Math.floor(ip / size) * size, n = 2 ** k, sub = size / n;
    const mine = Math.floor((ip - base) / sub);
    const L = 8, W = s.w - 16, y = 32 + rows * 62 + 48, h = narrow ? 52 : 96, X = (a) => L + ((a - base) / size) * W;
    s.text(`${dotted(base)}/${p}`, L, y - 14, { weight: 650 });
    s.text(size === 1 ? '1 address' : `${size.toLocaleString('en')} addresses`, L + W, y - 14, { color: c.ink2, align: 'right' });
    for (let i = 0; i < n; i++) {
      const a = L + (i * W) / n, w = W / n;
      ctx.fillStyle = k ? c.c2 : c.c1;
      ctx.globalAlpha = i === mine ? 0.45 : i % 2 ? 0.1 : 0.2;
      ctx.fillRect(a + 1, y, w - 2, h); ctx.globalAlpha = 1;
      if (i === mine) { ctx.strokeStyle = k ? c.c2 : c.c1; ctx.strokeRect(a + 1, y, w - 2, h); }
      const name = `${dotted(base + i * sub)}/${p + k}`;
      if (w > 128) s.text(name, a + w / 2, y + h / 2, { align: 'center', base: 'middle' });
      else if (w > 24) s.text(String(i + 1), a + w / 2, y + h / 2, { align: 'center', base: 'middle', color: c.ink2, size: 12 });
    }
    const hx = lab.clamp(X(ip + 0.5), L + 2, L + W - 2);
    s.arrow(hx, y + h + 20, hx, y + h + 3, c.accent);
    s.text(dotted(ip), lab.clamp(hx, L + 48, L + W - 48), y + h + 35, { align: 'center', weight: 650, color: c.accent });
    const first = base + mine * sub, ty = y + h + 66;
    const hosts = (z) => (z === 1 ? 1 : z === 2 ? 2 : z - 2);
    s.text(k ? `Subnet ${mine + 1} of ${n}: ${dotted(first)}/${p + k}` : `Block: ${dotted(base)}/${p}`, L, ty, { weight: 650 });
    s.text(`${dotted(first)} to ${dotted(first + sub - 1)}`, L, ty + 21, { color: c.ink2 });
    s.text(`mask ${dotted(2 ** 32 - sub)}, ${hosts(sub).toLocaleString('en')} usable`, L, ty + 42, { color: c.ink2 });
    net(`${dotted(base)}/${p}`); mask(dotted(2 ** 32 - size)); last(dotted(base + size - 1)); use(hosts(size).toLocaleString('en'));
  });
}
