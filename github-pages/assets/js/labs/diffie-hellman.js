// Finite-field Diffie-Hellman with toy primes. All values are computed: square-and-multiply for the
// honest parties, one exponent after another for the eavesdropper. Every p is a safe prime with primitive root g.
export const GROUPS = [[23, 5], [107, 2], [467, 2], [1019, 2], [4079, 11]];
export function powmod(g, e, p) {
  let r = 1, b = g % p, mults = -1; // the first "multiply" is by 1 and costs nothing
  for (; e > 0; e = Math.floor(e / 2)) { if (e % 2) { r = (r * b) % p; mults++; } if (e > 1) { b = (b * b) % p; mults++; } }
  return [r, Math.max(mults, 0)];
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.62, minHeight: 470, maxHeight: 520, label: 'Diffie-Hellman exchange between Alice and Bob, and what an attacker on the wire can do' });
  const grp = lab.select({ label: 'Public prime p', options: GROUPS.map(([p, g], i) => [i, `${p}  (g = ${g})`]), value: 2, onChange: () => { limit(); reset(); } });
  const a = lab.slider({ label: "Alice's secret a", min: 2, max: 465, step: 1, value: 289, format: String, onInput: reset });
  const b = lab.slider({ label: "Bob's secret b", min: 2, max: 465, step: 1, value: 134, format: String, onInput: reset });
  const who = lab.select({ label: 'Attacker', options: [['eve', 'Eve: only listens'], ['mal', 'Mallory: in the middle']], value: 'eve', onChange: reset });
  const r1 = lab.readout("Alice's work");
  const r2 = lab.readout("Attacker's work");
  const r3 = lab.readout('Result');
  let tried = 0, table = [];
  const G = () => GROUPS[+grp.value];
  function limit() { const m = G()[0] - 2; [[a, 0.62], [b, 0.29]].forEach(([c, f]) => { c.input.max = m; c.value = Math.max(2, Math.round(f * m)); }); }
  function reset() {
    const [p, g] = G();
    table = [1]; for (let x = 1; x < p - 1; x++) table.push((table[x - 1] * g) % p);
    tried = Math.floor(a.value * 0.3);
  }
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), [p, g] = G(), w = s.w;
    const [A, cost] = powmod(g, a.value, p), [B] = powmod(g, b.value, p);
    const mal = who.value === 'mal', m = Math.round(p * 0.4), [Mm] = powmod(g, m, p);
    const [KA] = powmod(mal ? Mm : B, a.value, p), [KB] = powmod(mal ? Mm : A, b.value, p);
    const cw = Math.min(190, w * 0.34), top = 30, bh = 128;
    const panel = (x, name, col, lines) => {
      ctx.fillStyle = col; ctx.globalAlpha = 0.12; ctx.beginPath(); ctx.roundRect(x, top, cw, bh, 6); ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
      s.text(name, x + 10, top + 21, { weight: 650, size: 14 });
      lines.forEach(([t, bold], i) => s.text(t, x + 10, top + 44 + i * 19, { size: 13, weight: bold ? 650 : 400, color: bold ? c.ink : c.ink2 }));
    };
    s.text(`Public: p = ${p}, g = ${g}`, w / 2, 16, { align: 'center', color: c.ink2 });
    panel(1, 'Alice', c.c1, [[`secret a = ${a.value}`], [`A = gᵃ mod p`], [`   = ${A}`, 1], [`key ${mal ? 'M' : 'B'}ᵃ = ${KA}`, 1]]);
    panel(w - cw - 1, 'Bob', c.c2, [[`secret b = ${b.value}`], [`B = gᵇ mod p`], [`   = ${B}`, 1], [`key ${mal ? 'M' : 'A'}ᵇ = ${KB}`, 1]]);
    const x1 = cw + 9, x2 = w - cw - 9, mid = w / 2;
    const send = (y, from, to, text, col) => { s.arrow(from, y, to, y, col); s.text(text, (from + to) / 2, y - 7, { align: 'center', size: 13, weight: 600 }); };
    if (!mal) {
      send(top + 44, x1, x2, `A = ${A}`, c.c1);
      send(top + 92, x2, x1, `B = ${B}`, c.c2);
      s.text('Eve sees both', mid, top + 118, { align: 'center', size: 13, color: c.ink2 });
    } else {
      send(top + 30, x1, mid - 4, `${A}`, c.c1); send(top + 30, x2, mid + 4, `${B}`, c.c2);
      send(top + 104, mid - 4, x1, `${Mm}`, c.c3); send(top + 104, mid + 4, x2, `${Mm}`, c.c3);
      s.text('Mallory', mid, top + 58, { align: 'center', weight: 650, size: 14 });
      s.text(`M = ${Mm}`, mid, top + 76, { align: 'center', size: 13 });
    }
    const y0 = top + bh + 22;
    r1(`${cost} multiplications`);
    if (mal) {
      const bw = Math.min(w - 2, 620), x = (w - bw) / 2, small = w < 480;
      const rows = [[c.c1, `Alice encrypts under ${KA}`, small ? '' : 'thinking Bob holds that key'], [c.c3, 'Mallory decrypts, reads or edits', `knows both: Aᵐ = ${powmod(A, m, p)[0]}, Bᵐ = ${powmod(B, m, p)[0]}`], [c.c2, `Bob decrypts under ${KB}`, small ? '' : 'thinking Alice holds that key']];
      rows.forEach(([col, t, u], i) => {
        const y = y0 + 8 + i * 76;
        ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.roundRect(x, y, bw, 52, 6); ctx.stroke();
        s.text(t, x + 12, y + (u ? 22 : 31), { weight: 650, size: 14 }); s.text(u, x + 12, y + 41, { color: c.ink2, size: 13 });
        if (i < 2) s.arrow(mid, y + 55, mid, y + 73, c.ink2);
      });
      r2('2 ordinary exchanges'); r3(`two separate keys, ${KA} and ${KB}`);
      return;
    }
    const n = Math.floor(Math.min(tried, a.value)), found = tried >= a.value;
    const pl = s.plot({ x: [0, p], y: [0, p], xlabel: "Eve's guess x", ylabel: 'gˣ mod p for each exponent Eve has tried', box: { x: 0, y: y0, w, h: s.h - y0 } });
    pl.hline(A, { color: c.c1, label: `target A = ${A}` });
    pl.points(table.slice(0, n + 1).map((y, x) => [x, y]), { color: c.ink3, r: p > 2000 ? 1.5 : p > 200 ? 2.2 : 3.5, ring: false });
    if (found) { pl.vline(a.value, { color: c.accent }); pl.points([[a.value, A]], { color: c.accent, r: 7 }); }
    r2(`${n} guesses`);
    r3(found ? `Eve found a = ${n}, so the key is ${KA}` : `shared key ${KA}, Eve still searching`);
  });
  lab.loop((dt) => { if (who.value === 'eve' && tried < a.value) tried = Math.min(a.value, tried + dt * Math.max(G()[0] / 9, 3)); });
  lab.button('Restart search', () => { tried = 0; lab.play(true); });
}
