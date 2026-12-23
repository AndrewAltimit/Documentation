// Ticks a small reactive behaviour tree from the root and shows what each node
// returned. Standard semantics: a selector stops at the first child that does
// not fail, a sequence at the first child that does not succeed.
const S = 'success', F = 'failure', R = 'running';
const node = (kind, name, arg) => ({ kind, name, ...(Array.isArray(arg) ? { kids: arg } : { run: arg }) });
const test = (name, fn) => node('condition', name, (b) => (fn(b) ? S : F));
const act = (name, fn) => node('action', name, fn);

const tree = node('selector', 'Guard', [
  node('sequence', 'Flee', [
    test('Health below 25%', (b) => b.health < 25),
    act('Run to cover', () => R),
  ]),
  node('sequence', 'Fight', [
    test('Player visible', (b) => b.visible),
    node('selector', 'Get in range', [
      test('Within 10 m', (b) => b.dist <= 10),
      act('Close the distance', () => R),
    ]),
    act('Shoot', (b) => (b.ammo ? R : F)),
  ]),
  node('sequence', 'Search', [
    test('Heard a noise', (b) => b.noise),
    act('Investigate', () => R),
  ]),
  act('Patrol', () => R),
]);

export default function (lab) {
  const rows = [];
  (function flat(n, depth, parent) { rows.push({ n, depth, parent }); n.kids?.forEach((k) => flat(k, depth + 1, rows.find((r) => r.n === n))); })(tree, 0, null);
  const ROW = 29;
  const s = lab.canvas({ height: rows.length * ROW + 14, label: 'Behaviour tree drawn as an outline, with the result of each node on this tick' });
  const health = lab.slider({ label: 'Health', min: 0, max: 100, step: 5, value: 80, format: (v) => `${v}%` });
  const dist = lab.slider({ label: 'Distance to player', min: 0, max: 40, step: 1, value: 18, format: (v) => `${v} m` });
  const visible = lab.toggle({ label: 'Player visible', value: true });
  const ammo = lab.toggle({ label: 'Has ammo', value: true });
  const noise = lab.toggle({ label: 'Heard a noise', value: false });
  lab.legend([['c3', 'Success'], ['c2', 'Failure'], ['c1', 'Running']]);
  const outAct = lab.readout('The guard does');
  const outN = lab.readout('Nodes ticked');

  function tick(n, b, log) {
    const mine = { order: log.size + 1 };
    log.set(n, mine);
    if (n.run) return (mine.result = n.run(b));
    const go = n.kind === 'selector' ? F : S;            // the result that lets a composite try its next child
    let r = go;
    for (const k of n.kids) { r = tick(k, b, log); if (r !== go) break; }
    return (mine.result = r);
  }

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), log = new Map();
    const bb = { health: health.value, dist: dist.value, visible: visible.value, ammo: ammo.value, noise: noise.value };
    tick(tree, bb, log);
    const tab = s.w < 480 ? 18 : 34, xOf = (d) => 34 + d * tab, col = { [S]: c.c3, [F]: c.c2, [R]: c.c1 };
    rows.forEach((r, i) => { r.y = 8 + i * ROW + ROW / 2; });
    rows.forEach((r) => {
      if (!r.parent) return;
      const x = xOf(r.parent.depth) + 9;
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(x, r.parent.y + 10); ctx.lineTo(x, r.y); ctx.lineTo(xOf(r.depth) - 2, r.y); ctx.stroke();
    });
    rows.forEach(({ n, depth, y }) => {
      const got = log.get(n), x = xOf(depth), ink = got ? c.ink : c.ink3;
      if (got) {
        ctx.globalAlpha = 0.13; ctx.fillStyle = col[got.result]; ctx.fillRect(x - 3, y - 12, s.w - x - 1, 24); ctx.globalAlpha = 1;
        s.text(got.order, 20, y, { color: c.ink2, align: 'right', base: 'middle', size: 12 });
        s.text(got.result, s.w - 12, y, { color: c.ink, align: 'right', base: 'middle', weight: 600 });
      } else s.text('not reached', s.w - 12, y, { color: c.ink2, align: 'right', base: 'middle', size: 12 });
      ctx.fillStyle = got ? col[got.result] : c.bg; ctx.strokeStyle = got ? col[got.result] : c.line2; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.roundRect(x, y - 9, 18, 18, 4); ctx.fill(); ctx.stroke();
      s.text({ selector: '?', sequence: '→', condition: 'if', action: '!' }[n.kind], x + 9, y + 0.5, { color: got ? c.bg : c.ink2, align: 'center', base: 'middle', weight: 700 });
      s.text(n.name, x + 26, y, { color: ink, base: 'middle', weight: n.kids ? 600 : 400 });
    });
    const leaf = rows.find((r) => r.n.kind === 'action' && log.get(r.n)?.result === R);
    outAct(leaf ? leaf.n.name : 'nothing');
    outN(`${log.size} of ${rows.length}`);
  });
}
