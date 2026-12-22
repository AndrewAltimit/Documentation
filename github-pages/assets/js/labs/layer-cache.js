// BuildKit's cache rule for one stage: a step is reused only if its parent was reused and its own
// inputs (command text, or checksums of the copied files) are unchanged. The previous build is assumed
// to have used the same step order. Durations are illustrative round numbers in seconds.
const BASE = { cmd: 'FROM python:3.14-slim', cost: 5, reads: ['base'] };
const STEPS = {
  apt: { cmd: 'RUN apt-get install … libpq5', cost: 15, reads: ['apt'] },
  req: { cmd: 'COPY requirements.txt .', cost: 0.5, reads: ['req'] },
  src: { cmd: 'COPY . .', cost: 1, reads: ['req', 'src'] },
  pip: { cmd: 'RUN pip install -r requirements.txt', cost: 70, mounted: 25, reads: [], needs: ['req', 'src'], missing: 'requirements.txt' },
  cmp: { cmd: 'RUN python -m compileall src', cost: 2, reads: [], needs: ['src'], missing: 'src/' },
};
const START = ['apt', 'req', 'src', 'pip', 'cmp'];
const WHY = { base: 'new base image digest', apt: 'command text changed', req: 'requirements.txt changed', src: 'a source file changed' };

/** Returns one row per step: { id, cmd, state: 'cached' | 'run' | 'fail' | 'skip', time, cold, why } */
export function build(order, change, cacheMount) {
  let missed = false;
  let failed = false;
  const seen = [];
  return ['base', ...order].map((id) => {
    const s = STEPS[id] || BASE;
    const own = s.reads.includes(change);
    const row = { id, cmd: s.cmd, cold: s.cost, time: 0, state: 'cached', why: '' };
    if (failed) row.state = 'skip';
    else if (s.needs && !s.needs.some((n) => seen.includes(n))) { failed = true; row.state = 'fail'; row.why = `${s.missing} is not in the image yet`; }
    else if (missed || own) {
      row.state = 'run';
      row.time = cacheMount && s.mounted ? s.mounted : s.cost;
      row.why = missed ? 'an earlier step was rebuilt' : WHY[change];
      missed = true;
    }
    seen.push(id);
    return row;
  });
}

export default function (lab) {
  let order = [...START];
  let picked = 'src';
  const ROW = 54;
  const s = lab.canvas({ height: ROW * 6 + 8, label: 'Dockerfile steps in order, each marked as cached or rebuilt with its duration' });
  const change = lab.select({
    label: 'Changed since the last build', value: 'src',
    options: [['src', 'A source file'], ['req', 'requirements.txt'], ['apt', 'The apt-get line'], ['base', 'The base image'], ['none', 'Nothing']],
  });
  const shift = (d) => {
    const i = order.indexOf(picked), j = i + d;
    if (j < 0 || j >= order.length) return;
    [order[i], order[j]] = [order[j], order[i]];
  };
  lab.button('Move step up', () => shift(-1));
  lab.button('Move step down', () => shift(1), { primary: true });
  lab.button('Reset', () => { order = [...START]; picked = 'src'; });
  const mount = lab.toggle({ label: 'Cache mount on pip install' });
  const total = lab.readout('This build');
  const cold = lab.readout('From scratch');
  const hits = lab.readout('Steps reused');

  s.pointer({ onDown(x, y) { const id = order[Math.floor((y - 4) / ROW) - 1]; if (!id) return false; picked = id; return true; } });

  lab.draw(() => {
    const ctx = s.clear();
    const c = lab.colors;
    const rows = build(order, change.value, mount.value);
    const x0 = 34, w = s.w - x0 - 8;
    rows.forEach((r, i) => {
      const y = 4 + i * ROW;
      if (r.id === picked) {
        ctx.fillStyle = c.surface; ctx.strokeStyle = c.accent; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.roundRect(1, y + 1, s.w - 2, ROW - 4, 5); ctx.fill(); ctx.stroke();
      }
      s.text(String(i + 1), 17, y + 21, { color: c.ink3, align: 'center' });
      ctx.font = `500 ${s.w < 420 ? 12 : 14}px "JetBrains Mono Variable", ui-monospace, Consolas, monospace`;
      ctx.fillStyle = r.state === 'skip' ? c.ink3 : c.ink; ctx.textAlign = 'left';
      ctx.fillText(r.cmd, x0, y + 21);
      const by = y + 30, bh = 11;
      const full = (r.cold / 70) * w * 0.62;
      if (r.state === 'cached') {
        ctx.strokeStyle = c.c1; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.strokeRect(x0, by, Math.max(full, 3), bh); ctx.setLineDash([]);
        s.text('cached', x0 + Math.max(full, 3) + 8, by + 10, { color: c.ink2, size: 12.5 });
      } else if (r.state === 'run') {
        const len = Math.max((r.time / 70) * w * 0.62, 3);
        ctx.fillStyle = c.c2; ctx.fillRect(x0, by, len, bh);
        const label = `${r.time} s`;
        s.text(label, x0 + len + 8, by + 10, { size: 12.5, weight: 650 });
        ctx.font = '400 12.5px "Source Sans 3 Variable", "Segoe UI", sans-serif';
        const nx = x0 + len + 46;
        if (nx + ctx.measureText(r.why).width < s.w - 6) s.text(r.why, nx, by + 10, { color: c.ink2, size: 12.5 });
      } else if (r.state === 'fail') s.text(`fails: ${r.why}`, x0, by + 10, { color: c.c2, size: 12.5, weight: 650 });
      else s.text('not reached', x0, by + 10, { color: c.ink3, size: 12.5 });
    });
    const failed = rows.some((r) => r.state === 'fail');
    const sum = (k) => rows.reduce((a, r) => a + r[k], 0);
    total(failed ? 'fails' : `${sum('time')} s`);
    cold(`${sum('cold')} s`);
    hits(`${rows.filter((r) => r.state === 'cached').length} of ${rows.length}`);
  });
  lab.legend([['c1', 'Reused from cache (dashed: time saved)'], ['c2', 'Rebuilt']]);
}
