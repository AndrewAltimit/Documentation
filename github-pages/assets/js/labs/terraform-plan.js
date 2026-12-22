// Computes a Terraform-style plan for five resources and walks the apply graph.
// Ordering follows Terraform's own destroy rules (hashicorp/terraform, docs/destroying.md):
//   - create or update a resource after everything it refers to;
//   - destroy it before anything it refers to is destroyed, recreated or updated;
//   - with create_before_destroy the old object goes last, after its dependents have moved to the new one,
//     and the setting is inherited by every dependency.
// Which arguments force replacement follows the AWS provider schema. Durations are illustrative.
const R = {
  vpc: { name: 'aws_vpc.main', deps: [], t: { create: 6, update: 3, destroy: 4 } },
  subnet: { name: 'aws_subnet.app', deps: ['vpc'], t: { create: 6, update: 3, destroy: 4 } },
  sg: { name: 'aws_security_group.web', deps: ['vpc'], t: { create: 6, update: 3, destroy: 4 } },
  instance: { name: 'aws_instance.web', deps: ['subnet', 'sg'], t: { create: 30, update: 6, destroy: 40 } },
  record: { name: 'aws_route53_record.web', deps: ['instance'], t: { create: 30, update: 30, destroy: 30 } },
};
const IDS = Object.keys(R);
const above = (id) => R[id].deps.flatMap((d) => [d, ...above(d)]);
const makes = (a) => a === 'create' || a === 'replace';

/** Diff configuration against refreshed state. Returns {id: {action, why}}. */
export function plan({ instance = 'same', sg = 'same', subnet = 'same', world = 'applied' }) {
  const p = {};
  const set = (id, action, why = '') => { p[id] = { action, why }; };
  if (world === 'destroy') { IDS.forEach((id) => set(id, 'destroy', 'terraform destroy')); return p; }
  if (world === 'empty') { IDS.forEach((id) => set(id, 'create', 'not in state')); if (instance === 'gone') { set('instance', 'no-op', 'no block, not in state'); set('record', 'no-op', 'no block, not in state'); } return p; }
  set('vpc', 'no-op');
  set('subnet', { same: 'no-op', tags: 'update', cidr: 'replace' }[subnet], { same: '', tags: 'tags', cidr: 'cidr forces new' }[subnet]);
  set('sg', { same: 'no-op', tags: 'update', name: 'replace' }[sg], { same: '', tags: 'tags', name: 'name forces new' }[sg]);
  const lost = world === 'lost';
  if (instance === 'gone') { set('instance', lost ? 'no-op' : 'destroy', lost ? 'already gone' : 'block removed'); set('record', 'destroy', 'block removed'); return p; }
  if (lost) set('instance', 'create', 'refresh: not found');
  else if (instance === 'ami') set('instance', 'replace', 'ami forces new');
  else if (subnet === 'cidr') set('instance', 'replace', 'new subnet_id forces new');
  else if (instance === 'type') set('instance', 'update', sg === 'name' ? 'type, security group ids' : 'instance_type');
  else if (sg === 'name') set('instance', 'update', 'vpc_security_group_ids');
  else set('instance', 'no-op');
  set('record', makes(p.instance.action) ? 'update' : 'no-op', makes(p.instance.action) ? 'new private_ip' : '');
  return p;
}

/** Order the operations and time them. Returns [{id, op, after, start, end, status}]; status is 'cycle' if no order exists. */
export function schedule(p, cfg) {
  // Dependencies inherit the setting from configuration; a deleted instance keeps its own, which is recorded in state.
  const cbd = (id) => cfg.cbd && (id === 'instance' || (id !== 'record' && cfg.instance !== 'gone'));
  const ops = [];
  IDS.forEach((id) => {
    const a = p[id].action;
    if (a === 'destroy' || a === 'replace') ops.push({ id, op: 'destroy' });
    if (makes(a)) ops.push({ id, op: 'create' });
    if (a === 'update') ops.push({ id, op: 'update' });
  });
  const D = (id) => ops.find((o) => o.id === id && o.op === 'destroy');
  const W = (id) => ops.find((o) => o.id === id && o.op !== 'destroy');
  ops.forEach((o) => { o.after = new Set(); o.t = R[o.id].t[o.op]; });
  const edge = (first, then) => { if (first && then) then.after.add(first); };
  IDS.forEach((id) => {
    if (cbd(id)) edge(W(id), D(id)); else edge(D(id), W(id));
    above(id).forEach((dep) => {
      edge(W(dep), W(id));                                           // references: dependency first
      edge(D(id), D(dep));                                           // destroys run in reverse
      if (cbd(dep)) edge(W(id), D(dep)); else edge(D(dep), W(id));   // move over to the new one before the old one goes
      if (cbd(id)) edge(W(dep), D(id)); else edge(D(id), W(dep));
    });
  });
  if (p.instance.action === 'update' && p.instance.why.includes('type')) W('instance').t = 60; // stop, resize, start
  // AWS will not delete a security group that a live instance still uses.
  const stuck = D('sg') && !cbd('sg') && W('instance')?.op === 'update' ? D('sg') : null;
  const place = (o) => {
    if (o.end !== undefined) return o;
    if (o.open) throw new Error('cycle');
    o.open = true;
    const before = [...o.after].map(place);
    o.start = Math.max(0, ...before.map((b) => b.end));
    o.status = before.some((b) => b.status !== 'ok') ? 'skipped' : o === stuck ? 'failed' : 'ok';
    o.end = o.start + (o.status === 'failed' ? 45 : o.t);
    return o;
  };
  try { ops.forEach(place); } catch { ops.forEach((o) => { o.status = 'cycle'; }); return ops; }
  return ops.sort((a, b) => a.start - b.start || a.end - b.end);
}

/** Seconds during apply in which no web instance is running. */
export function downtime(p, ops) {
  const at = (op) => ops.find((o) => o.id === 'instance' && o.op === op && o.status === 'ok');
  if (p.instance.action === 'replace') return Math.max(0, at('create').end - at('destroy').start);
  if (p.instance.action === 'update' && p.instance.why.includes('type')) return at('update')?.t ?? 0;
  return 0;
}

const SIGN = { create: '+', update: '~', destroy: '-', replace: '-/+', 'no-op': '' };
const KEY = { create: 'c3', update: 'c2', destroy: 'c8', replace: 'c5', 'no-op': 'line2' };

export default function (lab) {
  const [a, b] = lab.row(2);
  const g = lab.canvas({ parent: a, height: 356, label: 'Dependency graph of five resources, each marked with its planned action' });
  const s = lab.canvas({ parent: b, height: 356, label: 'Order and duration of the operations during apply' });
  const inst = lab.select({ label: 'aws_instance block', value: 'ami', options: [['same', 'Unchanged'], ['type', 'New instance_type'], ['ami', 'New ami'], ['gone', 'Delete it and the record']] });
  const sg = lab.select({ label: 'aws_security_group block', options: [['same', 'Unchanged'], ['tags', 'New tags'], ['name', 'New name']] });
  const sub = lab.select({ label: 'aws_subnet block', options: [['same', 'Unchanged'], ['tags', 'New tags'], ['cidr', 'New cidr_block']] });
  const world = lab.select({ label: 'State and reality', options: [['applied', 'Applied earlier'], ['empty', 'Nothing exists yet'], ['lost', 'Instance deleted by hand'], ['destroy', 'Run terraform destroy']] });
  const cbd = lab.toggle({ label: 'create_before_destroy on the instance' });
  const total = lab.readout('Plan');
  const gap = lab.readout('Web server down for');
  const result = lab.readout('Apply');
  lab.legend([['c3', '+ create'], ['c2', '~ update in place'], ['c5', '-/+ or +/- replace'], ['c8', '- destroy']]);

  lab.draw(() => {
    const c = lab.colors;
    const cfg = { instance: inst.value, sg: sg.value, subnet: sub.value, world: world.value, cbd: cbd.value };
    const p = plan(cfg), ops = schedule(p, cfg);

    // the graph
    let ctx = g.clear();
    g.text('Plan: arrow means "needed by"', 2, 14, { color: c.ink2 });
    const half = (g.w - 12) / 2, mid = Math.min(g.w - 4, 230), H = 56;
    const at = { vpc: [(g.w - mid) / 2, 26, mid], subnet: [1, 112, half], sg: [g.w - half - 1, 112, half], instance: [(g.w - mid) / 2, 198, mid], record: [(g.w - mid) / 2, 284, mid] };
    IDS.forEach((id) => R[id].deps.forEach((d) => {
      const [x1, y1, w1] = at[d], [x2, y2, w2] = at[id];
      const side = d === 'subnet' || id === 'subnet' ? 0.3 : d === 'sg' || id === 'sg' ? 0.7 : 0.5;
      const from = x1 + w1 * (d === 'vpc' ? side : 0.5), to = x2 + w2 * (id === 'instance' ? side : 0.5);
      g.arrow(from, y1 + H + 2, to, y2 - 3, c.ink3, 1.5, 8);
    }));
    IDS.forEach((id) => {
      const [x, y, w] = at[id], { action, why } = p[id], col = c[KEY[action]], quiet = action === 'no-op';
      const own = (op) => ops.find((o) => o.id === id && o.op === op);
      const hot = action === 'replace' && own('destroy').after.has(own('create'));
      ctx.beginPath(); ctx.roundRect(x, y, w, H, 6);
      ctx.fillStyle = quiet ? c.surface : lab.mix(c.bg, col, 0.16); ctx.fill();
      ctx.strokeStyle = col; ctx.lineWidth = quiet ? 1.2 : 2; ctx.stroke();
      const sign = hot ? '+/-' : SIGN[action];
      const short = w < 200 ? R[id].name.replace('aws_security_group', 'security_group') : R[id].name;
      g.text(short, x + 10, y + 22, { size: w < 200 ? 12 : 13, weight: 650 });
      const line = quiet ? why || 'no changes' : why;
      g.text(sign ? `${sign}  ${line}` : line, x + 10, y + 43, { size: 12, color: c.ink2 });
    });

    // the apply timeline
    ctx = s.clear();
    s.text('Apply: operations in order (illustrative seconds)', 2, 14, { color: c.ink2, size: s.w < 330 ? 12 : 13 });
    if (!ops.length) s.text('No changes. Nothing to run.', s.w / 2, 170, { align: 'center', color: c.ink2 });
    else if (ops[0].status === 'cycle') {
      s.text('Error: Cycle', s.w / 2, 110, { align: 'center', weight: 650, color: c.c8 });
      ['The deleted instance is still marked', 'create_before_destroy in state, so it must', 'outlive the replacement it blocks.', '', 'Apply the deletion first, then the', 'replacement, as two changes.'].forEach((t, i) => s.text(t, s.w / 2, 138 + i * 20, { align: 'center', color: c.ink2 }));
    } else {
      const L = 128, right = s.w - 34, T = 30, rowH = 36, end = Math.max(...ops.map((o) => o.end));
      const X = (t) => L + (t / end) * (right - L), base = T + ops.length * rowH + 4;
      ctx.lineWidth = 1;
      lab.ticks(0, end, s.w < 380 ? 3 : 5).forEach((t) => { ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(X(t), T); ctx.lineTo(X(t), base); ctx.stroke(); s.text(`${t}`, X(t), base + 16, { size: 12, align: 'center', color: c.ink2 }); });
      s.text('s', right + 14, base + 16, { size: 12, color: c.ink2 });
      ops.forEach((o, i) => {
        const y = T + i * rowH + 6, h = rowH - 12, col = c[KEY[o.op]], w = Math.max(4, X(o.end) - X(o.start));
        s.text(`${SIGN[o.op]} ${{ sg: 'security group' }[o.id] || o.id}`, 2, y + h / 2, { base: 'middle', color: o.status === 'skipped' ? c.ink3 : c.ink });
        ctx.beginPath(); ctx.roundRect(X(o.start), y, w, h, 4);
        ctx.fillStyle = lab.mix(c.bg, col, o.status === 'ok' ? 0.32 : 0.06); ctx.fill();
        ctx.strokeStyle = o.status === 'skipped' ? c.ink3 : col; ctx.lineWidth = 1.6; ctx.setLineDash(o.status === 'ok' ? [] : [4, 4]); ctx.stroke(); ctx.setLineDash([]);
        const tag = o.status === 'failed' ? 'still in use' : o.status === 'skipped' ? 'not run' : `${o.t}`;
        const inside = w > (o.status === 'failed' ? 72 : o.status === 'skipped' ? 52 : 26);
        const before = !inside && X(o.end) + 60 > s.w && o.status !== 'ok';
        s.text(tag, inside ? X(o.start) + w / 2 : before ? X(o.start) - 5 : X(o.end) + 5, y + h / 2, { size: 12, base: 'middle', align: inside ? 'center' : before ? 'right' : 'left' });
      });
    }

    const n = (...k) => IDS.filter((id) => k.includes(p[id].action)).length;
    total(ops.length ? `${n('create', 'replace')} to add, ${n('update')} to change, ${n('destroy', 'replace')} to destroy` : 'no changes');
    const failed = ops.some((o) => o.status === 'failed'), cycle = ops[0]?.status === 'cycle';
    const off = p.instance.action === 'destroy' ? 'good' : world.value === 'lost' && p.instance.action === 'create' ? 'already down' : null;
    gap(cycle ? 'n/a' : off || (world.value === 'empty' || cfg.instance === 'gone' ? 'n/a' : `${downtime(p, ops)} s`));
    result(!ops.length ? 'nothing to do' : cycle ? 'refused: dependency cycle' : failed ? 'fails: the security group is still in use' : `completes in ${Math.max(...ops.map((o) => o.end))} s`);
  });
}
