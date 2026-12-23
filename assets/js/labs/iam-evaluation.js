// AWS policy evaluation for a role session calling s3:GetObject, following "How AWS enforcement code logic
// evaluates requests" in the IAM User Guide. The function is pure so that it can be tested on its own.
const LONG = { scp: 'service control policy', rcp: 'resource control policy', res: 'resource-based policy', id: 'identity-based policy', bound: 'permissions boundary', sess: 'session policy' };
const AN = { id: 'an' };

export function evaluate({ cross, org, res, id, bound, sess }) {
  const rows = [];
  let stop = null;
  const add = (key, name, state, note) => rows.push({ key, name, state, note });
  const fail = (key, explicit) => { stop ||= { key, explicit }; };
  // 1. One explicit Deny in any applicable policy ends the evaluation.
  const denies = [['scp', org === 'scpdeny'], ['rcp', org === 'rcpdeny'], ['res', res === 'deny'], ['id', id === 'deny'], ['bound', bound === 'deny'], ['sess', sess === 'deny']].filter((d) => d[1]).map((d) => d[0]);
  if (denies.length) {
    add('deny', 'Explicit deny in any policy', 'stop', `Deny found in the ${LONG[denies[0]]}`);
    fail(denies[0], true);
  } else add('deny', 'Explicit deny in any policy', 'pass', 'No Deny statement matches');

  const gate = (key, name, ok, yes, no) => {
    if (stop && !cross) add(key, name, 'skip', 'Not reached');
    else if (denies.length) add(key, name, 'skip', 'Not reached');
    else if (ok) add(key, name, 'pass', yes);
    else { add(key, name, 'stop', no); fail(key, false); }
  };
  const rcp = () => gate('rcp', 'Resource control policy', true, 'RCPFullAWSAccess always allows');
  const scp = () => gate('scp', 'Service control policy', org !== 'scpnone', 'Allows the action', 'No statement allows the action');
  const cap = (key, name, v) => gate(key, name, v !== 'silent', v === 'none' ? 'None set, so no limit' : 'Allows the action', 'Does not allow the action');
  const names = { root: 'account', role: 'role ARN', session: 'session ARN' };

  if (cross) {
    rows.push({ head: "Caller's account" });
    scp();
    gate('id', 'Identity policy', id === 'allow', 'Allows the action', 'No statement allows the action');
    cap('bound', 'Permissions boundary', bound);
    cap('sess', 'Session policy', sess);
    rows.push({ head: "Bucket's account" });
    rcp();
    gate('res', 'Resource policy', !!names[res], `Allows the caller's ${names[res]}`, 'Does not name the caller');
    return { rows, allowed: !stop, stop };
  }
  rcp();
  scp();
  // 2. In one account a resource policy can grant by itself. How far that grant reaches depends on the principal it names.
  if (stop) add('res', 'Resource policy', 'skip', 'Not reached');
  else if (res === 'session') add('res', 'Resource policy', 'grant', 'Grants to this very session: done');
  else if (res === 'role') add('res', 'Resource policy', 'grant', 'Grants to the role ARN');
  else add('res', 'Resource policy', 'pass', res === 'root' ? 'Names the account: IAM policies decide' : 'Grants nothing: IAM policies decide');
  if (!stop && res === 'session') {
    [['id', 'Identity policy'], ['bound', 'Permissions boundary'], ['sess', 'Session policy']].forEach(([k, n]) => add(k, n, 'skip', 'Only a Deny would matter here'));
    return { rows, allowed: true, stop };
  }
  if (!stop && res === 'role') add('id', 'Identity policy', 'skip', 'Not needed, the grant exists already');
  else gate('id', 'Identity policy', id === 'allow', 'Allows the action', 'No statement allows the action');
  cap('bound', 'Permissions boundary', bound);
  cap('sess', 'Session policy', sess);
  return { rows, allowed: !stop, stop };
}
export const message = (stop) => (!stop ? 'none' : stop.explicit ? `with an explicit deny in ${AN[stop.key] || 'a'} ${LONG[stop.key]}` : `because no ${LONG[stop.key]} allows the s3:GetObject action`);

export default function (lab) {
  const s = lab.canvas({ height: 414, label: 'The policy checks in order, with the one that decides the request' });
  const pick = (label, options, value) => lab.select({ label, options, value });
  const caps = [['none', 'None attached'], ['allow', 'Allows the action'], ['silent', 'Does not mention it'], ['deny', 'Denies it']];
  const where = pick('Role and bucket', [['same', 'Same account'], ['cross', 'Different accounts']], 'same');
  const org = pick('Organization', [['ok', 'SCP and RCP allow'], ['scpnone', 'SCP does not allow it'], ['scpdeny', 'SCP denies it'], ['rcpdeny', 'RCP denies it']], 'ok');
  const res = pick('Resource policy (bucket)', [['none', 'No matching statement'], ['root', 'Allows the account'], ['role', 'Allows the role ARN'], ['session', 'Allows the session ARN'], ['deny', 'Denies it']], 'none');
  const id = pick('Identity policy (role)', [['allow', 'Allows the action'], ['silent', 'Does not mention it'], ['deny', 'Denies it']], 'allow');
  const bound = pick('Permissions boundary', caps, 'silent');
  const sess = pick('Session policy', caps, 'none');
  const verdict = lab.readout('Decision');
  const err = lab.readout('Error message ends');

  lab.draw(() => {
    const c = lab.colors;
    const r = evaluate({ cross: where.value === 'cross', org: org.value, res: res.value, id: id.value, bound: bound.value, sess: sess.value });
    const ctx = s.clear();
    const W = Math.min(s.w, 720), x0 = (s.w - W) / 2;
    const look = { pass: [c.c1, 'pass'], grant: [c.c3, 'grants'], stop: [c.c2, 'stops here'], skip: [c.ink3, 'skipped'] };
    let y = 6;
    const H = where.value === 'cross' ? 43 : 47;
    s.text('Role session calls s3:GetObject', x0 + 4, y + 12, { weight: 650, size: 14 });
    y += 26;
    let prev = null;
    r.rows.forEach((row) => {
      if (row.head) { s.text(row.head, x0 + 4, y + 13, { color: c.ink2, size: 12.5, weight: 650 }); y += 21; prev = null; return; }
      const [col, tag] = look[row.state], on = row.state !== 'skip';
      if (prev != null) { ctx.strokeStyle = on ? c.ink3 : c.line2; ctx.lineWidth = 1.5; ctx.setLineDash(on ? [] : [3, 4]); ctx.beginPath(); ctx.moveTo(x0 + 18, prev); ctx.lineTo(x0 + 18, y); ctx.stroke(); ctx.setLineDash([]); }
      ctx.beginPath(); ctx.roundRect(x0 + 1, y, W - 2, H - 7, 6);
      ctx.fillStyle = on ? lab.mix(c.bg, col, row.state === 'pass' ? 0.07 : 0.17) : c.bg; ctx.fill();
      ctx.lineWidth = row.state === 'stop' || row.state === 'grant' ? 2 : 1.2; ctx.strokeStyle = on ? col : c.line2; ctx.stroke();
      const cx = x0 + 18, cy = y + (H - 7) / 2;
      ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath();
      if (row.state === 'stop') { ctx.moveTo(cx - 5, cy - 5); ctx.lineTo(cx + 5, cy + 5); ctx.moveTo(cx + 5, cy - 5); ctx.lineTo(cx - 5, cy + 5); }
      else if (on) { ctx.moveTo(cx - 6, cy); ctx.lineTo(cx - 1, cy + 5); ctx.lineTo(cx + 7, cy - 5); }
      else { ctx.moveTo(cx - 5, cy); ctx.lineTo(cx + 5, cy); }
      ctx.stroke();
      s.text(row.name, x0 + 36, y + 16, { size: 13.5, weight: 600, color: on ? c.ink : c.ink2 });
      s.text(row.note, x0 + 36, y + 32, { size: 12.5, color: c.ink2 });
      s.text(tag, x0 + W - 12, y + 16, { size: 12.5, weight: 600, align: 'right', color: on ? c.ink : c.ink2 });
      prev = y + H - 7;
      y += H;
    });
    const col = r.allowed ? c.c3 : c.c2;
    ctx.beginPath(); ctx.roundRect(x0 + 1, y + 2, W - 2, 32, 6); ctx.fillStyle = lab.mix(c.bg, col, 0.25); ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
    s.text(r.allowed ? 'Allowed' : `Denied by the ${LONG[r.stop.key]}`, x0 + W / 2, y + 18, { align: 'center', base: 'middle', size: 14.5, weight: 650 });
    verdict(r.allowed ? 'allowed' : r.stop.explicit ? 'explicit deny' : 'implicit deny');
    err(message(r.stop));
  });
}
