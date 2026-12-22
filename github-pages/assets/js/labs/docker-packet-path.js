// Path of a TCP connection to a container ("web", port 80) on a user-defined bridge, Linux host,
// iptables backend, gateway mode "nat", userland proxy on (all defaults). The outcomes were checked
// against Docker Engine 29.10 with the rules Docker installs there.
const CLIENT = '192.0.2.50', HOST = '192.0.2.10', GW = '172.18.0.1', WEB = '172.18.0.2:80';

/** Returns { hops: [{ name, pkt, note, state }], ok, verdict }; state is pass, change, skip or stop. */
export function trace(from, publish, firewall) {
  const hops = [];
  const add = (name, pkt, note, state = 'pass') => hops.push({ name, pkt, note, state });
  const end = (ok, verdict) => ({ hops, ok, verdict });
  if (from === 'peer') {
    add('DNS 127.0.0.11', 'web → 172.18.0.2', 'both on network "app"', 'change');
    add('Bridge br-app', `172.18.0.3 → ${WEB}`, 'switched directly, no NAT');
    add('web', `172.18.0.3 → ${WEB}`, 'connected on the container port');
    return end(true, 'connects, published or not');
  }
  if (from === 'other') {
    add('DNS 127.0.0.11', 'web → no such name', 'names are scoped to a network', 'stop');
    add('Bridge isolation', `172.19.0.2 → ${WEB}`, 'by address: dropped in FORWARD', 'stop');
    return end(false, publish === 'all' ? 'fails; only the published 192.0.2.10:8080 works' : 'cannot resolve or route to web');
  }
  if (from === 'host') {
    const p = '127.0.0.1 → 127.0.0.1:8080';
    add('Process on the host', p, 'curl localhost:8080');
    add('INPUT on lo', p, 'ufw always accepts loopback');
    if (publish === 'none') { add('Socket lookup', p, 'nothing listens on 8080', 'stop'); return end(false, 'connection refused'); }
    add('docker-proxy', `${GW} → ${WEB}`, 'opens a second connection', 'change');
    add('web', `${GW} → ${WEB}`, 'sees the gateway as its client');
    return end(true, 'connects');
  }
  const p = `${CLIENT} → ${HOST}:8080`;
  add('LAN client', p, 'curl 192.0.2.10:8080');
  if (publish === 'all') {
    const q = `${CLIENT} → ${WEB}`;
    add('nat PREROUTING', q, 'DNAT rewrites the destination', 'change');
    add('filter INPUT (ufw)', '', 'not on this path: packet is forwarded', 'skip');
    if (firewall === 'user') { add('FORWARD: DOCKER-USER', q, 'your rule drops it', 'stop'); return end(false, 'times out'); }
    add('FORWARD: DOCKER-USER', q, 'no matching rule');
    add('FORWARD: Docker rules', q, 'port 80 of web is accepted');
    add('web', q, 'sees the real client address');
    return end(true, firewall === 'ufw' ? 'connects, despite ufw deny' : 'connects');
  }
  add('nat PREROUTING', p, publish === 'lo' ? 'rule matches only 127.0.0.1' : 'no rule for port 8080');
  if (firewall === 'ufw') { add('filter INPUT (ufw)', p, 'ufw deny 8080 drops it', 'stop'); return end(false, 'times out'); }
  add('filter INPUT (ufw)', p, 'accepted');
  add('Socket lookup', p, 'nothing listens on this address', 'stop');
  return end(false, 'connection refused');
}

export default function (lab) {
  const ROW = 62;
  const s = lab.canvas({ height: ROW * 6 + 6, label: 'Hops of a connection to a container, with source and destination address at each hop' });
  const from = lab.select({ label: 'Connect from', value: 'lan', options: [['lan', 'Machine on the LAN'], ['host', 'The Docker host itself'], ['peer', 'Container, same network'], ['other', 'Container, other network']] });
  const pub = lab.select({ label: 'Port published', value: 'all', options: [['all', '-p 8080:80'], ['lo', '-p 127.0.0.1:8080:80'], ['none', 'not published']] });
  const fw = lab.select({ label: 'Host firewall', value: 'ufw', options: [['none', 'no extra rule'], ['ufw', 'ufw deny 8080'], ['user', 'DROP in DOCKER-USER']] });
  const result = lab.readout('Result');

  lab.draw(() => {
    const ctx = s.clear();
    const c = lab.colors;
    const t = trace(from.value, pub.value, fw.value);
    const wide = s.w > 560;
    const cx = 16;
    t.hops.forEach((h, i) => {
      const y = 4 + i * ROW, my = y + 17;
      const col = h.state === 'stop' ? c.c2 : h.state === 'skip' ? c.ink3 : h.state === 'change' ? c.c4 : c.c1;
      if (i < t.hops.length - 1 && h.state !== 'stop') {
        ctx.strokeStyle = c.line2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cx, my + 8); ctx.lineTo(cx, my + ROW - 8); ctx.stroke();
      }
      if (h.state === 'stop') {
        ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx - 6, my - 6); ctx.lineTo(cx + 6, my + 6); ctx.moveTo(cx + 6, my - 6); ctx.lineTo(cx - 6, my + 6); ctx.stroke();
      } else if (h.state === 'skip') {
        ctx.fillStyle = c.bg; ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.arc(cx, my, 7, 0, 7); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
      } else s.dot(cx, my, 7, col);
      const ink = h.state === 'skip' ? c.ink2 : c.ink;
      s.text(h.name, 36, my + 5, { size: 14.5, weight: 650, color: ink });
      const mono = (txt, x, yy, color) => { ctx.font = '500 12.5px "JetBrains Mono Variable", ui-monospace, Consolas, monospace'; ctx.fillStyle = color; ctx.textAlign = 'left'; ctx.fillText(txt, x, yy); };
      if (wide) { mono(h.pkt, 220, my + 5, ink); s.text(h.note, 36, my + 24, { size: 13, color: c.ink2 }); }
      else { if (h.pkt) mono(h.pkt, 36, my + 22, ink); s.text(h.note, 36, my + (h.pkt ? 38 : 22), { size: 12.5, color: c.ink2 }); }
    });
    result(t.verdict);
  });
  lab.legend([['c1', 'Passes unchanged'], ['c4', 'Address or name translated'], ['c2', 'Stops here (cross)']]);
}
