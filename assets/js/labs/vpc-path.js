// Follow a connection through the page's reference VPC: longest-prefix route lookup, then security group
// (stateful) and network ACL (stateless, so return traffic to ephemeral ports needs its own rule).
const FLOWS = [
  ['egress', 'App calls an API on the internet'],
  ['s3', 'App reads an object from S3'],
  ['db', 'App queries the database'],
  ['web', 'User opens the website'],
  ['direct', 'Outsider connects to the app directly'],
  ['dbout', 'Database connects to the internet'],
];
function trace(flow, nat, gwe, eph) {
  const reply = (then) => (eph
    ? { steps: ['Reply returns. Security group: allowed, because it tracks the connection.', 'Network ACL: allowed by the inbound rule for ports 1024-65535.', ...then], ok: true }
    : { steps: ['Reply returns. Network ACL: no inbound rule for ports 1024-65535 from outside the VPC, so it is dropped.', 'The app sees a timeout, not an error.'], ok: false });
  switch (flow) {
    case 'egress': {
      const a = ['Private route table: only 0.0.0.0/0 matches.'];
      if (!nat) return { path: ['app'], ok: false, steps: ['Private route table: no default route without a NAT gateway.', 'No matching route, so the packet is dropped.'], cost: 'none' };
      const r = reply(['Connection works. Nobody outside can open one the other way.']);
      return { path: ['app', 'nat', 'igw', 'net'], ok: r.ok, steps: [...a, 'Target is the NAT gateway, which rewrites the source to its public address.', 'Public route table: 0.0.0.0/0 goes to the internet gateway.', ...r.steps], cost: '$0.045 NAT + $0.09 egress' };
    }
    case 's3': {
      if (gwe) { const r = reply(['Traffic never reaches the NAT gateway.']); return { path: ['app', 'gwe', 's3'], ok: r.ok, steps: ['Private route table: the S3 prefix list is more specific than 0.0.0.0/0, so it wins.', 'Target is the gateway endpoint.', ...r.steps], cost: '$0' }; }
      if (!nat) return { path: ['app'], ok: false, steps: ['Private route table: no S3 prefix list and no default route.', 'No matching route, so the packet is dropped.'], cost: 'none' };
      const r = reply(['It works, but every byte pays the NAT processing fee.']);
      return { path: ['app', 'nat', 'igw', 's3'], ok: r.ok, steps: ['Private route table: only 0.0.0.0/0 matches the S3 address.', 'NAT gateway, then internet gateway. The traffic stays on the AWS network.', ...r.steps], cost: '$0.045 NAT' };
    }
    case 'db': return { path: ['app', 'db'], ok: true, steps: ['Private route table: 10.0.0.0/16 local matches.', 'Database security group: port 5432 allowed from the app security group.', 'Reply uses the local route. The ACL admits traffic from inside the VPC.'], cost: '$0 same AZ, $0.02 across AZs' };
    case 'web': return { path: ['net', 'igw', 'alb', 'app'], ok: true, steps: ['Internet gateway delivers to the public address of the load balancer.', 'Load balancer security group: 443 allowed from anywhere.', 'The load balancer opens a second connection to the app over the local route.', 'App security group: 8080 allowed from the load balancer security group.'], cost: '$0.09 egress on the response' };
    case 'direct': return { path: ['net'], ok: false, steps: ['The app has only a private address (10.0.16.x), which is not routable on the internet.', 'A NAT gateway does not accept inbound connections, so there is no way in.'], cost: 'none' };
    default: return { path: ['db'], ok: false, steps: ['Isolated route table: 10.0.0.0/16 local is the only route.', 'No route matches a public address, so the packet is dropped, with or without a NAT gateway.'], cost: 'none' };
  }
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, height: 380, label: 'Diagram of a VPC with public, private and isolated subnets and the path a packet takes' });
  const t = lab.canvas({ parent: right, height: 310, label: 'Step by step decisions along the path' });
  const flow = lab.select({ label: 'Connection', options: FLOWS, value: 's3' });
  const nat = lab.toggle({ label: 'NAT gateway', value: true });
  const gwe = lab.toggle({ label: 'S3 gateway endpoint', value: false });
  const eph = lab.toggle({ label: 'ACL allows return ports', value: true });
  const verdict = lab.readout('Result');
  const price = lab.readout('Per GB');

  lab.draw(() => {
    const c = lab.colors, r = trace(flow.value, nat.value, gwe.value, eph.value);
    const ctx = s.clear(), W = s.w;
    const rect = (x, y, w, h, stroke, fill, dash) => { ctx.setLineDash(dash || []); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.roundRect(x, y, w, h, 6); if (fill) { ctx.fillStyle = fill; ctx.fill(); } ctx.strokeStyle = stroke; ctx.stroke(); ctx.setLineDash([]); };
    rect(2, 78, W - 4, 298, c.ink3);
    s.text('VPC 10.0.0.0/16', 10, 96, { color: c.ink2, size: 12 });
    const ROWS = [['Public 10.0.0.0/24', 106, c.c1], ['Private 10.0.16.0/20', 196, c.c2], ['Isolated 10.0.64.0/24', 286, c.c3]];
    ROWS.forEach(([, y, col]) => {
      rect(12, y, W - 24, 82, col, lab.mix(c.bg, col, 0.1));
    });
    const N = {
      net: [W * 0.19, 24, 'Internet'], s3: [W * 0.81, 24, 'Amazon S3'], igw: [W * 0.5, 78, 'Internet gateway'],
      alb: [W * 0.19, 154, 'Load balancer'], nat: [W * 0.5, 154, 'NAT gateway'],
      app: [W * 0.19, 246, 'App'], gwe: [W * 0.81, 246, 'S3 endpoint'], db: [W * 0.19, 336, 'Database'],
    };
    const dead = { nat: !nat.value, gwe: !gwe.value };
    const col = r.ok ? c.accent : c.c2;
    for (let i = 1; i < r.path.length; i++) {
      const [x1, y1] = N[r.path[i - 1]], [x2, y2] = N[r.path[i]];
      const a = Math.atan2(y2 - y1, x2 - x1), k = Math.min(Math.abs(47 / Math.cos(a)), Math.abs(17 / Math.sin(a)));
      s.arrow(x1, y1, x2 - k * Math.cos(a), y2 - k * Math.sin(a), col, 3, 11);
    }
    // Labels go over the arrows, on a patch of the row colour, so a path never strikes through them.
    ROWS.forEach(([name, y, tint]) => {
      s.font(12);
      ctx.fillStyle = lab.mix(c.bg, tint, 0.1);
      ctx.fillRect(17, y + 4, ctx.measureText(name).width + 6, 16);
      s.text(name, 20, y + 16, { color: c.ink2, size: 12 });
    });
    for (const [id, [x, y, name]] of Object.entries(N)) {
      const on = r.path.includes(id);
      const w = id === 'igw' ? 104 : Math.min(104, W * 0.29);
      rect(x - w / 2, y - 15, w, 30, on ? col : c.line2, on ? lab.mix(c.bg, col, 0.16) : c.surface, dead[id] ? [4, 4] : null);
      s.text(name, x, y + 1, { align: 'center', base: 'middle', size: 12, weight: on ? 650 : 400, color: dead[id] ? c.ink3 : c.ink });
    }
    if (!r.ok) {
      const [x, y] = N[r.path[r.path.length - 1]], X = r.path.length > 1 ? N.app[0] : x, Y = r.path.length > 1 ? N.app[1] : y;
      ctx.strokeStyle = c.c2; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(X + 50, Y - 24); ctx.lineTo(X + 64, Y - 10); ctx.moveTo(X + 64, Y - 24); ctx.lineTo(X + 50, Y - 10); ctx.stroke();
    }

    const tx = t.clear();
    let y = 22;
    r.steps.forEach((step, i) => {
      const last = i === r.steps.length - 1;
      t.dot(12, y - 5, 10, last ? col : c.ink3, false);
      t.text(String(i + 1), 12, y - 5, { color: c.bg, align: 'center', base: 'middle', size: 12, weight: 650 });
      t.font(14);
      let line = '';
      for (const word of step.split(' ')) { if (line && tx.measureText(`${line} ${word}`).width > t.w - 34) { t.text(line, 32, y, { size: 14 }); y += 19; line = word; } else line = line ? `${line} ${word}` : word; }
      t.text(line, 32, y, { size: 14 });
      y += 31;
    });
    verdict(r.ok ? 'connects' : 'fails');
    price(r.cost);
  });
}
