// A commit graph with refs and HEAD, following the rules of the real commands:
//   merge        already up to date / fast-forward / new two-parent commit
//   rebase       replay the non-merge commits of target..HEAD, oldest first, skipping
//                patches the target already has and reusing commits already in place
//   cherry-pick  copy one commit's patch; reset moves the branch only
// Commits are never deleted. Every commit touches its own file, so nothing conflicts.
const NAMES = ['main', 'feature', 'fix', 'docs'];
const LETTERS = 'ABCDEFGHIJKLNOPQRSTUVWXYZ';

export class Repo {
  constructor() { this.commits = []; this.branches = {}; this.lanes = {}; this.head = 'main'; this.patches = 0; this.merges = 0; }
  tip(b = this.head) { return this.branches[b]; }
  reach(...from) { // every commit reachable from the given ids
    const seen = new Set(), todo = from.filter((i) => i != null);
    while (todo.length) { const i = todo.pop(); if (!seen.has(i)) { seen.add(i); todo.push(...this.commits[i].parents); } }
    return seen;
  }
  add(parents, patch) {
    const id = this.commits.length;
    const depth = parents.length ? 1 + Math.max(...parents.map((p) => this.commits[p].depth)) : 0;
    const from = parents.length ? this.commits[parents[0]].depth : -1;
    const clear = (l) => !this.commits.some((c) => c.lane === l && c.depth > from);
    let lane = this.lanes[this.head] ?? 0;
    if (!clear(lane)) { lane = this.head === 'main' ? 0 : 1; while (!clear(lane)) lane++; }
    this.lanes[this.head] = lane;
    const copies = patch == null ? 0 : this.commits.filter((c) => c.patch === patch).length;
    const letter = (p) => LETTERS[p % LETTERS.length] + (p >= LETTERS.length ? Math.floor(p / LETTERS.length) + 1 : '');
    const name = patch == null ? `M${++this.merges}` : letter(patch) + (copies > 2 ? `′${copies}` : '′'.repeat(copies));
    this.commits.push({ id, parents, patch, depth, lane, name });
    return id;
  }
  commit() { const p = this.tip(); this.branches[this.head] = this.add(p == null ? [] : [p], this.patches++); return `new commit ${this.commits[this.tip()].name}`; }
  branch(name) { this.branches[name] = this.tip(); this.head = name; }
  merge(target) {
    const a = this.tip(), b = this.tip(target);
    if (this.reach(a).has(b)) return 'Already up to date';
    if (this.reach(b).has(a)) { this.branches[this.head] = b; return 'fast-forward: the label moved, no new commit'; }
    this.branches[this.head] = this.add([a, b], null);
    return `merge commit ${this.commits[this.tip()].name} with two parents`;
  }
  rebase(target) {
    const a = this.tip(), b = this.tip(target), up = this.reach(b);
    if (up.has(a)) { if (a === b) return 'already up to date'; this.branches[this.head] = b; return 'fast-forward: nothing to replay'; }
    const range = [...this.reach(a)].filter((i) => !up.has(i)).sort((x, y) => x - y).map((i) => this.commits[i]);
    if (this.reach(a).has(b) && range.every((c) => c.parents.length === 1)) return 'already up to date';
    const have = new Set([...up].map((i) => this.commits[i].patch));
    let cur = b, copied = 0, skipped = 0;
    for (const c of range) {
      if (c.parents.length > 1) continue;
      if (have.has(c.patch)) { skipped++; continue; }
      if (c.parents[0] === cur) { cur = c.id; continue; }
      cur = this.add([cur], c.patch); copied++;
    }
    this.branches[this.head] = cur;
    return `${copied} commit${copied === 1 ? '' : 's'} replayed as copies${skipped ? `, ${skipped} already there` : ''}`;
  }
  pick(id) {
    const c = this.commits[id];
    if (c.patch == null) return 'refused: a merge needs -m to choose a parent';
    if ([...this.reach(this.tip())].some((i) => this.commits[i].patch === c.patch)) return `stops: ${this.head} already has this change`;
    this.branches[this.head] = this.add([this.tip()], c.patch);
    return `${this.commits[this.tip()].name} is a copy of ${c.name}`;
  }
  reset(id) {
    if (id === this.tip()) return `${this.head} is already there`;
    const before = this.reach(...Object.values(this.branches)).size, live = this.reach(...Object.values(this.branches)).has(id);
    this.branches[this.head] = id;
    const lost = before - this.reach(...Object.values(this.branches)).size;
    return !live ? 'recovered: the commits were still there' : lost > 0 ? `${lost} commit${lost > 1 ? 's' : ''} left without a branch` : `${this.head} moved`;
  }
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.42, minHeight: 300, maxHeight: 340, label: 'Commit graph with branch labels and HEAD' });
  const other = lab.select({ label: 'Other branch', options: ['main'] });
  let repo, chosen, places = [];
  const sync = (want) => {
    const names = Object.keys(repo.branches).filter((b) => b !== repo.head);
    const keep = names.includes(want) ? want : names.includes(other.value) ? other.value : names[0];
    other.input.textContent = '';
    names.forEach((b) => { const o = document.createElement('option'); o.value = o.textContent = b; other.input.append(o); });
    other.value = keep;
    branchBtn.disabled = names.length + 1 >= NAMES.length;
  };
  const run = (cmd, result, want) => { command(cmd); outcome(result); sync(want); };
  const name = () => repo.commits[chosen].name;

  lab.button('Commit', () => run('git commit', repo.commit()), { primary: true });
  const branchBtn = lab.button('Branch', () => {
    const b = NAMES.find((n) => !(n in repo.branches)), old = repo.head;
    if (!b) return;
    repo.branch(b);
    run(`git switch -c ${b}`, `new label on ${repo.commits[repo.tip()].name}`, old);
  });
  lab.button('Switch', () => { const b = other.value, old = repo.head; repo.head = b; run(`git switch ${b}`, 'HEAD moved, no commit changed', old); });
  lab.button('Merge', () => { const b = other.value; run(`git merge ${b}`, repo.merge(b)); });
  lab.button('Rebase', () => { const b = other.value; run(`git rebase ${b}`, repo.rebase(b)); });
  lab.button('Cherry-pick', () => run(`git cherry-pick ${name()}`, repo.pick(chosen)));
  lab.button('Reset', () => run(`git reset --hard ${name()}`, repo.reset(chosen)));
  lab.button('Restart', start);
  const command = lab.readout('Command');
  const outcome = lab.readout('Result');
  const picked = lab.readout('Selected');

  function start() {
    repo = new Repo();
    repo.commit(); repo.commit();
    repo.branch('feature'); repo.lanes.feature = 1;
    repo.commit(); repo.commit();
    repo.head = 'main'; repo.commit();
    repo.head = 'feature'; chosen = 4;
    run('(none yet)', 'feature and main have diverged', 'main');
  }
  start();
  s.pointer({
    onDown(x, y) {
      const hit = places.map((p, i) => [Math.hypot(p[0] - x, p[1] - y), i]).sort((a, b) => a[0] - b[0])[0];
      if (!hit || hit[0] > 24) return false;
      chosen = hit[1];
      return true;
    },
  });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), live = repo.reach(...Object.values(repo.branches));
    const lanes = 1 + Math.max(2, ...repo.commits.map((k) => k.lane)), cols = Math.max(...repo.commits.map((k) => k.depth));
    const r = s.w < 480 ? 13 : 15, pad = s.w < 480 ? 40 : 58;
    const dx = lab.clamp((s.w - 2 * pad) / Math.max(cols, 1), 2 * r + 12, 96), dy = (s.h - 24) / lanes;
    const shift = Math.min(0, s.w - 2 * pad - cols * dx); // keep the newest commits in view
    places = repo.commits.map((k) => [pad + shift + k.depth * dx, 12 + r + k.lane * dy]);
    const tone = (k) => [c.c1, c.c2, c.c3, c.c4][k.lane % 4];
    repo.commits.forEach((k) => k.parents.forEach((p, n) => {
      const [x1, y1] = places[k.id], [x0, y0] = places[p], on = live.has(k.id);
      const bend = Math.min(dx, x1 - x0) * 0.95;
      ctx.strokeStyle = on ? c.ink2 : c.line2; ctx.lineWidth = 2; ctx.setLineDash(on ? [] : [4, 5]);
      ctx.beginPath(); ctx.moveTo(x0, y0);
      if (n === 0) { ctx.bezierCurveTo(x0 + bend / 2, y0, x0 + bend / 2, y1, x0 + bend, y1); ctx.lineTo(x1, y1); } // branch off early
      else { ctx.lineTo(x1 - bend, y0); ctx.bezierCurveTo(x1 - bend / 2, y0, x1 - bend / 2, y1, x1, y1); }          // join late
      ctx.stroke();
    }));
    ctx.setLineDash([]);
    repo.commits.forEach((k) => {
      const [x, y] = places[k.id], on = live.has(k.id);
      if (k.id === chosen) { ctx.beginPath(); ctx.arc(x, y, r + 5, 0, 7); ctx.strokeStyle = c.accent; ctx.lineWidth = 2; ctx.stroke(); }
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
      ctx.fillStyle = on ? tone(k) : c.bg; ctx.fill();
      if (!on) { ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.6; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]); }
      s.text(k.name, x, y + 0.5, { align: 'center', base: 'middle', size: 13, weight: 650, color: on ? c.bg : c.ink2 });
    });
    const used = [];
    Object.keys(repo.branches).sort((a, b) => (b === repo.head) - (a === repo.head)).forEach((b) => {
      const [x, y] = places[repo.branches[b]], cur = b === repo.head, label = cur ? `HEAD → ${b}` : b;
      s.font(12.5, cur ? 700 : 500);
      const w = ctx.measureText(label).width + 12, left = lab.clamp(x - w / 2, 1, s.w - w - 1);
      let top = y + r + 8;
      while (used.some((u) => left < u[0] + u[2] + 3 && u[0] < left + w + 3 && Math.abs(top - u[1]) < 20)) top += 21;
      used.push([left, top, w]);
      ctx.beginPath(); ctx.roundRect(left, top, w, 19, 4);
      ctx.fillStyle = cur ? c.accent : c.surface; ctx.fill();
      ctx.strokeStyle = cur ? c.accent : c.line2; ctx.lineWidth = 1.2; ctx.stroke();
      s.text(label, left + w / 2, top + 10, { align: 'center', base: 'middle', size: 12.5, weight: cur ? 700 : 500, color: cur ? c.bg : c.ink });
    });
    const k = repo.commits[chosen];
    picked(`${k.name}${live.has(k.id) ? '' : ' (no branch reaches it)'}`);
  });
}
