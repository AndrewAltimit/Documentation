// Prerequisite graph of the notebook's topics. Titles and URLs mirror _data/nav.yml; the two
// Mathematics & Theory topics are split into their pages, because those are what other topics need.
// An edge [a, why] on b means "read a before b, because why". The graph is a DAG: a topic's row is
// the length of its longest prerequisite chain, so every link runs downwards.
const SECTIONS = { theory: 'Mathematics & Theory', systems: 'Systems & Engineering', platform: 'Platform & Cloud', ai: 'AI & Machine Learning', games: 'Games & Graphics', physics: 'Physics' };
const T = {
  la: ['Linear Algebra', 'theory', 'math/linear-algebra.html', []],
  prob: ['Probability & Statistics', 'theory', 'math/probability-and-statistics.html', []],
  de: ['Differential Equations', 'theory', 'math/differential-equations.html', [['la', 'linear systems are solved with eigenvalues and eigenvectors']]],
  four: ['Fourier & Signals', 'theory', 'math/fourier-and-signals.html', [['la', 'a transform is a change to an orthogonal basis']]],
  opt: ['Optimization', 'theory', 'math/optimization.html', [['la', 'gradients, Hessians and constraints are matrix objects']]],
  auto: ['Automata & Languages', 'theory', 'advanced/automata-and-formal-languages/', []],
  cplx: ['Computational Complexity', 'theory', 'advanced/complexity-theory/', [['auto', 'cost is defined on Turing machines'], ['algo', 'the classes sort problems by the running time of their algorithms']]],
  approx: ['Approximation Algorithms', 'theory', 'advanced/approximation-algorithms/', [['cplx', 'you approximate because the exact problem is NP-hard'], ['opt', 'linear programs supply the relaxations and the bounds']]],
  info: ['Information & Coding', 'theory', 'advanced/information-coding-theory/', [['prob', 'entropy is an expectation over a distribution'], ['la', 'linear codes are subspaces over finite fields']]],
  crypto: ['Cryptography Theory', 'theory', 'advanced/cryptography/', [['cplx', 'security proofs are reductions to problems assumed hard'], ['prob', 'an adversary wins with some probability']]],
  cat: ['Category & Type Theory', 'theory', 'advanced/category-and-type-theory/', [['lang', 'type systems supply the working examples']]],
  topo: ['Topology & Geometry', 'theory', 'advanced/topology-and-geometry-in-computation/', [['la', 'homology is computed by reducing matrices'], ['algo', 'the pipelines are algorithms on graphs and complexes']]],
  dst: ['Distributed Systems Theory', 'theory', 'advanced/distributed-systems-theory/', [['dist', 'it proves the limits that practical protocols work around']]],
  aim: ['Mathematics of AI', 'theory', 'advanced/ai-mathematics/', [['dl', 'it explains, with proofs, what deep networks do in practice'], ['info', 'generalisation bounds use entropy and divergence']]],

  algo: ['Algorithms & Data Structures', 'systems', 'algorithms/', []],
  net: ['Networking', 'systems', 'technology/networking/', []],
  test: ['Testing', 'systems', 'testing/', []],
  lang: ['Languages & Runtimes', 'systems', 'languages/', [['algo', 'compilers and garbage collectors are graph algorithms']]],
  db: ['Databases', 'systems', 'technology/database-design/', [['algo', 'B-trees, hashing and sorting decide how a query runs']]],
  api: ['API Design', 'systems', 'api-design/', [['net', 'HTTP semantics and latency shape every interface']]],
  sec: ['Security', 'systems', 'technology/cybersecurity/', [['net', 'most attacks and defences live on the network path'], ['linux', 'users, permissions and isolation are kernel features']]],
  perf: ['Performance', 'systems', 'optimization/', [['algo', 'the largest gains come from doing less work'], ['linux', 'profilers report what the kernel and CPU counters expose']]],
  dist: ['Distributed Systems', 'systems', 'distributed-systems/', [['net', 'messages are delayed, lost and reordered'], ['db', 'transactions on one machine come before replicas on many']]],
  eda: ['Event-Driven Architecture', 'systems', 'event-driven/', [['dist', 'duplicate and out-of-order delivery is the normal case'], ['api', 'events are contracts between services too']]],
  obs: ['Observability', 'systems', 'observability/', [['dist', 'traces exist because one request crosses many services']]],

  linux: ['Linux', 'platform', 'linux/', []],
  git: ['Git', 'platform', 'technology/git/', []],
  docker: ['Docker', 'platform', 'technology/docker/', [['linux', 'a container is a process with namespaces and cgroups']]],
  aws: ['AWS', 'platform', 'technology/aws/', [['net', 'VPCs, subnets, routing and DNS sit under every service']]],
  cicd: ['CI/CD', 'platform', 'technology/ci-cd/', [['git', 'a push or a merge starts the pipeline'], ['docker', 'jobs run in images and usually build one'], ['test', 'a pipeline is only as useful as the tests it runs']]],
  k8s: ['Kubernetes', 'platform', 'technology/kubernetes/', [['docker', 'it schedules container images'], ['net', 'Services, Ingress and DNS are the hard part']]],
  tf: ['Terraform', 'platform', 'technology/terraform/', [['aws', 'you need to know the resources before you automate them'], ['git', 'infrastructure changes are reviewed as commits']]],
  mono: ['Monorepos & Builds', 'platform', 'advanced/monorepo/', [['cicd', 'build graphs and caching exist to keep CI fast']]],

  ml: ['Machine Learning', 'ai', 'technology/ai/', [['prob', 'a model is a statistical estimate, and evaluation is inference'], ['opt', 'training minimises a loss']]],
  dl: ['Deep Learning', 'ai', 'technology/ai/architectures.html', [['ml', 'loss, overfitting and validation carry over unchanged']]],
  llm: ['LLMs & Agents', 'ai', 'llm/', [['dl', 'a language model is a transformer trained by gradient descent']]],
  img: ['Image Generation', 'ai', 'ai-ml/', [['dl', 'the denoiser is a U-Net or a transformer']]],
  tools: ['Tools & Control', 'ai', 'ai-ml/comfyui-guide.html', [['img', 'the graph wires together the parts of a diffusion model']]],
  prod: ['Production ML', 'ai', 'ai-ml/mlops-production.html', [['ml', 'drift and retraining only make sense against a trained model'], ['cicd', 'models ship through the same kind of pipeline as code']]],

  game: ['Game Development', 'games', 'gamedev/', [['la', 'positions, rotations and cameras are vectors and matrices'], ['algo', 'pathfinding, spatial queries and frame budgets']]],
  gfx: ['Graphics', 'games', 'graphics/3d-rendering.html', [['la', 'the pipeline is a chain of matrix transforms'], ['prob', 'path tracing is Monte Carlo integration']]],

  cm: ['Classical Mechanics', 'physics', 'physics/classical-mechanics/', [['de', "Newton's second law is a differential equation"]]],
  em: ['Electromagnetism', 'physics', 'physics/electromagnetism/', [['cm', 'fields are defined by the forces and energy they carry']]],
  thermo: ['Thermal Physics', 'physics', 'physics/thermodynamics.html', [['cm', 'a gas is many particles obeying mechanics'], ['prob', 'entropy counts states, and ensembles are distributions']]],
  rel: ['Relativity', 'physics', 'physics/relativity/', [['em', "Maxwell's equations fix one speed of light for every observer"]]],
  qm: ['Quantum Mechanics', 'physics', 'physics/quantum-mechanics/', [['cm', 'the Hamiltonian carries over and becomes an operator'], ['four', 'position and momentum are a Fourier pair'], ['prob', 'the theory predicts distributions, not outcomes']]],
  qc: ['Quantum Computing', 'physics', 'quantum-computing/', [['qm', 'needed for the hardware; the algorithms need only linear algebra'], ['cplx', 'a quantum speedup is a statement about complexity']]],
  qft: ['Quantum Field Theory', 'physics', 'physics/quantum-field-theory.html', [['qm', 'each field mode is a quantum harmonic oscillator'], ['rel', 'fields must transform correctly between inertial frames']]],
  nuc: ['Nuclear & Particle Physics', 'physics', 'physics/nuclear-and-particle/', [['qm', 'shells, tunnelling and spin explain nuclear structure and decay'], ['rel', 'binding energies and collisions use mass-energy']]],
  astro: ['Astrophysics', 'physics', 'physics/astrophysics/', [['thermo', 'stars are self-gravitating gas in thermal balance'], ['nuc', 'fusion powers stars and sets their lifetimes'], ['rel', 'neutron stars and black holes need general relativity']]],
  cond: ['Condensed Matter', 'physics', 'physics/condensed-matter/', [['qm', 'bands come from electrons in a periodic potential'], ['thermo', 'electrons and phonons fill states by quantum statistics']]],
  comp: ['Computational Physics', 'physics', 'physics/computational-physics/', [['thermo', 'Monte Carlo samples Boltzmann weights'], ['algo', 'cost per step decides what can be simulated']]],
  str: ['String Theory', 'physics', 'physics/string-theory/', [['qft', 'the string worldsheet carries a quantum field theory'], ['rel', "Einstein's equations come out as a consistency condition"]]],
};

const CSS = `
.tm { position: relative; font-size: 0.92rem; }
.tm svg { position: absolute; inset: 0; height: 100%; pointer-events: none; overflow: visible; }
.tm path { fill: none; stroke: var(--line-2); stroke-width: 1; opacity: 0.45; }
.tm.on path { opacity: 0.12; }
.tm.on path.up { stroke: var(--ink-2); stroke-width: 1.8; opacity: 1; }
.tm.on path.dn { stroke: var(--ink-3); stroke-width: 1.5; stroke-dasharray: 4 4; opacity: 1; }
.tm__row { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.5rem 0.55rem; margin-bottom: 1.9rem; }
.tm__row:last-of-type { margin-bottom: 0.6rem; }
.tm button { position: relative; padding: 0.24rem 0.6rem; border: 1.5px solid var(--accent); border-radius: 5px; background: var(--bg); color: var(--ink); font: inherit; line-height: 1.35; cursor: pointer; }
.tm button:hover { background: var(--surface); }
.tm.on button { border-color: var(--line); color: var(--ink-3); }
.tm.on button.up { border-color: var(--accent); color: var(--ink); background: color-mix(in srgb, var(--accent) 15%, var(--bg)); }
.tm.on button.dn { border-color: var(--accent); border-style: dashed; color: var(--ink); }
.tm.on button.sel { border-color: var(--accent); background: var(--accent); color: var(--bg); }
.tm button.up:not([data-n=""])::before { content: attr(data-n); position: absolute; top: -0.72rem; left: -0.42rem; min-width: 1.2rem; padding: 0 0.2rem; box-sizing: border-box; border-radius: 0.6rem; background: var(--accent); color: var(--bg); font: 650 12px/1.2rem var(--sans); text-align: center; }
.tm-panel { min-height: 4rem; margin-top: 1rem; padding-top: 0.8rem; border-top: 1px solid var(--line); }
.tm-panel .tm-title { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.1rem 0.9rem; margin: 0 0 0.6rem; }
.tm-title a { font: 640 1.2rem/1.3 var(--serif); color: var(--accent); }
.tm-title span { color: var(--ink-2); font-size: 0.92rem; }
.tm-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 17rem), 1fr)); gap: 0.8rem 2rem; font-size: 0.95rem; }
.tm-cols p { margin: 0 0 0.25rem; font-weight: 650; }
.tm-cols ul { margin: 0; padding: 0; list-style: none; }
.tm-cols li { margin: 0 0 0.35rem; line-height: 1.4; color: var(--ink-2); }
@media (max-width: 40rem) { .tm { font-size: 0.86rem; } .tm button { padding: 0.24rem 0.42rem; } .tm__row { gap: 0.4rem 0.35rem; margin-bottom: 1.5rem; } }`;

const ids = Object.keys(T);
const needs = (id) => T[id][3].map(([p]) => p);
const unlocks = (id) => ids.filter((k) => needs(k).includes(id));
const closure = (id, next, out = new Set()) => { next(id).forEach((k) => { if (!out.has(k)) { out.add(k); closure(k, next, out); } }); return out; };
const level = {};
const depth = (id) => (level[id] ??= Math.max(-1, ...needs(id).map(depth)) + 1);
ids.forEach(depth);

export default function (lab) {
  const el = (tag, cls, parent, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; parent?.append(e); return e; };
  el('style', '', lab.view, CSS);
  const map = el('div', 'tm', lab.view);
  const NS = 'http://www.w3.org/2000/svg';
  const svg = map.appendChild(document.createElementNS(NS, 'svg'));
  svg.setAttribute('aria-hidden', 'true');
  const chips = {};
  const order = Object.keys(SECTIONS);
  for (let l = 0; l <= Math.max(...Object.values(level)); l++) {
    const row = el('div', 'tm__row', map);
    ids.filter((k) => level[k] === l).sort((a, b) => order.indexOf(T[a][1]) - order.indexOf(T[b][1])).forEach((id) => {
      const b = chips[id] = el('button', '', row, T[id][0]);
      b.type = 'button';
      b.dataset.topic = id;
      b.dataset.section = T[id][1];
      b.addEventListener('click', () => choose(id));
      b.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') { hover = id; lab.redraw(); } });
      b.addEventListener('pointerleave', () => { hover = null; lab.redraw(); });
    });
  }
  const edges = ids.flatMap((to) => needs(to).map((from) => ({ from, to, path: svg.appendChild(document.createElementNS(NS, 'path')) })));
  const panel = el('div', 'tm-panel', lab.view);
  panel.setAttribute('aria-live', 'polite');

  let picked = 'qft';
  let hover = null;
  const jump = lab.select({ label: 'Find a topic', value: picked, options: [['', 'Whole map'], ...ids.map((k) => [k, T[k][0]]).sort((a, b) => a[1].localeCompare(b[1]))], onChange: (v) => choose(v || null) });
  const direct = lab.toggle({ label: 'Direct links only' });
  lab.button('Show whole map', () => choose(null));
  lab.legend(order.map((k) => [`h-${k}`, SECTIONS[k]]));
  const before = lab.readout('Needs');
  const after = lab.readout('Unlocks');

  function link(parent, id) { const a = el('a', '', parent, T[id][0]); a.href = `${window.SITE?.base || ''}/docs/${T[id][2]}`; return a; }
  function column(parent, title, rows, empty) {
    const c = el('div', '', parent);
    el('p', '', c, title);
    const ul = el('ul', '', c);
    if (!rows.length) el('li', '', ul, empty);
    rows.forEach(([id, why]) => { const li = el('li', '', ul); link(li, id); li.append(`: ${why}`); });
  }
  function choose(id) {
    picked = id;
    jump.value = id || '';
    panel.textContent = '';
    if (id) {
      panel.dataset.section = T[id][1];
      const head = el('div', 'tm-title', panel);
      link(head, id);
      el('span', '', head, SECTIONS[T[id][1]]);
      const cols = el('div', 'tm-cols', panel);
      column(cols, 'Builds directly on', T[id][3], 'Nothing on this site. Start here.');
      column(cols, 'Leads directly to', unlocks(id).map((k) => [k, T[k][3].find(([p]) => p === id)[1]]), 'Nothing further on this map. It is an end point.');
    } else el('div', 'tm-title', panel).append('Choose a topic to see what it needs and what it unlocks.');
    lab.redraw();
  }

  lab.draw(() => {
    const id = hover || picked;
    const near = direct.value;
    const up = id ? (near ? new Set(needs(id)) : closure(id, needs)) : new Set();
    const dn = id ? (near ? new Set(unlocks(id)) : closure(id, unlocks)) : new Set();
    // Reading order: rows first, then document order within a row. Any such order respects the edges.
    const seq = [...up].sort((a, b) => level[a] - level[b] || ids.indexOf(a) - ids.indexOf(b));
    map.classList.toggle('on', !!id);
    for (const k of ids) {
      const b = chips[k];
      b.className = k === id ? 'sel' : up.has(k) ? 'up' : dn.has(k) ? 'dn' : '';
      b.setAttribute('aria-pressed', String(k === picked));
      b.dataset.n = up.has(k) && seq.length > 1 ? seq.indexOf(k) + 1 : '';
    }
    const o = map.getBoundingClientRect();
    const at = Object.fromEntries(ids.map((k) => { const r = chips[k].getBoundingClientRect(); return [k, { x: r.left + r.width / 2 - o.left, t: r.top - o.top, b: r.bottom - o.top }]; }));
    for (const { from, to, path } of edges) {
      const a = at[from], b = at[to], bend = Math.min(60, (b.t - a.b) / 2);
      path.setAttribute('d', `M${a.x} ${a.b}C${a.x} ${a.b + bend} ${b.x} ${b.t - bend} ${b.x} ${b.t}`);
      const isUp = up.has(from) && (to === id || (!near && up.has(to)));
      const isDn = dn.has(to) && (from === id || (!near && dn.has(from)));
      path.setAttribute('class', isUp ? 'up' : isDn ? 'dn' : '');
    }
    const n = (s) => `${s.size} topic${s.size === 1 ? '' : 's'}`;
    before(id ? n(up) : '–');
    after(id ? n(dn) : '–');
  });
  new ResizeObserver(() => lab.redraw()).observe(map);
  choose(picked);
}
