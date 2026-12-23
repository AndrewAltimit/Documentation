// Semi-empirical (Bethe-Weizsaecker) mass formula, term by term, against measured
// binding energies from AME2020 (Wang et al., Chin. Phys. C 45, 030003). Coefficients are a
// least-squares fit to the 2484 measured nuclides with A >= 16 (rms error 3.3 MeV).
const DATA = ',010uw,0126j1zh,011bs5gi0w2,0111449442a,010qq3rj4443gn,0236j4bq4582qv,023113zc5g63n12e6,022l13vy4zj4tt3ch,022b73hv50i4zv4nk2t8,0337f4ld5cg55g44u2fu,032xc4ex5475xc4re3rm,032pg41l50g5ri5l34hg,043uq4pi5sw5ro5fw42t,043i54jc5h85xv5rc50h3r9,043b148z5ca5ou65k5dg4oz,0542e5265me5zb5ti54g49f,053u94yi5fj5zr5w05nx4sa,053n44py5d15u66035u75cq4jx,053ee4ll56d5u95yg6745mr56w,0537d00053l5p95yy65g5zq5hd,0646l4x75ol5vs68g63w5wv,074t95iz5vq64z69b63h5ns,085fk5rc66167z6dh5wi5j3,0856w5ns61s6916cg66t5rs,0850h5gq5zc66c6fi6ae645,095b45sw6516dk6fg69o5wt,095435p860n6ds6eu6io63n5rr,094z05j35xe69e6fw6ip6d75z6,0a5ff5se67q6dh6kp6g269n5rk,0a5995pj62l6ci6iy6jl6e262l,0b5kk60s6906jl6j46jx6885xw,0b5gy5w466t6g96ki6k26ep649,0b5ba5tq62c6fl6io6mf6hb6bq,0c5oc60b6ay6im6l66ko6fb65a,0c5l85vs69d6es6m76kq6ko6a6614,0c5fz5t764x6do6j06m26kv6fo66b,0e6396ab6ip6k96na6ie6cw,0e5yr68y6fs6jy6lv6lp6gi66l,0e5wo65p6fd6i46mr6l66lj6b262i,0f63n6cm6hp6l26m86lf6gh676,0f5zq6bl6fu6lo6lj6nd6il6df,0g6806f86js6m86mx6kz6g1686,0g6646cq6jy6lf6oi6lp6l26bv64u,0h6ba6hw6ln6nr6nf6lo6gs68o,0h68h6ho6km6ot6ni6og6jq6eo63w,0i6ev6kj6nz6op6ol6me6hj69z,0i6d06ia6or6og6qb6nj6m46du66v,0j6gk6mr6pa6pz6p76n96ig6ap,0j6e96li6nt6r86pk6pp6l16g2669,0j6cd6jh6mt6px6qu6q06nu6j06bl,0j69f6i56l36pg6q36rs6ou6n66fa68k,0j66v6ff6jx6nr6py6rc6qm6o96ji6c9,0k6d36hh6mw6om6ru6qq6qo6m16h5,0k69q6fh6kn6nx6qk6rh6qz6ou6k16cq,0k6756cq6j86m76qb6qq6s66pj6o36g4,0l6am6gl6l36on6qp6rm6qu6ov6k7,0l67r6es6iy6o46pl6s86qr6qk6m36h8,0l65k0006hg6m16p56r76rk6qp6o26je,0m6ah6f76l86no6r86qz6rx6oq6mf,0n6dr6j06mv6ps6r86rh6q46n66im,0n6bg6i36l76ph6q96sb6q66p36kn,0n69v6fw6k96ns6q66rf6r46pa6mg6hv,0o6eo6id6n86p06rt6qr6qo6n86kx,0p6hd6le6oh6qo6r96qc6om6ln6h8,0p6fg6kq6n26qs6qj6rc6ot6nl6j8,0q6iq6me6pk6qp6qm6pw6nt6kz6gi,0r6ko6p66pq6r86pp6pc6lq6jh,0r6jz6nj6pj6qb6qd6p56n86k86ft,0r6ia6n06o76qi6px6qa6ni6m86hr,0r6hb6lb6nv6pd6q66pr6oo6mi6jl6fb,0s6ko6mj6pg6pb6qk6ok6o46kf6i5,0s6iy6m16o86pi6pt6pe6o26m06j06ep,0t6kq6o36on6qd6p46pc6mg6l16gu,0t6jz6mo6ol6pk6pp6p36no6ll6io6eh,0t6ik6me6nl6pt6p76pz6nw6n56jq6h6,0t6hn6ky6n96ov6pk6pj6or6nd6l56ic,0t6g36kb6m96ow6oy6q66om6ol6lq6k4,0t6f56ir6lo6nv6p16pk6pc6oh6mx6ks6ht,0u6i06kc6no6ob6pz6p26ph6n86mb6iu,0u6g06jn6md6o86pa6pk6p76o66mj6ka6h7,0u6el6hx6lw6n76ph6p66pz6o76nw6kx6j5,0v6gl6k86mw6oj6ph6pk6oz6ny6m66js6gr,0v6es6j66lg6oj6ov6q56p06p26mk6lh6hu,0v6da6he6kf6n66oy6pn6pl6p06no6lw6je6g9,0w6g36ix6me6ns6q06pl6pw6ny6na6k66ib,0x6hq6kx6n26oz6pz6pt6oz6nk6lk6j26fw,0y6jz6lw6oh6p56ql6p76oq6m46ks6h2,0y6ib6kz6nb6oo6pu6q26ox6nd6ld6ir6fo,0y6h86ji6mn6ns6pk6ph6py6nt6mt6jn6hm,0y6fj6ii6la6n46oo6p96ph6ov6na6l56ij,0z6gx6kh6m16o96om6ph6om6oi6lw6k96gl6dw,0z6fu6iy6l96n96o96ow6oo6ob6n56kz6ib6f3,106i06jx6mq6nj6or6o96om6n56mg6jc6h4,106ge6j06lh6n16o46o76o96nj6mj6kt6i5,106ff6hl6kp6m16nv6np6oe6nb6n56l36ju6g8,106dq6go6jc6l96n06nj6nv6nk6n06ls6k66hz6eu,116ff6im6k26md6ms6nv6n66ng6lt6l26ii6gq,116ef6hf6jh6l76mb6n46na6n56mc6l66jf6ha,116d16gk6if6kq6lg6n16mr6nf6m76lw6jp6ie6fe6d8,116by6f96hp6jq6l36m56mp6mx6mk6lt6kh6iq6gi6e1,116ah6eb6gk6j66k96m06m36n36m96mc6kl6jo6h16f8,136fr6i26js6l66ly6mg6mg6m36l66ju6i0,146he6it6kw6l96mj6m16mh6l46km6ib6gw0006al,146g76i86jz6l36lu6m56m36li6kl6j56h96el6bf,156h56jk6kb6lt6lm6mc6ld6l76ja6i86f66ct,156gf6ii6jx6l16lm6lt6lm6l16jy6if6g7,156fa6hy6j36kv6l16lz6la6li6jz6j96gl6eo00068b,156eh6gt6ik6k06kw6ld6lg6l76kh6jb6hh6f36cc697,156db6g76hn6jq6k86lf6l06lj6kd6k06hp6g66d06an,166ez6h26it6k06kq6l36l56kq6jx6ig6gg6e3,176g26if6j96kp6kk6ld6kj6ki6ik6hd6ek6cm,176fd6hf6ix6jx6kk6kv6kr6kb6j56hh6fi6d46ad,176ea6gx6i36js6jy6l06kg6kr6j36i96ft6e96b268q,186fv6hn6iy6jv6kf6kl6ki6jl6i76gn6el,186fb6gq6ip6j66kg6k66kr6jg6iw6gt6fl,186e66g76ht6iz6jt6k86ke6js6ir6hg6fs6ds6bg,196f76hh6ia6js6jq6kl6jj6ja6hi6gn6e6,196en6gh6hz6j16jq6k36js6j26i36gq6f16d2,1a6g56h76iy6j66k86jg6jh6i06hg6fc6e0,196d16f56gu6i76j46jp6jm6j76ih6hg6g16ee,1a6eq6g16i06ii6js6j86ji6id6i16g76f8,1a6dq6fm6h76ie6j76jc6j66ip6hx6gs6fe,1b6et6gz6hq6j76iw6jd6ih6ie6gw6g46dy,1b6ed6g66hk6im6iy6iy6iq6i76hc6g66ep,1c6fv6gx6ik6ig6j36ig6ik6hb6gs6ew6dt,1c6f16gn6hx6ig6im6il6ia6ho6gq6fi6e1,1c6en6fz6ht6hx6ip6i96ij6hi6h86fl6er6cl,1c6dq6fn6h56hu6i66ic6i76hs6h36g46ev6da,1c6d96ey6gz6h96i66hx6ie6hl6hi6g46fh6dk6cf,1c6by6ei6gb6h56hn6hy6i06hr6hb6gi6fh6e66cm,1c6ax6da6g36gk6hk6hi6i46hi6hl6gg6g06ec6dd,1e6eu6gd6h16hh6hp6hm6hc6gr6fy6eu6di6bw,1e6dv6fa6gw6h16hq6hb6hk6gm6ge6ex6e66c5,1e6cn6ec6fu6gx6ha6hd6ha6gv6ga6fd6e86ct6b6,1f6d86f36fz6h86h26hf6go6gm6fe6et6d06by,1f6ca6e06fa6gc6h16h46gu6gf6fq6eu6dk6c66af,1g6d96ec6ft6g86h56gn6gp6fn6f96do6cu6aq,1g6c46dm6ew6fq6gf6gq6gi6fy6f86e66cz6bf,1g6bb6cl6eb6ey6g16g36go6fv6fm6e96dk6bq6aj685,1h6bu6db6ee6fa6fr6g36g26fk6eo6dm6ca6at68x,1h6at6cp6dl6ev6f56fv6fk6fu6er6e66ci6bi69c,1i6bp6d06e26eq6f96fd6fe6f26e86d26bq6a268b,1i6b16c46dl6e16ez6ew6fb6ep6eo6da6ce6af69666p,1i69z6bh6cr6dm6ea6em6et6en6ed6dp6cl6b769h67l,1i69a6aj6c86cw6dz6e06eo6e96ee6di6d66bf6aa67z66j,1j69w6bb6ce6d96dr6e46e46e16dk6cz6bz6al68u66y64t,1j68y6as6bm6cw6d66dx6do6e06da6d46bw6b969967w65d,1k69w6b46c66cu6db6di6dj6da6cv6c26b769x68b,1k69c6ad6bt6cb6d66d06di6cx6cz6by6bh69z692,1l69t6b46c06cm6cx6d06cv6cn6c16bd6aa69567m65s,1n6bf6cg6ci6d06cj6cp6bu6bl6a969j67s66n,1n6b06bx6cd6cl6cl6cc6bx6be6ai69j687000653,1n6ab6bk6bx6cj6c96ch6bp6bl6af69w68a67c,1n69v6ay6bn6c36c96c56bv6bc6an69t68o67g65v,1n6956ak6b56bx6bx6c76bn6bk6aj6a668q67y66364x,1n68m69w6as6bf6bs6bw6bq6bd6ar6a069167z66l00063c,1o69f6a76b56bd6bu6bh6bi6am6ac69168f66r65p,1o68p69r6al6b56bg6bh6ba6at6a769d68e67765v649,1o6866946a96ao6bb6b56bc6an6ag69b68t67a66e64i639,1p68m69m6ad6av6b26b16ar6aa69k68q67p66h65100061o,1q69869u6an6as6b16aj6ag69i69367r66z658644,1q68k69g6a56ak6aq6al6a969p68z68367065q64a62n,1q68468v69u6a46an6ac6ad69k69968267g65v64v62x61l,1r68g69a69u6a86ab6a469q69568d67f66b65063i,1s68x69d6a169z6a669j69c68a67s66d65j63q62i,1s68c69169l69u69w69n69668j67q66r65l00062q611,1t68j69d69h69u69f69c68g68266r66264f63c61c5zy,1u68v69969h69e69568m67y67366364v63h61y,1v68u69c69669768i68767266h64z64100060w,1v68k68y69268y68l68267c66g65d64462p6155ze,1w68q68r68x68e68867a66s65g64m62w61r5zq5ya,1x68k68n68f68267g66q65s64o63e61x60c,1x68768k68768567c66z65t65363i62i0005za,1x67y68768567x67g66w66365563y62m6165zj,1x67h68067v67x67b67266265h64263561d6075y4,1y67m67p67o67d66x66965g64f63861w60e5ys,1y67f67e67l00067166665q64h63o62160z0005xn,1z67767b67666v66c65n64s63r62i6145zn5xx,1z66u67766y66x66865v64s64462m61o5zv5ym,1z66k66u66v66q66c65r65164463061s60g5yu,2066n66l66q66765y64z64f63362960k5zg,1z65t66866f66g66965t65664d63f62b6145zm,2065z66266d66165x65364n63g62q617607,2065i65u66165z65p65864k63p62r61o60b,2065865g65x65p65r65264r63q63461q60t5yz5xs,2165765j65m65i65564l63x63362460w5zi5y1,2265d65b65i64z64s63v63f62561d5zo5yl,2365665765064l64263d62i61e6055yr,2264s64u65664s64q63z63n62i61t6095z9,2264b64o64v64s64j64563k62t61u60p5ze5xz,2364a64t64j64m64063s62s62760s5zv5y6,2364464g64i64e64463o6316266155zy5yn5x8,2464c64864g63z63v63062h61760d5ys5xr,2463y64564764163p63762g61j60f5z85xw,2463s63u64763v63u63462p61k60t5zc5ye,2563p63w63w63p63a62n61u60u5zq5yi5x6,2663u63p63s63662v61t6165zt5yy5xb,2563763i63n63l63a62s6226166055z15xr,2663f63e63m63662y62061f6085zf5xw,2663263b63e63762u62761f60i5zh5yb5x1,2662y63263d63262y62561n60j5zt5yf5xi,2762x63363262t62961l60s5zu5ys5xm,2863262w62w62661r60s6055yv5y0,2862r62u62q62961o60y6055z65y35wv,2862l62o62r62561t60x60d5z75yg5x0,2862162j62m62761p61260c5zg5yi5xd,2861m61z62j62261r61060i5zh5ys5xh5wl,2961l62162061n61360g5zo5yt5xs,2961261o61l61m61060l5zn5z15xu5x1,2960o61561861760z60i5zs5z15y35x45vx,2a60s60r60y60m60j5zr5z85y45xe5w2,295zp60960f60i60e6065zs5z65yc5xg5wd,2a5zw5zx6096006015zi5z95yc5xo5wg,2a5zd5zm5zs5zs5zo5zd5yz5yf5xp5wp5vp,2b5z35zj5zd5zj5z25yx5y75xu5wr5vz,2b5ys5z15z55z45yy5yn5y65xn5wx,2b5y95ys5yp5yz5yn5yl5xy5xo5wr5w9,2c5y95yg5yk5yh5ya5xx5xg5wt5w45v9,2c5xz5y05yd5y65y85xo5xg5wo0005v6,2c5xg5xq5xx5xz5xx5xn5x85wp5w3,2c5x65x95xq5xn5xt5xf5x95wj5w65v7,2d5x05xa5xg5xh5xb5x15wk5w05vc,2d5wj5x35x25xc5x25x05wf5w35v8,2e5wm5wv5x05wy5wr5wf5vy5vb,2e5we5wg5wu5wo5wp5w95w05v8,2e5vy5w95wg5wj5wf5w75vu5vb,2e5vq5vu5wa5w75wd5w05vv0005uu,2e5va5vm5vw5w15w35vy5vp5va5ur5u3,2f5v85vq5vp5vz5vq5vp5v65uv,2f5uz5vc5vj5vo5vm5vh5v65ur,2f5uj5v45v65vj5ve5vg0005ut,2f5u95uq5uz5v75v95v85v05uo0005tm,2g5uh5um5v15uz5v55uu5up0005tr,2h5ue5uo5us5uv5ur5uj5u5,2h5tz5uh5ui5uq5uj5ui0005tq,2i5u35ua5ug5uf5ub0005tn0005sf,2j5ty5ua5u65u85tw5to,2k5tz5u15u05tu5tj,2k5ts5tq5tw5tn5tj0005sm,2l5tk5tm5tj5td,2l5t95th5tb5tb0005sl,2m5t75t65t35su,2m5t15sx5t05sn5sh,2m5sp5sr5ss5sl5sc,2m5sj0005sn5sf5sb5rt5rg,2o5se5sb5s55rs,2o5s95s35s30005re,2o5ry5ry5rv0005ra5qs,2o5rr5ro5rs0005ra5qq,2o5rf5rh5rj5re5r55qq,2q5rd5r55r45qm5qa,2q5r35r15qw0005q65pn,2q5qx5qs5qt0005q85pl,2r5qm5qk5qd5q25pn,2s5qg0005q15pi5p5,2s5q65q25pu0005p25oi,2t5pu0000005p35of,2u5pk0000005og,2y5nz';
// One entry per mass number A = 1, 2, ...: first proton number (2 base-36 digits), then B/A in keV
// (3 base-36 digits) for each successive Z; 000 marks a gap in the measurements.
const ISOBARS = DATA.split(',').map((s) => {
  const z0 = parseInt(s.slice(0, 2), 36), out = [];
  for (let i = 2; i < s.length; i += 3) { const v = parseInt(s.slice(i, i + 3), 36); if (v) out.push([z0 + (i - 2) / 3, v / 1000]); }
  return out;
});
const C = { vol: 15.414, surf: 16.86, coul: 0.6952, asym: 22.497, pair: 12.028 };
const MH = 938.783, MN = 939.565; // hydrogen atom and neutron, MeV
const EL = 'n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg'.split(' ');
const parity = (Z, A) => (A % 2 ? 0 : Z % 2 ? -1 : 1);

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.85, minHeight: 300, maxHeight: 380, drag: true, label: 'Binding energy per nucleon against mass number, measured and from the mass formula' });
  const g = lab.canvas({ parent: right, aspect: 0.85, minHeight: 300, maxHeight: 380, label: 'Atomic mass of isobars against proton number, measured and from the mass formula' });
  const mass = lab.slider({ label: 'Mass number A', min: 6, max: 250, step: 1, value: 124 });
  const on = {
    surf: lab.toggle({ label: 'Surface', value: true }), coul: lab.toggle({ label: 'Coulomb', value: true }),
    asym: lab.toggle({ label: 'Asymmetry', value: true }), pair: lab.toggle({ label: 'Pairing', value: true }),
  };
  lab.legend([['c1', 'Measured (AME2020)'], ['c2', 'Mass formula'], ['c8', 'Selected A']]);
  const who = lab.readout('Lightest isobar, measured');
  const pred = lab.readout('Formula says');
  const diff = lab.readout('B/A there, measured / formula');

  // Total binding energy in MeV with the enabled terms.
  const bind = (Z, A) => C.vol * A
    - (on.surf.value ? C.surf * A ** (2 / 3) : 0)
    - (on.coul.value ? (C.coul * Z * (Z - 1)) / A ** (1 / 3) : 0)
    - (on.asym.value ? (C.asym * (A - 2 * Z) ** 2) / A : 0)
    + (on.pair.value ? (C.pair * parity(Z, A)) / Math.sqrt(A) : 0);
  const massOf = (Z, A, B) => Z * MH + (A - Z) * MN - B;
  const lightest = (A) => ISOBARS[A - 1].reduce((m, [Z, b]) => (m && m[2] <= massOf(Z, A, b * A) ? m : [Z, b, massOf(Z, A, b * A)]), null);
  const best = ISOBARS.map((_, i) => (ISOBARS[i].length ? lightest(i + 1) : null));
  const name = (Z, A) => `${EL[Z] || `Z=${Z}`}-${A}`;
  let plot = null;
  const pick = (x) => { if (plot) mass.value = lab.clamp(Math.round(plot.invX(x)), 6, 250); };
  s.pointer({ sideways: true, onDown: pick, onMove: pick });

  lab.draw(() => {
    const c = lab.colors, A = mass.value, top = best[A - 1];
    s.clear();
    plot = s.plot({ x: [0, 255], y: [0, 16.5], xlabel: 'mass number A', ylabel: 'binding energy per nucleon (MeV)', yticks: [0, 4, 8, 12, 16] });
    plot.vline(A, { color: c.c8 });
    plot.points(best.slice(1).flatMap((b, i) => (b ? [[i + 2, b[1]]] : [])), { color: c.c1, r: 1.8 });
    plot.line(best.slice(5, 250).map((b, i) => [i + 6, bind(b[0], i + 6) / (i + 6)]), { color: c.c2, width: 2 });
    plot.points([[A, top[1]]], { color: c.c8, r: 5 });

    // Isobars: atomic mass relative to the lightest measured one.
    const set = ISOBARS[A - 1], z0 = set[0][0], z1 = set[set.length - 1][0];
    const pad = 1, lo = Math.max(0, z0 - pad), hi = z1 + pad;
    const zs = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
    const model = zs.map((Z) => [Z, massOf(Z, A, bind(Z, A))]);
    const m0 = Math.min(...model.map((p) => p[1]));
    const meas = set.map(([Z, b]) => [Z, massOf(Z, A, b * A) - top[2]]);
    const zm = model.reduce((a, b) => (b[1] < a[1] ? b : a))[0], edge = zm === lo || zm === hi;
    const ymax = Math.max(edge ? 60 : 6, Math.max(...meas.map((p) => p[1])) * 1.08);
    g.clear();
    const q = g.plot({ x: [lo - 0.5, hi + 0.5], y: [-ymax * 0.06, ymax], xlabel: `proton number Z, all with A = ${A}`, ylabel: 'mass above the lightest isobar (MeV)', xticks: lab.ticks(lo, hi, 6).filter(Number.isInteger) });
    // Even A splits into an even-even and an odd-odd parabola.
    (A % 2 ? [null] : [0, 1]).forEach((odd) => q.line(model.filter(([Z]) => odd === null || Math.abs(Z % 2) === odd).map(([Z, m]) => [Z, m - m0]), { color: c.c2, dash: odd ? [5, 4] : undefined }));
    q.points(meas, { color: c.c1, r: 4 });
    q.points([[top[0], 0]], { color: c.c8, r: 6 });
    if (A % 2 === 0) g.text('solid: even Z, dashed: odd Z', q.box.x + q.box.w / 2, q.box.y + 14, { color: c.ink2, size: 12, align: 'center' });
    who(name(top[0], A));
    pred(edge ? 'no minimum in this range' : name(zm, A));
    diff(`${top[1].toFixed(3)} / ${(bind(top[0], A) / A).toFixed(3)} MeV`);
  });
}
