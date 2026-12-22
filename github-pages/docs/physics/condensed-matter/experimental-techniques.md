---
layout: docs
title: "Condensed Matter: Experimental Techniques"
description: "What each condensed-matter probe couples to, what it measures, and where it misleads: photoemission, tunneling, scattering, optics, local magnetic probes, quantum oscillations, transport and heat capacity."
permalink: /docs/physics/condensed-matter/experimental-techniques.html
---

Every probe of a solid answers a narrow question: what happens when one electron is removed, one spin is flipped, or one phonon is created, at a given energy and momentum. Knowing which question an instrument asks tells you what its data can prove. This page goes through the main techniques in those terms, with the formula used to analyze each one, and closes with how several probes are combined to support a claim.

The theoretical objects being measured (Green's functions, self-energies, response functions) are developed on [Graduate-Level Formalism](advanced-formalism.html).

## Linear response: what a probe measures

Almost every experiment couples a weak external field to the sample: photons, electrons, neutrons, a magnetic field, or a temperature gradient. It then records the response. If the perturbation couples to an operator $\hat{B}$, the change in an observable $\hat{A}$ is governed by the **retarded response function**

$$\chi_{AB}(\mathbf{q},\omega) = \frac{i}{\hbar}\int_0^\infty dt\, e^{i\omega t}\,\langle [\hat{A}(\mathbf{q},t),\hat{B}(-\mathbf{q},0)]\rangle .$$

Scattering experiments measure the **dynamical structure factor**, the Fourier transform of the equilibrium correlation function. The **fluctuation-dissipation theorem** relates it to the dissipative part of $\chi$:

$$S(\mathbf{q},\omega) = \frac{1}{\pi}\,\frac{1}{1 - e^{-\hbar\omega/k_B T}}\,\mathrm{Im}\,\chi(\mathbf{q},\omega).$$

The prefactor $1/(1-e^{-\hbar\omega/k_BT}) = 1 + n_B(\omega)$ is the Bose factor, and it enforces **detailed balance**: $S(\mathbf{q},-\omega) = e^{-\hbar\omega/k_BT}S(\mathbf{q},\omega)$. A sample can only give energy to the probe if it is thermally excited. (Some texts omit the $1/\pi$ or absorb a factor $2\pi$ into the Fourier transform.) A probe with momentum transfer $\mathbf{q}$ and energy transfer $\hbar\omega$ therefore maps the excitation spectrum at $(\mathbf{q},\omega)$. Probes differ in which operator they couple to (charge, spin, single electrons) and in which variables they resolve: energy, momentum, position, or thermodynamic parameters.

| Probe | Couples to | Resolved in | Typical output |
|---|---|---|---|
| **ARPES** | Single-electron removal | $(\mathbf{k},\omega)$ | Band structure, Fermi surface, self-energy, gaps |
| **STM / STS** | Single-electron tunneling | $(\mathbf{r},\omega)$ | Local DOS, atomic-scale order, QPI, gap maps |
| **Neutron scattering** | Nuclei and electron spins | $(\mathbf{q},\omega)$ | Crystal and magnetic structure, phonons, magnons, spin continua |
| **X-ray diffraction / RIXS** | Electron charge; resonant charge, orbital and spin | $(\mathbf{q},\omega)$ | Structure, charge order; dispersing magnons, orbital and charge excitations |
| **Raman / infrared** | Charge density, polarizability, dipoles | $\omega$ at $\mathbf{q}\approx 0$ | Zone-center phonons, symmetry-resolved gaps, optical conductivity |
| **NMR / $\mu$SR** | Local hyperfine fields | Site, $T$, $B$ | Local susceptibility, spin dynamics, superfluid density, weak magnetism |
| **NV magnetometry** | Stray magnetic field | $\mathbf{r}$ (tens of nm) | Current flow, magnetization of 2D magnets, vortices |
| **Quantum oscillations** | Landau quantization | $1/B$ | Fermi-surface areas, effective masses, scattering, Berry phase |
| **Transport** | Charge and heat currents | $T$, $B$, $\omega$ | Carrier type and density, mobility, gaps, scattering |
| **Thermodynamics** | Entropy, magnetization, volume | $T$, $B$, $P$ | DOS at $E_F$, phase transitions, degrees of freedom |

<figure class="fig fig--wide">
<svg viewBox="0 0 860 440" role="img" aria-label="Approximate momentum and energy ranges covered by ARPES, neutron scattering, soft X-ray RIXS, and Raman and infrared spectroscopy, with typical excitations">
  <path class="grid" d="M74 376L634 376"/>
  <text class="t2" x="66" y="380.5" text-anchor="end">0.1 meV</text>
  <path class="grid" d="M74 306.8L634 306.8"/>
  <text class="t2" x="66" y="311.3" text-anchor="end">1 meV</text>
  <path class="grid" d="M74 237.6L634 237.6"/>
  <text class="t2" x="66" y="242.1" text-anchor="end">10 meV</text>
  <path class="grid" d="M74 168.4L634 168.4"/>
  <text class="t2" x="66" y="172.9" text-anchor="end">100 meV</text>
  <path class="grid" d="M74 99.2L634 99.2"/>
  <text class="t2" x="66" y="103.7" text-anchor="end">1 eV</text>
  <path class="grid" d="M74 30L634 30"/>
  <text class="t2" x="66" y="34.5" text-anchor="end">10 eV</text>
  <path class="grid" d="M74 30L74 376"/>
  <text class="t2" x="74" y="395" text-anchor="middle">0</text>
  <path class="grid" d="M214 30L214 376"/>
  <text class="t2" x="214" y="395" text-anchor="middle">0.4</text>
  <path class="grid" d="M354 30L354 376"/>
  <text class="t2" x="354" y="395" text-anchor="middle">0.8</text>
  <path class="grid" d="M494 30L494 376"/>
  <text class="t2" x="494" y="395" text-anchor="middle">1.2</text>
  <path class="grid" d="M634 30L634 376"/>
  <text class="t2" x="634" y="395" text-anchor="middle">1.6</text>
  <path class="axis" d="M74 376L634 376"/>
  <path class="axis" d="M74 30L74 376"/>
  <text class="t2" x="354" y="417" text-anchor="middle">momentum transfer (Å⁻¹)</text>
  <rect class="w1" x="81" y="126.7" width="553" height="249.3" rx="4" fill-opacity="0.6"/>
  <rect class="w2" x="81" y="36.7" width="290.5" height="173.4" rx="4" fill-opacity="0.6"/>
  <rect class="w3" x="74" y="36.7" width="7" height="339.3" rx="4" fill-opacity="0.6"/>
  <path class="edge" d="M80.1 345.8L84.8 328.6L89.5 317.8L94.2 309.8L98.9 303.5L103.6 298.3L108.3 293.9L113 290.1L117.6 286.7L122.3 283.6L127 280.8L131.7 278.3L136.4 276L141.1 273.8L145.8 271.8L150.5 270L155.2 268.2L159.9 266.5L164.6 265L169.3 263.5L174 262.1L178.7 260.7L183.4 259.5L188.1 258.2L192.8 257.1L197.4 256L202.1 254.9L211.5 252.9L220.9 251L230.3 249.2L239.7 247.6L249.1 246.1L258.5 244.6L272.6 242.6L286.6 240.8L300.7 239.1L314.8 237.6L333.6 235.7L352.4 234L375.8 232.2L399.3 230.5L427.5 228.8L455.6 227.4L483.8 226.2L512 225.3L540.1 224.5L568.3 224L596.4 223.6L624.6 223.5L634 223.5"/>
  <path class="edge dash" d="M75.4 282.5L77.3 257.1L79.1 243.6L81 234.2L82.9 227.2L84.7 221.4L86.6 216.6L88.5 212.5L90.3 208.8L92.2 205.6L94.1 202.7L96 200L97.8 197.6L99.7 195.3L101.6 193.2L103.4 191.3L105.3 189.4L107.2 187.7L109 186.1L110.9 184.5L112.8 183.1L114.6 181.7L116.5 180.4L118.4 179.1L120.2 177.9L124 175.6L127.7 173.5L131.4 171.5L135.2 169.7L138.9 168L142.7 166.4L148.3 164.2L153.9 162.1L159.5 160.2L165.1 158.4L172.5 156.3L180 154.3L189.4 152.1L198.7 150.1L209.9 148L223 145.8L237.9 143.7L254.7 141.7L273.4 139.9L294 138.4L316.4 137.3L340.7 136.6L365 136.4L389.3 136.8L411.7 137.7L434.1 139L452.8 140.5L469.6 142.3L484.5 144.1L497.6 146L510.7 148.3L521.9 150.4L531.2 152.4L540.6 154.7L548.1 156.7L555.5 158.9L561.1 160.7L566.7 162.6L572.3 164.7L576.1 166.2L579.8 167.8L583.6 169.5L587.3 171.3L591 173.2L594.8 175.3L598.5 177.6L600.4 178.8L602.2 180L604.1 181.3L606 182.7L607.8 184.2L609.7 185.7L611.6 187.3L613.4 189L615.3 190.8L617.2 192.7L619.1 194.8L620.9 197L622.8 199.4L624.7 202L626.5 204.8L628.4 208L630.3 211.5L632.1 215.5L634 220.2"/>
  <text class="t2" x="424" y="242.5">acoustic phonon</text>
  <text class="t2" x="389" y="160.5">cuprate magnon</text>
  <text class="th" x="354" y="322.2" text-anchor="middle">inelastic neutrons</text>
  <text class="th" x="224.5" y="85.1" text-anchor="middle">RIXS (Cu L edge)</text>
  <text class="th" x="650" y="60">Raman, infrared, THz</text>
  <text class="t2" x="650" y="78">the thin strip at zero momentum</text>
  <text class="th" x="650" y="140">ARPES</text>
  <text class="t2" x="650" y="158">one electron, not a</text>
  <text class="t2" x="650" y="176">pair: occupied bands at</text>
  <text class="t2" x="650" y="194">every k, from about 1 meV</text>
  <text class="t2" x="650" y="212">to several eV below E<tspan dy="3">F</tspan></text>
  <text class="th" x="650" y="262">STM</text>
  <text class="t2" x="650" y="280">one electron, in real space;</text>
  <text class="t2" x="650" y="298">momentum only through</text>
  <text class="t2" x="650" y="316">interference patterns</text>
</svg>
<figcaption>Where the scattering probes can see (typical ranges, not hard limits). Light carries almost no momentum. Soft X-rays reach about 0.85 Å⁻¹ at the copper L edge, just short of the magnetic zone corner. Neutrons cover all momenta but become scarce above a few hundred meV. The two curves are model dispersions: an acoustic phonon and a cuprate-like magnon.</figcaption>
</figure>

## ARPES: band structure and self-energy

**Angle-resolved photoemission spectroscopy** measures the occupied electronic band structure $E(\mathbf{k})$ directly. A photon of energy $h\nu$ ejects an electron, and the photoelectron's kinetic energy and emission angle determine the energy and crystal momentum it had inside the solid.

### Kinematics

Energy conservation gives the binding energy relative to the Fermi level:

$$E_B = h\nu - W - E_{kin},$$

where $W$ is the work function. The surface breaks translational symmetry only along its normal, so the **momentum component parallel to the surface is conserved**:

$$k_\parallel = \frac{1}{\hbar}\sqrt{2 m E_{kin}}\,\sin\theta .$$

In practical units $k_\parallel = 0.512\,\text{Å}^{-1}\sqrt{E_{kin}/\text{eV}}\,\sin\theta$. A helium lamp (21.2 eV, so $E_{kin} \approx 17$ eV) reaches 2.1 Å⁻¹, well beyond a cuprate's zone boundary at $\pi/a = 0.82$ Å⁻¹. A 6 eV laser leaves the electron about 1.6 eV and stops at 0.65 Å⁻¹, inside the zone.

A hemispherical analyzer with a 2D detector records intensity over $(E_{kin},\theta)$, which is one slice of $E(k_\parallel)$ per acquisition. Deflector-based analyzers map a 2D region of $\mathbf{k}$ without rotating the sample, and time-of-flight "momentum microscopes" collect the full $(k_x,k_y,E)$ volume at once. The perpendicular component $k_\perp$ is not conserved. It is reconstructed by varying $h\nu$, usually with a free-electron final-state model and an empirical inner potential. For this reason ARPES works best on quasi-2D materials (cuprates, graphene, transition-metal dichalcogenides, moiré heterostructures), where the $k_\perp$ dispersion is weak.

### The spectral function

In the sudden approximation the photocurrent is the **single-particle spectral function**, multiplied by the Fermi function, a matrix element, and the experimental resolution:

$$I(\mathbf{k},\omega) \propto |M_{fi}(\mathbf{k},h\nu)|^2\, f(\omega)\, A(\mathbf{k},\omega).$$

The spectral function is the imaginary part of the retarded Green's function:

$$A(\mathbf{k},\omega) = -\frac{1}{\pi}\,\mathrm{Im}\,G^R(\mathbf{k},\omega)
= \frac{1}{\pi}\,\frac{|\Sigma''(\mathbf{k},\omega)|}{[\omega - \epsilon^0_\mathbf{k} - \Sigma'(\mathbf{k},\omega)]^2 + [\Sigma''(\mathbf{k},\omega)]^2}.$$

For non-interacting electrons $A$ is a delta function on the bare dispersion $\epsilon^0_\mathbf{k}$. Interactions enter through the **self-energy** $\Sigma = \Sigma' + i\Sigma''$, and ARPES can measure both parts:

- **$\Sigma'$ renormalizes the dispersion.** The quasiparticle band crosses $E_F$ where $\omega - \epsilon^0_\mathbf{k} - \Sigma' = 0$. The ratio of bare to renormalized velocity gives the mass enhancement $m^*/m = 1 + \lambda$, with $\lambda = -\partial\Sigma'/\partial\omega|_{\omega=0}$. A **kink** in the dispersion at a phonon or magnon energy is the standard signature of electron-boson coupling.
- **$\Sigma''$ sets the linewidth.** At fixed $\omega$ the peak width in momentum is $\Delta k = 2|\Sigma''|/(\hbar v_F)$, which gives the quasiparticle scattering rate. A Fermi liquid has $\Sigma'' \propto \omega^2 + (\pi k_B T)^2$. The cuprate strange metal instead shows $\Sigma'' \propto \max(|\omega|, k_BT)$, the marginal-Fermi-liquid form.

<figure class="fig">
<svg viewBox="0 0 800 350" role="img" aria-label="Computed ARPES spectra near a phonon kink: momentum distribution curves on the left, and extracted dispersion on the right">
  <path class="grid" d="M66 273.1L376 273.1"/>
  <text class="t2" x="58" y="277.6" text-anchor="end">−200</text>
  <path class="grid" d="M66 218.8L376 218.8"/>
  <text class="t2" x="58" y="223.3" text-anchor="end">−150</text>
  <path class="grid" d="M66 164.4L376 164.4"/>
  <text class="t2" x="58" y="168.9" text-anchor="end">−100</text>
  <path class="grid" d="M66 110.1L376 110.1"/>
  <text class="t2" x="58" y="114.6" text-anchor="end">−50</text>
  <path class="grid" d="M66 55.7L376 55.7"/>
  <text class="t2" x="58" y="60.2" text-anchor="end">0</text>
  <path class="grid" d="M110.3 34L110.3 284"/>
  <text class="t2" x="110.3" y="303" text-anchor="middle">−0.1</text>
  <path class="grid" d="M221 34L221 284"/>
  <text class="t2" x="221" y="303" text-anchor="middle">−0.05</text>
  <path class="grid" d="M331.7 34L331.7 284"/>
  <text class="t2" x="331.7" y="303" text-anchor="middle">0</text>
  <path class="axis" d="M66 284L376 284"/>
  <path class="axis" d="M66 34L66 284"/>
  <text class="t2" x="221" y="325" text-anchor="middle">k − k<tspan dy="3">F</tspan><tspan dy="-3"> (Å⁻¹)</tspan></text>
  <text class="t2" x="22" y="22">energy (meV)</text>
  <path class="s1" d="M66 246.8L91 244.7L116 244.5L141.1 246.2L166.1 248.9L191.1 251.7L216.1 254L241.1 255.8L266.2 257.1L291.2 258.1L316.2 258.9L341.2 259.4L366.3 259.9L376 260"/>
  <path class="s1" d="M66 233.7L91 231.1L116 229.7L141.1 230.4L166.1 232.8L191.1 235.7L216.1 238.2L241.1 240.3L266.2 241.9L291.2 243L316.2 243.9L341.2 244.5L366.3 245L376 245.2"/>
  <path class="s1" d="M66 220.7L91 217.8L116 215.5L141.1 215.1L166.1 216.7L191.1 219.5L216.1 222.3L241.1 224.7L266.2 226.5L291.2 227.9L316.2 228.9L341.2 229.6L366.3 230.2L376 230.4"/>
  <path class="s1" d="M66 207.6L91 204.7L116 201.9L141.1 200.4L166.1 201L191.1 203.4L216.1 206.3L241.1 209L266.2 211L291.2 212.6L316.2 213.8L341.2 214.6L366.3 215.3L376 215.5"/>
  <path class="s1" d="M66 194.3L91 191.7L116 188.7L141.1 186.3L166.1 185.7L191.1 187.3L216.1 190.2L241.1 193.1L266.2 195.5L291.2 197.3L316.2 198.6L341.2 199.6L366.3 200.3L376 200.6"/>
  <path class="s1" d="M66 180.9L91 178.5L116 175.6L141.1 172.7L166.1 171L191.1 171.6L216.1 174.1L241.1 177.1L266.2 179.8L291.2 181.9L316.2 183.4L341.2 184.6L366.3 185.4L376 185.7"/>
  <path class="s1" d="M66 167.2L91 165.1L116 162.3L141.1 159.3L166.1 156.9L191.1 156.4L216.1 158.2L241.1 161.1L266.2 164L291.2 166.4L316.2 168.2L341.2 169.5L366.3 170.4L376 170.7"/>
  <path class="s1" d="M66 153.3L91 151.4L116 148.9L141.1 145.9L166.1 143.1L191.1 141.6L216.1 142.6L241.1 145.2L266.2 148.3L291.2 150.9L316.2 152.9L341.2 154.4L366.3 155.4L376 155.8"/>
  <path class="s1" d="M66 139.1L91 137.4L116 135.2L141.1 132.3L166.1 129.2L191.1 127.2L216.1 127.3L241.1 129.6L266.2 132.7L291.2 135.5L316.2 137.7L341.2 139.3L366.3 140.5L376 140.9"/>
  <path class="s1" d="M66 124.7L91 123.1L116 120.9L141.1 118.1L166.1 115L191.1 112.7L216.1 112.5L241.1 114.6L266.2 117.7L291.2 120.6L316.2 122.8L341.2 124.5L366.3 125.7L376 126.1"/>
  <path class="s1" d="M66 110.7L91 109L116 106.6L140.8 103.3L165.6 99.7L190.7 97.6L215.7 98.8L240.5 102.2L265.3 105.6L290.3 108.3L315.3 110.2L340.4 111.5L365.4 112.4L376 112.7"/>
  <path class="s1" d="M66 100.8L91 100.8L116 100.7L141.1 100.6L166.1 100.3L191.1 99.3L202 97.8L206.8 96.2L210.1 94.5L212.8 92.6L215.9 89.5L220.1 84.7L221.2 83.7L221.9 83.3L222.6 83L223.2 82.9L223.9 83L224.5 83.2L225.4 83.7L226.8 84.9L232.3 91.1L235 93.4L238.1 95.4L242.7 97.2L267.7 100L292.7 100.5L317.8 100.7L342.8 100.7L367.8 100.8L376 100.8"/>
  <path class="s1" d="M66 86.2L91 86.2L116 86.2L141.1 86.1L166.1 86.1L191.1 86.1L216.1 86L241.1 85.6L251.1 84.6L254.4 83.7L256.4 82.8L257.8 81.9L258.9 80.9L260 79.7L260.9 78.3L262 76.3L264.6 70L265.1 69.2L265.5 68.6L265.7 68.4L266 68.3L266.2 68.2L266.4 68.3L266.6 68.4L266.8 68.6L267.3 69.1L267.7 69.9L270.4 76.2L271.5 78.3L272.6 79.9L273.7 81.1L275 82.2L276.8 83.2L280.1 84.3L305.1 85.9L330.2 86.1L355.2 86.1L376 86.1"/>
  <path class="s1" d="M66 71.5L91 71.5L116 71.5L141.1 71.5L166.1 71.5L191.1 71.5L216.1 71.4L241.1 71.4L266.2 71.2L283.2 70.2L287.2 69.3L289.4 68.4L290.8 67.6L291.9 66.7L293 65.5L293.9 64.2L294.7 62.6L296.1 59.7L297.6 55.7L298.1 54.8L298.5 54.1L298.7 53.8L298.9 53.7L299.2 53.6L299.4 53.6L299.6 53.6L299.8 53.8L300.1 54.1L300.5 54.8L301.4 56.8L303.1 61.2L304.3 63.4L305.1 64.9L306.2 66.2L307.4 67.3L308.9 68.3L311.3 69.3L336.4 71.2L361.4 71.4L376 71.4"/>
  <path class="s1" d="M66 56.8L91 56.8L116 56.8L141.1 56.8L166.1 56.8L191.1 56.8L216.1 56.8L241.1 56.8L266.2 56.7L291.2 56.6L312.9 55.6L317.1 54.8L319.3 54L320.9 53.1L322 52.2L323.1 51.1L324 49.8L324.8 48.3L326 45.9L327.9 40.9L328.4 40L328.8 39.3L329.1 39.1L329.3 38.9L329.5 38.9L329.7 38.9L329.9 39.1L330.2 39.3L330.6 39.9L331.3 41.3L333.5 46.9L334.6 49.1L335.5 50.5L336.6 51.8L337.9 52.9L339.7 54L342.8 55L367.8 56.6L376 56.7"/>
  <path class="grid" d="M450 273.1L760 273.1"/>
  <text class="t2" x="442" y="277.6" text-anchor="end">−200</text>
  <path class="grid" d="M450 218.8L760 218.8"/>
  <text class="t2" x="442" y="223.3" text-anchor="end">−150</text>
  <path class="grid" d="M450 164.4L760 164.4"/>
  <text class="t2" x="442" y="168.9" text-anchor="end">−100</text>
  <path class="grid" d="M450 110.1L760 110.1"/>
  <text class="t2" x="442" y="114.6" text-anchor="end">−50</text>
  <path class="grid" d="M450 55.7L760 55.7"/>
  <text class="t2" x="442" y="60.2" text-anchor="end">0</text>
  <path class="grid" d="M481 34L481 284"/>
  <text class="t2" x="481" y="303" text-anchor="middle">−0.1</text>
  <path class="grid" d="M558.5 34L558.5 284"/>
  <text class="t2" x="558.5" y="303" text-anchor="middle">−0.05</text>
  <path class="grid" d="M636 34L636 284"/>
  <text class="t2" x="636" y="303" text-anchor="middle">0</text>
  <path class="grid" d="M713.5 34L713.5 284"/>
  <text class="t2" x="713.5" y="303" text-anchor="middle">0.05</text>
  <path class="axis" d="M450 284L760 284"/>
  <path class="axis" d="M450 34L450 284"/>
  <text class="t2" x="605" y="325" text-anchor="middle">k − k<tspan dy="3">F</tspan><tspan dy="-3"> (Å⁻¹)</tspan></text>
  <path class="w1" d="M450 273.1L450 272L450 270.9L450 269.9L450 268.8L450 267.7L450 266.6L450 265.5L450 264.4L450 263.3L450 262.2L450 261.1L450 260L450 258.9L450 257.8L450 256.7L450 255.7L450 254.6L450 253.5L450 252.4L450 251.3L450 250.2L450 249.1L450 248L450 246.9L450 245.8L450 244.7L450 243.6L450 242.5L450 241.5L450 240.4L450 239.3L450 238.2L450 237.1L450 236L450 234.9L450 233.8L450 232.7L450 231.6L450 230.5L450 229.4L450 228.3L450 227.2L450 226.2L450 225.1L450 224L450 222.9L450 221.8L450 220.7L450 219.6L450 218.5L450 217.4L450 216.3L450 215.2L450 214.1L450 213L450 212L450 210.9L450 209.8L450 208.7L450 207.6L450 206.5L450 205.4L450 204.3L450 203.2L450 202.1L450 201L450.5 199.9L451.2 198.8L451.9 197.8L452.6 196.7L453.3 195.6L453.9 194.5L454.6 193.4L455.3 192.3L456 191.2L456.7 190.1L457.3 189L458 187.9L458.7 186.8L459.3 185.7L460 184.6L460.7 183.6L461.3 182.5L462 181.4L462.6 180.3L463.2 179.2L463.9 178.1L464.5 177L465.1 175.9L465.8 174.8L466.4 173.7L467 172.6L467.6 171.5L468.2 170.4L468.8 169.4L469.4 168.3L470 167.2L470.5 166.1L471.1 165L471.7 163.9L472.2 162.8L472.8 161.7L473.3 160.6L473.8 159.5L474.3 158.4L474.9 157.3L475.4 156.2L475.9 155.1L476.3 154.1L476.8 153L477.3 151.9L477.7 150.8L478.2 149.7L478.6 148.6L479 147.5L479.4 146.4L479.8 145.3L480.1 144.2L480.5 143.1L480.8 142L481.1 140.9L481.4 139.9L481.6 138.8L481.9 137.7L482.1 136.6L482.3 135.5L482.4 134.4L482.5 133.3L482.6 132.2L482.7 131.1L482.7 130L482.7 128.9L482.7 127.8L482.6 126.7L482.5 125.7L482.4 124.6L482.3 123.5L482.2 122.4L482.2 121.3L482.3 120.2L482.5 119.1L482.9 118L483.6 116.9L484.8 115.8L486.5 114.7L488.8 113.6L492 112.5L496.2 111.5L501.5 110.4L507.8 109.3L514.8 108.2L522 107.1L528.9 106L535.2 104.9L541 103.8L546 102.7L550.5 101.6L554.4 100.5L558 99.4L561.2 98.3L564.2 97.3L566.9 96.2L569.5 95.1L571.9 94L574.2 92.9L576.4 91.8L578.6 90.7L580.7 89.6L582.7 88.5L584.7 87.4L586.6 86.3L588.5 85.2L590.3 84.1L592.1 83L593.9 82L595.7 80.9L597.5 79.8L599.2 78.7L600.9 77.6L602.6 76.5L604.3 75.4L605.9 74.3L607.6 73.2L609.2 72.1L610.9 71L612.5 69.9L614.1 68.8L615.7 67.8L617.3 66.7L618.8 65.6L620.4 64.5L622 63.4L623.6 62.3L625.1 61.2L626.7 60.1L628.2 59L629.8 57.9L631.3 56.8L632.9 55.7L639.1 55.7L637.5 56.8L636 57.9L634.4 59L632.9 60.1L631.3 61.2L629.8 62.3L628.2 63.4L626.6 64.5L625.1 65.6L623.5 66.7L621.9 67.8L620.3 68.8L618.7 69.9L617.1 71L615.5 72.1L613.9 73.2L612.3 74.3L610.6 75.4L608.9 76.5L607.3 77.6L605.6 78.7L603.9 79.8L602.1 80.9L600.4 82L598.6 83L596.8 84.1L595 85.2L593.2 86.3L591.3 87.4L589.4 88.5L587.5 89.6L585.5 90.7L583.5 91.8L581.5 92.9L579.5 94L577.4 95.1L575.3 96.2L573.3 97.3L571.2 98.3L569.3 99.4L567.5 100.5L565.8 101.6L564.4 102.7L563.4 103.8L562.8 104.9L562.9 106L563.7 107.1L565.4 108.2L568.2 109.3L572.1 110.4L576.9 111.5L582.1 112.5L587.2 113.6L591.9 114.7L596 115.8L599.4 116.9L602.2 118L604.5 119.1L606.3 120.2L607.8 121.3L608.9 122.4L609.8 123.5L610.5 124.6L611.1 125.7L611.5 126.7L611.8 127.8L612 128.9L612.2 130L612.3 131.1L612.3 132.2L612.3 133.3L612.3 134.4L612.2 135.5L612.1 136.6L612 137.7L611.8 138.8L611.6 139.9L611.4 140.9L611.2 142L610.9 143.1L610.6 144.2L610.3 145.3L610 146.4L609.7 147.5L609.3 148.6L609 149.7L608.6 150.8L608.2 151.9L607.8 153L607.4 154.1L607 155.1L606.6 156.2L606.2 157.3L605.7 158.4L605.3 159.5L604.8 160.6L604.4 161.7L603.9 162.8L603.4 163.9L602.9 165L602.5 166.1L602 167.2L601.5 168.3L601 169.4L600.4 170.4L599.9 171.5L599.4 172.6L598.9 173.7L598.3 174.8L597.8 175.9L597.3 177L596.7 178.1L596.2 179.2L595.6 180.3L595.1 181.4L594.5 182.5L594 183.6L593.4 184.6L592.8 185.7L592.3 186.8L591.7 187.9L591.1 189L590.5 190.1L590 191.2L589.4 192.3L588.8 193.4L588.2 194.5L587.6 195.6L587 196.7L586.4 197.8L585.8 198.8L585.2 199.9L584.6 201L584 202.1L583.4 203.2L582.8 204.3L582.2 205.4L581.6 206.5L581 207.6L580.4 208.7L579.8 209.8L579.2 210.9L578.5 212L577.9 213L577.3 214.1L576.7 215.2L576.1 216.3L575.4 217.4L574.8 218.5L574.2 219.6L573.6 220.7L572.9 221.8L572.3 222.9L571.7 224L571.1 225.1L570.4 226.2L569.8 227.2L569.2 228.3L568.5 229.4L567.9 230.5L567.3 231.6L566.6 232.7L566 233.8L565.4 234.9L564.7 236L564.1 237.1L563.5 238.2L562.8 239.3L562.2 240.4L561.5 241.5L560.9 242.5L560.3 243.6L559.6 244.7L559 245.8L558.3 246.9L557.7 248L557.1 249.1L556.4 250.2L555.8 251.3L555.1 252.4L554.5 253.5L553.8 254.6L553.2 255.7L552.5 256.7L551.9 257.8L551.2 258.9L550.6 260L550 261.1L549.3 262.2L548.7 263.3L548 264.4L547.4 265.5L546.7 266.6L546.1 267.7L545.4 268.8L544.8 269.9L544.1 270.9L543.5 272L542.8 273.1Z"/>
  <path class="edge dash" d="M481 273.1L495.8 252.4L510.6 231.6L525.4 210.9L540.2 190.1L555 169.4L569.8 148.6L584.6 127.8L599.4 107.1L614.2 86.3L629 65.6L636 55.7"/>
  <path class="s1" d="M471.1 273.1L485.5 251.3L499.6 229.4L513.2 207.6L524.9 187.9L532.1 174.8L536.5 166.1L539.6 159.5L541.9 154.1L543.6 149.7L544.7 146.4L545.7 143.1L546.2 140.9L546.7 138.8L547.1 136.6L547.4 134.4L547.5 132.2L547.5 131.1L547.5 130L547.4 128.9L547.2 127.8L547 126.7L546.8 125.7L546.5 124.6L546.1 123.5L545.6 122.4L545 121.3L544.3 120.2L543.5 119.1L542.6 118L541.5 116.9L540.4 115.8L538 113.6L537 112.5L536.5 111.5L536.8 110.4L538 109.3L540.1 108.2L542.8 107.1L555.2 102.7L558.1 101.6L561 100.5L563.6 99.4L568.7 97.3L573.4 95.1L577.9 92.9L582 90.7L588 87.4L593.6 84.1L600.7 79.8L610.7 73.2L631.3 59L636 55.7"/>
  <path class="edge dash" d="M450 110.1L760 110.1"/>
  <text class="t2" x="758.5" y="127.1" text-anchor="end">phonon energy</text>
  <text class="t2" x="581.8" y="68.8" text-anchor="end">half the bare slope</text>
  <text class="t2" x="648.4" y="222.8">bare band</text>
  <path class="edge" d="M519.8 218.8L642.2 218.8"/>
</svg>
<figcaption>Model spectra for electrons coupled to a 50 meV phonon with λ = 1. Left: momentum distribution curves offset by energy. Right: their peak positions (line) and full widths (band). Within 50 meV of the Fermi level the band is flattened by a factor 1 + λ = 2 and the peaks are sharp. Below, an electron can shed a phonon, so the lifetime drops and the lines broaden.</figcaption>
</figure>

The matrix element $M_{fi}$ depends on photon energy and polarization. It can suppress whole bands in some geometries. Experiments exploit this to identify orbital character, and it must be accounted for before drawing conclusions from missing intensity.

### EDCs and MDCs

The $I(\mathbf{k},\omega)$ image is analyzed along two orthogonal cuts:

| Cut | Fixed variable | Best for |
|---|---|---|
| **EDC** (energy distribution curve) | $\mathbf{k}$ | Gaps: superconducting gap, pseudogap, CDW gap, seen as loss of weight at $E_F$ and coherence peaks at $\pm\Delta$. Often symmetrized, $I(\omega)+I(-\omega)$, to remove the Fermi function. |
| **MDC** (momentum distribution curve) | $\omega$ | Dispersion and self-energy. For a locally linear bare band the MDC is a Lorentzian whose center gives $\Sigma'$ and whose width gives $\Sigma''$. |

### Variants and current capabilities

- **Fermi-surface mapping:** integrating a narrow window at $E_F$ and plotting against $(k_x,k_y)$ gives an image of the Fermi surface.
- **Spin-resolved ARPES** adds a Mott or exchange-scattering (VLEED) spin detector. It confirmed spin-momentum locking on topological-insulator surfaces. Spin-integrated and spin-resolved ARPES are now also used to test altermagnets, whose band splitting was first observed in MnTe in 2024.
- **Laser ARPES** (photon energies around 6–11 eV) reaches sub-meV energy resolution and larger probing depth, at the cost of a small accessible $k$ range.
- **Micro- and nano-ARPES** focus synchrotron beams to micrometer and sub-micrometer spots. This is essential for exfoliated 2D materials and twisted moiré devices, which are rarely larger than tens of micrometers. Combined with gating, these instruments measure how bands change with carrier density.
- **Time-resolved ARPES** (pump-probe, typically with high-harmonic or 6 eV laser sources) populates unoccupied states and follows their relaxation on femtosecond timescales. It gives access to the band structure above $E_F$, to coherent phonons, and to light-induced (Floquet) band replicas.

**Strengths and limitations.** ARPES is the only probe that resolves the spectral function in both energy and momentum, so it is the reference measurement for dispersions, Fermi surfaces, anisotropic gaps, and self-energies. It probes only a few atomic layers, so it needs atomically clean surfaces (cleaved or grown in situ) in ultra-high vacuum. It is at its best for 2D-like band structures, and it sees only occupied states unless the sample is pumped.

## STM and STS: real-space local density of states

**Scanning tunneling microscopy** resolves position rather than momentum, down to single atoms. A sharp metal tip is held a few ångströms from a conducting surface. Electrons tunnel through the vacuum barrier, giving a current that depends exponentially on the tip-sample distance $d$:

$$I \propto e^{-2\kappa d}, \qquad \kappa = \frac{\sqrt{2m\phi}}{\hbar}.$$

For a typical barrier $\phi \approx 4$ eV, $\kappa \approx 1\ \text{\AA}^{-1}$, so the current changes by nearly an order of magnitude per ångström. This is the origin of STM's picometer vertical resolution. A feedback loop holds $I$ constant while the tip rasters, producing a **topograph**: a contour of constant integrated local density of states, not simply of atomic heights.

### Tunneling spectroscopy

In the Tersoff-Hamann approximation with a featureless tip DOS, the current integrates the sample's **local density of states** over the bias window:

$$I(\mathbf{r},V) \propto \int_0^{eV} \rho_s(\mathbf{r},\omega)\, T(\omega,eV)\, d\omega .$$

The differential conductance, measured with a lock-in amplifier, is approximately the LDOS at energy $eV$:

$$\left.\frac{dI}{dV}\right|_{\mathbf{r},V} \propto \rho_s(\mathbf{r},\, eV).$$

Recording a spectrum at every pixel gives a **spectroscopic map** of the LDOS at each energy. Such maps have imaged gap inhomogeneity in cuprates, Abrikosov vortex cores, impurity bound states, and correlated insulating states in moiré graphene. The thermal energy resolution is about $3.5\,k_BT$. State-of-the-art instruments therefore run in dilution refrigerators at tens of millikelvin, often in vector magnetic fields.

<figure class="fig">
<svg viewBox="0 0 740 330" role="img" aria-label="Tunneling spectra of a superconducting gap of one millielectronvolt at three temperatures">
  <path class="grid" d="M60 270L580 270"/>
  <text class="t2" x="52" y="274.5" text-anchor="end">0</text>
  <path class="grid" d="M60 209.5L580 209.5"/>
  <text class="t2" x="52" y="214" text-anchor="end">1</text>
  <path class="grid" d="M60 149L580 149"/>
  <text class="t2" x="52" y="153.5" text-anchor="end">2</text>
  <path class="grid" d="M60 88.5L580 88.5"/>
  <text class="t2" x="52" y="93" text-anchor="end">3</text>
  <path class="grid" d="M60 34L60 270"/>
  <text class="t2" x="60" y="289" text-anchor="middle">−4</text>
  <path class="grid" d="M125 34L125 270"/>
  <text class="t2" x="125" y="289" text-anchor="middle">−3</text>
  <path class="grid" d="M190 34L190 270"/>
  <text class="t2" x="190" y="289" text-anchor="middle">−2</text>
  <path class="grid" d="M255 34L255 270"/>
  <text class="t2" x="255" y="289" text-anchor="middle">−1</text>
  <path class="grid" d="M320 34L320 270"/>
  <text class="t2" x="320" y="289" text-anchor="middle">0</text>
  <path class="grid" d="M385 34L385 270"/>
  <text class="t2" x="385" y="289" text-anchor="middle">1</text>
  <path class="grid" d="M450 34L450 270"/>
  <text class="t2" x="450" y="289" text-anchor="middle">2</text>
  <path class="grid" d="M515 34L515 270"/>
  <text class="t2" x="515" y="289" text-anchor="middle">3</text>
  <path class="grid" d="M580 34L580 270"/>
  <text class="t2" x="580" y="289" text-anchor="middle">4</text>
  <path class="axis" d="M60 270L580 270"/>
  <path class="axis" d="M60 34L60 270"/>
  <text class="t2" x="320" y="311" text-anchor="middle">sample bias (mV)</text>
  <text class="t2" x="16" y="22">dI/dV, normalized</text>
  <path class="s1" d="M60 207.5L85 207L110.1 206.4L135.1 205.4L160.1 203.8L185.1 200.9L202 197.5L211.5 194.4L217.6 191.7L222.2 189L225.8 186.5L228.7 183.9L231.3 181.1L233.5 178.3L235.5 175.3L237.1 172.5L238.8 169.2L240.1 166.2L241.3 162.6L242.7 158.5L243.6 154.9L244.6 150.8L245.6 146.1L246.6 140.5L247.2 136.1L247.8 131.2L248.5 125.6L249.2 119.1L249.8 111.5L250.5 102.5L251.1 91.8L252.4 65.9L253.1 53.2L253.4 48.5L253.7 46.1L254 47.1L254.4 52.4L254.7 62.4L255 76.9L255.7 115.5L256.3 156L256.6 173.8L257 189L257.3 201.8L257.6 212.3L257.9 220.8L258.2 227.7L258.6 233.2L258.9 237.8L259.2 241.4L259.6 244.5L259.9 247L260.2 249.2L260.5 251L260.9 252.5L261.2 253.9L261.5 255.1L262.1 257L262.8 258.5L263.4 259.8L264.1 260.8L264.8 261.6L265.7 262.7L266.7 263.5L268 264.4L269.9 265.3L272.9 266.3L281.3 267.7L306.4 268.7L331.4 268.7L356.4 267.9L364.5 266.9L368.1 266L370.4 265.2L372 264.4L373.3 263.5L374.3 262.7L375.3 261.6L375.9 260.8L376.6 259.8L377.2 258.5L377.8 257L378.5 255.1L378.8 253.9L379.2 252.5L379.5 251L379.8 249.2L380.1 247L380.4 244.5L380.8 241.4L381.1 237.8L381.4 233.2L381.8 227.7L382.1 220.8L382.4 212.3L382.7 201.8L383.1 189L383.4 173.8L384 136.3L384.7 95.2L385 76.9L385.3 62.4L385.6 52.4L386 47.1L386.3 46.1L386.6 48.5L386.9 53.2L388.2 79.5L388.9 91.8L389.6 102.5L390.2 111.5L390.8 119.1L391.5 125.6L392.2 131.2L392.8 136.1L393.8 142.4L394.8 147.7L395.7 152.3L396.7 156.2L398 160.7L399.3 164.5L400.6 167.7L402.2 171.3L403.9 174.3L405.8 177.3L408.1 180.4L410.7 183.2L413.9 186.2L417.8 189L423 192L430.8 195.3L445.8 199.3L470.8 202.9L495.8 204.9L520.8 206L545.9 206.8L570.9 207.3L580 207.5"/>
  <text x="407.8" y="94.5">0.1 K  (3.5 kT = 0.03 meV)</text>
  <path class="s2" d="M60 207.5L85 207L110.1 206.3L135.1 205.2L160.1 203.5L185.1 200.3L198.4 197.1L206.9 194.1L213.4 190.9L218.9 187.4L224.8 182.8L235.8 172.5L238.1 170.7L239.7 169.7L240.7 169.3L241.7 169L242.7 168.8L243.3 168.8L244 168.9L244.6 169.1L245.2 169.3L245.9 169.7L246.6 170.2L247.2 170.8L248.2 171.9L249.2 173.2L250.1 174.9L251.1 176.8L252.4 179.7L254 184L256.3 191.1L263.1 215.8L266.7 228.2L269.3 236L271.6 242L273.5 246.4L275.5 250.2L277.4 253.5L279.4 256.2L281.3 258.4L283.3 260.3L285.6 262.1L288.1 263.7L291.4 265.2L295.9 266.5L305.1 267.9L330.1 268.2L340.2 267.3L345.3 266.2L348.9 265L351.9 263.7L354.1 262.3L356.4 260.6L358.3 258.8L360.3 256.6L362.2 253.9L364.2 250.8L366.1 247.1L368.1 242.8L370.4 236.9L373 229.2L379.8 205L383.7 191.1L385.6 185L387.3 180.5L388.6 177.5L389.6 175.5L390.5 173.7L391.5 172.3L392.5 171.1L393.1 170.5L393.8 169.9L394.4 169.5L395.1 169.2L395.7 169L396.4 168.8L397 168.8L398 168.9L399 169.2L400.3 169.7L401.9 170.7L404.8 173L416.2 183.6L421.7 187.9L427.6 191.4L435.1 194.9L446.4 198.5L471.1 202.6L496.1 204.7L521.2 206L546.2 206.8L571.2 207.3L580 207.5"/>
  <text x="443.5" y="172">1.5 K  (3.5 kT = 0.45 meV)</text>
  <path class="s3" d="M60 207.3L85 206.6L110.1 205.7L135.1 204.2L160.1 202L185.1 198.9L208.8 196.5L218.6 196.6L225.8 197.6L231.9 199.2L237.8 201.4L244 204.7L251.4 209.8L270.6 226.5L283.6 237.7L291.7 243.4L298.5 247.1L304.7 249.7L310.6 251.3L316.4 252.2L321.9 252.3L327.5 251.7L333.3 250.3L339.5 248L346 244.7L353.8 239.6L373 223.2L386.9 211.1L394.4 205.7L400.6 202.2L406.4 199.7L412.6 197.9L420.1 196.7L431.8 196.5L456.8 199.2L481.9 202.2L506.9 204.4L531.9 205.8L556.9 206.7L580 207.3"/>
  <text x="66.5" y="226.4">4.2 K  (3.5 kT = 1.27 meV)</text>
</svg>
<figcaption>The same 1 meV gap measured at three temperatures. The gap itself is held fixed here to isolate the instrument: the Fermi edge of the tip smears features by about 3.5 kT, and at 4.2 K a full gap looks like a shallow dip. This is why tunneling experiments on small gaps run at millikelvin temperatures.</figcaption>
</figure>

### Quasiparticle interference

Defects scatter Bloch electrons. Interference between incoming and scattered waves produces standing-wave modulations of the LDOS at wavevectors $\mathbf{q} = \mathbf{k}_f - \mathbf{k}_i$ connecting points on the constant-energy contour $E(\mathbf{k}) = \omega$. The Fourier transform of a $dI/dV$ map turns these ripples into peaks whose positions reflect the contour's geometry, weighted by its joint density of states. **Quasiparticle interference** (QPI) therefore recovers momentum-space information, including gap anisotropy and, with phase-sensitive analysis, the sign structure of a superconducting order parameter, from a real-space measurement. It complements ARPES, and it can see unoccupied states and surfaces that cannot be cleaved.

### Extensions

- **Spin-polarized STM** uses a magnetic tip to image spin contrast and resolves noncollinear magnetic textures such as skyrmions atom by atom.
- **ESR-STM** combines electron spin resonance with tunneling. It reaches neV energy resolution on single surface atoms and enables coherent control of individual spins.
- **Josephson STM** uses a superconducting tip to map the local superfluid density and pair-density modulations.
- **Non-contact AFM with qPlus sensors** resolves chemical bonds within single molecules and images insulating surfaces that STM cannot access.

**Strengths and limitations.** STM gives atomic-scale real-space images of the LDOS with meV or better spectroscopic resolution. It is the natural tool for inhomogeneous states and single impurities, and through QPI it also gives momentum-resolved gap structure. It is surface-only, needs a clean conducting surface, and measures a convolution of tip and sample states. Spectra also depend on the tip-height setpoint, a well-known artifact to control for.

## Neutron scattering: structure and magnetism

Thermal neutrons have wavelengths of 1–2 Å, comparable to interatomic spacings, and energies of tens of meV (1.8 Å corresponds to 25 meV), comparable to phonon and magnon energies. They carry no charge, so they penetrate bulk samples and sample environments (cryostats, magnets, pressure cells) and scatter from nuclei. They carry a magnetic moment, so they also scatter from unpaired electron spins. A single technique therefore determines both *where* atoms and spins sit and *how* they move.

### Elastic scattering: crystal and magnetic structure

Diffraction intensity concentrates at reciprocal-lattice vectors, weighted by the nuclear structure factor:

$$I(\mathbf{Q}) \propto |F(\mathbf{Q})|^2, \qquad F(\mathbf{Q}) = \sum_j b_j\, e^{i\mathbf{Q}\cdot\mathbf{r}_j}\, e^{-W_j},$$

where $b_j$ is the **scattering length** of nucleus $j$ and $e^{-W_j}$ its Debye-Waller factor. The scattering length varies irregularly with atomic number and isotope, whereas X-ray form factors grow with electron count. Neutrons therefore locate light atoms (H, Li, O) next to heavy ones, distinguish neighboring elements, and allow isotope contrast (H/D substitution).

Magnetic scattering adds **magnetic Bragg peaks** at the ordering wavevector, for example at half-integer positions for a simple antiferromagnet. The magnetic cross-section carries a polarization factor:

$$I_{mag}(\mathbf{Q}) \propto |f(\mathbf{Q})|^2\, \sum_{\alpha\beta}\big(\delta_{\alpha\beta} - \hat{Q}_\alpha\hat{Q}_\beta\big)\, S^\alpha(\mathbf{Q})\,S^\beta(-\mathbf{Q}).$$

Neutrons see only the **spin component perpendicular to $\mathbf{Q}$**. Measuring several reflections therefore determines the spin direction as well as the ordering pattern. Neutron diffraction confirmed antiferromagnetic order for the first time (MnO, Shull and Smart, 1949) and remains the standard method for solving magnetic structures. Polarization analysis separates nuclear from magnetic scattering and longitudinal from transverse spin fluctuations.

### Inelastic scattering: phonons, magnons, and continua

When the neutron exchanges energy with the sample, the double-differential cross-section measures $S(\mathbf{Q},\omega)$ directly:

$$\frac{d^2\sigma}{d\Omega\, dE_f} \propto \frac{k_f}{k_i}\, S(\mathbf{Q},\omega).$$

Triple-axis spectrometers measure selected points of $(\mathbf{Q},\omega)$ with high precision. Time-of-flight spectrometers with large detector arrays record four-dimensional $(\mathbf{Q},\omega)$ volumes. Together they map **phonon** dispersions from nuclear scattering and **magnon** dispersions from magnetic scattering. Fitting a spin-wave model to magnon dispersions yields the exchange constants. Quantum spin liquids and quantum-critical magnets instead show a broad **continuum** in $S(\mathbf{Q},\omega)$. A continuum is the expected signature of fractionalized excitations such as spinons, although disorder can mimic it.

<figure class="fig">
<svg viewBox="0 0 800 320" role="img" aria-label="Left: sharp spin-wave dispersion of an ordered magnet. Right: broad two-spinon continuum of the spin-half Heisenberg chain">
  <path class="grid" d="M62 260L382 260"/>
  <text class="t2" x="54" y="264.5" text-anchor="end">0</text>
  <path class="grid" d="M62 198.9L382 198.9"/>
  <text class="t2" x="54" y="203.4" text-anchor="end">1</text>
  <path class="grid" d="M62 137.7L382 137.7"/>
  <text class="t2" x="54" y="142.2" text-anchor="end">2</text>
  <path class="grid" d="M62 76.6L382 76.6"/>
  <text class="t2" x="54" y="81.1" text-anchor="end">3</text>
  <path class="grid" d="M62 46L62 260"/>
  <text class="t2" x="62" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M222 46L222 260"/>
  <text class="t2" x="222" y="279" text-anchor="middle">π</text>
  <path class="grid" d="M382 46L382 260"/>
  <text class="t2" x="382" y="279" text-anchor="middle">2π</text>
  <path class="axis" d="M62 260L382 260"/>
  <path class="axis" d="M62 46L62 260"/>
  <text class="t2" x="222" y="301" text-anchor="middle">momentum q (1/lattice spacing)</text>
  <text class="t2" x="18" y="34">energy / J</text>
  <path class="s1" d="M62 260L72.7 234.6L78 222.2L81.6 214.2L85.1 206.4L88.7 198.9L92.2 191.6L94 188.1L95.8 184.7L97.6 181.4L99.3 178.2L101.1 175.1L102.9 172L104.7 169.1L106.4 166.3L108.2 163.6L110 161.1L111.8 158.6L113.6 156.3L115.3 154.1L117.1 152L118.9 150.1L120.7 148.3L122.4 146.6L124.2 145.1L126 143.7L127.8 142.5L129.6 141.3L131.3 140.4L133.1 139.6L134.9 138.9L136.7 138.4L138.4 138L140.2 137.8L142 137.7L143.8 137.8L145.6 138L147.3 138.4L149.1 138.9L150.9 139.6L152.7 140.4L154.4 141.3L156.2 142.5L158 143.7L159.8 145.1L161.6 146.6L163.3 148.3L165.1 150.1L166.9 152L168.7 154.1L170.4 156.3L172.2 158.6L174 161.1L175.8 163.6L177.6 166.3L179.3 169.1L181.1 172L182.9 175.1L184.7 178.2L186.4 181.4L188.2 184.7L190 188.1L193.6 195.2L197.1 202.6L200.7 210.3L204.2 218.2L209.6 230.4L220.2 255.7L222 260L232.7 234.6L238 222.2L241.6 214.2L245.1 206.4L248.7 198.9L252.2 191.6L254 188.1L255.8 184.7L257.6 181.4L259.3 178.2L261.1 175.1L262.9 172L264.7 169.1L266.4 166.3L268.2 163.6L270 161.1L271.8 158.6L273.6 156.3L275.3 154.1L277.1 152L278.9 150.1L280.7 148.3L282.4 146.6L284.2 145.1L286 143.7L287.8 142.5L289.6 141.3L291.3 140.4L293.1 139.6L294.9 138.9L296.7 138.4L298.4 138L300.2 137.8L302 137.7L303.8 137.8L305.6 138L307.3 138.4L309.1 138.9L310.9 139.6L312.7 140.4L314.4 141.3L316.2 142.5L318 143.7L319.8 145.1L321.6 146.6L323.3 148.3L325.1 150.1L326.9 152L328.7 154.1L330.4 156.3L332.2 158.6L334 161.1L335.8 163.6L337.6 166.3L339.3 169.1L341.1 172L342.9 175.1L344.7 178.2L346.4 181.4L348.2 184.7L350 188.1L353.6 195.2L357.1 202.6L360.7 210.3L364.2 218.2L369.6 230.4L380.2 255.7L382 260"/>
  <text class="th" x="222" y="24" text-anchor="middle">Ordered magnet: spin waves</text>
  <path class="grid" d="M442 260L762 260"/>
  <text class="t2" x="434" y="264.5" text-anchor="end">0</text>
  <path class="grid" d="M442 198.9L762 198.9"/>
  <text class="t2" x="434" y="203.4" text-anchor="end">1</text>
  <path class="grid" d="M442 137.7L762 137.7"/>
  <text class="t2" x="434" y="142.2" text-anchor="end">2</text>
  <path class="grid" d="M442 76.6L762 76.6"/>
  <text class="t2" x="434" y="81.1" text-anchor="end">3</text>
  <path class="grid" d="M442 46L442 260"/>
  <text class="t2" x="442" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M602 46L602 260"/>
  <text class="t2" x="602" y="279" text-anchor="middle">π</text>
  <path class="grid" d="M762 46L762 260"/>
  <text class="t2" x="762" y="279" text-anchor="middle">2π</text>
  <path class="axis" d="M442 260L762 260"/>
  <path class="axis" d="M442 46L442 260"/>
  <text class="t2" x="602" y="301" text-anchor="middle">momentum q (1/lattice spacing)</text>
  <text class="t2" x="398" y="34">energy / J</text>
  <path class="w1" d="M442 260L443.8 256.6L445.6 253.3L447.3 249.9L449.1 246.6L450.9 243.3L452.7 239.9L454.4 236.6L456.2 233.3L458 230L459.8 226.6L461.6 223.3L463.3 220.1L465.1 216.8L466.9 213.5L468.7 210.3L470.4 207.1L472.2 203.8L474 200.6L475.8 197.5L477.6 194.3L479.3 191.2L481.1 188L482.9 184.9L484.7 181.9L486.4 178.8L488.2 175.8L490 172.8L491.8 169.8L493.6 166.9L495.3 164L497.1 161.1L498.9 158.2L500.7 155.4L502.4 152.6L504.2 149.8L506 147.1L507.8 144.4L509.6 141.7L511.3 139.1L513.1 136.5L514.9 134L516.7 131.5L518.4 129L520.2 126.6L522 124.2L523.8 121.8L525.6 119.5L527.3 117.3L529.1 115L530.9 112.9L532.7 110.7L534.4 108.6L536.2 106.6L538 104.6L539.8 102.7L541.6 100.8L543.3 98.9L545.1 97.1L546.9 95.4L548.7 93.6L550.4 92L552.2 90.4L554 88.9L555.8 87.4L557.6 85.9L559.3 84.5L561.1 83.2L562.9 81.9L564.7 80.7L566.4 79.5L568.2 78.4L570 77.3L571.8 76.3L573.6 75.4L575.3 74.5L577.1 73.6L578.9 72.8L580.7 72.1L582.4 71.4L584.2 70.8L586 70.3L587.8 69.8L589.6 69.3L591.3 69L593.1 68.6L594.9 68.4L596.7 68.2L598.4 68L600.2 67.9L602 67.9L603.8 67.9L605.6 68L607.3 68.2L609.1 68.4L610.9 68.6L612.7 69L614.4 69.3L616.2 69.8L618 70.3L619.8 70.8L621.6 71.4L623.3 72.1L625.1 72.8L626.9 73.6L628.7 74.5L630.4 75.4L632.2 76.3L634 77.3L635.8 78.4L637.6 79.5L639.3 80.7L641.1 81.9L642.9 83.2L644.7 84.5L646.4 85.9L648.2 87.4L650 88.9L651.8 90.4L653.6 92L655.3 93.6L657.1 95.4L658.9 97.1L660.7 98.9L662.4 100.8L664.2 102.7L666 104.6L667.8 106.6L669.6 108.6L671.3 110.7L673.1 112.9L674.9 115L676.7 117.3L678.4 119.5L680.2 121.8L682 124.2L683.8 126.6L685.6 129L687.3 131.5L689.1 134L690.9 136.5L692.7 139.1L694.4 141.7L696.2 144.4L698 147.1L699.8 149.8L701.6 152.6L703.3 155.4L705.1 158.2L706.9 161.1L708.7 164L710.4 166.9L712.2 169.8L714 172.8L715.8 175.8L717.6 178.8L719.3 181.9L721.1 184.9L722.9 188L724.7 191.2L726.4 194.3L728.2 197.5L730 200.6L731.8 203.8L733.6 207.1L735.3 210.3L737.1 213.5L738.9 216.8L740.7 220.1L742.4 223.3L744.2 226.6L746 230L747.8 233.3L749.6 236.6L751.3 239.9L753.1 243.3L754.9 246.6L756.7 249.9L758.4 253.3L760.2 256.6L762 260L762 260L760.2 256.6L758.4 253.3L756.7 250L754.9 246.6L753.1 243.3L751.3 240L749.6 236.8L747.8 233.5L746 230.3L744.2 227.2L742.4 224L740.7 220.9L738.9 217.9L737.1 214.9L735.3 212L733.6 209.1L731.8 206.3L730 203.5L728.2 200.9L726.4 198.3L724.7 195.7L722.9 193.3L721.1 190.9L719.3 188.6L717.6 186.4L715.8 184.3L714 182.3L712.2 180.4L710.4 178.6L708.7 176.8L706.9 175.2L705.1 173.7L703.3 172.3L701.6 171L699.8 169.7L698 168.7L696.2 167.7L694.4 166.8L692.7 166.1L690.9 165.4L689.1 164.9L687.3 164.5L685.6 164.2L683.8 164L682 164L680.2 164L678.4 164.2L676.7 164.5L674.9 164.9L673.1 165.4L671.3 166.1L669.6 166.8L667.8 167.7L666 168.7L664.2 169.7L662.4 171L660.7 172.3L658.9 173.7L657.1 175.2L655.3 176.8L653.6 178.6L651.8 180.4L650 182.3L648.2 184.3L646.4 186.4L644.7 188.6L642.9 190.9L641.1 193.3L639.3 195.7L637.6 198.3L635.8 200.9L634 203.5L632.2 206.3L630.4 209.1L628.7 212L626.9 214.9L625.1 217.9L623.3 220.9L621.6 224L619.8 227.2L618 230.3L616.2 233.5L614.4 236.8L612.7 240L610.9 243.3L609.1 246.6L607.3 250L605.6 253.3L603.8 256.6L602 260L600.2 256.6L598.4 253.3L596.7 250L594.9 246.6L593.1 243.3L591.3 240L589.6 236.8L587.8 233.5L586 230.3L584.2 227.2L582.4 224L580.7 220.9L578.9 217.9L577.1 214.9L575.3 212L573.6 209.1L571.8 206.3L570 203.5L568.2 200.9L566.4 198.3L564.7 195.7L562.9 193.3L561.1 190.9L559.3 188.6L557.6 186.4L555.8 184.3L554 182.3L552.2 180.4L550.4 178.6L548.7 176.8L546.9 175.2L545.1 173.7L543.3 172.3L541.6 171L539.8 169.7L538 168.7L536.2 167.7L534.4 166.8L532.7 166.1L530.9 165.4L529.1 164.9L527.3 164.5L525.6 164.2L523.8 164L522 164L520.2 164L518.4 164.2L516.7 164.5L514.9 164.9L513.1 165.4L511.3 166.1L509.6 166.8L507.8 167.7L506 168.7L504.2 169.7L502.4 171L500.7 172.3L498.9 173.7L497.1 175.2L495.3 176.8L493.6 178.6L491.8 180.4L490 182.3L488.2 184.3L486.4 186.4L484.7 188.6L482.9 190.9L481.1 193.3L479.3 195.7L477.6 198.3L475.8 200.9L474 203.5L472.2 206.3L470.4 209.1L468.7 212L466.9 214.9L465.1 217.9L463.3 220.9L461.6 224L459.8 227.2L458 230.3L456.2 233.5L454.4 236.8L452.7 240L450.9 243.3L449.1 246.6L447.3 250L445.6 253.3L443.8 256.6L442 260Z"/>
  <path class="s1" d="M442 260L452.7 240L458 230.3L461.6 224L465.1 217.9L468.7 212L472.2 206.3L475.8 200.9L477.6 198.3L479.3 195.7L481.1 193.3L482.9 190.9L484.7 188.6L486.4 186.4L488.2 184.3L490 182.3L491.8 180.4L493.6 178.6L495.3 176.8L497.1 175.2L498.9 173.7L500.7 172.3L502.4 171L504.2 169.7L506 168.7L507.8 167.7L509.6 166.8L511.3 166.1L513.1 165.4L514.9 164.9L516.7 164.5L518.4 164.2L520.2 164L522 164L523.8 164L525.6 164.2L527.3 164.5L529.1 164.9L530.9 165.4L532.7 166.1L534.4 166.8L536.2 167.7L538 168.7L539.8 169.7L541.6 171L543.3 172.3L545.1 173.7L546.9 175.2L548.7 176.8L550.4 178.6L552.2 180.4L554 182.3L555.8 184.3L557.6 186.4L559.3 188.6L561.1 190.9L562.9 193.3L564.7 195.7L566.4 198.3L568.2 200.9L571.8 206.3L575.3 212L578.9 217.9L582.4 224L587.8 233.5L596.7 250L602 260L612.7 240L618 230.3L621.6 224L625.1 217.9L628.7 212L632.2 206.3L635.8 200.9L637.6 198.3L639.3 195.7L641.1 193.3L642.9 190.9L644.7 188.6L646.4 186.4L648.2 184.3L650 182.3L651.8 180.4L653.6 178.6L655.3 176.8L657.1 175.2L658.9 173.7L660.7 172.3L662.4 171L664.2 169.7L666 168.7L667.8 167.7L669.6 166.8L671.3 166.1L673.1 165.4L674.9 164.9L676.7 164.5L678.4 164.2L680.2 164L682 164L683.8 164L685.6 164.2L687.3 164.5L689.1 164.9L690.9 165.4L692.7 166.1L694.4 166.8L696.2 167.7L698 168.7L699.8 169.7L701.6 171L703.3 172.3L705.1 173.7L706.9 175.2L708.7 176.8L710.4 178.6L712.2 180.4L714 182.3L715.8 184.3L717.6 186.4L719.3 188.6L721.1 190.9L722.9 193.3L724.7 195.7L726.4 198.3L728.2 200.9L731.8 206.3L735.3 212L738.9 217.9L742.4 224L747.8 233.5L756.7 250L762 260"/>
  <text class="th" x="602" y="153" text-anchor="middle">spinon pairs</text>
  <text class="t2" x="602" y="59.5" text-anchor="middle">π J sin(q/2)</text>
  <text class="t2" x="522" y="214.1" text-anchor="middle">(π/2) J |sin q|</text>
  <text class="th" x="602" y="24" text-anchor="middle">Spin-1/2 chain: spinon pairs</text>
</svg>
<figcaption>What fractionalization looks like to a neutron. Left: spin-wave theory for an antiferromagnet with long-range order, a single sharp line (drawn for S = 1, along the chain axis). Right: in the spin-1/2 chain a neutron’s spin flip breaks into two spinons that share its momentum in any proportion, so intensity fills the region between two exact bounds (des Cloizeaux and Pearson for the lower one). It is strongest near the lower edge.</figcaption>
</figure>

### Facilities

Neutron flux is limited, so experiments run at research reactors (such as ILL and HFIR) and spallation sources (ISIS, SNS, J-PARC, PSI SINQ, CSNS). At the European Spallation Source in Lund, the plan published in spring 2026 was first beam on target in January 2027 and user operation from early 2028.

**Strengths and limitations.** Neutron scattering is bulk-sensitive and quantitative, measuring crystal and magnetic structure plus the full $(\mathbf{Q},\omega)$ spectrum of phonons and magnons in absolute units. The weak interaction requires large samples (often grams of single crystal for inelastic work) and scarce beamtime, and resolution trades off against flux.

## X-ray scattering and RIXS

X-rays scatter from the electron charge density, so non-resonant diffraction measures crystal structure and, with high sensitivity, **charge-density waves** and lattice distortions. Brilliant synchrotron sources make it possible to study micrometer-sized crystals, surfaces (grazing incidence), and diffuse scattering from short-range order. Diffraction-limited fourth-generation storage rings such as MAX IV, ESRF-EBS, and the upgraded APS increase coherent flux by one to two orders of magnitude. X-ray free-electron lasers add femtosecond time resolution.

**Resonant inelastic X-ray scattering** (RIXS) tunes the photon energy to an absorption edge of one element, such as the Cu or Ni $L_3$ edge. The virtual core-hole intermediate state couples the photon to charge, orbital, and, through core-level spin-orbit coupling, spin degrees of freedom. RIXS therefore measures **momentum-resolved** excitations like inelastic neutron scattering, but it is element-selective and works on micrometer-scale samples and thin films. At the Cu $L_3$ edge the best soft-X-ray instruments now reach about 25 meV resolution. That is sufficient to map paramagnons and charge-density-wave fluctuations across cuprate phase diagrams, $dd$ orbital excitations, plasmons, and phonons. The main limitation is kinematic: soft X-rays carry little momentum, so at the Cu $L$ edge the accessible $\mathbf{q}$ covers only part of the Brillouin zone. The cross-section also involves an intermediate state, which complicates quantitative interpretation.

## Raman and infrared spectroscopy

Photons of visible or infrared light have wavevectors far smaller than the Brillouin zone, so these probes access excitations at essentially **zero momentum**. In return they offer very high energy resolution, polarization-based **symmetry selection**, fast measurements, and small sample requirements.

### Raman scattering

A visible photon scatters inelastically, losing (Stokes) or gaining (anti-Stokes) the energy of an excitation:

$$\hbar\omega_{\text{scattered}} = \hbar\omega_{\text{incident}} \mp \hbar\Omega .$$

The anti-Stokes to Stokes intensity ratio is approximately $e^{-\hbar\Omega/k_BT}$, which provides a local thermometer. The cross-section is set by the Raman response in a symmetry channel $\gamma$:

$$\frac{d^2\sigma}{d\Omega\,d\omega} \propto \big[1 + n_B(\omega)\big]\, \chi''_\gamma(\omega).$$

Each excitation transforms as an irreducible representation of the crystal point group. Choosing incident and scattered polarizations therefore selects a channel ($A_{1g}$, $B_{1g}$, $B_{2g}$, and so on). Raman spectroscopy is used to identify **phonon modes**, lattice symmetry, strain, and layer number in 2D materials. It also detects **two-magnon** scattering in antiferromagnets, the **pair-breaking peak** near $2\Delta$ in superconductors with its symmetry-dependent gap anisotropy, and **amplitude (Higgs) modes** of order parameters.

### Infrared and optical conductivity

Broadband reflectivity or transmission, combined with Kramers-Kronig analysis or ellipsometry, gives the complex **optical conductivity** $\sigma(\omega) = \sigma_1 + i\sigma_2$. Free carriers produce a Drude peak

$$\sigma_1(\omega) = \frac{\sigma_0}{1 + (\omega\tau)^2}, \qquad \sigma_0 = \frac{ne^2\tau}{m},$$

whose width gives the scattering rate $1/\tau$ and whose weight gives $n/m$. Gaps appear as a suppression of $\sigma_1$ below a threshold. The **f-sum rule**

$$\int_0^\infty \sigma_1(\omega)\,d\omega = \frac{\pi n e^2}{2m}$$

constrains how spectral weight moves between frequencies at phase transitions. In a superconductor, the weight missing below $2\Delta$ condenses into a delta function at $\omega = 0$ (the Ferrell-Glover-Tinkham sum rule), which measures the superfluid density. Terahertz time-domain spectroscopy extends these measurements to the meV range and to thin films. Its pump-probe variants study light-driven non-equilibrium states.

**Strengths and limitations.** Optical methods offer sub-meV resolution, symmetry selectivity, and fast measurements on small samples. They are restricted to $\mathbf{q}\approx 0$. Optical penetration depth is often only tens of nanometers in metals, and the measured response includes light-matter matrix elements.

## Local magnetic probes: NMR, $\mu$SR, and NV centers

Local probes sense the magnetic field at a specific site. They measure local susceptibility and spin dynamics without long-range coherence, which makes them sensitive to small, disordered, or short-range-ordered moments that diffraction can miss.

### Nuclear magnetic resonance

NMR measures the resonance frequency and relaxation of nuclear spins coupled to electrons through the hyperfine interaction.

- The **Knight shift** $K$ of the resonance line is proportional to the local spin susceptibility at that site. In a spin-singlet superconductor $K$ falls below $T_c$, which distinguishes singlet from triplet pairing.
- The **spin-lattice relaxation rate** $1/T_1$ measures low-energy spin fluctuations: $1/T_1T \propto \sum_{\mathbf{q}} |A_{\mathbf{q}}|^2\, \chi''(\mathbf{q},\omega_0)/\omega_0$. A simple metal obeys the **Korringa relation**:

$$T_1 T K_s^2 = \frac{\hbar}{4\pi k_B}\left(\frac{\gamma_e}{\gamma_n}\right)^2 .$$

Deviations from the Korringa relation reveal antiferromagnetic or ferromagnetic correlations. In superconductors, the Hebel-Slichter coherence peak in $1/T_1$ just below $T_c$ is a hallmark of conventional s-wave pairing. Its absence and a power-law $1/T_1 \propto T^3$ indicate nodal gaps.

### Muon spin rotation

In **$\mu$SR**, spin-polarized positive muons stop at interstitial sites. Each muon precesses in the local field at $\gamma_\mu/2\pi = 135.5$ MHz/T and decays after about 2.2 $\mu$s, emitting a positron preferentially along its spin. The positron asymmetry against time records the local field distribution. $\mu$SR detects ordered moments as small as about $10^{-3}\,\mu_B$, measures magnetic volume fractions (distinguishing bulk order from impurity phases), and gives the superfluid density $n_s/m^* \propto 1/\lambda^2$ from the field broadening of the vortex lattice. Zero-field $\mu$SR is a standard test for spontaneous time-reversal-symmetry breaking in unconventional superconductors.

### NV-center magnetometry

The **nitrogen-vacancy (NV) center** in diamond is a spin-1 defect with a 2.87 GHz zero-field splitting. Its spin state can be read out optically (optically detected magnetic resonance). The resonance shifts by about 28 GHz/T of field along the NV axis, so a single NV measures one field component at the nanoscale, with sensitivity around nT/$\sqrt{\text{Hz}}$ in favourable conditions; an ensemble with all four NV orientations gives the full vector. Placed in a scanning tip or as a shallow ensemble under a device, NV sensors image stray fields with spatial resolution of tens of nanometers. Applications include hydrodynamic electron flow in graphene, magnetization of atomically thin magnets, superconducting vortices and Meissner screening in pressure cells, and current distributions in working devices. NV relaxometry also senses magnetic noise, which gives access to the spin and charge fluctuations of the sample.

## Quantum oscillations: the Fermi surface

In a strong magnetic field, electron orbits are quantized into **Landau levels**. As the field sweeps, the levels pass through $E_F$ one at a time, and the density of states at $E_F$ oscillates. Nearly every property oscillates in response: magnetization (**de Haas-van Alphen** effect), resistivity (**Shubnikov-de Haas** effect), magnetostriction, and sound velocity. These oscillations give the most precise measurement of the bulk **Fermi surface**.

### Onsager relation

The oscillations are periodic in $1/B$. By the Onsager relation, their frequency is proportional to an **extremal cross-sectional area** of the Fermi surface perpendicular to $\mathbf{B}$:

$$F = \frac{\hbar}{2\pi e}\, A_{ext} .$$

Each extremal orbit contributes one frequency, so the Fourier transform of the signal against $1/B$ is a fingerprint of the Fermi surface. Rotating the sample and tracking $F(\theta)$ reconstructs the full 3D shape, which is compared directly with DFT calculations. By Luttinger's theorem, the enclosed area also fixes the carrier density.

A frequency of 300 T, for example, means an orbit of area $2\pi eF/\hbar = 0.029$ Å⁻², about 1% of a cuprate's Brillouin zone. In two dimensions that pocket holds $2eF/h = 1.45\times10^{13}$ electrons per cm², counting spin.

<figure class="fig fig--wide">
<svg viewBox="0 0 860 330" role="img" aria-label="Quantum oscillation analysis: oscillating signal against field, its Fourier spectrum against frequency, and the thermal decay of the amplitude">
  <path class="grid" d="M56.7 38L56.7 260"/>
  <text class="t2" x="56.7" y="279" text-anchor="middle">10</text>
  <path class="grid" d="M113.5 38L113.5 260"/>
  <text class="t2" x="113.5" y="279" text-anchor="middle">15</text>
  <path class="grid" d="M170.4 38L170.4 260"/>
  <text class="t2" x="170.4" y="279" text-anchor="middle">20</text>
  <path class="grid" d="M227.2 38L227.2 260"/>
  <text class="t2" x="227.2" y="279" text-anchor="middle">25</text>
  <path class="grid" d="M284 38L284 260"/>
  <text class="t2" x="284" y="279" text-anchor="middle">30</text>
  <path class="axis" d="M34 260L284 260"/>
  <path class="axis" d="M34 38L34 260"/>
  <text class="t2" x="159" y="301" text-anchor="middle">field (T)</text>
  <text class="t2" x="34" y="26">signal (arb.)</text>
  <path class="s1" d="M34 149L34.4 142.8L34.5 142.2L34.5 142L34.6 142L34.7 142.2L35.7 154.9L35.8 155.6L35.9 155.6L35.9 155.6L36 155.3L36.3 152.1L37 141.9L37.1 141.2L37.1 141L37.2 141L37.3 141.4L38.1 154.8L38.3 155.9L38.3 156.1L38.4 156.1L38.4 156.1L38.6 155.8L39 151.6L39.7 141.6L39.8 140.9L39.8 140.7L39.9 140.7L39.9 140.8L40.1 142L40.9 156.6L41 157.4L41.1 157.6L41.1 157.6L41.2 157.5L41.4 156.4L42.4 142.5L42.6 141.4L42.7 141L42.7 141L42.8 141.3L43 142.6L43.9 157.6L44 158.6L44.1 158.8L44.1 158.9L44.2 158.8L44.3 158L45.2 142.6L45.4 141L45.5 140.5L45.5 140.4L45.6 140.5L45.7 140.9L46.1 144.1L47 157.8L47.1 158.8L47.2 159.1L47.3 159.2L47.3 159.2L47.5 158.5L47.8 153.7L48.4 140.5L48.6 138.7L48.7 138.4L48.7 138.4L48.8 138.5L48.9 139.3L50.1 156L50.4 158.1L50.5 158.5L50.6 158.6L50.6 158.5L50.8 158.1L51 156.3L51.9 138.5L52 137.2L52.1 136.8L52.2 136.7L52.3 136.8L52.4 137.7L53.4 156.8L53.6 158.7L53.8 159.2L53.9 159.3L53.9 159.2L54.1 158.7L54.4 155.8L55.6 138.4L55.7 137L55.8 136.6L55.9 136.4L55.9 136.4L56 136.6L56.2 137.8L57.2 159.4L57.4 161.2L57.4 161.8L57.5 162.1L57.6 162.1L57.7 161.9L57.8 160.9L59.1 141.6L59.5 138.3L59.7 137.6L59.7 137.5L59.8 137.4L59.9 137.6L60.1 138.3L60.3 140.7L61.3 161.8L61.5 163.6L61.6 164.2L61.7 164.4L61.7 164.3L61.8 163.9L62 162.3L63.1 140.5L63.3 137.7L63.5 136.8L63.6 136.6L63.6 136.6L63.7 136.8L63.9 137.4L64.2 139.9L64.9 148.6L65.7 161.6L65.9 163.5L65.9 164.2L66 164.6L66.1 164.7L66.2 164.5L66.3 164.1L66.5 162.2L67.6 136.1L67.8 133.8L67.9 133.1L68 132.7L68.1 132.7L68.2 132.9L68.3 134.3L69.7 155.5L70.3 160.9L70.5 162.5L70.6 162.8L70.7 163L70.8 162.9L70.9 162.7L71.1 161.7L71.3 159.7L71.7 153L72.4 135L72.6 131.9L72.8 130.1L72.9 129.7L73 129.7L73.1 130.2L73.3 132.2L74.5 157.9L74.8 162L75 163.4L75.1 163.8L75.2 164L75.3 163.9L75.4 163.7L75.6 162.8L76.1 159L76.7 151.7L77.9 132.5L78.1 130.3L78.2 129.7L78.3 129.3L78.4 129.4L78.5 129.9L78.7 132L79 137.9L80 163.1L80.2 166.8L80.3 168.1L80.4 168.9L80.5 169.4L80.7 169.4L80.8 169.1L80.9 168.4L81.1 166L82.4 144.1L83.1 137L83.6 133.6L83.8 132.5L83.9 132.2L84 132L84.1 132.1L84.2 132.4L84.4 133L84.6 135.1L84.9 140.5L86 166L86.2 170.2L86.3 171.8L86.5 172.8L86.6 173.4L86.7 173.4L86.8 173L86.9 172L87.2 168.6L88.3 142.5L88.6 135.7L88.9 132.8L89 131.9L89.1 131.2L89.2 130.9L89.4 130.8L89.5 131L89.6 131.4L89.9 132.5L90.6 138.2L91.1 143.4L91.7 152.8L92.6 168.8L92.9 172L93 173.1L93.2 173.7L93.3 173.8L93.4 173.5L93.5 172.6L93.8 169.2L94.2 160.6L95.1 134.5L95.4 128.7L95.7 124.9L95.8 123.8L95.9 123.2L96.1 123.2L96.2 123.7L96.3 124.7L96.6 127.9L98 151.4L98.5 157.9L99.5 166L99.9 168.6L100.1 169.2L100.2 169.6L100.4 169.8L100.5 169.7L100.7 169.2L100.8 168.4L100.9 167.2L101.2 163.4L101.7 154.7L102.7 128.3L103 122.5L103.1 120.3L103.3 118.8L103.4 117.9L103.6 117.8L103.7 118.3L103.9 119.5L104 121.3L104.3 126.7L105.4 153.9L105.8 163.5L106.1 167.9L106.3 169.4L106.4 170.4L106.6 171.1L106.7 171.3L106.9 171.2L107.1 170.8L107.4 169.4L108.6 160.7L109.1 156.5L109.6 150.8L111 125.2L111.4 120.6L111.5 118.9L111.7 117.8L111.8 117.3L112 117.5L112.2 118.4L112.3 120L112.5 122.3L112.8 128.9L113.8 157.8L114.3 171.2L114.7 177.6L114.8 179.8L115 181.2L115.2 181.9L115.4 181.9L115.5 181.1L115.7 179.8L116 175.4L117.4 150.6L118 143.5L118.5 138.4L120.3 125.9L120.7 124L120.8 123.4L121 123.2L121.2 123.4L121.4 124L121.6 125.2L121.8 126.9L121.9 129.3L122.3 135.7L123.4 164.6L124 178.6L124.4 185.4L124.6 187.6L124.7 188.9L124.9 189.3L125.1 188.8L125.3 187.4L125.5 185.1L125.9 178.1L126.9 152.7L127.4 137.8L127.8 130L128 127L128.2 124.7L128.4 122.9L128.6 121.8L128.8 121.3L129 121.2L129.2 121.6L129.4 122.4L129.8 124.6L131.9 137.5L132.3 140.7L132.7 145L133.1 150.6L134.6 177.5L135 184.2L135.2 186.8L135.4 188.6L135.6 189.7L135.8 189.9L136.1 189.1L136.3 187.3L136.5 184.6L136.7 180.9L137.1 171.1L138 145.3L138.7 126L139.1 115.9L139.3 112.1L139.6 109.2L139.8 107.3L140 106.5L140.2 106.6L140.5 107.7L140.7 109.6L140.9 112.3L141.4 119.4L142.7 144.7L143.2 151.4L143.7 156.5L144.1 160.3L144.6 163.1L145.5 168.1L147.2 179.3L147.4 180.5L147.7 181.3L147.9 181.7L148.2 181.4L148.4 180.4L148.6 178.7L148.9 176.1L149.1 172.7L149.4 168.5L149.9 157.9L150.9 131.1L151.6 111.9L151.9 106.7L152.1 102.4L152.4 99.2L152.6 97.1L152.9 96.3L153.1 96.8L153.4 98.5L153.6 101.5L153.9 105.6L154.4 116.5L155.4 144.5L156 158.1L156.5 169.6L156.7 174.3L157 178L157.3 180.9L157.5 182.9L157.8 184L158.1 184.3L158.3 184L158.6 183.1L158.9 181.7L160.2 172.5L160.8 169.4L161.3 166.9L162.1 163.6L162.4 162.3L162.7 160.7L163 158.7L163.3 156.3L163.5 153.4L164.1 146L164.7 136.6L166.1 109.7L166.4 105.1L166.7 101.2L167 98.2L167.2 96.2L167.5 95.4L167.8 95.9L168.1 97.8L168.4 101L168.7 105.5L169 111.2L169.6 125.8L170.5 152.3L171.4 178.4L171.7 185.8L172 192.1L172.3 197.3L172.6 201.2L172.9 203.7L173.2 204.8L173.5 204.6L173.8 203L174.1 200.2L174.4 196.5L175 186.5L176.6 157.6L177.2 148.1L177.5 144.2L177.9 141L178.2 138.3L178.5 136.2L178.8 134.5L179.1 133.2L180.4 129.1L180.8 127.8L181.1 126.2L181.4 124.4L182.1 119.9L183.1 112.3L183.4 110.1L183.7 108.3L184.1 107.1L184.4 106.6L184.7 107.1L185.1 108.7L185.4 111.3L185.7 115.2L186.1 120.2L186.4 126.4L187.1 141.7L188.1 169.2L188.8 187.6L189.2 195.9L189.5 203.3L189.9 209.5L190.2 214.2L190.6 217.4L190.9 218.8L191.3 218.5L191.7 216.4L192 212.6L192.4 207.2L192.7 200.5L193.4 183.7L194.5 154.6L195.3 136.1L195.6 127.9L196 120.7L196.4 114.7L196.7 109.9L197.1 106.4L197.5 104.1L197.9 103.1L198.2 103.1L198.6 104.1L199 105.9L199.4 108.2L200.9 119.6L201.3 122.1L201.7 124.3L202 126.1L202.4 127.4L202.8 128.5L203.2 129.3L204 130.6L204.4 131.5L204.8 132.6L205.2 134.3L205.6 136.6L206 139.7L206.4 143.6L206.8 148.3L207.2 153.9L208 167.2L209.6 197.4L210 204.2L210.4 210.2L210.8 215L211.3 218.4L211.7 220.3L212.1 220.4L212.5 218.6L212.9 214.9L213.3 209.3L213.8 202L214.2 193L214.6 182.7L215.9 146.7L216.8 122.1L217.2 110.8L217.6 100.6L218.1 91.7L218.5 84.5L218.9 79.1L219.4 75.7L219.8 74.3L220.3 74.8L220.7 77.1L221.1 81.1L221.6 86.5L222 93.2L223.8 125.4L224.8 140.8L225.2 147.4L225.7 153.2L226.1 158L226.6 161.9L227.1 164.8L227.5 166.8L228 168.2L228.5 169L228.9 169.5L229.4 169.9L229.9 170.3L230.4 171L230.8 172.1L231.3 173.7L231.8 175.8L232.3 178.5L232.8 181.8L234.7 197.3L235.2 200.7L235.7 203.3L236.2 205.1L236.7 205.5L237.2 204.6L237.7 202L238.2 197.8L238.7 191.8L239.2 184.1L239.7 174.8L240.2 164.1L241.2 139.7L242.2 113.5L243.3 88.9L243.8 78.2L244.3 69.1L244.9 62L245.4 57.1L245.9 54.6L246.4 54.6L247 57.1L247.5 62.1L248 69.3L248.6 78.5L249.1 89.4L250.2 114.9L251.3 142.1L252.4 167.8L252.9 179L253.5 188.8L254 196.9L254.6 203.2L255.2 207.6L255.7 210.1L256.3 210.9L256.9 210.1L257.4 207.9L258 204.7L258.6 200.7L260.3 187L260.9 182.8L261.5 179.2L262.1 176.3L262.6 174.1L263.2 172.7L263.8 171.9L264.4 171.7L265 171.8L265.6 172.1L266.2 172.2L266.8 172L267.4 171L268 169.2L268.6 166.2L269.3 162L269.9 156.4L270.5 149.5L271.1 141.3L271.7 132L273.6 99.9L274.9 78.8L275.5 69.6L276.1 61.8L276.8 55.9L277.4 52.3L278.1 51.1L278.7 52.5L279.4 56.7L280 63.6L280.7 73.2L281.3 85.1L282 99.1L282.7 114.7L284 149"/>
  <path class="grid" d="M326 38L326 260"/>
  <text class="t2" x="326" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M402.7 38L402.7 260"/>
  <text class="t2" x="402.7" y="279" text-anchor="middle">300</text>
  <path class="grid" d="M479.3 38L479.3 260"/>
  <text class="t2" x="479.3" y="279" text-anchor="middle">600</text>
  <path class="grid" d="M556 38L556 260"/>
  <text class="t2" x="556" y="279" text-anchor="middle">900</text>
  <path class="axis" d="M326 260L556 260"/>
  <path class="axis" d="M326 38L326 260"/>
  <text class="t2" x="441" y="301" text-anchor="middle">frequency (T)</text>
  <text class="t2" x="326" y="26">Fourier amplitude</text>
  <path class="s1" d="M326 260L351.4 260L376.7 259.9L380.8 259.8L381.9 259.7L383.1 259.7L384.8 259.6L385.9 259.6L387.7 259.3L388.8 259.3L389.4 259.1L390 258.8L390.6 258.7L391.1 258.6L391.7 258.5L392.3 258L392.9 257.4L393.4 257L394 256.8L394.6 256.1L395.2 254.5L395.7 252.4L396.9 248.8L397.5 244.1L398.1 233.1L398.6 215.4L399.2 192L399.8 164.6L400.4 135.8L400.9 108.8L401.5 86.6L402.1 72L402.7 67L403.2 72L403.8 86.6L404.4 108.8L405 135.8L405.5 164.6L406.1 192L406.7 215.4L407.3 233.1L407.9 244.1L408.4 248.8L409.6 252.5L410.2 254.5L410.7 256.1L411.3 256.8L411.9 257.1L412.5 257.4L413 258L413.6 258.5L414.2 258.7L414.8 258.7L415.3 258.8L415.9 259.1L416.5 259.3L417.7 259.3L418.2 259.4L419.4 259.6L420.5 259.6L422.3 259.8L423.4 259.8L425.1 259.8L446.5 259.8L449.9 259.6L452.2 259.3L452.8 259.2L453.4 259L454.5 258.6L455.1 258.4L455.7 258L456.3 257.5L456.9 256.9L457.4 256L458 254.8L458.6 253.1L459.2 250.5L459.7 246.5L460.3 241.2L460.9 234.9L462 221.4L462.6 215.6L463.2 211.4L463.8 209.3L464.3 209.6L464.9 212.1L465.5 216.7L466.1 222.7L467.2 236.2L467.8 242.4L468.4 247.4L469 251.1L469.5 253.5L470.1 255.1L470.7 256.2L471.3 257L471.8 257.6L472.4 258.1L473 258.4L474.1 258.9L474.7 259.1L475.9 259.3L478.2 259.6L503.5 260L528.9 260L554.3 260L556 260"/>
  <text x="414.2" y="76.6">orbit 1</text>
  <text x="469.1" y="199.3">orbit 2</text>
  <path class="grid" d="M604 260L834 260"/>
  <text class="t2" x="596" y="264.5" text-anchor="end">0</text>
  <path class="grid" d="M604 58.2L834 58.2"/>
  <text class="t2" x="596" y="62.7" text-anchor="end">1</text>
  <path class="grid" d="M604 38L604 260"/>
  <text class="t2" x="604" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M661.5 38L661.5 260"/>
  <text class="t2" x="661.5" y="279" text-anchor="middle">5</text>
  <path class="grid" d="M719 38L719 260"/>
  <text class="t2" x="719" y="279" text-anchor="middle">10</text>
  <path class="grid" d="M776.5 38L776.5 260"/>
  <text class="t2" x="776.5" y="279" text-anchor="middle">15</text>
  <path class="grid" d="M834 38L834 260"/>
  <text class="t2" x="834" y="279" text-anchor="middle">20</text>
  <path class="axis" d="M604 260L834 260"/>
  <path class="axis" d="M604 38L604 260"/>
  <text class="t2" x="719" y="301" text-anchor="middle">temperature (K)</text>
  <text class="t2" x="604" y="26">amplitude, thermal factor</text>
  <path class="s1" d="M604.1 58.2L606 58.2L608 58.4L609.9 58.6L611.8 58.9L613.8 59.4L615.7 59.9L617.6 60.5L619.6 61.1L621.5 61.9L623.4 62.8L625.4 63.7L627.3 64.7L629.2 65.8L631.2 67L633.1 68.3L635 69.6L637 71L638.9 72.5L640.8 74L642.8 75.6L644.7 77.3L646.6 79L650.5 82.6L654.3 86.4L658.2 90.4L662.1 94.5L667.9 101L675.6 109.9L693 130.6L704.6 144.3L712.3 153.2L718.1 159.6L723.9 165.8L729.7 171.8L735.5 177.6L739.3 181.3L743.2 184.9L747.1 188.3L750.9 191.7L754.8 194.9L758.7 198.1L762.5 201.1L766.4 204L770.3 206.7L774.1 209.4L778 211.9L781.8 214.4L785.7 216.7L789.6 219L793.4 221.1L797.3 223.2L801.2 225.1L807 227.9L812.8 230.4L818.5 232.8L824.3 235L830.1 237L834 238.3"/>
  <path class="s2" d="M604.1 58.2L606 58.4L608 59L609.9 59.9L611.8 61.2L613.8 62.8L615.7 64.8L617.6 67.1L619.6 69.7L621.5 72.6L623.4 75.7L625.4 79.1L627.3 82.7L629.2 86.5L631.2 90.5L633.1 94.6L635 98.9L638.9 107.8L650.5 135.4L654.3 144.4L658.2 153.3L662.1 161.8L664 165.9L665.9 170L667.9 173.9L669.8 177.7L671.7 181.4L673.7 185L675.6 188.5L677.5 191.8L679.5 195L681.4 198.2L683.3 201.2L685.3 204L687.2 206.8L689.1 209.5L691 212L693 214.5L694.9 216.8L696.8 219L698.8 221.2L700.7 223.2L702.6 225.2L704.6 227L706.5 228.8L708.4 230.5L710.4 232.1L712.3 233.6L714.2 235L716.2 236.4L718.1 237.7L720 239L722 240.1L723.9 241.3L725.8 242.3L727.8 243.3L729.7 244.3L731.6 245.2L733.5 246L735.5 246.8L739.3 248.3L743.2 249.6L747.1 250.8L750.9 251.8L754.8 252.8L758.7 253.6L762.5 254.4L768.3 255.3L774.1 256.1L781.8 257L791.5 257.8L803.1 258.5L824.3 259.3L834 259.5"/>
  <text x="698.3" y="126.8">m* = 0.3 m<tspan dy="3">e</tspan></text>
  <text x="610.9" y="239.8">0.6 m<tspan dy="3">e</tspan></text>
</svg>
<figcaption>Simulated oscillations from two Fermi-surface orbits, F = 300 T and 540 T. The Fourier transform against 1/B separates them, and each peak’s decay with temperature (right, at 20 T) gives that orbit’s effective mass. The heavier orbit fades sooner, so it can be invisible unless the sample is cold enough.</figcaption>
</figure>

### Lifshitz-Kosevich analysis

The oscillation amplitude follows the **Lifshitz-Kosevich** form, shown here for magnetization in 3D:

$$\tilde{M} \propto B^{1/2}\, R_T\, R_D\, R_S \,\sin\!\left(\frac{2\pi F}{B} + \phi\right).$$

Three damping factors carry microscopic information:

| Factor | Form | Extracted quantity |
|---|---|---|
| Thermal | $R_T = X/\sinh X$, $X = 2\pi^2 k_B T\, m^*/\hbar e B$ | Cyclotron effective mass $m^*$ from the $T$ dependence |
| Dingle | $R_D = e^{-2\pi^2 k_B T_D\, m^*/\hbar e B}$ | Dingle temperature $T_D$, i.e. the quantum scattering rate |
| Spin | $R_S = \cos(\pi g m^*/2 m_e)$ | Zeeman splitting and $g$-factor |

The phase $\phi$ contains the Berry phase of the orbit. A Berry phase of $\pi$, which shifts the Landau-level index intercept by 1/2, is a signature of Dirac and Weyl fermions. Extracting it reliably requires care with the other phase contributions.

**Strengths and limitations.** Quantum oscillations measure bulk Fermi-surface geometry with high precision, together with effective masses, scattering rates, and Berry phases. They are the benchmark for band-structure calculations and ARPES. They require clean samples ($\omega_c\tau \gtrsim 1$), low temperatures, and high fields. Pulsed magnets reach about 100 T and steady-field hybrid magnets about 45 T. The observation of oscillations in underdoped cuprates (2007) revealed small Fermi pockets reconstructed by charge order.

## Transport

Transport measures how charge and heat flow in response to electric fields, magnetic fields, and temperature gradients. It is the fastest and most accessible characterization of a new material, and usually the first.

### Resistivity

DC resistivity is measured in a **four-probe** geometry: current passes through the outer contacts and voltage is read across the inner pair, so contact resistance drops out. Thin films and irregular samples use the **van der Pauw** method. The temperature dependence indicates the ground state:

| Behavior | Form | Interpretation |
|---|---|---|
| Fermi-liquid metal | $\rho = \rho_0 + AT^2$ | Electron-electron scattering; $A$ scales with $\gamma^2$ (Kadowaki-Woods) |
| Phonon-limited metal | $\rho \propto T^5$ at low $T$, $\propto T$ above about $\Theta_D/5$ | Bloch-Grüneisen |
| Strange metal | $\rho \propto T$ down to low $T$ | Cuprates, heavy fermions, and moiré graphene near quantum criticality; scattering rate near the "Planckian" value $\hbar/\tau \sim k_BT$ |
| Band insulator / semiconductor | $\rho \propto e^{E_g/2k_BT}$ | Thermally activated carriers |
| Localized (Mott variable-range hopping) | $\rho \propto e^{(T_0/T)^{1/(d+1)}}$ | Disorder-localized states ([Disorder & Localization](disorder-and-localization.html)) |
| Superconductor | $\rho = 0$ below $T_c$ | Must be confirmed by diamagnetism (Meissner effect) |

The residual resistivity $\rho_0$ and the residual resistivity ratio $\rho(300\,\text{K})/\rho_0$ are standard measures of sample quality.

### Hall effect

A perpendicular magnetic field deflects carriers and produces a transverse Hall voltage. In a single-band picture the Hall coefficient gives the **sign and density** of carriers:

$$R_H = \frac{E_y}{j_x B_z} = \frac{1}{nq}, \qquad \mu = |R_H|\,\sigma .$$

A positive $R_H$ indicates holes and a negative one electrons. With several bands, $R_H$ becomes field-dependent and must be fitted with a multiband model. The Hall response also connects to topology. In two dimensions, $\sigma_{xy}$ is quantized at $\nu e^2/h$ in quantum Hall states, including zero-field quantum anomalous Hall states in magnetic topological insulators and moiré systems. In magnetic conductors, the anomalous Hall effect is determined by the Berry curvature of the occupied bands.

### Magnetotransport and thermal transport

The longitudinal magnetoresistance reveals multiband compensation (large, non-saturating $B^2$ magnetoresistance in semimetals), weak localization and antilocalization (phase coherence and spin-orbit coupling), and the chiral anomaly in Weyl semimetals (negative longitudinal magnetoresistance, which must be distinguished from current-jetting artifacts).

**Thermal transport** tests whether heat carriers are also charge carriers. The **Wiedemann-Franz law** $\kappa/\sigma T = L_0 = \tfrac{\pi^2}{3}(k_B/e)^2 \approx 2.44\times10^{-8}\ \text{W}\,\Omega\,\text{K}^{-2}$ holds for quasiparticles that scatter elastically. Violations point to hydrodynamic or non-quasiparticle transport. **Thermal Hall** measurements detect heat-carrying neutral excitations (magnons, phonons, possibly spinons) in insulators. Thermoelectric coefficients (Seebeck and Nernst) are sensitive to the energy dependence of scattering and to superconducting fluctuations.

**Strengths and limitations.** Transport identifies the macroscopic ground state (metal, insulator, or superconductor) along with carrier sign, density, and mobility, activation gaps, and topological quantization. It works on very small samples, including gated 2D devices, over wide ranges of $T$ and $B$. It averages over the whole Fermi surface and the whole sample. Multiband conduction, inhomogeneity, and contact geometry complicate interpretation, and a resistance drop alone does not establish superconductivity.

## Thermodynamic measurements

Thermodynamic probes count **states and entropy**. They have no momentum or spatial resolution, but they are the most reliable way to establish that a bulk phase transition occurs and to determine its order.

### Specific heat

At low temperature the specific heat of a metal separates into electronic and phonon parts:

$$C(T) = \gamma T + \beta T^3 .$$

A plot of $C/T$ against $T^2$ is a straight line. Its intercept is the **Sommerfeld coefficient** $\gamma = \tfrac{\pi^2}{3} k_B^2\, g(E_F)$, which measures the density of states at the Fermi level. **Heavy-fermion** compounds have $\gamma$ values hundreds of times those of simple metals, corresponding to quasiparticle masses of hundreds of $m_e$. The slope $\beta$ gives the Debye temperature. Phase transitions appear as anomalies:

- A superconducting transition gives a mean-field jump. The BCS weak-coupling value $\Delta C/\gamma T_c = 1.43$ tests the pairing strength, and the low-$T$ form (exponential versus power law) tests for gap nodes.
- A continuous magnetic transition gives a $\lambda$-shaped peak.
- A first-order transition gives a latent-heat spike.

The entropy released across a transition, $S(T) = \int_0^T (C/T')\,dT'$, counts the participating degrees of freedom, for example $R\ln 2$ per mole of spin-1/2 moments. A shortfall indicates that entropy was already lost to short-range correlations.

### Magnetization and susceptibility

The magnetization $M(H,T)$ and susceptibility $\chi = \partial M/\partial H$, usually measured with SQUID or vibrating-sample magnetometers, classify magnetic ground states. At high temperature local moments follow the Curie-Weiss law:

$$\chi(T) = \frac{C}{T - \theta_{CW}} ,$$

The Curie constant $C$ gives the effective moment, and the Weiss temperature $\theta_{CW}$ gives the sign and scale of the dominant exchange: $\theta_{CW} > 0$ for ferromagnetic and $\theta_{CW} < 0$ for antiferromagnetic exchange. A temperature-independent **Pauli** susceptibility indicates itinerant electrons. Hysteresis loops give the coercivity and ordered moment. A frustration index $f = |\theta_{CW}|/T_N \gtrsim 10$ flags candidate spin liquids. Zero-field-cooled and field-cooled magnetization confirm bulk diamagnetic shielding and the Meissner fraction in superconductors.

### Thermal expansion, magnetostriction, and magnetocalorics

The thermal expansion coefficient $\alpha = \tfrac1L\,\partial L/\partial T$ couples entropy to volume. The **Grüneisen ratio** $\Gamma \propto \alpha/C$ diverges at a pressure-tuned quantum critical point, which makes it a sensitive detector of quantum criticality. The magnetocaloric effect ($\partial T/\partial H$ at constant entropy) locates field-induced transitions where specific heat is ambiguous. **Elastocaloric** and elastoresistance measurements under uniaxial strain probe nematic and other symmetry-breaking susceptibilities.

**Strengths and limitations.** Thermodynamic measurements count entropy and states in the bulk without relying on a microscopic model. They give $g(E_F)$ through $\gamma$, moment size and exchange scale through Curie-Weiss analysis, and the location and order of phase transitions. They average over the whole sample and resolve neither momentum nor position, so they constrain microscopic mechanisms without determining them.

## Combining probes

No single technique settles a question, so conclusions come from **triangulation** across probes that measure different correlation functions:

| Claim | Primary evidence | Cross-checks |
|---|---|---|
| Fermi surface of a metal | ARPES Fermi-surface map | Quantum-oscillation areas; Hall coefficient and Luttinger count; $\gamma$ against band mass |
| Superconducting gap and its symmetry | ARPES EDCs, STS spectra | QPI sign analysis; Raman $B_{1g}$/$B_{2g}$ response; low-$T$ specific heat, NMR $1/T_1$, penetration depth ($\mu$SR) |
| Bulk superconductivity | Zero resistance | Meissner diamagnetism (volume fraction); specific-heat jump at $T_c$ |
| Magnetic order | Curie-Weiss anomaly, specific-heat peak | Neutron diffraction (structure and spin direction); $\mu$SR/NMR (volume fraction, small moments) |
| Magnetic excitations | Inelastic neutron scattering | RIXS (small samples, high energies); two-magnon Raman; thermal transport |

Claims that rest on a single probe often fail. The 2023 "LK-99" room-temperature superconductivity claim relied on a resistance drop and partial levitation. Independent groups traced the drop to a structural transition of a Cu₂S impurity phase and the levitation to ordinary magnetism. Pure crystals were insulating, with no Meissner effect.

The hydrides show the opposite case, a strong claim that is still incomplete. For La-Sc-H near 270 K, three groups report zero resistance and suppression by a magnetic field, and one reports an isotope shift, but a Meissner signal has not been measured (see [How close is room temperature?](emergent-phases.html#room-temperature-claims)).

## See also

- [Graduate-Level Formalism](advanced-formalism.html): Green's functions, self-energies, and response functions that these probes measure.
- [Superconductivity, Quantum Hall & Topological Phases](emergent-phases.html): the phases these techniques characterize.
- [Metals & Magnetism](metals-and-magnetism.html): Fermi surfaces, Fermi liquids, and magnetic order.
- [Lattice Dynamics & Phonons](lattice-dynamics.html): phonon dispersions measured by neutron, X-ray, and Raman scattering.
- [Condensed Matter Physics (hub)](./): crystal structure, diffraction, and band theory.
