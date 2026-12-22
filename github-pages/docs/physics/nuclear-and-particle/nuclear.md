---
layout: docs
title: "Nuclear Physics"
description: "Why some nuclei are bound and others decay, and what that means for reactors, fusion, medicine and radiation dose."
permalink: /docs/physics/nuclear-and-particle/nuclear.html
---

A nucleus holds nearly all of an atom's mass in about one part in $10^{14}$ of its volume. Two facts explain most of its behaviour. The strong force between nucleons is powerful but reaches only about as far as the next nucleon, and the electric repulsion between protons is weak but reaches across the whole nucleus. This page starts from that competition and works out which nuclei exist, how the others decay, how much energy fission and fusion release, and what the radiation does to people.

Notation: a nuclide ${}^{A}_{Z}X$ has $Z$ protons, $N$ neutrons and mass number $A = Z + N$. Masses and half-lives below come from the AME2020 and NUBASE2020 evaluations.

## Size and density

Electron scattering shows that nuclear radii grow as

$$R \approx r_0 A^{1/3}, \qquad r_0 \approx 1.2\ \text{fm},$$

so the volume is proportional to the number of nucleons and the density is the same for every nucleus: about 0.16 nucleons per fm³ in the interior, or $2.7\times10^{17}$ kg/m³. A teaspoon would weigh over a billion tonnes. Constant density is the signature of a short-range force that turns repulsive when nucleons get too close, the same behaviour that gives a liquid drop constant density.

## Binding energy

The **binding energy** $B$ is the energy needed to take a nucleus apart into free nucleons. It shows up as missing mass:

$$B(Z,N) = \left[Z\,m({}^1\text{H}) + N\,m_n - m({}^A_Z X)\right]c^2.$$

The masses are atomic masses, so the electrons cancel. For helium-4, $2(1.007825) + 2(1.008665) - 4.002603 = 0.030377$ u, which is 28.3 MeV or 7.07 MeV per nucleon. That is 0.75% of the mass. Chemical bonds change mass by about one part in $10^{10}$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 344" role="img" aria-label="Binding energy per nucleon against mass number: steep rise to helium-4 and carbon, broad maximum of 8.8 MeV near iron and nickel, slow fall to 7.6 MeV at uranium">
<path class="grid" d="M56.0 300.0L700.0 300.0"/>
<text class="t2" x="49" y="304" text-anchor="end">0</text>
<path class="grid" d="M56.0 240.0L700.0 240.0"/>
<text class="t2" x="49" y="244" text-anchor="end">2</text>
<path class="grid" d="M56.0 180.0L700.0 180.0"/>
<text class="t2" x="49" y="184" text-anchor="end">4</text>
<path class="grid" d="M56.0 120.0L700.0 120.0"/>
<text class="t2" x="49" y="124" text-anchor="end">6</text>
<path class="grid" d="M56.0 60.0L700.0 60.0"/>
<text class="t2" x="49" y="64" text-anchor="end">8</text>
<path class="grid" d="M56.0 30.0L56.0 300.0"/>
<text class="t2" x="56" y="318" text-anchor="middle">0</text>
<path class="grid" d="M160.5 30.0L160.5 300.0"/>
<text class="t2" x="160.49" y="318" text-anchor="middle">40</text>
<path class="grid" d="M265.0 30.0L265.0 300.0"/>
<text class="t2" x="264.98" y="318" text-anchor="middle">80</text>
<path class="grid" d="M369.5 30.0L369.5 300.0"/>
<text class="t2" x="369.47" y="318" text-anchor="middle">120</text>
<path class="grid" d="M474.0 30.0L474.0 300.0"/>
<text class="t2" x="473.96" y="318" text-anchor="middle">160</text>
<path class="grid" d="M578.4 30.0L578.4 300.0"/>
<text class="t2" x="578.45" y="318" text-anchor="middle">200</text>
<path class="grid" d="M682.9 30.0L682.9 300.0"/>
<text class="t2" x="682.94" y="318" text-anchor="middle">240</text>
<path class="axis" d="M56.0 300.0L700.0 300.0"/>
<text class="t2" x="378" y="338" text-anchor="middle">mass number A</text>
<text class="t2" x="16" y="18">binding energy per nucleon (MeV)</text>
<path class="s1" stroke-linecap="round" d="M61.2 266.6h0M63.8 215.2h0M66.4 87.8h0M69.1 134.6h0M71.7 140.0h0M74.3 131.8h0M76.9 88.1h0M79.5 106.1h0M82.1 105.1h0M84.7 92.2h0M87.3 69.6h0M90.0 75.9h0M92.6 74.4h0M95.2 69.0h0M97.8 60.7h0M100.4 67.5h0M103.0 67.0h0M105.6 66.6h0M108.2 59.0h0M110.9 60.8h0M113.5 57.6h0M116.1 56.7h0M118.7 52.2h0M121.3 53.3h0M123.9 50.0h0M126.5 50.1h0M129.1 46.6h0M131.8 46.5h0M134.4 44.4h0M137.0 45.6h0M139.6 45.2h0M142.2 44.6h0M144.8 42.5h0M147.4 43.9h0M150.0 42.7h0M152.7 42.9h0M155.3 41.6h0M157.9 43.1h0M160.5 42.1h0M163.1 42.7h0M165.7 41.5h0M168.3 42.0h0M170.9 40.3h0M173.6 41.1h0M176.2 39.9h0M178.8 40.0h0M181.4 38.3h0M184.0 38.7h0M186.6 37.3h0M189.2 37.7h0M191.8 36.7h0M194.4 37.2h0M197.1 36.7h0M199.7 37.0h0M202.3 36.3h0M204.9 36.9h0M207.5 36.2h0M210.1 37.0h0M212.7 36.6h0M215.3 37.0h0M218.0 36.2h0M220.6 37.1h0M223.2 36.7h0M225.8 37.3h0M228.4 37.2h0M231.0 37.9h0M233.6 37.3h0M236.2 38.3h0M238.9 38.1h0M241.5 38.5h0M244.1 38.0h0M246.7 38.8h0M249.3 38.2h0M251.9 39.0h0M254.5 38.7h0M257.1 39.1h0M259.8 38.5h0M262.4 39.1h0M265.0 38.7h0M267.6 39.1h0M270.2 38.7h0M272.8 39.1h0M275.4 38.5h0M278.0 39.0h0M280.7 38.6h0M283.3 38.7h0M285.9 38.0h0M288.5 38.6h0M291.1 38.7h0M293.7 39.2h0M296.3 39.2h0M298.9 39.9h0M301.6 40.0h0M304.2 40.5h0M306.8 40.4h0M309.4 40.9h0M312.0 40.9h0M314.6 41.6h0M317.2 41.4h0M319.8 42.0h0M322.4 41.8h0M325.1 42.5h0M327.7 42.4h0M330.3 42.8h0M332.9 42.6h0M335.5 43.2h0M338.1 43.0h0M340.7 43.6h0M343.3 43.5h0M346.0 43.9h0M348.6 43.7h0M351.2 44.2h0M353.8 44.1h0M356.4 44.5h0M359.0 44.3h0M361.6 44.7h0M364.2 44.5h0M366.9 45.0h0M369.5 44.9h0M372.1 45.4h0M374.7 45.4h0M377.3 45.8h0M379.9 45.8h0M382.5 46.3h0M385.1 46.1h0M387.8 46.6h0M390.4 46.5h0M393.0 46.9h0M395.6 46.9h0M398.2 47.3h0M400.8 47.2h0M403.4 47.6h0M406.0 47.6h0M408.7 48.0h0M411.3 47.9h0M413.9 48.2h0M416.5 48.2h0M419.1 48.7h0M421.7 48.7h0M424.3 49.3h0M426.9 49.6h0M429.6 50.1h0M432.2 50.2h0M434.8 50.7h0M437.4 50.9h0M440.0 51.5h0M442.6 51.6h0M445.2 52.1h0M447.8 52.2h0M450.4 52.7h0M453.1 52.7h0M455.7 53.1h0M458.3 53.2h0M460.9 53.5h0M463.5 53.5h0M466.1 53.9h0M468.7 53.9h0M471.3 54.3h0M474.0 54.5h0M476.6 54.8h0M479.2 54.8h0M481.8 55.1h0M484.4 55.2h0M487.0 55.6h0M489.6 55.7h0M492.2 56.0h0M494.9 56.1h0M497.5 56.5h0M500.1 56.6h0M502.7 56.9h0M505.3 57.1h0M507.9 57.4h0M510.5 57.5h0M513.1 57.9h0M515.8 58.1h0M518.4 58.4h0M521.0 58.5h0M523.6 58.8h0M526.2 59.0h0M528.8 59.3h0M531.4 59.5h0M534.0 59.8h0M536.7 59.8h0M539.3 60.2h0M541.9 60.3h0M544.5 60.7h0M547.1 60.8h0M549.7 61.1h0M552.3 61.1h0M554.9 61.5h0M557.6 61.5h0M560.2 61.9h0M562.8 61.9h0M565.4 62.2h0M568.0 62.2h0M570.6 62.5h0M573.2 62.6h0M575.8 62.8h0M578.4 62.8h0M581.1 63.1h0M583.7 63.1h0M586.3 63.4h0M588.9 63.4h0M591.5 63.6h0M594.1 63.7h0M596.7 63.9h0M599.3 64.0h0M602.0 64.5h0M604.6 64.9h0M607.2 65.4h0M609.8 65.7h0M612.4 66.2h0M615.0 66.4h0M617.6 67.0h0M620.2 67.2h0M622.9 67.7h0M625.5 67.8h0M628.1 68.3h0M630.7 68.5h0M633.3 68.9h0M635.9 69.1h0M638.5 69.4h0M641.1 69.6h0M643.8 70.0h0M646.4 70.1h0M649.0 70.5h0M651.6 70.6h0M654.2 71.0h0M656.8 71.1h0M659.4 71.4h0M662.0 71.5h0M664.7 71.9h0M667.3 72.0h0M669.9 72.3h0M672.5 72.4h0M675.1 72.7h0M677.7 72.9h0M680.3 73.2h0M682.9 73.3h0"/>
<path class="s2" d="M97.8 67.3L100.4 63.3L103.0 63.7L105.6 58.6L108.2 58.5L110.9 54.8L113.5 54.1L116.1 51.8L118.7 52.7L121.3 49.3L123.9 48.0L126.5 47.3L129.1 48.8L131.8 45.6L134.4 44.1L137.0 44.3L139.6 46.2L142.2 42.2L144.8 41.5L147.4 40.9L150.0 41.2L152.7 39.8L155.3 39.9L157.9 39.0L160.5 38.9L163.1 38.3L165.7 38.9L168.3 37.8L170.9 37.5L173.6 37.6L176.2 38.3L178.8 37.0L181.4 36.7L184.0 36.6L186.6 36.9L189.2 36.3L191.8 36.4L194.4 36.1L197.1 36.1L199.7 36.0L202.3 36.5L204.9 36.0L207.5 35.9L210.1 36.1L212.7 36.9L215.3 36.3L218.0 35.9L220.6 35.9L223.2 36.2L225.8 36.0L228.4 36.3L231.0 36.5L233.6 36.2L236.2 36.4L238.9 37.0L241.5 36.5L244.1 36.6L246.7 36.7L249.3 37.0L251.9 36.9L254.5 37.2L257.1 37.5L259.8 37.3L262.4 37.6L265.0 38.0L267.6 37.7L270.2 37.8L272.8 38.0L275.4 38.3L278.0 38.7L280.7 39.3L283.3 38.9L285.9 38.8L288.5 39.0L291.1 39.4L293.7 39.4L296.3 39.4L298.9 39.6L301.6 39.9L304.2 40.3L306.8 40.3L309.4 40.4L312.0 40.5L314.6 40.8L317.2 41.3L319.8 41.3L322.4 41.3L325.1 41.5L327.7 41.8L330.3 41.9L332.9 42.3L335.5 42.4L338.1 42.5L340.7 42.8L343.3 43.3L346.0 43.4L348.6 43.4L351.2 43.6L353.8 43.8L356.4 44.1L359.0 44.5L361.6 44.5L364.2 44.7L366.9 44.9L369.5 45.2L372.1 45.6L374.7 46.0L377.3 45.9L379.9 46.0L382.5 46.7L385.1 46.6L387.8 47.0L390.4 47.4L393.0 47.3L395.6 47.4L398.2 47.7L400.8 48.0L403.4 48.4L406.0 48.9L408.7 48.8L411.3 48.8L413.9 49.1L416.5 49.5L419.1 49.5L421.7 49.7L424.3 49.9L426.9 50.2L429.6 50.5L432.2 50.6L434.8 50.8L437.4 51.1L440.0 51.3L442.6 51.7L445.2 51.8L447.8 52.0L450.4 52.2L453.1 52.5L455.7 52.7L458.3 53.1L460.9 53.2L463.5 53.4L466.1 53.7L468.7 53.9L471.3 54.1L474.0 54.4L476.6 54.6L479.2 54.8L481.8 55.1L484.4 55.4L487.0 55.5L489.6 55.8L492.2 56.0L494.9 56.2L497.5 56.5L500.1 56.8L502.7 56.9L505.3 57.2L507.9 57.4L510.5 57.6L513.1 57.9L515.8 58.2L518.4 58.4L521.0 58.6L523.6 58.8L526.2 59.1L528.8 59.3L531.4 59.6L534.0 59.8L536.7 60.0L539.3 60.2L541.9 60.5L544.5 60.7L547.1 61.0L549.7 61.2L552.3 61.4L554.9 61.6L557.6 61.9L560.2 62.1L562.8 62.4L565.4 62.6L568.0 62.8L570.6 63.0L573.2 63.3L575.8 63.5L578.4 63.8L581.1 64.0L583.7 64.2L586.3 64.4L588.9 64.7L591.5 64.9L594.1 65.1L596.7 65.3L599.3 65.6L602.0 65.8L604.6 66.0L607.2 66.2L609.8 66.5L612.4 66.7L615.0 66.9L617.6 67.2L620.2 67.4L622.9 67.6L625.5 67.9L628.1 68.1L630.7 68.3L633.3 68.6L635.9 68.9L638.5 69.0L641.1 69.2L643.8 69.4L646.4 69.6L649.0 69.9L651.6 70.2L654.2 70.4L656.8 70.6L659.4 70.8L662.0 71.0L664.7 71.2L667.3 71.6L669.9 71.7L672.5 71.9L675.1 72.1L677.7 72.3L680.3 72.6L682.9 72.9"/>
<defs><marker id="nb-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<circle class="f1" cx="66.4" cy="87.8" r="4"/>
<text class="t2" x="75.449" y="89.783" text-anchor="start">He-4</text>
<circle class="f1" cx="61.2" cy="266.6" r="4"/>
<text class="t2" x="70.224" y="270.63" text-anchor="start">H-2</text>
<circle class="f1" cx="71.7" cy="140.0" r="4"/>
<text class="t2" x="80.673" y="148.03" text-anchor="start">Li-6</text>
<circle class="f1" cx="87.3" cy="69.6" r="4"/>
<text class="t2" x="91.347" y="57.596" text-anchor="middle">C-12</text>
<circle class="f8" cx="218.0" cy="36.2" r="4"/>
<text class="t2" x="217.96" y="60.163" text-anchor="middle">Ni-62: 8.795, the maximum</text>
<circle class="f1" cx="669.9" cy="72.3" r="4"/>
<text class="t2" x="683.88" y="58.273" text-anchor="end">U-235: 7.591</text>
<path class="edge" d="M77 215H187" marker-end="url(#nb-a)"/>
<text class="th" x="82.122" y="207">fusion releases energy</text>
<path class="edge" d="M672 215H383" marker-end="url(#nb-a)"/>
<text class="th" x="672.49" y="207" text-anchor="end">fission releases energy</text>
<circle class="f1" cx="395.6" cy="250.0" r="3"/>
<text class="t2" x="405.59" y="254">measured, most tightly bound isobar (AME2020)</text>
<path class="s2" d="M387.8 270.0L403.4 270.0"/>
<text class="t2" x="409.59" y="274">semi-empirical mass formula, no pairing</text>
</svg>
<figcaption>Measured binding energies against the smooth formula fitted below. The steep left side is why fusion releases more energy per kilogram than fission; the gentle right side is why fission works at all. He-4 stands far above its neighbours, which is why alpha particles are emitted ready-made.</figcaption>
</figure>

Two features matter. The curve is nearly flat above $A \approx 20$, at 7.5 to 8.8 MeV per nucleon. If every nucleon attracted every other, $B$ would grow as $A^2$; since it grows as $A$, each nucleon binds only to its neighbours. The force **saturates**. And the curve has a maximum, at nickel-62 (8.795 MeV), just ahead of iron-58 and iron-56. Any reaction that moves nucleons toward the maximum releases energy, from either side.

### The semi-empirical mass formula

Treating the nucleus as a charged liquid drop gives

$$B = a_V A - a_S A^{2/3} - a_C\frac{Z(Z-1)}{A^{1/3}} - a_A\frac{(N-Z)^2}{A} + \delta, \qquad \delta = \frac{a_P}{\sqrt{A}}\times\begin{cases}+1 & \text{even-even}\\ 0 & \text{odd } A\\ -1 & \text{odd-odd}\end{cases}$$

| Term | Coefficient (MeV) | Origin |
|---|---|---|
| Volume | $a_V = 15.41$ | Each nucleon binds to a fixed number of neighbours |
| Surface | $a_S = 16.86$ | Nucleons at the surface have fewer neighbours |
| Coulomb | $a_C = 0.695$ | Every proton repels every other; a uniform sphere gives $\tfrac{3}{5}e^2/(4\pi\varepsilon_0 r_0) \approx 0.72$ |
| Asymmetry | $a_A = 22.50$ | Pauli principle: unequal numbers fill higher levels |
| Pairing | $a_P = 12.03$ | Like nucleons pair to spin zero |

These coefficients are a least-squares fit made for this page to the 2,484 nuclides in AME2020 with measured masses and $A \ge 16$. The typical error is 3.3 MeV in a total binding of up to 2,000 MeV. Textbook values differ by a few percent according to the fitted sample.

**Worked example, iron-56** ($Z = 26$, $N = 30$): volume $+863.2$, surface $-246.8$, Coulomb $-118.1$, asymmetry $-6.4$, pairing $+1.6$, giving $B = 493.5$ MeV. The measured value is 492.3 MeV.

{% include lab.html id="binding-energy" title="The mass formula, term by term" caption="Left: binding energy per nucleon for the lightest isobar at each A. Right: a slice across the valley of stability, showing the mass of every isobar with the chosen A; beta decay moves a nucleus down toward the bottom. Switch off Coulomb and the formula no longer turns over at iron. Switch off asymmetry and nothing holds the proton number up. Try A = 208, where the measured value beats the formula by 10 MeV in total because lead-208 is doubly magic." %}

### The valley of stability

For fixed $A$ the mass is quadratic in $Z$, a parabola. Minimising it, with the neutron-hydrogen mass difference included as a 1% correction, gives

$$Z_{\min} \approx \frac{A}{2}\,\frac{1.01}{1 + \dfrac{a_C}{4a_A}A^{2/3}}.$$

Light nuclei prefer $N = Z$. Heavy ones need extra neutrons to dilute the proton repulsion: for $A = 208$ the formula gives $Z = 82.6$, and the stable isobar is lead, $Z = 82$.

The pairing term splits even-$A$ isobars into two parabolas, with odd-odd nuclei on the upper one. That is why only four stable odd-odd nuclides exist (²H, ⁶Li, ¹⁰B, ¹⁴N; the isomer tantalum-180m has also never been seen to decay) and why some even-$A$ chains have two or three stable members: single beta decay would have to go uphill. For $A = 124$, tin, tellurium and xenon all occur in nature. Some such pairs can decay only by emitting two electrons at once. The two-neutrino version of this **double beta decay** has been seen in about a dozen nuclides, with half-lives of $10^{18}$ to $10^{24}$ years. The version with no neutrinos would prove that neutrinos are their own antiparticles. It has not been observed.

<figure class="fig fig--wide">
<svg viewBox="0 0 736 530" role="img" aria-label="Chart of nuclides coloured by main decay mode: a narrow line of stable nuclei bending below N equals Z, beta-minus emitters to the right, beta-plus to the left, alpha emitters at the top">
<path class="grid" d="M34.0 24.0L34.0 486.0"/>
<text class="t2" x="34" y="503" text-anchor="middle">0</text>
<path class="grid" d="M112.0 24.0L112.0 486.0"/>
<text class="t2" x="112" y="503" text-anchor="middle">20</text>
<path class="grid" d="M190.0 24.0L190.0 486.0"/>
<text class="t2" x="190" y="503" text-anchor="middle">40</text>
<path class="grid" d="M268.0 24.0L268.0 486.0"/>
<text class="t2" x="268" y="503" text-anchor="middle">60</text>
<path class="grid" d="M346.0 24.0L346.0 486.0"/>
<text class="t2" x="346" y="503" text-anchor="middle">80</text>
<path class="grid" d="M424.0 24.0L424.0 486.0"/>
<text class="t2" x="424" y="503" text-anchor="middle">100</text>
<path class="grid" d="M502.0 24.0L502.0 486.0"/>
<text class="t2" x="502" y="503" text-anchor="middle">120</text>
<path class="grid" d="M580.0 24.0L580.0 486.0"/>
<text class="t2" x="580" y="503" text-anchor="middle">140</text>
<path class="grid" d="M658.0 24.0L658.0 486.0"/>
<text class="t2" x="658" y="503" text-anchor="middle">160</text>
<path class="grid" d="M34.0 486.0L728.2 486.0"/>
<text class="t2" x="28" y="490" text-anchor="end">0</text>
<path class="grid" d="M34.0 408.0L728.2 408.0"/>
<text class="t2" x="28" y="412" text-anchor="end">20</text>
<path class="grid" d="M34.0 330.0L728.2 330.0"/>
<text class="t2" x="28" y="334" text-anchor="end">40</text>
<path class="grid" d="M34.0 252.0L728.2 252.0"/>
<text class="t2" x="28" y="256" text-anchor="end">60</text>
<path class="grid" d="M34.0 174.0L728.2 174.0"/>
<text class="t2" x="28" y="178" text-anchor="end">80</text>
<path class="grid" d="M34.0 96.0L728.2 96.0"/>
<text class="t2" x="28" y="100" text-anchor="end">100</text>
<path class="f1" d="M41.8 478.2h3.9v3.9h-3.9zM49.6 474.3h3.9v3.9h-3.9zM57.4 474.3h3.9v3.9h-3.9zM53.5 470.4h7.8v3.9h-7.8zM65.2 470.4h3.9v3.9h-3.9zM57.4 466.5h11.7v3.9h-11.7zM73.0 466.5h3.9v3.9h-3.9zM61.3 462.6h15.6v3.9h-15.6zM80.8 462.6h3.9v3.9h-3.9zM88.6 462.6h3.9v3.9h-3.9zM65.2 458.7h27.3v3.9h-27.3zM96.4 458.7h3.9v3.9h-3.9zM69.1 454.8h31.2v3.9h-31.2zM76.9 450.9h23.4v3.9h-23.4zM76.9 447.0h31.2v3.9h-31.2zM112.0 447.0h3.9v3.9h-3.9zM119.8 447.0h3.9v3.9h-3.9zM84.7 443.1h39.0v3.9h-39.0zM127.6 443.1h3.9v3.9h-3.9zM84.7 439.2h46.8v3.9h-46.8zM135.4 439.2h3.9v3.9h-3.9zM143.2 439.2h3.9v3.9h-3.9zM92.5 435.3h46.8v3.9h-46.8zM143.2 435.3h7.8v3.9h-7.8zM92.5 431.4h62.4v3.9h-62.4zM100.3 427.5h58.5v3.9h-58.5zM100.3 423.6h62.4v3.9h-62.4zM108.1 419.7h3.9v3.9h-3.9zM115.9 419.7h50.7v3.9h-50.7zM108.1 415.8h3.9v3.9h-3.9zM115.9 415.8h58.5v3.9h-58.5zM115.9 411.9h3.9v3.9h-3.9zM123.7 411.9h54.6v3.9h-54.6zM115.9 408.0h3.9v3.9h-3.9zM123.7 408.0h70.2v3.9h-70.2zM131.5 404.1h3.9v3.9h-3.9zM139.3 404.1h58.5v3.9h-58.5zM131.5 400.2h70.2v3.9h-70.2zM147.1 396.3h58.5v3.9h-58.5zM147.1 392.4h62.4v3.9h-62.4zM154.9 388.5h62.4v3.9h-62.4zM154.9 384.6h70.2v3.9h-70.2zM162.7 380.7h70.2v3.9h-70.2zM162.7 376.8h74.1v3.9h-74.1zM170.5 372.9h3.9v3.9h-3.9zM178.3 372.9h70.2v3.9h-70.2zM178.3 369.0h74.1v3.9h-74.1zM186.1 365.1h3.9v3.9h-3.9zM193.9 365.1h62.4v3.9h-62.4zM186.1 361.2h3.9v3.9h-3.9zM193.9 361.2h66.3v3.9h-66.3zM201.7 357.3h62.4v3.9h-62.4zM201.7 353.4h66.3v3.9h-66.3zM209.5 349.5h3.9v3.9h-3.9zM217.3 349.5h58.5v3.9h-58.5zM209.5 345.6h3.9v3.9h-3.9zM217.3 345.6h66.3v3.9h-66.3zM225.1 341.7h3.9v3.9h-3.9zM232.9 341.7h58.5v3.9h-58.5zM225.1 337.8h74.1v3.9h-74.1zM232.9 333.9h74.1v3.9h-74.1zM232.9 330.0h78.0v3.9h-78.0zM240.7 326.1h3.9v3.9h-3.9zM248.5 326.1h74.1v3.9h-74.1zM240.7 322.2h89.7v3.9h-89.7zM256.3 318.3h81.9v3.9h-81.9zM248.5 314.4h97.5v3.9h-97.5zM264.1 310.5h3.9v3.9h-3.9zM271.9 310.5h81.9v3.9h-81.9zM264.1 306.6h97.5v3.9h-97.5zM271.9 302.7h3.9v3.9h-3.9zM279.7 302.7h3.9v3.9h-3.9zM287.5 302.7h81.9v3.9h-81.9zM271.9 298.8h3.9v3.9h-3.9zM279.7 298.8h93.6v3.9h-93.6zM287.5 294.9h3.9v3.9h-3.9zM295.3 294.9h81.9v3.9h-81.9zM287.5 291.0h93.6v3.9h-93.6zM310.9 287.1h3.9v3.9h-3.9zM318.7 287.1h3.9v3.9h-3.9zM326.5 287.1h62.4v3.9h-62.4zM310.9 283.2h3.9v3.9h-3.9zM318.7 283.2h74.1v3.9h-74.1zM326.5 279.3h74.1v3.9h-74.1zM326.5 275.4h78.0v3.9h-78.0zM342.1 271.5h3.9v3.9h-3.9zM349.9 271.5h62.4v3.9h-62.4zM342.1 267.6h74.1v3.9h-74.1zM357.7 263.7h62.4v3.9h-62.4zM357.7 259.8h70.2v3.9h-70.2zM357.7 255.9h3.9v3.9h-3.9zM365.5 255.9h66.3v3.9h-66.3zM357.7 252.0h78.0v3.9h-78.0zM373.3 248.1h3.9v3.9h-3.9zM381.1 248.1h58.5v3.9h-58.5zM369.4 244.2h74.1v3.9h-74.1zM381.1 240.3h3.9v3.9h-3.9zM388.9 240.3h3.9v3.9h-3.9zM396.7 240.3h54.6v3.9h-54.6zM388.9 236.4h66.3v3.9h-66.3zM404.5 232.5h3.9v3.9h-3.9zM412.3 232.5h46.8v3.9h-46.8zM404.5 228.6h58.5v3.9h-58.5zM420.1 224.7h46.8v3.9h-46.8zM420.1 220.8h50.7v3.9h-50.7zM427.9 216.9h3.9v3.9h-3.9zM435.7 216.9h39.0v3.9h-39.0zM427.9 213.0h50.7v3.9h-50.7zM443.5 209.1h3.9v3.9h-3.9zM451.3 209.1h35.1v3.9h-35.1zM443.5 205.2h50.7v3.9h-50.7zM459.1 201.3h39.0v3.9h-39.0zM459.1 197.4h50.7v3.9h-50.7zM466.9 193.5h3.9v3.9h-3.9zM474.7 193.5h42.9v3.9h-42.9zM466.9 189.6h54.6v3.9h-54.6zM482.5 185.7h3.9v3.9h-3.9zM490.3 185.7h42.9v3.9h-42.9zM482.5 181.8h3.9v3.9h-3.9zM490.3 181.8h46.8v3.9h-46.8zM498.1 177.9h3.9v3.9h-3.9zM505.9 177.9h39.0v3.9h-39.0zM498.1 174.0h50.7v3.9h-50.7zM513.7 170.1h3.9v3.9h-3.9zM521.5 170.1h46.8v3.9h-46.8zM513.7 166.2h3.9v3.9h-3.9zM521.5 166.2h50.7v3.9h-50.7zM529.3 162.3h46.8v3.9h-46.8zM529.3 158.4h3.9v3.9h-3.9zM537.1 158.4h50.7v3.9h-50.7zM560.5 154.5h35.1v3.9h-35.1zM560.5 150.6h39.0v3.9h-39.0zM560.5 146.7h3.9v3.9h-3.9zM568.3 146.7h35.1v3.9h-35.1zM560.5 142.8h46.8v3.9h-46.8zM568.3 138.9h3.9v3.9h-3.9zM576.1 138.9h35.1v3.9h-35.1zM568.3 135.0h46.8v3.9h-46.8zM583.9 131.1h3.9v3.9h-3.9zM591.7 131.1h27.3v3.9h-27.3zM583.9 127.2h39.0v3.9h-39.0zM599.5 123.3h3.9v3.9h-3.9zM607.3 123.3h19.5v3.9h-19.5zM599.5 119.4h31.2v3.9h-31.2zM607.3 115.5h3.9v3.9h-3.9zM615.1 115.5h3.9v3.9h-3.9zM622.9 115.5h11.7v3.9h-11.7zM607.3 111.6h3.9v3.9h-3.9zM615.1 111.6h23.4v3.9h-23.4zM630.7 107.7h3.9v3.9h-3.9zM638.5 107.7h7.8v3.9h-7.8zM626.8 103.8h23.4v3.9h-23.4zM638.5 99.9h3.9v3.9h-3.9zM646.3 99.9h3.9v3.9h-3.9zM642.4 96.0h15.6v3.9h-15.6z"/>
<path class="f2" d="M45.7 466.5h3.9v3.9h-3.9zM45.7 462.6h3.9v3.9h-3.9zM45.7 458.7h11.7v3.9h-11.7zM53.5 454.8h7.8v3.9h-7.8zM53.5 450.9h11.7v3.9h-11.7zM65.2 447.0h7.8v3.9h-7.8zM61.3 443.1h11.7v3.9h-11.7zM69.1 439.2h11.7v3.9h-11.7zM65.2 435.3h15.6v3.9h-15.6zM69.1 431.4h19.5v3.9h-19.5zM65.2 427.5h23.4v3.9h-23.4zM76.9 423.6h19.5v3.9h-19.5zM76.9 419.7h19.5v3.9h-19.5zM88.6 415.8h15.6v3.9h-15.6zM84.7 411.9h19.5v3.9h-19.5zM108.1 411.9h3.9v3.9h-3.9zM96.4 408.0h15.6v3.9h-15.6zM92.5 404.1h19.5v3.9h-19.5zM115.9 404.1h3.9v3.9h-3.9zM108.1 400.2h19.5v3.9h-19.5zM100.3 396.3h27.3v3.9h-27.3zM112.0 392.4h31.2v3.9h-31.2zM104.2 388.5h31.2v3.9h-31.2zM139.3 388.5h3.9v3.9h-3.9zM115.9 384.6h35.1v3.9h-35.1zM112.0 380.7h31.2v3.9h-31.2zM147.1 380.7h3.9v3.9h-3.9zM123.7 376.8h35.1v3.9h-35.1zM115.9 372.9h35.1v3.9h-35.1zM154.9 372.9h3.9v3.9h-3.9zM135.4 369.0h31.2v3.9h-31.2zM170.5 369.0h3.9v3.9h-3.9zM131.5 365.1h35.1v3.9h-35.1zM170.5 365.1h3.9v3.9h-3.9zM147.1 361.2h35.1v3.9h-35.1zM139.3 357.3h42.9v3.9h-42.9zM186.1 357.3h3.9v3.9h-3.9zM154.9 353.4h42.9v3.9h-42.9zM147.1 349.5h42.9v3.9h-42.9zM193.9 349.5h3.9v3.9h-3.9zM170.5 345.6h35.1v3.9h-35.1zM158.8 341.7h39.0v3.9h-39.0zM201.7 341.7h3.9v3.9h-3.9zM209.5 341.7h3.9v3.9h-3.9zM178.3 337.8h42.9v3.9h-42.9zM170.5 333.9h42.9v3.9h-42.9zM217.3 333.9h3.9v3.9h-3.9zM174.4 330.0h54.6v3.9h-54.6zM178.3 326.1h50.7v3.9h-50.7zM193.9 322.2h42.9v3.9h-42.9zM186.1 318.3h42.9v3.9h-42.9zM232.9 318.3h3.9v3.9h-3.9zM201.7 314.4h46.8v3.9h-46.8zM193.9 310.5h42.9v3.9h-42.9zM240.7 310.5h3.9v3.9h-3.9zM201.7 306.6h58.5v3.9h-58.5zM205.6 302.7h46.8v3.9h-46.8zM256.3 302.7h3.9v3.9h-3.9zM209.5 298.8h3.9v3.9h-3.9zM217.3 298.8h50.7v3.9h-50.7zM213.4 294.9h46.8v3.9h-46.8zM264.1 294.9h3.9v3.9h-3.9zM271.9 294.9h3.9v3.9h-3.9zM217.3 291.0h66.3v3.9h-66.3zM225.1 287.1h50.7v3.9h-50.7zM279.7 287.1h3.9v3.9h-3.9zM240.7 283.2h66.3v3.9h-66.3zM252.4 279.3h46.8v3.9h-46.8zM303.1 279.3h3.9v3.9h-3.9zM256.3 275.4h66.3v3.9h-66.3zM256.3 271.5h50.7v3.9h-50.7zM310.9 271.5h3.9v3.9h-3.9zM318.7 271.5h3.9v3.9h-3.9zM264.1 267.6h74.1v3.9h-74.1zM260.2 263.7h62.4v3.9h-62.4zM326.5 263.7h3.9v3.9h-3.9zM334.3 263.7h3.9v3.9h-3.9zM264.1 259.8h3.9v3.9h-3.9zM271.9 259.8h81.9v3.9h-81.9zM271.9 255.9h66.3v3.9h-66.3zM342.1 255.9h3.9v3.9h-3.9zM349.9 255.9h3.9v3.9h-3.9zM279.7 252.0h74.1v3.9h-74.1zM283.6 248.1h70.2v3.9h-70.2zM287.5 244.2h81.9v3.9h-81.9zM291.4 240.3h62.4v3.9h-62.4zM357.7 240.3h3.9v3.9h-3.9zM303.1 236.4h74.1v3.9h-74.1zM381.1 236.4h3.9v3.9h-3.9zM303.1 232.5h58.5v3.9h-58.5zM365.5 232.5h3.9v3.9h-3.9zM373.3 232.5h3.9v3.9h-3.9zM381.1 232.5h3.9v3.9h-3.9zM310.9 228.6h3.9v3.9h-3.9zM318.7 228.6h81.9v3.9h-81.9zM314.8 224.7h62.4v3.9h-62.4zM381.1 224.7h3.9v3.9h-3.9zM388.9 224.7h3.9v3.9h-3.9zM396.7 224.7h3.9v3.9h-3.9zM326.5 220.8h89.7v3.9h-89.7zM326.5 216.9h35.1v3.9h-35.1zM369.4 216.9h31.2v3.9h-31.2zM404.5 216.9h3.9v3.9h-3.9zM412.3 216.9h3.9v3.9h-3.9zM338.2 213.0h23.4v3.9h-23.4zM369.4 213.0h54.6v3.9h-54.6zM338.2 209.1h23.4v3.9h-23.4zM369.4 209.1h46.8v3.9h-46.8zM420.1 209.1h3.9v3.9h-3.9zM349.9 205.2h3.9v3.9h-3.9zM357.7 205.2h3.9v3.9h-3.9zM369.4 205.2h70.2v3.9h-70.2zM349.9 201.3h11.7v3.9h-11.7zM369.4 201.3h62.4v3.9h-62.4zM435.7 201.3h3.9v3.9h-3.9zM369.4 197.4h85.8v3.9h-85.8zM357.7 193.5h3.9v3.9h-3.9zM377.2 193.5h70.2v3.9h-70.2zM451.3 193.5h3.9v3.9h-3.9zM377.2 189.6h3.9v3.9h-3.9zM385.0 189.6h7.8v3.9h-7.8zM396.7 189.6h66.3v3.9h-66.3zM392.8 185.7h62.4v3.9h-62.4zM459.1 185.7h3.9v3.9h-3.9zM396.7 181.8h81.9v3.9h-81.9zM416.2 177.9h54.6v3.9h-54.6zM474.7 177.9h3.9v3.9h-3.9zM482.5 177.9h3.9v3.9h-3.9zM416.2 174.0h78.0v3.9h-78.0zM424.0 170.1h62.4v3.9h-62.4zM490.3 170.1h3.9v3.9h-3.9zM420.1 166.2h89.7v3.9h-89.7zM435.7 162.3h74.1v3.9h-74.1zM513.7 162.3h3.9v3.9h-3.9zM459.1 158.4h66.3v3.9h-66.3zM474.7 154.5h3.9v3.9h-3.9zM482.5 154.5h35.1v3.9h-35.1zM490.3 150.6h39.0v3.9h-39.0zM498.1 146.7h3.9v3.9h-3.9zM505.9 146.7h3.9v3.9h-3.9zM513.7 146.7h3.9v3.9h-3.9zM521.5 146.7h3.9v3.9h-3.9zM521.5 142.8h3.9v3.9h-3.9zM560.5 135.0h3.9v3.9h-3.9zM568.3 127.2h11.7v3.9h-11.7zM568.3 123.3h3.9v3.9h-3.9zM576.1 123.3h3.9v3.9h-3.9zM560.5 119.4h3.9v3.9h-3.9zM568.3 119.4h27.3v3.9h-27.3zM568.3 115.5h19.5v3.9h-19.5zM591.7 115.5h3.9v3.9h-3.9zM560.5 111.6h42.9v3.9h-42.9zM560.5 107.7h35.1v3.9h-35.1zM599.5 107.7h3.9v3.9h-3.9zM572.2 103.8h46.8v3.9h-46.8zM591.7 99.9h3.9v3.9h-3.9zM599.5 99.9h3.9v3.9h-3.9zM607.3 99.9h3.9v3.9h-3.9zM615.1 99.9h3.9v3.9h-3.9zM599.5 96.0h31.2v3.9h-31.2zM615.1 92.1h3.9v3.9h-3.9zM622.9 92.1h3.9v3.9h-3.9zM630.7 92.1h3.9v3.9h-3.9zM607.3 88.2h3.9v3.9h-3.9zM615.1 88.2h31.2v3.9h-31.2zM607.3 84.3h3.9v3.9h-3.9zM630.7 84.3h3.9v3.9h-3.9zM611.2 80.4h3.9v3.9h-3.9zM654.1 80.4h3.9v3.9h-3.9z"/>
<path class="f4" d="M49.6 466.5h3.9v3.9h-3.9zM236.8 279.3h15.6v3.9h-15.6zM240.7 275.4h11.7v3.9h-11.7zM244.6 271.5h11.7v3.9h-11.7zM361.6 248.1h3.9v3.9h-3.9zM361.6 240.3h11.7v3.9h-11.7zM377.2 236.4h3.9v3.9h-3.9zM361.6 232.5h3.9v3.9h-3.9zM369.4 232.5h3.9v3.9h-3.9zM377.2 232.5h3.9v3.9h-3.9zM377.2 224.7h3.9v3.9h-3.9zM361.6 216.9h7.8v3.9h-7.8zM361.6 213.0h7.8v3.9h-7.8zM361.6 209.1h7.8v3.9h-7.8zM353.8 205.2h3.9v3.9h-3.9zM361.6 205.2h7.8v3.9h-7.8zM361.6 201.3h7.8v3.9h-7.8zM431.8 201.3h3.9v3.9h-3.9zM361.6 197.4h7.8v3.9h-7.8zM361.6 193.5h15.6v3.9h-15.6zM447.4 193.5h3.9v3.9h-3.9zM373.3 189.6h3.9v3.9h-3.9zM381.1 189.6h3.9v3.9h-3.9zM392.8 189.6h3.9v3.9h-3.9zM365.5 185.7h27.3v3.9h-27.3zM455.2 185.7h3.9v3.9h-3.9zM463.0 185.7h3.9v3.9h-3.9zM381.1 181.8h15.6v3.9h-15.6zM373.3 177.9h42.9v3.9h-42.9zM470.8 177.9h3.9v3.9h-3.9zM396.7 174.0h19.5v3.9h-19.5zM385.0 170.1h39.0v3.9h-39.0zM408.4 166.2h11.7v3.9h-11.7zM408.4 162.3h27.3v3.9h-27.3zM427.9 158.4h3.9v3.9h-3.9zM435.7 158.4h23.4v3.9h-23.4zM525.4 158.4h3.9v3.9h-3.9zM533.2 158.4h3.9v3.9h-3.9zM431.8 154.5h42.9v3.9h-42.9zM478.6 154.5h3.9v3.9h-3.9zM517.6 154.5h42.9v3.9h-42.9zM447.4 150.6h42.9v3.9h-42.9zM529.3 150.6h31.2v3.9h-31.2zM451.3 146.7h46.8v3.9h-46.8zM502.0 146.7h3.9v3.9h-3.9zM509.8 146.7h3.9v3.9h-3.9zM517.6 146.7h3.9v3.9h-3.9zM525.4 146.7h35.1v3.9h-35.1zM564.4 146.7h3.9v3.9h-3.9zM463.0 142.8h58.5v3.9h-58.5zM525.4 142.8h35.1v3.9h-35.1zM474.7 138.9h93.6v3.9h-93.6zM572.2 138.9h3.9v3.9h-3.9zM486.4 135.0h74.1v3.9h-74.1zM564.4 135.0h3.9v3.9h-3.9zM494.2 131.1h89.7v3.9h-89.7zM587.8 131.1h3.9v3.9h-3.9zM502.0 127.2h66.3v3.9h-66.3zM580.0 127.2h3.9v3.9h-3.9zM513.7 123.3h54.6v3.9h-54.6zM572.2 123.3h3.9v3.9h-3.9zM580.0 123.3h19.5v3.9h-19.5zM603.4 123.3h3.9v3.9h-3.9zM525.4 119.4h35.1v3.9h-35.1zM564.4 119.4h3.9v3.9h-3.9zM595.6 119.4h3.9v3.9h-3.9zM529.3 115.5h39.0v3.9h-39.0zM587.8 115.5h3.9v3.9h-3.9zM595.6 115.5h11.7v3.9h-11.7zM611.2 115.5h3.9v3.9h-3.9zM619.0 115.5h3.9v3.9h-3.9zM533.2 111.6h27.3v3.9h-27.3zM603.4 111.6h3.9v3.9h-3.9zM611.2 111.6h3.9v3.9h-3.9zM595.6 107.7h3.9v3.9h-3.9zM603.4 107.7h27.3v3.9h-27.3zM564.4 103.8h7.8v3.9h-7.8zM619.0 103.8h7.8v3.9h-7.8zM576.1 99.9h3.9v3.9h-3.9zM583.9 99.9h7.8v3.9h-7.8zM595.6 99.9h3.9v3.9h-3.9zM603.4 99.9h3.9v3.9h-3.9zM611.2 99.9h3.9v3.9h-3.9zM619.0 99.9h19.5v3.9h-19.5zM580.0 96.0h19.5v3.9h-19.5zM630.7 96.0h11.7v3.9h-11.7zM591.7 92.1h3.9v3.9h-3.9zM599.5 92.1h15.6v3.9h-15.6zM619.0 92.1h3.9v3.9h-3.9zM626.8 92.1h3.9v3.9h-3.9zM634.6 92.1h7.8v3.9h-7.8zM646.3 92.1h3.9v3.9h-3.9zM591.7 88.2h15.6v3.9h-15.6zM611.2 88.2h3.9v3.9h-3.9zM646.3 88.2h3.9v3.9h-3.9zM658.0 88.2h3.9v3.9h-3.9zM615.1 84.3h15.6v3.9h-15.6zM634.6 84.3h7.8v3.9h-7.8zM646.3 84.3h3.9v3.9h-3.9zM654.1 84.3h3.9v3.9h-3.9zM661.9 84.3h7.8v3.9h-7.8zM615.1 80.4h35.1v3.9h-35.1zM658.0 80.4h11.7v3.9h-11.7zM622.9 76.5h3.9v3.9h-3.9zM630.7 76.5h3.9v3.9h-3.9zM638.5 76.5h3.9v3.9h-3.9zM658.0 76.5h3.9v3.9h-3.9zM665.8 76.5h3.9v3.9h-3.9zM673.6 76.5h3.9v3.9h-3.9zM622.9 72.6h19.5v3.9h-19.5zM654.1 72.6h11.7v3.9h-11.7zM673.6 72.6h3.9v3.9h-3.9zM630.7 68.7h3.9v3.9h-3.9zM638.5 68.7h3.9v3.9h-3.9zM646.3 68.7h3.9v3.9h-3.9zM654.1 68.7h3.9v3.9h-3.9zM665.8 68.7h11.7v3.9h-11.7zM681.4 68.7h3.9v3.9h-3.9zM630.7 64.8h58.5v3.9h-58.5zM693.1 64.8h7.8v3.9h-7.8zM638.5 60.9h54.6v3.9h-54.6zM700.9 60.9h7.8v3.9h-7.8zM642.4 57.0h46.8v3.9h-46.8zM693.1 57.0h19.5v3.9h-19.5zM646.3 53.1h15.6v3.9h-15.6zM669.7 53.1h23.4v3.9h-23.4zM704.8 53.1h11.7v3.9h-11.7zM661.9 49.2h35.1v3.9h-35.1zM700.9 49.2h19.5v3.9h-19.5zM673.6 45.3h23.4v3.9h-23.4zM700.9 45.3h3.9v3.9h-3.9zM708.7 45.3h15.6v3.9h-15.6zM677.5 41.4h50.7v3.9h-50.7zM700.9 37.5h27.3v3.9h-27.3zM704.8 33.6h23.4v3.9h-23.4zM708.7 29.7h19.5v3.9h-19.5zM712.6 25.8h15.6v3.9h-15.6zM716.5 21.9h11.7v3.9h-11.7z"/>
<path class="f3" d="M634.6 107.7h3.9v3.9h-3.9zM580.0 99.9h3.9v3.9h-3.9zM642.4 99.9h3.9v3.9h-3.9zM650.2 99.9h3.9v3.9h-3.9zM583.9 92.1h7.8v3.9h-7.8zM595.6 92.1h3.9v3.9h-3.9zM642.4 92.1h3.9v3.9h-3.9zM650.2 92.1h11.7v3.9h-11.7zM650.2 88.2h7.8v3.9h-7.8zM661.9 88.2h3.9v3.9h-3.9zM603.4 84.3h3.9v3.9h-3.9zM611.2 84.3h3.9v3.9h-3.9zM642.4 84.3h3.9v3.9h-3.9zM650.2 84.3h3.9v3.9h-3.9zM658.0 84.3h3.9v3.9h-3.9zM650.2 80.4h3.9v3.9h-3.9zM669.7 80.4h3.9v3.9h-3.9zM615.1 76.5h7.8v3.9h-7.8zM626.8 76.5h3.9v3.9h-3.9zM634.6 76.5h3.9v3.9h-3.9zM642.4 76.5h15.6v3.9h-15.6zM661.9 76.5h3.9v3.9h-3.9zM669.7 76.5h3.9v3.9h-3.9zM619.0 72.6h3.9v3.9h-3.9zM642.4 72.6h11.7v3.9h-11.7zM665.8 72.6h7.8v3.9h-7.8zM677.5 72.6h3.9v3.9h-3.9zM626.8 68.7h3.9v3.9h-3.9zM634.6 68.7h3.9v3.9h-3.9zM642.4 68.7h3.9v3.9h-3.9zM650.2 68.7h3.9v3.9h-3.9zM658.0 68.7h7.8v3.9h-7.8zM677.5 68.7h3.9v3.9h-3.9zM685.3 68.7h3.9v3.9h-3.9zM689.2 64.8h3.9v3.9h-3.9zM700.9 64.8h3.9v3.9h-3.9zM693.1 60.9h7.8v3.9h-7.8zM689.2 57.0h3.9v3.9h-3.9zM661.9 53.1h7.8v3.9h-7.8zM693.1 53.1h11.7v3.9h-11.7zM697.0 49.2h3.9v3.9h-3.9zM697.0 45.3h3.9v3.9h-3.9zM704.8 45.3h3.9v3.9h-3.9zM697.0 37.5h3.9v3.9h-3.9z"/>
<path class="f5" d="M45.7 478.2h15.6v3.9h-15.6zM45.7 474.3h3.9v3.9h-3.9zM53.5 474.3h3.9v3.9h-3.9zM61.3 474.3h7.8v3.9h-7.8zM34.0 470.4h11.7v3.9h-11.7zM61.3 470.4h3.9v3.9h-3.9zM69.1 470.4h7.8v3.9h-7.8zM37.9 466.5h7.8v3.9h-7.8zM69.1 466.5h3.9v3.9h-3.9zM76.9 466.5h7.8v3.9h-7.8zM37.9 462.6h7.8v3.9h-7.8zM49.6 462.6h3.9v3.9h-3.9zM76.9 462.6h3.9v3.9h-3.9zM84.7 462.6h3.9v3.9h-3.9zM92.5 462.6h7.8v3.9h-7.8zM41.8 458.7h3.9v3.9h-3.9zM92.5 458.7h3.9v3.9h-3.9zM100.3 458.7h3.9v3.9h-3.9zM45.7 454.8h7.8v3.9h-7.8zM100.3 454.8h7.8v3.9h-7.8zM45.7 450.9h7.8v3.9h-7.8zM100.3 450.9h15.6v3.9h-15.6zM49.6 447.0h15.6v3.9h-15.6zM108.1 447.0h3.9v3.9h-3.9zM115.9 447.0h3.9v3.9h-3.9zM53.5 443.1h7.8v3.9h-7.8zM123.7 443.1h3.9v3.9h-3.9zM57.4 439.2h11.7v3.9h-11.7zM131.5 439.2h3.9v3.9h-3.9zM139.3 439.2h3.9v3.9h-3.9zM61.3 435.3h3.9v3.9h-3.9zM139.3 435.3h3.9v3.9h-3.9zM65.2 431.4h3.9v3.9h-3.9zM69.1 423.6h7.8v3.9h-7.8zM73.0 419.7h3.9v3.9h-3.9zM76.9 415.8h11.7v3.9h-11.7zM76.9 411.9h7.8v3.9h-7.8zM80.8 408.0h15.6v3.9h-15.6zM84.7 404.1h7.8v3.9h-7.8zM88.6 400.2h19.5v3.9h-19.5zM92.5 396.3h7.8v3.9h-7.8zM96.4 392.4h15.6v3.9h-15.6zM100.3 388.5h3.9v3.9h-3.9zM104.2 384.6h11.7v3.9h-11.7zM108.1 380.7h3.9v3.9h-3.9zM112.0 376.8h11.7v3.9h-11.7zM112.0 372.9h3.9v3.9h-3.9zM123.7 369.0h11.7v3.9h-11.7zM127.6 365.1h3.9v3.9h-3.9zM131.5 361.2h15.6v3.9h-15.6zM135.4 357.3h3.9v3.9h-3.9zM139.3 353.4h15.6v3.9h-15.6zM151.0 345.6h19.5v3.9h-19.5zM154.9 341.7h3.9v3.9h-3.9zM166.6 337.8h11.7v3.9h-11.7zM182.2 322.2h11.7v3.9h-11.7zM190.0 314.4h11.7v3.9h-11.7zM213.4 298.8h3.9v3.9h-3.9zM232.9 283.2h7.8v3.9h-7.8zM252.4 275.4h3.9v3.9h-3.9zM252.4 267.6h11.7v3.9h-11.7zM256.3 263.7h3.9v3.9h-3.9zM268.0 259.8h3.9v3.9h-3.9zM275.8 252.0h3.9v3.9h-3.9zM295.3 236.4h7.8v3.9h-7.8zM307.0 228.6h3.9v3.9h-3.9zM314.8 228.6h3.9v3.9h-3.9zM318.7 220.8h7.8v3.9h-7.8zM322.6 216.9h3.9v3.9h-3.9zM326.5 213.0h11.7v3.9h-11.7zM342.1 205.2h7.8v3.9h-7.8zM353.8 197.4h7.8v3.9h-7.8zM361.6 189.6h11.7v3.9h-11.7zM369.4 181.8h11.7v3.9h-11.7zM381.1 174.0h15.6v3.9h-15.6zM404.5 166.2h3.9v3.9h-3.9zM431.8 158.4h3.9v3.9h-3.9z"/>
<path class="head" d="M34.0 478.2h7.8v3.9h-7.8zM37.9 474.3h7.8v3.9h-7.8zM45.7 470.4h7.8v3.9h-7.8zM53.5 466.5h3.9v3.9h-3.9zM53.5 462.6h7.8v3.9h-7.8zM57.4 458.7h7.8v3.9h-7.8zM61.3 454.8h7.8v3.9h-7.8zM65.2 450.9h11.7v3.9h-11.7zM73.0 447.0h3.9v3.9h-3.9zM73.0 443.1h11.7v3.9h-11.7zM80.8 439.2h3.9v3.9h-3.9zM80.8 435.3h11.7v3.9h-11.7zM88.6 431.4h3.9v3.9h-3.9zM88.6 427.5h11.7v3.9h-11.7zM96.4 423.6h3.9v3.9h-3.9zM96.4 419.7h11.7v3.9h-11.7zM112.0 419.7h3.9v3.9h-3.9zM104.2 415.8h3.9v3.9h-3.9zM112.0 415.8h3.9v3.9h-3.9zM104.2 411.9h3.9v3.9h-3.9zM112.0 411.9h3.9v3.9h-3.9zM119.8 411.9h3.9v3.9h-3.9zM112.0 408.0h3.9v3.9h-3.9zM119.8 408.0h3.9v3.9h-3.9zM112.0 404.1h3.9v3.9h-3.9zM119.8 404.1h11.7v3.9h-11.7zM135.4 404.1h3.9v3.9h-3.9zM127.6 400.2h3.9v3.9h-3.9zM127.6 396.3h19.5v3.9h-19.5zM143.2 392.4h3.9v3.9h-3.9zM135.4 388.5h3.9v3.9h-3.9zM143.2 388.5h11.7v3.9h-11.7zM151.0 384.6h3.9v3.9h-3.9zM143.2 380.7h3.9v3.9h-3.9zM151.0 380.7h11.7v3.9h-11.7zM158.8 376.8h3.9v3.9h-3.9zM151.0 372.9h3.9v3.9h-3.9zM158.8 372.9h11.7v3.9h-11.7zM174.4 372.9h3.9v3.9h-3.9zM166.6 369.0h3.9v3.9h-3.9zM174.4 369.0h3.9v3.9h-3.9zM166.6 365.1h3.9v3.9h-3.9zM174.4 365.1h11.7v3.9h-11.7zM190.0 365.1h3.9v3.9h-3.9zM182.2 361.2h3.9v3.9h-3.9zM190.0 361.2h3.9v3.9h-3.9zM182.2 357.3h3.9v3.9h-3.9zM190.0 357.3h11.7v3.9h-11.7zM197.8 353.4h3.9v3.9h-3.9zM190.0 349.5h3.9v3.9h-3.9zM197.8 349.5h11.7v3.9h-11.7zM213.4 349.5h3.9v3.9h-3.9zM205.6 345.6h3.9v3.9h-3.9zM213.4 345.6h3.9v3.9h-3.9zM197.8 341.7h3.9v3.9h-3.9zM205.6 341.7h3.9v3.9h-3.9zM213.4 341.7h11.7v3.9h-11.7zM229.0 341.7h3.9v3.9h-3.9zM221.2 337.8h3.9v3.9h-3.9zM213.4 333.9h3.9v3.9h-3.9zM221.2 333.9h11.7v3.9h-11.7zM229.0 330.0h3.9v3.9h-3.9zM229.0 326.1h11.7v3.9h-11.7zM244.6 326.1h3.9v3.9h-3.9zM236.8 322.2h3.9v3.9h-3.9zM229.0 318.3h3.9v3.9h-3.9zM236.8 318.3h19.5v3.9h-19.5zM236.8 310.5h3.9v3.9h-3.9zM244.6 310.5h19.5v3.9h-19.5zM268.0 310.5h3.9v3.9h-3.9zM260.2 306.6h3.9v3.9h-3.9zM252.4 302.7h3.9v3.9h-3.9zM260.2 302.7h11.7v3.9h-11.7zM275.8 302.7h3.9v3.9h-3.9zM283.6 302.7h3.9v3.9h-3.9zM268.0 298.8h3.9v3.9h-3.9zM275.8 298.8h3.9v3.9h-3.9zM260.2 294.9h3.9v3.9h-3.9zM268.0 294.9h3.9v3.9h-3.9zM275.8 294.9h11.7v3.9h-11.7zM291.4 294.9h3.9v3.9h-3.9zM283.6 291.0h3.9v3.9h-3.9zM275.8 287.1h3.9v3.9h-3.9zM283.6 287.1h27.3v3.9h-27.3zM314.8 287.1h3.9v3.9h-3.9zM322.6 287.1h3.9v3.9h-3.9zM307.0 283.2h3.9v3.9h-3.9zM314.8 283.2h3.9v3.9h-3.9zM299.2 279.3h3.9v3.9h-3.9zM307.0 279.3h19.5v3.9h-19.5zM322.6 275.4h3.9v3.9h-3.9zM307.0 271.5h3.9v3.9h-3.9zM314.8 271.5h3.9v3.9h-3.9zM322.6 271.5h19.5v3.9h-19.5zM346.0 271.5h3.9v3.9h-3.9zM338.2 267.6h3.9v3.9h-3.9zM322.6 263.7h3.9v3.9h-3.9zM330.4 263.7h3.9v3.9h-3.9zM338.2 263.7h19.5v3.9h-19.5zM353.8 259.8h3.9v3.9h-3.9zM338.2 255.9h3.9v3.9h-3.9zM346.0 255.9h3.9v3.9h-3.9zM353.8 255.9h3.9v3.9h-3.9zM361.6 255.9h3.9v3.9h-3.9zM353.8 252.0h3.9v3.9h-3.9zM353.8 248.1h7.8v3.9h-7.8zM365.5 248.1h7.8v3.9h-7.8zM377.2 248.1h3.9v3.9h-3.9zM353.8 240.3h3.9v3.9h-3.9zM373.3 240.3h7.8v3.9h-7.8zM385.0 240.3h3.9v3.9h-3.9zM392.8 240.3h3.9v3.9h-3.9zM385.0 236.4h3.9v3.9h-3.9zM385.0 232.5h19.5v3.9h-19.5zM408.4 232.5h3.9v3.9h-3.9zM400.6 228.6h3.9v3.9h-3.9zM385.0 224.7h3.9v3.9h-3.9zM392.8 224.7h3.9v3.9h-3.9zM400.6 224.7h19.5v3.9h-19.5zM416.2 220.8h3.9v3.9h-3.9zM400.6 216.9h3.9v3.9h-3.9zM408.4 216.9h3.9v3.9h-3.9zM416.2 216.9h11.7v3.9h-11.7zM431.8 216.9h3.9v3.9h-3.9zM424.0 213.0h3.9v3.9h-3.9zM416.2 209.1h3.9v3.9h-3.9zM424.0 209.1h19.5v3.9h-19.5zM447.4 209.1h3.9v3.9h-3.9zM439.6 205.2h3.9v3.9h-3.9zM439.6 201.3h19.5v3.9h-19.5zM455.2 197.4h3.9v3.9h-3.9zM455.2 193.5h11.7v3.9h-11.7zM470.8 193.5h3.9v3.9h-3.9zM463.0 189.6h3.9v3.9h-3.9zM466.9 185.7h15.6v3.9h-15.6zM486.4 185.7h3.9v3.9h-3.9zM478.6 181.8h3.9v3.9h-3.9zM486.4 181.8h3.9v3.9h-3.9zM478.6 177.9h3.9v3.9h-3.9zM486.4 177.9h11.7v3.9h-11.7zM502.0 177.9h3.9v3.9h-3.9zM494.2 174.0h3.9v3.9h-3.9zM486.4 170.1h3.9v3.9h-3.9zM494.2 170.1h19.5v3.9h-19.5zM517.6 170.1h3.9v3.9h-3.9zM509.8 166.2h3.9v3.9h-3.9zM517.6 166.2h3.9v3.9h-3.9zM509.8 162.3h3.9v3.9h-3.9zM517.6 162.3h11.7v3.9h-11.7z"/>
<path class="edge dash" d="M114.0 454.8L114.0 337.8"/>
<text class="t2" x="113.95" y="332.8" text-anchor="middle">N = 20</text>
<path class="edge dash" d="M145.1 447.0L145.1 306.6"/>
<text class="t2" x="145.15" y="301.6" text-anchor="middle">N = 28</text>
<path class="edge dash" d="M230.9 400.2L230.9 259.8"/>
<text class="t2" x="230.95" y="254.8" text-anchor="middle">N = 50</text>
<path class="edge dash" d="M355.8 322.2L355.8 189.6"/>
<text class="t2" x="355.75" y="184.6" text-anchor="middle">N = 82</text>
<path class="edge dash" d="M527.3 205.2L527.3 111.6"/>
<text class="t2" x="527.35" y="106.6" text-anchor="middle">N = 126</text>
<path class="edge dash" d="M84.7 374.9L260.2 374.9"/>
<text class="t2" x="264.1" y="378.85">Z = 28</text>
<path class="edge dash" d="M193.9 289.1L424.0 289.1"/>
<text class="t2" x="427.9" y="293.05">Z = 50</text>
<path class="edge dash" d="M373.3 164.2L603.4 164.2"/>
<text class="t2" x="607.3" y="168.25">Z = 82</text>
<path class="axis dash" d="M34.0 486.0L314.8 205.2"/>
<text class="t2" x="299.2" y="197.3" text-anchor="end">N = Z</text>
<text class="t2" x="381.1" y="522" text-anchor="middle">neutron number N</text>
<text class="t2" x="4" y="14">proton number Z</text>
<rect class="head" x="500" y="383" width="11" height="11"/>
<text class="t2" x="518" y="393">stable</text>
<rect class="f1" x="500" y="399" width="11" height="11"/>
<text class="t2" x="518" y="409">β⁻ decay (too many neutrons)</text>
<rect class="f2" x="500" y="415" width="11" height="11"/>
<text class="t2" x="518" y="425">β⁺ or electron capture</text>
<rect class="f4" x="500" y="431" width="11" height="11"/>
<text class="t2" x="518" y="441">α decay</text>
<rect class="f3" x="500" y="447" width="11" height="11"/>
<text class="t2" x="518" y="457">spontaneous fission</text>
<rect class="f5" x="500" y="463" width="11" height="11"/>
<text class="t2" x="518" y="473">emits p or n directly</text>
</svg>
<figcaption>Every nuclide in NUBASE2020 with a known or estimated main decay mode (3,557), coloured by that mode. The 253 observationally stable ones form the thin line. It bends away from <em>N</em> = <em>Z</em> because Coulomb repulsion makes protons progressively more expensive. Everything else slides toward the line by beta decay, or down it by alpha decay and fission.</figcaption>
</figure>

### Shell structure

The liquid drop has no quantum structure, and the residuals show what it misses.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 334" role="img" aria-label="Residual binding energy against neutron number, with sharp peaks at 28, 50, 82 and 126">
<path class="grid" d="M56.0 257.5L700.0 257.5"/>
<text class="t2" x="49" y="261.5" text-anchor="end">-10</text>
<path class="grid" d="M56.0 213.8L700.0 213.8"/>
<text class="t2" x="49" y="217.75" text-anchor="end">-5</text>
<path class="grid" d="M56.0 170.0L700.0 170.0"/>
<text class="t2" x="49" y="174" text-anchor="end">0</text>
<path class="grid" d="M56.0 126.2L700.0 126.2"/>
<text class="t2" x="49" y="130.25" text-anchor="end">+5</text>
<path class="grid" d="M56.0 82.5L700.0 82.5"/>
<text class="t2" x="49" y="86.5" text-anchor="end">+10</text>
<path class="grid" d="M56.0 38.8L700.0 38.8"/>
<text class="t2" x="49" y="42.75" text-anchor="end">+15</text>
<path class="grid" d="M56.0 30.0L56.0 290.0"/>
<text class="t2" x="56" y="308" text-anchor="middle">0</text>
<path class="grid" d="M136.0 30.0L136.0 290.0"/>
<text class="t2" x="136" y="308" text-anchor="middle">20</text>
<path class="grid" d="M216.0 30.0L216.0 290.0"/>
<text class="t2" x="216" y="308" text-anchor="middle">40</text>
<path class="grid" d="M296.0 30.0L296.0 290.0"/>
<text class="t2" x="296" y="308" text-anchor="middle">60</text>
<path class="grid" d="M376.0 30.0L376.0 290.0"/>
<text class="t2" x="376" y="308" text-anchor="middle">80</text>
<path class="grid" d="M456.0 30.0L456.0 290.0"/>
<text class="t2" x="456" y="308" text-anchor="middle">100</text>
<path class="grid" d="M536.0 30.0L536.0 290.0"/>
<text class="t2" x="536" y="308" text-anchor="middle">120</text>
<path class="grid" d="M616.0 30.0L616.0 290.0"/>
<text class="t2" x="616" y="308" text-anchor="middle">140</text>
<path class="grid" d="M696.0 30.0L696.0 290.0"/>
<text class="t2" x="696" y="308" text-anchor="middle">160</text>
<path class="axis" d="M56.0 290.0L700.0 290.0"/>
<text class="t2" x="378" y="328" text-anchor="middle">neutron number N</text>
<text class="t2" x="16" y="18">measured minus formula, total binding (MeV)</text>
<path class="s1" stroke-linecap="round" d="M88.0 165.7h0M92.0 190.5h0M88.0 183.6h0M96.0 212.2h0M92.0 190.6h0M88.0 200.4h0M100.0 203.3h0M96.0 214.4h0M92.0 208.5h0M88.0 184.7h0M104.0 196.5h0M100.0 205.2h0M96.0 196.7h0M92.0 193.8h0M88.0 173.3h0M108.0 163.8h0M104.0 214.4h0M100.0 206.8h0M96.0 200.6h0M92.0 198.5h0M112.0 139.9h0M108.0 189.3h0M104.0 214.7h0M100.0 193.9h0M96.0 203.9h0M116.0 98.1h0M112.0 177.0h0M108.0 208.4h0M104.0 202.7h0M100.0 197.9h0M96.0 191.9h0M120.0 79.6h0M116.0 143.5h0M112.0 201.3h0M108.0 199.9h0M104.0 187.8h0M100.0 189.8h0M96.0 180.8h0M124.0 54.5h0M120.0 140.1h0M116.0 181.5h0M112.0 208.6h0M108.0 199.1h0M104.0 193.5h0M100.0 194.7h0M128.0 52.3h0M124.0 117.7h0M120.0 181.7h0M116.0 193.3h0M112.0 205.3h0M108.0 186.9h0M104.0 195.7h0M128.0 122.0h0M124.0 167.4h0M120.0 198.7h0M116.0 198.2h0M112.0 191.9h0M108.0 188.1h0M104.0 182.5h0M132.0 95.4h0M128.0 165.6h0M124.0 182.0h0M120.0 202.3h0M116.0 189.7h0M112.0 171.7h0M108.0 180.1h0M104.0 180.4h0M136.0 89.7h0M132.0 142.1h0M128.0 189.0h0M124.0 198.9h0M120.0 200.4h0M116.0 177.8h0M112.0 172.5h0M108.0 186.9h0M136.0 132.1h0M132.0 168.1h0M128.0 202.1h0M124.0 193.7h0M120.0 191.8h0M116.0 168.7h0M112.0 182.7h0M108.0 173.7h0M140.0 104.6h0M136.0 161.0h0M132.0 194.0h0M128.0 203.2h0M124.0 191.3h0M120.0 181.7h0M116.0 177.7h0M112.0 176.9h0M140.0 132.9h0M136.0 185.9h0M132.0 191.9h0M128.0 195.6h0M124.0 183.4h0M120.0 179.6h0M116.0 174.3h0M112.0 176.8h0M144.0 125.4h0M140.0 164.5h0M136.0 198.9h0M132.0 194.5h0M128.0 192.7h0M124.0 188.2h0M120.0 183.2h0M116.0 179.5h0M148.0 100.4h0M144.0 152.4h0M140.0 187.4h0M136.0 195.0h0M132.0 189.0h0M128.0 198.0h0M124.0 179.9h0M120.0 188.9h0M148.0 133.2h0M144.0 181.6h0M140.0 196.1h0M136.0 194.2h0M132.0 200.4h0M128.0 191.3h0M124.0 187.1h0M120.0 185.9h0M152.0 122.0h0M148.0 163.8h0M144.0 193.8h0M140.0 198.7h0M136.0 203.6h0M132.0 192.1h0M128.0 187.0h0M124.0 182.7h0M120.0 185.0h0M156.0 98.0h0M152.0 155.4h0M148.0 184.3h0M144.0 201.5h0M140.0 212.2h0M136.0 203.2h0M132.0 197.6h0M128.0 192.5h0M124.0 189.5h0M152.0 173.1h0M148.0 190.2h0M144.0 214.8h0M140.0 207.5h0M136.0 206.1h0M132.0 186.2h0M128.0 196.7h0M156.0 158.0h0M152.0 184.5h0M148.0 208.1h0M144.0 220.6h0M140.0 217.1h0M136.0 194.8h0M132.0 190.6h0M128.0 200.0h0M160.0 144.2h0M156.0 163.7h0M152.0 199.0h0M148.0 212.1h0M144.0 224.7h0M140.0 206.5h0M136.0 187.2h0M132.0 195.3h0M128.0 202.5h0M160.0 157.8h0M156.0 181.0h0M152.0 212.4h0M148.0 224.1h0M144.0 222.5h0M140.0 204.4h0M136.0 197.5h0M132.0 205.1h0M164.0 139.5h0M160.0 168.7h0M156.0 192.8h0M152.0 220.0h0M148.0 219.8h0M144.0 218.0h0M140.0 197.4h0M136.0 205.9h0M164.0 154.2h0M160.0 183.9h0M156.0 209.5h0M152.0 223.8h0M148.0 221.8h0M144.0 215.3h0M140.0 209.3h0M136.0 202.9h0M168.0 145.4h0M164.0 163.5h0M160.0 197.9h0M156.0 209.0h0M152.0 221.9h0M148.0 213.7h0M144.0 200.1h0M140.0 201.8h0M136.0 198.3h0M168.0 156.9h0M164.0 179.8h0M160.0 205.2h0M156.0 215.3h0M152.0 221.5h0M148.0 209.5h0M144.0 203.5h0M140.0 204.9h0M172.0 134.1h0M168.0 162.3h0M164.0 181.6h0M160.0 207.2h0M156.0 212.8h0M152.0 210.0h0M148.0 189.9h0M144.0 199.1h0M140.0 191.3h0M172.0 147.1h0M168.0 170.2h0M164.0 189.0h0M160.0 211.5h0M156.0 209.3h0M152.0 201.2h0M148.0 195.6h0M144.0 193.0h0M176.0 145.5h0M172.0 155.3h0M168.0 172.1h0M164.0 194.0h0M160.0 208.0h0M156.0 195.2h0M152.0 186.3h0M148.0 184.4h0M144.0 187.5h0M176.0 159.1h0M172.0 161.2h0M168.0 184.0h0M164.0 200.0h0M160.0 203.2h0M156.0 188.7h0M152.0 183.3h0M148.0 187.5h0M180.0 138.6h0M176.0 164.4h0M172.0 173.9h0M168.0 191.1h0M164.0 193.6h0M160.0 192.4h0M156.0 172.8h0M152.0 182.4h0M148.0 174.1h0M184.0 137.6h0M180.0 146.5h0M176.0 181.6h0M172.0 186.3h0M168.0 192.0h0M164.0 191.7h0M160.0 178.8h0M156.0 174.1h0M152.0 177.2h0M188.0 121.8h0M184.0 142.9h0M180.0 167.2h0M176.0 192.7h0M172.0 187.5h0M168.0 189.4h0M164.0 175.5h0M160.0 166.0h0M156.0 166.2h0M152.0 171.9h0M192.0 126.6h0M188.0 130.3h0M184.0 168.6h0M180.0 185.0h0M176.0 196.0h0M172.0 187.4h0M168.0 181.2h0M164.0 169.5h0M160.0 164.7h0M156.0 168.3h0M192.0 136.8h0M188.0 159.0h0M184.0 188.4h0M180.0 190.7h0M176.0 192.6h0M172.0 178.5h0M168.0 171.2h0M164.0 152.4h0M160.0 162.8h0M196.0 130.7h0M192.0 167.3h0M188.0 182.6h0M184.0 198.4h0M180.0 193.8h0M176.0 187.0h0M172.0 173.2h0M168.0 155.7h0M164.0 152.2h0M160.0 160.8h0M200.0 137.2h0M196.0 158.2h0M192.0 187.5h0M188.0 191.8h0M184.0 200.5h0M180.0 187.1h0M176.0 180.6h0M172.0 158.8h0M168.0 140.6h0M164.0 149.9h0M200.0 163.0h0M196.0 182.9h0M192.0 198.2h0M188.0 199.6h0M184.0 197.7h0M180.0 184.8h0M176.0 172.1h0M172.0 149.7h0M168.0 144.8h0M204.0 151.6h0M200.0 188.6h0M196.0 191.9h0M192.0 202.3h0M188.0 194.7h0M184.0 190.2h0M180.0 175.8h0M176.0 162.8h0M172.0 142.5h0M168.0 154.3h0M208.0 153.4h0M200.0 198.7h0M196.0 201.9h0M192.0 202.4h0M188.0 192.9h0M184.0 184.9h0M180.0 170.1h0M176.0 158.1h0M172.0 154.3h0M208.0 177.0h0M204.0 189.0h0M200.0 201.2h0M196.0 197.6h0M192.0 198.2h0M188.0 186.8h0M184.0 177.9h0M180.0 163.5h0M176.0 157.0h0M208.0 188.5h0M204.0 197.2h0M200.0 203.9h0M196.0 199.7h0M192.0 194.7h0M188.0 183.9h0M184.0 175.5h0M180.0 167.8h0M176.0 162.6h0M212.0 175.4h0M208.0 192.0h0M204.0 196.3h0M200.0 202.1h0M196.0 194.3h0M192.0 187.2h0M188.0 179.4h0M184.0 176.1h0M180.0 157.1h0M216.0 172.6h0M212.0 182.7h0M208.0 197.5h0M204.0 201.3h0M200.0 199.3h0M196.0 191.5h0M192.0 187.1h0M188.0 184.8h0M184.0 174.5h0M180.0 170.8h0M216.0 177.8h0M212.0 188.0h0M208.0 200.3h0M204.0 194.8h0M200.0 192.7h0M196.0 188.8h0M192.0 190.2h0M188.0 179.2h0M184.0 169.9h0M216.0 184.8h0M212.0 195.9h0M208.0 199.7h0M204.0 194.0h0M200.0 194.3h0M196.0 197.9h0M192.0 190.9h0M188.0 182.3h0M184.0 175.8h0M220.0 171.0h0M216.0 190.9h0M212.0 193.2h0M208.0 191.9h0M204.0 193.8h0M200.0 199.6h0M196.0 195.2h0M192.0 188.9h0M188.0 169.3h0M220.0 184.5h0M216.0 193.9h0M212.0 187.2h0M208.0 196.4h0M204.0 205.5h0M200.0 201.8h0M196.0 199.5h0M192.0 187.3h0M188.0 182.9h0M220.0 187.7h0M216.0 186.7h0M212.0 193.6h0M208.0 204.9h0M204.0 203.4h0M200.0 202.2h0M196.0 193.6h0M192.0 180.3h0M224.0 182.3h0M220.0 184.9h0M216.0 195.2h0M212.0 206.7h0M208.0 207.9h0M204.0 210.7h0M200.0 203.2h0M196.0 193.4h0M192.0 188.4h0M228.0 170.8h0M224.0 180.8h0M220.0 193.1h0M216.0 205.6h0M212.0 205.7h0M208.0 210.5h0M204.0 208.4h0M200.0 197.8h0M196.0 182.3h0M232.0 166.2h0M228.0 174.6h0M224.0 190.5h0M220.0 204.8h0M216.0 209.8h0M212.0 216.4h0M208.0 213.3h0M204.0 209.1h0M200.0 196.4h0M196.0 189.4h0M232.0 166.9h0M228.0 182.5h0M224.0 198.4h0M220.0 209.1h0M216.0 213.5h0M212.0 216.7h0M208.0 209.6h0M204.0 202.1h0M200.0 187.2h0M236.0 156.9h0M232.0 177.1h0M228.0 192.8h0M224.0 205.8h0M220.0 216.3h0M216.0 219.3h0M212.0 218.6h0M208.0 209.7h0M204.0 198.3h0M200.0 192.6h0M236.0 162.8h0M232.0 184.4h0M228.0 198.1h0M224.0 209.6h0M220.0 217.5h0M216.0 215.8h0M212.0 213.4h0M208.0 201.1h0M204.0 180.9h0M240.0 157.1h0M236.0 177.5h0M232.0 193.1h0M228.0 206.8h0M224.0 216.0h0M220.0 219.2h0M216.0 217.8h0M212.0 207.5h0M208.0 193.6h0M204.0 186.5h0M244.0 141.0h0M240.0 165.8h0M236.0 182.8h0M232.0 198.9h0M228.0 211.7h0M224.0 215.3h0M220.0 216.3h0M216.0 209.7h0M212.0 194.8h0M208.0 184.4h0M248.0 134.1h0M244.0 155.2h0M240.0 176.9h0M236.0 192.5h0M232.0 206.9h0M228.0 215.7h0M224.0 219.1h0M220.0 214.0h0M216.0 205.5h0M212.0 188.5h0M252.0 117.4h0M248.0 146.2h0M244.0 161.0h0M240.0 183.4h0M236.0 198.2h0M232.0 209.1h0M228.0 217.5h0M224.0 212.8h0M220.0 207.2h0M216.0 195.7h0M256.0 106.9h0M252.0 134.4h0M248.0 155.9h0M244.0 173.2h0M240.0 192.9h0M236.0 205.8h0M232.0 214.6h0M228.0 216.2h0M224.0 212.6h0M220.0 201.0h0M216.0 187.2h0M256.0 123.6h0M252.0 143.0h0M248.0 162.9h0M244.0 180.1h0M240.0 196.7h0M236.0 208.6h0M232.0 211.2h0M228.0 211.8h0M224.0 203.3h0M220.0 189.0h0M260.0 118.6h0M256.0 135.5h0M252.0 154.4h0M248.0 172.1h0M244.0 188.6h0M240.0 202.6h0M236.0 210.7h0M232.0 213.6h0M228.0 209.1h0M224.0 198.9h0M220.0 187.2h0M264.0 120.6h0M260.0 129.0h0M256.0 145.5h0M252.0 161.6h0M248.0 177.8h0M244.0 191.9h0M240.0 202.5h0M236.0 210.3h0M232.0 205.5h0M228.0 200.2h0M224.0 188.9h0M264.0 134.0h0M260.0 141.5h0M256.0 153.8h0M252.0 170.8h0M248.0 183.5h0M244.0 198.0h0M240.0 207.4h0M236.0 206.8h0M232.0 204.8h0M228.0 195.9h0M224.0 182.7h0M268.0 126.3h0M264.0 143.8h0M260.0 149.5h0M256.0 158.7h0M252.0 172.6h0M248.0 186.3h0M244.0 196.8h0M240.0 200.4h0M236.0 203.4h0M232.0 193.4h0M228.0 183.8h0M272.0 131.9h0M268.0 139.7h0M264.0 155.1h0M260.0 156.7h0M256.0 163.8h0M252.0 178.0h0M248.0 190.4h0M244.0 196.8h0M240.0 201.2h0M236.0 196.5h0M232.0 190.1h0M228.0 178.8h0M272.0 144.3h0M268.0 148.8h0M264.0 160.4h0M260.0 161.6h0M256.0 165.2h0M252.0 173.7h0M248.0 186.5h0M244.0 194.1h0M240.0 191.8h0M236.0 188.7h0M232.0 176.7h0M272.0 154.8h0M268.0 157.5h0M264.0 168.6h0M260.0 164.5h0M256.0 165.2h0M252.0 176.6h0M248.0 185.9h0M244.0 190.2h0M240.0 189.4h0M236.0 181.0h0M232.0 171.1h0M272.0 161.0h0M268.0 162.6h0M264.0 169.7h0M260.0 164.3h0M256.0 162.3h0M252.0 172.9h0M248.0 181.9h0M244.0 184.7h0M240.0 177.1h0M236.0 169.9h0M276.0 159.9h0M272.0 169.8h0M268.0 168.2h0M264.0 173.2h0M260.0 163.8h0M256.0 160.1h0M252.0 173.9h0M248.0 179.8h0M244.0 177.1h0M240.0 171.5h0M236.0 157.9h0M280.0 163.6h0M276.0 167.9h0M272.0 172.3h0M268.0 169.4h0M264.0 171.6h0M260.0 162.0h0M256.0 161.5h0M252.0 169.8h0M248.0 170.6h0M244.0 167.6h0M240.0 157.3h0M284.0 160.4h0M280.0 173.6h0M276.0 172.5h0M272.0 178.4h0M268.0 172.0h0M264.0 173.5h0M260.0 165.2h0M256.0 161.4h0M252.0 165.3h0M248.0 164.9h0M244.0 157.9h0M284.0 171.9h0M280.0 176.4h0M276.0 174.3h0M272.0 178.1h0M268.0 171.9h0M264.0 175.0h0M260.0 163.8h0M256.0 156.0h0M252.0 156.6h0M248.0 152.8h0M244.0 143.7h0M240.0 131.7h0M288.0 176.2h0M284.0 177.0h0M280.0 182.2h0M276.0 176.8h0M272.0 180.8h0M268.0 176.2h0M264.0 176.4h0M260.0 161.4h0M256.0 151.2h0M252.0 149.3h0M248.0 143.6h0M244.0 134.3h0M288.0 180.7h0M284.0 182.3h0M280.0 181.0h0M276.0 176.2h0M272.0 183.0h0M268.0 177.9h0M264.0 171.0h0M260.0 156.4h0M256.0 142.3h0M252.0 136.3h0M248.0 129.1h0M292.0 181.3h0M288.0 189.3h0M284.0 182.6h0M280.0 184.0h0M276.0 180.5h0M272.0 186.9h0M268.0 175.8h0M264.0 168.3h0M260.0 149.2h0M256.0 133.3h0M252.0 126.6h0M296.0 182.6h0M292.0 188.5h0M288.0 189.6h0M284.0 182.5h0M280.0 184.4h0M276.0 185.1h0M272.0 183.2h0M268.0 173.2h0M264.0 158.8h0M260.0 140.7h0M256.0 121.1h0M252.0 111.0h0M300.0 182.7h0M296.0 191.9h0M292.0 191.3h0M288.0 194.0h0M284.0 184.0h0M280.0 191.5h0M276.0 186.4h0M272.0 182.3h0M268.0 166.1h0M264.0 152.2h0M260.0 130.5h0M256.0 108.4h0M252.0 96.0h0M300.0 183.0h0M296.0 192.8h0M292.0 195.5h0M288.0 194.7h0M284.0 191.7h0M280.0 192.0h0M276.0 185.9h0M272.0 173.2h0M268.0 159.2h0M264.0 141.0h0M260.0 117.6h0M256.0 93.3h0M304.0 185.2h0M300.0 185.9h0M296.0 196.7h0M292.0 199.1h0M288.0 202.6h0M284.0 197.1h0M280.0 192.9h0M276.0 179.5h0M272.0 168.0h0M268.0 149.9h0M264.0 131.4h0M260.0 105.8h0M308.0 178.1h0M304.0 187.3h0M300.0 188.9h0M296.0 200.8h0M292.0 201.4h0M288.0 199.7h0M284.0 195.0h0M280.0 184.5h0M276.0 173.4h0M272.0 157.5h0M268.0 139.8h0M264.0 118.3h0M260.0 89.6h0M256.0 58.4h0M312.0 179.7h0M308.0 181.0h0M304.0 190.5h0M300.0 196.1h0M296.0 204.2h0M292.0 203.8h0M288.0 200.9h0M284.0 190.5h0M280.0 180.7h0M276.0 165.3h0M272.0 150.2h0M268.0 129.1h0M264.0 105.5h0M260.0 72.1h0M316.0 172.5h0M312.0 181.8h0M308.0 183.0h0M304.0 195.6h0M300.0 198.3h0M296.0 202.4h0M292.0 201.4h0M288.0 193.2h0M284.0 185.3h0M280.0 171.0h0M276.0 156.2h0M272.0 138.2h0M268.0 116.2h0M264.0 89.9h0M312.0 183.8h0M308.0 191.1h0M304.0 199.1h0M300.0 200.6h0M296.0 204.1h0M292.0 198.4h0M288.0 191.4h0M284.0 178.2h0M280.0 165.3h0M276.0 147.7h0M272.0 128.5h0M312.0 190.3h0M308.0 193.8h0M304.0 199.6h0M300.0 202.1h0M296.0 198.1h0M292.0 194.0h0M288.0 182.2h0M284.0 170.1h0M280.0 154.2h0M276.0 137.3h0M272.0 115.8h0M264.0 90.9h0M316.0 185.6h0M312.0 195.2h0M308.0 196.4h0M304.0 201.6h0M300.0 200.6h0M296.0 197.2h0M292.0 188.0h0M288.0 178.0h0M284.0 162.6h0M280.0 146.7h0M276.0 127.3h0M272.0 116.8h0M268.0 105.2h0M316.0 189.7h0M312.0 195.6h0M308.0 198.1h0M304.0 198.7h0M300.0 197.9h0M296.0 189.9h0M292.0 180.6h0M288.0 167.1h0M284.0 154.0h0M280.0 135.8h0M276.0 126.1h0M272.0 116.7h0M320.0 191.5h0M316.0 192.7h0M312.0 199.5h0M308.0 198.6h0M304.0 198.9h0M300.0 195.0h0M296.0 186.7h0M292.0 173.8h0M288.0 161.2h0M284.0 145.5h0M280.0 137.2h0M324.0 185.7h0M320.0 192.3h0M316.0 194.0h0M312.0 196.7h0M308.0 197.4h0M304.0 194.1h0M300.0 189.4h0M296.0 176.8h0M292.0 165.8h0M288.0 151.3h0M284.0 145.4h0M280.0 137.0h0M272.0 114.2h0M328.0 186.5h0M324.0 189.5h0M320.0 196.0h0M316.0 195.8h0M312.0 197.8h0M308.0 197.2h0M304.0 192.8h0M300.0 182.9h0M296.0 171.8h0M292.0 159.9h0M288.0 153.0h0M284.0 148.0h0M280.0 139.2h0M276.0 126.1h0M332.0 178.3h0M328.0 187.4h0M324.0 189.7h0M320.0 193.0h0M316.0 194.2h0M312.0 194.7h0M308.0 194.0h0M304.0 183.7h0M300.0 175.6h0M296.0 162.3h0M292.0 160.0h0M288.0 153.2h0M284.0 146.6h0M280.0 135.2h0M332.0 184.9h0M328.0 190.3h0M324.0 190.7h0M320.0 193.9h0M316.0 196.5h0M312.0 195.1h0M308.0 187.4h0M304.0 179.5h0M300.0 168.9h0M296.0 164.8h0M292.0 162.7h0M288.0 156.0h0M332.0 184.2h0M328.0 187.5h0M324.0 189.2h0M320.0 192.3h0M316.0 194.4h0M312.0 187.1h0M308.0 181.0h0M304.0 169.7h0M300.0 169.5h0M296.0 166.1h0M292.0 162.9h0M288.0 152.6h0M336.0 184.4h0M332.0 185.0h0M328.0 188.0h0M324.0 192.7h0M320.0 193.0h0M316.0 189.4h0M312.0 184.1h0M308.0 174.3h0M304.0 173.2h0M300.0 174.5h0M296.0 169.4h0M292.0 162.7h0M288.0 152.9h0M340.0 178.2h0M336.0 181.6h0M332.0 183.0h0M328.0 187.5h0M324.0 191.6h0M320.0 187.0h0M316.0 183.7h0M312.0 173.6h0M308.0 178.1h0M304.0 175.5h0M300.0 175.2h0M296.0 165.7h0M292.0 160.4h0M288.0 146.5h0M340.0 178.1h0M336.0 181.8h0M332.0 186.2h0M328.0 188.7h0M324.0 187.8h0M320.0 185.1h0M316.0 174.5h0M312.0 178.7h0M308.0 183.3h0M304.0 178.6h0M300.0 174.9h0M344.0 174.0h0M340.0 176.5h0M336.0 180.7h0M332.0 185.7h0M328.0 183.4h0M324.0 184.0h0M320.0 174.8h0M316.0 180.4h0M312.0 181.4h0M308.0 182.3h0M304.0 175.9h0M348.0 170.6h0M344.0 174.2h0M340.0 178.2h0M336.0 181.7h0M332.0 182.7h0M328.0 182.6h0M324.0 176.0h0M320.0 181.5h0M316.0 186.7h0M312.0 185.7h0M308.0 182.8h0M304.0 176.4h0M300.0 165.9h0M348.0 169.3h0M344.0 172.2h0M340.0 176.0h0M336.0 176.5h0M332.0 180.5h0M328.0 173.2h0M324.0 182.1h0M320.0 184.6h0M316.0 188.6h0M312.0 182.1h0M308.0 180.3h0M352.0 164.9h0M348.0 170.6h0M344.0 172.4h0M340.0 175.1h0M336.0 176.2h0M332.0 173.5h0M328.0 181.0h0M324.0 187.6h0M320.0 188.2h0M316.0 187.0h0M312.0 183.2h0M308.0 174.5h0M352.0 161.3h0M348.0 165.7h0M344.0 167.1h0M340.0 171.8h0M336.0 167.8h0M332.0 180.2h0M328.0 183.8h0M324.0 190.7h0M320.0 185.1h0M316.0 184.2h0M312.0 177.4h0M360.0 152.4h0M356.0 156.9h0M352.0 160.8h0M348.0 162.9h0M344.0 166.2h0M340.0 166.3h0M336.0 176.7h0M332.0 184.5h0M328.0 187.7h0M324.0 188.2h0M320.0 187.4h0M316.0 179.6h0M360.0 147.5h0M356.0 152.8h0M352.0 154.5h0M348.0 160.0h0M344.0 158.4h0M340.0 173.1h0M336.0 179.3h0M332.0 186.3h0M328.0 185.3h0M324.0 187.6h0M320.0 180.5h0M364.0 140.1h0M360.0 146.5h0M356.0 149.0h0M352.0 152.2h0M348.0 154.4h0M344.0 167.5h0M340.0 178.0h0M336.0 183.7h0M332.0 186.8h0M328.0 188.0h0M324.0 184.3h0M364.0 135.1h0M360.0 138.7h0M356.0 144.5h0M352.0 145.0h0M348.0 162.4h0M344.0 171.6h0M340.0 181.0h0M336.0 182.8h0M332.0 186.1h0M328.0 183.4h0M324.0 181.8h0M368.0 126.5h0M364.0 130.7h0M360.0 135.3h0M356.0 138.7h0M352.0 154.4h0M348.0 169.1h0M344.0 177.0h0M340.0 182.6h0M336.0 186.0h0M332.0 185.9h0M328.0 183.8h0M368.0 119.8h0M364.0 124.1h0M360.0 127.7h0M356.0 147.4h0M352.0 160.8h0M348.0 172.8h0M344.0 177.7h0M340.0 182.9h0M336.0 183.5h0M332.0 184.3h0M328.0 176.6h0M372.0 109.6h0M368.0 115.0h0M364.0 119.2h0M360.0 138.0h0M356.0 156.4h0M352.0 167.6h0M348.0 176.0h0M344.0 181.9h0M340.0 184.8h0M336.0 186.0h0M332.0 181.0h0M376.0 98.6h0M372.0 100.9h0M368.0 106.2h0M364.0 128.7h0M360.0 146.6h0M356.0 161.8h0M352.0 169.9h0M348.0 179.1h0M344.0 181.3h0M340.0 185.6h0M336.0 180.5h0M332.0 176.9h0M380.0 90.2h0M376.0 91.8h0M372.0 95.9h0M368.0 117.9h0M364.0 139.9h0M360.0 154.9h0M356.0 166.7h0M352.0 176.1h0M348.0 181.7h0M344.0 184.1h0M340.0 183.2h0M336.0 180.7h0M384.0 80.1h0M380.0 76.1h0M376.0 82.1h0M372.0 107.2h0M368.0 129.2h0M364.0 147.8h0M360.0 159.3h0M356.0 171.3h0M352.0 176.5h0M348.0 182.6h0M344.0 181.2h0M340.0 181.2h0M336.0 171.5h0M388.0 84.0h0M384.0 68.1h0M380.0 69.0h0M376.0 95.2h0M372.0 119.9h0M368.0 138.9h0M364.0 154.5h0M360.0 167.4h0M356.0 174.8h0M352.0 181.1h0M348.0 183.1h0M344.0 182.5h0M340.0 177.3h0M392.0 94.5h0M388.0 72.5h0M384.0 53.8h0M380.0 80.7h0M376.0 108.5h0M372.0 129.3h0M368.0 145.6h0M364.0 160.9h0M360.0 168.7h0M356.0 178.0h0M352.0 179.4h0M348.0 182.2h0M344.0 177.2h0M388.0 61.9h0M384.0 68.6h0M380.0 96.3h0M376.0 119.5h0M372.0 138.3h0M368.0 154.8h0M364.0 165.3h0M360.0 175.1h0M356.0 179.6h0M352.0 182.1h0M348.0 180.3h0M344.0 175.7h0M392.0 75.7h0M388.0 73.0h0M384.0 84.5h0M380.0 106.7h0M376.0 128.6h0M372.0 146.6h0M368.0 158.0h0M364.0 169.6h0M360.0 174.1h0M356.0 180.0h0M352.0 178.1h0M348.0 178.2h0M396.0 81.6h0M392.0 88.9h0M388.0 91.1h0M384.0 96.7h0M380.0 118.1h0M376.0 138.3h0M372.0 152.3h0M368.0 165.2h0M364.0 171.3h0M360.0 177.8h0M356.0 179.3h0M352.0 179.4h0M348.0 174.6h0M396.0 92.5h0M392.0 101.0h0M388.0 101.4h0M384.0 108.6h0M380.0 126.8h0M376.0 144.0h0M372.0 158.4h0M368.0 165.9h0M364.0 172.7h0M360.0 175.2h0M356.0 179.2h0M352.0 173.1h0M400.0 106.0h0M396.0 107.0h0M392.0 113.3h0M388.0 114.8h0M384.0 118.7h0M380.0 134.9h0M376.0 152.6h0M372.0 162.1h0M368.0 170.7h0M364.0 173.5h0M360.0 178.9h0M356.0 175.5h0M352.0 173.6h0M400.0 116.1h0M396.0 115.9h0M392.0 122.8h0M388.0 124.6h0M384.0 126.9h0M380.0 141.9h0M376.0 154.5h0M372.0 165.5h0M368.0 169.5h0M364.0 176.3h0M360.0 173.0h0M356.0 175.4h0M404.0 122.0h0M400.0 127.0h0M396.0 127.9h0M392.0 133.6h0M388.0 133.0h0M384.0 135.5h0M380.0 146.7h0M376.0 160.6h0M372.0 166.7h0M368.0 174.2h0M364.0 173.2h0M360.0 174.8h0M408.0 129.8h0M404.0 130.5h0M400.0 134.5h0M396.0 135.8h0M392.0 140.3h0M388.0 140.9h0M384.0 139.6h0M380.0 151.8h0M376.0 160.1h0M372.0 168.3h0M368.0 169.7h0M364.0 172.0h0M360.0 167.7h0M356.0 167.5h0M408.0 139.8h0M404.0 140.3h0M400.0 144.6h0M396.0 144.5h0M392.0 148.8h0M388.0 145.7h0M384.0 145.9h0M380.0 153.6h0M376.0 164.0h0M372.0 169.0h0M368.0 172.8h0M364.0 169.2h0M360.0 169.5h0M412.0 142.4h0M408.0 146.1h0M404.0 146.1h0M400.0 150.2h0M396.0 150.5h0M392.0 152.3h0M388.0 151.4h0M384.0 146.9h0M380.0 154.7h0M376.0 161.2h0M372.0 167.2h0M368.0 166.1h0M364.0 169.1h0M412.0 150.7h0M408.0 153.8h0M404.0 154.1h0M400.0 158.8h0M396.0 157.1h0M392.0 159.4h0M388.0 153.0h0M384.0 150.5h0M380.0 155.6h0M376.0 163.5h0M372.0 164.5h0M368.0 167.9h0M364.0 161.8h0M416.0 156.5h0M412.0 155.8h0M408.0 158.7h0M404.0 160.5h0M400.0 162.3h0M396.0 161.9h0M392.0 159.8h0M388.0 156.0h0M384.0 148.8h0M380.0 153.6h0M376.0 158.5h0M372.0 163.5h0M368.0 158.8h0M364.0 159.7h0M420.0 161.0h0M416.0 163.4h0M412.0 162.2h0M408.0 166.6h0M404.0 167.4h0M400.0 169.5h0M396.0 165.1h0M392.0 164.8h0M388.0 155.3h0M384.0 150.4h0M380.0 153.4h0M376.0 156.1h0M372.0 159.8h0M368.0 158.8h0M424.0 165.5h0M420.0 165.3h0M416.0 167.6h0M412.0 167.5h0M408.0 171.3h0M404.0 173.9h0M400.0 170.3h0M396.0 168.8h0M392.0 162.6h0M388.0 156.0h0M384.0 146.2h0M380.0 152.3h0M376.0 152.8h0M372.0 158.9h0M368.0 148.2h0M424.0 171.2h0M420.0 171.1h0M416.0 174.8h0M412.0 175.0h0M408.0 178.8h0M404.0 176.0h0M400.0 176.0h0M396.0 168.8h0M392.0 165.6h0M388.0 153.5h0M384.0 149.6h0M380.0 149.6h0M376.0 153.1h0M372.0 149.9h0M368.0 146.5h0M428.0 172.4h0M424.0 173.8h0M420.0 175.6h0M416.0 176.9h0M412.0 179.3h0M408.0 179.4h0M404.0 179.3h0M400.0 174.6h0M396.0 170.5h0M392.0 161.7h0M388.0 155.3h0M384.0 143.8h0M380.0 147.7h0M376.0 143.9h0M372.0 146.8h0M428.0 175.2h0M424.0 179.1h0M420.0 178.4h0M416.0 183.0h0M412.0 183.8h0M408.0 186.1h0M404.0 181.0h0M400.0 178.5h0M396.0 168.5h0M392.0 166.0h0M388.0 152.0h0M384.0 144.9h0M380.0 141.1h0M432.0 176.7h0M428.0 176.2h0M424.0 178.7h0M420.0 178.6h0M416.0 183.2h0M412.0 188.4h0M408.0 184.3h0M404.0 183.0h0M400.0 175.0h0M396.0 169.1h0M392.0 159.8h0M388.0 152.0h0M384.0 137.3h0M432.0 181.0h0M428.0 176.1h0M424.0 179.1h0M420.0 181.6h0M416.0 186.4h0M412.0 189.5h0M408.0 189.6h0M404.0 181.7h0M400.0 179.5h0M396.0 167.2h0M392.0 162.1h0M388.0 146.1h0M384.0 136.2h0M380.0 128.7h0M428.0 174.0h0M424.0 178.4h0M420.0 182.3h0M416.0 186.7h0M412.0 191.4h0M408.0 185.3h0M404.0 183.2h0M400.0 173.0h0M396.0 167.7h0M392.0 154.1h0M388.0 143.4h0M384.0 125.1h0M432.0 177.0h0M428.0 174.2h0M424.0 180.2h0M420.0 186.0h0M416.0 188.8h0M412.0 190.4h0M408.0 188.9h0M404.0 180.1h0M400.0 175.9h0M396.0 162.8h0M392.0 154.1h0M384.0 121.9h0M436.0 174.8h0M432.0 176.1h0M428.0 175.0h0M424.0 182.2h0M420.0 185.9h0M416.0 187.6h0M412.0 191.1h0M408.0 182.9h0M404.0 180.7h0M400.0 167.3h0M396.0 161.4h0M392.0 144.6h0M440.0 176.9h0M436.0 172.9h0M432.0 175.9h0M428.0 178.7h0M424.0 183.2h0M420.0 187.4h0M416.0 188.6h0M412.0 188.5h0M408.0 184.9h0M404.0 175.1h0M400.0 168.2h0M396.0 153.6h0M392.0 142.7h0M444.0 174.0h0M440.0 174.5h0M436.0 170.8h0M432.0 177.8h0M428.0 177.8h0M424.0 184.1h0M420.0 187.1h0M416.0 186.2h0M412.0 186.8h0M408.0 176.7h0M404.0 173.5h0M400.0 158.3h0M396.0 149.5h0M392.0 129.8h0M448.0 178.1h0M444.0 171.9h0M440.0 173.2h0M436.0 174.7h0M432.0 177.9h0M428.0 181.1h0M424.0 184.6h0M420.0 187.0h0M416.0 188.0h0M412.0 184.0h0M408.0 179.0h0M404.0 166.8h0M400.0 157.1h0M392.0 126.1h0M448.0 175.4h0M444.0 168.8h0M440.0 175.7h0M436.0 173.1h0M432.0 179.5h0M428.0 180.8h0M424.0 184.4h0M420.0 187.5h0M416.0 182.7h0M412.0 182.2h0M408.0 168.7h0M404.0 163.0h0M400.0 146.3h0M452.0 173.5h0M448.0 174.0h0M444.0 172.7h0M440.0 175.1h0M436.0 176.9h0M432.0 180.1h0M428.0 182.8h0M424.0 186.3h0M420.0 185.7h0M416.0 183.7h0M412.0 176.1h0M408.0 168.5h0M404.0 155.1h0M400.0 143.2h0M456.0 177.0h0M452.0 170.7h0M448.0 175.4h0M444.0 170.3h0M440.0 176.1h0M436.0 176.4h0M432.0 180.9h0M428.0 184.8h0M424.0 184.0h0M420.0 185.4h0M416.0 176.3h0M412.0 172.2h0M408.0 158.2h0M404.0 149.3h0M400.0 130.0h0M456.0 175.1h0M452.0 173.8h0M448.0 173.3h0M444.0 173.0h0M440.0 176.1h0M436.0 179.1h0M432.0 182.8h0M428.0 184.4h0M424.0 185.5h0M420.0 181.2h0M416.0 175.4h0M412.0 166.2h0M408.0 156.2h0M400.0 125.2h0M456.0 176.2h0M452.0 170.0h0M448.0 174.3h0M444.0 168.2h0M440.0 177.0h0M436.0 179.7h0M432.0 182.2h0M428.0 184.8h0M424.0 180.5h0M420.0 177.8h0M416.0 167.1h0M412.0 161.5h0M408.0 145.5h0M460.0 173.7h0M456.0 173.7h0M452.0 172.0h0M448.0 172.5h0M444.0 173.6h0M440.0 178.4h0M436.0 181.8h0M432.0 184.2h0M428.0 183.3h0M424.0 180.0h0M420.0 173.6h0M416.0 166.0h0M412.0 154.3h0M408.0 141.9h0M464.0 176.5h0M460.0 169.9h0M456.0 174.3h0M452.0 169.4h0M448.0 172.9h0M444.0 174.0h0M440.0 179.2h0M436.0 183.4h0M432.0 181.2h0M428.0 182.2h0M424.0 173.2h0M420.0 169.5h0M416.0 156.3h0M412.0 148.5h0M408.0 129.1h0M464.0 173.8h0M460.0 171.5h0M456.0 172.6h0M452.0 171.1h0M448.0 173.0h0M444.0 177.7h0M440.0 181.3h0M436.0 182.2h0M432.0 182.0h0M428.0 178.4h0M424.0 171.6h0M420.0 163.6h0M416.0 154.4h0M464.0 174.8h0M460.0 169.0h0M456.0 172.5h0M452.0 169.2h0M448.0 174.9h0M444.0 179.0h0M440.0 180.1h0M436.0 183.0h0M432.0 177.0h0M428.0 175.7h0M424.0 164.2h0M420.0 159.5h0M416.0 143.9h0M468.0 172.8h0M464.0 172.8h0M460.0 170.5h0M456.0 171.1h0M452.0 172.0h0M448.0 176.6h0M444.0 180.1h0M440.0 181.7h0M436.0 180.4h0M432.0 176.6h0M428.0 171.3h0M420.0 152.5h0M416.0 140.0h0M468.0 169.1h0M464.0 171.7h0M460.0 167.7h0M456.0 172.1h0M452.0 172.7h0M448.0 177.3h0M444.0 179.5h0M440.0 178.2h0M436.0 178.8h0M432.0 170.0h0M428.0 166.1h0M424.0 154.3h0M420.0 146.7h0M416.0 128.0h0M468.0 169.2h0M464.0 170.6h0M460.0 169.8h0M456.0 173.0h0M452.0 175.7h0M448.0 179.0h0M444.0 180.2h0M440.0 179.2h0M436.0 174.9h0M432.0 169.0h0M428.0 162.0h0M424.0 151.6h0M468.0 167.1h0M464.0 171.2h0M460.0 168.2h0M456.0 174.7h0M452.0 176.3h0M448.0 177.6h0M444.0 179.5h0M440.0 173.6h0M436.0 172.4h0M432.0 162.3h0M424.0 142.4h0M472.0 171.0h0M468.0 168.7h0M464.0 170.0h0M460.0 172.1h0M456.0 176.6h0M452.0 177.8h0M448.0 179.0h0M444.0 176.9h0M440.0 173.9h0M436.0 169.3h0M432.0 161.4h0M428.0 151.4h0M424.0 138.4h0M472.0 170.7h0M468.0 165.2h0M464.0 171.8h0M460.0 173.4h0M456.0 176.6h0M452.0 177.9h0M448.0 175.1h0M444.0 175.2h0M440.0 168.0h0M436.0 165.8h0M432.0 153.0h0M428.0 144.9h0M424.0 126.8h0M472.0 168.6h0M468.0 168.2h0M464.0 173.8h0M460.0 175.0h0M456.0 178.5h0M452.0 176.4h0M448.0 176.1h0M444.0 172.9h0M440.0 167.5h0M436.0 161.1h0M432.0 150.1h0M476.0 165.7h0M472.0 169.6h0M468.0 169.3h0M464.0 175.3h0M460.0 176.4h0M456.0 175.5h0M452.0 175.6h0M448.0 171.3h0M444.0 172.1h0M440.0 161.0h0M432.0 140.8h0M480.0 170.0h0M476.0 167.8h0M472.0 171.3h0M468.0 173.7h0M464.0 177.1h0M460.0 175.4h0M456.0 176.3h0M452.0 173.3h0M448.0 172.6h0M444.0 169.2h0M440.0 160.0h0M436.0 149.6h0M484.0 169.0h0M480.0 171.4h0M476.0 167.9h0M472.0 173.7h0M468.0 175.2h0M464.0 175.5h0M460.0 175.4h0M456.0 172.8h0M452.0 173.9h0M448.0 166.7h0M444.0 164.4h0M440.0 150.6h0M436.0 143.3h0M484.0 169.0h0M480.0 172.1h0M476.0 172.0h0M472.0 175.4h0M468.0 175.1h0M464.0 176.2h0M460.0 173.9h0M456.0 174.6h0M452.0 170.9h0M448.0 166.1h0M444.0 158.6h0M440.0 145.8h0M488.0 170.5h0M484.0 168.1h0M480.0 173.6h0M472.0 174.6h0M468.0 175.5h0M464.0 173.8h0M460.0 174.8h0M456.0 169.9h0M452.0 170.0h0M448.0 158.2h0M440.0 139.3h0M488.0 171.7h0M484.0 171.3h0M480.0 173.2h0M476.0 172.6h0M472.0 175.3h0M468.0 174.6h0M464.0 175.0h0M460.0 172.1h0M456.0 171.0h0M452.0 165.8h0M448.0 154.9h0M444.0 147.6h0M492.0 167.8h0M488.0 172.0h0M484.0 168.6h0M480.0 172.0h0M476.0 172.6h0M472.0 173.3h0M468.0 174.6h0M464.0 171.7h0M460.0 172.4h0M456.0 163.6h0M452.0 160.5h0M448.0 148.1h0M496.0 173.8h0M492.0 170.4h0M488.0 170.0h0M484.0 169.5h0M480.0 171.4h0M476.0 173.5h0M472.0 174.4h0M468.0 173.2h0M464.0 173.7h0M460.0 169.4h0M456.0 160.0h0M452.0 155.7h0M496.0 174.1h0M492.0 167.5h0M488.0 168.8h0M484.0 168.4h0M480.0 171.3h0M476.0 173.5h0M472.0 172.7h0M468.0 173.5h0M464.0 167.2h0M460.0 167.2h0M456.0 154.9h0M504.0 177.5h0M500.0 173.1h0M496.0 171.6h0M492.0 167.5h0M488.0 167.0h0M484.0 169.6h0M480.0 172.9h0M476.0 174.0h0M472.0 174.4h0M468.0 171.1h0M464.0 164.3h0M460.0 162.5h0M504.0 177.8h0M500.0 170.3h0M496.0 169.7h0M492.0 165.6h0M488.0 168.4h0M484.0 170.5h0M480.0 172.2h0M476.0 173.6h0M472.0 168.7h0M468.0 170.1h0M464.0 160.1h0M508.0 177.7h0M504.0 174.2h0M500.0 169.5h0M496.0 167.8h0M492.0 168.1h0M488.0 170.4h0M484.0 172.5h0M480.0 174.2h0M476.0 172.7h0M472.0 167.1h0M468.0 166.6h0M512.0 180.6h0M508.0 173.0h0M504.0 170.7h0M500.0 166.1h0M496.0 167.3h0M492.0 170.0h0M488.0 170.8h0M484.0 172.5h0M480.0 168.5h0M476.0 171.0h0M472.0 163.5h0M468.0 170.0h0M464.0 159.3h0M512.0 176.6h0M508.0 170.2h0M504.0 168.1h0M500.0 167.0h0M496.0 169.9h0M492.0 172.7h0M488.0 172.0h0M484.0 171.6h0M480.0 167.4h0M476.0 168.2h0M472.0 168.5h0M468.0 163.5h0M512.0 171.8h0M508.0 166.4h0M504.0 165.7h0M500.0 166.8h0M496.0 168.3h0M492.0 171.7h0M488.0 166.6h0M484.0 170.0h0M480.0 164.5h0M476.0 171.1h0M472.0 163.2h0M512.0 168.5h0M508.0 165.8h0M504.0 166.2h0M500.0 168.8h0M496.0 168.9h0M492.0 167.8h0M488.0 165.6h0M484.0 168.3h0M480.0 169.3h0M476.0 167.5h0M520.0 171.5h0M516.0 165.7h0M512.0 163.4h0M508.0 164.6h0M504.0 164.0h0M500.0 166.4h0M496.0 162.6h0M492.0 166.3h0M488.0 163.5h0M484.0 171.1h0M480.0 165.6h0M524.0 170.9h0M520.0 166.8h0M516.0 162.2h0M512.0 162.4h0M508.0 163.8h0M504.0 162.7h0M500.0 162.6h0M496.0 161.8h0M492.0 165.4h0M488.0 167.9h0M484.0 169.9h0M480.0 168.1h0M524.0 164.7h0M520.0 159.1h0M516.0 159.6h0M512.0 158.3h0M508.0 159.7h0M504.0 157.2h0M500.0 161.0h0M496.0 160.2h0M492.0 168.5h0M488.0 165.9h0M484.0 170.9h0M528.0 164.2h0M524.0 156.8h0M520.0 156.8h0M516.0 157.1h0M512.0 156.0h0M508.0 155.8h0M504.0 156.1h0M500.0 160.7h0M496.0 164.7h0M492.0 169.0h0M488.0 169.2h0M484.0 166.6h0M528.0 154.9h0M524.0 152.5h0M520.0 151.4h0M516.0 151.7h0M512.0 149.9h0M508.0 153.4h0M504.0 154.8h0M500.0 163.5h0M496.0 164.6h0M492.0 171.3h0M488.0 164.3h0M532.0 153.8h0M528.0 151.8h0M524.0 148.9h0M520.0 147.6h0M516.0 147.6h0M512.0 148.9h0M508.0 153.7h0M504.0 159.6h0M500.0 165.9h0M496.0 168.4h0M492.0 168.4h0M536.0 151.8h0M532.0 147.0h0M528.0 144.3h0M524.0 142.6h0M520.0 141.6h0M516.0 144.4h0M512.0 148.0h0M508.0 156.8h0M504.0 161.1h0M500.0 169.0h0M496.0 164.9h0M536.0 146.6h0M532.0 141.4h0M528.0 138.8h0M524.0 137.6h0M520.0 140.2h0M516.0 145.1h0M512.0 152.7h0M508.0 161.0h0M504.0 165.7h0M500.0 167.5h0M496.0 167.0h0M536.0 137.4h0M532.0 132.3h0M528.0 132.3h0M524.0 134.3h0M520.0 139.0h0M516.0 149.5h0M512.0 155.5h0M508.0 164.1h0M504.0 163.7h0M500.0 170.1h0M544.0 140.2h0M540.0 134.5h0M536.0 130.1h0M532.0 126.6h0M528.0 130.1h0M524.0 135.4h0M520.0 144.7h0M516.0 153.8h0M512.0 160.5h0M508.0 164.5h0M504.0 167.9h0M544.0 130.3h0M540.0 123.6h0M536.0 122.6h0M532.0 123.2h0M528.0 129.0h0M524.0 139.7h0M520.0 148.6h0M516.0 157.5h0M512.0 160.2h0M508.0 168.2h0M548.0 128.0h0M544.0 121.9h0M540.0 118.2h0M536.0 119.8h0M532.0 124.0h0M528.0 135.1h0M524.0 145.7h0M520.0 153.6h0M516.0 159.9h0M512.0 165.2h0M508.0 166.2h0M552.0 123.5h0M548.0 114.6h0M544.0 113.9h0M540.0 111.8h0M536.0 117.9h0M532.0 129.6h0M528.0 140.1h0M524.0 150.9h0M520.0 155.0h0M516.0 163.8h0M512.0 162.5h0M552.0 113.6h0M548.0 109.0h0M544.0 108.9h0M540.0 111.7h0M536.0 124.7h0M532.0 136.3h0M528.0 146.2h0M524.0 153.5h0M520.0 160.5h0M516.0 163.4h0M552.0 104.5h0M548.0 100.3h0M544.0 106.0h0M540.0 118.3h0M536.0 131.3h0M532.0 141.5h0M528.0 148.9h0M524.0 158.0h0M520.0 159.4h0M556.0 100.0h0M552.0 97.4h0M548.0 98.9h0M544.0 113.8h0M540.0 126.4h0M536.0 137.9h0M532.0 146.1h0M528.0 154.4h0M524.0 159.2h0M520.0 164.7h0M560.0 99.7h0M556.0 87.7h0M552.0 93.3h0M548.0 106.1h0M544.0 121.8h0M540.0 132.7h0M536.0 141.8h0M532.0 152.0h0M528.0 154.9h0M524.0 163.4h0M564.0 110.8h0M560.0 88.3h0M556.0 83.6h0M552.0 102.5h0M548.0 116.3h0M544.0 129.2h0M540.0 138.3h0M536.0 148.3h0M532.0 153.6h0M528.0 160.3h0M568.0 124.6h0M564.0 100.0h0M560.0 81.7h0M556.0 93.6h0M552.0 112.1h0M548.0 123.2h0M544.0 134.8h0M540.0 144.1h0M536.0 150.3h0M532.0 158.2h0M528.0 158.6h0M568.0 114.7h0M564.0 94.1h0M560.0 93.0h0M556.0 104.5h0M552.0 120.3h0M548.0 130.5h0M544.0 141.8h0M540.0 147.8h0M536.0 155.9h0M572.0 125.1h0M568.0 108.9h0M564.0 101.6h0M560.0 104.1h0M556.0 113.1h0M552.0 127.4h0M548.0 137.2h0M544.0 144.9h0M540.0 153.6h0M536.0 155.4h0M576.0 138.0h0M572.0 119.8h0M568.0 118.8h0M564.0 115.2h0M560.0 114.0h0M556.0 121.7h0M552.0 135.0h0M548.0 141.9h0M544.0 151.0h0M540.0 154.3h0M536.0 160.7h0M576.0 132.7h0M572.0 127.4h0M568.0 126.8h0M564.0 122.7h0M560.0 122.6h0M556.0 129.4h0M552.0 139.6h0M548.0 148.1h0M544.0 152.5h0M540.0 159.4h0M584.0 159.3h0M580.0 142.3h0M576.0 141.8h0M572.0 137.2h0M568.0 136.2h0M564.0 132.9h0M560.0 131.2h0M556.0 135.4h0M552.0 146.7h0M548.0 150.3h0M544.0 158.0h0M584.0 153.6h0M580.0 150.7h0M576.0 147.4h0M572.0 144.1h0M568.0 142.5h0M564.0 140.3h0M560.0 137.2h0M556.0 142.3h0M552.0 148.6h0M548.0 156.1h0M588.0 162.5h0M584.0 162.2h0M580.0 157.3h0M576.0 155.8h0M572.0 151.9h0M568.0 150.9h0M564.0 147.0h0M560.0 144.9h0M556.0 145.6h0M552.0 154.4h0M548.0 155.7h0M588.0 170.7h0M584.0 166.4h0M580.0 164.1h0M576.0 159.4h0M572.0 158.1h0M568.0 155.1h0M564.0 153.9h0M560.0 148.2h0M556.0 151.7h0M552.0 154.5h0M592.0 180.2h0M588.0 175.5h0M584.0 173.5h0M580.0 168.7h0M576.0 166.8h0M572.0 163.7h0M568.0 162.2h0M564.0 157.4h0M560.0 155.0h0M596.0 188.6h0M592.0 183.6h0M588.0 181.1h0M584.0 174.9h0M580.0 172.3h0M576.0 169.3h0M572.0 168.9h0M568.0 164.2h0M564.0 163.5h0M560.0 155.4h0M596.0 192.5h0M592.0 189.6h0M588.0 183.7h0M584.0 180.5h0M580.0 176.8h0M576.0 176.0h0M572.0 172.4h0M568.0 170.3h0M564.0 164.1h0M560.0 161.2h0M600.0 199.3h0M596.0 197.4h0M592.0 189.6h0M588.0 184.8h0M584.0 180.9h0M580.0 180.5h0M576.0 177.2h0M572.0 177.0h0M564.0 168.8h0M604.0 207.7h0M600.0 204.6h0M596.0 198.3h0M592.0 192.6h0M588.0 185.6h0M584.0 185.8h0M580.0 184.3h0M576.0 182.6h0M572.0 178.0h0M608.0 213.4h0M604.0 211.9h0M600.0 202.9h0M596.0 196.7h0M592.0 191.5h0M588.0 187.2h0M584.0 186.9h0M580.0 186.8h0M576.0 182.5h0M572.0 182.9h0M608.0 217.4h0M604.0 210.8h0M600.0 204.1h0M596.0 195.8h0M592.0 193.7h0M588.0 191.0h0M584.0 191.4h0M580.0 189.4h0M576.0 186.2h0M612.0 223.6h0M608.0 214.5h0M604.0 208.2h0M600.0 201.5h0M596.0 195.5h0M592.0 194.2h0M588.0 191.7h0M584.0 190.9h0M580.0 191.5h0M612.0 220.9h0M608.0 213.9h0M604.0 205.7h0M600.0 201.4h0M596.0 197.1h0M592.0 195.8h0M588.0 194.0h0M584.0 194.0h0M616.0 223.8h0M612.0 218.8h0M608.0 209.9h0M604.0 203.3h0M600.0 200.4h0M596.0 195.1h0M592.0 195.3h0M588.0 195.3h0M620.0 228.5h0M616.0 223.1h0M612.0 214.9h0M608.0 208.1h0M604.0 203.5h0M600.0 199.4h0M596.0 196.8h0M592.0 196.8h0M624.0 230.6h0M620.0 225.9h0M616.0 217.6h0M612.0 211.0h0M608.0 205.2h0M604.0 200.0h0M600.0 197.6h0M592.0 193.2h0M628.0 233.1h0M624.0 229.2h0M620.0 221.5h0M616.0 215.8h0M612.0 207.9h0M608.0 203.6h0M604.0 199.1h0M600.0 197.0h0M596.0 194.7h0M592.0 194.1h0M628.0 231.0h0M624.0 223.7h0M620.0 217.5h0M616.0 210.0h0M612.0 203.5h0M608.0 199.5h0M604.0 195.6h0M600.0 193.7h0M632.0 234.9h0M628.0 226.3h0M624.0 221.2h0M620.0 211.8h0M616.0 207.2h0M612.0 200.6h0M608.0 197.7h0M604.0 193.6h0M636.0 236.1h0M632.0 229.2h0M628.0 222.9h0M624.0 214.8h0M620.0 207.1h0M616.0 202.2h0M608.0 194.7h0M640.0 240.2h0M636.0 231.0h0M632.0 226.6h0M628.0 217.4h0M624.0 211.2h0M620.0 202.1h0M616.0 198.2h0M612.0 195.1h0M604.0 189.1h0M640.0 234.6h0M636.0 227.5h0M632.0 220.4h0M628.0 211.8h0M624.0 205.2h0M620.0 197.3h0M616.0 195.9h0M608.0 188.4h0M640.0 232.2h0M636.0 222.0h0M632.0 217.2h0M628.0 206.9h0M624.0 201.0h0M620.0 195.3h0M616.0 192.3h0M644.0 234.0h0M640.0 226.1h0M636.0 217.5h0M632.0 210.4h0M628.0 200.8h0M624.0 197.6h0M616.0 189.5h0M644.0 228.2h0M640.0 223.0h0M636.0 211.6h0M632.0 205.8h0M628.0 197.9h0M620.0 188.7h0M612.0 184.7h0M644.0 224.0h0M640.0 216.4h0M636.0 205.7h0M632.0 201.0h0M628.0 191.5h0M624.0 190.0h0M644.0 218.4h0M640.0 211.7h0M636.0 201.2h0M632.0 195.5h0M628.0 189.7h0M648.0 223.1h0M644.0 213.2h0M640.0 206.3h0M636.0 194.9h0M632.0 192.0h0M624.0 184.5h0M648.0 218.4h0M644.0 207.9h0M640.0 200.7h0M636.0 191.9h0M652.0 218.7h0M648.0 212.8h0M644.0 201.6h0M640.0 196.7h0M632.0 186.0h0M652.0 214.3h0M648.0 207.8h0M644.0 198.0h0M640.0 192.9h0M656.0 219.6h0M652.0 208.1h0M648.0 202.0h0M644.0 192.9h0M640.0 189.1h0M660.0 222.0h0M656.0 214.9h0M652.0 202.8h0M648.0 197.2h0M644.0 189.9h0M664.0 226.8h0M656.0 207.7h0M652.0 196.2h0M648.0 192.4h0M644.0 185.0h0M640.0 184.3h0M660.0 209.6h0M656.0 202.1h0M652.0 192.0h0M648.0 189.9h0M664.0 214.7h0M660.0 203.3h0M656.0 196.2h0M648.0 186.7h0M668.0 218.5h0M664.0 208.9h0M660.0 197.8h0M652.0 186.3h0M648.0 183.6h0M672.0 224.9h0M668.0 212.2h0M664.0 202.7h0M656.0 188.8h0M652.0 181.4h0M676.0 229.4h0M672.0 220.6h0M668.0 206.5h0M664.0 197.0h0M660.0 188.7h0M656.0 185.8h0M672.0 213.2h0M668.0 200.9h0M664.0 191.8h0M660.0 184.0h0M656.0 183.7h0M676.0 217.7h0M672.0 207.8h0M668.0 195.2h0M660.0 183.5h0M656.0 180.0h0M680.0 223.7h0M676.0 211.5h0M672.0 202.3h0M664.0 185.7h0M660.0 178.4h0M680.0 219.7h0M676.0 207.0h0M672.0 197.8h0M668.0 188.7h0M664.0 181.7h0M680.0 213.2h0M672.0 194.4h0M668.0 183.8h0M664.0 178.9h0M684.0 217.7h0M680.0 208.3h0M676.0 198.3h0M668.0 181.4h0M664.0 173.8h0M684.0 210.9h0M672.0 185.7h0M668.0 175.5h0M684.0 207.3h0M672.0 181.6h0M672.0 177.3h0M684.0 197.4h0M676.0 179.5h0M672.0 173.7h0M680.0 184.1h0M676.0 175.1h0M680.0 176.7h0M684.0 179.1h0M688.0 183.7h0M684.0 175.6h0M692.0 182.7h0M696.0 185.0h0"/>
<path class="s8 dash" d="M136.0 30.0L136.0 290.0"/>
<text class="th" x="141" y="284">20</text>
<path class="s8 dash" d="M168.0 30.0L168.0 290.0"/>
<text class="th" x="173" y="284">28</text>
<path class="s8 dash" d="M256.0 30.0L256.0 290.0"/>
<text class="th" x="261" y="284">50</text>
<path class="s8 dash" d="M384.0 30.0L384.0 290.0"/>
<text class="th" x="389" y="284">82</text>
<path class="s8 dash" d="M560.0 30.0L560.0 290.0"/>
<text class="th" x="565" y="284">126</text>
</svg>
<figcaption>What the liquid drop misses. Each dot is one measured nuclide, plotted by how much more tightly it is bound than the fitted formula says. The scattered high points at far left are light nuclei far from stability, where the formula is poor. The cusps at 28, 50, 82 and 126 neutrons are closed shells. Sn-132 (<em>Z</em> = 50, <em>N</em> = 82) is 13 MeV more bound than a drop of the same size.</figcaption>
</figure>

The **magic numbers** 2, 8, 20, 28, 50, 82 and 126 mark filled shells, as noble gases do for atoms. A harmonic oscillator or a square well reproduces 2, 8 and 20 but fails after that. Goeppert Mayer and Jensen fixed it in 1949 by adding a strong spin-orbit coupling, $-\lambda\,\mathbf{L}\cdot\mathbf{S}$, which pulls the higher-$j$ member of each pair down far enough to join the shell below. The $1f_{7/2}$ level, with $2j + 1 = 8$ states, drops into the gap above 20 and makes 28; $1g_{9/2}$ makes 50 in the same way.

The model predicts ground-state spins with no arithmetic beyond counting. In oxygen-17 eight neutrons fill the first shells and the ninth sits in $1d_{5/2}$, so the spin and parity should be $5/2^+$, as observed. It works best near closed shells. Between them, nucleons act collectively and the nucleus deforms into an ellipsoid with rotational bands, $E_J = \hbar^2 J(J+1)/2\mathcal{I}$.

Magic numbers are not universal. They weaken or move in very neutron-rich nuclei: the $N = 20$ and $N = 28$ gaps disappear near ${}^{32}\text{Mg}$ and ${}^{42}\text{Si}$, while a new one appears at $N = 16$ in oxygen-24. Mapping that change is a main goal of rare-isotope facilities such as FRIB, RIBF and FAIR. At the other end, elements up to 118 have been made, and shell closures predicted around $Z = 114$ to 126 and $N = 184$ account for the long lifetimes (seconds rather than microseconds) of the heaviest isotopes known. No element beyond 118 had been confirmed as of December 2026.

## Radioactive decay

A nucleus has no memory: the probability of decaying in the next second is a constant $\lambda$. It follows that

$$N(t) = N_0 e^{-\lambda t}, \qquad t_{1/2} = \frac{\ln 2}{\lambda}, \qquad \mathcal{A} = \lambda N.$$

Activity $\mathcal{A}$ is in becquerels, decays per second. A gram of radium-226 ($t_{1/2} = 1600$ yr) has $2.66\times10^{21}$ atoms and an activity of $3.7\times10^{10}$ Bq, which was the original definition of the curie. A person carries about 140 g of potassium, of which 0.0117% is potassium-40 ($t_{1/2} = 1.25$ Gyr), so everyone has an internal activity of about 4,400 Bq from that isotope alone.

### Decay types

| Mode | Change | Energy release $Q$ (atomic masses) | Notes |
|---|---|---|---|
| $\alpha$ | $Z-2$, $A-4$ | $M_P - M_D - M_{\text{He}}$ | 4 to 9 MeV, sharp line energies |
| $\beta^-$ | $n \to p\,e^-\bar\nu_e$, $Z+1$ | $M_P - M_D$ | Continuous spectrum up to $Q$ |
| $\beta^+$ | $p \to n\,e^+\nu_e$, $Z-1$ | $M_P - M_D - 2m_e$ | Needs at least 1.022 MeV of mass difference |
| Electron capture | $p\,e^- \to n\,\nu_e$, $Z-1$ | $M_P - M_D$ (less electron binding) | Competes with $\beta^+$; the only option below 1.022 MeV |
| $\gamma$, internal conversion | none | level spacing | Follows most $\alpha$ and $\beta$ decays |
| Spontaneous fission | splits | about 200 MeV | Important above $Z \approx 96$ |
| Proton, neutron, cluster | $p$, $n$, ${}^{14}\text{C}$... | | Near the drip lines, or very rare |

Beta spectra are continuous because three bodies share the energy, which is how Pauli came to propose the neutrino in 1930. Just below the endpoint, the shape of the spectrum depends on the neutrino mass. The KATRIN experiment uses tritium ($Q = 18.6$ keV) to set the best direct limit, $m_\nu < 0.45$ eV at 90% confidence (2025).

One gamma transition stands apart. The first excited state of thorium-229 lies only 8.4 eV above the ground state, within reach of a vacuum-ultraviolet laser. Two groups, in Vienna and Beijing, reported the first working nuclear clocks based on it in October 2026.

### Alpha decay is tunnelling

Alpha half-lives span more than 24 orders of magnitude while the energies vary by a factor of about two.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 354" role="img" aria-label="Alpha-decay half-life against decay energy for five elements: each falls on a smooth steep curve spanning 24 orders of magnitude">
<path class="grid" d="M60.0 293.5L620.0 293.5"/>
<text class="t2" x="53" y="297.53" text-anchor="end">10⁻⁶</text>
<path class="grid" d="M60.0 244.1L620.0 244.1"/>
<text class="t2" x="53" y="248.12" text-anchor="end">10⁰</text>
<path class="grid" d="M60.0 194.7L620.0 194.7"/>
<text class="t2" x="53" y="198.71" text-anchor="end">10⁶</text>
<path class="grid" d="M60.0 145.3L620.0 145.3"/>
<text class="t2" x="53" y="149.29" text-anchor="end">10¹²</text>
<path class="grid" d="M60.0 95.9L620.0 95.9"/>
<text class="t2" x="53" y="99.882" text-anchor="end">10¹⁸</text>
<path class="grid" d="M60.0 46.5L620.0 46.5"/>
<text class="t2" x="53" y="50.471" text-anchor="end">10²⁴</text>
<path class="grid" d="M60.0 30.0L60.0 310.0"/>
<text class="t2" x="60" y="328" text-anchor="middle">4</text>
<path class="grid" d="M161.8 30.0L161.8 310.0"/>
<text class="t2" x="161.82" y="328" text-anchor="middle">5</text>
<path class="grid" d="M263.6 30.0L263.6 310.0"/>
<text class="t2" x="263.64" y="328" text-anchor="middle">6</text>
<path class="grid" d="M365.5 30.0L365.5 310.0"/>
<text class="t2" x="365.45" y="328" text-anchor="middle">7</text>
<path class="grid" d="M467.3 30.0L467.3 310.0"/>
<text class="t2" x="467.27" y="328" text-anchor="middle">8</text>
<path class="grid" d="M569.1 30.0L569.1 310.0"/>
<text class="t2" x="569.09" y="328" text-anchor="middle">9</text>
<path class="axis" d="M60.0 310.0L620.0 310.0"/>
<text class="t2" x="340" y="348" text-anchor="middle">alpha decay energy Q (MeV)</text>
<text class="t2" x="20" y="18">half-life (s)</text>
<path class="s1" d="M275.3 225.4L355.9 251.0L450.3 275.3L564.4 297.9"/>
<path class="f1" d="M272.1 225.4a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M352.7 251.0a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M447.1 275.3a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M561.2 297.9a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0"/>
<text class="th" x="262.32" y="230.43" text-anchor="middle">Po</text>
<path class="s2" d="M221.9 198.7L304.8 229.7L392.2 256.2L487.4 281.5L590.3 298.4"/>
<path class="f2" d="M218.7 198.7a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M301.6 229.7a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M389.0 256.2a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M484.2 281.5a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M587.1 298.4a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0"/>
<text class="th" x="208.93" y="203.67" text-anchor="middle">Rn</text>
<path class="s3" d="M68.3 98.8L138.4 142.2L214.8 180.0L309.7 217.2L395.9 244.0L480.8 265.9L566.4 285.2"/>
<path class="f3" d="M65.1 98.8a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M135.2 142.2a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M211.6 180.0a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M306.5 217.2a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M392.7 244.0a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M477.6 265.9a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M563.2 285.2a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0"/>
<text class="th" x="68.309" y="118.8" text-anchor="middle">Th</text>
<path class="s4" d="M87.5 102.9L118.3 121.7L147.3 138.0L203.9 167.2L262.9 192.7L345.0 221.5L436.8 248.8L531.2 272.1L618.1 288.0"/>
<path class="f4" d="M84.3 102.9a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M115.1 121.7a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M144.1 138.0a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M200.7 167.2a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M259.7 192.7a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M341.8 221.5a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M433.6 248.8a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M528.0 272.1a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M614.9 288.0a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0"/>
<text class="th" x="80.477" y="94.893" text-anchor="middle">U</text>
<path class="s5" d="M178.3 136.4L210.2 152.1L253.6 172.0L285.6 185.3L304.1 191.3L331.9 200.4L372.3 216.5L402.7 225.3"/>
<path class="f5" d="M175.1 136.4a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M207.0 152.1a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M250.4 172.0a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M282.4 185.3a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M300.9 191.3a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M328.7 200.4a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M369.1 216.5a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M399.5 225.3a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0"/>
<text class="th" x="171.29" y="128.41" text-anchor="middle">Cm</text>
<text class="t2" x="99.491" y="102.88">U-238: 4.5 billion years</text>
<text class="t2" x="554" y="307.65" text-anchor="end">Po-212: 0.3 μs</text>
</svg>
<figcaption>Partial alpha half-lives of even-even nuclei with <em>N</em> ≥ 128 (NUBASE2020 and AME2020). A factor of two in energy changes the half-life by more than 10²³, because the escape is quantum tunnelling and the rate is exponential in the inverse square root of <em>Q</em>. Each element has its own curve because the barrier height grows with <em>Z</em>.</figcaption>
</figure>

Gamow, and independently Gurney and Condon, explained this in 1928. Inside the nucleus the alpha particle is bound by the strong force; outside it feels a Coulomb barrier of about 28 MeV, far above its energy of 4 to 9 MeV. The rate is the frequency of hits on the wall times the probability of tunnelling, $e^{-2G}$, with

$$G = \frac{1}{\hbar}\int_R^{b}\sqrt{2\mu\left(V(r) - Q\right)}\,dr, \qquad V(r) = \frac{2(Z-2)e^2}{4\pi\varepsilon_0 r}, \qquad V(b) = Q.$$

**Worked example.** Take $R = 1.2\,(A_D^{1/3} + 4^{1/3})$ fm and assume the alpha particle is already formed inside.

| Nuclide | $Q$ (MeV) | $G$ | Predicted $t_{1/2}$ | Measured |
|---|---|---|---|---|
| ²³⁸U | 4.27 | 44.0 | $1.5\times10^{17}$ s | $1.4\times10^{17}$ s |
| ²²²Rn | 5.59 | 30.4 | $2.0\times10^5$ s | $3.3\times10^5$ s |
| ²¹²Po | 8.95 | 16.1 | $6\times10^{-8}$ s | $2.9\times10^{-7}$ s |

A model with one parameter covers 24 decades to within a factor of about five. The near-perfect uranium value is partly luck, since a change of a few percent in $R$ moves the answer by an order of magnitude. The [WKB method](../quantum-mechanics/formalism.html) is where the integral comes from.

### Chains and equilibrium

If a parent (rate $\lambda_1$) feeds a radioactive daughter ($\lambda_2$), the daughter's population is

$$N_2(t) = N_1(0)\,\frac{\lambda_1}{\lambda_2 - \lambda_1}\left(e^{-\lambda_1 t} - e^{-\lambda_2 t}\right).$$

When the parent lives much longer, activities equalise ($\lambda_1 N_1 = \lambda_2 N_2$, **secular equilibrium**). That is why uranium ore contains radium and radon in fixed proportion.

**Worked example: the technetium generator.** Hospitals receive molybdenum-99 (65.9 h) and wash off the technetium-99m (6.01 h) it produces. The daughter activity peaks at

$$t = \frac{\ln(\lambda_2/\lambda_1)}{\lambda_2 - \lambda_1} = 22.8\ \text{h},$$

which fits a daily hospital schedule.

Dating uses the same exponentials. Carbon-14 (5,700 yr) works back to about 50,000 years, after which less than 0.3% is left; it must be calibrated against tree rings because the atmospheric fraction has varied. Uranium-lead dating of zircon has two independent clocks, ²³⁵U (704 Myr) and ²³⁸U (4.46 Gyr), so a disturbed sample reveals itself by disagreement between them.

## Reactions and cross-sections

A cross-section $\sigma$ is an effective target area. A beam crossing a thickness $x$ of material with number density $n$ is attenuated as $e^{-n\sigma x}$, and the reaction rate per unit volume is $n\sigma\phi$ for flux $\phi$. The unit is the barn, $10^{-28}$ m².

Slow neutrons have large cross-sections because no Coulomb barrier keeps them out. Away from resonances, neutron absorption follows $\sigma \propto 1/v$: the longer the neutron spends near the nucleus, the more likely it is caught. At thermal energy (0.0253 eV) the values range from 0.33 b for hydrogen capture to 585 b for fission of ²³⁵U and about 2.6 million b for capture on xenon-135, far larger than any geometric area because the neutron's wavelength (0.18 nm) sets the scale.

Charged projectiles must tunnel, so their cross-sections fall exponentially at low energy. The standard form separates the known factors from the nuclear physics:

$$\sigma(E) = \frac{S(E)}{E}\,e^{-\sqrt{E_G/E}}, \qquad E_G = 2\mu c^2(\pi\alpha Z_1 Z_2)^2.$$

## Fission

Splitting a heavy nucleus moves it up the binding curve by almost 1 MeV per nucleon, so $A \approx 235$ gives about 200 MeV. For one common split,

$$n + {}^{235}\text{U} \to {}^{141}\text{Ba} + {}^{92}\text{Kr} + 3n,$$

the measured masses give 173.3 MeV immediately. The rest arrives later, as the neutron-rich fragments beta decay.

| Where the energy goes (²³⁵U, thermal) | MeV |
|---|---|
| Kinetic energy of fragments | 169 |
| Prompt neutrons | 5 |
| Prompt gamma rays | 7 |
| Beta particles from fragments | 6.5 |
| Delayed gamma rays | 6 |
| Antineutrinos (lost) | 9 |
| **Total** | **about 202** |

The delayed share cannot be switched off. Right after shutdown a reactor still produces about 6.5% of its former power, and about 1% a few hours later. A 3,000 MW (thermal) core therefore needs tens of megawatts of cooling after the chain reaction has stopped. Loss of that cooling is what damaged the cores at Three Mile Island and Fukushima.

### Why uranium-235 and not uranium-238

Stretching a drop raises its surface energy and lowers its Coulomb energy. For large $Z^2/A$ the barrier that remains is only about 6 MeV. Capturing a neutron supplies the neutron separation energy of the compound nucleus:

| Reaction | Energy supplied | Barrier | Result |
|---|---|---|---|
| $n + {}^{235}\text{U} \to {}^{236}\text{U}^*$ | 6.55 MeV | about 6 MeV | Fissions with neutrons of any energy |
| $n + {}^{238}\text{U} \to {}^{239}\text{U}^*$ | 4.81 MeV | about 6 MeV | Needs a fast neutron, above about 1 MeV |

The 1.7 MeV difference is mostly pairing: ²³⁵U gains a pair, ²³⁸U does not. Nuclides with odd neutron number (²³³U, ²³⁵U, ²³⁹Pu, ²⁴¹Pu) are **fissile** for this reason.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 334" role="img" aria-label="Fission fragment mass yields for thermal fission of uranium-235 and plutonium-239: two peaks near mass 95 and 139 with a deep valley at symmetric division">
<path class="grid" d="M60.0 290.0L660.0 290.0"/>
<text class="t2" x="53" y="294" text-anchor="end">0.001</text>
<path class="grid" d="M60.0 226.2L660.0 226.2"/>
<text class="t2" x="53" y="230.25" text-anchor="end">0.01</text>
<path class="grid" d="M60.0 162.5L660.0 162.5"/>
<text class="t2" x="53" y="166.5" text-anchor="end">0.1</text>
<path class="grid" d="M60.0 98.8L660.0 98.8"/>
<text class="t2" x="53" y="102.75" text-anchor="end">1</text>
<path class="grid" d="M60.0 35.0L660.0 35.0"/>
<text class="t2" x="53" y="39" text-anchor="end">10</text>
<path class="grid" d="M60.0 35.0L60.0 290.0"/>
<text class="t2" x="60" y="308" text-anchor="middle">70</text>
<path class="grid" d="M123.2 35.0L123.2 290.0"/>
<text class="t2" x="123.16" y="308" text-anchor="middle">80</text>
<path class="grid" d="M186.3 35.0L186.3 290.0"/>
<text class="t2" x="186.32" y="308" text-anchor="middle">90</text>
<path class="grid" d="M249.5 35.0L249.5 290.0"/>
<text class="t2" x="249.47" y="308" text-anchor="middle">100</text>
<path class="grid" d="M312.6 35.0L312.6 290.0"/>
<text class="t2" x="312.63" y="308" text-anchor="middle">110</text>
<path class="grid" d="M375.8 35.0L375.8 290.0"/>
<text class="t2" x="375.79" y="308" text-anchor="middle">120</text>
<path class="grid" d="M438.9 35.0L438.9 290.0"/>
<text class="t2" x="438.95" y="308" text-anchor="middle">130</text>
<path class="grid" d="M502.1 35.0L502.1 290.0"/>
<text class="t2" x="502.11" y="308" text-anchor="middle">140</text>
<path class="grid" d="M565.3 35.0L565.3 290.0"/>
<text class="t2" x="565.26" y="308" text-anchor="middle">150</text>
<path class="grid" d="M628.4 35.0L628.4 290.0"/>
<text class="t2" x="628.42" y="308" text-anchor="middle">160</text>
<path class="axis" d="M60.0 290.0L660.0 290.0"/>
<text class="t2" x="360" y="328" text-anchor="middle">fragment mass number A</text>
<text class="t2" x="20" y="23">yield (% of fissions)</text>
<path class="s1" d="M97.9 246.7L104.2 230.8L110.5 206.4L116.8 182.4L123.2 155.8L129.5 143.6L135.8 129.6L142.1 115.0L148.4 98.8L154.7 90.9L161.1 80.1L167.4 73.0L173.7 64.1L180.0 55.5L186.3 50.0L192.6 49.7L198.9 49.2L205.3 47.6L211.6 46.9L217.9 46.7L224.2 47.8L230.5 49.4L236.8 50.2L243.2 48.4L249.5 48.0L255.8 53.3L262.1 58.5L268.4 67.4L274.7 81.4L281.1 100.3L287.4 123.4L293.7 153.3L300.0 177.9L306.3 196.9L312.6 200.7L318.9 207.5L325.3 221.6L331.6 213.3L337.9 219.2L344.2 222.7L350.5 213.2L356.8 220.5L363.2 217.8L369.5 217.3L375.8 215.8L382.1 219.8L388.4 209.9L394.7 214.9L401.1 194.4L407.4 199.8L413.7 176.9L420.0 157.4L426.3 129.4L432.6 108.4L438.9 82.8L445.3 69.5L451.6 58.4L457.9 46.5L464.2 42.0L470.5 46.3L476.8 47.7L483.2 48.1L489.5 45.9L495.8 47.4L502.1 47.7L508.4 49.8L514.7 49.9L521.1 49.3L527.4 51.7L533.7 60.7L540.0 68.4L546.3 76.5L552.6 84.7L558.9 97.3L565.3 110.6L571.6 122.7L577.9 136.8L584.2 151.7L590.5 172.5L596.8 195.1L603.2 218.3L609.5 237.9L615.8 271.7L622.1 288.4"/>
<text class="th" x="363.16" y="235.35" text-anchor="middle">U-235</text>
<path class="s2" d="M91.6 276.6L97.9 254.5L104.2 233.5L110.5 196.7L116.8 179.0L123.2 162.4L129.5 146.7L135.8 139.1L142.1 133.8L148.4 119.6L154.7 113.2L161.1 106.0L167.4 100.0L173.7 91.6L180.0 83.9L186.3 79.1L192.6 74.0L198.9 68.3L205.3 61.3L211.6 57.9L217.9 54.4L224.2 54.5L230.5 52.9L236.8 49.6L243.2 48.2L249.5 45.5L255.8 48.3L262.1 48.8L268.4 45.1L274.7 48.8L281.1 50.3L287.4 59.1L293.7 66.7L300.0 78.8L306.3 84.5L312.6 116.9L318.9 131.4L325.3 155.6L331.6 168.3L337.9 179.6L344.2 190.5L350.5 184.2L356.8 184.2L363.2 184.2L369.5 184.6L375.8 185.7L382.1 179.0L388.4 172.5L394.7 165.7L401.1 155.6L407.4 158.1L413.7 130.9L420.0 120.2L426.3 103.8L432.6 89.3L438.9 70.3L445.3 62.3L451.6 52.7L457.9 44.9L464.2 45.4L470.5 43.4L476.8 45.5L483.2 46.0L489.5 48.6L495.8 49.2L502.1 52.4L508.4 53.1L514.7 54.4L521.1 57.2L527.4 62.1L533.7 68.0L540.0 73.4L546.3 79.0L552.6 85.7L558.9 92.3L565.3 99.4L571.6 105.8L577.9 112.5L584.2 125.5L590.5 140.5L596.8 147.2L603.2 159.9L609.5 169.9L615.8 186.8L622.1 205.1L628.4 225.0L634.7 246.0"/>
<text class="th" x="363.16" y="170.46" text-anchor="middle">Pu-239</text>
<text class="t2" x="217.89" y="101.67" text-anchor="middle">light fragment</text>
<text class="t2" x="495.79" y="101.67" text-anchor="middle">heavy fragment</text>
</svg>
<figcaption>Mass yields for fission by thermal neutrons, on a log scale (sum of independent yields, IAEA evaluated data). An equal split of U-235 is about 500 times rarer than a 95 + 139 split. The heavy peak barely moves between uranium and plutonium because it is pinned by the shells near <em>Z</em> = 50, <em>N</em> = 82.</figcaption>
</figure>

### The chain reaction

Each thermal fission of ²³⁵U releases $\nu = 2.43$ neutrons on average. What matters is the **multiplication factor** $k$, the number of neutrons per fission that cause another. A thermal neutron absorbed in ²³⁵U gives fission with probability $585/(585+99)$, so each absorption yields $2.43 \times 0.855 = 2.08$ new neutrons. One must continue the chain, which leaves about one to lose to leakage, control rods and capture in everything else.

Neutrons are born at about 2 MeV, where the fission cross-section is only about 1 b. A moderator slows them. The mean number of elastic collisions from 2 MeV to 0.025 eV is 18 in hydrogen, 25 in deuterium, 115 in carbon and over 2,000 in uranium. Hydrogen is the fastest moderator but also absorbs neutrons, so light-water reactors need fuel enriched to 3 to 5%, while heavy-water and graphite reactors can run on natural uranium (0.72%).

**Why reactors can be controlled.** The time between generations of prompt neutrons is about $10^{-4}$ s. With $k = 1.001$ that alone would multiply the power by $e^{10} \approx 22{,}000$ every second. But 0.65% of neutrons come from beta decay of fragments, delayed by about 13 s on average. As long as $k - 1$ is below 0.0065, the chain cannot grow without them, and the effective generation time is about $0.0065 \times 13 \approx 0.085$ s. The same $k = 1.001$ then gives a growth time of about 85 s. A bomb is a system designed to exceed that margin; a reactor must never approach it. Reactors in most countries also have negative temperature coefficients, so heating reduces $k$: Doppler broadening of the ²³⁸U resonances does this within milliseconds. The RBMK at Chernobyl had a positive void coefficient under the conditions of April 1986.

### Reactors

One gram of ²³⁵U fissioned completely releases 82 GJ, close to one megawatt-day and equal to about 2.8 tonnes of coal. A 3,000 MW (thermal) plant, producing about 1,000 MW of electricity, fissions 3.2 kg of heavy atoms a day.

| Type | Moderator | Coolant | Fuel |
|---|---|---|---|
| Pressurised water (PWR) | Light water | Same water, about 155 bar | 3 to 5% enriched UO₂ |
| Boiling water (BWR) | Light water | Same water, boils in the core at about 70 bar | 3 to 5% enriched UO₂ |
| Heavy water (CANDU) | D₂O | D₂O | Natural uranium |
| Gas-cooled (AGR, HTGR) | Graphite | CO₂ or helium | Enriched oxide or coated particles |
| Fast reactor | None | Liquid sodium or lead | Plutonium or 10 to 20% enriched uranium |

IAEA records show 415 reactors in operation with 376 GW of net electrical capacity after the 2025 changes, not counting 23 units (mostly in Japan) listed as suspended. Most are PWRs. Fast reactors exist to breed: a fast neutron absorbed by ²³⁹Pu yields enough new neutrons to sustain the chain and convert more than one ²³⁸U atom to plutonium.

Spent fuel is about 95% uranium. The fission products dominate its radioactivity for a few centuries (caesium-137 and strontium-90 have half-lives of about 30 years). After that the transuranics, chiefly plutonium-239 (24,100 yr) and americium-241, set the need for isolation over $10^4$ to $10^5$ years.

## Fusion

Fusing light nuclei climbs the steep side of the binding curve.

| Reaction | Energy (MeV) | Comment |
|---|---|---|
| $D + T \to {}^4\text{He}\,(3.5) + n\,(14.1)$ | 17.59 | Easiest by far |
| $D + D \to {}^3\text{He} + n$ | 3.27 | Half the D-D reactions |
| $D + D \to T + p$ | 4.03 | The other half |
| $D + {}^3\text{He} \to {}^4\text{He} + p$ | 18.35 | Few neutrons; ³He is scarce |
| $p + {}^{11}\text{B} \to 3\,{}^4\text{He}$ | 8.68 | No primary neutrons; very hard to ignite |
| $4p \to {}^4\text{He} + 2e^+ + 2\nu_e$ | 26.73 | The Sun; the first step is weak and takes billions of years per proton |

The Coulomb barrier between D and T is about 0.4 MeV, equivalent to several billion kelvin, yet reactors aim for 10 to 20 keV (1 keV is 11.6 million K). Two effects make up the difference: the fast tail of the thermal distribution, and tunnelling. Their product peaks at the **Gamow energy**

$$E_0 = 1.22\left(Z_1^2 Z_2^2\,\mu\,T_6^2\right)^{1/3}\ \text{keV},$$

with $\mu$ in atomic mass units and $T_6$ in millions of kelvin. For D-T at 10 keV this is about 31 keV. Fusion fuel is burned by the few ions at three times the mean temperature. (D-T also has a resonance in ⁵He near 64 keV, which is why it is so fast.)

### The Lawson criterion

A plasma of ion density $n$ and temperature $T$ holds thermal energy $3nT$ per unit volume and loses it on a time scale $\tau_E$, the **energy confinement time**. Fusion heating comes only from the alpha particles, because the neutrons escape. Ignition requires heating to exceed losses:

$$\frac{n^2}{4}\langle\sigma v\rangle E_\alpha \;\ge\; \frac{3nT}{\tau_E} + P_{\text{brems}} \qquad\Longrightarrow\qquad n\tau_E \;\ge\; \frac{12\,T}{\langle\sigma v\rangle E_\alpha - 4C_B\sqrt{T}}.$$

Between 10 and 20 keV, $\langle\sigma v\rangle$ grows roughly as $T^2$, so the condition becomes one on the **triple product**. For D-T the minimum is

$$n T \tau_E \approx 3\times10^{21}\ \text{keV s m}^{-3} \quad\text{at } T \approx 14\ \text{keV}.$$

A tokamak meets it with $n \sim 10^{20}$ m⁻³ and $\tau_E$ of a few seconds. Inertial confinement uses compressed fuel at $10^{31}$ to $10^{32}$ m⁻³ held only by its own inertia for about $10^{-10}$ s.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 344" role="img" aria-label="Left: fusion reactivity against temperature for D-T, D-D and D-helium-3. Right: triple product needed for Q equals 1 and ignition, with achieved values for several devices">
<path class="grid" d="M62.0 300.0L340.0 300.0"/>
<text class="t2" x="55" y="304" text-anchor="end">10⁻²⁷</text>
<path class="grid" d="M62.0 255.8L340.0 255.8"/>
<text class="t2" x="55" y="259.83" text-anchor="end">10⁻²⁶</text>
<path class="grid" d="M62.0 211.7L340.0 211.7"/>
<text class="t2" x="55" y="215.67" text-anchor="end">10⁻²⁵</text>
<path class="grid" d="M62.0 167.5L340.0 167.5"/>
<text class="t2" x="55" y="171.5" text-anchor="end">10⁻²⁴</text>
<path class="grid" d="M62.0 123.3L340.0 123.3"/>
<text class="t2" x="55" y="127.33" text-anchor="end">10⁻²³</text>
<path class="grid" d="M62.0 79.2L340.0 79.2"/>
<text class="t2" x="55" y="83.167" text-anchor="end">10⁻²²</text>
<path class="grid" d="M62.0 35.0L340.0 35.0"/>
<text class="t2" x="55" y="39" text-anchor="end">10⁻²¹</text>
<path class="grid" d="M62.0 35.0L62.0 300.0"/>
<text class="t2" x="62" y="318" text-anchor="middle">1</text>
<path class="grid" d="M201.0 35.0L201.0 300.0"/>
<text class="t2" x="201" y="318" text-anchor="middle">10</text>
<path class="grid" d="M340.0 35.0L340.0 300.0"/>
<text class="t2" x="340" y="318" text-anchor="middle">100</text>
<path class="axis" d="M62.0 300.0L340.0 300.0"/>
<text class="t2" x="201" y="338" text-anchor="middle">temperature (keV)</text>
<text class="t2" x="22" y="23">reactivity ⟨σv⟩ (m³/s)</text>
<path class="s1" d="M62.0 263.1L65.1 257.1L68.2 251.2L71.4 245.4L74.5 239.7L77.6 234.1L80.7 228.6L83.9 223.2L87.0 217.9L90.1 212.6L93.2 207.5L96.4 202.5L99.5 197.5L102.6 192.6L105.7 187.9L108.9 183.1L112.0 178.5L115.1 174.0L118.2 169.5L121.3 165.1L124.5 160.8L127.6 156.5L130.7 152.3L133.8 148.2L137.0 144.2L140.1 140.2L143.2 136.3L146.3 132.4L149.5 128.6L152.6 124.9L155.7 121.3L158.8 117.7L162.0 114.2L165.1 110.8L168.2 107.4L171.3 104.1L174.4 100.9L177.6 97.8L180.7 94.7L183.8 91.7L186.9 88.8L190.1 86.0L193.2 83.2L196.3 80.6L199.4 78.0L202.6 75.5L205.7 73.1L208.8 70.7L211.9 68.5L215.1 66.4L218.2 64.3L221.3 62.3L224.4 60.4L227.6 58.6L230.7 56.9L233.8 55.3L236.9 53.8L240.0 52.3L243.2 50.9L246.3 49.6L249.4 48.4L252.5 47.2L255.7 46.1L258.8 45.1L261.9 44.2L265.0 43.3L268.2 42.5L271.3 41.8L274.4 41.1L277.5 40.5L280.7 39.9L283.8 39.4L286.9 39.0L290.0 38.6L293.1 38.2L296.3 37.9L299.4 37.7L302.5 37.5L305.6 37.3L308.8 37.2L311.9 37.2L315.0 37.1L318.1 37.1L321.3 37.2L324.4 37.3L327.5 37.4L330.6 37.6L333.8 37.8L336.9 38.0L340.0 38.2"/>
<text class="th" x="153.16" y="109.35" text-anchor="end">D-T</text>
<path class="s2" d="M80.7 299.1L83.9 294.2L87.0 289.4L90.1 284.6L93.2 280.0L96.4 275.4L99.5 270.9L102.6 266.5L105.7 262.2L108.9 258.0L112.0 253.9L115.1 249.8L118.2 245.8L121.3 241.9L124.5 238.1L127.6 234.3L130.7 230.6L133.8 227.0L137.0 223.5L140.1 220.0L143.2 216.6L146.3 213.3L149.5 210.0L152.6 206.8L155.7 203.6L158.8 200.5L162.0 197.5L165.1 194.6L168.2 191.6L171.3 188.8L174.4 186.0L177.6 183.3L180.7 180.6L183.8 177.9L186.9 175.3L190.1 172.8L193.2 170.3L196.3 167.9L199.4 165.5L202.6 163.2L205.7 160.9L208.8 158.6L211.9 156.4L215.1 154.2L218.2 152.1L221.3 150.0L224.4 148.0L227.6 145.9L230.7 144.0L233.8 142.0L236.9 140.1L240.0 138.3L243.2 136.4L246.3 134.6L249.4 132.9L252.5 131.1L255.7 129.4L258.8 127.8L261.9 126.1L265.0 124.5L268.2 122.9L271.3 121.4L274.4 119.8L277.5 118.3L280.7 116.8L283.8 115.4L286.9 113.9L290.0 112.5L293.1 111.1L296.3 109.8L299.4 108.4L302.5 107.1L305.6 105.8L308.8 104.5L311.9 103.2L315.0 102.0L318.1 100.8L321.3 99.6L324.4 98.4L327.5 97.2L330.6 96.1L333.8 94.9L336.9 93.8L340.0 92.7"/>
<text class="th" x="153.69" y="235.96" text-anchor="start">D-D</text>
<path class="s3" d="M143.2 294.6L146.3 288.4L149.5 282.4L152.6 276.5L155.7 270.7L158.8 265.1L162.0 259.5L165.1 254.0L168.2 248.6L171.3 243.3L174.4 238.0L177.6 232.9L180.7 227.9L183.8 222.9L186.9 218.1L190.1 213.3L193.2 208.6L196.3 204.0L199.4 199.4L202.6 195.0L205.7 190.6L208.8 186.3L211.9 182.0L215.1 177.8L218.2 173.7L221.3 169.7L224.4 165.7L227.6 161.8L230.7 158.0L233.8 154.2L236.9 150.5L240.0 146.8L243.2 143.2L246.3 139.7L249.4 136.2L252.5 132.8L255.7 129.4L258.8 126.1L261.9 122.9L265.0 119.7L268.2 116.6L271.3 113.5L274.4 110.5L277.5 107.6L280.7 104.8L283.8 102.1L286.9 99.4L290.0 96.8L293.1 94.3L296.3 91.9L299.4 89.5L302.5 87.3L305.6 85.2L308.8 83.2L311.9 81.3L315.0 79.5L318.1 77.8L321.3 76.2L324.4 74.7L327.5 73.3L330.6 72.1L333.8 70.9L336.9 69.8L340.0 68.8"/>
<text class="th" x="278.69" y="85.261" text-anchor="end">D-³He</text>
<path class="grid" d="M430.0 279.6L706.0 279.6"/>
<text class="t2" x="423" y="283.62" text-anchor="end">10¹⁹</text>
<path class="grid" d="M430.0 211.7L706.0 211.7"/>
<text class="t2" x="423" y="215.67" text-anchor="end">10²⁰</text>
<path class="grid" d="M430.0 143.7L706.0 143.7"/>
<text class="t2" x="423" y="147.72" text-anchor="end">10²¹</text>
<path class="grid" d="M430.0 75.8L706.0 75.8"/>
<text class="t2" x="423" y="79.769" text-anchor="end">10²²</text>
<path class="grid" d="M430.0 35.0L430.0 300.0"/>
<text class="t2" x="430" y="318" text-anchor="middle">1</text>
<path class="grid" d="M568.0 35.0L568.0 300.0"/>
<text class="t2" x="568" y="318" text-anchor="middle">10</text>
<path class="grid" d="M706.0 35.0L706.0 300.0"/>
<text class="t2" x="706" y="318" text-anchor="middle">100</text>
<path class="axis" d="M430.0 300.0L706.0 300.0"/>
<text class="t2" x="568" y="338" text-anchor="middle">ion temperature (keV)</text>
<text class="t2" x="390" y="23">nTτ (keV s m⁻³)</text>
<path class="s8" d="M523.0 47.2L526.1 60.1L529.2 68.9L532.3 75.7L535.4 81.1L538.5 85.7L541.6 89.6L544.7 92.9L547.8 95.9L550.9 98.4L554.0 100.7L557.1 102.7L560.2 104.5L563.3 106.1L566.4 107.4L569.6 108.6L572.7 109.5L575.8 110.3L578.9 110.9L582.0 111.4L585.1 111.7L588.2 111.8L591.3 111.8L594.4 111.6L597.5 111.3L600.6 110.8L603.7 110.2L606.8 109.5L609.9 108.6L613.0 107.6L616.1 106.5L619.2 105.2L622.3 103.9L625.4 102.4L628.5 100.8L631.6 99.1L634.7 97.3L637.8 95.4L640.9 93.4L644.0 91.3L647.1 89.1L650.2 86.8L653.3 84.5L656.4 82.0L659.5 79.5L662.6 76.9L665.7 74.2L668.8 71.4L671.9 68.6L675.0 65.7L678.1 62.7L681.2 59.7L684.3 56.6L687.4 53.4L690.5 50.2L693.6 46.9L696.7 43.6L699.8 40.2"/>
<path class="s8 dash" d="M492.0 69.3L495.1 85.2L498.2 95.8L501.3 103.8L504.4 110.4L507.5 116.0L510.6 120.8L513.7 125.2L516.8 129.1L519.9 132.7L523.0 136.0L526.1 139.0L529.2 141.9L532.3 144.5L535.4 147.0L538.5 149.2L541.6 151.4L544.7 153.4L547.8 155.2L550.9 156.9L554.0 158.4L557.1 159.8L560.2 161.1L563.3 162.2L566.4 163.2L569.6 164.0L572.7 164.7L575.8 165.3L578.9 165.7L582.0 166.0L585.1 166.1L588.2 166.1L591.3 166.0L594.4 165.7L597.5 165.3L600.6 164.8L603.7 164.1L606.8 163.3L609.9 162.4L613.0 161.4L616.1 160.2L619.2 159.0L622.3 157.6L625.4 156.1L628.5 154.5L631.6 152.8L634.7 150.9L637.8 149.0L640.9 147.0L644.0 144.9L647.1 142.7L650.2 140.5L653.3 138.1L656.4 135.6L659.5 133.1L662.6 130.5L665.7 127.8L668.8 125.1L671.9 122.3L675.0 119.4L678.1 116.4L681.2 113.4L684.3 110.3L687.4 107.2L690.5 104.0L693.6 100.7L696.7 97.4L699.8 94.1L702.9 90.7L706.0 87.2"/>
<text class="th" x="588.17" y="130.79" text-anchor="middle">ignition</text>
<text class="th" x="581.37" y="156" text-anchor="middle">Q = 1</text>
<circle class="f1" cx="454.3" cy="206.3" r="4"/>
<text class="t2" x="450.3" y="197.29" text-anchor="middle">Alcator C 1984</text>
<circle class="f1" cx="505.1" cy="225.8" r="4"/>
<text class="t2" x="512.08" y="239.77" text-anchor="start">W7-X 2017</text>
<circle class="f1" cx="629.7" cy="166.0" r="4"/>
<circle class="f1" cx="658.1" cy="163.6" r="4"/>
<circle class="f1" cx="655.4" cy="150.7" r="4"/>
<text class="t2" x="663.42" y="142.67" text-anchor="middle">TFTR 1995</text>
<circle class="f1" cx="573.7" cy="188.4" r="4"/>
<text class="t2" x="565.71" y="192.4" text-anchor="end">JET 2021</text>
<circle class="s6" cx="609.5" cy="84.7" r="4"/>
<circle class="s6" cx="609.5" cy="89.9" r="4"/>
<text class="t2" x="609.54" y="74.15" text-anchor="middle">ITER, SPARC</text>
</svg>
<figcaption>Left: thermal reactivities from the Bosch-Hale fits. D-T is about 100 times faster than D-D at 10 to 20 keV. Right: the D-T triple product needed for <em>Q</em> = 1 and for ignition, computed for a clean plasma with bremsstrahlung as the only radiation, and achieved peak values tabulated by Wurzel and Hsu (2025). Open circles are design goals. The two unlabelled points beside TFTR are JET (1997) and JT-60U (1996). Points at very high ion temperature came from beam-heated plasmas, so position relative to the line is not the measured <em>Q</em>.</figcaption>
</figure>

### Where fusion stands, December 2026

The gain $Q$ is fusion energy out divided by heating energy put in. It says nothing about the electricity used to supply that heating.

| Result | Numbers |
|---|---|
| JET, 1997 | 16 MW of fusion power for about 24 MW of heating; $Q \approx 0.6$ to 0.7 depending on the accounting, still the magnetic-confinement record in D-T |
| JET, October 2023 | 69 MJ in one pulse, from 0.2 mg of fuel; the magnetic-confinement energy record |
| NIF, December 2022 | First target gain above 1: 3.15 MJ from 2.05 MJ of laser light |
| NIF, April 2025 | Record yield 8.6 MJ from 2.08 MJ, gain 4.13 |
| NIF, 2026 | 7.9 MJ in June and 2.2 MJ in October, the 11th and 12th ignition shots |
| Wendelstein 7-X, May 2025 | Record triple product for long pulses, held for 43 s; unpublished JET data are comparable |
| ITER | Six of nine vacuum vessel sectors installed by July 2026; plan is research operation in 2034 and D-T in 2039, with a goal of $Q = 10$ at 500 MW |
| SPARC | About 75% complete in May 2026; the company aims for first plasma in 2027, then $Q > 1$ |

NIF's gain counts laser light on target. The laser draws about 300 MJ from the grid per shot, so overall the facility is far from break-even. A power plant would need a much higher gain, a more efficient driver and several shots per second.

Physics gain is not the only obstacle. Tritium (12.3 yr) hardly exists in nature, and a gigawatt of fusion power burns 56 kg of it per year, so a plant has to breed its own from lithium, $n + {}^6\text{Li} \to {}^4\text{He} + T + 4.78$ MeV, with slightly more than one tritium atom recovered per neutron. The 14 MeV neutrons also damage and activate the structure around the plasma. Neither breeding at scale nor materials at full neutron fluence has been demonstrated.

## Radiation and matter

| Radiation | How it loses energy | Range | Stopped by |
|---|---|---|---|
| $\alpha$, 5 MeV | Dense ionisation along a straight track | 3.7 cm of air, about 40 μm of tissue | Paper, dead skin |
| $\beta$, 1 MeV | Ionisation, much scattering, some bremsstrahlung | About 4 m of air, 4 mm of water | Plastic or aluminium (lead makes X-rays) |
| $\gamma$, 1 MeV | Photoelectric, Compton, pair production | No fixed range: exponential | Halved by about 1 cm of lead |
| Fast neutron | Elastic collisions, then capture | Exponential | Hydrogen to slow it, then boron or cadmium |

Charged particles deposit most of their energy just before stopping, the **Bragg peak**. Proton and carbon-ion therapy use it to spare the tissue behind a tumour.

### Dose

| Quantity | Meaning | Unit |
|---|---|---|
| Absorbed dose $D$ | Energy deposited per kilogram | gray (Gy) = J/kg |
| Equivalent dose $H = \sum_R w_R D_R$ | Weighted for biological damage | sievert (Sv) |
| Effective dose $E = \sum_T w_T H_T$ | Weighted again for the sensitivity of each organ | sievert (Sv) |

The radiation weights $w_R$ (ICRP 103) are 1 for photons and electrons, 2 for protons, 20 for alpha particles, and 2.5 to about 20 for neutrons, with the maximum near 1 MeV. Physically the energies are tiny: a fatal 4 Gy would warm the body by a thousandth of a degree. The harm comes from ionisation concentrated along tracks, which breaks both strands of DNA.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 353" role="img" aria-label="Radiation doses on a logarithmic scale from a banana at 0.0001 millisievert to a lethal dose near 4000 millisievert">
<path class="grid" d="M236.0 24.0L236.0 309.0"/>
<text class="t2" x="236" y="326" text-anchor="middle">0.0001</text>
<path class="grid" d="M293.3 24.0L293.3 309.0"/>
<text class="t2" x="293.32" y="326" text-anchor="middle">0.001</text>
<path class="grid" d="M350.6 24.0L350.6 309.0"/>
<text class="t2" x="350.63" y="326" text-anchor="middle">0.01</text>
<path class="grid" d="M408.0 24.0L408.0 309.0"/>
<text class="t2" x="407.95" y="326" text-anchor="middle">0.1</text>
<path class="grid" d="M465.3 24.0L465.3 309.0"/>
<text class="t2" x="465.27" y="326" text-anchor="middle">1</text>
<path class="grid" d="M522.6 24.0L522.6 309.0"/>
<text class="t2" x="522.59" y="326" text-anchor="middle">10</text>
<path class="grid" d="M579.9 24.0L579.9 309.0"/>
<text class="t2" x="579.9" y="326" text-anchor="middle">100</text>
<path class="grid" d="M637.2 24.0L637.2 309.0"/>
<text class="t2" x="637.22" y="326" text-anchor="middle">1000</text>
<path class="grid" d="M694.5 24.0L694.5 309.0"/>
<text class="t2" x="694.54" y="326" text-anchor="middle">10 000</text>
<text x="228" y="46" text-anchor="end">Banana (K-40)</text>
<path class="grid" d="M236.0 42.0L236.0 42.0"/>
<circle class="f1" cx="236.0" cy="42.0" r="5.5"/>
<text class="t2" x="246" y="46">0.0001</text>
<text x="228" y="71" text-anchor="end">Chest X-ray</text>
<path class="grid" d="M236.0 67.0L367.9 67.0"/>
<circle class="f1" cx="367.9" cy="67.0" r="5.5"/>
<text class="t2" x="377.89" y="71">0.02</text>
<text x="228" y="96" text-anchor="end">Transatlantic return flight</text>
<path class="grid" d="M236.0 92.0L402.4 92.0"/>
<circle class="f1" cx="402.4" cy="92.0" r="5.5"/>
<text class="t2" x="412.4" y="96">0.08</text>
<text x="228" y="121" text-anchor="end">Public limit, 1 year</text>
<path class="grid" d="M236.0 117.0L465.3 117.0"/>
<circle class="f2" cx="465.3" cy="117.0" r="5.5"/>
<text class="t2" x="475.27" y="121">1</text>
<text x="228" y="146" text-anchor="end">Natural background, 1 year</text>
<path class="grid" d="M236.0 142.0L492.6 142.0"/>
<circle class="f1" cx="492.6" cy="142.0" r="5.5"/>
<text class="t2" x="502.62" y="146">3</text>
<text x="228" y="171" text-anchor="end">Abdominal CT scan</text>
<path class="grid" d="M236.0 167.0L517.0 167.0"/>
<circle class="f1" cx="517.0" cy="167.0" r="5.5"/>
<text class="t2" x="527.03" y="171">8</text>
<text x="228" y="196" text-anchor="end">Worker limit, 1 year (averaged)</text>
<path class="grid" d="M236.0 192.0L539.8 192.0"/>
<circle class="f2" cx="539.8" cy="192.0" r="5.5"/>
<text class="t2" x="549.84" y="196">20</text>
<text x="228" y="221" text-anchor="end">Lowest clear cancer excess</text>
<path class="grid" d="M236.0 217.0L579.9 217.0"/>
<circle class="f1" cx="579.9" cy="217.0" r="5.5"/>
<text class="t2" x="589.9" y="221">100</text>
<text x="228" y="246" text-anchor="end">Acute radiation sickness begins</text>
<path class="grid" d="M236.0 242.0L637.2 242.0"/>
<circle class="f1" cx="637.2" cy="242.0" r="5.5"/>
<text class="t2" x="647.22" y="246">1000</text>
<text x="228" y="271" text-anchor="end">One radiotherapy fraction, to tumour</text>
<path class="grid" d="M236.0 267.0L654.5 267.0"/>
<circle class="f7" cx="654.5" cy="267.0" r="5.5"/>
<text class="t2" x="664.47" y="271">2000</text>
<text x="228" y="296" text-anchor="end">Fatal to half, untreated</text>
<path class="grid" d="M236.0 292.0L671.7 292.0"/>
<circle class="f1" cx="671.7" cy="292.0" r="5.5"/>
<text class="t2" x="681.73" y="296">4000</text>
<text class="t2" x="471" y="346" text-anchor="middle">dose (mSv, log scale)</text>
</svg>
<figcaption>Typical doses spanning nearly eight orders of magnitude. Blue: exposures; orange: ICRP limits on regulated sources; violet: a localised absorbed dose of 2 Gy, shown for contrast, which is survivable because it is confined to the tumour. Values at 1000 mSv and above are absorbed whole-body doses in mGy, where sievert is not strictly the right unit.</figcaption>
</figure>

- **Background.** UNSCEAR's current estimate of the world average from natural sources is 3.0 mSv per year, up from the long-quoted 2.4 because of better data, not more radiation. Radon, thoron and their daughters contribute 1.8 mSv of it, food and water 0.5, the ground 0.4 and cosmic rays 0.3. Medical exposure adds about 0.6 mSv on average worldwide and much more in rich countries.
- **High doses** cause **tissue reactions** with a threshold: sickness begins near 1 Gy to the whole body, and about 4 Gy kills half of those exposed without treatment.
- **Low doses** are treated as raising cancer risk in proportion to dose, about 5% extra lifetime risk of fatal cancer per sievert. This linear no-threshold rule is a protection policy. Below about 100 mSv the effect, if present, is too small to separate from the natural cancer rate of the population.
- **Protection** is time, distance and shielding. A small 1 GBq caesium-137 source gives about 0.09 mSv per hour at 1 m, one hundred times less at 10 m, and one hundred times more at 10 cm.

## See also

- [Particle physics and detectors](particle.html): what lies inside the nucleons, and how radiation is measured.
- [Quantum mechanics: systems and phenomena](../quantum-mechanics/systems-and-phenomena.html): tunnelling and angular momentum.
- [Stellar structure and evolution](../astrophysics/stars.html): hydrogen burning and the origin of the elements.
- [Compact objects](../astrophysics/compact-objects.html): neutron stars, nuclear matter on a large scale.
- [Gauge theory and the Standard Model](../gauge-and-standard-model.html): QCD and the weak interaction behind these phenomena.
