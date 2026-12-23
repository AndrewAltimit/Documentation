---
layout: docs
title: "Mathematical Foundations"
description: "The mathematics the rest of the site relies on: which subject needs what, how the branches connect, and what order to read them in."
permalink: /docs/math/
---

These five pages collect the mathematics that the physics, AI, graphics and systems sections assume. Each starts from a picture, states the result precisely, works an example with numbers, and says where the result stops applying. Proofs appear when they explain something and are left out when they only certify it.

<figure class="fig fig--wide">
<svg viewBox="0 0 884 448" role="img" aria-label="Grid of twelve subject areas against five branches of mathematics, naming where each is used">
<text class="th" x="223.0" y="22.0" text-anchor="middle">Linear algebra</text>
<text class="th" x="369.0" y="22.0" text-anchor="middle">Probability</text>
<text class="th" x="515.0" y="22.0" text-anchor="middle">Differential eq.</text>
<text class="th" x="661.0" y="22.0" text-anchor="middle">Fourier</text>
<text class="th" x="807.0" y="22.0" text-anchor="middle">Optimization</text>
<text x="140.0" y="55.0" text-anchor="end">Mechanics</text>
<rect class="hot" x="153" y="36" width="140" height="29" rx="4"/>
<text x="223.0" y="55.0" text-anchor="middle">normal modes</text>
<rect class="hot" x="445" y="36" width="140" height="29" rx="4"/>
<text x="515.0" y="55.0" text-anchor="middle">equations of motion</text>
<rect class="hot" x="591" y="36" width="140" height="29" rx="4"/>
<text x="661.0" y="55.0" text-anchor="middle">vibrations, waves</text>
<rect class="box" x="737" y="36" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="55.0" text-anchor="middle">least action</text>
<text x="140.0" y="89.0" text-anchor="end">Electromagnetism</text>
<rect class="box" x="153" y="70" width="140" height="29" rx="4"/>
<text class="t2" x="223.0" y="89.0" text-anchor="middle">polarization states</text>
<rect class="hot" x="445" y="70" width="140" height="29" rx="4"/>
<text x="515.0" y="89.0" text-anchor="middle">Maxwell, waves</text>
<rect class="hot" x="591" y="70" width="140" height="29" rx="4"/>
<text x="661.0" y="89.0" text-anchor="middle">diffraction, spectra</text>
<rect class="box" x="737" y="70" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="89.0" text-anchor="middle">Fermat's principle</text>
<text x="140.0" y="123.0" text-anchor="end">Thermal physics</text>
<rect class="box" x="153" y="104" width="140" height="29" rx="4"/>
<text class="t2" x="223.0" y="123.0" text-anchor="middle">transfer matrices</text>
<rect class="hot" x="299" y="104" width="140" height="29" rx="4"/>
<text x="369.0" y="123.0" text-anchor="middle">ensembles</text>
<rect class="box" x="445" y="104" width="140" height="29" rx="4"/>
<text class="t2" x="515.0" y="123.0" text-anchor="middle">diffusion</text>
<rect class="box" x="591" y="104" width="140" height="29" rx="4"/>
<text class="t2" x="661.0" y="123.0" text-anchor="middle">correlations</text>
<rect class="hot" x="737" y="104" width="140" height="29" rx="4"/>
<text x="807.0" y="123.0" text-anchor="middle">maximum entropy</text>
<text x="140.0" y="157.0" text-anchor="end">Quantum physics</text>
<rect class="hot" x="153" y="138" width="140" height="29" rx="4"/>
<text x="223.0" y="157.0" text-anchor="middle">operators, states</text>
<rect class="hot" x="299" y="138" width="140" height="29" rx="4"/>
<text x="369.0" y="157.0" text-anchor="middle">Born rule</text>
<rect class="hot" x="445" y="138" width="140" height="29" rx="4"/>
<text x="515.0" y="157.0" text-anchor="middle">Schr&#246;dinger equation</text>
<rect class="hot" x="591" y="138" width="140" height="29" rx="4"/>
<text x="661.0" y="157.0" text-anchor="middle">position, momentum</text>
<rect class="box" x="737" y="138" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="157.0" text-anchor="middle">variational method</text>
<text x="140.0" y="191.0" text-anchor="end">Relativity</text>
<rect class="hot" x="153" y="172" width="140" height="29" rx="4"/>
<text x="223.0" y="191.0" text-anchor="middle">metric, tensors</text>
<rect class="hot" x="445" y="172" width="140" height="29" rx="4"/>
<text x="515.0" y="191.0" text-anchor="middle">geodesics, fields</text>
<rect class="box" x="591" y="172" width="140" height="29" rx="4"/>
<text class="t2" x="661.0" y="191.0" text-anchor="middle">gravitational waves</text>
<rect class="box" x="737" y="172" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="191.0" text-anchor="middle">longest proper time</text>
<text x="140.0" y="225.0" text-anchor="end">Learning, LLMs</text>
<rect class="hot" x="153" y="206" width="140" height="29" rx="4"/>
<text x="223.0" y="225.0" text-anchor="middle">weights, attention</text>
<rect class="hot" x="299" y="206" width="140" height="29" rx="4"/>
<text x="369.0" y="225.0" text-anchor="middle">likelihood, sampling</text>
<rect class="box" x="445" y="206" width="140" height="29" rx="4"/>
<text class="t2" x="515.0" y="225.0" text-anchor="middle">continuous-time models</text>
<rect class="box" x="591" y="206" width="140" height="29" rx="4"/>
<text class="t2" x="661.0" y="225.0" text-anchor="middle">position encodings</text>
<rect class="hot" x="737" y="206" width="140" height="29" rx="4"/>
<text x="807.0" y="225.0" text-anchor="middle">training</text>
<text x="140.0" y="259.0" text-anchor="end">Image generation</text>
<rect class="box" x="153" y="240" width="140" height="29" rx="4"/>
<text class="t2" x="223.0" y="259.0" text-anchor="middle">low-rank adapters</text>
<rect class="hot" x="299" y="240" width="140" height="29" rx="4"/>
<text x="369.0" y="259.0" text-anchor="middle">noise and denoising</text>
<rect class="hot" x="445" y="240" width="140" height="29" rx="4"/>
<text x="515.0" y="259.0" text-anchor="middle">samplers</text>
<rect class="box" x="591" y="240" width="140" height="29" rx="4"/>
<text class="t2" x="661.0" y="259.0" text-anchor="middle">frequency content</text>
<rect class="box" x="737" y="240" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="259.0" text-anchor="middle">fine-tuning</text>
<text x="140.0" y="293.0" text-anchor="end">Graphics, games</text>
<rect class="hot" x="153" y="274" width="140" height="29" rx="4"/>
<text x="223.0" y="293.0" text-anchor="middle">transforms</text>
<rect class="hot" x="299" y="274" width="140" height="29" rx="4"/>
<text x="369.0" y="293.0" text-anchor="middle">path tracing</text>
<rect class="box" x="445" y="274" width="140" height="29" rx="4"/>
<text class="t2" x="515.0" y="293.0" text-anchor="middle">rigid bodies, cloth</text>
<rect class="hot" x="591" y="274" width="140" height="29" rx="4"/>
<text x="661.0" y="293.0" text-anchor="middle">aliasing, audio</text>
<rect class="box" x="737" y="274" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="293.0" text-anchor="middle">inverse kinematics</text>
<text x="140.0" y="327.0" text-anchor="end">Quantum computing</text>
<rect class="hot" x="153" y="308" width="140" height="29" rx="4"/>
<text x="223.0" y="327.0" text-anchor="middle">unitaries, tensors</text>
<rect class="hot" x="299" y="308" width="140" height="29" rx="4"/>
<text x="369.0" y="327.0" text-anchor="middle">measurement</text>
<rect class="box" x="445" y="308" width="140" height="29" rx="4"/>
<text class="t2" x="515.0" y="327.0" text-anchor="middle">pulse control</text>
<rect class="hot" x="591" y="308" width="140" height="29" rx="4"/>
<text x="661.0" y="327.0" text-anchor="middle">phase estimation</text>
<rect class="box" x="737" y="308" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="327.0" text-anchor="middle">variational circuits</text>
<text x="140.0" y="361.0" text-anchor="end">Algorithms</text>
<rect class="box" x="153" y="342" width="140" height="29" rx="4"/>
<text class="t2" x="223.0" y="361.0" text-anchor="middle">graph matrices</text>
<rect class="hot" x="299" y="342" width="140" height="29" rx="4"/>
<text x="369.0" y="361.0" text-anchor="middle">hashing, sketches</text>
<rect class="box" x="591" y="342" width="140" height="29" rx="4"/>
<text class="t2" x="661.0" y="361.0" text-anchor="middle">fast multiplication</text>
<rect class="hot" x="737" y="342" width="140" height="29" rx="4"/>
<text x="807.0" y="361.0" text-anchor="middle">relaxations</text>
<text x="140.0" y="395.0" text-anchor="end">Codes, cryptography</text>
<rect class="hot" x="153" y="376" width="140" height="29" rx="4"/>
<text x="223.0" y="395.0" text-anchor="middle">linear codes, lattices</text>
<rect class="hot" x="299" y="376" width="140" height="29" rx="4"/>
<text x="369.0" y="395.0" text-anchor="middle">entropy, guessing</text>
<text x="140.0" y="429.0" text-anchor="end">Running services</text>
<rect class="hot" x="299" y="410" width="140" height="29" rx="4"/>
<text x="369.0" y="429.0" text-anchor="middle">queues, tail latency</text>
<rect class="box" x="737" y="410" width="140" height="29" rx="4"/>
<text class="t2" x="807.0" y="429.0" text-anchor="middle">capacity planning</text>
</svg>
<figcaption>Where each kind of mathematics appears on this site. Highlighted cells are needed throughout that subject; plain cells appear in places; blanks are rarely needed. Linear algebra and probability are the two columns to learn first.</figcaption>
</figure>

You do not need all of it before starting elsewhere. A reader heading for language models can take linear algebra and the first half of probability, then pick up optimization when training comes up. A reader heading for quantum mechanics needs linear algebra over the complex numbers, then differential equations and Fourier analysis.

## The five pages

| Page | The question it answers | You should already know |
|---|---|---|
| [Linear Algebra](linear-algebra.html) | What does a matrix do, and when can I trust an answer computed with one? | School algebra |
| [Probability & Statistics](probability-and-statistics.html) | What does this data tell me, and how wrong could I be? | Sums; a little calculus |
| [Differential Equations](differential-equations.html) | Given the rule for change, what happens? | Derivatives, eigenvalues |
| [Fourier Analysis & Signals](fourier-and-signals.html) | Which frequencies is this made of, and what does sampling or filtering do to it? | Integrals, complex exponentials |
| [Optimization](optimization.html) | Which choice is best, and how do I find it? | Gradients, eigenvalues |

## One matrix, five subjects

The branches are taught separately, but much of what they have in common is a single move: **find the directions in which the problem comes apart into independent one-dimensional problems, solve those, and add the results.** Here is one matrix that appears in all five.

$$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}, \qquad A\begin{bmatrix}1\\1\end{bmatrix} = 3\begin{bmatrix}1\\1\end{bmatrix}, \qquad A\begin{bmatrix}1\\-1\end{bmatrix} = 1\begin{bmatrix}1\\-1\end{bmatrix}$$

The two coordinates are coupled, which makes $A$ awkward. Along the diagonals $(1,1)$ and $(1,-1)$ it just multiplies, by 3 and by 1. Those directions are its eigenvectors, and everything below follows from them.

<figure class="fig fig--wide">
<svg viewBox="0 0 880 234" role="img" aria-label="The matrix with rows 2 1 and 1 2 drawn five ways: as a map, a covariance, a decay, a filter and a loss surface">
<defs><marker id="mi-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="8" y="42" width="160" height="160" rx="4"/>
<text class="th" x="88.0" y="28.0" text-anchor="middle">Map</text>
<text class="t2" x="88.0" y="224.0" text-anchor="middle">stretch 3 and 1</text>
<rect class="box" x="184" y="42" width="160" height="160" rx="4"/>
<text class="th" x="264.0" y="28.0" text-anchor="middle">Covariance</text>
<text class="t2" x="264.0" y="224.0" text-anchor="middle">variance 3 and 1</text>
<rect class="box" x="360" y="42" width="160" height="160" rx="4"/>
<text class="th" x="440.0" y="28.0" text-anchor="middle">Decay</text>
<text class="t2" x="440.0" y="224.0" text-anchor="middle">rates 3 and 1</text>
<rect class="box" x="536" y="42" width="160" height="160" rx="4"/>
<text class="th" x="616.0" y="28.0" text-anchor="middle">Two-point signal</text>
<text class="t2" x="616.0" y="224.0" text-anchor="middle">gain 3 and 1</text>
<rect class="box" x="712" y="42" width="160" height="160" rx="4"/>
<text class="th" x="792.0" y="28.0" text-anchor="middle">Descent</text>
<text class="t2" x="792.0" y="224.0" text-anchor="middle">curvature 3 and 1</text>
<path class="s1 dash" d="M111.5 122.0L111.4 120.0L111.1 117.9L110.7 115.9L110.1 114.0L109.3 112.1L108.4 110.2L107.3 108.5L106.0 106.9L104.6 105.4L103.1 104.0L101.5 102.7L99.8 101.6L97.9 100.7L96.0 99.9L94.1 99.3L92.1 98.9L90.0 98.6L88.0 98.5L86.0 98.6L83.9 98.9L81.9 99.3L80.0 99.9L78.1 100.7L76.2 101.6L74.5 102.7L72.9 104.0L71.4 105.4L70.0 106.9L68.7 108.5L67.6 110.2L66.7 112.1L65.9 114.0L65.3 115.9L64.9 117.9L64.6 120.0L64.5 122.0L64.6 124.0L64.9 126.1L65.3 128.1L65.9 130.0L66.7 131.9L67.6 133.8L68.7 135.5L70.0 137.1L71.4 138.6L72.9 140.0L74.5 141.3L76.2 142.4L78.1 143.3L80.0 144.1L81.9 144.7L83.9 145.1L86.0 145.4L88.0 145.5L90.0 145.4L92.1 145.1L94.1 144.7L96.0 144.1L97.9 143.3L99.8 142.4L101.5 141.3L103.1 140.0L104.6 138.6L106.0 137.1L107.3 135.5L108.4 133.8L109.3 131.9L110.1 130.0L110.7 128.1L111.1 126.1L111.4 124.0L111.5 122.0"/>
<path class="s2" d="M135.0 98.5L136.9 94.5L138.4 90.7L139.5 87.1L140.2 83.8L140.5 80.8L140.5 78.1L140.0 75.8L139.1 73.8L137.9 72.1L136.2 70.9L134.2 70.0L131.9 69.5L129.2 69.5L126.2 69.8L122.9 70.5L119.3 71.6L115.5 73.1L111.5 75.0L107.3 77.2L103.0 79.8L98.5 82.7L94.0 85.9L89.4 89.3L84.9 93.0L80.3 97.0L75.8 101.1L71.4 105.4L67.1 109.8L63.0 114.3L59.0 118.9L55.3 123.4L51.9 128.0L48.7 132.5L45.8 137.0L43.2 141.3L41.0 145.5L39.1 149.5L37.6 153.3L36.5 156.9L35.8 160.2L35.5 163.2L35.5 165.9L36.0 168.2L36.9 170.2L38.1 171.9L39.8 173.1L41.8 174.0L44.1 174.5L46.8 174.5L49.8 174.2L53.1 173.5L56.7 172.4L60.5 170.9L64.5 169.0L68.7 166.8L73.0 164.2L77.5 161.3L82.0 158.1L86.6 154.7L91.1 151.0L95.7 147.0L100.2 142.9L104.6 138.6L108.9 134.2L113.0 129.7L117.0 125.1L120.7 120.6L124.1 116.0L127.3 111.5L130.2 107.0L132.8 102.7L135.0 98.5"/>
<path class="edge" d="M88.0 122.0L137.9 72.1" marker-end="url(#mi-a)"/>
<path class="edge" d="M88.0 122.0L71.4 105.4" marker-end="url(#mi-a)"/>
<circle class="f1" cx="305.9" cy="95.2" r="1.7"/>
<circle class="f1" cx="211.6" cy="146.1" r="1.7"/>
<circle class="f1" cx="272.6" cy="115.3" r="1.7"/>
<circle class="f1" cx="252.4" cy="154.9" r="1.7"/>
<circle class="f1" cx="254.7" cy="134.8" r="1.7"/>
<circle class="f1" cx="259.6" cy="122.2" r="1.7"/>
<circle class="f1" cx="222.6" cy="156.6" r="1.7"/>
<circle class="f1" cx="259.2" cy="132.8" r="1.7"/>
<circle class="f1" cx="246.3" cy="145.4" r="1.7"/>
<circle class="f1" cx="332.1" cy="93.9" r="1.7"/>
<circle class="f1" cx="268.6" cy="104.5" r="1.7"/>
<circle class="f1" cx="256.8" cy="132.8" r="1.7"/>
<circle class="f1" cx="258.2" cy="127.6" r="1.7"/>
<circle class="f1" cx="250.3" cy="114.4" r="1.7"/>
<circle class="f1" cx="242.4" cy="121.4" r="1.7"/>
<circle class="f1" cx="256.0" cy="95.9" r="1.7"/>
<circle class="f1" cx="273.9" cy="154.2" r="1.7"/>
<circle class="f1" cx="259.1" cy="109.2" r="1.7"/>
<circle class="f1" cx="283.6" cy="120.7" r="1.7"/>
<circle class="f1" cx="259.9" cy="121.7" r="1.7"/>
<circle class="f1" cx="264.5" cy="106.9" r="1.7"/>
<circle class="f1" cx="295.7" cy="86.9" r="1.7"/>
<circle class="f1" cx="275.2" cy="98.0" r="1.7"/>
<circle class="f1" cx="253.6" cy="124.4" r="1.7"/>
<circle class="f1" cx="260.3" cy="95.3" r="1.7"/>
<circle class="f1" cx="275.1" cy="121.5" r="1.7"/>
<circle class="f1" cx="303.7" cy="104.7" r="1.7"/>
<circle class="f1" cx="258.5" cy="110.6" r="1.7"/>
<circle class="f1" cx="259.0" cy="134.3" r="1.7"/>
<circle class="f1" cx="284.6" cy="73.3" r="1.7"/>
<circle class="f1" cx="245.8" cy="113.0" r="1.7"/>
<circle class="f1" cx="258.0" cy="86.4" r="1.7"/>
<circle class="f1" cx="282.1" cy="113.4" r="1.7"/>
<circle class="f1" cx="275.9" cy="122.9" r="1.7"/>
<circle class="f1" cx="265.9" cy="118.1" r="1.7"/>
<circle class="f1" cx="277.7" cy="102.1" r="1.7"/>
<circle class="f1" cx="206.0" cy="161.4" r="1.7"/>
<circle class="f1" cx="284.9" cy="104.8" r="1.7"/>
<circle class="f1" cx="244.3" cy="132.1" r="1.7"/>
<circle class="f1" cx="229.8" cy="110.4" r="1.7"/>
<circle class="f1" cx="269.7" cy="130.9" r="1.7"/>
<circle class="f1" cx="278.4" cy="96.2" r="1.7"/>
<circle class="f1" cx="254.9" cy="138.0" r="1.7"/>
<circle class="f1" cx="241.9" cy="150.1" r="1.7"/>
<circle class="f1" cx="264.5" cy="134.3" r="1.7"/>
<circle class="f1" cx="262.9" cy="143.7" r="1.7"/>
<circle class="f1" cx="292.8" cy="105.0" r="1.7"/>
<circle class="f1" cx="279.3" cy="96.0" r="1.7"/>
<circle class="f1" cx="268.0" cy="117.1" r="1.7"/>
<circle class="f1" cx="286.8" cy="99.5" r="1.7"/>
<circle class="f1" cx="259.8" cy="95.1" r="1.7"/>
<circle class="f1" cx="245.0" cy="126.7" r="1.7"/>
<circle class="f1" cx="276.0" cy="112.5" r="1.7"/>
<circle class="f1" cx="275.9" cy="120.9" r="1.7"/>
<circle class="f1" cx="259.6" cy="152.8" r="1.7"/>
<circle class="f1" cx="247.9" cy="116.5" r="1.7"/>
<circle class="f1" cx="268.7" cy="150.8" r="1.7"/>
<circle class="f1" cx="212.9" cy="136.0" r="1.7"/>
<circle class="f1" cx="278.2" cy="115.2" r="1.7"/>
<circle class="f1" cx="274.1" cy="97.0" r="1.7"/>
<circle class="f1" cx="230.4" cy="140.0" r="1.7"/>
<circle class="f1" cx="265.3" cy="136.0" r="1.7"/>
<circle class="f1" cx="244.2" cy="125.5" r="1.7"/>
<circle class="f1" cx="279.5" cy="124.2" r="1.7"/>
<circle class="f1" cx="222.3" cy="146.1" r="1.7"/>
<circle class="f1" cx="245.2" cy="130.6" r="1.7"/>
<circle class="f1" cx="278.6" cy="117.1" r="1.7"/>
<circle class="f1" cx="287.7" cy="113.5" r="1.7"/>
<circle class="f1" cx="219.7" cy="158.9" r="1.7"/>
<circle class="f1" cx="253.8" cy="130.5" r="1.7"/>
<circle class="f1" cx="270.7" cy="156.6" r="1.7"/>
<circle class="f1" cx="251.5" cy="131.0" r="1.7"/>
<circle class="f1" cx="296.6" cy="127.0" r="1.7"/>
<circle class="f1" cx="239.6" cy="114.3" r="1.7"/>
<circle class="f1" cx="271.3" cy="95.8" r="1.7"/>
<circle class="f1" cx="242.5" cy="167.4" r="1.7"/>
<circle class="f1" cx="292.8" cy="105.0" r="1.7"/>
<circle class="f1" cx="263.6" cy="124.5" r="1.7"/>
<circle class="f1" cx="256.4" cy="144.4" r="1.7"/>
<circle class="f1" cx="228.8" cy="130.2" r="1.7"/>
<circle class="f1" cx="298.5" cy="113.0" r="1.7"/>
<circle class="f1" cx="279.4" cy="145.7" r="1.7"/>
<circle class="f1" cx="279.5" cy="119.0" r="1.7"/>
<circle class="f1" cx="287.3" cy="113.0" r="1.7"/>
<circle class="f1" cx="271.2" cy="116.5" r="1.7"/>
<circle class="f1" cx="250.9" cy="150.4" r="1.7"/>
<circle class="f1" cx="247.6" cy="119.3" r="1.7"/>
<circle class="f1" cx="247.6" cy="117.1" r="1.7"/>
<circle class="f1" cx="292.1" cy="128.3" r="1.7"/>
<circle class="f1" cx="234.1" cy="148.7" r="1.7"/>
<circle class="f1" cx="251.8" cy="129.5" r="1.7"/>
<circle class="f1" cx="257.4" cy="135.3" r="1.7"/>
<circle class="f1" cx="268.6" cy="88.7" r="1.7"/>
<circle class="f1" cx="275.8" cy="112.4" r="1.7"/>
<circle class="f1" cx="238.4" cy="152.8" r="1.7"/>
<circle class="f1" cx="228.5" cy="153.7" r="1.7"/>
<circle class="f1" cx="263.9" cy="123.1" r="1.7"/>
<circle class="f1" cx="288.9" cy="68.8" r="1.7"/>
<circle class="f1" cx="279.5" cy="117.4" r="1.7"/>
<circle class="f1" cx="268.4" cy="117.5" r="1.7"/>
<circle class="f1" cx="257.5" cy="116.1" r="1.7"/>
<circle class="f1" cx="270.0" cy="119.7" r="1.7"/>
<circle class="f1" cx="259.0" cy="84.0" r="1.7"/>
<circle class="f1" cx="280.8" cy="123.1" r="1.7"/>
<circle class="f1" cx="247.7" cy="116.9" r="1.7"/>
<circle class="f1" cx="266.8" cy="117.8" r="1.7"/>
<circle class="f1" cx="261.7" cy="112.1" r="1.7"/>
<circle class="f1" cx="275.1" cy="137.3" r="1.7"/>
<circle class="f1" cx="268.6" cy="88.3" r="1.7"/>
<circle class="f1" cx="316.3" cy="98.0" r="1.7"/>
<circle class="f1" cx="294.7" cy="106.0" r="1.7"/>
<circle class="f1" cx="294.7" cy="123.3" r="1.7"/>
<circle class="f1" cx="222.2" cy="155.9" r="1.7"/>
<circle class="f1" cx="257.0" cy="115.5" r="1.7"/>
<circle class="f1" cx="251.5" cy="110.7" r="1.7"/>
<circle class="f1" cx="274.9" cy="103.2" r="1.7"/>
<circle class="f1" cx="217.3" cy="123.9" r="1.7"/>
<circle class="f1" cx="288.1" cy="97.3" r="1.7"/>
<circle class="f1" cx="285.9" cy="110.6" r="1.7"/>
<circle class="f1" cx="237.3" cy="120.5" r="1.7"/>
<circle class="f1" cx="243.9" cy="121.5" r="1.7"/>
<circle class="f1" cx="247.6" cy="132.0" r="1.7"/>
<circle class="f1" cx="264.9" cy="108.7" r="1.7"/>
<circle class="f1" cx="277.1" cy="92.6" r="1.7"/>
<circle class="f1" cx="306.0" cy="96.8" r="1.7"/>
<circle class="f1" cx="260.0" cy="130.4" r="1.7"/>
<circle class="f1" cx="279.7" cy="101.4" r="1.7"/>
<circle class="f1" cx="267.2" cy="86.7" r="1.7"/>
<circle class="f1" cx="300.1" cy="107.7" r="1.7"/>
<circle class="f1" cx="279.2" cy="116.0" r="1.7"/>
<circle class="f1" cx="292.1" cy="110.4" r="1.7"/>
<circle class="f1" cx="241.9" cy="111.3" r="1.7"/>
<circle class="f1" cx="260.1" cy="156.6" r="1.7"/>
<circle class="f1" cx="247.3" cy="123.8" r="1.7"/>
<circle class="f1" cx="294.9" cy="85.4" r="1.7"/>
<circle class="f1" cx="277.5" cy="129.7" r="1.7"/>
<circle class="f1" cx="257.7" cy="98.7" r="1.7"/>
<circle class="f1" cx="254.7" cy="117.1" r="1.7"/>
<circle class="f1" cx="273.9" cy="126.8" r="1.7"/>
<circle class="f1" cx="249.6" cy="125.6" r="1.7"/>
<circle class="f1" cx="244.9" cy="158.8" r="1.7"/>
<circle class="f1" cx="273.9" cy="127.1" r="1.7"/>
<circle class="f1" cx="314.5" cy="64.3" r="1.7"/>
<circle class="f1" cx="259.0" cy="140.4" r="1.7"/>
<circle class="f1" cx="252.6" cy="94.9" r="1.7"/>
<circle class="f1" cx="240.0" cy="135.5" r="1.7"/>
<circle class="f1" cx="236.6" cy="118.0" r="1.7"/>
<circle class="f1" cx="274.8" cy="115.8" r="1.7"/>
<circle class="f1" cx="281.4" cy="153.1" r="1.7"/>
<circle class="f1" cx="264.2" cy="132.1" r="1.7"/>
<path class="s2" d="M283.8 116.7L284.2 115.0L284.4 113.3L284.5 111.7L284.4 110.2L284.2 108.8L283.8 107.5L283.3 106.3L282.6 105.2L281.8 104.2L280.8 103.4L279.7 102.7L278.5 102.2L277.2 101.8L275.8 101.6L274.3 101.5L272.7 101.6L271.0 101.8L269.3 102.2L267.6 102.7L265.8 103.4L264.0 104.2L262.2 105.2L260.4 106.3L258.7 107.5L257.0 108.8L255.3 110.2L253.7 111.7L252.2 113.3L250.8 115.0L249.5 116.7L248.3 118.4L247.2 120.2L246.2 122.0L245.4 123.8L244.7 125.6L244.2 127.3L243.8 129.0L243.6 130.7L243.5 132.3L243.6 133.8L243.8 135.2L244.2 136.5L244.7 137.7L245.4 138.8L246.2 139.8L247.2 140.6L248.3 141.3L249.5 141.8L250.8 142.2L252.2 142.4L253.7 142.5L255.3 142.4L257.0 142.2L258.7 141.8L260.4 141.3L262.2 140.6L264.0 139.8L265.8 138.8L267.6 137.7L269.3 136.5L271.0 135.2L272.7 133.8L274.3 132.3L275.8 130.7L277.2 129.0L278.5 127.3L279.7 125.6L280.8 123.8L281.8 122.0L282.6 120.2L283.3 118.4L283.8 116.7"/>
<path class="s2" d="M303.6 111.4L304.4 108.0L304.9 104.7L305.0 101.5L304.9 98.5L304.4 95.6L303.6 93.0L302.5 90.6L301.2 88.4L299.5 86.5L297.6 84.8L295.4 83.5L293.0 82.4L290.4 81.6L287.5 81.1L284.5 81.0L281.3 81.1L278.0 81.6L274.6 82.4L271.1 83.5L267.6 84.8L264.0 86.5L260.4 88.4L256.9 90.6L253.4 93.0L250.0 95.6L246.7 98.5L243.5 101.5L240.5 104.7L237.6 108.0L235.0 111.4L232.6 114.9L230.4 118.4L228.5 122.0L226.8 125.6L225.5 129.1L224.4 132.6L223.6 136.0L223.1 139.3L223.0 142.5L223.1 145.5L223.6 148.4L224.4 151.0L225.5 153.4L226.8 155.6L228.5 157.5L230.4 159.2L232.6 160.5L235.0 161.6L237.6 162.4L240.5 162.9L243.5 163.0L246.7 162.9L250.0 162.4L253.4 161.6L256.9 160.5L260.4 159.2L264.0 157.5L267.6 155.6L271.1 153.4L274.6 151.0L278.0 148.4L281.3 145.5L284.5 142.5L287.5 139.3L290.4 136.0L293.0 132.6L295.4 129.1L297.6 125.6L299.5 122.0L301.2 118.4L302.5 114.9L303.6 111.4"/>
<path class="s1" d="M506.6 104.1L499.9 108.6L493.9 112.4L488.7 115.6L484.0 118.3L479.9 120.5L476.3 122.4L473.0 123.9L470.1 125.2L467.6 126.2L465.3 127.0L463.2 127.7L461.4 128.2L459.7 128.5L458.2 128.8L456.9 129.0L455.7 129.1L454.6 129.1L453.6 129.1L452.7 129.1L451.8 129.0L451.1 128.9L449.7 128.6L447.2 127.7L445.5 126.7L444.3 125.9L443.3 125.1L442.6 124.5L442.1 124.0L441.6 123.6L441.3 123.3L441.0 123.0L440.8 122.8L440.7 122.7L440.5 122.5L440.4 122.4L440.3 122.3L440.3 122.3L440.2 122.2L440.2 122.2"/>
<path class="s1" d="M488.8 73.2L482.3 79.7L476.7 85.3L471.8 90.2L467.6 94.4L463.9 98.1L460.7 101.3L457.9 104.1L455.6 106.4L453.5 108.5L451.7 110.3L450.1 111.9L448.8 113.2L447.6 114.4L446.6 115.4L445.7 116.3L445.0 117.0L444.3 117.7L443.7 118.3L443.2 118.8L442.8 119.2L442.4 119.6L441.8 120.2L440.9 121.1L440.5 121.5L440.2 121.8L440.1 121.9L440.1 121.9L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0"/>
<path class="s1" d="M457.9 55.4L453.4 62.1L449.6 68.1L446.4 73.3L443.7 78.0L441.5 82.1L439.6 85.7L438.1 89.0L436.8 91.9L435.8 94.4L435.0 96.7L434.3 98.8L433.8 100.6L433.5 102.3L433.2 103.8L433.0 105.1L432.9 106.3L432.9 107.4L432.9 108.4L432.9 109.3L433.0 110.2L433.1 110.9L433.4 112.3L434.3 114.8L435.3 116.5L436.1 117.7L436.9 118.7L437.5 119.4L438.0 119.9L438.4 120.4L438.7 120.7L439.0 121.0L439.2 121.2L439.3 121.3L439.5 121.5L439.6 121.6L439.7 121.7L439.7 121.7L439.8 121.8L439.8 121.8"/>
<path class="s1" d="M422.1 55.4L420.9 60.6L419.9 65.3L419.3 69.5L418.9 73.3L418.6 76.8L418.6 79.9L418.7 82.7L418.9 85.4L419.2 87.7L419.6 89.9L420.0 91.9L420.5 93.7L421.1 95.4L421.6 97.0L422.2 98.5L422.8 99.8L423.3 101.0L423.9 102.2L424.5 103.3L425.1 104.3L425.7 105.2L426.8 107.0L429.3 110.4L431.3 112.9L433.0 114.8L434.4 116.3L435.6 117.5L436.5 118.4L437.2 119.2L437.8 119.8L438.2 120.2L438.6 120.6L438.9 120.9L439.1 121.1L439.3 121.3L439.4 121.4L439.5 121.5L439.6 121.6L439.7 121.7"/>
<path class="s1" d="M391.2 73.2L393.5 75.5L395.6 77.6L397.7 79.7L399.7 81.7L401.5 83.5L403.3 85.3L405.0 87.0L406.7 88.7L408.2 90.2L409.7 91.7L411.1 93.1L412.4 94.4L413.7 95.7L415.0 97.0L416.1 98.1L417.2 99.2L418.3 100.3L419.3 101.3L420.3 102.3L421.2 103.2L422.1 104.1L423.8 105.8L427.1 109.1L429.7 111.7L431.8 113.8L433.5 115.5L434.8 116.8L435.9 117.9L436.7 118.7L437.4 119.4L437.9 119.9L438.4 120.4L438.7 120.7L439.0 121.0L439.2 121.2L439.3 121.3L439.5 121.5L439.6 121.6L439.7 121.7"/>
<path class="s1" d="M373.4 104.1L378.6 102.9L383.3 101.9L387.5 101.3L391.3 100.9L394.8 100.6L397.9 100.6L400.7 100.7L403.4 100.9L405.7 101.2L407.9 101.6L409.9 102.0L411.7 102.5L413.4 103.1L415.0 103.6L416.5 104.2L417.8 104.8L419.0 105.3L420.2 105.9L421.3 106.5L422.3 107.1L423.2 107.7L425.0 108.8L428.4 111.3L430.9 113.3L432.8 115.0L434.3 116.4L435.5 117.6L436.4 118.5L437.2 119.2L437.8 119.8L438.2 120.2L438.6 120.6L438.9 120.9L439.1 121.1L439.3 121.3L439.4 121.4L439.5 121.5L439.6 121.6L439.7 121.7"/>
<path class="s1" d="M373.4 139.9L380.1 135.4L386.1 131.6L391.3 128.4L396.0 125.7L400.1 123.5L403.7 121.6L407.0 120.1L409.9 118.8L412.4 117.8L414.7 117.0L416.8 116.3L418.6 115.8L420.3 115.5L421.8 115.2L423.1 115.0L424.3 114.9L425.4 114.9L426.4 114.9L427.3 114.9L428.2 115.0L428.9 115.1L430.3 115.4L432.8 116.3L434.5 117.3L435.7 118.1L436.7 118.9L437.4 119.5L437.9 120.0L438.4 120.4L438.7 120.7L439.0 121.0L439.2 121.2L439.3 121.3L439.5 121.5L439.6 121.6L439.7 121.7L439.7 121.7L439.8 121.8L439.8 121.8"/>
<path class="s1" d="M391.2 170.8L397.7 164.3L403.3 158.7L408.2 153.8L412.4 149.6L416.1 145.9L419.3 142.7L422.1 139.9L424.4 137.6L426.5 135.5L428.3 133.7L429.9 132.1L431.2 130.8L432.4 129.6L433.4 128.6L434.3 127.7L435.0 127.0L435.7 126.3L436.3 125.7L436.8 125.2L437.2 124.8L437.6 124.4L438.2 123.8L439.1 122.9L439.5 122.5L439.8 122.2L439.9 122.1L439.9 122.1L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0L440.0 122.0"/>
<path class="s1" d="M422.1 188.6L426.6 181.9L430.4 175.9L433.6 170.7L436.3 166.0L438.5 161.9L440.4 158.3L441.9 155.0L443.2 152.1L444.2 149.6L445.0 147.3L445.7 145.2L446.2 143.4L446.5 141.7L446.8 140.2L447.0 138.9L447.1 137.7L447.1 136.6L447.1 135.6L447.1 134.7L447.0 133.8L446.9 133.1L446.6 131.7L445.7 129.2L444.7 127.5L443.9 126.3L443.1 125.3L442.5 124.6L442.0 124.1L441.6 123.6L441.3 123.3L441.0 123.0L440.8 122.8L440.7 122.7L440.5 122.5L440.4 122.4L440.3 122.3L440.3 122.3L440.2 122.2L440.2 122.2"/>
<path class="s1" d="M457.9 188.6L459.1 183.4L460.1 178.7L460.7 174.5L461.1 170.7L461.4 167.2L461.4 164.1L461.3 161.3L461.1 158.6L460.8 156.3L460.4 154.1L460.0 152.1L459.5 150.3L458.9 148.6L458.4 147.0L457.8 145.5L457.2 144.2L456.7 143.0L456.1 141.8L455.5 140.7L454.9 139.7L454.3 138.8L453.2 137.0L450.7 133.6L448.7 131.1L447.0 129.2L445.6 127.7L444.4 126.5L443.5 125.6L442.8 124.8L442.2 124.2L441.8 123.8L441.4 123.4L441.1 123.1L440.9 122.9L440.7 122.7L440.6 122.6L440.5 122.5L440.4 122.4L440.3 122.3"/>
<path class="s1" d="M488.8 170.8L486.5 168.5L484.4 166.4L482.3 164.3L480.3 162.3L478.5 160.5L476.7 158.7L475.0 157.0L473.3 155.3L471.8 153.8L470.3 152.3L468.9 150.9L467.6 149.6L466.3 148.3L465.0 147.0L463.9 145.9L462.8 144.8L461.7 143.7L460.7 142.7L459.7 141.7L458.8 140.8L457.9 139.9L456.2 138.2L452.9 134.9L450.3 132.3L448.2 130.2L446.5 128.5L445.2 127.2L444.1 126.1L443.3 125.3L442.6 124.6L442.1 124.1L441.6 123.6L441.3 123.3L441.0 123.0L440.8 122.8L440.7 122.7L440.5 122.5L440.4 122.4L440.3 122.3"/>
<path class="s1" d="M506.6 139.9L501.4 141.1L496.7 142.1L492.5 142.7L488.7 143.1L485.2 143.4L482.1 143.4L479.3 143.3L476.6 143.1L474.3 142.8L472.1 142.4L470.1 142.0L468.3 141.5L466.6 140.9L465.0 140.4L463.5 139.8L462.2 139.2L461.0 138.7L459.8 138.1L458.7 137.5L457.7 136.9L456.8 136.3L455.0 135.2L451.6 132.7L449.1 130.7L447.2 129.0L445.7 127.6L444.5 126.4L443.6 125.5L442.8 124.8L442.2 124.2L441.8 123.8L441.4 123.4L441.1 123.1L440.9 122.9L440.7 122.7L440.6 122.6L440.5 122.5L440.4 122.4L440.3 122.3"/>
<circle class="f2" cx="440.0" cy="122.0" r="4"/>
<path class="axis" d="M546.0 100.0L686.0 100.0"/>
<rect class="w1" x="558" y="83" width="20" height="17"/>
<rect class="w1" x="582" y="83" width="20" height="17"/>
<rect class="w2" x="630" y="49" width="20" height="51"/>
<rect class="w2" x="654" y="49" width="20" height="51"/>
<path class="axis" d="M546.0 152.0L686.0 152.0"/>
<rect class="w1" x="558" y="135" width="20" height="17"/>
<rect class="w1" x="582" y="152" width="20" height="17"/>
<rect class="w2" x="630" y="135" width="20" height="17"/>
<rect class="w2" x="654" y="152" width="20" height="17"/>
<text class="t2" x="580.0" y="196.0" text-anchor="middle">in</text>
<text class="t2" x="652.0" y="196.0" text-anchor="middle">out</text>
<path class="s1" d="M801.5 124.5L801.2 123.7L800.9 122.9L800.5 122.0L800.0 121.1L799.5 120.3L798.9 119.5L798.3 118.6L797.6 117.9L796.9 117.1L796.1 116.4L795.4 115.7L794.5 115.1L793.7 114.5L792.9 114.0L792.0 113.5L791.1 113.1L790.3 112.8L789.5 112.5L788.6 112.4L787.9 112.2L787.1 112.2L786.4 112.2L785.7 112.4L785.1 112.5L784.5 112.8L784.0 113.1L783.5 113.5L783.1 114.0L782.8 114.5L782.5 115.1L782.4 115.7L782.2 116.4L782.2 117.1L782.2 117.9L782.4 118.6L782.5 119.5L782.8 120.3L783.1 121.1L783.5 122.0L784.0 122.9L784.5 123.7L785.1 124.5L785.7 125.4L786.4 126.1L787.1 126.9L787.9 127.6L788.6 128.3L789.5 128.9L790.3 129.5L791.1 130.0L792.0 130.5L792.9 130.9L793.7 131.2L794.5 131.5L795.4 131.6L796.1 131.8L796.9 131.8L797.6 131.8L798.3 131.6L798.9 131.5L799.5 131.2L800.0 130.9L800.5 130.5L800.9 130.0L801.2 129.5L801.5 128.9L801.6 128.3L801.8 127.6L801.8 126.9L801.8 126.1L801.6 125.4L801.5 124.5Z" opacity="0.6"/>
<path class="s1" d="M810.9 127.1L810.4 125.4L809.8 123.7L809.0 122.0L808.1 120.3L807.0 118.6L805.9 116.9L804.6 115.3L803.2 113.7L801.8 112.2L800.3 110.8L798.7 109.4L797.1 108.1L795.4 107.0L793.7 105.9L792.0 105.0L790.3 104.2L788.6 103.6L786.9 103.1L785.3 102.7L783.7 102.5L782.2 102.4L780.8 102.5L779.4 102.7L778.1 103.1L777.0 103.6L775.9 104.2L775.0 105.0L774.2 105.9L773.6 107.0L773.1 108.1L772.7 109.4L772.5 110.8L772.4 112.2L772.5 113.7L772.7 115.3L773.1 116.9L773.6 118.6L774.2 120.3L775.0 122.0L775.9 123.7L777.0 125.4L778.1 127.1L779.4 128.7L780.8 130.3L782.2 131.8L783.7 133.2L785.3 134.6L786.9 135.9L788.6 137.0L790.3 138.1L792.0 139.0L793.7 139.8L795.4 140.4L797.1 140.9L798.7 141.3L800.3 141.5L801.8 141.6L803.2 141.5L804.6 141.3L805.9 140.9L807.0 140.4L808.1 139.8L809.0 139.0L809.8 138.1L810.4 137.0L810.9 135.9L811.3 134.6L811.5 133.2L811.6 131.8L811.5 130.3L811.3 128.7L810.9 127.1Z" opacity="0.6"/>
<path class="s1" d="M824.2 130.6L823.3 127.8L822.2 124.9L820.8 122.0L819.3 119.1L817.5 116.2L815.6 113.4L813.4 110.6L811.1 107.9L808.7 105.3L806.1 102.9L803.4 100.6L800.6 98.4L797.8 96.5L794.9 94.7L792.0 93.2L789.1 91.8L786.2 90.7L783.4 89.8L780.6 89.2L777.9 88.8L775.3 88.7L772.9 88.8L770.6 89.2L768.4 89.8L766.5 90.7L764.7 91.8L763.2 93.2L761.8 94.7L760.7 96.5L759.8 98.4L759.2 100.6L758.8 102.9L758.7 105.3L758.8 107.9L759.2 110.6L759.8 113.4L760.7 116.2L761.8 119.1L763.2 122.0L764.7 124.9L766.5 127.8L768.4 130.6L770.6 133.4L772.9 136.1L775.3 138.7L777.9 141.1L780.6 143.4L783.4 145.6L786.2 147.5L789.1 149.3L792.0 150.8L794.9 152.2L797.8 153.3L800.6 154.2L803.4 154.8L806.1 155.2L808.7 155.3L811.1 155.2L813.4 154.8L815.6 154.2L817.5 153.3L819.3 152.2L820.8 150.8L822.2 149.3L823.3 147.5L824.2 145.6L824.8 143.4L825.2 141.1L825.3 138.7L825.2 136.1L824.8 133.4L824.2 130.6Z" opacity="0.6"/>
<path class="s1" d="M839.3 134.7L838.0 130.5L836.4 126.3L834.4 122.0L832.1 117.7L829.5 113.5L826.6 109.3L823.5 105.2L820.1 101.3L816.5 97.5L812.7 93.9L808.8 90.5L804.7 87.4L800.5 84.5L796.3 81.9L792.0 79.6L787.7 77.6L783.5 76.0L779.3 74.7L775.2 73.8L771.3 73.2L767.5 73.0L763.9 73.2L760.5 73.8L757.4 74.7L754.5 76.0L751.9 77.6L749.6 79.6L747.6 81.9L746.0 84.5L744.7 87.4L743.8 90.5L743.2 93.9L743.0 97.5L743.2 101.3L743.8 105.2L744.7 109.3L746.0 113.5L747.6 117.7L749.6 122.0L751.9 126.3L754.5 130.5L757.4 134.7L760.5 138.8L763.9 142.7L767.5 146.5L771.3 150.1L775.2 153.5L779.3 156.6L783.5 159.5L787.7 162.1L792.0 164.4L796.3 166.4L800.5 168.0L804.7 169.3L808.8 170.2L812.7 170.8L816.5 171.0L820.1 170.8L823.5 170.2L826.6 169.3L829.5 168.0L832.1 166.4L834.4 164.4L836.4 162.1L838.0 159.5L839.3 156.6L840.2 153.5L840.8 150.1L841.0 146.5L840.8 142.7L840.2 138.8L839.3 134.7Z" opacity="0.6"/>
<path class="s1" d="M850.7 137.7L849.1 132.5L847.1 127.3L844.6 122.0L841.8 116.7L838.5 111.5L835.0 106.3L831.0 101.2L826.8 96.3L822.4 91.6L817.7 87.2L812.8 83.0L807.7 79.0L802.5 75.5L797.3 72.2L792.0 69.4L786.7 66.9L781.5 64.9L776.3 63.3L771.2 62.2L766.3 61.5L761.6 61.3L757.2 61.5L753.0 62.2L749.0 63.3L745.5 64.9L742.2 66.9L739.4 69.4L736.9 72.2L734.9 75.5L733.3 79.0L732.2 83.0L731.5 87.2L731.3 91.6L731.5 96.3L732.2 101.2L733.3 106.3L734.9 111.5L736.9 116.7L739.4 122.0L742.2 127.3L745.5 132.5L749.0 137.7L753.0 142.8L757.2 147.7L761.6 152.4L766.3 156.8L771.2 161.0L776.3 165.0L781.5 168.5L786.7 171.8L792.0 174.6L797.3 177.1L802.5 179.1L807.7 180.7L812.8 181.8L817.7 182.5L822.4 182.7L826.8 182.5L831.0 181.8L835.0 180.7L838.5 179.1L841.8 177.1L844.6 174.6L847.1 171.8L849.1 168.5L850.7 165.0L851.8 161.0L852.5 156.8L852.7 152.4L852.5 147.7L851.8 142.8L850.7 137.7Z" opacity="0.6"/>
<path class="s2" d="M856.8 129.2L795.6 154.4L808.2 123.8L792.9 130.1L796.0 122.5L792.2 124.0L793.0 122.1L792.1 122.5"/>
<circle class="f2" cx="856.8" cy="129.2" r="3"/>
<circle class="f2" cx="795.6" cy="154.4" r="3"/>
<circle class="f2" cx="808.2" cy="123.8" r="3"/>
<circle class="f2" cx="792.9" cy="130.1" r="3"/>
<circle class="f2" cx="796.0" cy="122.5" r="3"/>
<circle class="f2" cx="792.2" cy="124.0" r="3"/>
<circle class="f2" cx="793.0" cy="122.1" r="3"/>
<circle class="f2" cx="792.1" cy="122.5" r="3"/>
</svg>
<figcaption>One matrix, five subjects. From left: the unit circle (dashed) and its image; samples with 1 and 2 standard deviation contours; solutions of <i>x&#8242;</i> = &#8722;<i>Ax</i>, which lose the fast component first and arrive along the slow one; the even signal amplified by 3 and the odd one by 1; gradient descent with step 1/2 on &#189;<i>x</i>&#7488;<i>Ax</i>.</figcaption>
</figure>

- **[Linear algebra](linear-algebra.html#eigenvectors-directions-that-survive).** As a map, $A$ stretches the plane by 3 along one diagonal and leaves the other alone. Areas grow by $3\times 1 = 3 = \det A$.
- **[Probability](probability-and-statistics.html#covariance-and-correlation).** As a covariance matrix, $A$ describes two variables with variance 2 each and correlation $1/2$. The cloud is an ellipse whose axes are the same diagonals, with variances 3 and 1. Finding them is principal component analysis.
- **[Differential equations](differential-equations.html).** As a rule for change, $\dot x = -Ax$ splits into two independent decays, $e^{-3t}$ and $e^{-t}$. After a short time only the slow one is visible.
- **[Fourier analysis](fourier-and-signals.html).** As a filter on a signal with two samples, $A$ adds twice each sample to its neighbour, treating both positions alike. The eigenvectors of any such shift-invariant operation are the Fourier modes; with two samples these are "constant" $(1,1)$ and "alternating" $(1,-1)$.
- **[Optimization](optimization.html).** As the curvature of the loss $\tfrac12 x^{\mathsf T}\!Ax$, $A$ limits gradient descent to step sizes below $2/3$, set by the *largest* eigenvalue, while progress in the flat direction is set by the *smallest*. The best fixed step is $2/(3+1) = 1/2$, and it halves the error on every iteration. The general rate, $(\kappa-1)/(\kappa+1)$ with $\kappa=\lambda_{\max}/\lambda_{\min}$, explains why badly scaled problems train slowly.

This works cleanly because $A$ is symmetric. What happens when it is not, and why the singular value decomposition is then the right tool, is a large part of the linear algebra page.

## Where to start, by goal

| To read about | Begin with | Then |
|---|---|---|
| [Transformers and language models](../llm/) | [Matrices as maps](linear-algebra.html#a-matrix-is-a-map), [low-rank approximation](linear-algebra.html#low-rank-approximation) | [Estimation](probability-and-statistics.html#estimation), [Optimization](optimization.html) |
| [Quantum mechanics](../physics/quantum-mechanics/) and [computing](../quantum-computing/) | [Complex and Hermitian matrices](linear-algebra.html#symmetric-and-hermitian-matrices), [tensor products](linear-algebra.html#tensors) | [Differential Equations](differential-equations.html), [Fourier Analysis](fourier-and-signals.html) |
| [General relativity](../physics/relativity/general-relativity.html) | [Tensors](linear-algebra.html#tensors) | [Tensor Formalism](../physics/relativity/tensor-formalism.html) |
| [Image generation](../ai-ml/) | [The normal distribution](probability-and-statistics.html#sums-and-the-central-limit-theorem) | [Differential Equations](differential-equations.html), for samplers |
| [Rendering](../graphics/3d-rendering.html) | [Matrices as maps](linear-algebra.html#a-matrix-is-a-map) | [Expectation](probability-and-statistics.html#expectation-and-variance), [Fourier Analysis](fourier-and-signals.html) for aliasing |
| [Evaluations, A/B tests and benchmarks](../llm/evaluation.html) | [Bayes' theorem](probability-and-statistics.html#conditional-probability-and-bayes-theorem) | [Testing and its misuse](probability-and-statistics.html#testing-and-its-misuse) |

## Notation used in this section

| Symbol | Meaning |
|---|---|
| $x,\ x_i$ | A column vector and its $i$-th entry |
| $A^{\mathsf T},\ A^\dagger$ | Transpose; conjugate transpose (for real matrices they agree) |
| $\Vert x\Vert$ | Euclidean length, $\sqrt{x^{\mathsf T}x}$ |
| $\lambda,\ \sigma_k$ | Eigenvalue; $k$-th singular value, largest first |
| $\kappa$ | Condition number, $\sigma_{\max}/\sigma_{\min}$ |
| $\Pr(A\mid B)$ | Probability of $A$ given $B$ |
| $\mathbb E[X],\ \operatorname{Var}(X),\ \sigma$ | Mean, variance and standard deviation |
| $\hat\theta$ | An estimate of $\theta$ computed from data |

Physics pages write inner products as $\langle\phi\vert\psi\rangle$ and conjugate the first factor. Machine learning pages usually treat data points as *rows*, so a layer appears as $XW$ rather than $Wx$. Both are transposes of what is written here.

## See also

- [Mathematics of AI](../advanced/ai-mathematics/): learning theory, generalization bounds and infinite-width limits.
- [Information & Coding Theory](../advanced/information-coding-theory/): entropy, capacity and error-correcting codes.
- [Topology & Geometry](../advanced/topology-and-geometry-in-computation/): manifolds, homology and the shape of data.
- [Monte Carlo & Molecular Dynamics](../physics/computational-physics/monte-carlo-and-md.html): probability used as a way to compute.
