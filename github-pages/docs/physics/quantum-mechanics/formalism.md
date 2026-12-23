---
layout: docs
title: "Quantum Mechanics: States, Operators & Dynamics"
description: "How quantum states, observables, measurement and time evolution work, with angular momentum, the approximation methods, decoherence and the measurement problem."
permalink: /docs/physics/quantum-mechanics/formalism.html
---

With the machinery on this page you can take a Hamiltonian and an initial state and predict the odds of any measurement at any later time, exactly when the problem allows and by a controlled approximation when it does not. The [postulates](./#the-postulates-of-quantum-mechanics) are summarized on the section page; the solvable systems (box, oscillator, hydrogen) are worked out on [Systems & Phenomena](systems-and-phenomena.html); mixed states and path integrals are on [Advanced Formalism](qm-advanced-formalism.html).

Two different rules change a quantum state, and most of the page is about one or the other:

```mermaid
flowchart LR
    P["Preparation<br/>state |psi(0)&gt;"] --> U["Unitary evolution<br/>U(t) = exp(-iHt/hbar)<br/>deterministic, reversible"]
    U --> M{"Measurement of A"}
    M -- "Born rule<br/>probabilities" --> C["Post-measurement state<br/>eigenstate |a_n&gt;"]
    C --> U
    U -. "entanglement with<br/>environment" .-> D["Decoherence<br/>(interference suppressed)"]
```

## Hilbert Space and Dirac Notation

The state of a closed quantum system is a unit vector (more precisely, a ray: vectors differing by a global phase are the same state) in a complex Hilbert space $\mathcal{H}$. Dirac notation writes vectors as **kets** $\lvert\psi\rangle$ and linear functionals on them as **bras** $\langle\phi\rvert$.

| Object | Notation | Meaning |
|--------|----------|---------|
| Ket | $\lvert\psi\rangle$ | State vector |
| Bra | $\langle\psi\rvert = (\lvert\psi\rangle)^\dagger$ | Dual (conjugate-transpose) vector |
| Inner product | $\langle\phi\vert\psi\rangle$ | Probability amplitude; $\langle\phi\vert\psi\rangle = \langle\psi\vert\phi\rangle^*$ |
| Outer product | $\lvert\phi\rangle\langle\psi\rvert$ | Operator mapping $\lvert\psi\rangle \mapsto \lvert\phi\rangle$ |
| Projector | $\hat P_n = \lvert n\rangle\langle n\rvert$ | Projects onto basis state $\lvert n\rangle$ |
| Expectation value | $\langle\psi\rvert\hat A\lvert\psi\rangle$ | Mean of $\hat A$ over many identically prepared systems |

A ket is not a list of numbers any more than an arrow in space is. It becomes a list once a basis is chosen, and choosing a basis well is most of the art of solving quantum problems. An orthonormal basis $\{\lvert n\rangle\}$ satisfies $\langle m\vert n\rangle = \delta_{mn}$ and the **completeness relation**

$$\sum_n |n\rangle\langle n| = \hat{1}, \qquad |\psi\rangle = \sum_n c_n |n\rangle, \quad c_n = \langle n|\psi\rangle, \quad \sum_n |c_n|^2 = 1.$$

For continuous observables the sum becomes an integral and the Kronecker delta a Dirac delta. The familiar wave function is simply the component of the state in the position basis, and the momentum-space wave function is its Fourier transform:

$$\psi(x) = \langle x|\psi\rangle, \qquad \langle x|p\rangle = \frac{1}{\sqrt{2\pi\hbar}}\,e^{ipx/\hbar}, \qquad \tilde\psi(p) = \frac{1}{\sqrt{2\pi\hbar}}\int e^{-ipx/\hbar}\,\psi(x)\,dx.$$

States like $\lvert x\rangle$ and $\lvert p\rangle$ are not normalizable and are not strictly elements of $\mathcal{H}$; the rigged-Hilbert-space construction that makes them rigorous is covered in [Advanced Formalism](qm-advanced-formalism.html#rigged-hilbert-spaces).

## Observables and Operators

### Hermitian operators and the spectral theorem

Every measurable quantity is represented by a self-adjoint (Hermitian) operator $\hat A = \hat A^\dagger$. Hermiticity guarantees real eigenvalues and orthogonal eigenvectors for distinct eigenvalues, and the spectral theorem lets the operator be written in terms of its eigenvalues $a_n$ and eigenprojectors:

$$\hat A\,|a_n\rangle = a_n|a_n\rangle, \qquad \hat A = \sum_n a_n\,|a_n\rangle\langle a_n|.$$

| Observable | Operator (position representation) | Notes |
|------------|------------------------------------|-------|
| Position | $\hat x = x$ | Multiplication operator |
| Momentum | $\hat p = -i\hbar\,\partial_x$ | Generator of translations |
| Kinetic energy | $\hat T = \hat p^2/2m = -\frac{\hbar^2}{2m}\nabla^2$ | |
| Hamiltonian | $\hat H = \hat p^2/2m + V(\hat x)$ | Generator of time evolution |
| Orbital angular momentum | $\hat{\mathbf L} = \hat{\mathbf r}\times\hat{\mathbf p}$ | Generator of rotations |
| Parity | $\hat\Pi\,\psi(x) = \psi(-x)$ | Eigenvalues $\pm 1$ |

### Commutators and compatibility

The commutator $[\hat A, \hat B] = \hat A\hat B - \hat B\hat A$ decides whether two observables can have simultaneous definite values. Commuting Hermitian operators share a complete eigenbasis (they are **compatible**); non-commuting ones do not. The defining relation of quantum kinematics is the **canonical commutation relation**

$$[\hat x_i, \hat p_j] = i\hbar\,\delta_{ij}, \qquad [\hat x_i, \hat x_j] = [\hat p_i, \hat p_j] = 0.$$

Useful identities: $[\hat A, \hat B\hat C] = [\hat A,\hat B]\hat C + \hat B[\hat A,\hat C]$, and $[\hat x, f(\hat p)] = i\hbar\,f'(\hat p)$, $[\hat p, g(\hat x)] = -i\hbar\,g'(\hat x)$.

### The uncertainty relation

For any two observables and any state, the standard deviations $\sigma_A = \sqrt{\langle\hat A^2\rangle - \langle\hat A\rangle^2}$ obey the **Robertson uncertainty relation**

$$\sigma_A\,\sigma_B \geq \frac{1}{2}\left|\langle[\hat A,\hat B]\rangle\right|.$$

With $[\hat x,\hat p] = i\hbar$ this gives Heisenberg's $\sigma_x\sigma_p \ge \hbar/2$ ([Heisenberg 1927](https://doi.org/10.1007/BF01397280)), saturated only by Gaussian wave packets.

<figure class="fig">
<svg viewBox="0 0 720 336" role="img" aria-label="Two Gaussian states shown in position and momentum. The state that is narrow in position is wide in momentum and the reverse; the product of the widths is one half in both rows.">
<path class="w1" d="M60.0 130.0L61.5 130.0L63.0 130.0L64.5 130.0L66.0 130.0L67.5 130.0L69.0 130.0L70.5 130.0L72.0 130.0L73.5 130.0L75.0 130.0L76.5 130.0L78.0 130.0L79.5 130.0L81.0 130.0L82.5 130.0L84.0 130.0L85.5 130.0L87.0 130.0L88.5 130.0L90.0 130.0L91.5 130.0L93.0 130.0L94.5 130.0L96.0 130.0L97.5 130.0L99.0 130.0L100.5 130.0L102.0 130.0L103.5 130.0L105.0 130.0L106.5 130.0L108.0 130.0L109.5 130.0L111.0 130.0L112.5 130.0L114.0 130.0L115.5 130.0L117.0 130.0L118.5 130.0L120.0 130.0L121.5 130.0L123.0 130.0L124.5 130.0L126.0 130.0L127.5 130.0L129.0 130.0L130.5 130.0L132.0 130.0L133.5 130.0L135.0 130.0L136.5 130.0L138.0 130.0L139.5 130.0L141.0 130.0L142.5 130.0L144.0 130.0L145.5 129.9L147.0 129.9L148.5 129.8L150.0 129.8L151.5 129.7L153.0 129.5L154.5 129.3L156.0 129.0L157.5 128.7L159.0 128.2L160.5 127.6L162.0 126.9L163.5 125.9L165.0 124.7L166.5 123.3L168.0 121.6L169.5 119.5L171.0 117.2L172.5 114.5L174.0 111.4L175.5 108.1L177.0 104.4L178.5 100.5L180.0 96.4L181.5 92.3L183.0 88.1L184.5 84.0L186.0 80.2L187.5 76.7L189.0 73.6L190.5 71.1L192.0 69.3L193.5 68.1L195.0 67.8L196.5 68.1L198.0 69.3L199.5 71.1L201.0 73.6L202.5 76.7L204.0 80.2L205.5 84.0L207.0 88.1L208.5 92.3L210.0 96.4L211.5 100.5L213.0 104.4L214.5 108.1L216.0 111.4L217.5 114.5L219.0 117.2L220.5 119.5L222.0 121.6L223.5 123.3L225.0 124.7L226.5 125.9L228.0 126.9L229.5 127.6L231.0 128.2L232.5 128.7L234.0 129.0L235.5 129.3L237.0 129.5L238.5 129.7L240.0 129.8L241.5 129.8L243.0 129.9L244.5 129.9L246.0 130.0L247.5 130.0L249.0 130.0L250.5 130.0L252.0 130.0L253.5 130.0L255.0 130.0L256.5 130.0L258.0 130.0L259.5 130.0L261.0 130.0L262.5 130.0L264.0 130.0L265.5 130.0L267.0 130.0L268.5 130.0L270.0 130.0L271.5 130.0L273.0 130.0L274.5 130.0L276.0 130.0L277.5 130.0L279.0 130.0L280.5 130.0L282.0 130.0L283.5 130.0L285.0 130.0L286.5 130.0L288.0 130.0L289.5 130.0L291.0 130.0L292.5 130.0L294.0 130.0L295.5 130.0L297.0 130.0L298.5 130.0L300.0 130.0L301.5 130.0L303.0 130.0L304.5 130.0L306.0 130.0L307.5 130.0L309.0 130.0L310.5 130.0L312.0 130.0L313.5 130.0L315.0 130.0L316.5 130.0L318.0 130.0L319.5 130.0L321.0 130.0L322.5 130.0L324.0 130.0L325.5 130.0L327.0 130.0L328.5 130.0L330.0 130.0L330.0 130L60.0 130Z"/>
<path class="axis" d="M60 130H330"/>
<path class="edge" d="M181.5 144H208.5M181.5 140v8M208.5 140v8"/>
<text x="223" y="149" class="t2">σx = 0.5</text>
<path class="w2" d="M400.0 130.0L401.5 130.0L403.0 130.0L404.5 130.0L406.0 130.0L407.5 130.0L409.0 130.0L410.5 130.0L412.0 130.0L413.5 130.0L415.0 130.0L416.5 130.0L418.0 130.0L419.5 130.0L421.0 130.0L422.5 130.0L424.0 130.0L425.5 130.0L427.0 130.0L428.5 130.0L430.0 130.0L431.5 130.0L433.0 130.0L434.5 130.0L436.0 130.0L437.5 130.0L439.0 129.9L440.5 129.9L442.0 129.9L443.5 129.9L445.0 129.9L446.5 129.9L448.0 129.8L449.5 129.8L451.0 129.8L452.5 129.7L454.0 129.7L455.5 129.6L457.0 129.5L458.5 129.4L460.0 129.3L461.5 129.2L463.0 129.1L464.5 129.0L466.0 128.8L467.5 128.6L469.0 128.4L470.5 128.2L472.0 128.0L473.5 127.7L475.0 127.4L476.5 127.0L478.0 126.6L479.5 126.2L481.0 125.8L482.5 125.3L484.0 124.8L485.5 124.2L487.0 123.6L488.5 122.9L490.0 122.2L491.5 121.5L493.0 120.7L494.5 119.9L496.0 119.0L497.5 118.1L499.0 117.2L500.5 116.2L502.0 115.3L503.5 114.2L505.0 113.2L506.5 112.2L508.0 111.1L509.5 110.1L511.0 109.0L512.5 108.0L514.0 107.0L515.5 106.0L517.0 105.1L518.5 104.2L520.0 103.3L521.5 102.5L523.0 101.8L524.5 101.1L526.0 100.6L527.5 100.1L529.0 99.6L530.5 99.3L532.0 99.1L533.5 98.9L535.0 98.9L536.5 98.9L538.0 99.1L539.5 99.3L541.0 99.6L542.5 100.1L544.0 100.6L545.5 101.1L547.0 101.8L548.5 102.5L550.0 103.3L551.5 104.2L553.0 105.1L554.5 106.0L556.0 107.0L557.5 108.0L559.0 109.0L560.5 110.1L562.0 111.1L563.5 112.2L565.0 113.2L566.5 114.2L568.0 115.3L569.5 116.2L571.0 117.2L572.5 118.1L574.0 119.0L575.5 119.9L577.0 120.7L578.5 121.5L580.0 122.2L581.5 122.9L583.0 123.6L584.5 124.2L586.0 124.8L587.5 125.3L589.0 125.8L590.5 126.2L592.0 126.6L593.5 127.0L595.0 127.4L596.5 127.7L598.0 128.0L599.5 128.2L601.0 128.4L602.5 128.6L604.0 128.8L605.5 129.0L607.0 129.1L608.5 129.2L610.0 129.3L611.5 129.4L613.0 129.5L614.5 129.6L616.0 129.7L617.5 129.7L619.0 129.8L620.5 129.8L622.0 129.8L623.5 129.9L625.0 129.9L626.5 129.9L628.0 129.9L629.5 129.9L631.0 129.9L632.5 130.0L634.0 130.0L635.5 130.0L637.0 130.0L638.5 130.0L640.0 130.0L641.5 130.0L643.0 130.0L644.5 130.0L646.0 130.0L647.5 130.0L649.0 130.0L650.5 130.0L652.0 130.0L653.5 130.0L655.0 130.0L656.5 130.0L658.0 130.0L659.5 130.0L661.0 130.0L662.5 130.0L664.0 130.0L665.5 130.0L667.0 130.0L668.5 130.0L670.0 130.0L670.0 130L400.0 130Z"/>
<path class="axis" d="M400 130H670"/>
<path class="edge" d="M508.0 144H562.0M508.0 140v8M562.0 140v8"/>
<text x="570" y="149" class="t2">σp = 1</text>
<path class="w1" d="M60.0 279.9L61.5 279.8L63.0 279.8L64.5 279.8L66.0 279.8L67.5 279.8L69.0 279.7L70.5 279.7L72.0 279.7L73.5 279.6L75.0 279.6L76.5 279.5L78.0 279.5L79.5 279.5L81.0 279.4L82.5 279.3L84.0 279.3L85.5 279.2L87.0 279.1L88.5 279.1L90.0 279.0L91.5 278.9L93.0 278.8L94.5 278.7L96.0 278.6L97.5 278.5L99.0 278.4L100.5 278.2L102.0 278.1L103.5 277.9L105.0 277.8L106.5 277.6L108.0 277.4L109.5 277.3L111.0 277.1L112.5 276.9L114.0 276.6L115.5 276.4L117.0 276.2L118.5 275.9L120.0 275.7L121.5 275.4L123.0 275.2L124.5 274.9L126.0 274.6L127.5 274.3L129.0 273.9L130.5 273.6L132.0 273.3L133.5 272.9L135.0 272.6L136.5 272.2L138.0 271.9L139.5 271.5L141.0 271.1L142.5 270.7L144.0 270.3L145.5 269.9L147.0 269.5L148.5 269.1L150.0 268.7L151.5 268.3L153.0 267.9L154.5 267.5L156.0 267.1L157.5 266.7L159.0 266.3L160.5 265.9L162.0 265.5L163.5 265.1L165.0 264.7L166.5 264.4L168.0 264.0L169.5 263.7L171.0 263.3L172.5 263.0L174.0 262.7L175.5 262.4L177.0 262.2L178.5 261.9L180.0 261.7L181.5 261.5L183.0 261.3L184.5 261.1L186.0 261.0L187.5 260.8L189.0 260.7L190.5 260.7L192.0 260.6L193.5 260.6L195.0 260.6L196.5 260.6L198.0 260.6L199.5 260.7L201.0 260.7L202.5 260.8L204.0 261.0L205.5 261.1L207.0 261.3L208.5 261.5L210.0 261.7L211.5 261.9L213.0 262.2L214.5 262.4L216.0 262.7L217.5 263.0L219.0 263.3L220.5 263.7L222.0 264.0L223.5 264.4L225.0 264.7L226.5 265.1L228.0 265.5L229.5 265.9L231.0 266.3L232.5 266.7L234.0 267.1L235.5 267.5L237.0 267.9L238.5 268.3L240.0 268.7L241.5 269.1L243.0 269.5L244.5 269.9L246.0 270.3L247.5 270.7L249.0 271.1L250.5 271.5L252.0 271.9L253.5 272.2L255.0 272.6L256.5 272.9L258.0 273.3L259.5 273.6L261.0 273.9L262.5 274.3L264.0 274.6L265.5 274.9L267.0 275.2L268.5 275.4L270.0 275.7L271.5 275.9L273.0 276.2L274.5 276.4L276.0 276.6L277.5 276.9L279.0 277.1L280.5 277.3L282.0 277.4L283.5 277.6L285.0 277.8L286.5 277.9L288.0 278.1L289.5 278.2L291.0 278.4L292.5 278.5L294.0 278.6L295.5 278.7L297.0 278.8L298.5 278.9L300.0 279.0L301.5 279.1L303.0 279.1L304.5 279.2L306.0 279.3L307.5 279.3L309.0 279.4L310.5 279.5L312.0 279.5L313.5 279.5L315.0 279.6L316.5 279.6L318.0 279.7L319.5 279.7L321.0 279.7L322.5 279.8L324.0 279.8L325.5 279.8L327.0 279.8L328.5 279.8L330.0 279.9L330.0 280L60.0 280Z"/>
<path class="axis" d="M60 280H330"/>
<path class="edge" d="M151.8 294H238.2M151.8 290v8M238.2 290v8"/>
<text x="246" y="299" class="t2">σx = 1.6</text>
<text x="195.0" y="324" class="t2" text-anchor="middle">position x (units of a length d)</text>
<path class="w2" d="M400.0 280.0L401.5 280.0L403.0 280.0L404.5 280.0L406.0 280.0L407.5 280.0L409.0 280.0L410.5 280.0L412.0 280.0L413.5 280.0L415.0 280.0L416.5 280.0L418.0 280.0L419.5 280.0L421.0 280.0L422.5 280.0L424.0 280.0L425.5 280.0L427.0 280.0L428.5 280.0L430.0 280.0L431.5 280.0L433.0 280.0L434.5 280.0L436.0 280.0L437.5 280.0L439.0 280.0L440.5 280.0L442.0 280.0L443.5 280.0L445.0 280.0L446.5 280.0L448.0 280.0L449.5 280.0L451.0 280.0L452.5 280.0L454.0 280.0L455.5 280.0L457.0 280.0L458.5 280.0L460.0 280.0L461.5 280.0L463.0 280.0L464.5 280.0L466.0 280.0L467.5 280.0L469.0 280.0L470.5 280.0L472.0 280.0L473.5 280.0L475.0 280.0L476.5 280.0L478.0 280.0L479.5 280.0L481.0 280.0L482.5 280.0L484.0 280.0L485.5 280.0L487.0 280.0L488.5 280.0L490.0 280.0L491.5 280.0L493.0 280.0L494.5 280.0L496.0 280.0L497.5 280.0L499.0 280.0L500.5 280.0L502.0 280.0L503.5 279.9L505.0 279.8L506.5 279.7L508.0 279.4L509.5 279.0L511.0 278.3L512.5 277.2L514.0 275.5L515.5 273.1L517.0 269.8L518.5 265.3L520.0 259.5L521.5 252.3L523.0 243.8L524.5 234.1L526.0 223.6L527.5 212.9L529.0 202.7L530.5 193.6L532.0 186.5L533.5 182.0L535.0 180.4L536.5 182.0L538.0 186.5L539.5 193.6L541.0 202.7L542.5 212.9L544.0 223.6L545.5 234.1L547.0 243.8L548.5 252.3L550.0 259.5L551.5 265.3L553.0 269.8L554.5 273.1L556.0 275.5L557.5 277.2L559.0 278.3L560.5 279.0L562.0 279.4L563.5 279.7L565.0 279.8L566.5 279.9L568.0 280.0L569.5 280.0L571.0 280.0L572.5 280.0L574.0 280.0L575.5 280.0L577.0 280.0L578.5 280.0L580.0 280.0L581.5 280.0L583.0 280.0L584.5 280.0L586.0 280.0L587.5 280.0L589.0 280.0L590.5 280.0L592.0 280.0L593.5 280.0L595.0 280.0L596.5 280.0L598.0 280.0L599.5 280.0L601.0 280.0L602.5 280.0L604.0 280.0L605.5 280.0L607.0 280.0L608.5 280.0L610.0 280.0L611.5 280.0L613.0 280.0L614.5 280.0L616.0 280.0L617.5 280.0L619.0 280.0L620.5 280.0L622.0 280.0L623.5 280.0L625.0 280.0L626.5 280.0L628.0 280.0L629.5 280.0L631.0 280.0L632.5 280.0L634.0 280.0L635.5 280.0L637.0 280.0L638.5 280.0L640.0 280.0L641.5 280.0L643.0 280.0L644.5 280.0L646.0 280.0L647.5 280.0L649.0 280.0L650.5 280.0L652.0 280.0L653.5 280.0L655.0 280.0L656.5 280.0L658.0 280.0L659.5 280.0L661.0 280.0L662.5 280.0L664.0 280.0L665.5 280.0L667.0 280.0L668.5 280.0L670.0 280.0L670.0 280L400.0 280Z"/>
<path class="axis" d="M400 280H670"/>
<path class="edge" d="M526.6 294H543.4M526.6 290v8M543.4 290v8"/>
<text x="563" y="299" class="t2">σp = 0.31</text>
<text x="535.0" y="324" class="t2" text-anchor="middle">momentum p (units of ħ/d)</text>
<text x="195" y="20" class="th" text-anchor="middle">Probability in position</text>
<text x="535" y="20" class="th" text-anchor="middle">Probability in momentum</text>
</svg>
<figcaption>One state per row, seen in two bases. Because $\tilde\psi(p)$ is the Fourier transform of $\psi(x)$, squeezing one side stretches the other. Both rows are Gaussians, so both sit exactly at the minimum, $\sigma_x\sigma_p = \hbar/2$.</figcaption>
</figure>

The relation is a statement about the spread of outcomes over an ensemble of identically prepared systems; it is not primarily about disturbance by a measuring device (error–disturbance relations are a separate, later development due to Ozawa and others).

Time is a parameter, not an operator, so the **energy–time** relation has a different status. In the Mandelstam–Tamm form, if $\tau_A = \sigma_A / \lvert d\langle\hat A\rangle/dt\rvert$ is the time for $\langle\hat A\rangle$ to change by one standard deviation, then $\sigma_E\,\tau_A \ge \hbar/2$. It bounds how fast a state with energy spread $\sigma_E$ can evolve, and it underlies the relation between the lifetime of an unstable state and its natural linewidth.

## Measurement

For an observable $\hat A = \sum_n a_n \hat P_n$, with $\hat P_n$ the projector onto the eigenspace of $a_n$:

| Rule | Statement |
|------|-----------|
| Outcomes | Only eigenvalues $a_n$ can be observed |
| Born rule | $P(a_n) = \langle\psi\rvert\hat P_n\lvert\psi\rangle$, which is $\lvert\langle a_n\vert\psi\rangle\rvert^2$ for a non-degenerate eigenvalue |
| State update | $\lvert\psi\rangle \to \hat P_n\lvert\psi\rangle / \sqrt{P(a_n)}$ (projection, "collapse") |
| Mean value | $\langle\hat A\rangle = \sum_n a_n P(a_n) = \langle\psi\rvert\hat A\lvert\psi\rangle$ |
| Repeatability | An immediate second measurement of $\hat A$ returns $a_n$ with certainty |

<figure class="fig">
<svg viewBox="0 0 720 322" role="img" aria-label="A unit state vector projected onto two orthogonal bases, the z spin basis and the x spin basis rotated by 45 degrees. Squared projections are the outcome probabilities.">
<defs><marker id="fm-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<defs><marker id="fm-psi" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="f1" d="M0 0L10 5L0 10z"/></marker></defs>
<text x="60" y="24" class="th">Measure the z component</text>
<path class="grid" d="M260.0 262.0L259.9 256.7L259.7 251.4L259.4 246.0L258.9 240.7L258.2 235.5L257.5 230.2L256.5 224.9L255.5 219.7L254.3 214.5L253.0 209.4L251.5 204.3L249.9 199.2L248.1 194.2L246.3 189.2L244.3 184.2L242.1 179.4L239.9 174.5L237.5 169.8L235.0 165.1L232.3 160.5L229.5 155.9L226.7 151.4L223.7 147.0L220.5 142.7L217.3 138.5L214.0 134.4L210.5 130.3L207.0 126.3L203.3 122.5L199.5 118.7L195.7 115.0L191.7 111.5L187.6 108.0L183.5 104.7L179.3 101.5L175.0 98.3L170.6 95.3L166.1 92.5L161.5 89.7L156.9 87.0L152.2 84.5L147.5 82.1L142.6 79.9L137.8 77.7L132.8 75.7L127.8 73.9L122.8 72.1L117.7 70.5L112.6 69.0L107.5 67.7L102.3 66.5L97.1 65.5L91.8 64.5L86.5 63.8L81.3 63.1L76.0 62.6L70.6 62.3L65.3 62.1L60.0 62.0"/>
<path class="edge" marker-end="url(#fm-ar)" d="M60 262L260.0 262.0"/>
<path class="edge dash" d="M227.7 153.1L227.7 262.0"/>
<path class="s2" stroke-width="5" d="M60 262L227.7 262.0"/>
<text x="280" y="267" text-anchor="middle">↑</text>
<path class="edge" marker-end="url(#fm-ar)" d="M60 262L60.0 62.0"/>
<path class="edge dash" d="M227.7 153.1L60.0 153.1"/>
<path class="s2" stroke-width="5" d="M60 262L60.0 153.1"/>
<text x="60" y="47" text-anchor="middle">↓</text>
<path class="s1" marker-end="url(#fm-psi)" d="M60 262L227.7 153.1"/>
<text x="249" y="147" class="ti" text-anchor="middle">ψ</text>
<text x="60" y="308">P(↑) = 0.84² = 0.70</text>
<text x="230" y="308">P(↓) = 0.54² = 0.30</text>
<text x="390" y="24" class="th">Same state, measure the x component</text>
<path class="grid" d="M720.0 262.0L719.8 254.0L719.4 246.0L718.6 238.1L717.5 230.2L716.0 222.3L714.3 214.5L712.2 206.8L709.9 199.2L707.2 191.7L704.3 184.2L701.0 176.9L697.5 169.8L693.6 162.8L689.5 155.9L685.2 149.2L680.5 142.7L675.7 136.4L670.5 130.3L665.1 124.4L659.5 118.7L653.7 113.3L647.6 108.0L641.4 103.1L635.0 98.3L628.3 93.9L621.5 89.7L614.6 85.8L607.5 82.1L600.2 78.8L592.8 75.7L585.3 73.0L577.7 70.5L570.0 68.4L562.3 66.5L554.4 65.0L546.5 63.8L538.6 62.9L530.6 62.3L522.7 62.0L514.7 62.1L506.7 62.4L498.7 63.1L490.8 64.1L482.9 65.5L475.1 67.1L467.4 69.0L459.7 71.3L452.2 73.9L444.7 76.7L437.4 79.9L430.2 83.3L423.1 87.0L416.2 91.1L409.4 95.3L402.9 99.9L396.5 104.7L390.3 109.7L384.3 115.0L378.6 120.6"/>
<path class="edge" marker-end="url(#fm-ar)" d="M520 262L661.4 120.6"/>
<path class="edge dash" d="M687.7 153.1L658.3 123.7"/>
<path class="s2" stroke-width="5" d="M520 262L658.3 123.7"/>
<text x="676" y="111" text-anchor="middle">→</text>
<path class="edge" marker-end="url(#fm-ar)" d="M520 262L378.6 120.6"/>
<path class="edge dash" d="M687.7 153.1L549.4 291.4"/>
<path class="s2" stroke-width="5" d="M520 262L549.4 291.4"/>
<text x="364" y="111" text-anchor="middle">←</text>
<path class="s1" marker-end="url(#fm-psi)" d="M520 262L687.7 153.1"/>
<text x="709" y="147" class="ti" text-anchor="middle">ψ</text>
<text x="390" y="308">P(→) = 0.98² = 0.96</text>
<text x="560" y="308">P(←) = (−0.21)² = 0.04</text>
</svg>
<figcaption>The Born rule as Pythagoras. A measurement picks a set of perpendicular axes; the squared lengths of the projections (orange) are the outcome probabilities, and they add to 1 because the vector has unit length. Changing the observable rotates the axes, not the state. The arrow drawn here is $\cos 33^\circ\,\lvert{\uparrow}\rangle + \sin 33^\circ\,\lvert{\downarrow}\rangle$.</figcaption>
</figure>

**Worked example.** The state in the figure has amplitudes $\cos 33^\circ = 0.84$ and $\sin 33^\circ = 0.54$. Measuring $z$ gives up with probability 0.70. In the $x$ basis the amplitude for "right" is $(0.84 + 0.54)/\sqrt 2 = 0.98$, so the same state answers an $x$ measurement almost predictably, with probability 0.96. Had the sign of the second amplitude been negative, the $z$ odds would be unchanged and the $x$ odds would swap. That is what it means for a relative phase to be physical.

This is the textbook **projective** (von Neumann) measurement. The general description of real measurements, including inefficient detectors and weak or unsharp measurements, uses **positive operator-valued measures** (POVMs): a set of positive operators $\hat E_k$ with $\sum_k \hat E_k = \hat 1$ and $P(k) = \langle\psi\rvert\hat E_k\lvert\psi\rangle$. Every POVM can be realized as a projective measurement on a larger system (Naimark's theorem), so nothing new is postulated. [Advanced Formalism](qm-advanced-formalism.html#generalized-measurements-povms) works through examples.

## The Schrödinger Equation

### Time-dependent equation

Between measurements, the state of a closed system evolves according to the equation Schrödinger published in 1926 ([his English-language summary](https://doi.org/10.1103/PhysRev.28.1049)):

$$i\hbar\,\frac{\partial}{\partial t}|\psi(t)\rangle = \hat H\,|\psi(t)\rangle, \qquad \text{for one particle:} \quad i\hbar\,\frac{\partial\psi}{\partial t} = -\frac{\hbar^2}{2m}\nabla^2\psi + V(\mathbf r, t)\,\psi.$$

The equation is linear (superpositions of solutions are solutions) and first order in time, so the state at $t=0$ determines it at all later times. It plays the role that Hamilton's equations play in classical mechanics.

### Stationary states

If $\hat H$ does not depend on time, separation of variables gives the **time-independent Schrödinger equation**, an eigenvalue problem for the energy:

$$\hat H\,|E_n\rangle = E_n|E_n\rangle, \qquad -\frac{\hbar^2}{2m}\frac{d^2\psi_n}{dx^2} + V(x)\,\psi_n = E_n\psi_n.$$

Each energy eigenstate evolves only by a phase, so all its measurable properties are constant in time, hence "stationary". A general state is a superposition, and its dynamics come entirely from the relative phases between components:

$$|\psi(t)\rangle = \sum_n c_n\, e^{-iE_n t/\hbar}\,|E_n\rangle, \qquad c_n = \langle E_n|\psi(0)\rangle.$$

Expectation values of such a superposition oscillate at the **Bohr frequencies** $\omega_{mn} = (E_m - E_n)/\hbar$, the frequencies of the spectral lines the system emits or absorbs.

{% include lab.html id="stationary-states" title="Two energy levels in a box" caption="An electron in a 1 nm box, in a superposition of two levels. Each amplitude only rotates (right), yet the probability density sloshes (left), because the angle between the arrows keeps changing. Move the probability to 0% or 100% and the motion stops. Press Measure energy: only the two level energies ever come up, never the mean, and afterwards the state is stationary." %}

For levels 1 and 2 of the 1 nm box, $E_2 - E_1 = 1.13$ eV and the density repeats every $h/(E_2 - E_1) = 3.67$ fs. Levels of opposite parity, such as 1 and 2, move the centre of charge back and forth and therefore radiate; levels 1 and 3 only breathe symmetrically, and the transition between them is forbidden for electric-dipole radiation.

### Probability current

Probability is locally conserved. With $\rho = \lvert\psi\rvert^2$, the Schrödinger equation implies a continuity equation

$$\frac{\partial\rho}{\partial t} + \nabla\cdot\mathbf j = 0, \qquad \mathbf j = \frac{\hbar}{m}\,\mathrm{Im}\left(\psi^*\nabla\psi\right).$$

The current $\mathbf j$ is what one uses to define reflection and transmission coefficients in scattering and tunneling problems.

## Time Evolution and Pictures

### The evolution operator

The solution of the Schrödinger equation is a unitary operator acting on the initial state, $\lvert\psi(t)\rangle = \hat U(t,t_0)\lvert\psi(t_0)\rangle$. For a time-independent Hamiltonian it is a simple exponential; when $\hat H(t)$ does not commute with itself at different times, the exponential must be time-ordered (the Dyson series):

$$\hat U(t) = e^{-i\hat H t/\hbar} \quad (\hat H \text{ constant}), \qquad \hat U(t,t_0) = \mathcal{T}\exp\left(-\frac{i}{\hbar}\int_{t_0}^{t}\hat H(t')\,dt'\right) \quad (\text{general}).$$

Unitarity ($\hat U^\dagger\hat U = \hat 1$) preserves norms and inner products, so probabilities always sum to one and evolution is reversible.

### Schrödinger, Heisenberg and interaction pictures

Only matrix elements $\langle\phi\rvert\hat A\lvert\psi\rangle$ are measurable, so the time dependence can be placed in the states, in the operators, or split between them:

| Picture | States | Operators | Typical use |
|---------|--------|-----------|-------------|
| Schrödinger | $\lvert\psi_S(t)\rangle = \hat U(t)\lvert\psi(0)\rangle$ | Fixed, $\hat A_S$ | Wave mechanics, numerics |
| Heisenberg | Fixed, $\lvert\psi(0)\rangle$ | $\hat A_H(t) = \hat U^\dagger(t)\,\hat A_S\,\hat U(t)$ | Operator dynamics, correlation functions, QFT |
| Interaction (Dirac) | Evolve under $\hat V_I(t)$ only | Evolve under $\hat H_0$ | Perturbation theory, scattering |

In the Heisenberg picture the operators obey the **Heisenberg equation of motion**, the quantum analogue of Hamilton's equations with Poisson brackets replaced by commutators ($\{A,B\} \to [\hat A,\hat B]/i\hbar$):

$$\frac{d\hat A_H}{dt} = \frac{i}{\hbar}\,[\hat H, \hat A_H] + \left(\frac{\partial\hat A}{\partial t}\right)_H.$$

In the interaction picture with $\hat H = \hat H_0 + \hat V(t)$, states are defined by $\lvert\psi_I(t)\rangle = e^{i\hat H_0 t/\hbar}\lvert\psi_S(t)\rangle$ and obey $i\hbar\,\partial_t\lvert\psi_I\rangle = \hat V_I(t)\lvert\psi_I\rangle$ with $\hat V_I(t) = e^{i\hat H_0 t/\hbar}\,\hat V(t)\,e^{-i\hat H_0 t/\hbar}$, which isolates the effect of the perturbation.

### Ehrenfest's theorem and the classical limit

Taking expectation values of the Heisenberg equations for $\hat x$ and $\hat p$ gives

$$\frac{d\langle\hat x\rangle}{dt} = \frac{\langle\hat p\rangle}{m}, \qquad \frac{d\langle\hat p\rangle}{dt} = -\left\langle V'(\hat x)\right\rangle.$$

These reproduce Newton's law for the centroid only when $\langle V'(\hat x)\rangle \approx V'(\langle\hat x\rangle)$, i.e. when the wave packet is narrow compared with the scale on which the force varies. That is exact for free particles, uniform fields and harmonic potentials, and approximate otherwise. The harmonic trap in the [wave-packet lab](systems-and-phenomena.html#lab-wavepacket) shows the exact case, and its barrier shows the opposite one: the packet splits, and the mean position describes a place where the particle is not found. For macroscopic bodies the packets are narrow, spreading is negligible, and decoherence removes the superpositions that would spoil the picture.

## Symmetries and Conservation Laws

A symmetry is a unitary (or, for time reversal, antiunitary) transformation that commutes with the Hamiltonian. If a Hermitian operator $\hat G$ generates the symmetry through $\hat U(\alpha) = e^{-i\alpha\hat G/\hbar}$ and $[\hat G,\hat H] = 0$, the Heisenberg equation gives $d\langle\hat G\rangle/dt = 0$, the quantum form of Noether's theorem. Commuting symmetries also label energy eigenstates with good quantum numbers and produce degeneracies.

| Symmetry | Generator | Conserved quantity |
|----------|-----------|--------------------|
| Time translation | $\hat H$ | Energy |
| Spatial translation | $\hat{\mathbf p}$ | Linear momentum |
| Rotation | $\hat{\mathbf J} = \hat{\mathbf L} + \hat{\mathbf S}$ | Angular momentum |
| Spatial inversion | $\hat\Pi$ (discrete) | Parity |
| Permutation of identical particles | Exchange operator (discrete) | Bosonic/fermionic symmetry |

## Angular Momentum

### The angular momentum algebra

Any three Hermitian operators obeying

$$[\hat J_i, \hat J_j] = i\hbar\,\varepsilon_{ijk}\,\hat J_k, \qquad [\hat J^2, \hat J_i] = 0$$

are called angular momentum. From this algebra alone, using the ladder operators $\hat J_\pm = \hat J_x \pm i\hat J_y$, the spectrum follows:

$$\hat J^2|j,m\rangle = \hbar^2 j(j+1)\,|j,m\rangle, \qquad \hat J_z|j,m\rangle = \hbar m\,|j,m\rangle, \qquad m = -j, -j+1, \ldots, j,$$

$$\hat J_\pm|j,m\rangle = \hbar\sqrt{j(j+1) - m(m\pm 1)}\;|j,m\pm 1\rangle,$$

with $j \in \{0, \tfrac12, 1, \tfrac32, \ldots\}$. Only one component (conventionally $\hat J_z$) can be sharp at a time, because the components do not commute.

### Orbital angular momentum and spin

| | Orbital, $\hat{\mathbf L} = \hat{\mathbf r}\times\hat{\mathbf p}$ | Spin, $\hat{\mathbf S}$ |
|---|---|---|
| Quantum number | $\ell = 0, 1, 2, \ldots$ (integer only) | $s = 0, \tfrac12, 1, \ldots$ (fixed per particle) |
| Eigenfunctions | Spherical harmonics $Y_\ell^m(\theta,\phi)$ | Spinors, no position dependence |
| Classical analogue | Yes | None |
| Examples | Atomic orbitals s, p, d, f | Electron, proton, neutron: $s=\tfrac12$; photon: helicity $\pm 1$ |

For spin-½, $\hat{\mathbf S} = \tfrac{\hbar}{2}\boldsymbol\sigma$ with the Pauli matrices

$$\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \quad \sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}, \quad \sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}, \qquad \sigma_i\sigma_j = \delta_{ij}\hat 1 + i\,\varepsilon_{ijk}\,\sigma_k.$$

The spin component along a unit vector $\mathbf n = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)$ is $\tfrac{\hbar}{2}\,\boldsymbol\sigma\cdot\mathbf n$, with "up" eigenstate

$$|{+}\mathbf n\rangle = \cos\frac{\theta}{2}\,|{\uparrow}\rangle + e^{i\phi}\sin\frac{\theta}{2}\,|{\downarrow}\rangle.$$

The half-angles are the origin of the Bloch-sphere picture of a qubit and of the fact that a $2\pi$ rotation multiplies a spinor by $-1$ (observed in neutron interferometry).

### Addition of angular momenta

Combining two angular momenta $j_1$ and $j_2$ yields total $J = \lvert j_1 - j_2\rvert, \ldots, j_1 + j_2$; the change of basis from $\lvert j_1 m_1\rangle\lvert j_2 m_2\rangle$ to $\lvert J M\rangle$ is given by **Clebsch–Gordan coefficients**. The most important case, two spin-½ particles, splits the four-dimensional product space into a spin-1 **triplet** and a spin-0 **singlet**:

$$|1,1\rangle = |{\uparrow\uparrow}\rangle, \quad |1,0\rangle = \frac{|{\uparrow\downarrow}\rangle + |{\downarrow\uparrow}\rangle}{\sqrt 2}, \quad |1,-1\rangle = |{\downarrow\downarrow}\rangle, \qquad |0,0\rangle = \frac{|{\uparrow\downarrow}\rangle - |{\downarrow\uparrow}\rangle}{\sqrt 2}.$$

The singlet is the entangled state used in the EPR argument and in [Bell tests](bell-inequalities-and-tests.html); the triplet/singlet split also underlies exchange interactions, the helium spectrum, and hyperfine structure (including the 21 cm line of hydrogen).

## Approximation Methods

Few Hamiltonians are exactly solvable. The standard toolkit:

| Method | Applies when | Delivers |
|--------|--------------|----------|
| Time-independent perturbation theory | $\hat H = \hat H_0 + \lambda\hat V$, $\hat H_0$ solvable, $\hat V$ small | Energy shifts and corrected states |
| Degenerate perturbation theory | Same, but $\hat H_0$ has degenerate levels | Splitting of degenerate levels |
| Variational method | Good trial wave function available | Rigorous upper bound on ground-state energy |
| WKB (semiclassical) | Potential varies slowly on the scale of the local wavelength | Quantization conditions, tunneling rates |
| Time-dependent perturbation theory | Weak or brief time-dependent perturbation | Transition amplitudes and rates |
| Adiabatic approximation | $\hat H(t)$ changes slowly compared with gap frequencies | State follows instantaneous eigenstate plus Berry phase |

### Time-independent perturbation theory

Write $\hat H = \hat H_0 + \lambda\hat V$ with known non-degenerate eigenstates $\lvert n^{(0)}\rangle$ and energies $E_n^{(0)}$, and let $V_{mn} = \langle m^{(0)}\rvert\hat V\lvert n^{(0)}\rangle$. To second order in $\lambda$ (set $\lambda = 1$ at the end):

$$E_n = E_n^{(0)} + V_{nn} + \sum_{m\neq n}\frac{|V_{mn}|^2}{E_n^{(0)} - E_m^{(0)}} + \cdots, \qquad |n\rangle = |n^{(0)}\rangle + \sum_{m\neq n}\frac{V_{mn}}{E_n^{(0)} - E_m^{(0)}}\,|m^{(0)}\rangle + \cdots$$

Two consequences are worth remembering: the second-order correction to the ground state is always negative, and nearby levels "repel." The expansion is valid when $\lvert V_{mn}\rvert \ll \lvert E_n^{(0)} - E_m^{(0)}\rvert$; perturbation series in quantum mechanics are frequently asymptotic rather than convergent.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Energies of two coupled levels against their uncoupled spacing. Exact levels avoid crossing with a gap of twice the coupling; second-order perturbation theory agrees at large spacing and diverges at zero.">
<path class="grid" d="M70 249H520"/>
<text x="62" y="253" class="t2" text-anchor="end">−3</text>
<path class="grid" d="M70 216H520"/>
<text x="62" y="220" class="t2" text-anchor="end">−2</text>
<path class="grid" d="M70 183H520"/>
<text x="62" y="187" class="t2" text-anchor="end">−1</text>
<path class="grid" d="M70 150H520"/>
<text x="62" y="154" class="t2" text-anchor="end">0</text>
<path class="grid" d="M70 117H520"/>
<text x="62" y="121" class="t2" text-anchor="end">1</text>
<path class="grid" d="M70 84H520"/>
<text x="62" y="88" class="t2" text-anchor="end">2</text>
<path class="grid" d="M70 51H520"/>
<text x="62" y="55" class="t2" text-anchor="end">3</text>
<text x="70" y="288" class="t2" text-anchor="middle">−6</text>
<text x="145" y="288" class="t2" text-anchor="middle">−4</text>
<text x="220" y="288" class="t2" text-anchor="middle">−2</text>
<text x="295" y="288" class="t2" text-anchor="middle">0</text>
<text x="370" y="288" class="t2" text-anchor="middle">2</text>
<text x="445" y="288" class="t2" text-anchor="middle">4</text>
<text x="520" y="288" class="t2" text-anchor="middle">6</text>
<path class="axis" d="M70 270H520"/>
<path class="edge dash" d="M70 249.0L520 51.0M70 51.0L520 249.0"/>
<path class="s1" d="M70.0 45.6L71.9 46.4L73.7 47.2L75.6 48.0L77.5 48.8L79.4 49.5L81.2 50.3L83.1 51.1L85.0 51.9L86.9 52.7L88.8 53.4L90.6 54.2L92.5 55.0L94.4 55.8L96.2 56.5L98.1 57.3L100.0 58.1L101.9 58.8L103.8 59.6L105.6 60.4L107.5 61.1L109.4 61.9L111.2 62.7L113.1 63.4L115.0 64.2L116.9 65.0L118.8 65.7L120.6 66.5L122.5 67.2L124.4 68.0L126.2 68.7L128.1 69.5L130.0 70.3L131.9 71.0L133.8 71.8L135.6 72.5L137.5 73.2L139.4 74.0L141.2 74.7L143.1 75.5L145.0 76.2L146.9 76.9L148.8 77.7L150.6 78.4L152.5 79.1L154.4 79.9L156.2 80.6L158.1 81.3L160.0 82.0L161.9 82.8L163.8 83.5L165.6 84.2L167.5 84.9L169.4 85.6L171.2 86.3L173.1 87.0L175.0 87.7L176.9 88.4L178.8 89.1L180.6 89.8L182.5 90.5L184.4 91.2L186.2 91.9L188.1 92.6L190.0 93.2L191.9 93.9L193.8 94.6L195.6 95.2L197.5 95.9L199.4 96.5L201.2 97.2L203.1 97.8L205.0 98.5L206.9 99.1L208.8 99.7L210.6 100.3L212.5 100.9L214.4 101.5L216.2 102.2L218.1 102.7L220.0 103.3L221.9 103.9L223.8 104.5L225.6 105.0L227.5 105.6L229.4 106.2L231.2 106.7L233.1 107.2L235.0 107.7L236.9 108.2L238.8 108.8L240.6 109.2L242.5 109.7L244.4 110.2L246.2 110.6L248.1 111.1L250.0 111.5L251.9 111.9L253.8 112.3L255.6 112.7L257.5 113.1L259.4 113.5L261.2 113.8L263.1 114.1L265.0 114.5L266.9 114.8L268.8 115.0L270.6 115.3L272.5 115.5L274.4 115.8L276.2 116.0L278.1 116.2L280.0 116.3L281.9 116.5L283.8 116.6L285.6 116.7L287.5 116.8L289.4 116.9L291.2 117.0L293.1 117.0L295.0 117.0L296.9 117.0L298.8 117.0L300.6 116.9L302.5 116.8L304.4 116.7L306.2 116.6L308.1 116.5L310.0 116.3L311.9 116.2L313.8 116.0L315.6 115.8L317.5 115.5L319.4 115.3L321.2 115.0L323.1 114.8L325.0 114.5L326.9 114.1L328.8 113.8L330.6 113.5L332.5 113.1L334.4 112.7L336.2 112.3L338.1 111.9L340.0 111.5L341.9 111.1L343.8 110.6L345.6 110.2L347.5 109.7L349.4 109.2L351.2 108.8L353.1 108.2L355.0 107.7L356.9 107.2L358.8 106.7L360.6 106.2L362.5 105.6L364.4 105.0L366.2 104.5L368.1 103.9L370.0 103.3L371.9 102.7L373.7 102.2L375.6 101.5L377.5 100.9L379.4 100.3L381.3 99.7L383.1 99.1L385.0 98.5L386.9 97.8L388.8 97.2L390.6 96.5L392.5 95.9L394.4 95.2L396.3 94.6L398.1 93.9L400.0 93.2L401.9 92.6L403.8 91.9L405.6 91.2L407.5 90.5L409.4 89.8L411.2 89.1L413.1 88.4L415.0 87.7L416.9 87.0L418.8 86.3L420.6 85.6L422.5 84.9L424.4 84.2L426.2 83.5L428.1 82.8L430.0 82.0L431.9 81.3L433.8 80.6L435.6 79.9L437.5 79.1L439.4 78.4L441.3 77.7L443.1 76.9L445.0 76.2L446.9 75.5L448.8 74.7L450.6 74.0L452.5 73.2L454.4 72.5L456.2 71.8L458.1 71.0L460.0 70.3L461.9 69.5L463.8 68.7L465.6 68.0L467.5 67.2L469.4 66.5L471.2 65.7L473.1 65.0L475.0 64.2L476.9 63.4L478.8 62.7L480.6 61.9L482.5 61.1L484.4 60.4L486.3 59.6L488.1 58.8L490.0 58.1L491.9 57.3L493.8 56.5L495.6 55.8L497.5 55.0L499.4 54.2L501.2 53.4L503.1 52.7L505.0 51.9L506.9 51.1L508.8 50.3L510.6 49.5L512.5 48.8L514.4 48.0L516.2 47.2L518.1 46.4L520.0 45.6"/>
<path class="s1" d="M70.0 254.4L71.9 253.6L73.7 252.8L75.6 252.0L77.5 251.2L79.4 250.5L81.2 249.7L83.1 248.9L85.0 248.1L86.9 247.3L88.8 246.6L90.6 245.8L92.5 245.0L94.4 244.2L96.2 243.5L98.1 242.7L100.0 241.9L101.9 241.2L103.8 240.4L105.6 239.6L107.5 238.9L109.4 238.1L111.2 237.3L113.1 236.6L115.0 235.8L116.9 235.0L118.8 234.3L120.6 233.5L122.5 232.8L124.4 232.0L126.2 231.3L128.1 230.5L130.0 229.7L131.9 229.0L133.8 228.2L135.6 227.5L137.5 226.8L139.4 226.0L141.2 225.3L143.1 224.5L145.0 223.8L146.9 223.1L148.8 222.3L150.6 221.6L152.5 220.9L154.4 220.1L156.2 219.4L158.1 218.7L160.0 218.0L161.9 217.2L163.8 216.5L165.6 215.8L167.5 215.1L169.4 214.4L171.2 213.7L173.1 213.0L175.0 212.3L176.9 211.6L178.8 210.9L180.6 210.2L182.5 209.5L184.4 208.8L186.2 208.1L188.1 207.4L190.0 206.8L191.9 206.1L193.8 205.4L195.6 204.8L197.5 204.1L199.4 203.5L201.2 202.8L203.1 202.2L205.0 201.5L206.9 200.9L208.8 200.3L210.6 199.7L212.5 199.1L214.4 198.5L216.2 197.8L218.1 197.3L220.0 196.7L221.9 196.1L223.8 195.5L225.6 195.0L227.5 194.4L229.4 193.8L231.2 193.3L233.1 192.8L235.0 192.3L236.9 191.8L238.8 191.2L240.6 190.8L242.5 190.3L244.4 189.8L246.2 189.4L248.1 188.9L250.0 188.5L251.9 188.1L253.8 187.7L255.6 187.3L257.5 186.9L259.4 186.5L261.2 186.2L263.1 185.9L265.0 185.5L266.9 185.2L268.8 185.0L270.6 184.7L272.5 184.5L274.4 184.2L276.2 184.0L278.1 183.8L280.0 183.7L281.9 183.5L283.8 183.4L285.6 183.3L287.5 183.2L289.4 183.1L291.2 183.0L293.1 183.0L295.0 183.0L296.9 183.0L298.8 183.0L300.6 183.1L302.5 183.2L304.4 183.3L306.2 183.4L308.1 183.5L310.0 183.7L311.9 183.8L313.8 184.0L315.6 184.2L317.5 184.5L319.4 184.7L321.2 185.0L323.1 185.2L325.0 185.5L326.9 185.9L328.8 186.2L330.6 186.5L332.5 186.9L334.4 187.3L336.2 187.7L338.1 188.1L340.0 188.5L341.9 188.9L343.8 189.4L345.6 189.8L347.5 190.3L349.4 190.8L351.2 191.2L353.1 191.8L355.0 192.3L356.9 192.8L358.8 193.3L360.6 193.8L362.5 194.4L364.4 195.0L366.2 195.5L368.1 196.1L370.0 196.7L371.9 197.3L373.7 197.8L375.6 198.5L377.5 199.1L379.4 199.7L381.3 200.3L383.1 200.9L385.0 201.5L386.9 202.2L388.8 202.8L390.6 203.5L392.5 204.1L394.4 204.8L396.3 205.4L398.1 206.1L400.0 206.8L401.9 207.4L403.8 208.1L405.6 208.8L407.5 209.5L409.4 210.2L411.2 210.9L413.1 211.6L415.0 212.3L416.9 213.0L418.8 213.7L420.6 214.4L422.5 215.1L424.4 215.8L426.2 216.5L428.1 217.2L430.0 218.0L431.9 218.7L433.8 219.4L435.6 220.1L437.5 220.9L439.4 221.6L441.3 222.3L443.1 223.1L445.0 223.8L446.9 224.5L448.8 225.3L450.6 226.0L452.5 226.8L454.4 227.5L456.2 228.2L458.1 229.0L460.0 229.7L461.9 230.5L463.8 231.3L465.6 232.0L467.5 232.8L469.4 233.5L471.2 234.3L473.1 235.0L475.0 235.8L476.9 236.6L478.8 237.3L480.6 238.1L482.5 238.9L484.4 239.6L486.3 240.4L488.1 241.2L490.0 241.9L491.9 242.7L493.8 243.5L495.6 244.2L497.5 245.0L499.4 245.8L501.2 246.6L503.1 247.3L505.0 248.1L506.9 248.9L508.8 249.7L510.6 250.5L512.5 251.2L514.4 252.0L516.2 252.8L518.1 253.6L520.0 254.4"/>
<path class="s2 dash" d="M318.2 86.5L320.5 90.3L322.8 93.2L325.1 95.6L327.3 97.5L329.6 99.0L331.9 100.2L334.1 101.2L336.4 101.9L338.7 102.4L340.9 102.8L343.2 103.1L345.5 103.3L347.7 103.3L350.0 103.3L352.3 103.2L354.5 103.0L356.8 102.8L359.1 102.5L361.3 102.2L363.6 101.8L365.9 101.4L368.1 100.9L370.4 100.4L372.7 99.9L374.9 99.4L377.2 98.8L379.5 98.2L381.7 97.6L384.0 96.9L386.3 96.3L388.5 95.6L390.8 94.9L393.1 94.2L395.3 93.5L397.6 92.8L399.9 92.1L402.1 91.3L404.4 90.6L406.7 89.8L408.9 89.0L411.2 88.2L413.5 87.4L415.7 86.6L418.0 85.8L420.3 85.0L422.5 84.2L424.8 83.4L427.1 82.5L429.3 81.7L431.6 80.8L433.9 80.0L436.1 79.1L438.4 78.3L440.7 77.4L442.9 76.5L445.2 75.7L447.5 74.8L449.7 73.9L452.0 73.0L454.3 72.2L456.5 71.3L458.8 70.4L461.1 69.5L463.3 68.6L465.6 67.7L467.9 66.8L470.1 65.9L472.4 65.0L474.7 64.1L476.9 63.1L479.2 62.2L481.5 61.3L483.7 60.4L486.0 59.5L488.3 58.6L490.5 57.6L492.8 56.7L495.1 55.8L497.3 54.9L499.6 53.9L501.9 53.0L504.1 52.1L506.4 51.1L508.7 50.2L510.9 49.3L513.2 48.3L515.5 47.4L517.7 46.4L520.0 45.5"/><path class="s2 dash" d="M318.2 213.5L320.5 209.7L322.8 206.8L325.1 204.4L327.3 202.5L329.6 201.0L331.9 199.8L334.1 198.8L336.4 198.1L338.7 197.6L340.9 197.2L343.2 196.9L345.5 196.7L347.7 196.7L350.0 196.7L352.3 196.8L354.5 197.0L356.8 197.2L359.1 197.5L361.3 197.8L363.6 198.2L365.9 198.6L368.1 199.1L370.4 199.6L372.7 200.1L374.9 200.6L377.2 201.2L379.5 201.8L381.7 202.4L384.0 203.1L386.3 203.7L388.5 204.4L390.8 205.1L393.1 205.8L395.3 206.5L397.6 207.2L399.9 207.9L402.1 208.7L404.4 209.4L406.7 210.2L408.9 211.0L411.2 211.8L413.5 212.6L415.7 213.4L418.0 214.2L420.3 215.0L422.5 215.8L424.8 216.6L427.1 217.5L429.3 218.3L431.6 219.2L433.9 220.0L436.1 220.9L438.4 221.7L440.7 222.6L442.9 223.5L445.2 224.3L447.5 225.2L449.7 226.1L452.0 227.0L454.3 227.8L456.5 228.7L458.8 229.6L461.1 230.5L463.3 231.4L465.6 232.3L467.9 233.2L470.1 234.1L472.4 235.0L474.7 235.9L476.9 236.9L479.2 237.8L481.5 238.7L483.7 239.6L486.0 240.5L488.3 241.4L490.5 242.4L492.8 243.3L495.1 244.2L497.3 245.1L499.6 246.1L501.9 247.0L504.1 247.9L506.4 248.9L508.7 249.8L510.9 250.7L513.2 251.7L515.5 252.6L517.7 253.6L520.0 254.5"/>
<path class="s2 dash" d="M271.8 86.5L269.5 90.3L267.2 93.2L264.9 95.6L262.7 97.5L260.4 99.0L258.1 100.2L255.9 101.2L253.6 101.9L251.3 102.4L249.1 102.8L246.8 103.1L244.5 103.3L242.3 103.3L240.0 103.3L237.7 103.2L235.5 103.0L233.2 102.8L230.9 102.5L228.7 102.2L226.4 101.8L224.1 101.4L221.9 100.9L219.6 100.4L217.3 99.9L215.1 99.4L212.8 98.8L210.5 98.2L208.3 97.6L206.0 96.9L203.7 96.3L201.5 95.6L199.2 94.9L196.9 94.2L194.7 93.5L192.4 92.8L190.1 92.1L187.9 91.3L185.6 90.6L183.3 89.8L181.1 89.0L178.8 88.2L176.5 87.4L174.3 86.6L172.0 85.8L169.7 85.0L167.5 84.2L165.2 83.4L162.9 82.5L160.7 81.7L158.4 80.8L156.1 80.0L153.9 79.1L151.6 78.3L149.3 77.4L147.1 76.5L144.8 75.7L142.5 74.8L140.3 73.9L138.0 73.0L135.7 72.2L133.5 71.3L131.2 70.4L128.9 69.5L126.7 68.6L124.4 67.7L122.1 66.8L119.9 65.9L117.6 65.0L115.3 64.1L113.1 63.1L110.8 62.2L108.5 61.3L106.3 60.4L104.0 59.5L101.7 58.6L99.5 57.6L97.2 56.7L94.9 55.8L92.7 54.9L90.4 53.9L88.1 53.0L85.9 52.1L83.6 51.1L81.3 50.2L79.1 49.3L76.8 48.3L74.5 47.4L72.3 46.4L70.0 45.5"/><path class="s2 dash" d="M271.8 213.5L269.5 209.7L267.2 206.8L264.9 204.4L262.7 202.5L260.4 201.0L258.1 199.8L255.9 198.8L253.6 198.1L251.3 197.6L249.1 197.2L246.8 196.9L244.5 196.7L242.3 196.7L240.0 196.7L237.7 196.8L235.5 197.0L233.2 197.2L230.9 197.5L228.7 197.8L226.4 198.2L224.1 198.6L221.9 199.1L219.6 199.6L217.3 200.1L215.1 200.6L212.8 201.2L210.5 201.8L208.3 202.4L206.0 203.1L203.7 203.7L201.5 204.4L199.2 205.1L196.9 205.8L194.7 206.5L192.4 207.2L190.1 207.9L187.9 208.7L185.6 209.4L183.3 210.2L181.1 211.0L178.8 211.8L176.5 212.6L174.3 213.4L172.0 214.2L169.7 215.0L167.5 215.8L165.2 216.6L162.9 217.5L160.7 218.3L158.4 219.2L156.1 220.0L153.9 220.9L151.6 221.7L149.3 222.6L147.1 223.5L144.8 224.3L142.5 225.2L140.3 226.1L138.0 227.0L135.7 227.8L133.5 228.7L131.2 229.6L128.9 230.5L126.7 231.4L124.4 232.3L122.1 233.2L119.9 234.1L117.6 235.0L115.3 235.9L113.1 236.9L110.8 237.8L108.5 238.7L106.3 239.6L104.0 240.5L101.7 241.4L99.5 242.4L97.2 243.3L94.9 244.2L92.7 245.1L90.4 246.1L88.1 247.0L85.9 247.9L83.6 248.9L81.3 249.8L79.1 250.7L76.8 251.7L74.5 252.6L72.3 253.6L70.0 254.5"/>
<path class="edge" d="M295.0 117.0V183.0M290.0 117.0h10M290.0 183.0h10"/>
<text x="295.0" y="108" text-anchor="middle">gap 2v</text>
<text x="295" y="308" class="t2" text-anchor="middle">spacing of the uncoupled levels Δ (units of v)</text>
<text x="16" y="18" class="t2">energy (units of v)</text>
<path class="s1" d="M545 90h28"/>
<text x="582" y="95">exact</text>
<path class="s2 dash" d="M545 122h28"/>
<text x="582" y="127">second order</text>
<path class="edge dash" d="M545 154h28"/>
<text x="582" y="159">no coupling</text>
</svg>
<figcaption>Two levels $\pm\Delta/2$ coupled by a matrix element $v$. The exact energies $\pm\sqrt{\Delta^2/4 + v^2}$ never cross. Second-order theory, $\pm(\Delta/2 + v^2/\Delta)$, is excellent for $\lvert\Delta\rvert \gtrsim 4v$ and diverges at $\Delta = 0$, where the levels are degenerate and $v$ must be diagonalized instead.</figcaption>
</figure>

**Degenerate levels.** If $E_n^{(0)}$ is degenerate, the denominators vanish. The fix is to diagonalize $\hat V$ within the degenerate subspace first; its eigenvalues are the first-order shifts and its eigenvectors the correct zeroth-order states. The linear Stark effect in hydrogen and the Zeeman splitting of atomic levels are standard examples.

### Variational principle

For any normalizable trial state, the energy expectation value bounds the true ground-state energy from above:

$$E_0 \leq \frac{\langle\psi_{\text{trial}}|\hat H|\psi_{\text{trial}}\rangle}{\langle\psi_{\text{trial}}|\psi_{\text{trial}}\rangle}.$$

Minimizing over a parameterized family gives the best estimate within that family. The same principle drives Hartree–Fock, variational Monte Carlo, neural-network wave functions, and the variational quantum eigensolver (see [Computational Methods](qm-computational-methods.html) and [Near-Term Algorithms](../../technology/quantumcomputing.html#algorithms-for-todays-quantum-computers)).

### WKB approximation

When the local de Broglie wavelength $\lambda(x) = h/p(x)$, with $p(x) = \sqrt{2m(E - V(x))}$, changes slowly, the wave function is approximately

$$\psi(x) \approx \frac{C}{\sqrt{p(x)}}\exp\left(\pm\frac{i}{\hbar}\int^x p(x')\,dx'\right).$$

In classically forbidden regions $p$ becomes imaginary and the solution decays; the transmission probability through a barrier between turning points $x_1$ and $x_2$ is

$$T \approx \exp\left(-\frac{2}{\hbar}\int_{x_1}^{x_2}\sqrt{2m\,(V(x) - E)}\;dx\right),$$

the formula behind [Gamow's theory](systems-and-phenomena.html#tunneling) of alpha decay, field emission, and scanning tunneling microscopy. Matching at turning points gives the Bohr–Sommerfeld rule $\oint p\,dx = 2\pi\hbar\,(n + \tfrac12)$.

### Time-dependent perturbation theory and Fermi's golden rule

For $\hat H = \hat H_0 + \hat V(t)$, the first-order amplitude to go from $\lvert i\rangle$ to $\lvert f\rangle$ is

$$c_f^{(1)}(t) = -\frac{i}{\hbar}\int_0^t \langle f|\hat V(t')|i\rangle\,e^{i\omega_{fi}t'}\,dt', \qquad \omega_{fi} = \frac{E_f - E_i}{\hbar}.$$

For a constant (or harmonic) perturbation coupling to a continuum of final states, $\lvert c_f\rvert^2$ grows linearly in time at long times, giving a constant **transition rate**, **Fermi's golden rule**:

$$\Gamma_{i\to f} = \frac{2\pi}{\hbar}\,\left|\langle f|\hat V|i\rangle\right|^2\,\rho(E_f),$$

where $\rho(E_f)$ is the density of final states at the energy allowed by conservation (for a harmonic perturbation at frequency $\omega$, $E_f = E_i \pm \hbar\omega$). It is a rate, not a probability, and it governs spontaneous and stimulated emission, beta decay, photoemission, and scattering cross sections in the Born approximation.

## Decoherence

Decoherence is a physical process, not an interpretation. It follows from ordinary unitary dynamics applied to a system *together with* its environment, and its predictions for timescales and loss of fringe visibility have been measured. It explains why interference between macroscopically distinct states is never seen; on its own it does not explain why a single definite outcome occurs (that is the measurement problem, below).

### Mechanism

```mermaid
sequenceDiagram
    participant S as System
    participant E as Environment
    Note over S: Coherent superposition of states 0 and 1
    S->>E: Interaction (scattered photons, gas molecules, phonons)
    Note over S,E: Joint state entangled: each branch tagged by an environment record
    E-->>E: Records E0 and E1 become orthogonal
    Note over S: Reduced state: off-diagonal terms vanish, looks like a classical mixture
```

A system in $\alpha\lvert 0\rangle + \beta\lvert 1\rangle$ interacts with its surroundings, and each branch becomes correlated with a different environmental state. Tracing out the environment gives the system's reduced density matrix (see [Advanced Formalism](qm-advanced-formalism.html#density-matrices-and-mixed-states)):

$$\rho_S = \mathrm{Tr}_E\,|\Psi\rangle\langle\Psi| = \begin{pmatrix} |\alpha|^2 & \alpha\beta^*\langle E_1|E_0\rangle \\ \alpha^*\beta\,\langle E_0|E_1\rangle & |\beta|^2 \end{pmatrix}.$$

As the environment records which-state information, $\langle E_0\vert E_1\rangle \to 0$ and the coherences vanish. Interference could in principle be restored only by recovering and reversing everything the environment learned, which is practically impossible for a macroscopic environment.

<figure class="fig">
<svg viewBox="0 0 720 298" role="img" aria-label="Three interference patterns with environment overlap 1, 0.5 and 0. The fringes fade as the overlap falls, and the off-diagonal elements of the density matrix fall from 0.5 to 0.">
<text x="124.0" y="24" class="th" text-anchor="middle">No record</text>
<path class="w1" d="M20.0 188.6L20.9 188.1L21.7 187.6L22.6 187.1L23.5 186.5L24.3 185.9L25.2 185.3L26.1 184.6L26.9 184.0L27.8 183.5L28.7 183.0L29.5 182.5L30.4 182.2L31.3 182.0L32.1 181.9L33.0 181.9L33.9 182.1L34.7 182.4L35.6 182.9L36.5 183.4L37.3 184.1L38.2 184.9L39.1 185.7L39.9 186.6L40.8 187.4L41.7 188.2L42.5 188.9L43.4 189.5L44.3 189.8L45.1 190.0L46.0 189.9L46.9 189.5L47.7 188.8L48.6 187.7L49.5 186.3L50.3 184.5L51.2 182.5L52.1 180.1L52.9 177.5L53.8 174.7L54.7 171.7L55.5 168.7L56.4 165.7L57.3 162.8L58.1 160.1L59.0 157.7L59.9 155.6L60.7 153.9L61.6 152.8L62.5 152.2L63.3 152.2L64.2 152.8L65.1 154.0L65.9 155.8L66.8 158.1L67.7 161.0L68.5 164.2L69.4 167.7L70.3 171.4L71.1 175.1L72.0 178.7L72.9 182.1L73.7 185.0L74.6 187.4L75.5 189.0L76.3 189.9L77.2 189.9L78.1 188.8L78.9 186.8L79.8 183.7L80.7 179.6L81.5 174.5L82.4 168.5L83.3 161.9L84.1 154.6L85.0 146.9L85.9 139.0L86.7 131.2L87.6 123.6L88.5 116.4L89.3 110.0L90.2 104.4L91.1 99.9L91.9 96.7L92.8 94.9L93.7 94.5L94.5 95.6L95.4 98.2L96.3 102.1L97.1 107.4L98.0 113.9L98.9 121.3L99.7 129.4L100.6 138.0L101.5 146.8L102.3 155.5L103.2 163.7L104.1 171.3L104.9 177.9L105.8 183.2L106.7 187.1L107.5 189.4L108.4 190.0L109.3 188.7L110.1 185.7L111.0 180.9L111.9 174.5L112.7 166.6L113.6 157.5L114.5 147.3L115.3 136.5L116.2 125.3L117.1 114.0L117.9 103.1L118.8 92.8L119.7 83.4L120.5 75.4L121.4 68.8L122.3 64.0L123.1 61.0L124.0 60.0L124.9 61.0L125.7 64.0L126.6 68.8L127.5 75.4L128.3 83.4L129.2 92.8L130.1 103.1L130.9 114.0L131.8 125.3L132.7 136.5L133.5 147.3L134.4 157.5L135.3 166.6L136.1 174.5L137.0 180.9L137.9 185.7L138.7 188.7L139.6 190.0L140.5 189.4L141.3 187.1L142.2 183.2L143.1 177.9L143.9 171.3L144.8 163.7L145.7 155.5L146.5 146.8L147.4 138.0L148.3 129.4L149.1 121.3L150.0 113.9L150.9 107.4L151.7 102.1L152.6 98.2L153.5 95.6L154.3 94.5L155.2 94.9L156.1 96.7L156.9 99.9L157.8 104.4L158.7 110.0L159.5 116.4L160.4 123.6L161.3 131.2L162.1 139.0L163.0 146.9L163.9 154.6L164.7 161.9L165.6 168.5L166.5 174.5L167.3 179.6L168.2 183.7L169.1 186.8L169.9 188.8L170.8 189.9L171.7 189.9L172.5 189.0L173.4 187.4L174.3 185.0L175.1 182.1L176.0 178.7L176.9 175.1L177.7 171.4L178.6 167.7L179.5 164.2L180.3 161.0L181.2 158.1L182.1 155.8L182.9 154.0L183.8 152.8L184.7 152.2L185.5 152.2L186.4 152.8L187.3 153.9L188.1 155.6L189.0 157.7L189.9 160.1L190.7 162.8L191.6 165.7L192.5 168.7L193.3 171.7L194.2 174.7L195.1 177.5L195.9 180.1L196.8 182.5L197.7 184.5L198.5 186.3L199.4 187.7L200.3 188.8L201.1 189.5L202.0 189.9L202.9 190.0L203.7 189.8L204.6 189.5L205.5 188.9L206.3 188.2L207.2 187.4L208.1 186.6L208.9 185.7L209.8 184.9L210.7 184.1L211.5 183.4L212.4 182.9L213.3 182.4L214.1 182.1L215.0 181.9L215.9 181.9L216.7 182.0L217.6 182.2L218.5 182.5L219.3 183.0L220.2 183.5L221.1 184.0L221.9 184.6L222.8 185.3L223.7 185.9L224.5 186.5L225.4 187.1L226.3 187.6L227.1 188.1L228.0 188.6L228.0 190L20.0 190Z"/>
<path class="axis" d="M20 190H228"/>
<text x="124.0" y="212" class="t2" text-anchor="middle">environment overlap 1</text>
<rect class="box" x="92" y="226" width="32" height="32"/>
<rect class="fa" x="93" y="227" width="30" height="30" opacity="0.55"/>
<text x="108" y="247" text-anchor="middle">0.5</text>
<rect class="box" x="124" y="226" width="32" height="32"/>
<rect class="fa" x="125" y="227" width="30" height="30" opacity="0.55"/>
<text x="140" y="247" text-anchor="middle">0.5</text>
<rect class="box" x="92" y="258" width="32" height="32"/>
<rect class="fa" x="93" y="259" width="30" height="30" opacity="0.55"/>
<text x="108" y="279" text-anchor="middle">0.5</text>
<rect class="box" x="124" y="258" width="32" height="32"/>
<rect class="fa" x="125" y="259" width="30" height="30" opacity="0.55"/>
<text x="140" y="279" text-anchor="middle">0.5</text>
<text x="360.0" y="24" class="th" text-anchor="middle">Partial record</text>
<path class="w1" d="M256.0 188.3L256.9 188.0L257.7 187.7L258.6 187.3L259.5 187.0L260.3 186.6L261.2 186.2L262.1 185.8L262.9 185.4L263.8 185.0L264.7 184.7L265.5 184.4L266.4 184.1L267.3 183.9L268.1 183.8L269.0 183.7L269.9 183.6L270.7 183.7L271.6 183.8L272.5 183.9L273.3 184.1L274.2 184.4L275.1 184.6L275.9 184.9L276.8 185.2L277.7 185.4L278.5 185.6L279.4 185.7L280.3 185.7L281.1 185.6L282.0 185.3L282.9 184.9L283.7 184.3L284.6 183.6L285.5 182.6L286.3 181.5L287.2 180.3L288.1 178.8L288.9 177.3L289.8 175.6L290.7 173.9L291.5 172.1L292.4 170.3L293.3 168.6L294.1 166.9L295.0 165.4L295.9 164.1L296.7 162.9L297.6 162.0L298.5 161.4L299.3 161.1L300.2 161.0L301.1 161.3L301.9 161.8L302.8 162.7L303.7 163.7L304.5 165.0L305.4 166.3L306.3 167.8L307.1 169.3L308.0 170.7L308.9 172.0L309.7 173.0L310.6 173.8L311.5 174.2L312.3 174.2L313.2 173.8L314.1 172.9L314.9 171.4L315.8 169.4L316.7 167.0L317.5 164.0L318.4 160.6L319.3 156.8L320.1 152.8L321.0 148.5L321.9 144.1L322.7 139.7L323.6 135.5L324.5 131.5L325.3 127.9L326.2 124.7L327.1 122.0L327.9 120.0L328.8 118.6L329.7 118.0L330.5 118.2L331.4 119.1L332.3 120.7L333.1 122.9L334.0 125.8L334.9 129.1L335.7 132.8L336.6 136.7L337.5 140.8L338.3 144.8L339.2 148.6L340.1 152.0L340.9 155.0L341.8 157.4L342.7 159.0L343.5 159.9L344.4 159.9L345.3 159.1L346.1 157.3L347.0 154.7L347.9 151.2L348.7 147.1L349.6 142.3L350.5 137.1L351.3 131.5L352.2 125.8L353.1 120.0L353.9 114.4L354.8 109.2L355.7 104.4L356.5 100.3L357.4 97.0L358.3 94.5L359.1 93.0L360.0 92.5L360.9 93.0L361.7 94.5L362.6 97.0L363.5 100.3L364.3 104.4L365.2 109.2L366.1 114.4L366.9 120.0L367.8 125.8L368.7 131.5L369.5 137.1L370.4 142.3L371.3 147.1L372.1 151.2L373.0 154.7L373.9 157.3L374.7 159.1L375.6 159.9L376.5 159.9L377.3 159.0L378.2 157.4L379.1 155.0L379.9 152.0L380.8 148.6L381.7 144.8L382.5 140.8L383.4 136.7L384.3 132.8L385.1 129.1L386.0 125.8L386.9 122.9L387.7 120.7L388.6 119.1L389.5 118.2L390.3 118.0L391.2 118.6L392.1 120.0L392.9 122.0L393.8 124.7L394.7 127.9L395.5 131.5L396.4 135.5L397.3 139.7L398.1 144.1L399.0 148.5L399.9 152.8L400.7 156.8L401.6 160.6L402.5 164.0L403.3 167.0L404.2 169.4L405.1 171.4L405.9 172.9L406.8 173.8L407.7 174.2L408.5 174.2L409.4 173.8L410.3 173.0L411.1 172.0L412.0 170.7L412.9 169.3L413.7 167.8L414.6 166.3L415.5 165.0L416.3 163.7L417.2 162.7L418.1 161.8L418.9 161.3L419.8 161.0L420.7 161.1L421.5 161.4L422.4 162.0L423.3 162.9L424.1 164.1L425.0 165.4L425.9 166.9L426.7 168.6L427.6 170.3L428.5 172.1L429.3 173.9L430.2 175.6L431.1 177.3L431.9 178.8L432.8 180.3L433.7 181.5L434.5 182.6L435.4 183.6L436.3 184.3L437.1 184.9L438.0 185.3L438.9 185.6L439.7 185.7L440.6 185.7L441.5 185.6L442.3 185.4L443.2 185.2L444.1 184.9L444.9 184.6L445.8 184.4L446.7 184.1L447.5 183.9L448.4 183.8L449.3 183.7L450.1 183.6L451.0 183.7L451.9 183.8L452.7 183.9L453.6 184.1L454.5 184.4L455.3 184.7L456.2 185.0L457.1 185.4L457.9 185.8L458.8 186.2L459.7 186.6L460.5 187.0L461.4 187.3L462.3 187.7L463.1 188.0L464.0 188.3L464.0 190L256.0 190Z"/>
<path class="axis" d="M256 190H464"/>
<text x="360.0" y="212" class="t2" text-anchor="middle">environment overlap 0.5</text>
<rect class="box" x="328" y="226" width="32" height="32"/>
<rect class="fa" x="329" y="227" width="30" height="30" opacity="0.55"/>
<text x="344" y="247" text-anchor="middle">0.5</text>
<rect class="box" x="360" y="226" width="32" height="32"/>
<rect class="fa" x="361" y="227" width="30" height="30" opacity="0.28"/>
<text x="376" y="247" class="t2" text-anchor="middle">0.25</text>
<rect class="box" x="328" y="258" width="32" height="32"/>
<rect class="fa" x="329" y="259" width="30" height="30" opacity="0.28"/>
<text x="344" y="279" class="t2" text-anchor="middle">0.25</text>
<rect class="box" x="360" y="258" width="32" height="32"/>
<rect class="fa" x="361" y="259" width="30" height="30" opacity="0.55"/>
<text x="376" y="279" text-anchor="middle">0.5</text>
<text x="596.0" y="24" class="th" text-anchor="middle">Perfect record</text>
<path class="w1" d="M492.0 188.0L492.9 187.8L493.7 187.7L494.6 187.6L495.5 187.4L496.3 187.3L497.2 187.1L498.1 187.0L498.9 186.8L499.8 186.6L500.7 186.5L501.5 186.3L502.4 186.1L503.3 185.9L504.1 185.6L505.0 185.4L505.9 185.2L506.7 184.9L507.6 184.7L508.5 184.4L509.3 184.1L510.2 183.8L511.1 183.5L511.9 183.2L512.8 182.9L513.7 182.6L514.5 182.2L515.4 181.9L516.3 181.5L517.1 181.1L518.0 180.7L518.9 180.3L519.7 179.9L520.6 179.5L521.5 179.0L522.3 178.6L523.2 178.1L524.1 177.6L524.9 177.1L525.8 176.6L526.7 176.0L527.5 175.5L528.4 174.9L529.3 174.4L530.1 173.8L531.0 173.2L531.9 172.6L532.7 171.9L533.6 171.3L534.5 170.7L535.3 170.0L536.2 169.3L537.1 168.6L537.9 167.9L538.8 167.2L539.7 166.5L540.5 165.7L541.4 165.0L542.3 164.2L543.1 163.4L544.0 162.6L544.9 161.8L545.7 161.0L546.6 160.2L547.5 159.4L548.3 158.6L549.2 157.8L550.1 156.9L550.9 156.1L551.8 155.2L552.7 154.4L553.5 153.5L554.4 152.6L555.3 151.8L556.1 150.9L557.0 150.1L557.9 149.2L558.7 148.3L559.6 147.5L560.5 146.6L561.3 145.8L562.2 144.9L563.1 144.1L563.9 143.2L564.8 142.4L565.7 141.6L566.5 140.8L567.4 140.0L568.3 139.2L569.1 138.4L570.0 137.6L570.9 136.9L571.7 136.2L572.6 135.4L573.5 134.7L574.3 134.1L575.2 133.4L576.1 132.8L576.9 132.1L577.8 131.5L578.7 131.0L579.5 130.4L580.4 129.9L581.3 129.4L582.1 128.9L583.0 128.4L583.9 128.0L584.7 127.6L585.6 127.2L586.5 126.9L587.3 126.5L588.2 126.3L589.1 126.0L589.9 125.8L590.8 125.6L591.7 125.4L592.5 125.2L593.4 125.1L594.3 125.1L595.1 125.0L596.0 125.0L596.9 125.0L597.7 125.1L598.6 125.1L599.5 125.2L600.3 125.4L601.2 125.6L602.1 125.8L602.9 126.0L603.8 126.3L604.7 126.5L605.5 126.9L606.4 127.2L607.3 127.6L608.1 128.0L609.0 128.4L609.9 128.9L610.7 129.4L611.6 129.9L612.5 130.4L613.3 131.0L614.2 131.5L615.1 132.1L615.9 132.8L616.8 133.4L617.7 134.1L618.5 134.7L619.4 135.4L620.3 136.2L621.1 136.9L622.0 137.6L622.9 138.4L623.7 139.2L624.6 140.0L625.5 140.8L626.3 141.6L627.2 142.4L628.1 143.2L628.9 144.1L629.8 144.9L630.7 145.8L631.5 146.6L632.4 147.5L633.3 148.3L634.1 149.2L635.0 150.1L635.9 150.9L636.7 151.8L637.6 152.6L638.5 153.5L639.3 154.4L640.2 155.2L641.1 156.1L641.9 156.9L642.8 157.8L643.7 158.6L644.5 159.4L645.4 160.2L646.3 161.0L647.1 161.8L648.0 162.6L648.9 163.4L649.7 164.2L650.6 165.0L651.5 165.7L652.3 166.5L653.2 167.2L654.1 167.9L654.9 168.6L655.8 169.3L656.7 170.0L657.5 170.7L658.4 171.3L659.3 171.9L660.1 172.6L661.0 173.2L661.9 173.8L662.7 174.4L663.6 174.9L664.5 175.5L665.3 176.0L666.2 176.6L667.1 177.1L667.9 177.6L668.8 178.1L669.7 178.6L670.5 179.0L671.4 179.5L672.3 179.9L673.1 180.3L674.0 180.7L674.9 181.1L675.7 181.5L676.6 181.9L677.5 182.2L678.3 182.6L679.2 182.9L680.1 183.2L680.9 183.5L681.8 183.8L682.7 184.1L683.5 184.4L684.4 184.7L685.3 184.9L686.1 185.2L687.0 185.4L687.9 185.6L688.7 185.9L689.6 186.1L690.5 186.3L691.3 186.5L692.2 186.6L693.1 186.8L693.9 187.0L694.8 187.1L695.7 187.3L696.5 187.4L697.4 187.6L698.3 187.7L699.1 187.8L700.0 188.0L700.0 190L492.0 190Z"/>
<path class="axis" d="M492 190H700"/>
<text x="596.0" y="212" class="t2" text-anchor="middle">environment overlap 0</text>
<rect class="box" x="564" y="226" width="32" height="32"/>
<rect class="fa" x="565" y="227" width="30" height="30" opacity="0.55"/>
<text x="580" y="247" text-anchor="middle">0.5</text>
<rect class="box" x="596" y="226" width="32" height="32"/>
<text x="612" y="247" class="t2" text-anchor="middle">0</text>
<rect class="box" x="564" y="258" width="32" height="32"/>
<text x="580" y="279" class="t2" text-anchor="middle">0</text>
<rect class="box" x="596" y="258" width="32" height="32"/>
<rect class="fa" x="597" y="259" width="30" height="30" opacity="0.55"/>
<text x="612" y="279" text-anchor="middle">0.5</text>
</svg>
<figcaption>Two-path interference (top) and the reduced density matrix of an equal superposition (bottom) as the environment learns which path was taken. The off-diagonal terms scale with the overlap $\langle E_0\vert E_1\rangle$ of the two environment records, and the fringe contrast equals its magnitude. The diagonal, meaning the path probabilities, never changes.</figcaption>
</figure>

The interaction also selects a preferred **pointer basis**: the states that are least disturbed by the coupling (for macroscopic objects, typically well-localized positions), which is why the classical world appears in position rather than in arbitrary superpositions.

### Master equation and timescales

For a system coupled through operators $\hat S_\alpha$ to a large Markovian environment, the reduced dynamics take the form

$$\frac{d\rho_S}{dt} = -\frac{i}{\hbar}\,[\hat H_S, \rho_S] - \sum_\alpha \gamma_\alpha\,\big[\hat S_\alpha, [\hat S_\alpha, \rho_S]\big],$$

a special case of the Lindblad equation (see [Advanced Formalism](qm-advanced-formalism.html#open-quantum-systems-and-the-lindblad-equation)). The commutator is unitary evolution; the double commutator damps off-diagonal elements in the eigenbasis of $\hat S_\alpha$. For a particle of mass $m$ in a thermal environment at temperature $T$ (the Caldeira–Leggett model), Zurek's estimate for the decoherence time of a superposition of two positions separated by $\Delta x$ is

$$\tau_D \approx \tau_R\left(\frac{\lambda_{\text{th}}}{\Delta x}\right)^2, \qquad \lambda_{\text{th}} = \frac{\hbar}{\sqrt{2mk_BT}},$$

where $\tau_R$ is the classical relaxation (friction) time. For $m = 1\ \mathrm{g}$, $T = 300\ \mathrm{K}$ and $\Delta x = 1\ \mathrm{cm}$, $\lambda_{\text{th}} \approx 4\times10^{-23}\ \mathrm{m}$ and $\tau_D/\tau_R \approx 10^{-41}$: macroscopic superpositions decohere essentially instantaneously even when friction is negligible, while isolated microscopic systems can stay coherent for long times.

### Experimental observations

- **Cavity QED (1996).** Haroche's group at ENS Paris prepared a microwave field in a superposition of two coherent states ("Schrödinger cat" states) and watched the coherence decay faster for larger separations, as decoherence theory predicts.
- **Molecule interferometry (2004).** Vienna experiments with C<sub>70</sub> fullerenes showed interference fringes disappearing as the molecules were heated and emitted enough thermal photons to reveal their path.
- **Quantum hardware.** Qubit $T_1$ (energy relaxation) and $T_2$ (dephasing) times are decoherence times, and extending them is the central engineering problem of [quantum computing](qm-computing.html#decoherence-why-quantum-computers-are-hard).

### Quantum Zeno effect

Repeated measurement can inhibit evolution. For short times the survival probability of an initial state falls quadratically, $P(t) \approx 1 - (\Delta H\,t/\hbar)^2$, where $\Delta H$ is the energy spread. Dividing an interval $t$ into $N$ projective measurements gives

$$P_N(t) \approx \left[1 - \left(\frac{\Delta H\,t}{\hbar N}\right)^2\right]^N \longrightarrow 1 \quad \text{as } N \to \infty.$$

Itano and collaborators demonstrated the effect in 1990 by interrupting an RF-driven transition in trapped beryllium ions with laser pulses. In the opposite regime, the anti-Zeno effect, measurement accelerates decay. The same physics appears as measurement-induced dynamics in monitored quantum circuits (see [Research Frontiers](qm-research-frontiers.html#measurement-induced-phenomena)).

## The Measurement Problem and Interpretations

The previous section is settled physics; this one is not. Unitary evolution of system plus apparatus plus environment produces an entangled superposition of all outcomes. Decoherence makes the branches effectively non-interfering, but the global state is still a superposition, and nothing in the linear dynamics selects the single outcome that is actually recorded. The measurement problem is the question of how to reconcile the two rules in the diagram at the top of this page:

- What physical process, if any, counts as a measurement?
- Is the state update ("collapse") a physical event, an update of information, or an illusion?
- Why are outcomes definite, and why do their frequencies follow the Born rule?

### Interpretations compared

Most interpretations are empirically equivalent to standard quantum mechanics. Objective-collapse models are the exception: they modify the dynamics and are therefore testable.

| Approach | Is the wave function real? | Collapse? | Deterministic? | Key idea / status |
|----------|---------------------------|-----------|----------------|-------------------|
| Copenhagen | Instrumental; classical apparatus assumed | Yes, at measurement | No | The operational textbook view |
| Many-worlds (Everett) | Yes | No; all branches persist | Yes | Decoherent branches; Born rule derivation debated |
| De Broglie–Bohm (pilot wave) | Yes, plus particle positions | No (effective) | Yes, explicitly nonlocal | Definite trajectories; hard to make relativistic |
| Objective collapse (GRW, CSL, Diósi–Penrose) | Yes | Yes, spontaneous and physical | No | Modifies Schrödinger dynamics; being experimentally constrained |
| QBism / epistemic views | No; encodes an agent's beliefs | Belief update | No | Probabilities are personal and Bayesian |
| Relational QM | States are relative to other systems | Relative | No | No observer-independent state |
| Consistent (decoherent) histories | Yes, as a tool for assigning probabilities to histories | No | No | Probabilities for sets of consistent histories |

**Testing collapse models.** Spontaneous-collapse models predict tiny departures from quantum mechanics: extra heating, spontaneous radiation from charged particles, and a mass-dependent limit on interference. Matter-wave interferometry with ever larger molecules, levitated nanoparticles and optomechanical systems, and low-background X-ray searches constrain their parameters. The 2026 Vienna interference experiment with sodium clusters above 170,000 Da ([*Nature* 649, 866](https://arxiv.org/abs/2507.21211)) is the heaviest matter-wave test so far. An underground measurement at Gran Sasso (Donadi et al., *Nature Physics*, 2021) ruled out the natural, parameter-free version of the Diósi–Penrose gravity-related collapse model. Wigner's-friend-type no-go theorems (2018–2020) add further constraints on what combinations of assumptions an interpretation can keep.

## See also

- [Systems & Phenomena](systems-and-phenomena.html): this formalism applied to the box, the oscillator, hydrogen and tunnelling.
- [Bell's Theorem](bell-inequalities-and-tests.html): spin measurements on the singlet state, and why local hidden variables fail.
- [Advanced Formalism](qm-advanced-formalism.html): density matrices, rigged Hilbert spaces, path integrals and Lindblad dynamics.
- [Quantum Field Theory](../quantum-field-theory.html): the Heisenberg picture extended to fields.
- [Classical Mechanics](../classical-mechanics/): Poisson brackets and the classical limit of these equations.
