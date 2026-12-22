---
layout: docs
title: "Mathematics: Fourier Analysis & Signals"
description: "Signals as sums of oscillations: Fourier series and transforms, uncertainty, sampling, the FFT, convolution, filters, windows and wavelets."
permalink: /docs/math/fourier-and-signals.html
---

Fourier analysis rewrites a function as a sum of pure oscillations. The rewriting is worth the trouble for one reason: sinusoids pass through any linear, time-invariant system with their shape unchanged. An echo, a blur, a filter circuit or a diffusion equation only rescales and shifts each frequency. A hard problem about functions becomes a separate multiplication for each frequency.

This page goes from periodic functions to sampled data, and ends with the practical matters of using an FFT: aliasing, leakage, windows and filters.

## Fourier series

Think of a function as a vector with one component per point. The inner product $\langle f,g\rangle = \frac1\pi\int_0^{2\pi}f(t)\,g(t)\,dt$ makes the functions $\cos nt$ and $\sin nt$ ($n\ge1$) mutually perpendicular with unit length. To find the component of $f$ along one of them, project:

$$f(t) = \frac{a_0}2+\sum_{n=1}^\infty\bigl(a_n\cos nt+b_n\sin nt\bigr),\qquad a_n = \frac1\pi\int_0^{2\pi}f\cos nt\,dt,\quad b_n = \frac1\pi\int_0^{2\pi}f\sin nt\,dt.$$

The complex form is the same thing with less writing. Since $e^{int} = \cos nt+i\sin nt$,

$$f(t) = \sum_{n=-\infty}^{\infty}c_n\,e^{int},\qquad c_n = \frac1{2\pi}\int_0^{2\pi}f(t)\,e^{-int}\,dt.$$

Each term is a point moving round a circle of radius $\lvert c_n\rvert$ at $n$ turns per period, and the sum chains the circles together.

**Worked example: the square wave.** Let $f=1$ on $(0,\pi)$ and $-1$ on $(\pi,2\pi)$. It is odd, so every $a_n=0$, and

$$b_n = \frac2\pi\int_0^\pi\sin nt\,dt = \frac{2}{\pi n}(1-\cos n\pi) = \begin{cases}4/(\pi n) & n\text{ odd}\\ 0 & n\text{ even.}\end{cases}$$

{% include lab.html id="fourier-series" title="Building a wave from circles" caption="Add harmonics to the square wave: the ringing beside the jump gets narrower but not shorter. Compare the triangle, which is nearly perfect after three terms. Turn on Fejér averaging, which tapers the high harmonics, and the overshoot disappears at the cost of a softer edge. Draw on the right-hand plot to analyse a wave of your own." %}

### Smoothness decides how fast the series converges

| Worst feature of $f$ | Coefficients decay as | Example |
|---|---|---|
| Jump | $1/n$ | Square, sawtooth |
| Corner (jump in $f'$) | $1/n^2$ | Triangle, rectified sine |
| Jump in $f^{(k)}$ | $1/n^{k+1}$ | |
| None (analytic) | Exponentially | $1/(2+\cos t)$ |

The reason is integration by parts: each derivative that exists contributes a factor $1/n$. This table predicts how well a signal compresses, how bright a synthesiser waveform sounds, and how accurate a spectral PDE solver will be.

### The Gibbs phenomenon

At a jump the partial sums converge to the midpoint, but on either side they overshoot. As terms are added the peak moves towards the jump while its height tends to a fixed fraction of the jump:

$$\frac1\pi\int_0^\pi\frac{\sin x}{x}\,dx-\frac12 = 0.0895.$$

There is no contradiction with convergence. The series converges at every point, and the mean-square error goes to zero, but the convergence is not uniform. The same ringing appears wherever a spectrum is cut off sharply: halos round edges in heavily compressed JPEGs, and ripples after a "perfect" low-pass filter. The cure is always a gradual taper.

### Parseval's identity

Because the basis is orthogonal, Pythagoras' theorem holds, and energy can be counted either way:

$$\frac1{2\pi}\int_0^{2\pi}\lvert f\rvert^2\,dt = \sum_{n=-\infty}^\infty\lvert c_n\rvert^2 .$$

For the square wave the left side is 1 and the right side is $\frac{8}{\pi^2}\sum_{n\text{ odd}}\frac1{n^2}$. So the fundamental alone carries $8/\pi^2 = 81\%$ of the power, and we have proved in passing that $1+\frac19+\frac1{25}+\dots = \pi^2/8$.

## The Fourier transform

Let the period grow without limit. The harmonics crowd together into a continuum and the sum becomes an integral:

$$F(\nu) = \int_{-\infty}^{\infty}f(t)\,e^{-2\pi i\nu t}\,dt,\qquad f(t) = \int_{-\infty}^\infty F(\nu)\,e^{2\pi i\nu t}\,d\nu.$$

> **Check the convention.** This page uses ordinary frequency $\nu$ in hertz, which needs no prefactors. Physics texts mostly use $\omega=2\pi\nu$ and put $1/2\pi$ on the inverse, or $1/\sqrt{2\pi}$ on both. Some swap the sign in the exponent. Most factor-of-$2\pi$ errors come from mixing formulas from two tables.
{: .warning }

<figure class="fig">
<svg viewBox="0 0 740 430" role="img" aria-label="A wide and a narrow Gaussian and a rectangular pulse with their Fourier transforms">
  <path class="grid" d="M60 111.6L330 111.6"/>
  <path class="grid" d="M60 66.8L330 66.8"/>
  <path class="grid" d="M105 40L105 125"/>
  <path class="grid" d="M195 40L195 125"/>
  <path class="grid" d="M285 40L285 125"/>
  <text class="t2" x="53" y="115.6" text-anchor="end">0</text>
  <text class="t2" x="53" y="70.8" text-anchor="end">1</text>
  <text class="t2" x="105" y="142" text-anchor="middle">−2</text>
  <text class="t2" x="195" y="142" text-anchor="middle">0</text>
  <text class="t2" x="285" y="142" text-anchor="middle">2</text>
  <path class="axis" d="M60 125L330 125"/>
  <path class="axis" d="M60 40L60 125"/>
  <path class="grid" d="M430 111.6L700 111.6"/>
  <path class="grid" d="M430 66.8L700 66.8"/>
  <path class="grid" d="M475 40L475 125"/>
  <path class="grid" d="M565 40L565 125"/>
  <path class="grid" d="M655 40L655 125"/>
  <text class="t2" x="423" y="115.6" text-anchor="end">0</text>
  <text class="t2" x="423" y="70.8" text-anchor="end">1</text>
  <text class="t2" x="475" y="142" text-anchor="middle">−2</text>
  <text class="t2" x="565" y="142" text-anchor="middle">0</text>
  <text class="t2" x="655" y="142" text-anchor="middle">2</text>
  <path class="axis" d="M430 125L700 125"/>
  <path class="axis" d="M430 40L430 125"/>
  <path class="s1" d="M60 111.6L97.8 111.5L113.8 111.1L126.2 109.9L131.3 108.8L136.1 107.5L140.6 105.8L144.8 103.7L149.1 101.1L153.4 98L160.8 91.6L176.1 76.6L182.6 71.3L185.8 69.4L188.9 68L192.1 67.1L195 66.8L197.9 67.1L201.1 68L204.2 69.4L207.4 71.3L213.9 76.6L229.2 91.6L236.6 98L240.9 101.1L245.2 103.7L249.4 105.8L254 107.5L258.7 108.8L263.9 109.9L276.2 111.1L292.2 111.5L330 111.6"/>
  <path class="s2" d="M430 111.6L520.7 111.5L528.5 110.9L531.5 110.3L534 109.3L536.6 107.5L539.1 105.1L541.6 101.7L543.9 97.5L546.1 92.3L548.4 86.1L556 61L558.9 52.6L560.5 49.1L562.1 46.4L563.6 44.9L565 44.5L566.4 44.9L567.9 46.4L569.5 49.1L571.1 52.6L574 61L581.6 86.1L583.9 92.3L586.1 97.5L588.4 101.7L590.9 105.1L593.4 107.5L596 109.3L598.5 110.3L601.5 110.9L609.3 111.5L700 111.6"/>
  <text class="t2" x="64" y="54">wide Gaussian</text>
  <path class="edge" d="M350 85L390 85"/>
  <path class="head" d="M395 85L387.7 88.3L387.7 81.7Z"/>
  <path class="grid" d="M60 236.6L330 236.6"/>
  <path class="grid" d="M60 191.8L330 191.8"/>
  <path class="grid" d="M105 165L105 250"/>
  <path class="grid" d="M195 165L195 250"/>
  <path class="grid" d="M285 165L285 250"/>
  <text class="t2" x="53" y="240.6" text-anchor="end">0</text>
  <text class="t2" x="53" y="195.8" text-anchor="end">1</text>
  <text class="t2" x="105" y="267" text-anchor="middle">−2</text>
  <text class="t2" x="195" y="267" text-anchor="middle">0</text>
  <text class="t2" x="285" y="267" text-anchor="middle">2</text>
  <path class="axis" d="M60 250L330 250"/>
  <path class="axis" d="M60 165L60 250"/>
  <path class="grid" d="M430 236.6L700 236.6"/>
  <path class="grid" d="M430 191.8L700 191.8"/>
  <path class="grid" d="M475 165L475 250"/>
  <path class="grid" d="M565 165L565 250"/>
  <path class="grid" d="M655 165L655 250"/>
  <text class="t2" x="423" y="240.6" text-anchor="end">0</text>
  <text class="t2" x="423" y="195.8" text-anchor="end">1</text>
  <text class="t2" x="475" y="267" text-anchor="middle">−2</text>
  <text class="t2" x="565" y="267" text-anchor="middle">0</text>
  <text class="t2" x="655" y="267" text-anchor="middle">2</text>
  <path class="axis" d="M430 250L700 250"/>
  <path class="axis" d="M430 165L430 250"/>
  <path class="s1" d="M60 236.6L159.9 236.6L166.4 236.3L170.5 235.5L173 234.4L175 232.9L177 230.6L178.8 227.8L182.4 219.9L188.2 202.9L190.5 197.1L192.8 193.2L193.9 192.2L195 191.8L196.1 192.2L197.3 193.2L199.5 197.1L201.8 202.9L207.6 219.9L211.2 227.8L213 230.6L215 232.9L217.1 234.4L219.5 235.5L223.6 236.3L230.1 236.6L330 236.6"/>
  <path class="s2" d="M430 236.6L453.6 236.4L469.1 235.9L481.8 235.1L492.8 233.6L502.4 231.7L511.9 229.1L520.7 226.1L538.9 219.4L547.7 216.7L556.7 214.8L565 214.2L573.3 214.8L582.3 216.7L591.1 219.4L609.3 226.1L618.1 229.1L627.5 231.7L637.2 233.6L648.2 235.1L660.9 235.9L676.4 236.4L700 236.6"/>
  <text class="t2" x="64" y="179">narrow Gaussian</text>
  <path class="edge" d="M350 210L390 210"/>
  <path class="head" d="M395 210L387.7 213.3L387.7 206.7Z"/>
  <path class="grid" d="M60 361.6L330 361.6"/>
  <path class="grid" d="M60 316.8L330 316.8"/>
  <path class="grid" d="M105 290L105 375"/>
  <path class="grid" d="M195 290L195 375"/>
  <path class="grid" d="M285 290L285 375"/>
  <text class="t2" x="53" y="365.6" text-anchor="end">0</text>
  <text class="t2" x="53" y="320.8" text-anchor="end">1</text>
  <text class="t2" x="105" y="392" text-anchor="middle">−2</text>
  <text class="t2" x="195" y="392" text-anchor="middle">0</text>
  <text class="t2" x="285" y="392" text-anchor="middle">2</text>
  <path class="axis" d="M60 375L330 375"/>
  <path class="axis" d="M60 290L60 375"/>
  <text class="t2" x="195" y="411" text-anchor="middle">time t</text>
  <path class="grid" d="M430 361.6L700 361.6"/>
  <path class="grid" d="M430 316.8L700 316.8"/>
  <path class="grid" d="M475 290L475 375"/>
  <path class="grid" d="M565 290L565 375"/>
  <path class="grid" d="M655 290L655 375"/>
  <text class="t2" x="423" y="365.6" text-anchor="end">0</text>
  <text class="t2" x="423" y="320.8" text-anchor="end">1</text>
  <text class="t2" x="475" y="392" text-anchor="middle">−2</text>
  <text class="t2" x="565" y="392" text-anchor="middle">0</text>
  <text class="t2" x="655" y="392" text-anchor="middle">2</text>
  <path class="axis" d="M430 375L700 375"/>
  <path class="axis" d="M430 290L430 375"/>
  <text class="t2" x="565" y="411" text-anchor="middle">frequency ν</text>
  <path class="s1" d="M60 361.6L172.5 361.6L172.5 316.8L217.5 316.8L217.5 361.6L330 361.6"/>
  <path class="s2" d="M430 361.6L440.1 358.2L446.4 356.7L452.5 355.9L458.4 356.1L463.5 357L469.1 358.9L474.6 361.4L486.9 367.6L493.7 370.2L497.3 371L500.6 371.3L504 371L507.2 370.2L510.6 368.8L514.1 366.6L517.8 363.7L521.6 360L528.3 352L543.6 331.7L547.5 327.2L551 323.6L554.6 320.6L558.2 318.5L561.6 317.3L565 316.8L568.4 317.3L571.8 318.5L575.4 320.6L579 323.6L582.5 327.2L586.4 331.7L601.7 352L608.4 360L612.2 363.7L615.9 366.6L619.5 368.8L622.8 370.2L626 371L629.4 371.3L632.7 371L636.3 370.2L643.1 367.6L655.5 361.4L660.9 358.9L666.5 357L671.6 356.1L677.5 355.9L683.6 356.7L689.9 358.2L700 361.6"/>
  <text class="t2" x="64" y="304">rectangle</text>
  <path class="edge" d="M350 335L390 335"/>
  <path class="head" d="M395 335L387.7 338.3L387.7 331.7Z"/>
  <text class="th" x="195" y="24" text-anchor="middle">f(t)</text>
  <text class="th" x="565" y="24" text-anchor="middle">F(ν)</text>
</svg>
<figcaption>Three transform pairs, to a common scale. Squeezing the Gaussian by 3 stretches its spectrum by 3 (and lowers it, because the area under the pulse fell). The rectangle has sharp edges, so its spectrum has slowly decaying side lobes.</figcaption>
</figure>

| In time | In frequency | Use |
|---|---|---|
| $f(t-t_0)$ | $e^{-2\pi i\nu t_0}F(\nu)$ | A delay changes only the phase |
| $e^{2\pi i\nu_0t}f(t)$ | $F(\nu-\nu_0)$ | Modulation: how radio shifts bands |
| $f(at)$ | $\frac1{\lvert a\rvert}F(\nu/a)$ | Shorter in time, wider in frequency |
| $f'(t)$ | $2\pi i\nu\,F(\nu)$ | Turns differential equations into algebra |
| $(f*g)(t)$ | $F(\nu)\,G(\nu)$ | Filtering |
| $\delta(t)$ | $1$ | An impulse contains every frequency equally |
| $e^{-\pi t^2}$ | $e^{-\pi\nu^2}$ | The Gaussian is its own transform |
| $1$ for $\lvert t\rvert<\frac12$, else $0$ | $\dfrac{\sin\pi\nu}{\pi\nu} = \operatorname{sinc}\nu$ | Averaging over a window; diffraction by a slit |

**Example: the heat equation in one line.** Transform $u_t=\alpha u_{xx}$ in space. Each wavenumber obeys its own ordinary equation $\hat u_t = -\alpha(2\pi k)^2\hat u$, so $\hat u(k,t) = \hat u_0(k)\,e^{-4\pi^2\alpha k^2t}$. Multiplying by a Gaussian in frequency is convolving with a Gaussian in space, which is the [heat kernel](differential-equations.html#without-boundaries).

### Uncertainty

A signal cannot be brief and also have a sharply defined frequency. If $\sigma_t$ and $\sigma_\nu$ are the standard deviations of $\lvert f\rvert^2$ and $\lvert F\rvert^2$, each normalised to total 1,

$$\sigma_t\,\sigma_\nu\ge\frac1{4\pi}\qquad\Bigl(\text{equivalently }\sigma_t\,\sigma_\omega\ge\tfrac12\Bigr),$$

with equality only for Gaussians, possibly shifted or modulated. A 10 ms burst ($\sigma_t$) has a frequency spread of at least 8 Hz, so asking for its exact pitch is meaningless. This is a theorem about functions, not about instruments. Quantum mechanics inherits it because momentum is $h$ times spatial frequency, which turns it into $\sigma_x\sigma_p\ge\hbar/2$; see [States, Operators & Dynamics](../physics/quantum-mechanics/formalism.html).

<details markdown="1">
<summary>Proof</summary>

Centre both distributions at zero, by shifting and modulating, and let $\int\lvert f\rvert^2 = 1$. The derivative rule and Parseval give $\int\lvert f'\rvert^2dt = 4\pi^2\sigma_\nu^2$. By Cauchy–Schwarz,

$$\sigma_t\cdot2\pi\sigma_\nu = \lVert tf\rVert\,\lVert f'\rVert \ge \left\lvert\int t\,\bar f f'\,dt\right\rvert \ge \left\lvert\operatorname{Re}\int t\,\bar ff'\,dt\right\rvert = \left\lvert\frac12\int t\,\frac{d}{dt}\lvert f\rvert^2\,dt\right\rvert = \frac12,$$

where the last step integrates by parts. Equality needs $f' = -ct\,f$ with real $c$, and that is a Gaussian.

</details>

## Sampling and aliasing

A computer sees only samples $f(n/f_s)$. Two sinusoids whose frequencies differ by a multiple of $f_s$ agree at every sample, because the extra phase between samples is a whole number of turns. They are **aliases**, and nothing done after sampling can separate them.

{% include lab.html id="aliasing" title="What a sampled sine becomes" caption="The default 17 Hz tone sampled at 20 Hz gives exactly the samples of a 3 Hz tone. Drag along the lower plot: the reconstructed frequency rises, reflects at the Nyquist frequency, and folds back to zero each time the input reaches a multiple of the sample rate. Then switch on the filter: it does not rescue the tone, it stops it from posing as another." %}

<figure class="fig">
<svg viewBox="0 0 740 330" role="img" aria-label="Sampling repeats the spectrum; overlapping copies cause aliasing">
  <path class="axis" d="M40 120L700 120"/>
  <path class="axis" d="M40 40L40 120"/>
  <path class="s2 dash" d="M73 120L155.5 50.4L238 120"/>
  <text class="t2" x="155.5" y="138" text-anchor="middle">−fs</text>
  <path class="s1" d="M287.5 120L370 50.4L452.5 120"/>
  <text class="t2" x="370" y="138" text-anchor="middle">0</text>
  <path class="s2 dash" d="M502 120L584.5 50.4L667 120"/>
  <text class="t2" x="584.5" y="138" text-anchor="middle">fs</text>
  <path class="edge dash" d="M477.2 40L477.2 120"/>
  <path class="edge dash" d="M262.8 40L262.8 120"/>
  <text class="t2" x="481.2" y="48">fs/2</text>
  <text class="th" x="44" y="28">fs = 2.6 B: separate copies</text>
  <path class="axis" d="M40 265L700 265"/>
  <path class="axis" d="M40 185L40 265"/>
  <path class="s2 dash" d="M40 230.2L81.2 265"/>
  <path class="s2 dash" d="M40 265L122.5 195.4L205 265"/>
  <text class="t2" x="122.5" y="283" text-anchor="middle">−2fs</text>
  <path class="s2 dash" d="M163.8 265L246.2 195.4L328.8 265"/>
  <text class="t2" x="246.2" y="283" text-anchor="middle">−fs</text>
  <path class="s1" d="M287.5 265L370 195.4L452.5 265"/>
  <text class="t2" x="370" y="283" text-anchor="middle">0</text>
  <path class="s2 dash" d="M411.2 265L493.8 195.4L576.2 265"/>
  <text class="t2" x="493.8" y="283" text-anchor="middle">fs</text>
  <path class="s2 dash" d="M535 265L617.5 195.4L700 265"/>
  <text class="t2" x="617.5" y="283" text-anchor="middle">2fs</text>
  <path class="s2 dash" d="M658.8 265L700 230.2"/>
  <path class="w3" d="M287.5 265L308.1 247.6L328.8 265Z"/>
  <path class="w3" d="M411.2 265L431.9 247.6L452.5 265Z"/>
  <path class="edge dash" d="M431.9 185L431.9 265"/>
  <path class="edge dash" d="M308.1 185L308.1 265"/>
  <text class="t2" x="435.9" y="193">fs/2</text>
  <text class="th" x="44" y="173">fs = 1.5 B: overlapping copies</text>
  <text class="t2" x="370" y="322" text-anchor="middle">frequency (B is the bandwidth of the original signal)</text>
</svg>
<figcaption>Sampling at rate <i>f</i><sub>s</sub> copies the spectrum to every multiple of <i>f</i><sub>s</sub>. Above: <i>f</i><sub>s</sub> &gt; 2<i>B</i>, the copies are separate and a low-pass filter recovers the original. Below: <i>f</i><sub>s</sub> &lt; 2<i>B</i>, the copies overlap, and in the shaded band there is no way to tell which copy a component came from.</figcaption>
</figure>

**Sampling theorem** (Whittaker, Kotelnikov, Shannon). If $f$ contains no frequencies at or above $B$, then samples at rate $f_s\ge2B$ determine it completely:

$$f(t) = \sum_{n=-\infty}^\infty f\!\left(\frac n{f_s}\right)\operatorname{sinc}(f_st-n).$$

The frequency $f_s/2$ is called the **Nyquist frequency**. Three practical points:

- **Filter before sampling.** An analogue low-pass filter ahead of the converter removes what would alias. Downsampling in software needs the same step: filter, then discard samples. Strided image resizing without it produces moiré.
- **Leave a margin.** Real filters need room to roll off. Audio aims to keep 20 kHz, and the CD rate of 44.1 kHz, not 40 kHz, provides the gap.
- **Aliasing can be used on purpose.** A band of width $B$ at a high carrier frequency can be sampled at a rate set by $B$, not by the carrier, if the folds are arranged not to overlap. Software radios do this.

A film camera at 24 frames per second does the same thing to motion. A wheel with one mark turning 23 times per second appears to turn backwards once per second.

## The discrete Fourier transform

For $N$ samples $x_0,\dots,x_{N-1}$,

$$X_k = \sum_{n=0}^{N-1}x_n\,e^{-2\pi ikn/N},\qquad x_n = \frac1N\sum_{k=0}^{N-1}X_k\,e^{2\pi ikn/N}.$$

This is a change of orthogonal basis in $\mathbb C^N$, nothing more. Reading its output correctly requires knowing what the indices mean:

- Bin $k$ is the frequency $kf_s/N$. Bins above $N/2$ are the negative frequencies, $(k-N)f_s/N$. For real input they mirror the first half, so `rfft` returns only $N/2+1$ values.
- The bin spacing is $f_s/N = 1/T$, where $T$ is the length of the recording. **Only a longer recording improves frequency resolution.** To separate 440 Hz from 442 Hz you need at least half a second, whatever the sample rate.
- Appending zeros gives more closely spaced points on the same curve. It makes a peak easier to locate, but it does not separate two peaks that have merged.
- The DFT treats the block as one period of a periodic signal. If the ends do not match, the implied jump spreads energy over all bins. That is leakage, dealt with [below](#windows-and-leakage).

### The fast Fourier transform

Evaluated directly, the DFT costs $N^2$ multiplications. Split the sum into even- and odd-numbered samples and it becomes two transforms of half the size:

$$X_k = E_k+W^kO_k,\qquad X_{k+N/2} = E_k-W^kO_k,\qquad W = e^{-2\pi i/N}.$$

The second equation holds because $W^{N/2}=-1$ while $E$ and $O$ repeat with period $N/2$. Each half is thus used twice, and recursion gives $\frac N2\log_2N$ multiplications.

<figure class="fig fig--wide">
<svg viewBox="0 0 740 400" role="img" aria-label="Data flow of an eight-point fast Fourier transform">
  <text class="tm" x="70" y="65" text-anchor="end">x[0]</text>
  <text class="tm" x="660" y="65">X[0]</text>
  <text class="tm" x="70" y="105" text-anchor="end">x[4]</text>
  <text class="tm" x="660" y="105">X[1]</text>
  <text class="tm" x="70" y="145" text-anchor="end">x[2]</text>
  <text class="tm" x="660" y="145">X[2]</text>
  <text class="tm" x="70" y="185" text-anchor="end">x[6]</text>
  <text class="tm" x="660" y="185">X[3]</text>
  <text class="tm" x="70" y="225" text-anchor="end">x[1]</text>
  <text class="tm" x="660" y="225">X[4]</text>
  <text class="tm" x="70" y="265" text-anchor="end">x[5]</text>
  <text class="tm" x="660" y="265">X[5]</text>
  <text class="tm" x="70" y="305" text-anchor="end">x[3]</text>
  <text class="tm" x="660" y="305">X[6]</text>
  <text class="tm" x="70" y="345" text-anchor="end">x[7]</text>
  <text class="tm" x="660" y="345">X[7]</text>
  <path class="edge" d="M98 60L242 60"/>
  <path class="edge" d="M98 60L242 100"/>
  <path class="edge" d="M98 100L242 60"/>
  <path class="edge" d="M98 100L242 100"/>
  <path class="edge" d="M98 140L242 140"/>
  <path class="edge" d="M98 140L242 180"/>
  <path class="edge" d="M98 180L242 140"/>
  <path class="edge" d="M98 180L242 180"/>
  <path class="edge" d="M98 220L242 220"/>
  <path class="edge" d="M98 220L242 260"/>
  <path class="edge" d="M98 260L242 220"/>
  <path class="edge" d="M98 260L242 260"/>
  <path class="edge" d="M98 300L242 300"/>
  <path class="edge" d="M98 300L242 340"/>
  <path class="edge" d="M98 340L242 300"/>
  <path class="edge" d="M98 340L242 340"/>
  <path class="edge" d="M258 60L402 60"/>
  <path class="edge" d="M258 60L402 140"/>
  <path class="edge" d="M258 140L402 60"/>
  <path class="edge" d="M258 140L402 140"/>
  <path class="edge" d="M258 100L402 100"/>
  <path class="edge" d="M258 100L402 180"/>
  <path class="edge" d="M292 180L402 100"/>
  <path class="edge" d="M292 180L402 180"/>
  <path class="edge" d="M255 180L262 180"/>
  <rect class="box" x="262" y="169" width="30" height="22" rx="4"/>
  <text class="t2" x="277" y="186" text-anchor="middle">W<tspan dy="-5">2</tspan></text>
  <path class="edge" d="M258 220L402 220"/>
  <path class="edge" d="M258 220L402 300"/>
  <path class="edge" d="M258 300L402 220"/>
  <path class="edge" d="M258 300L402 300"/>
  <path class="edge" d="M258 260L402 260"/>
  <path class="edge" d="M258 260L402 340"/>
  <path class="edge" d="M292 340L402 260"/>
  <path class="edge" d="M292 340L402 340"/>
  <path class="edge" d="M255 340L262 340"/>
  <rect class="box" x="262" y="329" width="30" height="22" rx="4"/>
  <text class="t2" x="277" y="346" text-anchor="middle">W<tspan dy="-5">2</tspan></text>
  <path class="edge" d="M418 60L632 60"/>
  <path class="edge" d="M418 60L632 220"/>
  <path class="edge" d="M418 220L632 60"/>
  <path class="edge" d="M418 220L632 220"/>
  <path class="sa" d="M418 100L632 100"/>
  <path class="sa" d="M418 100L632 260"/>
  <path class="sa" d="M452 260L632 100"/>
  <path class="sa" d="M452 260L632 260"/>
  <path class="sa" d="M415 260L422 260"/>
  <rect class="hot" x="422" y="249" width="30" height="22" rx="4"/>
  <text class="t2" x="437" y="266" text-anchor="middle">W<tspan dy="-5">1</tspan></text>
  <path class="edge" d="M418 140L632 140"/>
  <path class="edge" d="M418 140L632 300"/>
  <path class="edge" d="M452 300L632 140"/>
  <path class="edge" d="M452 300L632 300"/>
  <path class="edge" d="M415 300L422 300"/>
  <rect class="box" x="422" y="289" width="30" height="22" rx="4"/>
  <text class="t2" x="437" y="306" text-anchor="middle">W<tspan dy="-5">2</tspan></text>
  <path class="edge" d="M418 180L632 180"/>
  <path class="edge" d="M418 180L632 340"/>
  <path class="edge" d="M452 340L632 180"/>
  <path class="edge" d="M452 340L632 340"/>
  <path class="edge" d="M415 340L422 340"/>
  <rect class="box" x="422" y="329" width="30" height="22" rx="4"/>
  <text class="t2" x="437" y="346" text-anchor="middle">W<tspan dy="-5">3</tspan></text>
  <circle class="f1" cx="90" cy="60" r="5"/>
  <circle class="f1" cx="90" cy="100" r="5"/>
  <circle class="f1" cx="90" cy="140" r="5"/>
  <circle class="f1" cx="90" cy="180" r="5"/>
  <circle class="f1" cx="90" cy="220" r="5"/>
  <circle class="f1" cx="90" cy="260" r="5"/>
  <circle class="f1" cx="90" cy="300" r="5"/>
  <circle class="f1" cx="90" cy="340" r="5"/>
  <circle class="f1" cx="250" cy="60" r="5"/>
  <circle class="f1" cx="250" cy="100" r="5"/>
  <circle class="f1" cx="250" cy="140" r="5"/>
  <circle class="f1" cx="250" cy="180" r="5"/>
  <circle class="f1" cx="250" cy="220" r="5"/>
  <circle class="f1" cx="250" cy="260" r="5"/>
  <circle class="f1" cx="250" cy="300" r="5"/>
  <circle class="f1" cx="250" cy="340" r="5"/>
  <circle class="f1" cx="410" cy="60" r="5"/>
  <circle class="f1" cx="410" cy="100" r="5"/>
  <circle class="f1" cx="410" cy="140" r="5"/>
  <circle class="f1" cx="410" cy="180" r="5"/>
  <circle class="f1" cx="410" cy="220" r="5"/>
  <circle class="f1" cx="410" cy="260" r="5"/>
  <circle class="f1" cx="410" cy="300" r="5"/>
  <circle class="f1" cx="410" cy="340" r="5"/>
  <circle class="f1" cx="640" cy="60" r="5"/>
  <circle class="f1" cx="640" cy="100" r="5"/>
  <circle class="f1" cx="640" cy="140" r="5"/>
  <circle class="f1" cx="640" cy="180" r="5"/>
  <circle class="f1" cx="640" cy="220" r="5"/>
  <circle class="f1" cx="640" cy="260" r="5"/>
  <circle class="f1" cx="640" cy="300" r="5"/>
  <circle class="f1" cx="640" cy="340" r="5"/>
  <text class="t2" x="170" y="30" text-anchor="middle">4 transforms of size 2</text>
  <text class="t2" x="330" y="30" text-anchor="middle">2 of size 4</text>
  <text class="t2" x="525" y="30" text-anchor="middle">1 of size 8</text>
  <text class="t2" x="370" y="378" text-anchor="middle">Lower inputs carry a twiddle factor Wᵏ = e^(−2πik/8). Each lower output is the difference, each upper output the sum.</text>
</svg>
<figcaption>An 8-point radix-2 FFT. The input is read in bit-reversed order; each of the three stages does four butterflies, for 12 twiddle multiplications instead of the 64 of the direct sum. The highlighted butterfly computes <i>X</i><sub>1</sub> = <i>E</i><sub>1</sub> + <i>WO</i><sub>1</sub> and <i>X</i><sub>5</sub> = <i>E</i><sub>1</sub> − <i>WO</i><sub>1</sub>, with <i>W</i> = e<sup>−2πi/8</sup>.</figcaption>
</figure>

For $N=2^{20}$ that is $1.0\times10^7$ in place of $1.1\times10^{12}$, a factor of 100,000. Cooley and Tukey published the algorithm in 1965; Gauss had used it around 1805 to interpolate asteroid orbits.

```python
import numpy as np

def fft(x):
    """Radix-2 FFT. len(x) must be a power of two."""
    n = len(x)
    if n == 1:
        return np.asarray(x, dtype=complex)
    even, odd = fft(x[0::2]), fft(x[1::2])
    t = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + t, even - t])

x = np.random.default_rng(0).standard_normal(1024)
print(np.allclose(fft(x), np.fft.fft(x)))   # True
```

Library versions handle any length in $O(N\log N)$: they factor $N$ into small primes, and use Bluestein's algorithm when a large prime remains. Lengths with small prime factors are fastest, and `scipy.fft.next_fast_len` finds one. The same recursive idea gives fast [multiplication of polynomials and large integers](../algorithms/design-techniques.html), and its quantum counterpart is the core of [Shor's algorithm](../advanced/quantum-algorithms-research/).

## Convolution

$$(f*g)(t) = \int_{-\infty}^\infty f(s)\,g(t-s)\,ds,\qquad (x*h)_n = \sum_mx_m\,h_{n-m}.$$

If a system is linear and time-invariant, its response to any input is the input convolved with its **impulse response** $h$: every input sample launches a scaled copy of $h$, and the copies add. Room reverberation, camera blur, moving averages and the layers of a [convolutional network](../technology/ai/deep-learning-architectures.html) are all this operation. (Deep-learning libraries skip the reversal of $h$, which strictly makes it a correlation.)

The **convolution theorem** says that convolution becomes multiplication after a transform. For the DFT, however, the convolution is *circular*: it wraps round.

**Worked example.** The linear convolution $[1,2,3]*[1,1]$ is $[1,3,5,3]$. Multiplying 3-point DFTs and inverting gives $[4,3,5]$, because the final 3 has wrapped onto the first entry. Padding both inputs with zeros to length at least $N+M-1$, here 4, prevents this.

```python
import numpy as np
a, b = [1, 2, 3], [1, 1]
circ = lambda n: np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b, n), n).round(6)
print(circ(3), circ(4))   # [4. 3. 5.] [1. 3. 5. 3.]
```

Convolving two length-$N$ signals this way costs $O(N\log N)$ rather than $O(N^2)$. For a long stream and a short filter, process blocks and add the overlapping tails (*overlap-add*). `scipy.signal.convolve` chooses between the direct and FFT methods for you.

## Filters

A digital filter combines current and past inputs, and possibly past outputs:

$$y_n = \sum_{k=0}^{M}b_k\,x_{n-k}-\sum_{k=1}^{K}a_k\,y_{n-k},\qquad H(z) = \frac{\sum_kb_kz^{-k}}{1+\sum_ka_kz^{-k}}.$$

A sinusoid of frequency $\nu$ comes out multiplied by $H(e^{2\pi i\nu/f_s})$: the magnitude is the gain, the angle is the phase shift.

<figure class="fig">
<svg viewBox="0 0 740 370" role="img" aria-label="Magnitude response of three low-pass filters">
  <path class="grid" d="M60 51.9L580 51.9"/>
  <path class="grid" d="M60 115.4L580 115.4"/>
  <path class="grid" d="M60 178.9L580 178.9"/>
  <path class="grid" d="M60 242.5L580 242.5"/>
  <path class="grid" d="M60 306L580 306"/>
  <path class="grid" d="M60 36L60 306"/>
  <path class="grid" d="M164 36L164 306"/>
  <path class="grid" d="M268 36L268 306"/>
  <path class="grid" d="M372 36L372 306"/>
  <path class="grid" d="M476 36L476 306"/>
  <path class="grid" d="M580 36L580 306"/>
  <text class="t2" x="53" y="55.9" text-anchor="end">0</text>
  <text class="t2" x="53" y="119.4" text-anchor="end">−20</text>
  <text class="t2" x="53" y="182.9" text-anchor="end">−40</text>
  <text class="t2" x="53" y="246.5" text-anchor="end">−60</text>
  <text class="t2" x="53" y="310" text-anchor="end">−80</text>
  <text class="t2" x="60" y="323" text-anchor="middle">0</text>
  <text class="t2" x="164" y="323" text-anchor="middle">0.1</text>
  <text class="t2" x="268" y="323" text-anchor="middle">0.2</text>
  <text class="t2" x="372" y="323" text-anchor="middle">0.3</text>
  <text class="t2" x="476" y="323" text-anchor="middle">0.4</text>
  <text class="t2" x="580" y="323" text-anchor="middle">0.5</text>
  <path class="axis" d="M60 306L580 306"/>
  <path class="axis" d="M60 36L60 306"/>
  <text class="t2" x="320" y="342" text-anchor="middle">frequency / sample rate</text>
  <text class="t2" x="30" y="26">dB</text>
  <path class="s1" d="M60 51.9L62.3 52.1L64.4 52.7L66.7 53.7L68.7 55L72.9 58.9L76.6 64.1L80 70.4L83.1 78.3L85.8 87.5L87.9 97.1L89.5 107.7L90.8 118.8L91.8 132.6L92.5 145.6L93.3 186.4L93.5 233.7L94.1 164.4L95 140.5L96.2 124.2L98.1 111.4L99.3 106.1L100.8 101.7L102.4 98.2L104.3 95.7L106.2 94.3L108.3 93.9L110.6 94.7L112.9 96.7L114.9 99.6L117 103.8L118.9 108.9L120.6 114.9L122 121.8L123.3 129.6L125.1 148.4L126.2 169.5L126.8 200.7L127 233.2L127.6 185.4L128.5 159.8L129.9 140.6L131 132.6L132.4 124.9L134.3 118.2L136.6 113L139.1 109.7L140.3 108.8L141.8 108.3L143.2 108.3L144.7 108.8L146.1 109.8L147.6 111.3L150.3 115.8L152.6 121.6L154.7 129.2L156.3 138L157.8 149.4L158.8 162L160.1 194.7L160.7 252.9L161.1 198.8L161.8 176.2L163.2 153.6L165.3 138.4L167 131.1L169 125L171.3 120.8L173.8 118.2L175.1 117.6L176.5 117.3L178 117.6L179.4 118.4L182.1 121.3L184.6 125.9L187.3 133.8L189.6 144.4L191.3 156.8L192.5 172.4L193.4 191.9L193.8 211.8L194.2 293L194.6 209.2L195.3 184.9L196.5 163.9L198.6 147.1L199.8 140.9L201.3 135.6L203.2 130.8L205 127.5L207.1 125.2L209.2 124.1L210.4 123.9L211.7 124.2L214.2 125.8L216.5 128.8L218.8 133.4L220.6 138.9L222.3 145.7L223.8 153.9L224.8 162.2L226.3 181L227.1 203.8L227.5 232L227.7 292.6L228.3 206.3L229 186.7L230.2 167.7L232.3 151.7L233.5 145.7L235 140.6L236.7 136.2L238.5 132.8L240.6 130.4L242.7 129.2L245 129.1L247.3 130.4L249.6 132.9L251.6 136.7L253.5 141.5L255.2 147.4L257.7 161.2L259.3 178.1L260.4 199.2L261 231.5L261.2 268.7L262 204.2L262.9 184L264.3 166.5L266.4 153.1L267.9 147.1L269.3 142.6L271 138.8L272.9 135.9L274.7 134.1L276.8 133.1L279.1 133.3L281.2 134.6L283.3 137.1L285.4 140.9L287 145.1L288.7 150.9L291.2 164.5L292.8 181.1L293.9 201.4L294.9 267.3L295.1 233.8L295.8 202.6L296.6 185L297.8 170.5L299.9 156.8L301.2 151.5L302.6 146.7L304.3 142.8L306.2 139.6L308 137.6L310.1 136.5L312.4 136.5L314.7 137.8L317 140.5L319.1 144.3L320.9 149.4L322.6 155.6L324.1 163.1L325.1 170.4L326.6 186.4L327.6 209.5L328 230.1L328.4 291.4L328.8 224.7L329.5 201.1L330.5 182.7L332 168.7L334 157L336.8 148L338.2 144.8L339.9 142.2L342.2 139.9L344.5 139L345.7 139.1L346.9 139.5L349.2 141.4L351.3 144.3L353.4 148.8L355.3 154.5L356.7 160.7L358.8 174.2L360.3 191.3L361.3 218.2L361.7 248"/>
  <path class="s1" d="M362.1 249.7L362.6 218.8L363.4 195.4L364.8 176.6L366.9 162.5L368.4 156.2L370 151L371.9 146.8L374 143.7L376.1 141.9L378.4 141.2L380.7 141.8L382.9 143.7L384.6 146L386.3 149.2L387.7 153L389.2 158L391.5 169.6L393.1 184.1L394.2 200.2L394.8 218.2L395.2 244.4L395.4 288.3L396.3 214.4L397.3 191.2L398.8 175.3L399.8 168.1L401.3 160.7L402.7 155.4L404.6 150.4L406.7 146.6L408.7 144.3L411 143L412.3 142.9L413.5 143.2L415.6 144.5L417.5 146.6L419.2 149.4L420.8 153.3L422.3 157.9L423.7 163.9L425.8 177L427.3 193.4L428.1 210.9L428.7 241.4L428.9 272.4L429.1 270.5L429.6 226.9L430.2 205.3L431.2 187.7L432.9 172.5L435.4 159.9L437 154.5L438.7 150.6L440.8 147.3L442.9 145.2L445 144.4L447.2 144.6L449.3 145.9L451.4 148.5L453.3 151.9L454.9 156.2L457.6 167L459.7 181.5L461 197.2L461.8 217.3L462.6 287.5L462.8 246.5L463.5 213.4L464.3 195.3L465.8 178.8L468.1 164.7L469.5 159L471.2 154.2L473 150.3L475.1 147.4L477.2 145.8L479.5 145.3L481.6 146L483.4 147.5L485.3 150L487 153.3L488.4 157.1L489.9 162L492.2 173.8L493.9 188.6L494.9 205.3L495.5 224.7L495.9 256.2"/>
  <path class="s1" d="M496.4 252.6L496.8 223.5L497.8 196.9L499.3 180L501.6 165.7L503 159.9L504.9 154.6L507 150.5L509.3 147.6L511.5 146.3L512.8 146.1L514 146.2L516.5 147.7L518.8 150.6L520.5 153.8L521.9 157.6L524.4 167L526.3 178.6L527.8 194L528.6 209.7L529.2 233.7L529.6 305.4L529.9 259.8L530.5 217.9L531.3 198.3L532.8 181L533.8 173.3L535.3 165.5L536.9 159.2L538.8 154.2L540.9 150.4L543.2 147.8L545.7 146.6L546.9 146.5L548.2 146.9L550.2 148.3L552.1 150.6L553.8 153.6L555.4 157.8L558.2 168.1L560.2 182L561.5 196.7L562.3 214.5L562.9 246.2L563.1 281.4L563.6 242.1L564.2 213.1L565 196L566.5 179.9L568.8 166L570.2 160.3L571.9 155.5L573.8 151.6L575.6 149L577.7 147.3L580 146.6"/>
  <path class="s2" d="M60 51.9L101.4 51.9L114.7 52.3L121.8 53L128 53.9L133.9 55.2L139.5 56.8L145.9 59.4L152 62.5L157.8 66.3L163.4 70.6L168.8 75.6L174 81.2L179.2 87.6L184 94.5L189.2 103L194 112L198.6 121.9L202.7 132.2L206.5 143L210 154.8L213.1 167.2L215.6 179.1L217.7 191.2L219.4 203.5L221.7 228.9L222.9 257.6L223.6 300.9"/>
  <path class="s2" d="M224 293L224.8 253.7L225.4 242.5L226.5 231.8L227.7 224.5L229.4 219.1L230.4 217.1L231.5 216L232.7 215.3L234 215.3L236 216.4L238.1 218.7L240.4 222.4L242.9 227.5L247.3 238.8L255.6 264.3L257.5 269L259.3 272.6L261.2 274.9L263.1 276.1L264.8 276.4L268.9 276.3L271.2 277L273.3 278.8L275 281.5L276.6 285.6L278.1 291.2L279.1 296.8L280.2 304.9"/>
  <path class="s2" d="M285.1 304L286.2 293.5L287.6 283.1L289.5 273.8L291.6 266.4L294.1 260.1L296.8 255.6L299.7 252.7L301.2 252L302.6 251.8L304.1 252L305.5 252.7L308.2 255.4L310.7 259.8L312.8 265.5L314.7 273L316.2 281.4L317.4 292.2L318.2 303.1"/>
  <path class="s2" d="M321.6 303.8L322.4 292.6L323.6 281.5L325.1 272.9L327 265.2L329.1 259.4L331.5 254.7L334.3 251.9L335.7 251.1L337.2 250.8L338.6 251L340.1 251.6L342.8 254.3L345.3 258.6L347.6 264.6L349.4 271.9L351.1 281.4L352.4 292.2L353.2 303"/>
  <path class="s2" d="M356.5 305L357.4 293.7L358.6 282.6L360.1 274L361.9 266.4L364 260.7L366.5 256.2L369.2 253.5L370.7 252.8L372.1 252.6L373.6 252.9L375 253.7L377.7 256.5L380.2 261L382.5 267.4L384.4 275.1L385.9 283.7L387.1 294.6L387.9 305.6"/>
  <path class="s2" d="M391.5 303.3L392.3 293.3L393.6 283.1L395 275L396.9 267.8L399 262.4L401.5 258.1L404 255.8L405.2 255.2L406.7 254.9L408.1 255.2L409.4 255.8L412.1 258.4L414.6 262.6L416.7 268L418.5 274.9L420 282.5L421.2 291.8L422.3 303.2"/>
  <path class="s2" d="M426.2 304L427.1 294.4L428.3 284.6L429.8 276.7L431.6 269.7L433.7 264.3L436.2 260.1L438.7 257.8L440 257.2L441.4 257L442.9 257.3L444.1 257.9L446.6 260.3L449.1 264.5L451.2 269.8L453.1 276.6L454.5 284L455.8 293.1L456.8 304.1"/>
  <path class="s2" d="M461 304.1L462 293.2L463.3 284.3L464.7 277.1L466.6 270.5L468.7 265.4L471 261.7L473.5 259.5L474.7 258.9L476.2 258.7L477.6 259L478.9 259.7L481.4 262.1L483.7 266L485.7 271.1L487.6 277.9L489.1 285.2L490.3 294L491.4 304.8"/>
  <path class="s2" d="M495.7 303.7L496.8 293.4L498 284.9L499.5 277.9L501.3 271.4L503.4 266.5L505.7 262.9L508.2 260.7L509.5 260.2L510.9 260L512.4 260.3L513.6 261L516.1 263.5L518.4 267.4L520.5 272.7L522.2 278.7L523.6 285.9L524.9 294.5L525.9 305"/>
  <path class="s2" d="M530.3 305.4L531.3 294.9L532.6 286.2L534 279L535.7 273.1L537.8 267.9L540 264L542.5 261.6L543.8 261L545.3 260.7L546.7 261L548 261.5L550.5 263.8L552.7 267.5L554.8 272.5L556.7 279L558.2 286.1L559.4 294.6L560.4 304.8"/>
  <path class="s2" d="M565 304.1L566.1 294.1L567.3 285.8L568.8 278.8L570.6 272.4L572.7 267.5L575 263.9L577.5 261.7L580 261"/>
  <path class="s3" d="M60 51.9L116.6 52L127.6 52.3L136 52.8L144.3 54L151.8 56L158.8 58.8L165.9 62.6L172.2 66.6L179.4 72L221.7 106.4L236.9 118.1L252.9 130L285.4 152.7L366.3 207.2L388.4 222.9L407.5 237.2L429.1 254.6L448.3 271.6L465.6 288.6L473.7 297.4L481.2 306"/>
  <text x="590" y="147.2">moving average</text>
  <text x="193.1" y="77.3">Butterworth</text>
  <text x="590" y="261.5">windowed sinc</text>
</svg>
<figcaption>Three low-pass filters, magnitude in decibels against normalised frequency. The 31-point moving average is an excellent smoother and a poor frequency filter: its side lobes start 13 dB down. The same 31 taps shaped as a Hamming-windowed sinc reach below −50 dB. The fourth-order Butterworth needs only 9 coefficients, at the price of a phase shift that varies with frequency.</figcaption>
</figure>

| | FIR (no feedback) | IIR (feedback) |
|---|---|---|
| Impulse response | Ends after $M+1$ samples | Decays for ever |
| Stability | Always | Only if all poles of $H$ lie inside the unit circle |
| Phase | Exactly linear if the taps are symmetric, so the waveform is only delayed | Frequency-dependent |
| Cost for a sharp cut-off | Many taps | Few coefficients |
| Design | Windowed sinc, Parks–McClellan | Butterworth (flat), Chebyshev (sharper, with ripple), elliptic (sharpest) |

The simplest IIR filter is the exponential moving average, $y_n = \alpha x_n+(1-\alpha)y_{n-1}$. For small $\alpha$ it has a time constant of about $1/\alpha$ samples and a −3 dB cut-off near $\alpha f_s/2\pi$. It needs one stored number, which is why it turns up in load averages, sensor smoothing and the [Adam optimiser](optimization.html#adam).

Three habits prevent most filter bugs:

- Run high-order IIR filters as cascaded second-order sections (`output="sos"` in SciPy). Expanded polynomial coefficients lose precision badly.
- For recorded data, `sosfiltfilt` runs forwards and then backwards, cancelling the phase shift. It uses future samples, so it cannot run in real time.
- Do not build a filter by zeroing FFT bins. That is a sinc with infinite ripple, wrapped circularly: Gibbs again.

```python
import numpy as np
from scipy import signal

fs = 1000                                   # Hz
t = np.arange(0, 1, 1 / fs)
x = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)
sos = signal.butter(4, 30, fs=fs, output="sos")     # low-pass, 30 Hz
y = signal.sosfiltfilt(sos, x)
err = (y - np.sin(2 * np.pi * 5 * t))[100:-100]
print(f"{np.abs(err).max():.4f}")           # 0.0001
```

## Windows and leakage

Observing a signal for a limited time multiplies it by a rectangle, so its spectrum is convolved with a sinc. A tone that completes a whole number of cycles in the record falls on the zeros of that sinc and looks clean; any other tone spreads over every bin. Fading the ends of the record with a **window** reduces the side lobes and widens the main lobe.

<figure class="fig">
<svg viewBox="0 0 740 350" role="img" aria-label="Spectral leakage with and without a Hann window">
  <path class="grid" d="M60 58.6L360 58.6"/>
  <path class="grid" d="M60 109.2L360 109.2"/>
  <path class="grid" d="M60 159.7L360 159.7"/>
  <path class="grid" d="M60 210.2L360 210.2"/>
  <path class="grid" d="M60 260.7L360 260.7"/>
  <path class="grid" d="M64.5 46L64.5 286"/>
  <path class="grid" d="M155.5 46L155.5 286"/>
  <path class="grid" d="M246.4 46L246.4 286"/>
  <path class="grid" d="M337.3 46L337.3 286"/>
  <text class="t2" x="53" y="62.6" text-anchor="end">0</text>
  <text class="t2" x="53" y="113.2" text-anchor="end">−20</text>
  <text class="t2" x="53" y="163.7" text-anchor="end">−40</text>
  <text class="t2" x="53" y="214.2" text-anchor="end">−60</text>
  <text class="t2" x="53" y="264.7" text-anchor="end">−80</text>
  <text class="t2" x="64.5" y="303" text-anchor="middle">0</text>
  <text class="t2" x="155.5" y="303" text-anchor="middle">10</text>
  <text class="t2" x="246.4" y="303" text-anchor="middle">20</text>
  <text class="t2" x="337.3" y="303" text-anchor="middle">30</text>
  <path class="axis" d="M60 286L360 286"/>
  <path class="axis" d="M60 46L60 286"/>
  <text class="t2" x="210" y="322" text-anchor="middle">bin (cycles per record)</text>
  <text class="th" x="210" y="36" text-anchor="middle">No window</text>
  <text class="t2" x="30" y="36">dB</text>
  <path class="s1" d="M64.5 286L64.5 153"/>
  <path class="s1" d="M73.6 286L73.6 151.2"/>
  <path class="s1" d="M82.7 286L82.7 146.9"/>
  <path class="s1" d="M91.8 286L91.8 141.5"/>
  <path class="s1" d="M100.9 286L100.9 135.7"/>
  <path class="s1" d="M110 286L110 129.7"/>
  <path class="s1" d="M119.1 286L119.1 123.3"/>
  <path class="s1" d="M128.2 286L128.2 116"/>
  <path class="s1" d="M137.3 286L137.3 107.1"/>
  <path class="s1" d="M146.4 286L146.4 94.5"/>
  <path class="s1" d="M155.5 286L155.5 69.1"/>
  <path class="s1" d="M164.5 286L164.5 68"/>
  <path class="s1" d="M173.6 286L173.6 91"/>
  <path class="s1" d="M182.7 286L182.7 101.3"/>
  <path class="s1" d="M191.8 286L191.8 107.7"/>
  <path class="s1" d="M200.9 286L200.9 112.3"/>
  <path class="s1" d="M210 286L210 115.9"/>
  <path class="s1" d="M219.1 286L219.1 118.7"/>
  <path class="s1" d="M228.2 286L228.2 121"/>
  <path class="s1" d="M237.3 286L237.3 123"/>
  <path class="s2" d="M246.4 286L246.4 121.3"/>
  <path class="s1" d="M255.5 286L255.5 126"/>
  <path class="s1" d="M264.5 286L264.5 127.2"/>
  <path class="s1" d="M273.6 286L273.6 128.3"/>
  <path class="s1" d="M282.7 286L282.7 129.1"/>
  <path class="s1" d="M291.8 286L291.8 129.9"/>
  <path class="s1" d="M300.9 286L300.9 130.5"/>
  <path class="s1" d="M310 286L310 131"/>
  <path class="s1" d="M319.1 286L319.1 131.4"/>
  <path class="s1" d="M328.2 286L328.2 131.7"/>
  <path class="s1" d="M337.3 286L337.3 132"/>
  <path class="s1" d="M346.4 286L346.4 132.1"/>
  <path class="s1" d="M355.5 286L355.5 132.1"/>
  <text class="t2" x="250" y="112.3" text-anchor="middle">weak tone</text>
  <path class="grid" d="M420 58.6L720 58.6"/>
  <path class="grid" d="M420 109.2L720 109.2"/>
  <path class="grid" d="M420 159.7L720 159.7"/>
  <path class="grid" d="M420 210.2L720 210.2"/>
  <path class="grid" d="M420 260.7L720 260.7"/>
  <path class="grid" d="M424.5 46L424.5 286"/>
  <path class="grid" d="M515.5 46L515.5 286"/>
  <path class="grid" d="M606.4 46L606.4 286"/>
  <path class="grid" d="M697.3 46L697.3 286"/>
  <text class="t2" x="413" y="62.6" text-anchor="end">0</text>
  <text class="t2" x="413" y="113.2" text-anchor="end">−20</text>
  <text class="t2" x="413" y="163.7" text-anchor="end">−40</text>
  <text class="t2" x="413" y="214.2" text-anchor="end">−60</text>
  <text class="t2" x="413" y="264.7" text-anchor="end">−80</text>
  <text class="t2" x="424.5" y="303" text-anchor="middle">0</text>
  <text class="t2" x="515.5" y="303" text-anchor="middle">10</text>
  <text class="t2" x="606.4" y="303" text-anchor="middle">20</text>
  <text class="t2" x="697.3" y="303" text-anchor="middle">30</text>
  <path class="axis" d="M420 286L720 286"/>
  <path class="axis" d="M420 46L420 286"/>
  <text class="t2" x="570" y="322" text-anchor="middle">bin (cycles per record)</text>
  <text class="th" x="570" y="36" text-anchor="middle">Hann window</text>
  <text class="t2" x="390" y="36">dB</text>
  <path class="s1" d="M424.5 286L424.5 250"/>
  <path class="s1" d="M433.6 286L433.6 242.1"/>
  <path class="s1" d="M442.7 286L442.7 230.3"/>
  <path class="s1" d="M451.8 286L451.8 219.2"/>
  <path class="s1" d="M460.9 286L460.9 208.1"/>
  <path class="s1" d="M470 286L470 196"/>
  <path class="s1" d="M479.1 286L479.1 182"/>
  <path class="s1" d="M488.2 286L488.2 164.5"/>
  <path class="s1" d="M497.3 286L497.3 140.3"/>
  <path class="s1" d="M506.4 286L506.4 97.5"/>
  <path class="s1" d="M515.5 286L515.5 62.2"/>
  <path class="s1" d="M524.5 286L524.5 62.2"/>
  <path class="s1" d="M533.6 286L533.6 97.5"/>
  <path class="s1" d="M542.7 286L542.7 140.2"/>
  <path class="s1" d="M551.8 286L551.8 164.3"/>
  <path class="s1" d="M560.9 286L560.9 181.6"/>
  <path class="s1" d="M570 286L570 195.1"/>
  <path class="s1" d="M579.1 286L579.1 206.3"/>
  <path class="s1" d="M588.2 286L588.2 215.9"/>
  <path class="s1" d="M597.3 286L597.3 174.1"/>
  <path class="s2" d="M606.4 286L606.4 159.9"/>
  <path class="s1" d="M615.5 286L615.5 174.5"/>
  <path class="s1" d="M624.5 286L624.5 244.6"/>
  <path class="s1" d="M633.6 286L633.6 250.4"/>
  <path class="s1" d="M642.7 286L642.7 256"/>
  <path class="s1" d="M651.8 286L651.8 261.3"/>
  <path class="s1" d="M660.9 286L660.9 266.7"/>
  <path class="s1" d="M670 286L670 272.1"/>
  <path class="s1" d="M679.1 286L679.1 277.7"/>
  <path class="s1" d="M688.2 286L688.2 283.8"/>
  <text class="t2" x="610" y="150.9" text-anchor="middle">weak tone</text>
</svg>
<figcaption>The DFT of 64 samples containing a strong tone at 10.5 cycles and a tone 100 times weaker at 20 cycles. With no window (left) the strong tone leaks across every bin and buries the weak one. A Hann window (right) widens the main peak and exposes it.</figcaption>
</figure>

| Window | Highest side lobe | Noise bandwidth (bins) | Worst amplitude error between bins | Use |
|---|---|---|---|---|
| Rectangular | −13.3 dB | 1.00 | 3.9 dB | Transients that fit inside the record; exact whole periods |
| Hann | −31.5 dB | 1.50 | 1.4 dB | General purpose; side lobes fall fast |
| Hamming | −42.4 dB | 1.36 | 1.8 dB | Nearest side lobe suppressed; distant ones fall slowly |
| Blackman | −58.1 dB | 1.73 | 1.1 dB | Weak tone near a strong one |
| Flat-top | −88 dB | 3.77 | 0.01 dB | Measuring amplitude accurately |

The figures are computed for 64-point periodic windows.

For noisy signals a single FFT is not enough. The periodogram of white noise does not become less ragged as the record grows; you only get more ragged bins. **Welch's method** (`scipy.signal.welch`) splits the record into overlapping windowed segments and averages their power spectra, trading resolution for lower variance.

## Time and frequency together

A Fourier transform says which frequencies occur, not when. The **short-time Fourier transform** applies a sliding window and transforms each piece; its squared magnitude is the spectrogram. The window length must be chosen, and uncertainty makes that a real choice: 50 ms resolves the pitch of speech, 5 ms resolves its consonants, and no single window does both.

<figure class="fig">
<svg viewBox="0 0 740 280" role="img" aria-label="Time-frequency tilings for the short-time Fourier transform and wavelets">
  <text class="th" x="135" y="24" text-anchor="middle">STFT, long window</text>
  <text class="t2" x="135" y="250" text-anchor="middle">time</text>
  <rect class="box" x="40" y="40" width="47.5" height="24"/>
  <rect class="box" x="40" y="64" width="47.5" height="24"/>
  <rect class="box" x="40" y="88" width="47.5" height="24"/>
  <rect class="box" x="40" y="112" width="47.5" height="24"/>
  <rect class="box" x="40" y="136" width="47.5" height="24"/>
  <rect class="box" x="40" y="160" width="47.5" height="24"/>
  <rect class="box" x="40" y="184" width="47.5" height="24"/>
  <rect class="box" x="40" y="208" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="40" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="64" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="88" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="112" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="160" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="184" width="47.5" height="24"/>
  <rect class="box" x="87.5" y="208" width="47.5" height="24"/>
  <rect class="box" x="135" y="40" width="47.5" height="24"/>
  <rect class="box" x="135" y="64" width="47.5" height="24"/>
  <rect class="box" x="135" y="88" width="47.5" height="24"/>
  <rect class="box" x="135" y="112" width="47.5" height="24"/>
  <rect class="box" x="135" y="136" width="47.5" height="24"/>
  <rect class="box" x="135" y="160" width="47.5" height="24"/>
  <rect class="box" x="135" y="184" width="47.5" height="24"/>
  <rect class="box" x="135" y="208" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="40" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="64" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="88" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="112" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="136" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="160" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="184" width="47.5" height="24"/>
  <rect class="box" x="182.5" y="208" width="47.5" height="24"/>
  <rect class="w1" x="87.5" y="136" width="47.5" height="24"/>
  <text class="th" x="385" y="24" text-anchor="middle">STFT, short window</text>
  <text class="t2" x="385" y="250" text-anchor="middle">time</text>
  <rect class="box" x="290" y="40" width="23.8" height="48"/>
  <rect class="box" x="290" y="88" width="23.8" height="48"/>
  <rect class="box" x="290" y="136" width="23.8" height="48"/>
  <rect class="box" x="290" y="184" width="23.8" height="48"/>
  <rect class="box" x="313.8" y="40" width="23.8" height="48"/>
  <rect class="box" x="313.8" y="88" width="23.8" height="48"/>
  <rect class="box" x="313.8" y="184" width="23.8" height="48"/>
  <rect class="box" x="337.5" y="40" width="23.8" height="48"/>
  <rect class="box" x="337.5" y="88" width="23.8" height="48"/>
  <rect class="box" x="337.5" y="136" width="23.8" height="48"/>
  <rect class="box" x="337.5" y="184" width="23.8" height="48"/>
  <rect class="box" x="361.2" y="40" width="23.8" height="48"/>
  <rect class="box" x="361.2" y="88" width="23.8" height="48"/>
  <rect class="box" x="361.2" y="136" width="23.8" height="48"/>
  <rect class="box" x="361.2" y="184" width="23.8" height="48"/>
  <rect class="box" x="385" y="40" width="23.8" height="48"/>
  <rect class="box" x="385" y="88" width="23.8" height="48"/>
  <rect class="box" x="385" y="136" width="23.8" height="48"/>
  <rect class="box" x="385" y="184" width="23.8" height="48"/>
  <rect class="box" x="408.8" y="40" width="23.8" height="48"/>
  <rect class="box" x="408.8" y="88" width="23.8" height="48"/>
  <rect class="box" x="408.8" y="136" width="23.8" height="48"/>
  <rect class="box" x="408.8" y="184" width="23.8" height="48"/>
  <rect class="box" x="432.5" y="40" width="23.8" height="48"/>
  <rect class="box" x="432.5" y="88" width="23.8" height="48"/>
  <rect class="box" x="432.5" y="136" width="23.8" height="48"/>
  <rect class="box" x="432.5" y="184" width="23.8" height="48"/>
  <rect class="box" x="456.2" y="40" width="23.8" height="48"/>
  <rect class="box" x="456.2" y="88" width="23.8" height="48"/>
  <rect class="box" x="456.2" y="136" width="23.8" height="48"/>
  <rect class="box" x="456.2" y="184" width="23.8" height="48"/>
  <rect class="w1" x="313.8" y="136" width="23.8" height="48"/>
  <text class="th" x="635" y="24" text-anchor="middle">Wavelet transform</text>
  <text class="t2" x="635" y="250" text-anchor="middle">time</text>
  <rect class="box" x="540" y="40" width="11.9" height="96"/>
  <rect class="box" x="551.9" y="40" width="11.9" height="96"/>
  <rect class="box" x="563.8" y="40" width="11.9" height="96"/>
  <rect class="box" x="575.6" y="40" width="11.9" height="96"/>
  <rect class="box" x="599.4" y="40" width="11.9" height="96"/>
  <rect class="box" x="611.2" y="40" width="11.9" height="96"/>
  <rect class="box" x="623.1" y="40" width="11.9" height="96"/>
  <rect class="box" x="635" y="40" width="11.9" height="96"/>
  <rect class="box" x="646.9" y="40" width="11.9" height="96"/>
  <rect class="box" x="658.8" y="40" width="11.9" height="96"/>
  <rect class="box" x="670.6" y="40" width="11.9" height="96"/>
  <rect class="box" x="682.5" y="40" width="11.9" height="96"/>
  <rect class="box" x="694.4" y="40" width="11.9" height="96"/>
  <rect class="box" x="706.2" y="40" width="11.9" height="96"/>
  <rect class="box" x="718.1" y="40" width="11.9" height="96"/>
  <rect class="w1" x="587.5" y="40" width="11.9" height="96"/>
  <rect class="box" x="540" y="136" width="23.8" height="48"/>
  <rect class="box" x="563.8" y="136" width="23.8" height="48"/>
  <rect class="box" x="611.2" y="136" width="23.8" height="48"/>
  <rect class="box" x="635" y="136" width="23.8" height="48"/>
  <rect class="box" x="658.8" y="136" width="23.8" height="48"/>
  <rect class="box" x="682.5" y="136" width="23.8" height="48"/>
  <rect class="box" x="706.2" y="136" width="23.8" height="48"/>
  <rect class="w1" x="587.5" y="136" width="23.8" height="48"/>
  <rect class="box" x="540" y="184" width="47.5" height="24"/>
  <rect class="box" x="635" y="184" width="47.5" height="24"/>
  <rect class="box" x="682.5" y="184" width="47.5" height="24"/>
  <rect class="w1" x="587.5" y="184" width="47.5" height="24"/>
  <rect class="box" x="635" y="208" width="95" height="12"/>
  <rect class="w1" x="540" y="208" width="95" height="12"/>
  <rect class="box" x="540" y="220" width="95" height="12"/>
  <rect class="box" x="635" y="220" width="95" height="12"/>
  <text class="t2" x="26" y="136" text-anchor="middle" transform="rotate(-90 26 136)">frequency</text>
</svg>
<figcaption>Each cell is one coefficient, and all cells have the same area, as the uncertainty principle requires. The STFT fixes one compromise for all frequencies: a long window (left) or a short one (centre). Wavelets (right) use brief windows at high frequency and long ones at low frequency.</figcaption>
</figure>

**Wavelets** replace the fixed window with one brief oscillating shape $\psi$ (with zero mean), stretched and shifted:

$$\psi_{j,k}(t) = 2^{-j/2}\,\psi(2^{-j}t-k).$$

Each scale sees the signal at its own resolution. This suits signals made of long smooth stretches with occasional sharp events, such as images, seismograms and [gravitational-wave chirps](../physics/relativity/gravitational-waves.html).

**Worked example: the Haar transform.** Replace pairs by their average and half-difference, then repeat on the averages. For $[9,7,3,5]$:

| Level | Averages | Details |
|---|---|---|
| Input | 9, 7, 3, 5 | |
| 1 | 8, 4 | 1, −1 |
| 2 | 6 | 2 |

The transform is $[6,\ 2,\ 1,-1]$: the overall mean, the coarse difference, then the fine differences. Undo it by adding and subtracting. (Scaling by $\sqrt2$ at each level makes it orthonormal.) The cost is $O(N)$, less than an FFT. Where the signal is smooth the details are close to zero, so discarding small ones compresses or denoises without blurring the edges. JPEG 2000 does this with smoother wavelets; ordinary JPEG uses a cosine transform on 8×8 blocks.

## See also

- [Differential Equations](differential-equations.html): where separation of variables produces Fourier series.
- [Linear Algebra](linear-algebra.html): orthogonal bases and projections, the idea underneath all of this.
- [Optics](../physics/electromagnetism/optics.html): a far-field diffraction pattern is the Fourier transform of the aperture.
- [Information & Coding Theory](../advanced/information-coding-theory/): what bandwidth and noise allow a channel to carry.
- [Audio Design](../gamedev/audio-design.html): filters and sample rates at work.
