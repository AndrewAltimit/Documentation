---
layout: docs
title: "Relativity: Gravitational Waves"
description: "What a gravitational wave is, how binaries make them, how interferometers and pulsar timing detect them, and the record of detections to December 2026."
permalink: /docs/physics/relativity/gravitational-waves.html
---

A gravitational wave is a travelling change in the distances between freely falling objects. Moving masses make them, but so weakly that only black holes and neutron stars at a good fraction of the speed of light produce a signal we can measure, and even then the 4 km arms of LIGO change length by less than a hundredth of a proton's width. On 14 September 2015 that measurement succeeded for the first time. By May 2026 the catalogue held 390 candidates.

This page goes from the linearized field equations to the two polarizations, the quadrupole formula, the chirp of a merging binary, the detectors, and what they have found. The [inspiral lab](#the-chirp-mass) shows how much can be read from a chirp by eye. It assumes [General Relativity](general-relativity.html) and the differential geometry on [Tensor Formalism](tensor-formalism.html).

**Conventions.** Geometric units $G = c = 1$ except where $G$ and $c$ are shown explicitly. Signature $(-,+,+,+)$. Greek indices run over $0$–$3$, Latin over spatial $1$–$3$; repeated indices are summed. $\Box \equiv \eta^{\mu\nu}\partial_\mu\partial_\nu = -\partial_t^2 + \nabla^2$ is the flat-space d'Alembertian.

## Linearized Gravity

Between source and detector, spacetime is very nearly flat, so the gravitational field can be treated as a small perturbation of Minkowski space. Linearizing the Einstein equations turns them into a wave equation with the same structure as electromagnetism in Lorenz gauge.

### The weak-field metric

Write

$$g_{\mu\nu} = \eta_{\mu\nu} + h_{\mu\nu}, \qquad |h_{\mu\nu}| \ll 1$$

and keep only terms linear in $h_{\mu\nu}$. Indices are raised and lowered with $\eta_{\mu\nu}$, since using $g_{\mu\nu}$ would only add second-order terms. To this order the Christoffel symbols and Ricci tensor are

$$\Gamma^\lambda_{\mu\nu} = \frac{1}{2}\eta^{\lambda\sigma}\left(\partial_\mu h_{\sigma\nu} + \partial_\nu h_{\sigma\mu} - \partial_\sigma h_{\mu\nu}\right)$$

$$R_{\mu\nu} = \frac{1}{2}\left(\partial_\sigma\partial_\mu h^\sigma{}_\nu + \partial_\sigma\partial_\nu h^\sigma{}_\mu - \Box h_{\mu\nu} - \partial_\mu\partial_\nu h\right)$$

where $h \equiv \eta^{\mu\nu}h_{\mu\nu}$ is the trace.

### The trace-reversed perturbation

Define the **trace-reversed** perturbation

$$\bar{h}_{\mu\nu} \equiv h_{\mu\nu} - \frac{1}{2}\eta_{\mu\nu} h$$

so called because $\bar{h} = -h$; the inverse is $h_{\mu\nu} = \bar{h}_{\mu\nu} - \tfrac{1}{2}\eta_{\mu\nu}\bar{h}$. The linearized Einstein tensor becomes

$$G_{\mu\nu} = -\frac{1}{2}\Box \bar{h}_{\mu\nu} + \partial_\alpha\partial_{(\mu}\bar{h}^\alpha{}_{\nu)} - \frac{1}{2}\eta_{\mu\nu}\partial_\alpha\partial_\beta \bar{h}^{\alpha\beta}$$

The last two terms involve only the divergence $\partial_\alpha\bar{h}^{\alpha\beta}$, which a coordinate choice can remove.

### Gauge freedom and the Lorenz gauge

An infinitesimal coordinate change $x^\mu \to x^\mu + \xi^\mu$ leaves $\eta_{\mu\nu}$ unchanged but shifts the perturbation:

$$h_{\mu\nu} \to h_{\mu\nu} - \partial_\mu\xi_\nu - \partial_\nu\xi_\mu$$

This is the gauge freedom of linearized gravity, the analogue of $A_\mu \to A_\mu - \partial_\mu\chi$ in electromagnetism; only gauge-invariant quantities, such as the linearized Riemann tensor, are physical. Under this change $\partial_\mu\bar{h}^{\mu\nu} \to \partial_\mu\bar{h}^{\mu\nu} - \Box\xi^\nu$, so solving $\Box\xi^\nu = \partial_\mu\bar{h}^{\mu\nu}$ reaches the **Lorenz** (harmonic, de Donder) **gauge**

$$\partial_\mu \bar{h}^{\mu\nu} = 0$$

in which the linearized field equations become a set of decoupled, sourced wave equations:

$$\Box \bar{h}_{\mu\nu} = -16\pi G\, T_{\mu\nu}$$

Compare Maxwell's $\Box A^\mu = -4\pi J^\mu$ in Gaussian units. Disturbances propagate at the speed of light; in vacuum, $\Box \bar{h}_{\mu\nu} = 0$.

The Lorenz condition does not use up all the freedom: any further $\xi^\mu$ with $\Box\xi^\mu = 0$ preserves it. This residual freedom is used next to remove the non-radiative components.

## The Transverse–Traceless Gauge

### Definition

Take a vacuum plane wave $\bar{h}_{\mu\nu} = A_{\mu\nu}e^{ik_\alpha x^\alpha}$. The wave equation forces $k_\alpha k^\alpha = 0$ (the wave vector is null, so the wave travels at $c$), and the Lorenz condition forces $k^\mu A_{\mu\nu} = 0$. The residual gauge freedom can then impose

$$h_{0\mu} = 0, \qquad h^i{}_i = 0, \qquad \partial^i h_{ij} = 0$$

so the perturbation is purely spatial, traceless, and transverse to the direction of propagation. This is the **transverse–traceless (TT) gauge**. Because the wave is traceless, $\bar{h}_{ij} = h_{ij}$, written $h^{TT}_{ij}$.

### Two polarizations

A symmetric $4\times4$ tensor has 10 components. The Lorenz condition removes 4 and the residual gauge freedom removes 4 more, leaving **2 physical degrees of freedom**. For a wave travelling along $z$:

$$h^{TT}_{ij} = \begin{pmatrix} h_+ & h_\times & 0 \\ h_\times & -h_+ & 0 \\ 0 & 0 & 0 \end{pmatrix}\cos\left[\omega(t - z)\right]$$

The amplitudes $h_+$ ("plus") and $h_\times$ ("cross") are the two **polarizations**. Under a rotation by angle $\psi$ about the propagation axis they mix with angle $2\psi$, the signature of a **helicity-2** (spin-2) field: the two linear polarizations are $45^\circ$ apart, compared with $90^\circ$ for the helicity-1 photon. Generic metric theories of gravity allow up to six polarizations (adding two vector and two scalar modes); detector networks constrain these, and data so far are consistent with GR's two tensor modes.

### Effect on free test masses

In TT coordinates, freely falling masses keep fixed coordinates, but the *proper* distance between them oscillates. For masses separated by $L$ along unit vector $\hat n$ in the transverse plane,

$$\frac{\delta L}{L} = \frac{1}{2}\,h^{TT}_{ij}\,n^i n^j$$

A $+$ wave stretches a ring of particles along $x$ while squeezing it along $y$, then reverses; a $\times$ wave does the same along axes rotated by $45^\circ$. The dimensionless **strain** $h$ is thus a fractional length change. Typical waves reaching Earth have $h \sim 10^{-21}$; over a 4 km arm that is $\delta L = hL/2 \sim 2\times10^{-18}$ m, about $1/400$ of a proton radius.

> **Why can light measure this if the wave stretches light too?** The wave does stretch light already in the arm, but a round trip takes far less time than a wave period, and fresh light keeps entering with the laser's own wavelength. What is compared is arrival time. A longer arm means later arrival, whatever happened to the wavelength on the way.
{: .tip }

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="A ring of free test masses deformed by plus and cross polarized gravitational waves over one cycle">
  <text class="ti" x="16" y="91">h₊</text>
  <text class="t2" x="16" y="111">plus</text>
  <circle class="grid" cx="130" cy="95" r="40"/>
  <path class="s1" d="M180 95L179.7 91.9L178.9 88.8L177.6 85.7L175.7 82.8L173.3 80L170.5 77.4L167.2 74.9L163.5 72.7L159.4 70.7L155 69L150.3 67.6L145.5 66.5L140.4 65.7L135.2 65.2L130 65L124.8 65.2L119.6 65.7L114.5 66.5L109.7 67.6L105 69L100.6 70.7L96.5 72.7L92.8 74.9L89.5 77.4L86.7 80L84.3 82.8L82.4 85.7L81.1 88.8L80.3 91.9L80 95L80.3 98.1L81.1 101.2L82.4 104.3L84.3 107.2L86.7 110L89.5 112.6L92.8 115.1L96.5 117.3L100.6 119.3L105 121L109.7 122.4L114.5 123.5L119.6 124.3L124.8 124.8L130 125L135.2 124.8L140.4 124.3L145.5 123.5L150.3 122.4L155 121L159.4 119.3L163.5 117.3L167.2 115.1L170.5 112.6L173.3 110L175.7 107.2L177.6 104.3L178.9 101.2L179.7 98.1L180 95Z"/>
  <circle class="f1" cx="180" cy="95" r="3.6"/>
  <circle class="f1" cx="173.3" cy="80" r="3.6"/>
  <circle class="f1" cx="155" cy="69" r="3.6"/>
  <circle class="f1" cx="130" cy="65" r="3.6"/>
  <circle class="f1" cx="105" cy="69" r="3.6"/>
  <circle class="f1" cx="86.7" cy="80" r="3.6"/>
  <circle class="f1" cx="80" cy="95" r="3.6"/>
  <circle class="f1" cx="86.7" cy="110" r="3.6"/>
  <circle class="f1" cx="105" cy="121" r="3.6"/>
  <circle class="f1" cx="130" cy="125" r="3.6"/>
  <circle class="f1" cx="155" cy="121" r="3.6"/>
  <circle class="f1" cx="173.3" cy="110" r="3.6"/>
  <text class="t2" x="130" y="22" text-anchor="middle">phase 0</text>
  <circle class="grid" cx="262" cy="95" r="40"/>
  <path class="s1" d="M302 95L301.8 90.8L301.1 86.7L300 82.6L298.5 78.7L296.6 75L294.4 71.5L291.7 68.2L288.8 65.3L285.5 62.6L282 60.4L278.3 58.5L274.4 57L270.3 55.9L266.2 55.2L262 55L257.8 55.2L253.7 55.9L249.6 57L245.7 58.5L242 60.4L238.5 62.6L235.2 65.3L232.3 68.2L229.6 71.5L227.4 75L225.5 78.7L224 82.6L222.9 86.7L222.2 90.8L222 95L222.2 99.2L222.9 103.3L224 107.4L225.5 111.3L227.4 115L229.6 118.5L232.3 121.8L235.2 124.7L238.5 127.4L242 129.6L245.7 131.5L249.6 133L253.7 134.1L257.8 134.8L262 135L266.2 134.8L270.3 134.1L274.4 133L278.3 131.5L282 129.6L285.5 127.4L288.8 124.7L291.7 121.8L294.4 118.5L296.6 115L298.5 111.3L300 107.4L301.1 103.3L301.8 99.2L302 95Z"/>
  <circle class="f1" cx="302" cy="95" r="3.6"/>
  <circle class="f1" cx="296.6" cy="75" r="3.6"/>
  <circle class="f1" cx="282" cy="60.4" r="3.6"/>
  <circle class="f1" cx="262" cy="55" r="3.6"/>
  <circle class="f1" cx="242" cy="60.4" r="3.6"/>
  <circle class="f1" cx="227.4" cy="75" r="3.6"/>
  <circle class="f1" cx="222" cy="95" r="3.6"/>
  <circle class="f1" cx="227.4" cy="115" r="3.6"/>
  <circle class="f1" cx="242" cy="129.6" r="3.6"/>
  <circle class="f1" cx="262" cy="135" r="3.6"/>
  <circle class="f1" cx="282" cy="129.6" r="3.6"/>
  <circle class="f1" cx="296.6" cy="115" r="3.6"/>
  <text class="t2" x="262" y="22" text-anchor="middle">¼ cycle</text>
  <circle class="grid" cx="394" cy="95" r="40"/>
  <path class="s1" d="M424 95L423.8 89.8L423.3 84.6L422.5 79.5L421.4 74.7L420 70L418.3 65.6L416.3 61.5L414.1 57.8L411.6 54.5L409 51.7L406.2 49.3L403.3 47.4L400.2 46.1L397.1 45.3L394 45L390.9 45.3L387.8 46.1L384.7 47.4L381.8 49.3L379 51.7L376.4 54.5L373.9 57.8L371.7 61.5L369.7 65.6L368 70L366.6 74.7L365.5 79.5L364.7 84.6L364.2 89.8L364 95L364.2 100.2L364.7 105.4L365.5 110.5L366.6 115.3L368 120L369.7 124.4L371.7 128.5L373.9 132.2L376.4 135.5L379 138.3L381.8 140.7L384.7 142.6L387.8 143.9L390.9 144.7L394 145L397.1 144.7L400.2 143.9L403.3 142.6L406.2 140.7L409 138.3L411.6 135.5L414.1 132.2L416.3 128.5L418.3 124.4L420 120L421.4 115.3L422.5 110.5L423.3 105.4L423.8 100.2L424 95Z"/>
  <circle class="f1" cx="424" cy="95" r="3.6"/>
  <circle class="f1" cx="420" cy="70" r="3.6"/>
  <circle class="f1" cx="409" cy="51.7" r="3.6"/>
  <circle class="f1" cx="394" cy="45" r="3.6"/>
  <circle class="f1" cx="379" cy="51.7" r="3.6"/>
  <circle class="f1" cx="368" cy="70" r="3.6"/>
  <circle class="f1" cx="364" cy="95" r="3.6"/>
  <circle class="f1" cx="368" cy="120" r="3.6"/>
  <circle class="f1" cx="379" cy="138.3" r="3.6"/>
  <circle class="f1" cx="394" cy="145" r="3.6"/>
  <circle class="f1" cx="409" cy="138.3" r="3.6"/>
  <circle class="f1" cx="420" cy="120" r="3.6"/>
  <text class="t2" x="394" y="22" text-anchor="middle">½ cycle</text>
  <circle class="grid" cx="526" cy="95" r="40"/>
  <path class="s1" d="M566 95L565.8 90.8L565.1 86.7L564 82.6L562.5 78.7L560.6 75L558.4 71.5L555.7 68.2L552.8 65.3L549.5 62.6L546 60.4L542.3 58.5L538.4 57L534.3 55.9L530.2 55.2L526 55L521.8 55.2L517.7 55.9L513.6 57L509.7 58.5L506 60.4L502.5 62.6L499.2 65.3L496.3 68.2L493.6 71.5L491.4 75L489.5 78.7L488 82.6L486.9 86.7L486.2 90.8L486 95L486.2 99.2L486.9 103.3L488 107.4L489.5 111.3L491.4 115L493.6 118.5L496.3 121.8L499.2 124.7L502.5 127.4L506 129.6L509.7 131.5L513.6 133L517.7 134.1L521.8 134.8L526 135L530.2 134.8L534.3 134.1L538.4 133L542.3 131.5L546 129.6L549.5 127.4L552.8 124.7L555.7 121.8L558.4 118.5L560.6 115L562.5 111.3L564 107.4L565.1 103.3L565.8 99.2L566 95Z"/>
  <circle class="f1" cx="566" cy="95" r="3.6"/>
  <circle class="f1" cx="560.6" cy="75" r="3.6"/>
  <circle class="f1" cx="546" cy="60.4" r="3.6"/>
  <circle class="f1" cx="526" cy="55" r="3.6"/>
  <circle class="f1" cx="506" cy="60.4" r="3.6"/>
  <circle class="f1" cx="491.4" cy="75" r="3.6"/>
  <circle class="f1" cx="486" cy="95" r="3.6"/>
  <circle class="f1" cx="491.4" cy="115" r="3.6"/>
  <circle class="f1" cx="506" cy="129.6" r="3.6"/>
  <circle class="f1" cx="526" cy="135" r="3.6"/>
  <circle class="f1" cx="546" cy="129.6" r="3.6"/>
  <circle class="f1" cx="560.6" cy="115" r="3.6"/>
  <text class="t2" x="526" y="22" text-anchor="middle">¾ cycle</text>
  <circle class="grid" cx="658" cy="95" r="40"/>
  <path class="s1" d="M708 95L707.7 91.9L706.9 88.8L705.6 85.7L703.7 82.8L701.3 80L698.5 77.4L695.2 74.9L691.5 72.7L687.4 70.7L683 69L678.3 67.6L673.5 66.5L668.4 65.7L663.2 65.2L658 65L652.8 65.2L647.6 65.7L642.5 66.5L637.7 67.6L633 69L628.6 70.7L624.5 72.7L620.8 74.9L617.5 77.4L614.7 80L612.3 82.8L610.4 85.7L609.1 88.8L608.3 91.9L608 95L608.3 98.1L609.1 101.2L610.4 104.3L612.3 107.2L614.7 110L617.5 112.6L620.8 115.1L624.5 117.3L628.6 119.3L633 121L637.7 122.4L642.5 123.5L647.6 124.3L652.8 124.8L658 125L663.2 124.8L668.4 124.3L673.5 123.5L678.3 122.4L683 121L687.4 119.3L691.5 117.3L695.2 115.1L698.5 112.6L701.3 110L703.7 107.2L705.6 104.3L706.9 101.2L707.7 98.1L708 95Z"/>
  <circle class="f1" cx="708" cy="95" r="3.6"/>
  <circle class="f1" cx="701.3" cy="80" r="3.6"/>
  <circle class="f1" cx="683" cy="69" r="3.6"/>
  <circle class="f1" cx="658" cy="65" r="3.6"/>
  <circle class="f1" cx="633" cy="69" r="3.6"/>
  <circle class="f1" cx="614.7" cy="80" r="3.6"/>
  <circle class="f1" cx="608" cy="95" r="3.6"/>
  <circle class="f1" cx="614.7" cy="110" r="3.6"/>
  <circle class="f1" cx="633" cy="121" r="3.6"/>
  <circle class="f1" cx="658" cy="125" r="3.6"/>
  <circle class="f1" cx="683" cy="121" r="3.6"/>
  <circle class="f1" cx="701.3" cy="110" r="3.6"/>
  <text class="t2" x="658" y="22" text-anchor="middle">1 cycle</text>
  <text class="ti" x="16" y="221">h×</text>
  <text class="t2" x="16" y="241">cross</text>
  <circle class="grid" cx="130" cy="225" r="40"/>
  <path class="s2" d="M170 215L170.8 210.9L171.2 206.9L171.1 203.1L170.6 199.6L169.6 196.3L168.2 193.4L166.4 190.8L164.2 188.6L161.6 186.8L158.7 185.4L155.4 184.4L151.9 183.9L148.1 183.8L144.1 184.2L140 185L135.8 186.3L131.5 188L127.1 190L122.9 192.5L118.7 195.4L114.6 198.5L110.7 202L107 205.7L103.5 209.6L100.4 213.7L97.5 217.9L95 222.1L93 226.5L91.3 230.8L90 235L89.2 239.1L88.8 243.1L88.9 246.9L89.4 250.4L90.4 253.7L91.8 256.6L93.6 259.2L95.8 261.4L98.4 263.2L101.3 264.6L104.6 265.6L108.1 266.1L111.9 266.2L115.9 265.8L120 265L124.2 263.7L128.5 262L132.9 260L137.1 257.5L141.3 254.6L145.4 251.5L149.3 248L153 244.3L156.5 240.4L159.6 236.3L162.5 232.1L165 227.9L167 223.5L168.7 219.2L170 215Z"/>
  <circle class="f2" cx="170" cy="215" r="3.6"/>
  <circle class="f2" cx="169.6" cy="196.3" r="3.6"/>
  <circle class="f2" cx="158.7" cy="185.4" r="3.6"/>
  <circle class="f2" cx="140" cy="185" r="3.6"/>
  <circle class="f2" cx="118.7" cy="195.4" r="3.6"/>
  <circle class="f2" cx="100.4" cy="213.7" r="3.6"/>
  <circle class="f2" cx="90" cy="235" r="3.6"/>
  <circle class="f2" cx="90.4" cy="253.7" r="3.6"/>
  <circle class="f2" cx="101.3" cy="264.6" r="3.6"/>
  <circle class="f2" cx="120" cy="265" r="3.6"/>
  <circle class="f2" cx="141.3" cy="254.6" r="3.6"/>
  <circle class="f2" cx="159.6" cy="236.3" r="3.6"/>
  <circle class="grid" cx="262" cy="225" r="40"/>
  <path class="s2" d="M302 225L301.8 220.8L301.1 216.7L300 212.6L298.5 208.7L296.6 205L294.4 201.5L291.7 198.2L288.8 195.3L285.5 192.6L282 190.4L278.3 188.5L274.4 187L270.3 185.9L266.2 185.2L262 185L257.8 185.2L253.7 185.9L249.6 187L245.7 188.5L242 190.4L238.5 192.6L235.2 195.3L232.3 198.2L229.6 201.5L227.4 205L225.5 208.7L224 212.6L222.9 216.7L222.2 220.8L222 225L222.2 229.2L222.9 233.3L224 237.4L225.5 241.3L227.4 245L229.6 248.5L232.3 251.8L235.2 254.7L238.5 257.4L242 259.6L245.7 261.5L249.6 263L253.7 264.1L257.8 264.8L262 265L266.2 264.8L270.3 264.1L274.4 263L278.3 261.5L282 259.6L285.5 257.4L288.8 254.7L291.7 251.8L294.4 248.5L296.6 245L298.5 241.3L300 237.4L301.1 233.3L301.8 229.2L302 225Z"/>
  <circle class="f2" cx="302" cy="225" r="3.6"/>
  <circle class="f2" cx="296.6" cy="205" r="3.6"/>
  <circle class="f2" cx="282" cy="190.4" r="3.6"/>
  <circle class="f2" cx="262" cy="185" r="3.6"/>
  <circle class="f2" cx="242" cy="190.4" r="3.6"/>
  <circle class="f2" cx="227.4" cy="205" r="3.6"/>
  <circle class="f2" cx="222" cy="225" r="3.6"/>
  <circle class="f2" cx="227.4" cy="245" r="3.6"/>
  <circle class="f2" cx="242" cy="259.6" r="3.6"/>
  <circle class="f2" cx="262" cy="265" r="3.6"/>
  <circle class="f2" cx="282" cy="259.6" r="3.6"/>
  <circle class="f2" cx="296.6" cy="245" r="3.6"/>
  <circle class="grid" cx="394" cy="225" r="40"/>
  <path class="s2" d="M434 235L432.7 230.8L431 226.5L429 222.1L426.5 217.9L423.6 213.7L420.5 209.6L417 205.7L413.3 202L409.4 198.5L405.3 195.4L401.1 192.5L396.9 190L392.5 188L388.2 186.3L384 185L379.9 184.2L375.9 183.8L372.1 183.9L368.6 184.4L365.3 185.4L362.4 186.8L359.8 188.6L357.6 190.8L355.8 193.4L354.4 196.3L353.4 199.6L352.9 203.1L352.8 206.9L353.2 210.9L354 215L355.3 219.2L357 223.5L359 227.9L361.5 232.1L364.4 236.3L367.5 240.4L371 244.3L374.7 248L378.6 251.5L382.7 254.6L386.9 257.5L391.1 260L395.5 262L399.8 263.7L404 265L408.1 265.8L412.1 266.2L415.9 266.1L419.4 265.6L422.7 264.6L425.6 263.2L428.2 261.4L430.4 259.2L432.2 256.6L433.6 253.7L434.6 250.4L435.1 246.9L435.2 243.1L434.8 239.1L434 235Z"/>
  <circle class="f2" cx="434" cy="235" r="3.6"/>
  <circle class="f2" cx="423.6" cy="213.7" r="3.6"/>
  <circle class="f2" cx="405.3" cy="195.4" r="3.6"/>
  <circle class="f2" cx="384" cy="185" r="3.6"/>
  <circle class="f2" cx="365.3" cy="185.4" r="3.6"/>
  <circle class="f2" cx="354.4" cy="196.3" r="3.6"/>
  <circle class="f2" cx="354" cy="215" r="3.6"/>
  <circle class="f2" cx="364.4" cy="236.3" r="3.6"/>
  <circle class="f2" cx="382.7" cy="254.6" r="3.6"/>
  <circle class="f2" cx="404" cy="265" r="3.6"/>
  <circle class="f2" cx="422.7" cy="264.6" r="3.6"/>
  <circle class="f2" cx="433.6" cy="253.7" r="3.6"/>
  <circle class="grid" cx="526" cy="225" r="40"/>
  <path class="s2" d="M566 225L565.8 220.8L565.1 216.7L564 212.6L562.5 208.7L560.6 205L558.4 201.5L555.7 198.2L552.8 195.3L549.5 192.6L546 190.4L542.3 188.5L538.4 187L534.3 185.9L530.2 185.2L526 185L521.8 185.2L517.7 185.9L513.6 187L509.7 188.5L506 190.4L502.5 192.6L499.2 195.3L496.3 198.2L493.6 201.5L491.4 205L489.5 208.7L488 212.6L486.9 216.7L486.2 220.8L486 225L486.2 229.2L486.9 233.3L488 237.4L489.5 241.3L491.4 245L493.6 248.5L496.3 251.8L499.2 254.7L502.5 257.4L506 259.6L509.7 261.5L513.6 263L517.7 264.1L521.8 264.8L526 265L530.2 264.8L534.3 264.1L538.4 263L542.3 261.5L546 259.6L549.5 257.4L552.8 254.7L555.7 251.8L558.4 248.5L560.6 245L562.5 241.3L564 237.4L565.1 233.3L565.8 229.2L566 225Z"/>
  <circle class="f2" cx="566" cy="225" r="3.6"/>
  <circle class="f2" cx="560.6" cy="205" r="3.6"/>
  <circle class="f2" cx="546" cy="190.4" r="3.6"/>
  <circle class="f2" cx="526" cy="185" r="3.6"/>
  <circle class="f2" cx="506" cy="190.4" r="3.6"/>
  <circle class="f2" cx="491.4" cy="205" r="3.6"/>
  <circle class="f2" cx="486" cy="225" r="3.6"/>
  <circle class="f2" cx="491.4" cy="245" r="3.6"/>
  <circle class="f2" cx="506" cy="259.6" r="3.6"/>
  <circle class="f2" cx="526" cy="265" r="3.6"/>
  <circle class="f2" cx="546" cy="259.6" r="3.6"/>
  <circle class="f2" cx="560.6" cy="245" r="3.6"/>
  <circle class="grid" cx="658" cy="225" r="40"/>
  <path class="s2" d="M698 215L698.8 210.9L699.2 206.9L699.1 203.1L698.6 199.6L697.6 196.3L696.2 193.4L694.4 190.8L692.2 188.6L689.6 186.8L686.7 185.4L683.4 184.4L679.9 183.9L676.1 183.8L672.1 184.2L668 185L663.8 186.3L659.5 188L655.1 190L650.9 192.5L646.7 195.4L642.6 198.5L638.7 202L635 205.7L631.5 209.6L628.4 213.7L625.5 217.9L623 222.1L621 226.5L619.3 230.8L618 235L617.2 239.1L616.8 243.1L616.9 246.9L617.4 250.4L618.4 253.7L619.8 256.6L621.6 259.2L623.8 261.4L626.4 263.2L629.3 264.6L632.6 265.6L636.1 266.1L639.9 266.2L643.9 265.8L648 265L652.2 263.7L656.5 262L660.9 260L665.1 257.5L669.3 254.6L673.4 251.5L677.3 248L681 244.3L684.5 240.4L687.6 236.3L690.5 232.1L693 227.9L695 223.5L696.7 219.2L698 215Z"/>
  <circle class="f2" cx="698" cy="215" r="3.6"/>
  <circle class="f2" cx="697.6" cy="196.3" r="3.6"/>
  <circle class="f2" cx="686.7" cy="185.4" r="3.6"/>
  <circle class="f2" cx="668" cy="185" r="3.6"/>
  <circle class="f2" cx="646.7" cy="195.4" r="3.6"/>
  <circle class="f2" cx="628.4" cy="213.7" r="3.6"/>
  <circle class="f2" cx="618" cy="235" r="3.6"/>
  <circle class="f2" cx="618.4" cy="253.7" r="3.6"/>
  <circle class="f2" cx="629.3" cy="264.6" r="3.6"/>
  <circle class="f2" cx="648" cy="265" r="3.6"/>
  <circle class="f2" cx="669.3" cy="254.6" r="3.6"/>
  <circle class="f2" cx="687.6" cy="236.3" r="3.6"/>
</svg>
<figcaption>A ring of freely falling masses as a wave passes straight through the page, with the strain exaggerated to $h = 0.5$. The enclosed area is unchanged to first order. The cross pattern is the plus pattern turned by $45^\circ$.</figcaption>
</figure>

## Generation: The Quadrupole Formula

The Lorenz-gauge wave equation is solved with the retarded Green's function, as in electromagnetism:

$$\bar{h}_{\mu\nu}(t,\mathbf{x}) = 4G \int \frac{T_{\mu\nu}(t - |\mathbf{x}-\mathbf{x}'|,\, \mathbf{x}')}{|\mathbf{x}-\mathbf{x}'|}\, d^3x'$$

Far from a slowly moving, compact source ($v \ll c$, size much smaller than the wavelength), the leading term is the **quadrupole formula**.

### Why there is no dipole radiation

In electromagnetism the leading radiation is electric dipole, $\propto \ddot{\mathbf{d}}$. The gravitational analogues vanish by conservation laws:

- The mass dipole is $\int \rho\,\mathbf{x}\,d^3x = M\mathbf{X}_{\rm cm}$; **momentum conservation** gives $\ddot{\mathbf{X}}_{\rm cm} = 0$.
- The "magnetic dipole" analogue is the total angular momentum, which is **conserved**.

The leading radiation is therefore quadrupolar, which is one reason gravitational radiation is so weak. It also means a perfectly spherical collapse or pulsation radiates nothing.

### The reduced quadrupole moment

Define the trace-free (reduced) mass quadrupole moment

$$\mathcal{I}_{ij} = \int \rho\left(x_i x_j - \frac{1}{3}\delta_{ij} r^2\right)d^3x$$

The radiation field at distance $r$ is

$$h^{TT}_{ij} = \frac{2G}{c^4 r}\,\ddot{\mathcal{I}}^{TT}_{ij}(t - r/c)$$

where TT denotes projection transverse to the line of sight and removal of the trace. The factor $G/c^4 \approx 8\times10^{-45}\ \text{s}^2\,\text{kg}^{-1}\,\text{m}^{-1}$ is why only astrophysical masses moving at a significant fraction of $c$ produce measurable strain.

### Radiated energy

Gravitational-wave energy cannot be localized at a point; it is defined by averaging over several wavelengths (the **Isaacson** effective stress–energy tensor). The resulting luminosity is

$$L_{\rm GW} = \frac{G}{5c^5}\left\langle \dddot{\mathcal{I}}_{ij}\, \dddot{\mathcal{I}}_{ij} \right\rangle$$

The natural luminosity scale is $c^5/G \approx 3.6\times10^{52}$ W. A laboratory source (two 1 kg masses on a 1 m rod spinning at 1 kHz) radiates about $3\times10^{-30}$ W. A binary black-hole merger radiates a few percent of $c^5/G$ at peak: GW150914 briefly emitted about $3.6\times10^{49}$ W, more than the combined electromagnetic output of all stars in the observable universe.

## Compact Binaries

Two neutron stars or black holes in orbit are the dominant sources for ground-based detectors. Radiation drains orbital energy, the orbit shrinks, the orbital frequency rises, and the emission strengthens: a runaway that ends in merger.

### Orbital decay

For a circular binary with masses $m_1, m_2$, total mass $M$, reduced mass $\mu = m_1 m_2/M$, and separation $a$, the waves are emitted at twice the orbital frequency, $f_{\rm GW} = 2f_{\rm orb}$. Equating the quadrupole luminosity to the loss of Newtonian orbital energy $E = -GM\mu/2a$ gives the **Peters** decay rate

$$\frac{da}{dt} = -\frac{64}{5}\frac{G^3}{c^5}\frac{\mu M^2}{a^3}$$

and a finite time to coalescence from initial separation $a_0$:

$$t_{\rm c} = \frac{5}{256}\frac{c^5\, a_0^4}{G^3\, \mu M^2}$$

Eccentric orbits decay faster and circularize as they shrink (Peters 1964), which is why most binaries are nearly circular by the time they enter the ground-based band. For the Hulse–Taylor pulsar the remaining lifetime is about 300 million years.

**Worked example.** Two $30\,M_\odot$ black holes $1000\ \text{km}$ apart ($\mu M^2 = 15 \times 60^2 = 5.4\times10^4\,M_\odot^3$) merge in $t_c \approx 0.37\ \text{s}$. At ten times the separation the same pair lasts $10^4$ times longer, about an hour. At $1\ \text{AU}$ the answer is $6\times10^{12}$ years. To merge within the age of the universe they must start closer than about $0.2\ \text{AU}$, which is smaller than the giant stars they came from. How they get there is the main puzzle.

### The chirp mass

In the inspiral, the frequency evolution depends on the masses only through the **chirp mass**

$$\mathcal{M} = \frac{(m_1 m_2)^{3/5}}{(m_1 + m_2)^{1/5}} = \mu^{3/5} M^{2/5}$$

via

$$\frac{df_{\rm GW}}{dt} = \frac{96}{5}\pi^{8/3}\left(\frac{G\mathcal{M}}{c^3}\right)^{5/3} f_{\rm GW}^{11/3}$$

Integrating gives $f_{\rm GW} \propto (t_c - t)^{-3/8}$. For a source seen face-on at distance $D$ the amplitude of each polarization is

$$h = \frac{4}{D}\left(\frac{G\mathcal{M}}{c^2}\right)^{5/3}\left(\frac{\pi f_{\rm GW}}{c}\right)^{2/3}$$

{% include lab.html id="inspiral" title="Inspiral of two compact objects" caption="Strain (top) and frequency (bottom) for two non-spinning bodies, from the 3.5 post-Newtonian (TaylorT4) equations. Raise the masses: the signal gets louder, ends at a lower frequency and leaves the band sooner. Then keep the chirp mass readout fixed while changing the ratio of the masses, and the frequency curve barely moves until the end. The calculation stops at $r = 6GM/c^2$; the merger and ringdown need numerical relativity. Masses are as measured at the detector, a factor $1 + z$ larger than at the source. The sound is the wave itself, at its true pitch: a clear rising tone for neutron stars, a short low thud for heavy black holes." %}

**Worked example: weighing GW150914.** The discovery paper reports a signal that sweeps up from $35\ \text{Hz}$ over the final $0.2\ \text{s}$. Solving the leading-order formula for the mass,

$$\frac{G\mathcal{M}}{c^3} = \left(\frac{5}{256\,\tau}\right)^{3/5}(\pi f)^{-8/5} = \left(\frac{5}{256\times0.2}\right)^{3/5}(110)^{-8/5}\ \text{s} \approx 1.35\times10^{-4}\ \text{s},$$

so $\mathcal{M} \approx 27\,M_\odot$, against $30\,M_\odot$ from the full analysis (detector frame). For equal masses that means $M = 2^{6/5}\mathcal{M} \approx 63\,M_\odot$. The amplitude peaks near $150\ \text{Hz}$, or 75 orbits per second, where Kepler's law puts two such bodies about $340\ \text{km}$ apart. Nothing but black holes is that heavy and that small.

The rate at which the frequency sweeps upward thus yields $\mathcal{M}$ directly, and for low-mass systems it is the best-measured parameter by far. The mass ratio, spins and tidal deformability enter at higher post-Newtonian order and are less precisely determined.

**Standard sirens.** The amplitude falls as $1/d_L$ and depends on $\mathcal{M}$, which the phase evolution measures independently. A compact binary therefore gives its own **luminosity distance** without any calibration ladder. Combined with a redshift from an identified host galaxy (a "bright siren") or statistically from galaxy catalogues ("dark sirens"), this measures the Hubble constant; see [the Hubble tension](cosmology.html#the-hubble-tension).

### The three phases: inspiral, merger, ringdown

| Phase | Physics | Modelling |
|-------|---------|-----------|
| **Inspiral** | Well-separated bodies, $v/c \lesssim 0.3$; slowly rising frequency and amplitude | **Post-Newtonian** expansion in $v/c$ (known to 4.5PN order for the phase of non-spinning binaries) |
| **Merger** | Strong-field, highly nonlinear; peak amplitude | **Numerical relativity**, routine since the 2005 breakthroughs |
| **Ringdown** | Remnant Kerr black hole sheds its distortions as damped **quasinormal modes** | Black-hole perturbation theory; mode frequencies depend only on final mass and spin |

Search pipelines and parameter estimation use waveform families that stitch these regimes together and are calibrated to numerical relativity: effective-one-body models (SEOBNR), phenomenological models (IMRPhenom), and surrogate models interpolating numerical-relativity simulations directly.

<figure class="fig">
<svg viewBox="0 0 720 328" role="img" aria-label="Gravitational-wave strain through inspiral, merger and ringdown for a system like GW150914">
  <rect class="w4" x="530" y="96" width="40" height="184"/>
  <path class="grid" d="M60 190L660 190"/>
  <path class="s1" d="M60 210.4L60.5 211.3L61 212.1L61.5 212.8L62 213.6L62.5 214.3L63 214.9L63.5 215.6L64 216.1L64.5 216.7L65 217.2L65.5 217.6L66 218L66.5 218.4L67 218.7L67.5 219L68 219.2L68.5 219.3L69 219.4L69.5 219.5L70 219.5L70.5 219.5L71 219.4L71.5 219.3L72 219.1L72.5 218.9L73 218.6L73.5 218.3L74 217.9L74.5 217.5L75 217L75.5 216.5L76 216L76.5 215.4L77 214.7L77.5 214.1L78 213.3L78.5 212.6L79 211.8L79.5 210.9L80 210L80.5 209.1L81 208.2L81.5 207.2L82 206.2L82.5 205.2L83 204.1L83.5 203L84 201.9L84.5 200.8L85 199.6L85.5 198.4L86 197.3L86.5 196.1L87 194.8L87.5 193.6L88 192.4L88.5 191.2L89 189.9L89.5 188.7L90 187.5L90.5 186.2L91 185L91.5 183.8L92 182.6L92.5 181.4L93 180.2L93.5 179L94 177.9L94.5 176.7L95 175.6L95.5 174.6L96 173.5L96.5 172.5L97 171.5L97.5 170.5L98 169.6L98.5 168.7L99 167.8L99.5 167L100 166.2L100.5 165.4L101 164.7L101.5 164.1L102 163.4L102.5 162.9L103 162.3L103.5 161.9L104 161.4L104.5 161.1L105 160.7L105.5 160.5L106 160.2L106.5 160.1L107 160L107.5 159.9L108 159.9L108.5 159.9L109 160L109.5 160.2L110 160.4L110.5 160.6L111 160.9L111.5 161.3L112 161.7L112.5 162.1L113 162.7L113.5 163.2L114 163.8L114.5 164.5L115 165.2L115.5 165.9L116 166.7L116.5 167.6L117 168.4L117.5 169.3L118 170.3L118.5 171.3L119 172.3L119.5 173.4L120 174.4L120.5 175.6L121 176.7L121.5 177.9L122 179.1L122.5 180.3L123 181.5L123.5 182.8L124 184L124.5 185.3L125 186.6L125.5 187.9L126 189.2L126.5 190.5L127 191.8L127.5 193.1L128 194.4L128.5 195.6L129 196.9L129.5 198.2L130 199.4L130.5 200.7L131 201.9L131.5 203.1L132 204.3L132.5 205.4L133 206.5L133.5 207.6L134 208.7L134.5 209.7L135 210.7L135.5 211.7L136 212.6L136.5 213.5L137 214.3L137.5 215.1L138 215.8L138.5 216.5L139 217.2L139.5 217.8L140 218.3L140.5 218.8L141 219.2L141.5 219.6L142 220L142.5 220.2L143 220.4L143.5 220.6L144 220.7L144.5 220.8L145 220.7L145.5 220.7L146 220.5L146.5 220.4L147 220.1L147.5 219.8L148 219.5L148.5 219L149 218.6L149.5 218.1L150 217.5L150.5 216.8L151 216.2L151.5 215.4L152 214.6L152.5 213.8L153 212.9L153.5 212L154 211.1L154.5 210.1L155 209L155.5 207.9L156 206.8L156.5 205.7L157 204.5L157.5 203.3L158 202L158.5 200.8L159 199.5L159.5 198.2L160 196.8L160.5 195.5L161 194.2L161.5 192.8L162 191.4L162.5 190.1L163 188.7L163.5 187.3L164 186L164.5 184.6L165 183.2L165.5 181.9L166 180.6L166.5 179.3L167 178L167.5 176.7L168 175.5L168.5 174.3L169 173.1L169.5 171.9L170 170.8L170.5 169.7L171 168.7L171.5 167.7L172 166.7L172.5 165.8L173 164.9L173.5 164.1L174 163.4L174.5 162.6L175 162L175.5 161.4L176 160.8L176.5 160.3L177 159.9L177.5 159.5L178 159.2L178.5 159L179 158.8L179.5 158.6L180 158.6L180.5 158.6L181 158.6L181.5 158.8L182 158.9L182.5 159.2L183 159.5L183.5 159.9L184 160.3L184.5 160.8L185 161.4L185.5 162L186 162.7L186.5 163.4L187 164.2L187.5 165L188 165.9L188.5 166.8L189 167.8L189.5 168.9L190 169.9L190.5 171.1L191 172.2L191.5 173.4L192 174.7L192.5 175.9L193 177.2L193.5 178.5L194 179.9L194.5 181.3L195 182.7L195.5 184.1L196 185.5L196.5 186.9L197 188.4L197.5 189.8L198 191.3L198.5 192.7L199 194.2L199.5 195.6L200 197L200.5 198.5L201 199.9L201.5 201.2L202 202.6L202.5 203.9L203 205.2L203.5 206.5L204 207.8L204.5 209L205 210.1L205.5 211.3L206 212.3L206.5 213.4L207 214.4L207.5 215.3L208 216.2L208.5 217L209 217.8L209.5 218.5L210 219.2L210.5 219.8L211 220.3L211.5 220.8L212 221.2L212.5 221.5L213 221.8L213.5 222L214 222.1L214.5 222.2L215 222.2L215.5 222.1L216 221.9L216.5 221.7L217 221.4L217.5 221.1L218 220.7L218.5 220.2L219 219.6L219.5 219L220 218.3L220.5 217.6L221 216.8L221.5 215.9L222 215L222.5 214L223 213L223.5 211.9L224 210.8L224.5 209.6L225 208.4L225.5 207.1L226 205.8L226.5 204.5L227 203.1L227.5 201.7L228 200.2L228.5 198.8L229 197.3L229.5 195.8L230 194.3L230.5 192.8L231 191.2L231.5 189.7L232 188.2L232.5 186.6L233 185.1L233.5 183.6L234 182.1L234.5 180.6L235 179.1L235.5 177.6L236 176.2L236.5 174.8L237 173.4L237.5 172.1L238 170.8L238.5 169.6L239 168.4L239.5 167.2L240 166.1L240.5 165.1L241 164.1L241.5 163.1L242 162.2L242.5 161.4L243 160.7L243.5 160L244 159.4L244.5 158.8L245 158.3L245.5 157.9L246 157.6L246.5 157.3L247 157.2L247.5 157.1L248 157L248.5 157.1L249 157.2L249.5 157.4L250 157.7L250.5 158L251 158.4L251.5 158.9L252 159.5L252.5 160.2L253 160.9L253.5 161.7L254 162.5L254.5 163.4L255 164.4L255.5 165.5L256 166.6L256.5 167.7L257 169L257.5 170.2L258 171.5L258.5 172.9L259 174.3L259.5 175.8L260 177.2L260.5 178.7L261 180.3L261.5 181.9L262 183.4L262.5 185.1L263 186.7L263.5 188.3L264 189.9L264.5 191.6L265 193.2L265.5 194.9L266 196.5L266.5 198.1L267 199.7L267.5 201.3L268 202.8L268.5 204.3L269 205.8L269.5 207.3L270 208.7L270.5 210L271 211.3L271.5 212.6L272 213.8L272.5 215L273 216.1L273.5 217.1L274 218.1L274.5 219L275 219.8L275.5 220.6L276 221.3L276.5 221.9L277 222.4L277.5 222.8L278 223.2L278.5 223.5L279 223.7L279.5 223.8L280 223.8L280.5 223.8L281 223.7L281.5 223.4L282 223.1L282.5 222.7L283 222.3L283.5 221.7L284 221.1L284.5 220.4L285 219.6L285.5 218.7L286 217.7L286.5 216.7L287 215.6L287.5 214.5L288 213.3L288.5 212L289 210.6L289.5 209.2L290 207.8L290.5 206.3L291 204.8L291.5 203.2L292 201.6L292.5 199.9L293 198.2L293.5 196.5L294 194.8L294.5 193.1L295 191.3L295.5 189.6L296 187.8L296.5 186.1L297 184.3L297.5 182.6L298 180.9L298.5 179.2L299 177.5L299.5 175.9L300 174.3L300.5 172.7L301 171.2L301.5 169.7L302 168.3L302.5 166.9L303 165.6L303.5 164.4L304 163.2L304.5 162.1L305 161L305.5 160.1L306 159.2L306.5 158.4L307 157.7L307.5 157.1L308 156.5L308.5 156.1L309 155.7L309.5 155.4L310 155.3L310.5 155.2L311 155.2L311.5 155.3L312 155.5L312.5 155.8L313 156.2L313.5 156.7L314 157.3L314.5 158L315 158.7L315.5 159.6L316 160.5L316.5 161.5L317 162.6L317.5 163.8L318 165.1L318.5 166.4L319 167.8L319.5 169.2L320 170.8L320.5 172.3L321 174L321.5 175.6L322 177.3L322.5 179.1L323 180.9L323.5 182.7L324 184.6L324.5 186.4L325 188.3L325.5 190.2L326 192.1L326.5 194L327 195.8L327.5 197.7L328 199.5L328.5 201.4L329 203.2L329.5 204.9L330 206.6L330.5 208.3L331 209.9L331.5 211.5L332 213L332.5 214.4L333 215.8L333.5 217.1L334 218.3L334.5 219.5L335 220.5L335.5 221.5L336 222.4L336.5 223.2L337 223.9L337.5 224.5L338 225L338.5 225.3L339 225.6L339.5 225.8L340 225.9L340.5 225.8L341 225.7L341.5 225.4L342 225.1L342.5 224.6L343 224.1L343.5 223.4L344 222.6L344.5 221.7L345 220.8L345.5 219.7L346 218.5L346.5 217.3L347 215.9L347.5 214.5L348 213L348.5 211.5L349 209.8L349.5 208.1L350 206.4L350.5 204.5L351 202.7L351.5 200.8L352 198.8L352.5 196.9L353 194.9L353.5 192.8L354 190.8L354.5 188.8L355 186.7L355.5 184.7L356 182.7L356.5 180.7L357 178.7L357.5 176.7L358 174.8L358.5 173L359 171.2L359.5 169.4L360 167.7L360.5 166.1L361 164.5L361.5 163.1L362 161.7L362.5 160.4L363 159.1L363.5 158L364 157L364.5 156.1L365 155.3L365.5 154.6L366 154.1L366.5 153.6L367 153.3L367.5 153L368 152.9L368.5 153L369 153.1L369.5 153.4L370 153.8L370.5 154.3L371 154.9L371.5 155.7L372 156.5L372.5 157.5L373 158.6L373.5 159.8L374 161.1L374.5 162.5L375 164L375.5 165.6L376 167.3L376.5 169L377 170.9L377.5 172.8L378 174.7L378.5 176.7L379 178.8L379.5 180.9L380 183.1L380.5 185.3L381 187.5L381.5 189.7L382 191.9L382.5 194.1L383 196.3L383.5 198.5L384 200.7L384.5 202.8L385 204.9L385.5 207L386 209L386.5 210.9L387 212.8L387.5 214.6L388 216.3L388.5 217.9L389 219.4L389.5 220.8L390 222.1L390.5 223.3L391 224.4L391.5 225.4L392 226.2L392.5 226.9L393 227.5L393.5 227.9L394 228.2L394.5 228.4L395 228.4L395.5 228.3L396 228L396.5 227.6L397 227.1L397.5 226.4L398 225.6L398.5 224.6L399 223.5L399.5 222.3L400 221L400.5 219.6L401 218L401.5 216.3L402 214.5L402.5 212.7L403 210.7L403.5 208.6L404 206.5L404.5 204.3L405 202L405.5 199.7L406 197.4L406.5 195L407 192.6L407.5 190.2L408 187.7L408.5 185.3L409 182.9L409.5 180.5L410 178.1L410.5 175.8L411 173.5L411.5 171.2L412 169.1L412.5 167L413 165L413.5 163.1L414 161.3L414.5 159.6L415 158.1L415.5 156.6L416 155.3L416.5 154.1L417 153.1L417.5 152.2L418 151.5L418.5 150.9L419 150.5L419.5 150.2L420 150.1L420.5 150.1L421 150.4L421.5 150.8L422 151.3L422.5 152L423 152.9L423.5 153.9L424 155.1L424.5 156.5L425 158L425.5 159.6L426 161.3L426.5 163.2L427 165.2L427.5 167.3L428 169.6L428.5 171.9L429 174.3L429.5 176.8L430 179.3L430.5 181.9L431 184.5L431.5 187.2L432 189.9L432.5 192.6L433 195.3L433.5 198L434 200.6L434.5 203.2L435 205.8L435.5 208.3L436 210.7L436.5 213.1L437 215.3L437.5 217.5L438 219.5L438.5 221.4L439 223.2L439.5 224.8L440 226.3L440.5 227.6L441 228.7L441.5 229.6L442 230.4L442.5 231L443 231.4L443.5 231.6L444 231.7L444.5 231.5L445 231.1L445.5 230.5L446 229.8L446.5 228.8L447 227.7L447.5 226.4L448 224.9L448.5 223.2L449 221.3L449.5 219.3L450 217.2L450.5 214.9L451 212.5L451.5 209.9L452 207.3L452.5 204.5L453 201.7L453.5 198.8L454 195.9L454.5 192.9L455 189.9L455.5 186.8L456 183.8L456.5 180.8L457 177.8L457.5 174.9L458 172.1L458.5 169.3L459 166.6L459.5 164.1L460 161.6L460.5 159.3L461 157.2L461.5 155.2L462 153.4L462.5 151.7L463 150.3L463.5 149.1L464 148.1L464.5 147.3L465 146.7L465.5 146.4L466 146.3L466.5 146.4L467 146.8L467.5 147.4L468 148.2L468.5 149.3L469 150.6L469.5 152.1L470 153.9L470.5 155.8L471 158L471.5 160.3L472 162.9L472.5 165.6L473 168.4L473.5 171.4L474 174.5L474.5 177.7L475 181L475.5 184.3L476 187.7L476.5 191.2L477 194.6L477.5 198L478 201.4L478.5 204.8L479 208L479.5 211.2L480 214.3L480.5 217.2L481 220L481.5 222.7L482 225.1L482.5 227.3L483 229.3L483.5 231.1L484 232.6L484.5 233.9L485 234.9L485.5 235.6L486 236.1L486.5 236.2L487 236.1L487.5 235.6L488 234.9L488.5 233.8L489 232.5L489.5 230.9L490 229L490.5 226.9L491 224.4L491.5 221.8L492 218.9L492.5 215.8L493 212.5L493.5 209.1L494 205.5L494.5 201.7L495 197.9L495.5 194L496 190L496.5 186L497 182L497.5 178.1L498 174.2L498.5 170.4L499 166.7L499.5 163.2L500 159.8L500.5 156.6L501 153.7L501.5 151L502 148.6L502.5 146.5L503 144.6L503.5 143.2L504 142L504.5 141.2L505 140.8L505.5 140.8L506 141.1L506.5 141.9L507 143L507.5 144.5L508 146.3L508.5 148.6L509 151.1L509.5 154L510 157.3L510.5 160.8L511 164.6L511.5 168.6L512 172.8L512.5 177.2L513 181.8L513.5 186.4L514 191.1L514.5 195.9L515 200.6L515.5 205.3L516 209.9L516.5 214.3L517 218.6L517.5 222.6L518 226.4L518.5 229.8L519 233L519.5 235.8L520 238.1L520.5 240.1L521 241.5L521.5 242.5L522 243L522.5 243L523 242.5L523.5 241.5L524 239.9L524.5 237.8L525 235.3L525.5 232.2L526 228.7L526.5 224.7L527 220.3L527.5 215.6L528 210.6L528.5 205.3L529 199.7L529.5 194L530 188.2L530.5 182.3L531 176.5L531.5 170.8L532 165.2L532.5 159.8L533 154.7L533.5 150L534 145.7L534.5 141.9L535 138.6L535.5 135.9L536 133.8L536.5 132.4L537 131.8L537.5 131.8L538 132.6L538.5 134.2L539 136.6L539.5 139.7L540 143.5L540.5 148L541 153.2L541.5 158.9L542 165.2L542.5 172L543 179.1L543.5 186.5L544 194.1L544.5 201.8L545 209.3L545.5 216.8L546 223.9L546.5 230.6L547 236.7L547.5 242.2L548 246.9L548.5 250.7L549 253.5L549.5 255.3L550 255.8L550.5 255.2L551 253.3L551.5 250.2L552 245.7L552.5 240.1L553 233.3L553.5 225.4L554 216.5L554.5 206.8L555 196.5L555.5 185.7L556 174.7L556.5 163.8L557 153.1L557.5 143.1L558 133.9L558.5 125.9L559 119.4L559.5 114.7L560 112.1L560.5 115.2L561 120.9L561.5 129.2L562 140.1L562.5 153.1L563 167.7L563.5 183L564 198.1L564.5 212L565 223.9L565.5 232.8L566 238.2L566.5 239.8L567 237.4L567.5 231.5L568 222.6L568.5 211.5L569 199.4L569.5 187.2L570 176.1L570.5 166.9L571 160.3L571.5 156.9L572 156.6L572.5 159.5L573 164.9L573.5 172.2L574 180.7L574.5 189.5L575 197.7L575.5 204.5L576 209.5L576.5 212.3L577 212.7L577.5 210.9L578 207.3L578.5 202.2L579 196.4L579.5 190.4L580 184.7L580.5 180.1L581 176.7L581.5 174.9L582 174.7L582.5 176L583 178.6L583.5 182.1L584 186.1L584.5 190.2L585 193.9L585.5 197L586 199.1L586.5 200.2L587 200.2L587.5 199.2L588 197.4L588.5 195L589 192.2L589.5 189.5L590 187.1L590.5 185.1L591 183.8L591.5 183.2L592 183.3L592.5 184L593 185.3L593.5 187L594 188.8L594.5 190.6L595 192.1L595.5 193.4L596 194.2L596.5 194.5L597 194.4L597.5 193.8L598 192.9L598.5 191.8L599 190.6L599.5 189.5L600 188.4L600.5 187.7L601 187.2L601.5 187L602 187.2L602.5 187.6L603 188.2L603.5 188.9L604 189.7L604.5 190.5L605 191.1L605.5 191.6L606 191.9L606.5 192L607 191.8L607.5 191.5L608 191.1L608.5 190.6L609 190.1L609.5 189.6L610 189.2L610.5 188.9L611 188.8L611.5 188.7L612 188.8L612.5 189L613 189.3L613.5 189.6L614 190L614.5 190.3L615 190.5L615.5 190.7L616 190.8L616.5 190.8L617 190.7L617.5 190.6L618 190.4L618.5 190.2L619 190L619.5 189.8L620 189.6L620.5 189.5L621 189.5L621.5 189.5L622 189.5L622.5 189.6L623 189.8L623.5 189.9L624 190L624.5 190.2L625 190.3L625.5 190.3L626 190.3L626.5 190.3L627 190.3L627.5 190.2L628 190.1L628.5 190.1L629 190L629.5 189.9L630 189.8L630.5 189.8L631 189.8L631.5 189.8L632 189.8L632.5 189.9L633 189.9L633.5 190L634 190L634.5 190.1L635 190.1L635.5 190.1L636 190.1L636.5 190.1L637 190.1L637.5 190.1L638 190L638.5 190L639 190L639.5 189.9L640 189.9L640.5 189.9L641 189.9L641.5 189.9L642 189.9L642.5 190L643 190L643.5 190L644 190L644.5 190L645 190.1L645.5 190.1L646 190.1L646.5 190.1L647 190L647.5 190L648 190L648.5 190L649 190L649.5 190L650 190L650.5 190L651 190L651.5 190L652 190L652.5 190L653 190L653.5 190L654 190L654.5 190L655 190L655.5 190L656 190L656.5 190L657 190L657.5 190L658 190L658.5 190L659 190L659.5 190L660 190"/>
  <path class="axis" d="M60 280H660"/>
  <text class="t2" x="60" y="298" text-anchor="middle">-0.2</text>
  <text class="t2" x="185" y="298" text-anchor="middle">-0.15</text>
  <text class="t2" x="310" y="298" text-anchor="middle">-0.1</text>
  <text class="t2" x="435" y="298" text-anchor="middle">-0.05</text>
  <text class="t2" x="560" y="298" text-anchor="middle">0</text>
  <text x="360" y="318" text-anchor="middle">time from peak (s)</text>
  <text class="t2" x="24" y="190" text-anchor="middle" transform="rotate(-90 24 190)">strain</text>
  <text class="th" x="285" y="84" text-anchor="middle">inspiral</text>
  <text class="th" x="550" y="84" text-anchor="middle">merger</text>
  <text class="th" x="620" y="84" text-anchor="middle">ringdown</text>
  <circle class="head" cx="84" cy="40" r="9"/>
  <circle class="head" cx="136" cy="40" r="9"/>
  <ellipse class="edge dash" cx="110" cy="40" rx="26" ry="11.700000000000001"/>
  <circle class="head" cx="265" cy="40" r="9"/>
  <circle class="head" cx="305" cy="40" r="9"/>
  <ellipse class="edge dash" cx="285" cy="40" rx="20" ry="9"/>
  <circle class="head" cx="433.5" cy="40" r="9"/>
  <circle class="head" cx="461.5" cy="40" r="9"/>
  <ellipse class="edge dash" cx="447.5" cy="40" rx="14" ry="6.3"/>
  <circle class="head" cx="545" cy="40" r="9"/>
  <circle class="head" cx="555" cy="40" r="9"/>
  <ellipse class="head" cx="620" cy="40" rx="15" ry="12"/>
</svg>
<figcaption>The three phases for a system like GW150914 ($39 + 32\,M_\odot$ in the detector frame). The inspiral follows the leading-order chirp. The ringdown is a damped sine at the lowest mode of a Kerr hole with $M = 67\,M_\odot$, $a = 0.68M$: 254 Hz, dying by a factor $e$ every 4 ms. The short shaded stretch is joined by interpolation here; a real waveform takes it from numerical relativity.</figcaption>
</figure>

### The binary pulsar

The first evidence came before any detector. **PSR B1913+16**, discovered by Hulse and Taylor in 1974, is a pulsar orbiting a neutron-star companion with a 7.75-hour period. Its orbital period decreases by about $76$ microseconds per year, matching the quadrupole-formula prediction to within about 0.2%. The 1993 Nobel Prize in Physics recognized the discovery. The Double Pulsar PSR J0737−3039A/B, in which both neutron stars are observed as pulsars, confirms the prediction to about $10^{-4}$.

## Detection

### Laser interferometers

LIGO (Hanford and Livingston, USA, 4 km arms), Virgo (Italy, 3 km), and KAGRA (Japan, 3 km, underground and cryogenic) are Michelson interferometers whose end mirrors are suspended test masses. A wave with its $+$ polarization aligned to the arms lengthens one arm while shortening the other, giving a differential change

$$\Delta L = L_x - L_y = h L$$

<figure class="fig">
<svg viewBox="0 0 720 345" role="img" aria-label="Layout of a LIGO interferometer: laser, power recycling mirror, beam splitter, two Fabry-Perot arm cavities at right angles, signal recycling mirror, squeezed light source and photodetector">
  <defs><marker id="ifo-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="24" y="196" width="92" height="44" rx="5"/>
  <text x="70" y="223" text-anchor="middle">laser</text>
  <path class="s2" d="M116 218H640M290 218V40M290 218V300"/>
  <rect class="f3" x="176" y="199" width="8" height="38" rx="2"/>
  <rect class="f1" x="336" y="199" width="8" height="38" rx="2"/>
  <rect class="f1" x="636" y="199" width="8" height="38" rx="2"/>
  <rect class="f1" x="271" y="166" width="38" height="8" rx="2"/>
  <rect class="f1" x="271" y="36" width="38" height="8" rx="2"/>
  <rect class="f3" x="271" y="262" width="38" height="8" rx="2"/>
  <path class="s8" d="M274 234L306 202" stroke-width="5"/>
  <rect class="box" x="236" y="300" width="108" height="36" rx="5"/>
  <text x="290" y="323" text-anchor="middle">photodetector</text>
  <rect class="box" x="30" y="284" width="140" height="44" rx="5"/>
  <text class="t2" x="100" y="303" text-anchor="middle">squeezed vacuum</text>
  <text class="t2" x="100" y="319" text-anchor="middle">+ 300 m filter cavity</text>
  <path class="edge dash" d="M170 292L276 250" marker-end="url(#ifo-a)"/>
  <text class="t2" x="180" y="188" text-anchor="middle">power recycling</text>
  <text class="t2" x="318" y="271">signal recycling</text>
  <text class="t2" x="318" y="196"></text>
  <text class="t2" x="490" y="205" text-anchor="middle">arm cavity, 4 km: light makes about 300 passes</text>
  <text class="t2" x="604" y="254">end mirror</text>
  <text class="t2" x="300" y="110">second arm, 4 km</text>
  <text class="t2" x="322" y="30">end mirror: 40 kg, hung on a four-stage pendulum</text>
  <text class="t2" x="214" y="214"></text>
  <path class="edge" d="M430 150H550" marker-start="url(#ifo-a)" marker-end="url(#ifo-a)"/>
  <text x="490" y="140" text-anchor="middle">stretches by hL/2</text>
  <path class="edge" d="M240 82V136" marker-start="url(#ifo-a)" marker-end="url(#ifo-a)"/>
  <text x="232" y="106" text-anchor="end">shrinks</text>
  <text x="232" y="123" text-anchor="end">by hL/2</text>
  <text class="t2" x="222" y="246" text-anchor="middle">beam splitter</text>
</svg>
<figcaption>The Advanced LIGO optical layout (not to scale). The two returning beams cancel at the photodetector until a wave changes the arm lengths by different amounts. Blue bars form the arm cavities, green bars recycle light back into the machine.</figcaption>
</figure>

The interferometer is held near a dark fringe, so a differential length change produces a change in light power at the output photodetector.

Reaching $\Delta L \sim 10^{-19}$ m requires suppressing every noise source:

- **Fabry–Pérot arm cavities** make the light travel each arm about 300 times, increasing the phase shift per unit strain.
- **Power recycling** raises the circulating arm power to several hundred kilowatts, reducing relative photon shot noise; **signal recycling** shapes the frequency response.
- **Seismic isolation**: active platforms and multi-stage pendulum suspensions with fused-silica fibres attenuate ground motion above a few hertz.
- **Squeezed light**: injecting squeezed vacuum reduces quantum noise. Since O4, LIGO uses **frequency-dependent squeezing** via a 300 m filter cavity, reducing shot noise at high frequencies without increasing radiation-pressure noise at low frequencies.
- **Ultra-high vacuum** in the beam tubes removes phase noise from residual gas.

Seismic and Newtonian (gravity-gradient) noise dominate below about 10 Hz, thermal noise of suspensions and mirror coatings in the mid band, and quantum shot noise at high frequencies. The resulting band, roughly **10 Hz to a few kHz**, matches stellar-mass compact binaries. Sensitivity is often quoted as the **binary-neutron-star range**, the sky-averaged distance at which a $1.4 + 1.4\,M_\odot$ merger is detectable; during O4 the LIGO detectors typically reached about 150–170 Mpc.

A **network** of detectors is essential. Coincidence between widely separated sites rejects local noise transients ("glitches"), and arrival-time differences (up to about 10 ms between the LIGO sites) plus relative amplitudes localize the source on the sky for electromagnetic follow-up.

### Frequency bands and detector types

Every binary sweeps through frequency as it shrinks, so one source can pass through several bands. Heavier systems merge at lower frequency: the innermost stable orbit corresponds to $f \approx 4400\ \text{Hz}\times M_\odot/M$. No ground detector can see a million-solar-mass merger, because the ground itself shakes too much below a few hertz.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 382" role="img" aria-label="Characteristic strain against frequency from nanohertz to kilohertz with noise curves for LISA, Advanced LIGO and the Einstein Telescope, and tracks of three binaries">
  <path class="grid" d="M66 30L66 330"/>
  <text class="t2" x="66" y="348" text-anchor="middle">10⁻⁹</text>
  <path class="grid" d="M114.8 30L114.8 330"/>
  <path class="grid" d="M163.5 30L163.5 330"/>
  <text class="t2" x="163.5" y="348" text-anchor="middle">10⁻⁷</text>
  <path class="grid" d="M212.3 30L212.3 330"/>
  <path class="grid" d="M261.1 30L261.1 330"/>
  <text class="t2" x="261.1" y="348" text-anchor="middle">10⁻⁵</text>
  <path class="grid" d="M309.8 30L309.8 330"/>
  <path class="grid" d="M358.6 30L358.6 330"/>
  <text class="t2" x="358.6" y="348" text-anchor="middle">10⁻³</text>
  <path class="grid" d="M407.4 30L407.4 330"/>
  <path class="grid" d="M456.2 30L456.2 330"/>
  <text class="t2" x="456.2" y="348" text-anchor="middle">10⁻¹</text>
  <path class="grid" d="M504.9 30L504.9 330"/>
  <path class="grid" d="M553.7 30L553.7 330"/>
  <text class="t2" x="553.7" y="348" text-anchor="middle">10</text>
  <path class="grid" d="M602.5 30L602.5 330"/>
  <path class="grid" d="M651.2 30L651.2 330"/>
  <text class="t2" x="651.2" y="348" text-anchor="middle">10³</text>
  <path class="grid" d="M700 30L700 330"/>
  <text class="t2" x="700" y="348" text-anchor="middle">10⁴</text>
  <path class="grid" d="M66 305L700 305"/>
  <text class="t2" x="60" y="309" text-anchor="end">10⁻²⁴</text>
  <path class="grid" d="M66 255L700 255"/>
  <text class="t2" x="60" y="259" text-anchor="end">10⁻²²</text>
  <path class="grid" d="M66 205L700 205"/>
  <text class="t2" x="60" y="209" text-anchor="end">10⁻²⁰</text>
  <path class="grid" d="M66 155L700 155"/>
  <text class="t2" x="60" y="159" text-anchor="end">10⁻¹⁸</text>
  <path class="grid" d="M66 105L700 105"/>
  <text class="t2" x="60" y="109" text-anchor="end">10⁻¹⁶</text>
  <path class="grid" d="M66 55L700 55"/>
  <text class="t2" x="60" y="59" text-anchor="end">10⁻¹⁴</text>
  <path class="axis" d="M66 30V330H700"/>
  <path class="s3" d="M269.7 112.3L272.3 115.7L274.9 119L277.5 122.4L280.1 125.7L282.7 129L285.3 132.4L288 135.7L290.6 139.1L293.2 142.4L295.8 145.7L298.4 149L301 152.4L303.6 155.7L306.3 158.9L308.9 162.2L311.5 165.5L314.1 168.7L316.7 171.9L319.3 175.1L321.9 178.2L324.6 181.3L327.2 184.3L329.8 187.3L332.4 190.1L335 192.9L337.6 195.7L340.2 198.3L342.9 200.9L345.5 203.3L348.1 205.8L350.7 208.1L353.3 210.4L355.9 212.6L358.5 214.8L361.2 216.9L363.8 219L366.4 221L369 223L371.6 224.8L374.2 226.6L376.8 228.2L379.5 229.5L382.1 230.6L384.7 231.3L387.3 231.7L389.9 231.7L392.5 231.5L395.1 231.2L397.7 230.6L400.4 230L403 229.3L405.6 228.6L408.2 227.7L410.8 226.9L413.4 225.9L416 225L418.7 223.9L421.3 222.8L423.9 221.6L426.5 220.3L429.1 218.9L431.7 217.4L434.3 215.9L437 214.3L439.6 212.6L442.2 210.8L444.8 209L447.4 207.2L450 205.4L452.6 203.5L455.3 201.6L457.9 199.6L460.5 197.6L463.1 195.7L465.7 193.7L468.3 191.7L470.9 189.8L473.6 187.7L476.2 185.8L478.8 183.7L481.4 181.8L484 179.8L486.6 177.7L489.2 175.7L491.9 173.7L494.5 171.7L497.1 169.8L499.7 167.7L502.3 165.7L504.9 163.7"/>
  <path class="s1" d="M557.6 239.2L559 240.4L560.4 241.5L561.8 242.7L563.2 243.8L564.7 245L566.1 246.1L567.5 247.3L568.9 248.4L570.3 249.6L571.8 250.8L573.2 251.9L574.6 253.1L576 254.2L577.4 255.4L578.8 256.5L580.3 257.7L581.7 258.8L583.1 259.9L584.5 261L585.9 262.1L587.4 263.1L588.8 264L590.2 264.9L591.6 265.7L593 266.4L594.5 267L595.9 267.5L597.3 267.9L598.7 268.2L600.1 268.4L601.6 268.5L603 268.6L604.4 268.7L605.8 268.8L607.2 268.8L608.7 268.9L610.1 268.9L611.5 269L612.9 269.1L614.3 269.3L615.8 269.4L617.2 269.4L618.6 269.4L620 269.1L621.4 268.6L622.9 267.8L624.3 266.6L625.7 265.2L627.1 263.7L628.5 262L630 260.3L631.4 258.6L632.8 256.9L634.2 255.3L635.6 253.7L637.1 252.2L638.5 250.7L639.9 249.2L641.3 247.8L642.7 246.4L644.2 245.1L645.6 243.7L647 242.5L648.4 241.2L649.8 239.9L651.2 238.7L652.7 237.5L654.1 236.3L655.5 235.1L656.9 233.9L658.3 232.8L659.8 231.6L661.2 230.5L662.6 229.3L664 228.2L665.4 227.1L666.9 226L668.3 224.8L669.7 223.7L671.1 222.6L672.5 221.5L674 220.4L675.4 219.3L676.8 218.2L678.2 217.1L679.6 216L681.1 214.9L682.5 213.8L683.9 212.7L685.3 211.6"/>
  <path class="s7" d="M514.9 242.4L516.9 244.2L518.9 245.9L520.9 247.6L522.9 249.3L524.9 251L526.9 252.7L528.9 254.4L530.9 256L532.9 257.7L534.9 259.4L536.9 261.1L538.9 262.7L540.9 264.4L542.9 266L544.9 267.7L546.9 269.3L549 271L551 272.6L553 274.2L555 275.8L557 277.4L559 278.9L561 280.4L563 281.9L565 283.3L567 284.7L569 286L571 287.3L573 288.4L575 289.5L577 290.5L579 291.4L581 292.2L583 292.8L585 293.3L587 293.7L589 293.9L591 294L593 294L595.1 293.9L597.1 293.6L599.1 293.2L601.1 292.7L603.1 292.2L605.1 291.5L607.1 290.8L609.1 289.9L611.1 289.1L613.1 288.1L615.1 287.1L617.1 286.1L619.1 285L621.1 283.8L623.1 282.6L625.1 281.4L627.1 280.1L629.1 278.8L631.1 277.5L633.1 276.2L635.1 274.8L637.1 273.4L639.2 271.9L641.2 270.5L643.2 269L645.2 267.5L647.2 266L649.2 264.5L651.2 263L653.2 261.5L655.2 259.9L657.2 258.4L659.2 256.8L661.2 255.2L663.2 253.6L665.2 252L667.2 250.4L669.2 248.8L671.2 247.2L673.2 245.6L675.2 244L677.2 242.4L679.2 240.8L681.2 239.2L683.2 237.5L685.3 235.9L687.3 234.3L689.3 232.7L691.3 231L693.3 229.4L695.3 227.8"/>
  <text class="th" x="388" y="259.4" text-anchor="middle">LISA</text>
  <text class="th" x="551.5" y="246.4" text-anchor="end">LIGO</text>
  <text class="th" x="542.9" y="296.4" text-anchor="end">Einstein Telescope</text>
  <path class="s4" d="M80.7 50.5L138 70.1"/>
  <text class="t2" x="82.7" y="87.2">background seen</text>
  <text class="t2" x="82.7" y="103.2">by pulsar timing</text>
  <path class="s2" d="M294.8 123L297 123.2L299.2 123.4L301.4 123.6L303.6 123.8L305.8 123.9L308 124.1L310.2 124.3L312.4 124.5L314.6 124.7L316.8 124.9L319 125.1L321.2 125.3L323.3 125.4L325.5 125.6L327.7 125.8L329.9 126L332.1 126.2L334.3 126.4L336.5 126.6L338.7 126.8L340.9 126.9L343.1 127.1L345.3 127.3L347.5 127.5L349.7 127.7L351.9 127.9L354.1 128.1L356.2 128.3L358.4 128.4L360.6 128.6"/>
  <circle class="f2" cx="360.6" cy="128.6" r="4"/>
  <text class="t2" x="299" y="97.4">two 10⁶ M☉ black holes</text>
  <text class="t2" x="299" y="113.4">at z = 1, last 3 months</text>
  <path class="s2" d="M415.9 202.4L421.8 202.9L427.7 203.4L433.6 203.9L439.4 204.4L445.3 204.9L451.2 205.4L457.1 205.9L463 206.4L468.8 206.9L474.7 207.4L480.6 207.9L486.5 208.4L492.4 208.9L498.2 209.4L504.1 209.9L510 210.4L515.9 210.9L521.8 211.4L527.6 212L533.5 212.5L539.4 213L545.3 213.5L551.2 214L557 214.5L562.9 215L568.8 215.5L574.7 216L580.6 216.5L586.4 217L592.3 217.5"/>
  <circle class="f2" cx="592.3" cy="217.5" r="4"/>
  <text class="t2" x="479.4" y="195.8">GW150914, last 5 years</text>
  <path class="s2" d="M572.4 219.4L575.3 219.7L578.3 219.9L581.3 220.2L584.2 220.5L587.2 220.7L590.2 221L593.1 221.2L596.1 221.5L599.1 221.7L602 222L605 222.2L608 222.5L610.9 222.7L613.9 223L616.9 223.2L619.8 223.5L622.8 223.7L625.8 224L628.7 224.3L631.7 224.5L634.7 224.8L637.6 225L640.6 225.3L643.5 225.5L646.5 225.8L649.5 226L652.4 226.3L655.4 226.5L658.4 226.8L661.3 227"/>
  <circle class="f2" cx="661.3" cy="227" r="4"/>
  <text class="t2" x="662.5" y="213" text-anchor="middle">GW170817</text>
  <text x="383" y="372" text-anchor="middle">frequency (Hz)</text>
  <text class="t2" x="66" y="20">characteristic strain</text>
</svg>
<figcaption>Noise curves (blue, green, purple) and signals (orange) in characteristic strain; the area between a track and a curve sets the signal-to-noise ratio. Dots mark the innermost stable orbit, where the inspiral formula stops. GW150914 crossed the LISA band years before LIGO saw it merge. Noise: analytic fits to the Advanced LIGO design and ET-B curves (Sathyaprakash and Schutz 2009, Regimbau et al. 2012) and to LISA (Robson et al. 2019). Tracks assume the best orientation. Background: NANOGrav 15-year amplitude.</figcaption>
</figure>

| Band | Detectors | Principal sources |
|------|-----------|-------------------|
| ~10 Hz – few kHz | LIGO, Virgo, KAGRA; planned LIGO-India, Einstein Telescope, Cosmic Explorer | Stellar-mass black-hole and neutron-star mergers; core-collapse supernovae; spinning neutron stars |
| ~0.1 mHz – 0.1 Hz | **LISA** (ESA with NASA; adopted January 2024, launch planned for about 2035) | Massive black-hole mergers ($10^4$–$10^7\,M_\odot$), extreme-mass-ratio inspirals, galactic white-dwarf binaries |
| ~1–100 nHz | **Pulsar timing arrays**: NANOGrav, EPTA/InPTA, PPTA, CPTA, MeerKAT PTA (combined as the IPTA) | Supermassive black-hole binaries; possible early-universe sources |
| ~$10^{-18}$–$10^{-16}$ Hz | CMB B-mode polarization (BICEP/Keck, Simons Observatory, future CMB experiments) | Primordial gravitational waves from inflation (not yet detected) |

**LISA** will be three spacecraft in a triangle with 2.5-million-km arms, trailing Earth around the Sun. **Pulsar timing arrays** use millisecond pulsars as clocks: a passing nanohertz wave shifts pulse arrival times, and a gravitational-wave background produces a characteristic angular correlation between pulsar pairs, the **Hellings–Downs curve**.

<figure class="fig">
<svg viewBox="0 0 720 246" role="img" aria-label="Hellings-Downs curve: correlation between pulsar pairs falls from 0.5 at zero separation to a negative minimum near 82 degrees and rises to 0.25 at 180 degrees">
  <path class="grid" d="M70 194L630 194"/>
  <text class="t2" x="62" y="198" text-anchor="end">-0.2</text>
  <path class="axis" d="M70 150L630 150"/>
  <text class="t2" x="62" y="154" text-anchor="end">0</text>
  <path class="grid" d="M70 106L630 106"/>
  <text class="t2" x="62" y="110" text-anchor="end">0.2</text>
  <path class="grid" d="M70 62L630 62"/>
  <text class="t2" x="62" y="66" text-anchor="end">0.4</text>
  <path class="grid" d="M70 40L70 194"/>
  <text class="t2" x="70" y="214" text-anchor="middle">0°</text>
  <path class="grid" d="M210 40L210 194"/>
  <text class="t2" x="210" y="214" text-anchor="middle">45°</text>
  <path class="grid" d="M350 40L350 194"/>
  <text class="t2" x="350" y="214" text-anchor="middle">90°</text>
  <path class="grid" d="M490 40L490 194"/>
  <text class="t2" x="490" y="214" text-anchor="middle">135°</text>
  <path class="grid" d="M630 40L630 194"/>
  <text class="t2" x="630" y="214" text-anchor="middle">180°</text>
  <path class="s1" d="M70 40L74.7 40.5L79.3 41.7L84 43.4L88.7 45.5L93.3 47.9L98 50.7L102.7 53.7L107.3 56.9L112 60.3L116.7 63.8L121.3 67.5L126 71.3L130.7 75.2L135.3 79.1L140 83.1L144.7 87.2L149.3 91.3L154 95.3L158.7 99.4L163.3 103.4L168 107.5L172.7 111.4L177.3 115.4L182 119.3L186.7 123.1L191.3 126.8L196 130.5L200.7 134L205.3 137.5L210 140.9L214.7 144.2L219.3 147.3L224 150.4L228.7 153.3L233.3 156.1L238 158.8L242.7 161.3L247.3 163.7L252 166L256.7 168.1L261.3 170.1L266 172L270.7 173.7L275.3 175.3L280 176.7L284.7 178L289.3 179.2L294 180.2L298.7 181L303.3 181.8L308 182.4L312.7 182.8L317.3 183.2L322 183.4L326.7 183.4L331.3 183.4L336 183.2L340.7 182.8L345.3 182.4L350 181.9L354.7 181.2L359.3 180.4L364 179.6L368.7 178.6L373.3 177.5L378 176.3L382.7 175.1L387.3 173.7L392 172.3L396.7 170.8L401.3 169.2L406 167.5L410.7 165.8L415.3 164.1L420 162.2L424.7 160.4L429.3 158.4L434 156.5L438.7 154.5L443.3 152.5L448 150.4L452.7 148.3L457.3 146.2L462 144.1L466.7 142L471.3 139.9L476 137.8L480.7 135.7L485.3 133.6L490 131.5L494.7 129.5L499.3 127.5L504 125.5L508.7 123.5L513.3 121.6L518 119.7L522.7 117.9L527.3 116.1L532 114.3L536.7 112.7L541.3 111L546 109.5L550.7 108L555.3 106.6L560 105.2L564.7 103.9L569.3 102.7L574 101.6L578.7 100.6L583.3 99.6L588 98.8L592.7 98L597.3 97.3L602 96.7L606.7 96.2L611.3 95.8L616 95.4L620.7 95.2L625.3 95L630 95"/>
  <path class="s2 dash" d="M70 84L630 84"/>
  <path class="s3 dash" d="M70 150L630 150"/>
  <text class="t2" x="623.8" y="78.5" text-anchor="end">shared clock error: the same for every pair</text>
  <text x="122.9" y="57.6">gravitational waves (Hellings–Downs)</text>
  <text class="t2" x="623.8" y="161" text-anchor="end">independent pulsar noise: zero</text>
  <text x="350" y="236" text-anchor="middle">angle between two pulsars on the sky</text>
  <text class="t2" x="70" y="26">correlation of timing residuals</text>
</svg>
<figcaption>The expected correlation between the timing residuals of two pulsars, for an isotropic background. It dips below zero near $82^\circ$ and recovers to half its starting value for opposite pulsars, because a quadrupolar wave acts the same way on both sides of the sky. Clock errors and solar-system ephemeris errors do not have this shape.</figcaption>
</figure>

## Observational Record

### Landmark events

| Event | Date | What it was | Significance |
|-------|------|-------------|--------------|
| **GW150914** | 14 Sep 2015 | Binary black hole, about $36 + 31\,M_\odot$ → $63\,M_\odot$, at about 440 Mpc | First direct detection; about $3\,M_\odot c^2$ radiated in ~0.2 s. 2017 Nobel Prize (Weiss, Barish, Thorne) |
| **GW170817** | 17 Aug 2017 | Binary neutron star, 40 Mpc, in NGC 4993 | Gamma-ray burst 1.7 s later; kilonova observed across the spectrum; $(v_{\rm GW} - c)/c$ between $-3\times10^{-15}$ and $7\times10^{-16}$; first standard-siren $H_0$; r-process nucleosynthesis site |
| **GW190521** | 21 May 2019 | About $85 + 66\,M_\odot$ → $142\,M_\odot$ | First remnant above $100\,M_\odot$; primary in the pair-instability mass gap |
| **GW230529** | 29 May 2023 | Primary of about $2.5$–$4.5\,M_\odot$ with a neutron-star companion | Object in the "lower mass gap" between the heaviest neutron stars and lightest black holes |
| **GW231123** | 23 Nov 2023 | About $137 + 103\,M_\odot$, both rapidly spinning; remnant about $225\,M_\odot$ | Most massive binary observed; high masses and spins suggest hierarchical (repeated) mergers |
| **GW241011**, **GW241110** | Oct and Nov 2024 | Two binaries with unequal masses and tilted, fast-spinning primaries | Best evidence so far that some black holes are themselves the products of earlier mergers |
| **GW250114** | 14 Jan 2025 | About $34 + 32\,M_\odot$ → $63\,M_\odot$ | Loudest event so far (network SNR 77–80; the previous record was 42). Confirmed Hawking's area theorem and showed the fundamental ringdown mode and first overtone of a Kerr black hole |

### Catalogues and populations

The LIGO–Virgo–KAGRA **Gravitational-Wave Transient Catalog** (GWTC) lists every candidate with at least a 50% probability of being astrophysical. O4 ran from 24 May 2023 to 18 November 2025 and is being released in parts.

| Catalogue | Released | Covers | Total candidates |
|-----------|----------|--------|------------------|
| GWTC-3 | 2021 | O1–O3, to March 2020 | 90 |
| GWTC-4.0 | August 2025 | adds O4a, May 2023 to January 2024 | 218 |
| GWTC-5.0 | May 2026 | adds O4b, April 2024 to January 2025 (161 new) | 390 |

The totals do not simply add because earlier data are re-searched each time; 229 of the 390 predate O4b. The last part of O4, February to November 2025, has not been catalogued as of December 2026.

What the population shows (GWTC-5.0, 267 mergers with low false-alarm rates):

- **Almost all are black-hole pairs.** No neutron star was found in O4b. Neutron-star–black-hole binaries (first seen in 2020 as GW200105 and GW200115) and binary neutron stars remain a handful.
- **Merger rate.** 27–49 black-hole mergers per cubic gigaparsec per year at $z = 0.2$ (90% interval), rising with redshift.
- **Masses.** The black-hole mass spectrum peaks near $10\,M_\odot$ and changes slope near $35\,M_\odot$, and black holes near $35\,M_\odot$ tend to pair with a partner of similar mass.
- **Spins.** Most are small. A subpopulation contains a black hole with spin near $0.7$, the value a merger of equal black holes leaves behind. That points to **hierarchical mergers** in dense star clusters.
- **Expansion rate.** Combining 236 sources gives $H_0 = 71.7^{+9.4}_{-7.5}\ \text{km s}^{-1}\text{Mpc}^{-1}$.

### Pulsar-timing evidence for a nanohertz background

In June 2023 NANOGrav (15-year data set), EPTA/InPTA, PPTA, and CPTA jointly reported evidence for a stochastic nanohertz background, including the Hellings–Downs correlation at about $3$–$4\sigma$ in the individual data sets. The amplitude is consistent with, and somewhat above typical predictions for, a cosmic population of supermassive black-hole binaries; early-universe origins are not excluded. None of the individual results reaches the $5\sigma$ usually required to claim a detection. The combined third data release of the International Pulsar Timing Array was still in preparation in 2026.

### Tests of general relativity

Each loud event tests GR in the strong-field, dynamical regime. The GWTC-5.0 analysis uses 168 events:

- **Waveform consistency.** The inspiral and post-merger portions of a signal independently predict consistent remnant masses and spins; post-Newtonian coefficients agree with GR, and nothing is left in the data after subtracting the best-fit waveforms.
- **Propagation.** GW170817 bounds the speed of gravity; the absence of dispersion bounds the graviton mass at the level of $10^{-23}\ \text{eV}/c^2$.
- **Polarizations.** No strong evidence for anything beyond the two tensor modes.
- **Ringdown.** GW250114 fixes the main tone to within a few percent of the Kerr frequency and the first overtone to within about 30%, a direct check of the no-hair theorem, and its final horizon area exceeds the sum of the initial areas, as [Hawking's area theorem](black-holes.html#the-four-laws) requires.

No deviation from GR has been found.

## Future Detectors

- **IR1 and O5.** After O4 the detectors were opened for repairs. The next run, IR1, is scheduled to start on 13 January 2027 and last about six months, with both LIGO detectors from the start and Virgo soon after. O5 follows a longer shutdown for the A+ upgrades (better mirror coatings, heavier test masses, more squeezing) and is expected in the late 2020s; its dates have slipped several times.
- **LIGO-India**, a third 4 km LIGO detector, approved by the Indian government in 2023, will substantially improve sky localization.
- **Third-generation ground detectors.** The **Einstein Telescope** (Europe; underground and cryogenic; either one 10 km triangle or two L-shaped detectors) is due for a site decision in 2027, with Sardinia, the Meuse–Rhine border region and Lusatia competing. It and **Cosmic Explorer** (USA; 40 km and 20 km arms) would see stellar-mass black-hole mergers back to the first stars and record of order $10^5$ events per year. Neither is fully funded.
- **LISA**, planned for launch around 2035, will open the millihertz band. Massive black-hole mergers there can reach signal-to-noise ratios in the thousands.

## See also

- [Black Holes](black-holes.html): the Kerr solution, ringdown and the area theorem.
- [Compact Objects & High Energy](../astrophysics/compact-objects.html): how neutron stars and black holes form, and what GW170817 taught.
- [Cosmology](cosmology.html): standard sirens, the Hubble tension and primordial waves.
- [Tensor Formalism](tensor-formalism.html): curvature and the field equations.
