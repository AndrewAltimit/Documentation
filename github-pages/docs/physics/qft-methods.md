---
layout: docs
title: "QFT: Path Integrals & Methods"
permalink: /docs/physics/qft-methods.html
description: "How to compute with quantum fields: path integrals, Feynman rules, a worked cross-section, loop techniques, lattice simulation and effective field theory."
---

This page is about getting numbers out of a quantum field theory. The route is: write the theory as a sum over field configurations, differentiate that sum to get correlation functions, expand in the coupling to get Feynman diagrams, and convert correlators into scattering amplitudes. A [worked amplitude](#a-worked-amplitude) carries this through to a cross-section. When the coupling is too strong to expand in, the same sum can be sampled on a computer, and the [lattice lab](#euclidean-path-integral-and-the-lattice) below does that.

The free-field inputs come from [canonical quantization](qft-quantization.html), and divergent loops are the subject of [renormalization](renormalization.html). Conventions are $\hbar = c = 1$ and a mostly-minus metric, except where $\hbar$ is restored to show the classical limit.

## The Path-Integral Formulation

The path integral was developed by Feynman in 1948, building on a 1933 observation of Dirac. It is equivalent to canonical quantization but keeps Lorentz invariance manifest, handles gauge theories and fermions naturally, and connects QFT directly to statistical mechanics. Instead of operators and commutators, it assigns the amplitude $e^{iS/\hbar}$ to every configuration and sums over all of them.

### Sum over histories

For a particle with $H = p^2/2m + V(x)$, split the time interval $T$ into $N$ steps of length $\delta t$ and insert a complete set of position states at each step. The transition amplitude becomes an iterated integral:

$$\langle x_f|e^{-iHT/\hbar}|x_i\rangle = \lim_{N\to\infty}\left(\frac{m}{2\pi i\hbar\,\delta t}\right)^{N/2}\int\prod_{k=1}^{N-1}dx_k\,\exp\left[\frac{i}{\hbar}\sum_{k=0}^{N-1}\delta t\left(\frac{m}{2}\left(\frac{x_{k+1}-x_k}{\delta t}\right)^2 - V(x_k)\right)\right] \equiv \int\mathcal{D}x\;e^{iS[x]/\hbar}.$$

Every path contributes a phase. Near a path where the action is stationary ($\delta S = 0$) the phases add constructively, and elsewhere they cancel. As $\hbar \to 0$ only the classical trajectory survives. Expanding about it gives the semiclassical (WKB) approximation.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 320" role="img" aria-label="A family of paths between two fixed points, the phase of each path as a small arrow, and the sum of the arrows curling into a spiral whose net length comes from the paths near the classical one">
  <text class="th" x="130" y="24" text-anchor="middle">paths</text>
  <text class="th" x="370" y="24" text-anchor="middle">phase of each path</text>
  <text class="th" x="590" y="24" text-anchor="middle">arrows added tip to tail</text>
  <path class="grid" d="M30 260L35.1 261.2L40.3 262.4L45.4 263.5L50.5 264.5L55.6 265.3L60.8 265.9L65.9 266.3L71 266.4L76.2 266.3L81.3 265.8L86.4 265L91.5 263.8L96.7 262.1L101.8 260.1L106.9 257.6L112.1 254.7L117.2 251.3L122.3 247.4L127.4 243L132.6 238.1L137.7 232.7L142.8 226.9L147.9 220.6L153.1 213.8L158.2 206.5L163.3 198.8L168.5 190.7L173.6 182.1L178.7 173.2L183.8 164L189 154.4L194.1 144.5L199.2 134.4L204.4 124L209.5 113.4L214.6 102.7L219.7 91.9L224.9 81L230 70"/>
  <path class="grid" d="M30 260L35.1 260L40.3 260L45.4 259.9L50.5 259.7L55.6 259.3L60.8 258.9L65.9 258.2L71 257.4L76.2 256.3L81.3 254.9L86.4 253.3L91.5 251.3L96.7 249L101.8 246.4L106.9 243.5L112.1 240.1L117.2 236.4L122.3 232.3L127.4 227.9L132.6 223L137.7 217.7L142.8 212.1L147.9 206L153.1 199.6L158.2 192.8L163.3 185.7L168.5 178.2L173.6 170.4L178.7 162.3L183.8 154L189 145.3L194.1 136.4L199.2 127.3L204.4 118.1L209.5 108.6L214.6 99.1L219.7 89.4L224.9 79.7L230 70"/>
  <path class="grid" d="M30 260L35.1 258.8L40.3 257.5L45.4 256.2L50.5 254.9L55.6 253.4L60.8 251.8L65.9 250.1L71 248.3L76.2 246.2L81.3 244L86.4 241.5L91.5 238.9L96.7 235.9L101.8 232.8L106.9 229.3L112.1 225.6L117.2 221.6L122.3 217.3L127.4 212.8L132.6 207.9L137.7 202.7L142.8 197.3L147.9 191.5L153.1 185.5L158.2 179.2L163.3 172.6L168.5 165.8L173.6 158.7L178.7 151.4L183.8 143.9L189 136.2L194.1 128.3L199.2 120.3L204.4 112.1L209.5 103.9L214.6 95.5L219.7 87L224.9 78.5L230 70"/>
  <path class="grid" d="M30 260L35.1 251.5L40.3 243L45.4 234.5L50.5 226.1L55.6 217.9L60.8 209.7L65.9 201.7L71 193.8L76.2 186.1L81.3 178.6L86.4 171.3L91.5 164.2L96.7 157.4L101.8 150.8L106.9 144.5L112.1 138.5L117.2 132.7L122.3 127.3L127.4 122.1L132.6 117.2L137.7 112.7L142.8 108.4L147.9 104.4L153.1 100.7L158.2 97.2L163.3 94.1L168.5 91.1L173.6 88.5L178.7 86L183.8 83.8L189 81.7L194.1 79.9L199.2 78.2L204.4 76.6L209.5 75.1L214.6 73.8L219.7 72.5L224.9 71.2L230 70"/>
  <path class="grid" d="M30 260L35.1 250.3L40.3 240.6L45.4 230.9L50.5 221.4L55.6 211.9L60.8 202.7L65.9 193.6L71 184.7L76.2 176L81.3 167.7L86.4 159.6L91.5 151.8L96.7 144.3L101.8 137.2L106.9 130.4L112.1 124L117.2 117.9L122.3 112.3L127.4 107L132.6 102.1L137.7 97.7L142.8 93.6L147.9 89.9L153.1 86.5L158.2 83.6L163.3 81L168.5 78.7L173.6 76.7L178.7 75.1L183.8 73.7L189 72.6L194.1 71.8L199.2 71.1L204.4 70.7L209.5 70.3L214.6 70.1L219.7 70L224.9 70L230 70"/>
  <path class="grid" d="M30 260L35.1 249L40.3 238.1L45.4 227.3L50.5 216.6L55.6 206L60.8 195.6L65.9 185.5L71 175.6L76.2 166L81.3 156.8L86.4 147.9L91.5 139.3L96.7 131.2L101.8 123.5L106.9 116.2L112.1 109.4L117.2 103.1L122.3 97.3L127.4 91.9L132.6 87L137.7 82.6L142.8 78.7L147.9 75.3L153.1 72.4L158.2 69.9L163.3 67.9L168.5 66.2L173.6 65L178.7 64.2L183.8 63.7L189 63.6L194.1 63.7L199.2 64.1L204.4 64.7L209.5 65.5L214.6 66.5L219.7 67.6L224.9 68.8L230 70"/>
  <path class="s2" d="M30 260L35.1 257.6L40.3 255.1L45.4 252.6L50.5 250.1L55.6 247.5L60.8 244.8L65.9 242.1L71 239.2L76.2 236.2L81.3 233.1L86.4 229.8L91.5 226.4L96.7 222.9L101.8 219.1L106.9 215.2L112.1 211.1L117.2 206.8L122.3 202.3L127.4 197.7L132.6 192.8L137.7 187.7L142.8 182.4L147.9 177L153.1 171.4L158.2 165.5L163.3 159.5L168.5 153.3L173.6 147L178.7 140.5L183.8 133.9L189 127.1L194.1 120.3L199.2 113.3L204.4 106.2L209.5 99.1L214.6 91.9L219.7 84.6L224.9 77.3L230 70"/>
  <path class="s2" d="M30 260L35.1 256.3L40.3 252.7L45.4 249L50.5 245.3L55.6 241.6L60.8 237.8L65.9 234L71 230.1L76.2 226.2L81.3 222.2L86.4 218.1L91.5 214L96.7 209.8L101.8 205.5L106.9 201.1L112.1 196.6L117.2 192L122.3 187.3L127.4 182.5L132.6 177.7L137.7 172.7L142.8 167.6L147.9 162.5L153.1 157.2L158.2 151.9L163.3 146.4L168.5 140.9L173.6 135.3L178.7 129.6L183.8 123.9L189 118.1L194.1 112.2L199.2 106.3L204.4 100.3L209.5 94.3L214.6 88.2L219.7 82.2L224.9 76.1L230 70"/>
  <path class="s2" d="M30 260L35.1 253.9L40.3 247.8L45.4 241.8L50.5 235.7L55.6 229.7L60.8 223.7L65.9 217.8L71 211.9L76.2 206.1L81.3 200.4L86.4 194.7L91.5 189.1L96.7 183.6L101.8 178.1L106.9 172.8L112.1 167.5L117.2 162.4L122.3 157.3L127.4 152.3L132.6 147.5L137.7 142.7L142.8 138L147.9 133.4L153.1 128.9L158.2 124.5L163.3 120.2L168.5 116L173.6 111.9L178.7 107.8L183.8 103.8L189 99.9L194.1 96L199.2 92.2L204.4 88.4L209.5 84.7L214.6 81L219.7 77.3L224.9 73.7L230 70"/>
  <path class="s2" d="M30 260L35.1 252.7L40.3 245.4L45.4 238.1L50.5 230.9L55.6 223.8L60.8 216.7L65.9 209.7L71 202.9L76.2 196.1L81.3 189.5L86.4 183L91.5 176.7L96.7 170.5L101.8 164.5L106.9 158.6L112.1 153L117.2 147.6L122.3 142.3L127.4 137.2L132.6 132.3L137.7 127.7L142.8 123.2L147.9 118.9L153.1 114.8L158.2 110.9L163.3 107.1L168.5 103.6L173.6 100.2L178.7 96.9L183.8 93.8L189 90.8L194.1 87.9L199.2 85.2L204.4 82.5L209.5 79.9L214.6 77.4L219.7 74.9L224.9 72.4L230 70"/>
  <path class="sa" d="M30 260L230 70"/>
  <circle class="head" cx="30" cy="260" r="5"/>
  <circle class="head" cx="230" cy="70" r="5"/>
  <text class="t2" x="36" y="280">start</text>
  <text class="t2" x="228" y="58" text-anchor="end">end</text>
  <text class="t2" x="130" y="302" text-anchor="middle">time →</text>
  <text x="168" y="210">classical</text>
  <path class="axis" d="M265 250L475 250"/>
  <text class="t2" x="271.6" y="268" text-anchor="middle">−3</text>
  <text class="t2" x="304.4" y="268" text-anchor="middle">−2</text>
  <text class="t2" x="337.2" y="268" text-anchor="middle">−1</text>
  <text class="t2" x="370" y="268" text-anchor="middle">0</text>
  <text class="t2" x="402.8" y="268" text-anchor="middle">1</text>
  <text class="t2" x="435.6" y="268" text-anchor="middle">2</text>
  <text class="t2" x="468.4" y="268" text-anchor="middle">3</text>
  <text class="t2" x="370" y="302" text-anchor="middle">offset c from the classical path</text>
  <path class="grid" d="M268.3 80.1L271.7 88.4L275.2 96.4L278.6 104.2L282.1 111.7L285.5 118.8L289 125.7L292.4 132.3L295.9 138.6L299.3 144.7L302.8 150.4L306.2 155.9L309.7 161L313.1 165.9L316.6 170.5L320 174.8L323.5 178.8L326.9 182.6L330.3 186L333.8 189.2L337.2 192L340.7 194.6L344.1 196.9L347.6 198.9L351 200.7L354.5 202.1L357.9 203.2L361.4 204.1L364.8 204.7L368.3 205L371.7 205L375.2 204.7L378.6 204.1L382.1 203.2L385.5 202.1L389 200.7L392.4 198.9L395.9 196.9L399.3 194.6L402.8 192L406.2 189.2L409.7 186L413.1 182.6L416.5 178.8L420 174.8L423.4 170.5L426.9 165.9L430.3 161L433.8 155.9L437.2 150.4L440.7 144.7L444.1 138.6L447.6 132.3L451 125.7L454.5 118.8L457.9 111.7L461.4 104.2L464.8 96.4L468.3 88.4L471.7 80.1"/>
  <text class="t2" x="370" y="226" text-anchor="middle">phase = c²</text>
  <path class="edge" d="M279.8 91.7L267.9 86.4"/>
  <path class="head" d="M262.5 83.9L273.8 85.1L270.8 91.6Z"/>
  <path class="edge" d="M276.6 117.8L283.5 106.8"/>
  <path class="head" d="M286.8 101.8L284 112.8L277.9 109Z"/>
  <path class="edge" d="M283.5 125.6L294.7 132.1"/>
  <path class="head" d="M299.9 135.1L288.8 132.8L292.3 126.6Z"/>
  <path class="edge" d="M303.8 139.1L299.9 151.5"/>
  <path class="head" d="M298.1 157.2L297.9 145.8L304.8 148Z"/>
  <path class="edge" d="M319.9 162L307 163.3"/>
  <path class="head" d="M301 163.9L311.4 159.2L312.1 166.4Z"/>
  <path class="edge" d="M326.4 182.8L318.3 172.6"/>
  <path class="head" d="M314.5 168L324.1 174.1L318.5 178.6Z"/>
  <path class="sa" d="M329.5 195.2L331.1 182.3"/>
  <path class="fa" d="M331.9 176.4L334.1 187.5L327 186.6Z"/>
  <path class="sa" d="M334.3 201L343.2 191.6"/>
  <path class="fa" d="M347.4 187.2L342.5 197.5L337.3 192.6Z"/>
  <path class="sa" d="M341.9 203.5L354.1 198.9"/>
  <path class="fa" d="M359.7 196.8L350.8 204L348.3 197.2Z"/>
  <path class="sa" d="M351.2 204.6L364.1 203.5"/>
  <path class="fa" d="M370.1 202.9L359.7 207.5L359 200.3Z"/>
  <path class="sa" d="M361 205L374 205"/>
  <path class="fa" d="M380 205L369.2 208.6L369.2 201.4Z"/>
  <path class="sa" d="M370.9 204.6L383.8 203.5"/>
  <path class="fa" d="M389.8 202.9L379.4 207.5L378.7 200.3Z"/>
  <path class="sa" d="M381.3 203.5L393.4 198.9"/>
  <path class="fa" d="M399 196.8L390.2 204L387.7 197.2Z"/>
  <path class="sa" d="M393.3 201L402.3 191.6"/>
  <path class="fa" d="M406.4 187.2L401.6 197.5L396.4 192.6Z"/>
  <path class="sa" d="M408.2 195.2L409.9 182.3"/>
  <path class="fa" d="M410.7 176.4L412.8 187.5L405.7 186.6Z"/>
  <path class="edge" d="M424.9 182.8L416.7 172.6"/>
  <path class="head" d="M412.9 168L422.5 174.1L416.9 178.6Z"/>
  <path class="edge" d="M438 162L425.1 163.3"/>
  <path class="head" d="M419.1 163.9L429.5 159.2L430.2 166.4Z"/>
  <path class="edge" d="M441.6 139.1L437.7 151.5"/>
  <path class="head" d="M435.9 157.2L435.7 145.8L442.6 148Z"/>
  <path class="edge" d="M441 125.6L452.2 132.1"/>
  <path class="head" d="M457.4 135.1L446.3 132.8L449.8 126.6Z"/>
  <path class="edge" d="M453.8 117.8L460.7 106.8"/>
  <path class="head" d="M463.9 101.8L461.2 112.8L455.1 109Z"/>
  <path class="edge" d="M476.6 91.7L464.8 86.4"/>
  <path class="head" d="M459.3 83.9L470.7 85.1L467.7 91.6Z"/>
  <path class="edge" d="M547.6 208.8L547.4 210.8L546.6 212.5L545.3 214L543.6 215L541.7 215.5L539.8 215.4L537.9 214.8L536.4 213.6L535.2 212.1L534.5 210.3L534.3 208.3L534.7 206.4L535.7 204.7L537 203.3L538.7 202.4L540.6 201.9L542.6 202L544.4 202.7L546 203.8L547.3 205.3L548 207.1L548.3 209L548 211L547.2 212.8L546 214.3L544.4 215.4L542.6 216.1L540.6 216.2L538.7 215.9L536.9 215L535.5 213.7L534.4 212.1L533.7 210.3L533.6 208.3L533.9 206.4L534.7 204.7L536 203.2L537.6 202L539.4 201.3L541.3 201.1L543.3 201.3L545.1 202.1L546.7 203.2L547.9 204.7L548.7 206.5L549.1 208.4L549.1 210.3L548.5 212.2L547.5 213.9L546.2 215.3L544.6 216.4L542.7 217L540.8 217.2L538.8 216.9L537 216.2L535.4 215.1L534.1 213.7L533.2 212L532.6 210.1L532.5 208.2L532.8 206.2L533.6 204.4L534.7 202.9L536.2 201.6L537.9 200.6L539.7 200L541.7 199.9L543.6 200.2L545.4 200.9L547.1 201.9L548.4 203.3L549.5 204.9L550.2 206.8L550.5 208.7L550.4 210.6L549.9 212.5L549 214.3L547.8 215.8L546.3 217L544.6 218L542.7 218.5L540.7 218.7L538.8 218.5L536.9 217.9L535.2 217L533.7 215.7L532.5 214.2L531.6 212.5L531 210.7L530.8 208.7L530.9 206.8L531.4 204.9L532.3 203.1L533.4 201.6L534.8 200.2L536.5 199.2L538.3 198.4L540.2 198L542.1 197.9L544.1 198.2L545.9 198.8L547.6 199.7L549.2 200.9L550.5 202.4L551.5 204L552.3 205.8L552.7 207.7L552.8 209.7L552.6 211.6L552.1 213.5L551.3 215.3L550.2 216.9L548.9 218.3L547.3 219.5L545.6 220.4L543.8 221.1L541.8 221.4L539.9 221.5L538 221.2L536.1 220.7L534.3 219.9L532.7 218.9L531.2 217.6L529.9 216.1L528.9 214.4L528.1 212.6L527.6 210.8L527.4 208.8L527.4 206.9L527.7 204.9L528.3 203.1L529.1 201.3L530.1 199.7L531.4 198.2L532.8 196.8L534.4 195.7L536.1 194.8L538 194.2L539.9 193.7L541.8 193.6L543.8 193.6L545.7 193.9L547.6 194.5L549.4 195.2L551 196.2L552.6 197.4L554 198.7L555.3 200.2L556.3 201.9L557.2 203.6L557.9 205.4L558.3 207.3L558.6 209.3L558.6 211.2L558.4 213.2L558.1 215.1L557.5 216.9L556.7 218.7L555.8 220.4L554.6 222L553.4 223.5L551.9 224.8L550.4 226L548.8 227.1L547 228L545.2 228.7L543.3 229.2L541.4 229.6L539.5 229.8L537.5 229.8L535.6 229.6L533.7 229.3L531.8 228.8L529.9 228.2L528.1 227.4L526.4 226.5L524.8 225.4L523.3 224.2L521.8 222.9L520.5 221.5L519.3 219.9L518.2 218.3L517.2 216.7L516.3 214.9L515.6 213.1L514.9 211.2L514.5 209.4L514.1 207.4L513.9 205.5L513.8 203.6L513.8 201.6L513.9 199.7L514.2 197.7L514.5 195.8L515 193.9L515.6 192.1L516.3 190.2L517.1 188.5L518 186.7L518.9 185L520 183.4L521.1 181.8L522.3 180.3L523.6 178.8L524.9 177.4L526.4 176L527.8 174.7L529.3 173.5L530.9 172.4L532.5 171.2L534.2 170.2L535.8 169.2L537.6 168.3L539.3 167.5L541.1 166.7L542.9 165.9L544.7 165.2L546.6 164.6L548.4 164L550.3 163.5L552.2 163L554.1 162.6L556 162.2L557.9 161.8L559.8 161.5L561.8 161.2L563.7 161L565.6 160.8L567.6 160.6L569.5 160.5L571.5 160.3L573.4 160.2L575.4 160.2L577.3 160.1L579.3 160.1L581.2 160L583.2 160L585.1 160L587.1 160L589 160L591 160L592.9 160L594.9 160L596.8 160L598.8 160L600.7 159.9L602.7 159.9L604.6 159.8L606.6 159.8L608.5 159.7L610.5 159.5L612.4 159.4L614.4 159.2L616.3 159L618.2 158.8L620.2 158.5L622.1 158.2L624 157.8L625.9 157.4L627.8 157L629.7 156.5L631.6 156L633.4 155.4L635.3 154.8L637.1 154.1L638.9 153.3L640.7 152.5L642.4 151.7L644.2 150.8L645.8 149.8L647.5 148.8L649.1 147.6L650.7 146.5L652.2 145.3L653.6 144L655.1 142.6L656.4 141.2L657.7 139.7L658.9 138.2L660 136.6L661.1 135L662 133.3L662.9 131.5L663.7 129.8L664.4 127.9L665 126.1L665.5 124.2L665.8 122.3L666.1 120.3L666.2 118.4L666.2 116.4L666.1 114.5L665.9 112.6L665.5 110.6L665.1 108.8L664.4 106.9L663.7 105.1L662.8 103.3L661.8 101.7L660.7 100.1L659.5 98.5L658.2 97.1L656.7 95.8L655.2 94.6L653.6 93.5L651.9 92.6L650.1 91.8L648.2 91.2L646.3 90.7L644.4 90.4L642.5 90.2L640.5 90.2L638.6 90.4L636.7 90.8L634.8 91.3L633 92L631.2 92.9L629.6 94L628.1 95.2L626.6 96.5L625.4 98L624.2 99.6L623.3 101.3L622.5 103.1L621.9 104.9L621.6 106.8L621.4 108.8L621.4 110.7L621.7 112.7L622.1 114.6L622.8 116.4L623.7 118.1L624.7 119.8L626 121.3L627.4 122.6L629 123.8L630.6 124.8L632.4 125.5L634.3 126.1L636.2 126.4L638.2 126.4L640.1 126.3L642 125.8L643.9 125.2L645.6 124.3L647.2 123.2L648.6 121.8L649.9 120.3L650.9 118.7L651.7 116.9L652.3 115.1L652.6 113.1L652.6 111.2L652.4 109.2L651.9 107.4L651.1 105.6L650.1 103.9L648.8 102.4L647.3 101.1L645.7 100.1L643.9 99.3L642 98.8L640.1 98.5L638.2 98.6L636.2 98.9L634.4 99.6L632.7 100.5L631.1 101.7L629.8 103.1L628.7 104.7L627.9 106.5L627.4 108.4L627.2 110.3L627.3 112.3L627.7 114.2L628.5 116L629.5 117.6L630.8 119.1L632.4 120.3L634.1 121.2L635.9 121.8L637.9 122.1L639.8 122L641.7 121.6L643.5 120.8L645.2 119.8L646.6 118.4L647.7 116.9L648.6 115.1L649.1 113.2L649.2 111.3L649 109.3L648.4 107.5L647.5 105.8L646.3 104.3L644.8 103L643.1 102.1L641.2 101.5L639.3 101.3L637.3 101.5L635.4 102L633.7 103L632.2 104.2L631 105.7L630.1 107.5L629.6 109.4L629.5 111.3L629.8 113.2L630.5 115.1L631.6 116.7L632.9 118.1L634.6 119.1L636.4 119.8L638.3 120.1L640.3 120L642.1 119.4L643.8 118.4L645.3 117.1L646.4 115.6L647.2 113.8L647.5 111.8L647.4 109.9L646.8 108L645.9 106.3L644.6 104.9L643 103.8L641.2 103.1L639.2 102.8L637.3 103L635.4 103.6L633.8 104.7L632.5 106.1L631.5 107.8L630.9 109.7L630.9 111.6L631.3 113.5L632.1 115.3L633.3 116.8L634.9 117.9L636.7 118.7L638.7 118.9L640.6 118.7L642.4 118L644 116.8L645.3 115.3L646.1 113.6L646.4 111.7L646.3 109.7L645.6 107.9L644.5 106.3L643.1 105L641.3 104.1L639.4 103.8L637.4 103.9L635.6 104.6L634 105.7L632.8 107.2L632 109L631.7 111L632 112.9L632.7 114.7L634 116.2L635.6 117.3L637.4 118L639.4 118.1L641.3 117.6L643 116.7L644.3 115.3L645.3 113.6L645.7 111.7L645.5 109.7L644.8 107.9L643.6 106.4L642.1 105.2L640.2 104.6L638.3 104.5L636.4 105L634.7 106L633.4 107.5L632.6 109.2L632.4 111.2"/>
  <path class="sa" d="M514.9 211.2L514.5 209.4L514.1 207.4L513.9 205.5L513.8 203.6L513.8 201.6L513.9 199.7L514.2 197.7L514.5 195.8L515 193.9L515.6 192.1L516.3 190.2L517.1 188.5L518 186.7L518.9 185L520 183.4L521.1 181.8L522.3 180.3L523.6 178.8L524.9 177.4L526.4 176L527.8 174.7L529.3 173.5L530.9 172.4L532.5 171.2L534.2 170.2L535.8 169.2L537.6 168.3L539.3 167.5L541.1 166.7L542.9 165.9L544.7 165.2L546.6 164.6L548.4 164L550.3 163.5L552.2 163L554.1 162.6L556 162.2L557.9 161.8L559.8 161.5L561.8 161.2L563.7 161L565.6 160.8L567.6 160.6L569.5 160.5L571.5 160.3L573.4 160.2L575.4 160.2L577.3 160.1L579.3 160.1L581.2 160L583.2 160L585.1 160L587.1 160L589 160L591 160L592.9 160L594.9 160L596.8 160L598.8 160L600.7 159.9L602.7 159.9L604.6 159.8L606.6 159.8L608.5 159.7L610.5 159.5L612.4 159.4L614.4 159.2L616.3 159L618.2 158.8L620.2 158.5L622.1 158.2L624 157.8L625.9 157.4L627.8 157L629.7 156.5L631.6 156L633.4 155.4L635.3 154.8L637.1 154.1L638.9 153.3L640.7 152.5L642.4 151.7L644.2 150.8L645.8 149.8L647.5 148.8L649.1 147.6L650.7 146.5L652.2 145.3L653.6 144L655.1 142.6L656.4 141.2L657.7 139.7L658.9 138.2L660 136.6L661.1 135L662 133.3L662.9 131.5L663.7 129.8L664.4 127.9L665 126.1L665.5 124.2L665.8 122.3L666.1 120.3L666.2 118.4L666.2 116.4L666.1 114.5L665.9 112.6L665.5 110.6"/>
  <path class="s2" d="M547.6 208.8L629.1 114.9"/>
  <path class="f2" d="M633 110.4L628.7 120.9L623.2 116.2Z"/>
  <text class="t2" x="590" y="290" text-anchor="middle">net amplitude</text>
  <text class="t2" x="590" y="306" text-anchor="middle">(phase π/4, length near √π)</text>
</svg>
<figcaption>Why the classical path dominates. The family is $x(t) = x_{cl}(t) + c\,\sin(\pi t/T)$ for a free particle, whose action exceeds the classical value by $m\pi^2c^2/4T$. Neighbouring paths near $c = 0$ have nearly the same phase, so their arrows line up. Far from it the arrows turn quickly and curl into the two ends of the spiral. Computed with $m\pi^2/4T\hbar = 1$ and 481 paths out to $c = \pm6$.</figcaption>
</figure>

### Fields

Replace $x(t)$ by $\phi(\mathbf{x}, t)$, so that there is one integration variable per spacetime point:

$$\langle \phi_f|e^{-iHT}|\phi_i\rangle = \int_{\phi_i}^{\phi_f}\mathcal{D}\phi\;e^{iS[\phi]}, \qquad S[\phi] = \int d^4x\;\mathcal{L}(\phi, \partial_\mu\phi).$$

Vacuum correlation functions are ratios of path integrals:

$$\langle\Omega|T\,\phi(x_1)\cdots\phi(x_n)|\Omega\rangle = \frac{\int\mathcal{D}\phi\;\phi(x_1)\cdots\phi(x_n)\,e^{iS[\phi]}}{\int\mathcal{D}\phi\;e^{iS[\phi]}}.$$

Time ordering comes out automatically, because the time-sliced integral always places the fields in time order. Projection onto the interacting vacuum $|\Omega\rangle$ comes from the same slightly imaginary time direction used in the [Gell-Mann-Low formula](qft-quantization.html#interacting-fields-the-interaction-picture).

### Euclidean path integral and the lattice

The oscillating weight $e^{iS}$ makes the Minkowski integral poorly defined. A **Wick rotation** $t = -i\tau$ turns $iS$ into $-S_E$, where for a scalar

$$S_E = \int d^4x_E\left[\tfrac{1}{2}(\partial_\mu\phi)^2 + \tfrac{1}{2}m^2\phi^2 + V(\phi)\right] \ge 0, \qquad Z_E = \int\mathcal{D}\phi\;e^{-S_E[\phi]}.$$

This has two consequences:

- **Statistical-mechanics dictionary.** $Z_E$ has the form of a Boltzmann partition function in four dimensions, with $S_E$ in the role of $\beta H$. Masses become inverse correlation lengths, and a continuum limit corresponds to a critical point. The [renormalization group](renormalization.html#the-wilsonian-renormalization-group) is common to both subjects. Compactifying Euclidean time on a circle of circumference $\beta = 1/T$ gives finite-temperature field theory.
- **Lattice field theory.** On a spacetime lattice of spacing $a$, the path integral becomes a finite-dimensional integral with a positive weight, which Monte Carlo methods can sample.

**Reading a mass off a lattice.** Insert a complete set of energy eigenstates into the Euclidean two-point function of the zero-momentum field and each one contributes $e^{-E_nt}$. At large separation only the lightest state survives, so

$$C(t) = \langle\phi(t)\,\phi(0)\rangle \;\longrightarrow\; A\,e^{-mt},$$

and the particle's mass is the slope of $\ln C(t)$. This is how lattice QCD obtains the proton mass. The lab does it for a scalar field in two dimensions.

{% include lab.html id="lattice-field" title="Measuring a mass on the lattice" caption="Real Monte Carlo sampling of the Euclidean path integral on a 40 x 40 periodic lattice. Each picture is random, but its patches have a typical size, 1/m, and the average correlator has a clean slope. With the coupling at zero the points must follow the free line. Turn the coupling up: the particle gets heavier than the mass written in the Lagrangian. The orange curve predicts the shift from the one-loop tadpole, inserted self-consistently, and overshoots slightly at strong coupling because it leaves out the two-loop sunset diagram." %}

The measured mass differs from the parameter $m$ in the action, and only the measured one means anything physically. That is [renormalization](renormalization.html) in its simplest form. Even the free particle shows a lattice artefact: its energy is $E = 2\sinh^{-1}(ma/2)/a$, which is 0.962 instead of 1 at $ma = 1$ and approaches $m$ as $a \to 0$.

Lattice QCD applies the same idea to quarks and gluons. It computes hadron masses, decay constants and form factors from first principles, and since 2025 it has supplied the hadronic input to the Standard Model prediction of the [muon magnetic moment](renormalization.html#precision-status-2026). Its main limitation is the **sign problem**: at finite baryon density and in real time the weight is no longer positive, and importance sampling fails.

## Generating Functionals

Adding a source term $J\phi$ to the action turns the path integral into a single object from which every correlation function can be extracted by differentiation.

### Z[J], W[J] and the effective action

$$Z[J] = \int\mathcal{D}\phi\;\exp\left[iS[\phi] + i\int d^4x\,J(x)\phi(x)\right], \qquad \langle\Omega|T\,\phi(x_1)\cdots\phi(x_n)|\Omega\rangle = \frac{1}{Z[0]}\left(\prod_{k=1}^{n}\frac{-i\,\delta}{\delta J(x_k)}\right)Z[J]\bigg|_{J=0}.$$

Three functionals are in standard use. Each generates a smaller class of diagrams than the one before:

| Functional | Definition | Generates | Use |
|------------|------------|-----------|-----|
| $Z[J]$ | path integral with source | all correlators (including disconnected pieces) | starting point |
| $W[J]$ | $Z = e^{iW}$, i.e. $W = -i\ln Z$ | connected correlators | removes vacuum bubbles and factorized pieces |
| $\Gamma[\phi_c]$ | $\Gamma = W - \int J\phi_c$, with $\phi_c = \delta W/\delta J$ | one-particle-irreducible (1PI) vertices | quantum equations of motion, effective potential |

Connected correlators come from $\langle\phi(x_1)\cdots\phi(x_n)\rangle_c = (-i)^{n-1}\,\delta^n W/\delta J(x_1)\cdots\delta J(x_n)$ at $J = 0$. The effective action satisfies $\delta\Gamma/\delta\phi_c = -J$. With no source, the quantum vacuum is therefore an extremum of $\Gamma$ and not of the classical action $S$. For constant $\phi_c$, $\Gamma = -\int d^4x\,V_{\text{eff}}(\phi_c)$. At one loop the **effective potential** is

$$V_{\text{eff}}(\phi_c) = V(\phi_c) + \frac{1}{64\pi^2}\,V''(\phi_c)^2\left[\ln\frac{V''(\phi_c)}{\mu^2} - \frac{3}{2}\right] \quad (\overline{\text{MS}}),$$

where $V$ is the full tree-level potential (mass term included). This is the **Coleman-Weinberg** correction. Radiative corrections of this kind can shift or create minima, a mechanism relevant to [spontaneous symmetry breaking](gauge-and-standard-model.html#the-higgs-mechanism) and to the question of whether the electroweak vacuum is stable. Extrapolated with the measured Higgs and top masses, the Standard Model lies close to the boundary of stability, with the central values favouring a metastable vacuum whose lifetime far exceeds the age of the universe.

### The free theory as a Gaussian integral

For a free field the action is quadratic, $S_0 = \tfrac{1}{2}\int\phi K\phi$ with $K = -(\Box + m^2)$, and the path integral is Gaussian. Completing the square gives the closed form

$$Z_0[J] = Z_0[0]\,\exp\left[-\frac{1}{2}\int d^4x\,d^4y\;J(x)\,D_F(x-y)\,J(y)\right], \qquad D_F = i\,K^{-1}, \qquad \tilde D_F(k) = \frac{i}{k^2 - m^2 + i\varepsilon}.$$

The two-point function of the free theory is $i$ times the inverse of the kinetic operator. This is the same Feynman propagator derived canonically, and the $i\varepsilon$ is what makes the Gaussian integral converge. The normalization $Z_0[0] \propto (\det K)^{-1/2}$ drops out of every normalized correlator, but it contributes to vacuum energies and one-loop effective actions.

### Fermions and Grassmann integration

Fermion fields anticommute, so their path integral runs over **Grassmann numbers**: $\theta\eta = -\eta\theta$ and $\theta^2 = 0$. Berezin integration is defined by $\int d\theta = 0$ and $\int d\theta\,\theta = 1$. The Gaussian integral then gives a determinant in the numerator instead of the denominator:

$$\int d\bar\theta\,d\theta\;e^{-\bar\theta B\theta} = \det B \qquad \text{(compare } \int dx\,e^{-xBx/2} \propto (\det B)^{-1/2}\text{ for bosons)}.$$

For the Dirac field, $\int\mathcal{D}\bar\psi\,\mathcal{D}\psi\;e^{i\int\bar\psi(i\not\partial - m)\psi} \propto \det(i\not\partial - m)$. This inverted power gives each closed fermion loop its factor of $-1$. It also produces the Faddeev-Popov ghosts below and the cancellation between boson and fermion loops in supersymmetric theories.

## Perturbation Theory

Split $\mathcal{L} = \mathcal{L}_0 + \mathcal{L}_{\text{int}}$. Inside the path integral each field can be replaced by a derivative with respect to the source, so the interaction can be taken outside as a differential operator acting on the solved free theory:

$$Z[J] = \exp\left[i\int d^4x\;\mathcal{L}_{\text{int}}\!\left(\frac{-i\,\delta}{\delta J(x)}\right)\right]Z_0[J].$$

Expanding the exponential in powers of the coupling gives the perturbation series.

### Wick's theorem and contractions

Differentiating the Gaussian $Z_0[J]$ pairs fields in every possible way. This is **Wick's theorem**. In operator language:

$$T\,\phi(x_1)\cdots\phi(x_n) = \;:\!\phi(x_1)\cdots\phi(x_n)\!: + \text{(all terms with one or more contractions)}, \qquad \text{contraction of }\phi(x_i)\text{ and }\phi(x_j) = D_F(x_i - x_j).$$

Normal-ordered terms have zero vacuum expectation value, so only full contractions contribute to vacuum correlators. For example,

$$\langle 0|T\,\phi_1\phi_2\phi_3\phi_4|0\rangle = D_F(x_1-x_2)\,D_F(x_3-x_4) + D_F(x_1-x_3)\,D_F(x_2-x_4) + D_F(x_1-x_4)\,D_F(x_2-x_3).$$

With $n$ fields there are $(n-1)!!$ pairings. Each pairing is a diagram: fields are endpoints and contractions are lines. For fermions every pairing also carries the sign of the permutation needed to bring the contracted fields next to each other.

### Symmetry factors and vacuum bubbles

With the conventional normalization $\mathcal{L}_{\text{int}} = -\tfrac{\lambda}{4!}\phi^4$, the $4!$ cancels the ways of attaching four lines to a vertex, and the $1/n!$ from the exponential cancels the ways of permuting identical vertices. What is left over is the **symmetry factor** $1/S$, where $S$ is the order of the diagram's automorphism group.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 190" role="img" aria-label="Four phi-to-the-fourth diagrams with symmetry factors: tadpole 2, fish 2, sunset 6, figure eight 8">
  <text class="th" x="95" y="24" text-anchor="middle">tadpole</text>
  <text x="95" y="152" text-anchor="middle">S = 2</text>
  <text class="t2" x="95" y="172" text-anchor="middle">mass shift</text>
  <path class="s1" d="M25 120L165 120"/>
  <circle class="s1" cx="95" cy="87" r="33"/>
  <circle class="head" cx="95" cy="120" r="4"/>
  <text class="th" x="275" y="24" text-anchor="middle">fish</text>
  <text x="275" y="152" text-anchor="middle">S = 2</text>
  <text class="t2" x="275" y="172" text-anchor="middle">4-point, one loop</text>
  <path class="s1" d="M240 82L203 42"/>
  <path class="s1" d="M240 82L203 122"/>
  <circle class="head" cx="240" cy="82" r="4"/>
  <path class="s1" d="M310 82L347 42"/>
  <path class="s1" d="M310 82L347 122"/>
  <circle class="head" cx="310" cy="82" r="4"/>
  <ellipse class="s1" cx="275" cy="82" rx="35" ry="26"/>
  <text class="th" x="455" y="24" text-anchor="middle">sunset</text>
  <text x="455" y="152" text-anchor="middle">S = 6</text>
  <text class="t2" x="455" y="172" text-anchor="middle">first momentum dependence</text>
  <path class="s1" d="M380 82L530 82"/>
  <ellipse class="s1" cx="455" cy="82" rx="40" ry="32"/>
  <circle class="head" cx="415" cy="82" r="4"/>
  <circle class="head" cx="495" cy="82" r="4"/>
  <text class="th" x="630" y="24" text-anchor="middle">figure-eight</text>
  <text x="630" y="152" text-anchor="middle">S = 8</text>
  <text class="t2" x="630" y="172" text-anchor="middle">vacuum bubble</text>
  <circle class="s1" cx="604" cy="82" r="26"/><circle class="s1" cx="656" cy="82" r="26"/>
  <circle class="head" cx="630" cy="82" r="4"/>
</svg>
<figcaption>Symmetry factors in $\phi^4$ theory. $S$ counts the relabellings that leave the diagram unchanged: flipping the tadpole's loop (2), swapping the two equal lines of the fish (2), permuting the three lines of the sunset ($3! = 6$), and flipping each loop of the figure-eight and exchanging them ($2\times2\times2 = 8$).</figcaption>
</figure>

Diagrams with pieces disconnected from all external points (**vacuum bubbles**) exponentiate and cancel against $Z[0]$. This is why $W = -i\ln Z$ generates only connected diagrams.

### Two expansions

- **Coupling expansion.** Each vertex brings a power of $g$, $\lambda$ or $e$. For QED the effective expansion parameter is about $\alpha/\pi \approx 2.3\times 10^{-3}$, which is why five-loop QED calculations are meaningful.
- **Loop expansion.** A connected diagram with $I$ internal lines and $V$ vertices has $L = I - V + 1$ independent loop momenta. Restoring $\hbar$, each loop brings one more power of $\hbar$. Trees ($L = 0$) are the classical field theory and loops are quantum corrections. Unlike the coupling expansion, the loop expansion is well defined even when several couplings are present.

Perturbative series in QFT are generally **asymptotic, not convergent**. Dyson's argument for QED is that at $e^2 < 0$ the vacuum would be unstable, so the series has zero radius of convergence, and the number of diagrams grows factorially with order. Terms keep improving the answer only up to roughly order $1/\alpha$. Non-perturbative effects such as instantons and renormalons appear as ambiguities of order $e^{-c/g^2}$. The theory of resurgence studies how these ambiguities are related to the large-order behaviour of the perturbative series.

## From Correlators to Scattering: LSZ Reduction

Experiments measure scattering, not correlation functions. The **Lehmann-Symanzik-Zimmermann (LSZ) reduction formula** connects the two. Fourier transform the correlator in every external point. Near the one-particle poles it behaves as

$$\prod_{i=1}^{n}\int d^4x_i\,e^{ip_i\cdot x_i}\,\langle\Omega|T\,\phi(x_1)\cdots\phi(x_n)|\Omega\rangle \;\sim\; \prod_{i=1}^{n}\frac{i\sqrt{Z}}{p_i^2 - m^2 + i\varepsilon}\;\langle p_{\text{out}}|S|p_{\text{in}}\rangle \qquad (p_i^2 \to m^2),$$

where incoming momenta are taken with the opposite sign, $m$ is the physical (pole) mass, and $Z$ is the residue of the full propagator at that pole. S-matrix elements are therefore the residues of correlators at the external poles. In diagram terms: compute the **amputated** diagrams (external propagators removed), put the external momenta on shell, and multiply by $\sqrt{Z}$ for each external leg. The invariant amplitude $\mathcal{M}$ is defined by removing overall momentum conservation:

$$\langle f|\,S - \mathbb{1}\,|i\rangle = (2\pi)^4\,\delta^4\!\left(\textstyle\sum p_f - \sum p_i\right)\,i\mathcal{M}.$$

## Feynman Diagrams

Once LSZ is in place, the perturbation series for $i\mathcal{M}$ can be written directly from a set of rules, without passing through correlators.

### Feynman rules

For $\phi^4$ theory, $\mathcal{L}_{\text{int}} = -\tfrac{\lambda}{4!}\phi^4$. For QED, $\mathcal{L}_{\text{int}} = -e\bar\psi\gamma^\mu\psi A_\mu$ (Peskin & Schroeder convention, in which $e = -\lvert e\rvert$ is the electron's charge).

| Element | $\phi^4$ theory | QED (Feynman gauge) |
|---------|-----------------|---------------------|
| Vertex | $-i\lambda$ | $-ie\gamma^\mu$ |
| Internal scalar / fermion line | $\dfrac{i}{p^2 - m^2 + i\varepsilon}$ | $\dfrac{i(\not{p} + m)}{p^2 - m^2 + i\varepsilon}$ |
| Internal photon line | none | $\dfrac{-ig_{\mu\nu}}{q^2 + i\varepsilon}$ |
| Each undetermined loop momentum | $\displaystyle\int\frac{d^4k}{(2\pi)^4}$ | $\displaystyle\int\frac{d^4k}{(2\pi)^4}$ |
| Closed fermion loop | none | factor $-1$ and a Dirac trace |
| Symmetry factor | $1/S$ | usually 1 |

Momentum is conserved at each vertex. External lines carry wavefunction factors:

| External particle | Incoming | Outgoing |
|-------------------|----------|----------|
| Scalar | 1 | 1 |
| Fermion ($e^-$) | $u^s(p)$ | $\bar u^s(p)$ |
| Antifermion ($e^+$) | $\bar v^s(p)$ | $v^s(p)$ |
| Photon | $\epsilon_\mu(p)$ | $\epsilon^\ast_\mu(p)$ |

Fermion lines are read against the arrow, from the outgoing end back to the incoming end, which produces spinor chains such as $\bar u(p')\gamma^\mu u(p)$. Internal lines are **virtual**: they are off shell ($p^2 \ne m^2$), with momentum fixed by conservation at tree level and integrated over in loops. Diagrams that differ by exchanging identical external fermions carry a relative minus sign. Gauge bosons of a non-abelian theory add three- and four-gluon vertices and ghost lines; see [non-abelian gauge theory](gauge-and-standard-model.html#non-abelian-gauge-theory-yang-mills).

### From amplitude to observable

For $2 \to n$ scattering and for the decay of a particle of mass $M$:

$$d\sigma = \frac{\overline{\lvert\mathcal{M}\rvert^2}}{4\sqrt{(p_1\cdot p_2)^2 - m_1^2m_2^2}}\;d\Pi_n, \qquad d\Gamma = \frac{\overline{\lvert\mathcal{M}\rvert^2}}{2M}\;d\Pi_n, \qquad d\Pi_n = \prod_{f}\frac{d^3p_f}{(2\pi)^3\,2E_f}\;(2\pi)^4\,\delta^4\!\left(P - \textstyle\sum_f p_f\right).$$

The overline means averaged over initial spins and summed over final spins. For $2 \to 2$ scattering in the centre-of-mass frame this reduces to

$$\frac{d\sigma}{d\Omega}\bigg|_{\text{CM}} = \frac{1}{64\pi^2 s}\,\frac{\lvert\mathbf{p}_f\rvert}{\lvert\mathbf{p}_i\rvert}\,\overline{\lvert\mathcal{M}\rvert^2},$$

with Mandelstam invariants $s = (p_1+p_2)^2$, $t = (p_1-p_3)^2$, $u = (p_1-p_4)^2$, which satisfy $s + t + u = \sum m_i^2$.

## A Worked Amplitude

Consider electron-muon scattering $e^-(p_1)\,\mu^-(p_2) \to e^-(p_3)\,\mu^-(p_4)$ at tree level in QED. The particles are distinct, so there is a single diagram: one photon exchanged in the $t$-channel.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 320" role="img" aria-label="Left: Feynman diagram of electron-muon scattering by one-photon exchange. Right: angular distributions, scattering diverging in the forward direction and annihilation symmetric">
  <path class="s1" d="M40 55L170 95"/>
  <path class="f1" d="M118.2 79.1L104.9 79.4L107.4 71.3Z"/>
  <path class="s1" d="M170 95L300 55"/>
  <path class="f1" d="M248.2 70.9L237.4 78.7L234.9 70.6Z"/>
  <path class="s3" d="M40 265L170 225"/>
  <path class="f3" d="M118.2 240.9L107.4 248.7L104.9 240.6Z"/>
  <path class="s3" d="M170 225L300 265"/>
  <path class="f3" d="M248.2 249.1L234.9 249.4L237.4 241.3Z"/>
  <path class="s2" d="M170 95L167.1 96.4L165.2 97.9L165.2 99.3L167.1 100.8L170 102.2L172.9 103.7L174.8 105.1L174.8 106.6L172.9 108L170 109.4L167.1 110.9L165.2 112.3L165.2 113.8L167.1 115.2L170 116.7L172.9 118.1L174.8 119.6L174.8 121L172.9 122.4L170 123.9L167.1 125.3L165.2 126.8L165.2 128.2L167.1 129.7L170 131.1L172.9 132.6L174.8 134L174.8 135.4L172.9 136.9L170 138.3L167.1 139.8L165.2 141.2L165.2 142.7L167.1 144.1L170 145.6L172.9 147L174.8 148.4L174.8 149.9L172.9 151.3L170 152.8L167.1 154.2L165.2 155.7L165.2 157.1L167.1 158.6L170 160L172.9 161.4L174.8 162.9L174.8 164.3L172.9 165.8L170 167.2L167.1 168.7L165.2 170.1L165.2 171.6L167.1 173L170 174.4L172.9 175.9L174.8 177.3L174.8 178.8L172.9 180.2L170 181.7L167.1 183.1L165.2 184.6L165.2 186L167.1 187.4L170 188.9L172.9 190.3L174.8 191.8L174.8 193.2L172.9 194.7L170 196.1L167.1 197.6L165.2 199L165.2 200.4L167.1 201.9L170 203.3L172.9 204.8L174.8 206.2L174.8 207.7L172.9 209.1L170 210.6L167.1 212L165.2 213.4L165.2 214.9L167.1 216.3L170 217.8L172.9 219.2L174.8 220.7L174.8 222.1L172.9 223.6L170 225"/>
  <circle class="head" cx="170" cy="95" r="4"/>
  <circle class="head" cx="170" cy="225" r="4"/>
  <text class="ti" x="30" y="40">e⁻(p₁)</text>
  <text class="ti" x="310" y="40" text-anchor="end">e⁻(p₃)</text>
  <text class="ti" x="30" y="292">μ⁻(p₂)</text>
  <text class="ti" x="310" y="292" text-anchor="end">μ⁻(p₄)</text>
  <text x="170" y="78" text-anchor="middle">−ieγ<tspan dy="-5" font-size="12">μ</tspan></text>
  <text x="170" y="250" text-anchor="middle">−ieγ<tspan dy="-5" font-size="12">ν</tspan></text>
  <text x="188" y="150">−i g<tspan dy="4" font-size="12">μν</tspan><tspan dy="-4"> / q²</tspan></text>
  <text class="t2" x="188" y="174">q = p₁ − p₃</text>
  <path class="grid" d="M410 235.6L700 235.6"/>
  <text class="t2" x="403" y="239.6" text-anchor="end">1</text>
  <path class="grid" d="M410 179.3L700 179.3"/>
  <text class="t2" x="403" y="183.3" text-anchor="end">10</text>
  <path class="grid" d="M410 123.1L700 123.1"/>
  <text class="t2" x="403" y="127.1" text-anchor="end">100</text>
  <path class="grid" d="M410 66.8L700 66.8"/>
  <text class="t2" x="403" y="70.8" text-anchor="end">1000</text>
  <path class="grid" d="M410 265L410 40"/>
  <text class="t2" x="410" y="282" text-anchor="middle">−1</text>
  <path class="grid" d="M482.5 265L482.5 40"/>
  <text class="t2" x="482.5" y="282" text-anchor="middle">−0.5</text>
  <path class="grid" d="M555 265L555 40"/>
  <text class="t2" x="555" y="282" text-anchor="middle">0</text>
  <path class="grid" d="M627.5 265L627.5 40"/>
  <text class="t2" x="627.5" y="282" text-anchor="middle">0.5</text>
  <path class="grid" d="M700 265L700 40"/>
  <text class="t2" x="700" y="282" text-anchor="middle">1</text>
  <path class="axis" d="M410 40L410 265L700 265"/>
  <path class="s1" d="M410 235.6L411 235.4L411.9 235.3L412.9 235.1L413.9 234.9L414.8 234.8L415.8 234.6L416.8 234.4L417.7 234.3L418.7 234.1L419.7 233.9L420.6 233.7L421.6 233.6L422.6 233.4L423.5 233.2L424.5 233L425.5 232.8L426.4 232.7L427.4 232.5L428.4 232.3L429.3 232.1L430.3 231.9L431.3 231.7L432.2 231.5L433.2 231.4L434.2 231.2L435.1 231L436.1 230.8L437.1 230.6L438 230.4L439 230.2L440 230L440.9 229.8L441.9 229.6L442.9 229.4L443.8 229.2L444.8 229L445.8 228.8L446.7 228.6L447.7 228.4L448.7 228.2L449.6 228L450.6 227.7L451.6 227.5L452.5 227.3L453.5 227.1L454.5 226.9L455.4 226.7L456.4 226.5L457.4 226.2L458.3 226L459.3 225.8L460.3 225.6L461.2 225.3L462.2 225.1L463.2 224.9L464.1 224.7L465.1 224.4L466.1 224.2L467 224L468 223.7L469 223.5L469.9 223.3L470.9 223L471.9 222.8L472.8 222.5L473.8 222.3L474.8 222.1L475.7 221.8L476.7 221.6L477.7 221.3L478.6 221.1L479.6 220.8L480.6 220.6L481.5 220.3L482.5 220.1L483.5 219.8L484.4 219.5L485.4 219.3L486.4 219L487.3 218.8L488.3 218.5L489.3 218.2L490.2 218L491.2 217.7L492.2 217.4L493.1 217.2L494.1 216.9L495.1 216.6L496 216.3L497 216.1L498 215.8L498.9 215.5L499.9 215.2L500.9 214.9L501.8 214.6L502.8 214.4L503.8 214.1L504.7 213.8L505.7 213.5L506.7 213.2L507.6 212.9L508.6 212.6L509.6 212.3L510.5 212L511.5 211.7L512.5 211.4L513.4 211.1L514.4 210.8L515.4 210.5L516.3 210.2L517.3 209.9L518.3 209.6L519.2 209.3L520.2 208.9L521.2 208.6L522.1 208.3L523.1 208L524.1 207.7L525 207.3L526 207L527 206.7L527.9 206.3L528.9 206L529.9 205.7L530.8 205.3L531.8 205L532.8 204.7L533.7 204.3L534.7 204L535.7 203.6L536.6 203.3L537.6 202.9L538.6 202.6L539.5 202.2L540.5 201.9L541.5 201.5L542.4 201.2L543.4 200.8L544.4 200.4L545.3 200.1L546.3 199.7L547.3 199.3L548.2 198.9L549.2 198.6L550.2 198.2L551.1 197.8L552.1 197.4L553.1 197L554 196.7L555 196.3L556 195.9L556.9 195.5L557.9 195.1L558.9 194.7L559.8 194.3L560.8 193.9L561.8 193.5L562.7 193.1L563.7 192.7L564.7 192.2L565.6 191.8L566.6 191.4L567.6 191L568.5 190.5L569.5 190.1L570.5 189.7L571.4 189.3L572.4 188.8L573.4 188.4L574.3 187.9L575.3 187.5L576.3 187L577.2 186.6L578.2 186.1L579.2 185.7L580.1 185.2L581.1 184.7L582.1 184.3L583 183.8L584 183.3L585 182.8L585.9 182.3L586.9 181.9L587.9 181.4L588.8 180.9L589.8 180.4L590.8 179.9L591.7 179.4L592.7 178.8L593.7 178.3L594.6 177.8L595.6 177.3L596.6 176.8L597.5 176.2L598.5 175.7L599.5 175.1L600.4 174.6L601.4 174L602.4 173.5L603.3 172.9L604.3 172.4L605.3 171.8L606.2 171.2L607.2 170.6L608.2 170L609.1 169.5L610.1 168.9L611.1 168.2L612 167.6L613 167L614 166.4L614.9 165.8L615.9 165.1L616.9 164.5L617.8 163.8L618.8 163.2L619.8 162.5L620.7 161.9L621.7 161.2L622.7 160.5L623.6 159.8L624.6 159.1L625.6 158.4L626.5 157.7L627.5 157L628.5 156.2L629.4 155.5L630.4 154.7L631.4 154L632.3 153.2L633.3 152.4L634.3 151.6L635.2 150.8L636.2 150L637.2 149.2L638.1 148.3L639.1 147.5L640.1 146.6L641 145.8L642 144.9L643 144L643.9 143.1L644.9 142.1L645.9 141.2L646.8 140.2L647.8 139.2L648.8 138.3L649.7 137.2L650.7 136.2L651.7 135.2L652.6 134.1L653.6 133L654.6 131.9L655.5 130.8L656.5 129.6L657.5 128.4L658.4 127.2L659.4 126L660.4 124.7L661.3 123.5L662.3 122.1L663.3 120.8L664.2 119.4L665.2 118L666.2 116.5L667.1 115L668.1 113.5L669.1 111.9L670 110.3L671 108.6L672 106.9L672.9 105.1L673.9 103.2L674.9 101.3L675.8 99.3L676.8 97.2L677.8 95L678.7 92.8L679.7 90.4L680.7 88L681.6 85.4L682.6 82.7L683.6 79.8L684.5 76.7L685.5 73.5L686.5 70.1L687.4 66.4L688.4 62.4L689.4 58L690.3 53.3L691.3 48.1L692.3 42.2"/>
  <path class="s2" d="M410 235.6L412.4 236L414.8 236.4L417.2 236.8L419.7 237.2L422.1 237.6L424.5 238L426.9 238.4L429.3 238.8L431.8 239.2L434.2 239.6L436.6 240L439 240.4L441.4 240.8L443.8 241.2L446.2 241.6L448.7 242L451.1 242.4L453.5 242.8L455.9 243.2L458.3 243.5L460.8 243.9L463.2 244.3L465.6 244.6L468 245L470.4 245.4L472.8 245.7L475.2 246.1L477.7 246.4L480.1 246.7L482.5 247.1L484.9 247.4L487.3 247.7L489.8 248L492.2 248.3L494.6 248.6L497 248.9L499.4 249.2L501.8 249.4L504.2 249.7L506.7 249.9L509.1 250.2L511.5 250.4L513.9 250.6L516.3 250.8L518.8 251L521.2 251.2L523.6 251.4L526 251.6L528.4 251.7L530.8 251.9L533.2 252L535.7 252.1L538.1 252.2L540.5 252.3L542.9 252.4L545.3 252.4L547.8 252.5L550.2 252.5L552.6 252.5L555 252.5L557.4 252.5L559.8 252.5L562.2 252.5L564.7 252.4L567.1 252.4L569.5 252.3L571.9 252.2L574.3 252.1L576.8 252L579.2 251.9L581.6 251.7L584 251.6L586.4 251.4L588.8 251.2L591.2 251L593.7 250.8L596.1 250.6L598.5 250.4L600.9 250.2L603.3 249.9L605.8 249.7L608.2 249.4L610.6 249.2L613 248.9L615.4 248.6L617.8 248.3L620.2 248L622.7 247.7L625.1 247.4L627.5 247.1L629.9 246.7L632.3 246.4L634.8 246.1L637.2 245.7L639.6 245.4L642 245L644.4 244.6L646.8 244.3L649.2 243.9L651.7 243.5L654.1 243.2L656.5 242.8L658.9 242.4L661.3 242L663.8 241.6L666.2 241.2L668.6 240.8L671 240.4L673.4 240L675.8 239.6L678.2 239.2L680.7 238.8L683.1 238.4L685.5 238L687.9 237.6L690.3 237.2L692.8 236.8L695.2 236.4L697.6 236L700 235.6"/>
  <text x="552.1" y="177" text-anchor="end">e⁻μ⁻ → e⁻μ⁻</text>
  <text x="555" y="242.5" text-anchor="middle">e⁺e⁻ → μ⁺μ⁻</text>
  <text class="t2" x="555" y="302" text-anchor="middle">cos θ (centre-of-mass angle)</text>
  <text class="t2" x="372" y="28">dσ/dΩ in units of α²/2s</text>
</svg>
<figcaption>Left: the single tree diagram for $e^-\mu^-\to e^-\mu^-$, time running left to right. Right: the massless-limit result. The same function of $s$, $t$ and $u$, with $s$ and $t$ exchanged, gives annihilation to muon pairs: a forward peak becomes the gentle $1+\cos^2\theta$.</figcaption>
</figure>

**Assemble the amplitude.** Read each fermion line backwards along the arrow and connect the two lines with the photon propagator:

$$i\mathcal{M} = \left[\bar u(p_3)(-ie\gamma^\mu)u(p_1)\right]\frac{-ig_{\mu\nu}}{q^2}\left[\bar u(p_4)(-ie\gamma^\nu)u(p_2)\right] \quad\Longrightarrow\quad \mathcal{M} = \frac{e^2}{t}\left[\bar u(p_3)\gamma^\mu u(p_1)\right]\left[\bar u(p_4)\gamma_\mu u(p_2)\right],$$

with $t = q^2 = (p_1 - p_3)^2$.

**Square and sum over spins.** Using $\sum_s u\bar u = \not{p} + m$, each spinor chain becomes a trace. Including the factor $\tfrac14$ for averaging over initial spins:

$$\overline{\lvert\mathcal{M}\rvert^2} = \frac{e^4}{4t^2}\,\mathrm{Tr}\left[(\not{p}_3 + m_e)\gamma^\mu(\not{p}_1 + m_e)\gamma^\nu\right]\mathrm{Tr}\left[(\not{p}_4 + m_\mu)\gamma_\mu(\not{p}_2 + m_\mu)\gamma_\nu\right].$$

**Evaluate the traces.** Use $\mathrm{Tr}[\gamma^\mu\gamma^\nu] = 4g^{\mu\nu}$, $\mathrm{Tr}[\gamma^\mu\gamma^\nu\gamma^\rho\gamma^\sigma] = 4(g^{\mu\nu}g^{\rho\sigma} - g^{\mu\rho}g^{\nu\sigma} + g^{\mu\sigma}g^{\nu\rho})$, and the fact that the trace of an odd number of gamma matrices vanishes. In the high-energy limit $m_e, m_\mu \to 0$:

$$\overline{\lvert\mathcal{M}\rvert^2} = \frac{2e^4\left(s^2 + u^2\right)}{t^2}.$$

**Cross section.** Substituting into the centre-of-mass formula with $\lvert\mathbf{p}_f\rvert = \lvert\mathbf{p}_i\rvert$ and $e^2 = 4\pi\alpha$:

$$\frac{d\sigma}{d\Omega} = \frac{\alpha^2}{2s}\,\frac{s^2 + u^2}{t^2}, \qquad t = -\frac{s}{2}(1 - \cos\theta), \quad u = -\frac{s}{2}(1 + \cos\theta).$$

The $1/t^2$ factor makes the cross section peak strongly in the forward direction ($\theta \to 0$). This is the Rutherford singularity of long-range photon exchange. Crossing symmetry relates this result to others: exchanging $s \leftrightarrow t$ gives $e^+e^- \to \mu^+\mu^-$, with $\overline{\lvert\mathcal{M}\rvert^2} = 2e^4(t^2 + u^2)/s^2$. Integrating that over angles gives the total cross-section $\sigma = 4\pi\alpha^2/3s$. Two other cases need a second diagram with a relative minus sign: Møller scattering ($e^-e^-\to e^-e^-$), where the final electrons are identical, and Bhabha scattering ($e^+e^-\to e^+e^-$), where exchange and annihilation both contribute.

## Loop Calculations

Beyond tree level, diagrams contain closed loops whose momenta are integrated over. Loops carry the genuine quantum corrections, including the anomalous magnetic moments, the Lamb shift and the running of couplings. They also carry the ultraviolet divergences handled on the [renormalization page](renormalization.html), which works through the one-loop QED self-energy, vertex and vacuum-polarization diagrams.

### Standard one-loop techniques

- **Feynman parameters** combine the propagator denominators into a single quadratic form:

  $$\frac{1}{A_1\cdots A_n} = (n-1)!\int_0^1 dx_1\cdots dx_n\;\frac{\delta\!\left(1 - \sum_i x_i\right)}{\left(x_1A_1 + \cdots + x_nA_n\right)^n}.$$

  A shift of the loop momentum then completes the square, leaving integrands of the form $1/(\ell^2 - \Delta)^n$.
- **Wick rotation** $\ell^0 = i\ell_E^0$ turns Minkowski integrals into Euclidean ones, $\int d^4\ell \to i\int d^4\ell_E$.
- **Dimensional regularization** evaluates the integral in $d = 4 - \epsilon$ dimensions. Divergences appear as poles in $1/\epsilon$, and Lorentz and gauge invariance are preserved.
- **Passarino-Veltman reduction** rewrites one-loop tensor integrals in terms of a handful of scalar integrals: the tadpole $A_0$, bubble $B_0$, triangle $C_0$ and box $D_0$. Any one-loop amplitude is then a linear combination of these with rational coefficients.
- **Unitarity methods** build loop amplitudes from products of on-shell tree amplitudes, using the discontinuities fixed by the optical theorem. The [modern amplitudes program](qft-frontiers.html#the-modern-amplitudes-program) extends this approach.

### Multi-loop technology

High-precision predictions need two to five loops. Standard practice for these is:

1. **Integration-by-parts (IBP) identities**, $\int d^d\ell\;\partial_\mu\!\left[v^\mu f(\ell)\right] = 0$, reduce thousands of integrals to a small basis of **master integrals** using the Laporta algorithm.
2. The master integrals are computed with **differential equations** in the kinematic variables, often in a canonical "$\epsilon$-form" whose solutions are multiple polylogarithms. Elliptic and more complicated function classes appear in massive and higher-loop cases. **Sector decomposition** is used for numerical evaluation.
3. Everything is automated. Commonly used tools include FeynArts and FeynCalc for diagram generation and Dirac algebra, FORM for large symbolic manipulation, Kira, FIRE and LiteRed for IBP reduction, pySecDec and AMFlow for numerical master integrals, and MadGraph5_aMC@NLO for automated next-to-leading-order collider predictions.

Representative results include the four- and five-loop QED contributions to the electron $g-2$ (the five-loop term alone involves 12,672 diagrams), N3LO QCD corrections to Higgs production at the LHC, and the five-loop QCD beta function.

## Functional Identities

The path integral also gives exact, all-orders relations that do not depend on the perturbative expansion.

### Schwinger-Dyson equations

The integral of a total functional derivative vanishes. Applying this to $\delta/\delta\phi(x)$ acting on $e^{iS}\phi(x_1)\cdots\phi(x_n)$ gives the quantum equations of motion:

$$\left\langle\frac{\delta S}{\delta\phi(x)}\,\phi(x_1)\cdots\phi(x_n)\right\rangle = i\sum_{j=1}^{n}\delta^4(x - x_j)\,\left\langle\phi(x_1)\cdots\widehat{\phi(x_j)}\cdots\phi(x_n)\right\rangle,$$

where the hat marks an omitted field. The classical equation of motion $\delta S/\delta\phi = 0$ holds inside correlators except at **contact terms**. The equations form an infinite coupled hierarchy linking $n$-point functions to higher ones. Truncations of this hierarchy are a standard non-perturbative approach to QCD bound states.

### Ward-Takahashi identities

If the action has a symmetry, the same argument applied to a change of variables along that symmetry gives **Ward-Takahashi identities**, the quantum form of Noether's theorem. In QED, current conservation relates the full electron-photon vertex $\Gamma^\mu$ to the full electron propagator $S(p) = [\not{p} - m - \Sigma(p)]^{-1}$ (factors of $i$ stripped):

$$q_\mu\,\Gamma^\mu(p + q,\,p) = S^{-1}(p + q) - S^{-1}(p).$$

At tree level both sides equal $\not{q}$. To all orders the identity implies $Z_1 = Z_2$ (vertex and wavefunction renormalization are equal). As a result charge renormalization comes only from vacuum polarization and is the same for every charged species. The identity also keeps the photon massless, because the vacuum polarization has the transverse form $\Pi^{\mu\nu} = (q^2g^{\mu\nu} - q^\mu q^\nu)\,\Pi(q^2)$. A related identity for amplitudes, $q_\mu\mathcal{M}^\mu = 0$ for an external photon, is what allows unphysical polarizations to be dropped.

## Gauge Fixing, Ghosts and BRST

A gauge-field path integral naively diverges, because it integrates over infinitely many gauge-equivalent copies of each configuration. The **Faddeev-Popov** procedure inserts $1 = \int\mathcal{D}\alpha\;\delta(G[A^\alpha])\,\det(\delta G/\delta\alpha)$, factors out the (infinite) volume of the gauge group, and writes the determinant as a Gaussian integral over anticommuting scalar **ghost** fields $c$, $\bar c$. For Yang-Mills theory with the covariant gauge $G = \partial^\mu A^a_\mu$:

$$\mathcal{L} = -\frac{1}{4}F^a_{\mu\nu}F^{a\mu\nu} - \frac{1}{2\xi}\left(\partial^\mu A^a_\mu\right)^2 + \bar c^a\left(-\partial^\mu D^{ab}_\mu\right)c^b.$$

Ghosts violate spin-statistics. They are not physical particles, and they appear only in loops, where they cancel the unphysical polarizations of the gauge field. In QED the ghosts do not couple to the photon and can be dropped.

The gauge-fixed Lagrangian is no longer gauge invariant. It is invariant under a residual global fermionic symmetry, **BRST symmetry**, generated by a nilpotent charge $Q_B$ with $Q_B^2 = 0$. Physical states are the cohomology of $Q_B$ (states annihilated by $Q_B$, modulo those of the form $Q_B\lvert\chi\rangle$). This definition guarantees that unphysical modes decouple, that the S-matrix is unitary on the physical subspace, and that physical results are independent of $\xi$. BRST is the standard framework for quantizing gauge theories, and its generalization, the Batalin-Vilkovisky formalism, covers more complicated gauge structures such as those in string field theory and supergravity.

## Effective Field Theory in Practice

Effective field theory (EFT) is how QFT is used when the full theory is unknown or too hard to solve. The conceptual basis, Wilson's renormalization group and why low-energy physics looks renormalizable, is developed on the [renormalization page](renormalization.html#effective-field-theory-the-modern-viewpoint). This section covers the practical steps.

For processes at energy $E$ well below a heavy scale $\Lambda$, write the most general local Lagrangian for the light fields consistent with the symmetries and organize it by operator dimension $d_i$:

$$\mathcal{L}_{\text{eff}} = \mathcal{L}_{d \le 4} + \sum_{i}\frac{c_i}{\Lambda^{d_i - 4}}\,\mathcal{O}_i.$$

Each operator contributes at relative order $(E/\Lambda)^{d_i - 4}$, so a fixed accuracy needs only finitely many **Wilson coefficients** $c_i$. A typical calculation has three steps:

```mermaid
graph LR
    FULL["Full theory at scale Lambda"] -->|"match: equate amplitudes at mu ~ Lambda"| C["Wilson coefficients c_i(Lambda)"]
    C -->|"run: RG equations resum ln(Lambda/E)"| CE["c_i(E)"]
    CE -->|"compute in the EFT"| OBS["Low-energy observable, error ~ (E/Lambda)^n"]
```

**Worked matching: Fermi theory.** The charged-current amplitude for muon decay has two $W$ vertices $\frac{-ig}{\sqrt{2}}\gamma^\mu P_L$ connected by a $W$ propagator. For momentum transfer $q^2 \ll m_W^2$ the propagator can be expanded:

$$\frac{-i\,g_{\mu\nu}}{q^2 - m_W^2} = \frac{i\,g_{\mu\nu}}{m_W^2}\left(1 + \frac{q^2}{m_W^2} + \cdots\right) \quad\Longrightarrow\quad \frac{G_F}{\sqrt{2}} = \frac{g^2}{8m_W^2}.$$

The leading term is a four-fermion contact interaction with $G_F \approx 1.16638\times 10^{-5}\ \text{GeV}^{-2}$. The $q^2/m_W^2$ terms are dimension-8 corrections. Fermi's non-renormalizable coupling had negative mass dimension, and that pointed to the scale of the new physics: $m_W \approx 80$ GeV.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Muon decay through a W boson becomes a four-fermion contact vertex; the plot compares the exact propagator factor with one, two and three terms of the expansion in q squared over m W squared">
  <path class="s1" d="M15 60L85 95"/>
  <path class="f1" d="M59.8 82.4L46.6 80.5L50.4 73Z"/>
  <path class="s1" d="M85 95L155 45"/>
  <path class="f1" d="M129.2 63.4L121.4 74.2L116.5 67.4Z"/>
  <path class="s2" d="M85 95L83 97.5L81.9 99.5L82.5 100.6L84.7 101L87.9 100.8L91.1 100.7L93.3 101L93.9 102.2L92.9 104.2L90.8 106.7L88.8 109.1L87.7 111.1L88.3 112.3L90.5 112.6L93.8 112.5L97 112.4L99.2 112.7L99.8 113.9L98.7 115.9L96.7 118.3L94.6 120.8L93.6 122.8L94.2 124L96.4 124.3L99.6 124.2L102.8 124L105 124.4L105.6 125.5L104.5 127.5L102.5 130L100.5 132.5L99.4 134.5L100 135.6L102.2 136L105.4 135.8L108.6 135.7L110.8 136L111.4 137.2L110.4 139.2L108.3 141.7L106.3 144.1L105.2 146.1L105.8 147.3L108 147.6L111.3 147.5L114.5 147.4L116.7 147.7L117.3 148.9L116.2 150.9L114.2 153.3L112.1 155.8L111.1 157.8L111.7 159L113.9 159.3L117.1 159.2L120.3 159L122.5 159.4L123.1 160.5L122 162.5L120 165"/>
  <path class="s3" d="M120 165L185 125"/>
  <path class="f3" d="M161.7 139.3L153.2 149.5L148.8 142.4Z"/>
  <path class="s3" d="M185 215L120 165"/>
  <path class="f3" d="M143.7 183.2L156.2 187.6L151.1 194.2Z"/>
  <circle class="head" cx="85" cy="95" r="4"/>
  <circle class="head" cx="120" cy="165" r="4"/>
  <text class="ti" x="12" y="50">μ⁻</text>
  <text class="ti" x="160" y="42">ν<tspan dy="4" font-size="12">μ</tspan></text>
  <text class="ti" x="92" y="140" text-anchor="end">W⁻</text>
  <text class="ti" x="190" y="126">e⁻</text>
  <text class="ti" x="190" y="226">ν̄<tspan dy="4" font-size="12">e</tspan></text>
  <path class="edge" d="M212 130L245 130"/>
  <path class="head" d="M251 130L240.2 133.6L240.2 126.4Z"/>
  <text class="t2" x="231" y="116" text-anchor="middle">q² ≪ m²</text>
  <path class="s1" d="M258 85L318 130"/>
  <path class="f1" d="M296.6 114L284 109.7L289 103Z"/>
  <path class="s1" d="M318 130L372 80"/>
  <path class="f1" d="M352.8 97.7L346.4 109.4L340.7 103.2Z"/>
  <path class="s3" d="M318 130L385 130"/>
  <path class="f3" d="M361.9 130L349.2 134.2L349.2 125.8Z"/>
  <path class="s3" d="M372 185L318 130"/>
  <path class="f3" d="M337.4 149.8L349.2 155.8L343.2 161.7Z"/>
  <circle class="fa" cx="318" cy="130" r="7"/>
  <text x="316" y="210" text-anchor="middle">G<tspan dy="4" font-size="12">F</tspan><tspan dy="-4">/√2 = g²/8m²</tspan></text>
  <text class="th" x="100" y="262" text-anchor="middle">full theory</text>
  <text class="th" x="320" y="262" text-anchor="middle">effective theory</text>
  <path class="grid" d="M440 245L705 245"/>
  <text class="t2" x="433" y="249" text-anchor="end">1</text>
  <path class="grid" d="M440 203.2L705 203.2"/>
  <text class="t2" x="433" y="207.2" text-anchor="end">2</text>
  <path class="grid" d="M440 161.4L705 161.4"/>
  <text class="t2" x="433" y="165.4" text-anchor="end">3</text>
  <path class="grid" d="M440 119.6L705 119.6"/>
  <text class="t2" x="433" y="123.6" text-anchor="end">4</text>
  <path class="grid" d="M440 77.8L705 77.8"/>
  <text class="t2" x="433" y="81.8" text-anchor="end">5</text>
  <path class="grid" d="M440 36L705 36"/>
  <text class="t2" x="433" y="40" text-anchor="end">6</text>
  <path class="grid" d="M440 245L440 36"/>
  <text class="t2" x="440" y="262" text-anchor="middle">0</text>
  <path class="grid" d="M506.2 245L506.2 36"/>
  <text class="t2" x="506.2" y="262" text-anchor="middle">0.25</text>
  <path class="grid" d="M572.5 245L572.5 36"/>
  <text class="t2" x="572.5" y="262" text-anchor="middle">0.5</text>
  <path class="grid" d="M638.8 245L638.8 36"/>
  <text class="t2" x="638.8" y="262" text-anchor="middle">0.75</text>
  <path class="grid" d="M705 245L705 36"/>
  <text class="t2" x="705" y="262" text-anchor="middle">1</text>
  <path class="axis" d="M440 36L440 245L705 245"/>
  <path class="s1" d="M440 245L440.9 244.9L441.8 244.7L442.6 244.6L443.5 244.4L444.4 244.3L445.3 244.1L446.2 244L447.1 243.9L447.9 243.7L448.8 243.6L449.7 243.4L450.6 243.3L451.5 243.1L452.4 243L453.2 242.8L454.1 242.6L455 242.5L455.9 242.3L456.8 242.2L457.7 242L458.6 241.9L459.4 241.7L460.3 241.5L461.2 241.4L462.1 241.2L463 241L463.9 240.9L464.7 240.7L465.6 240.5L466.5 240.4L467.4 240.2L468.3 240L469.1 239.8L470 239.7L470.9 239.5L471.8 239.3L472.7 239.1L473.6 238.9L474.4 238.8L475.3 238.6L476.2 238.4L477.1 238.2L478 238L478.9 237.8L479.8 237.6L480.6 237.4L481.5 237.2L482.4 237L483.3 236.8L484.2 236.6L485.1 236.4L485.9 236.2L486.8 236L487.7 235.8L488.6 235.6L489.5 235.4L490.4 235.2L491.2 235L492.1 234.8L493 234.6L493.9 234.3L494.8 234.1L495.6 233.9L496.5 233.7L497.4 233.4L498.3 233.2L499.2 233L500.1 232.7L500.9 232.5L501.8 232.3L502.7 232L503.6 231.8L504.5 231.6L505.4 231.3L506.2 231.1L507.1 230.8L508 230.6L508.9 230.3L509.8 230.1L510.7 229.8L511.6 229.5L512.4 229.3L513.3 229L514.2 228.7L515.1 228.5L516 228.2L516.9 227.9L517.7 227.6L518.6 227.4L519.5 227.1L520.4 226.8L521.3 226.5L522.1 226.2L523 225.9L523.9 225.6L524.8 225.3L525.7 225L526.6 224.7L527.5 224.4L528.3 224.1L529.2 223.8L530.1 223.5L531 223.1L531.9 222.8L532.8 222.5L533.6 222.2L534.5 221.8L535.4 221.5L536.3 221.1L537.2 220.8L538 220.5L538.9 220.1L539.8 219.7L540.7 219.4L541.6 219L542.5 218.6L543.4 218.3L544.2 217.9L545.1 217.5L546 217.1L546.9 216.7L547.8 216.4L548.6 216L549.5 215.6L550.4 215.1L551.3 214.7L552.2 214.3L553.1 213.9L554 213.5L554.8 213L555.7 212.6L556.6 212.2L557.5 211.7L558.4 211.3L559.2 210.8L560.1 210.3L561 209.9L561.9 209.4L562.8 208.9L563.7 208.4L564.5 207.9L565.4 207.4L566.3 206.9L567.2 206.4L568.1 205.9L569 205.4L569.9 204.8L570.7 204.3L571.6 203.8L572.5 203.2L573.4 202.6L574.3 202.1L575.1 201.5L576 200.9L576.9 200.3L577.8 199.7L578.7 199.1L579.6 198.5L580.5 197.9L581.3 197.2L582.2 196.6L583.1 195.9L584 195.3L584.9 194.6L585.8 193.9L586.6 193.2L587.5 192.5L588.4 191.8L589.3 191.1L590.2 190.3L591 189.6L591.9 188.8L592.8 188.1L593.7 187.3L594.6 186.5L595.5 185.7L596.4 184.8L597.2 184L598.1 183.2L599 182.3L599.9 181.4L600.8 180.5L601.6 179.6L602.5 178.7L603.4 177.8L604.3 176.8L605.2 175.8L606.1 174.8L607 173.8L607.8 172.8L608.7 171.8L609.6 170.7L610.5 169.6L611.4 168.5L612.2 167.4L613.1 166.2L614 165.1L614.9 163.9L615.8 162.6L616.7 161.4L617.5 160.1L618.4 158.8L619.3 157.5L620.2 156.2L621.1 154.8L622 153.4L622.9 152L623.7 150.5L624.6 149L625.5 147.5L626.4 145.9L627.3 144.3L628.1 142.7L629 141L629.9 139.3L630.8 137.5L631.7 135.7L632.6 133.9L633.5 132L634.3 130.1L635.2 128.1L636.1 126L637 123.9L637.9 121.8L638.8 119.6L639.6 117.3L640.5 115L641.4 112.6L642.3 110.2L643.2 107.7L644 105.1L644.9 102.4L645.8 99.6L646.7 96.8L647.6 93.9L648.5 90.9L649.4 87.8L650.2 84.5L651.1 81.2L652 77.8L652.9 74.3L653.8 70.6L654.6 66.8L655.5 62.9L656.4 58.8L657.3 54.6L658.2 50.2L659.1 45.6L660 40.9"/>
  <path class="s2" d="M440 245L442.2 245L444.4 245L446.6 245L448.8 245L451 245L453.2 245L455.5 245L457.7 245L459.9 245L462.1 245L464.3 245L466.5 245L468.7 245L470.9 245L473.1 245L475.3 245L477.5 245L479.8 245L482 245L484.2 245L486.4 245L488.6 245L490.8 245L493 245L495.2 245L497.4 245L499.6 245L501.8 245L504 245L506.2 245L508.5 245L510.7 245L512.9 245L515.1 245L517.3 245L519.5 245L521.7 245L523.9 245L526.1 245L528.3 245L530.5 245L532.8 245L535 245L537.2 245L539.4 245L541.6 245L543.8 245L546 245L548.2 245L550.4 245L552.6 245L554.8 245L557 245L559.2 245L561.5 245L563.7 245L565.9 245L568.1 245L570.3 245L572.5 245L574.7 245L576.9 245L579.1 245L581.3 245L583.5 245L585.8 245L588 245L590.2 245L592.4 245L594.6 245L596.8 245L599 245L601.2 245L603.4 245L605.6 245L607.8 245L610 245L612.2 245L614.5 245L616.7 245L618.9 245L621.1 245L623.3 245L625.5 245L627.7 245L629.9 245L632.1 245L634.3 245L636.5 245L638.8 245L641 245L643.2 245L645.4 245L647.6 245L649.8 245L652 245L654.2 245L656.4 245L658.6 245L660.8 245L663 245L665.2 245L667.5 245L669.7 245L671.9 245L674.1 245L676.3 245L678.5 245L680.7 245L682.9 245L685.1 245L687.3 245L689.5 245L691.8 245L694 245L696.2 245L698.4 245L700.6 245L702.8 245L705 245"/>
  <path class="s3" d="M440 245L442.2 244.7L444.4 244.3L446.6 244L448.8 243.6L451 243.3L453.2 242.9L455.5 242.6L457.7 242.2L459.9 241.9L462.1 241.5L464.3 241.2L466.5 240.8L468.7 240.5L470.9 240.1L473.1 239.8L475.3 239.4L477.5 239.1L479.8 238.7L482 238.4L484.2 238L486.4 237.7L488.6 237.3L490.8 237L493 236.6L495.2 236.3L497.4 235.9L499.6 235.6L501.8 235.2L504 234.9L506.2 234.6L508.5 234.2L510.7 233.9L512.9 233.5L515.1 233.2L517.3 232.8L519.5 232.5L521.7 232.1L523.9 231.8L526.1 231.4L528.3 231.1L530.5 230.7L532.8 230.4L535 230L537.2 229.7L539.4 229.3L541.6 229L543.8 228.6L546 228.3L548.2 227.9L550.4 227.6L552.6 227.2L554.8 226.9L557 226.5L559.2 226.2L561.5 225.8L563.7 225.5L565.9 225.1L568.1 224.8L570.3 224.4L572.5 224.1L574.7 223.8L576.9 223.4L579.1 223.1L581.3 222.7L583.5 222.4L585.8 222L588 221.7L590.2 221.3L592.4 221L594.6 220.6L596.8 220.3L599 219.9L601.2 219.6L603.4 219.2L605.6 218.9L607.8 218.5L610 218.2L612.2 217.8L614.5 217.5L616.7 217.1L618.9 216.8L621.1 216.4L623.3 216.1L625.5 215.7L627.7 215.4L629.9 215L632.1 214.7L634.3 214.3L636.5 214L638.8 213.7L641 213.3L643.2 213L645.4 212.6L647.6 212.3L649.8 211.9L652 211.6L654.2 211.2L656.4 210.9L658.6 210.5L660.8 210.2L663 209.8L665.2 209.5L667.5 209.1L669.7 208.8L671.9 208.4L674.1 208.1L676.3 207.7L678.5 207.4L680.7 207L682.9 206.7L685.1 206.3L687.3 206L689.5 205.6L691.8 205.3L694 204.9L696.2 204.6L698.4 204.2L700.6 203.9L702.8 203.5L705 203.2"/>
  <path class="s4" d="M440 245L442.2 244.6L444.4 244.3L446.6 243.9L448.8 243.6L451 243.2L453.2 242.8L455.5 242.4L457.7 242L459.9 241.6L462.1 241.2L464.3 240.8L466.5 240.4L468.7 240L470.9 239.6L473.1 239.1L475.3 238.7L477.5 238.2L479.8 237.8L482 237.3L484.2 236.9L486.4 236.4L488.6 235.9L490.8 235.5L493 235L495.2 234.5L497.4 234L499.6 233.5L501.8 233L504 232.5L506.2 231.9L508.5 231.4L510.7 230.9L512.9 230.3L515.1 229.8L517.3 229.3L519.5 228.7L521.7 228.1L523.9 227.6L526.1 227L528.3 226.4L530.5 225.8L532.8 225.2L535 224.7L537.2 224.1L539.4 223.4L541.6 222.8L543.8 222.2L546 221.6L548.2 221L550.4 220.3L552.6 219.7L554.8 219L557 218.4L559.2 217.7L561.5 217.1L563.7 216.4L565.9 215.7L568.1 215L570.3 214.3L572.5 213.7L574.7 213L576.9 212.2L579.1 211.5L581.3 210.8L583.5 210.1L585.8 209.4L588 208.6L590.2 207.9L592.4 207.1L594.6 206.4L596.8 205.6L599 204.9L601.2 204.1L603.4 203.3L605.6 202.5L607.8 201.8L610 201L612.2 200.2L614.5 199.4L616.7 198.6L618.9 197.7L621.1 196.9L623.3 196.1L625.5 195.3L627.7 194.4L629.9 193.6L632.1 192.7L634.3 191.9L636.5 191L638.8 190.1L641 189.3L643.2 188.4L645.4 187.5L647.6 186.6L649.8 185.7L652 184.8L654.2 183.9L656.4 183L658.6 182.1L660.8 181.1L663 180.2L665.2 179.3L667.5 178.3L669.7 177.4L671.9 176.4L674.1 175.5L676.3 174.5L678.5 173.5L680.7 172.5L682.9 171.6L685.1 170.6L687.3 169.6L689.5 168.6L691.8 167.6L694 166.6L696.2 165.5L698.4 164.5L700.6 163.5L702.8 162.4L705 161.4"/>
  <text x="641.4" y="94.5" text-anchor="end">exact</text>
  <text class="t2" x="699.7" y="239" text-anchor="end">1 term</text>
  <text class="t2" x="699.7" y="194.2" text-anchor="end">2</text>
  <text class="t2" x="699.7" y="154.4" text-anchor="end">3 terms</text>
  <text class="t2" x="572" y="280" text-anchor="middle">q² / m²  (m = W mass)</text>
  <text class="t2" x="418" y="24">propagator / its value at q² = 0</text>
</svg>
<figcaption>Matching in one picture. Far below the $W$ mass the propagator shrinks to a point (left). Right: the propagator in units of its zero-momentum value, with the effective theory truncated at successive orders. In muon decay $q^2/m_W^2 < 1.8\times10^{-6}$ and the first term is enough. As $q^2$ approaches $m_W^2$ no finite number of terms helps, because the EFT has lost a particle.</figcaption>
</figure>

| Effective theory | Light degrees of freedom | Integrated out | Expansion parameter |
|------------------|--------------------------|----------------|---------------------|
| Fermi theory | leptons, quarks | $W$, $Z$ | $E/m_W$ |
| Chiral perturbation theory | pions, kaons, eta | QCD resonances | $p/(4\pi f_\pi)$, with $4\pi f_\pi \approx 1$ GeV |
| Heavy-quark EFT (HQET) | light quarks, gluons, static heavy quark | heavy-quark recoil | $\Lambda_{\text{QCD}}/m_Q$ |
| Non-relativistic QED/QCD (NRQED, NRQCD) | slow bound-state constituents | relativistic modes | velocity $v$ |
| Soft-collinear EFT (SCET) | collinear and soft quarks and gluons | hard modes | $\lambda \sim p_T/Q$ |
| Euler-Heisenberg | photons | electron | $\omega/m_e$ |
| SMEFT | all Standard Model fields | unknown heavy physics | $v/\Lambda$, $E/\Lambda$ |
| General relativity as an EFT | graviton | unknown UV completion | $E/M_{\text{Pl}}$ |

**SMEFT** is the standard framework for model-independent searches for new physics at the LHC. At dimension 5 there is a single operator structure, the Weinberg operator $(LH)(LH)/\Lambda$, which gives Majorana neutrino masses. At dimension 6 the Warsaw basis has 59 independent baryon-number-conserving operator structures, which become 2499 independent coefficients once three generations of flavour indices are counted. Global fits to Higgs, electroweak, top and flavour data constrain combinations of these coefficients. A closely related framework, HEFT, relaxes the assumption that the Higgs sits in an electroweak doublet.

## See also

- [Canonical Quantization](qft-quantization.html): free fields, propagators and the interaction picture.
- [Renormalization & the RG](renormalization.html): regularizing and renormalizing loop integrals, running couplings and the Wilsonian view of EFT.
- [Gauge Theories & the Standard Model](gauge-and-standard-model.html): the Lagrangians these methods are applied to.
- [QFT: Modern Frontiers](qft-frontiers.html): on-shell amplitude methods, anomalies and holography.
- [Monte Carlo & Molecular Dynamics](computational-physics/monte-carlo-and-md.html): the sampling methods behind lattice field theory.
