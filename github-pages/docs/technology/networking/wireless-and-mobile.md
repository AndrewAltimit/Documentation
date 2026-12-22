---
layout: docs
title: "Networking: Wireless & Mobile"
description: "How radio links carry data and share the air: SNR and modulation, Wi-Fi channel access and security, the 5G network, handover, satellite and IoT radios."
permalink: /docs/technology/networking/wireless-and-mobile.html
---

A cable gives each link its own conductor. A radio gives every nearby device the same slice of spectrum, and the quality of that slice changes as people walk about. Two questions follow, and they organise this page: how many bits can one transmission carry given the signal and the noise, and who gets to transmit next? Wi-Fi and cellular share the answer to the first question. They differ mainly on the second.

Wireless replaces only the physical and data-link [layers](fundamentals.html). IP, TCP and everything above run unchanged, although not always comfortably, because a radio link's loss and delay vary in ways a cable's do not.

## Spectrum & modulation basics {#spectrum--modulation-basics}

### The Shannon limit

Three quantities set the speed of a link: bandwidth $B$ in hertz, received signal power $S$, and noise power $N$. The Shannon-Hartley theorem gives the highest rate at which bits can cross with arbitrarily few errors:

$$
C = B \log_2\!\left(1 + \frac{S}{N}\right)
$$

The signal-to-noise ratio (SNR) is usually quoted in decibels, $\text{SNR}_{\text{dB}} = 10 \log_{10}(S/N)$. A 30 dB link has $S/N = 1000$ and can carry at most $\log_2(1001) \approx 10$ bits per second per hertz.

Capacity grows linearly with bandwidth but only logarithmically with power. At high SNR, doubling the power (3 dB) buys one more bit per second per hertz. Doubling the bandwidth nearly doubles the rate, less a small penalty because a wider receiver also admits more noise. This is the reason each generation of Wi-Fi and cellular has looked for wider channels, and therefore higher frequencies.

**Worked example.** An access point sends 20 dBm (100 mW) at 5.5 GHz to a laptop 10 m away, behind walls that absorb 10 dB, over an 80 MHz channel.

| Step | Calculation | Result |
|---|---|---|
| Free-space path loss | $20\log_{10}(10) + 20\log_{10}(5.5 \times 10^9) - 147.6$ | 67 dB |
| Received power | $20 - 67 - 10$ | −57 dBm |
| Noise in 80 MHz | $-174 + 10\log_{10}(80 \times 10^6) + 7$ (receiver noise figure) | −88 dBm |
| SNR | $-57 - (-88)$ | 31 dB |
| Shannon limit | $80 \times 10^6 \times \log_2(1 + 10^{3.1})$ | 824 Mb/s per spatial stream |

Wi-Fi 6 at that SNR would typically use 256-QAM with a rate-5/6 code, for 480 Mb/s per stream. Widening the channel to 320 MHz admits four times the noise, so the SNR drops 6 dB to 25 dB, yet the limit rises to 2.7 Gb/s.

### Modulation: bits per symbol

A transmitter sends **symbols**, each a choice of amplitude and phase for the carrier. **Quadrature amplitude modulation** (QAM) lays the choices out as a square grid, and a grid of $M$ points carries $\log_2 M$ bits per symbol. The receiver measures a noisy point and picks the nearest legal one. Pack the points more tightly at the same power and less noise is needed to cross into a neighbour's square.

{% include lab.html id="modulation" title="QAM against the Shannon limit" caption="Raise the SNR and watch the clouds shrink inside their squares. Then hold it at 19 dB and step through the modulations. On the right, each dot marks the SNR at which that scheme, without coding, makes one bit error in 1,000. The dots run parallel to the Shannon limit but several decibels to its right; error-correcting codes recover most of that gap. The third curve shows what a perfect code could carry over the chosen constellation." %}

| Scheme | Bits per symbol | SNR for an uncoded error rate of $10^{-3}$ | Used in, for example |
|--------|-----------------|------|-------|
| QPSK | 2 | 9.8 dB | 802.11a, 3G |
| 16-QAM | 4 | 16.5 dB | 802.11a, 3G |
| 64-QAM | 6 | 22.6 dB | 802.11a, LTE |
| 256-QAM | 8 | 28.4 dB | Wi-Fi 5, later LTE, 5G |
| 1024-QAM | 10 | 34.3 dB | Wi-Fi 6 |
| 4096-QAM | 12 | 40.1 dB | Wi-Fi 7, usable within a few metres |

Every two extra bits cost about 6 dB, which in free space means halving the distance. Real links add an error-correcting code (LDPC in Wi-Fi and in 5G data channels), send some redundancy, and run several decibels below these figures. The transmitter keeps choosing the modulation and code rate together as the SNR changes. This **adaptive modulation and coding** is why throughput slides down gradually as you walk away instead of failing at some distance. The theory of the codes is in [Information & Coding Theory](../../advanced/information-coding-theory/).

### OFDM: the workhorse waveform {#ofdm-the-workhorse-waveform}

Indoors, copies of a signal bounce off walls and arrive spread over tens to hundreds of nanoseconds. A single carrier filling 80 MHz has symbols of about 12.5 ns, so the echoes of one symbol land on many of the following ones. **Orthogonal frequency-division multiplexing** (OFDM) replaces the one fast stream by hundreds or thousands of slow ones on closely spaced **subcarriers**. In Wi-Fi 6 the spacing is 78.125 kHz and a symbol lasts 12.8 µs, a thousand times longer. A **cyclic prefix**, a copy of the last 0.8 to 3.2 µs of the symbol placed in front of it, absorbs the echoes that remain.

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Five overlapping sinc-shaped subcarrier spectra; at the centre frequency of each one the others are zero">
<path class="grid" d="M202.5 30V220"/>
<path class="grid" d="M283.8 30V220"/>
<path class="grid" d="M365 30V220"/>
<path class="grid" d="M446.3 30V220"/>
<path class="grid" d="M527.5 30V220"/>
<path class="axis" d="M40 200H690"/>
<path class="s1" opacity="0.35" d="M40 200L42 201.9L44.1 203.8L46.1 205.8L48.1 207.8L50.2 209.7L52.2 211.7L54.2 213.7L56.3 215.6L58.3 217.5L60.3 219.3L62.3 221L64.4 222.7L66.4 224.3L68.4 225.8L70.5 227.1L72.5 228.4L74.5 229.5L76.6 230.4L78.6 231.2L80.6 231.8L82.7 232.3L84.7 232.5L86.7 232.6L88.8 232.4L90.8 232.1L92.8 231.5L94.8 230.7L96.9 229.7L98.9 228.5L100.9 227L103 225.3L105 223.4L107 221.2L109.1 218.8L111.1 216.2L113.1 213.4L115.2 210.4L117.2 207.1L119.2 203.7L121.3 200L123.3 196.2L125.3 192.1L127.3 188L129.4 183.6L131.4 179.1L133.4 174.5L135.5 169.8L137.5 164.9L139.5 160L141.6 155L143.6 149.9L145.6 144.8L147.7 139.7L149.7 134.6L151.7 129.4L153.8 124.3L155.8 119.3L157.8 114.3L159.8 109.3L161.9 104.5L163.9 99.8L165.9 95.2L168 90.8L170 86.5L172 82.4L174.1 78.5L176.1 74.7L178.1 71.2L180.2 68L182.2 65L184.2 62.2L186.3 59.7L188.3 57.4L190.3 55.5L192.3 53.8L194.4 52.5L196.4 51.4L198.4 50.6L200.5 50.2L202.5 50L204.5 50.2L206.6 50.6L208.6 51.4L210.6 52.5L212.7 53.8L214.7 55.5L216.7 57.4L218.8 59.7L220.8 62.2L222.8 65L224.8 68L226.9 71.2L228.9 74.7L230.9 78.5L233 82.4L235 86.5L237 90.8L239.1 95.2L241.1 99.8L243.1 104.5L245.2 109.3L247.2 114.3L249.2 119.3L251.3 124.3L253.3 129.4L255.3 134.6L257.3 139.7L259.4 144.8L261.4 149.9L263.4 155L265.5 160L267.5 164.9L269.5 169.8L271.6 174.5L273.6 179.1L275.6 183.6L277.7 188L279.7 192.1L281.7 196.2L283.8 200L285.8 203.7L287.8 207.1L289.8 210.4L291.9 213.4L293.9 216.2L295.9 218.8L298 221.2L300 223.4L302 225.3L304.1 227L306.1 228.5L308.1 229.7L310.2 230.7L312.2 231.5L314.2 232.1L316.3 232.4L318.3 232.6L320.3 232.5L322.3 232.3L324.4 231.8L326.4 231.2L328.4 230.4L330.5 229.5L332.5 228.4L334.5 227.1L336.6 225.8L338.6 224.3L340.6 222.7L342.7 221L344.7 219.3L346.7 217.5L348.8 215.6L350.8 213.7L352.8 211.7L354.8 209.7L356.9 207.8L358.9 205.8L360.9 203.8L363 201.9L365 200L367 198.2L369.1 196.4L371.1 194.6L373.1 193L375.2 191.4L377.2 189.9L379.2 188.5L381.3 187.2L383.3 186.1L385.3 185L387.3 184L389.4 183.2L391.4 182.5L393.4 181.9L395.5 181.4L397.5 181.1L399.5 180.9L401.6 180.8L403.6 180.8L405.6 180.9L407.7 181.1L409.7 181.5L411.7 182L413.7 182.5L415.8 183.2L417.8 183.9L419.8 184.8L421.9 185.7L423.9 186.7L425.9 187.7L428 188.8L430 190L432 191.2L434.1 192.4L436.1 193.6L438.1 194.9L440.2 196.2L442.2 197.5L444.2 198.7L446.3 200L448.3 201.2L450.3 202.4L452.3 203.6L454.4 204.8L456.4 205.8L458.4 206.9L460.5 207.9L462.5 208.8L464.5 209.6L466.6 210.4L468.6 211.1L470.6 211.7L472.7 212.2L474.7 212.7L476.7 213.1L478.8 213.4L480.8 213.6L482.8 213.7L484.8 213.7L486.9 213.6L488.9 213.5L490.9 213.3L493 213L495 212.6L497 212.2L499.1 211.7L501.1 211.1L503.1 210.4L505.2 209.7L507.2 209L509.2 208.2L511.3 207.4L513.3 206.5L515.3 205.6L517.3 204.7L519.4 203.8L521.4 202.8L523.4 201.9L525.5 200.9L527.5 200L529.5 199.1L531.6 198.2L533.6 197.3L535.6 196.4L537.7 195.6L539.7 194.8L541.7 194L543.8 193.3L545.8 192.7L547.8 192.1L549.8 191.5L551.9 191L553.9 190.6L555.9 190.2L558 189.9L560 189.7L562 189.5L564.1 189.4L566.1 189.4L568.1 189.4L570.2 189.5L572.2 189.6L574.2 189.9L576.3 190.1L578.3 190.5L580.3 190.9L582.3 191.3L584.4 191.8L586.4 192.3L588.4 192.9L590.5 193.5L592.5 194.2L594.5 194.8L596.6 195.5L598.6 196.3L600.6 197L602.7 197.7L604.7 198.5L606.7 199.2L608.8 200L610.8 200.7L612.8 201.5L614.8 202.2L616.9 202.9L618.9 203.6L620.9 204.2L623 204.8L625 205.4L627 205.9L629.1 206.4L631.1 206.9L633.1 207.3L635.2 207.6L637.2 208L639.2 208.2L641.3 208.4L643.3 208.6L645.3 208.7L647.3 208.7L649.4 208.7L651.4 208.6L653.4 208.5L655.5 208.3L657.5 208.1L659.5 207.8L661.6 207.5L663.6 207.2L665.6 206.8L667.7 206.3L669.7 205.9L671.7 205.4L673.8 204.8L675.8 204.3L677.8 203.7L679.8 203.1L681.9 202.5L683.9 201.9L685.9 201.3L688 200.6L690 200"/>
<path class="s1" opacity="0.35" d="M40 200L42 198.7L44.1 197.5L46.1 196.2L48.1 194.9L50.2 193.6L52.2 192.4L54.2 191.2L56.3 190L58.3 188.8L60.3 187.7L62.3 186.7L64.4 185.7L66.4 184.8L68.4 183.9L70.5 183.2L72.5 182.5L74.5 182L76.6 181.5L78.6 181.1L80.6 180.9L82.7 180.8L84.7 180.8L86.7 180.9L88.8 181.1L90.8 181.4L92.8 181.9L94.8 182.5L96.9 183.2L98.9 184L100.9 185L103 186.1L105 187.2L107 188.5L109.1 189.9L111.1 191.4L113.1 193L115.2 194.6L117.2 196.4L119.2 198.2L121.3 200L123.3 201.9L125.3 203.8L127.3 205.8L129.4 207.8L131.4 209.7L133.4 211.7L135.5 213.7L137.5 215.6L139.5 217.5L141.6 219.3L143.6 221L145.6 222.7L147.7 224.3L149.7 225.8L151.7 227.1L153.8 228.4L155.8 229.5L157.8 230.4L159.8 231.2L161.9 231.8L163.9 232.3L165.9 232.5L168 232.6L170 232.4L172 232.1L174.1 231.5L176.1 230.7L178.1 229.7L180.2 228.5L182.2 227L184.2 225.3L186.3 223.4L188.3 221.2L190.3 218.8L192.3 216.2L194.4 213.4L196.4 210.4L198.4 207.1L200.5 203.7L202.5 200L204.5 196.2L206.6 192.1L208.6 188L210.6 183.6L212.7 179.1L214.7 174.5L216.7 169.8L218.8 164.9L220.8 160L222.8 155L224.8 149.9L226.9 144.8L228.9 139.7L230.9 134.6L233 129.4L235 124.3L237 119.3L239.1 114.3L241.1 109.3L243.1 104.5L245.2 99.8L247.2 95.2L249.2 90.8L251.3 86.5L253.3 82.4L255.3 78.5L257.3 74.7L259.4 71.2L261.4 68L263.4 65L265.5 62.2L267.5 59.7L269.5 57.4L271.6 55.5L273.6 53.8L275.6 52.5L277.7 51.4L279.7 50.6L281.7 50.2L283.8 50L285.8 50.2L287.8 50.6L289.8 51.4L291.9 52.5L293.9 53.8L295.9 55.5L298 57.4L300 59.7L302 62.2L304.1 65L306.1 68L308.1 71.2L310.2 74.7L312.2 78.5L314.2 82.4L316.3 86.5L318.3 90.8L320.3 95.2L322.3 99.8L324.4 104.5L326.4 109.3L328.4 114.3L330.5 119.3L332.5 124.3L334.5 129.4L336.6 134.6L338.6 139.7L340.6 144.8L342.7 149.9L344.7 155L346.7 160L348.8 164.9L350.8 169.8L352.8 174.5L354.8 179.1L356.9 183.6L358.9 188L360.9 192.1L363 196.2L365 200L367 203.7L369.1 207.1L371.1 210.4L373.1 213.4L375.2 216.2L377.2 218.8L379.2 221.2L381.3 223.4L383.3 225.3L385.3 227L387.3 228.5L389.4 229.7L391.4 230.7L393.4 231.5L395.5 232.1L397.5 232.4L399.5 232.6L401.6 232.5L403.6 232.3L405.6 231.8L407.7 231.2L409.7 230.4L411.7 229.5L413.7 228.4L415.8 227.1L417.8 225.8L419.8 224.3L421.9 222.7L423.9 221L425.9 219.3L428 217.5L430 215.6L432 213.7L434.1 211.7L436.1 209.7L438.1 207.8L440.2 205.8L442.2 203.8L444.2 201.9L446.3 200L448.3 198.2L450.3 196.4L452.3 194.6L454.4 193L456.4 191.4L458.4 189.9L460.5 188.5L462.5 187.2L464.5 186.1L466.6 185L468.6 184L470.6 183.2L472.7 182.5L474.7 181.9L476.7 181.4L478.8 181.1L480.8 180.9L482.8 180.8L484.8 180.8L486.9 180.9L488.9 181.1L490.9 181.5L493 182L495 182.5L497 183.2L499.1 183.9L501.1 184.8L503.1 185.7L505.2 186.7L507.2 187.7L509.2 188.8L511.3 190L513.3 191.2L515.3 192.4L517.3 193.6L519.4 194.9L521.4 196.2L523.4 197.5L525.5 198.7L527.5 200L529.5 201.2L531.6 202.4L533.6 203.6L535.6 204.8L537.7 205.8L539.7 206.9L541.7 207.9L543.8 208.8L545.8 209.6L547.8 210.4L549.8 211.1L551.9 211.7L553.9 212.2L555.9 212.7L558 213.1L560 213.4L562 213.6L564.1 213.7L566.1 213.7L568.1 213.6L570.2 213.5L572.2 213.3L574.2 213L576.3 212.6L578.3 212.2L580.3 211.7L582.3 211.1L584.4 210.4L586.4 209.7L588.4 209L590.5 208.2L592.5 207.4L594.5 206.5L596.6 205.6L598.6 204.7L600.6 203.8L602.7 202.8L604.7 201.9L606.7 200.9L608.8 200L610.8 199.1L612.8 198.2L614.8 197.3L616.9 196.4L618.9 195.6L620.9 194.8L623 194L625 193.3L627 192.7L629.1 192.1L631.1 191.5L633.1 191L635.2 190.6L637.2 190.2L639.2 189.9L641.3 189.7L643.3 189.5L645.3 189.4L647.3 189.4L649.4 189.4L651.4 189.5L653.4 189.6L655.5 189.9L657.5 190.1L659.5 190.5L661.6 190.9L663.6 191.3L665.6 191.8L667.7 192.3L669.7 192.9L671.7 193.5L673.8 194.2L675.8 194.8L677.8 195.5L679.8 196.3L681.9 197L683.9 197.7L685.9 198.5L688 199.2L690 200"/>
<path class="s1" d="M40 200L42 200.9L44.1 201.9L46.1 202.8L48.1 203.8L50.2 204.7L52.2 205.6L54.2 206.5L56.3 207.4L58.3 208.2L60.3 209L62.3 209.7L64.4 210.4L66.4 211.1L68.4 211.7L70.5 212.2L72.5 212.6L74.5 213L76.6 213.3L78.6 213.5L80.6 213.6L82.7 213.7L84.7 213.7L86.7 213.6L88.8 213.4L90.8 213.1L92.8 212.7L94.8 212.2L96.9 211.7L98.9 211.1L100.9 210.4L103 209.6L105 208.8L107 207.9L109.1 206.9L111.1 205.8L113.1 204.8L115.2 203.6L117.2 202.4L119.2 201.2L121.3 200L123.3 198.7L125.3 197.5L127.3 196.2L129.4 194.9L131.4 193.6L133.4 192.4L135.5 191.2L137.5 190L139.5 188.8L141.6 187.7L143.6 186.7L145.6 185.7L147.7 184.8L149.7 183.9L151.7 183.2L153.8 182.5L155.8 182L157.8 181.5L159.8 181.1L161.9 180.9L163.9 180.8L165.9 180.8L168 180.9L170 181.1L172 181.4L174.1 181.9L176.1 182.5L178.1 183.2L180.2 184L182.2 185L184.2 186.1L186.3 187.2L188.3 188.5L190.3 189.9L192.3 191.4L194.4 193L196.4 194.6L198.4 196.4L200.5 198.2L202.5 200L204.5 201.9L206.6 203.8L208.6 205.8L210.6 207.8L212.7 209.7L214.7 211.7L216.7 213.7L218.8 215.6L220.8 217.5L222.8 219.3L224.8 221L226.9 222.7L228.9 224.3L230.9 225.8L233 227.1L235 228.4L237 229.5L239.1 230.4L241.1 231.2L243.1 231.8L245.2 232.3L247.2 232.5L249.2 232.6L251.3 232.4L253.3 232.1L255.3 231.5L257.3 230.7L259.4 229.7L261.4 228.5L263.4 227L265.5 225.3L267.5 223.4L269.5 221.2L271.6 218.8L273.6 216.2L275.6 213.4L277.7 210.4L279.7 207.1L281.7 203.7L283.8 200L285.8 196.2L287.8 192.1L289.8 188L291.9 183.6L293.9 179.1L295.9 174.5L298 169.8L300 164.9L302 160L304.1 155L306.1 149.9L308.1 144.8L310.2 139.7L312.2 134.6L314.2 129.4L316.3 124.3L318.3 119.3L320.3 114.3L322.3 109.3L324.4 104.5L326.4 99.8L328.4 95.2L330.5 90.8L332.5 86.5L334.5 82.4L336.6 78.5L338.6 74.7L340.6 71.2L342.7 68L344.7 65L346.7 62.2L348.8 59.7L350.8 57.4L352.8 55.5L354.8 53.8L356.9 52.5L358.9 51.4L360.9 50.6L363 50.2L365 50L367 50.2L369.1 50.6L371.1 51.4L373.1 52.5L375.2 53.8L377.2 55.5L379.2 57.4L381.3 59.7L383.3 62.2L385.3 65L387.3 68L389.4 71.2L391.4 74.7L393.4 78.5L395.5 82.4L397.5 86.5L399.5 90.8L401.6 95.2L403.6 99.8L405.6 104.5L407.7 109.3L409.7 114.3L411.7 119.3L413.7 124.3L415.8 129.4L417.8 134.6L419.8 139.7L421.9 144.8L423.9 149.9L425.9 155L428 160L430 164.9L432 169.8L434.1 174.5L436.1 179.1L438.1 183.6L440.2 188L442.2 192.1L444.2 196.2L446.3 200L448.3 203.7L450.3 207.1L452.3 210.4L454.4 213.4L456.4 216.2L458.4 218.8L460.5 221.2L462.5 223.4L464.5 225.3L466.6 227L468.6 228.5L470.6 229.7L472.7 230.7L474.7 231.5L476.7 232.1L478.8 232.4L480.8 232.6L482.8 232.5L484.8 232.3L486.9 231.8L488.9 231.2L490.9 230.4L493 229.5L495 228.4L497 227.1L499.1 225.8L501.1 224.3L503.1 222.7L505.2 221L507.2 219.3L509.2 217.5L511.3 215.6L513.3 213.7L515.3 211.7L517.3 209.7L519.4 207.8L521.4 205.8L523.4 203.8L525.5 201.9L527.5 200L529.5 198.2L531.6 196.4L533.6 194.6L535.6 193L537.7 191.4L539.7 189.9L541.7 188.5L543.8 187.2L545.8 186.1L547.8 185L549.8 184L551.9 183.2L553.9 182.5L555.9 181.9L558 181.4L560 181.1L562 180.9L564.1 180.8L566.1 180.8L568.1 180.9L570.2 181.1L572.2 181.5L574.2 182L576.3 182.5L578.3 183.2L580.3 183.9L582.3 184.8L584.4 185.7L586.4 186.7L588.4 187.7L590.5 188.8L592.5 190L594.5 191.2L596.6 192.4L598.6 193.6L600.6 194.9L602.7 196.2L604.7 197.5L606.7 198.7L608.8 200L610.8 201.2L612.8 202.4L614.8 203.6L616.9 204.8L618.9 205.8L620.9 206.9L623 207.9L625 208.8L627 209.6L629.1 210.4L631.1 211.1L633.1 211.7L635.2 212.2L637.2 212.7L639.2 213.1L641.3 213.4L643.3 213.6L645.3 213.7L647.3 213.7L649.4 213.6L651.4 213.5L653.4 213.3L655.5 213L657.5 212.6L659.5 212.2L661.6 211.7L663.6 211.1L665.6 210.4L667.7 209.7L669.7 209L671.7 208.2L673.8 207.4L675.8 206.5L677.8 205.6L679.8 204.7L681.9 203.8L683.9 202.8L685.9 201.9L688 200.9L690 200"/>
<path class="s1" opacity="0.35" d="M40 200L42 199.2L44.1 198.5L46.1 197.7L48.1 197L50.2 196.3L52.2 195.5L54.2 194.8L56.3 194.2L58.3 193.5L60.3 192.9L62.3 192.3L64.4 191.8L66.4 191.3L68.4 190.9L70.5 190.5L72.5 190.1L74.5 189.9L76.6 189.6L78.6 189.5L80.6 189.4L82.7 189.4L84.7 189.4L86.7 189.5L88.8 189.7L90.8 189.9L92.8 190.2L94.8 190.6L96.9 191L98.9 191.5L100.9 192.1L103 192.7L105 193.3L107 194L109.1 194.8L111.1 195.6L113.1 196.4L115.2 197.3L117.2 198.2L119.2 199.1L121.3 200L123.3 200.9L125.3 201.9L127.3 202.8L129.4 203.8L131.4 204.7L133.4 205.6L135.5 206.5L137.5 207.4L139.5 208.2L141.6 209L143.6 209.7L145.6 210.4L147.7 211.1L149.7 211.7L151.7 212.2L153.8 212.6L155.8 213L157.8 213.3L159.8 213.5L161.9 213.6L163.9 213.7L165.9 213.7L168 213.6L170 213.4L172 213.1L174.1 212.7L176.1 212.2L178.1 211.7L180.2 211.1L182.2 210.4L184.2 209.6L186.3 208.8L188.3 207.9L190.3 206.9L192.3 205.8L194.4 204.8L196.4 203.6L198.4 202.4L200.5 201.2L202.5 200L204.5 198.7L206.6 197.5L208.6 196.2L210.6 194.9L212.7 193.6L214.7 192.4L216.7 191.2L218.8 190L220.8 188.8L222.8 187.7L224.8 186.7L226.9 185.7L228.9 184.8L230.9 183.9L233 183.2L235 182.5L237 182L239.1 181.5L241.1 181.1L243.1 180.9L245.2 180.8L247.2 180.8L249.2 180.9L251.3 181.1L253.3 181.4L255.3 181.9L257.3 182.5L259.4 183.2L261.4 184L263.4 185L265.5 186.1L267.5 187.2L269.5 188.5L271.6 189.9L273.6 191.4L275.6 193L277.7 194.6L279.7 196.4L281.7 198.2L283.8 200L285.8 201.9L287.8 203.8L289.8 205.8L291.9 207.8L293.9 209.7L295.9 211.7L298 213.7L300 215.6L302 217.5L304.1 219.3L306.1 221L308.1 222.7L310.2 224.3L312.2 225.8L314.2 227.1L316.3 228.4L318.3 229.5L320.3 230.4L322.3 231.2L324.4 231.8L326.4 232.3L328.4 232.5L330.5 232.6L332.5 232.4L334.5 232.1L336.6 231.5L338.6 230.7L340.6 229.7L342.7 228.5L344.7 227L346.7 225.3L348.8 223.4L350.8 221.2L352.8 218.8L354.8 216.2L356.9 213.4L358.9 210.4L360.9 207.1L363 203.7L365 200L367 196.2L369.1 192.1L371.1 188L373.1 183.6L375.2 179.1L377.2 174.5L379.2 169.8L381.3 164.9L383.3 160L385.3 155L387.3 149.9L389.4 144.8L391.4 139.7L393.4 134.6L395.5 129.4L397.5 124.3L399.5 119.3L401.6 114.3L403.6 109.3L405.6 104.5L407.7 99.8L409.7 95.2L411.7 90.8L413.7 86.5L415.8 82.4L417.8 78.5L419.8 74.7L421.9 71.2L423.9 68L425.9 65L428 62.2L430 59.7L432 57.4L434.1 55.5L436.1 53.8L438.1 52.5L440.2 51.4L442.2 50.6L444.2 50.2L446.3 50L448.3 50.2L450.3 50.6L452.3 51.4L454.4 52.5L456.4 53.8L458.4 55.5L460.5 57.4L462.5 59.7L464.5 62.2L466.6 65L468.6 68L470.6 71.2L472.7 74.7L474.7 78.5L476.7 82.4L478.8 86.5L480.8 90.8L482.8 95.2L484.8 99.8L486.9 104.5L488.9 109.3L490.9 114.3L493 119.3L495 124.3L497 129.4L499.1 134.6L501.1 139.7L503.1 144.8L505.2 149.9L507.2 155L509.2 160L511.3 164.9L513.3 169.8L515.3 174.5L517.3 179.1L519.4 183.6L521.4 188L523.4 192.1L525.5 196.2L527.5 200L529.5 203.7L531.6 207.1L533.6 210.4L535.6 213.4L537.7 216.2L539.7 218.8L541.7 221.2L543.8 223.4L545.8 225.3L547.8 227L549.8 228.5L551.9 229.7L553.9 230.7L555.9 231.5L558 232.1L560 232.4L562 232.6L564.1 232.5L566.1 232.3L568.1 231.8L570.2 231.2L572.2 230.4L574.2 229.5L576.3 228.4L578.3 227.1L580.3 225.8L582.3 224.3L584.4 222.7L586.4 221L588.4 219.3L590.5 217.5L592.5 215.6L594.5 213.7L596.6 211.7L598.6 209.7L600.6 207.8L602.7 205.8L604.7 203.8L606.7 201.9L608.8 200L610.8 198.2L612.8 196.4L614.8 194.6L616.9 193L618.9 191.4L620.9 189.9L623 188.5L625 187.2L627 186.1L629.1 185L631.1 184L633.1 183.2L635.2 182.5L637.2 181.9L639.2 181.4L641.3 181.1L643.3 180.9L645.3 180.8L647.3 180.8L649.4 180.9L651.4 181.1L653.4 181.5L655.5 182L657.5 182.5L659.5 183.2L661.6 183.9L663.6 184.8L665.6 185.7L667.7 186.7L669.7 187.7L671.7 188.8L673.8 190L675.8 191.2L677.8 192.4L679.8 193.6L681.9 194.9L683.9 196.2L685.9 197.5L688 198.7L690 200"/>
<path class="s1" opacity="0.35" d="M40 200L42 200.6L44.1 201.3L46.1 201.9L48.1 202.5L50.2 203.1L52.2 203.7L54.2 204.3L56.3 204.8L58.3 205.4L60.3 205.9L62.3 206.3L64.4 206.8L66.4 207.2L68.4 207.5L70.5 207.8L72.5 208.1L74.5 208.3L76.6 208.5L78.6 208.6L80.6 208.7L82.7 208.7L84.7 208.7L86.7 208.6L88.8 208.4L90.8 208.2L92.8 208L94.8 207.6L96.9 207.3L98.9 206.9L100.9 206.4L103 205.9L105 205.4L107 204.8L109.1 204.2L111.1 203.6L113.1 202.9L115.2 202.2L117.2 201.5L119.2 200.7L121.3 200L123.3 199.2L125.3 198.5L127.3 197.7L129.4 197L131.4 196.3L133.4 195.5L135.5 194.8L137.5 194.2L139.5 193.5L141.6 192.9L143.6 192.3L145.6 191.8L147.7 191.3L149.7 190.9L151.7 190.5L153.8 190.1L155.8 189.9L157.8 189.6L159.8 189.5L161.9 189.4L163.9 189.4L165.9 189.4L168 189.5L170 189.7L172 189.9L174.1 190.2L176.1 190.6L178.1 191L180.2 191.5L182.2 192.1L184.2 192.7L186.3 193.3L188.3 194L190.3 194.8L192.3 195.6L194.4 196.4L196.4 197.3L198.4 198.2L200.5 199.1L202.5 200L204.5 200.9L206.6 201.9L208.6 202.8L210.6 203.8L212.7 204.7L214.7 205.6L216.7 206.5L218.8 207.4L220.8 208.2L222.8 209L224.8 209.7L226.9 210.4L228.9 211.1L230.9 211.7L233 212.2L235 212.6L237 213L239.1 213.3L241.1 213.5L243.1 213.6L245.2 213.7L247.2 213.7L249.2 213.6L251.3 213.4L253.3 213.1L255.3 212.7L257.3 212.2L259.4 211.7L261.4 211.1L263.4 210.4L265.5 209.6L267.5 208.8L269.5 207.9L271.6 206.9L273.6 205.8L275.6 204.8L277.7 203.6L279.7 202.4L281.7 201.2L283.8 200L285.8 198.7L287.8 197.5L289.8 196.2L291.9 194.9L293.9 193.6L295.9 192.4L298 191.2L300 190L302 188.8L304.1 187.7L306.1 186.7L308.1 185.7L310.2 184.8L312.2 183.9L314.2 183.2L316.3 182.5L318.3 182L320.3 181.5L322.3 181.1L324.4 180.9L326.4 180.8L328.4 180.8L330.5 180.9L332.5 181.1L334.5 181.4L336.6 181.9L338.6 182.5L340.6 183.2L342.7 184L344.7 185L346.7 186.1L348.8 187.2L350.8 188.5L352.8 189.9L354.8 191.4L356.9 193L358.9 194.6L360.9 196.4L363 198.2L365 200L367 201.9L369.1 203.8L371.1 205.8L373.1 207.8L375.2 209.7L377.2 211.7L379.2 213.7L381.3 215.6L383.3 217.5L385.3 219.3L387.3 221L389.4 222.7L391.4 224.3L393.4 225.8L395.5 227.1L397.5 228.4L399.5 229.5L401.6 230.4L403.6 231.2L405.6 231.8L407.7 232.3L409.7 232.5L411.7 232.6L413.7 232.4L415.8 232.1L417.8 231.5L419.8 230.7L421.9 229.7L423.9 228.5L425.9 227L428 225.3L430 223.4L432 221.2L434.1 218.8L436.1 216.2L438.1 213.4L440.2 210.4L442.2 207.1L444.2 203.7L446.3 200L448.3 196.2L450.3 192.1L452.3 188L454.4 183.6L456.4 179.1L458.4 174.5L460.5 169.8L462.5 164.9L464.5 160L466.6 155L468.6 149.9L470.6 144.8L472.7 139.7L474.7 134.6L476.7 129.4L478.8 124.3L480.8 119.3L482.8 114.3L484.8 109.3L486.9 104.5L488.9 99.8L490.9 95.2L493 90.8L495 86.5L497 82.4L499.1 78.5L501.1 74.7L503.1 71.2L505.2 68L507.2 65L509.2 62.2L511.3 59.7L513.3 57.4L515.3 55.5L517.3 53.8L519.4 52.5L521.4 51.4L523.4 50.6L525.5 50.2L527.5 50L529.5 50.2L531.6 50.6L533.6 51.4L535.6 52.5L537.7 53.8L539.7 55.5L541.7 57.4L543.8 59.7L545.8 62.2L547.8 65L549.8 68L551.9 71.2L553.9 74.7L555.9 78.5L558 82.4L560 86.5L562 90.8L564.1 95.2L566.1 99.8L568.1 104.5L570.2 109.3L572.2 114.3L574.2 119.3L576.3 124.3L578.3 129.4L580.3 134.6L582.3 139.7L584.4 144.8L586.4 149.9L588.4 155L590.5 160L592.5 164.9L594.5 169.8L596.6 174.5L598.6 179.1L600.6 183.6L602.7 188L604.7 192.1L606.7 196.2L608.8 200L610.8 203.7L612.8 207.1L614.8 210.4L616.9 213.4L618.9 216.2L620.9 218.8L623 221.2L625 223.4L627 225.3L629.1 227L631.1 228.5L633.1 229.7L635.2 230.7L637.2 231.5L639.2 232.1L641.3 232.4L643.3 232.6L645.3 232.5L647.3 232.3L649.4 231.8L651.4 231.2L653.4 230.4L655.5 229.5L657.5 228.4L659.5 227.1L661.6 225.8L663.6 224.3L665.6 222.7L667.7 221L669.7 219.3L671.7 217.5L673.8 215.6L675.8 213.7L677.8 211.7L679.8 209.7L681.9 207.8L683.9 205.8L685.9 203.8L688 201.9L690 200"/>
<circle class="f2" cx="202.5" cy="200" r="5"/>
<text class="ti" x="202.5" y="248" text-anchor="middle">f₀</text>
<circle class="f2" cx="283.8" cy="200" r="5"/>
<text class="ti" x="283.8" y="248" text-anchor="middle">f₁</text>
<circle class="f1" cx="365" cy="50" r="5"/>
<text class="ti" x="365" y="248" text-anchor="middle">f₂</text>
<circle class="f2" cx="446.3" cy="200" r="5"/>
<text class="ti" x="446.3" y="248" text-anchor="middle">f₃</text>
<circle class="f2" cx="527.5" cy="200" r="5"/>
<text class="ti" x="527.5" y="248" text-anchor="middle">f₄</text>
<text x="365" y="36" text-anchor="middle">subcarrier 2 at its peak, all others zero</text>
<text class="t2" x="438.3" y="270">orange: subcarrier 2 is zero at</text>
<text class="t2" x="438.3" y="286">every other centre frequency</text>
<text class="t2" x="690" y="248" text-anchor="end">frequency</text>
<path class="edge" d="M283.8 266H365"/>
<path class="edge" d="M283.8 261v10M365 261v10"/>
<text class="t2" x="324.4" y="284" text-anchor="middle">spacing = 1 / symbol time</text>
</svg>
<figcaption>Spectra of five OFDM subcarriers, computed for rectangular symbols (amplitude, sin(<em>x</em>)/<em>x</em>). They overlap heavily, yet sampled exactly at the centre of subcarrier 2 every other one contributes nothing. That is what orthogonal means, and why no guard bands are needed between them.</figcaption>
</figure>

The bank of modulators is just an inverse FFT at the transmitter and an FFT at the receiver, and each subcarrier can be corrected for the channel with a single complex multiplication. Wi-Fi since 802.11a, LTE and 5G NR all use OFDM.

**OFDMA** turns the same grid into a way of sharing. The scheduler gives different groups of subcarriers to different users in the same transmission: *resource blocks* in cellular, *resource units* in Wi-Fi 6 and later.

<figure class="fig">
<svg viewBox="0 0 720 226" role="img" aria-label="Two time-frequency grids. In OFDM each client occupies all subcarriers in turn with gaps between; in OFDMA several clients occupy different subcarriers at once">
<defs><marker id="wl-o" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="40" y="24">OFDM: one client at a time</text>
<text class="th" x="410" y="24">OFDMA: clients share each transmission</text>
<rect class="w1" x="40" y="166" width="28" height="24"/>
<text class="t2" x="54" y="183" text-anchor="middle">A</text>
<rect class="w1" x="40" y="142" width="28" height="24"/>
<text class="t2" x="54" y="159" text-anchor="middle">A</text>
<rect class="w1" x="40" y="118" width="28" height="24"/>
<text class="t2" x="54" y="135" text-anchor="middle">A</text>
<rect class="w1" x="40" y="94" width="28" height="24"/>
<text class="t2" x="54" y="111" text-anchor="middle">A</text>
<rect class="w1" x="40" y="70" width="28" height="24"/>
<text class="t2" x="54" y="87" text-anchor="middle">A</text>
<rect class="w1" x="40" y="46" width="28" height="24"/>
<text class="t2" x="54" y="63" text-anchor="middle">A</text>
<rect class="box" x="68" y="166" width="28" height="24"/>
<rect class="box" x="68" y="142" width="28" height="24"/>
<rect class="box" x="68" y="118" width="28" height="24"/>
<rect class="box" x="68" y="94" width="28" height="24"/>
<rect class="box" x="68" y="70" width="28" height="24"/>
<rect class="box" x="68" y="46" width="28" height="24"/>
<rect class="w2" x="96" y="166" width="28" height="24"/>
<text class="t2" x="110" y="183" text-anchor="middle">B</text>
<rect class="w2" x="96" y="142" width="28" height="24"/>
<text class="t2" x="110" y="159" text-anchor="middle">B</text>
<rect class="w2" x="96" y="118" width="28" height="24"/>
<text class="t2" x="110" y="135" text-anchor="middle">B</text>
<rect class="w2" x="96" y="94" width="28" height="24"/>
<text class="t2" x="110" y="111" text-anchor="middle">B</text>
<rect class="w2" x="96" y="70" width="28" height="24"/>
<text class="t2" x="110" y="87" text-anchor="middle">B</text>
<rect class="w2" x="96" y="46" width="28" height="24"/>
<text class="t2" x="110" y="63" text-anchor="middle">B</text>
<rect class="box" x="124" y="166" width="28" height="24"/>
<rect class="box" x="124" y="142" width="28" height="24"/>
<rect class="box" x="124" y="118" width="28" height="24"/>
<rect class="box" x="124" y="94" width="28" height="24"/>
<rect class="box" x="124" y="70" width="28" height="24"/>
<rect class="box" x="124" y="46" width="28" height="24"/>
<rect class="w3" x="152" y="166" width="28" height="24"/>
<text class="t2" x="166" y="183" text-anchor="middle">C</text>
<rect class="w3" x="152" y="142" width="28" height="24"/>
<text class="t2" x="166" y="159" text-anchor="middle">C</text>
<rect class="w3" x="152" y="118" width="28" height="24"/>
<text class="t2" x="166" y="135" text-anchor="middle">C</text>
<rect class="w3" x="152" y="94" width="28" height="24"/>
<text class="t2" x="166" y="111" text-anchor="middle">C</text>
<rect class="w3" x="152" y="70" width="28" height="24"/>
<text class="t2" x="166" y="87" text-anchor="middle">C</text>
<rect class="w3" x="152" y="46" width="28" height="24"/>
<text class="t2" x="166" y="63" text-anchor="middle">C</text>
<rect class="box" x="180" y="166" width="28" height="24"/>
<rect class="box" x="180" y="142" width="28" height="24"/>
<rect class="box" x="180" y="118" width="28" height="24"/>
<rect class="box" x="180" y="94" width="28" height="24"/>
<rect class="box" x="180" y="70" width="28" height="24"/>
<rect class="box" x="180" y="46" width="28" height="24"/>
<rect class="w4" x="208" y="166" width="28" height="24"/>
<text class="t2" x="222" y="183" text-anchor="middle">D</text>
<rect class="w4" x="208" y="142" width="28" height="24"/>
<text class="t2" x="222" y="159" text-anchor="middle">D</text>
<rect class="w4" x="208" y="118" width="28" height="24"/>
<text class="t2" x="222" y="135" text-anchor="middle">D</text>
<rect class="w4" x="208" y="94" width="28" height="24"/>
<text class="t2" x="222" y="111" text-anchor="middle">D</text>
<rect class="w4" x="208" y="70" width="28" height="24"/>
<text class="t2" x="222" y="87" text-anchor="middle">D</text>
<rect class="w4" x="208" y="46" width="28" height="24"/>
<text class="t2" x="222" y="63" text-anchor="middle">D</text>
<rect class="box" x="236" y="166" width="28" height="24"/>
<rect class="box" x="236" y="142" width="28" height="24"/>
<rect class="box" x="236" y="118" width="28" height="24"/>
<rect class="box" x="236" y="94" width="28" height="24"/>
<rect class="box" x="236" y="70" width="28" height="24"/>
<rect class="box" x="236" y="46" width="28" height="24"/>
<rect class="w5" x="264" y="166" width="28" height="24"/>
<text class="t2" x="278" y="183" text-anchor="middle">E</text>
<rect class="w5" x="264" y="142" width="28" height="24"/>
<text class="t2" x="278" y="159" text-anchor="middle">E</text>
<rect class="w5" x="264" y="118" width="28" height="24"/>
<text class="t2" x="278" y="135" text-anchor="middle">E</text>
<rect class="w5" x="264" y="94" width="28" height="24"/>
<text class="t2" x="278" y="111" text-anchor="middle">E</text>
<rect class="w5" x="264" y="70" width="28" height="24"/>
<text class="t2" x="278" y="87" text-anchor="middle">E</text>
<rect class="w5" x="264" y="46" width="28" height="24"/>
<text class="t2" x="278" y="63" text-anchor="middle">E</text>
<rect class="box" x="292" y="166" width="28" height="24"/>
<rect class="box" x="292" y="142" width="28" height="24"/>
<rect class="box" x="292" y="118" width="28" height="24"/>
<rect class="box" x="292" y="94" width="28" height="24"/>
<rect class="box" x="292" y="70" width="28" height="24"/>
<rect class="box" x="292" y="46" width="28" height="24"/>
<rect class="w1" x="410" y="166" width="28" height="24"/>
<text class="t2" x="424" y="183" text-anchor="middle">A</text>
<rect class="w1" x="410" y="142" width="28" height="24"/>
<text class="t2" x="424" y="159" text-anchor="middle">A</text>
<rect class="w2" x="410" y="118" width="28" height="24"/>
<text class="t2" x="424" y="135" text-anchor="middle">B</text>
<rect class="w3" x="410" y="94" width="28" height="24"/>
<text class="t2" x="424" y="111" text-anchor="middle">C</text>
<rect class="w4" x="410" y="70" width="28" height="24"/>
<text class="t2" x="424" y="87" text-anchor="middle">D</text>
<rect class="w5" x="410" y="46" width="28" height="24"/>
<text class="t2" x="424" y="63" text-anchor="middle">E</text>
<rect class="w1" x="438" y="166" width="28" height="24"/>
<text class="t2" x="452" y="183" text-anchor="middle">A</text>
<rect class="w1" x="438" y="142" width="28" height="24"/>
<text class="t2" x="452" y="159" text-anchor="middle">A</text>
<rect class="w2" x="438" y="118" width="28" height="24"/>
<text class="t2" x="452" y="135" text-anchor="middle">B</text>
<rect class="w3" x="438" y="94" width="28" height="24"/>
<text class="t2" x="452" y="111" text-anchor="middle">C</text>
<rect class="w4" x="438" y="70" width="28" height="24"/>
<text class="t2" x="452" y="87" text-anchor="middle">D</text>
<rect class="w5" x="438" y="46" width="28" height="24"/>
<text class="t2" x="452" y="63" text-anchor="middle">E</text>
<rect class="w1" x="466" y="166" width="28" height="24"/>
<text class="t2" x="480" y="183" text-anchor="middle">A</text>
<rect class="w1" x="466" y="142" width="28" height="24"/>
<text class="t2" x="480" y="159" text-anchor="middle">A</text>
<rect class="w2" x="466" y="118" width="28" height="24"/>
<text class="t2" x="480" y="135" text-anchor="middle">B</text>
<rect class="w3" x="466" y="94" width="28" height="24"/>
<text class="t2" x="480" y="111" text-anchor="middle">C</text>
<rect class="w4" x="466" y="70" width="28" height="24"/>
<text class="t2" x="480" y="87" text-anchor="middle">D</text>
<rect class="w5" x="466" y="46" width="28" height="24"/>
<text class="t2" x="480" y="63" text-anchor="middle">E</text>
<rect class="w1" x="494" y="166" width="28" height="24"/>
<text class="t2" x="508" y="183" text-anchor="middle">A</text>
<rect class="w1" x="494" y="142" width="28" height="24"/>
<text class="t2" x="508" y="159" text-anchor="middle">A</text>
<rect class="w2" x="494" y="118" width="28" height="24"/>
<text class="t2" x="508" y="135" text-anchor="middle">B</text>
<rect class="w3" x="494" y="94" width="28" height="24"/>
<text class="t2" x="508" y="111" text-anchor="middle">C</text>
<rect class="w4" x="494" y="70" width="28" height="24"/>
<text class="t2" x="508" y="87" text-anchor="middle">D</text>
<rect class="w5" x="494" y="46" width="28" height="24"/>
<text class="t2" x="508" y="63" text-anchor="middle">E</text>
<rect class="box" x="522" y="166" width="28" height="24"/>
<rect class="box" x="522" y="142" width="28" height="24"/>
<rect class="box" x="522" y="118" width="28" height="24"/>
<rect class="box" x="522" y="94" width="28" height="24"/>
<rect class="box" x="522" y="70" width="28" height="24"/>
<rect class="box" x="522" y="46" width="28" height="24"/>
<rect class="w1" x="550" y="166" width="28" height="24"/>
<text class="t2" x="564" y="183" text-anchor="middle">A</text>
<rect class="w1" x="550" y="142" width="28" height="24"/>
<text class="t2" x="564" y="159" text-anchor="middle">A</text>
<rect class="w2" x="550" y="118" width="28" height="24"/>
<text class="t2" x="564" y="135" text-anchor="middle">B</text>
<rect class="w3" x="550" y="94" width="28" height="24"/>
<text class="t2" x="564" y="111" text-anchor="middle">C</text>
<rect class="w4" x="550" y="70" width="28" height="24"/>
<text class="t2" x="564" y="87" text-anchor="middle">D</text>
<rect class="w4" x="550" y="46" width="28" height="24"/>
<text class="t2" x="564" y="63" text-anchor="middle">D</text>
<rect class="w1" x="578" y="166" width="28" height="24"/>
<text class="t2" x="592" y="183" text-anchor="middle">A</text>
<rect class="w1" x="578" y="142" width="28" height="24"/>
<text class="t2" x="592" y="159" text-anchor="middle">A</text>
<rect class="w2" x="578" y="118" width="28" height="24"/>
<text class="t2" x="592" y="135" text-anchor="middle">B</text>
<rect class="w3" x="578" y="94" width="28" height="24"/>
<text class="t2" x="592" y="111" text-anchor="middle">C</text>
<rect class="w4" x="578" y="70" width="28" height="24"/>
<text class="t2" x="592" y="87" text-anchor="middle">D</text>
<rect class="w4" x="578" y="46" width="28" height="24"/>
<text class="t2" x="592" y="63" text-anchor="middle">D</text>
<rect class="w1" x="606" y="166" width="28" height="24"/>
<text class="t2" x="620" y="183" text-anchor="middle">A</text>
<rect class="w1" x="606" y="142" width="28" height="24"/>
<text class="t2" x="620" y="159" text-anchor="middle">A</text>
<rect class="w2" x="606" y="118" width="28" height="24"/>
<text class="t2" x="620" y="135" text-anchor="middle">B</text>
<rect class="w3" x="606" y="94" width="28" height="24"/>
<text class="t2" x="620" y="111" text-anchor="middle">C</text>
<rect class="w4" x="606" y="70" width="28" height="24"/>
<text class="t2" x="620" y="87" text-anchor="middle">D</text>
<rect class="w4" x="606" y="46" width="28" height="24"/>
<text class="t2" x="620" y="63" text-anchor="middle">D</text>
<rect class="w1" x="634" y="166" width="28" height="24"/>
<text class="t2" x="648" y="183" text-anchor="middle">A</text>
<rect class="w1" x="634" y="142" width="28" height="24"/>
<text class="t2" x="648" y="159" text-anchor="middle">A</text>
<rect class="w2" x="634" y="118" width="28" height="24"/>
<text class="t2" x="648" y="135" text-anchor="middle">B</text>
<rect class="w3" x="634" y="94" width="28" height="24"/>
<text class="t2" x="648" y="111" text-anchor="middle">C</text>
<rect class="w4" x="634" y="70" width="28" height="24"/>
<text class="t2" x="648" y="87" text-anchor="middle">D</text>
<rect class="w4" x="634" y="46" width="28" height="24"/>
<text class="t2" x="648" y="63" text-anchor="middle">D</text>
<rect class="box" x="662" y="166" width="28" height="24"/>
<rect class="box" x="662" y="142" width="28" height="24"/>
<rect class="box" x="662" y="118" width="28" height="24"/>
<rect class="box" x="662" y="94" width="28" height="24"/>
<rect class="box" x="662" y="70" width="28" height="24"/>
<rect class="box" x="662" y="46" width="28" height="24"/>
<text class="t2" x="40" y="212">time</text>
<path class="edge" d="M74 208H320" marker-end="url(#wl-o)"/>
<text class="t2" x="410" y="212">time</text>
<path class="edge" d="M444 208H690" marker-end="url(#wl-o)"/>
<text class="t2" transform="translate(28 190) rotate(-90)">subcarriers</text>
</svg>
<figcaption>Five clients with small packets. With plain OFDM each transmission takes the whole channel and pays its own preamble, acknowledgement and contention gap (blank columns). OFDMA packs several clients into one transmission and pays that cost once.</figcaption>
</figure>

### Frequency bands and the range/capacity trade-off {#frequency-bands-and-the-rangecapacity-trade-off}

<figure class="fig">
<svg viewBox="0 0 720 286" role="img" aria-label="Radio bands on a logarithmic frequency axis with their widths: 26 MHz at 0.9 GHz, 83.5 MHz at 2.4, about 700 MHz at 5, 1200 MHz at 6, 14 GHz at 60, and cellular low, mid and millimetre-wave bands">
<path class="grid" d="M30 34V236"/>
<text class="t2" x="30" y="254" text-anchor="middle">0.5</text>
<path class="grid" d="M121.5 34V236"/>
<text class="t2" x="121.5" y="254" text-anchor="middle">1</text>
<path class="grid" d="M213 34V236"/>
<text class="t2" x="213" y="254" text-anchor="middle">2</text>
<path class="grid" d="M334 34V236"/>
<text class="t2" x="334" y="254" text-anchor="middle">5</text>
<path class="grid" d="M425.5 34V236"/>
<text class="t2" x="425.5" y="254" text-anchor="middle">10</text>
<path class="grid" d="M517 34V236"/>
<text class="t2" x="517" y="254" text-anchor="middle">20</text>
<path class="grid" d="M638 34V236"/>
<text class="t2" x="638" y="254" text-anchor="middle">50</text>
<path class="axis" d="M30 236H700"/>
<text class="t2" x="365" y="276" text-anchor="middle">frequency (GHz, logarithmic)</text>
<text class="th" x="30" y="24">Unlicensed: Wi-Fi, Bluetooth, IoT</text>
<rect class="w1" x="107.9" y="38" width="3.8" height="26" rx="2"/>
<text class="t2" x="117.6" y="56">0.9: 26 MHz (US)</text>
<rect class="w1" x="237.1" y="38" width="4.5" height="26" rx="2"/>
<text class="t2" x="247.6" y="56">2.4: 83.5 MHz</text>
<rect class="w1" x="337.9" y="72" width="17.8" height="26" rx="2"/>
<text class="t2" x="331.9" y="90" text-anchor="end">5: about 700 MHz</text>
<rect class="w1" x="356.4" y="72" width="24.3" height="26" rx="2"/>
<text class="t2" x="386.7" y="90">6: 1,200 MHz (US)</text>
<rect class="w1" x="655.3" y="104" width="29" height="26" rx="2"/>
<text class="t2" x="649.3" y="122" text-anchor="end">60: 14 GHz</text>
<text class="th" x="30" y="150">Cellular</text>
<rect class="w2" x="54.1" y="158" width="62" height="26" rx="2"/>
<text class="t2" x="122.1" y="176">low band</text>
<rect class="w2" x="242.5" y="158" width="68.5" height="26" rx="2"/>
<text class="t2" x="317" y="176">mid band</text>
<rect class="w2" x="542.4" y="190" width="141.8" height="26" rx="2"/>
<text class="t2" x="536.4" y="208" text-anchor="end">mmWave (FR2)</text>
<rect class="box" x="380.7" y="158" width="161.7" height="26" rx="2"/>
<text class="t2" x="548.4" y="176">FR3: 6G study</text>
</svg>
<figcaption>Where the spectrum is. Bars are drawn to their real edges, but on a logarithmic axis equal lengths mean equal <em>ratios</em>: the short 2.4 GHz bar is 83.5 MHz, the short 60 GHz bar is 14,000 MHz. Range falls as you move right and available bandwidth rises. Allocations vary by country; the EU, for example, opened only 5.945-6.425 GHz of the 6 GHz band to Wi-Fi.</figcaption>
</figure>

Low frequencies diffract around obstacles, pass through walls and are captured by physically larger antennas, but little spectrum exists there. Millimetre waves offer gigahertz of spectrum and are stopped by a hand, a wall or a tree. Operators therefore layer them: low band for coverage, mid band (2.5-4.2 GHz) as the main compromise, and millimetre wave for stadiums and dense streets. The same logic explains why a home network keeps a 2.4 GHz radio next to its 5 and 6 GHz ones.

### MIMO and spatial streams

With several antennas at each end, reflections stop being a nuisance. Each transmit antenna reaches the receive antennas with a different pattern of gains and phases, so the receiver can solve a set of linear equations and separate streams sent at the same time on the same frequency. In rich scattering an $N \times N$ system carries up to $N$ streams at $N$ times the rate. In a clear line of sight with no reflections the equations become nearly identical, and the gain vanishes.

**Beamforming** uses the antennas the other way round. The transmitter adjusts the phase at each antenna so that the waves add up at the intended receiver. **Multi-user MIMO** (MU-MIMO) combines the two and sends different data to several devices at once in separate beams.

## The shared-medium problem

| Method | Who decides when you transmit | Used by |
|-----------|------|---------|
| **Contention** (CSMA/CA) | Nobody. Listen, wait a random time, send | Wi-Fi |
| **Scheduling** (TDMA, OFDMA) | The base station or access point assigns time and frequency | LTE, 5G, optional in Wi-Fi 6 and later |
| **Code division** (CDMA) | Everyone transmits at once with distinct spreading codes | 3G |
| **Space division** (MU-MIMO) | The base station aims separate beams | 4G, 5G, Wi-Fi 5 and later |

A cellular operator owns its spectrum, so one scheduler can plan every microsecond. Wi-Fi runs in unlicensed bands beside equipment it does not control and has to be polite to strangers. The standards borrow from each other: Wi-Fi 6 added scheduled OFDMA, and 5G can operate in unlicensed bands by listening first.

## Wi-Fi: IEEE 802.11 {#wi-fi-ieee-80211}

### How Wi-Fi shares the air: CSMA/CA {#how-wi-fi-shares-the-air-csmaca}

A radio cannot hear a collision while it transmits, because its own signal is far stronger than anything arriving. Wi-Fi therefore tries to avoid collisions and infers the ones that happen, with **carrier-sense multiple access with collision avoidance** (CSMA/CA):

1. **Listen.** The channel must stay idle for a fixed interval (34 µs in the basic scheme at 5 GHz; best-effort traffic on current equipment waits 43 µs).
2. **Back off.** Pick a random whole number from 0 to 15 and count down one per 9 µs slot, pausing whenever someone else transmits.
3. **Send, and wait for the ACK.** The receiver confirms every unicast transmission. If no ACK arrives, assume a collision, double the range of the random number (up to 1,023) and try again.

{% include lab.html id="csma-ca" title="Where the airtime goes" caption="Set the link rate to 54 Mb/s, then raise it. The preamble, the gaps and the ACK take the same time at any speed, so with one packet per transmission a 1.2 Gb/s link delivers only 67 Mb/s to eight stations. Now raise the packets per transmission. Finally set 50 stations and 64 packets and switch RTS/CTS on: collisions become cheap." %}

The lab shows why the headline rate and the measured rate differ so much. A 1,500-byte packet at 1.2 Gb/s takes 10 µs, while the fixed costs around it add up to more than 100 µs. Wi-Fi since 802.11n relies on **frame aggregation**, sending many packets behind one preamble with one block acknowledgement. OFDMA applies the same idea across several clients.

<figure class="fig fig--small">
<svg viewBox="0 0 580 260" role="img" aria-label="Stations A and B are both in range of an access point between them but out of range of each other, so their frames collide at the access point">
<defs><marker id="wl-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<circle class="s1" cx="200" cy="130" r="112" stroke-dasharray="5 5"/>
<circle class="s2" cx="380" cy="130" r="112" stroke-dasharray="5 5"/>
<rect class="box" x="255" y="108" width="70" height="44" rx="5"/>
<text class="th" x="290" y="135" text-anchor="middle">AP</text>
<circle class="f1" cx="200" cy="130" r="13"/>
<text class="inv th" x="200" y="135" text-anchor="middle">A</text>
<circle class="f2" cx="380" cy="130" r="13"/>
<text class="inv th" x="380" y="135" text-anchor="middle">B</text>
<path class="edge" d="M215 130H252" marker-end="url(#wl-h)"/>
<path class="edge" d="M365 130H328" marker-end="url(#wl-h)"/>
<text class="t2" x="170" y="64" text-anchor="middle">A's range</text>
<text class="t2" x="410" y="64" text-anchor="middle">B's range</text>
<path class="edge dash" d="M290 154V232"/>
<text class="th" x="290" y="250" text-anchor="middle">frames collide here</text>
<text class="t2" x="160" y="170" text-anchor="middle">cannot hear B</text>
<text class="t2" x="422" y="170" text-anchor="middle">cannot hear A</text>
</svg>
<figcaption>The hidden-node problem. A and B both sense an idle channel because neither can hear the other, and their frames collide at the only place that matters, the receiver.</figcaption>
</figure>

**RTS/CTS** deals with the hidden node. The sender first transmits a short Request To Send, and the access point answers with a Clear To Send that both stations hear, announcing how long the channel will be busy. A collision now wastes only a short RTS.

### The 802.11 standard generations

| IEEE name | Wi-Fi name | Year | Bands (GHz) | Maximum PHY rate | What was new |
|-----------|-----------|------|-------|--------------|-------------|
| 802.11b | | 1999 | 2.4 | 11 Mb/s | First mass-market version |
| 802.11a/g | | 1999/2003 | 5 / 2.4 | 54 Mb/s | OFDM |
| 802.11n | Wi-Fi 4 | 2009 | 2.4, 5 | 600 Mb/s | MIMO, 40 MHz channels, aggregation |
| 802.11ac | Wi-Fi 5 | 2013 | 5 | 6.9 Gb/s | 160 MHz, 256-QAM, downlink MU-MIMO |
| 802.11ax | Wi-Fi 6, 6E | 2019/2020 | 2.4, 5, 6 | 9.6 Gb/s | OFDMA, 1024-QAM, uplink MU-MIMO, 6 GHz |
| 802.11be | Wi-Fi 7 | 2024 | 2.4, 5, 6 | 23 Gb/s | 320 MHz, 4096-QAM, multi-link operation |
| 802.11bn | Wi-Fi 8 | 2028 (draft 2 in 2026) | 2.4, 5, 6 | As Wi-Fi 7 | Reliability, coordination between access points |

Years are the first certification or IEEE approval. Maximum rates assume eight spatial streams (four for Wi-Fi 4) in the widest channel. The "46 Gb/s" often quoted for Wi-Fi 7 assumes 16 streams, which the final amendment does not include. Phones and laptops normally have two streams, so divide by four before comparing with anything you can measure.

**Multi-link operation** (MLO) is the change in Wi-Fi 7 that matters most day to day. One association spans several bands, and frames go out on whichever link is free, which cuts the long tail of delay. **Wider channels** are less of a gift than they look: the 6 GHz band in the United States holds 59 channels of 20 MHz but only three non-overlapping ones of 320 MHz. In an apartment block, a narrower channel that no neighbour uses beats a wide one that several share.

**Wi-Fi 8** aims at the bad moments instead of the peak. Its design targets are at least 25% better throughput at a given poor SNR, 25% lower 95th-percentile latency and 25% less packet loss when roaming between access points, mostly through neighbouring access points that coordinate. Draft 2.0 went to a working-group ballot in July 2026, and the IEEE schedule predicts final approval in May 2028.

## Wi-Fi security: WPA2 and WPA3 {#wi-fi-security-wpa2-and-wpa3}

Anyone in range can record the traffic, so encryption has to happen on the link itself.

| Standard | Year | Encryption | Status |
|----------|------|------------|--------|
| WEP | 1997 | RC4, 40/104-bit | Broken: key recovered in minutes |
| WPA | 2003 | RC4 with TKIP | Stopgap, deprecated |
| WPA2 | 2004 | AES-CCMP | Sound cipher; weak passphrases can be cracked offline |
| WPA3 | 2018 | AES with SAE key agreement | Current; required in the 6 GHz band |

### WPA2 and the 4-way handshake {#wpa2-and-the-4-way-handshake}

In WPA2-Personal every device derives the same **pairwise master key** (PMK) from the passphrase. The 4-way handshake then mixes the PMK with a random number from each side to get a fresh session key, the **PTK**:

```mermaid
sequenceDiagram
    participant C as Client
    participant AP as Access point
    Note over C,AP: Both already know the PMK
    AP->>C: 1. AP nonce
    Note over C: derive PTK
    C->>AP: 2. client nonce + integrity code
    Note over AP: derive the same PTK, check the code
    AP->>C: 3. group key, encrypted
    C->>AP: 4. confirmation
    Note over C,AP: Traffic encrypted with the PTK
```

The weakness is in message 2. An eavesdropper who records the nonces and the integrity code can test passphrases at home: derive the key for each guess, compute the code, compare. No further contact with the network is needed, so the only defence is a long random passphrase. A separate flaw, **KRACK** (2017), replayed message 3 to make clients reinstall a key they had already used and reset its packet counter. The weakness was in the Wi-Fi standard itself, so nearly every correct implementation had it; software updates that refuse to reinstall a key in use closed it.

**WPA2-Enterprise** avoids the shared passphrase. Each user authenticates through 802.1X against a RADIUS server, gets an individual PMK, and can be revoked alone.

### WPA3 and SAE

WPA3-Personal inserts a password-authenticated key exchange, **Simultaneous Authentication of Equals** (SAE), before the 4-way handshake. It changes two things:

- **Offline guessing stops working.** The recorded exchange reveals nothing that can be checked against a guess. Each guess costs one live attempt, which the access point can rate-limit.
- **Forward secrecy.** Learning the password later does not decrypt sessions recorded earlier.

The **Dragonblood** attacks (2019) found timing leaks in how early implementations mapped the password to a curve point, and downgrades against transition mode, in which one network accepts both WPA2 and WPA3. The *hash-to-element* method fixes the first and is mandatory in the 6 GHz band. For the second, the remedy is to turn transition mode off once old devices are gone.

WPA3 also makes **protected management frames** mandatory, which stops an outsider from forging "deauthenticate" messages to disconnect people. **OWE** (Opportunistic Wireless Encryption) encrypts open networks such as those in cafés without a password. It defeats passive listening but does not prove who runs the access point.

> For VPNs, threat models and zero trust, see [Performance, QoS & Security](performance-and-security.html) and [Cybersecurity](../cybersecurity/).

## Cellular evolution: from 1G to 5G {#cellular-evolution-from-1g-to-5g}

A cellular network divides an area into **cells** and reuses the same frequencies again and again, so adding capacity largely means adding smaller cells.

| Generation | Decade | New capability | How the air is shared |
|-----|-----|---------------------|----------------|
| 1G | 1980s | Analogue voice | FDMA |
| 2G (GSM) | 1990s | Digital voice, SMS | TDMA |
| 3G (UMTS) | 2000s | Mobile data | CDMA |
| 4G (LTE) | 2010s | All-IP broadband; voice becomes packets | OFDMA, MIMO |
| 5G (NR) | 2020s | Wide channels, low latency, massive IoT | OFDMA, massive MIMO |
| 6G | about 2030 | Sensing, AI in the air interface | In study |

3GPP writes the standards as numbered releases. Release 15 (2018) was the first for 5G. Releases 18 and 19 make up **5G-Advanced**, with machine learning for beam management and positioning, energy saving and better satellite access. Release 20 studies 6G, and Release 21 will hold its first specifications; the schedule is in [Modern Architecture](modern-architecture.html#6g).

### The three 5G use-case pillars

The ITU's IMT-2020 requirements describe three services that pull the design in different directions:

| Service | Target | Example |
|---|---|---|
| **eMBB**, enhanced mobile broadband | 20 Gb/s peak downlink per cell | Video, fixed wireless access |
| **URLLC**, ultra-reliable low latency | 1 ms one way across the radio, 99.999% delivered | Factory control |
| **mMTC**, massive machine-type | 1,000,000 devices per km² | Meters, sensors |

These are laboratory requirements under ideal conditions, not what a subscriber sees.

### How 5G achieves its gains

- **Wider carriers.** Up to 100 MHz below 7 GHz and 400 MHz in millimetre wave (more in the bands above 52 GHz), against 20 MHz in LTE.
- **Massive MIMO.** Panels with 64 or more antenna elements steer narrow beams and serve many users on the same frequencies at once.
- **Flexible numerology.** Subcarrier spacing can be 15, 30, 60 or 120 kHz. Each doubling halves the 14-symbol slot, from 1 ms at 15 kHz to 0.125 ms at 120 kHz, which shortens the wait to transmit.
- **A split base station.** The gNB divides into a radio unit at the antenna, a distributed unit for time-critical processing, and a centralised unit for the rest. **O-RAN** specifies open interfaces between them so that vendors can be mixed.

### Non-standalone vs. standalone 5G

Most operators began with **non-standalone** (NSA) 5G: a 5G radio adds capacity while an LTE base station keeps control and the 4G core sits behind both. It brought speed quickly and none of the new core features. **Standalone** (SA) 5G connects the 5G radio to a 5G core. Slicing, the full low-latency path and RedCap devices all need it.

## The 5G core (5GC) and service-based architecture {#the-5g-core-5gc-and-service-based-architecture}

<figure class="fig fig--wide">
<svg viewBox="0 0 720 326" role="img" aria-label="5G core. Control functions NSSF, NRF, PCF, UDM, AUSF, AMF and SMF share a service bus. The device connects by radio to the gNB, then the UPF, then the internet. The AMF controls the gNB over N2 and the SMF controls the UPF over N4">
<defs><marker id="wl-c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="w1" x="170" y="34" width="94" height="46" rx="5"/>
<text class="th" x="217" y="54" text-anchor="middle">NSSF</text><text class="t2" x="217" y="71" text-anchor="middle">slices</text>
<path class="edge" d="M217 80V112"/>
<rect class="w1" x="276" y="34" width="94" height="46" rx="5"/>
<text class="th" x="323" y="54" text-anchor="middle">NRF</text><text class="t2" x="323" y="71" text-anchor="middle">registry</text>
<path class="edge" d="M323 80V112"/>
<rect class="w1" x="382" y="34" width="94" height="46" rx="5"/>
<text class="th" x="429" y="54" text-anchor="middle">PCF</text><text class="t2" x="429" y="71" text-anchor="middle">policy</text>
<path class="edge" d="M429 80V112"/>
<rect class="w1" x="488" y="34" width="94" height="46" rx="5"/>
<text class="th" x="535" y="54" text-anchor="middle">UDM</text><text class="t2" x="535" y="71" text-anchor="middle">subscribers</text>
<path class="edge" d="M535 80V112"/>
<rect class="w1" x="594" y="34" width="94" height="46" rx="5"/>
<text class="th" x="641" y="54" text-anchor="middle">AUSF</text><text class="t2" x="641" y="71" text-anchor="middle">authentication</text>
<path class="edge" d="M641 80V112"/>
<path class="s1" d="M170 112H688"/>
<text class="t2" x="20" y="108">service bus</text>
<text class="t2" x="20" y="124">(HTTP/2, JSON)</text>
<path class="edge" d="M120 112H168"/>
<rect class="w1" x="170" y="146" width="130" height="48" rx="5"/>
<text class="th" x="235" y="167" text-anchor="middle">AMF</text><text class="t2" x="235" y="184" text-anchor="middle">access, mobility</text>
<path class="edge" d="M235 112V146"/>
<rect class="w1" x="420" y="146" width="130" height="48" rx="5"/>
<text class="th" x="485" y="167" text-anchor="middle">SMF</text><text class="t2" x="485" y="184" text-anchor="middle">sessions</text>
<path class="edge" d="M485 112V146"/>
<path class="edge dash" d="M20 222H700"/>
<text class="t2" x="700" y="212" text-anchor="end">control plane</text>
<text class="t2" x="700" y="240" text-anchor="end">user plane</text>
<rect class="box" x="20" y="262" width="90" height="48" rx="5"/>
<text class="th" x="65" y="283" text-anchor="middle">Device</text><text class="t2" x="65" y="300" text-anchor="middle">UE</text>
<rect class="box" x="190" y="262" width="90" height="48" rx="5"/>
<text class="th" x="235" y="283" text-anchor="middle">gNB</text><text class="t2" x="235" y="300" text-anchor="middle">radio</text>
<rect class="w2" x="420" y="262" width="130" height="48" rx="5"/>
<text class="th" x="485" y="283" text-anchor="middle">UPF</text><text class="t2" x="485" y="300" text-anchor="middle">forwards packets</text>
<rect class="box" x="610" y="262" width="90" height="48" rx="5"/>
<text class="th" x="655" y="283" text-anchor="middle">Internet</text><text class="t2" x="655" y="300" text-anchor="middle">data network</text>
<path class="s2" d="M110 286H188" marker-end="url(#wl-c)"/>
<path class="s2" d="M280 286H418" marker-end="url(#wl-c)"/>
<path class="s2" d="M550 286H608" marker-end="url(#wl-c)"/>
<path class="edge" d="M235 262V196" marker-start="url(#wl-c)" marker-end="url(#wl-c)"/>
<text class="t2" x="242" y="254">N2</text>
<path class="edge" d="M485 196V260" marker-start="url(#wl-c)" marker-end="url(#wl-c)"/>
<text class="t2" x="492" y="254">N4</text>
<text class="t2" x="149" y="304" text-anchor="middle"></text>
<text class="t2" x="349" y="304" text-anchor="middle">N3 tunnel</text>
<text class="t2" x="579" y="304" text-anchor="middle">N6</text>
<path class="edge dash" d="M65 262V170H168" marker-end="url(#wl-c)"/>
<text class="t2" x="72" y="164">N1 signalling</text>
</svg>
<figcaption>User packets cross only the bottom row. Everything above the dashed line is control software: functions find each other through the NRF and call each other over one HTTP bus, while the SMF programs forwarding rules into the UPF over N4. A UPF can therefore sit at a factory while the control plane stays in a central data centre.</figcaption>
</figure>

| Function | Role |
|----------|------|
| **AMF** | Registration, connection and mobility signalling |
| **SMF** | Sets up data sessions, assigns IP addresses, programs the UPF |
| **UPF** | Forwards user packets, enforces QoS, counts usage |
| **AUSF**, **UDM** | Authentication; subscriber profiles and credentials |
| **PCF** | Policy: QoS and charging rules |
| **NRF** | Registry in which functions find each other |
| **NSSF** | Chooses the slice for a session |

When a phone opens a data session, it asks the AMF over N1; the AMF passes the request to an SMF; the SMF checks policy with the PCF, picks a UPF and installs forwarding rules over N4; and the AMF tells the gNB where to send the tunnel. From then on packets flow device, gNB, UPF, internet without touching the control plane. These functions usually run as containers, as described under [network function virtualization](programmable-networks.html#network-function-virtualization).

### Network slicing

A **slice** is a logical network with its own functions, policy and share of radio resources, identified end to end. A factory can have a slice whose UPF sits on its premises and whose radio resources are reserved, while the public uses another on the same towers. Isolation in the core is easy, since it means separate software instances. Isolation on the radio is the hard part: spectrum held back for one slice is capacity taken from the rest, so guarantees have a price.

## Mobility management

### Handover

While a connection is active, the device measures neighbouring cells and reports to its serving cell. The network decides when to move it, prepares the target cell, and then orders the switch:

```mermaid
sequenceDiagram
    participant UE as Device
    participant S as Source cell
    participant T as Target cell
    participant Core as 5G core
    UE->>S: Measurement report: target stronger
    S->>T: Handover request
    T-->>S: Accepted, resources reserved
    S->>UE: Switch to target
    S->>T: Forward packets in flight
    UE->>T: Connect
    T->>Core: Path switch: send data here
```

The delicate part is *when*. Signal strength fluctuates as buildings shadow the path, so near the boundary the stronger cell changes every few metres.

<figure class="fig">
<svg viewBox="0 0 680 328" role="img" aria-label="Simulated signal strength from two cells along a walk, and which cell serves the device under a naive rule and under a rule with hysteresis">
<path class="grid" d="M60 30H600"/>
<text class="t2" x="54" y="34" text-anchor="end">−80</text>
<path class="grid" d="M60 86.66666666666666H600"/>
<text class="t2" x="54" y="90.7" text-anchor="end">−90</text>
<path class="grid" d="M60 143.33333333333331H600"/>
<text class="t2" x="54" y="147.3" text-anchor="end">−100</text>
<path class="grid" d="M60 200H600"/>
<text class="t2" x="54" y="204" text-anchor="end">−110</text>
<text class="t2" x="4" y="16">signal (dBm)</text>
<path class="axis" d="M60 200H600"/>
<path class="s1" d="M60 54.2L65.4 58.9L70.8 54.3L76.2 64.1L81.6 80.7L87 86.1L92.4 90.3L97.8 93.2L103.2 95L108.6 83.5L114 87.7L119.4 95.1L124.8 89.8L130.2 100.1L135.6 80.9L141 89.2L146.4 84.4L151.8 70.7L157.2 81.2L162.6 74.6L168 81.2L173.4 79.2L178.8 71.4L184.2 78.9L189.6 76.2L195 71.4L200.4 73L205.8 73.5L211.2 69.5L216.6 88.3L222 73.6L227.4 93.1L232.8 107L238.2 106.2L243.6 95.2L249 104.1L254.4 112.2L259.8 114.2L265.2 118.1L270.6 120.8L276 123.5L281.4 120.3L286.8 115.9L292.2 102.7L297.6 96.9L303 102.7L308.4 99.4L313.8 86.9L319.2 92.9L324.6 96.8L330 96.8L335.4 91.6L340.8 98.7L346.2 97.7L351.6 90.4L357 99.3L362.4 114.4L367.8 103.7L373.2 111.4L378.6 103.3L384 98.7L389.4 88.4L394.8 82.5L400.2 85.9L405.6 93.3L411 109L416.4 109.9L421.8 105.6L427.2 113.3L432.6 128.7L438 129.1L443.4 129.6L448.8 140.8L454.2 135L459.6 126.4L465 126.4L470.4 129.6L475.8 140.2L481.2 133.6L486.6 135.3L492 151L497.4 157.7L502.8 160.1L508.2 165.7L513.6 164.8L519 167.3L524.4 168.5L529.8 160.1L535.2 143.6L540.6 150.9L546 142.2L551.4 152.9L556.8 151.2L562.2 147.7L567.6 137.3L573 129.9L578.4 123L583.8 139.8L589.2 143.5L594.6 150.4L600 153.1"/>
<path class="s2" d="M60 140.9L65.4 151.9L70.8 151.8L76.2 143L81.6 137L87 135.9L92.4 128.2L97.8 125L103.2 129.9L108.6 125.5L114 124.1L119.4 131.3L124.8 147.2L130.2 134.4L135.6 124L141 127.5L146.4 130.7L151.8 138.7L157.2 144.2L162.6 145.5L168 146.1L173.4 149.7L178.8 132.5L184.2 128.4L189.6 117.1L195 114.5L200.4 113.1L205.8 108.7L211.2 101.4L216.6 99L222 106.3L227.4 105L232.8 93.7L238.2 83L243.6 78.2L249 75.7L254.4 73.5L259.8 79.6L265.2 80L270.6 79.1L276 71.3L281.4 67.7L286.8 73.2L292.2 70.5L297.6 74.6L303 88L308.4 92.5L313.8 94.4L319.2 99.1L324.6 109.5L330 107.8L335.4 84L340.8 83.5L346.2 84.2L351.6 81.7L357 83.6L362.4 91.3L367.8 106L373.2 105.1L378.6 99.3L384 102.4L389.4 108.1L394.8 88L400.2 91.1L405.6 91.9L411 105.7L416.4 110L421.8 110.5L427.2 104.4L432.6 112.1L438 106.4L443.4 112.5L448.8 94.2L454.2 92.7L459.6 89.5L465 101.5L470.4 102.7L475.8 107.8L481.2 108.9L486.6 117.9L492 122.6L497.4 110.4L502.8 100.7L508.2 89.6L513.6 91.9L519 97.7L524.4 100.3L529.8 110.1L535.2 107.2L540.6 103.6L546 84.6L551.4 71.5L556.8 63L562.2 62.3L567.6 63.2L573 43.1L578.4 31.9L583.8 21.6L589.2 25.8L594.6 30.5L600 31.7"/>
<text x="606" y="157.1">cell A</text>
<text x="606" y="35.7">cell B</text>
<rect class="f1" x="60" y="232" width="172.8" height="16"/>
<rect class="f2" x="232.8" y="232" width="81" height="16"/>
<rect class="f1" x="313.8" y="232" width="21.6" height="16"/>
<rect class="f2" x="335.4" y="232" width="32.4" height="16"/>
<rect class="f1" x="367.8" y="232" width="5.4" height="16"/>
<rect class="f2" x="373.2" y="232" width="10.8" height="16"/>
<rect class="f1" x="384" y="232" width="21.6" height="16"/>
<rect class="f2" x="405.6" y="232" width="10.8" height="16"/>
<rect class="f1" x="416.4" y="232" width="10.8" height="16"/>
<rect class="f2" x="427.2" y="232" width="172.8" height="16"/>
<text class="t2" x="60" y="226">always use the stronger cell: 9 handovers</text>
<rect class="f1" x="60" y="278" width="194.4" height="16"/>
<rect class="f2" x="254.4" y="278" width="345.6" height="16"/>
<text class="t2" x="60" y="272">3 dB better, held for 4 samples: 1 handover</text>
<text class="t2" x="60" y="318">cell A</text>
<text class="t2" x="600" y="318" text-anchor="end">cell B</text>
<text class="t2" x="330" y="318" text-anchor="middle">distance walked, 500 m</text>
</svg>
<figcaption>Simulated walk between two cells 1 km apart (path loss exponent 3.5, 3 dB shadow fading). Coloured bars show the serving cell. Choosing the stronger cell at every sample causes 9 handovers; requiring a margin and a hold time, as real networks do, leaves 1.</figcaption>
</figure>

Too eager and the device ping-pongs, with a short interruption each time. Too cautious and the link dies before the command arrives. Two additions in Release 16 help. **Conditional handover** prepares targets in advance and lets the device switch by itself when a condition is met. **Dual active protocol stack** handover keeps the old link until the new one works, for almost no interruption.

### Locating an idle device: tracking areas and paging {#locating-an-idle-device-tracking-areas-and-paging}

An idle phone sleeps almost all the time and does not tell the network which cell it is in. Cells are grouped into **tracking areas**, and the phone reports only when it leaves the areas it was given. When a call or packet arrives, the network **pages** all cells in those areas and the phone answers on its next wake-up. Larger areas mean fewer reports and more paging; operators tune the balance.

### Roaming

Abroad, the visited network asks the subscriber's home network to authenticate the device and return its profile, then bills the home operator. Traffic either returns home before reaching the internet, which adds delay, or breaks out locally.

### Wi-Fi roaming

In Wi-Fi the *client* decides when to change access points, which is why a laptop may cling to a distant one. Three amendments help: **802.11k** tells the client which neighbours exist, **802.11v** lets the network suggest a move, and **802.11r** prepares keys in advance so that rejoining takes tens of milliseconds instead of a full authentication.

## Satellite and non-terrestrial networks

- **Dedicated terminals.** Starlink, Eutelsat OneWeb and Amazon Leo (called Project Kuiper until November 2025) fly in low Earth orbit at roughly 500-1,200 km. Light covers 550 km up and down in under 4 ms, and practical round trips are a few tens of milliseconds. A geostationary satellite at 35,786 km cannot do better than about 480 ms for a round trip, and typically takes around 600 ms.
- **Direct to phone.** 3GPP Release 17 added **non-terrestrial networks** (NTN), which handle the Doppler shift and delay of a satellite moving at 7.5 km/s. T-Mobile's T-Satellite takes another route: Starlink satellites imitate an ordinary LTE cell, so existing phones work unchanged. It opened in the United States in July 2025 with text messaging and has since added data for selected apps. A satellite cell covers a huge area with little capacity, so these services fill gaps in coverage and do not replace towers.

Long delay combined with non-congestion loss is hard on loss-based [congestion control](transport-and-protocols.html#congestion-control).

## Edge and IoT considerations {#edge--iot-considerations}

### Edge computing

Light in fibre covers about 200 km per millisecond, so a server 1,000 km away adds at least 10 ms to every round trip however good the radio is. The low latency of 5G is only visible to applications whose server is close. **Multi-access edge computing** (MEC) puts servers beside a local UPF, for uses such as machine control, video analytics and rendering for headsets.

### IoT connectivity trade-offs

A sensor wants years on one battery, long range and a few bytes a day. Receiver sensitivity explains the options: noise power is proportional to bandwidth, so a narrower and slower signal reaches further on the same transmit power.

| Technology | Spectrum | Range | Rate | Typical use |
|------------|----------|-------|------|----------|
| Bluetooth LE | 2.4 GHz, unlicensed | 10-100 m | 1-2 Mb/s | Wearables, beacons, audio |
| Zigbee, Thread | 2.4 GHz, unlicensed (802.15.4) | 10-100 m per hop, mesh | 250 kb/s | Smart home |
| Wi-Fi HaLow (802.11ah) | Below 1 GHz, unlicensed | About 1 km | 150 kb/s and up | Cameras, sensors |
| LoRaWAN | Below 1 GHz, unlicensed | 2-15 km | 0.3-50 kb/s | Agriculture, metering |
| NB-IoT | Licensed, 180 kHz | Kilometres, deep indoors | Tens of kb/s | Static meters |
| LTE-M | Licensed, 1.4 MHz | Kilometres | Up to about 1 Mb/s | Trackers, wearables, voice |
| RedCap (5G Release 17) | Licensed, 20 MHz | Cell range | Tens to about 200 Mb/s | Cameras, industrial sensors, watches |

Battery life comes from sleeping, not from the radio's transmit power alone: NB-IoT and LTE-M devices can agree with the network to be unreachable for hours at a time.

In the home, **Matter** (2022) is an application layer that runs over IP on Wi-Fi, Ethernet or Thread, so devices from different makers understand each other. Bluetooth LE is used to add a new device to the network.

## See also

- [Layers & Addressing](fundamentals.html): what sits above the radio.
- [Transport & Protocols](transport-and-protocols.html): how TCP and QUIC react to a variable link.
- [Modern Architecture](modern-architecture.html#6g): 6G and traffic models.
- [Information & Coding Theory](../../advanced/information-coding-theory/): where the Shannon limit comes from.
- [Programmable Networks](programmable-networks.html): the SDN and NFV ideas behind the 5G core.
