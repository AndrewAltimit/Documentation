---
layout: docs
title: "Computational Complexity Theory"
description: "How much time, memory, randomness or circuitry a problem needs, which of those needs are proved, and why P versus NP is still open."
permalink: /docs/advanced/complexity-theory/
---

Finding a tour through 60 cities by trying every order would take longer than the age of the universe, yet checking that a proposed tour is short takes microseconds. Is that gap between finding and checking real, or have we just not found the right algorithm? That is the P versus NP question, and **computational complexity theory** is the framework that makes it precise. It classifies problems by the resources they need: time, memory, randomness, nondeterminism, circuit size, interaction, or quantum operations.

<figure class="fig">
<svg viewBox="0 0 680 380" role="img" aria-label="Running time against input size on a logarithmic time axis for n log n, n cubed, 1.307 to the n, 2 to the n and n factorial">
<path class="grid" d="M92 34L92 330"/>
<text class="t2" x="92" y="348" text-anchor="middle">0</text>
<path class="grid" d="M185.6 34L185.6 330"/>
<text class="t2" x="185.6" y="348" text-anchor="middle">20</text>
<path class="grid" d="M279.2 34L279.2 330"/>
<text class="t2" x="279.2" y="348" text-anchor="middle">40</text>
<path class="grid" d="M372.8 34L372.8 330"/>
<text class="t2" x="372.8" y="348" text-anchor="middle">60</text>
<path class="grid" d="M466.4 34L466.4 330"/>
<text class="t2" x="466.4" y="348" text-anchor="middle">80</text>
<path class="grid" d="M560 34L560 330"/>
<text class="t2" x="560" y="348" text-anchor="middle">100</text>
<path class="axis" d="M92 330L560 330"/>
<path class="axis" d="M92 330L92 34"/>
<text class="t2" x="326" y="368" text-anchor="middle">input size n</text>
<text class="t2" x="52" y="22">time at 10⁹ steps per second</text>
<path class="grid" d="M92 330L560 330"/>
<text class="t2" x="86" y="334" text-anchor="end">1 ns</text>
<path class="grid" d="M92 280.667L560 280.667"/>
<text class="t2" x="86" y="284.667" text-anchor="end">1 ms</text>
<path class="grid" d="M92 256L560 256"/>
<text class="t2" x="86" y="260" text-anchor="end">1 s</text>
<path class="grid" d="M92 194.34L560 194.34"/>
<text class="t2" x="86" y="198.34" text-anchor="end">1 year</text>
<path class="grid" d="M92 110.972L560 110.972"/>
<text class="t2" x="86" y="114.972" text-anchor="end">age of universe</text>
<path class="grid" d="M92 34L560 34"/>
<text class="t2" x="86" y="38" text-anchor="end">10²⁷ s</text>
<path class="s1" d="M96.7 330.0L99.0 330.5L101.4 327.5L103.7 325.7L106.0 324.4L108.4 323.4L110.7 322.6L113.1 321.9L115.4 321.2L117.7 320.7L120.1 320.2L122.4 319.8L124.8 319.4L127.1 319.0L129.4 318.7L131.8 318.3L134.1 318.0L136.5 317.8L138.8 317.5L141.1 317.2L143.5 317.0L145.8 316.8L148.2 316.6L150.5 316.4L152.8 316.2L155.2 316.0L157.5 315.8L159.9 315.6L162.2 315.5L164.5 315.3L166.9 315.1L169.2 315.0L171.6 314.9L173.9 314.7L176.2 314.6L178.6 314.4L180.9 314.3L183.3 314.2L185.6 314.1L187.9 314.0L190.3 313.8L192.6 313.7L195.0 313.6L197.3 313.5L199.6 313.4L202.0 313.3L204.3 313.2L206.7 313.1L209.0 313.0L211.3 312.9L213.7 312.8L216.0 312.8L218.4 312.7L220.7 312.6L223.0 312.5L225.4 312.4L227.7 312.3L230.1 312.3L232.4 312.2L234.7 312.1L237.1 312.0L239.4 311.9L241.8 311.9L244.1 311.8L246.4 311.7L248.8 311.7L251.1 311.6L253.5 311.5L255.8 311.5L258.1 311.4L260.5 311.3L262.8 311.3L265.2 311.2L267.5 311.2L269.8 311.1L272.2 311.0L274.5 311.0L276.9 310.9L279.2 310.9L281.5 310.8L283.9 310.7L286.2 310.7L288.6 310.6L290.9 310.6L293.2 310.5L295.6 310.5L297.9 310.4L300.3 310.4L302.6 310.3L304.9 310.3L307.3 310.2L309.6 310.2L312.0 310.1L314.3 310.1L316.6 310.0L319.0 310.0L321.3 309.9L323.7 309.9L326.0 309.9L328.3 309.8L330.7 309.8L333.0 309.7L335.4 309.7L337.7 309.6L340.0 309.6L342.4 309.5L344.7 309.5L347.1 309.5L349.4 309.4L351.7 309.4L354.1 309.3L356.4 309.3L358.8 309.3L361.1 309.2L363.4 309.2L365.8 309.1L368.1 309.1L370.5 309.1L372.8 309.0L375.1 309.0L377.5 309.0L379.8 308.9L382.2 308.9L384.5 308.9L386.8 308.8L389.2 308.8L391.5 308.8L393.9 308.7L396.2 308.7L398.5 308.6L400.9 308.6L403.2 308.6L405.6 308.5L407.9 308.5L410.2 308.5L412.6 308.5L414.9 308.4L417.3 308.4L419.6 308.4L421.9 308.3L424.3 308.3L426.6 308.3L429.0 308.2L431.3 308.2L433.6 308.2L436.0 308.1L438.3 308.1L440.7 308.1L443.0 308.1L445.3 308.0L447.7 308.0L450.0 308.0L452.4 307.9L454.7 307.9L457.0 307.9L459.4 307.9L461.7 307.8L464.1 307.8L466.4 307.8L468.7 307.7L471.1 307.7L473.4 307.7L475.8 307.7L478.1 307.6L480.4 307.6L482.8 307.6L485.1 307.6L487.5 307.5L489.8 307.5L492.1 307.5L494.5 307.5L496.8 307.4L499.2 307.4L501.5 307.4L503.8 307.4L506.2 307.3L508.5 307.3L510.9 307.3L513.2 307.3L515.5 307.2L517.9 307.2L520.2 307.2L522.6 307.2L524.9 307.1L527.2 307.1L529.6 307.1L531.9 307.1L534.3 307.0L536.6 307.0L538.9 307.0L541.3 307.0L543.6 306.9L546.0 306.9L548.3 306.9L550.6 306.9L553.0 306.9L555.3 306.8L557.7 306.8L560.0 306.8"/>
<text class="th" x="568" y="310.793">n log n</text>
<path class="s2" d="M96.7 330.0L99.0 325.7L101.4 322.6L103.7 320.2L106.0 318.2L108.4 316.6L110.7 315.1L113.1 313.9L115.4 312.8L117.7 311.7L120.1 310.8L122.4 309.9L124.8 309.2L127.1 308.4L129.4 307.7L131.8 307.1L134.1 306.5L136.5 305.9L138.8 305.3L141.1 304.8L143.5 304.3L145.8 303.8L148.2 303.4L150.5 302.9L152.8 302.5L155.2 302.1L157.5 301.7L159.9 301.4L162.2 301.0L164.5 300.6L166.9 300.3L169.2 300.0L171.6 299.6L173.9 299.3L176.2 299.0L178.6 298.7L180.9 298.5L183.3 298.2L185.6 297.9L187.9 297.6L190.3 297.4L192.6 297.1L195.0 296.9L197.3 296.6L199.6 296.4L202.0 296.2L204.3 296.0L206.7 295.7L209.0 295.5L211.3 295.3L213.7 295.1L216.0 294.9L218.4 294.7L220.7 294.5L223.0 294.3L225.4 294.1L227.7 293.9L230.1 293.7L232.4 293.6L234.7 293.4L237.1 293.2L239.4 293.0L241.8 292.9L244.1 292.7L246.4 292.5L248.8 292.4L251.1 292.2L253.5 292.1L255.8 291.9L258.1 291.8L260.5 291.6L262.8 291.5L265.2 291.3L267.5 291.2L269.8 291.0L272.2 290.9L274.5 290.8L276.9 290.6L279.2 290.5L281.5 290.3L283.9 290.2L286.2 290.1L288.6 290.0L290.9 289.8L293.2 289.7L295.6 289.6L297.9 289.5L300.3 289.3L302.6 289.2L304.9 289.1L307.3 289.0L309.6 288.9L312.0 288.8L314.3 288.6L316.6 288.5L319.0 288.4L321.3 288.3L323.7 288.2L326.0 288.1L328.3 288.0L330.7 287.9L333.0 287.8L335.4 287.7L337.7 287.6L340.0 287.5L342.4 287.4L344.7 287.3L347.1 287.2L349.4 287.1L351.7 287.0L354.1 286.9L356.4 286.8L358.8 286.7L361.1 286.6L363.4 286.5L365.8 286.4L368.1 286.3L370.5 286.2L372.8 286.1L375.1 286.1L377.5 286.0L379.8 285.9L382.2 285.8L384.5 285.7L386.8 285.6L389.2 285.5L391.5 285.4L393.9 285.4L396.2 285.3L398.5 285.2L400.9 285.1L403.2 285.0L405.6 285.0L407.9 284.9L410.2 284.8L412.6 284.7L414.9 284.6L417.3 284.6L419.6 284.5L421.9 284.4L424.3 284.3L426.6 284.3L429.0 284.2L431.3 284.1L433.6 284.0L436.0 284.0L438.3 283.9L440.7 283.8L443.0 283.7L445.3 283.7L447.7 283.6L450.0 283.5L452.4 283.5L454.7 283.4L457.0 283.3L459.4 283.3L461.7 283.2L464.1 283.1L466.4 283.1L468.7 283.0L471.1 282.9L473.4 282.9L475.8 282.8L478.1 282.7L480.4 282.7L482.8 282.6L485.1 282.5L487.5 282.5L489.8 282.4L492.1 282.3L494.5 282.3L496.8 282.2L499.2 282.2L501.5 282.1L503.8 282.0L506.2 282.0L508.5 281.9L510.9 281.9L513.2 281.8L515.5 281.7L517.9 281.7L520.2 281.6L522.6 281.6L524.9 281.5L527.2 281.4L529.6 281.4L531.9 281.3L534.3 281.3L536.6 281.2L538.9 281.2L541.3 281.1L543.6 281.0L546.0 281.0L548.3 280.9L550.6 280.9L553.0 280.8L555.3 280.8L557.7 280.7L560.0 280.7"/>
<text class="th" x="568" y="284.667">n³</text>
<path class="s3" d="M96.7 329.0L99.0 328.6L101.4 328.1L103.7 327.6L106.0 327.1L108.4 326.7L110.7 326.2L113.1 325.7L115.4 325.2L117.7 324.7L120.1 324.3L122.4 323.8L124.8 323.3L127.1 322.8L129.4 322.4L131.8 321.9L134.1 321.4L136.5 320.9L138.8 320.4L141.1 320.0L143.5 319.5L145.8 319.0L148.2 318.5L150.5 318.0L152.8 317.6L155.2 317.1L157.5 316.6L159.9 316.1L162.2 315.7L164.5 315.2L166.9 314.7L169.2 314.2L171.6 313.7L173.9 313.3L176.2 312.8L178.6 312.3L180.9 311.8L183.3 311.4L185.6 310.9L187.9 310.4L190.3 309.9L192.6 309.4L195.0 309.0L197.3 308.5L199.6 308.0L202.0 307.5L204.3 307.1L206.7 306.6L209.0 306.1L211.3 305.6L213.7 305.1L216.0 304.7L218.4 304.2L220.7 303.7L223.0 303.2L225.4 302.8L227.7 302.3L230.1 301.8L232.4 301.3L234.7 300.8L237.1 300.4L239.4 299.9L241.8 299.4L244.1 298.9L246.4 298.5L248.8 298.0L251.1 297.5L253.5 297.0L255.8 296.5L258.1 296.1L260.5 295.6L262.8 295.1L265.2 294.6L267.5 294.1L269.8 293.7L272.2 293.2L274.5 292.7L276.9 292.2L279.2 291.8L281.5 291.3L283.9 290.8L286.2 290.3L288.6 289.8L290.9 289.4L293.2 288.9L295.6 288.4L297.9 287.9L300.3 287.5L302.6 287.0L304.9 286.5L307.3 286.0L309.6 285.5L312.0 285.1L314.3 284.6L316.6 284.1L319.0 283.6L321.3 283.2L323.7 282.7L326.0 282.2L328.3 281.7L330.7 281.2L333.0 280.8L335.4 280.3L337.7 279.8L340.0 279.3L342.4 278.9L344.7 278.4L347.1 277.9L349.4 277.4L351.7 276.9L354.1 276.5L356.4 276.0L358.8 275.5L361.1 275.0L363.4 274.5L365.8 274.1L368.1 273.6L370.5 273.1L372.8 272.6L375.1 272.2L377.5 271.7L379.8 271.2L382.2 270.7L384.5 270.2L386.8 269.8L389.2 269.3L391.5 268.8L393.9 268.3L396.2 267.9L398.5 267.4L400.9 266.9L403.2 266.4L405.6 265.9L407.9 265.5L410.2 265.0L412.6 264.5L414.9 264.0L417.3 263.6L419.6 263.1L421.9 262.6L424.3 262.1L426.6 261.6L429.0 261.2L431.3 260.7L433.6 260.2L436.0 259.7L438.3 259.3L440.7 258.8L443.0 258.3L445.3 257.8L447.7 257.3L450.0 256.9L452.4 256.4L454.7 255.9L457.0 255.4L459.4 255.0L461.7 254.5L464.1 254.0L466.4 253.5L468.7 253.0L471.1 252.6L473.4 252.1L475.8 251.6L478.1 251.1L480.4 250.6L482.8 250.2L485.1 249.7L487.5 249.2L489.8 248.7L492.1 248.3L494.5 247.8L496.8 247.3L499.2 246.8L501.5 246.3L503.8 245.9L506.2 245.4L508.5 244.9L510.9 244.4L513.2 244.0L515.5 243.5L517.9 243.0L520.2 242.5L522.6 242.0L524.9 241.6L527.2 241.1L529.6 240.6L531.9 240.1L534.3 239.7L536.6 239.2L538.9 238.7L541.3 238.2L543.6 237.7L546.0 237.3L548.3 236.8L550.6 236.3L553.0 235.8L555.3 235.4L557.7 234.9L560.0 234.4"/>
<text class="th" x="568" y="238.396">1.307ⁿ</text>
<path class="s4" d="M96.7 327.5L99.0 326.3L101.4 325.0L103.7 323.8L106.0 322.6L108.4 321.3L110.7 320.1L113.1 318.9L115.4 317.6L117.7 316.4L120.1 315.1L122.4 313.9L124.8 312.7L127.1 311.4L129.4 310.2L131.8 309.0L134.1 307.7L136.5 306.5L138.8 305.2L141.1 304.0L143.5 302.8L145.8 301.5L148.2 300.3L150.5 299.1L152.8 297.8L155.2 296.6L157.5 295.3L159.9 294.1L162.2 292.9L164.5 291.6L166.9 290.4L169.2 289.2L171.6 287.9L173.9 286.7L176.2 285.4L178.6 284.2L180.9 283.0L183.3 281.7L185.6 280.5L187.9 279.3L190.3 278.0L192.6 276.8L195.0 275.5L197.3 274.3L199.6 273.1L202.0 271.8L204.3 270.6L206.7 269.4L209.0 268.1L211.3 266.9L213.7 265.6L216.0 264.4L218.4 263.2L220.7 261.9L223.0 260.7L225.4 259.5L227.7 258.2L230.1 257.0L232.4 255.7L234.7 254.5L237.1 253.3L239.4 252.0L241.8 250.8L244.1 249.6L246.4 248.3L248.8 247.1L251.1 245.8L253.5 244.6L255.8 243.4L258.1 242.1L260.5 240.9L262.8 239.7L265.2 238.4L267.5 237.2L269.8 235.9L272.2 234.7L274.5 233.5L276.9 232.2L279.2 231.0L281.5 229.8L283.9 228.5L286.2 227.3L288.6 226.0L290.9 224.8L293.2 223.6L295.6 222.3L297.9 221.1L300.3 219.9L302.6 218.6L304.9 217.4L307.3 216.1L309.6 214.9L312.0 213.7L314.3 212.4L316.6 211.2L319.0 210.0L321.3 208.7L323.7 207.5L326.0 206.2L328.3 205.0L330.7 203.8L333.0 202.5L335.4 201.3L337.7 200.1L340.0 198.8L342.4 197.6L344.7 196.3L347.1 195.1L349.4 193.9L351.7 192.6L354.1 191.4L356.4 190.2L358.8 188.9L361.1 187.7L363.4 186.4L365.8 185.2L368.1 184.0L370.5 182.7L372.8 181.5L375.1 180.3L377.5 179.0L379.8 177.8L382.2 176.5L384.5 175.3L386.8 174.1L389.2 172.8L391.5 171.6L393.9 170.4L396.2 169.1L398.5 167.9L400.9 166.6L403.2 165.4L405.6 164.2L407.9 162.9L410.2 161.7L412.6 160.5L414.9 159.2L417.3 158.0L419.6 156.7L421.9 155.5L424.3 154.3L426.6 153.0L429.0 151.8L431.3 150.6L433.6 149.3L436.0 148.1L438.3 146.8L440.7 145.6L443.0 144.4L445.3 143.1L447.7 141.9L450.0 140.7L452.4 139.4L454.7 138.2L457.0 136.9L459.4 135.7L461.7 134.5L464.1 133.2L466.4 132.0L468.7 130.8L471.1 129.5L473.4 128.3L475.8 127.0L478.1 125.8L480.4 124.6L482.8 123.3L485.1 122.1L487.5 120.9L489.8 119.6L492.1 118.4L494.5 117.1L496.8 115.9L499.2 114.7L501.5 113.4L503.8 112.2L506.2 111.0L508.5 109.7L510.9 108.5L513.2 107.2L515.5 106.0L517.9 104.8L520.2 103.5L522.6 102.3L524.9 101.0L527.2 99.8L529.6 98.6L531.9 97.3L534.3 96.1L536.6 94.9L538.9 93.6L541.3 92.4L543.6 91.1L546.0 89.9L548.3 88.7L550.6 87.4L553.0 86.2L555.3 85.0L557.7 83.7L560.0 82.5"/>
<text class="th" x="568" y="86.4864">2ⁿ</text>
<path class="s5" d="M96.7 330.0L99.0 329.0L101.4 327.5L103.7 325.7L106.0 323.6L108.4 321.2L110.7 318.7L113.1 315.9L115.4 312.9L117.7 309.8L120.1 306.5L122.4 303.1L124.8 299.6L127.1 295.9L129.4 292.1L131.8 288.3L134.1 284.3L136.5 280.2L138.8 276.1L141.1 271.8L143.5 267.5L145.8 263.1L148.2 258.6L150.5 254.1L152.8 249.5L155.2 244.8L157.5 240.0L159.9 235.2L162.2 230.4L164.5 225.5L166.9 220.5L169.2 215.4L171.6 210.4L173.9 205.2L176.2 200.0L178.6 194.8L180.9 189.5L183.3 184.2L185.6 178.8L187.9 173.4L190.3 168.0L192.6 162.5L195.0 156.9L197.3 151.3L199.6 145.7L202.0 140.1L204.3 134.4L206.7 128.6L209.0 122.9L211.3 117.1L213.7 111.2L216.0 105.4L218.4 99.5L220.7 93.5L223.0 87.6L225.4 81.6L227.7 75.6L230.1 69.5L232.4 63.4L234.7 57.3L237.1 51.1L239.4 45.0L241.8 38.8"/>
<text class="th" x="247.76" y="32.7675">n!</text>
</svg>
<figcaption>Why polynomial against exponential is the line that matters. On a log time axis a polynomial flattens out while an exponential is a straight climb. A machine a million times faster divides every time by a million: that adds about 20 to the largest <em>n</em> the 2ⁿ algorithm can handle, but multiplies the reach of the <em>n</em>³ algorithm by 100. The base 1.307 is close to the best rate proved for 3SAT before 2026.</figcaption>
</figure>

Its basic objects are **complexity classes**, the sets of decision problems solvable within a resource bound, and its basic questions ask which classes differ. More time or more memory provably helps. Almost every separation between *different kinds* of resource is open. The page assumes [Turing machines and undecidability](../automata-and-formal-languages/), basic probability and asymptotic notation.

> **2026 changed parts of this page.** Between September and December 2026, AI systems at OpenAI and Anthropic produced proofs that refute the Exponential Time Hypothesis, prove L = RL = BPL, separate VP from VNP, and fix the matrix multiplication exponent at 9/4. Most have machine-checked Lean proofs and specialists treat them as established (see Fortnow's [2026 review](https://blog.computationalcomplexity.org/)), but as of December 2026 most had not been through peer review. They are marked **(2026)** below. None of them settles P versus NP.
{: .warning }

## Overview

<figure class="fig">
<svg viewBox="0 0 720 410" role="img" aria-label="Conjectured landscape: EXP containing PSPACE containing PH containing overlapping NP and coNP with P inside their intersection">
<rect class="box" x="10" y="10" width="700" height="390" rx="16"/>
<text class="th" x="28" y="36">EXP</text>
<text class="t2" x="690" y="36" text-anchor="end">generalized chess</text>
<rect class="w4" x="36" y="50" width="648" height="336" rx="14"/>
<text class="th" x="54" y="76">PSPACE = IP</text>
<text class="t2" x="666" y="76" text-anchor="end">TQBF, generalized Geography</text>
<rect class="w5" x="64" y="90" width="592" height="284" rx="12"/>
<text class="th" x="82" y="116">PH</text>
<text class="t2" x="638" y="116" text-anchor="end">minimum equivalent DNF</text>
<ellipse class="w1" cx="280" cy="240" rx="196" ry="112"/>
<ellipse class="w2" cx="440" cy="240" rx="196" ry="112"/>
<path class="box" d="M360 137.8A196 112 0 0 1 360 342.2A196 112 0 0 1 360 137.8Z"/>
<ellipse class="hot" cx="360" cy="262" rx="72" ry="56"/>
<text class="th" x="190" y="170" text-anchor="middle">NP</text>
<text class="th" x="530" y="170" text-anchor="middle">coNP</text>
<text x="160" y="226" text-anchor="middle">NP-complete</text>
<text class="t2" x="160" y="245" text-anchor="middle">SAT, TSP, clique</text>
<text x="560" y="226" text-anchor="middle">coNP-complete</text>
<text class="t2" x="560" y="245" text-anchor="middle">UNSAT, tautology</text>
<text class="t2" x="360" y="172" text-anchor="middle">factoring,</text>
<text class="t2" x="360" y="188" text-anchor="middle">discrete log</text>
<text class="th" x="360" y="256" text-anchor="middle">P</text>
<text class="t2" x="360" y="275" text-anchor="middle">linear programming,</text>
<text class="t2" x="360" y="290" text-anchor="middle">primality</text>
<text class="t2" x="204" y="300" text-anchor="middle">graph isomorphism</text>
</svg>
<figcaption>The picture most researchers expect, with a representative problem in each region. Every inclusion is proved. The only separation proved among the classes drawn is P ≠ EXP: as far as anyone can prove, all the regions between could collapse.</figcaption>
</figure>

"Open" in the table means neither equality nor separation has been proved.

| Relationship | Status | Belief |
|---|---|---|
| P vs EXP | $\mathrm{P} \subsetneq \mathrm{EXP}$ (time hierarchy) | — |
| L vs PSPACE | $\mathrm{L} \subsetneq \mathrm{PSPACE}$ (space hierarchy) | — |
| NL vs coNL | $\mathrm{NL} = \mathrm{coNL}$ (Immerman-Szelepcsényi) | — |
| PSPACE vs NPSPACE | Equal (Savitch) | — |
| L vs BPL | $\mathrm{L} = \mathrm{RL} = \mathrm{BPL}$ **(2026)** | — |
| NP vs NEXP | $\mathrm{NP} \subsetneq \mathrm{NEXP}$ (nondeterministic time hierarchy) | — |
| IP vs PSPACE | Equal (Shamir) | — |
| P vs NP | Open | $\mathrm{P} \neq \mathrm{NP}$ |
| NP vs coNP | Open | Different |
| P vs PSPACE | Open | $\mathrm{P} \neq \mathrm{PSPACE}$ |
| P vs BPP | Open | $\mathrm{P} = \mathrm{BPP}$ |
| L vs P | Open | $\mathrm{L} \neq \mathrm{P}$ |
| VP vs VNP (algebraic P vs NP) | $\mathrm{VP} \neq \mathrm{VNP}$ **(2026)** | — |
| BPP vs BQP | Open (separated relative to oracles) | $\mathrm{BPP} \neq \mathrm{BQP}$ |
| NP vs P/poly | Open | $\mathrm{NP} \not\subseteq \mathrm{P/poly}$ |

## Models of Computation

Complexity is defined relative to a machine model. The standard choice is the **multi-tape deterministic Turing machine**, which is simple enough to reason about and simulates, and is simulated by, every other reasonable sequential model with polynomial overhead.

**Definition.** A $k$-tape Turing machine is a tuple $M = (Q, \Sigma, \Gamma, \delta, q_0, q_{\mathrm{acc}}, q_{\mathrm{rej}})$ with finite state set $Q$, input alphabet $\Sigma$, tape alphabet $\Gamma \supseteq \Sigma \cup \{\sqcup\}$ (with blank $\sqcup$), and transition function

$$
\delta : Q \times \Gamma^{k} \to Q \times \Gamma^{k} \times \{L, R, S\}^{k}.
$$

In each step the machine reads one symbol per tape, writes one symbol per tape, moves each head left, right, or not at all, and changes state. It halts on entering $q_{\mathrm{acc}}$ or $q_{\mathrm{rej}}$.

A **configuration** records the state, head positions, and non-blank tape contents. The **running time** on input $x$ is the number of steps before halting. For **space**, the input sits on a read-only tape that is not charged, and space is the number of work-tape cells used; this convention makes sublinear classes such as $\mathrm{L} = \mathrm{DSPACE}(\log n)$ meaningful.

**Nondeterminism.** A **nondeterministic Turing machine** (NTM) has a transition *relation*, so a configuration may have several successors and the computation is a tree. The NTM accepts $x$ if *some* branch reaches $q_{\mathrm{acc}}$, and it runs in time $t(n)$ if *every* branch halts within $t(|x|)$ steps. Nondeterminism is not a physical model; it formalizes "a short certificate exists."

**Robustness.** A $k$-tape machine running in time $t(n)$ can be simulated by a one-tape machine in time $O(t(n)^2)$ and by a two-tape machine in time $O(t(n) \log t(n))$ (Hennie-Stearns). Random-access machines with logarithmic-cost arithmetic and Turing machines simulate each other with polynomial overhead. Polynomial time is therefore model-independent. The **extended (strong) Church-Turing thesis** asserts that every physically realizable model is polynomially equivalent to a probabilistic Turing machine; quantum computation, captured by **BQP**, is the main challenge to it (see [Quantum Complexity](#quantum-complexity)).

**Asymptotics and constructibility.** Resources are measured as functions of the input length $n = \lvert x \rvert$ up to constant factors, using $O$, $\Omega$, $\Theta$, and $o$. A bound $t : \mathbb{N} \to \mathbb{N}$ is **time-constructible** if some machine, on input $1^n$, halts in exactly $t(n)$ steps (space-constructible is analogous). All natural bounds ($n \log n$, $n^2$, $2^n$) are constructible; the hierarchy theorems need this so a simulating machine can measure its own budget.

## Time and Space Complexity Classes

For a constructible bound $f$, $\mathrm{DTIME}(f)$ and $\mathrm{NTIME}(f)$ are the languages decided by deterministic and nondeterministic machines in time $O(f(n))$; $\mathrm{DSPACE}(f)$ and $\mathrm{NSPACE}(f)$ are the space analogues. The standard classes are unions over polynomial or exponential bounds.

| Class | Definition | Informal meaning | Typical problem |
|---|---|---|---|
| $\mathrm{L}$ | $\mathrm{DSPACE}(\log n)$ | A constant number of pointers into the input | Undirected connectivity (Reingold 2005) |
| $\mathrm{NL}$ | $\mathrm{NSPACE}(\log n)$ | Guess a path, remember only the current node | Directed $s$-$t$ reachability |
| $\mathrm{P}$ | $\bigcup_k \mathrm{DTIME}(n^k)$ | Efficiently solvable | Linear programming, primality |
| $\mathrm{NP}$ | $\bigcup_k \mathrm{NTIME}(n^k)$ | Efficiently verifiable certificates | SAT, graph coloring |
| $\mathrm{coNP}$ | Complements of NP languages | Efficiently verifiable refutations | Tautology, UNSAT |
| $\mathrm{PSPACE}$ | $\bigcup_k \mathrm{DSPACE}(n^k)$ | Polynomial memory, unbounded time | TQBF, generalized games |
| $\mathrm{EXP}$ | $\bigcup_k \mathrm{DTIME}(2^{n^k})$ | Exponential time | Generalized chess on $n \times n$ boards |
| $\mathrm{NEXP}$ | $\bigcup_k \mathrm{NTIME}(2^{n^k})$ | Exponentially long certificates | Succinct SAT |

### NP as verification

**Definition.** $L \in \mathrm{NP}$ if and only if there is a polynomial $p$ and a polynomial-time deterministic verifier $V$ such that

$$
x \in L \iff \exists\, w \in \{0,1\}^{p(\lvert x \rvert)} :\ V(x, w) = 1 .
$$

The string $w$ is a **certificate** or **witness**, and a nondeterministic machine's branches correspond to guessing it. $\mathrm{SAT} \in \mathrm{NP}$ because a satisfying assignment can be checked in linear time. $\mathrm{coNP}$ swaps the quantifier ($x \in L \iff \forall w,\ V(x,w) = 1$). Problems in $\mathrm{NP} \cap \mathrm{coNP}$ have short proofs of both membership and non-membership; factoring (as a decision problem) and, historically, primality and linear programming are examples, which is one reason such problems are not expected to be NP-complete.

### Known inclusions

```mermaid
flowchart BT
    L["L"] --> NL["NL"]
    NL --> P["P"]
    P --> NP["NP"]
    P --> coNP["coNP"]
    P --> BPP["BPP"]
    NP --> S2["Σ2 ∩ Π2 level of PH"]
    coNP --> S2
    BPP --> S2
    BPP --> BQP["BQP"]
    NP --> PP["PP"]
    BQP --> PP
    S2 --> PH["PH"]
    PH --> PPP["P^#P (Toda)"]
    PP --> PPP
    PPP --> PSPACE["PSPACE = IP"]
    PSPACE --> EXP["EXP"]
    EXP --> NEXP["NEXP"]
```

Arrows denote inclusion (upward). Every inclusion shown is proved. The only strict separations known among these classes are the ones implied by the hierarchy theorems, such as $\mathrm{L} \subsetneq \mathrm{PSPACE}$, $\mathrm{P} \subsetneq \mathrm{EXP}$, $\mathrm{NL} \subsetneq \mathrm{PSPACE}$, and $\mathrm{NP} \subsetneq \mathrm{NEXP}$. Consequently at least one inclusion in $\mathrm{P} \subseteq \mathrm{NP} \subseteq \mathrm{PSPACE} \subseteq \mathrm{EXP}$ is strict, but no one knows which.

### Hierarchy theorems

Diagonalization proves that more of the same resource buys more power.

**Theorem (deterministic time hierarchy; Hartmanis-Stearns 1965, sharpened by Hennie-Stearns).** If $f$ is time-constructible and $g(n) \log g(n) = o(f(n))$, then

$$
\mathrm{DTIME}(g(n)) \subsetneq \mathrm{DTIME}(f(n)).
$$

**Theorem (space hierarchy; Stearns-Hartmanis-Lewis 1965).** If $f$ is space-constructible and $g(n) = o(f(n))$, then $\mathrm{DSPACE}(g(n)) \subsetneq \mathrm{DSPACE}(f(n))$.

**Theorem (nondeterministic time hierarchy; Cook 1972, Seiferas-Fischer-Meyer 1978, Žák 1983).** If $f$ is time-constructible and $g(n+1) = o(f(n))$, then $\mathrm{NTIME}(g(n)) \subsetneq \mathrm{NTIME}(f(n))$.

*Proof idea (time).* A machine $D$, on input $\langle M \rangle$, simulates $M$ on its own description for about $f(n)$ steps and outputs the opposite answer. $D$ runs within the larger bound, and any machine running within the smaller bound disagrees with $D$ on its own description. The $\log g$ factor is the overhead of universal simulation on a fixed number of tapes. The nondeterministic version cannot simply flip answers (complementing an NTM is not known to be cheap) and uses *lazy diagonalization* instead.

The hierarchy theorems separate classes that differ in the *amount* of one resource. The hard open problems ask whether changing the *kind* of resource (determinism to nondeterminism, time to space) adds power.

### Savitch and Immerman-Szelepcsényi

For space, nondeterminism is provably cheap.

**Theorem (Savitch 1970).** For space-constructible $f(n) \geq \log n$,

$$
\mathrm{NSPACE}(f(n)) \subseteq \mathrm{DSPACE}\big(f(n)^2\big).
$$

Hence $\mathrm{NPSPACE} = \mathrm{PSPACE}$ and $\mathrm{NL} \subseteq \mathrm{DSPACE}(\log^2 n)$.

*Proof idea.* Let $\mathrm{REACH}(c_1, c_2, i)$ mean "configuration $c_2$ is reachable from $c_1$ in at most $2^i$ steps." It holds if and only if some midpoint $c_m$ satisfies $\mathrm{REACH}(c_1, c_m, i-1)$ and $\mathrm{REACH}(c_m, c_2, i-1)$. Trying every midpoint deterministically and reusing space between the two recursive calls gives recursion depth $O(f(n))$ with $O(f(n))$ space per level.

**Theorem (Immerman 1988; Szelepcsényi 1987).** For $f(n) \geq \log n$, $\mathrm{NSPACE}(f) = \mathrm{coNSPACE}(f)$; in particular $\mathrm{NL} = \mathrm{coNL}$. The proof uses *inductive counting*: a nondeterministic log-space machine can compute the exact number of reachable configurations and then certify unreachability. The analogous statement for time, $\mathrm{NP} = \mathrm{coNP}$, is open and believed false.

### Time versus space

Memory can be reused and time cannot, which suggests that space is the more powerful resource. Every time-$t$ computation uses at most $t$ space, so $\mathrm{TIME}(t) \subseteq \mathrm{SPACE}(t)$. For fifty years the best improvement was Hopcroft, Paul, and Valiant (1977): $\mathrm{TIME}(t) \subseteq \mathrm{SPACE}(t / \log t)$ for multitape machines. In 2025 Ryan Williams proved a far stronger simulation:

$$
\mathrm{TIME}(t) \subseteq \mathrm{SPACE}\big(\sqrt{t \log t}\,\big) \qquad \text{for } t(n) \geq n .
$$

The proof reduces a time-$t$ computation to an instance of the **Tree Evaluation** problem and applies the space-efficient algorithm of Cook and Mertz (STOC 2024), which evaluates trees in $O(\log n \cdot \log\log n)$ space by reusing memory that already holds data ("catalytic" techniques). Combined with the space hierarchy theorem, the simulation gives explicit problems solvable in $O(n)$ space that require $n^{2-\varepsilon}$ time on multitape Turing machines for every $\varepsilon > 0$. For one-tape machines the bound has since been improved to about $t^{2/5}$ space (OpenAI, **2026**). Separating P from PSPACE would require an analogous result for all polynomial time bounds, which remains far out of reach.

## Reductions and Completeness

**Definition.** $A$ is **polynomial-time many-one reducible** to $B$, written $A \leq_p B$, if there is a polynomial-time computable $f$ with

$$
x \in A \iff f(x) \in B \quad \text{for all } x .
$$

A problem $B$ is **$\mathcal{C}$-hard** if every $A \in \mathcal{C}$ reduces to it, and **$\mathcal{C}$-complete** if it is also in $\mathcal{C}$. A complete problem stands in for the whole class: $\mathcal{C} \subseteq \mathcal{D}$ for a class $\mathcal{D}$ closed under the reduction if and only if the complete problem lies in $\mathcal{D}$.

Reductions must be weaker than the class being studied, or they could solve the problem themselves. NP-completeness uses polynomial-time reductions; completeness for P and NL uses **log-space reductions** $\leq_{\log}$. **Karp** (many-one) reductions make one query and pass the answer through; **Cook** (Turing) reductions may make many adaptive oracle queries. NP-completeness is conventionally defined with Karp reductions, which distinguish NP from coNP.

### The Cook-Levin theorem

**Theorem (Cook 1971; Levin 1973).** SAT is NP-complete, and so is 3SAT, its restriction to clauses of three literals.

*Proof sketch.* Membership is immediate. For hardness, let $L$ be decided by an NTM $M$ in time $p(n)$. An accepting computation fits in a $p(n) \times p(n)$ **tableau** whose rows are successive configurations. Build a formula $\varphi_x$ with variables "cell $(t, j)$ holds symbol $s$" (states and head positions are encoded as extra symbols) and clauses stating that

1. row 0 is the start configuration on input $x$;
2. every $2 \times 3$ window of adjacent cells is consistent with $\delta$ (this is where nondeterministic choices become free variables);
3. some row contains the accepting state.

<figure class="fig">
<svg viewBox="0 0 720 258" role="img" aria-label="Tableau of a Turing machine run with a highlighted two by three window">
<text class="t2" x="100" y="57" text-anchor="end">step 0</text>
<rect class="box" x="112" y="32" width="44" height="40" rx="3"/>
<text x="134" y="57" text-anchor="middle">□</text>
<rect class="box" x="158" y="32" width="44" height="40" rx="3"/>
<text class="ti" x="180" y="57" text-anchor="middle">q₀</text>
<rect class="box" x="204" y="32" width="44" height="40" rx="3"/>
<text x="226" y="57" text-anchor="middle">1</text>
<rect class="box" x="250" y="32" width="44" height="40" rx="3"/>
<text x="272" y="57" text-anchor="middle">0</text>
<rect class="box" x="296" y="32" width="44" height="40" rx="3"/>
<text x="318" y="57" text-anchor="middle">1</text>
<rect class="box" x="342" y="32" width="44" height="40" rx="3"/>
<text x="364" y="57" text-anchor="middle">□</text>
<rect class="box" x="388" y="32" width="44" height="40" rx="3"/>
<text x="410" y="57" text-anchor="middle">□</text>
<text class="t2" x="100" y="99" text-anchor="end">step 1</text>
<rect class="box" x="112" y="74" width="44" height="40" rx="3"/>
<text x="134" y="99" text-anchor="middle">□</text>
<rect class="hot" x="158" y="74" width="44" height="40" rx="3"/>
<text x="180" y="99" text-anchor="middle">1</text>
<rect class="hot" x="204" y="74" width="44" height="40" rx="3"/>
<text class="ti" x="226" y="99" text-anchor="middle">q₁</text>
<rect class="hot" x="250" y="74" width="44" height="40" rx="3"/>
<text x="272" y="99" text-anchor="middle">0</text>
<rect class="box" x="296" y="74" width="44" height="40" rx="3"/>
<text x="318" y="99" text-anchor="middle">1</text>
<rect class="box" x="342" y="74" width="44" height="40" rx="3"/>
<text x="364" y="99" text-anchor="middle">□</text>
<rect class="box" x="388" y="74" width="44" height="40" rx="3"/>
<text x="410" y="99" text-anchor="middle">□</text>
<text class="t2" x="100" y="141" text-anchor="end">step 2</text>
<rect class="box" x="112" y="116" width="44" height="40" rx="3"/>
<text x="134" y="141" text-anchor="middle">□</text>
<rect class="hot" x="158" y="116" width="44" height="40" rx="3"/>
<text x="180" y="141" text-anchor="middle">1</text>
<rect class="hot" x="204" y="116" width="44" height="40" rx="3"/>
<text x="226" y="141" text-anchor="middle">1</text>
<rect class="hot" x="250" y="116" width="44" height="40" rx="3"/>
<text class="ti" x="272" y="141" text-anchor="middle">q₁</text>
<rect class="box" x="296" y="116" width="44" height="40" rx="3"/>
<text x="318" y="141" text-anchor="middle">1</text>
<rect class="box" x="342" y="116" width="44" height="40" rx="3"/>
<text x="364" y="141" text-anchor="middle">□</text>
<rect class="box" x="388" y="116" width="44" height="40" rx="3"/>
<text x="410" y="141" text-anchor="middle">□</text>
<text class="t2" x="100" y="183" text-anchor="end">step 3</text>
<rect class="box" x="112" y="158" width="44" height="40" rx="3"/>
<text x="134" y="183" text-anchor="middle">□</text>
<rect class="box" x="158" y="158" width="44" height="40" rx="3"/>
<text x="180" y="183" text-anchor="middle">1</text>
<rect class="box" x="204" y="158" width="44" height="40" rx="3"/>
<text x="226" y="183" text-anchor="middle">1</text>
<rect class="box" x="250" y="158" width="44" height="40" rx="3"/>
<text x="272" y="183" text-anchor="middle">1</text>
<rect class="box" x="296" y="158" width="44" height="40" rx="3"/>
<text class="ti" x="318" y="183" text-anchor="middle">q₁</text>
<rect class="box" x="342" y="158" width="44" height="40" rx="3"/>
<text x="364" y="183" text-anchor="middle">□</text>
<rect class="box" x="388" y="158" width="44" height="40" rx="3"/>
<text x="410" y="183" text-anchor="middle">□</text>
<text class="t2" x="100" y="225" text-anchor="end">step 4</text>
<rect class="box" x="112" y="200" width="44" height="40" rx="3"/>
<text x="134" y="225" text-anchor="middle">□</text>
<rect class="box" x="158" y="200" width="44" height="40" rx="3"/>
<text x="180" y="225" text-anchor="middle">1</text>
<rect class="box" x="204" y="200" width="44" height="40" rx="3"/>
<text x="226" y="225" text-anchor="middle">1</text>
<rect class="w2" x="250" y="200" width="44" height="40" rx="3"/>
<text class="ti" x="272" y="225" text-anchor="middle">qₐ</text>
<rect class="box" x="296" y="200" width="44" height="40" rx="3"/>
<text x="318" y="225" text-anchor="middle">1</text>
<rect class="box" x="342" y="200" width="44" height="40" rx="3"/>
<text x="364" y="225" text-anchor="middle">□</text>
<rect class="box" x="388" y="200" width="44" height="40" rx="3"/>
<text x="410" y="225" text-anchor="middle">□</text>
<text class="t2" x="226" y="20" text-anchor="middle">one variable per cell and symbol</text>
<path class="edge dash" d="M438 95L470 95"/>
<text x="476" y="60">Row 0 is the input: fixed clauses.</text>
<text x="476" y="92">Every 2 × 3 window must be</text>
<text x="476" y="110">a legal local step. The window</text>
<text x="476" y="128">outlined says: read 0, write 1,</text>
<text x="476" y="146">move right, stay in q₁.</text>
<text x="476" y="227">Some row must contain qₐ.</text>
<path class="edge dash" d="M438 222L470 222"/>
</svg>
<figcaption>The Cook–Levin idea: a computation is a grid in which each cell depends only on three cells above it. “This grid is a legal accepting run” is therefore an AND of constant-size local constraints, which is exactly what a CNF formula can say. (The state symbol sits just left of the scanned cell.)</figcaption>
</figure>

Then $x \in L \iff \varphi_x$ is satisfiable, and $\varphi_x$ has size polynomial in $n$. Tseitin-style introduction of auxiliary variables converts it to 3-CNF.

Because $\leq_p$ is transitive, a new problem is shown NP-hard by reducing any known NP-hard problem to it. Karp (1972) gave 21 such reductions, and thousands are now known. A reduction is a small construction with a two-way argument, as in this one from 3SAT to Independent Set:

<figure class="fig">
<svg viewBox="0 0 720 274" role="img" aria-label="Graph built from a three-clause formula: one triangle per clause and dashed edges between contradictory literals, with an independent set of size three">
<path class="edge" d="M130 70L72 160H188Z"/>
<path class="edge" d="M350 70L292 160H408Z"/>
<path class="edge" d="M570 70L512 160H628Z"/>
<path class="s2 dash" d="M130 70Q240 8 350 70"/>
<path class="s2 dash" d="M72 160Q292 230 512 160"/>
<path class="s2 dash" d="M188 160Q298 230 408 160"/>
<path class="s2 dash" d="M350 70Q460 8 570 70"/>
<path class="s2 dash" d="M292 160Q402 230 512 160"/>
<path class="s2 dash" d="M408 160Q518 230 628 160"/>
<circle class="f1" cx="130" cy="70" r="20"/>
<text class="th inv" x="130" y="75" text-anchor="middle">x</text>
<circle class="box" cx="72" cy="160" r="20"/>
<text class="th" x="72" y="165" text-anchor="middle">y</text>
<circle class="box" cx="188" cy="160" r="20"/>
<text class="th" x="188" y="165" text-anchor="middle">z</text>
<circle class="box" cx="350" cy="70" r="20"/>
<text class="th" x="350" y="75" text-anchor="middle">¬x</text>
<circle class="f1" cx="292" cy="160" r="20"/>
<text class="th inv" x="292" y="165" text-anchor="middle">y</text>
<circle class="box" cx="408" cy="160" r="20"/>
<text class="th" x="408" y="165" text-anchor="middle">¬z</text>
<circle class="f1" cx="570" cy="70" r="20"/>
<text class="th inv" x="570" y="75" text-anchor="middle">x</text>
<circle class="box" cx="512" cy="160" r="20"/>
<text class="th" x="512" y="165" text-anchor="middle">¬y</text>
<circle class="box" cx="628" cy="160" r="20"/>
<text class="th" x="628" y="165" text-anchor="middle">z</text>
<text x="130" y="236" text-anchor="middle">(x ∨ y ∨ z)</text>
<text x="350" y="236" text-anchor="middle">(¬x ∨ y ∨ ¬z)</text>
<text x="570" y="236" text-anchor="middle">(x ∨ ¬y ∨ z)</text>
<text class="t2" x="350" y="262" text-anchor="middle">Solid: same clause. Dashed: contradictory literals. Filled: an independent set of size 3, giving x = y = true.</text>
</svg>
<figcaption>The reduction 3SAT ≤ Independent Set on a three-clause formula. A triangle lets at most one of its literals be chosen, and a conflict edge forbids choosing a variable and its negation. An independent set with one vertex per clause is therefore the same thing as a satisfying assignment.</figcaption>
</figure>

If the formula has $m$ clauses, the graph has $3m$ vertices and the question becomes "is there an independent set of size $m$?" Satisfying assignment to independent set: pick one true literal per clause. Independent set to assignment: make the chosen literals true, which is consistent because no contradictory pair was chosen.

```mermaid
flowchart TD
    SAT["SAT (Cook-Levin)"] --> T3["3SAT"]
    T3 --> IS["Independent Set"]
    IS --> CLIQUE["Clique"]
    IS --> VC["Vertex Cover"]
    VC --> SC["Set Cover"]
    T3 --> COL["3-Coloring"]
    T3 --> HAM["Hamiltonian Cycle"]
    HAM --> TSP["Traveling Salesman (decision)"]
    T3 --> SS["Subset Sum"]
    SS --> KNAP["Knapsack"]
    SS --> PART["Partition"]
```

If any NP-complete problem is in P then $\mathrm{P} = \mathrm{NP}$. Several apparently similar problems fall on opposite sides of the line: 2SAT, 2-coloring, Eulerian circuits, and shortest paths are in P, while 3SAT, 3-coloring, Hamiltonian cycles, and longest paths are NP-complete.

**Dichotomy theorems.** Schaefer (1978) showed that every Boolean constraint satisfaction problem (CSP) is either in P or NP-complete, with no intermediate cases. The Feder-Vardi conjecture extended this to CSPs over any finite domain; it was proved independently by Bulatov and by Zhuk in 2017, using the algebraic approach in which the complexity of a CSP is determined by its *polymorphisms*.

### Hard in the worst case, easy on average?

NP-completeness is a statement about worst cases. SAT solvers routinely handle industrial formulas with millions of variables, because those formulas have structure and because hard instances are not spread evenly.

<figure class="fig">
<svg viewBox="0 0 720 336" role="img" aria-label="Two charts for random 3SAT: the satisfiable fraction falls from one to zero near 4.27 clauses per variable, and the median search effort peaks at the same place">
<path class="grid" d="M70 290L350 290"/>
<text class="t2" x="62" y="294" text-anchor="end">0</text>
<path class="grid" d="M70 167L350 167"/>
<text class="t2" x="62" y="171" text-anchor="end">0.5</text>
<path class="grid" d="M70 44L350 44"/>
<text class="t2" x="62" y="48" text-anchor="end">1</text>
<path class="grid" d="M70 44L70 290"/>
<text class="t2" x="70" y="308" text-anchor="middle">2</text>
<path class="grid" d="M163.333 44L163.333 290"/>
<text class="t2" x="163.333" y="308" text-anchor="middle">4</text>
<path class="grid" d="M256.667 44L256.667 290"/>
<text class="t2" x="256.667" y="308" text-anchor="middle">6</text>
<path class="grid" d="M350 44L350 290"/>
<text class="t2" x="350" y="308" text-anchor="middle">8</text>
<path class="axis" d="M70 290L350 290"/>
<path class="axis" d="M70 290L70 44"/>
<text class="t2" x="210" y="328" text-anchor="middle">clauses per variable</text>
<text class="t2" x="30" y="32">fraction satisfiable</text>
<path class="s1" d="M70.0 44.0L81.7 44.0L93.3 44.0L105.0 44.0L116.7 44.6L128.3 47.7L140.0 49.5L151.7 57.5L163.3 79.7L175.0 109.8L186.7 153.5L198.3 199.0L210.0 219.3L221.7 243.3L233.3 258.0L245.0 272.8L256.7 281.4L268.3 280.8L280.0 286.3L291.7 287.5L303.3 289.4L315.0 290.0L326.7 290.0L338.3 290.0L350.0 290.0"/>
<path class="s2" d="M70.0 44.0L81.7 44.0L93.3 44.0L105.0 44.0L116.7 44.0L128.3 44.0L140.0 44.6L151.7 52.6L163.3 75.4L175.0 141.2L186.7 205.7L198.3 248.8L210.0 272.2L221.7 285.1L233.3 287.5L245.0 288.8L256.7 290.0L268.3 290.0L280.0 290.0L291.7 290.0L303.3 290.0L315.0 290.0L326.7 290.0L338.3 290.0L350.0 290.0"/>
<path class="s3" d="M70.0 44.0L81.7 44.0L93.3 44.0L105.0 44.0L116.7 44.0L128.3 44.0L140.0 44.0L151.7 50.2L163.3 63.7L175.0 135.0L186.7 235.9L198.3 276.5L210.0 283.9L221.7 290.0L233.3 290.0L245.0 290.0L256.7 290.0L268.3 290.0L280.0 290.0L291.7 290.0L303.3 290.0L315.0 290.0L326.7 290.0L338.3 290.0L350.0 290.0"/>
<path class="axis dash" d="M175.793 290L175.793 44"/>
<text class="t2" x="180.793" y="54">4.27</text>
<text class="t2" x="235.667" y="240.8">n = 20</text>
<path class="grid" d="M231 245.72L224 246.95"/>
<text class="t2" x="79.3333" y="228.5">n = 80</text>
<path class="grid" d="M144.667 223.58L182.933 216.2"/>
<path class="grid" d="M430 290L650 290"/>
<text class="t2" x="422" y="294" text-anchor="end">0</text>
<path class="grid" d="M430 167L650 167"/>
<text class="t2" x="422" y="171" text-anchor="end">100</text>
<path class="grid" d="M430 44L650 44"/>
<text class="t2" x="422" y="48" text-anchor="end">200</text>
<path class="grid" d="M430 44L430 290"/>
<text class="t2" x="430" y="308" text-anchor="middle">2</text>
<path class="grid" d="M503.333 44L503.333 290"/>
<text class="t2" x="503.333" y="308" text-anchor="middle">4</text>
<path class="grid" d="M576.667 44L576.667 290"/>
<text class="t2" x="576.667" y="308" text-anchor="middle">6</text>
<path class="grid" d="M650 44L650 290"/>
<text class="t2" x="650" y="308" text-anchor="middle">8</text>
<path class="axis" d="M430 290L650 290"/>
<path class="axis" d="M430 290L430 44"/>
<text class="t2" x="540" y="328" text-anchor="middle">clauses per variable</text>
<text class="t2" x="390" y="32">median DPLL calls</text>
<path class="s1" d="M430.0 278.9L439.2 280.2L448.3 280.2L457.5 280.2L466.7 280.2L475.8 280.2L485.0 280.2L494.2 278.9L503.3 277.7L512.5 276.5L521.7 275.2L530.8 274.0L540.0 275.2L549.2 276.5L558.3 276.5L567.5 276.5L576.7 276.5L585.8 276.5L595.0 278.9L604.2 278.9L613.3 278.9L622.5 278.9L631.7 278.9L640.8 278.9L650.0 278.9"/>
<path class="s2" d="M430.0 266.6L439.2 269.1L448.3 270.3L457.5 271.6L466.7 271.6L475.8 271.6L485.0 270.3L494.2 266.6L503.3 258.0L512.5 232.2L521.7 227.3L530.8 234.7L540.0 242.0L549.2 244.5L558.3 249.4L567.5 254.3L576.7 256.8L585.8 259.2L595.0 261.7L604.2 261.7L613.3 264.2L622.5 266.6L631.7 269.1L640.8 269.1L650.0 269.1"/>
<path class="s3" d="M430.0 254.3L439.2 258.0L448.3 261.7L457.5 262.9L466.7 264.2L475.8 264.2L485.0 260.5L494.2 243.3L503.3 202.7L512.5 84.6L521.7 50.2L530.8 92.0L540.0 133.8L549.2 163.3L558.3 190.4L567.5 200.2L576.7 212.5L585.8 222.3L595.0 227.3L604.2 234.7L613.3 239.6L622.5 244.5L631.7 246.9L640.8 251.9L650.0 251.9"/>
<text class="t2" x="656" y="249.41">n = 80</text>
<text class="t2" x="656" y="272.09">n = 50</text>
<text class="t2" x="656" y="288.93">n = 20</text>
</svg>
<figcaption>Hard in the worst case does not mean hard everywhere. Random 3SAT instances solved by a small DPLL solver (200 to 400 per point): with few clauses almost any assignment works, with many a contradiction appears quickly, and the hard instances crowd around the threshold, about 4.27 clauses per variable for large <em>n</em>.</figcaption>
</figure>

Cryptography needs the opposite guarantee, problems that are hard for almost every instance drawn, which is a much stronger assumption (see [what depends on the answer](#what-depends-on-the-answer)).

### Complete problems for other classes

| Class | Canonical complete problem | Reduction |
|---|---|---|
| $\mathrm{NL}$ | STCON (directed $s$-$t$ reachability) | $\leq_{\log}$ |
| $\mathrm{P}$ | Circuit Value Problem; Horn-SAT; linear programming | $\leq_{\log}$ |
| $\mathrm{NP}$ | SAT, 3SAT, Clique, 3-Coloring, … | $\leq_p$ |
| $\mathrm{coNP}$ | Tautology, UNSAT | $\leq_p$ |
| $\Sigma_2^p$ | $\exists\forall$-3SAT; minimum equivalent DNF | $\leq_p$ |
| $\mathrm{PP}$ | MAJ-SAT (is a majority of assignments satisfying?) | $\leq_p$ |
| $\#\mathrm{P}$ | #SAT; permanent of a 0/1 matrix (Valiant 1979) | parsimonious / Turing |
| $\mathrm{PSPACE}$ | TQBF; generalized Geography; Sokoban | $\leq_p$ |
| $\mathrm{EXP}$ | Generalized chess and checkers; succinct Circuit Value | $\leq_p$ |

TQBF, the truth of $\exists x_1 \forall x_2 \exists x_3 \cdots \varphi$, is the PSPACE archetype: alternating quantifiers correspond to moves in a two-player game, and many generalized games are PSPACE- or EXP-complete. P-complete problems are the *inherently sequential* ones: a P-complete problem in NC would give $\mathrm{NC} = \mathrm{P}$.

## The Polynomial Hierarchy and Counting

### The polynomial hierarchy

NP and coNP place one quantifier in front of a polynomial-time predicate. Allowing a bounded number of alternations gives the **polynomial hierarchy** (Meyer and Stockmeyer, 1972).

**Definition.** $\Sigma_0^p = \Pi_0^p = \Delta_0^p = \mathrm{P}$, and for $k \geq 0$

$$
\Sigma_{k+1}^p = \mathrm{NP}^{\Sigma_k^p}, \qquad \Pi_{k+1}^p = \mathrm{coNP}^{\Sigma_k^p}, \qquad \Delta_{k+1}^p = \mathrm{P}^{\Sigma_k^p},
$$

where $\mathcal{C}^{\mathcal{D}}$ is $\mathcal{C}$ with an oracle for a $\mathcal{D}$-complete language. Equivalently, $L \in \Sigma_k^p$ if and only if

$$
x \in L \iff \exists w_1\, \forall w_2\, \exists w_3 \cdots Q_k w_k \ R(x, w_1, \ldots, w_k)
$$

for a polynomial-time predicate $R$ and polynomially bounded $w_i$. $\Pi_k^p$ starts with $\forall$, and $\mathrm{PH} = \bigcup_k \Sigma_k^p \subseteq \mathrm{PSPACE}$.

So $\Sigma_1^p = \mathrm{NP}$, $\Pi_1^p = \mathrm{coNP}$, and $\Delta_2^p = \mathrm{P}^{\mathrm{NP}}$ contains optimization problems such as computing the exact size of a maximum clique. Each level contains the previous ones:

$$
\Sigma_k^p \cup \Pi_k^p \subseteq \Delta_{k+1}^p \subseteq \Sigma_{k+1}^p \cap \Pi_{k+1}^p .
$$

```mermaid
flowchart BT
    P["P = Σ0 = Π0"] --> NP["Σ1 = NP"]
    P --> CONP["Π1 = coNP"]
    NP --> D2["Δ2 = P^NP"]
    CONP --> D2
    D2 --> S2["Σ2 = NP^NP"]
    D2 --> P2["Π2 = coNP^NP"]
    S2 --> D3["Δ3"]
    P2 --> D3
    D3 --> DOTS["..."]
    DOTS --> PH["PH"]
    PH --> PSPACE["PSPACE"]
```

**Collapse.** If $\Sigma_k^p = \Pi_k^p$ for some $k$, then $\mathrm{PH} = \Sigma_k^p$: two adjacent quantifiers of the same type can be merged, so no formula needs more than $k$ alternations. In particular $\mathrm{P} = \mathrm{NP}$ implies $\mathrm{PH} = \mathrm{P}$, and $\mathrm{NP} = \mathrm{coNP}$ implies $\mathrm{PH} = \mathrm{NP}$. "The polynomial hierarchy is infinite" is therefore a stronger conjecture than $\mathrm{P} \neq \mathrm{NP}$, and "unless PH collapses" is the standard hypothesis attached to conditional results.

### Counting classes

**$\#\mathrm{P}$** (Valiant 1979) is the class of functions counting the accepting paths of a polynomial-time NTM, for example the number of satisfying assignments of a formula. Counting can be hard even when deciding is easy: deciding whether a bipartite graph has a perfect matching is in P, but counting perfect matchings, equivalently computing the permanent of a 0/1 matrix, is #P-complete. **PP** is the decision analogue ("do more than half the paths accept?").

**Theorem (Toda 1991).** $\mathrm{PH} \subseteq \mathrm{P}^{\#\mathrm{P}} = \mathrm{P}^{\mathrm{PP}}$.

A single call to a counting oracle is thus at least as powerful as the entire polynomial hierarchy. This is the main evidence that exact counting is much harder than NP.

**The algebraic analogue is settled (2026).** Valiant's class VP contains the polynomial families computed by polynomial-size arithmetic circuits, such as the determinant. VNP contains the exponential sums of such families, such as the permanent. The two formulas differ only by signs:

$$
\det A = \sum_{\sigma} \operatorname{sgn}(\sigma) \prod_i a_{i,\sigma(i)}, \qquad \operatorname{perm} A = \sum_{\sigma} \prod_i a_{i,\sigma(i)} .
$$

Gaussian elimination exploits the signs to compute the first quickly. In November 2026 Anthropic and OpenAI each released Lean-checked proofs that $\mathrm{VP} \neq \mathrm{VNP}$ over every field, so no such trick exists for the second: outside characteristic 2, the permanent of an $n \times n$ matrix needs arithmetic circuits of size $2^{\Omega((\log n)^{4/3})}$, more than any polynomial. This does not imply $\mathrm{P} \neq \mathrm{NP}$, because Boolean circuits may do things that arithmetic circuits cannot.

## Circuit Complexity

Turing machines are **uniform**: one finite program handles all input lengths. Boolean circuits are **non-uniform**: each input length $n$ may use a different circuit. Circuits are finite combinatorial objects, which makes them a natural target for lower bounds.

**Definition.** A Boolean circuit on $n$ inputs is a directed acyclic graph of AND, OR, and NOT gates with one output. Its **size** is the number of gates and its **depth** the length of the longest input-output path. A family $\{C_n\}$ decides $L$ if $C_n$ agrees with $L$ on all inputs of length $n$, and

$$
\mathrm{P/poly} = \{\, L : L \text{ is decided by a circuit family of size } n^{O(1)} \,\}.
$$

Non-uniformity is genuinely powerful: $\mathrm{P/poly}$ contains undecidable unary languages. Nevertheless $\mathrm{P} \subseteq \mathrm{P/poly}$ (unroll the tableau of a polynomial-time machine), so **proving $\mathrm{NP} \not\subseteq \mathrm{P/poly}$ would prove $\mathrm{P} \neq \mathrm{NP}$**. The **Karp-Lipton theorem** (1980) says $\mathrm{NP} \subseteq \mathrm{P/poly}$ would collapse PH to $\Sigma_2^p$, so NP is not expected to have small circuits. Adleman's theorem gives $\mathrm{BPP} \subseteq \mathrm{P/poly}$.

### What is known

A counting argument (Shannon 1949) shows that almost every Boolean function on $n$ variables requires circuits of size about $2^n / n$. The difficulty is exhibiting an *explicit* hard function.

| Circuit class | Model | Best known lower bounds |
|---|---|---|
| General circuits | Unbounded depth, fan-in 2 | $3.1n - o(n)$ for an explicit function in P (Li and Yang, STOC 2022). $\Omega(N (\log N)^{\sigma})$ for element distinctness, for some constant $\sigma > 0$ **(2026)**, the first superlinear bound for any problem in NP |
| Exponential-time classes | General circuits | Symmetric exponential time $\mathrm{S_2E}$ requires size $2^n / n$ (Chen-Hirahara-Ren; Li; STOC 2024) |
| $\mathrm{AC}^0$ | Constant depth, unbounded fan-in AND/OR | PARITY needs exponential size (Furst-Saxe-Sipser, Ajtai, Yao; Håstad's switching lemma, 1986) |
| $\mathrm{AC}^0[p]$ | $\mathrm{AC}^0$ plus MOD-$p$ gates, $p$ prime | MOD-$q$ for a different prime $q$ is not in $\mathrm{AC}^0[p]$ (Razborov 1987, Smolensky 1987) |
| $\mathrm{ACC}^0$ | $\mathrm{AC}^0$ plus MOD-$m$ gates, any $m$ | $\mathrm{NEXP} \not\subseteq \mathrm{ACC}^0$ (Williams 2011); $\mathrm{NQP} \not\subseteq \mathrm{ACC}^0$ (Murray-Williams 2018) |
| Depth-3 $\mathrm{AC}^0$ | OR-AND-OR | $2^{\omega(\sqrt n)}$ gates for a language in P **(2026)**; $2^{\Omega(\sqrt n)}$ had stood since the 1980s |
| $\mathrm{TC}^0$ | Constant depth with majority gates | Only slightly superlinear wire lower bounds; separating $\mathrm{TC}^0$ from NP is open |
| Monotone circuits | AND/OR only | Clique needs exponential monotone size (Razborov 1985; Alon-Boppana) |

The element distinctness bound was not announced as a result. It is a lemma in OpenAI's November 2026 paper on matrix multiplication, and [others noticed](https://github.com/danielweis/list-distinctness-circuits) that it carries over to Boolean circuits.

Williams' $\mathrm{ACC}^0$ result introduced the **algorithmic method**: a satisfiability algorithm for a circuit class that beats brute force by even a modest factor implies a lower bound against that class. It was the first lower-bound technique shown to avoid the barriers discussed below.

### Parallel computation

$\mathrm{NC}^i$ is the class of problems with uniform circuits of polynomial size, depth $O(\log^i n)$, and fan-in 2; $\mathrm{NC} = \bigcup_i \mathrm{NC}^i$ captures efficient parallel algorithms. The classes interleave with small space:

$$
\mathrm{NC}^1 \subseteq \mathrm{L} \subseteq \mathrm{NL} \subseteq \mathrm{NC}^2 \subseteq \mathrm{NC} \subseteq \mathrm{P}.
$$

Whether $\mathrm{NC} = \mathrm{P}$ (whether every efficient problem parallelizes) is open; P-complete problems such as the Circuit Value Problem are the conjectured obstructions. Tree Evaluation, mentioned above, was proposed as a candidate for separating L from P. The Cook-Mertz algorithm weakened that approach by putting it in nearly logarithmic space.

## Randomized Computation

A probabilistic Turing machine reads random bits and must run in polynomial time; classes differ in the error they tolerate.

| Class | Error on yes-instances | Error on no-instances | Example |
|---|---|---|---|
| $\mathrm{BPP}$ | $\leq 1/3$ | $\leq 1/3$ | Polynomial identity testing is in coRP ⊆ BPP |
| $\mathrm{RP}$ | $\leq 1/2$ | 0 | Non-zero-ness of a polynomial |
| $\mathrm{coRP}$ | 0 | $\leq 1/2$ | Polynomial identity testing (Schwartz-Zippel) |
| $\mathrm{ZPP}$ | 0 (expected polynomial time) | 0 | $\mathrm{ZPP} = \mathrm{RP} \cap \mathrm{coRP}$ |
| $\mathrm{PP}$ | $< 1/2$ | $\leq 1/2$ | MAJ-SAT; unbounded error, not practical |

**Amplification.** The constants are arbitrary as long as the gap from $1/2$ is at least an inverse polynomial. Running a BPP algorithm $k$ times independently and taking the majority answer gives, by the Hoeffding (Chernoff) bound,

$$
\Pr[\text{majority is wrong}] \leq \exp\!\left(-2k\left(\tfrac{1}{2} - \tfrac{1}{3}\right)^{2}\right) = e^{-k/18},
$$

so the error falls exponentially in the number of repetitions, and $k = O(n)$ repetitions reduce it below $2^{-n}$.

**Where BPP sits.** $\mathrm{P} \subseteq \mathrm{ZPP} \subseteq \mathrm{RP} \subseteq \mathrm{BPP}$ and $\mathrm{RP} \subseteq \mathrm{NP}$. BPP is not known to be in NP, but the Sipser-Gács-Lautemann theorem places it in $\Sigma_2^p \cap \Pi_2^p$, and Adleman's theorem places it in P/poly (a single good random string per input length works for all inputs of that length).

### Derandomization

The prevailing conjecture is $\mathrm{P} = \mathrm{BPP}$. The **hardness versus randomness** paradigm (Nisan-Wigderson 1994; Impagliazzo-Wigderson 1997) shows that circuit lower bounds imply derandomization: if some problem in $\mathrm{E} = \mathrm{DTIME}(2^{O(n)})$ requires circuits of size $2^{\Omega(n)}$, then there are pseudorandom generators strong enough to replace the random bits, and $\mathrm{P} = \mathrm{BPP}$. The implication partly runs in reverse: Kabanets and Impagliazzo (2004) showed that derandomizing polynomial identity testing would itself imply circuit lower bounds, so derandomization and lower bounds are closely tied.

Unconditional derandomizations exist for specific problems. The AKS test (Agrawal, Kayal, Saxena 2002) put primality in P, and Reingold (2005) showed undirected connectivity is in L, derandomizing a random-walk algorithm. In 2026 a proof from OpenAI extended this to all of randomized logarithmic space: $\mathrm{L} = \mathrm{RL} = \mathrm{BPL}$, so for small-memory computation the question is closed. For polynomial time it is not. Polynomial identity testing remains the most prominent problem in coRP not known to be in P.

## Interactive Proofs and PCPs

NP is the class of statements with short proofs that a deterministic verifier can check. Letting the verifier use randomness and interact with a prover dramatically increases the power of proof systems.

| Proof system | Class | Result |
|---|---|---|
| Static certificate, deterministic verifier | $\mathrm{NP}$ | Definition |
| Interaction with one prover, public or private coins | $\mathrm{IP} = \mathrm{PSPACE}$ | Lund-Fortnow-Karloff-Nisan; Shamir (1990) |
| Two non-communicating provers | $\mathrm{MIP} = \mathrm{NEXP}$ | Babai-Fortnow-Lund (1991) |
| Random access to a proof, $O(\log n)$ random bits, $O(1)$ queries | $\mathrm{PCP}(\log n, 1) = \mathrm{NP}$ | PCP theorem: Arora-Safra; Arora-Lund-Motwani-Sudan-Szegedy (1992); combinatorial proof by Dinur (2007) |
| Two provers sharing quantum entanglement | $\mathrm{MIP}^{*} = \mathrm{RE}$ | Ji-Natarajan-Vidick-Wright-Yuen (2020) |

The proofs of $\mathrm{IP} = \mathrm{PSPACE}$ and the PCP theorem use **arithmetization**: Boolean formulas are extended to low-degree polynomials over a finite field, and the verifier checks polynomial identities at random points (the **sum-check protocol**). The PCP theorem is equivalent to NP-hardness of approximating MAX-3SAT within some constant, and is the foundation of the theory of inapproximability described in [Approximation Algorithms](../approximation-algorithms/#the-pcp-theorem). $\mathrm{MIP}^{*} = \mathrm{RE}$ shows that entangled provers can convince a verifier of any recursively enumerable statement, including instances of the halting problem; it also refuted the Connes embedding conjecture in operator algebras. Interactive and zero-knowledge proofs are also the theoretical basis of modern succinct proof systems (SNARKs); see [Cryptography](../cryptography/).

## Quantum Complexity

**BQP** is the class of decision problems solvable by polynomial-size uniform quantum circuits with bounded error. Known containments are

$$
\mathrm{BPP} \subseteq \mathrm{BQP} \subseteq \mathrm{PP} \subseteq \mathrm{PSPACE}.
$$

Factoring and discrete logarithms are in BQP (Shor 1994) but are not believed to be in BPP, which is the strongest evidence against the extended Church-Turing thesis. BQP is not believed to contain NP-complete problems: relative to a random oracle, NP is not contained in BQP, and Grover search gives only a quadratic speedup for unstructured search, which is optimal (Bennett-Bernstein-Brassard-Vazirani 1997). In the other direction, Raz and Tal (2018) constructed an oracle relative to which BQP is not contained in PH. See [Quantum Algorithms Research](../quantum-algorithms-research/) for algorithms and quantum advantage experiments.

## Fine-Grained and Parameterized Complexity

Classical complexity asks whether a problem is in P. **Fine-grained complexity** asks for the exact exponent. Lacking unconditional lower bounds, it built a web of reductions on four hypotheses, each saying that a well-studied textbook algorithm cannot be improved by much. All four were refuted in October 2026.

| Hypothesis | Statement | Refuted by |
|---|---|---|
| ETH (Impagliazzo-Paturi 1999) | 3SAT on $n$ variables needs $2^{\Omega(n)}$ time | A $2^{O(n \log\log n / \sqrt{\log n})}$ algorithm for $k$-SAT and even for counting solutions, for every fixed $k$ (OpenAI, with a Lean proof, and independently Anthropic) |
| SETH | For every $\varepsilon > 0$ some $k$-SAT needs $2^{(1-\varepsilon)n}$ time | The same algorithm; SETH implies ETH |
| 3SUM | 3SUM on $n$ integers needs $n^{2-o(1)}$ time | $O(n^{1.9992})$ (found by an Anthropic model, written up by [Alman and Vassilevska Williams](https://arxiv.org/abs/2610.06783)) |
| APSP | All-pairs shortest paths needs $n^{3-o(1)}$ time | $O(n^{2.9995})$ for polynomially bounded integer weights (same paper) |

**What this does and does not change.**

- *The algorithms are of theoretical interest only.* The improvements appear at input sizes far beyond anything physical. No SAT solver or router will use them.
- *The reductions survive.* They still show that dozens of problems stand or fall together, and now transfer speedups instead of hardness: a truly subcubic APSP algorithm gives truly subcubic algorithms for negative triangle detection, graph radius and the other equivalent problems.
- *Conditional lower bounds lose their support but are not thereby false.* Edit distance and longest common subsequence were known to need $n^{2-o(1)}$ time assuming SETH (Backurs-Indyk 2015, Abboud-Backurs-Vassilevska Williams 2015). That argument is gone, and no quadratic lower bound has replaced it.
- *NP-completeness is untouched.* The algorithm is subexponential in the number of *variables*. Reductions from other NP problems to 3SAT increase the number of variables, so it gives nothing new for the travelling salesman problem, and $2^{o(n)}$ is still far from polynomial.

The episode is a useful warning about evidence. Decades of failed attempts had been taken as strong grounds for all four hypotheses.

**Matrix multiplication** is the case where the exponent is now known. Strassen (1969) showed that two $n \times n$ matrices can be multiplied in fewer than $n^3$ operations. The exponent $\omega$ then fell in ever smaller steps to $\omega < 2.371339$ (Alman, Duan, Vassilevska Williams, Xu, Xu, Zhou; SODA 2025) and $2.371177$ (August 2026). In October 2026 OpenAI showed $\omega \leq 9/4$ over the complex numbers, soon extended to every field, and in November gave a matching lower bound: any arithmetic circuit for the problem needs at least $n^{9/4}/2$ multiplications or divisions. So $\omega = 9/4$, not the 2 that many had expected.

**Parameterized complexity** measures running time in terms of the input size $n$ and a parameter $k$. A problem is **fixed-parameter tractable** (FPT) if it can be solved in $f(k) \cdot n^{O(1)}$ time; Vertex Cover parameterized by solution size is FPT. The W-hierarchy plays the role of NP: $k$-Clique is W[1]-complete, so it is FPT only if the hierarchy's first level collapses. The sharper claim that it needs $n^{\Omega(k)}$ time rested on ETH and is now unsupported.

## Barriers to Separating Classes

Three theorems show that broad families of proof techniques cannot resolve P vs NP. Any proof must avoid all three.

```mermaid
flowchart LR
    Diag["Diagonalization, simulation"] --> R["Relativization<br/>Baker-Gill-Solovay 1975"]
    Circ["Combinatorial circuit lower bounds"] --> N["Natural proofs<br/>Razborov-Rudich 1994"]
    Arith["Arithmetization: IP = PSPACE, PCP"] --> A["Algebrization<br/>Aaronson-Wigderson 2008"]
    R --> Need["A proof of P ≠ NP must be<br/>non-relativizing, non-naturalizing,<br/>and non-algebrizing"]
    N --> Need
    A --> Need
```

### Relativization

An **oracle** $A$ is a language that a machine can query at unit cost. A proof technique **relativizes** if it remains valid when all machines are given the same oracle; diagonalization and simulation relativize because they treat machines as black boxes.

**Theorem (Baker-Gill-Solovay 1975).** There are oracles $A$ and $B$ with $\mathrm{P}^{A} = \mathrm{NP}^{A}$ and $\mathrm{P}^{B} \neq \mathrm{NP}^{B}$.

For $A$, take any PSPACE-complete language: then $\mathrm{P}^A = \mathrm{NP}^A = \mathrm{PSPACE}$. For $B$, let $L_B = \{1^n : B \text{ contains a string of length } n\}$, which is in $\mathrm{NP}^B$; construct $B$ in stages so that each polynomial-time oracle machine, which can query only polynomially many of the $2^n$ strings of length $n$, answers incorrectly on some $1^n$. Since a relativizing proof would give the same answer relative to both oracles, **no relativizing technique settles P vs NP**. Non-relativizing results do exist, notably $\mathrm{IP} = \mathrm{PSPACE}$, which fails relative to some oracles.

### Natural proofs

A lower-bound argument against a circuit class $\mathcal{C}$ is **natural** if it identifies a property of Boolean functions that is

1. **useful:** no function computable in $\mathcal{C}$ has it;
2. **large:** a random function has it with non-negligible probability;
3. **constructive:** it can be decided in time polynomial in the truth-table size $2^n$.

Most known circuit lower bounds, including those for $\mathrm{AC}^0$ and $\mathrm{AC}^0[p]$, are natural.

**Theorem (Razborov-Rudich 1994).** If pseudorandom function families secure against subexponential-size circuits exist, then no natural property is useful against $\mathrm{P/poly}$.

A large, constructive property is an efficient test that distinguishes truly random functions from pseudorandom ones, because pseudorandom functions are computable by small circuits and so lack a useful property. Such a test would break the pseudorandom function family. Proving strong lower bounds for general circuits therefore requires non-natural arguments, assuming standard cryptography is secure.

### Algebrization

**Theorem (Aaronson-Wigderson 2008).** A technique **algebrizes** if it remains valid when one side of the statement receives an oracle $A$ and the other receives a low-degree extension $\tilde{A}$ of $A$ over a finite field. Arithmetization-based results, including $\mathrm{IP} = \mathrm{PSPACE}$, algebrize, and there are algebraic oracles relative to which $\mathrm{P} = \mathrm{NP}$ and others relative to which $\mathrm{P} \neq \mathrm{NP}$. Hence **no algebrizing technique resolves P vs NP**.

### Approaches beyond the barriers

- **The algorithmic method** (Williams) derives lower bounds from nontrivial algorithms; the $\mathrm{ACC}^0$ lower bounds are the main success.
- **Meta-complexity** studies the complexity of complexity-theoretic problems themselves, such as the Minimum Circuit Size Problem (MCSP) and time-bounded Kolmogorov complexity. Liu and Pass (2020) showed that one-way functions exist if and only if a time-bounded Kolmogorov complexity problem is mildly hard on average, tying cryptography directly to a natural complexity question.
- **Algebraic complexity.** Geometric complexity theory (Mulmuley-Sohoni) set out to separate VP from VNP through representation theory, as a step towards P vs NP. The separation was proved in 2026 by another route, using a variant of Strassen's asymptotic spectrum of tensors together with diagonalization, and almost no algebraic geometry. Whether those methods say anything about Boolean circuits beyond the first superlinear bounds is the obvious next question.
- **Proof complexity** asks whether every tautology has short proofs in a given proof system; super-polynomial lower bounds for all proof systems would imply $\mathrm{NP} \neq \mathrm{coNP}$ (Cook-Reckhow 1979).

## P vs NP

**The question.** Is $\mathrm{P} = \mathrm{NP}$? Equivalently: whenever a solution can be verified in polynomial time, can one be found in polynomial time? Equivalently: is $\mathrm{SAT} \in \mathrm{P}$? It is one of the seven Clay Millennium Prize Problems and remains open as of December 2026.

Most researchers believe $\mathrm{P} \neq \mathrm{NP}$. The evidence is indirect: no polynomial algorithm has been found for any of thousands of NP-complete problems from unrelated fields, despite intense effort; $\mathrm{P} = \mathrm{NP}$ would collapse PH to P and make finding proofs of mathematical theorems (of polynomial length) as easy as checking them; and it would collapse the whole polynomial hierarchy. The refutation of ETH is a reminder that "nobody has found one" is weak evidence by itself, but ETH was a claim about one precise running time, and polynomial-time algorithms for SAT are a far larger step.

### What depends on the answer

Worst-case $\mathrm{P} \neq \mathrm{NP}$ is not enough for cryptography, which needs problems that are hard *on average* and for which hard instances can be generated with known solutions. Impagliazzo (1995) described five possible worlds consistent with current knowledge:

| World | What holds | Consequences |
|---|---|---|
| Algorithmica | $\mathrm{P} = \mathrm{NP}$ (or effectively so) | Search and optimization are easy; public-key cryptography is impossible |
| Heuristica | $\mathrm{P} \neq \mathrm{NP}$, but NP is easy on average | Hard instances exist but are hard to find |
| Pessiland | Hard-on-average problems exist, but no one-way functions | Hardness without cryptography |
| Minicrypt | One-way functions exist, but no public-key encryption | Private-key cryptography, signatures, pseudorandomness |
| Cryptomania | Public-key cryptography exists | The world that current practice assumes |

Proving $\mathrm{P} \neq \mathrm{NP}$ would rule out only Algorithmica. Placing the world in Cryptomania requires stronger, average-case assumptions; see [Cryptography](../cryptography/).

### NP-intermediate problems

**Theorem (Ladner 1975).** If $\mathrm{P} \neq \mathrm{NP}$, there are problems in $\mathrm{NP}$ that are neither in P nor NP-complete.

The proof removes parts of SAT by a delayed-diagonalization construction, producing a language too sparse to be complete but too hard to be in P. Natural candidates include **factoring** and **discrete logarithm** (both in $\mathrm{NP} \cap \mathrm{coNP}$ as decision problems, so NP-completeness would imply $\mathrm{NP} = \mathrm{coNP}$) and **graph isomorphism**. Babai (2015, with a 2017 correction) placed graph isomorphism in quasipolynomial time $\exp\big((\log n)^{O(1)}\big)$, and a November 2026 [preprint](https://arxiv.org/abs/2611.01399) by Hajiaghayi and JafariRaviz claims $n^{O(\log n)}$. It was already known that GI is not NP-complete unless PH collapses to its second level (Boppana-Håstad-Zachos 1987).

## References

1. Arora, S., & Barak, B. (2009). *Computational Complexity: A Modern Approach*. Cambridge University Press.
2. Sipser, M. (2012). *Introduction to the Theory of Computation* (3rd ed.). Cengage.
3. Papadimitriou, C. (1994). *Computational Complexity*. Addison-Wesley.
4. Goldreich, O. (2008). *Computational Complexity: A Conceptual Perspective*. Cambridge University Press.
5. Cook, S. (1971). "The complexity of theorem-proving procedures." *STOC*.
6. Karp, R. (1972). "Reducibility among combinatorial problems." In *Complexity of Computer Computations*.
7. Baker, T., Gill, J., & Solovay, R. (1975). "Relativizations of the P =? NP question." *SIAM Journal on Computing* 4(4).
8. Razborov, A., & Rudich, S. (1997). "Natural proofs." *Journal of Computer and System Sciences* 55(1).
9. Aaronson, S., & Wigderson, A. (2009). "Algebrization: A new barrier in complexity theory." *ACM Transactions on Computation Theory* 1(1).
10. Impagliazzo, R. (1995). "A personal view of average-case complexity." *Structure in Complexity Theory Conference*.
11. Impagliazzo, R., & Wigderson, A. (1997). "P = BPP if E requires exponential circuits: Derandomizing the XOR lemma." *STOC*.
12. Williams, R. (2014). "Nonuniform ACC circuit lower bounds." *Journal of the ACM* 61(1).
13. Cook, J., & Mertz, I. (2024). "Tree evaluation is in space $O(\log n \cdot \log\log n)$." *STOC*.
14. Williams, R. (2025). "Simulating time with square-root space." *STOC*.
15. Ji, Z., Natarajan, A., Vidick, T., Wright, J., & Yuen, H. (2020). "MIP* = RE." arXiv:2001.04383.
16. Alman, J., Duan, R., Vassilevska Williams, V., Xu, Y., Xu, Z., & Zhou, R. (2025). "More asymmetry yields faster matrix multiplication." *SODA*.
17. Fortnow, L. (2026). "2026 Complexity Year in Review" and "The Exponential Time Refutation." *Computational Complexity* blog, with a maintained [list of 2026 results](https://github.com/fortnow/ai-papers/blob/main/2026-results.md).
18. Alman, J., & Vassilevska Williams, V. (2026). "Truly Subquadratic 3SUM and Truly Subcubic APSP via Triangles in Sparse Lopsided Graphs." arXiv:2610.06783.
19. OpenAI (2026). "The Exponential Time Hypothesis is False" and "The matrix multiplication exponent is nine fourths." [Preprints with Lean proofs](https://github.com/openai/math).
20. Anthropic (2026). Papers on VP ≠ VNP and on the refutation of ETH. [Preprints and formal proofs](https://github.com/anthropics/formal-math).

## See also

- [Automata and Formal Languages](../automata-and-formal-languages/): what can be computed with no limit on resources
- [Approximation Algorithms](../approximation-algorithms/): living with NP-hardness, and what the PCP theorem rules out
- [Cryptography](../cryptography/): turning average-case hardness into security
- [Quantum Algorithms Research](../quantum-algorithms-research/): BQP and quantum speedups in detail
- [Algorithm design techniques](../../algorithms/design-techniques.html): the constructive side
