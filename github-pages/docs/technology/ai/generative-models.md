---
layout: docs
title: "AI & ML: Generative Models"
description: "How diffusion, flow matching, GANs, VAEs, autoregressive models and discrete diffusion turn random noise into images, audio and text, and what each one trades away."
permalink: /docs/technology/ai/generative-models.html
---

A **generative model** learns an approximation $p_\theta(\mathbf{x})$ of the distribution its training data came from, so that it can draw new samples and, in some families, say how probable a given sample is. The families differ less in what they can represent than in the route they take from randomness to a finished sample. That route decides how many network calls a sample costs, what the training loss is, and how the model fails.

This page explains each route, with its objective. The losses are derived in more depth on [Loss Functions](loss-functions.html), and [Diffusion Fundamentals](../../ai-ml/stable-diffusion-fundamentals.html) covers running image models in practice.

## The Families at a Glance

<figure class="fig fig--wide">
<svg viewBox="0 0 850 312" role="img" aria-label="Six families of generative model shown as the sequence of network calls each makes from noise to a finished sample">
  <defs><marker id="g-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="168" y="34" text-anchor="end">GAN</text>
  <rect class="box" x="182.0" y="12.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="231" y="33" text-anchor="middle">noise</text>
  <rect class="w1" x="308.0" y="12.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="357" y="33" text-anchor="middle">generator</text>
  <path class="edge" d="M281.0 29.0L306.0 29.0" marker-end="url(#g-a)"/>
  <rect class="hot" x="434.0" y="12.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="483" y="33" text-anchor="middle">image</text>
  <path class="edge" d="M407.0 29.0L432.0 29.0" marker-end="url(#g-a)"/>
  <text class="t2" x="550" y="34">1 call. No likelihood</text>
  <text class="th" x="168" y="84" text-anchor="end">VAE</text>
  <rect class="box" x="182.0" y="62.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="231" y="83" text-anchor="middle">noise</text>
  <rect class="w1" x="308.0" y="62.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="357" y="83" text-anchor="middle">decoder</text>
  <path class="edge" d="M281.0 79.0L306.0 79.0" marker-end="url(#g-a)"/>
  <rect class="hot" x="434.0" y="62.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="483" y="83" text-anchor="middle">image</text>
  <path class="edge" d="M407.0 79.0L432.0 79.0" marker-end="url(#g-a)"/>
  <text class="t2" x="550" y="84">1 call. Bound on the likelihood</text>
  <text class="th" x="168" y="134" text-anchor="end">Normalizing flow</text>
  <rect class="box" x="182.0" y="112.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="231" y="133" text-anchor="middle">noise</text>
  <rect class="w1" x="308.0" y="112.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="357" y="133" text-anchor="middle">invertible net</text>
  <path class="edge" d="M281.0 129.0L306.0 129.0" marker-end="url(#g-a)"/>
  <rect class="hot" x="434.0" y="112.0" width="98.0" height="34.0" rx="4"/>
  <text class="t2" x="483" y="133" text-anchor="middle">image</text>
  <path class="edge" d="M407.0 129.0L432.0 129.0" marker-end="url(#g-a)"/>
  <text class="t2" x="550" y="134">1 pass, but every layer must be invertible</text>
  <text class="th" x="168" y="184" text-anchor="end">Diffusion, flow matching</text>
  <rect class="box" x="182.0" y="162.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="210" y="183" text-anchor="middle">noise</text>
  <rect class="w1" x="255.5" y="162.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="284" y="183" text-anchor="middle">net</text>
  <path class="edge" d="M239.0 179.0L253.5 179.0" marker-end="url(#g-a)"/>
  <rect class="w1" x="329.0" y="162.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="357" y="183" text-anchor="middle">net</text>
  <path class="edge" d="M312.5 179.0L327.0 179.0" marker-end="url(#g-a)"/>
  <rect class="w1" x="402.5" y="162.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="430" y="183" text-anchor="middle">net</text>
  <path class="edge" d="M386.0 179.0L400.5 179.0" marker-end="url(#g-a)"/>
  <rect class="hot" x="476.0" y="162.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="504" y="183" text-anchor="middle">image</text>
  <path class="edge" d="M459.5 179.0L474.0 179.0" marker-end="url(#g-a)"/>
  <text class="t2" x="550" y="184">20-50 calls, whole image each time</text>
  <text class="th" x="168" y="234" text-anchor="end">Masked diffusion</text>
  <rect class="box" x="182.0" y="212.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="210" y="233" text-anchor="middle">masks</text>
  <rect class="w1" x="255.5" y="212.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="284" y="233" text-anchor="middle">net</text>
  <path class="edge" d="M239.0 229.0L253.5 229.0" marker-end="url(#g-a)"/>
  <rect class="w1" x="329.0" y="212.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="357" y="233" text-anchor="middle">net</text>
  <path class="edge" d="M312.5 229.0L327.0 229.0" marker-end="url(#g-a)"/>
  <rect class="w1" x="402.5" y="212.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="430" y="233" text-anchor="middle">net</text>
  <path class="edge" d="M386.0 229.0L400.5 229.0" marker-end="url(#g-a)"/>
  <rect class="hot" x="476.0" y="212.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="504" y="233" text-anchor="middle">tokens</text>
  <path class="edge" d="M459.5 229.0L474.0 229.0" marker-end="url(#g-a)"/>
  <text class="t2" x="550" y="234">Tens of calls, many tokens each</text>
  <text class="th" x="168" y="284" text-anchor="end">Autoregressive</text>
  <rect class="box" x="182.0" y="262.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="210" y="283" text-anchor="middle">start</text>
  <rect class="w1" x="255.5" y="262.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="284" y="283" text-anchor="middle">token 1</text>
  <path class="edge" d="M239.0 279.0L253.5 279.0" marker-end="url(#g-a)"/>
  <rect class="w1" x="329.0" y="262.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="357" y="283" text-anchor="middle">token 2</text>
  <path class="edge" d="M312.5 279.0L327.0 279.0" marker-end="url(#g-a)"/>
  <rect class="w1" x="402.5" y="262.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="430" y="283" text-anchor="middle">token 3</text>
  <path class="edge" d="M386.0 279.0L400.5 279.0" marker-end="url(#g-a)"/>
  <rect class="hot" x="476.0" y="262.0" width="56.0" height="34.0" rx="4"/>
  <text class="t2" x="504" y="283" text-anchor="middle">token n</text>
  <path class="edge" d="M459.5 279.0L474.0 279.0" marker-end="url(#g-a)"/>
  <text class="t2" x="550" y="284">One call per token, exact likelihood</text>
</svg>
<figcaption>What happens at generation time. The top three produce everything in one pass; the bottom three spend many calls. Most of the last five years of research has been about getting the quality of the lower rows at the cost of the upper ones.</figcaption>
</figure>

| Family | Training objective | Main weakness | Where it is used (2026) |
|--------|--------------------|---------------|-------------------------|
| Diffusion, flow matching | Regression: predict noise or velocity | Many calls per sample | Images, video, audio, molecules |
| GAN | Two networks in competition | Unstable; drops modes | Super-resolution, vocoders, distilling diffusion models |
| VAE | Reconstruction plus a KL penalty | Blurry samples on its own | The compressor inside latent diffusion |
| Autoregressive | Cross-entropy on the next token | One call per token | Language models, speech, some image generators |
| Normalizing flow | Exact likelihood | Every layer must be invertible | Density estimation, physics |
| Masked diffusion | Cross-entropy on hidden tokens | Quality still behind autoregressive text | Fast text and code generation |

### Two Ways to Be Wrong

No model matches the data exactly, and the training objective decides which mistakes it prefers. Suppose the data form two groups and the model can only produce a single bell curve.

<figure class="fig">
<svg viewBox="0 0 720 222" role="img" aria-label="A single bell curve fitted to two-humped data in two ways: one covers everything including the gap, the other sits on one hump">
  <text class="th" x="20" y="20">Fitted to maximize likelihood</text>
  <text class="t2" x="20" y="38">covers both groups, and the empty middle</text>
  <path class="w1" d="M20.0 210.0L20.0 210.0L21.5 210.0L23.0 210.0L24.5 210.0L26.0 210.0L27.5 210.0L29.0 210.0L30.5 210.0L32.0 210.0L33.5 210.0L35.0 210.0L36.5 210.0L38.0 210.0L39.5 210.0L41.0 210.0L42.5 210.0L44.0 210.0L45.5 210.0L47.0 210.0L48.5 210.0L50.0 210.0L51.5 210.0L53.0 209.9L54.5 209.9L56.0 209.9L57.5 209.9L59.0 209.8L60.5 209.7L62.0 209.6L63.5 209.5L65.0 209.4L66.5 209.2L68.0 209.0L69.5 208.7L71.0 208.3L72.5 207.9L74.0 207.3L75.5 206.6L77.0 205.8L78.5 204.9L80.0 203.7L81.5 202.4L83.0 200.9L84.5 199.1L86.0 197.1L87.5 194.8L89.0 192.2L90.5 189.4L92.0 186.2L93.5 182.8L95.0 179.2L96.5 175.3L98.0 171.2L99.5 167.0L101.0 162.6L102.5 158.1L104.0 153.7L105.5 149.4L107.0 145.1L108.5 141.1L110.0 137.4L111.5 134.0L113.0 131.1L114.5 128.6L116.0 126.7L117.5 125.4L119.0 124.7L120.5 124.5L122.0 125.1L123.5 126.2L125.0 127.9L126.5 130.2L128.0 133.0L129.5 136.2L131.0 139.8L132.5 143.8L134.0 147.9L135.5 152.2L137.0 156.7L138.5 161.1L140.0 165.5L141.5 169.8L143.0 174.0L144.5 177.9L146.0 181.6L147.5 185.1L149.0 188.3L150.5 191.3L152.0 193.9L153.5 196.3L155.0 198.4L156.5 200.3L158.0 201.9L159.5 203.3L161.0 204.5L162.5 205.5L164.0 206.4L165.5 207.1L167.0 207.6L168.5 208.1L170.0 208.5L171.5 208.8L173.0 209.0L174.5 209.2L176.0 209.3L177.5 209.4L179.0 209.4L180.5 209.3L182.0 209.3L183.5 209.1L185.0 209.0L186.5 208.7L188.0 208.4L189.5 208.0L191.0 207.6L192.5 207.0L194.0 206.3L195.5 205.5L197.0 204.6L198.5 203.5L200.0 202.3L201.5 200.9L203.0 199.3L204.5 197.5L206.0 195.6L207.5 193.4L209.0 191.1L210.5 188.6L212.0 186.0L213.5 183.2L215.0 180.3L216.5 177.4L218.0 174.4L219.5 171.5L221.0 168.6L222.5 165.8L224.0 163.2L225.5 160.8L227.0 158.7L228.5 156.8L230.0 155.3L231.5 154.1L233.0 153.4L234.5 153.0L236.0 153.1L237.5 153.6L239.0 154.5L240.5 155.8L242.0 157.4L243.5 159.3L245.0 161.6L246.5 164.1L248.0 166.8L249.5 169.6L251.0 172.5L252.5 175.4L254.0 178.4L255.5 181.3L257.0 184.1L258.5 186.9L260.0 189.5L261.5 191.9L263.0 194.2L264.5 196.2L266.0 198.1L267.5 199.8L269.0 201.4L270.5 202.7L272.0 203.9L273.5 204.9L275.0 205.8L276.5 206.6L278.0 207.2L279.5 207.8L281.0 208.2L282.5 208.6L284.0 208.9L285.5 209.1L287.0 209.3L288.5 209.5L290.0 209.6L291.5 209.7L293.0 209.8L294.5 209.8L296.0 209.9L297.5 209.9L299.0 209.9L300.5 209.9L302.0 210.0L303.5 210.0L305.0 210.0L306.5 210.0L308.0 210.0L309.5 210.0L311.0 210.0L312.5 210.0L314.0 210.0L315.5 210.0L317.0 210.0L318.5 210.0L320.0 210.0L321.5 210.0L323.0 210.0L324.5 210.0L326.0 210.0L327.5 210.0L329.0 210.0L330.5 210.0L332.0 210.0L333.5 210.0L335.0 210.0L336.5 210.0L338.0 210.0L339.5 210.0L341.0 210.0L342.5 210.0L344.0 210.0L345.0 210.0Z"/>
  <path class="s2" d="M20.0 208.0L21.5 207.9L23.0 207.8L24.5 207.6L26.0 207.5L27.5 207.3L29.0 207.1L30.5 207.0L32.0 206.8L33.5 206.6L35.0 206.4L36.5 206.2L38.0 206.0L39.5 205.8L41.0 205.5L42.5 205.3L44.0 205.0L45.5 204.8L47.0 204.5L48.5 204.2L50.0 203.9L51.5 203.6L53.0 203.3L54.5 202.9L56.0 202.6L57.5 202.2L59.0 201.8L60.5 201.5L62.0 201.1L63.5 200.7L65.0 200.2L66.5 199.8L68.0 199.4L69.5 198.9L71.0 198.4L72.5 198.0L74.0 197.5L75.5 197.0L77.0 196.5L78.5 195.9L80.0 195.4L81.5 194.8L83.0 194.3L84.5 193.7L86.0 193.1L87.5 192.6L89.0 192.0L90.5 191.4L92.0 190.8L93.5 190.1L95.0 189.5L96.5 188.9L98.0 188.2L99.5 187.6L101.0 187.0L102.5 186.3L104.0 185.7L105.5 185.0L107.0 184.4L108.5 183.7L110.0 183.1L111.5 182.4L113.0 181.8L114.5 181.1L116.0 180.5L117.5 179.9L119.0 179.2L120.5 178.6L122.0 178.0L123.5 177.4L125.0 176.8L126.5 176.2L128.0 175.7L129.5 175.1L131.0 174.6L132.5 174.0L134.0 173.5L135.5 173.0L137.0 172.5L138.5 172.1L140.0 171.6L141.5 171.2L143.0 170.8L144.5 170.5L146.0 170.1L147.5 169.8L149.0 169.5L150.5 169.2L152.0 168.9L153.5 168.7L155.0 168.5L156.5 168.3L158.0 168.1L159.5 168.0L161.0 167.9L162.5 167.8L164.0 167.8L165.5 167.7L167.0 167.7L168.5 167.8L170.0 167.8L171.5 167.9L173.0 168.0L174.5 168.2L176.0 168.3L177.5 168.5L179.0 168.7L180.5 169.0L182.0 169.3L183.5 169.6L185.0 169.9L186.5 170.2L188.0 170.6L189.5 171.0L191.0 171.4L192.5 171.8L194.0 172.2L195.5 172.7L197.0 173.2L198.5 173.7L200.0 174.2L201.5 174.7L203.0 175.3L204.5 175.8L206.0 176.4L207.5 177.0L209.0 177.6L210.5 178.2L212.0 178.8L213.5 179.4L215.0 180.1L216.5 180.7L218.0 181.3L219.5 182.0L221.0 182.6L222.5 183.3L224.0 183.9L225.5 184.6L227.0 185.2L228.5 185.9L230.0 186.5L231.5 187.2L233.0 187.8L234.5 188.5L236.0 189.1L237.5 189.7L239.0 190.3L240.5 191.0L242.0 191.6L243.5 192.2L245.0 192.8L246.5 193.3L248.0 193.9L249.5 194.5L251.0 195.0L252.5 195.6L254.0 196.1L255.5 196.6L257.0 197.1L258.5 197.6L260.0 198.1L261.5 198.6L263.0 199.1L264.5 199.5L266.0 200.0L267.5 200.4L269.0 200.8L270.5 201.2L272.0 201.6L273.5 202.0L275.0 202.3L276.5 202.7L278.0 203.0L279.5 203.4L281.0 203.7L282.5 204.0L284.0 204.3L285.5 204.6L287.0 204.8L288.5 205.1L290.0 205.4L291.5 205.6L293.0 205.8L294.5 206.1L296.0 206.3L297.5 206.5L299.0 206.7L300.5 206.9L302.0 207.0L303.5 207.2L305.0 207.4L306.5 207.5L308.0 207.7L309.5 207.8L311.0 207.9L312.5 208.1L314.0 208.2L315.5 208.3L317.0 208.4L318.5 208.5L320.0 208.6L321.5 208.7L323.0 208.8L324.5 208.9L326.0 208.9L327.5 209.0L329.0 209.1L330.5 209.1L332.0 209.2L333.5 209.2L335.0 209.3L336.5 209.4L338.0 209.4L339.5 209.4L341.0 209.5L342.5 209.5L344.0 209.6"/>
  <path class="axis" d="M20.0 210.0L345.0 210.0"/>
  <text x="72" y="128" text-anchor="end">data</text>
  <text x="195" y="158" text-anchor="middle">model</text>
  <text class="th" x="375" y="20">Fitted to look real</text>
  <text class="t2" x="375" y="38">perfect samples, one group missing</text>
  <path class="w1" d="M375.0 210.0L375.0 210.0L376.5 210.0L378.0 210.0L379.5 210.0L381.0 210.0L382.5 210.0L384.0 210.0L385.5 210.0L387.0 210.0L388.5 210.0L390.0 210.0L391.5 210.0L393.0 210.0L394.5 210.0L396.0 210.0L397.5 210.0L399.0 210.0L400.5 210.0L402.0 210.0L403.5 210.0L405.0 210.0L406.5 210.0L408.0 209.9L409.5 209.9L411.0 209.9L412.5 209.9L414.0 209.8L415.5 209.7L417.0 209.6L418.5 209.5L420.0 209.4L421.5 209.2L423.0 209.0L424.5 208.7L426.0 208.3L427.5 207.9L429.0 207.3L430.5 206.6L432.0 205.8L433.5 204.9L435.0 203.7L436.5 202.4L438.0 200.9L439.5 199.1L441.0 197.1L442.5 194.8L444.0 192.2L445.5 189.4L447.0 186.2L448.5 182.8L450.0 179.2L451.5 175.3L453.0 171.2L454.5 167.0L456.0 162.6L457.5 158.1L459.0 153.7L460.5 149.4L462.0 145.1L463.5 141.1L465.0 137.4L466.5 134.0L468.0 131.1L469.5 128.6L471.0 126.7L472.5 125.4L474.0 124.7L475.5 124.5L477.0 125.1L478.5 126.2L480.0 127.9L481.5 130.2L483.0 133.0L484.5 136.2L486.0 139.8L487.5 143.8L489.0 147.9L490.5 152.2L492.0 156.7L493.5 161.1L495.0 165.5L496.5 169.8L498.0 174.0L499.5 177.9L501.0 181.6L502.5 185.1L504.0 188.3L505.5 191.3L507.0 193.9L508.5 196.3L510.0 198.4L511.5 200.3L513.0 201.9L514.5 203.3L516.0 204.5L517.5 205.5L519.0 206.4L520.5 207.1L522.0 207.6L523.5 208.1L525.0 208.5L526.5 208.8L528.0 209.0L529.5 209.2L531.0 209.3L532.5 209.4L534.0 209.4L535.5 209.3L537.0 209.3L538.5 209.1L540.0 209.0L541.5 208.7L543.0 208.4L544.5 208.0L546.0 207.6L547.5 207.0L549.0 206.3L550.5 205.5L552.0 204.6L553.5 203.5L555.0 202.3L556.5 200.9L558.0 199.3L559.5 197.5L561.0 195.6L562.5 193.4L564.0 191.1L565.5 188.6L567.0 186.0L568.5 183.2L570.0 180.3L571.5 177.4L573.0 174.4L574.5 171.5L576.0 168.6L577.5 165.8L579.0 163.2L580.5 160.8L582.0 158.7L583.5 156.8L585.0 155.3L586.5 154.1L588.0 153.4L589.5 153.0L591.0 153.1L592.5 153.6L594.0 154.5L595.5 155.8L597.0 157.4L598.5 159.3L600.0 161.6L601.5 164.1L603.0 166.8L604.5 169.6L606.0 172.5L607.5 175.4L609.0 178.4L610.5 181.3L612.0 184.1L613.5 186.9L615.0 189.5L616.5 191.9L618.0 194.2L619.5 196.2L621.0 198.1L622.5 199.8L624.0 201.4L625.5 202.7L627.0 203.9L628.5 204.9L630.0 205.8L631.5 206.6L633.0 207.2L634.5 207.8L636.0 208.2L637.5 208.6L639.0 208.9L640.5 209.1L642.0 209.3L643.5 209.5L645.0 209.6L646.5 209.7L648.0 209.8L649.5 209.8L651.0 209.9L652.5 209.9L654.0 209.9L655.5 209.9L657.0 210.0L658.5 210.0L660.0 210.0L661.5 210.0L663.0 210.0L664.5 210.0L666.0 210.0L667.5 210.0L669.0 210.0L670.5 210.0L672.0 210.0L673.5 210.0L675.0 210.0L676.5 210.0L678.0 210.0L679.5 210.0L681.0 210.0L682.5 210.0L684.0 210.0L685.5 210.0L687.0 210.0L688.5 210.0L690.0 210.0L691.5 210.0L693.0 210.0L694.5 210.0L696.0 210.0L697.5 210.0L699.0 210.0L700.0 210.0Z"/>
  <path class="s2" d="M375.0 210.0L376.5 210.0L378.0 210.0L379.5 210.0L381.0 210.0L382.5 210.0L384.0 210.0L385.5 210.0L387.0 210.0L388.5 210.0L390.0 210.0L391.5 210.0L393.0 210.0L394.5 210.0L396.0 210.0L397.5 210.0L399.0 210.0L400.5 210.0L402.0 210.0L403.5 210.0L405.0 210.0L406.5 209.9L408.0 209.9L409.5 209.9L411.0 209.8L412.5 209.8L414.0 209.7L415.5 209.6L417.0 209.4L418.5 209.2L420.0 209.0L421.5 208.7L423.0 208.3L424.5 207.8L426.0 207.2L427.5 206.4L429.0 205.5L430.5 204.4L432.0 203.0L433.5 201.4L435.0 199.5L436.5 197.3L438.0 194.8L439.5 191.8L441.0 188.4L442.5 184.6L444.0 180.3L445.5 175.6L447.0 170.4L448.5 164.7L450.0 158.6L451.5 152.2L453.0 145.3L454.5 138.3L456.0 131.0L457.5 123.6L459.0 116.2L460.5 108.9L462.0 101.9L463.5 95.2L465.0 89.0L466.5 83.4L468.0 78.5L469.5 74.4L471.0 71.2L472.5 69.0L474.0 67.8L475.5 67.6L477.0 68.4L478.5 70.3L480.0 73.2L481.5 77.0L483.0 81.7L484.5 87.0L486.0 93.1L487.5 99.6L489.0 106.5L490.5 113.7L492.0 121.1L493.5 128.5L495.0 135.8L496.5 143.0L498.0 149.9L499.5 156.5L501.0 162.7L502.5 168.5L504.0 173.9L505.5 178.8L507.0 183.2L508.5 187.2L510.0 190.7L511.5 193.8L513.0 196.5L514.5 198.8L516.0 200.8L517.5 202.5L519.0 204.0L520.5 205.1L522.0 206.1L523.5 206.9L525.0 207.6L526.5 208.1L528.0 208.5L529.5 208.9L531.0 209.1L532.5 209.4L534.0 209.5L535.5 209.6L537.0 209.7L538.5 209.8L540.0 209.9L541.5 209.9L543.0 209.9L544.5 209.9L546.0 210.0L547.5 210.0L549.0 210.0L550.5 210.0L552.0 210.0L553.5 210.0L555.0 210.0L556.5 210.0L558.0 210.0L559.5 210.0L561.0 210.0L562.5 210.0L564.0 210.0L565.5 210.0L567.0 210.0L568.5 210.0L570.0 210.0L571.5 210.0L573.0 210.0L574.5 210.0L576.0 210.0L577.5 210.0L579.0 210.0L580.5 210.0L582.0 210.0L583.5 210.0L585.0 210.0L586.5 210.0L588.0 210.0L589.5 210.0L591.0 210.0L592.5 210.0L594.0 210.0L595.5 210.0L597.0 210.0L598.5 210.0L600.0 210.0L601.5 210.0L603.0 210.0L604.5 210.0L606.0 210.0L607.5 210.0L609.0 210.0L610.5 210.0L612.0 210.0L613.5 210.0L615.0 210.0L616.5 210.0L618.0 210.0L619.5 210.0L621.0 210.0L622.5 210.0L624.0 210.0L625.5 210.0L627.0 210.0L628.5 210.0L630.0 210.0L631.5 210.0L633.0 210.0L634.5 210.0L636.0 210.0L637.5 210.0L639.0 210.0L640.5 210.0L642.0 210.0L643.5 210.0L645.0 210.0L646.5 210.0L648.0 210.0L649.5 210.0L651.0 210.0L652.5 210.0L654.0 210.0L655.5 210.0L657.0 210.0L658.5 210.0L660.0 210.0L661.5 210.0L663.0 210.0L664.5 210.0L666.0 210.0L667.5 210.0L669.0 210.0L670.5 210.0L672.0 210.0L673.5 210.0L675.0 210.0L676.5 210.0L678.0 210.0L679.5 210.0L681.0 210.0L682.5 210.0L684.0 210.0L685.5 210.0L687.0 210.0L688.5 210.0L690.0 210.0L691.5 210.0L693.0 210.0L694.5 210.0L696.0 210.0L697.5 210.0L699.0 210.0"/>
  <path class="axis" d="M375.0 210.0L700.0 210.0"/>
  <text class="t2" x="590" y="148" text-anchor="middle">ignored</text>
  <text x="450" y="85" text-anchor="end">model</text>
</svg>
<figcaption>The same too-simple model fitted to the same two-group data under the two directions of KL divergence. Left, forward KL: every example must be explained, so the model spreads out and also produces things that do not exist. Right, reverse KL: every sample must look real, so the model drops a group. Blurry VAE samples and GAN mode collapse are the practical versions of these two errors.</figcaption>
</figure>

Maximizing likelihood is the same as minimizing $D_{\mathrm{KL}}(p_{\text{data}} \,\|\, p_\theta)$, which punishes the model for giving any real example a low probability. The opposite direction, $D_{\mathrm{KL}}(p_\theta \,\|\, p_{\text{data}})$, punishes it for producing anything unrealistic. Likelihood-based families lean toward the first error, GANs toward something like the second. Several practical tools, including guidance and low sampling temperature, deliberately move a likelihood-trained model from the first toward the second: fewer odd samples, less variety.

## Diffusion Models

Diffusion models (Sohl-Dickstein et al., 2015; made practical by **DDPM**, Ho, Jain and Abbeel, 2020) start from an observation: destroying an image with noise is easy, and undoing a *small* amount of that damage is a problem a network can learn. A fixed *forward process* turns data into Gaussian noise gradually. The network learns to reverse it. To generate, start from pure noise and apply the network repeatedly.

### DDPM: The Discrete-Time Formulation

With a variance schedule $\beta_1, \dots, \beta_T$ and $\bar\alpha_t = \prod_{s=1}^{t}(1-\beta_s)$, the noisy version at any step can be produced in one shot:

$$\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon, \qquad \varepsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).$$

The reverse transitions $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ are Gaussians whose mean is computed from a network $\varepsilon_\theta$ that predicts the added noise. After reweighting, the variational bound on the likelihood becomes plain regression:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t,\,\mathbf{x}_0,\,\varepsilon}\left[\left\lVert \varepsilon - \varepsilon_\theta(\mathbf{x}_t, t)\right\rVert^2\right].$$

Training is therefore: take an image, a timestep and a noise vector; mix them; regress the noise. There is no adversary and no intractable integral, which is why it is so much more stable than GAN training.

**What the network really learns.** A regression with squared error learns the *average* answer. Many clean images could have produced a given noisy one, so the network's best prediction is their mean, $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$. From pure noise that is a grey blur, the average of the whole dataset. This is why one step is not enough: each small step commits to a little more detail, which narrows the set of images still possible, which sharpens the next average.

**Parameterizations.** The network can predict the noise $\varepsilon$, the clean image $\mathbf{x}_0$, or the *velocity* $\mathbf{v} = \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1-\bar\alpha_t}\,\mathbf{x}_0$ (Salimans and Ho, 2022). Any one gives the others by algebra, but they weight noise levels differently. Predicting $\varepsilon$ breaks down when almost everything is noise, because a tiny error in $\varepsilon$ becomes a huge one in $\mathbf{x}_0$; $\mathbf{v}$ behaves well at both ends.

**Schedules.** The schedule decides how much training and sampling effort goes to each noise level.

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Signal-to-noise ratio over time for the DDPM linear schedule, the cosine schedule and rectified flow">
  <path class="grid" d="M70.0 245.0L630.0 245.0"/>
  <text class="t2" x="62" y="249" text-anchor="end">−40</text>
  <path class="grid" d="M70.0 190.0L630.0 190.0"/>
  <text class="t2" x="62" y="194" text-anchor="end">−20</text>
  <path class="axis" d="M70.0 135.0L630.0 135.0"/>
  <text class="t2" x="62" y="139" text-anchor="end">0</text>
  <path class="grid" d="M70.0 80.0L630.0 80.0"/>
  <text class="t2" x="62" y="84" text-anchor="end">+20</text>
  <path class="grid" d="M70.0 25.0L630.0 25.0"/>
  <text class="t2" x="62" y="29" text-anchor="end">+40</text>
  <text class="t2" x="70" y="264" text-anchor="middle">clean</text>
  <text class="t2" x="210" y="264" text-anchor="middle">0.25</text>
  <text class="t2" x="350" y="264" text-anchor="middle">0.5</text>
  <text class="t2" x="490" y="264" text-anchor="middle">0.75</text>
  <text class="t2" x="630" y="264" text-anchor="middle">noise</text>
  <text class="t2" x="350" y="284" text-anchor="middle">time t, as a fraction of the schedule</text>
  <text class="t2" x="14" y="14">Signal-to-noise ratio (dB)</text>
  <path class="s1" d="M72.2 48.2L75.0 58.3L77.8 66.5L80.6 72.5L83.4 77.2L86.2 81.2L89.0 84.6L91.8 87.6L94.6 90.2L97.4 92.6L100.2 94.8L102.9 96.8L105.7 98.7L108.5 100.4L111.3 102.0L114.1 103.5L116.9 105.0L119.7 106.4L122.5 107.7L125.3 108.9L128.1 110.1L130.9 111.2L133.7 112.3L136.4 113.4L139.2 114.4L142.0 115.4L144.8 116.4L147.6 117.3L150.4 118.2L153.2 119.1L156.0 120.0L158.8 120.8L161.6 121.7L164.4 122.5L167.2 123.2L169.9 124.0L172.7 124.8L175.5 125.5L178.3 126.3L181.1 127.0L183.9 127.7L186.7 128.4L189.5 129.1L192.3 129.8L195.1 130.5L197.9 131.1L200.7 131.8L203.4 132.4L206.2 133.1L209.0 133.7L211.8 134.4L214.6 135.0L217.4 135.6L220.2 136.2L223.0 136.9L225.8 137.5L228.6 138.1L231.4 138.7L234.2 139.3L236.9 139.9L239.7 140.5L242.5 141.1L245.3 141.7L248.1 142.3L250.9 142.9L253.7 143.5L256.5 144.1L259.3 144.6L262.1 145.1L264.9 145.7L267.6 146.3L270.4 146.9L273.2 147.5L276.0 148.1L278.8 148.7L281.6 149.3L284.4 149.9L287.2 150.5L290.0 151.1L292.8 151.7L295.6 152.3L298.4 152.9L301.1 153.5L303.9 154.1L306.7 154.7L309.5 155.3L312.3 155.9L315.1 156.5L317.9 157.2L320.7 157.8L323.5 158.4L326.3 159.0L329.1 159.7L331.9 160.3L334.6 160.9L337.4 161.6L340.2 162.2L343.0 162.8L345.8 163.5L348.6 164.1L351.4 164.8L354.2 165.5L357.0 166.1L359.8 166.8L362.6 167.5L365.4 168.1L368.1 168.8L370.9 169.5L373.7 170.2L376.5 170.9L379.3 171.6L382.1 172.3L384.9 173.0L387.7 173.7L390.5 174.4L393.3 175.1L396.1 175.8L398.9 176.6L401.6 177.3L404.4 178.0L407.2 178.8L410.0 179.5L412.8 180.3L415.6 181.0L418.4 181.8L421.2 182.6L424.0 183.3L426.8 184.1L429.6 184.9L432.4 185.7L435.1 186.5L437.9 187.3L440.7 188.1L443.5 188.7L446.3 189.6L449.1 190.4L451.9 191.2L454.7 192.0L457.5 192.9L460.3 193.7L463.1 194.6L465.8 195.4L468.6 196.3L471.4 197.2L474.2 198.0L477.0 198.9L479.8 199.8L482.6 200.7L485.4 201.6L488.2 202.5L491.0 203.4L493.8 204.3L496.6 205.2L499.3 206.1L502.1 207.1L504.9 208.0L507.7 208.9L510.5 209.9L513.3 210.8L516.1 211.8L518.9 212.8L521.7 213.7L524.5 214.7L527.3 215.7L530.1 216.7L532.8 217.7L535.6 218.7L538.4 219.7L541.2 220.7L544.0 221.7L546.8 222.8L549.6 223.8L552.4 224.8L555.2 225.9L558.0 226.9L560.8 228.0L563.6 229.0L566.3 230.1L569.1 231.2L571.9 232.3L574.7 233.3L577.5 234.4L580.3 235.5L583.1 236.6L585.9 237.7L588.7 238.9L591.5 240.0L594.3 241.1L597.1 242.2L599.8 243.4L602.6 244.5"/>
  <path class="s2" d="M72.2 32.9L75.0 45.3L77.8 52.7L80.6 58.2L83.4 62.6L86.2 66.3L89.0 69.4L91.8 72.2L94.6 74.7L97.4 76.9L100.2 79.0L102.9 80.9L105.7 82.6L108.5 84.3L111.3 85.8L114.1 87.3L116.9 88.6L119.7 89.9L122.5 91.1L125.3 92.3L128.1 93.4L130.9 94.5L133.7 95.5L136.4 96.5L139.2 97.5L142.0 98.4L144.8 99.3L147.6 100.1L150.4 100.9L153.2 101.8L156.0 102.5L158.8 103.3L161.6 104.0L164.4 104.8L167.2 105.5L169.9 106.1L172.7 106.8L175.5 107.5L178.3 108.1L181.1 108.7L183.9 109.3L186.7 109.9L189.5 110.5L192.3 111.1L195.1 111.7L197.9 112.2L200.7 112.8L203.4 113.3L206.2 113.9L209.0 114.4L211.8 114.9L214.6 115.4L217.4 115.9L220.2 116.4L223.0 116.9L225.8 117.4L228.6 117.8L231.4 118.3L234.2 118.8L236.9 119.2L239.7 119.7L242.5 120.1L245.3 120.6L248.1 121.0L250.9 121.4L253.7 121.9L256.5 122.3L259.3 122.7L262.1 123.1L264.9 123.6L267.6 124.0L270.4 124.4L273.2 124.8L276.0 125.2L278.8 125.6L281.6 126.0L284.4 126.4L287.2 126.8L290.0 127.2L292.8 127.6L295.6 128.0L298.4 128.3L301.1 128.7L303.9 129.1L306.7 129.5L309.5 129.9L312.3 130.3L315.1 130.6L317.9 131.0L320.7 131.4L323.5 131.8L326.3 132.1L329.1 132.5L331.9 132.9L334.6 133.3L337.4 133.6L340.2 134.0L343.0 134.4L345.8 134.7L348.6 135.1L351.4 135.5L354.2 135.9L357.0 136.2L359.8 136.6L362.6 137.0L365.4 137.3L368.1 137.7L370.9 138.1L373.7 138.5L376.5 138.8L379.3 139.2L382.1 139.6L384.9 140.0L387.7 140.3L390.5 140.7L393.3 141.1L396.1 141.5L398.9 141.9L401.6 142.3L404.4 142.7L407.2 143.1L410.0 143.4L412.8 143.8L415.6 144.2L418.4 144.6L421.2 145.0L424.0 145.4L426.8 145.9L429.6 146.3L432.4 146.7L435.1 147.1L437.9 147.5L440.7 147.9L443.5 148.4L446.3 148.8L449.1 149.2L451.9 149.7L454.7 150.1L457.5 150.6L460.3 151.0L463.1 151.5L465.8 152.0L468.6 152.4L471.4 152.9L474.2 153.4L477.0 153.9L479.8 154.4L482.6 154.9L485.4 155.4L488.2 155.9L491.0 156.4L493.8 157.0L496.6 157.5L499.3 158.1L502.1 158.6L504.9 159.2L507.7 159.8L510.5 160.4L513.3 161.0L516.1 161.6L518.9 162.3L521.7 162.9L524.5 163.6L527.3 164.2L530.1 164.9L532.8 165.6L535.6 166.4L538.4 167.1L541.2 167.9L544.0 168.7L546.8 169.5L549.6 170.4L552.4 171.2L555.2 172.1L558.0 173.1L560.8 174.0L563.6 175.0L566.3 176.1L569.1 177.2L571.9 178.3L574.7 179.5L577.5 180.8L580.3 182.1L583.1 183.5L585.9 185.0L588.7 186.6L591.5 188.2L594.3 190.1L597.1 192.0L599.8 194.1L602.6 196.5L605.4 199.0L608.2 201.9L611.0 205.2L613.8 209.0L616.6 213.5L619.4 219.1L622.2 226.4L625.0 237.0"/>
  <path class="s3" d="M77.8 33.3L80.6 40.7L83.4 46.4L86.2 51.1L89.0 55.0L91.8 58.4L94.6 61.4L97.4 64.1L100.2 66.5L102.9 68.8L105.7 70.8L108.5 72.8L111.3 74.6L114.1 76.3L116.9 77.9L119.7 79.4L122.5 80.8L125.3 82.2L128.1 83.5L130.9 84.7L133.7 85.9L136.4 87.1L139.2 88.2L142.0 89.3L144.8 90.3L147.6 91.4L150.4 92.3L153.2 93.3L156.0 94.2L158.8 95.1L161.6 96.0L164.4 96.9L167.2 97.7L169.9 98.5L172.7 99.3L175.5 100.1L178.3 100.9L181.1 101.6L183.9 102.4L186.7 103.1L189.5 103.8L192.3 104.5L195.1 105.2L197.9 105.9L200.7 106.6L203.4 107.2L206.2 107.9L209.0 108.5L211.8 109.2L214.6 109.8L217.4 110.4L220.2 111.0L223.0 111.6L225.8 112.2L228.6 112.8L231.4 113.4L234.2 114.0L236.9 114.5L239.7 115.1L242.5 115.7L245.3 116.2L248.1 116.8L250.9 117.3L253.7 117.9L256.5 118.4L259.3 118.9L262.1 119.5L264.9 120.0L267.6 120.5L270.4 121.0L273.2 121.6L276.0 122.1L278.8 122.6L281.6 123.1L284.4 123.6L287.2 124.1L290.0 124.6L292.8 125.1L295.6 125.6L298.4 126.1L301.1 126.6L303.9 127.1L306.7 127.6L309.5 128.0L312.3 128.5L315.1 129.0L317.9 129.5L320.7 130.0L323.5 130.5L326.3 130.9L329.1 131.4L331.9 131.9L334.6 132.4L337.4 132.9L340.2 133.3L343.0 133.8L345.8 134.3L348.6 134.8L351.4 135.2L354.2 135.7L357.0 136.2L359.8 136.7L362.6 137.1L365.4 137.6L368.1 138.1L370.9 138.6L373.7 139.1L376.5 139.5L379.3 140.0L382.1 140.5L384.9 141.0L387.7 141.5L390.5 142.0L393.3 142.4L396.1 142.9L398.9 143.4L401.6 143.9L404.4 144.4L407.2 144.9L410.0 145.4L412.8 145.9L415.6 146.4L418.4 146.9L421.2 147.4L424.0 147.9L426.8 148.4L429.6 149.0L432.4 149.5L435.1 150.0L437.9 150.5L440.7 151.1L443.5 151.6L446.3 152.1L449.1 152.7L451.9 153.2L454.7 153.8L457.5 154.3L460.3 154.9L463.1 155.5L465.8 156.0L468.6 156.6L471.4 157.2L474.2 157.8L477.0 158.4L479.8 159.0L482.6 159.6L485.4 160.2L488.2 160.8L491.0 161.5L493.8 162.1L496.6 162.8L499.3 163.4L502.1 164.1L504.9 164.8L507.7 165.5L510.5 166.2L513.3 166.9L516.1 167.6L518.9 168.4L521.7 169.1L524.5 169.9L527.3 170.7L530.1 171.5L532.8 172.3L535.6 173.1L538.4 174.0L541.2 174.9L544.0 175.8L546.8 176.7L549.6 177.7L552.4 178.6L555.2 179.7L558.0 180.7L560.8 181.8L563.6 182.9L566.3 184.1L569.1 185.3L571.9 186.5L574.7 187.8L577.5 189.2L580.3 190.6L583.1 192.1L585.9 193.7L588.7 195.4L591.5 197.2L594.3 199.2L597.1 201.2L599.8 203.5L602.6 205.9L605.4 208.6L608.2 211.6L611.0 215.0L613.8 218.9L616.6 223.6L619.4 229.3L622.2 236.7"/>
  <text x="552" y="240" text-anchor="end">DDPM linear</text>
  <text x="568" y="160">cosine</text>
  <text x="126" y="46">rectified flow</text>
  <text class="t2" x="626" y="128" text-anchor="end">signal = noise</text>
</svg>
<figcaption>Three schedules on one scale. DDPM's original schedule passes the balance point about a quarter of the way through and spends the rest on nearly pure noise, where there is little to learn. The cosine schedule and rectified flow put it in the middle.</figcaption>
</figure>

High-resolution images need schedules shifted toward more noise, because averaging neighbouring pixels cancels noise and leaves the coarse picture visible. **EDM** (Karras et al., 2022) separated schedule, network scaling, loss weighting and sampler into independent choices, and most later work uses its vocabulary.

A small PyTorch implementation of DDPM training, ancestral sampling, DDIM and guidance is in [`diffusion_models.py`](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/ai/diffusion_models.py#L24). Run as a script, it trains a small network on a two-peaked one-dimensional distribution and compares 1000 DDPM steps with 50 DDIM steps.

### The Score-Based (SDE) View

Taking the number of steps to infinity (Song et al., 2021) turns the forward process into a stochastic differential equation,

$$d\mathbf{x} = f(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}.$$

Running it backwards requires only one unknown, the **score** $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$: the direction in which noisy samples become more probable.

$$d\mathbf{x} = \left[f(\mathbf{x}, t) - g(t)^2\, \nabla_{\mathbf{x}} \log p_t(\mathbf{x})\right]dt + g(t)\,d\bar{\mathbf{w}}.$$

The noise predictor already supplies it: $\nabla_{\mathbf{x}} \log p_t(\mathbf{x}_t) \approx -\varepsilon_\theta(\mathbf{x}_t, t)/\sqrt{1-\bar\alpha_t}$. Removing predicted noise and climbing toward higher probability are the same move.

The same distributions at every $t$ are also produced by a process with no randomness at all, the **probability-flow ODE**:

$$\frac{d\mathbf{x}}{dt} = f(\mathbf{x}, t) - \tfrac{1}{2}\,g(t)^2\, \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).$$

This matters in practice. It makes generation a deterministic map from noise to image, so a seed fixes the result and nearby seeds can be interpolated. It allows exact likelihoods. And it makes sampling an ordinary numerical integration, open to better solvers.

### Samplers

Each evaluation of the network is one step of an integrator, and better integrators need fewer.

| Sampler | Type | Typical steps | Notes |
|---------|------|---------------|-------|
| DDPM ancestral | Random | 250-1000 | The original; slow |
| DDIM (2021) | Deterministic | 25-100 | Same trained model, far fewer steps; can be run backwards |
| Euler, Heun (EDM) | Deterministic, 1st and 2nd order | 20-40 | Simple defaults; Heun costs two calls per step |
| DPM-Solver++, UniPC | Deterministic, higher order | 10-25 | Solve the linear part of the ODE exactly |
| Euler ancestral, DPM++ SDE | Random | 20-40 | Fresh noise corrects earlier errors, but results keep changing with step count |

[Diffusion Fundamentals](../../ai-ml/stable-diffusion-fundamentals.html#samplers-and-schedulers) compares them interactively.

### Flow Matching and Rectified Flow

**Flow matching** (Lipman et al., 2023) and **rectified flow** (Liu et al., 2023) drop the stochastic machinery. Join a data point to a noise sample by a straight line,

$$\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\varepsilon, \qquad t \in [0, 1],$$

and train a network to predict the direction of travel along it:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t,\,\mathbf{x}_0,\,\varepsilon}\left[\left\lVert \mathbf{v}_\theta(\mathbf{x}_t, t) - (\varepsilon - \mathbf{x}_0)\right\rVert^2\right].$$

Sampling integrates $d\mathbf{x}/dt = \mathbf{v}_\theta$ from $t=1$ to $t=0$. It is tempting to conclude that the sampling paths are straight and that one step will do. They are not. The training lines cross; the learned velocity at a crossing is the average of all lines through it; and the paths that follow that average bend.

{% include lab.html id="flow-paths" title="Why straight training lines give curved sampling paths" caption="Set the steps to 1: every sample lands on the overall mean, about 0.05, where there is almost no data. Two steps put a quarter of the samples between the modes. Then tick the box to see the straight pairs the model was trained on, and compare with the diffusion path: with an exact model it needs just as many steps. Only reflow removes the crossings, and then a single step is enough." %}

So what does the straight path buy? A simpler loss, a schedule that is balanced without tuning, and a target of uniform scale. **Reflow** goes further: generate noise-image pairs with a trained model and train again on those pairs, whose lines no longer cross. Stable Diffusion 3 (Esser et al., 2024) showed that rectified flow with extra training weight on the middle noise levels beat the standard diffusion formulations it tested, and FLUX and most image and video models since have used it. See the [SD3](../../ai-ml/sd3-guide.html) and [FLUX](../../ai-ml/flux-guide.html) guides.

### Guidance and Conditioning

A conditional model receives the condition $c$, usually text embeddings, through cross-attention (the U-Net era) or by joining text and image tokens in one attention sequence (transformers such as SD3 and FLUX).

On its own it follows the condition only loosely. **Classifier-free guidance** (Ho and Salimans, 2022) trains one network with the condition randomly dropped, then exaggerates the difference the condition makes:

$$\tilde\varepsilon_\theta(\mathbf{x}_t, c) = \varepsilon_\theta(\mathbf{x}_t, \varnothing) + w\left(\varepsilon_\theta(\mathbf{x}_t, c) - \varepsilon_\theta(\mathbf{x}_t, \varnothing)\right).$$

At $w = 1$ this is the plain conditional model. Larger values push samples toward what is most typical of $c$ and away from everything else, trading variety for adherence, and eventually oversaturating. The [guidance section](../../ai-ml/stable-diffusion-fundamentals.html#classifier-free-guidance) shows the effect. It doubles the cost per step unless the model has been *guidance-distilled* to do it in one pass. Spatial conditions such as edges, depth and pose are added by [ControlNet](../../ai-ml/controlnet.html).

### Latent Diffusion and the Backbone

Diffusion on raw pixels spends most of its effort on detail the eye barely notices. **Latent diffusion** (Rombach et al., 2022) first trains an autoencoder that shrinks an image about 8 times per side, runs diffusion on the result, and decodes once at the end. Every Stable Diffusion release and most image and video generators work this way.

The denoiser itself has moved from the convolutional **U-Net** (SD 1.x, SDXL) to the **Diffusion Transformer** (DiT; Peebles and Xie, 2023), which treats the latent as a sequence of patches and improves predictably with compute, as language transformers do. For [video](../../ai-ml/video-generation.html), the patches extend through time.

The autoencoder is also a ceiling: detail it loses cannot be generated. One active line of research removes it and works directly on pixels again, with large patches.

### Fast Sampling: Distillation

Twenty to fifty calls per image is the main cost of diffusion. Distillation trains a student to reach a similar result in one to eight:

- **Progressive distillation** (Salimans and Ho, 2022) repeatedly teaches a student to cover two teacher steps in one.
- **Consistency models** (Song et al., 2023) learn to map any point on a sampling path directly to its end.
- **Adversarial distillation** (SDXL Turbo, 2023) adds a GAN discriminator, which removes the blur that averaging would leave at one to four steps.
- **Distribution matching** compares the student's outputs with the teacher's as distributions, not pair by pair.

A distilled model is usually less varied and less responsive to guidance and negative prompts.

One-step models can also be trained **from scratch**. MeanFlow (2025) learns the *average* velocity over an interval, so one call covers the whole path. On ImageNet at 256 × 256 it reported an FID of 3.43 with a single call, its improved version 1.72, and "drifting" models (February 2026) 1.54. These are the authors' own figures, on class labels, not on open-ended text prompts.

### Applications Beyond Still Images

- **Video.** Diffusion transformers over space-time latents, now often with synchronized sound. [Video Generation](../../ai-ml/video-generation.html) covers the current models.
- **Audio and music.** Latent diffusion (Stable Audio), alongside autoregressive models over codec tokens.
- **Science.** Protein backbone design (RFdiffusion), and structure prediction: AlphaFold 3 produces atomic coordinates with a diffusion module.
- **Robotics.** *Diffusion policies* generate short action sequences from observations. They suit tasks with several equally good ways to act, where averaging them would be a mistake.
- **Editing.** Partial noising, masks or reference images reuse the same denoiser; see [Inpainting and Editing](../../ai-ml/inpainting-editing.html).

## Generative Adversarial Networks (GANs)

A GAN (Goodfellow et al., 2014) trains a **generator** $G$, which maps noise $\mathbf{z}$ to a sample, against a **discriminator** $D$, which tries to tell generated samples from real ones:

$$\min_G \max_D \; \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}\left[\log D(\mathbf{x})\right] + \mathbb{E}_{\mathbf{z}\sim p_{\mathbf{z}}}\left[\log\left(1 - D(G(\mathbf{z}))\right)\right].$$

The discriminator is a learned loss function. It never asks the generator to reproduce a particular image, only to be indistinguishable from real ones, so nothing rewards averaging and the results are sharp.

The same freedom causes the characteristic failures. A generator that makes a few kinds of image perfectly can satisfy the discriminator while ignoring the rest of the data (**mode collapse**). If the discriminator becomes too good, $\log(1 - D)$ flattens and the generator stops learning, so practice uses the *non-saturating* loss $-\log D(G(\mathbf{z}))$. Neither network's loss says whether quality is improving. Wasserstein losses with a gradient penalty, spectral normalization and other fixes help; they are covered under [adversarial objectives](loss-functions.html#adversarial-objectives).

StyleGAN produced photorealistic faces years before diffusion did, but GANs were hard to scale to varied, text-conditioned data. Today they mostly appear as a *component*: the adversarial loss that keeps VAE decoders sharp, few-step distillation, super-resolution (Real-ESRGAN), and speech vocoders.

## Variational Autoencoders (VAEs)

A VAE (Kingma and Welling, 2014) pairs an **encoder** $q_\phi(\mathbf{z} \mid \mathbf{x})$, which maps an input to a small cloud of latent codes, with a **decoder** $p_\theta(\mathbf{x} \mid \mathbf{z})$. The likelihood is intractable, so training maximizes a lower bound on it, the **ELBO**:

$$\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\left[\log p_\theta(\mathbf{x}\mid\mathbf{z})\right] - D_{\mathrm{KL}}\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\|\, p(\mathbf{z})\right).$$

The two terms pull against each other. The first wants each input's code to be precise and distinct. The second wants every cloud to look like the prior $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, so that a random draw from the prior lands somewhere the decoder has seen. The balance leaves a smooth latent space in which nearby codes decode to similar outputs. Sampling is made differentiable by writing $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$, the **reparameterization trick**.

Pure VAE samples are blurry. Overlapping clouds make several inputs share a code, and a Gaussian decoder answers with their average. (If the decoder is very powerful, the opposite can happen: it ignores $\mathbf{z}$ altogether, called *posterior collapse*.)

In latent diffusion the autoencoder is a VAE with a tiny KL weight plus perceptual and adversarial losses. It is a compressor, and the diffusion model supplies the generation. Its channel count, 4 in SD 1.x and SDXL and 16 in SD3 and FLUX.1, largely decides how well small text and faces survive. A **VQ-VAE** replaces the continuous code with entries from a learned codebook, which turns images and audio into tokens that a transformer can model.

## Autoregressive Models

By the chain rule, any joint distribution factors into a sequence of one-step predictions:

$$p(\mathbf{x}) = \prod_{i=1}^{n} p(x_i \mid x_1, \dots, x_{i-1}).$$

Nothing is approximated here, so the model gives exact likelihoods, and the loss is ordinary classification. Training is parallel, since a causal mask lets every position be predicted at once. Generation is not: each token has to exist before the next can be computed, and a token once emitted is never revised.

Every mainstream large language model works this way. [Inside the Transformer](../../llm/transformer-internals.html) explains the network, and [Inference and Serving](../../llm/inference.html) covers decoding rules and speculative decoding.

**Beyond text.** WaveNet and PixelCNN (2016) generated audio samples and pixels one at a time. Modern systems first turn images or audio into tokens, then use a language-model transformer, which lets one network read and write both text and pictures. OpenAI described GPT-4o's image generation (March 2025) as autoregressive. *Visual autoregressive modelling* (VAR, 2024) predicts whole token maps from coarse to fine instead of scanning in rows, and masked autoregressive models (MAR, 2024) replace the codebook with a small diffusion head per token.

## Normalizing Flows

A normalizing flow builds $p_\theta(\mathbf{x})$ from an invertible map $\mathbf{x} = f_\theta(\mathbf{z})$ of a simple density. The change-of-variables formula gives an exact likelihood:

$$\log p_\theta(\mathbf{x}) = \log p(\mathbf{z}) - \log\left|\det \frac{\partial f_\theta(\mathbf{z})}{\partial \mathbf{z}}\right|, \qquad \mathbf{z} = f_\theta^{-1}(\mathbf{x}).$$

The determinant accounts for stretching: where the map spreads points out, density falls. Architectures such as RealNVP and Glow restrict each layer so that the determinant is cheap, and that restriction kept them behind on image quality. They remain useful where the density itself is wanted, as in statistical physics and inference for simulations. *Continuous* normalizing flows replace the layers by an ODE, and flow matching is a way to train those without simulating them.

## Discrete Diffusion for Language

Tokens cannot be made slightly noisy, but they can be hidden. A **masked diffusion language model** starts from a fully masked sequence and fills it in over several passes, committing to the tokens it is most sure of.

<figure class="fig fig--wide">
<svg viewBox="0 0 725 204" role="img" aria-label="Filling eight tokens left to right, one per call, against filling several positions at once in four calls">
  <text class="th" x="4" y="18">Autoregressive: 8 calls</text>
  <rect class="hot" x="4.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="24" y="50" text-anchor="middle">The</text>
  <rect class="box" x="47.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="90.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="133.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="176.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="219.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="262.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="305.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="4.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="24" y="88" text-anchor="middle">The</text>
  <rect class="hot" x="47.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="67" y="88" text-anchor="middle">cat</text>
  <rect class="box" x="90.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="133.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="176.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="219.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="262.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="305.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="4.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="24" y="126" text-anchor="middle">The</text>
  <rect class="w1" x="47.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="67" y="126" text-anchor="middle">cat</text>
  <rect class="hot" x="90.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="110" y="126" text-anchor="middle">sat</text>
  <rect class="box" x="133.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="176.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="219.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="262.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="305.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="4.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="24" y="180" text-anchor="middle">The</text>
  <rect class="w1" x="47.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="67" y="180" text-anchor="middle">cat</text>
  <rect class="w1" x="90.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="110" y="180" text-anchor="middle">sat</text>
  <rect class="w1" x="133.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="153" y="180" text-anchor="middle">on</text>
  <rect class="w1" x="176.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="196" y="180" text-anchor="middle">the</text>
  <rect class="w1" x="219.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="239" y="180" text-anchor="middle">mat</text>
  <rect class="w1" x="262.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="282" y="180" text-anchor="middle">.</text>
  <rect class="hot" x="305.0" y="162.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="325" y="180" text-anchor="middle">&lt;end&gt;</text>
  <text class="t2" x="176" y="155" text-anchor="middle">five more calls</text>
  <text class="th" x="379" y="18">Masked diffusion: 4 calls here</text>
  <rect class="hot" x="379.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="399" y="50" text-anchor="middle">The</text>
  <rect class="box" x="422.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="465.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="508.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="hot" x="551.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="571" y="50" text-anchor="middle">the</text>
  <rect class="box" x="594.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="637.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="680.0" y="32.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="379.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="399" y="88" text-anchor="middle">The</text>
  <rect class="box" x="422.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="box" x="465.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="hot" x="508.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="528" y="88" text-anchor="middle">on</text>
  <rect class="w1" x="551.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="571" y="88" text-anchor="middle">the</text>
  <rect class="box" x="594.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="hot" x="637.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="657" y="88" text-anchor="middle">.</text>
  <rect class="box" x="680.0" y="70.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="379.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="399" y="126" text-anchor="middle">The</text>
  <rect class="hot" x="422.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="442" y="126" text-anchor="middle">cat</text>
  <rect class="box" x="465.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="508.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="528" y="126" text-anchor="middle">on</text>
  <rect class="w1" x="551.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="571" y="126" text-anchor="middle">the</text>
  <rect class="hot" x="594.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="614" y="126" text-anchor="middle">mat</text>
  <rect class="w1" x="637.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="657" y="126" text-anchor="middle">.</text>
  <rect class="box" x="680.0" y="108.0" width="40.0" height="28.0" rx="3"/>
  <rect class="w1" x="379.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="399" y="164" text-anchor="middle">The</text>
  <rect class="w1" x="422.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="442" y="164" text-anchor="middle">cat</text>
  <rect class="hot" x="465.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="485" y="164" text-anchor="middle">sat</text>
  <rect class="w1" x="508.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="528" y="164" text-anchor="middle">on</text>
  <rect class="w1" x="551.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="571" y="164" text-anchor="middle">the</text>
  <rect class="w1" x="594.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="614" y="164" text-anchor="middle">mat</text>
  <rect class="w1" x="637.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="657" y="164" text-anchor="middle">.</text>
  <rect class="hot" x="680.0" y="146.0" width="40.0" height="28.0" rx="3"/>
  <text class="t2" x="700" y="164" text-anchor="middle">&lt;end&gt;</text>
</svg>
<figcaption>Writing the same eight tokens, with new ones highlighted (schematic). The autoregressive model commits to one position per call, in order. The masked model fills in whatever it is most sure of, wherever that is, and can put a mask back over a token it no longer trusts.</figcaption>
</figure>

The attraction is speed on a single request, since one pass can settle many tokens. LLaDA (2025) showed quality competitive with an autoregressive model of similar size. By 2026 the approach had reached products and open weights: Inception's Mercury 2 (February 2026) added reasoning, and Google's DiffusionGemma (June 2026, Apache 2.0) is a mixture-of-experts model with 26 billion parameters. Google claims up to 4 times faster generation on a dedicated GPU, says the gain is largest at small batch sizes, and recommends the ordinary Gemma 4 where quality matters most.

That caveat is general. A busy server already batches many autoregressive requests, which uses the hardware well, so the advantage shrinks. Variable output length and caching are also harder. As of December 2026 autoregressive decoding still runs nearly all production language models.

## Evaluation

There is no single right output, so there is no single right metric.

| Metric | Measures | Watch for |
|--------|----------|-----------|
| FID | Distance between feature statistics of real and generated images | Depends on the feature network and the number of samples; a weak guide to human preference among good models |
| CLIP score | Agreement between image and text | Saturates; blind to counting and composition |
| Precision and recall | Realism and coverage, separately | Sensitive to the feature extractor |
| Bits per dimension | Likelihood | A model can have excellent likelihood and poor samples, or the reverse |
| Human preference | What people choose | Costly; favours polish over accuracy to the prompt |

Precision and recall correspond to the two errors at the top of this page. A single number such as FID mixes them, so a model can improve its score by dropping rare cases. In practice, teams combine automated metrics with prompt suites for specific skills (counting, spatial relations, rendered text) and blind human comparisons. For text models, see [Evaluation](../../llm/evaluation.html).

## See also

- [Loss Functions](loss-functions.html#generative-objectives): the ELBO, adversarial, diffusion and flow objectives derived.
- [Diffusion Fundamentals](../../ai-ml/stable-diffusion-fundamentals.html): samplers, guidance and settings for image models.
- [Video Generation](../../ai-ml/video-generation.html): the same methods over space and time.
- [Deep Learning Architectures](deep-learning-architectures.html): the transformers and convolutional networks underneath.
- [Inference and Serving](../../llm/inference.html): what autoregressive generation costs.
