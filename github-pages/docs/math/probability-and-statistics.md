---
layout: docs
title: "Mathematical Foundations: Probability & Statistics"
description: "Bayes' theorem, the common distributions and how they connect, estimation, intervals, testing and its misuse, the bootstrap, and what data can say about causes."
permalink: /docs/math/probability-and-statistics.html
---

Probability runs forward: given how the world works, what data should I expect? Statistics runs backward: given the data, what can I say about the world? Most errors in practice come from confusing the two directions, so this page starts with the theorem that converts one into the other and returns to it often.

## Conditional probability and Bayes' theorem

The probability of $A$ given $B$ is the share of $B$'s cases in which $A$ also holds, $\Pr(A\mid B)=\Pr(A\cap B)/\Pr(B)$. Conditioning means throwing away every case outside $B$ and renormalizing what is left. Writing the joint probability both ways gives **Bayes' theorem**:

$$\Pr(H\mid D) = \frac{\Pr(D\mid H)\,\Pr(H)}{\Pr(D)}$$

**Example.** A condition affects 1% of people. A test detects 90% of cases (sensitivity) and correctly clears 91% of healthy people (specificity). You test positive. How likely is it that you have the condition?

Count people. Of 1,000, ten have it and nine of those test positive. Of the 990 who do not, 9% test positive, which is 89. So 98 people hold a positive result and 9 of them are ill: about **9%**. The test is not bad. There are just so many healthy people that their few errors outnumber the real cases.

{% include lab.html id="bayes" title="What a positive test means" caption="Squares have the condition, circles do not, and solid marks tested positive. Tick 'Keep only the positive tests' to see conditioning as deletion. Then raise the base rate, and compare how much a better specificity and a better sensitivity each help." %}

At a low base rate it is specificity that matters, because it sets the number of false alarms. The same arithmetic governs fraud detection, intrusion alerts and content moderation, wherever the event sought is rare.

### The odds form

For more than one piece of evidence it is easier to work in odds:

$$\underbrace{\frac{\Pr(H\mid D)}{\Pr(\bar H\mid D)}}_{\text{posterior odds}} = \underbrace{\frac{\Pr(D\mid H)}{\Pr(D\mid \bar H)}}_{\text{likelihood ratio}} \times \underbrace{\frac{\Pr(H)}{\Pr(\bar H)}}_{\text{prior odds}}$$

The evidence enters only through one number. Here a positive result multiplies the odds by $0.90/0.09=10$. Prior odds of 1:99 become 10:99, or 9%. A second, *independent* positive gives 100:99, or 50%. The word independent does the work: if the first false positive came from something about you that will fool the test again, the second result adds little.

> **$\Pr(D\mid H)$ and $\Pr(H\mid D)$ are different numbers.** "The test is right 90% of the time for people with the condition" does not give "I am 90% likely to have it". The same swap, in court, is the prosecutor's fallacy, and in a paper it is the usual misreading of a $p$-value.
{: .key }

## Random variables

### Expectation and variance

A random variable attaches a number to each outcome. Its **expectation** is the average over outcomes weighted by probability, and its **variance** the expected squared distance from that average:

$$\mathbb E[X]=\sum_x x\Pr(X=x), \qquad \operatorname{Var}(X)=\mathbb E\big[(X-\mathbb E[X])^2\big]=\mathbb E[X^2]-\mathbb E[X]^2$$

For a continuous variable, replace the sum with $\int x\,p(x)\,dx$. A density $p(x)$ is probability *per unit of $x$*, so it can exceed 1.

Two rules do most of the work:

- **Expectations always add**, $\mathbb E[X+Y]=\mathbb E[X]+\mathbb E[Y]$, whether or not the variables are independent.
- **Variances add when the variables are uncorrelated.** So the average of $n$ independent measurements has variance $\sigma^2/n$ and standard deviation $\sigma/\sqrt n$. Ten times the precision costs a hundred times the data.

The first rule is stronger than it looks. Hand back $n$ hats at random: how many people get their own on average? Each has probability $1/n$, so the expected total is $n\times 1/n = 1$ for any $n$, with no need to untangle how the events depend on each other.

An expectation does not commute with a nonlinear function: $\mathbb E[1/X]\neq1/\mathbb E[X]$. For convex $f$, **Jensen's inequality** gives the direction, $\mathbb E[f(X)]\ge f(\mathbb E[X])$. Queues are the everyday case. Waiting time is convex in load, so [variable load waits longer](../distributed-systems/resilience-patterns.html) than steady load with the same average.

### Covariance and correlation

$\operatorname{Cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)]$ measures whether two variables move together; divided by $\sigma_X\sigma_Y$ it is the correlation $\rho\in[-1,1]$. In general

$$\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)+2\operatorname{Cov}(X,Y)$$

Positive correlation limits what averaging can do. For $n$ variables with common variance $\sigma^2$ and pairwise correlation $\rho$, the variance of the mean is $\sigma^2\big[\rho+(1-\rho)/n\big]$, which never falls below $\rho\sigma^2$. A thousand servers that share a power supply are not a thousand independent servers.

Independent variables have zero correlation. The reverse fails: if $X$ is symmetric about 0 and $Y=X^2$, then $Y$ is completely determined by $X$ and their correlation is 0. Correlation sees only the linear part of a relationship. For several variables, covariances form a symmetric matrix, whose [eigenvectors](linear-algebra.html#symmetric-and-hermitian-matrices) are the principal axes of the data.

## Distributions and how they connect

A named distribution is a small story about how the data arose. Match the story and the formula follows.

<figure class="fig fig--wide">
<svg viewBox="0 0 890 400" role="img" aria-label="Map of twelve probability distributions with arrows showing how one arises from another">
<defs><marker id="pr-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="8" y="8" width="142" height="92" rx="6"/>
<text class="th" x="79.0" y="26.0" text-anchor="middle">Bernoulli</text>
<path class="grid" d="M20.0 91.0L138.0 91.0"/>
<rect class="f1" x="54.0" y="64.1" width="23.0" height="26.9"/>
<rect class="f1" x="80.0" y="41.0" width="23.0" height="50.0"/>
<rect class="box" x="252" y="8" width="142" height="92" rx="6"/>
<text class="th" x="323.0" y="26.0" text-anchor="middle">Binomial</text>
<path class="grid" d="M264.0 91.0L382.0 91.0"/>
<rect class="f1" x="268.0" y="88.0" width="9.4" height="3.0"/>
<rect class="f1" x="280.4" y="74.9" width="9.4" height="16.1"/>
<rect class="f1" x="292.9" y="53.5" width="9.4" height="37.5"/>
<rect class="f1" x="305.3" y="41.0" width="9.4" height="50.0"/>
<rect class="f1" x="317.8" y="49.3" width="9.4" height="41.7"/>
<rect class="f1" x="330.2" y="68.8" width="9.4" height="22.2"/>
<rect class="f1" x="342.7" y="83.6" width="9.4" height="7.4"/>
<rect class="f1" x="355.1" y="89.6" width="9.4" height="1.4"/>
<rect class="f1" x="367.6" y="90.9" width="9.4" height="0.1"/>
<rect class="box" x="496" y="8" width="142" height="92" rx="6"/>
<text class="th" x="567.0" y="26.0" text-anchor="middle">Normal</text>
<path class="grid" d="M508.0 91.0L626.0 91.0"/>
<path class="s2" d="M508.0 90.8L509.7 90.7L511.4 90.6L513.1 90.4L514.8 90.3L516.6 90.0L518.3 89.7L520.0 89.4L521.7 88.9L523.4 88.3L525.1 87.7L526.8 86.8L528.5 85.9L530.2 84.7L531.9 83.4L533.7 81.9L535.4 80.1L537.1 78.2L538.8 76.0L540.5 73.7L542.2 71.1L543.9 68.4L545.6 65.5L547.3 62.6L549.0 59.6L550.8 56.5L552.5 53.6L554.2 50.8L555.9 48.1L557.6 45.7L559.3 43.5L561.0 41.8L562.7 40.4L564.4 39.5L566.1 39.0L567.9 39.0L569.6 39.5L571.3 40.4L573.0 41.8L574.7 43.5L576.4 45.7L578.1 48.1L579.8 50.8L581.5 53.6L583.2 56.5L585.0 59.6L586.7 62.6L588.4 65.5L590.1 68.4L591.8 71.1L593.5 73.7L595.2 76.0L596.9 78.2L598.6 80.1L600.3 81.9L602.1 83.4L603.8 84.7L605.5 85.9L607.2 86.8L608.9 87.7L610.6 88.3L612.3 88.9L614.0 89.4L615.7 89.7L617.4 90.0L619.2 90.3L620.9 90.4L622.6 90.6L624.3 90.7L626.0 90.8"/>
<rect class="box" x="740" y="8" width="142" height="92" rx="6"/>
<text class="th" x="811.0" y="26.0" text-anchor="middle">Log-normal</text>
<path class="grid" d="M752.0 91.0L870.0 91.0"/>
<path class="s2" d="M752.0 91.0L753.7 90.1L755.4 83.5L757.1 72.0L758.8 60.1L760.6 50.6L762.3 44.1L764.0 40.4L765.7 39.0L767.4 39.2L769.1 40.6L770.8 42.7L772.5 45.4L774.2 48.2L775.9 51.1L777.7 54.1L779.4 56.9L781.1 59.6L782.8 62.2L784.5 64.6L786.2 66.8L787.9 68.8L789.6 70.7L791.3 72.4L793.0 74.0L794.8 75.4L796.5 76.7L798.2 77.9L799.9 79.0L801.6 80.0L803.3 80.9L805.0 81.8L806.7 82.5L808.4 83.2L810.1 83.8L811.9 84.4L813.6 84.9L815.3 85.4L817.0 85.8L818.7 86.2L820.4 86.6L822.1 86.9L823.8 87.2L825.5 87.5L827.2 87.8L829.0 88.0L830.7 88.2L832.4 88.4L834.1 88.6L835.8 88.8L837.5 88.9L839.2 89.1L840.9 89.2L842.6 89.3L844.3 89.4L846.1 89.5L847.8 89.6L849.5 89.7L851.2 89.8L852.9 89.9L854.6 90.0L856.3 90.0L858.0 90.1L859.7 90.2L861.4 90.2L863.2 90.3L864.9 90.3L866.6 90.3L868.3 90.4L870.0 90.4"/>
<rect class="box" x="8" y="154" width="142" height="92" rx="6"/>
<text class="th" x="79.0" y="172.0" text-anchor="middle">Geometric</text>
<path class="grid" d="M20.0 237.0L138.0 237.0"/>
<rect class="f1" x="24.0" y="187.0" width="8.2" height="50.0"/>
<rect class="f1" x="35.2" y="204.5" width="8.2" height="32.5"/>
<rect class="f1" x="46.4" y="215.9" width="8.2" height="21.1"/>
<rect class="f1" x="57.6" y="223.3" width="8.2" height="13.7"/>
<rect class="f1" x="68.8" y="228.1" width="8.2" height="8.9"/>
<rect class="f1" x="80.0" y="231.2" width="8.2" height="5.8"/>
<rect class="f1" x="91.2" y="233.2" width="8.2" height="3.8"/>
<rect class="f1" x="102.4" y="234.5" width="8.2" height="2.5"/>
<rect class="f1" x="113.6" y="235.4" width="8.2" height="1.6"/>
<rect class="f1" x="124.8" y="236.0" width="8.2" height="1.0"/>
<rect class="box" x="252" y="154" width="142" height="92" rx="6"/>
<text class="th" x="323.0" y="172.0" text-anchor="middle">Poisson</text>
<path class="grid" d="M264.0 237.0L382.0 237.0"/>
<rect class="f1" x="268.0" y="221.0" width="8.2" height="16.0"/>
<rect class="f1" x="279.2" y="197.0" width="8.2" height="40.0"/>
<rect class="f1" x="290.4" y="187.0" width="8.2" height="50.0"/>
<rect class="f1" x="301.6" y="195.3" width="8.2" height="41.7"/>
<rect class="f1" x="312.8" y="211.0" width="8.2" height="26.0"/>
<rect class="f1" x="324.0" y="224.0" width="8.2" height="13.0"/>
<rect class="f1" x="335.2" y="231.6" width="8.2" height="5.4"/>
<rect class="f1" x="346.4" y="235.1" width="8.2" height="1.9"/>
<rect class="f1" x="357.6" y="236.4" width="8.2" height="0.6"/>
<rect class="f1" x="368.8" y="236.8" width="8.2" height="0.2"/>
<rect class="box" x="496" y="154" width="142" height="92" rx="6"/>
<text class="th" x="567.0" y="172.0" text-anchor="middle">Chi-squared</text>
<path class="grid" d="M508.0 237.0L626.0 237.0"/>
<path class="s2" d="M508.0 228.5L509.7 203.5L511.4 194.1L513.1 189.1L514.8 186.4L516.6 185.2L518.3 185.0L520.0 185.5L521.7 186.6L523.4 188.0L525.1 189.7L526.8 191.5L528.5 193.4L530.2 195.4L531.9 197.5L533.7 199.5L535.4 201.5L537.1 203.4L538.8 205.3L540.5 207.2L542.2 209.0L543.9 210.7L545.6 212.3L547.3 213.8L549.0 215.3L550.8 216.7L552.5 218.0L554.2 219.3L555.9 220.5L557.6 221.6L559.3 222.6L561.0 223.6L562.7 224.5L564.4 225.4L566.1 226.2L567.9 226.9L569.6 227.6L571.3 228.3L573.0 228.9L574.7 229.5L576.4 230.0L578.1 230.5L579.8 231.0L581.5 231.4L583.2 231.8L585.0 232.2L586.7 232.6L588.4 232.9L590.1 233.2L591.8 233.5L593.5 233.7L595.2 234.0L596.9 234.2L598.6 234.4L600.3 234.6L602.1 234.8L603.8 234.9L605.5 235.1L607.2 235.2L608.9 235.4L610.6 235.5L612.3 235.6L614.0 235.7L615.7 235.8L617.4 235.9L619.2 236.0L620.9 236.1L622.6 236.1L624.3 236.2L626.0 236.3"/>
<rect class="box" x="740" y="154" width="142" height="92" rx="6"/>
<text class="th" x="811.0" y="172.0" text-anchor="middle">Student t</text>
<path class="grid" d="M752.0 237.0L870.0 237.0"/>
<path class="s2" d="M752.0 235.9L753.5 235.9L755.0 235.8L756.5 235.7L758.0 235.6L759.5 235.5L761.0 235.3L762.5 235.2L763.9 235.1L765.4 234.9L766.9 234.7L768.4 234.5L769.9 234.2L771.4 233.9L772.9 233.6L774.4 233.3L775.9 232.9L777.4 232.4L778.9 231.9L780.4 231.3L781.9 230.6L783.4 229.8L784.9 228.9L786.4 227.8L787.8 226.6L789.3 225.1L790.8 223.5L792.3 221.6L793.8 219.4L795.3 216.8L796.8 213.9L798.3 210.7L799.8 207.1L801.3 203.3L802.8 199.3L804.3 195.4L805.8 191.7L807.3 188.5L808.8 186.2L810.3 185.0L811.7 185.0L813.2 186.2L814.7 188.5L816.2 191.7L817.7 195.4L819.2 199.3L820.7 203.3L822.2 207.1L823.7 210.7L825.2 213.9L826.7 216.8L828.2 219.4L829.7 221.6L831.2 223.5L832.7 225.1L834.2 226.6L835.6 227.8L837.1 228.9L838.6 229.8L840.1 230.6L841.6 231.3L843.1 231.9L844.6 232.4L846.1 232.9L847.6 233.3L849.1 233.6L850.6 233.9L852.1 234.2L853.6 234.5L855.1 234.7L856.6 234.9L858.1 235.1L859.5 235.2L861.0 235.3L862.5 235.5L864.0 235.6L865.5 235.7L867.0 235.8L868.5 235.9L870.0 235.9"/>
<rect class="box" x="8" y="300" width="142" height="92" rx="6"/>
<text class="th" x="79.0" y="318.0" text-anchor="middle">Exponential</text>
<path class="grid" d="M20.0 383.0L138.0 383.0"/>
<path class="s2" d="M20.0 331.0L22.0 334.8L24.0 338.4L26.0 341.6L28.0 344.7L30.0 347.5L32.0 350.1L34.0 352.5L36.0 354.8L38.0 356.8L40.0 358.7L42.0 360.5L44.0 362.2L46.0 363.7L48.0 365.1L50.0 366.4L52.0 367.7L54.0 368.8L56.0 369.8L58.0 370.8L60.0 371.7L62.0 372.5L64.0 373.3L66.0 374.0L68.0 374.7L70.0 375.3L72.0 375.8L74.0 376.4L76.0 376.9L78.0 377.3L80.0 377.7L82.0 378.1L84.0 378.5L86.0 378.8L88.0 379.1L90.0 379.4L92.0 379.7L94.0 379.9L96.0 380.1L98.0 380.3L100.0 380.5L102.0 380.7L104.0 380.9L106.0 381.0L108.0 381.2L110.0 381.3L112.0 381.4L114.0 381.6L116.0 381.7L118.0 381.8L120.0 381.9L122.0 381.9L124.0 382.0L126.0 382.1L128.0 382.2L130.0 382.2L132.0 382.3L134.0 382.3L136.0 382.4L138.0 382.4"/>
<rect class="box" x="252" y="300" width="142" height="92" rx="6"/>
<text class="th" x="323.0" y="318.0" text-anchor="middle">Gamma</text>
<path class="grid" d="M264.0 383.0L382.0 383.0"/>
<path class="s2" d="M264.0 383.0L265.7 381.4L267.4 377.6L269.1 372.7L270.8 367.1L272.6 361.3L274.3 355.7L276.0 350.5L277.7 345.9L279.4 341.8L281.1 338.4L282.8 335.7L284.5 333.7L286.2 332.2L287.9 331.4L289.7 331.0L291.4 331.1L293.1 331.6L294.8 332.4L296.5 333.6L298.2 334.9L299.9 336.5L301.6 338.2L303.3 340.0L305.0 341.9L306.8 343.9L308.5 345.9L310.2 347.9L311.9 349.8L313.6 351.8L315.3 353.7L317.0 355.5L318.7 357.3L320.4 359.0L322.1 360.7L323.9 362.2L325.6 363.7L327.3 365.1L329.0 366.4L330.7 367.7L332.4 368.9L334.1 370.0L335.8 371.0L337.5 371.9L339.2 372.8L341.0 373.7L342.7 374.4L344.4 375.2L346.1 375.8L347.8 376.4L349.5 377.0L351.2 377.5L352.9 378.0L354.6 378.4L356.3 378.8L358.1 379.2L359.8 379.6L361.5 379.9L363.2 380.2L364.9 380.4L366.6 380.7L368.3 380.9L370.0 381.1L371.7 381.2L373.4 381.4L375.2 381.6L376.9 381.7L378.6 381.8L380.3 381.9L382.0 382.0"/>
<rect class="box" x="496" y="300" width="142" height="92" rx="6"/>
<text class="th" x="567.0" y="318.0" text-anchor="middle">Beta</text>
<path class="grid" d="M508.0 383.0L626.0 383.0"/>
<path class="s2" d="M508.0 382.5L509.7 375.7L511.4 369.5L513.1 363.9L514.8 358.8L516.6 354.2L518.3 350.1L520.0 346.5L521.7 343.3L523.4 340.6L525.1 338.2L526.8 336.2L528.5 334.6L530.2 333.3L531.9 332.3L533.7 331.6L535.4 331.2L537.1 331.0L538.8 331.1L540.5 331.3L542.2 331.8L543.9 332.5L545.6 333.3L547.3 334.3L549.0 335.5L550.8 336.7L552.5 338.1L554.2 339.5L555.9 341.0L557.6 342.6L559.3 344.3L561.0 346.0L562.7 347.7L564.4 349.5L566.1 351.3L567.9 353.1L569.6 354.9L571.3 356.6L573.0 358.4L574.7 360.1L576.4 361.8L578.1 363.4L579.8 365.0L581.5 366.5L583.2 368.0L585.0 369.4L586.7 370.8L588.4 372.1L590.1 373.3L591.8 374.4L593.5 375.5L595.2 376.5L596.9 377.4L598.6 378.2L600.3 379.0L602.1 379.7L603.8 380.3L605.5 380.8L607.2 381.3L608.9 381.7L610.6 382.0L612.3 382.3L614.0 382.5L615.7 382.7L617.4 382.8L619.2 382.9L620.9 383.0L622.6 383.0L624.3 383.0L626.0 383.0"/>
<rect class="box" x="740" y="300" width="142" height="92" rx="6"/>
<text class="th" x="811.0" y="318.0" text-anchor="middle">Uniform</text>
<path class="grid" d="M752.0 383.0L870.0 383.0"/>
<path class="s2" d="M752.0 351.8L811.0 351.8L870.0 351.8"/>
<path class="edge" d="M153.0 54.0L249.0 54.0" marker-end="url(#pr-a)"/>
<text class="t2" x="201.0" y="46.0" text-anchor="middle">add n of them</text>
<path class="edge" d="M397.0 54.0L493.0 54.0" marker-end="url(#pr-a)"/>
<text class="t2" x="445.0" y="46.0" text-anchor="middle">n large</text>
<path class="edge" d="M641.0 54.0L737.0 54.0" marker-end="url(#pr-a)"/>
<text class="t2" x="689.0" y="46.0" text-anchor="middle">exponentiate</text>
<path class="edge" d="M39.0 103.0L39.0 151.0" marker-end="url(#pr-a)"/>
<text class="t2" x="48.0" y="123.0">trials until</text>
<text class="t2" x="48.0" y="139.0">a success</text>
<path class="edge" d="M283.0 103.0L283.0 151.0" marker-end="url(#pr-a)"/>
<text class="t2" x="292.0" y="123.0">n large,</text>
<text class="t2" x="292.0" y="139.0">mean fixed</text>
<path class="edge" d="M527.0 103.0L527.0 151.0" marker-end="url(#pr-a)"/>
<text class="t2" x="536.0" y="131.0">add squares</text>
<path class="edge" d="M641.0 200.0L737.0 200.0" marker-end="url(#pr-a)"/>
<text class="t2" x="689.0" y="192.0" text-anchor="middle">z divided by</text>
<text class="t2" x="689.0" y="218.0" text-anchor="middle">&#8730;(&#967;&#178;/&#957;)</text>
<path class="edge" d="M39.0 249.0L39.0 297.0" marker-end="url(#pr-a)"/>
<text class="t2" x="48.0" y="269.0">continuous</text>
<text class="t2" x="48.0" y="285.0">time</text>
<path class="edge" d="M153.0 346.0L249.0 346.0" marker-end="url(#pr-a)"/>
<text class="t2" x="201.0" y="338.0" text-anchor="middle">add k of them</text>
<path class="edge" d="M397.0 346.0L493.0 346.0" marker-end="url(#pr-a)"/>
<text class="t2" x="445.0" y="338.0" text-anchor="middle">X/(X + Y)</text>
<path class="edge" d="M641.0 346.0L737.0 346.0" marker-end="url(#pr-a)"/>
<text class="t2" x="689.0" y="338.0" text-anchor="middle">a = b = 1</text>
<path class="edge" d="M249.0 232.0L153.0 314.0" marker-end="url(#pr-a)"/>
<text class="t2" x="210.0" y="280.0">gaps between</text>
<text class="t2" x="210.0" y="296.0">events</text>
<path class="edge" d="M397.0 314.0L493.0 232.0" marker-end="url(#pr-a)"/>
<text class="t2" x="442.0" y="288.0">shape &#957;/2, scale 2</text>
</svg>
<figcaption>Twelve named distributions and how they arise from each other. Bars are discrete, curves continuous. Every arrow is a construction or a limit, so remembering the arrows saves remembering twelve formulas.</figcaption>
</figure>

| Distribution | Story | Mean | Variance |
|---|---|---|---|
| Bernoulli$(p)$ | One yes-or-no trial | $p$ | $p(1-p)$ |
| Binomial$(n,p)$ | Successes in $n$ independent trials | $np$ | $np(1-p)$ |
| Geometric$(p)$ | Trials up to and including the first success | $1/p$ | $(1-p)/p^2$ |
| Poisson$(\lambda)$ | Count of rare, independent events | $\lambda$ | $\lambda$ |
| Exponential$(\lambda)$ | Waiting time to the next such event | $1/\lambda$ | $1/\lambda^2$ |
| Gamma$(k,\lambda)$ | Waiting time to the $k$-th | $k/\lambda$ | $k/\lambda^2$ |
| Beta$(a,b)$ | An uncertain proportion | $\dfrac{a}{a+b}$ | $\dfrac{ab}{(a+b)^2(a+b+1)}$ |
| Normal$(\mu,\sigma^2)$ | Sum of many small independent effects | $\mu$ | $\sigma^2$ |
| Log-normal$(\mu,\sigma^2)$ | Product of many small independent factors | $e^{\mu+\sigma^2/2}$ | $(e^{\sigma^2}-1)\,e^{2\mu+\sigma^2}$ |
| Student $t_\nu$ | A normal mean divided by its *estimated* error | $0$ if $\nu>1$ | $\dfrac{\nu}{\nu-2}$ if $\nu>2$ |

Two checks are worth making before trusting a model. For count data, compare variance with mean: a Poisson process has them equal, and real counts of requests or incidents usually have more variance, because the rate itself varies. For waiting times, the exponential is **memoryless**: having waited ten minutes tells you nothing about the remaining wait. If that is false of your system, so is the model.

### Heavy tails

In a normal distribution, values beyond five standard deviations are practically absent (about 1 in 1.7 million, counting both sides). In a **heavy-tailed** distribution they are a routine part of the data. File sizes, city populations, losses and request latencies tend this way. If $\Pr(X>x)\sim x^{-\alpha}$, then for $\alpha\le2$ the variance is infinite and for $\alpha\le1$ so is the mean. A sample of such data still has a mean and a standard deviation, but they do not settle as you collect more. Report [quantiles](../observability/metrics.html) instead.

## Sums and the central limit theorem

The **law of large numbers** says that the average of independent draws converges to the expectation, provided the expectation exists. The **central limit theorem** says what the remaining error looks like: for independent, identically distributed draws with finite variance,

$$\frac{X_1+\dots+X_n-n\mu}{\sigma\sqrt n} \;\longrightarrow\; \mathcal N(0,1) \quad\text{in distribution}$$

whatever the distribution of each $X_i$. The reason is visible through the [Fourier transform](fourier-and-signals.html). Adding independent variables multiplies their transforms; near the origin every finite-variance transform looks like the same parabola, $1-\tfrac12\sigma^2k^2$, and $(1-k^2/2n)^n\to e^{-k^2/2}$. Higher details of the shape carry extra powers of $1/\sqrt n$ and wash out.

{% include lab.html id="central-limit" title="Sums approaching the normal curve" caption="Raise n and watch how quickly each source settles. The symmetric ones are nearly normal by n = 5; the rare event is still visibly lumpy and lopsided at 50. The Cauchy source has no variance, so averaging 100 values is no better than taking one." %}

How large must $n$ be? "Thirty" is folklore. The skewness of the sum is that of one draw divided by $\sqrt n$, so it depends on how lopsided the source is. The **Berry–Esseen theorem** bounds the gap in cumulative probability by $C\,\mathbb E\vert X-\mu\vert^3/(\sigma^3\sqrt n)$; the best constant proved is $C\le0.4690$ (Shevtsova, 2013), and it cannot be below about 0.4097.

> **The limit is reached last in the tails.** For a sum of 30 exponential variables the normal approximation is off by at most about 2.5 percentage points anywhere. But the chance of exceeding the mean by 3 standard deviations is 0.42%, three times the normal figure, and at 5 standard deviations the normal answer is too small by a factor of 94. Do not use it to size rare-event risk.
{: .warning }

When you need a guarantee and not an approximation, use an inequality. **Chebyshev** needs only a variance: $\Pr(\vert X-\mu\vert\ge k\sigma)\le1/k^2$. **Hoeffding**, for independent values in $[0,1]$, gives $\Pr(\vert\bar X-\mu\vert\ge t)\le2e^{-2nt^2}$, so estimating a proportion to within 0.01 with 95% confidence needs at most $\ln(2/0.05)/(2\times0.01^2)\approx18{,}445$ samples, regardless of the population's size. [Probabilistic data structures](../algorithms/probabilistic-structures.html) and [learning theory](../technology/ai/ml-foundations.html) are built on bounds like this.

## Estimation

An **estimator** is a recipe that turns data into a guess $\hat\theta$. It is itself random, since another sample would give another guess. Its expected squared error splits in two:

$$\mathbb E\big[(\hat\theta-\theta)^2\big] = \underbrace{\big(\mathbb E[\hat\theta]-\theta\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}(\hat\theta)}_{\text{variance}}$$

Unbiased sounds desirable but is not the goal. A slightly biased estimator with much less variance is better by this measure, which is why regularization works.

**Maximum likelihood** picks the parameter under which the observed data would have been most probable:

$$\hat\theta = \arg\max_\theta \sum_i \log p(x_i\mid\theta)$$

For $k$ successes in $n$ trials this gives $\hat p=k/n$, as it should. With Gaussian noise the log-likelihood is $-\sum(y_i-f(x_i))^2/2\sigma^2$ plus a constant, so maximum likelihood *is* [least squares](linear-algebra.html#least-squares). For a classifier it is the cross-entropy loss, and for a [language model](../llm/pretraining-and-scaling.html) it is next-token prediction.

Under regularity conditions and with enough data, the estimate is approximately normal around the truth with standard error $1/\sqrt{nI(\theta)}$, where the **Fisher information** $I(\theta)=-\mathbb E[\partial_\theta^2\log p]$ measures how sharply the likelihood peaks. No unbiased estimator has a smaller variance (the Cramér–Rao bound). For a proportion, $I=1/p(1-p)$, which gives the familiar $\sqrt{p(1-p)/n}$.

## Confidence and credible intervals

An estimate without an interval is half an answer. Two kinds of interval are in use, and they answer different questions.

**A 95% confidence interval** comes from a procedure that covers the true value in 95% of repeated experiments. The parameter is fixed and the interval is random. The usual form is $\hat\theta\pm1.96\,\mathrm{SE}$, with $t$ quantiles in place of 1.96 when $\sigma$ is estimated from a small sample (2.09 for 20 observations).

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Sixty simulated 95 percent confidence intervals, a few of which miss the true value">
<path class="grid" d="M50.0 215.0L710.0 215.0"/>
<text class="t2" x="42.0" y="219.0" text-anchor="end">&#8722;1</text>
<path class="grid" d="M50.0 172.5L710.0 172.5"/>
<text class="t2" x="42.0" y="176.5" text-anchor="end">&#8722;0.5</text>
<path class="axis" d="M50.0 130.0L710.0 130.0"/>
<text class="t2" x="42.0" y="134.0" text-anchor="end">0</text>
<path class="grid" d="M50.0 87.5L710.0 87.5"/>
<text class="t2" x="42.0" y="91.5" text-anchor="end">0.5</text>
<path class="grid" d="M50.0 45.0L710.0 45.0"/>
<text class="t2" x="42.0" y="49.0" text-anchor="end">1</text>
<path class="s1" d="M60.0 144.8L60.0 81.6"/>
<circle class="f1" cx="60.0" cy="113.2" r="2.2"/>
<path class="s1" d="M70.9 194.3L70.9 127.1"/>
<circle class="f1" cx="70.9" cy="160.7" r="2.2"/>
<path class="s1" d="M81.8 169.6L81.8 92.5"/>
<circle class="f1" cx="81.8" cy="131.1" r="2.2"/>
<path class="s1" d="M92.7 140.5L92.7 78.0"/>
<circle class="f1" cx="92.7" cy="109.3" r="2.2"/>
<path class="s1" d="M103.6 170.3L103.6 80.3"/>
<circle class="f1" cx="103.6" cy="125.3" r="2.2"/>
<path class="s1" d="M114.5 166.5L114.5 76.4"/>
<circle class="f1" cx="114.5" cy="121.5" r="2.2"/>
<path class="s1" d="M125.4 156.7L125.4 85.7"/>
<circle class="f1" cx="125.4" cy="121.2" r="2.2"/>
<path class="s1" d="M136.3 170.4L136.3 84.0"/>
<circle class="f1" cx="136.3" cy="127.2" r="2.2"/>
<path class="s1" d="M147.2 148.0L147.2 103.5"/>
<circle class="f1" cx="147.2" cy="125.8" r="2.2"/>
<path class="s1" d="M158.1 188.2L158.1 113.6"/>
<circle class="f1" cx="158.1" cy="150.9" r="2.2"/>
<path class="s1" d="M169.0 142.2L169.0 79.4"/>
<circle class="f1" cx="169.0" cy="110.8" r="2.2"/>
<path class="s1" d="M179.9 197.5L179.9 117.2"/>
<circle class="f1" cx="179.9" cy="157.3" r="2.2"/>
<path class="s1" d="M190.8 133.7L190.8 61.9"/>
<circle class="f1" cx="190.8" cy="97.8" r="2.2"/>
<path class="s1" d="M201.7 170.0L201.7 100.7"/>
<circle class="f1" cx="201.7" cy="135.4" r="2.2"/>
<path class="s1" d="M212.6 169.3L212.6 101.0"/>
<circle class="f1" cx="212.6" cy="135.2" r="2.2"/>
<path class="s1" d="M223.5 176.2L223.5 69.4"/>
<circle class="f1" cx="223.5" cy="122.8" r="2.2"/>
<path class="s1" d="M234.4 146.4L234.4 56.5"/>
<circle class="f1" cx="234.4" cy="101.5" r="2.2"/>
<path class="s1" d="M245.3 173.7L245.3 74.7"/>
<circle class="f1" cx="245.3" cy="124.2" r="2.2"/>
<path class="s1" d="M256.2 160.8L256.2 93.1"/>
<circle class="f1" cx="256.2" cy="126.9" r="2.2"/>
<path class="s1" d="M267.1 163.1L267.1 89.3"/>
<circle class="f1" cx="267.1" cy="126.2" r="2.2"/>
<path class="s1" d="M278.0 150.9L278.0 90.8"/>
<circle class="f1" cx="278.0" cy="120.9" r="2.2"/>
<path class="s1" d="M288.9 191.6L288.9 103.8"/>
<circle class="f1" cx="288.9" cy="147.7" r="2.2"/>
<path class="s1" d="M299.8 171.2L299.8 92.6"/>
<circle class="f1" cx="299.8" cy="131.9" r="2.2"/>
<path class="s1" d="M310.7 161.2L310.7 66.4"/>
<circle class="f1" cx="310.7" cy="113.8" r="2.2"/>
<path class="s1" d="M321.6 182.1L321.6 108.5"/>
<circle class="f1" cx="321.6" cy="145.3" r="2.2"/>
<path class="s1" d="M332.5 160.1L332.5 99.4"/>
<circle class="f1" cx="332.5" cy="129.7" r="2.2"/>
<path class="s1" d="M343.4 165.4L343.4 93.0"/>
<circle class="f1" cx="343.4" cy="129.2" r="2.2"/>
<path class="s1" d="M354.3 152.9L354.3 90.1"/>
<circle class="f1" cx="354.3" cy="121.5" r="2.2"/>
<path class="s1" d="M365.2 195.4L365.2 121.8"/>
<circle class="f1" cx="365.2" cy="158.6" r="2.2"/>
<path class="s1" d="M376.1 189.3L376.1 82.8"/>
<circle class="f1" cx="376.1" cy="136.0" r="2.2"/>
<path class="s1" d="M387.0 143.0L387.0 48.7"/>
<circle class="f1" cx="387.0" cy="95.8" r="2.2"/>
<path class="s1" d="M397.9 172.8L397.9 110.2"/>
<circle class="f1" cx="397.9" cy="141.5" r="2.2"/>
<path class="s1" d="M408.8 199.0L408.8 86.1"/>
<circle class="f1" cx="408.8" cy="142.6" r="2.2"/>
<path class="s1" d="M419.7 186.0L419.7 104.8"/>
<circle class="f1" cx="419.7" cy="145.4" r="2.2"/>
<path class="s1" d="M430.6 136.6L430.6 59.6"/>
<circle class="f1" cx="430.6" cy="98.1" r="2.2"/>
<path class="s1" d="M441.5 157.0L441.5 78.1"/>
<circle class="f1" cx="441.5" cy="117.5" r="2.2"/>
<path class="s1" d="M452.4 155.3L452.4 77.6"/>
<circle class="f1" cx="452.4" cy="116.5" r="2.2"/>
<path class="s1" d="M463.3 182.2L463.3 114.0"/>
<circle class="f1" cx="463.3" cy="148.1" r="2.2"/>
<path class="s1" d="M474.2 193.2L474.2 116.6"/>
<circle class="f1" cx="474.2" cy="154.9" r="2.2"/>
<path class="s1" d="M485.1 205.9L485.1 109.9"/>
<circle class="f1" cx="485.1" cy="157.9" r="2.2"/>
<path class="s1" d="M496.0 186.1L496.0 86.0"/>
<circle class="f1" cx="496.0" cy="136.1" r="2.2"/>
<path class="s2" d="M506.9 128.9L506.9 59.4" stroke-width="4"/>
<circle class="f2" cx="506.9" cy="94.1" r="3.4"/>
<path class="s1" d="M517.8 173.6L517.8 87.9"/>
<circle class="f1" cx="517.8" cy="130.8" r="2.2"/>
<path class="s2" d="M528.7 119.7L528.7 65.9" stroke-width="4"/>
<circle class="f2" cx="528.7" cy="92.8" r="3.4"/>
<path class="s1" d="M539.6 175.3L539.6 71.3"/>
<circle class="f1" cx="539.6" cy="123.3" r="2.2"/>
<path class="s1" d="M550.5 165.0L550.5 88.0"/>
<circle class="f1" cx="550.5" cy="126.5" r="2.2"/>
<path class="s1" d="M561.4 201.9L561.4 124.9"/>
<circle class="f1" cx="561.4" cy="163.4" r="2.2"/>
<path class="s2" d="M572.3 114.2L572.3 53.5" stroke-width="4"/>
<circle class="f2" cx="572.3" cy="83.9" r="3.4"/>
<path class="s1" d="M583.2 175.8L583.2 96.7"/>
<circle class="f1" cx="583.2" cy="136.2" r="2.2"/>
<path class="s1" d="M594.1 210.3L594.1 122.4"/>
<circle class="f1" cx="594.1" cy="166.4" r="2.2"/>
<path class="s1" d="M605.0 208.6L605.0 99.5"/>
<circle class="f1" cx="605.0" cy="154.0" r="2.2"/>
<path class="s1" d="M615.9 156.4L615.9 67.8"/>
<circle class="f1" cx="615.9" cy="112.1" r="2.2"/>
<path class="s1" d="M626.8 164.9L626.8 110.9"/>
<circle class="f1" cx="626.8" cy="137.9" r="2.2"/>
<path class="s1" d="M637.7 162.5L637.7 70.7"/>
<circle class="f1" cx="637.7" cy="116.6" r="2.2"/>
<path class="s1" d="M648.6 147.6L648.6 81.3"/>
<circle class="f1" cx="648.6" cy="114.5" r="2.2"/>
<path class="s1" d="M659.5 167.6L659.5 108.6"/>
<circle class="f1" cx="659.5" cy="138.1" r="2.2"/>
<path class="s1" d="M670.4 150.5L670.4 56.2"/>
<circle class="f1" cx="670.4" cy="103.4" r="2.2"/>
<path class="s1" d="M681.3 173.6L681.3 108.0"/>
<circle class="f1" cx="681.3" cy="140.8" r="2.2"/>
<path class="s1" d="M692.2 175.2L692.2 92.7"/>
<circle class="f1" cx="692.2" cy="134.0" r="2.2"/>
<path class="s1" d="M703.1 189.2L703.1 104.0"/>
<circle class="f1" cx="703.1" cy="146.6" r="2.2"/>
<text class="t2" x="706.0" y="124.0" text-anchor="end"></text>
<text class="t2" x="380.0" y="252.0" text-anchor="middle">60 repetitions of the same experiment (20 measurements each); the true value is 0</text>
</svg>
<figcaption>Sixty simulated experiments, each reporting a 95% confidence interval. Three (orange, larger dots) miss the true value; 3 are expected. The 95% describes the whole row: any single interval either contains 0 or does not, and nothing in the data marks which kind you hold.</figcaption>
</figure>

**A 95% credible interval** contains 95% of the posterior probability. Here the parameter is treated as uncertain, so "there is a 95% chance that it lies in this range" is the correct reading, given the prior and the model. A proportion with a Beta$(a,b)$ prior is the simplest case: after $k$ successes in $n$ trials the posterior is Beta$(a+k,\,b+n-k)$, as though the prior were $a+b$ earlier trials.

<figure class="fig">
<svg viewBox="0 0 730 258" role="img" aria-label="Prior, likelihood and posterior for a success rate after 7 successes in 20 trials, under two priors">
<path class="w2" d="M96.1 210.0L96.1 190.6L98.6 187.0L101.1 183.0L103.5 178.7L106.0 174.1L108.4 169.4L110.9 164.5L113.4 159.5L115.8 154.4L118.3 149.4L120.7 144.5L123.2 139.8L125.6 135.3L128.1 131.1L130.6 127.2L133.0 123.7L135.5 120.7L137.9 118.2L140.4 116.1L142.9 114.6L145.3 113.6L147.8 113.2L150.2 113.3L152.7 114.0L155.1 115.1L157.6 116.7L160.1 118.8L162.5 121.2L165.0 124.1L167.4 127.2L169.9 130.7L172.4 134.4L174.8 138.2L177.3 142.2L179.7 146.3L182.2 150.4L184.6 154.6L187.1 158.7L189.6 162.7L192.0 166.6L194.5 170.4L196.9 174.1L199.4 177.5L201.9 180.8L204.3 183.9L206.8 186.8L209.2 189.5L211.7 191.9L214.1 194.2L216.6 196.3L216.6 210.0Z" stroke="none" opacity="0.8"/>
<path class="s1 dash" d="M40.3 185.0L42.5 185.0L44.8 185.0L47.0 185.0L49.2 185.0L51.4 185.0L53.7 185.0L55.9 185.0L58.1 185.0L60.3 185.0L62.6 185.0L64.8 185.0L67.0 185.0L69.2 185.0L71.5 185.0L73.7 185.0L75.9 185.0L78.1 185.0L80.4 185.0L82.6 185.0L84.8 185.0L87.1 185.0L89.3 185.0L91.5 185.0L93.7 185.0L96.0 185.0L98.2 185.0L100.4 185.0L102.6 185.0L104.9 185.0L107.1 185.0L109.3 185.0L111.5 185.0L113.8 185.0L116.0 185.0L118.2 185.0L120.4 185.0L122.7 185.0L124.9 185.0L127.1 185.0L129.3 185.0L131.6 185.0L133.8 185.0L136.0 185.0L138.2 185.0L140.5 185.0L142.7 185.0L144.9 185.0L147.1 185.0L149.4 185.0L151.6 185.0L153.8 185.0L156.0 185.0L158.3 185.0L160.5 185.0L162.7 185.0L165.0 185.0L167.2 185.0L169.4 185.0L171.6 185.0L173.9 185.0L176.1 185.0L178.3 185.0L180.5 185.0L182.8 185.0L185.0 185.0L187.2 185.0L189.4 185.0L191.7 185.0L193.9 185.0L196.1 185.0L198.3 185.0L200.6 185.0L202.8 185.0L205.0 185.0L207.2 185.0L209.5 185.0L211.7 185.0L213.9 185.0L216.1 185.0L218.4 185.0L220.6 185.0L222.8 185.0L225.0 185.0L227.3 185.0L229.5 185.0L231.7 185.0L234.0 185.0L236.2 185.0L238.4 185.0L240.6 185.0L242.9 185.0L245.1 185.0L247.3 185.0L249.5 185.0L251.8 185.0L254.0 185.0L256.2 185.0L258.4 185.0L260.7 185.0L262.9 185.0L265.1 185.0L267.3 185.0L269.6 185.0L271.8 185.0L274.0 185.0L276.2 185.0L278.5 185.0L280.7 185.0L282.9 185.0L285.1 185.0L287.4 185.0L289.6 185.0L291.8 185.0L294.0 185.0L296.3 185.0L298.5 185.0L300.7 185.0L302.9 185.0L305.2 185.0L307.4 185.0L309.6 185.0L311.9 185.0L314.1 185.0L316.3 185.0L318.5 185.0L320.8 185.0L323.0 185.0L325.2 185.0L327.4 185.0L329.7 185.0L331.9 185.0L334.1 185.0L336.3 185.0L338.6 185.0L340.8 185.0L343.0 185.0L345.2 185.0L347.5 185.0L349.7 185.0"/>
<path class="s2" d="M40.3 210.0L42.5 210.0L44.8 210.0L47.0 210.0L49.2 210.0L51.4 210.0L53.7 210.0L55.9 210.0L58.1 210.0L60.3 209.9L62.6 209.8L64.8 209.7L67.0 209.5L69.2 209.3L71.5 208.9L73.7 208.4L75.9 207.7L78.1 206.8L80.4 205.8L82.6 204.5L84.8 202.9L87.1 201.1L89.3 199.0L91.5 196.6L93.7 193.9L96.0 190.9L98.2 187.6L100.4 184.1L102.6 180.3L104.9 176.2L107.1 172.0L109.3 167.7L111.5 163.2L113.8 158.6L116.0 154.1L118.2 149.5L120.4 145.1L122.7 140.8L124.9 136.6L127.1 132.7L129.3 129.1L131.6 125.7L133.8 122.7L136.0 120.1L138.2 117.9L140.5 116.1L142.7 114.7L144.9 113.8L147.1 113.3L149.4 113.2L151.6 113.6L153.8 114.4L156.0 115.6L158.3 117.2L160.5 119.2L162.7 121.5L165.0 124.1L167.2 126.9L169.4 130.0L171.6 133.3L173.9 136.7L176.1 140.3L178.3 143.9L180.5 147.6L182.8 151.4L185.0 155.1L187.2 158.8L189.4 162.5L191.7 166.0L193.9 169.5L196.1 172.8L198.3 176.1L200.6 179.1L202.8 182.0L205.0 184.8L207.2 187.3L209.5 189.7L211.7 191.9L213.9 194.0L216.1 195.9L218.4 197.6L220.6 199.2L222.8 200.6L225.0 201.9L227.3 203.0L229.5 204.0L231.7 204.9L234.0 205.7L236.2 206.4L238.4 206.9L240.6 207.5L242.9 207.9L245.1 208.3L247.3 208.6L249.5 208.9L251.8 209.1L254.0 209.3L256.2 209.4L258.4 209.5L260.7 209.6L262.9 209.7L265.1 209.8L267.3 209.8L269.6 209.9L271.8 209.9L274.0 209.9L276.2 210.0L278.5 210.0L280.7 210.0L282.9 210.0L285.1 210.0L287.4 210.0L289.6 210.0L291.8 210.0L294.0 210.0L296.3 210.0L298.5 210.0L300.7 210.0L302.9 210.0L305.2 210.0L307.4 210.0L309.6 210.0L311.9 210.0L314.1 210.0L316.3 210.0L318.5 210.0L320.8 210.0L323.0 210.0L325.2 210.0L327.4 210.0L329.7 210.0L331.9 210.0L334.1 210.0L336.3 210.0L338.6 210.0L340.8 210.0L343.0 210.0L345.2 210.0L347.5 210.0L349.7 210.0"/>
<path class="axis" d="M40.0 210.0L350.0 210.0"/>
<text class="t2" x="40.0" y="228.0" text-anchor="middle">0</text>
<text class="t2" x="117.5" y="228.0" text-anchor="middle">0.25</text>
<text class="t2" x="195.0" y="228.0" text-anchor="middle">0.5</text>
<text class="t2" x="272.5" y="228.0" text-anchor="middle">0.75</text>
<text class="t2" x="350.0" y="228.0" text-anchor="middle">1</text>
<text class="th" x="195.0" y="18.0" text-anchor="middle">Flat prior Beta(1, 1)</text>
<text class="t2" x="195.0" y="250.0" text-anchor="middle">success rate</text>
<text class="t2" x="288.0" y="177.0" text-anchor="middle">prior</text>
<text class="t2" x="201.2" y="127.5">posterior</text>
<text x="151.6" y="202.5" text-anchor="middle">95%</text>
<path class="w2" d="M501.4 210.0L501.4 185.4L503.0 181.1L504.6 176.5L506.2 171.3L507.7 165.8L509.3 159.8L510.9 153.4L512.5 146.6L514.0 139.6L515.6 132.3L517.2 124.9L518.7 117.4L520.3 109.8L521.9 102.4L523.5 95.3L525.0 88.4L526.6 81.9L528.2 76.0L529.8 70.6L531.3 66.0L532.9 62.1L534.5 59.1L536.1 56.9L537.6 55.6L539.2 55.3L540.8 55.9L542.4 57.5L543.9 59.9L545.5 63.1L547.1 67.2L548.7 71.9L550.2 77.3L551.8 83.3L553.4 89.7L554.9 96.4L556.5 103.4L558.1 110.6L559.7 117.9L561.2 125.1L562.8 132.2L564.4 139.2L566.0 145.9L567.5 152.4L569.1 158.5L570.7 164.3L572.3 169.7L573.8 174.6L575.4 179.2L577.0 183.3L578.6 187.0L578.6 210.0Z" stroke="none" opacity="0.8"/>
<path class="s1 dash" d="M400.3 210.0L402.5 210.0L404.8 210.0L407.0 210.0L409.2 210.0L411.4 210.0L413.7 210.0L415.9 210.0L418.1 210.0L420.3 210.0L422.6 210.0L424.8 210.0L427.0 210.0L429.2 210.0L431.5 210.0L433.7 210.0L435.9 210.0L438.1 210.0L440.4 210.0L442.6 210.0L444.8 210.0L447.1 210.0L449.3 210.0L451.5 210.0L453.7 210.0L456.0 210.0L458.2 210.0L460.4 210.0L462.6 210.0L464.9 210.0L467.1 209.9L469.3 209.9L471.5 209.8L473.8 209.7L476.0 209.6L478.2 209.4L480.4 209.2L482.7 208.8L484.9 208.4L487.1 207.8L489.3 207.1L491.6 206.1L493.8 205.0L496.0 203.6L498.2 201.9L500.5 199.8L502.7 197.4L504.9 194.6L507.1 191.3L509.4 187.6L511.6 183.4L513.8 178.8L516.0 173.7L518.3 168.2L520.5 162.3L522.7 156.0L525.0 149.4L527.2 142.7L529.4 135.9L531.6 129.0L533.9 122.3L536.1 115.7L538.3 109.6L540.5 103.8L542.8 98.7L545.0 94.2L547.2 90.5L549.4 87.7L551.7 85.7L553.9 84.8L556.1 84.8L558.3 85.7L560.6 87.7L562.8 90.5L565.0 94.2L567.2 98.7L569.5 103.8L571.7 109.6L573.9 115.7L576.1 122.3L578.4 129.0L580.6 135.9L582.8 142.7L585.0 149.4L587.3 156.0L589.5 162.3L591.7 168.2L594.0 173.7L596.2 178.8L598.4 183.4L600.6 187.6L602.9 191.3L605.1 194.6L607.3 197.4L609.5 199.8L611.8 201.9L614.0 203.6L616.2 205.0L618.4 206.1L620.7 207.1L622.9 207.8L625.1 208.4L627.3 208.8L629.6 209.2L631.8 209.4L634.0 209.6L636.2 209.7L638.5 209.8L640.7 209.9L642.9 209.9L645.1 210.0L647.4 210.0L649.6 210.0L651.8 210.0L654.0 210.0L656.3 210.0L658.5 210.0L660.7 210.0L662.9 210.0L665.2 210.0L667.4 210.0L669.6 210.0L671.9 210.0L674.1 210.0L676.3 210.0L678.5 210.0L680.8 210.0L683.0 210.0L685.2 210.0L687.4 210.0L689.7 210.0L691.9 210.0L694.1 210.0L696.3 210.0L698.6 210.0L700.8 210.0L703.0 210.0L705.2 210.0L707.5 210.0L709.7 210.0"/>
<path class="s3" d="M400.3 210.0L402.5 210.0L404.8 210.0L407.0 210.0L409.2 210.0L411.4 210.0L413.7 210.0L415.9 210.0L418.1 210.0L420.3 209.9L422.6 209.8L424.8 209.7L427.0 209.5L429.2 209.3L431.5 208.9L433.7 208.4L435.9 207.7L438.1 206.8L440.4 205.8L442.6 204.5L444.8 202.9L447.1 201.1L449.3 199.0L451.5 196.6L453.7 193.9L456.0 190.9L458.2 187.6L460.4 184.1L462.6 180.3L464.9 176.2L467.1 172.0L469.3 167.7L471.5 163.2L473.8 158.6L476.0 154.1L478.2 149.5L480.4 145.1L482.7 140.8L484.9 136.6L487.1 132.7L489.3 129.1L491.6 125.7L493.8 122.7L496.0 120.1L498.2 117.9L500.5 116.1L502.7 114.7L504.9 113.8L507.1 113.3L509.4 113.2L511.6 113.6L513.8 114.4L516.0 115.6L518.3 117.2L520.5 119.2L522.7 121.5L525.0 124.1L527.2 126.9L529.4 130.0L531.6 133.3L533.9 136.7L536.1 140.3L538.3 143.9L540.5 147.6L542.8 151.4L545.0 155.1L547.2 158.8L549.4 162.5L551.7 166.0L553.9 169.5L556.1 172.8L558.3 176.1L560.6 179.1L562.8 182.0L565.0 184.8L567.2 187.3L569.5 189.7L571.7 191.9L573.9 194.0L576.1 195.9L578.4 197.6L580.6 199.2L582.8 200.6L585.0 201.9L587.3 203.0L589.5 204.0L591.7 204.9L594.0 205.7L596.2 206.4L598.4 206.9L600.6 207.5L602.9 207.9L605.1 208.3L607.3 208.6L609.5 208.9L611.8 209.1L614.0 209.3L616.2 209.4L618.4 209.5L620.7 209.6L622.9 209.7L625.1 209.8L627.3 209.8L629.6 209.9L631.8 209.9L634.0 209.9L636.2 210.0L638.5 210.0L640.7 210.0L642.9 210.0L645.1 210.0L647.4 210.0L649.6 210.0L651.8 210.0L654.0 210.0L656.3 210.0L658.5 210.0L660.7 210.0L662.9 210.0L665.2 210.0L667.4 210.0L669.6 210.0L671.9 210.0L674.1 210.0L676.3 210.0L678.5 210.0L680.8 210.0L683.0 210.0L685.2 210.0L687.4 210.0L689.7 210.0L691.9 210.0L694.1 210.0L696.3 210.0L698.6 210.0L700.8 210.0L703.0 210.0L705.2 210.0L707.5 210.0L709.7 210.0"/>
<path class="s2" d="M400.3 210.0L402.5 210.0L404.8 210.0L407.0 210.0L409.2 210.0L411.4 210.0L413.7 210.0L415.9 210.0L418.1 210.0L420.3 210.0L422.6 210.0L424.8 210.0L427.0 210.0L429.2 210.0L431.5 210.0L433.7 210.0L435.9 210.0L438.1 210.0L440.4 210.0L442.6 210.0L444.8 210.0L447.1 210.0L449.3 210.0L451.5 210.0L453.7 210.0L456.0 210.0L458.2 210.0L460.4 210.0L462.6 210.0L464.9 210.0L467.1 209.9L469.3 209.9L471.5 209.8L473.8 209.7L476.0 209.5L478.2 209.2L480.4 208.7L482.7 208.1L484.9 207.2L487.1 206.1L489.3 204.5L491.6 202.4L493.8 199.8L496.0 196.6L498.2 192.5L500.5 187.7L502.7 182.0L504.9 175.4L507.1 167.9L509.4 159.5L511.6 150.3L513.8 140.5L516.0 130.2L518.3 119.6L520.5 109.0L522.7 98.6L525.0 88.8L527.2 79.7L529.4 71.8L531.6 65.2L533.9 60.2L536.1 56.9L538.3 55.4L540.5 55.8L542.8 58.0L545.0 62.0L547.2 67.6L549.4 74.6L551.7 82.7L553.9 91.8L556.1 101.6L558.3 111.7L560.6 122.0L562.8 132.1L565.0 141.9L567.2 151.2L569.5 159.8L571.7 167.8L573.9 174.9L576.1 181.2L578.4 186.6L580.6 191.3L582.8 195.2L585.0 198.5L587.3 201.2L589.5 203.3L591.7 205.0L594.0 206.3L596.2 207.3L598.4 208.1L600.6 208.7L602.9 209.1L605.1 209.4L607.3 209.6L609.5 209.7L611.8 209.8L614.0 209.9L616.2 209.9L618.4 210.0L620.7 210.0L622.9 210.0L625.1 210.0L627.3 210.0L629.6 210.0L631.8 210.0L634.0 210.0L636.2 210.0L638.5 210.0L640.7 210.0L642.9 210.0L645.1 210.0L647.4 210.0L649.6 210.0L651.8 210.0L654.0 210.0L656.3 210.0L658.5 210.0L660.7 210.0L662.9 210.0L665.2 210.0L667.4 210.0L669.6 210.0L671.9 210.0L674.1 210.0L676.3 210.0L678.5 210.0L680.8 210.0L683.0 210.0L685.2 210.0L687.4 210.0L689.7 210.0L691.9 210.0L694.1 210.0L696.3 210.0L698.6 210.0L700.8 210.0L703.0 210.0L705.2 210.0L707.5 210.0L709.7 210.0"/>
<path class="axis" d="M400.0 210.0L710.0 210.0"/>
<text class="t2" x="400.0" y="228.0" text-anchor="middle">0</text>
<text class="t2" x="477.5" y="228.0" text-anchor="middle">0.25</text>
<text class="t2" x="555.0" y="228.0" text-anchor="middle">0.5</text>
<text class="t2" x="632.5" y="228.0" text-anchor="middle">0.75</text>
<text class="t2" x="710.0" y="228.0" text-anchor="middle">1</text>
<text class="th" x="555.0" y="18.0" text-anchor="middle">Prior Beta(20, 20): 40 earlier trials</text>
<text class="t2" x="555.0" y="250.0" text-anchor="middle">success rate</text>
<text class="t2" x="586.0" y="97.5">prior</text>
<text class="t2" x="440.3" y="142.5" text-anchor="middle">data</text>
<text class="t2" x="524.0" y="46.2" text-anchor="end">posterior</text>
<text x="539.5" y="202.5" text-anchor="middle">95%</text>
</svg>
<figcaption>Seven successes in 20 trials, under two priors. With a flat prior the posterior is the likelihood, rescaled, and the 95% credible interval runs from 0.18 to 0.57. With a prior worth 40 trials centred on one half, the same data move the estimate only to 0.45.</figcaption>
</figure>

| | Confidence interval | Credible interval |
|---|---|---|
| What is random | The interval | Our knowledge of the parameter |
| 95% means | The method succeeds 95% of the time | Probability 0.95 for this interval |
| Needs a prior | No | Yes, and it should be stated |
| Fails by | Being read as the other kind | A prior that nobody examined |

With plenty of data and a prior that is not extreme, the two nearly coincide numerically. In the flat-prior example the Wilson confidence interval is also 0.18 to 0.57. They separate when data are scarce, when the parameter is near a boundary, or when real prior information exists.

> **Do not use $\hat p\pm1.96\sqrt{\hat p(1-\hat p)/n}$ near 0 or 1.** With $n=50$ and a true rate of 2%, that "95%" interval covers the truth only 64% of the time, because zero successes gives an interval of zero width. The Wilson interval covers 92% there. After zero failures in $n$ trials, the 95% upper limit on the failure rate is about $3/n$: fifty clean runs still allow a 6% failure rate.
{: .warning }

## Testing and its misuse

A significance test asks how surprising the data would be if nothing were going on. The **$p$-value** is the probability, computed under the null hypothesis, of a result at least as extreme as the one observed. Rejecting when $p<0.05$ gives a false alarm in 5% of the cases where the null is true. The **power** is the probability of rejecting when a specified real effect exists.

<figure class="fig">
<svg viewBox="0 0 720 248" role="img" aria-label="Sampling distributions under no effect and under a real effect, with the significance threshold">
<path class="w2" d="M398.9 200.0L398.9 90.8L404.5 82.7L410.2 74.9L415.9 67.8L421.6 61.3L427.3 55.7L433.0 51.2L438.7 47.7L444.3 45.5L450.0 44.5L455.7 44.7L461.4 46.3L467.1 49.0L472.8 52.9L478.5 57.9L484.1 63.9L489.8 70.7L495.5 78.1L501.2 86.0L506.9 94.3L512.6 102.8L518.3 111.4L523.9 119.8L529.6 128.1L535.3 136.0L541.0 143.5L546.7 150.5L552.4 157.1L558.1 163.0L563.7 168.4L569.4 173.2L575.1 177.5L580.8 181.3L586.5 184.5L592.2 187.3L597.9 189.7L603.5 191.7L609.2 193.3L614.9 194.7L620.6 195.8L626.3 196.8L632.0 197.5L637.7 198.1L643.3 198.5L649.0 198.9L654.7 199.2L660.4 199.4L666.1 199.5L671.8 199.7L677.5 199.8L677.5 200.0Z" stroke="none" opacity="1"/>
<path class="f1" d="M398.9 200.0L398.9 177.2L401.0 178.7L403.1 180.1L405.2 181.4L407.3 182.6L409.4 183.8L411.5 184.9L413.6 186.0L415.7 187.0L417.8 187.9L419.9 188.8L422.0 189.6L424.1 190.4L426.2 191.2L428.3 191.8L430.4 192.5L432.5 193.1L434.6 193.6L436.7 194.2L438.8 194.6L440.9 195.1L443.0 195.5L445.1 195.9L447.2 196.3L449.3 196.6L451.4 196.9L453.5 197.2L455.6 197.4L457.7 197.7L459.8 197.9L461.9 198.1L464.0 198.3L466.1 198.4L468.2 198.6L470.3 198.7L472.4 198.8L474.5 199.0L476.6 199.1L478.7 199.2L480.8 199.2L482.9 199.3L485.0 199.4L487.1 199.5L489.2 199.5L491.3 199.6L493.4 199.6L495.5 199.7L497.6 199.7L499.7 199.7L501.8 199.8L501.8 200.0Z" stroke="none" opacity="0.75"/>
<path class="f1" d="M50.0 200.0L50.0 199.8L52.1 199.7L54.2 199.7L56.3 199.7L58.4 199.6L60.5 199.6L62.6 199.5L64.7 199.5L66.8 199.4L68.9 199.3L71.0 199.2L73.1 199.2L75.2 199.1L77.3 199.0L79.4 198.8L81.5 198.7L83.6 198.6L85.7 198.4L87.8 198.3L89.9 198.1L92.0 197.9L94.1 197.7L96.2 197.4L98.3 197.2L100.4 196.9L102.5 196.6L104.6 196.3L106.7 195.9L108.8 195.5L110.9 195.1L113.0 194.6L115.1 194.2L117.2 193.6L119.3 193.1L121.4 192.5L123.5 191.8L125.6 191.2L127.7 190.4L129.8 189.6L131.9 188.8L134.0 187.9L136.1 187.0L138.2 186.0L140.3 184.9L142.4 183.8L144.5 182.6L146.6 181.4L148.7 180.1L150.8 178.7L152.9 177.2L152.9 200.0Z" stroke="none" opacity="0.75"/>
<path class="s1" d="M50.0 199.8L54.5 199.7L59.0 199.6L63.5 199.5L68.1 199.4L72.6 199.2L77.1 199.0L81.6 198.7L86.1 198.4L90.6 198.0L95.1 197.5L99.7 197.0L104.2 196.3L108.7 195.5L113.2 194.6L117.7 193.5L122.2 192.2L126.7 190.8L131.3 189.1L135.8 187.1L140.3 184.9L144.8 182.5L149.3 179.7L153.8 176.5L158.3 173.1L162.9 169.3L167.4 165.1L171.9 160.6L176.4 155.7L180.9 150.5L185.4 145.0L189.9 139.1L194.4 133.0L199.0 126.6L203.5 120.1L208.0 113.4L212.5 106.6L217.0 99.8L221.5 93.1L226.0 86.5L230.6 80.1L235.1 74.1L239.6 68.4L244.1 63.1L248.6 58.4L253.1 54.3L257.6 50.8L262.2 48.1L266.7 46.1L271.2 44.8L275.7 44.4L280.2 44.8L284.7 46.0L289.2 47.9L293.8 50.6L298.3 54.0L302.8 58.1L307.3 62.7L311.8 67.9L316.3 73.6L320.8 79.6L325.4 86.0L329.9 92.5L334.4 99.3L338.9 106.0L343.4 112.8L347.9 119.5L352.4 126.1L357.0 132.5L361.5 138.6L366.0 144.5L370.5 150.1L375.0 155.3L379.5 160.2L384.0 164.8L388.6 169.0L393.1 172.8L397.6 176.3L402.1 179.4L406.6 182.2L411.1 184.8L415.6 187.0L420.2 188.9L424.7 190.6L429.2 192.1L433.7 193.4L438.2 194.5L442.7 195.5L447.2 196.3L451.7 196.9L456.3 197.5L460.8 198.0L465.3 198.4L469.8 198.7L474.3 199.0L478.8 199.2L483.3 199.3L487.9 199.5L492.4 199.6L496.9 199.7L501.4 199.8L505.9 199.8L510.4 199.9L514.9 199.9L519.5 199.9L524.0 199.9L528.5 200.0L533.0 200.0L537.5 200.0L542.0 200.0L546.5 200.0L551.1 200.0L555.6 200.0L560.1 200.0L564.6 200.0L569.1 200.0L573.6 200.0L578.1 200.0L582.7 200.0L587.2 200.0L591.7 200.0L596.2 200.0L600.7 200.0L605.2 200.0L609.7 200.0L614.3 200.0L618.8 200.0L623.3 200.0L627.8 200.0L632.3 200.0L636.8 200.0L641.3 200.0L645.9 200.0L650.4 200.0L654.9 200.0L659.4 200.0L663.9 200.0L668.4 200.0L672.9 200.0L677.5 200.0"/>
<path class="s2" d="M50.0 200.0L54.5 200.0L59.0 200.0L63.5 200.0L68.1 200.0L72.6 200.0L77.1 200.0L81.6 200.0L86.1 200.0L90.6 200.0L95.1 200.0L99.7 200.0L104.2 200.0L108.7 200.0L113.2 200.0L117.7 200.0L122.2 200.0L126.7 200.0L131.3 200.0L135.8 200.0L140.3 200.0L144.8 200.0L149.3 200.0L153.8 200.0L158.3 200.0L162.9 200.0L167.4 200.0L171.9 200.0L176.4 200.0L180.9 200.0L185.4 200.0L189.9 200.0L194.4 200.0L199.0 200.0L203.5 199.9L208.0 199.9L212.5 199.9L217.0 199.9L221.5 199.8L226.0 199.8L230.6 199.7L235.1 199.6L239.6 199.5L244.1 199.3L248.6 199.2L253.1 199.0L257.6 198.7L262.2 198.4L266.7 198.0L271.2 197.5L275.7 197.0L280.2 196.3L284.7 195.5L289.2 194.5L293.8 193.5L298.3 192.2L302.8 190.7L307.3 189.0L311.8 187.0L316.3 184.8L320.8 182.3L325.4 179.5L329.9 176.4L334.4 172.9L338.9 169.1L343.4 164.9L347.9 160.4L352.4 155.5L357.0 150.2L361.5 144.7L366.0 138.8L370.5 132.7L375.0 126.3L379.5 119.7L384.0 113.0L388.6 106.2L393.1 99.4L397.6 92.7L402.1 86.2L406.6 79.8L411.1 73.8L415.6 68.1L420.2 62.9L424.7 58.2L429.2 54.1L433.7 50.7L438.2 48.0L442.7 46.0L447.2 44.8L451.7 44.4L456.3 44.8L460.8 46.0L465.3 48.0L469.8 50.8L474.3 54.2L478.8 58.3L483.3 63.0L487.9 68.2L492.4 73.9L496.9 80.0L501.4 86.3L505.9 92.9L510.4 99.6L514.9 106.4L519.5 113.2L524.0 119.9L528.5 126.4L533.0 132.8L537.5 138.9L542.0 144.8L546.5 150.4L551.1 155.6L555.6 160.5L560.1 165.0L564.6 169.2L569.1 173.0L573.6 176.5L578.1 179.6L582.7 182.4L587.2 184.9L591.7 187.1L596.2 189.0L600.7 190.7L605.2 192.2L609.7 193.5L614.3 194.6L618.8 195.5L623.3 196.3L627.8 197.0L632.3 197.5L636.8 198.0L641.3 198.4L645.9 198.7L650.4 199.0L654.9 199.2L659.4 199.4L663.9 199.5L668.4 199.6L672.9 199.7L677.5 199.8"/>
<path class="axis" d="M50.0 200.0L690.0 200.0"/>
<path class="edge dash" d="M398.9 30.0L398.9 200.0"/>
<text class="t2" x="150.4" y="218.0" text-anchor="middle">&#8722;2</text>
<text class="t2" x="275.9" y="218.0" text-anchor="middle">0</text>
<text class="t2" x="401.4" y="218.0" text-anchor="middle">2</text>
<text class="t2" x="526.9" y="218.0" text-anchor="middle">4</text>
<text class="t2" x="652.4" y="218.0" text-anchor="middle">6</text>
<text class="t2" x="370.0" y="240.0" text-anchor="middle">estimate, in standard errors</text>
<text class="t2" x="398.9" y="22.0" text-anchor="middle">threshold 1.96</text>
<text x="267.9" y="30.0" text-anchor="end">no effect</text>
<text x="493.7" y="36.0">real effect of 2.8 standard errors</text>
<text class="th" x="473.5" y="130.0" text-anchor="middle">power 80%</text>
<text class="t2" x="119.0" y="165.0" text-anchor="middle">2.5%</text>
<text class="t2" x="366.9" y="190.0" text-anchor="middle"></text>
</svg>
<figcaption>What a two-sided 5% test does. Without an effect, 2.5% of estimates land beyond the threshold on each side (solid). With a true effect of 2.8 standard errors, 80% land beyond it (tinted) and 20% are missed. Shrinking the standard error by collecting more data slides the right-hand curve away.</figcaption>
</figure>

To detect a difference $\delta$ in means between two groups with standard deviation $\sigma$, at 5% significance and 80% power, each group needs roughly

$$n \approx \frac{16\,\sigma^2}{\delta^2}$$

Distinguishing a 10% conversion rate from 11% takes about 14,700 people per group. Distinguishing it from 12% takes about 3,800. Work this out before collecting data; afterwards it is too late.

### What a small p-value does not say

A $p$-value is $\Pr(\text{data}\mid\text{no effect})$. The quantity people want is $\Pr(\text{no effect}\mid\text{data})$, and that needs a base rate, exactly as with the medical test. Suppose 10% of the hypotheses a field tests are true:

| Power | Significant results that are real |
|---|---|
| 80% | 64% |
| 20% | 31% |

With low power most "discoveries" are false, though every test was carried out correctly. Those that are real are exaggerated, because only an overestimate can clear the bar. At 20% power, the significant estimates overstate a real effect by a factor of 2.3 on average.

Nor is $p>0.05$ evidence of no effect. It may be evidence of too little data. Look at the interval: "between −1% and +1%" and "between −30% and +40%" are both non-significant and mean very different things. In the other direction, with a million users a trivial difference is significant. **Report the size of the effect with an interval, and let the test be a footnote.**

### Peeking, and other ways to test many times

The 5% guarantee is for one test, planned in advance. Every extra chance to succeed uses some of it up.

<figure class="fig">
<svg viewBox="0 0 690 258" role="img" aria-label="Probability of a false positive rises from 5 percent at one look to 37 percent at one hundred looks">
<path class="grid" d="M60.0 210.0L660.0 210.0"/>
<text class="t2" x="52.0" y="214.0" text-anchor="end">0%</text>
<path class="grid" d="M60.0 165.0L660.0 165.0"/>
<text class="t2" x="52.0" y="169.0" text-anchor="end">10%</text>
<path class="grid" d="M60.0 120.0L660.0 120.0"/>
<text class="t2" x="52.0" y="124.0" text-anchor="end">20%</text>
<path class="grid" d="M60.0 75.0L660.0 75.0"/>
<text class="t2" x="52.0" y="79.0" text-anchor="end">30%</text>
<path class="grid" d="M60.0 30.0L660.0 30.0"/>
<text class="t2" x="52.0" y="34.0" text-anchor="end">40%</text>
<text class="t2" x="60.0" y="228.0" text-anchor="middle">1</text>
<text class="t2" x="150.3" y="228.0" text-anchor="middle">2</text>
<text class="t2" x="269.7" y="228.0" text-anchor="middle">5</text>
<text class="t2" x="360.0" y="228.0" text-anchor="middle">10</text>
<text class="t2" x="450.3" y="228.0" text-anchor="middle">20</text>
<text class="t2" x="569.7" y="228.0" text-anchor="middle">50</text>
<text class="t2" x="660.0" y="228.0" text-anchor="middle">100</text>
<path class="axis" d="M60.0 210.0L660.0 210.0"/>
<path class="s1 dash" d="M60.0 187.5L660.0 187.5"/>
<path class="s2" d="M60.0 187.6L150.3 172.9L203.1 162.0L240.6 153.4L269.7 146.5L293.4 140.6L313.5 135.5L330.9 131.1L346.3 126.8L360.0 123.1L372.4 119.8L383.8 116.8L394.2 113.8L403.8 111.2L412.8 108.7L421.2 106.4L429.1 104.3L436.6 102.2L443.6 100.2L450.3 98.4L462.7 94.9L479.4 90.5L494.1 86.4L507.4 82.7L519.4 79.4L530.5 76.2L540.6 73.4L550.0 70.8L558.8 68.5L567.1 66.3L574.8 64.2L582.1 62.2L589.0 60.4L595.6 58.5L601.9 57.0L607.8 55.4L613.5 53.8L619.0 52.4L624.2 51.1L629.3 49.8L634.1 48.5L638.8 47.4L643.3 46.2L647.7 45.0L651.9 43.9L656.0 42.8L660.0 41.9"/>
<circle class="f2" cx="60.0" cy="187.6" r="4.5"/>
<circle class="f2" cx="269.7" cy="146.5" r="4.5"/>
<circle class="f2" cx="450.3" cy="98.4" r="4.5"/>
<circle class="f2" cx="660.0" cy="41.9" r="4.5"/>
<text class="th" x="261.7" y="136.5" text-anchor="middle">14%</text>
<text class="th" x="440.3" y="88.4" text-anchor="middle">25%</text>
<text class="th" x="646.0" y="31.9" text-anchor="middle">37%</text>
<text class="t2" x="650.0" y="180.5" text-anchor="end">the 5% you thought you had</text>
<text class="t2" x="360.0" y="250.0" text-anchor="middle">number of equally spaced looks at the data</text>
</svg>
<figcaption>Chance of at least one <i>p</i> &lt; 0.05 when there is no effect and you stop as soon as you see one (200,000 simulated experiments). A dashboard refreshed daily for three weeks is already a one-in-four false alarm.</figcaption>
</figure>

- **Optional stopping.** Fix the sample size, or use a method designed for monitoring: group-sequential boundaries (O'Brien–Fleming, alpha spending) or always-valid confidence sequences.
- **Many hypotheses.** Twenty independent tests of nothing give at least one $p<0.05$ with probability $1-0.95^{20}=64\%$. **Bonferroni** tests each at $0.05/m$ and controls the chance of any false alarm. **Benjamini–Hochberg** sorts the $p$-values, finds the largest $i$ with $p_{(i)}\le qi/m$ and rejects those up to it, which holds the expected share of false discoveries at $q$. It is the better choice for screening.
- **Forking paths.** Trying several exclusions, outcomes or subgroups and reporting the one that worked is multiple testing, even if only one test was ever run on purpose. Writing down the analysis beforehand is the cure.

## The bootstrap

Standard errors have formulas for means and proportions. For a median, a 99th percentile, or the ratio of two of them, there may be none that is convenient. The bootstrap replaces the formula with computation: treat the sample as a stand-in for the population, draw new samples of the same size *from it, with replacement*, and see how much the statistic varies.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 252" role="img" aria-label="A skewed sample of 40 latencies and the bootstrap distributions of its mean and median">
<text class="th" x="125.0" y="18.0" text-anchor="middle">The sample: 40 latencies</text>
<rect class="w1" x="20.5" y="170.0" width="13.0" height="20.0"/>
<rect class="w1" x="34.5" y="70.0" width="13.0" height="120.0"/>
<rect class="w1" x="48.5" y="70.0" width="13.0" height="120.0"/>
<rect class="w1" x="62.5" y="50.0" width="13.0" height="140.0"/>
<rect class="w1" x="76.5" y="50.0" width="13.0" height="140.0"/>
<rect class="w1" x="90.5" y="90.0" width="13.0" height="100.0"/>
<rect class="w1" x="104.5" y="130.0" width="13.0" height="60.0"/>
<rect class="w1" x="118.5" y="170.0" width="13.0" height="20.0"/>
<rect class="w1" x="132.5" y="170.0" width="13.0" height="20.0"/>
<rect class="w1" x="160.5" y="170.0" width="13.0" height="20.0"/>
<rect class="w1" x="174.5" y="170.0" width="13.0" height="20.0"/>
<rect class="w1" x="216.5" y="170.0" width="13.0" height="20.0"/>
<path class="axis" d="M20.0 190.0L230.0 190.0"/>
<text class="t2" x="20.0" y="207.0" text-anchor="middle">0</text>
<text class="t2" x="90.0" y="207.0" text-anchor="middle">100</text>
<text class="t2" x="160.0" y="207.0" text-anchor="middle">200</text>
<text class="t2" x="230.0" y="207.0" text-anchor="middle">300</text>
<text class="t2" x="125.0" y="228.0" text-anchor="middle">ms</text>
<text class="th" x="380.0" y="18.0" text-anchor="middle">Bootstrapped mean</text>
<rect class="f2" x="296.5" y="189.8" width="4.2" height="0.2"/>
<rect class="f2" x="301.8" y="189.5" width="4.2" height="0.5"/>
<rect class="f2" x="307.0" y="188.7" width="4.2" height="1.3"/>
<rect class="f2" x="312.2" y="187.3" width="4.2" height="2.7"/>
<rect class="f2" x="317.5" y="182.6" width="4.2" height="7.4"/>
<rect class="f2" x="322.8" y="179.0" width="4.2" height="11.0"/>
<rect class="f2" x="328.0" y="170.0" width="4.2" height="20.0"/>
<rect class="f2" x="333.2" y="160.4" width="4.2" height="29.6"/>
<rect class="f2" x="338.5" y="140.7" width="4.2" height="49.3"/>
<rect class="f2" x="343.8" y="123.9" width="4.2" height="66.1"/>
<rect class="f2" x="349.0" y="101.2" width="4.2" height="88.8"/>
<rect class="f2" x="354.2" y="80.7" width="4.2" height="109.3"/>
<rect class="f2" x="359.5" y="62.0" width="4.2" height="128.0"/>
<rect class="f2" x="364.8" y="60.2" width="4.2" height="129.8"/>
<rect class="f2" x="370.0" y="54.9" width="4.2" height="135.1"/>
<rect class="f2" x="375.2" y="50.0" width="4.2" height="140.0"/>
<rect class="f2" x="380.5" y="60.8" width="4.2" height="129.2"/>
<rect class="f2" x="385.8" y="74.4" width="4.2" height="115.6"/>
<rect class="f2" x="391.0" y="88.8" width="4.2" height="101.2"/>
<rect class="f2" x="396.2" y="108.0" width="4.2" height="82.0"/>
<rect class="f2" x="401.5" y="127.7" width="4.2" height="62.3"/>
<rect class="f2" x="406.8" y="141.2" width="4.2" height="48.8"/>
<rect class="f2" x="412.0" y="155.4" width="4.2" height="34.6"/>
<rect class="f2" x="417.2" y="166.8" width="4.2" height="23.2"/>
<rect class="f2" x="422.5" y="171.5" width="4.2" height="18.5"/>
<rect class="f2" x="427.8" y="179.7" width="4.2" height="10.3"/>
<rect class="f2" x="433.0" y="181.9" width="4.2" height="8.1"/>
<rect class="f2" x="438.2" y="185.5" width="4.2" height="4.5"/>
<rect class="f2" x="443.5" y="187.0" width="4.2" height="3.0"/>
<rect class="f2" x="448.8" y="188.7" width="4.2" height="1.3"/>
<rect class="f2" x="454.0" y="189.1" width="4.2" height="0.9"/>
<rect class="f2" x="459.2" y="189.6" width="4.2" height="0.4"/>
<rect class="f2" x="464.5" y="189.5" width="4.2" height="0.5"/>
<rect class="f2" x="469.8" y="189.7" width="4.2" height="0.3"/>
<rect class="f2" x="475.0" y="189.8" width="4.2" height="0.2"/>
<rect class="f2" x="480.2" y="189.9" width="4.2" height="0.1"/>
<path class="axis" d="M275.0 190.0L485.0 190.0"/>
<text class="t2" x="275.0" y="207.0" text-anchor="middle">50</text>
<text class="t2" x="327.5" y="207.0" text-anchor="middle">70</text>
<text class="t2" x="380.0" y="207.0" text-anchor="middle">90</text>
<text class="t2" x="432.5" y="207.0" text-anchor="middle">110</text>
<text class="t2" x="485.0" y="207.0" text-anchor="middle">130</text>
<path class="s2" d="M332.0 222.0L424.2 222.0"/>
<path class="s2" d="M332.0 217.0L332.0 227.0"/>
<path class="s2" d="M424.2 217.0L424.2 227.0"/>
<text class="t2" x="378.1" y="242.0" text-anchor="middle">95%: 72 to 107</text>
<text class="th" x="635.0" y="18.0" text-anchor="middle">Bootstrapped median</text>
<rect class="f2" x="530.5" y="189.4" width="4.2" height="0.6"/>
<rect class="f2" x="535.8" y="187.3" width="4.2" height="2.7"/>
<rect class="f2" x="541.0" y="189.9" width="4.2" height="0.1"/>
<rect class="f2" x="546.2" y="186.1" width="4.2" height="3.9"/>
<rect class="f2" x="551.5" y="189.3" width="4.2" height="0.7"/>
<rect class="f2" x="556.8" y="182.7" width="4.2" height="7.3"/>
<rect class="f2" x="562.0" y="174.2" width="4.2" height="15.8"/>
<rect class="f2" x="567.2" y="173.2" width="4.2" height="16.8"/>
<rect class="f2" x="572.5" y="134.6" width="4.2" height="55.4"/>
<rect class="f2" x="577.8" y="50.0" width="4.2" height="140.0"/>
<rect class="f2" x="583.0" y="189.9" width="4.2" height="0.1"/>
<rect class="f2" x="588.2" y="188.4" width="4.2" height="1.6"/>
<rect class="f2" x="593.5" y="133.3" width="4.2" height="56.7"/>
<rect class="f2" x="598.8" y="183.8" width="4.2" height="6.2"/>
<rect class="f2" x="604.0" y="189.9" width="4.2" height="0.1"/>
<rect class="f2" x="609.2" y="135.2" width="4.2" height="54.8"/>
<rect class="f2" x="614.5" y="155.9" width="4.2" height="34.1"/>
<rect class="f2" x="619.8" y="164.1" width="4.2" height="25.9"/>
<rect class="f2" x="625.0" y="161.8" width="4.2" height="28.2"/>
<rect class="f2" x="630.2" y="167.7" width="4.2" height="22.3"/>
<rect class="f2" x="635.5" y="167.9" width="4.2" height="22.1"/>
<rect class="f2" x="640.8" y="176.2" width="4.2" height="13.8"/>
<rect class="f2" x="646.0" y="185.3" width="4.2" height="4.7"/>
<rect class="f2" x="651.2" y="158.4" width="4.2" height="31.6"/>
<rect class="f2" x="656.5" y="186.9" width="4.2" height="3.1"/>
<rect class="f2" x="661.8" y="188.0" width="4.2" height="2.0"/>
<rect class="f2" x="667.0" y="189.1" width="4.2" height="0.9"/>
<rect class="f2" x="672.2" y="188.9" width="4.2" height="1.1"/>
<rect class="f2" x="677.5" y="189.5" width="4.2" height="0.5"/>
<rect class="f2" x="682.8" y="189.8" width="4.2" height="0.2"/>
<rect class="f2" x="688.0" y="189.9" width="4.2" height="0.1"/>
<path class="axis" d="M530.0 190.0L740.0 190.0"/>
<text class="t2" x="530.0" y="207.0" text-anchor="middle">50</text>
<text class="t2" x="582.5" y="207.0" text-anchor="middle">70</text>
<text class="t2" x="635.0" y="207.0" text-anchor="middle">90</text>
<text class="t2" x="687.5" y="207.0" text-anchor="middle">110</text>
<text class="t2" x="740.0" y="207.0" text-anchor="middle">130</text>
<path class="s2" d="M560.2 222.0L653.4 222.0"/>
<path class="s2" d="M560.2 217.0L560.2 227.0"/>
<path class="s2" d="M653.4 217.0L653.4 227.0"/>
<text class="t2" x="606.8" y="242.0" text-anchor="middle">95%: 62 to 97</text>
</svg>
<figcaption>Left: one sample of 40 response times, mean 88 ms, median 74.5 ms. Middle and right: the statistic recomputed on 20,000 resamples. The mean gives a nearly normal spread. The median can only land on or between observed values, so its distribution is lumpy, a warning that the bootstrap is rougher there.</figcaption>
</figure>

```python
import numpy as np

def bootstrap_ci(x, stat, level=0.95, reps=10_000, seed=0):
    """Percentile bootstrap. stat must accept axis=1."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    resamples = x[rng.integers(0, len(x), size=(reps, len(x)))]
    tail = (1 - level) / 2
    return np.quantile(stat(resamples, axis=1), [tail, 1 - tail])

latency = np.random.default_rng(1).lognormal(4.6, 0.8, size=40)
print(np.median(latency), bootstrap_ci(latency, np.median))
```

It is not magic. Resampling creates no information, so with 10 observations the intervals are too narrow. It breaks for extremes: no resample can contain a value larger than the sample's maximum, so the bootstrap knows nothing about the tail beyond your data. It needs a finite variance to work for a mean. And it assumes independent observations: for time series resample blocks, and for several measurements per user resample *users*. For skewed statistics the BCa variant (`scipy.stats.bootstrap`, its default) corrects some of the percentile method's bias.

## From association to cause

Everything so far describes how variables go together. Whether *changing* one would change another is a separate question, and no amount of data settles it without assumptions about how the data arose.

<figure class="fig">
<svg viewBox="0 0 690 282" role="img" aria-label="Success rates of two kidney stone treatments for small stones, large stones and all patients">
<path class="grid" d="M60.0 220.0L660.0 220.0"/>
<text class="t2" x="52.0" y="224.0" text-anchor="end">60%</text>
<path class="grid" d="M60.0 174.0L660.0 174.0"/>
<text class="t2" x="52.0" y="178.0" text-anchor="end">70%</text>
<path class="grid" d="M60.0 128.0L660.0 128.0"/>
<text class="t2" x="52.0" y="132.0" text-anchor="end">80%</text>
<path class="grid" d="M60.0 82.0L660.0 82.0"/>
<text class="t2" x="52.0" y="86.0" text-anchor="end">90%</text>
<path class="grid" d="M60.0 36.0L660.0 36.0"/>
<text class="t2" x="52.0" y="40.0" text-anchor="end">100%</text>
<circle class="w1" cx="116" cy="67.7" r="9.8"/>
<text class="th" x="102.2" y="71.7" text-anchor="end">93%</text>
<text class="t2" x="116.0" y="71.7" text-anchor="middle">87</text>
<circle class="w2" cx="184" cy="97.3" r="17.3"/>
<text class="th" x="205.3" y="101.3">87%</text>
<text class="t2" x="184.0" y="101.3" text-anchor="middle">270</text>
<text class="th" x="150.0" y="246.0" text-anchor="middle">Small stones</text>
<circle class="w1" cx="326" cy="137.2" r="19.6"/>
<text class="th" x="302.4" y="141.2" text-anchor="end">78%</text>
<text class="t2" x="326.0" y="141.2" text-anchor="middle">350</text>
<circle class="w2" cx="394" cy="116.2" r="19.6"/>
<text class="th" x="417.6" y="120.2">83%</text>
<text class="t2" x="394.0" y="120.2" text-anchor="middle">350</text>
<text class="th" x="360.0" y="246.0" text-anchor="middle">All patients</text>
<circle class="w1" cx="536" cy="160.2" r="17.0"/>
<text class="th" x="515.0" y="164.2" text-anchor="end">73%</text>
<text class="t2" x="536.0" y="164.2" text-anchor="middle">263</text>
<circle class="w2" cx="604" cy="179.8" r="9.4"/>
<text class="th" x="617.4" y="183.8">69%</text>
<text class="t2" x="604.0" y="183.8" text-anchor="middle">80</text>
<text class="th" x="570.0" y="246.0" text-anchor="middle">Large stones</text>
<path class="axis" d="M60.0 220.0L660.0 220.0"/>
<circle class="f1" cx="250.0" cy="268.0" r="5"/>
<text class="t2" x="260.0" y="272.0">open surgery</text>
<circle class="f2" cx="370.0" cy="268.0" r="5"/>
<text class="t2" x="380.0" y="272.0">keyhole surgery</text>
</svg>
<figcaption>Success rates from Charig et al. (1986); circle area and the number inside show how many patients. Open surgery wins for small stones and for large ones, and loses overall, because it was given most of the hard cases.</figcaption>
</figure>

The totals favour keyhole surgery, 83% to 78%, but stone size affected both the choice of treatment and the chance of success. To compare like with like, weight each treatment's results by the *same* mix of patients (51% small stones, 49% large): open surgery then scores 83% and keyhole 78%. The ranking reverses. This is **Simpson's paradox**.

It is tempting to conclude that one should always break the data down further, or adjust for everything available. Both are wrong.

<figure class="fig fig--wide">
<svg viewBox="0 0 780 226" role="img" aria-label="Three causal diagrams: fork, chain and collider">
<defs><marker id="pr-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="130.0" y="24.0" text-anchor="middle">Fork: common cause</text>
<path class="edge" d="M116.0 88.0L86.0 130.0" marker-end="url(#pr-b)"/>
<path class="edge" d="M144.0 88.0L174.0 130.0" marker-end="url(#pr-b)"/>
<rect class="hot" x="74.0" y="54" width="112" height="32" rx="16"/>
<text x="130.0" y="75.0" text-anchor="middle">stone size</text>
<rect class="box" x="15.0" y="134" width="106" height="32" rx="16"/>
<text x="68.0" y="155.0" text-anchor="middle">treatment</text>
<rect class="box" x="139.0" y="134" width="106" height="32" rx="16"/>
<text x="192.0" y="155.0" text-anchor="middle">recovery</text>
<text class="th" x="130.0" y="194.0" text-anchor="middle">Adjust for it</text>
<text class="t2" x="130.0" y="214.0" text-anchor="middle">otherwise a false link remains</text>
<text class="th" x="390.0" y="24.0" text-anchor="middle">Chain: mechanism</text>
<path class="edge" d="M346.0 132.0L376.0 90.0" marker-end="url(#pr-b)"/>
<path class="edge" d="M404.0 90.0L434.0 132.0" marker-end="url(#pr-b)"/>
<rect class="hot" x="334.0" y="54" width="112" height="32" rx="16"/>
<text x="390.0" y="75.0" text-anchor="middle">blood pressure</text>
<rect class="box" x="275.0" y="134" width="106" height="32" rx="16"/>
<text x="328.0" y="155.0" text-anchor="middle">exercise</text>
<rect class="box" x="399.0" y="134" width="106" height="32" rx="16"/>
<text x="452.0" y="155.0" text-anchor="middle">heart health</text>
<text class="th" x="390.0" y="194.0" text-anchor="middle">Leave it alone</text>
<text class="t2" x="390.0" y="214.0" text-anchor="middle">adjusting hides the effect</text>
<text class="th" x="650.0" y="24.0" text-anchor="middle">Collider: common effect</text>
<path class="edge" d="M606.0 132.0L636.0 90.0" marker-end="url(#pr-b)"/>
<path class="edge" d="M694.0 132.0L664.0 90.0" marker-end="url(#pr-b)"/>
<rect class="hot" x="594.0" y="54" width="112" height="32" rx="16"/>
<text x="650.0" y="75.0" text-anchor="middle">fame</text>
<rect class="box" x="535.0" y="134" width="106" height="32" rx="16"/>
<text x="588.0" y="155.0" text-anchor="middle">talent</text>
<rect class="box" x="659.0" y="134" width="106" height="32" rx="16"/>
<text x="712.0" y="155.0" text-anchor="middle">looks</text>
<text class="th" x="650.0" y="194.0" text-anchor="middle">Leave it alone</text>
<text class="t2" x="650.0" y="214.0" text-anchor="middle">adjusting creates a false link</text>
</svg>
<figcaption>Whether to control for the middle variable depends on the arrows, which the data alone do not show. In a fork it is a confounder, in a chain it carries the effect, and in a collider conditioning on it (for example by studying only famous people) makes independent causes look opposed.</figcaption>
</figure>

The rule that follows from the diagrams, Pearl's **backdoor criterion**, is to adjust for a set of variables that blocks every non-causal path into the treatment, and for nothing that the treatment itself affects.

Randomization removes the problem at its source. If a coin decides the treatment, nothing else can have influenced it, and every arrow into treatment is cut, including those from confounders nobody thought of. Without it, designs such as instrumental variables, regression discontinuity and difference-in-differences look for something that acted *like* a coin, each at the price of an assumption that the data cannot fully check.

Two further traps need no confounder:

- **Selection.** If data are recorded only when something happened (a crash was reported, a user stayed, a study was published), the sample is conditioned on a collider or on the outcome. Bombers that returned with holes in the wings are evidence about which hits are survivable.
- **Regression to the mean.** Pick the worst-performing week, intervene, and the next week will probably be better anyway, because part of what made it worst was chance. Any before-and-after comparison that starts from an extreme needs a control group.

## Before you believe a number

1. What is the interval, and is it computed over the units that are actually independent?
2. What was the base rate, or the prior plausibility?
3. How many comparisons, looks or versions were tried?
4. How did these cases, and not others, come to be in the data?
5. Would the conclusion survive if the worst plausible confounder were real?

## Sources

- Charig, C. R., et al. (1986). "Comparison of treatment of renal calculi by open surgery, percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy." [*BMJ* 292](https://pubmed.ncbi.nlm.nih.gov/3083922/). The success rates are discussed as a case of Simpson's paradox by Julious and Mullee (1994), [*BMJ* 309](https://pmc.ncbi.nlm.nih.gov/articles/PMC2541623/).
- Greenland, S., et al. (2016). "Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations." [*European Journal of Epidemiology* 31, 337–350](https://pmc.ncbi.nlm.nih.gov/articles/PMC4877414/). Twenty-five common misreadings, each explained.
- Shevtsova, I. (2011). "On the absolute constants in the Berry-Esseen type inequalities for identically distributed summands." [arXiv:1111.6554](https://arxiv.org/abs/1111.6554). The 0.4690 bound is from her later work (2013).
- Pearl, J. (2009). *Causality*, 2nd ed. Cambridge University Press.

## See also

- [Evaluation of language models](../llm/evaluation.html): error bars, paired comparisons and clustered data on benchmarks.
- [ML Foundations](../technology/ai/ml-foundations.html): bias and variance, validation, and Gaussian processes.
- [Information & Coding Theory](../advanced/information-coding-theory/): entropy, divergence and their link to likelihood.
- [Statistical Mechanics](../physics/statistical-mechanics/): probability over the states of a physical system.
- [Linear Algebra](linear-algebra.html): least squares, covariance and principal components.
