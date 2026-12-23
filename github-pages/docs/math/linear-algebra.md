---
layout: docs
title: "Mathematical Foundations: Linear Algebra"
description: "Matrices as maps of space: determinants, eigenvectors, the SVD, least squares, conditioning and tensors, with an emphasis on what goes wrong in practice."
permalink: /docs/math/linear-algebra.html
---

A matrix is a compact description of a map that keeps straight lines straight and the origin fixed. If you know where it sends the basis vectors, you know everything about it. From that one idea this page builds the tools used across the site: determinants, eigenvectors, the singular value decomposition, least squares, and the condition number, which says how much of a computed answer to believe.

## A matrix is a map

A map $f$ is **linear** if $f(x+y)=f(x)+f(y)$ and $f(cx)=c\,f(x)$. Write $x = x_1e_1 + x_2e_2$ in terms of the basis vectors; then $f(x) = x_1f(e_1)+x_2f(e_2)$. The two outputs $f(e_1), f(e_2)$ settle everything, so record them as the columns of a matrix:

$$\begin{bmatrix} 3 & 1\\ 0 & 2\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} = x_1\begin{bmatrix}3\\0\end{bmatrix} + x_2\begin{bmatrix}1\\2\end{bmatrix}$$

> **Read $Ax$ as a mixture of the columns of $A$, with the entries of $x$ as the recipe.** The row-times-column rule gives the same numbers but hides what is happening.
{: .key }

{% include lab.html id="linear-map" title="A matrix as a map of the plane" caption="On the right, drag the tips of the two columns; the grid, square and circle follow. On the left, drag x and watch Ax. Put x on a dashed line and Ax stays on it: that is an eigenvector. Try the rotation, which has no such line, and the nearly singular matrix, whose circle collapses to a sliver." %}

Applying $B$ and then $A$ is again linear, and its matrix is the product $AB$. This is why matrix multiplication is associative but not commutative: doing two things in the other order is a different thing to do.

<figure class="fig">
<svg viewBox="0 0 740 222" role="img" aria-label="The letter F, then its images under rotate-then-shear and shear-then-rotate, which differ">
<defs><marker id="la-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<path class="grid" d="M30.0 190.0L30.0 30.0"/>
<path class="grid" d="M70.0 190.0L70.0 30.0"/>
<path class="grid" d="M110.0 190.0L110.0 30.0"/>
<path class="grid" d="M150.0 190.0L150.0 30.0"/>
<path class="grid" d="M190.0 190.0L190.0 30.0"/>
<path class="grid" d="M30.0 190.0L190.0 190.0"/>
<path class="grid" d="M30.0 150.0L190.0 150.0"/>
<path class="grid" d="M30.0 110.0L190.0 110.0"/>
<path class="grid" d="M30.0 70.0L190.0 70.0"/>
<path class="grid" d="M30.0 30.0L190.0 30.0"/>
<path class="axis" d="M30.0 150.0L190.0 150.0"/>
<path class="axis" d="M110.0 190.0L110.0 30.0"/>
<path class="w1" d="M110.0 150.0L124.0 150.0L124.0 126.0L142.0 126.0L142.0 114.0L124.0 114.0L124.0 102.0L150.0 102.0L150.0 90.0L110.0 90.0Z"/>
<text class="th" x="110.0" y="20.0" text-anchor="middle">Start</text>
<path class="grid" d="M290.0 190.0L290.0 30.0"/>
<path class="grid" d="M330.0 190.0L330.0 30.0"/>
<path class="grid" d="M370.0 190.0L370.0 30.0"/>
<path class="grid" d="M410.0 190.0L410.0 30.0"/>
<path class="grid" d="M450.0 190.0L450.0 30.0"/>
<path class="grid" d="M290.0 190.0L450.0 190.0"/>
<path class="grid" d="M290.0 150.0L450.0 150.0"/>
<path class="grid" d="M290.0 110.0L450.0 110.0"/>
<path class="grid" d="M290.0 70.0L450.0 70.0"/>
<path class="grid" d="M290.0 30.0L450.0 30.0"/>
<path class="axis" d="M290.0 150.0L450.0 150.0"/>
<path class="axis" d="M370.0 190.0L370.0 30.0"/>
<path class="w2" d="M370.0 150.0L384.0 136.0L360.0 136.0L378.0 118.0L366.0 118.0L348.0 136.0L336.0 136.0L362.0 110.0L350.0 110.0L310.0 150.0Z"/>
<text class="th" x="370.0" y="20.0" text-anchor="middle">Rotate, then shear</text>
<text class="tm" x="370.0" y="212.0" text-anchor="middle">SR = [1 &#8722;1; 1 0]</text>
<path class="grid" d="M550.0 190.0L550.0 30.0"/>
<path class="grid" d="M590.0 190.0L590.0 30.0"/>
<path class="grid" d="M630.0 190.0L630.0 30.0"/>
<path class="grid" d="M670.0 190.0L670.0 30.0"/>
<path class="grid" d="M710.0 190.0L710.0 30.0"/>
<path class="grid" d="M550.0 190.0L710.0 190.0"/>
<path class="grid" d="M550.0 150.0L710.0 150.0"/>
<path class="grid" d="M550.0 110.0L710.0 110.0"/>
<path class="grid" d="M550.0 70.0L710.0 70.0"/>
<path class="grid" d="M550.0 30.0L710.0 30.0"/>
<path class="axis" d="M550.0 150.0L710.0 150.0"/>
<path class="axis" d="M630.0 190.0L630.0 30.0"/>
<path class="w2" d="M630.0 150.0L630.0 136.0L606.0 112.0L606.0 94.0L594.0 82.0L594.0 100.0L582.0 88.0L582.0 62.0L570.0 50.0L570.0 90.0Z"/>
<text class="th" x="630.0" y="20.0" text-anchor="middle">Shear, then rotate</text>
<text class="tm" x="630.0" y="212.0" text-anchor="middle">RS = [0 &#8722;1; 1 1]</text>
</svg>
<figcaption>Order matters. The same 90 degree rotation <i>R</i> and unit shear <i>S</i> give different results depending on which acts first. In a product the matrix on the right acts first.</figcaption>
</figure>

Associativity is worth real money. For $n=1000$, computing $(AB)x$ takes about $10^9$ multiplications and $A(Bx)$ takes $2\times10^6$, for the same answer. [Backpropagation](../technology/ai/deep-learning-architectures.html) is this observation applied to a chain of Jacobians: start from the scalar loss and every product is a vector times a matrix.

### What a map keeps and what it loses

The **column space** of an $m\times n$ matrix is the set of outputs it can reach. The **null space** is the set of inputs it sends to zero. The **rank** $r$ is the dimension of the column space, and

$$\underbrace{r}_{\text{directions kept}} + \underbrace{\dim \operatorname{null}(A)}_{\text{directions lost}} = n$$

So $Ax=b$ has a solution exactly when $b$ lies in the column space, and the solution is unique exactly when the null space is $\{0\}$. If $x$ is one solution, every other is $x$ plus something from the null space.

A square matrix has an inverse when it loses nothing, $r=n$. In code, you almost never want the inverse itself: `np.linalg.solve(A, b)` is faster and more accurate than `np.linalg.inv(A) @ b`.

### The determinant

The determinant is the factor by which the map scales area (or volume), with a minus sign if it also flips orientation. For two dimensions,

$$\det\begin{bmatrix}a&b\\c&d\end{bmatrix} = ad-bc$$

The volume reading makes the algebraic rules obvious. Scale factors multiply, so $\det(AB)=\det A\,\det B$. Undoing a map undoes its scaling, so $\det A^{-1}=1/\det A$. A map that flattens space has determinant 0 and no inverse. The change-of-variables formula for integrals and probability densities contains $\vert\det J\vert$ for the same reason: locally, a smooth map is linear, and its Jacobian says how much it stretches a small patch.

> **A small determinant does not mean "nearly singular".** The matrix $0.1\,I$ of size 100 has determinant $10^{-100}$ and is as harmless as a matrix can be. Use the [condition number](#conditioning) to judge that.
{: .warning }

### Length, angle and orthogonality

The inner product $x^{\mathsf T}y = \Vert x\Vert\,\Vert y\Vert\cos\theta$ adds geometry: length, angle and perpendicularity. A square matrix with orthonormal columns, $Q^{\mathsf T}Q=I$, preserves all of them. It is a rotation, possibly with a reflection. Its inverse is its transpose, and it never amplifies errors, which is why stable numerical methods are built from such matrices.

Orthogonality behaves differently in high dimensions. The cosine between two random directions in $\mathbb R^d$ has mean 0 and standard deviation $1/\sqrt d$. In a 1,000-dimensional embedding space that is 0.03, so unrelated vectors are almost perpendicular, and a cosine similarity of 0.3 is about ten standard deviations from chance. (Real embeddings are not uniformly spread, so their baseline is usually higher; measure it.) This is what makes [vector search](../llm/retrieval.html) workable.

## Eigenvectors: directions that survive

Most vectors change direction under $A$. An **eigenvector** is one that does not:

$$Av = \lambda v, \qquad v \neq 0$$

The **eigenvalue** $\lambda$ is the stretch along it. Since $(A-\lambda I)v=0$ needs a map that flattens $v$, eigenvalues are the roots of $\det(A-\lambda I)=0$. For a 2×2 matrix that is

$$\lambda^2 - (\operatorname{tr}A)\,\lambda + \det A = 0$$

In every dimension the eigenvalues sum to the trace and multiply to the determinant, which is a quick check on hand calculation.

**Example.** For $A=\begin{bmatrix}3&1\\0&2\end{bmatrix}$: trace 5, determinant 6, so $\lambda = 3$ and $2$. Solving $(A-3I)v=0$ gives $v=(1,0)$, and $(A-2I)v=0$ gives $v=(1,-1)$. These are not perpendicular. That is normal for a matrix that is not symmetric.

### Why they matter: repeated application

If $A$ has $n$ independent eigenvectors, collect them as the columns of $V$. Then $A = V\Lambda V^{-1}$ with $\Lambda$ diagonal, and powers become trivial:

$$A^k = V\Lambda^kV^{-1}, \qquad x = \sum_i c_iv_i \;\Rightarrow\; A^kx = \sum_i c_i\lambda_i^k\,v_i$$

Anything repeated is governed by its largest $\vert\lambda\vert$. If all $\vert\lambda_i\vert<1$ the system dies out, and if any exceeds 1 it blows up, unless the start has no component along that direction. A Markov chain settles because its largest eigenvalue is exactly 1 and its rate of settling is the second largest. The same expansion with $e^{\lambda t}$ in place of $\lambda^k$ solves [linear differential equations](differential-equations.html), and gives the [normal modes](../physics/classical-mechanics/waves.html) of a vibrating system.

It is also an algorithm. **Power iteration** multiplies by $A$ and normalizes, over and over; the largest eigenvector wins, with error shrinking by $\vert\lambda_2/\lambda_1\vert$ per step. PageRank was computed this way.

### When eigenvectors are not enough

- **None that are real.** A rotation turns every vector. Its eigenvalues are the complex pair $\cos\theta\pm i\sin\theta$. In general a complex pair $\rho e^{\pm i\theta}$ means "rotate by $\theta$ and scale by $\rho$" in suitable coordinates: a spiral.
- **Too few.** The shear $\begin{bmatrix}1&1\\0&1\end{bmatrix}$ has the eigenvalue 1 twice but only one eigenvector direction. Such **defective** matrices cannot be diagonalized. They are rare (an arbitrarily small change removes the defect) but their neighbours are numerically unpleasant.
- **Misleading in the short run.** The powers of $\begin{bmatrix}0.9&100\\0&0.9\end{bmatrix}$ do go to zero, as the eigenvalues promise. First, though, the corner entry $100k\,(0.9)^{k-1}$ climbs to 387 at $k=9$ and $10$. When eigenvectors are far from perpendicular, eigenvalues describe the eventual fate and say little about the path. The onset of turbulence in pipe flow and the stability of numerical schemes are both affected by this.

### Symmetric and Hermitian matrices

All three problems disappear when $A=A^{\mathsf T}$.

> **Spectral theorem.** A real symmetric matrix has real eigenvalues and a full set of orthonormal eigenvectors: $A = Q\Lambda Q^{\mathsf T}$. The same holds for a complex Hermitian matrix, $A=A^\dagger$, with $Q$ unitary.
{: .key }

So a symmetric matrix is a pure stretch along perpendicular axes. Three uses recur throughout the site:

- **Curvature.** The second derivatives of a function form a symmetric matrix, the Hessian. All eigenvalues positive (**positive definite**) means a minimum, mixed signs a saddle.
- **Covariance.** Its eigenvectors are the principal axes of a data cloud and its eigenvalues are the variances along them.
- **Observables.** In [quantum mechanics](../physics/quantum-mechanics/formalism.html) measurable quantities are Hermitian operators. Real eigenvalues are the possible readings; orthogonal eigenvectors are the states that give them with certainty.

## The singular value decomposition

Eigenvectors ask for directions that map to *themselves*, and rectangular or lopsided matrices may have none. The better general question is which perpendicular directions map to perpendicular directions. That always has an answer.

$$A = U\Sigma V^{\mathsf T}, \qquad Av_k = \sigma_ku_k, \qquad \sigma_1\ge\sigma_2\ge\dots\ge0$$

The $v_k$ are orthonormal inputs, the $u_k$ orthonormal outputs, and the **singular values** $\sigma_k$ the stretches between them. Every matrix, of any shape, is a rotation, a stretch along axes, and another rotation (either rotation may include a reflection).

<figure class="fig fig--wide">
<svg viewBox="0 0 835 226" role="img" aria-label="Singular value decomposition in stages: rotation, axis-aligned stretch, rotation">
<defs><marker id="la-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<path class="grid" d="M7.0 130.0L183.0 130.0"/>
<path class="grid" d="M95.0 45.0L95.0 215.0"/>
<path class="s1" d="M119.0 130.0L118.9 127.9L118.6 125.8L118.2 123.8L117.6 121.8L116.8 119.9L115.8 118.0L114.7 116.2L113.4 114.6L112.0 113.0L110.4 111.6L108.8 110.3L107.0 109.2L105.1 108.2L103.2 107.4L101.2 106.8L99.2 106.4L97.1 106.1L95.0 106.0L92.9 106.1L90.8 106.4L88.8 106.8L86.8 107.4L84.9 108.2L83.0 109.2L81.2 110.3L79.6 111.6L78.0 113.0L76.6 114.6L75.3 116.2L74.2 118.0L73.2 119.9L72.4 121.8L71.8 123.8L71.4 125.8L71.1 127.9L71.0 130.0L71.1 132.1L71.4 134.2L71.8 136.2L72.4 138.2L73.2 140.1L74.2 142.0L75.3 143.8L76.6 145.4L78.0 147.0L79.6 148.4L81.2 149.7L83.0 150.8L84.9 151.8L86.8 152.6L88.8 153.2L90.8 153.6L92.9 153.9L95.0 154.0L97.1 153.9L99.2 153.6L101.2 153.2L103.2 152.6L105.1 151.8L107.0 150.8L108.8 149.7L110.4 148.4L112.0 147.0L113.4 145.4L114.7 143.8L115.8 142.0L116.8 140.1L117.6 138.2L118.2 136.2L118.6 134.2L118.9 132.1L119.0 130.0Z"/>
<text class="th" x="95.0" y="24.0" text-anchor="middle">Unit circle</text>
<path class="w4" d="M95.0 130.0L119.0 130.0L119.0 106.0L95.0 106.0Z" opacity="0.75"/>
<path class="edge" d="M95.0 130.0L116.2 118.7" marker-end="url(#la-b)"/>
<text class="t2" x="130.3" y="117.5" text-anchor="middle">v&#8321;</text>
<path class="edge" d="M95.0 130.0L83.7 108.8" marker-end="url(#la-b)"/>
<text class="t2" x="76.1" y="102.4" text-anchor="middle">v&#8322;</text>
<path class="grid" d="M202.0 130.0L378.0 130.0"/>
<path class="grid" d="M290.0 45.0L290.0 215.0"/>
<path class="s1" d="M311.2 141.3L312.1 139.4L312.8 137.5L313.4 135.5L313.8 133.4L314.0 131.3L314.0 129.2L313.8 127.1L313.5 125.1L313.0 123.0L312.3 121.1L311.4 119.2L310.4 117.3L309.2 115.6L307.9 114.0L306.4 112.5L304.8 111.1L303.1 109.9L301.3 108.8L299.4 107.9L297.5 107.2L295.5 106.6L293.4 106.2L291.3 106.0L289.2 106.0L287.1 106.2L285.1 106.5L283.0 107.0L281.1 107.7L279.2 108.6L277.3 109.6L275.6 110.8L274.0 112.1L272.5 113.6L271.1 115.2L269.9 116.9L268.8 118.7L267.9 120.6L267.2 122.5L266.6 124.5L266.2 126.6L266.0 128.7L266.0 130.8L266.2 132.9L266.5 134.9L267.0 137.0L267.7 138.9L268.6 140.8L269.6 142.7L270.8 144.4L272.1 146.0L273.6 147.5L275.2 148.9L276.9 150.1L278.7 151.2L280.6 152.1L282.5 152.8L284.5 153.4L286.6 153.8L288.7 154.0L290.8 154.0L292.9 153.8L294.9 153.5L297.0 153.0L298.9 152.3L300.8 151.4L302.7 150.4L304.4 149.2L306.0 147.9L307.5 146.4L308.9 144.8L310.1 143.1L311.2 141.3Z"/>
<text class="th" x="290.0" y="24.0" text-anchor="middle">Rotate by V&#7488;</text>
<path class="w4" d="M290.0 130.0L311.2 141.3L322.5 120.2L301.3 108.8Z" opacity="0.75"/>
<path class="edge" d="M290.0 130.0L314.0 130.0" marker-end="url(#la-b)"/>
<text class="t2" x="330.0" y="135.0" text-anchor="middle">v&#8321;</text>
<path class="edge" d="M290.0 130.0L290.0 106.0" marker-end="url(#la-b)"/>
<text class="t2" x="290.0" y="98.0" text-anchor="middle">v&#8322;</text>
<path class="grid" d="M407.0 130.0L583.0 130.0"/>
<path class="grid" d="M495.0 45.0L495.0 215.0"/>
<path class="s2" d="M563.9 150.9L566.9 147.4L569.3 143.8L571.1 140.1L572.4 136.3L573.0 132.4L573.1 128.6L572.6 124.7L571.5 120.9L569.8 117.2L567.5 113.5L564.7 110.0L561.4 106.7L557.5 103.5L553.2 100.5L548.5 97.7L543.3 95.2L537.7 93.0L531.9 91.0L525.7 89.3L519.4 88.0L512.8 86.9L506.1 86.2L499.3 85.8L492.5 85.8L485.7 86.1L479.0 86.7L472.4 87.7L465.9 89.0L459.7 90.5L453.8 92.4L448.1 94.6L442.9 97.1L438.0 99.8L433.5 102.7L429.6 105.8L426.1 109.1L423.1 112.6L420.7 116.2L418.9 119.9L417.6 123.7L417.0 127.6L416.9 131.4L417.4 135.3L418.5 139.1L420.2 142.8L422.5 146.5L425.3 150.0L428.6 153.3L432.5 156.5L436.8 159.5L441.5 162.3L446.7 164.8L452.3 167.0L458.1 169.0L464.3 170.7L470.6 172.0L477.2 173.1L483.9 173.8L490.7 174.2L497.5 174.2L504.3 173.9L511.0 173.3L517.6 172.3L524.1 171.0L530.3 169.5L536.2 167.6L541.9 165.4L547.1 162.9L552.0 160.2L556.5 157.3L560.4 154.2L563.9 150.9Z"/>
<text class="th" x="495.0" y="24.0" text-anchor="middle">Stretch by &#931;</text>
<path class="w4" d="M495.0 130.0L563.9 150.9L600.8 111.9L531.9 91.0Z" opacity="0.75"/>
<path class="edge" d="M495.0 130.0L573.2 130.0" marker-end="url(#la-b)"/>
<text class="t2" x="589.2" y="135.0" text-anchor="middle">&#963;&#8321;</text>
<path class="edge" d="M495.0 130.0L495.0 85.8" marker-end="url(#la-b)"/>
<text class="t2" x="495.0" y="77.8" text-anchor="middle">&#963;&#8322;</text>
<path class="grid" d="M622.0 130.0L798.0 130.0"/>
<path class="grid" d="M710.0 45.0L710.0 215.0"/>
<path class="s2" d="M782.0 130.0L783.8 125.8L785.1 121.7L785.8 117.6L785.9 113.6L785.4 109.7L784.4 106.0L782.7 102.5L780.6 99.1L777.9 96.1L774.7 93.2L771.0 90.7L766.8 88.4L762.2 86.5L757.2 84.9L751.8 83.6L746.1 82.7L740.2 82.2L734.0 82.0L727.6 82.2L721.1 82.7L714.5 83.6L707.9 84.9L701.3 86.5L694.8 88.4L688.4 90.7L682.1 93.2L676.1 96.1L670.3 99.1L664.8 102.5L659.6 106.0L654.9 109.7L650.6 113.6L646.7 117.6L643.3 121.7L640.4 125.8L638.0 130.0L636.2 134.2L634.9 138.3L634.2 142.4L634.1 146.4L634.6 150.3L635.6 154.0L637.3 157.5L639.4 160.9L642.1 163.9L645.3 166.8L649.0 169.3L653.2 171.6L657.8 173.5L662.8 175.1L668.2 176.4L673.9 177.3L679.8 177.8L686.0 178.0L692.4 177.8L698.9 177.3L705.5 176.4L712.1 175.1L718.7 173.5L725.2 171.6L731.6 169.3L737.9 166.8L743.9 163.9L749.7 160.9L755.2 157.5L760.4 154.0L765.1 150.3L769.4 146.4L773.3 142.4L776.7 138.3L779.6 134.2L782.0 130.0Z"/>
<text class="th" x="710.0" y="24.0" text-anchor="middle">Rotate by U</text>
<path class="w4" d="M710.0 130.0L782.0 130.0L806.0 82.0L734.0 82.0Z" opacity="0.75"/>
<path class="edge" d="M710.0 130.0L784.8 107.4" marker-end="url(#la-b)"/>
<text class="t2" x="800.1" y="108.6" text-anchor="middle">&#963;&#8321;u&#8321;</text>
<path class="edge" d="M710.0 130.0L697.2 87.7" marker-end="url(#la-b)"/>
<text class="t2" x="692.5" y="80.2" text-anchor="middle">&#963;&#8322;u&#8322;</text>
</svg>
<figcaption>The SVD of the matrix with rows (3, 1) and (0, 2), drawn to scale. <i>V</i>&#7488; turns <i>v</i>&#8321; and <i>v</i>&#8322; onto the axes, &#931; stretches the axes by 3.26 and 1.84, and <i>U</i> turns the result into place. The yellow square rides along.</figcaption>
</figure>

The figure's matrix has eigenvalues 3 and 2 but singular values 3.26 and 1.84. No contradiction: the most-stretched direction is not an eigenvector. The products agree, $3\times2 = 3.26\times1.84 = 6$, because both equal the determinant's magnitude. The connection to eigenvalues is $A^{\mathsf T}A = V\Sigma^2V^{\mathsf T}$, so the $\sigma_k^2$ are the eigenvalues of $A^{\mathsf T}A$. For a symmetric matrix $\sigma_k=\vert\lambda_k\vert$.

Almost any question about a matrix can be read off its SVD:

| Question | Answer |
|---|---|
| Rank | Number of nonzero $\sigma_k$; in floating point, number above a tolerance |
| Largest possible stretch, $\Vert A\Vert_2$ | $\sigma_1$ |
| Column space; null space | $u_k$ with $\sigma_k>0$; $v_k$ with $\sigma_k=0$ |
| Sensitivity to errors, $\kappa$ | $\sigma_1/\sigma_n$ |
| Best approximation of rank $k$ | Keep the first $k$ terms |
| Pseudoinverse $A^+$ | $V\Sigma^+U^{\mathsf T}$, inverting only the nonzero $\sigma_k$ |

### Low-rank approximation

Written as a sum, $A=\sum_k\sigma_ku_kv_k^{\mathsf T}$ is a list of layers in order of importance. The **Eckart–Young theorem** says that truncating it after $k$ terms gives the closest rank-$k$ matrix there is. The error is $\sigma_{k+1}$ in the spectral norm and $\sqrt{\sigma_{k+1}^2+\sigma_{k+2}^2+\cdots}$ in the Frobenius norm. So how well a matrix compresses depends entirely on how fast its singular values fall.

<figure class="fig">
<svg viewBox="0 0 690 284" role="img" aria-label="Singular values of three 200 by 200 matrices on a log scale">
<path class="grid" d="M62.0 24.0L662.0 24.0"/>
<text class="t2" x="54.0" y="28.0" text-anchor="end">1</text>
<path class="grid" d="M62.0 76.5L662.0 76.5"/>
<text class="t2" x="54.0" y="80.5" text-anchor="end">10<tspan dy="-5">&#8722;2</tspan></text>
<path class="grid" d="M62.0 129.0L662.0 129.0"/>
<text class="t2" x="54.0" y="133.0" text-anchor="end">10<tspan dy="-5">&#8722;4</tspan></text>
<path class="grid" d="M62.0 181.5L662.0 181.5"/>
<text class="t2" x="54.0" y="185.5" text-anchor="end">10<tspan dy="-5">&#8722;6</tspan></text>
<path class="grid" d="M62.0 234.0L662.0 234.0"/>
<text class="t2" x="54.0" y="238.0" text-anchor="end">10<tspan dy="-5">&#8722;8</tspan></text>
<text class="t2" x="62.0" y="254.0" text-anchor="middle">1</text>
<text class="t2" x="153.5" y="254.0" text-anchor="middle">10</text>
<text class="t2" x="255.2" y="254.0" text-anchor="middle">20</text>
<text class="t2" x="356.9" y="254.0" text-anchor="middle">30</text>
<text class="t2" x="458.6" y="254.0" text-anchor="middle">40</text>
<text class="t2" x="560.3" y="254.0" text-anchor="middle">50</text>
<text class="t2" x="662.0" y="254.0" text-anchor="middle">60</text>
<path class="axis" d="M62.0 234.0L662.0 234.0"/>
<text class="t2" x="362.0" y="276.0" text-anchor="middle">index k of the singular value</text>
<text class="t2" x="62.0" y="12.0" text-anchor="middle">&#963;&#8342; / &#963;&#8321;</text>
<path class="s1" d="M62.0 24.0L72.2 25.3L82.3 27.6L92.5 30.7L102.7 34.6L112.8 39.4L123.0 45.0L133.2 51.5L143.4 58.6L153.5 66.5L163.7 75.1L173.9 84.4L184.0 94.3L194.2 104.8L204.4 116.0L214.5 127.7L224.7 139.9L234.9 152.7L245.1 166.0L255.2 179.7L265.4 194.0L275.6 208.7L285.7 223.9"/>
<text x="275.6" y="181.5">smooth kernel</text>
<path class="s2" d="M62.0 24.0L72.2 29.2L82.3 35.1L92.5 40.7L102.7 45.5L112.8 49.7L123.0 53.3L133.2 56.5L143.4 59.3L153.5 61.8L163.7 64.1L173.9 66.2L184.0 68.1L194.2 69.9L204.4 71.5L214.5 73.1L224.7 74.5L234.9 75.9L245.1 77.1L255.2 78.3L265.4 79.5L275.6 80.6L285.7 81.6L295.9 82.6L306.1 83.6L316.2 84.5L326.4 85.3L336.6 86.2L346.7 87.0L356.9 87.8L367.1 88.5L377.3 89.3L387.4 90.0L397.6 90.7L407.8 91.3L417.9 92.0L428.1 92.6L438.3 93.2L448.4 93.8L458.6 94.4L468.8 94.9L478.9 95.4L489.1 96.0L499.3 96.5L509.5 97.0L519.6 97.5L529.8 98.0L540.0 98.4L550.1 98.9L560.3 99.3L570.5 99.8L580.6 100.2L590.8 100.6L601.0 101.0L611.2 101.4L621.3 101.8L631.5 102.2L641.7 102.6L651.8 102.9L662.0 103.3"/>
<text x="499.3" y="85.6">rough kernel</text>
<path class="s3" d="M62.0 24.0L72.2 24.2L82.3 24.5L92.5 24.7L102.7 24.7L112.8 24.9L123.0 25.1L133.2 25.1L143.4 25.4L153.5 25.4L163.7 25.5L173.9 25.6L184.0 25.6L194.2 25.7L204.4 25.8L214.5 26.0L224.7 26.0L234.9 26.1L245.1 26.1L255.2 26.3L265.4 26.3L275.6 26.4L285.7 26.5L295.9 26.6L306.1 26.7L316.2 26.7L326.4 27.0L336.6 27.1L346.7 27.1L356.9 27.2L367.1 27.3L377.3 27.4L387.4 27.5L397.6 27.5L407.8 27.6L417.9 27.8L428.1 27.9L438.3 28.0L448.4 28.1L458.6 28.3L468.8 28.4L478.9 28.4L489.1 28.4L499.3 28.5L509.5 28.6L519.6 28.7L529.8 28.7L540.0 28.8L550.1 29.0L560.3 29.0L570.5 29.1L580.6 29.1L590.8 29.2L601.0 29.3L611.2 29.4L621.3 29.4L631.5 29.6L641.7 29.6L651.8 29.7L662.0 29.8"/>
<text x="458.6" y="48.2">random entries</text>
</svg>
<figcaption>Normalized singular values of three 200&#215;200 matrices. To reach 1% error in the spectral norm the smooth kernel exp(&#8288;&#8722;&#8288;(<i>x</i>&#8722;<i>y</i>)&#178;/0.02) needs rank 11, the rough kernel exp(&#8288;&#8722;&#8288;|<i>x</i>&#8722;<i>y</i>|/0.2) rank 18, and the random matrix rank 198: random entries have no structure to compress.</figcaption>
</figure>

A rank-$k$ $m\times n$ matrix needs $k(m+n)$ numbers in place of $mn$. [LoRA](../ai-ml/lora-training.html) fine-tuning relies on this: rather than change a 4096×4096 weight matrix (16.8 million numbers) it learns a rank-16 update (131,072 numbers, 0.8%). It assumes that the *change* is close to low rank, which is an empirical claim about fine-tuning and not a theorem.

**Principal component analysis** is the same operation on data. Subtract the mean of each column of the data matrix $X$ (one row per observation) and take its SVD. The $v_k$ are the principal directions and $\sigma_k^2/(n-1)$ the variances along them. Two cautions: PCA depends on units, so standardize columns that are not commensurable, and the directions with most variance are not necessarily the ones that matter for your question.

## Least squares

With more equations than unknowns, $Ax=b$ usually has no solution. Least squares takes the $x$ that makes the residual $\Vert b-Ax\Vert$ smallest. The geometry gives the answer without calculus: the nearest point to $b$ in the column space is directly below it, so the residual must be perpendicular to every column.

$$A^{\mathsf T}(b-A\hat x)=0 \quad\Longleftrightarrow\quad A^{\mathsf T}A\,\hat x = A^{\mathsf T}b$$

These are the **normal equations**. They have a unique solution when the columns of $A$ are independent.

<figure class="fig fig--wide">
<svg viewBox="0 0 780 262" role="img" aria-label="Left, a line fitted to three points with residuals. Right, the vector b projected onto the column space">
<defs><marker id="la-c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<path class="axis" d="M60.0 230.0L330.0 230.0"/>
<path class="axis" d="M60.0 230.0L60.0 27.5"/>
<text class="t2" x="135.0" y="248.0" text-anchor="middle">1</text>
<text class="t2" x="210.0" y="248.0" text-anchor="middle">2</text>
<text class="t2" x="285.0" y="248.0" text-anchor="middle">3</text>
<text class="t2" x="50.0" y="159.0" text-anchor="end">1</text>
<text class="t2" x="50.0" y="84.0" text-anchor="end">2</text>
<path class="s1" d="M60.0 180.0L322.5 48.8"/>
<path class="s2" d="M135.0 155.0L135.0 142.5"/>
<circle class="f2" cx="135.0" cy="155.0" r="5"/>
<circle class="f1" cx="135.0" cy="142.5" r="3.5"/>
<path class="s2" d="M210.0 80.0L210.0 105.0"/>
<circle class="f2" cx="210.0" cy="80.0" r="5"/>
<circle class="f1" cx="210.0" cy="105.0" r="3.5"/>
<path class="s2" d="M285.0 80.0L285.0 67.5"/>
<circle class="f2" cx="285.0" cy="80.0" r="5"/>
<circle class="f1" cx="285.0" cy="67.5" r="3.5"/>
<text class="t2" x="145.0" y="164.0">&#8722;1/6</text>
<text class="t2" x="202.0" y="89.0" text-anchor="end">+1/3</text>
<text class="t2" x="295.0" y="83.8">&#8722;1/6</text>
<text class="th" x="200.0" y="20.0" text-anchor="middle">Fitting a line: y = 2/3 + x/2</text>
<path class="w1" d="M390 215L640 250L745 175L500 140Z"/>
<text class="t2" x="560.0" y="226.0" text-anchor="middle">column space of A</text>
<path class="s2" d="M420.0 200.0L610.0 70.0" marker-end="url(#la-c)"/>
<path class="s1" d="M420.0 200.0L610.0 193.0" marker-end="url(#la-c)"/>
<path class="edge dash" d="M610.0 193.0L610.0 78.0"/>
<path class="edge" d="M598.0 193.6L598.0 181.6L610.0 181.0"/>
<text class="ti" x="620.0" y="72.0">b</text>
<text class="ti" x="622.0" y="190.0">p = Ax</text>
<text class="ti" x="620.0" y="130.0">e = b &#8722; p</text>
<text class="t2" x="410.0" y="196.0" text-anchor="end">0</text>
<text class="th" x="580.0" y="20.0" text-anchor="middle">The same thing in three dimensions</text>
</svg>
<figcaption>Least squares twice. Left: the three residuals of the best line. Right (schematic): the data vector <i>b</i> = (1, 2, 2) is outside the plane of achievable vectors <i>Ax</i>, so take the nearest point <i>p</i>; the residual vector <i>e</i> = (&#8722;1/6, 1/3, &#8722;1/6) is perpendicular to the plane.</figcaption>
</figure>

**Example.** Fit $y=\alpha+\beta t$ to the points $(1,1),(2,2),(3,2)$. Here

$$A=\begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\quad A^{\mathsf T}A=\begin{bmatrix}3&6\\6&14\end{bmatrix},\quad A^{\mathsf T}b=\begin{bmatrix}5\\11\end{bmatrix} \;\Rightarrow\; \alpha=\tfrac23,\ \beta=\tfrac12$$

"Linear" means linear in the unknowns. Fitting $\alpha+\beta t+\gamma t^2+\delta\sin t$ is still linear least squares, with four columns.

Squaring the error has a price: a point ten times further away pulls a hundred times as hard. Squared error is the right choice when the noise is Gaussian (it is then [maximum likelihood](probability-and-statistics.html#estimation)) and a poor one when there are outliers.

When columns are nearly dependent, many different $x$ fit almost equally well and the data cannot choose. **Ridge regression** breaks the tie by also penalizing $\lambda\Vert x\Vert^2$:

$$\hat x = (A^{\mathsf T}A+\lambda I)^{-1}A^{\mathsf T}b = \sum_k \frac{\sigma_k}{\sigma_k^2+\lambda}\,(u_k^{\mathsf T}b)\,v_k$$

The sum shows what the penalty does. Directions with $\sigma_k^2\gg\lambda$ are untouched, and those with $\sigma_k^2\ll\lambda$, which plain least squares would multiply by an enormous $1/\sigma_k$, are switched off.

## Conditioning

A computed answer inherits errors from its inputs. The **condition number** says how much larger they can become:

$$\frac{\Vert\delta x\Vert}{\Vert x\Vert} \;\le\; \kappa(A)\,\frac{\Vert\delta b\Vert}{\Vert b\Vert}, \qquad \kappa(A)=\frac{\sigma_1}{\sigma_n}$$

<figure class="fig">
<svg viewBox="0 0 750 274" role="img" aria-label="Two pairs of intersecting lines with equal uncertainty bands; the near-parallel pair has a long thin region of possible intersections">
<path class="s1 dash" d="M95.5 148.4L284.5 148.4" opacity="0.7"/>
<path class="s1 dash" d="M95.5 131.6L284.5 131.6" opacity="0.7"/>
<path class="s1" d="M95.5 140.0L284.5 140.0"/>
<path class="s2 dash" d="M198.4 234.5L198.4 45.5" opacity="0.7"/>
<path class="s2 dash" d="M181.6 234.5L181.6 45.5" opacity="0.7"/>
<path class="s2" d="M190.0 234.5L190.0 45.5"/>
<path class="w4" d="M181.6 131.6L198.4 131.6L198.4 148.4L181.6 148.4Z"/>
<circle class="fa" cx="190.0" cy="140.0" r="4"/>
<text class="th" x="190.0" y="22.0" text-anchor="middle">Lines at right angles</text>
<text class="t2" x="190.0" y="262.0" text-anchor="middle">&#954; = 1: uncertainty stays the same size</text>
<path class="s1 dash" d="M388.4 133.4L730.1 163.3" opacity="0.7"/>
<path class="s1 dash" d="M389.9 116.7L731.6 146.6" opacity="0.7"/>
<path class="s1" d="M389.2 125.1L730.8 154.9"/>
<path class="s2 dash" d="M389.9 163.3L731.6 133.4" opacity="0.7"/>
<path class="s2 dash" d="M388.4 146.6L730.1 116.7" opacity="0.7"/>
<path class="s2" d="M389.2 154.9L730.8 125.1"/>
<path class="w4" d="M560.0 131.6L656.4 140.0L560.0 148.4L463.6 140.0Z"/>
<circle class="fa" cx="560.0" cy="140.0" r="4"/>
<text class="th" x="560.0" y="22.0" text-anchor="middle">Lines 10&#176; apart</text>
<text class="t2" x="560.0" y="262.0" text-anchor="middle">&#954; = 11.4: it grows elevenfold in one direction</text>
</svg>
<figcaption>Each equation of a 2&#215;2 system is a line, and dashed lines show the same small uncertainty in its right-hand side. The shaded region holds every solution consistent with the data. When the lines are nearly parallel it becomes a long sliver.</figcaption>
</figure>

**Example.** The matrix $\begin{bmatrix}1&1\\1&1.0001\end{bmatrix}$ has $\kappa\approx40{,}000$. With $b=(2,\,2.0001)$ the solution is $(1,1)$. Change the last entry to $2.0002$ and it becomes $(0,2)$. The input moved by 0.004% and the answer by 100%.

This is a property of the *problem*. No algorithm can recover information the data do not determine. A working rule: with $\kappa\approx10^p$, expect to lose about $p$ of the 16 significant digits of double precision, or of the 7 of single precision.

The algorithm can still make things worse. Forming $A^{\mathsf T}A$ **squares** the condition number, so the normal equations lose twice as many digits as necessary. Library routines for least squares therefore work on $A$ directly, by QR or SVD.

```python
import numpy as np

t = np.linspace(0, 1, 50)
for degree in (5, 10, 15):
    powers = np.vander(t, degree + 1)      # 1, t, t^2, ...
    cheb = np.polynomial.chebyshev.chebvander(2 * t - 1, degree)
    print(degree, f"{np.linalg.cond(powers):.1e}", f"{np.linalg.cond(cheb):.1f}")
# 5 3.5e+03 2.4
# 10 2.0e+07 2.5
# 15 1.4e+11 2.9
```

Both matrices describe the *same* set of polynomials. On $[0,1]$ the functions $t^{14}$ and $t^{15}$ are nearly identical, so powers are nearly dependent columns. Changing to a better basis removes the difficulty at no cost. When you meet bad conditioning, in order: rescale the variables, choose a better basis, regularize, and only then reach for more precision.

> **A small residual does not prove a good solution.** For an ill-conditioned $A$, $\Vert b-A\hat x\Vert$ can be at rounding level while $\hat x$ is wrong in its first digit. The 12×12 Hilbert matrix, with entries $1/(i+j-1)$ and $\kappa\approx1.6\times10^{16}$, behaves this way in double precision: solving for a vector of ones gives entries off by around 0.3.
{: .warning }

## Which factorization to use

Matrices are rarely inverted; they are factored into pieces that are easy to solve with. Costs are leading-order flop counts for dense $n\times n$ matrices, or $m\times n$ where shown.

| Factorization | Form | Needs | Cost | Use for |
|---|---|---|---|---|
| LU, with pivoting | $PA=LU$ | Square | $\tfrac23n^3$ | General $Ax=b$ |
| Cholesky | $A=LL^{\mathsf T}$ | Symmetric positive definite | $\tfrac13n^3$ | Covariances, normal modes; also a test for positive definiteness |
| QR | $A=QR$ | Any, $m\ge n$ | $2mn^2-\tfrac23n^3$ | Least squares, orthonormal bases |
| Eigendecomposition | $A=Q\Lambda Q^{\mathsf T}$ | Symmetric | About $9n^3$ with vectors | Modes, principal axes, matrix functions |
| Schur | $A=QTQ^\dagger$ | Square | About $25n^3$ | Eigenvalues of non-symmetric matrices, stably |
| SVD | $A=U\Sigma V^{\mathsf T}$ | Any | Roughly ten times QR for square matrices | Rank, low-rank approximation, ill-conditioned least squares |

For large sparse matrices none of these is right, because factors fill in with nonzeros. Iterative methods need only the product $Ax$: conjugate gradients for symmetric positive definite systems, GMRES otherwise, Lanczos for a few extreme eigenvalues. Conjugate gradients takes on the order of $\sqrt\kappa$ iterations, so much of the craft is in *preconditioning*: solving an equivalent system with a smaller $\kappa$. See [Computational Physics](../physics/computational-physics/) for these at work.

## Tensors

The word has two meanings that are often confused.

**In programming,** a tensor is an array with any number of axes: a batch of colour images is one of shape (batch, channels, height, width). Nothing is claimed about how the numbers behave under a change of coordinates.

**In physics and geometry,** a tensor is a map that is linear in each of its several arguments. An array of numbers represents it in one basis, and must change in a prescribed way when the basis does. For the metric, which takes two vectors and returns their inner product,

$$g(u,v) = \sum_{ij}g_{ij}\,u^iv^j, \qquad g' = S^{\mathsf T}g\,S$$

where the columns of $S$ are the new basis vectors. Compare a matrix that represents a *map*, which changes as $A' = S^{-1}AS$. Both are square arrays, but they are different kinds of object, and the difference shows once $S$ is not a rotation. [Tensor Formalism](../physics/relativity/tensor-formalism.html) tracks it with upper and lower indices.

The operation common to both meanings is **contraction**: line up two axes, multiply, and sum. Every product in linear algebra is one.

| Operation | Index form | `einsum` |
|---|---|---|
| Inner product | $\sum_i x_iy_i$ | `i,i->` |
| Matrix times vector | $\sum_j A_{ij}x_j$ | `ij,j->i` |
| Matrix product | $\sum_j A_{ij}B_{jk}$ | `ij,jk->ik` |
| Trace | $\sum_i A_{ii}$ | `ii->` |
| Outer product | $x_iy_j$ | `i,j->ij` |
| Attention scores, per batch and head | $\sum_d Q_{bhqd}K_{bhkd}$ | `bhqd,bhkd->bhqk` |

The **tensor product** joins spaces: if $x$ has $m$ entries and $y$ has $n$, then $x\otimes y$ has all $mn$ products $x_iy_j$. It describes composite systems, and dimensions multiply, so $n$ qubits need $2^n$ amplitudes. Most vectors in the joint space are *not* of the form $x\otimes y$. In quantum mechanics those are the [entangled states](../physics/quantum-mechanics/systems-and-phenomena.html). Written as an $m\times n$ matrix, a product state has rank 1, and the SVD, there called the Schmidt decomposition, measures how entangled a state is. Truncating it is how [tensor-network methods](../physics/computational-physics/quantum-methods.html) compress a many-body state.

One thing does not carry over from matrices. For three or more axes there is no decomposition with all the good properties of the SVD. Computing the rank of such a tensor is NP-hard, and a best approximation of given rank may not even exist.

## See also

- [Probability & Statistics](probability-and-statistics.html): covariance matrices, and least squares as an estimate with error bars.
- [Optimization](optimization.html): what the eigenvalues of the Hessian do to convergence.
- [Differential Equations](differential-equations.html): eigenvalues as growth rates and frequencies.
- [Inside the Transformer](../llm/transformer-internals.html): a large model as a sequence of matrix products.
- [States, Operators & Dynamics](../physics/quantum-mechanics/formalism.html): the same theory over the complex numbers.
