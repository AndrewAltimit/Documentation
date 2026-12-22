---
layout: docs
title: "Computational Physics: Finite Elements & Fluid Dynamics"
description: "Solving field equations on real shapes: the finite element method from weak form to a working 2D solver, and fluid flow by projection, finite volumes and lattice Boltzmann."
permalink: /docs/physics/computational-physics/fem-and-cfd.html
---

The **finite element method (FEM)** solves partial differential equations on arbitrary geometries by approximating the solution with simple functions on a mesh of small elements. **Computational fluid dynamics (CFD)** applies FEM and related discretizations (finite differences, finite volumes, spectral methods, lattice Boltzmann) to the equations of fluid flow. By the end of this page you will have two working finite element solvers and two independent solvers for the same fluid flow, each checked against a known answer.

## Discretization families

Every PDE solver replaces a continuous field with finitely many unknowns. The families differ in what those unknowns represent and in what they guarantee.

| Method | Unknowns represent | Geometry | Main strength | Typical use |
|---|---|---|---|---|
| Finite difference (FDM) | Point values on a grid | Simple (structured grids) | Easy to write, high order is cheap | Wave propagation, DNS in boxes, teaching |
| Finite volume (FVM) | Cell averages | Arbitrary unstructured meshes | Exact discrete conservation | Industrial CFD (OpenFOAM, Fluent) |
| Finite element (FEM) | Coefficients of piecewise polynomials | Arbitrary unstructured meshes | Rigorous error theory, natural boundary conditions, easy high order | Structural mechanics, electromagnetics, multiphysics |
| Spectral / spectral element | Global or high-order polynomial coefficients | Simple, or blocks of hexahedra | Exponential convergence for smooth solutions | Turbulence DNS, climate dynamical cores |
| Lattice Boltzmann (LBM) | Particle distribution functions | Voxelized, complex boundaries easy | Local, massively parallel updates | Porous media, complex geometries, GPU CFD |
| Particle (SPH, MPM) | Moving particles | Meshless | Free surfaces, large deformation | Splashing flows, astrophysics, fracture |

Whatever the method, the surrounding workflow is the same, and most of the effort in practice goes into the stages before and after the solve:

```mermaid
flowchart LR
    G["Geometry<br/>(CAD, image data)"] --> M["Mesh generation<br/>(Gmsh, snappyHexMesh)"]
    M --> D["Discretize<br/>(weak form, fluxes)"]
    D --> A["Assemble<br/>sparse system"]
    A --> S["Solve<br/>(Krylov + preconditioner)"]
    S --> P["Post-process<br/>(ParaView)"]
    P --> V{"Verified and<br/>validated?"}
    V -- "refine mesh / fix model" --> M
```

Each solver below is checked by refining the mesh and by comparing with an exact solution or published data, the two halves of [verification and validation](tools-and-practices.html#verification-and-validation).

## The finite element method

### Weak formulation

Consider the Poisson problem on a domain $\Omega$ with $u = 0$ on the boundary $\partial\Omega$:

$$
-\nabla^2 u = f \quad \text{in } \Omega, \qquad u = 0 \quad \text{on } \partial\Omega
$$

A piecewise-linear function has no second derivative to substitute into this equation, so the equation has to be restated. Multiply by a **test function** $v$ that vanishes on the boundary, integrate over $\Omega$, and integrate by parts. The boundary term disappears and the result is the **weak form**: find $u \in V$ such that

$$
\int_\Omega \nabla u \cdot \nabla v \, d\Omega = \int_\Omega f\, v \, d\Omega \qquad \text{for all } v \in V
$$

where $V = H^1_0(\Omega)$ is the space of functions with square-integrable first derivatives that vanish on $\partial\Omega$. The weak form asks that the equation hold on average against every test function, not at every point. It needs only first derivatives of $u$, so piecewise-linear approximations are allowed, and it is the natural setting for proving existence, uniqueness, and error bounds.

### Galerkin discretization

The **Galerkin method** replaces $V$ with a finite-dimensional subspace $V_h$ spanned by basis functions $\phi_1, \dots, \phi_n$ and uses the same functions as trial and test functions. Writing $u_h = \sum_j U_j \phi_j$ and taking $v = \phi_i$ gives a linear system:

$$
\mathbf{K}\,\mathbf{U} = \mathbf{F}, \qquad
K_{ij} = \int_\Omega \nabla\phi_i \cdot \nabla\phi_j \, d\Omega, \qquad
F_i = \int_\Omega f\,\phi_i \, d\Omega
$$

In FEM the basis functions are **piecewise polynomials with small support**: the linear "hat" function $\phi_i$ equals 1 at node $i$, 0 at every other node, and is nonzero only on elements touching node $i$. Consequently $K_{ij} \neq 0$ only when nodes $i$ and $j$ share an element, and the **stiffness matrix** $\mathbf{K}$ is sparse, symmetric, and positive definite.

<figure class="fig">
<svg viewBox="0 0 720 332" role="img" aria-label="A sine curve approximated by a piecewise-linear function built from hat functions on six nodes">
  <path class="grid" d="M50 190H700"/>
  <text class="t2" x="43" y="194" text-anchor="end">0</text>
  <path class="grid" d="M50 121.2H700"/>
  <text class="t2" x="43" y="125.2" text-anchor="end">0.5</text>
  <path class="grid" d="M50 52.5H700"/>
  <text class="t2" x="43" y="56.5" text-anchor="end">1</text>
  <path class="axis" d="M50 36V190H700"/>
  <text class="t2" x="50" y="26">solution u (dashed) and finite element solution (solid)</text>
  <path class="s2 dash" d="M50 190L110.3 150.5L133.1 136.3L154.3 123.6L175.4 111.7L195 101.3L214.5 91.8L232.5 83.9L250.4 76.7L268.3 70.4L286.2 65L304.1 60.5L322.1 57L340 54.5L357.9 53L374.2 52.5L390.5 52.9L408.4 54.3L426.3 56.7L444.2 60.1L462.2 64.5L480.1 69.9L498 76.1L517.5 83.9L535.5 91.8L555 101.3L574.6 111.7L595.7 123.6L616.9 136.3L639.7 150.5L700 190"/>
  <path class="s1" d="M50 190L180 109.2L310 59.2L440 59.2L570 109.2L700 190"/>
  <circle class="f1" cx="50" cy="190" r="3.5"/>
  <circle class="f1" cx="180" cy="109.2" r="3.5"/>
  <circle class="f1" cx="310" cy="59.2" r="3.5"/>
  <circle class="f1" cx="440" cy="59.2" r="3.5"/>
  <circle class="f1" cx="570" cy="109.2" r="3.5"/>
  <circle class="f1" cx="700" cy="190" r="3.5"/>
  <text x="375" y="44.5" text-anchor="middle">exact u = sin πx</text>
  <path class="edge" d="M50 300L180 236L310 300"/>
  <path class="w1" d="M180 300L310 236L440 300Z"/>
  <path class="edge" d="M310 300L440 236L570 300"/>
  <path class="edge" d="M440 300L570 236L700 300"/>
  <circle class="head" cx="50" cy="300" r="3.5"/>
  <text class="ti" x="50" y="318" text-anchor="middle">x₀</text>
  <circle class="head" cx="180" cy="300" r="3.5"/>
  <text class="ti" x="180" y="318" text-anchor="middle">x₁</text>
  <circle class="f1" cx="310" cy="300" r="3.5"/>
  <text class="ti" x="310" y="318" text-anchor="middle">x₂</text>
  <circle class="head" cx="440" cy="300" r="3.5"/>
  <text class="ti" x="440" y="318" text-anchor="middle">x₃</text>
  <circle class="head" cx="570" cy="300" r="3.5"/>
  <text class="ti" x="570" y="318" text-anchor="middle">x₄</text>
  <circle class="head" cx="700" cy="300" r="3.5"/>
  <text class="ti" x="700" y="318" text-anchor="middle">x₅</text>
  <path class="axis" d="M50 300H700"/>
  <text class="ti" x="180" y="229" text-anchor="middle">φ₁</text>
  <text class="ti" x="310" y="229" text-anchor="middle">φ₂</text>
  <text class="ti" x="440" y="229" text-anchor="middle">φ₃</text>
  <text class="ti" x="570" y="229" text-anchor="middle">φ₄</text>
  <path class="grid" d="M310 210V65.2"/>
  <text class="t2" x="318" y="205" text-anchor="start">U₂ scales φ₂</text>
</svg>
<figcaption>Five linear elements for −<i>u</i>″ = <i>f</i>. The approximation is a weighted sum of the hat functions below it, and each weight is simply the value at that node. Hat 2 overlaps only hats 1 and 3, so row 2 of the matrix has three non-zero entries. In this one-dimensional problem, with the load integrated exactly, the nodal values are exact and all the error is between nodes.</figcaption>
</figure>

**Céa's lemma** guarantees that the Galerkin solution is the best approximation to $u$ from $V_h$ in the energy norm $\lVert \nabla(u - u_h) \rVert_{L^2}$, and therefore quasi-optimal (optimal up to a constant) in the full $H^1$ norm. For polynomials of degree $p$ on elements of size $h$ and a sufficiently smooth solution, this gives

$$
\lVert u - u_h \rVert_{H^1} = O(h^{p}), \qquad \lVert u - u_h \rVert_{L^2} = O(h^{p+1})
$$

Accuracy can therefore be improved by refining the mesh (**$h$-refinement**), raising the polynomial degree (**$p$-refinement**), or both (**$hp$-FEM**, which achieves exponential convergence even for solutions with corner singularities when the mesh is graded towards them).

### Assembly

Integrals over $\Omega$ split into sums over elements. Each element contributes a small dense **element matrix**, computed on a fixed reference element and mapped to the physical element through the Jacobian of the coordinate transformation. The element matrices are then scattered into the global sparse matrix using the element's list of global node numbers (its **connectivity**).

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="A triangle mesh, the 3 by 3 matrix of one element, and the sparse global matrix it is added into">
  <path class="edge" fill="none" d="M44 266L116 266L116 194Z"/>
  <path class="edge" fill="none" d="M44 266L116 194L44 194Z"/>
  <path class="edge" fill="none" d="M116 266L188 266L188 194Z"/>
  <path class="edge" fill="none" d="M116 266L188 194L116 194Z"/>
  <path class="edge" fill="none" d="M188 266L260 266L260 194Z"/>
  <path class="edge" fill="none" d="M188 266L260 194L188 194Z"/>
  <path class="edge" fill="none" d="M44 194L116 194L116 122Z"/>
  <path class="edge" fill="none" d="M44 194L116 122L44 122Z"/>
  <path class="edge" fill="none" d="M116 194L188 122L116 122Z"/>
  <path class="edge" fill="none" d="M188 194L260 194L260 122Z"/>
  <path class="edge" fill="none" d="M188 194L260 122L188 122Z"/>
  <path class="edge" fill="none" d="M44 122L116 122L116 50Z"/>
  <path class="edge" fill="none" d="M44 122L116 50L44 50Z"/>
  <path class="edge" fill="none" d="M116 122L188 122L188 50Z"/>
  <path class="edge" fill="none" d="M116 122L188 50L116 50Z"/>
  <path class="edge" fill="none" d="M188 122L260 122L260 50Z"/>
  <path class="edge" fill="none" d="M188 122L260 50L188 50Z"/>
  <path class="w1" d="M116 194H188V122Z"/>
  <circle class="head" cx="44" cy="266" r="3.5"/>
  <text x="39" y="260" text-anchor="end">0</text>
  <circle class="head" cx="116" cy="266" r="3.5"/>
  <text x="111" y="260" text-anchor="end">1</text>
  <circle class="head" cx="188" cy="266" r="3.5"/>
  <text x="183" y="260" text-anchor="end">2</text>
  <circle class="head" cx="260" cy="266" r="3.5"/>
  <text x="255" y="260" text-anchor="end">3</text>
  <circle class="head" cx="44" cy="194" r="3.5"/>
  <text x="39" y="188" text-anchor="end">4</text>
  <circle class="f1" cx="116" cy="194" r="3.5"/>
  <text x="111" y="188" text-anchor="end">5</text>
  <circle class="f1" cx="188" cy="194" r="3.5"/>
  <text x="183" y="188" text-anchor="end">6</text>
  <circle class="head" cx="260" cy="194" r="3.5"/>
  <text x="255" y="188" text-anchor="end">7</text>
  <circle class="head" cx="44" cy="122" r="3.5"/>
  <text x="39" y="116" text-anchor="end">8</text>
  <circle class="head" cx="116" cy="122" r="3.5"/>
  <text x="111" y="116" text-anchor="end">9</text>
  <circle class="f1" cx="188" cy="122" r="3.5"/>
  <text x="183" y="116" text-anchor="end">10</text>
  <circle class="head" cx="260" cy="122" r="3.5"/>
  <text x="255" y="116" text-anchor="end">11</text>
  <circle class="head" cx="44" cy="50" r="3.5"/>
  <text x="39" y="44" text-anchor="end">12</text>
  <circle class="head" cx="116" cy="50" r="3.5"/>
  <text x="111" y="44" text-anchor="end">13</text>
  <circle class="head" cx="188" cy="50" r="3.5"/>
  <text x="183" y="44" text-anchor="end">14</text>
  <circle class="head" cx="260" cy="50" r="3.5"/>
  <text x="255" y="44" text-anchor="end">15</text>
  <text class="th" x="28" y="20" text-anchor="start">mesh: element (5, 6, 10)</text>
  <text class="th" x="302" y="20" text-anchor="start">element matrix</text>
  <text class="t2" x="338" y="88" text-anchor="middle">5</text>
  <text class="t2" x="308" y="117" text-anchor="end">5</text>
  <rect class="w1" x="316" y="95" width="44" height="34"/>
  <text x="338" y="117" text-anchor="middle">1/2</text>
  <rect class="w1" x="360" y="95" width="44" height="34"/>
  <text x="382" y="117" text-anchor="middle">−1/2</text>
  <rect class="w1" x="404" y="95" width="44" height="34"/>
  <text x="426" y="117" text-anchor="middle">0</text>
  <text class="t2" x="382" y="88" text-anchor="middle">6</text>
  <text class="t2" x="308" y="151" text-anchor="end">6</text>
  <rect class="w1" x="316" y="129" width="44" height="34"/>
  <text x="338" y="151" text-anchor="middle">−1/2</text>
  <rect class="w1" x="360" y="129" width="44" height="34"/>
  <text x="382" y="151" text-anchor="middle">1</text>
  <rect class="w1" x="404" y="129" width="44" height="34"/>
  <text x="426" y="151" text-anchor="middle">−1/2</text>
  <text class="t2" x="426" y="88" text-anchor="middle">10</text>
  <text class="t2" x="308" y="185" text-anchor="end">10</text>
  <rect class="w1" x="316" y="163" width="44" height="34"/>
  <text x="338" y="185" text-anchor="middle">0</text>
  <rect class="w1" x="360" y="163" width="44" height="34"/>
  <text x="382" y="185" text-anchor="middle">−1/2</text>
  <rect class="w1" x="404" y="163" width="44" height="34"/>
  <text x="426" y="185" text-anchor="middle">1/2</text>
  <text class="t2" x="382" y="226" text-anchor="middle">rows and columns</text>
  <text class="t2" x="382" y="243" text-anchor="middle">are node numbers</text>
  <text class="th" x="482" y="20" text-anchor="start">global matrix K, 16 × 16</text>
  <rect class="box" x="482" y="34" width="224" height="224"/>
  <rect class="w1" x="483.5" y="35.5" width="11" height="11"/>
  <rect class="w1" x="497.5" y="35.5" width="11" height="11"/>
  <rect class="w1" x="539.5" y="35.5" width="11" height="11"/>
  <rect class="w1" x="553.5" y="35.5" width="11" height="11"/>
  <rect class="w1" x="483.5" y="49.5" width="11" height="11"/>
  <rect class="w1" x="497.5" y="49.5" width="11" height="11"/>
  <rect class="w1" x="511.5" y="49.5" width="11" height="11"/>
  <rect class="w1" x="553.5" y="49.5" width="11" height="11"/>
  <rect class="w1" x="567.5" y="49.5" width="11" height="11"/>
  <rect class="w1" x="497.5" y="63.5" width="11" height="11"/>
  <rect class="w1" x="511.5" y="63.5" width="11" height="11"/>
  <rect class="w1" x="525.5" y="63.5" width="11" height="11"/>
  <rect class="w1" x="567.5" y="63.5" width="11" height="11"/>
  <rect class="w1" x="581.5" y="63.5" width="11" height="11"/>
  <rect class="w1" x="511.5" y="77.5" width="11" height="11"/>
  <rect class="w1" x="525.5" y="77.5" width="11" height="11"/>
  <rect class="w1" x="581.5" y="77.5" width="11" height="11"/>
  <rect class="w1" x="483.5" y="91.5" width="11" height="11"/>
  <rect class="w1" x="539.5" y="91.5" width="11" height="11"/>
  <rect class="w1" x="553.5" y="91.5" width="11" height="11"/>
  <rect class="w1" x="595.5" y="91.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="91.5" width="11" height="11"/>
  <rect class="w1" x="483.5" y="105.5" width="11" height="11"/>
  <rect class="w1" x="497.5" y="105.5" width="11" height="11"/>
  <rect class="w1" x="539.5" y="105.5" width="11" height="11"/>
  <rect class="f1" x="553.5" y="105.5" width="11" height="11"/>
  <rect class="f1" x="567.5" y="105.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="105.5" width="11" height="11"/>
  <rect class="f1" x="623.5" y="105.5" width="11" height="11"/>
  <rect class="w1" x="497.5" y="119.5" width="11" height="11"/>
  <rect class="w1" x="511.5" y="119.5" width="11" height="11"/>
  <rect class="f1" x="553.5" y="119.5" width="11" height="11"/>
  <rect class="f1" x="567.5" y="119.5" width="11" height="11"/>
  <rect class="w1" x="581.5" y="119.5" width="11" height="11"/>
  <rect class="f1" x="623.5" y="119.5" width="11" height="11"/>
  <rect class="w1" x="637.5" y="119.5" width="11" height="11"/>
  <rect class="w1" x="511.5" y="133.5" width="11" height="11"/>
  <rect class="w1" x="525.5" y="133.5" width="11" height="11"/>
  <rect class="w1" x="567.5" y="133.5" width="11" height="11"/>
  <rect class="w1" x="581.5" y="133.5" width="11" height="11"/>
  <rect class="w1" x="637.5" y="133.5" width="11" height="11"/>
  <rect class="w1" x="539.5" y="147.5" width="11" height="11"/>
  <rect class="w1" x="595.5" y="147.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="147.5" width="11" height="11"/>
  <rect class="w1" x="651.5" y="147.5" width="11" height="11"/>
  <rect class="w1" x="665.5" y="147.5" width="11" height="11"/>
  <rect class="w1" x="539.5" y="161.5" width="11" height="11"/>
  <rect class="w1" x="553.5" y="161.5" width="11" height="11"/>
  <rect class="w1" x="595.5" y="161.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="161.5" width="11" height="11"/>
  <rect class="w1" x="623.5" y="161.5" width="11" height="11"/>
  <rect class="w1" x="665.5" y="161.5" width="11" height="11"/>
  <rect class="w1" x="679.5" y="161.5" width="11" height="11"/>
  <rect class="f1" x="553.5" y="175.5" width="11" height="11"/>
  <rect class="f1" x="567.5" y="175.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="175.5" width="11" height="11"/>
  <rect class="f1" x="623.5" y="175.5" width="11" height="11"/>
  <rect class="w1" x="637.5" y="175.5" width="11" height="11"/>
  <rect class="w1" x="679.5" y="175.5" width="11" height="11"/>
  <rect class="w1" x="693.5" y="175.5" width="11" height="11"/>
  <rect class="w1" x="567.5" y="189.5" width="11" height="11"/>
  <rect class="w1" x="581.5" y="189.5" width="11" height="11"/>
  <rect class="w1" x="623.5" y="189.5" width="11" height="11"/>
  <rect class="w1" x="637.5" y="189.5" width="11" height="11"/>
  <rect class="w1" x="693.5" y="189.5" width="11" height="11"/>
  <rect class="w1" x="595.5" y="203.5" width="11" height="11"/>
  <rect class="w1" x="651.5" y="203.5" width="11" height="11"/>
  <rect class="w1" x="665.5" y="203.5" width="11" height="11"/>
  <rect class="w1" x="595.5" y="217.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="217.5" width="11" height="11"/>
  <rect class="w1" x="651.5" y="217.5" width="11" height="11"/>
  <rect class="w1" x="665.5" y="217.5" width="11" height="11"/>
  <rect class="w1" x="679.5" y="217.5" width="11" height="11"/>
  <rect class="w1" x="609.5" y="231.5" width="11" height="11"/>
  <rect class="w1" x="623.5" y="231.5" width="11" height="11"/>
  <rect class="w1" x="665.5" y="231.5" width="11" height="11"/>
  <rect class="w1" x="679.5" y="231.5" width="11" height="11"/>
  <rect class="w1" x="693.5" y="231.5" width="11" height="11"/>
  <rect class="w1" x="623.5" y="245.5" width="11" height="11"/>
  <rect class="w1" x="637.5" y="245.5" width="11" height="11"/>
  <rect class="w1" x="679.5" y="245.5" width="11" height="11"/>
  <rect class="w1" x="693.5" y="245.5" width="11" height="11"/>
  <text class="t2" x="594" y="276" text-anchor="middle">82 of 256 entries can be non-zero</text>
</svg>
<figcaption>Assembly. The shaded triangle contributes a 3 × 3 matrix whose entries are added into the global matrix at the rows and columns given by its node numbers (solid squares). An entry can be non-zero only if two nodes share an element, so in a large mesh each row holds about seven entries whatever the size. The two zeros in the element matrix belong to the pair opposite the right angle.</figcaption>
</figure>

In vectorized code the scatter-add is done by building lists of `(row, col, value)` triplets for all elements at once and letting a COO sparse matrix sum duplicate entries.

### Example: linear elements in 1D

For $-u'' = f$ on $[0, 1]$ with linear elements of length $h$, each element contributes

$$
K^e = \frac{1}{h}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}
$$

to the stiffness matrix. The load vector is integrated with two-point Gauss quadrature, which is exact for the cubic integrands produced by a quadratic $f$ times a linear basis function.

```python
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def fem_poisson_1d(f, n_el, a=0.0, b=1.0):
    """Solve -u'' = f on [a, b] with u(a) = u(b) = 0 using linear (P1) elements."""
    x = np.linspace(a, b, n_el + 1)
    h = np.diff(x)                                    # element lengths
    conn = np.column_stack([np.arange(n_el), np.arange(1, n_el + 1)])

    # Stiffness: K_e = (1/h) [[1, -1], [-1, 1]], assembled from COO triplets
    Ke = np.array([[1.0, -1.0], [-1.0, 1.0]])
    rows = np.repeat(conn, 2, axis=1).ravel()
    cols = np.tile(conn, (1, 2)).ravel()
    vals = (Ke[None, :, :] / h[:, None, None]).ravel()
    K = sp.coo_matrix((vals, (rows, cols)), shape=(n_el + 1,) * 2).tocsr()

    # Load vector: 2-point Gauss quadrature on every element (weights = 1)
    F = np.zeros(n_el + 1)
    for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        N = np.array([(1 - xi) / 2, (1 + xi) / 2])    # shape functions at xi
        xq = x[:-1] + (xi + 1) * h / 2                # physical quadrature points
        np.add.at(F, conn, np.outer(f(xq) * h / 2, N))

    # Dirichlet conditions: solve for interior nodes only
    u = np.zeros(n_el + 1)
    u[1:-1] = spla.spsolve(K[1:-1, 1:-1], F[1:-1])
    return x, u

f = lambda x: np.pi**2 * np.sin(np.pi * x)            # exact solution: sin(pi x)
for n in (8, 16, 32, 64):
    x, u = fem_poisson_1d(f, n)
    xf = np.linspace(0, 1, 2001)
    err = np.sqrt(np.trapezoid((np.interp(xf, x, u) - np.sin(np.pi * xf))**2, xf))
    print(f"n = {n:3d}   L2 error = {err:.3e}")
# n =   8   L2 error = 9.910e-03
# n =  16   L2 error = 2.486e-03   <- each halving of h cuts the error by 4: O(h^2)
```

The $L^2$ error falls by a factor of four each time $h$ is halved, matching the $O(h^{p+1})$ estimate for $p = 1$.

### Example: linear triangles in 2D

On a triangle the linear shape functions are the **barycentric coordinates** $\lambda_1, \lambda_2, \lambda_3$, whose gradients are constant on the element. The gradient of $\lambda_k$ is the edge opposite vertex $k$, rotated by 90° and divided by twice the triangle's area $A$, so the element stiffness matrix is simply $K^e_{ij} = A\,\nabla\lambda_i \cdot \nabla\lambda_j$.

```python
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def unit_square_mesh(n):
    """Structured triangulation of the unit square: (n+1)^2 nodes, 2 n^2 triangles."""
    g = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(g, g)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    v0 = (j * (n + 1) + i).ravel()                    # lower-left corner of each cell
    v1, v2, v3 = v0 + 1, v0 + n + 1, v0 + n + 2
    tris = np.vstack([np.column_stack([v0, v1, v3]),
                      np.column_stack([v0, v3, v2])])
    return nodes, tris

def p1_stiffness(nodes, tris):
    """Global P1 stiffness matrix K_ij = integral of grad(phi_i) . grad(phi_j)."""
    p = nodes[tris]                                   # (n_tri, 3, 2) vertex coordinates
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    # Edge opposite each vertex, rotated by 90 degrees, over 2A = grad(lambda_k)
    e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], axis=1)
    grads = np.stack([-e[..., 1], e[..., 0]], axis=-1) / (2 * area[:, None, None])
    Ke = area[:, None, None] * np.einsum("tid,tjd->tij", grads, grads)
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    n = len(nodes)
    return sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsr(), area

def solve_poisson_2d(n, f):
    """-lap(u) = f on the unit square with u = 0 on the boundary."""
    nodes, tris = unit_square_mesh(n)
    K, area = p1_stiffness(nodes, tris)
    # Load vector: centroid quadrature, shared equally among the three vertices
    c = nodes[tris].mean(axis=1)
    F = np.zeros(len(nodes))
    np.add.at(F, tris, (f(c[:, 0], c[:, 1]) * area / 3)[:, None])
    x, y = nodes.T
    free = ~((x == 0) | (x == 1) | (y == 0) | (y == 1))
    u = np.zeros(len(nodes))
    u[free] = spla.spsolve(K[free][:, free], F[free])
    return nodes, u

f = lambda x, y: 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
for n in (8, 16, 32, 64):
    nodes, u = solve_poisson_2d(n, f)
    exact = np.sin(np.pi * nodes[:, 0]) * np.sin(np.pi * nodes[:, 1])
    print(f"n = {n:3d}   max nodal error = {np.abs(u - exact).max():.3e}")
# 2.139e-02, 5.353e-03, 1.339e-03, 3.347e-04: second-order convergence
```

Replacing the structured mesh with one from a mesh generator such as [Gmsh](https://gmsh.info/) changes nothing else in the solver; this independence from geometry is the main practical advantage of FEM over finite differences.

### Beyond the Poisson equation

The same machinery extends to most linear PDEs, but several problem classes need more than continuous Lagrange elements:

- **Nearly incompressible elasticity and Stokes flow.** Low-order displacement elements **lock** (become artificially stiff) as Poisson's ratio approaches 1/2. Mixed formulations solve for velocity and pressure together and must satisfy the **inf-sup (LBB) condition**; the Taylor-Hood pair (quadratic velocity, linear pressure) is the standard stable choice, while equal-order pairs need stabilization.
- **Advection-dominated transport.** Standard Galerkin produces spurious oscillations when advection dominates diffusion (large element Péclet number). Streamline-upwind Petrov-Galerkin (**SUPG**) stabilization or **discontinuous Galerkin (DG)** methods, which use element-wise polynomials coupled by numerical fluxes, restore stability.
- **Electromagnetics.** Maxwell's equations need **Nédélec (edge) elements**, whose degrees of freedom are tangential components along edges, to avoid spurious modes.
- **Time-dependent problems.** Semi-discretizing in space gives $\mathbf{M}\dot{\mathbf{U}} + \mathbf{K}\mathbf{U} = \mathbf{F}$ with the **mass matrix** $M_{ij} = \int \phi_i \phi_j \, d\Omega$, which is then integrated with an implicit time stepper (backward Euler, Crank-Nicolson, BDF).
- **Error control.** A posteriori error estimators identify elements with large local error and drive **adaptive mesh refinement**, concentrating resolution where the solution varies rapidly.

### FEM in production: FEniCSx

Production FEM codes separate the mathematical description of the weak form from its implementation. In **FEniCSx** the variational problem is written in the Unified Form Language (UFL) and compiled to C kernels; the mesh is distributed with MPI and the linear algebra is delegated to PETSc. The same Poisson problem in DOLFINx (run with version 0.12, December 2026):

```python
from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem

domain = mesh.create_unit_square(MPI.COMM_WORLD, 64, 64, mesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 1))

# Homogeneous Dirichlet condition on the whole boundary
fdim = domain.topology.dim - 1
facets = mesh.locate_entities_boundary(
    domain, fdim, lambda x: np.full(x.shape[1], True))
dofs = fem.locate_dofs_topological(V, fdim, facets)
bc = fem.dirichletbc(np.float64(0.0), dofs, V)

# Weak form: a(u, v) = L(v)
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x = ufl.SpatialCoordinate(domain)
f = 2 * ufl.pi**2 * ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = f * v * ufl.dx

problem = LinearProblem(
    a, L, bcs=[bc],
    petsc_options_prefix="poisson_",
    petsc_options={"ksp_type": "cg", "pc_type": "hypre"},  # CG + algebraic multigrid
)
uh = problem.solve()
```

The largest nodal error is $2.0 \times 10^{-4}$ on this $64 \times 64$ mesh. Run under `mpiexec -n 8 python poisson.py`, the same script partitions the mesh across eight processes without modification. DOLFINx still changes its API between minor releases, so pin the version. Tutorials written for the legacy `dolfin` package (FEniCS 2019.1, with `UnitSquareMesh` and `solve(a == L, ...)`) will not run on it.

| Library | Language | Notes |
|---|---|---|
| [FEniCSx (DOLFINx)](https://fenicsproject.org/) | Python / C++ | UFL form language, PETSc backend, MPI parallel |
| [Firedrake](https://www.firedrakeproject.org/) | Python | UFL-based, strong on composable solvers and adjoints |
| [deal.II](https://www.dealii.org/) | C++ | Adaptive hexahedral meshes, $hp$-FEM, matrix-free GPU kernels |
| [MFEM](https://mfem.org/) | C++ | High-order and GPU-accelerated, used in US exascale projects |
| [NGSolve](https://ngsolve.org/) | Python / C++ | High-order, DG, electromagnetics |
| scikit-fem | Python | Lightweight, pure NumPy/SciPy assembly |
| COMSOL, Abaqus, ANSYS Mechanical | Commercial | GUI-driven multiphysics and structural analysis |

## Computational fluid dynamics

### Governing equations

For an incompressible Newtonian fluid with constant density $\rho$ and kinematic viscosity $\nu$, conservation of momentum and mass give the **Navier-Stokes equations**:

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}, \qquad \nabla \cdot \mathbf{u} = 0
$$

Non-dimensionalizing with a velocity scale $U$ and length scale $L$ leaves a single parameter, the **Reynolds number** $\mathrm{Re} = UL/\nu$, the ratio of inertial to viscous forces. Low-Re flows are smooth and laminar; above a geometry-dependent threshold (about 2300 for pipe flow) they become turbulent.

The equations are hard to solve numerically for three reasons:

1. **Nonlinearity.** The advection term $(\mathbf{u}\cdot\nabla)\mathbf{u}$ transfers energy between scales and makes the flow chaotic at high Re.
2. **Pressure-velocity coupling.** In incompressible flow pressure has no evolution equation of its own. It acts as a Lagrange multiplier that enforces $\nabla\cdot\mathbf{u} = 0$ instantaneously, so every time step requires a global elliptic solve.
3. **A wide range of scales.** In turbulence, the ratio of the largest to smallest eddies grows as $\mathrm{Re}^{3/4}$ per dimension, so a direct simulation needs about $\mathrm{Re}^{9/4}$ grid points in 3D.

Explicit time stepping is further limited by two stability conditions: the advective **CFL condition** $\Delta t \lesssim \Delta x / |\mathbf{u}|$ and the viscous limit $\Delta t \lesssim \Delta x^2 / (4\nu)$ in 2D. Semi-implicit schemes treat the viscous term implicitly to remove the second.

### The projection method

The **projection (fractional-step) method** of Chorin and Temam decouples velocity and pressure. Each step:

1. **Predict** an intermediate velocity $\mathbf{u}^{\ast}$ by advancing the momentum equation without the pressure gradient.
2. **Solve** a Poisson equation for pressure, chosen so that the corrected velocity is divergence-free:

$$
\nabla^2 p^{n+1} = \frac{\rho}{\Delta t}\,\nabla \cdot \mathbf{u}^*
$$

3. **Correct** the velocity by subtracting the pressure gradient: $\mathbf{u}^{n+1} = \mathbf{u}^{\ast} - \frac{\Delta t}{\rho}\nabla p^{n+1}$.

Step 3 is an orthogonal projection of $\mathbf{u}^{\ast}$ onto the space of divergence-free fields (the Helmholtz-Hodge decomposition). The pressure Poisson equation dominates the cost, so it is solved with the fastest available method: here a sparse LU factorization computed once and reused each step, in production codes multigrid-preconditioned Krylov solvers.

The standard test is the **lid-driven cavity**: fluid in a unit square, with the top wall sliding at unit speed. The following solver uses a collocated grid, central differences, and forward Euler time stepping (with $\rho = 1$).

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

def neumann_laplacian(n, h):
    """5-point Laplacian on an n x n node grid with dp/dn = 0 (mirror ghost nodes).
    One node is pinned to p = 0 to remove the constant null space."""
    T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)).tolil()
    T[0, 1] = T[-1, -2] = 2.0                       # mirrored ghost node
    I = sp.identity(n)
    A = (sp.kron(I, T) + sp.kron(T, I)).tolil() / h**2
    A[0, :] = 0.0
    A[0, 0] = 1.0
    return splu(A.tocsc())                          # factor once, reuse every step

def lid_driven_cavity(n=41, re=100.0, t_end=25.0, dt=1e-3):
    """Chorin projection method; arrays are indexed [y, x], top row is the lid."""
    h, nu = 1.0 / (n - 1), 1.0 / re
    u, v = np.zeros((n, n)), np.zeros((n, n))
    u[-1, :] = 1.0                                  # moving lid
    poisson = neumann_laplacian(n, h)

    def ddx(a): return (a[1:-1, 2:] - a[1:-1, :-2]) / (2 * h)
    def ddy(a): return (a[2:, 1:-1] - a[:-2, 1:-1]) / (2 * h)
    def lap(a): return (a[1:-1, 2:] + a[1:-1, :-2] + a[2:, 1:-1] + a[:-2, 1:-1]
                        - 4 * a[1:-1, 1:-1]) / h**2

    for _ in range(int(round(t_end / dt))):
        # 1. Predictor: momentum without the pressure gradient
        us, vs = u.copy(), v.copy()
        uc, vc = u[1:-1, 1:-1], v[1:-1, 1:-1]
        us[1:-1, 1:-1] = uc + dt * (-uc * ddx(u) - vc * ddy(u) + nu * lap(u))
        vs[1:-1, 1:-1] = vc + dt * (-uc * ddx(v) - vc * ddy(v) + nu * lap(v))
        # 2. Pressure Poisson equation
        rhs = np.zeros((n, n))
        rhs[1:-1, 1:-1] = (ddx(us) + ddy(vs)) / dt
        rhs.flat[0] = 0.0                           # pinned node
        p = poisson.solve(rhs.ravel()).reshape(n, n)
        # 3. Corrector; wall values of u and v are never modified (no-slip, lid)
        u[1:-1, 1:-1] = us[1:-1, 1:-1] - dt * ddx(p)
        v[1:-1, 1:-1] = vs[1:-1, 1:-1] - dt * ddy(p)
    return u, v, p

u, v, p = lid_driven_cavity()
print("min u on the vertical centreline:", u[:, u.shape[1] // 2].min())
```

<figure class="fig">
<svg viewBox="0 0 720 335" role="img" aria-label="Streamlines of the lid-driven cavity at Reynolds number 100, and the centreline velocity compared with reference data">
  <path class="s1" d="M162 139L156.8 136L153.4 133L150 128.4L147.9 124L147 120.9L146.5 115L147.6 109L149 106L151.1 103L154.2 100L159 97L162 95.8L167.4 94L174 92.8L189 92.8L195.1 94L201 96.8L204.3 100L205.8 103L206.5 106L206.3 112L204.4 118L203 121L199 127L195 131.3L189 136L183.1 139L177 140.6L171 141L165 140L162 139"/>
  <path class="s1" d="M162 160.2L153 158L145.1 154L138 148.2L132 140.7L129.3 136L126.7 130L124.2 121L123.4 112L124.5 103L126.9 97L129 94L132.1 91L135 89L141 86.1L150 83.3L159 81.7L171 80.5L186 80.2L195 80.7L204.2 82L213 84.8L217.7 88L220.2 91L221.6 94L222.7 100L222.4 106L220.3 115L216 125.5L210 135.6L204 142.9L195 150.9L189 154.7L180 158.5L171 160.3L162 160.2"/>
  <path class="s1" d="M150 181.4L144 179.7L138 177.3L129 171.8L123 166.7L119.6 163L115 157L111 150.4L108 144.3L104.8 136L102.3 127L100.5 118L99.2 109L98.7 100L99 94L100.3 88L101.6 85L103.9 82L107.8 79L114 76.3L120 74.6L129 72.9L147 71.2L165 70.3L186 70.1L204 70.7L219 72.5L228 75.1L231 76.8L233.4 79L235.3 82L236.4 85L236.9 88L237.1 94L235.4 106L232.3 118L226.5 133L219 146.8L210 158.8L204 164.9L198 169.9L192 173.9L186 177L180 179.4L174 181.2L168 182.2L162 182.6L156 182.3L150 181.4"/>
  <path class="s1" d="M144 205.1L135 202.8L129 200.5L123 197.5L116.1 193L111 188.8L105 182.7L99.2 175L95.5 169L92.5 163L88.8 154L83.5 136L74.6 88L73.8 82L74 76L75.1 73L78.1 70L86.2 67L93 65.9L105 64.6L120 63.8L177 62.7L204 62.9L225 63.8L237 65.5L243 67.5L246.1 70L247.7 73L248.7 79L248.6 85L247.6 94L243.7 115L240.5 127L237 137.5L232.7 148L228.3 157L219 171.7L213 179.1L207 185.2L201 190.3L192 196.4L186 199.5L177 203L171 204.6L162 205.9L153 206.1L144 205.1"/>
  <path class="s1" d="M132 229.2L123 226.6L117 224.2L109 220L102 215.2L96 210L90 203.5L84.6 196L79.5 187L73.4 172L69.2 157L66.2 142L59.6 100L56.8 88L52.5 73L51.5 67L52.3 64L56.5 61L69 59.2L102.7 58L177 57.5L237 58.2L249 59.3L255 61.2L257.2 64L257.9 67L257.9 73L257.1 82L253.2 112L250.4 127L247.6 139L244.1 151L239.8 163L234.5 175L229.7 184L225 191.5L219 199.5L213 206.2L204 214.1L198 218.4L189 223.4L180 227.1L171 229.5L162 231L153 231.5L141 230.8L132 229.2"/>
  <path class="s1" d="M126 253.1L117 251L108 248.1L99 243.9L90 238.2L84 233.1L77.5 226L71.3 217L66.6 208L60.9 193L58.5 184L55.9 172L52.8 151L47.9 103L45.2 88L40 67L39.1 61L40.5 58L42 57.3L48 56L57 55.3L90 54.8L180 54.6L249 55.1L258 55.9L261 56.7L263.3 58L264.4 61L264.5 64L259.6 118L256.2 142L253.3 157L250.3 169L246.8 181L242.3 193L238.3 202L233.4 211L228 219.2L222 226.7L216 232.8L207 239.9L198 245.2L189 249.1L180 251.9L171 253.8L162 254.9L150 255.4L138 254.8L126 253.1"/>
  <path class="s1" d="M120 274L108 272.3L96 269.3L87 265.9L78 260.4L72 255.1L66 247.8L60 238L55.8 229L52.6 220L50 211L47.5 199L45.5 187L43 163L39 98.7L36 76.7L33.5 64L33.2 58L36.4 55L51 53.8L183 53.2L255 53.7L265.5 55L268.5 58L268.6 67L266 115L262.9 154L259.4 181L256.6 196L253.7 208L250.9 217L247.5 226L243 235L237.3 244L232.4 250L226.2 256L219 261.4L213 264.8L204 268.6L195 271.3L186 273.1L174 274.7L162 275.5L147 275.7L132 275.2L120 274"/>
  <path class="axis" d="M30 52V292H270V52"/>
  <path class="s2" d="M30 52H262"/><path class="f2" d="M270 52l-10 -5v10z"/>
  <text x="150" y="40" text-anchor="middle">lid moves at speed 1</text>
  <text class="t2" x="150" y="314" text-anchor="middle">no-slip walls</text>
  <path class="axis dash" d="M150.0 54V292"/>
  <path class="grid" d="M350 292H690"/>
  <text class="t2" x="343" y="296" text-anchor="end">0</text>
  <path class="grid" d="M350 232H690"/>
  <text class="t2" x="343" y="236" text-anchor="end">0.25</text>
  <path class="grid" d="M350 172H690"/>
  <text class="t2" x="343" y="176" text-anchor="end">0.5</text>
  <path class="grid" d="M350 112H690"/>
  <text class="t2" x="343" y="116" text-anchor="end">0.75</text>
  <path class="grid" d="M350 52H690"/>
  <text class="t2" x="343" y="56" text-anchor="end">1</text>
  <path class="grid" d="M350 52V292"/>
  <text class="t2" x="350" y="309" text-anchor="middle">−0.4</text>
  <path class="grid" d="M447.1 52V292"/>
  <text class="t2" x="447.1" y="309" text-anchor="middle">0</text>
  <path class="grid" d="M544.3 52V292"/>
  <text class="t2" x="544.3" y="309" text-anchor="middle">0.4</text>
  <path class="grid" d="M641.4 52V292"/>
  <text class="t2" x="641.4" y="309" text-anchor="middle">0.8</text>
  <path class="axis" d="M350 52V292H690"/>
  <text class="t2" x="520" y="328" text-anchor="middle">horizontal velocity u on the dashed line</text>
  <text class="t2" x="350" y="42">height y</text>
  <path class="s1" d="M447.1 292L441.1 283L434.2 271L411.8 226L406.2 214L402.6 205L399.7 196L398.4 190L397.6 181L398 175L399.3 169L401.4 163L404.5 157L408.4 151L413.3 145L418.9 139L428.8 130L440.2 121L453.2 112L463 106L474 100L486.8 94L502.3 88L511.3 85L532.5 79L545.1 76L574.4 70L609.4 64L690 52"/>
  <circle class="f2" cx="438.1" cy="278.9" r="3.5"/>
  <circle class="f2" cx="437" cy="277" r="3.5"/>
  <circle class="f2" cx="435.5" cy="275.1" r="3.5"/>
  <circle class="f2" cx="431.5" cy="267.6" r="3.5"/>
  <circle class="f2" cx="422.5" cy="250.7" r="3.5"/>
  <circle class="f2" cx="409.1" cy="224.5" r="3.5"/>
  <circle class="f2" cx="395.9" cy="183.3" r="3.5"/>
  <circle class="f2" cx="397.2" cy="172" r="3.5"/>
  <circle class="f2" cx="414" cy="143.9" r="3.5"/>
  <circle class="f2" cx="447.9" cy="115.7" r="3.5"/>
  <circle class="f2" cx="503.4" cy="87.6" r="3.5"/>
  <circle class="f2" cx="614" cy="63.3" r="3.5"/>
  <circle class="f2" cx="626.2" cy="61.4" r="3.5"/>
  <circle class="f2" cx="638.7" cy="59.5" r="3.5"/>
  <circle class="f2" cx="651.4" cy="57.6" r="3.5"/>
  <text x="520" y="172" text-anchor="start">line: this solver, 81 × 81</text>
  <circle class="f2" cx="523" cy="192" r="3.5"/>
  <text x="534" y="196" text-anchor="start">Ghia et al. (1982)</text>
</svg>
<figcaption>Output of the listing above on an 81 × 81 grid at Re = 100. Left: streamlines circle one vortex centred above the middle and towards the downstream wall. Right: the centreline velocity against the published reference points. The two agree within 0.01 everywhere; at the minimum the solver gives −0.204 and the reference −0.211.</figcaption>
</figure>

At Re = 100 the flow settles into a single primary vortex. The standard reference data are those of Ghia, Ghia and Shin (1982), whose minimum horizontal velocity on the vertical centreline is $u_{\min} \approx -0.211$. This solver gives $-0.193$ on a $41 \times 41$ grid and $-0.204$ on $81 \times 81$. The error falls from 0.018 to 0.007, a factor of 2.6 where a clean second-order scheme would give 4: a reminder that boundary treatment (here the pressure condition and the lid corners) can cost accuracy that the interior stencil promises.

The collocated arrangement with central differences is simple but allows a checkerboard pressure mode that the discrete Laplacian cannot see. Production codes avoid it either with a **staggered (MAC) grid**, which stores pressure at cell centres and velocity components on faces, or with **Rhie-Chow interpolation** of face velocities on collocated unstructured meshes.

### Finite volumes and pressure-velocity algorithms

Most general-purpose CFD codes use the **finite volume method**. The domain is divided into control volumes, and the integral form of each conservation law is applied to every cell: the rate of change of a cell average equals the sum of fluxes through its faces. Because the flux leaving one cell enters its neighbour, mass, momentum, and energy are conserved exactly at the discrete level, which is essential for flows with shocks.

The main design choice is how face fluxes are reconstructed from cell averages:

- **Upwind** schemes take the value from the upstream cell. First-order upwind is stable but strongly diffusive.
- **Central** and linear schemes are second order but oscillate near steep gradients.
- **TVD and limited schemes** (van Leer, MUSCL with limiters) blend the two, reverting to first order only where the solution is steep. For compressible flows with shocks, **Godunov-type** schemes with approximate Riemann solvers (Roe, HLLC) and **WENO** reconstructions are standard.

<figure class="fig">
<svg viewBox="0 0 720 265" role="img" aria-label="A square pulse and a smooth hump after two trips around a periodic domain with three flux schemes">
  <path class="grid" d="M500 83.1H710"/>
  <path class="grid" d="M500 132H710"/>
  <path class="grid" d="M500 180.9H710"/>
  <path class="grid" d="M270 83.1H480"/>
  <path class="grid" d="M270 132H480"/>
  <path class="grid" d="M270 180.9H480"/>
  <path class="grid" d="M40 180.9H250"/>
  <text class="t2" x="33" y="184.9" text-anchor="end">0</text>
  <path class="grid" d="M40 132H250"/>
  <text class="t2" x="33" y="136" text-anchor="end">0.5</text>
  <path class="grid" d="M40 83.1H250"/>
  <text class="t2" x="33" y="87.1" text-anchor="end">1</text>
  <path class="grid" d="M40 44V220"/>
  <text class="t2" x="40" y="237" text-anchor="middle">0</text>
  <path class="grid" d="M145 44V220"/>
  <text class="t2" x="145" y="237" text-anchor="middle">0.5</text>
  <path class="grid" d="M250 44V220"/>
  <text class="t2" x="250" y="237" text-anchor="middle">1</text>
  <path class="axis" d="M40 44V220H250"/>
  <text class="t2" x="145" y="256" text-anchor="middle">x</text>
  <path class="axis dash" d="M41 180.9L81 180.9L83 83.1L123 83.1L125.1 180.9L164.9 180.9L167.1 180.6L169.2 178.5L171.2 174.3L173.3 168.3L175.5 160.7L179.7 142.2L185.9 112.1L188 103.3L190.2 95.7L192.2 89.7L194.3 85.5L196.4 83.4L198.6 83.4L200.7 85.5L202.8 89.7L204.8 95.7L207 103.3L209.1 112.1L215.3 142.2L219.5 160.7L221.7 168.3L223.8 174.3L225.8 178.5L228 180.6L230.1 180.9L248.9 180.9"/>
  <path class="s1" d="M41 174.2L45.2 174.2L47.4 173.9L51.5 172.3L55.8 169.8L60 166.1L64.2 161.5L68.3 155.9L72.5 149.6L85.2 129.3L89.3 123.4L91.4 120.9L95.7 117L97.8 115.6L99.8 114.7L101.9 114.2L104 114.2L106.2 114.6L108.2 115.6L110.4 116.9L114.5 120.8L116.6 123.3L120.9 129L131.3 145.2L137.7 153.9L141.8 158.4L143.9 160.1L146.1 161.6L148.2 162.6L150.2 163.3L152.4 163.6L154.4 163.5L156.6 163L158.6 162.2L160.8 161.1L162.8 159.6L167.1 155.9L171.2 151.5L181.8 139.2L185.9 135.1L190.2 131.9L192.2 130.8L194.3 130.1L196.4 129.7L198.6 129.7L200.7 130.1L202.8 130.9L204.8 132L207 133.5L211.1 137.3L215.3 142L230.1 160.3L236.4 166.7L240.5 170L242.7 171.3L246.8 173.2L248.9 173.8"/>
  <text class="th" x="145" y="26" text-anchor="middle">first-order upwind</text>
  <path class="grid" d="M270 44V220"/>
  <text class="t2" x="270" y="237" text-anchor="middle">0</text>
  <path class="grid" d="M375 44V220"/>
  <text class="t2" x="375" y="237" text-anchor="middle">0.5</text>
  <path class="grid" d="M480 44V220"/>
  <text class="t2" x="480" y="237" text-anchor="middle">1</text>
  <path class="axis" d="M270 44V220H480"/>
  <text class="t2" x="375" y="256" text-anchor="middle">x</text>
  <path class="axis dash" d="M271.1 180.9L310.9 180.9L313.1 83.1L352.9 83.1L355.1 180.9L394.9 180.9L397.1 180.6L399.1 178.5L401.2 174.3L403.4 168.3L405.5 160.7L409.6 142.2L415.9 112.1L418 103.3L420.1 95.7L422.2 89.7L424.4 85.5L426.4 83.4L428.6 83.4L430.6 85.5L432.8 89.7L434.9 95.7L437 103.3L439.1 112.1L445.4 142.2L449.5 160.7L451.6 168.3L453.8 174.3L455.9 178.5L458 180.6L460.1 180.9L478.9 180.9"/>
  <path class="s1" d="M271.1 176.5L273.1 172.9L275.2 170.5L277.4 170.1L279.4 172.1L281.6 176.6L283.6 183.1L287.9 198.2L289.9 203.9L292.1 206.5L294.1 204.9L296.2 198.8L298.4 188.6L304.6 147.9L306.8 136.3L308.9 127.6L310.9 121.6L313.1 117.6L317.2 110.9L319.4 106.1L321.4 99.6L327.8 74.5L329.9 67.5L331.9 62.9L334.1 61.3L336.1 63.1L338.2 68.2L340.4 76.1L342.4 86.1L350.9 133L355.1 152.2L357.1 159.5L359.2 165.3L361.4 169.5L363.4 172.4L365.6 174.2L367.6 175.3L373.9 177.5L376.1 178.7L378.1 180.2L384.4 186.5L386.6 188.2L388.6 189.3L390.8 189.3L392.9 188.1L394.9 185.6L397.1 181.5L399.1 176L401.2 169.1L403.4 161L413.9 111.8L418 95.1L420.1 89L422.2 85L424.4 83.3L426.4 84.2L428.6 87.5L430.6 92.9L434.9 107.4L447.4 156L449.5 162.6L451.6 167.6L453.8 170.9L455.9 172.5L460.1 173.6L462.1 174.5L464.2 176.4L470.5 184.9L472.6 186.3L474.8 185.9L476.9 183.8L478.9 180.4"/>
  <text class="th" x="375" y="26" text-anchor="middle">Lax–Wendroff, second order</text>
  <path class="grid" d="M500 44V220"/>
  <text class="t2" x="500" y="237" text-anchor="middle">0</text>
  <path class="grid" d="M605 44V220"/>
  <text class="t2" x="605" y="237" text-anchor="middle">0.5</text>
  <path class="grid" d="M710 44V220"/>
  <text class="t2" x="710" y="237" text-anchor="middle">1</text>
  <path class="axis" d="M500 44V220H710"/>
  <text class="t2" x="605" y="256" text-anchor="middle">x</text>
  <path class="axis dash" d="M501.1 180.9L541 180.9L543 83.1L583 83.1L585 180.9L625 180.9L627 180.6L629.1 178.5L631.2 174.3L633.4 168.3L635.5 160.7L639.6 142.2L646 112.1L648 103.3L650.1 95.7L652.2 89.7L654.4 85.5L656.5 83.4L658.5 83.4L660.6 85.5L662.8 89.7L664.9 95.7L667 103.3L669 112.1L675.4 142.2L679.5 160.7L681.6 168.3L683.8 174.3L685.9 178.5L688 180.6L690 180.9L709 180.9"/>
  <path class="s1" d="M501.1 180.9L520 180.9L526.2 180.5L528.4 180L530.5 178.9L532.5 176.7L534.6 172.4L536.8 165.1L538.9 154.1L545.1 109.9L547.2 98.8L549.4 91.5L551.5 87.2L553.5 85L555.6 83.9L557.8 83.5L562 83.3L568.2 83.5L570.4 83.9L572.5 85L574.5 87.2L576.6 91.5L578.8 98.8L580.9 109.9L587.1 154.1L589.2 165.1L591.4 172.4L593.5 176.7L595.5 179L597.6 180L601.9 180.7L618.6 180.8L622.9 180.3L625 179.6L627 178.4L629.1 176.4L631.2 173.1L633.4 168.3L635.5 161.5L637.5 152.8L639.6 142.3L646 108.8L648 100.7L650.1 95.3L652.2 92.5L654.4 91.3L658.5 91.1L660.6 91.3L662.8 92.5L664.9 95.3L667 100.7L669 108.8L671.1 119.2L677.5 152.8L679.5 161.5L681.6 168.3L683.8 173.1L685.9 176.4L688 178.4L690 179.6L692.1 180.3L696.4 180.8L709 180.9"/>
  <text class="th" x="605" y="26" text-anchor="middle">van Leer limiter</text>
</svg>
<figcaption>A square pulse and a smooth hump carried twice around a periodic domain of 100 cells (Courant number 0.5; dashed is exact). Upwind smears both. The second-order scheme keeps the hump but rings beside the jumps, giving values below 0 and above 1, which for a density or a concentration is nonsense. The limiter switches between the two, cell by cell. All three conserve the total to round-off.</figcaption>
</figure>

For incompressible and low-Mach flows, finite-volume codes use iterative pressure-velocity coupling algorithms rather than a single projection:

| Algorithm | Approach | Typical use |
|---|---|---|
| SIMPLE / SIMPLEC | Iterate momentum and pressure-correction equations with under-relaxation | Steady-state RANS |
| PISO | Several pressure corrections per time step, no under-relaxation | Transient flow with small time steps |
| PIMPLE | PISO within SIMPLE-style outer iterations | Transient flow with large time steps (common in OpenFOAM) |
| Fractional step | Projection as above | LES and DNS on structured grids |

### Turbulence modelling

Resolving every eddy is affordable only at modest Reynolds numbers, so most engineering CFD models some or all of the turbulence.

<figure class="fig">
<svg viewBox="0 0 720 386" role="img" aria-label="Turbulent energy spectrum with the range of scales resolved by DNS, LES and RANS">
  <path class="grid" d="M60 228.4H690"/>
  <text class="t2" x="53" y="232.4" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M60 185.2H690"/>
  <text class="t2" x="53" y="189.2" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M60 142H690"/>
  <text class="t2" x="53" y="146" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M60 98.8H690"/>
  <text class="t2" x="53" y="102.8" text-anchor="end">10⁻²</text>
  <path class="grid" d="M60 55.6H690"/>
  <text class="t2" x="53" y="59.6" text-anchor="end">1</text>
  <path class="grid" d="M145.1 34V250"/>
  <text class="t2" x="145.1" y="267" text-anchor="middle">1</text>
  <path class="grid" d="M266.8 34V250"/>
  <text class="t2" x="266.8" y="267" text-anchor="middle">10</text>
  <path class="grid" d="M388.5 34V250"/>
  <text class="t2" x="388.5" y="267" text-anchor="middle">100</text>
  <path class="grid" d="M510.2 34V250"/>
  <text class="t2" x="510.2" y="267" text-anchor="middle">10³</text>
  <path class="grid" d="M631.9 34V250"/>
  <text class="t2" x="631.9" y="267" text-anchor="middle">10⁴</text>
  <path class="axis" d="M60 34V250H690"/>
  <text class="t2" x="375" y="286" text-anchor="middle">wavenumber × size of the largest eddies</text>
  <text class="t2" x="60" y="24">kinetic energy per wavenumber (relative)</text>
  <path class="s1" d="M59.9 92L106.8 75.9L137.2 66.3L161.3 60.1L171.5 58.1L181.6 56.7L191.8 55.8L200.7 55.6L210.8 55.9L221 56.8L232.4 58.4L243.8 60.6L271.7 67.2L335.1 85.1L529.2 142.5L559.6 152.2L569.8 155.9L578.6 159.8L591.3 166.5L602.7 174.2L614.1 183.7L624.3 193.7L634.4 205.4L644.6 219.2L653.5 233.1L662.3 249.1"/>
  <text x="460.6" y="96" text-anchor="start">−5/3 slope: energy passed</text>
  <text x="460.6" y="113" text-anchor="start">down without loss</text>
  <text x="154.7" y="47.6" text-anchor="middle">energy fed in</text>
  <text class="t2" x="604.9" y="220.4" text-anchor="middle">viscosity</text>
  <text class="t2" x="604.9" y="236.4" text-anchor="middle">dissipates</text>
  <text class="th" x="52" y="319" text-anchor="end">DNS</text>
  <rect class="w1" x="60" y="306" width="618.2" height="18"/>
  <text x="68" y="319.5" text-anchor="start">every scale resolved</text>
  <text class="th" x="52" y="345" text-anchor="end">LES</text>
  <rect class="w2" x="60" y="332" width="273.8" height="18"/>
  <text x="68" y="345.5" text-anchor="start">resolved</text>
  <text x="341.84" y="345.5" text-anchor="start">subgrid model</text>
  <text class="th" x="52" y="371" text-anchor="end">RANS</text>
  <text x="64" y="371.5" text-anchor="start">only the mean flow is computed; the whole spectrum is modelled</text>
</svg>
<figcaption>A model energy spectrum (Pope’s form, largest eddies 10⁴ times the Kolmogorov length). The LES bar ends where 80% of the kinetic energy is resolved, a common target. The remaining decades hold little energy but nearly all of the grid points that DNS has to pay for.</figcaption>
</figure>

| Approach | What is resolved | What is modelled | Relative cost | Typical use |
|---|---|---|---|---|
| **DNS** | All scales down to the Kolmogorov length | Nothing | Grid points $\sim \mathrm{Re}^{9/4}$ | Fundamental research, model calibration |
| **LES** | Large, energy-carrying eddies | Subgrid scales (Smagorinsky, dynamic, WALE) | High | Combustion, acoustics, separated flows |
| **Hybrid RANS-LES** (DES, DDES) | Separated regions as LES | Attached boundary layers as RANS | Medium-high | Aerospace, bluff bodies |
| **RANS** | Mean flow only | All turbulent fluctuations ($k$-$\varepsilon$, $k$-$\omega$ SST, Spalart-Allmaras) | Low | Industrial design, steady flows |

RANS models average the equations in time, producing the unclosed **Reynolds stress** tensor $-\overline{u_i' u_j'}$. Eddy-viscosity models close it with the Boussinesq hypothesis, $-\overline{u_i'u_j'} = \nu_t\left(\partial_j \bar{u}_i + \partial_i \bar{u}_j\right) - \tfrac{2}{3}k\,\delta_{ij}$, and solve transport equations for the turbulence quantities that set $\nu_t$. RANS remains the industrial workhorse, but it is least reliable exactly where engineers most need it: separation, strong curvature, and transition. Wall-modelled LES is the usual step up for such cases.

## The lattice Boltzmann method

The **lattice Boltzmann method (LBM)** does not discretize the Navier-Stokes equations at all. It evolves **particle distribution functions** $f_i(\mathbf{x}, t)$, the density of fictitious particles moving with one of a small set of velocities $\mathbf{c}_i$, on a regular lattice. Fluid behaviour emerges from collisions that conserve mass and momentum. In two dimensions the standard lattice is **D2Q9**: one rest velocity, four along the axes, four diagonal. The [Fluid Mechanics](../fluid-mechanics.html) page runs this method live for flow past an obstacle.

<figure class="fig">
<svg viewBox="0 0 720 288" role="img" aria-label="The nine velocities of the D2Q9 lattice, the streaming step, and bounce-back at a solid wall">
  <defs><marker id="lbm-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="110" y="22" text-anchor="middle">velocity set</text>
  <path class="grid" d="M38 68h144v144h-144zM110 68v144M38 140h144"/>
  <text x="120" y="176" text-anchor="middle">0</text>
  <path class="s1" marker-end="url(#lbm-head)" d="M110 140L179 140"/>
  <text x="195" y="144" text-anchor="middle">1</text>
  <path class="s1" marker-end="url(#lbm-head)" d="M110 140L110 71"/>
  <text x="110" y="59" text-anchor="middle">2</text>
  <path class="s1" marker-end="url(#lbm-head)" d="M110 140L41 140"/>
  <text x="25" y="144" text-anchor="middle">3</text>
  <path class="s1" marker-end="url(#lbm-head)" d="M110 140L110 209"/>
  <text x="110" y="229" text-anchor="middle">4</text>
  <path class="s2" marker-end="url(#lbm-head)" d="M110 140L179 71"/>
  <text x="195" y="59" text-anchor="middle">5</text>
  <path class="s2" marker-end="url(#lbm-head)" d="M110 140L41 71"/>
  <text x="25" y="59" text-anchor="middle">6</text>
  <path class="s2" marker-end="url(#lbm-head)" d="M110 140L41 209"/>
  <text x="25" y="229" text-anchor="middle">7</text>
  <path class="s2" marker-end="url(#lbm-head)" d="M110 140L179 209"/>
  <text x="195" y="229" text-anchor="middle">8</text>
  <circle class="f3" cx="110" cy="140" r="6"/>
  <text class="t2" x="110" y="256" text-anchor="middle">weights: 0: 4/9</text>
  <text class="t2" x="110" y="274" text-anchor="middle">1–4: 1/9, 5–8: 1/36</text>
  <text class="th" x="355" y="22" text-anchor="middle">collide, then stream</text>
  <path class="grid" d="M265 60h180v160h-180zM325 60v160M385 60v160M265 113h180M265 167h180"/>
  <circle class="head" cx="415" cy="140" r="3"/>
  <path class="s1" marker-end="url(#lbm-head)" d="M415 140l24 0"/>
  <circle class="head" cx="355" cy="86.7" r="3"/>
  <path class="s1" marker-end="url(#lbm-head)" d="M355 86.7l0 -21"/>
  <circle class="head" cx="295" cy="140" r="3"/>
  <path class="s1" marker-end="url(#lbm-head)" d="M295 140l-24 0"/>
  <circle class="head" cx="355" cy="193.3" r="3"/>
  <path class="s1" marker-end="url(#lbm-head)" d="M355 193.3l0 21"/>
  <circle class="head" cx="415" cy="86.7" r="3"/>
  <path class="s2" marker-end="url(#lbm-head)" d="M415 86.7l24 -21"/>
  <circle class="head" cx="295" cy="86.7" r="3"/>
  <path class="s2" marker-end="url(#lbm-head)" d="M295 86.7l-24 -21"/>
  <circle class="head" cx="295" cy="193.3" r="3"/>
  <path class="s2" marker-end="url(#lbm-head)" d="M295 193.3l-24 21"/>
  <circle class="head" cx="415" cy="193.3" r="3"/>
  <path class="s2" marker-end="url(#lbm-head)" d="M415 193.3l24 21"/>
  <circle class="f3" cx="355" cy="140" r="6"/>
  <text class="t2" x="355" y="256" text-anchor="middle">each population moves one</text>
  <text class="t2" x="355" y="274" text-anchor="middle">site to its own neighbour</text>
  <text class="th" x="600" y="22" text-anchor="middle">bounce-back at a wall</text>
  <rect class="hot" x="505" y="190" width="190" height="34"/>
  <text x="600" y="212" text-anchor="middle">solid</text>
  <path class="grid" d="M505 80H695M505 163H695M530 60V190M600 60V190M670 60V190"/>
  <circle class="f3" cx="600" cy="136" r="6"/>
  <path class="s2" marker-end="url(#lbm-head)" d="M606 141L648 188"/><path class="s1 dash" marker-end="url(#lbm-head)" d="M636 187L598 145"/>
  <text x="656" y="160" text-anchor="start">8 out</text>
  <text x="596" y="176" text-anchor="end">6 back</text>
  <text class="t2" x="600" y="256" text-anchor="middle">no-slip wall lies halfway</text>
  <text class="t2" x="600" y="274" text-anchor="middle">between nodes</text>
</svg>
<figcaption>The D2Q9 lattice, numbered as in the code below. After collision at each node, every population moves one site along its own velocity. A population heading into a solid returns to its node with its direction reversed, and that single rule is enough to impose a no-slip wall on any shape.</figcaption>
</figure>

Each time step has two stages. **Collision** relaxes the distributions at each node towards a local equilibrium (the Bhatnagar-Gross-Krook, or BGK, operator); **streaming** moves each $f_i$ one lattice site along $\mathbf{c}_i$:

$$
f_i(\mathbf{x} + \mathbf{c}_i \Delta t,\; t + \Delta t) = f_i(\mathbf{x}, t) - \frac{1}{\tau}\left[ f_i(\mathbf{x}, t) - f_i^{\mathrm{eq}}(\mathbf{x}, t) \right]
$$

The equilibrium is a second-order expansion of the Maxwell-Boltzmann distribution, with lattice sound speed $c_s^2 = 1/3$ in lattice units:

$$
f_i^{\mathrm{eq}} = w_i\,\rho \left[ 1 + \frac{\mathbf{c}_i \cdot \mathbf{u}}{c_s^2} + \frac{(\mathbf{c}_i \cdot \mathbf{u})^2}{2 c_s^4} - \frac{\mathbf{u} \cdot \mathbf{u}}{2 c_s^2} \right]
$$

Density and momentum are moments of the distributions, $\rho = \sum_i f_i$ and $\rho\mathbf{u} = \sum_i f_i \mathbf{c}_i$. A Chapman-Enskog expansion shows that, for small Mach number, these moments obey the Navier-Stokes equations with kinematic viscosity

$$
\nu = c_s^2 \left( \tau - \tfrac{1}{2} \right) \Delta t
$$

so $\tau$ must exceed $1/2$, and small viscosities (high Re) push $\tau$ towards the stability limit. The method is weakly compressible: incompressible behaviour requires the lattice Mach number $|\mathbf{u}|/c_s$ to stay well below 1, typically $|\mathbf{u}| \lesssim 0.1$ in lattice units.

Collision is purely local and streaming touches only nearest neighbours, so LBM parallelizes almost perfectly and runs close to memory-bandwidth limits on GPUs. Complex boundaries are handled by **bounce-back**: a population that would stream into a solid node is reflected back along its incoming direction, which places a no-slip wall halfway between lattice nodes. A moving wall adds a momentum correction proportional to $w_i \rho\, \mathbf{c}_i \cdot \mathbf{u}_{\mathrm{wall}}$.

```python
import numpy as np

# D2Q9 lattice: velocities, weights, and the index of the opposite direction
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4/9] + [1/9] * 4 + [1/36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])

def equilibrium(rho, ux, uy):
    cu = C[:, 0, None, None] * ux + C[:, 1, None, None] * uy
    return W[:, None, None] * rho * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * (ux**2 + uy**2))

def lbm_cavity(n=64, re=100.0, u_lid=0.1, n_steps=20000):
    """Lid-driven cavity: BGK collisions, half-way bounce-back walls.
    Arrays are indexed f[i, y, x]; the row y = n - 1 is the moving lid."""
    nu = u_lid * n / re                      # lattice viscosity from Re = U L / nu
    tau = 3 * nu + 0.5                       # nu = c_s^2 (tau - 1/2), c_s^2 = 1/3
    f = equilibrium(np.ones((n, n)), np.zeros((n, n)), np.zeros((n, n)))

    for _ in range(n_steps):
        rho = f.sum(axis=0)
        ux = (f * C[:, 0, None, None]).sum(axis=0) / rho
        uy = (f * C[:, 1, None, None]).sum(axis=0) / rho

        f_post = f - (f - equilibrium(rho, ux, uy)) / tau          # collide
        for i, (cx, cy) in enumerate(C):                           # stream
            f[i] = np.roll(f_post[i], shift=(cy, cx), axis=(0, 1))

        # np.roll wraps populations around the domain edges; those entries are
        # exactly the ones that came "from a wall", so overwrite them by bounce-back.
        for i, (cx, cy) in enumerate(C):
            if cx == 1:  f[i][:, 0] = f_post[OPP[i]][:, 0]         # left wall
            if cx == -1: f[i][:, -1] = f_post[OPP[i]][:, -1]       # right wall
            if cy == 1:  f[i][0, :] = f_post[OPP[i]][0, :]         # bottom wall
            if cy == -1:                                           # moving lid
                f[i][-1, :] = f_post[OPP[i]][-1, :] + 6 * W[i] * rho[-1, :] * cx * u_lid
    return rho, ux / u_lid, uy / u_lid

rho, ux, uy = lbm_cavity()
print("min u/U on the vertical centreline:", ux[:, ux.shape[1] // 2].min())  # -0.2104
```

On a $64 \times 64$ lattice this gives $u_{\min}/U = -0.2104$, within 0.3% of the Ghia et al. value and closer than the projection solver above gets on a finer grid. Two unrelated methods agreeing with a third source is strong evidence that all three are right. The single-relaxation-time BGK operator becomes unstable at high Re; production codes use **multiple-relaxation-time (MRT)**, cumulant, or regularized collision operators.

## CFD software

| Code | Method | Notes |
|---|---|---|
| [OpenFOAM](https://www.openfoam.com/) | Finite volume, unstructured | Two open-source lines: ESI-OpenCFD (twice-yearly vYYMM releases, v2612 in December 2026) and the OpenFOAM Foundation (OpenFOAM 14, July 2026); large solver library |
| [SU2](https://su2code.github.io/) | Finite volume / FEM | Compressible aerodynamics, adjoint-based shape optimization |
| [NekRS](https://github.com/Nek5000/nekRS) | Spectral element | GPU-native successor to Nek5000 for DNS and LES |
| [Basilisk](https://basilisk.fr/) | Finite volume, adaptive quadtree/octree | Multiphase flow, surface tension, geophysical flows |
| [waLBerla](https://www.walberla.net/), [Palabos](https://palabos.unige.ch/), [OpenLB](https://www.openlb.net/) | Lattice Boltzmann | Massively parallel, GPU support |
| [JAX-Fluids](https://github.com/tumaer/JAXFLUIDS) | Finite volume, differentiable | End-to-end differentiable compressible solver in JAX |
| ANSYS Fluent, Siemens STAR-CCM+ | Finite volume | Commercial industrial standards, with GPU solvers |

Machine-learned surrogates (neural operators and graph networks trained on solver output) can predict flow fields much faster than the solvers that generated their training data, but they do not yet replace solvers for design-critical work; see [Machine Learning for Physics](ml-for-physics.html#fourier-neural-operator-fno).

## See also

- [Fluid Mechanics](../fluid-mechanics.html): the physics behind the equations solved here, with a live lattice Boltzmann flow.
- [High-Performance Computing](hpc-and-ml.html): domain decomposition, Krylov solvers and multigrid for the systems assembled here.
- [Tools & Practices](tools-and-practices.html): verification, data formats and visualization.
- [Machine Learning for Physics](ml-for-physics.html): physics-informed networks and neural-operator surrogates for PDEs.
