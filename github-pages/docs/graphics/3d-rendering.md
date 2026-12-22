---
layout: docs
title: 3D Graphics & Rendering
description: "How a real-time renderer turns a scene into an image: transforms, visibility, lighting, shadows, anti-aliasing, and the GPU underneath."
permalink: /docs/graphics/3d-rendering.html
---

A renderer answers two questions for every pixel: *which surface is visible here?* and *what color does that surface send toward the camera?* Every technique on this page solves one of those questions, or solves one of them faster. The programs that run on the GPU, and the material code, have their own page: [Shader Programming](shaders.html).

Real-time rendering works to a fixed **frame budget**. The CPU and GPU usually run in parallel on successive frames, and each has to finish its share within that time, so every feature is weighed against its cost in milliseconds:

| Target | Frame time | Typical context |
|--------|-----------:|-----------------|
| 30 FPS | 33.3 ms | Console "quality" modes, cinematic games |
| 60 FPS | 16.7 ms | Standard target for action games |
| 90 FPS | 11.1 ms | Minimum comfortable rate for most VR headsets |
| 120 FPS | 8.3 ms | High-refresh displays, competitive games, "performance" modes |
| 144+ FPS | 6.9 ms or less | Esports titles |

The CPU and GPU run as a pipeline, usually one or two frames apart. A frame is limited by whichever side is slower, so the first step in optimizing is to find out which side is the bottleneck (see [GPU Optimization](../optimization/gpu-optimization.html)).

## The Rendering Pipeline

### Classic Graphics Pipeline

The graphics pipeline is a fixed sequence of stages. Some stages are **programmable** (shaders written by the application) and some are **fixed-function** (configured through state, but implemented in dedicated hardware).

```mermaid
flowchart TD
    A["Application (CPU)<br/>visibility, sorting, draw calls"] --> IA["Input Assembly<br/>fetch vertices and indices"]
    IA --> VS["Vertex Shader<br/>object space to clip space"]
    VS --> T["Tessellation (optional)<br/>hull / tessellator / domain"]
    T --> GS["Geometry Shader (optional)"]
    GS --> CL["Clipping, perspective divide,<br/>viewport transform, face culling"]
    CL --> R["Rasterization<br/>triangles to fragments"]
    R --> EZ["Early depth / stencil test"]
    EZ --> FS["Fragment / Pixel Shader<br/>material and lighting"]
    FS --> OM["Output Merger<br/>late depth test, blending"]
    OM --> FB["Render targets / framebuffer"]
```

- The **application stage** runs on the CPU. The engine decides what to draw, culls coarsely, builds command buffers, and submits them.
- The **vertex shader** runs once per vertex and must output a homogeneous clip-space position.
- **Tessellation** and **geometry shaders** are optional, and modern engines rarely use them. Mesh shaders (below) replace both.
- The **rasterizer** finds which pixel samples each triangle covers, and interpolates the vertex outputs to each sample with perspective correction.
- **Early-Z** rejects occluded fragments before they are shaded. A shader that writes depth or uses `discard` can turn it off, which makes the depth test run after shading instead.
- The **output merger** runs the final depth and stencil tests and blends the result into the render target.

### Mesh-Shader Pipeline

GPUs since NVIDIA Turing, AMD RDNA 2, and Intel Arc, plus Apple silicon, support a second geometry front end. It replaces input assembly, vertex, tessellation, and geometry shading with two compute-like stages. The API exposure is Direct3D 12 Shader Model 6.5, Vulkan `VK_EXT_mesh_shader`, and Metal 3 mesh shaders.

```mermaid
flowchart LR
    subgraph Classic["Classic front end"]
      direction TB
      a1["Input Assembly"] --> a2["Vertex Shader"] --> a3["Tessellation / Geometry"]
    end
    subgraph Mesh["Mesh-shader front end"]
      direction TB
      b1["Task / Amplification Shader<br/>cull meshlets, choose LOD"] --> b2["Mesh Shader<br/>emit up to ~256 vertices / primitives<br/>per workgroup (meshlet)"]
    end
    a3 --> R["Rasterizer and the rest of the pipeline"]
    b2 --> R
```

Geometry is pre-split into **meshlets**, which are small clusters of about 64–128 vertices and 64–256 triangles. A task shader can cull an entire meshlet against the frustum, occlusion data, or normal cones before any vertex work runs. This is the basis of *GPU-driven rendering*, in which the GPU, not the CPU, decides what gets drawn.

## Coordinate Spaces and Transforms

Perspective is one division. A point twice as far from the camera lands half as far from the centre of the image, so projecting means dividing $x$ and $y$ by distance. A matrix cannot divide, so the projection matrix instead copies the distance into a fourth coordinate, $w$, and fixed-function hardware divides by it later. The rest of this section is bookkeeping around that idea.

A vertex passes through a chain of coordinate spaces on its way to the screen:

```mermaid
flowchart LR
    O["Object space"] -- "Model matrix M" --> W["World space"]
    W -- "View matrix V" --> Vw["View / camera space"]
    Vw -- "Projection matrix P" --> C["Clip space<br/>(homogeneous)"]
    C -- "divide by w" --> N["NDC"]
    N -- "viewport transform" --> S["Window / screen space"]
```

| Space | Meaning | Reached by |
|-------|---------|-----------|
| Object (model) | Relative to the mesh's own origin | — |
| World | Shared scene coordinates | Model matrix |
| View (camera) | Camera at the origin, looking down one axis | View matrix (inverse of the camera's world transform) |
| Clip | 4D homogeneous coordinates in which the frustum becomes a box | Projection matrix |
| NDC | Normalized device coordinates: $x, y \in [-1, 1]$; $z \in [0, 1]$ (D3D, Vulkan, Metal, WebGPU) or $[-1, 1]$ (OpenGL default) | Perspective divide |
| Screen (window) | Pixel coordinates plus depth | Viewport transform |

The vertex shader computes the clip-space position, and the fixed-function hardware does the rest:

$$\mathbf{p}_{\text{clip}} = P \, V \, M \, \mathbf{p}_{\text{obj}}, \qquad \mathbf{p}_{\text{ndc}} = \left( \frac{x_c}{w_c}, \frac{y_c}{w_c}, \frac{z_c}{w_c} \right)$$

$$x_{\text{screen}} = \frac{x_{\text{ndc}} + 1}{2} \, W, \qquad y_{\text{screen}} = \frac{1 - y_{\text{ndc}}}{2} \, H$$

For a camera looking down $-z$ with vertical field of view $\theta$, aspect ratio $a$, and near and far planes $n$ and $f$, mapping depth to $[0, 1]$:

$$P = \begin{bmatrix} \dfrac{\cot(\theta/2)}{a} & 0 & 0 & 0 \\ 0 & \cot(\theta/2) & 0 & 0 \\ 0 & 0 & \dfrac{f}{n - f} & \dfrac{n f}{n - f} \\ 0 & 0 & -1 & 0 \end{bmatrix}$$

The last row is the copy: $w_c = -z_{\text{view}}$, the distance in front of the camera.

> **Worked example.** Take $\theta = 60°$, a 1920 × 1080 image, $n = 0.1$ m and $f = 1000$ m, and a point at $(1, 0.5, -5)$ in view space. With $\cot 30° = 1.732$, clip space is $(0.974, 0.866, 4.900, 5)$. Dividing by $w = 5$ gives NDC $(0.195, 0.173, 0.980)$, which is pixel $(1147, 447)$. Note the depth: 5 m into a 1000 m range, 98% of the depth values are already used up.

(The $y$ flip shown is for APIs whose window origin is at the top left. The exact convention depends on the API.)

{% include lab.html id="projection" title="Projection: from frustum to image" caption="Drag the left view to orbit. Tick the dolly zoom and move the camera: the blue cube keeps its size while the background swells or shrinks, because perspective depends only on camera position. Then switch the left view to NDC, where the frustum becomes a box and distant objects are squashed toward the far face." %}

Clipping happens in clip space, *before* the divide. A triangle that crosses the camera plane has vertices with $w \le 0$, and dividing those would fold geometry behind the viewer back into the image.

**Normals** transform differently from positions. Under non-uniform scaling a normal must be multiplied by the inverse-transpose of the upper-left 3×3 of the model matrix, $N_{\text{mat}} = \left(M_{3\times 3}^{-1}\right)^{T}$. Engines compute this once per object on the CPU rather than once per vertex.

<figure class="fig">
<svg viewBox="0 0 740 240" role="img" aria-label="A normal on a sphere, then on a stretched sphere transformed wrongly and correctly">
  <defs><marker id="nrm-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <ellipse class="w1" cx="110" cy="130" rx="70" ry="70"/>
  <text x="110" y="226" text-anchor="middle">Unit sphere, normal at 45°</text>
  <path class="edge dash" d="M198.4 119.4L120.6 41.6"/>
  <path class="s3" d="M159.5 80.5L200.5 39.5" marker-end="url(#nrm-a)"/>
  <ellipse class="w1" cx="355" cy="130" rx="112" ry="70"/>
  <text x="355" y="226" text-anchor="middle">Scaled 1.6× in x, normal × M</text>
  <path class="edge dash" d="M480.8 109.7L387.6 51.4"/>
  <path class="s8" d="M434.2 80.5L483.4 49.8" marker-end="url(#nrm-a)"/>
  <ellipse class="w1" cx="605" cy="130" rx="112" ry="70"/>
  <text x="605" y="226" text-anchor="middle">normal × inverse transpose of M</text>
  <path class="edge dash" d="M730.8 109.7L637.6 51.4"/>
  <path class="s3" d="M684.2 80.5L714.9 31.3" marker-end="url(#nrm-a)"/>
</svg>
<figcaption>Stretching a sphere by 1.6 along x. Multiplying the normal by the same matrix tilts it toward the stretch, leaving it 64° from the surface tangent (dashed) instead of 90°. The inverse transpose divides by the scale instead and keeps it perpendicular.</figcaption>
</figure>

**Depth precision.** A perspective projection stores a value that is linear in $1/z$, so most of the depth range is spent close to the near plane. Distant surfaces then **z-fight**, flickering where two surfaces have nearly equal depth. The standard fix is **reversed-Z**: map the near plane to depth 1 and the far plane to 0, and use a 32-bit floating-point depth buffer. Floating-point numbers are densest near 0, which offsets the $1/z$ distribution and gives nearly uniform precision. With reversed-Z an infinite far plane is also practical. Most current engines use it.

<figure class="fig">
<svg viewBox="0 0 720 335" role="img" aria-label="Log-log plot of depth step against distance for standard 24-bit and reversed floating-point depth buffers">
  <path class="grid" d="M70.0 40.0L550.0 40.0"/>
  <text class="t2" x="62" y="44" text-anchor="end">1 m</text>
  <path class="grid" d="M70.0 102.5L550.0 102.5"/>
  <text class="t2" x="62" y="106" text-anchor="end">1 cm</text>
  <path class="grid" d="M70.0 165.0L550.0 165.0"/>
  <text class="t2" x="62" y="169" text-anchor="end">0.1 mm</text>
  <path class="grid" d="M70.0 227.5L550.0 227.5"/>
  <text class="t2" x="62" y="232" text-anchor="end">1 µm</text>
  <path class="grid" d="M70.0 290.0L550.0 290.0"/>
  <text class="t2" x="62" y="294" text-anchor="end">10 nm</text>
  <path class="grid" d="M70.0 40.0L70.0 290.0"/>
  <text class="t2" x="70" y="308" text-anchor="middle">0.1 m</text>
  <path class="grid" d="M190.0 40.0L190.0 290.0"/>
  <text class="t2" x="190" y="308" text-anchor="middle">1 m</text>
  <path class="grid" d="M310.0 40.0L310.0 290.0"/>
  <text class="t2" x="310" y="308" text-anchor="middle">10 m</text>
  <path class="grid" d="M430.0 40.0L430.0 290.0"/>
  <text class="t2" x="430" y="308" text-anchor="middle">100 m</text>
  <path class="grid" d="M550.0 40.0L550.0 290.0"/>
  <text class="t2" x="550" y="308" text-anchor="middle">1 km</text>
  <path class="axis" d="M70 40V290H550"/>
  <text class="t2" x="310" y="328" text-anchor="middle">distance from the camera</text>
  <text class="t2" x="30" y="26">smallest depth step that can be stored</text>
  <path class="s2" d="M70.0 290.0L71.2 290.0L72.4 290.0L73.6 290.0L74.8 290.0L76.0 290.0L77.2 290.0L78.4 290.0L79.6 290.0L80.8 290.0L82.0 290.0L83.2 290.0L84.4 289.5L85.6 288.9L86.8 288.3L88.0 287.6L89.2 287.0L90.4 286.4L91.6 285.8L92.8 285.1L94.0 284.5L95.2 283.9L96.4 283.3L97.6 282.6L98.8 282.0L100.0 281.4L101.2 280.8L102.4 280.1L103.6 279.5L104.8 278.9L106.0 278.3L107.2 277.6L108.4 277.0L109.6 276.4L110.8 275.8L112.0 275.1L113.2 274.5L114.4 273.9L115.6 273.3L116.8 272.6L118.0 272.0L119.2 271.4L120.4 270.8L121.6 270.1L122.8 269.5L124.0 268.9L125.2 268.3L126.4 267.6L127.6 267.0L128.8 266.4L130.0 265.8L131.2 265.1L132.4 264.5L133.6 263.9L134.8 263.3L136.0 262.6L137.2 262.0L138.4 261.4L139.6 260.8L140.8 260.1L142.0 259.5L143.2 258.9L144.4 258.3L145.6 257.6L146.8 257.0L148.0 256.4L149.2 255.8L150.4 255.1L151.6 254.5L152.8 253.9L154.0 253.3L155.2 252.6L156.4 252.0L157.6 251.4L158.8 250.8L160.0 250.1L161.2 249.5L162.4 248.9L163.6 248.3L164.8 247.6L166.0 247.0L167.2 246.4L168.4 245.8L169.6 245.1L170.8 244.5L172.0 243.9L173.2 243.3L174.4 242.6L175.6 242.0L176.8 241.4L178.0 240.8L179.2 240.1L180.4 239.5L181.6 238.9L182.8 238.3L184.0 237.6L185.2 237.0L186.4 236.4L187.6 235.8L188.8 235.1L190.0 234.5L191.2 233.9L192.4 233.3L193.6 232.6L194.8 232.0L196.0 231.4L197.2 230.8L198.4 230.1L199.6 229.5L200.8 228.9L202.0 228.3L203.2 227.6L204.4 227.0L205.6 226.4L206.8 225.8L208.0 225.1L209.2 224.5L210.4 223.9L211.6 223.3L212.8 222.6L214.0 222.0L215.2 221.4L216.4 220.8L217.6 220.1L218.8 219.5L220.0 218.9L221.2 218.3L222.4 217.6L223.6 217.0L224.8 216.4L226.0 215.8L227.2 215.1L228.4 214.5L229.6 213.9L230.8 213.3L232.0 212.6L233.2 212.0L234.4 211.4L235.6 210.8L236.8 210.1L238.0 209.5L239.2 208.9L240.4 208.3L241.6 207.6L242.8 207.0L244.0 206.4L245.2 205.8L246.4 205.1L247.6 204.5L248.8 203.9L250.0 203.3L251.2 202.6L252.4 202.0L253.6 201.4L254.8 200.8L256.0 200.1L257.2 199.5L258.4 198.9L259.6 198.3L260.8 197.6L262.0 197.0L263.2 196.4L264.4 195.8L265.6 195.1L266.8 194.5L268.0 193.9L269.2 193.3L270.4 192.6L271.6 192.0L272.8 191.4L274.0 190.8L275.2 190.1L276.4 189.5L277.6 188.9L278.8 188.3L280.0 187.6L281.2 187.0L282.4 186.4L283.6 185.8L284.8 185.1L286.0 184.5L287.2 183.9L288.4 183.3L289.6 182.6L290.8 182.0L292.0 181.4L293.2 180.8L294.4 180.2L295.6 179.5L296.8 178.9L298.0 178.3L299.2 177.7L300.4 177.0L301.6 176.4L302.8 175.8L304.0 175.2L305.2 174.5L306.4 173.9L307.6 173.3L308.8 172.7L310.0 172.0L311.2 171.4L312.4 170.8L313.6 170.2L314.8 169.5L316.0 168.9L317.2 168.3L318.4 167.7L319.6 167.0L320.8 166.4L322.0 165.8L323.2 165.2L324.4 164.5L325.6 163.9L326.8 163.3L328.0 162.7L329.2 162.0L330.4 161.4L331.6 160.8L332.8 160.2L334.0 159.5L335.2 158.9L336.4 158.3L337.6 157.7L338.8 157.0L340.0 156.4L341.2 155.8L342.4 155.2L343.6 154.5L344.8 153.9L346.0 153.3L347.2 152.7L348.4 152.0L349.6 151.4L350.8 150.8L352.0 150.2L353.2 149.5L354.4 148.9L355.6 148.3L356.8 147.7L358.0 147.0L359.2 146.4L360.4 145.8L361.6 145.2L362.8 144.5L364.0 143.9L365.2 143.3L366.4 142.7L367.6 142.0L368.8 141.4L370.0 140.8L371.2 140.2L372.4 139.5L373.6 138.9L374.8 138.3L376.0 137.7L377.2 137.0L378.4 136.4L379.6 135.8L380.8 135.2L382.0 134.5L383.2 133.9L384.4 133.3L385.6 132.7L386.8 132.0L388.0 131.4L389.2 130.8L390.4 130.2L391.6 129.5L392.8 128.9L394.0 128.3L395.2 127.7L396.4 127.0L397.6 126.4L398.8 125.8L400.0 125.2L401.2 124.5L402.4 123.9L403.6 123.3L404.8 122.7L406.0 122.0L407.2 121.4L408.4 120.8L409.6 120.2L410.8 119.5L412.0 118.9L413.2 118.3L414.4 117.7L415.6 117.0L416.8 116.4L418.0 115.8L419.2 115.2L420.4 114.5L421.6 113.9L422.8 113.3L424.0 112.7L425.2 112.0L426.4 111.4L427.6 110.8L428.8 110.2L430.0 109.5L431.2 108.9L432.4 108.3L433.6 107.7L434.8 107.0L436.0 106.4L437.2 105.8L438.4 105.2L439.6 104.5L440.8 103.9L442.0 103.3L443.2 102.7L444.4 102.0L445.6 101.4L446.8 100.8L448.0 100.2L449.2 99.5L450.4 98.9L451.6 98.3L452.8 97.7L454.0 97.0L455.2 96.4L456.4 95.8L457.6 95.2L458.8 94.5L460.0 93.9L461.2 93.3L462.4 92.7L463.6 92.0L464.8 91.4L466.0 90.8L467.2 90.2L468.4 89.5L469.6 88.9L470.8 88.3L472.0 87.7L473.2 87.0L474.4 86.4L475.6 85.8L476.8 85.2L478.0 84.5L479.2 83.9L480.4 83.3L481.6 82.7L482.8 82.0L484.0 81.4L485.2 80.8L486.4 80.2L487.6 79.5L488.8 78.9L490.0 78.3L491.2 77.7L492.4 77.0L493.6 76.4L494.8 75.8L496.0 75.2L497.2 74.5L498.4 73.9L499.6 73.3L500.8 72.7L502.0 72.0L503.2 71.4L504.4 70.8L505.6 70.2L506.8 69.5L508.0 68.9L509.2 68.3L510.4 67.7L511.6 67.0L512.8 66.4L514.0 65.8L515.2 65.2L516.4 64.5L517.6 63.9L518.8 63.3L520.0 62.7L521.2 62.0L522.4 61.4L523.6 60.8L524.8 60.2L526.0 59.5L527.2 58.9L528.4 58.3L529.6 57.7L530.8 57.0L532.0 56.4L533.2 55.8L534.4 55.2L535.6 54.5L536.8 53.9L538.0 53.3L539.2 52.7L540.4 52.0L541.6 51.4L542.8 50.8L544.0 50.2L545.2 49.5L546.4 48.9L547.6 48.3L548.8 47.7L550.0 47.0"/>
  <path class="s1" d="M70.0 287.6L71.2 290.0L72.4 290.0L73.6 290.0L74.8 290.0L76.0 290.0L77.2 290.0L78.4 290.0L79.6 290.0L80.8 290.0L82.0 290.0L83.2 290.0L84.4 289.5L85.6 288.9L86.8 288.3L88.0 287.6L89.2 287.0L90.4 286.4L91.6 285.8L92.8 285.1L94.0 284.5L95.2 283.9L96.4 283.3L97.6 282.6L98.8 282.0L100.0 281.4L101.2 280.8L102.4 280.1L103.6 279.5L104.8 278.9L106.0 278.3L107.2 287.1L108.4 286.4L109.6 285.8L110.8 285.2L112.0 284.6L113.2 283.9L114.4 283.3L115.6 282.7L116.8 282.1L118.0 281.4L119.2 280.8L120.4 280.2L121.6 279.6L122.8 278.9L124.0 278.3L125.2 277.7L126.4 277.1L127.6 276.4L128.8 275.8L130.0 275.2L131.2 274.6L132.4 273.9L133.6 273.3L134.8 272.7L136.0 272.1L137.2 271.4L138.4 270.8L139.6 270.2L140.8 269.6L142.0 268.9L143.2 277.7L144.4 277.1L145.6 276.5L146.8 275.8L148.0 275.2L149.2 274.6L150.4 274.0L151.6 273.3L152.8 272.7L154.0 272.1L155.2 271.5L156.4 270.8L157.6 270.2L158.8 269.6L160.0 269.0L161.2 268.3L162.4 267.7L163.6 267.1L164.8 266.5L166.0 265.8L167.2 265.2L168.4 264.6L169.6 264.0L170.8 263.3L172.0 262.7L173.2 262.1L174.4 261.5L175.6 260.8L176.8 260.2L178.0 259.6L179.2 268.4L180.4 267.7L181.6 267.1L182.8 266.5L184.0 265.9L185.2 265.2L186.4 264.6L187.6 264.0L188.8 263.4L190.0 262.7L191.2 262.1L192.4 261.5L193.6 260.9L194.8 260.2L196.0 259.6L197.2 259.0L198.4 258.4L199.6 257.7L200.8 257.1L202.0 256.5L203.2 255.9L204.4 255.2L205.6 254.6L206.8 254.0L208.0 253.4L209.2 252.7L210.4 252.1L211.6 251.5L212.8 250.9L214.0 250.2L215.2 259.0L216.4 258.4L217.6 257.8L218.8 257.2L220.0 256.5L221.2 255.9L222.4 255.3L223.6 254.7L224.8 254.0L226.0 253.4L227.2 252.8L228.4 252.2L229.6 251.5L230.8 250.9L232.0 250.3L233.2 249.7L234.4 249.0L235.6 248.4L236.8 247.8L238.0 247.2L239.2 246.5L240.4 245.9L241.6 245.3L242.8 244.7L244.0 244.0L245.2 243.4L246.4 242.8L247.6 242.2L248.8 241.5L250.0 240.9L251.2 249.7L252.4 249.1L253.6 248.4L254.8 247.8L256.0 247.2L257.2 246.6L258.4 245.9L259.6 245.3L260.8 244.7L262.0 244.1L263.2 243.4L264.4 242.8L265.6 242.2L266.8 241.6L268.0 240.9L269.2 240.3L270.4 239.7L271.6 239.1L272.8 238.4L274.0 237.8L275.2 237.2L276.4 236.6L277.6 235.9L278.8 235.3L280.0 234.7L281.2 234.1L282.4 233.4L283.6 232.8L284.8 232.2L286.0 231.6L287.2 240.3L288.4 239.7L289.6 239.1L290.8 238.5L292.0 237.8L293.2 237.2L294.4 236.6L295.6 236.0L296.8 235.3L298.0 234.7L299.2 234.1L300.4 233.5L301.6 232.8L302.8 232.2L304.0 231.6L305.2 231.0L306.4 230.3L307.6 229.7L308.8 229.1L310.0 228.5L311.2 227.8L312.4 227.2L313.6 226.6L314.8 226.0L316.0 225.3L317.2 224.7L318.4 224.1L319.6 223.5L320.8 222.8L322.0 222.2L323.2 231.0L324.4 230.4L325.6 229.8L326.8 229.1L328.0 228.5L329.2 227.9L330.4 227.3L331.6 226.6L332.8 226.0L334.0 225.4L335.2 224.8L336.4 224.1L337.6 223.5L338.8 222.9L340.0 222.3L341.2 221.6L342.4 221.0L343.6 220.4L344.8 219.8L346.0 219.1L347.2 218.5L348.4 217.9L349.6 217.3L350.8 216.6L352.0 216.0L353.2 215.4L354.4 214.8L355.6 214.1L356.8 213.5L358.0 222.3L359.2 221.7L360.4 221.0L361.6 220.4L362.8 219.8L364.0 219.2L365.2 218.5L366.4 217.9L367.6 217.3L368.8 216.7L370.0 216.0L371.2 215.4L372.4 214.8L373.6 214.2L374.8 213.5L376.0 212.9L377.2 212.3L378.4 211.7L379.6 211.0L380.8 210.4L382.0 209.8L383.2 209.2L384.4 208.5L385.6 207.9L386.8 207.3L388.0 206.7L389.2 206.0L390.4 205.4L391.6 204.8L392.8 213.6L394.0 212.9L395.2 212.3L396.4 211.7L397.6 211.1L398.8 210.4L400.0 209.8L401.2 209.2L402.4 208.6L403.6 207.9L404.8 207.3L406.0 206.7L407.2 206.1L408.4 205.4L409.6 204.8L410.8 204.2L412.0 203.6L413.2 202.9L414.4 202.3L415.6 201.7L416.8 201.1L418.0 200.4L419.2 199.8L420.4 199.2L421.6 198.6L422.8 197.9L424.0 197.3L425.2 196.7L426.4 205.5L427.6 204.8L428.8 204.2L430.0 203.6L431.2 203.0L432.4 202.3L433.6 201.7L434.8 201.1L436.0 200.5L437.2 199.8L438.4 199.2L439.6 198.6L440.8 198.0L442.0 197.3L443.2 196.7L444.4 196.1L445.6 195.5L446.8 194.8L448.0 194.2L449.2 193.6L450.4 193.0L451.6 192.3L452.8 191.7L454.0 191.1L455.2 190.5L456.4 189.8L457.6 189.2L458.8 198.0L460.0 197.4L461.2 196.8L462.4 196.1L463.6 195.5L464.8 194.9L466.0 194.3L467.2 193.6L468.4 193.0L469.6 192.4L470.8 191.8L472.0 191.1L473.2 190.5L474.4 189.9L475.6 189.3L476.8 188.6L478.0 188.0L479.2 187.4L480.4 186.8L481.6 186.1L482.8 185.5L484.0 184.9L485.2 184.3L486.4 193.0L487.6 192.4L488.8 191.8L490.0 191.2L491.2 190.5L492.4 189.9L493.6 189.3L494.8 188.7L496.0 188.0L497.2 187.4L498.4 186.8L499.6 186.2L500.8 185.5L502.0 184.9L503.2 184.3L504.4 183.7L505.6 183.0L506.8 182.4L508.0 181.8L509.2 190.6L510.4 189.9L511.6 189.3L512.8 188.7L514.0 188.1L515.2 187.4L516.4 186.8L517.6 186.2L518.8 185.6L520.0 184.9L521.2 184.3L522.4 183.7L523.6 183.1L524.8 182.4L526.0 191.2L527.2 190.6L528.4 190.0L529.6 189.4L530.8 188.7L532.0 188.1L533.2 187.5L534.4 186.9L535.6 186.2L536.8 195.0L538.0 194.4L539.2 193.8L540.4 193.1L541.6 192.5L542.8 201.3L544.0 200.7L545.2 200.0L546.4 208.8L547.6 208.2"/>
  <text x="558" y="51">24-bit integer,</text>
  <text x="558" y="68">standard Z</text>
  <text x="558" y="204">32-bit float,</text>
  <text x="558" y="221">reversed Z</text>
</svg>
<figcaption>Computed for a near plane at 0.1 m and a far plane at 1 km. The step of a standard 24-bit buffer grows with the square of distance: 0.06 mm at 10 m, 6 mm at 100 m, 60 cm at 1 km. With reversed-Z in a float buffer it never exceeds a small fraction of a millimetre. The jumps in the lower curve are exponent changes of the float format. A 32-bit float buffer <em>without</em> reversal lies on the upper curve for all but the nearest distances, because floats just below 1 are spaced like 24-bit integers.</figcaption>
</figure>

## Visibility: Rasterization and Ray Tracing

The two visibility algorithms have the same loops in opposite order:

- **Rasterization** loops over triangles and asks *which pixels does this triangle cover?* A depth buffer (z-buffer) keeps the nearest surface at each sample.
- **Ray tracing** loops over pixels (rays) and asks *what does this ray hit first?* An acceleration structure keeps this from requiring a test against every triangle.

| Aspect | Rasterization | Ray tracing |
|--------|---------------|-------------|
| Core query | Triangle coverage of a regular pixel grid | Nearest intersection along an arbitrary ray |
| Cost scales with | Triangle count and overdraw | Rays × $O(\log n)$ BVH traversal |
| Rays it can answer | Only coherent rays from one point (camera, light) | Any ray: incoherent, secondary, off-screen |
| Shadows | Shadow maps (resolution and bias artifacts) | Exact; soft shadows from area lights |
| Reflections | Screen-space or probes; misses off-screen objects | Correct, including off-screen objects |
| Indirect light | Baked, probe-based, or screen-space approximations | Multi-bounce, but noisy at real-time sample counts |
| Hardware | Every GPU | RT cores or ray accelerators (NVIDIA Turing+, AMD RDNA 2+, Intel Arc, Apple M3+/A17 Pro) |

### Acceleration Structures

Hardware ray tracing APIs (DXR, Vulkan ray tracing, Metal) organize the scene as a two-level **bounding volume hierarchy (BVH)**:

```mermaid
flowchart TD
    TLAS["Top-level AS (TLAS)<br/>instances + transforms<br/>rebuilt or refit every frame"] --> I1["Instance: car #1"]
    TLAS --> I2["Instance: car #2"]
    TLAS --> I3["Instance: building"]
    I1 --> B1["Bottom-level AS (BLAS)<br/>car mesh triangles"]
    I2 --> B1
    I3 --> B2["BLAS<br/>building mesh triangles"]
```

A **BLAS** holds the triangles of one mesh and is built once, then refit when the mesh deforms. The **TLAS** holds transformed instances that point to BLASes, so moving an object means rebuilding only the small TLAS. Traversal cost grows logarithmically with scene size. The expensive parts are building and updating these structures and the incoherent memory access that secondary rays cause. Features added in recent API versions target those costs:

- **Opacity micromaps** skip any-hit shader calls for alpha-tested foliage.
- **Shader execution reordering (SER)** regroups divergent hit shaders so they run coherently.
- **Cluster (meshlet-level) acceleration structures** are for very dense geometry.

SER and opacity micromaps became standard Direct3D features with DXR 1.2 and Shader Model 6.9 (retail in February 2026). Clustered geometry was still a preview feature there as of December 2026.

### Hybrid Rendering and Path Tracing

Most shipping engines **rasterize primary visibility** and trace rays only where rasterization breaks down: shadows, reflections, and indirect light. This is **hybrid rendering**. UE5's Lumen is an example. It combines screen-space tracing, software tracing against signed distance fields, and hardware ray tracing.

Since about 2023, **real-time path tracing** has shipped in some games, for example the "Overdrive" mode of *Cyberpunk 2077* and *Alan Wake 2*. These titles trace one or two paths per pixel. Several techniques make that sample count usable:

- **ReSTIR** (reservoir-based spatiotemporal importance resampling) reuses light samples across neighboring pixels and previous frames. It lets many lights be sampled with only a few rays.
- **Denoisers** rebuild a clean image from very noisy input. Examples are SVGF-style filters and the ML-based NVIDIA Ray Reconstruction and AMD FSR Ray Regeneration.
- **Radiance caches** store indirect light so later bounces can end early.

Some games now require hardware ray tracing, for example *Indiana Jones and the Great Circle* (2024) and *DOOM: The Dark Ages* (2025). These titles have no rasterized-lighting fallback.

## Lighting and Materials

### Empirical Models: Phong and Blinn-Phong

The classic **Phong** reflection model adds an ambient term to diffuse and specular terms summed over the lights:

$$I = k_a I_a + \sum_{\ell} I_\ell \left( k_d \, \max(0, \mathbf{n} \cdot \mathbf{l}) + k_s \, \max(0, \mathbf{r} \cdot \mathbf{v})^{s} \right)$$

| Symbol | Meaning |
|--------|---------|
| $I_a,\ k_a$ | Ambient intensity and ambient coefficient |
| $I_\ell$ | Intensity of light $\ell$ |
| $k_d,\ k_s$ | Diffuse and specular coefficients |
| $\mathbf{n},\ \mathbf{l},\ \mathbf{v}$ | Unit surface normal, direction to the light, direction to the viewer |
| $\mathbf{r}$ | $\mathbf{l}$ reflected about $\mathbf{n}$ |
| $s$ | Shininess exponent |

**Blinn-Phong** replaces $\mathbf{r} \cdot \mathbf{v}$ with $\mathbf{n} \cdot \mathbf{h}$, where $\mathbf{h} = \operatorname{normalize}(\mathbf{l} + \mathbf{v})$ is the half vector. Blinn-Phong highlights are wider for the same exponent; an exponent about four times larger gives a similar highlight size. The half-vector form behaves better at grazing angles, and it is the ancestor of the microfacet models below. Neither model conserves energy, and both are now used mainly for stylized or very low-end rendering.

### Physically Based Rendering

**Physically based rendering (PBR)** describes a surface with a **BRDF**, $f_r(\mathbf{l}, \mathbf{v})$, grounded in optics. Outgoing radiance comes from the reflectance equation, which is the non-emissive part of Kajiya's rendering equation:

$$L_o(\mathbf{v}) = \int_{\Omega} f_r(\mathbf{l}, \mathbf{v}) \, L_i(\mathbf{l}) \, (\mathbf{n} \cdot \mathbf{l}) \, d\omega_{\mathbf{l}}$$

The real-time standard is a Lambertian diffuse lobe plus a **Cook-Torrance microfacet** specular lobe:

$$f_r = \frac{c_{\text{diff}}}{\pi} + \frac{D(\mathbf{h}) \, F(\mathbf{v}, \mathbf{h}) \, G(\mathbf{l}, \mathbf{v})}{4 \, (\mathbf{n} \cdot \mathbf{l}) (\mathbf{n} \cdot \mathbf{v})}$$

Here $D$ is the GGX (Trowbridge-Reitz) normal distribution, $F$ is Schlick's Fresnel approximation, and $G$ is Smith shadowing-masking. Materials are authored in the **metallic-roughness** workflow, with parameters base color, metallic, roughness, normal, and ambient occlusion. glTF 2.0 standardizes this workflow and extends it with `KHR_materials_*` layers such as clearcoat, sheen, transmission, and anisotropy. For film and design work, **OpenPBR** from the Academy Software Foundation unifies Autodesk Standard Surface and Adobe Standard Material. [Shader Programming](shaders.html#physically-based-shading) derives each term and gives GLSL code.

### Global Illumination

Direct lighting accounts for only part of what makes an image look real. **Global illumination (GI)** adds light that has bounced off other surfaces. Real-time techniques trade accuracy, dynamism, and cost against each other:

| Technique | How it works | Dynamic lights/geometry | Cost | Typical weakness |
|-----------|--------------|:-----------------------:|------|------------------|
| Baked lightmaps | Offline path tracing stored in textures | No | Near zero at runtime | Static only; memory; bake times |
| Irradiance probes (SH, DDGI) | Grid of probes storing incoming light; DDGI updates them with rays | Partly / yes | Low–medium | Light leaking; low spatial detail |
| Reflection probes | Prefiltered cubemaps captured at points | Partly | Low | Parallax errors; stale captures |
| Screen-space GI / reflections | Ray-march the depth buffer | Yes | Medium | Misses anything off-screen or occluded |
| Voxel cone tracing | Voxelize the scene, trace cones through mip levels | Yes | Medium–high | Coarse; leaking; memory |
| Signed-distance-field tracing | Trace against per-mesh or global SDFs (software Lumen) | Yes | Medium | Approximate geometry |
| Hardware RT + denoising | Trace a few rays per pixel, denoise, cache radiance | Yes | High | Noise, temporal lag |
| Path tracing (ReSTIR) | Full multi-bounce light transport | Yes | Very high | Needs upscaling and denoising to be real-time |

Production engines layer several of these. **Lumen** in Unreal Engine 5, for example, combines screen traces, SDF or hardware ray tracing, a surface cache, and a final-gather denoiser. **MegaLights** does the same for direct lighting: it samples a few lights per pixel stochastically and denoises, so cost depends on resolution and not on how many shadowed lights there are. It appeared as an experiment in UE 5.5 and became production-ready in UE 5.8 (2026).

## Shadows

### Shadow Mapping

**Shadow mapping** is the standard rasterized technique:

1. **Shadow pass.** Render depth from the light's point of view into a shadow map.
2. **Main pass.** Transform each shaded point into light space and compare its depth to the stored depth. If it is farther away, something blocks the light.

| Artifact | Cause | Mitigation |
|----------|-------|-----------|
| Shadow acne | A surface self-shadows because of depth quantization | Constant plus **slope-scaled** depth bias; normal-offset sampling |
| Peter-panning | Too much bias detaches shadows from their casters | Smaller bias; thicker casters; normal offset in place of depth bias |
| Aliasing / jagged edges | Shadow-map texels are larger than screen pixels | Cascades, higher resolution, filtering |
| Hard edges | A binary depth comparison | PCF, PCSS (contact-hardening), or VSM/EVSM/MSM filtering |

### Cascaded and Virtual Shadow Maps

A directional light such as the sun covers the whole view frustum, so a single shadow map wastes resolution in the distance and has too little near the camera. **Cascaded shadow maps (CSM)** split the frustum by depth into $N$ ranges, each with its own shadow map. The "practical split scheme" blends logarithmic and uniform splits with a weight $\lambda \in [0, 1]$, where $n$ and $f$ are the near and far planes:

$$z_i = \lambda \, n \left( \frac{f}{n} \right)^{i/N} + (1 - \lambda) \left( n + (f - n) \frac{i}{N} \right)$$

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Four shadow cascades split uniformly, practically and logarithmically between 0.5 and 200 metres">
  <text class="th" x="118" y="50" text-anchor="end">Uniform</text>
  <text class="t2" x="118" y="67" text-anchor="end">λ = 0</text>
  <rect class="w1" x="131.4" y="30" width="139.7" height="44"/>
  <text class="th" x="201" y="57" text-anchor="middle">1</text>
  <rect class="w2" x="271.1" y="30" width="139.6" height="44"/>
  <text class="th" x="341" y="57" text-anchor="middle">2</text>
  <rect class="w3" x="410.7" y="30" width="139.6" height="44"/>
  <text class="th" x="481" y="57" text-anchor="middle">3</text>
  <rect class="w4" x="550.3" y="30" width="139.7" height="44"/>
  <text class="th" x="620" y="57" text-anchor="middle">4</text>
  <text class="t2" x="271" y="89" text-anchor="middle">50 m</text>
  <text class="t2" x="411" y="89" text-anchor="middle">100 m</text>
  <text class="t2" x="550" y="89" text-anchor="middle">150 m</text>
  <text class="th" x="118" y="122" text-anchor="end">Practical</text>
  <text class="t2" x="118" y="139" text-anchor="end">λ = 0.7</text>
  <rect class="w1" x="131.4" y="102" width="45.3" height="44"/>
  <text class="th" x="154" y="129" text-anchor="middle">1</text>
  <rect class="w2" x="176.7" y="102" width="57.1" height="44"/>
  <text class="th" x="205" y="129" text-anchor="middle">2</text>
  <rect class="w3" x="233.8" y="102" width="109.9" height="44"/>
  <text class="th" x="289" y="129" text-anchor="middle">3</text>
  <rect class="w4" x="343.8" y="102" width="346.2" height="44"/>
  <text class="th" x="517" y="129" text-anchor="middle">4</text>
  <text class="t2" x="177" y="161" text-anchor="middle">17 m</text>
  <text class="t2" x="234" y="161" text-anchor="middle">37 m</text>
  <text class="t2" x="344" y="161" text-anchor="middle">76 m</text>
  <text class="th" x="118" y="194" text-anchor="end">Logarithmic</text>
  <text class="t2" x="118" y="211" text-anchor="end">λ = 1</text>
  <rect class="w1" x="131.4" y="174" width="4.9" height="44"/>
  <rect class="w2" x="136.3" y="174" width="21.7" height="44"/>
  <rect class="w3" x="158.0" y="174" width="97.2" height="44"/>
  <text class="th" x="207" y="201" text-anchor="middle">3</text>
  <rect class="w4" x="255.2" y="174" width="434.8" height="44"/>
  <text class="th" x="473" y="201" text-anchor="middle">4</text>
  <text class="t2" x="136" y="233" text-anchor="middle">2.2 m</text>
  <text class="t2" x="255" y="233" text-anchor="middle">45 m</text>
  <path class="axis" d="M130 246H690"/>
  <text class="t2" x="130" y="264" text-anchor="middle">0 m</text>
  <text class="t2" x="270" y="264" text-anchor="middle">50 m</text>
  <text class="t2" x="410" y="264" text-anchor="middle">100 m</text>
  <text class="t2" x="550" y="264" text-anchor="middle">150 m</text>
  <text class="t2" x="690" y="264" text-anchor="middle">200 m</text>
  <text class="t2" x="410" y="284" text-anchor="middle">view depth</text>
</svg>
<figcaption>Four cascades over a view range of 0.5 to 200 m, drawn to scale. Uniform splits give the first 50 m, where texels are most visible, a single map. Logarithmic splits match perspective exactly but spend three of the four maps on the first 45 m. The blend sits between them.</figcaption>
</figure>

**Virtual shadow maps** (UE5) take the idea to its limit. A very large (16k × 16k) virtual shadow map is paged like virtual memory, and only the pages that visible pixels need are rendered and cached. The result is consistent texel density at every distance. Combined with Nanite geometry, this approach has largely replaced hand-tuned cascades in that engine.

### Ray-Traced Shadows

Tracing a shadow ray toward the light removes resolution and bias problems. Sampling an **area light** stochastically produces physically correct soft shadows that sharpen near contact. The cost is one or more rays per pixel per light plus denoising. For this reason games often trace only the sun or a few key lights, or use ReSTIR-style light sampling.

## Renderer Architectures

A renderer's architecture determines where lighting is computed and how its cost grows with the number of lights and objects.

```mermaid
flowchart LR
    subgraph Fwd["Forward"]
      direction TB
      f1["For each object:<br/>shade with all lights"] --> f2["Color buffer"]
    end
    subgraph Def["Deferred"]
      direction TB
      d1["Geometry pass:<br/>write G-buffer<br/>(albedo, normal, roughness, depth)"] --> d2["Lighting pass:<br/>per pixel, read G-buffer,<br/>loop over lights"] --> d3["Color buffer"]
    end
    subgraph Clu["Forward+ / Clustered"]
      direction TB
      c1["Depth pre-pass"] --> c2["Compute: assign lights<br/>to screen tiles or 3D clusters"] --> c3["Forward shading with<br/>per-cluster light lists"]
    end
```

| Architecture | Lighting cost | Transparency | MSAA | Material variety | Memory bandwidth |
|--------------|---------------|:------------:|:----:|------------------|------------------|
| Forward | Objects × lights | Natural | Yes | Unlimited | Low |
| Deferred | Pixels × lights in range | Separate forward pass | Hard | Limited by G-buffer layout | High (fat G-buffer) |
| Forward+ (tiled) | Pixels × lights in tile | Natural | Yes | Unlimited | Low–medium |
| Clustered (forward or deferred) | Pixels × lights in 3D cluster | Natural (forward) | Yes (forward) | Unlimited (forward) | Low–medium |
| Visibility buffer | Pixels × lights; materials resolved per pixel | Separate pass | Yes | Unlimited | Very low |

- **Deferred shading** writes surface attributes to a **G-buffer** first, then lights each pixel exactly once. This separates geometric complexity from lighting cost. Its drawbacks are bandwidth, trouble with transparency, and a fixed set of material parameters.
- **Forward+** and **clustered** shading use a compute pass to build lists of lights per screen tile, or per 3D cluster (tile × depth slice). Forward shading then loops only over the relevant lights. Clustering handles depth discontinuities better than 2D tiles. *DOOM* (2016) and many mobile engines use clustered forward shading.
- **Visibility-buffer** rendering writes only a triangle and instance ID per pixel, then reconstructs attributes and shades in screen-space passes. It suits very dense geometry, where tiny triangles waste quad-shading work. Nanite uses it.
- **Tile-based mobile GPUs** favor forward rendering, or deferred rendering that keeps the G-buffer in on-chip tile memory (subpasses or framebuffer fetch), because writing a full G-buffer to DRAM costs too much power.

### Anatomy of a Frame

A typical modern deferred or hybrid frame runs the following passes (exact order varies by engine):

```mermaid
flowchart TD
    A["GPU culling<br/>(frustum, HZB occlusion)"] --> B["Depth pre-pass / visibility buffer"]
    B --> C["G-buffer or material pass"]
    C --> D["Shadow maps / RT shadows"]
    C --> E["SSAO / GI / reflections"]
    D --> F["Lighting (deferred or clustered)"]
    E --> F
    F --> G["Transparent and volumetric passes (forward)"]
    G --> H["Temporal upscaling / anti-aliasing"]
    H --> I["Post: bloom, DOF, motion blur,<br/>tone mapping, color grading"]
    I --> J["UI composite and present"]
```

## Anti-Aliasing and Upscaling

A pixel is a sample, not a small square. Edges, thin geometry, sharp specular highlights, and high-frequency textures all **alias**: they produce stair-steps and shimmer under motion.

| Method | How it works | Cost | Strengths | Weaknesses |
|--------|--------------|------|-----------|------------|
| SSAA | Render at higher resolution and downsample | Very high | Reference quality | Cost scales with sample count |
| MSAA | Several coverage/depth samples per pixel, shaded once per triangle | Medium–high (bandwidth) | Sharp, temporally stable geometric edges | Ignores shader and texture aliasing; awkward with deferred |
| FXAA / SMAA | Post-process edge detection and blur | Low | Cheap, works anywhere | Blurs text; no temporal stability |
| TAA | Jitter the camera sub-pixel each frame and accumulate history reprojected by motion vectors | Low | Resolves all aliasing types; stable | Ghosting, softness, disocclusion artifacts |
| Temporal upscaling (TSR, FSR 2/3) | TAA that also reconstructs a higher output resolution | Low, with net savings | Shades 25–44% of the output pixels in common modes | Same failure modes as TAA, amplified |
| ML upscaling (DLSS, FSR 4, XeSS, PSSR) | A neural network replaces TAA's hand-tuned heuristics | Low to medium (tensor/matrix units) | Better detail and fewer ghosts at the same input resolution | Tied to vendors or hardware generations |

### Temporal Accumulation

TAA and every temporal upscaler work the same way:

1. **Jitter** the projection matrix by a sub-pixel offset each frame (Halton sequence) so successive frames sample different points within each pixel.
2. **Reproject.** Use per-pixel motion vectors to find where each pixel was in the previous frame, and fetch the history buffer there.
3. **Rectify.** Clamp or clip the history color to the range of the current frame's local neighborhood so stale history does not smear (ghosting).
4. **Blend** the current sample into the history, typically keeping ~90% history, and write the result back.

Upscalers are described by their ratio per axis, which understates the saving. "Quality" mode renders 67% of the width and height, or 44% of the pixels: 2560 × 1440 for a 4K output. "Performance" mode renders 50% per axis, or 25% of the pixels. The missing samples come from the jittered history, so a static view converges to full detail while a newly revealed region has only its own frame to work with.

### Upscaling and Frame Generation (2025–2026)

Upscaling is now the default in AAA titles. As of December 2026:

- **NVIDIA DLSS.** DLSS 4 (January 2025) replaced the convolutional network with a transformer and added Multi Frame Generation on RTX 50-series GPUs. DLSS 4.5 (January 2026) brought a second-generation transformer and dynamic frame generation. **DLSS 5** (2026) is a different kind of tool: a neural pass, limited to RTX 50-series at launch, that alters the lighting and material appearance of the rendered frame under artist-set limits. It is generative shading, not reconstruction.
- **AMD FSR.** FSR 4 (2025) is ML-based. The "Redstone" update (December 2025) added ML frame generation and **Ray Regeneration**, a denoiser. FSR 4 upscaling was limited to RDNA 4 until FSR 4.1 reached RDNA 3 desktop cards in mid-2026 and RDNA 2 cards later that year. FSR 3.1 remains the vendor-neutral, non-ML option.
- **Intel XeSS 2** added frame generation and a low-latency mode; XeSS 3 (2026) added multi-frame generation on Intel hardware. Sony's **PSSR** is the ML upscaler on PS5 Pro, with an upgraded model since March 2026.

**Frame generation** raises the displayed frame rate but not responsiveness. Generated frames are interpolated between real ones, so input latency follows the *rendered* frame rate plus the interpolation delay. Vendors pair it with latency-reduction systems (Reflex, Anti-Lag), and it works best when the base frame rate is already about 60 FPS.

## Post-Processing and Tone Mapping

The lit scene is stored as **high-dynamic-range** linear radiance, usually in a 16-bit float target. Post-processing then applies camera and display effects, usually as full-screen compute passes:

- **Bloom:** light scattering in the lens and eye. Usually a mip-chain downsample and upsample of bright regions.
- **Depth of field** and **motion blur:** simulated with the depth buffer and velocity buffer.
- **Ambient occlusion:** SSAO, HBAO+, or GTAO. Ray-traced AO where available.
- **Exposure:** automatic eye adaptation from a luminance histogram.
- **Tone mapping:** compresses HDR radiance into the display's range. **Color grading** through a 3D LUT happens alongside it, usually in a log or wide-gamut space just before the tone curve.

Common tone-mapping operators:

| Operator | Notes |
|----------|-------|
| Reinhard, $c / (1 + c)$ | Simple; desaturates and flattens contrast |
| ACES (RRT+ODT, or Narkowicz's curve fit) | Film-like contrast; the popular per-channel fit shifts hues and oversaturates bright colors |
| AgX | Designed to desaturate gracefully toward white in highlights; Blender's default view transform since 4.0 |
| Khronos PBR Neutral | Keeps base colors close to their authored sRGB values; for product and e-commerce rendering |
| Hable / Uncharted 2, GT (Gran Turismo) | Filmic curves with tunable toe and shoulder |

<figure class="fig">
<svg viewBox="0 0 720 345" role="img" aria-label="Encoded display value against scene luminance in stops for clipping, Reinhard, an ACES fit and Khronos PBR Neutral">
  <path class="grid" d="M70.0 300.0L570.0 300.0"/>
  <text class="t2" x="62" y="304" text-anchor="end">0</text>
  <path class="grid" d="M70.0 237.5L570.0 237.5"/>
  <text class="t2" x="62" y="242" text-anchor="end">25%</text>
  <path class="grid" d="M70.0 175.0L570.0 175.0"/>
  <text class="t2" x="62" y="179" text-anchor="end">50%</text>
  <path class="grid" d="M70.0 112.5L570.0 112.5"/>
  <text class="t2" x="62" y="116" text-anchor="end">75%</text>
  <path class="grid" d="M70.0 50.0L570.0 50.0"/>
  <text class="t2" x="62" y="54" text-anchor="end">100%</text>
  <path class="grid" d="M70.0 50.0L70.0 300.0"/>
  <text class="t2" x="70" y="318" text-anchor="middle">-6</text>
  <path class="grid" d="M146.9 50.0L146.9 300.0"/>
  <text class="t2" x="147" y="318" text-anchor="middle">-4</text>
  <path class="grid" d="M223.8 50.0L223.8 300.0"/>
  <text class="t2" x="224" y="318" text-anchor="middle">-2</text>
  <path class="grid" d="M300.8 50.0L300.8 300.0"/>
  <text class="t2" x="301" y="318" text-anchor="middle">0</text>
  <path class="grid" d="M377.7 50.0L377.7 300.0"/>
  <text class="t2" x="378" y="318" text-anchor="middle">+2</text>
  <path class="grid" d="M454.6 50.0L454.6 300.0"/>
  <text class="t2" x="455" y="318" text-anchor="middle">+4</text>
  <path class="grid" d="M531.5 50.0L531.5 300.0"/>
  <text class="t2" x="532" y="318" text-anchor="middle">+6</text>
  <path class="axis" d="M70 50V300H570"/>
  <text class="t2" x="320" y="338" text-anchor="middle">scene luminance, in stops relative to 18% grey</text>
  <text class="t2" x="30" y="36">encoded sRGB display value</text>
  <path class="axis dash" d="M70.0 290.9L71.9 290.6L73.8 290.3L75.8 289.9L77.7 289.6L79.6 289.2L81.5 288.9L83.5 288.5L85.4 288.1L87.3 287.8L89.2 287.4L91.2 287.0L93.1 286.6L95.0 286.2L96.9 285.8L98.8 285.4L100.8 285.0L102.7 284.6L104.6 284.2L106.5 283.7L108.5 283.3L110.4 282.8L112.3 282.4L114.2 281.9L116.2 281.5L118.1 281.0L120.0 280.5L121.9 280.0L123.8 279.6L125.8 279.1L127.7 278.6L129.6 278.0L131.5 277.5L133.5 277.0L135.4 276.5L137.3 275.9L139.2 275.4L141.2 274.8L143.1 274.2L145.0 273.7L146.9 273.1L148.8 272.5L150.8 271.9L152.7 271.3L154.6 270.7L156.5 270.0L158.5 269.4L160.4 268.8L162.3 268.1L164.2 267.4L166.2 266.8L168.1 266.1L170.0 265.4L171.9 264.7L173.8 264.0L175.8 263.3L177.7 262.5L179.6 261.8L181.5 261.0L183.5 260.3L185.4 259.5L187.3 258.7L189.2 257.9L191.2 257.1L193.1 256.2L195.0 255.4L196.9 254.6L198.8 253.7L200.8 252.8L202.7 251.9L204.6 251.0L206.5 250.1L208.5 249.2L210.4 248.3L212.3 247.3L214.2 246.3L216.2 245.4L218.1 244.4L220.0 243.4L221.9 242.3L223.8 241.3L225.8 240.2L227.7 239.2L229.6 238.1L231.5 237.0L233.5 235.9L235.4 234.7L237.3 233.6L239.2 232.4L241.2 231.2L243.1 230.0L245.0 228.8L246.9 227.6L248.8 226.3L250.8 225.1L252.7 223.8L254.6 222.5L256.5 221.1L258.5 219.8L260.4 218.4L262.3 217.0L264.2 215.6L266.2 214.2L268.1 212.8L270.0 211.3L271.9 209.8L273.8 208.3L275.8 206.8L277.7 205.2L279.6 203.6L281.5 202.0L283.5 200.4L285.4 198.7L287.3 197.1L289.2 195.4L291.2 193.7L293.1 191.9L295.0 190.1L296.9 188.3L298.8 186.5L300.8 184.7L302.7 182.8L304.6 180.9L306.5 178.9L308.5 177.0L310.4 175.0L312.3 173.0L314.2 170.9L316.2 168.9L318.1 166.7L320.0 164.6L321.9 162.4L323.8 160.2L325.8 158.0L327.7 155.7L329.6 153.4L331.5 151.1L333.5 148.7L335.4 146.3L337.3 143.9L339.2 141.4L341.2 138.9L343.1 136.4L345.0 133.8L346.9 131.2L348.8 128.5L350.8 125.8L352.7 123.1L354.6 120.3L356.5 117.5L358.5 114.7L360.4 111.8L362.3 108.8L364.2 105.9L366.2 102.8L368.1 99.8L370.0 96.6L371.9 93.5L373.8 90.3L375.8 87.0L377.7 83.7L379.6 80.4L381.5 77.0L383.5 73.6L385.4 70.1L387.3 66.5L389.2 62.9L391.2 59.3L393.1 55.6L395.0 51.8L396.9 50.0L398.8 50.0L400.8 50.0L402.7 50.0L404.6 50.0L406.5 50.0L408.5 50.0L410.4 50.0L412.3 50.0L414.2 50.0L416.2 50.0L418.1 50.0L420.0 50.0L421.9 50.0L423.8 50.0L425.8 50.0L427.7 50.0L429.6 50.0L431.5 50.0L433.5 50.0L435.4 50.0L437.3 50.0L439.2 50.0L441.2 50.0L443.1 50.0L445.0 50.0L446.9 50.0L448.8 50.0L450.8 50.0L452.7 50.0L454.6 50.0L456.5 50.0L458.5 50.0L460.4 50.0L462.3 50.0L464.2 50.0L466.2 50.0L468.1 50.0L470.0 50.0L471.9 50.0L473.8 50.0L475.8 50.0L477.7 50.0L479.6 50.0L481.5 50.0L483.5 50.0L485.4 50.0L487.3 50.0L489.2 50.0L491.2 50.0L493.1 50.0L495.0 50.0L496.9 50.0L498.8 50.0L500.8 50.0L502.7 50.0L504.6 50.0L506.5 50.0L508.5 50.0L510.4 50.0L512.3 50.0L514.2 50.0L516.2 50.0L518.1 50.0L520.0 50.0L521.9 50.0L523.8 50.0L525.8 50.0L527.7 50.0L529.6 50.0L531.5 50.0L533.5 50.0L535.4 50.0L537.3 50.0L539.2 50.0L541.2 50.0L543.1 50.0L545.0 50.0L546.9 50.0L548.8 50.0L550.8 50.0L552.7 50.0L554.6 50.0L556.5 50.0L558.5 50.0L560.4 50.0L562.3 50.0L564.2 50.0L566.2 50.0L568.1 50.0L570.0 50.0"/>
  <path class="s1" d="M70.0 290.9L71.9 290.6L73.8 290.3L75.8 290.0L77.7 289.6L79.6 289.3L81.5 288.9L83.5 288.5L85.4 288.2L87.3 287.8L89.2 287.4L91.2 287.0L93.1 286.7L95.0 286.3L96.9 285.9L98.8 285.5L100.8 285.1L102.7 284.6L104.6 284.2L106.5 283.8L108.5 283.4L110.4 282.9L112.3 282.5L114.2 282.0L116.2 281.6L118.1 281.1L120.0 280.6L121.9 280.1L123.8 279.7L125.8 279.2L127.7 278.7L129.6 278.2L131.5 277.7L133.5 277.1L135.4 276.6L137.3 276.1L139.2 275.5L141.2 275.0L143.1 274.4L145.0 273.9L146.9 273.3L148.8 272.7L150.8 272.1L152.7 271.5L154.6 270.9L156.5 270.3L158.5 269.7L160.4 269.0L162.3 268.4L164.2 267.7L166.2 267.1L168.1 266.4L170.0 265.7L171.9 265.0L173.8 264.4L175.8 263.6L177.7 262.9L179.6 262.2L181.5 261.5L183.5 260.7L185.4 260.0L187.3 259.2L189.2 258.4L191.2 257.7L193.1 256.9L195.0 256.0L196.9 255.2L198.8 254.4L200.8 253.6L202.7 252.7L204.6 251.9L206.5 251.0L208.5 250.1L210.4 249.2L212.3 248.3L214.2 247.4L216.2 246.5L218.1 245.5L220.0 244.6L221.9 243.6L223.8 242.6L225.8 241.6L227.7 240.6L229.6 239.6L231.5 238.6L233.5 237.6L235.4 236.5L237.3 235.4L239.2 234.4L241.2 233.3L243.1 232.2L245.0 231.1L246.9 229.9L248.8 228.8L250.8 227.6L252.7 226.5L254.6 225.3L256.5 224.1L258.5 222.9L260.4 221.7L262.3 220.5L264.2 219.2L266.2 218.0L268.1 216.7L270.0 215.4L271.9 214.1L273.8 212.8L275.8 211.5L277.7 210.2L279.6 208.8L281.5 207.5L283.5 206.1L285.4 204.7L287.3 203.3L289.2 201.9L291.2 200.5L293.1 199.1L295.0 197.6L296.9 196.2L298.8 194.7L300.8 193.3L302.7 191.8L304.6 190.3L306.5 188.8L308.5 187.3L310.4 185.8L312.3 184.2L314.2 182.7L316.2 181.2L318.1 179.6L320.0 178.1L321.9 176.5L323.8 174.9L325.8 173.3L327.7 171.8L329.6 170.2L331.5 168.6L333.5 167.0L335.4 165.4L337.3 163.8L339.2 162.2L341.2 160.5L343.1 158.9L345.0 157.3L346.9 155.7L348.8 154.1L350.8 152.5L352.7 150.9L354.6 149.3L356.5 147.6L358.5 146.0L360.4 144.4L362.3 142.8L364.2 141.2L366.2 139.7L368.1 138.1L370.0 136.5L371.9 134.9L373.8 133.4L375.8 131.8L377.7 130.3L379.6 128.7L381.5 127.2L383.5 125.7L385.4 124.2L387.3 122.7L389.2 121.2L391.2 119.7L393.1 118.3L395.0 116.8L396.9 115.4L398.8 114.0L400.8 112.6L402.7 111.2L404.6 109.9L406.5 108.5L408.5 107.2L410.4 105.9L412.3 104.6L414.2 103.3L416.2 102.0L418.1 100.8L420.0 99.6L421.9 98.4L423.8 97.2L425.8 96.0L427.7 94.8L429.6 93.7L431.5 92.6L433.5 91.5L435.4 90.4L437.3 89.4L439.2 88.4L441.2 87.3L443.1 86.4L445.0 85.4L446.9 84.4L448.8 83.5L450.8 82.6L452.7 81.7L454.6 80.8L456.5 79.9L458.5 79.1L460.4 78.3L462.3 77.5L464.2 76.7L466.2 75.9L468.1 75.2L470.0 74.5L471.9 73.8L473.8 73.1L475.8 72.4L477.7 71.7L479.6 71.1L481.5 70.5L483.5 69.8L485.4 69.2L487.3 68.7L489.2 68.1L491.2 67.6L493.1 67.0L495.0 66.5L496.9 66.0L498.8 65.5L500.8 65.0L502.7 64.6L504.6 64.1L506.5 63.7L508.5 63.2L510.4 62.8L512.3 62.4L514.2 62.0L516.2 61.7L518.1 61.3L520.0 60.9L521.9 60.6L523.8 60.2L525.8 59.9L527.7 59.6L529.6 59.3L531.5 59.0L533.5 58.7L535.4 58.4L537.3 58.1L539.2 57.9L541.2 57.6L543.1 57.4L545.0 57.1L546.9 56.9L548.8 56.7L550.8 56.5L552.7 56.3L554.6 56.0L556.5 55.9L558.5 55.7L560.4 55.5L562.3 55.3L564.2 55.1L566.2 54.9L568.1 54.8L570.0 54.6"/>
  <path class="s2" d="M70.0 297.6L71.9 297.5L73.8 297.4L75.8 297.3L77.7 297.2L79.6 297.1L81.5 297.0L83.5 296.8L85.4 296.7L87.3 296.5L89.2 296.4L91.2 296.2L93.1 296.1L95.0 295.9L96.9 295.7L98.8 295.5L100.8 295.3L102.7 295.1L104.6 294.9L106.5 294.7L108.5 294.4L110.4 294.2L112.3 293.9L114.2 293.6L116.2 293.3L118.1 293.0L120.0 292.7L121.9 292.3L123.8 291.9L125.8 291.5L127.7 291.1L129.6 290.7L131.5 290.3L133.5 289.8L135.4 289.3L137.3 288.8L139.2 288.3L141.2 287.8L143.1 287.2L145.0 286.7L146.9 286.1L148.8 285.5L150.8 284.9L152.7 284.3L154.6 283.7L156.5 283.0L158.5 282.4L160.4 281.7L162.3 281.0L164.2 280.3L166.2 279.6L168.1 278.8L170.0 278.0L171.9 277.3L173.8 276.4L175.8 275.6L177.7 274.8L179.6 273.9L181.5 273.0L183.5 272.1L185.4 271.1L187.3 270.2L189.2 269.2L191.2 268.2L193.1 267.1L195.0 266.1L196.9 265.0L198.8 263.8L200.8 262.7L202.7 261.5L204.6 260.3L206.5 259.1L208.5 257.8L210.4 256.5L212.3 255.2L214.2 253.8L216.2 252.5L218.1 251.0L220.0 249.6L221.9 248.1L223.8 246.6L225.8 245.0L227.7 243.5L229.6 241.8L231.5 240.2L233.5 238.5L235.4 236.8L237.3 235.1L239.2 233.3L241.2 231.5L243.1 229.6L245.0 227.7L246.9 225.8L248.8 223.9L250.8 221.9L252.7 219.9L254.6 217.8L256.5 215.7L258.5 213.6L260.4 211.5L262.3 209.3L264.2 207.1L266.2 204.9L268.1 202.6L270.0 200.4L271.9 198.1L273.8 195.7L275.8 193.4L277.7 191.0L279.6 188.6L281.5 186.2L283.5 183.8L285.4 181.4L287.3 178.9L289.2 176.5L291.2 174.0L293.1 171.5L295.0 169.1L296.9 166.6L298.8 164.1L300.8 161.6L302.7 159.2L304.6 156.7L306.5 154.2L308.5 151.8L310.4 149.4L312.3 146.9L314.2 144.5L316.2 142.1L318.1 139.8L320.0 137.4L321.9 135.1L323.8 132.8L325.8 130.6L327.7 128.3L329.6 126.1L331.5 123.9L333.5 121.8L335.4 119.7L337.3 117.6L339.2 115.6L341.2 113.6L343.1 111.6L345.0 109.7L346.9 107.8L348.8 105.9L350.8 104.1L352.7 102.4L354.6 100.6L356.5 99.0L358.5 97.3L360.4 95.7L362.3 94.2L364.2 92.6L366.2 91.1L368.1 89.7L370.0 88.3L371.9 86.9L373.8 85.6L375.8 84.3L377.7 83.1L379.6 81.9L381.5 80.7L383.5 79.5L385.4 78.4L387.3 77.4L389.2 76.3L391.2 75.3L393.1 74.3L395.0 73.4L396.9 72.5L398.8 71.6L400.8 70.7L402.7 69.9L404.6 69.1L406.5 68.3L408.5 67.6L410.4 66.8L412.3 66.1L414.2 65.5L416.2 64.8L418.1 64.2L420.0 63.6L421.9 63.0L423.8 62.4L425.8 61.8L427.7 61.3L429.6 60.8L431.5 60.3L433.5 59.8L435.4 59.4L437.3 58.9L439.2 58.5L441.2 58.1L443.1 57.7L445.0 57.3L446.9 56.9L448.8 56.5L450.8 56.2L452.7 55.8L454.6 55.5L456.5 55.2L458.5 54.9L460.4 54.6L462.3 54.3L464.2 54.1L466.2 53.8L468.1 53.5L470.0 53.3L471.9 53.1L473.8 52.8L475.8 52.6L477.7 52.4L479.6 52.2L481.5 52.0L483.5 51.8L485.4 51.6L487.3 51.4L489.2 51.3L491.2 51.1L493.1 50.9L495.0 50.8L496.9 50.6L498.8 50.5L500.8 50.3L502.7 50.2L504.6 50.1L506.5 50.0L508.5 50.0L510.4 50.0L512.3 50.0L514.2 50.0L516.2 50.0L518.1 50.0L520.0 50.0L521.9 50.0L523.8 50.0L525.8 50.0L527.7 50.0L529.6 50.0L531.5 50.0L533.5 50.0L535.4 50.0L537.3 50.0L539.2 50.0L541.2 50.0L543.1 50.0L545.0 50.0L546.9 50.0L548.8 50.0L550.8 50.0L552.7 50.0L554.6 50.0L556.5 50.0L558.5 50.0L560.4 50.0L562.3 50.0L564.2 50.0L566.2 50.0L568.1 50.0L570.0 50.0"/>
  <path class="s3" d="M70.0 299.8L71.9 299.8L73.8 299.8L75.8 299.8L77.7 299.8L79.6 299.8L81.5 299.8L83.5 299.7L85.4 299.7L87.3 299.7L89.2 299.7L91.2 299.7L93.1 299.6L95.0 299.6L96.9 299.6L98.8 299.5L100.8 299.5L102.7 299.5L104.6 299.4L106.5 299.4L108.5 299.4L110.4 299.3L112.3 299.3L114.2 299.2L116.2 299.2L118.1 299.1L120.0 299.0L121.9 299.0L123.8 298.9L125.8 298.8L127.7 298.7L129.6 298.6L131.5 298.5L133.5 298.4L135.4 298.3L137.3 298.2L139.2 298.1L141.2 297.9L143.1 297.8L145.0 297.6L146.9 297.4L148.8 297.3L150.8 297.1L152.7 296.9L154.6 296.6L156.5 296.4L158.5 296.1L160.4 295.8L162.3 295.6L164.2 295.2L166.2 294.9L168.1 294.5L170.0 294.1L171.9 293.7L173.8 293.3L175.8 292.8L177.7 292.3L179.6 291.7L181.5 291.1L183.5 290.5L185.4 289.8L187.3 289.1L189.2 288.4L191.2 287.6L193.1 286.8L195.0 286.1L196.9 285.2L198.8 284.4L200.8 283.6L202.7 282.7L204.6 281.8L206.5 280.8L208.5 279.9L210.4 278.9L212.3 277.8L214.2 276.8L216.2 275.7L218.1 274.6L220.0 273.4L221.9 272.3L223.8 271.0L225.8 269.8L227.7 268.5L229.6 267.2L231.5 265.8L233.5 264.4L235.4 263.0L237.3 261.5L239.2 259.9L241.2 258.4L243.1 256.7L245.0 255.1L246.9 253.4L248.8 251.6L250.8 249.8L252.7 247.9L254.6 246.0L256.5 244.0L258.5 242.0L260.4 240.0L262.3 238.0L264.2 236.1L266.2 234.1L268.1 232.2L270.0 230.2L271.9 228.2L273.8 226.2L275.8 224.3L277.7 222.3L279.6 220.3L281.5 218.3L283.5 216.3L285.4 214.2L287.3 212.2L289.2 210.1L291.2 208.1L293.1 206.0L295.0 203.9L296.9 201.8L298.8 199.6L300.8 197.5L302.7 195.3L304.6 193.1L306.5 190.9L308.5 188.7L310.4 186.5L312.3 184.2L314.2 181.9L316.2 179.6L318.1 177.2L320.0 174.9L321.9 172.5L323.8 170.0L325.8 167.6L327.7 165.1L329.6 162.6L331.5 160.1L333.5 157.5L335.4 155.0L337.3 152.3L339.2 149.7L341.2 147.0L343.1 144.3L345.0 141.5L346.9 138.8L348.8 136.0L350.8 133.1L352.7 130.2L354.6 127.3L356.5 124.3L358.5 121.3L360.4 118.3L362.3 115.2L364.2 112.1L366.2 109.0L368.1 105.8L370.0 102.5L371.9 99.3L373.8 95.9L375.8 92.6L377.7 89.2L379.6 85.7L381.5 82.2L383.5 78.6L385.4 75.4L387.3 72.7L389.2 70.5L391.2 68.6L393.1 67.0L395.0 65.6L396.9 64.4L398.8 63.3L400.8 62.3L402.7 61.5L404.6 60.7L406.5 60.0L408.5 59.4L410.4 58.8L412.3 58.3L414.2 57.8L416.2 57.3L418.1 56.9L420.0 56.6L421.9 56.2L423.8 55.9L425.8 55.6L427.7 55.3L429.6 55.0L431.5 54.8L433.5 54.6L435.4 54.3L437.3 54.1L439.2 53.9L441.2 53.8L443.1 53.6L445.0 53.4L446.9 53.3L448.8 53.1L450.8 53.0L452.7 52.9L454.6 52.7L456.5 52.6L458.5 52.5L460.4 52.4L462.3 52.3L464.2 52.2L466.2 52.1L468.1 52.0L470.0 52.0L471.9 51.9L473.8 51.8L475.8 51.7L477.7 51.7L479.6 51.6L481.5 51.5L483.5 51.5L485.4 51.4L487.3 51.4L489.2 51.3L491.2 51.3L493.1 51.2L495.0 51.2L496.9 51.1L498.8 51.1L500.8 51.0L502.7 51.0L504.6 51.0L506.5 50.9L508.5 50.9L510.4 50.9L512.3 50.8L514.2 50.8L516.2 50.8L518.1 50.7L520.0 50.7L521.9 50.7L523.8 50.7L525.8 50.6L527.7 50.6L529.6 50.6L531.5 50.6L533.5 50.6L535.4 50.5L537.3 50.5L539.2 50.5L541.2 50.5L543.1 50.5L545.0 50.4L546.9 50.4L548.8 50.4L550.8 50.4L552.7 50.4L554.6 50.4L556.5 50.4L558.5 50.3L560.4 50.3L562.3 50.3L564.2 50.3L566.2 50.3L568.1 50.3L570.0 50.3"/>
  <text x="576" y="71">Reinhard</text>
  <text x="241" y="145" text-anchor="end">ACES fit</text>
  <path class="edge" d="M243.1 141.0L295.0 169.1"/>
  <text x="303" y="268">PBR Neutral</text>
  <path class="edge" d="M300.8 261.5L264.2 241.0"/>
  <text class="t2" x="349" y="61" text-anchor="end">Clip</text>
</svg>
<figcaption>Response of each operator to a neutral grey, with no exposure adjustment. Clipping (dashed) loses everything more than 2.5 stops above mid grey. Reinhard darkens the whole range to make room. The ACES fit raises contrast and brightens mid grey. PBR Neutral stays close to the unmapped values, less a small constant offset, until just below white, then compresses.</figcaption>
</figure>

```glsl
// Reinhard: maps [0, inf) to [0, 1)
vec3 tonemapReinhard(vec3 c) { return c / (1.0 + c); }

// ACES filmic approximation (Krzysztof Narkowicz, 2015).
// Input is scene-linear; apply exposure first, output is display-linear.
vec3 tonemapACESFitted(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
```

On **HDR displays** (HDR10 / PQ, scRGB), the tone mapper targets the display's reported peak luminance rather than a fixed [0, 1] range. The UI is composited separately at a calibrated "paper white" level.

## GPU Architecture

### Hardware and Execution Hierarchy

A GPU is an array of **streaming multiprocessors** (NVIDIA SM; AMD Compute Unit / WGP; Intel Xe-core; Apple GPU core). Each one holds many SIMD lanes, a large register file, shared memory, and fixed-function units: texture samplers, and on recent parts ray-tracing and matrix ("tensor") cores. The software thread hierarchy maps onto this hardware:

```mermaid
flowchart LR
    subgraph SW["Software model"]
      direction TB
      G["Dispatch / draw"] --> WG["Workgroup (thread block)<br/>shares on-chip memory"]
      WG --> WV["Warp / wavefront<br/>32 (NVIDIA, AMD wave32) or 64 lanes"]
      WV --> T["Invocation (one lane)"]
    end
    subgraph HW["Hardware"]
      direction TB
      GPU["GPU"] --> SM["SM / CU / Xe-core<br/>schedulers, register file,<br/>L1 + shared memory"]
      SM --> U["SIMD ALUs, texture units,<br/>RT cores, tensor/matrix cores"]
      GPU --> L2["L2 / last-level cache"]
      GPU --> VRAM["VRAM (GDDR / HBM / unified)"]
    end
    WG -. "scheduled onto one" .-> SM
```

Lanes in a warp execute in lock-step (**SIMT**). When lanes take different branches, the warp runs both paths with inactive lanes masked off (**divergence**). The GPU hides memory latency by switching among many resident warps, so **occupancy**, the number of warps resident per SM, matters. Occupancy is limited by register and shared-memory use per thread.

### Memory Hierarchy

Figures are order-of-magnitude values for recent desktop GPUs and vary by vendor and generation:

| Level | Approx. latency | Scope | Typical capacity |
|-------|-----------------|-------|------------------|
| Registers | ~1 cycle | Thread (lane) | ~64k × 32-bit per SM (≈256 KB); up to 255 registers per thread |
| Shared memory / LDS | ~20–30 cycles | Workgroup | 64–228 KB per SM (shared with L1 on NVIDIA) |
| L1 / texture cache | ~30 cycles | SM | Combined with shared memory above |
| L2 / Infinity Cache | ~150–300 cycles | Whole GPU | ~4–128 MB (large last-level caches since ~2020–2022) |
| VRAM | ~400–800 cycles | Whole GPU | 8–32 GB consumer; far more on data-center parts |

Bandwidth, not arithmetic, limits most rendering passes. This is why compressed textures, compact G-buffers, and large on-die caches matter so much.

## Graphics APIs

| API | Platforms | Status (2026) | Notes |
|-----|-----------|---------------|-------|
| **Vulkan** | Windows, Linux, Android, Switch; macOS/iOS via MoltenVK | Vulkan 1.4 (December 2024); Roadmap 2026 milestone (January 2026) | Explicit, low-level; extensions for ray tracing, mesh shaders, and shader objects; `VK_EXT_descriptor_heap` (2026) replaces descriptor sets with plain heaps |
| **Direct3D 12** | Windows, Xbox | Ships through the Agility SDK; Shader Model 6.10 went retail in December 2026 | DXR ray tracing, mesh shaders, sampler feedback, **work graphs** (2024); SPIR-V is planned as the interchange format for Shader Model 7, not yet released |
| **Metal** | Apple platforms | Metal 4 (announced 2025) | Unified memory, mesh shaders, hardware ray tracing on M3+/A17 Pro, ML tensor operations in shaders |
| **WebGPU** | Browsers, native via Dawn/wgpu | Chrome/Edge (2023), Safari 26 and Firefox on Windows (2025); Firefox was still catching up on Linux and Android in 2026 | Modern explicit API for the web, with WGSL shaders |
| **OpenGL / WebGL 2** | Everywhere | Maintenance only (OpenGL 4.6, 2017) | Still common for tools, education, and legacy code; no new core features |

The explicit APIs (Vulkan, D3D12, Metal, WebGPU) move work that drivers used to do onto the application: memory allocation, synchronization, resource state transitions, and pipeline creation. In exchange, command recording is cheap and multi-threaded, and CPU overhead is predictable. The main new cost is **pipeline state objects**. Shaders are compiled into PSOs, and compiling them when they are first needed causes hitches ("shader compilation stutter"). Engines work around it with precompilation, PSO caches, and newer mechanisms such as Vulkan graphics pipeline libraries and shader objects.

## Performance Techniques

### Culling

| Technique | Removes | Where |
|-----------|---------|-------|
| Frustum culling | Objects outside the camera volume | CPU or GPU compute |
| Occlusion culling | Objects hidden behind others; commonly tested against a hierarchical Z-buffer (HZB) built from the previous frame's depth | GPU |
| Back-face culling | Triangles facing away from the camera | Fixed-function hardware |
| Small-primitive / cluster culling | Meshlets or triangles that cover no sample | Task/mesh or compute shaders |
| Distance / contribution culling | Objects too far away or too small on screen to matter | CPU or GPU |

### Level of Detail

Discrete **LOD** chains swap in simpler meshes as screen size shrinks: for example 100% → 50% → 25% → 10% triangles, then a 2D **impostor** or billboard. Selection should depend on projected screen size rather than raw distance, so that it holds up under different fields of view and resolutions. Cross-fading or dithered transitions hide popping.

**Nanite** (UE5) replaces discrete LODs with a hierarchy of triangle clusters. The renderer picks a cut through that hierarchy each frame so the error stays below about one pixel. Most triangles go through a compute-shader software rasterizer, which is faster than hardware for pixel-sized triangles, and the rest through the hardware rasterizer. Both write a visibility buffer. Streaming makes the geometry "virtual", so only the clusters that are needed stay resident.

### Draw-Call Reduction and GPU-Driven Rendering

Each draw call costs CPU time for validation and state setup. The standard techniques are:

- **Instancing** draws many copies of one mesh in a single call, with per-instance data held in a buffer.
- **Batching / merging** combines static meshes that share a material.
- **Bindless resources** index textures and buffers from large descriptor heaps, so draws stop needing per-draw rebinding.
- **Indirect and GPU-driven rendering** has compute shaders cull and write draw arguments into a buffer. Then `ExecuteIndirect` or `vkCmdDrawIndexedIndirectCount` submits thousands of draws in one command, and the CPU never touches individual objects.

## Emerging Directions

- **Neural rendering.** Beyond upscaling and denoising, small neural networks are now evaluated *inside* shaders: neural texture compression, neural materials, and neural radiance caches. They run on matrix hardware through cooperative-vector and matrix extensions in Vulkan, the linear-algebra matrix operations of Shader Model 6.10 (which replaced the earlier D3D12 cooperative-vector preview), and Metal 4 tensor operations.
- **Gaussian splatting.** *3D Gaussian Splatting* (Kerbl et al., SIGGRAPH 2023) represents a captured scene as millions of anisotropic 3D Gaussians and rasterizes them by sorted alpha blending at real-time rates. It has largely replaced NeRFs for real-time viewing of captures. Khronos ratified a glTF extension for splats, `KHR_gaussian_splatting`, in 2026.
- **Work graphs** (D3D12) let shaders launch other shaders on the GPU, moving more scheduling decisions, such as culling, LOD selection, and procedural generation, off the CPU.

## See also

- [Shader Programming](shaders.html): programmable stages, GLSL/HLSL, PBR shading code, and shader debugging
- [GPU Optimization](../optimization/gpu-optimization.html): profiling, occupancy, and draw-call optimization
- [Game Development](../gamedev/): engines, physics, and multiplayer systems
- [Unreal Engine](../technology/unreal.html): Nanite, Lumen, virtual shadow maps, and TSR in practice
- [VR/AR Development](../vr-ar/): stereo rendering and XR performance constraints
