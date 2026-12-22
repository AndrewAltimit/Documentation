---
layout: docs
title: "Graphics: Shader Programming"
description: "Writing programs for the GPU: shader stages, the shading languages, physically based materials, texture sampling, performance and debugging."
permalink: /docs/graphics/shaders.html
---

A **shader** is a program that runs on the GPU, once for every vertex, pixel, ray, or compute thread that a draw or dispatch produces. Shaders decide where geometry lands on screen, how light interacts with surfaces, and how the final image is filtered. For the renderer around them (visibility, shadows, architectures, and upscaling), see [3D Graphics & Rendering](3d-rendering.html).

## Execution Model

A shader is written from the point of view of **one element**: one vertex, one fragment, one ray, or one compute invocation. The GPU runs that code across thousands of elements at once. This is the **SPMD** (single program, multiple data) model. The hardware groups invocations into **warps** or **wavefronts** of 32 or 64 lanes that execute in lock-step (SIMT). Three consequences follow:

- **There are no loops over vertices or pixels.** You write the loop body. The draw call or dispatch supplies the iteration.
- **Branches can cost both paths.** If lanes in a warp disagree on a condition, the warp executes both sides with inactive lanes masked off.
- **Cost multiplies.** A full-screen fragment shader at 4K runs about 8.3 million times per frame. Work that is trivial once per object is expensive there.

The quickest way to absorb the model is to edit a shader. The function below receives nothing but its own pixel position, the time, and the pointer position, and returns a colour. Everything visible follows from that.

{% include lab.html id="shader-playground" title="Fragment shader playground" caption="Edit the code; it recompiles as you type, and errors appear under the image while the last working version keeps running. In preset 2, change k to 0.01 and watch the smooth join become a hard union. Preset 3 shows why textures need filtering." %}

## The Programmable Pipeline

Early GPUs had a **fixed-function** pipeline: transform and lighting were hardwired and could only be switched and parameterized. Programmable vertex and pixel stages arrived in 2001 (DirectX 8, GeForce 3). Unified shader cores followed in 2006–2007 (DirectX 10, GeForce 8800), and compute, mesh, and ray-tracing stages were added later. Rasterization, depth/stencil testing, and blending are still fixed-function because dedicated hardware does them far more efficiently.

The [pipeline diagram](3d-rendering.html#classic-graphics-pipeline) shows how the stages connect. A raster pipeline needs a **vertex shader** (or a mesh shader, in the mesh-shader pipeline). A **fragment shader** is required whenever color is written; depth-only passes can omit it. Tessellation and geometry stages are optional and uncommon in new code. **Compute** and **ray-tracing** shaders run in their own pipelines, reading and writing arbitrary buffers and images.

### What Flows Between Stages

| Data class | Meaning | Changes |
|------------|---------|---------|
| **Vertex attributes** | Data streamed from vertex buffers (position, normal, tangent, UV, color) | Per vertex |
| **Uniforms / constant buffers / push constants** | Read-only values shared by the whole draw (matrices, light data, time) | Per draw or per frame |
| **Varyings / interpolants** | Outputs of the vertex (or mesh) stage, interpolated across the triangle with perspective correction | Per fragment |
| **Textures + samplers** | Images read with filtering, addressed by coordinate | Per access |
| **Storage buffers / images (UAVs)** | Arbitrary read-write resources | Per access |

A **varying** is written at each triangle vertex, and the rasterizer blends it to each fragment using barycentric weights with perspective correction. The blend of three unit normals is generally not unit length, so **interpolated normals must be renormalized** in the fragment shader. Integer varyings cannot be interpolated and must be marked `flat` (GLSL) or `nointerpolation` (HLSL).

## Shader Stages

### Vertex Shader

The vertex shader runs once per vertex. It must output a clip-space position, and it usually passes data on to the fragment stage.

```glsl
#version 460

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;   // xyz = tangent, w = bitangent sign
layout(location = 3) in vec2 inTexCoord;

layout(set = 0, binding = 0) uniform Camera {
    mat4 viewProj;
    vec3 cameraPos;
};

layout(push_constant) uniform Object {
    mat4 model;
    mat4 normalMatrix;  // inverse-transpose of model, computed on the CPU
};

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec4 vTangent;
layout(location = 3) out vec2 vTexCoord;

void main() {
    vec4 worldPos = model * vec4(inPosition, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal   = mat3(normalMatrix) * inNormal;
    vTangent  = vec4(mat3(model) * inTangent.xyz, inTangent.w);
    vTexCoord = inTexCoord;
    gl_Position = viewProj * worldPos;
}
```

`gl_Position` (HLSL `SV_Position`, WGSL `@builtin(position)`) is the contract with the fixed-function hardware. It is the homogeneous clip-space position, which the hardware clips, divides by $w$, and maps to the viewport. Normals use the **inverse-transpose** of the model matrix so that they stay perpendicular to the surface under non-uniform scale. Compute that matrix once per object on the CPU; calling `inverse()` per vertex wastes work.

### Fragment (Pixel) Shader

The fragment shader runs once per **fragment**, a candidate sample produced by rasterization. It receives the interpolated varyings and writes one or more colors, and can optionally write depth. A fragment is not yet a pixel: the depth test can still reject it, and blending can still combine it with what is already in the target.

```glsl
#version 460

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 3) in vec2 vTexCoord;

layout(set = 0, binding = 0) uniform Camera { mat4 viewProj; vec3 cameraPos; };
layout(set = 1, binding = 0) uniform sampler2D albedoTex;   // sRGB format: decoded to linear on sample
layout(set = 1, binding = 1) uniform Light { vec3 lightPos; vec3 lightColor; };

layout(location = 0) out vec4 outColor;

void main() {
    vec3 albedo = texture(albedoTex, vTexCoord).rgb;

    vec3 N = normalize(vNormal);                 // re-normalize after interpolation
    vec3 L = normalize(lightPos - vWorldPos);
    vec3 V = normalize(cameraPos - vWorldPos);
    vec3 H = normalize(L + V);

    float diffuse  = max(dot(N, L), 0.0);
    float specular = pow(max(dot(N, H), 0.0), 64.0) * step(0.0, dot(N, L));

    vec3 color = albedo * (0.03 + diffuse * lightColor) + specular * lightColor;
    outColor = vec4(color, 1.0);                 // linear; an sRGB render target encodes on write
}
```

GPUs rasterize and shade fragments in **2×2 quads**. This lets the hardware compute screen-space derivatives (`dFdx`/`dFdy`, HLSL `ddx`/`ddy`) as finite differences between neighboring lanes, and texture sampling uses those derivatives to choose a mip level. Lanes in a quad that fall outside the triangle still run as **helper invocations** so that their neighbors have derivatives. As a result, tiny triangles waste up to three quarters of their shading work, and a `discard`ed fragment does not free its quad neighbors.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="A thin triangle on a pixel grid with covered pixels and helper invocations marked">
  <rect class="w2" x="90" y="80" width="30" height="30"/>
  <rect class="w2" x="90" y="110" width="30" height="30"/>
  <rect class="w1" x="90" y="140" width="30" height="30"/>
  <rect class="w1" x="90" y="170" width="30" height="30"/>
  <rect class="w1" x="120" y="80" width="30" height="30"/>
  <rect class="w1" x="120" y="110" width="30" height="30"/>
  <rect class="w1" x="120" y="140" width="30" height="30"/>
  <rect class="w1" x="120" y="170" width="30" height="30"/>
  <rect class="w2" x="150" y="20" width="30" height="30"/>
  <rect class="w1" x="150" y="50" width="30" height="30"/>
  <rect class="w1" x="150" y="80" width="30" height="30"/>
  <rect class="w1" x="150" y="110" width="30" height="30"/>
  <rect class="w1" x="150" y="140" width="30" height="30"/>
  <rect class="w1" x="150" y="170" width="30" height="30"/>
  <rect class="w2" x="180" y="20" width="30" height="30"/>
  <rect class="w1" x="180" y="50" width="30" height="30"/>
  <rect class="w1" x="180" y="80" width="30" height="30"/>
  <rect class="w1" x="180" y="110" width="30" height="30"/>
  <rect class="w1" x="180" y="140" width="30" height="30"/>
  <rect class="w2" x="180" y="170" width="30" height="30"/>
  <rect class="w1" x="210" y="80" width="30" height="30"/>
  <rect class="w1" x="210" y="110" width="30" height="30"/>
  <rect class="w1" x="210" y="140" width="30" height="30"/>
  <rect class="w2" x="210" y="170" width="30" height="30"/>
  <rect class="w1" x="240" y="80" width="30" height="30"/>
  <rect class="w1" x="240" y="110" width="30" height="30"/>
  <rect class="w1" x="240" y="140" width="30" height="30"/>
  <rect class="w2" x="240" y="170" width="30" height="30"/>
  <rect class="w1" x="270" y="80" width="30" height="30"/>
  <rect class="w1" x="270" y="110" width="30" height="30"/>
  <rect class="w1" x="270" y="140" width="30" height="30"/>
  <rect class="w2" x="270" y="170" width="30" height="30"/>
  <rect class="w1" x="300" y="80" width="30" height="30"/>
  <rect class="w1" x="300" y="110" width="30" height="30"/>
  <rect class="w2" x="300" y="140" width="30" height="30"/>
  <rect class="w2" x="300" y="170" width="30" height="30"/>
  <rect class="w1" x="330" y="80" width="30" height="30"/>
  <rect class="w1" x="330" y="110" width="30" height="30"/>
  <rect class="w2" x="360" y="80" width="30" height="30"/>
  <rect class="w1" x="360" y="110" width="30" height="30"/>
  <rect class="w2" x="390" y="80" width="30" height="30"/>
  <rect class="w1" x="390" y="110" width="30" height="30"/>
  <rect class="w2" x="420" y="80" width="30" height="30"/>
  <rect class="w2" x="420" y="110" width="30" height="30"/>
  <path class="grid" d="M30 20V260M60 20V260M90 20V260M120 20V260M150 20V260M180 20V260M210 20V260M240 20V260M270 20V260M300 20V260M330 20V260M360 20V260M390 20V260M420 20V260M450 20V260M480 20V260M510 20V260M30 20H510M30 50H510M30 80H510M30 110H510M30 140H510M30 170H510M30 200H510M30 230H510M30 260H510"/>
  <path class="axis" d="M30 20V260M90 20V260M150 20V260M210 20V260M270 20V260M330 20V260M390 20V260M450 20V260M510 20V260M30 20H510M30 80H510M30 140H510M30 200H510M30 260H510"/>
  <circle class="head" cx="45" cy="35" r="1.6"/>
  <circle class="head" cx="45" cy="65" r="1.6"/>
  <circle class="head" cx="45" cy="95" r="1.6"/>
  <circle class="head" cx="45" cy="125" r="1.6"/>
  <circle class="head" cx="45" cy="155" r="1.6"/>
  <circle class="head" cx="45" cy="185" r="1.6"/>
  <circle class="head" cx="45" cy="215" r="1.6"/>
  <circle class="head" cx="45" cy="245" r="1.6"/>
  <circle class="head" cx="75" cy="35" r="1.6"/>
  <circle class="head" cx="75" cy="65" r="1.6"/>
  <circle class="head" cx="75" cy="95" r="1.6"/>
  <circle class="head" cx="75" cy="125" r="1.6"/>
  <circle class="head" cx="75" cy="155" r="1.6"/>
  <circle class="head" cx="75" cy="185" r="1.6"/>
  <circle class="head" cx="75" cy="215" r="1.6"/>
  <circle class="head" cx="75" cy="245" r="1.6"/>
  <circle class="head" cx="105" cy="35" r="1.6"/>
  <circle class="head" cx="105" cy="65" r="1.6"/>
  <circle class="head" cx="105" cy="95" r="1.6"/>
  <circle class="head" cx="105" cy="125" r="1.6"/>
  <circle class="head" cx="105" cy="155" r="1.6"/>
  <circle class="head" cx="105" cy="185" r="1.6"/>
  <circle class="head" cx="105" cy="215" r="1.6"/>
  <circle class="head" cx="105" cy="245" r="1.6"/>
  <circle class="head" cx="135" cy="35" r="1.6"/>
  <circle class="head" cx="135" cy="65" r="1.6"/>
  <circle class="head" cx="135" cy="95" r="1.6"/>
  <circle class="head" cx="135" cy="125" r="1.6"/>
  <circle class="head" cx="135" cy="155" r="1.6"/>
  <circle class="head" cx="135" cy="185" r="1.6"/>
  <circle class="head" cx="135" cy="215" r="1.6"/>
  <circle class="head" cx="135" cy="245" r="1.6"/>
  <circle class="head" cx="165" cy="35" r="1.6"/>
  <circle class="head" cx="165" cy="65" r="1.6"/>
  <circle class="head" cx="165" cy="95" r="1.6"/>
  <circle class="head" cx="165" cy="125" r="1.6"/>
  <circle class="head" cx="165" cy="155" r="1.6"/>
  <circle class="head" cx="165" cy="185" r="1.6"/>
  <circle class="head" cx="165" cy="215" r="1.6"/>
  <circle class="head" cx="165" cy="245" r="1.6"/>
  <circle class="head" cx="195" cy="35" r="1.6"/>
  <circle class="head" cx="195" cy="65" r="1.6"/>
  <circle class="head" cx="195" cy="95" r="1.6"/>
  <circle class="head" cx="195" cy="125" r="1.6"/>
  <circle class="head" cx="195" cy="155" r="1.6"/>
  <circle class="head" cx="195" cy="185" r="1.6"/>
  <circle class="head" cx="195" cy="215" r="1.6"/>
  <circle class="head" cx="195" cy="245" r="1.6"/>
  <circle class="head" cx="225" cy="35" r="1.6"/>
  <circle class="head" cx="225" cy="65" r="1.6"/>
  <circle class="head" cx="225" cy="95" r="1.6"/>
  <circle class="head" cx="225" cy="125" r="1.6"/>
  <circle class="head" cx="225" cy="155" r="1.6"/>
  <circle class="head" cx="225" cy="185" r="1.6"/>
  <circle class="head" cx="225" cy="215" r="1.6"/>
  <circle class="head" cx="225" cy="245" r="1.6"/>
  <circle class="head" cx="255" cy="35" r="1.6"/>
  <circle class="head" cx="255" cy="65" r="1.6"/>
  <circle class="head" cx="255" cy="95" r="1.6"/>
  <circle class="head" cx="255" cy="125" r="1.6"/>
  <circle class="head" cx="255" cy="155" r="1.6"/>
  <circle class="head" cx="255" cy="185" r="1.6"/>
  <circle class="head" cx="255" cy="215" r="1.6"/>
  <circle class="head" cx="255" cy="245" r="1.6"/>
  <circle class="head" cx="285" cy="35" r="1.6"/>
  <circle class="head" cx="285" cy="65" r="1.6"/>
  <circle class="head" cx="285" cy="95" r="1.6"/>
  <circle class="head" cx="285" cy="125" r="1.6"/>
  <circle class="head" cx="285" cy="155" r="1.6"/>
  <circle class="head" cx="285" cy="185" r="1.6"/>
  <circle class="head" cx="285" cy="215" r="1.6"/>
  <circle class="head" cx="285" cy="245" r="1.6"/>
  <circle class="head" cx="315" cy="35" r="1.6"/>
  <circle class="head" cx="315" cy="65" r="1.6"/>
  <circle class="head" cx="315" cy="95" r="1.6"/>
  <circle class="head" cx="315" cy="125" r="1.6"/>
  <circle class="head" cx="315" cy="155" r="1.6"/>
  <circle class="head" cx="315" cy="185" r="1.6"/>
  <circle class="head" cx="315" cy="215" r="1.6"/>
  <circle class="head" cx="315" cy="245" r="1.6"/>
  <circle class="head" cx="345" cy="35" r="1.6"/>
  <circle class="head" cx="345" cy="65" r="1.6"/>
  <circle class="head" cx="345" cy="95" r="1.6"/>
  <circle class="head" cx="345" cy="125" r="1.6"/>
  <circle class="head" cx="345" cy="155" r="1.6"/>
  <circle class="head" cx="345" cy="185" r="1.6"/>
  <circle class="head" cx="345" cy="215" r="1.6"/>
  <circle class="head" cx="345" cy="245" r="1.6"/>
  <circle class="head" cx="375" cy="35" r="1.6"/>
  <circle class="head" cx="375" cy="65" r="1.6"/>
  <circle class="head" cx="375" cy="95" r="1.6"/>
  <circle class="head" cx="375" cy="125" r="1.6"/>
  <circle class="head" cx="375" cy="155" r="1.6"/>
  <circle class="head" cx="375" cy="185" r="1.6"/>
  <circle class="head" cx="375" cy="215" r="1.6"/>
  <circle class="head" cx="375" cy="245" r="1.6"/>
  <circle class="head" cx="405" cy="35" r="1.6"/>
  <circle class="head" cx="405" cy="65" r="1.6"/>
  <circle class="head" cx="405" cy="95" r="1.6"/>
  <circle class="head" cx="405" cy="125" r="1.6"/>
  <circle class="head" cx="405" cy="155" r="1.6"/>
  <circle class="head" cx="405" cy="185" r="1.6"/>
  <circle class="head" cx="405" cy="215" r="1.6"/>
  <circle class="head" cx="405" cy="245" r="1.6"/>
  <circle class="head" cx="435" cy="35" r="1.6"/>
  <circle class="head" cx="435" cy="65" r="1.6"/>
  <circle class="head" cx="435" cy="95" r="1.6"/>
  <circle class="head" cx="435" cy="125" r="1.6"/>
  <circle class="head" cx="435" cy="155" r="1.6"/>
  <circle class="head" cx="435" cy="185" r="1.6"/>
  <circle class="head" cx="435" cy="215" r="1.6"/>
  <circle class="head" cx="435" cy="245" r="1.6"/>
  <circle class="head" cx="465" cy="35" r="1.6"/>
  <circle class="head" cx="465" cy="65" r="1.6"/>
  <circle class="head" cx="465" cy="95" r="1.6"/>
  <circle class="head" cx="465" cy="125" r="1.6"/>
  <circle class="head" cx="465" cy="155" r="1.6"/>
  <circle class="head" cx="465" cy="185" r="1.6"/>
  <circle class="head" cx="465" cy="215" r="1.6"/>
  <circle class="head" cx="465" cy="245" r="1.6"/>
  <circle class="head" cx="495" cy="35" r="1.6"/>
  <circle class="head" cx="495" cy="65" r="1.6"/>
  <circle class="head" cx="495" cy="95" r="1.6"/>
  <circle class="head" cx="495" cy="125" r="1.6"/>
  <circle class="head" cx="495" cy="155" r="1.6"/>
  <circle class="head" cx="495" cy="185" r="1.6"/>
  <circle class="head" cx="495" cy="215" r="1.6"/>
  <circle class="head" cx="495" cy="245" r="1.6"/>
  <path class="s8" d="M69.0 212.0L468.0 113.0L156.0 56.0Z"/>
  <rect class="w1" x="535" y="50" width="22" height="22"/>
  <text x="566" y="66">Covered:</text>
  <text class="t2" x="566" y="84">30 pixels</text>
  <rect class="w2" x="535" y="110" width="22" height="22"/>
  <text x="566" y="126">Helper lanes:</text>
  <text class="t2" x="566" y="144">14 pixels</text>
  <text class="th" x="535" y="190">44 invocations</text>
  <text class="t2" x="535" y="208">for 30 pixels</text>
</svg>
<figcaption>A pixel is covered when its centre (dot) falls inside the triangle. Heavy lines mark the 2×2 quads that are always shaded whole. This thin triangle covers 30 pixels but runs the fragment shader 44 times, an efficiency of 68%. The helper results are used for derivatives and then discarded.</figcaption>
</figure>

### Tessellation Shaders

Tessellation subdivides coarse **patches** on the GPU. It is used for terrain, displacement mapping, and smooth curved surfaces. Two programmable stages surround a fixed-function tessellator:

| Stage (GLSL / HLSL) | Runs per | Job |
|---------------------|----------|-----|
| Tessellation control / **Hull** shader | Patch (and per output control point) | Choose tessellation factors, usually from screen-space edge length; transform control points |
| Tessellator (fixed function) | Patch | Generate a grid of new vertices in the patch's parametric domain (triangle, quad, isoline) |
| Tessellation evaluation / **Domain** shader | Generated vertex | Compute the final position, for example by evaluating a Bézier surface or sampling a displacement map |

Because the factors are continuous, detail can increase smoothly without popping. Hardware tessellation performs poorly with high amplification factors on some GPUs. Newer engines often use mesh shaders or compute-based subdivision instead, and Metal exposes tessellation through a compute-driven model.

### Geometry Shader

The geometry shader runs once per primitive (point, line, or triangle) and can emit zero or more primitives, so it can **create or destroy** geometry. Typical uses are point-sprite expansion, wireframe overlays, and routing primitives to layers of a cubemap or array texture.

Its variable-sized, ordered output is hard for hardware to parallelize, so it is a well-known performance trap. Metal and WebGPU do not have it at all. Mesh shaders, compute shaders, and viewport/layer selection from the vertex shader (`gl_Layer`, `SV_RenderTargetArrayIndex`) cover its use cases.

### Compute Shader

Compute shaders leave the raster pipeline entirely. A dispatch launches a 3D grid of **workgroups** (thread groups). Invocations within a workgroup can share fast on-chip **shared memory** (HLSL `groupshared`, WGSL `var<workgroup>`) and synchronize with **barriers**. Modern renderers use compute heavily, for GPU culling, light clustering, particles, skinning, post-processing, and upscalers.

```glsl
#version 460

// 8x8 = 64 invocations: a multiple of both 32- and 64-wide hardware
layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba16f) uniform readonly  image2D srcImage;
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D dstImage;

void main() {
    ivec2 p    = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(srcImage);
    if (any(greaterThanEqual(p, size))) return;   // grid is rounded up; guard the edge

    // 3x3 box blur
    vec4 sum = vec4(0.0);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            sum += imageLoad(srcImage, clamp(p + ivec2(dx, dy), ivec2(0), size - 1));

    imageStore(dstImage, p, sum / 9.0);
}
```

The host dispatches `ceil(width / 8) × ceil(height / 8)` workgroups, using `vkCmdDispatch`, `Dispatch`, `dispatchThreadgroups`, or `dispatchWorkgroups` depending on the API. Choose a workgroup size that is a multiple of the hardware's SIMD width (64 is a safe default). For larger kernels, load a tile including a border into shared memory once rather than having each thread fetch its neighbors from memory. **Subgroup** (wave) operations such as `subgroupAdd` and `WaveActiveSum` let lanes within one warp exchange data without shared memory at all, and they are the standard building block for fast reductions and prefix sums.

### Mesh and Task Shaders

Mesh shading replaces the entire vertex, tessellation, and geometry front end with two compute-like stages. The **task** (amplification) shader decides which **meshlets** to process, typically by culling them against the frustum, the previous frame's depth pyramid, and a normal cone. The **mesh** shader then writes a small batch of vertices and triangles, commonly up to 64–128 vertices and 64–256 triangles, directly into on-chip memory for the rasterizer.

It is supported through D3D12 (Shader Model 6.5+), Vulkan (`VK_EXT_mesh_shader`), and Metal 3. Mesh shading underpins GPU-driven renderers, although UE5's Nanite rasterizes most of its small triangles in a compute shader instead.

### Ray-Tracing Shaders

Hardware ray tracing (DXR, Vulkan `VK_KHR_ray_tracing_pipeline`, Metal) adds its own set of stages. The driver schedules them around the traversal of an acceleration structure (see [3D Graphics & Rendering](3d-rendering.html#acceleration-structures)):

```mermaid
flowchart LR
    RG["Ray generation<br/>one per pixel/sample:<br/>calls TraceRay"] --> TR["Traversal<br/>(fixed function, RT cores)"]
    TR -- "custom primitive" --> IS["Intersection shader"]
    TR -- "candidate hit on<br/>non-opaque geometry" --> AH["Any-hit shader<br/>(alpha test: accept / ignore)"]
    TR -- "closest hit found" --> CH["Closest-hit shader<br/>shade, may trace more rays"]
    TR -- "nothing hit" --> MI["Miss shader<br/>sky / environment"]
    CH -. "result in payload" .-> RG
    MI -. "result in payload" .-> RG
```

Data travels between the stages in a user-defined **ray payload**. A **shader binding table** maps each geometry instance to its hit shaders.

The alternative is **inline ray tracing**: `RayQuery` in HLSL (DXR 1.1) or `GL_EXT_ray_query` in GLSL. It traces rays directly from any stage, including compute and fragment shaders, without a separate pipeline. It is often simpler and faster for shadows and ambient occlusion, where a hit only needs a yes/no answer.

**Shader execution reordering** (SER, standard in D3D12 since Shader Model 6.9) lets the application sort hit-shader work by material or hit location before shading. This reduces divergence in path tracers.

## Shading Languages

| Language | Primary targets | Compiled with / to | Notes |
|----------|-----------------|--------------------|-------|
| **GLSL** | OpenGL, Vulkan | glslang, shaderc → SPIR-V | Vulkan-flavored GLSL (`#version 450`/`460`) with `set`/`binding` layouts; GLSL ES for WebGL |
| **HLSL** | Direct3D 12, Vulkan | DXC → DXIL or SPIR-V | The most widely used language in games; HLSL 2021 added templates and operator overloading |
| **MSL** | Metal | Metal compiler → AIR | Based on C++14, and on C++17 from Metal 4, which also added tensor operations |
| **WGSL** | WebGPU | Tint (Chrome), Naga (Firefox, wgpu) → backend language | Rust-like syntax, strict typing, no preprocessor |
| **Slang** | All of the above | slangc → SPIR-V, DXIL, MSL, WGSL, GLSL, HLSL, CUDA | Largely HLSL-compatible, adding modules, generics, interfaces, and automatic differentiation; hosted by Khronos since November 2024 |

```mermaid
flowchart LR
    GLSL["GLSL"] --> glslang["glslang / shaderc"] --> SPV["SPIR-V"]
    HLSL["HLSL"] --> DXC["DXC"]
    DXC --> DXIL["DXIL"]
    DXC --> SPV
    SL["Slang"] --> slangc["slangc"]
    slangc --> SPV
    slangc --> DXIL
    slangc --> MSLo["MSL / WGSL"]
    SPV -. "SPIRV-Cross (optional)" .-> MSLo
    SPV --> DRV["Driver compiler<br/>(at pipeline creation)"]
    DXIL --> DRV
    MSLo --> DRV
    DRV --> ISA["GPU machine code (ISA)"]
```

Shaders are compiled **twice**. First the offline compiler produces a portable intermediate representation (SPIR-V, DXIL, or AIR). Then, at pipeline creation time, the driver compiles that into the GPU's native instruction set. The second step is the source of **shader compilation stutter** in PC games. Engines reduce it by collecting pipeline state objects (PSOs) ahead of time, precompiling them during loading screens, and shipping driver-side caches. Microsoft announced in 2024 that Direct3D will adopt SPIR-V as its interchange format with Shader Model 7, which would give the two major desktop APIs a common IR. Shader Model 7 had not shipped as of December 2026; the current retail version is 6.10.

### Core Types and Syntax

| Concept | GLSL | HLSL | WGSL |
|---------|------|------|------|
| Float vectors | `vec2 vec3 vec4` | `float2 float3 float4` | `vec2f vec3f vec4f` (`vec3<f32>`) |
| Half precision | `mediump` / `float16_t` (extension) | `half`, `min16float` | `f16` (optional feature) |
| Integer vectors | `ivec3`, `uvec3` | `int3`, `uint3` | `vec3i`, `vec3u` |
| Matrices | `mat3`, `mat4` | `float3x3`, `float4x4` | `mat3x3f`, `mat4x4f` |
| Texture + sampler | `sampler2D` (combined) or separate `texture2D` + `sampler` | `Texture2D` + `SamplerState` | `texture_2d<f32>` + `sampler` |
| Texture fetch | `texture(tex, uv)` | `tex.Sample(samp, uv)` | `textureSample(tex, samp, uv)` |
| Fragment entry point | `void main()` | `float4 PSMain(...) : SV_Target` | `@fragment fn fs_main(...) -> @location(0) vec4f` |
| Clip-space position | `gl_Position` | `SV_Position` | `@builtin(position)` |
| Stage linkage | `layout(location = N)` | Semantics (`TEXCOORD0`, ...) | `@location(N)` |
| Linear interpolation | `mix` | `lerp` | `mix` |
| Clamp to [0, 1] | `clamp(x, 0.0, 1.0)` | `saturate(x)` | `saturate(x)` |

**Matrix conventions** cause more cross-API bugs than anything else. Both GLSL and HLSL store matrices **column-major** in buffers by default. GLSL code conventionally multiplies `M * v` (column vectors), while a lot of HLSL code uses `mul(v, M)` (row vectors) with transposed matrices. The two conventions give the same result only if the CPU-side matrix layout matches the one the shader expects. Pick one convention per engine and document it.

### Swizzling and Vector Math

Shading languages let you reorder and replicate vector components with **swizzles**:

```glsl
vec4 c = vec4(1.0, 0.5, 0.2, 1.0);
vec3 rgb  = c.rgb;      // (1.0, 0.5, 0.2)
vec3 bgr  = c.bgr;      // (0.2, 0.5, 1.0)
vec2 xy   = c.xy;       // xyzw, rgba (and stpq in GLSL) name the same components
vec4 gray = c.gggg;     // replicate one component
c.xy = c.yx;            // swizzles are assignable (no repeated components)
```

Arithmetic on vectors works **component by component**: `a * b` multiplies element-wise. Use `dot`, `cross`, and matrix multiplication (`*` in GLSL/WGSL, `mul` in HLSL) for linear algebra.

### Essential Built-in Functions

| Function (GLSL) | Purpose |
|-----------------|---------|
| `normalize`, `length`, `distance` | Unit vector, magnitude, point distance |
| `dot`, `cross` | Dot and cross product |
| `mix(a, b, t)` | Linear interpolation |
| `clamp`, `min`, `max` | Range limiting |
| `step(edge, x)`, `smoothstep(e0, e1, x)` | Hard and smooth (Hermite) thresholds |
| `fract`, `mod`, `floor` | Tiling and periodic patterns |
| `reflect(I, N)`, `refract(I, N, eta)` | Reflection and refraction directions |
| `dFdx`, `dFdy`, `fwidth` | Screen-space derivatives (fragment stage, or compute with quad derivatives) |
| `texture`, `textureLod`, `textureGrad`, `texelFetch` | Filtered sample with automatic, explicit, or gradient-based mip; unfiltered texel load |

### Precision

GLSL ES (WebGL) has **precision qualifiers**, `highp`, `mediump`, and `lowp`, and a fragment shader must declare a default for `float`. Mobile GPUs honor them, and running at 16-bit precision can nearly double ALU throughput and halve register use. Desktop GLSL accepts the qualifiers but ignores them. HLSL uses `min16float` or native `half` (with `-enable-16bit-types`), and WGSL has an optional `f16` feature.

Colors, UVs over small textures, and normalized directions usually tolerate 16-bit precision. World positions, depth, and UVs over large textures do not.

## Physically Based Shading

**Physically based rendering (PBR)** evaluates a reflectance model grounded in optics, so a material looks right under any lighting and does not need retuning for each scene. It rests on three ideas:

1. **Energy conservation.** A surface cannot reflect more light than it receives.
2. **Microfacet theory.** Roughness is modeled as the statistical distribution of tiny mirror facets.
3. **The metal/dielectric split.** Metals reflect only specularly, with tinted reflections. Dielectrics (non-metals) have untinted specular reflection plus a diffuse term.

### The Rendering Equation

Shading approximates the **rendering equation** (Kajiya, 1986). Outgoing radiance is emitted radiance plus the incoming radiance integrated over the hemisphere, weighted by the BRDF $f_r$ and by the cosine of the angle of incidence:

$$L_o(\mathbf{v}) = L_e(\mathbf{v}) + \int_{\Omega} f_r(\mathbf{l}, \mathbf{v}) \, L_i(\mathbf{l}) \, (\mathbf{n} \cdot \mathbf{l}) \, d\omega_{\mathbf{l}}$$

For a punctual light (point, spot, or directional), the integral becomes a single term:

$$L_o = f_r(\mathbf{l}, \mathbf{v}) \, E_\ell \, \max(0, \mathbf{n} \cdot \mathbf{l})$$

Here $E_\ell$ is the irradiance the light delivers on a plane perpendicular to $\mathbf{l}$. Engines often fold the $1/\pi$ of the diffuse term into the light's units, which is why some tutorials seem to omit it. Environment and indirect light come from [image-based lighting](#image-based-lighting) or from the GI techniques in [3D Graphics & Rendering](3d-rendering.html#global-illumination).

### The Cook-Torrance BRDF

Picture a rough surface as a field of microscopic mirrors. For a given light and viewer, only the mirrors tilted exactly halfway between the two, along $\mathbf{h}$, send light to the eye. The specular term therefore asks three questions: how many facets point along $\mathbf{h}$ ($D$), how much each one reflects ($F$), and how many are visible to both light and viewer ($G$). The denominator converts from facet area to surface area.

The standard specular model is the **Cook-Torrance** microfacet BRDF:

$$f_{\text{spec}}(\mathbf{l}, \mathbf{v}) = \frac{D(\mathbf{h}) \, F(\mathbf{v}, \mathbf{h}) \, G(\mathbf{l}, \mathbf{v})}{4 \, (\mathbf{n} \cdot \mathbf{l}) \, (\mathbf{n} \cdot \mathbf{v})}, \qquad \mathbf{h} = \frac{\mathbf{l} + \mathbf{v}}{\lVert \mathbf{l} + \mathbf{v} \rVert}$$

| Term | Models | Standard choice |
|------|--------|-----------------|
| $D$: normal distribution | Fraction of microfacets oriented along $\mathbf{h}$; controls the highlight's size and tail | GGX / Trowbridge-Reitz |
| $F$: Fresnel | Reflectance rising toward 1 at grazing angles | Schlick's approximation |
| $G$: shadowing-masking | Microfacets blocking light and view at grazing angles | Smith, GGX-matched; height-correlated form preferred |

With $\alpha = \text{roughness}^2$ (the perceptual-to-linear remap popularized by Disney and Epic), the GGX distribution and Schlick's Fresnel term are:

$$D_{\text{GGX}}(\mathbf{h}) = \frac{\alpha^2}{\pi \left( (\mathbf{n} \cdot \mathbf{h})^2 (\alpha^2 - 1) + 1 \right)^2}$$

$$F_{\text{Schlick}}(\mathbf{v}, \mathbf{h}) = F_0 + (1 - F_0) \left( 1 - \mathbf{v} \cdot \mathbf{h} \right)^5$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 345" role="img" aria-label="Left: GGX distribution against half-vector angle for four roughness values. Right: Fresnel reflectance against angle">
  <path class="grid" d="M62.0 300.0L342.0 300.0"/>
  <text class="t2" x="54" y="304" text-anchor="end">0.01</text>
  <path class="grid" d="M62.0 250.0L342.0 250.0"/>
  <text class="t2" x="54" y="254" text-anchor="end">0.1</text>
  <path class="grid" d="M62.0 200.0L342.0 200.0"/>
  <text class="t2" x="54" y="204" text-anchor="end">1</text>
  <path class="grid" d="M62.0 150.0L342.0 150.0"/>
  <text class="t2" x="54" y="154" text-anchor="end">10</text>
  <path class="grid" d="M62.0 100.0L342.0 100.0"/>
  <text class="t2" x="54" y="104" text-anchor="end">100</text>
  <path class="grid" d="M62.0 50.0L342.0 50.0"/>
  <text class="t2" x="54" y="54" text-anchor="end">1000</text>
  <path class="grid" d="M62.0 50.0L62.0 300.0"/>
  <text class="t2" x="62" y="318" text-anchor="middle">0°</text>
  <path class="grid" d="M132.0 50.0L132.0 300.0"/>
  <text class="t2" x="132" y="318" text-anchor="middle">15°</text>
  <path class="grid" d="M202.0 50.0L202.0 300.0"/>
  <text class="t2" x="202" y="318" text-anchor="middle">30°</text>
  <path class="grid" d="M272.0 50.0L272.0 300.0"/>
  <text class="t2" x="272" y="318" text-anchor="middle">45°</text>
  <path class="grid" d="M342.0 50.0L342.0 300.0"/>
  <text class="t2" x="342" y="318" text-anchor="middle">60°</text>
  <path class="axis" d="M62 50V300H342"/>
  <text class="t2" x="202" y="338" text-anchor="middle">angle between h and n</text>
  <text class="t2" x="22" y="36">GGX distribution D</text>
  <path class="s1" d="M62.0 85.1L64.3 87.1L66.7 92.6L69.0 100.5L71.3 109.6L73.7 119.1L76.0 128.3L78.3 137.3L80.7 145.7L83.0 153.6L85.3 161.0L87.7 167.9L90.0 174.4L92.3 180.5L94.7 186.2L97.0 191.6L99.3 196.7L101.7 201.6L104.0 206.2L106.3 210.6L108.7 214.8L111.0 218.8L113.3 222.6L115.7 226.2L118.0 229.7L120.3 233.1L122.7 236.4L125.0 239.5L127.3 242.5L129.7 245.4L132.0 248.2L134.3 250.9L136.7 253.6L139.0 256.1L141.3 258.6L143.7 261.0L146.0 263.3L148.3 265.6L150.7 267.8L153.0 269.9L155.3 272.0L157.7 274.0L160.0 276.0L162.3 277.9L164.7 279.8L167.0 281.6L169.3 283.4L171.7 285.2L174.0 286.9L176.3 288.5L178.7 290.2L181.0 291.8L183.3 293.3L185.7 294.8L188.0 296.3L190.3 297.8L192.7 299.2"/>
  <path class="s2" d="M62.0 145.3L64.3 145.4L66.7 145.8L69.0 146.4L71.3 147.2L73.7 148.3L76.0 149.6L78.3 151.0L80.7 152.6L83.0 154.4L85.3 156.3L87.7 158.3L90.0 160.4L92.3 162.5L94.7 164.7L97.0 167.0L99.3 169.3L101.7 171.6L104.0 173.9L106.3 176.2L108.7 178.5L111.0 180.8L113.3 183.0L115.7 185.3L118.0 187.5L120.3 189.7L122.7 191.9L125.0 194.0L127.3 196.2L129.7 198.2L132.0 200.3L134.3 202.3L136.7 204.3L139.0 206.2L141.3 208.1L143.7 210.0L146.0 211.9L148.3 213.7L150.7 215.5L153.0 217.2L155.3 218.9L157.7 220.6L160.0 222.3L162.3 223.9L164.7 225.5L167.0 227.1L169.3 228.6L171.7 230.1L174.0 231.6L176.3 233.0L178.7 234.5L181.0 235.9L183.3 237.3L185.7 238.6L188.0 239.9L190.3 241.2L192.7 242.5L195.0 243.8L197.3 245.0L199.7 246.3L202.0 247.5L204.3 248.6L206.7 249.8L209.0 250.9L211.3 252.0L213.7 253.1L216.0 254.2L218.3 255.3L220.7 256.3L223.0 257.4L225.3 258.4L227.7 259.4L230.0 260.3L232.3 261.3L234.7 262.3L237.0 263.2L239.3 264.1L241.7 265.0L244.0 265.9L246.3 266.8L248.7 267.6L251.0 268.5L253.3 269.3L255.7 270.1L258.0 270.9L260.3 271.7L262.7 272.5L265.0 273.2L267.3 274.0L269.7 274.7L272.0 275.4L274.3 276.2L276.7 276.9L279.0 277.5L281.3 278.2L283.7 278.9L286.0 279.6L288.3 280.2L290.7 280.8L293.0 281.5L295.3 282.1L297.7 282.7L300.0 283.3L302.3 283.9L304.7 284.4L307.0 285.0L309.3 285.5L311.7 286.1L314.0 286.6L316.3 287.1L318.7 287.7L321.0 288.2L323.3 288.7L325.7 289.2L328.0 289.6L330.3 290.1L332.7 290.6L335.0 291.0L337.3 291.5L339.7 291.9L342.0 292.3"/>
  <path class="s3" d="M62.0 193.9L64.3 193.9L66.7 193.9L69.0 194.0L71.3 194.0L73.7 194.1L76.0 194.3L78.3 194.4L80.7 194.5L83.0 194.7L85.3 194.9L87.7 195.1L90.0 195.4L92.3 195.6L94.7 195.9L97.0 196.2L99.3 196.5L101.7 196.8L104.0 197.1L106.3 197.5L108.7 197.8L111.0 198.2L113.3 198.6L115.7 199.0L118.0 199.4L120.3 199.9L122.7 200.3L125.0 200.8L127.3 201.3L129.7 201.7L132.0 202.2L134.3 202.7L136.7 203.2L139.0 203.8L141.3 204.3L143.7 204.8L146.0 205.3L148.3 205.9L150.7 206.4L153.0 207.0L155.3 207.6L157.7 208.1L160.0 208.7L162.3 209.3L164.7 209.8L167.0 210.4L169.3 211.0L171.7 211.6L174.0 212.2L176.3 212.7L178.7 213.3L181.0 213.9L183.3 214.5L185.7 215.1L188.0 215.7L190.3 216.3L192.7 216.9L195.0 217.4L197.3 218.0L199.7 218.6L202.0 219.2L204.3 219.8L206.7 220.3L209.0 220.9L211.3 221.5L213.7 222.1L216.0 222.6L218.3 223.2L220.7 223.8L223.0 224.3L225.3 224.9L227.7 225.4L230.0 226.0L232.3 226.5L234.7 227.0L237.0 227.6L239.3 228.1L241.7 228.6L244.0 229.2L246.3 229.7L248.7 230.2L251.0 230.7L253.3 231.2L255.7 231.7L258.0 232.2L260.3 232.7L262.7 233.2L265.0 233.7L267.3 234.1L269.7 234.6L272.0 235.1L274.3 235.5L276.7 236.0L279.0 236.5L281.3 236.9L283.7 237.3L286.0 237.8L288.3 238.2L290.7 238.6L293.0 239.1L295.3 239.5L297.7 239.9L300.0 240.3L302.3 240.7L304.7 241.1L307.0 241.5L309.3 241.9L311.7 242.2L314.0 242.6L316.3 243.0L318.7 243.3L321.0 243.7L323.3 244.1L325.7 244.4L328.0 244.7L330.3 245.1L332.7 245.4L335.0 245.7L337.3 246.1L339.7 246.4L342.0 246.7"/>
  <path class="s4" d="M62.0 224.9L64.3 224.9L66.7 224.9L69.0 224.9L71.3 224.9L73.7 224.9L76.0 224.9L78.3 224.9L80.7 224.9L83.0 224.9L85.3 224.9L87.7 224.9L90.0 224.9L92.3 224.9L94.7 224.9L97.0 224.9L99.3 224.9L101.7 224.9L104.0 224.9L106.3 224.9L108.7 224.9L111.0 224.9L113.3 224.9L115.7 224.9L118.0 224.9L120.3 224.9L122.7 224.9L125.0 224.9L127.3 224.9L129.7 224.9L132.0 224.9L134.3 224.9L136.7 224.9L139.0 224.9L141.3 224.9L143.7 224.9L146.0 224.9L148.3 224.9L150.7 224.9L153.0 224.9L155.3 224.9L157.7 224.9L160.0 224.9L162.3 224.9L164.7 224.9L167.0 224.9L169.3 224.9L171.7 224.9L174.0 224.9L176.3 224.9L178.7 224.9L181.0 224.9L183.3 224.9L185.7 224.9L188.0 224.9L190.3 224.9L192.7 224.9L195.0 224.9L197.3 224.9L199.7 224.9L202.0 224.9L204.3 224.9L206.7 224.9L209.0 224.9L211.3 224.9L213.7 224.9L216.0 224.9L218.3 224.9L220.7 224.9L223.0 224.9L225.3 224.9L227.7 224.9L230.0 224.9L232.3 224.9L234.7 224.9L237.0 224.9L239.3 224.9L241.7 224.9L244.0 224.9L246.3 224.9L248.7 224.9L251.0 224.9L253.3 224.9L255.7 224.9L258.0 224.9L260.3 224.9L262.7 224.9L265.0 224.9L267.3 224.9L269.7 224.9L272.0 224.9L274.3 224.9L276.7 224.9L279.0 224.9L281.3 224.9L283.7 224.9L286.0 224.9L288.3 224.9L290.7 224.9L293.0 224.9L295.3 224.9L297.7 224.9L300.0 224.9L302.3 224.9L304.7 224.9L307.0 224.9L309.3 224.9L311.7 224.9L314.0 224.9L316.3 224.9L318.7 224.9L321.0 224.9L323.3 224.9L325.7 224.9L328.0 224.9L330.3 224.9L332.7 224.9L335.0 224.9L337.3 224.9L339.7 224.9L342.0 224.9"/>
  <text x="77" y="96">roughness 0.2</text>
  <text x="99" y="147">0.4</text>
  <text x="305" y="266">0.7</text>
  <text x="305" y="218">1.0</text>
  <path class="grid" d="M430.0 300.0L700.0 300.0"/>
  <text class="t2" x="422" y="304" text-anchor="end">0</text>
  <path class="grid" d="M430.0 175.0L700.0 175.0"/>
  <text class="t2" x="422" y="179" text-anchor="end">0.5</text>
  <path class="grid" d="M430.0 50.0L700.0 50.0"/>
  <text class="t2" x="422" y="54" text-anchor="end">1</text>
  <path class="grid" d="M430.0 50.0L430.0 300.0"/>
  <text class="t2" x="430" y="318" text-anchor="middle">0°</text>
  <path class="grid" d="M520.0 50.0L520.0 300.0"/>
  <text class="t2" x="520" y="318" text-anchor="middle">30°</text>
  <path class="grid" d="M610.0 50.0L610.0 300.0"/>
  <text class="t2" x="610" y="318" text-anchor="middle">60°</text>
  <path class="grid" d="M700.0 50.0L700.0 300.0"/>
  <text class="t2" x="700" y="318" text-anchor="middle">90°</text>
  <path class="axis" d="M430 50V300H700"/>
  <text class="t2" x="565" y="338" text-anchor="middle">angle between v and h</text>
  <text class="t2" x="390" y="36">reflectance F</text>
  <path class="axis dash" d="M430.0 290.0L431.5 290.0L433.0 290.0L434.5 290.0L436.0 290.0L437.5 290.0L439.0 290.0L440.5 290.0L442.0 290.0L443.5 290.0L445.0 290.0L446.5 290.0L448.0 290.0L449.5 290.0L451.0 290.0L452.5 290.0L454.0 290.0L455.5 290.0L457.0 290.0L458.5 290.0L460.0 290.0L461.5 290.0L463.0 290.0L464.5 290.0L466.0 290.0L467.5 290.0L469.0 290.0L470.5 290.0L472.0 290.0L473.5 290.0L475.0 290.0L476.5 290.0L478.0 290.0L479.5 290.0L481.0 290.0L482.5 290.0L484.0 290.0L485.5 290.0L487.0 289.9L488.5 289.9L490.0 289.9L491.5 289.9L493.0 289.9L494.5 289.9L496.0 289.9L497.5 289.9L499.0 289.9L500.5 289.9L502.0 289.9L503.5 289.8L505.0 289.8L506.5 289.8L508.0 289.8L509.5 289.8L511.0 289.8L512.5 289.7L514.0 289.7L515.5 289.7L517.0 289.7L518.5 289.6L520.0 289.6L521.5 289.6L523.0 289.6L524.5 289.5L526.0 289.5L527.5 289.5L529.0 289.4L530.5 289.4L532.0 289.3L533.5 289.3L535.0 289.2L536.5 289.2L538.0 289.1L539.5 289.1L541.0 289.0L542.5 288.9L544.0 288.9L545.5 288.8L547.0 288.7L548.5 288.7L550.0 288.6L551.5 288.5L553.0 288.4L554.5 288.3L556.0 288.2L557.5 288.1L559.0 288.0L560.5 287.8L562.0 287.7L563.5 287.6L565.0 287.4L566.5 287.3L568.0 287.1L569.5 287.0L571.0 286.8L572.5 286.6L574.0 286.4L575.5 286.2L577.0 286.0L578.5 285.8L580.0 285.6L581.5 285.3L583.0 285.1L584.5 284.8L586.0 284.5L587.5 284.3L589.0 284.0L590.5 283.6L592.0 283.3L593.5 282.9L595.0 282.6L596.5 282.2L598.0 281.8L599.5 281.3L601.0 280.9L602.5 280.4L604.0 279.9L605.5 279.4L607.0 278.9L608.5 278.3L610.0 277.7L611.5 277.1L613.0 276.4L614.5 275.7L616.0 275.0L617.5 274.3L619.0 273.5L620.5 272.6L622.0 271.7L623.5 270.8L625.0 269.9L626.5 268.9L628.0 267.8L629.5 266.7L631.0 265.5L632.5 264.3L634.0 263.0L635.5 261.7L637.0 260.3L638.5 258.8L640.0 257.2L641.5 255.6L643.0 253.9L644.5 252.1L646.0 250.2L647.5 248.2L649.0 246.2L650.5 244.0L652.0 241.7L653.5 239.3L655.0 236.7L656.5 234.1L658.0 231.3L659.5 228.3L661.0 225.3L662.5 222.0L664.0 218.6L665.5 215.0L667.0 211.2L668.5 207.3L670.0 203.1L671.5 198.7L673.0 194.0L674.5 189.2L676.0 184.0L677.5 178.6L679.0 172.9L680.5 166.9L682.0 160.5L683.5 153.9L685.0 146.8L686.5 139.4L688.0 131.5L689.5 123.2L691.0 114.4L692.5 105.1L694.0 95.3L695.5 84.9L697.0 74.0L698.5 62.3L700.0 50.3"/>
  <path class="s1" d="M430.0 290.0L431.5 290.0L433.0 290.0L434.5 290.0L436.0 290.0L437.5 290.0L439.0 290.0L440.5 290.0L442.0 290.0L443.5 290.0L445.0 290.0L446.5 290.0L448.0 290.0L449.5 290.0L451.0 290.0L452.5 290.0L454.0 290.0L455.5 290.0L457.0 290.0L458.5 290.0L460.0 290.0L461.5 290.0L463.0 290.0L464.5 290.0L466.0 290.0L467.5 290.0L469.0 290.0L470.5 290.0L472.0 290.0L473.5 290.0L475.0 290.0L476.5 290.0L478.0 290.0L479.5 290.0L481.0 290.0L482.5 290.0L484.0 290.0L485.5 290.0L487.0 290.0L488.5 290.0L490.0 290.0L491.5 290.0L493.0 290.0L494.5 290.0L496.0 290.0L497.5 290.0L499.0 290.0L500.5 290.0L502.0 290.0L503.5 290.0L505.0 290.0L506.5 290.0L508.0 290.0L509.5 290.0L511.0 290.0L512.5 290.0L514.0 290.0L515.5 290.0L517.0 290.0L518.5 290.0L520.0 290.0L521.5 290.0L523.0 290.0L524.5 290.0L526.0 290.0L527.5 290.0L529.0 290.0L530.5 290.0L532.0 290.0L533.5 290.0L535.0 290.0L536.5 289.9L538.0 289.9L539.5 289.9L541.0 289.9L542.5 289.9L544.0 289.9L545.5 289.9L547.0 289.9L548.5 289.9L550.0 289.8L551.5 289.8L553.0 289.8L554.5 289.8L556.0 289.7L557.5 289.7L559.0 289.7L560.5 289.6L562.0 289.6L563.5 289.5L565.0 289.5L566.5 289.4L568.0 289.4L569.5 289.3L571.0 289.2L572.5 289.1L574.0 289.0L575.5 289.0L577.0 288.8L578.5 288.7L580.0 288.6L581.5 288.5L583.0 288.3L584.5 288.2L586.0 288.0L587.5 287.8L589.0 287.6L590.5 287.4L592.0 287.1L593.5 286.9L595.0 286.6L596.5 286.3L598.0 286.0L599.5 285.7L601.0 285.3L602.5 284.9L604.0 284.5L605.5 284.0L607.0 283.6L608.5 283.0L610.0 282.5L611.5 281.9L613.0 281.3L614.5 280.6L616.0 279.9L617.5 279.2L619.0 278.4L620.5 277.5L622.0 276.6L623.5 275.6L625.0 274.6L626.5 273.5L628.0 272.4L629.5 271.1L631.0 269.9L632.5 268.5L634.0 267.0L635.5 265.5L637.0 263.9L638.5 262.2L640.0 260.4L641.5 258.5L643.0 256.5L644.5 254.4L646.0 252.2L647.5 249.9L649.0 247.4L650.5 244.8L652.0 242.1L653.5 239.3L655.0 236.3L656.5 233.2L658.0 229.9L659.5 226.5L661.0 222.9L662.5 219.1L664.0 215.2L665.5 211.0L667.0 206.7L668.5 202.2L670.0 197.5L671.5 192.6L673.0 187.5L674.5 182.1L676.0 176.6L677.5 170.7L679.0 164.7L680.5 158.4L682.0 151.8L683.5 145.0L685.0 137.9L686.5 130.5L688.0 122.8L689.5 114.8L691.0 106.6L692.5 98.0L694.0 89.1L695.5 79.8L697.0 70.2L698.5 60.3L700.0 50.0"/>
  <path class="s4" d="M430.0 100.0L431.5 100.0L433.0 100.0L434.5 100.0L436.0 100.0L437.5 100.0L439.0 100.0L440.5 100.0L442.0 100.0L443.5 100.0L445.0 100.0L446.5 100.0L448.0 100.0L449.5 100.0L451.0 100.0L452.5 100.0L454.0 100.0L455.5 100.0L457.0 100.0L458.5 100.0L460.0 100.0L461.5 100.0L463.0 100.0L464.5 100.0L466.0 100.0L467.5 100.0L469.0 100.0L470.5 100.0L472.0 100.0L473.5 100.0L475.0 100.0L476.5 100.0L478.0 100.0L479.5 100.0L481.0 100.0L482.5 100.0L484.0 100.0L485.5 100.0L487.0 100.0L488.5 100.0L490.0 100.0L491.5 100.0L493.0 100.0L494.5 100.0L496.0 100.0L497.5 100.0L499.0 100.0L500.5 100.0L502.0 100.0L503.5 100.0L505.0 100.0L506.5 100.0L508.0 100.0L509.5 100.0L511.0 100.0L512.5 100.0L514.0 100.0L515.5 100.0L517.0 100.0L518.5 100.0L520.0 100.0L521.5 100.0L523.0 100.0L524.5 100.0L526.0 100.0L527.5 100.0L529.0 100.0L530.5 100.0L532.0 100.0L533.5 100.0L535.0 100.0L536.5 100.0L538.0 100.0L539.5 100.0L541.0 100.0L542.5 100.0L544.0 100.0L545.5 100.0L547.0 100.0L548.5 100.0L550.0 100.0L551.5 100.0L553.0 100.0L554.5 100.0L556.0 99.9L557.5 99.9L559.0 99.9L560.5 99.9L562.0 99.9L563.5 99.9L565.0 99.9L566.5 99.9L568.0 99.9L569.5 99.9L571.0 99.8L572.5 99.8L574.0 99.8L575.5 99.8L577.0 99.8L578.5 99.7L580.0 99.7L581.5 99.7L583.0 99.7L584.5 99.6L586.0 99.6L587.5 99.5L589.0 99.5L590.5 99.5L592.0 99.4L593.5 99.4L595.0 99.3L596.5 99.2L598.0 99.2L599.5 99.1L601.0 99.0L602.5 98.9L604.0 98.9L605.5 98.8L607.0 98.7L608.5 98.6L610.0 98.4L611.5 98.3L613.0 98.2L614.5 98.0L616.0 97.9L617.5 97.7L619.0 97.6L620.5 97.4L622.0 97.2L623.5 97.0L625.0 96.8L626.5 96.6L628.0 96.3L629.5 96.1L631.0 95.8L632.5 95.5L634.0 95.2L635.5 94.9L637.0 94.6L638.5 94.2L640.0 93.8L641.5 93.4L643.0 93.0L644.5 92.6L646.0 92.1L647.5 91.6L649.0 91.1L650.5 90.6L652.0 90.0L653.5 89.4L655.0 88.8L656.5 88.2L658.0 87.5L659.5 86.8L661.0 86.0L662.5 85.2L664.0 84.4L665.5 83.6L667.0 82.7L668.5 81.7L670.0 80.7L671.5 79.7L673.0 78.6L674.5 77.5L676.0 76.4L677.5 75.2L679.0 73.9L680.5 72.6L682.0 71.2L683.5 69.8L685.0 68.3L686.5 66.8L688.0 65.2L689.5 63.5L691.0 61.8L692.5 60.0L694.0 58.1L695.5 56.2L697.0 54.2L698.5 52.1L700.0 50.0"/>
  <text x="442" y="88">metal, F₀ = 0.8</text>
  <text x="442" y="278">glass or plastic, F₀ = 0.04</text>
</svg>
<figcaption>Left: the GGX distribution on a log scale. Going from roughness 1.0 to 0.2 raises the peak from 0.32 to 199, a factor of 625, while the total projected facet area stays fixed. The long tail is what gives real highlights their glow. Right: Schlick’s approximation (solid) against the exact Fresnel equations for index 1.5 (dashed). Everything becomes a mirror at grazing angles, dielectrics most dramatically.</figcaption>
</figure>

$F_0$ is the reflectance at normal incidence. It is about 0.04 for common dielectrics (index of refraction about 1.5) and equals the base color for metals. The **metallic** parameter interpolates $F_0$ between those two values and fades out the diffuse term, because metals have no diffuse reflection.

{% include lab.html id="brdf" title="Cook-Torrance BRDF" caption="Drag on the sphere to move the light. Raise the roughness and the highlight spreads and dims, because the same energy covers a wider lobe. Set metalness to 0 to see the diffuse term return and the specular colour go neutral. The plot is the lobe at the centre of the sphere: with the light far to one side and high roughness, its peak lies beyond the mirror angle. The energy readout is for the current light angle, so it differs from the head-on figures in the text below unless the light is straight on." %}

### The Metallic-Roughness Workflow

Most engines, and glTF 2.0, parameterize materials with these maps:

| Map | Range | Meaning |
|-----|-------|---------|
| **Base color** | RGB (sRGB-encoded) | Diffuse albedo for dielectrics; $F_0$ for metals |
| **Metallic** | 0–1 | 0 = dielectric, 1 = metal; intermediate values only for blending at edges and dirt |
| **Roughness** | 0–1 | Perceptual roughness: 0 = mirror, 1 = fully rough |
| **Normal** | RGB (linear, tangent space) | Per-pixel normal perturbation |
| **Ambient occlusion** | 0–1 | Baked occlusion of *indirect* light only |
| **Emissive** | RGB | Light the surface emits |

Layered extensions add clearcoat, sheen (cloth), transmission and volume (glass, liquids), iridescence, and anisotropy (glTF `KHR_materials_*`; UE5 Substrate; OpenPBR).

### GLSL Implementation

```glsl
const float PI = 3.14159265359;

// GGX / Trowbridge-Reitz NDF. a = roughness^2
float D_GGX(float NdotH, float a) {
    float a2 = a * a;
    float d  = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// Height-correlated Smith visibility term.
// Returns V = G / (4 * NdotL * NdotV), so the 4*NdotL*NdotV denominator is already folded in.
float V_SmithGGXCorrelated(float NdotV, float NdotL, float a) {
    float a2 = a * a;
    float ggxV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float ggxL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return 0.5 / (ggxV + ggxL);
}

vec3 F_Schlick(float VdotH, vec3 F0) {
    return F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
}

// Radiance reflected toward V from one punctual light of color/intensity lightColor.
vec3 shadePBR(vec3 N, vec3 V, vec3 L, vec3 baseColor,
              float metallic, float perceptualRoughness, vec3 lightColor) {
    vec3  H     = normalize(V + L);
    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    float NdotV = abs(dot(N, V)) + 1e-5;        // avoid artifacts at silhouettes
    float NdotH = clamp(dot(N, H), 0.0, 1.0);
    float VdotH = clamp(dot(V, H), 0.0, 1.0);

    float a  = max(perceptualRoughness * perceptualRoughness, 1e-3);
    vec3  F0 = mix(vec3(0.04), baseColor, metallic);

    vec3 F  = F_Schlick(VdotH, F0);
    vec3 Fr = D_GGX(NdotH, a) * V_SmithGGXCorrelated(NdotV, NdotL, a) * F;

    // Energy split: light reflected specularly is not also diffused; metals have no diffuse.
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 Fd = kD * baseColor / PI;               // Lambertian diffuse

    return (Fd + Fr) * lightColor * NdotL;
}
```

The height-correlated Smith term (used by Filament, Frostbite, and others) is more accurate than multiplying two independent Schlick-GGX factors. The older separable form, with $k = (\text{roughness} + 1)^2 / 8$ from Epic's 2013 course notes, still appears in many tutorials. A single-scattering microfacet BRDF also *loses* energy at high roughness, because light that bounces between microfacets is dropped. The loss is large: with a perfectly reflective surface ($F = 1$) viewed head-on, this BRDF returns 99% of the light at roughness 0.3, 92% at 0.5, 56% at 0.8, and only 31% at 1.0. Production shaders add a **multiple-scattering energy compensation** term, looked up from the same LUT used for image-based lighting, so rough metals do not look too dark.

### Image-Based Lighting

Direct lights alone leave PBR materials looking flat. **Image-based lighting (IBL)** treats an HDR environment map (a cubemap) as light arriving from every direction. The integral is precomputed with the **split-sum approximation** (Karis, 2013):

- **Diffuse:** an irradiance map, or 9 spherical-harmonic coefficients, sampled by the normal $\mathbf{n}$.
- **Specular:** a **prefiltered environment map**, whose mip levels are convolved with the GGX lobe for increasing roughness. It is sampled along the reflection vector $\mathbf{r} = \operatorname{reflect}(-\mathbf{v}, \mathbf{n})$ at a mip chosen by roughness. The result is multiplied by a 2D **BRDF LUT** indexed by $(\mathbf{n} \cdot \mathbf{v}, \text{roughness})$, which returns a scale and bias to apply to $F_0$.

```glsl
vec3 R        = reflect(-V, N);
vec3 prefilt  = textureLod(prefilteredEnv, R, roughness * maxMip).rgb;
vec2 envBRDF  = texture(brdfLUT, vec2(NdotV, roughness)).rg;
vec3 specIBL  = prefilt * (F0 * envBRDF.x + envBRDF.y);
vec3 diffIBL  = texture(irradianceMap, N).rgb * baseColor * (1.0 - metallic);
vec3 ambient  = (diffIBL + specIBL) * ao;
```

## Common Effects

### Normal Mapping

A **normal map** stores a perturbed normal for each texel, so a flat triangle picks up light as if it had fine surface detail. It costs no extra geometry. The normals are stored in **tangent space**, relative to the surface, which is why normal maps look mostly blue: the unperturbed normal $(0, 0, 1)$ encodes to $(0.5, 0.5, 1.0)$.

The shader rotates the sampled normal into world space with the **TBN** matrix (tangent, bitangent, normal). The bitangent is reconstructed from the normal, the tangent, and a handedness sign stored in `tangent.w`, following the **MikkTSpace** convention that Blender, Substance, Unreal, Unity, and glTF all use. Baking tools and the renderer must use the same tangent basis, or seams and lighting errors appear. The code below re-orthogonalizes per pixel, which is common and close; an exact match to a MikkTSpace bake uses the interpolated normal and tangent without normalizing them, and normalizes only the final result.

```glsl
vec3 n = normalize(vNormal);
vec3 t = normalize(vTangent.xyz - n * dot(n, vTangent.xyz));  // Gram-Schmidt re-orthogonalize
vec3 b = cross(n, t) * vTangent.w;                             // handedness from tangent.w
mat3 TBN = mat3(t, b, n);

vec3 nTS = texture(normalMap, vTexCoord).xyz * 2.0 - 1.0;      // normal map must be sampled as LINEAR
// For two-channel (BC5) normal maps: nTS.z = sqrt(max(0.0, 1.0 - dot(nTS.xy, nTS.xy)));
vec3 N = normalize(TBN * nTS);
```

Normal maps come in two green-channel conventions: **OpenGL-style (Y+)**, used by glTF, Blender, and Unity, and **DirectX-style (Y−)**, used by Unreal. Importing a map with the wrong one inverts the lighting of every bump.

### Parallax Occlusion Mapping

Normal mapping changes lighting but not apparent depth: silhouettes and parallax stay flat. **Parallax mapping** offsets the texture coordinate along the view direction according to a height map. **Parallax occlusion mapping (POM)** ray-marches the height field for each pixel, which gives convincing depth and self-occlusion, at the cost of many texture reads.

```glsl
// viewTS: surface-to-eye direction in tangent space. depthMap: 0 = surface top, 1 = deepest.
vec2 parallaxOcclusion(sampler2D depthMap, vec2 uv, vec3 viewTS, float heightScale) {
    const int   MAX_LAYERS = 32;
    float numLayers  = mix(float(MAX_LAYERS), 8.0, abs(viewTS.z)); // more steps at grazing angles
    float layerDepth = 1.0 / numLayers;
    vec2  deltaUV    = (viewTS.xy / viewTS.z) * heightScale / numLayers;

    // Take derivatives once, outside the loop: the loop is divergent, so implicit-LOD
    // sampling inside it would have undefined mip selection.
    vec2 dx = dFdx(uv), dy = dFdy(uv);

    vec2  currUV    = uv;
    float currLayer = 0.0;
    float currDepth = textureGrad(depthMap, currUV, dx, dy).r;

    for (int i = 0; i < MAX_LAYERS && currLayer < currDepth; ++i) {
        currUV    -= deltaUV;
        currDepth  = textureGrad(depthMap, currUV, dx, dy).r;
        currLayer += layerDepth;
    }

    // Linearly interpolate between the last two layers to hide stepping.
    vec2  prevUV = currUV + deltaUV;
    float after  = currDepth - currLayer;
    float before = textureGrad(depthMap, prevUV, dx, dy).r - (currLayer - layerDepth);
    float w      = after / (after - before);
    return mix(currUV, prevUV, w);
}
```

When the budget allows, real displacement through tessellation, or dense Nanite-style geometry, has replaced POM for large surfaces. POM is still common for small details such as bricks, cobblestones, and decals.

### Full-Screen Passes and Post-Processing

Post-processing effects filter the rendered image: bloom, depth of field, motion blur, SSAO, color grading, and tone mapping. Most engines now implement them as compute dispatches. When a fragment shader is used, the standard approach is a single **full-screen triangle** generated from the vertex index, with no vertex buffer bound. It is cheaper than a two-triangle quad because it avoids the helper-lane waste along the quad's diagonal seam.

```glsl
// Vertex shader: draw 3 vertices, no vertex buffer. (Vulkan; use gl_VertexID in OpenGL.)
layout(location = 0) out vec2 vUV;
void main() {
    vUV = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);  // (0,0) (2,0) (0,2)
    gl_Position = vec4(vUV * 2.0 - 1.0, 0.0, 1.0);             // covers the whole viewport
    // Flip vUV.y if the API's texture origin differs from its NDC y direction.
}
```

**Tone mapping** compresses scene-linear HDR values into the display range. Commonly used operators include Reinhard, ACES and its curve fits, AgX, and Khronos PBR Neutral. They are compared in [3D Graphics & Rendering](3d-rendering.html#post-processing-and-tone-mapping). Tone mapping belongs at the end of the chain, after bloom and exposure. Encoding to sRGB or PQ (the HDR10 transfer function) comes after tone mapping, or is done automatically by an sRGB render target.

## Textures and Sampling

**UV coordinates** are 2D texture coordinates, conventionally in [0, 1]. The rasterizer interpolates them across each triangle, and the fragment shader samples the texture at the resulting coordinate.

### Sampler State

A **sampler** describes how a texture is read:

| Setting | Options | Notes |
|---------|---------|-------|
| Magnification / minification filter | Nearest, linear | Nearest for pixel art and lookup tables; linear otherwise |
| Mip filter | Nearest, linear (trilinear) | Linear avoids visible mip bands |
| Anisotropy | 1–16× | Extra samples along the direction of compression; keeps grazing-angle floors sharp at small cost |
| Address mode | Repeat, mirrored repeat, clamp-to-edge, clamp-to-border | Controls what happens outside [0, 1] |
| Comparison | Less, greater, ... | Used for hardware shadow-map PCF |

### Mipmapping

A **mipmap** chain stores the texture at successively halved resolutions. When many texels fall inside one pixel, sampling the full-resolution texture aliases and shimmers under motion. A pre-filtered smaller level fixes this. The hardware picks the level from how fast the UVs change across the 2×2 quad:

$$\lambda = \log_2 \max\left( \left\lVert \frac{\partial (u, v)}{\partial x} \right\rVert, \left\lVert \frac{\partial (u, v)}{\partial y} \right\rVert \right)$$

Here $u$ and $v$ are measured in texels. Because mip selection depends on derivatives, **sampling inside non-uniform control flow gives undefined results**. If neighboring lanes of the quad take different branches, the derivative is meaningless. Sample before the branch, or use `textureGrad` or `textureLod` with explicit values.

### Color Spaces and Formats

- **Color textures** (base color, emissive, UI) are stored in **sRGB**. Use an `*_SRGB` format so the hardware converts them to linear *before* filtering. Converting after filtering in the shader gives wrong results: the midpoint between black and white should encode to 188, but averaging the encoded values gives 128, which displays at about 22% of white instead of 50%.
- **Data textures** (normals, roughness, metallic, masks, height) must be sampled as **linear**. Sampling a normal map as sRGB is a classic bug.
- Lighting math runs in **linear** space. Encoding to sRGB or PQ happens once, at output.
- Block compression cuts memory and bandwidth 4–8× compared with RGBA8. Desktop GPUs use **BC1–BC7** (BC5 for normal maps, BC6H for HDR, BC7 for high-quality color). Mobile GPUs use **ASTC**, and older ones ETC2.

### Atlases and UV Pitfalls

Packing many images into one **atlas** reduces binds and draw calls, but texels from neighboring tiles bleed across edges under bilinear filtering and at lower mip levels. Pad each tile with gutters and clamp UVs half a texel inside. Bindless descriptor indexing and array textures now remove most of the reasons to use atlases in 3D content.

Also watch for the **UV origin**. It is at the top-left in D3D, Vulkan, and Metal image data, and at the bottom-left in OpenGL, so importers often flip $v$.

## Performance

Shader performance depends less on clever algorithms than on keeping the parallel hardware evenly busy and fed with data.

### The Cost Model

| Cost driver | Why it hurts | Mitigation |
|-------------|--------------|------------|
| **Divergence** | A 32- or 64-lane warp runs both sides of a non-uniform branch | Keep branches coherent (uniform across a warp or tile); use `mix`/`step` for cheap selects; sort work (e.g. SER for ray tracing) |
| **Low occupancy** | Heavy register or shared-memory use limits how many warps can hide memory latency | Fewer live values, avoid huge unrolled loops, split mega-shaders |
| **Memory bandwidth** | Large or uncompressed textures, fat G-buffers, random access | Mips, block compression, packed formats, coherent access |
| **Dependent texture reads** | A UV computed from an earlier sample serializes the latencies | Compute coordinates early; avoid long fetch chains |
| **Overdraw** | Pixels shaded, then overwritten | Depth pre-pass, front-to-back sorting, fewer transparent layers |
| **Quad inefficiency** | Tiny triangles shade up to 4× the fragments they cover | LODs, meshlet culling, compute/visibility-buffer rasterization |
| **Transcendentals** | `pow`, `exp`, `sin`, `rcp`, and `rsqrt` run on slower special-function units | Keep them out of inner loops; use LUTs or polynomial fits where accuracy allows |

Modern compilers already hoist constants, fold arithmetic, and turn `x / y` into multiplies by a reciprocal. Profile and read the generated ISA with RGA, Nsight, or PIX before hand-optimizing.

### Uber-Shaders, Permutations, and Compilation

Materials multiply into thousands of shader **permutations**, one for each combination of features (normal map on or off, skinning, fog, and so on). Each permutation is a separate compiled PSO, which inflates build times and causes runtime compile hitches. The alternatives are:

- **Uber-shaders**: one shader that branches on *uniform* flags. Coherent branches are cheap on modern GPUs.
- **Specialization constants** (Vulkan) and function constants (Metal): the driver compiles out dead code at pipeline creation.
- **Aggressive PSO pre-caching and precompilation**, often driven by recorded gameplay.

### Platform Differences

- **Mobile / tile-based GPUs** (Apple, Arm Mali, Qualcomm Adreno, Imagination) render each screen tile in on-chip memory and write it to DRAM once. DRAM bandwidth, which costs power and heat, is the dominant cost. Blending and MSAA resolve are cheap because they happen on-chip. Keeping attachments transient and reading them through framebuffer fetch or subpasses is a large win. `discard` and depth writes in the fragment shader can defeat hidden-surface removal. 16-bit precision gives real speedups.
- **Desktop immediate-mode GPUs** (NVIDIA, AMD, Intel) hide latency through high occupancy and large caches. They tolerate long shaders but are hurt by overdraw, divergence, and bandwidth at 4K.
- **Web** (WebGPU/WGSL) adds validation, uniformity analysis (derivatives must be used in uniform control flow, enforced at compile time), and no guaranteed 16-bit or subgroup support without optional features.

## Debugging Shaders

Shaders offer little conventional debugging support, and one bug is repeated across millions of invocations. The main techniques are visualization and frame-capture tools.

### Visual Debugging

**Output the suspect value as color.** Some standard visualizations:

- Normals: `vec4(N * 0.5 + 0.5, 1.0)`
- UVs: `vec4(fract(uv), 0.0, 1.0)`
- Depth: `vec4(vec3(linearDepth / far), 1.0)`
- A binary condition: red or green

Magenta or black patches usually mean a NaN or Inf, an unbound resource, or `normalize` of a zero vector. Several tools also offer shader `printf`: Vulkan's `debugPrintfEXT` through the validation layers, and RenderDoc's shader printf support.

### GPU Debugging Tools

| Tool | Platforms / APIs | Strength |
|------|------------------|----------|
| **RenderDoc** | Vulkan, D3D11/12, OpenGL, Android | Free frame capture: inspect every draw, resource, and pipeline state; step through a shader for any pixel, vertex, or compute thread |
| **PIX** | Windows D3D12, Xbox | Captures, timing, shader debugging, DXR inspection |
| **NVIDIA Nsight Graphics** | NVIDIA (D3D12, Vulkan) | GPU trace, shader profiler with per-line stalls, ray-tracing inspection |
| **AMD Radeon GPU Profiler / RGA** | AMD | Wave occupancy, instruction timing, ISA disassembly |
| **Xcode Metal debugger** | Apple | Frame capture, shader debugging, per-line cost on Apple GPUs |
| **Arm Performance Studio / Snapdragon Profiler / Android GPU Inspector** | Mobile | Tile-GPU counters and bandwidth analysis |

With a RenderDoc capture you can pick any pixel, see its full history (every draw that touched it), and debug the fragment shader invocation that produced it with the exact inputs it received.

### Common Bugs and Their Signatures

| Symptom | Likely cause |
|---------|--------------|
| Black or magenta surface | Unbound texture; NaN from `normalize(vec3(0))`, `pow` of a negative base, or divide by zero |
| Lighting looks inverted or bumps flip | Wrong TBN handedness; OpenGL vs DirectX green channel; normal map sampled as sRGB |
| Everything too bright or washed out | Double gamma: sRGB texture decoded twice, or output encoded twice |
| Faceted look on smooth meshes | Normals not renormalized, or flat normals exported |
| Seams along UV borders | Derivative discontinuities break mip selection; mismatched tangent basis at the bake |
| Shimmering specular | Normal-map or geometric specular aliasing; filter roughness by normal variance (e.g. Toksvig) |
| Banding in gradients | 8-bit targets, low precision, no dithering |
| Flicker or smearing that persists | A NaN written into a TAA/upscaler history buffer; clamp and sanitize history |

The usual workflow is to isolate the stage, visualize the suspect value, capture the frame, and inspect the failing pixel. That finds most shader bugs faster than reading the code.

## See also

- [3D Graphics & Rendering](3d-rendering.html): the pipeline, visibility, lighting, and GPU architecture these shaders run on
- [GPU Optimization](../optimization/gpu-optimization.html): profiling and tuning GPU workloads
- [Game Development](../gamedev/): engines and real-time rendering in context
- [VR/AR Development](../vr-ar/): stereo rendering and XR-specific shading constraints
- [Unreal Engine](../technology/unreal.html): Nanite, Lumen, and the material editor
