// A live fragment shader. The text is compiled by the browser's own GLSL ES 3.00 compiler and run
// once per canvas pixel; the last program that compiled keeps running while there is an error.
const VERT = '#version 300 es\nvoid main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(p*2.0-1.0,0,1); }';
const HEAD = `#version 300 es
precision highp float;
uniform vec2 uResolution;
uniform float uTime;
uniform vec2 uMouse;
out vec4 outColor;
#line 1
`;
const PRESETS = {
  uv: ['1. Position as colour', `// Runs once per pixel. gl_FragCoord is this pixel's position.
void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;   // 0..1, origin bottom left
    float pulse = 0.5 + 0.5 * sin(uTime);
    outColor = vec4(uv.x, uv.y, pulse, 1.0);
}`],
  sdf: ['2. Shapes from distance', `// A signed distance: negative inside, positive outside.
float circle(vec2 p, float r) { return length(p) - r; }
float box(vec2 p, vec2 b) {
    vec2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}
void main() {
    vec2 p = (2.0 * gl_FragCoord.xy - uResolution) / uResolution.y;
    vec2 m = (2.0 * uMouse - uResolution) / uResolution.y;

    float a = circle(p - m, 0.35);             // follows the pointer
    float b = box(p, vec2(0.45, 0.25));
    float k = 0.25, h = max(k - abs(a - b), 0.0) / k;
    float d = min(a, b) - h * h * k * 0.25;    // smooth union

    vec3 col = d < 0.0 ? vec3(0.95, 0.55, 0.25) : vec3(0.20, 0.45, 0.75);
    col *= 0.8 + 0.2 * cos(90.0 * d);          // contour lines
    float w = fwidth(d);                       // one pixel, in units of d
    col = mix(vec3(1.0), col, smoothstep(0.0, 2.0 * w, abs(d) - 0.006));
    outColor = vec4(col, 1.0);
}`],
  checker: ['3. Aliasing and filtering', `// Left: point-sampled checkerboard. Right: box-filtered over the
// pixel footprint, which is what mipmaps approximate for textures.
float point(vec2 p) { return mod(floor(p.x) + floor(p.y), 2.0); }
float filtered(vec2 p, vec2 w) {
    // Integral of a square wave over the footprint, per axis (Quilez).
    vec2 i = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5)
                  - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
    return 0.5 - 0.5 * i.x * i.y;
}
void main() {
    vec2 s = (2.0 * gl_FragCoord.xy - uResolution) / uResolution.y;
    float depth = 1.0 / max(0.75 - s.y, 0.02);          // floor seen in perspective
    vec2 p = vec2(s.x, 1.0) * depth * 4.0 + vec2(0.0, uTime);
    vec2 w = max(max(abs(dFdx(p)), abs(dFdy(p))), 1e-4); // footprint
    float c = s.x < 0.0 ? point(p) : filtered(p, w);
    if (s.y > 0.70) c = 0.5;
    c = mix(c, 0.0, step(abs(s.x), 0.004));
    outColor = vec4(vec3(pow(0.08 + 0.8 * c, 1.0 / 2.2)), 1.0);
}`],
  fbm: ['4. Fractal noise', `float hash(vec2 p) {
    uvec2 q = uvec2(ivec2(p)) * uvec2(1597334673u, 3812015801u);
    return float((q.x ^ q.y) * 1597334673u) / 4294967295.0;
}
float noise(vec2 p) {                          // value noise
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {                            // octaves: double the
    float sum = 0.0, amp = 0.5;                // frequency, halve the
    for (int i = 0; i < 6; ++i) {              // amplitude
        sum += amp * noise(p);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p;
        amp *= 0.5;
    }
    return sum;
}
void main() {
    vec2 p = 3.0 * gl_FragCoord.xy / uResolution.y;
    vec2 warp = vec2(fbm(p + 0.1 * uTime), fbm(p + 5.2));
    float n = fbm(p + 2.0 * warp);
    vec3 col = mix(vec3(0.05, 0.12, 0.25), vec3(0.95, 0.85, 0.7),
                   smoothstep(0.25, 0.75, n));
    outColor = vec4(col, 1.0);
}`],
  march: ['5. Ray-marched scene', `float map(vec3 p) {                            // distance to the nearest surface
    float ball = length(p - vec3(0.0, 0.1 + 0.25 * sin(uTime), 0.0)) - 0.6;
    float ring = length(vec2(length(p.xz) - 1.1, p.y + 0.2)) - 0.18;
    return min(min(ball, ring), p.y + 0.6);
}
vec3 normalAt(vec3 p) {                        // gradient of the distance
    vec2 e = vec2(0.001, 0.0);
    return normalize(vec3(map(p + e.xyy) - map(p - e.xyy),
                          map(p + e.yxy) - map(p - e.yxy),
                          map(p + e.yyx) - map(p - e.yyx)));
}
float march(vec3 ro, vec3 rd) {                // sphere tracing
    float t = 0.0;
    for (int i = 0; i < 96; ++i) {
        float d = map(ro + t * rd);
        if (d < 0.001 * t || t > 20.0) break;
        t += d;
    }
    return t;
}
void main() {
    vec2 p = (2.0 * gl_FragCoord.xy - uResolution) / uResolution.y;
    float a = 0.6 + 4.0 * (uMouse.x / uResolution.x - 0.5);
    vec3 ro = vec3(3.4 * sin(a), 1.4, 3.4 * cos(a));
    vec3 f = normalize(-ro), r = normalize(cross(f, vec3(0, 1, 0)));
    vec3 rd = normalize(p.x * r + p.y * cross(r, f) + 1.9 * f);
    vec3 col = vec3(0.55, 0.68, 0.82);
    float t = march(ro, rd);
    if (t < 20.0) {
        vec3 x = ro + t * rd, n = normalAt(x);
        vec3 l = normalize(vec3(0.6, 0.9, 0.3));
        float lit = max(dot(n, l), 0.0);
        if (march(x + 0.01 * n, l) < 20.0) lit = 0.0;   // shadow ray
        vec3 base = x.y > -0.55 ? vec3(0.8, 0.3, 0.15) : vec3(0.35);
        col = mix(base * (lit + 0.25 * (0.5 + 0.5 * n.y)), col, 1.0 - exp(-0.004 * t * t));
    }
    outColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}`],
};

export default function (lab) {
  const [left, right] = lab.row(2);
  const el = (tag, parent, css, attrs = {}) => { const e = document.createElement(tag); e.style.cssText = css; for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); parent.append(e); return e; };
  const area = el('textarea', left, 'display:block;box-sizing:border-box;width:100%;height:21rem;margin:0;padding:.6rem .7rem;border:1px solid var(--line-2);border-radius:4px;background:var(--surface);color:var(--ink);font:13px/1.5 var(--mono);white-space:pre;overflow:auto;resize:vertical;tab-size:4',
    { spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', 'aria-label': 'Fragment shader source, GLSL ES 3.00' });
  const cv = el('canvas', right, 'touch-action:pan-y;border-radius:4px', { role: 'img', 'aria-label': 'Output of the fragment shader' });
  const log = el('pre', right, 'margin:.6rem 0 0;padding:.5rem .7rem;border:1px solid var(--line);border-left-width:4px;border-radius:4px;background:var(--surface);font:12.5px/1.45 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;max-height:9rem;overflow:auto', { role: 'status' });
  const gl = cv.getContext('webgl2', { antialias: false });
  const pick = lab.select({ label: 'Preset', options: Object.entries(PRESETS).map(([k, v]) => [k, v[0]]), value: 'sdf', onChange: load });
  const rate = lab.readout('Fragment invocations per frame');
  let prog = null, U = {}, time = 0.8, mouse = [0.72, 0.62], timer = 0, vs = null;
  const say = (text, bad) => { log.textContent = text; log.style.borderLeftColor = bad ? 'var(--c8)' : 'var(--c3)'; };
  const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };

  function compile() {
    if (!gl) return say('This lab needs WebGL2, which this browser does not provide.', true);
    if (gl.isContextLost()) return say('The GPU context was lost. The shader may have run too long.', true);
    vs ||= shader(gl.VERTEX_SHADER, VERT);
    const fs = shader(gl.FRAGMENT_SHADER, HEAD + area.value);
    const ok = gl.getShaderParameter(fs, gl.COMPILE_STATUS);
    let msg = ok ? '' : gl.getShaderInfoLog(fs) || 'Compilation failed.';
    if (ok) {
      const p = gl.createProgram();
      gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
      if (gl.getProgramParameter(p, gl.LINK_STATUS)) {
        if (prog) gl.deleteProgram(prog);
        prog = p; U = Object.fromEntries(['uResolution', 'uTime', 'uMouse'].map((k) => [k, gl.getUniformLocation(p, k)]));
      } else { msg = gl.getProgramInfoLog(p) || 'Linking failed.'; gl.deleteProgram(p); }
    }
    gl.deleteShader(fs);
    if (!msg) say('Compiled.', false);
    else {
      const lines = area.value.split('\n');
      say(msg.replace(/\0/g, '').trim().split('\n').slice(0, 6).map((m) => {
        const k = m.match(/^(ERROR|WARNING): \d+:(\d+): (.*)$/);       // ANGLE format; others are shown as given
        return k ? `line ${k[2]}: ${k[3]}${lines[k[2] - 1] ? `\n    ${lines[k[2] - 1].trim()}` : ''}` : m;
      }).join('\n'), true);
    }
    lab.redraw();
  }
  function load() { area.value = PRESETS[pick.value][1]; area.scrollTop = 0; time = 0.8; compile(); }
  area.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(compile, 250); });
  cv.addEventListener('pointermove', (e) => { const r = cv.getBoundingClientRect(); mouse = [(e.clientX - r.left) / r.width, 1 - (e.clientY - r.top) / r.height]; lab.redraw(); });
  cv.addEventListener('webglcontextlost', (e) => { e.preventDefault(); prog = null; vs = null; compile(); });
  cv.addEventListener('webglcontextrestored', compile);
  new ResizeObserver(() => lab.redraw()).observe(right);

  lab.draw(() => {
    const w = right.clientWidth, h = Math.round(Math.min(w * 0.66, 340)), q = Math.min(devicePixelRatio || 1, 1.5);
    cv.style.height = `${h}px`;
    const W = Math.round(w * q), H = Math.round(h * q);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    rate(`${W} × ${H} = ${(W * H).toLocaleString('en-US')}`);
    if (!prog) return;
    gl.viewport(0, 0, W, H); gl.useProgram(prog);
    gl.uniform2f(U.uResolution, W, H); gl.uniform1f(U.uTime, time); gl.uniform2f(U.uMouse, mouse[0] * W, mouse[1] * H);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  });
  lab.loop((dt) => { time += dt; });
  lab.button('Reset code', load);
  load();
}
