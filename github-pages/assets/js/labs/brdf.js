// Cook-Torrance BRDF: GGX distribution, height-correlated Smith term, Schlick Fresnel, Lambert diffuse.
// Left: WebGL2 sphere lit by one directional light plus an environment integrated by sampling the GGX
// distribution of visible normals (Heitz 2018). Right: the same BRDF evaluated in JavaScript.
const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes; uniform vec3 uL, uBase; uniform float uRough, uMetal, uEnv; uniform int uTerm;
out vec4 o;
const float PI = 3.14159265359;
float D(float nh, float a){ float a2=a*a, d=nh*nh*(a2-1.0)+1.0; return a2/(PI*d*d); }
float V(float nv, float nl, float a){ float a2=a*a; return 0.5/(nl*sqrt(nv*nv*(1.0-a2)+a2)+nv*sqrt(nl*nl*(1.0-a2)+a2)); }
vec3 F(float vh, vec3 f0){ return f0+(1.0-f0)*pow(1.0-vh,5.0); }
float G1(float nx, float a){ float a2=a*a; return 2.0*nx/(nx+sqrt(a2+(1.0-a2)*nx*nx)); }
vec3 sky(vec3 d){                                     // a studio: soft gradient, two strip lights, dark floor
  vec3 c = mix(vec3(0.10,0.10,0.11), vec3(0.42,0.47,0.55), smoothstep(-0.25,0.7,d.y));
  c += 2.6*smoothstep(0.22,0.05,abs(d.x+0.62))*smoothstep(0.8,0.4,abs(d.y-0.15))*step(0.0,d.z);
  c += 1.6*smoothstep(0.24,0.06,abs(d.x-0.72))*smoothstep(0.7,0.3,abs(d.y))*step(0.0,d.z);
  return c; }
float ri(uint b){ b=(b<<16)|(b>>16); b=((b&0x55555555u)<<1)|((b&0xAAAAAAAAu)>>1); b=((b&0x33333333u)<<2)|((b&0xCCCCCCCCu)>>2);
  b=((b&0x0F0F0F0Fu)<<4)|((b&0xF0F0F0F0u)>>4); b=((b&0x00FF00FFu)<<8)|((b&0xFF00FF00u)>>8); return float(b)*2.3283064365386963e-10; }
vec3 vndf(vec3 v, float a, vec2 u){
  vec3 h=normalize(vec3(a*v.xy,v.z)); float l=dot(h.xy,h.xy);
  vec3 t=l>0.0?vec3(-h.y,h.x,0)/sqrt(l):vec3(1,0,0), b=cross(h,t);
  float r=sqrt(u.x), p=2.0*PI*u.y, x=r*cos(p), y=r*sin(p), s=0.5*(1.0+h.z); y=(1.0-s)*sqrt(1.0-x*x)+s*y;
  vec3 n=x*t+y*b+sqrt(max(0.0,1.0-x*x-y*y))*h; return normalize(vec3(a*n.xy,max(0.0,n.z))); }
vec3 neutral(vec3 c){                                 // Khronos PBR Neutral tone mapper
  float x=min(c.r,min(c.g,c.b)), off=x<0.08?x-6.25*x*x:0.04; c-=off;
  float p=max(c.r,max(c.g,c.b)); if(p<0.76) return c;
  float q=1.0-0.0576/(p-0.52); c*=q/p; return mix(c,vec3(q),1.0-1.0/(0.15*(p-q)+1.0)); }
vec3 srgb(vec3 c){ return mix(12.92*c, 1.055*pow(max(c,0.0),vec3(1.0/2.4))-0.055, step(0.0031308,c)); }
void main(){
  vec2 p=(gl_FragCoord.xy*2.0-uRes)/min(uRes.x,uRes.y)*1.06; float r2=dot(p,p), e=1.5*fwidth(length(p));
  float cov=1.0-smoothstep(1.0-e,1.0,sqrt(r2)); if(cov<=0.0){ o=vec4(0); return; }
  vec3 n=vec3(p,sqrt(max(1.0-r2,1e-4))), v=vec3(0,0,1), h=normalize(uL+v);
  float a=max(uRough*uRough,1e-3), nl=max(dot(n,uL),0.0), nv=n.z, nh=max(dot(n,h),0.0), vh=max(dot(v,h),0.0);
  vec3 f0=mix(vec3(0.04),uBase,uMetal), f=F(vh,f0), c;
  vec3 kd=(1.0-uMetal)*uBase, spec=D(nh,a)*V(nv,nl,a)*f, diff=(1.0-f)*kd/PI;
  c=(spec+diff)*nl*PI*1.4;
  if(uEnv>0.5){
    vec3 t=normalize(cross(vec3(0,1,0),n)), b=cross(n,t); mat3 m=mat3(t,b,n); vec3 vt=transpose(m)*v, s=vec3(0), q=vec3(0);
    const uint N=160u;
    for(uint i=0u;i<N;i++){ vec2 u=vec2((float(i)+0.5)/float(N),ri(i));
      vec3 hh=vndf(vt,a,u), l=reflect(-vt,hh);
      if(l.z>0.0) s+=sky(m*l)*F(max(dot(vt,hh),0.0),f0)*(V(vt.z,l.z,a)*4.0*vt.z*l.z)/G1(vt.z,a);
      float rr=sqrt(u.x), ph=2.0*PI*u.y; q+=sky(m*vec3(rr*cos(ph),rr*sin(ph),sqrt(1.0-u.x))); }
    c+=s/float(N)+kd*(1.0-F(nv,f0))*q/float(N); }
  if(uTerm==1) c=vec3(nl>0.0?D(nh,a)/(1.0+D(nh,a)):0.0);
  else if(uTerm==2) c=F(nv,f0);
  else if(uTerm==3) c=vec3(nl>0.0?V(nv,nl,a)*4.0*nv*nl:0.0);
  else if(uTerm==4) c=spec*nl*PI*1.4;
  else if(uTerm==5) c=diff*nl*PI*1.4;
  c=srgb(clamp(uTerm==0?neutral(c):c,0.0,1.0)); o=vec4(c*cov,cov); }`;
const VERT = '#version 300 es\nvoid main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(p*2.0-1.0,0,1); }';
const BASE = { gold: [1.0, 0.766, 0.336], copper: [0.955, 0.638, 0.538], red: [0.6, 0.03, 0.03], grey: [0.5, 0.5, 0.5], white: [1, 1, 1] };
const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const D = (nh, a) => { const a2 = a * a, d = nh * nh * (a2 - 1) + 1; return a2 / (Math.PI * d * d); };
const V = (nv, nl, a) => { const a2 = a * a; return 0.5 / (nl * Math.sqrt(nv * nv * (1 - a2) + a2) + nv * Math.sqrt(nl * nl * (1 - a2) + a2)); };
const F = (vh, f0) => f0 + (1 - f0) * (1 - vh) ** 5;
const G1 = (x, a) => (2 * x) / (x + Math.sqrt(a * a + (1 - a * a) * x * x));

/** Fraction of light arriving at angle acos(mu) that the specular lobe sends back out. */
export function albedo(mu, a, f0, M = 48) {
  let sum = 0;
  const v = [Math.sqrt(1 - mu * mu), 0, mu];
  for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) {
    const u = (i + 0.5) / M, p = (2 * Math.PI * (j + 0.5)) / M;
    let hx = a * v[0], hz = v[2]; const k = Math.hypot(hx, hz); hx /= k; hz /= k;
    const r = Math.sqrt(u), x = r * Math.cos(p), s = 0.5 * (1 + hz), y = (1 - s) * Math.sqrt(1 - x * x) + s * r * Math.sin(p);
    const z = Math.sqrt(Math.max(0, 1 - x * x - y * y));                // basis: t = y axis, b = h cross t
    let n = [a * (-y * hz + z * hx), a * x, Math.max(0, y * hx + z * hz)];
    const m = Math.hypot(...n); n = n.map((q) => q / m);
    const vh = Math.max(v[0] * n[0] + v[2] * n[2], 0), lz = 2 * vh * n[2] - v[2];
    if (lz > 0) sum += (F(vh, f0) * V(mu, lz, a) * 4 * mu * lz) / G1(mu, a);
  }
  return sum / (M * M);
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const cv = document.createElement('canvas');
  cv.className = 'is-drag'; cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Sphere shaded with the Cook-Torrance BRDF. Drag to move the light.');
  left.append(cv);
  const g = lab.canvas({ parent: right, aspect: 0.95, minHeight: 280, maxHeight: 380, label: 'Reflected light against viewing angle' });
  const rough = lab.slider({ label: 'Roughness', min: 0.05, max: 1, step: 0.01, value: 0.35 });
  const metal = lab.slider({ label: 'Metalness', min: 0, max: 1, step: 0.01, value: 1 });
  const base = lab.select({ label: 'Base colour', options: [['gold', 'Gold'], ['copper', 'Copper'], ['red', 'Red'], ['grey', 'Mid grey'], ['white', 'White']] });
  const term = lab.select({ label: 'Show', options: [['0', 'Final image'], ['1', 'D: distribution'], ['2', 'F: Fresnel at n·v'], ['3', 'G: shadowing-masking'], ['4', 'Specular only'], ['5', 'Diffuse only']] });
  const env = lab.toggle({ label: 'Environment light', value: true });
  lab.legend([['c1', 'Specular'], ['c2', 'Diffuse']]);
  const rA = lab.readout('α'), rF = lab.readout('F₀ (r, g, b)'), rE = lab.readout('Specular energy if F = 1');
  let dir = [-0.42, 0.42], lost = false;                                // light direction, x and y on the unit disc
  const gl = cv.getContext('webgl2', { premultipliedAlpha: true, antialias: false });
  let U = null;
  const build = () => {
    const pr = gl.createProgram();
    for (const [t, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(pr, s); }
    gl.linkProgram(pr); gl.useProgram(pr);
    U = Object.fromEntries(['uRes', 'uL', 'uBase', 'uRough', 'uMetal', 'uEnv', 'uTerm'].map((k) => [k, gl.getUniformLocation(pr, k)]));
  };
  if (gl) build(); else { cv.remove(); left.textContent = 'The shaded sphere needs WebGL2, which this browser does not provide.'; }
  cv.addEventListener('webglcontextlost', (e) => { e.preventDefault(); lost = true; });
  cv.addEventListener('webglcontextrestored', () => { lost = false; build(); lab.redraw(); });
  const aim = (e) => {
    const r = cv.getBoundingClientRect(), k = 2.12 / Math.min(r.width, r.height);
    let x = (e.clientX - r.left - r.width / 2) * k, y = -(e.clientY - r.top - r.height / 2) * k;
    const m = Math.hypot(x, y); if (m > 0.98) { x *= 0.98 / m; y *= 0.98 / m; }
    dir = [x, y]; lab.redraw();
  };
  cv.addEventListener('pointerdown', (e) => { try { cv.setPointerCapture(e.pointerId); } catch { /* synthetic */ } aim(e); });
  cv.addEventListener('pointermove', (e) => { if (e.buttons) aim(e); });

  lab.draw(() => {
    const c = lab.colors, a = Math.max(rough.value ** 2, 1e-3), b = BASE[base.value], m = metal.value;
    const f0 = b.map((x) => 0.04 + (x - 0.04) * m), L = [dir[0], dir[1], Math.sqrt(1 - dir[0] ** 2 - dir[1] ** 2)];
    if (gl && !lost) {
      const w = left.clientWidth, h = g.h, q = Math.min(devicePixelRatio || 1, 2);
      cv.style.height = `${h}px`;
      if (cv.width !== Math.round(w * q) || cv.height !== Math.round(h * q)) { cv.width = Math.round(w * q); cv.height = Math.round(h * q); }
      gl.viewport(0, 0, cv.width, cv.height);
      gl.uniform2f(U.uRes, cv.width, cv.height); gl.uniform3f(U.uL, ...L); gl.uniform3f(U.uBase, ...b);
      gl.uniform1f(U.uRough, rough.value); gl.uniform1f(U.uMetal, m); gl.uniform1f(U.uEnv, env.value ? 1 : 0); gl.uniform1i(U.uTerm, +term.value);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    // The lobe at the centre of the sphere, in the plane that holds the normal and the light.
    g.clear();
    const mu = L[2], tl = Math.acos(mu), deg = 180 / Math.PI, f0l = lum(f0);
    const lobe = (t) => {
      const v = t / deg, nv = Math.cos(v), hx = Math.sin(v) - Math.sin(tl), hz = nv + mu, k = Math.hypot(hx, hz);
      const vh = (hx * Math.sin(v) + hz * nv) / k, f = F(vh, f0l);
      return [D(hz / k, a) * V(nv, mu, a) * f * mu * Math.PI, (1 - f) * (1 - m) * lum(b) * mu];
    };
    const p = g.plot({ x: [-90, 90], y: [1e-3, 1e4], log: 'y', xticks: [-90, -45, 0, 45, 90], xlabel: 'viewing angle from the normal (degrees)', ylabel: 'reflected radiance (white diffuser = 1)', yfmt: (v) => lab.pow10(Math.log10(v)) });
    p.vline(tl * deg, { label: 'mirror' });
    p.vline(-tl * deg, { label: 'light', color: c.c4 });
    p.line((t) => lobe(lab.clamp(t, -89.9, 89.9))[0], { color: c.c1, width: 2.5 });
    if (m < 1) p.line((t) => lobe(lab.clamp(t, -89.9, 89.9))[1], { color: c.c2, width: 2.5 });
    rA(a.toFixed(3)); rF(f0.map((x) => x.toFixed(2)).join(', '));
    rE(`${(100 * albedo(Math.max(mu, 0.02), a, 1)).toFixed(0)}% returned`);
  });
}
