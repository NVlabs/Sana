// Kart-racing rebuild engine: raw WebGL2, no dependencies. Scene format: see scene.js / notes (INTERFACES v2).
(function () {
  'use strict';
  const DEG = Math.PI / 180;
  const Q = new URLSearchParams(location.search);
  const REPLAY = Q.get('replay') === '1';
  const SCALE = +(Q.get('scale') || 1);
  let LOOK = window.LOOK, SCENE = window.SCENE || {};
  function merge(a, b) { for (const k in b) { if (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object' && !Array.isArray(a[k])) merge(a[k], b[k]); else a[k] = b[k]; } return a; }

  // ---------------------------------------------------------------- math
  function m4() { return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); }
  function mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; }
  function mT(x, y, z) { const m = m4(); m[12] = x; m[13] = y; m[14] = z; return m; }
  function mS(x, y, z) { const m = m4(); m[0] = x; m[5] = y; m[10] = z; return m; }
  function mRY(a) { const c = Math.cos(a), s = Math.sin(a), m = m4(); m[0] = c; m[2] = -s; m[8] = s; m[10] = c; return m; }
  function mRX(a) { const c = Math.cos(a), s = Math.sin(a), m = m4(); m[5] = c; m[6] = s; m[9] = -s; m[10] = c; return m; }
  function mRZ(a) { const c = Math.cos(a), s = Math.sin(a), m = m4(); m[0] = c; m[1] = s; m[4] = -s; m[5] = c; return m; }
  function persp(fovy, asp, n, f) { const t = 1 / Math.tan(fovy * DEG / 2), m = new Float32Array(16); m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f); return m; }
  function ortho(l, r, b, t, n, f) { const m = m4(); m[0] = 2 / (r - l); m[5] = 2 / (t - b); m[10] = -2 / (f - n); m[12] = -(r + l) / (r - l); m[13] = -(t + b) / (t - b); m[14] = -(f + n) / (f - n); return m; }
  function viewFrom(e, r, u, f) { const m = m4(); m[0] = r[0]; m[4] = r[1]; m[8] = r[2]; m[1] = u[0]; m[5] = u[1]; m[9] = u[2]; m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2]; m[12] = -(r[0] * e[0] + r[1] * e[1] + r[2] * e[2]); m[13] = -(u[0] * e[0] + u[1] * e[1] + u[2] * e[2]); m[14] = f[0] * e[0] + f[1] * e[1] + f[2] * e[2]; return m; }
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  function camBasis(c) {
    const y = c.yaw * DEG, p = c.pitch * DEG, cp = Math.cos(p);
    const f = [Math.sin(y) * cp, Math.sin(p), Math.cos(y) * cp]; let r = [-Math.cos(y), 0, Math.sin(y)]; let u = cross(r, f);
    const ro = (c.roll || 0) * DEG; if (ro) { const cr = Math.cos(ro), sr = Math.sin(ro); const r2 = [r[0] * cr + u[0] * sr, r[1] * cr + u[1] * sr, r[2] * cr + u[2] * sr]; u = [u[0] * cr - r[0] * sr, u[1] * cr - r[1] * sr, u[2] * cr - r[2] * sr]; r = r2; }
    return { f, r, u };
  }
  // seeded rng + value noise
  function rng(seed) { let s = (seed >>> 0) || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
  function h2(x, y, s) { let n = (x * 374761393 + y * 668265263 + s * 1274126177) | 0; n = (n ^ (n >>> 13)) * 1274126177 | 0; return ((n ^ (n >>> 16)) >>> 0) / 4294967296; }
  function vnoise(x, y, s) { const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy); return (h2(ix, iy, s) * (1 - sx) + h2(ix + 1, iy, s) * sx) * (1 - sy) + (h2(ix, iy + 1, s) * (1 - sx) + h2(ix + 1, iy + 1, s) * sx) * sy; }
  function fbm(x, y, s) { return vnoise(x, y, s) * 0.5 + vnoise(x * 2.03, y * 2.03, s + 7) * 0.25 + vnoise(x * 4.1, y * 4.1, s + 13) * 0.125 + vnoise(x * 8.2, y * 8.2, s + 29) * 0.125; }
  function tnoise(x, y, p, s) { const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy), w = (a) => ((a % p) + p) % p; return (h2(w(ix), w(iy), s) * (1 - sx) + h2(w(ix + 1), w(iy), s) * sx) * (1 - sy) + (h2(w(ix), w(iy + 1), s) * (1 - sx) + h2(w(ix + 1), w(iy + 1), s) * sx) * sy; }

  // ---------------------------------------------------------------- GL setup
  const glc = document.getElementById('gl'), hudc = document.getElementById('hud'), outc = document.createElement('canvas');
  let W = Math.round(1920 * SCALE), H = Math.round(1080 * SCALE);
  function setSize(w, h) { W = w; H = h; glc.width = W; glc.height = H; hudc.width = W; hudc.height = H; outc.width = W; outc.height = H; if (gl) makeTargets(); }
  const gl = glc.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  if (!gl) { document.body.innerHTML = '<p style="color:#fff">WebGL2 is not available.</p>'; return; }
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const glInfo = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  // [A r5] anti-aliasing: the scene pass renders into a multisampled target (LOOK.aa samples, default 4; ?aa=0 turns it off) that is resolved into fboScene before bloom/post;
  // alpha-tested materials use alpha-to-coverage; mipmapped textures get anisotropic filtering (LOOK.aniso, default 8) where the extension exists.
  const AA = { n: 0, want: -1, fbo: null, rc: null, rd: null, max: gl.getParameter(gl.MAX_SAMPLES) | 0, ext: gl.getExtension('EXT_texture_filter_anisotropic') };
  function aaWant() { const q = Q.get('aa'); const n = q != null ? +q : (LOOK.aa == null ? 4 : LOOK.aa); return Math.max(0, Math.min(AA.max, n | 0)); }
  function aniso() { if (!AA.ext) return; const q = Q.get('aniso'), a = q != null ? +q : (LOOK.aniso == null ? 8 : LOOK.aniso); if (a > 1) gl.texParameterf(gl.TEXTURE_2D, AA.ext.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(a, gl.getParameter(AA.ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT))); }
  function shader(type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + '\n' + src.split('\n').map((l, i) => (i + 1) + ': ' + l).join('\n')); return s; }
  function program(vs, fs, attrs) {
    const p = gl.createProgram(); gl.attachShader(p, shader(gl.VERTEX_SHADER, '#version 300 es\nprecision highp float;\n' + vs)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, '#version 300 es\nprecision highp float;precision highp sampler2DShadow;\n' + fs));
    (attrs || []).forEach((a, i) => gl.bindAttribLocation(p, i, a)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const inf = gl.getActiveUniform(p, i); const nm = inf.name.replace(/\[0\]$/, ''); u[nm] = gl.getUniformLocation(p, inf.name); }
    return { p, u };
  }
  const GL_COMMON = `
uniform vec3 u_sunDir,u_sunCol,u_ambSky,u_ambGnd,u_eye,u_fogCol,u_fogSun; uniform float u_fogDen,u_bias,u_shStr,u_shRange,u_sunPow,u_ambK; uniform vec2 u_shTexel;
uniform mat4 u_shadowMat; uniform sampler2DShadow u_shadow; uniform vec3 u_shCenter;
uniform sampler2D u_bake; uniform vec4 u_bakeXf; uniform vec2 u_bakeHalf; uniform float u_bakeOn,u_bakeMode,u_bakeObj,u_sunK,u_flecks;
uniform vec3 u_matAmb; float g_fleck=1.0; float g_sh=1.0; float g_solid=0.0;   // g_sh: sun visibility used by the last lightIt() call
float hash21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float vnoise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y); }
float shadowAt(vec3 wp,float ndl){
  if(u_shStr<=0.0) return 1.0;
  vec4 sc=u_shadowMat*vec4(wp,1.0); vec3 p=sc.xyz*0.5+0.5;
  if(p.x<0.002||p.x>0.998||p.y<0.002||p.y>0.998||p.z>1.0) return 1.0;
  float b=u_bias*(1.0+2.5*(1.0-ndl)); float s=0.0;
  s+=texture(u_shadow,vec3(p.xy+vec2(-0.6,-0.6)*u_shTexel,p.z-b)); s+=texture(u_shadow,vec3(p.xy+vec2(0.6,-0.6)*u_shTexel,p.z-b));
  s+=texture(u_shadow,vec3(p.xy+vec2(-0.6,0.6)*u_shTexel,p.z-b)); s+=texture(u_shadow,vec3(p.xy+vec2(0.6,0.6)*u_shTexel,p.z-b));
  float fade=clamp((1.0-length(wp.xz-u_shCenter.xz)/u_shRange)*5.0,0.0,1.0);
  return mix(1.0,s*0.25,u_shStr*fade);
}
vec3 applyFog(vec3 c,vec3 wp){ vec3 d=wp-u_eye; float dist=length(d); float f=1.0-exp(-u_fogDen*dist); float s=pow(max(dot(d/dist,u_sunDir),0.0),6.0); return mix(c,mix(u_fogCol,u_fogSun,s),f); }
vec3 lightIt(vec3 alb,vec3 n,vec3 wp,float fol){ float ndl=dot(n,u_sunDir); float d=fol>0.5?smoothstep(-0.38,0.80,ndl):pow(max(ndl,0.0),u_sunPow); if(fol<0.5&&u_bakeMode>0.5&&n.y>0.7) d=mix(d,pow(max(ndl,0.0),0.45)*1.25,smoothstep(0.7,0.95,n.y)); if(fol>0.5){ vec3 vd=normalize(wp-u_eye); d+=0.30*pow(max(dot(vd,u_sunDir),0.0),3.0)*(1.0-d); } float sh=shadowAt(wp,clamp(ndl,0.0,1.0)); if(fol>0.5) sh=mix(1.0,sh,0.6);
  if(u_bakeOn>0.5){ vec2 buv=(wp.xz-u_bakeXf.xy)*u_bakeXf.zw+u_bakeHalf; if(buv.x>0.0&&buv.x<1.0&&buv.y>0.0&&buv.y<1.0){ vec2 bk=texture(u_bake,buv).rg;
      if(u_bakeMode<0.5){ float v=bk.x; float deep=1.0-smoothstep(0.07,0.13,v); g_solid=bk.y*smoothstep(0.105,0.135,v)*(1.0-smoothstep(0.17,0.205,v))*(1.0-smoothstep(0.0015,0.006,fwidth(bk.x))); v=mix(v,0.02,g_solid);   /* [main r5] map value 0.15 marks a solid building/hill shadow: no sun patches, no warm floor fill (clip f655-f704: navy-black road) */
        if(deep>0.0&&u_flecks>0.0){ float fn=0.62*vnoise(wp.xz*vec2(1.15,1.75)+11.0)+0.38*vnoise(wp.xz*vec2(3.4,4.6)+5.0); float fl=smoothstep(0.635,0.725,fn); v=max(v,0.95*u_flecks*fl*deep*g_fleck); }   // [main r5] sun patches under the trees: larger (1-2 m), sparser and brighter (clip f480-f560: distinct orange patches on the navy road)
        sh=mix(sh,v,bk.y); }
      else { float bo=bk.y*u_bakeObj; sh*=mix(1.0,bk.x,bo); if(fol<0.5&&n.y>0.7) sh=mix(sh,max(sh,bk.x),bo*smoothstep(0.7,0.92,n.y)); } } }   // [M] up-facing object faces over map-known ground get at least the measured sun (shadow-map shadows of far trees do not override the clip's map)
  g_sh=sh; d*=u_sunK; vec3 amb=mix(u_ambGnd,u_ambSky,clamp(n.y*0.5+0.5,0.0,1.0))*u_ambK*u_matAmb; return alb*(amb+u_sunCol*d*sh); }
`;
  const progTerrain = program(`
in vec3 a_pos; in vec3 a_nrm; in vec3 a_w0; in vec3 a_w1; uniform mat4 u_vp; out vec3 v_wp; out vec3 v_n; out vec3 v_w0; out vec3 v_w1;
void main(){ v_wp=a_pos; v_n=a_nrm; v_w0=a_w0; v_w1=a_w1; gl_Position=u_vp*vec4(a_pos,1.0); }`, GL_COMMON + `
in vec3 v_wp; in vec3 v_n; in vec3 v_w0; in vec3 v_w1; out vec4 o; uniform sampler2D u_t0,u_t1,u_t2,u_t3,u_t4,u_t5; uniform float u_texScale,u_tintNoise,u_sharp,u_stoneDetail,u_detail,u_leafEm,u_floorK; uniform vec3 u_g0,u_g1,u_g2,u_g3,u_g4,u_g5;
void main(){ vec2 uv=v_wp.xz/u_texScale; float n1=vnoise(v_wp.xz*0.9), n2=vnoise(v_wp.xz*0.9+37.0), n3=vnoise(v_wp.xz*2.3+11.0);
  vec3 w0=v_w0*vec3(0.55+0.9*n1,0.55+0.9*n2,0.55+0.9*n3), w1=v_w1*vec3(0.55+0.9*n2,0.55+0.9*n3,0.55+0.9*n1);
  w0=pow(w0,vec3(u_sharp)); w1=pow(w1,vec3(u_sharp)); float s=w0.x+w0.y+w0.z+w1.x+w1.y+w1.z+1e-6; w0/=s; w1/=s;
  vec3 c=vec3(0.0); vec3 lem=vec3(0.0); float dist=length(v_wp-u_eye); float kf=clamp(1.0-dist/55.0,0.0,1.0), kf2=clamp(1.0-dist/22.0,0.0,1.0);
  float nb=vnoise(v_wp.xz*1.6+7.0), nc=vnoise(v_wp.xz*3.9+3.0), nd=vnoise(v_wp.xz*9.5+1.0);
  float var=0.40*nb+(0.36*nc+0.24*nd)*kf+(1.0-kf)*0.30;   // ~0..1, mean 0.5; features <= ~0.6 m
  float V=u_detail;
  if(w0.x>0.003){ vec3 g=texture(u_t0,uv).rgb*u_g0;
    vec2 q1=vec2(dot(v_wp.xz,vec2(0.94,0.34)),dot(v_wp.xz,vec2(-0.34,0.94))), q2=vec2(dot(v_wp.xz,vec2(0.26,0.97)),dot(v_wp.xz,vec2(-0.97,0.26)));
    float sA=vnoise(q1*vec2(24.0,3.8));        // blades ~4 cm x 28 cm (near)
    float sB=vnoise(q2*vec2(6.2,2.5)+13.0);      // tufts ~18 x 43 cm (mid)
    float sC=n3*0.6+nb*0.4;      // clumps ~0.7 x 1.2 m (far)
    float wA=clamp(1.0-dist/13.0,0.0,1.0), wB=clamp(1.0-dist/60.0,0.0,1.0)*clamp(dist/5.0,0.4,1.0), wC=clamp(dist/45.0,0.3,1.0);
    float bl=(sA-0.5)*wA*1.1+(sB-0.5)*wB*1.35+(sC-0.5)*wC*0.85;
    float tuft=smoothstep(0.50,0.78,n1)*0.6+smoothstep(0.52,0.80,n2)*0.4;   // darker clumps 1-3 m
    g*=1.0+V*(0.95*bl-0.30*tuft+0.07)+V*0.35*(var-0.5);
    g=mix(g,g*vec3(1.22,1.10,0.62),clamp(bl*1.7,0.0,1.0)*0.45*V);
    g=mix(g,g*vec3(0.60,0.80,0.72),clamp(-bl*1.7+tuft*0.5,0.0,1.0)*0.5*V);
    c+=w0.x*g; }
  if(w0.y>0.003){ vec3 d=texture(u_t1,uv).rgb*u_g1; d*=1.0+V*0.8*(var-0.5);
    d*=1.0+kf2*V*(0.45*smoothstep(0.80,0.95,nd)-0.35*smoothstep(0.80,0.95,1.0-nd));
    vec2 lp=v_wp.xz*7.0+vec2(vnoise(v_wp.xz*2.1)*1.3,vnoise(v_wp.xz*2.1+9.0)*1.3); vec2 lc=floor(lp); float lh=hash21(lc), lcl=vnoise(v_wp.xz*0.6+20.0); vec2 lf=fract(lp)-0.5; float la=lh*6.283; lf=vec2(lf.x*cos(la)-lf.y*sin(la),lf.x*sin(la)+lf.y*cos(la));
    float leaf=step(0.93-0.16*smoothstep(0.45,0.8,lcl),lh)*(1.0-smoothstep(0.16,0.26,length(lf*vec2(1.0,1.9))))*kf2*V*0.42;   /* [main r5] fewer/fainter fallen-leaf specks on the dirt road (clip f150, f330: plain soil) */
    d=mix(d,mix(vec3(0.85,0.42,0.08),vec3(0.80,0.66,0.14),fract(lh*7.3)),leaf*0.7); lem+=w0.y*leaf*mix(vec3(0.85,0.42,0.08),vec3(0.80,0.66,0.14),fract(lh*7.3)); float tw1=smoothstep(0.88,0.94,vnoise(vec2(dot(v_wp.xz,vec2(0.6,0.8))*8.0,dot(v_wp.xz,vec2(-0.8,0.6))*0.7)+31.0))*kf2*V; d=mix(d,d*vec3(1.5,1.35,1.1),tw1*0.55); c+=w0.y*d; }
  if(w0.z>0.003){ vec3 d=texture(u_t2,uv).rgb*u_g2; d*=1.0+V*0.8*(var-0.5);
    vec2 lp=v_wp.xz*3.4+vec2(vnoise(v_wp.xz*1.7+3.0)*1.5,vnoise(v_wp.xz*1.7+19.0)*1.5); vec2 lc=floor(lp); float lh=hash21(lc+3.0); vec2 lf=fract(lp)-0.5; float la=lh*6.283; lf=vec2(lf.x*cos(la)-lf.y*sin(la),lf.x*sin(la)+lf.y*cos(la));
    float leaf=step(0.78,lh)*(1.0-smoothstep(0.20,0.30,length(lf*vec2(1.0,1.8))))*kf*V; d=mix(d,mix(vec3(0.74,0.34,0.07),vec3(0.70,0.55,0.12),fract(lh*7.3)),leaf*0.75); lem+=w0.z*leaf*mix(vec3(0.74,0.34,0.07),vec3(0.70,0.55,0.12),fract(lh*7.3));
    float tw=smoothstep(0.86,0.93,vnoise(vec2(dot(v_wp.xz,vec2(0.8,0.6))*9.0,dot(v_wp.xz,vec2(-0.6,0.8))*0.8)))*kf2*V; d=mix(d,d*0.45,tw*0.6);   // twigs / needle streaks
    c+=w0.z*d; }
  if(w1.x>0.003) c+=w1.x*mix(textureLod(u_t3,uv,6.0).rgb,texture(u_t3,uv*0.62+vec2(0.13*vnoise(v_wp.xz*0.35),0.11*vnoise(v_wp.xz*0.35+7.0))).rgb,u_stoneDetail)*u_g3*(0.86+0.16*vnoise(v_wp.xz*vec2(2.6,0.7)+9.0)+0.14*vnoise(v_wp.xz*4.1)+V*0.3*(var-0.5));
  if(w1.y>0.003) c+=w1.y*texture(u_t4,uv).rgb*u_g4*(1.0+V*(var-0.5)); if(w1.z>0.003) c+=w1.z*texture(u_t5,uv*0.5).rgb*u_g5*(1.0+V*(var-0.5));
  float t=vnoise(v_wp.xz*0.07)*0.6+vnoise(v_wp.xz*0.23+5.0)*0.4; c*=1.0+u_tintNoise*(t-0.5)*2.0;
  g_fleck=clamp(w0.y+w0.z+0.25*w1.x,0.0,1.0); vec3 n=normalize(mix(normalize(v_n),vec3(0.0,1.0,0.0),0.45*w0.x)); vec3 alb0=c; c=lightIt(c,n,v_wp,0.0)+lem*u_leafEm; c+=alb0*vec3(1.2,0.95,0.75)*((0.05+0.25*dot(alb0,vec3(0.333)))*u_floorK*(1.0-g_sh)*(1.0-0.85*g_solid)*clamp(w0.y+w0.z+0.35*w0.x+0.5*(w1.x+w1.y+w1.z),0.0,1.0)); o=vec4(applyFog(c,v_wp),1.0); }`, ['a_pos', 'a_nrm', 'a_w0', 'a_w1']);
  const progObj = program(`
in vec3 a_pos; in vec3 a_nrm; in vec3 a_col; in vec2 a_uv; uniform mat4 u_vp,u_model; uniform float u_tickV; out vec3 v_wp; out vec3 v_n; out vec3 v_c; out vec2 v_uv;
void main(){ vec3 P=a_pos, N=a_nrm; vec2 UV=a_uv;
  if(a_uv.x>9.0){ float ph=a_nrm.x, t=u_tickV/60.0, Hh=a_nrm.z; float fall=mod(t*a_nrm.y+ph*Hh,Hh); float sw=ph*41.0; vec3 c=a_pos; c.y-=fall; c.x+=sin(t*1.3+sw)*0.7+sin(t*0.37+sw*2.0)*0.5; c.z+=cos(t*1.1+sw*1.7)*0.7;
    float a1=t*(1.6+2.2*fract(ph*7.0))+sw, a2=t*(1.2+1.9*fract(ph*13.0))+sw*0.3; vec3 t1=vec3(cos(a1),0.0,sin(a1)); vec3 t2=vec3(-sin(a1)*sin(a2),cos(a2),cos(a1)*sin(a2));
    float s=0.17*(0.6+0.8*fract(ph*29.0)); UV=vec2(a_uv.x-10.0,a_uv.y); P=c+t1*((UV.x-0.5)*2.0*s)+t2*((0.5-UV.y)*2.6*s); N=normalize(cross(t1,t2)); if(N.y<0.0) N=-N; }
  vec4 wp=u_model*vec4(P,1.0); v_wp=wp.xyz; v_n=mat3(u_model)*N; v_c=a_col; v_uv=UV; gl_Position=u_vp*wp; }`, GL_COMMON + `
in vec3 v_wp; in vec3 v_n; in vec3 v_c; in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; uniform vec2 u_wall; uniform float u_alphaTest,u_fol,u_solidLeaf,u_emis,u_alpha,u_kartMode,u_nearFade,u_a2c; uniform vec3 u_gain;
void main(){ vec4 t=texture(u_tex,v_uv); float cov=1.0; if(u_alphaTest>0.0){ if(u_a2c>0.5){ cov=clamp((t.a-u_alphaTest)/max(fwidth(t.a),0.002)+0.5,0.0,1.0); if(cov<0.03) discard; } else if(t.a<u_alphaTest) discard; } if(u_nearFade>0.0){ float dn=length(v_wp-u_eye); if(dn<u_nearFade&&hash21(gl_FragCoord.xy)>dn/u_nearFade*0.9-0.25) discard; } vec3 alb=t.rgb*v_c*u_gain; if(u_solidLeaf>0.5) alb*=mix(0.74,1.0,t.a);
  if(u_wall.x>0.0){ float dn=length(v_wp-u_eye); float k=u_wall.x*clamp(1.0-dn/16.0,0.0,1.0); if(k>0.0){ float gr=vnoise(vec2(v_uv.x*9.0,v_uv.y*310.0))*0.6+vnoise(vec2(v_uv.x*31.0,v_uv.y*120.0)+7.0)*0.4; float lum=dot(t.rgb,vec3(0.3333)); alb*=(1.0+0.34*k*(gr-0.5))*mix(1.0,clamp(0.36+1.3*lum/u_wall.y,0.25,1.7),0.65*k); } }   /* [main r5] board walls seen from close by: wood-grain streaks along the boards and steeper gap/lip contrast, fading out by 16 m (new-inputs f959: the wall beside the camera read as a plain dark slab) */
  vec3 n=normalize(v_n); vec3 c=lightIt(alb,n,v_wp,u_fol); float em=u_emis, al=u_alpha; if(u_kartMode>0.5){ if(v_uv.x>0.01) em=v_uv.x; if(v_uv.y>0.01&&u_alpha<0.999) al=v_uv.y; } c=mix(c,alb,em); o=vec4(applyFog(c,v_wp),al*cov); }`, ['a_pos', 'a_nrm', 'a_col', 'a_uv']);
  const progShadow = program(`
in vec3 a_pos; in vec3 a_nrm; in vec3 a_col; in vec2 a_uv; uniform mat4 u_vp,u_model; out vec2 v_uv; void main(){ v_uv=a_uv; gl_Position=u_vp*u_model*vec4(a_pos,1.0); }`, `
in vec2 v_uv; uniform sampler2D u_tex; uniform float u_alphaTest; void main(){ if(u_alphaTest>0.0&&texture(u_tex,v_uv).a<u_alphaTest) discard; }`, ['a_pos', 'a_nrm', 'a_col', 'a_uv']);
  const progSky = program(`
out vec2 v_p; void main(){ vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2))*2.0-1.0; v_p=p; gl_Position=vec4(p,1.0,1.0); }`, `
in vec2 v_p; out vec4 o; uniform vec3 u_r,u_u,u_f,u_sunDir,u_sunCol,u_zenith,u_horizon,u_fogCol,u_farGround; uniform vec2 u_tan; uniform float u_pow,u_sunSize,u_glow,u_mN,u_prof,u_hazeK; uniform vec3 u_haze,u_eyeP; uniform vec4 u_mA[16]; uniform vec3 u_mC[16]; uniform sampler2D u_profTex;
float hash21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float vnoise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y); }
float fbm(vec2 p){ return vnoise(p)*0.5+vnoise(p*2.1+3.0)*0.25+vnoise(p*4.3+7.0)*0.15+vnoise(p*8.7+1.0)*0.10; }
void main(){ vec3 d=normalize(u_f+u_r*v_p.x*u_tan.x+u_u*v_p.y*u_tan.y);
  float e=d.y; vec3 c=mix(u_zenith,u_horizon,pow(clamp(1.0-e,0.0,1.0),u_pow)); c=mix(c,u_haze,exp(-max(e,0.0)*u_hazeK));
  if(e>0.03){ vec2 cp=d.xz/(e+0.30); float cn=fbm(vec2(cp.x*0.42+cp.y*0.24,(cp.y-cp.x*0.55)*1.9)+vec2(11.0,4.0)); float cs=smoothstep(0.47,0.80,cn)*smoothstep(0.04,0.24,e)*0.36; c=mix(c,vec3(0.92,0.95,1.0),cs); }   // [T4] thin white cirrus streaks
  float s=max(dot(d,u_sunDir),0.0); c+=u_sunCol*(pow(s,700.0)*0.45+pow(s,90.0)*0.14+pow(s,28.0)*0.22+pow(s,10.0)*0.05)*u_glow;
  float az=degrees(atan(d.x,d.z)), el=degrees(asin(clamp(e,-1.0,1.0)));
  if(e<0.0){ float g=fbm(vec2(az*0.35,el*1.7)); vec3 gc=mix(u_farGround,u_farGround*vec3(1.5,1.25,0.7),g); c=mix(mix(u_fogCol,u_horizon,0.5),gc,clamp(-el*0.12,0.0,0.75)); }
  if(u_prof>0.5){ vec4 pr=texture(u_profTex,vec2(az/360.0,0.5)); float sk=pr.a*45.0;
    if(el<sk+0.6){ vec3 hz=mix(mix(u_horizon,u_fogCol,0.5),u_haze,0.6); vec3 base=pr.rgb; float lat=u_eyeP.x*cos(radians(az))-u_eyeP.z*sin(radians(az));
      for(int k=0;k<3;k++){ float fk=float(k); float D=(k==0?6000.0:(k==1?1800.0:700.0)); float azk=az+degrees(lat/D); float hk;
        if(k==0) hk=sk+0.18*(vnoise(vec2(az*9.0,1.0))-0.5);
        else { float prd=(k==1?19.0:12.0); float r1=vnoise(vec2(azk/prd+fk*31.7,fk*7.3)); float r2=vnoise(vec2(azk/(prd*0.37)+fk*11.1,3.0+fk)); hk=sk*((k==1?0.40:0.16)+(k==1?0.50:0.44)*(0.75*r1+0.25*r2)); }
        float m=1.0-smoothstep(hk-0.10,hk,el); if(m<=0.0) continue;
        float b1=fbm(vec2(azk*(0.22+0.10*fk)+fk*5.0,el*(0.55+0.25*fk)+fk*3.0)); float b2=fbm(vec2(azk*0.9+fk*9.0,el*2.2+fk)); float sp=vnoise(vec2(azk*(18.0+10.0*fk),el*(40.0+22.0*fk)+fk*7.0));
        vec3 mc=mix(vec3(0.33,0.47,0.22),base,0.15);
        mc=mix(mc,vec3(0.86,0.50,0.20),smoothstep(0.54,0.64,b1)*0.85); mc=mix(mc,vec3(0.74,0.27,0.15),smoothstep(0.56,0.67,b2)*smoothstep(0.50,0.62,b1)*0.8);
        mc=mix(mc,vec3(0.80,0.70,0.26),smoothstep(0.64,0.78,1.0-b2)*0.45); mc=mix(mc,vec3(0.14,0.30,0.20),smoothstep(0.62,0.76,1.0-b1)*0.40);
        mc*=0.86+0.28*sp; float sl=clamp((hk-el)/max(hk*0.5,0.6),0.0,1.0); mc*=1.16-0.36*sl;
        float haze=(k==0?0.50:(k==1?0.20:0.05))*(1.0-0.3*clamp(el/max(sk,1.0),0.0,1.0)); if(k==0) mc=mix(mc,vec3(0.47,0.64,0.76),0.50);
        mc=mix(mc,hz,haze); c=mix(c,mc,m); }
      c=mix(c,hz,0.6*(1.0-smoothstep(0.0,1.8,el))*step(0.0,el)); } }
  int n=u_prof>0.5?0:int(u_mN);
  for(int i=0;i<16;i++){ if(i>=n) break; vec4 a=u_mA[i]; if(el>a.z*1.45+0.5) continue;
    float da=abs(mod(az-a.x+540.0,360.0)-180.0); float edge=min(a.y*0.5,8.0); float w=1.0-smoothstep(a.y-edge,a.y+edge,da); if(w<=0.0) continue;
    float fi=float(i); float hgt=a.z*w*(0.62+0.75*fbm(vec2(az*0.085+fi*17.3,fi*3.1)))-0.4*(1.0-w);
    float m=smoothstep(hgt,hgt-0.12,el); if(m<=0.0) continue;
    float pz=fbm(vec2(az*1.3+fi*5.0,el*2.6+fi)); float pz2=fbm(vec2(az*3.7,el*7.0+fi*9.0));
    vec3 mc=u_mC[i]; mc=mix(mc,mc*vec3(1.9,0.95,0.35),smoothstep(0.52,0.72,pz)); mc=mix(mc,mc*vec3(0.55,0.8,0.6),smoothstep(0.55,0.8,pz2));
    mc*=0.75+0.5*clamp(dot(normalize(vec3(-sin(radians(az)),0.6,-cos(radians(az)))),u_sunDir),0.0,1.0);
    float haze=a.w*(1.0-0.5*clamp(el/max(a.z,0.5),0.0,1.0)); mc=mix(mc,mix(u_horizon,u_fogCol,0.5),haze);
    c=mix(c,mc,m); }
  float disc=smoothstep(cos(radians(u_sunSize*1.9)),cos(radians(u_sunSize*0.2)),dot(d,u_sunDir)); c=mix(c,vec3(1.6,1.5,1.3),disc*step(0.0,e+0.02));
  o=vec4(c,1.0); }`, []);
  const FS_VS = `out vec2 v_uv; void main(){ vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2)); v_uv=p; gl_Position=vec4(p*2.0-1.0,0.0,1.0); }`;
  const progBright = program(FS_VS, `in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; uniform vec2 u_px; uniform float u_thr;
void main(){ vec3 c=texture(u_tex,v_uv+u_px*vec2(-1,-1)).rgb+texture(u_tex,v_uv+u_px*vec2(1,-1)).rgb+texture(u_tex,v_uv+u_px*vec2(-1,1)).rgb+texture(u_tex,v_uv+u_px*vec2(1,1)).rgb; c*=0.25; float l=max(c.r,max(c.g,c.b)); o=vec4(c*smoothstep(u_thr,u_thr+0.25,l),1.0); }`, []);
  const progBlur = program(FS_VS, `in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; uniform vec2 u_dir;
void main(){ vec3 c=texture(u_tex,v_uv).rgb*0.20; c+=(texture(u_tex,v_uv+u_dir*1.4).rgb+texture(u_tex,v_uv-u_dir*1.4).rgb)*0.17; c+=(texture(u_tex,v_uv+u_dir*3.3).rgb+texture(u_tex,v_uv-u_dir*3.3).rgb)*0.12; c+=(texture(u_tex,v_uv+u_dir*5.2).rgb+texture(u_tex,v_uv-u_dir*5.2).rgb)*0.07; c+=(texture(u_tex,v_uv+u_dir*7.1).rgb+texture(u_tex,v_uv-u_dir*7.1).rgb)*0.04; o=vec4(c,1.0); }`, []);
  const progPost = program(`out vec2 v_uv; flat out float v_vis; uniform sampler2D u_depth; uniform vec2 u_sunUV; uniform float u_sunOn;
void main(){ vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2)); v_uv=p; gl_Position=vec4(p*2.0-1.0,0.0,1.0); float vis=0.0;
  if(u_sunOn>0.5){ for(int i=0;i<9;i++){ vec2 off=vec2(float(i%3)-1.0,float(i/3)-1.0)*0.011; vis+=step(0.999995,textureLod(u_depth,clamp(u_sunUV+off,0.001,0.999),0.0).r); } vis/=9.0; } v_vis=vis; }`, `in vec2 v_uv; flat in float v_vis; out vec4 o; uniform sampler2D u_scene,u_bloom; uniform vec2 u_sunUV; uniform vec3 u_sunCol,u_tint;
uniform float u_bloomStr,u_glare,u_sunOn,u_mb,u_vig,u_exp,u_con,u_sat,u_asp,u_lines,u_time; uniform vec4 u_flare; uniform vec2 u_flare2;
float h21(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
void main(){ vec2 cc=v_uv-vec2(0.5,0.5); vec3 col;
  float r2=dot(cc,cc)*2.0; float yb=clamp(1.0-v_uv.y,0.0,1.0); float amt=u_mb*0.13*r2*sqrt(r2)*(0.08+1.6*yb*yb);
  if(amt>0.004){ vec3 acc=vec3(0.0); for(int i=0;i<6;i++){ acc+=texture(u_scene,v_uv-cc*amt*float(i)*0.2).rgb; } col=acc/6.0; } else col=texture(u_scene,v_uv).rgb;
  col+=texture(u_bloom,v_uv).rgb*u_bloomStr;
  if(u_sunOn>0.5&&v_vis>0.0){ float vis=v_vis;
    vec2 sd=(v_uv-u_sunUV)*vec2(u_asp,1.0); vec2 ax=(u_sunUV-vec2(0.5,0.5))*vec2(u_asp,1.0); float al=length(ax); ax=al>0.001?ax/al:vec2(1.0,0.0);
    float da=dot(sd,ax)/u_flare2.y, dp=dot(sd,vec2(-ax.y,ax.x)); float rr=sqrt(da*da+dp*dp); float d2=dot(sd,sd);
    float core=exp(-d2*300.0)*1.0+exp(-d2*95.0)*0.85+exp(-d2*30.0)*0.22;                                       // soft white core (~80 px radius at 1080p)
    float disc=(1.0-smoothstep(u_flare2.x*0.70,u_flare2.x*1.06,rr))*u_flare.y+exp(-pow((rr-u_flare2.x*0.88)/0.03,2.0))*u_flare.z;   // translucent halo ellipse stretched along centre->sun, faint rim
    vec3 gl=clamp((vec3(1.0,0.98,0.90)*core*u_flare.x+vec3(1.0,0.95,0.80)*disc)*u_glare*vis,0.0,1.0); col=col+(vec3(1.0)-min(col,vec3(1.0)))*gl; }
  if(u_lines>0.01){ float an=atan(cc.y,cc.x*u_asp); float rr=length(cc*vec2(u_asp,1.0)); float ai=an*38.0; float n1=mix(h21(vec2(floor(ai),floor(u_time*30.0))),h21(vec2(floor(ai)+1.0,floor(u_time*30.0))),fract(ai)); float ln=smoothstep(0.80,0.97,n1)*smoothstep(0.22,0.75,rr)*u_lines; col=mix(col,vec3(1.0,0.97,0.9),ln*0.6); }
  col*=u_exp; float l=dot(col,vec3(0.299,0.587,0.114)); col=mix(vec3(l),col,u_sat); col=(col-0.5)*u_con+0.5; col*=u_tint; col*=1.0-u_vig*dot(cc,cc)*1.6;
  o=vec4(clamp(col,0.0,1.0),1.0); }`, []);
  const progPart = program(`
in vec3 a_pos; in vec3 a_nrm; in vec3 a_col; in vec2 a_uv; uniform mat4 u_vp; out vec4 v_c; out vec2 v_uv; void main(){ v_c=vec4(a_col,a_nrm.x); v_uv=a_uv; gl_Position=u_vp*vec4(a_pos,1.0); }`, `
in vec4 v_c; in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; void main(){ vec4 t=texture(u_tex,v_uv); o=vec4(t.rgb*v_c.rgb*t.a*v_c.a,1.0); }`, ['a_pos', 'a_nrm', 'a_col', 'a_uv']);

  // ---------------------------------------------------------------- textures (TEXGEN with internal fallbacks)
  const EXT = { partV: null, partF: null, partA: null };   // round-3 hooks: extra particle emitters, called inside particles() as fn(add, cam, kart, tick)
  const TEX = {};
  const FALLBACK = {   // base rgb, contrast, alpha mode
    dirt: [[150, 84, 30], 0.35], litter: [[96, 58, 26], 0.45], grass: [[70, 140, 28], 0.35], stone: [[176, 164, 138], 0.25], planks: [[150, 105, 60], 0.3], rock: [[120, 122, 112], 0.4],
    bark: [[70, 52, 38], 0.4], conifer: [[30, 78, 34], 0.5, 'tri'], leaves: [[235, 235, 235], 0.35, 'blob'], wattle: [[88, 62, 40], 0.4, 'weave'], roof: [[70, 56, 50], 0.3], plaster: [[226, 218, 200], 0.1],
    timber: [[62, 44, 32], 0.35], tallgrass: [[90, 150, 40], 0.4, 'blade'], blob: [[255, 255, 255], 0, 'glow'], star8: [[255, 244, 170], 0, 'star8'], spark: [[255, 230, 90], 0, 'star'], flame: [[200, 225, 255], 0, 'glow'], smoke: [[200, 200, 200], 0, 'glow'], white: [[255, 255, 255], 0],
  };
  function fallbackTex(name) {
    const N = 128, d = new Uint8ClampedArray(N * N * 4), spec = FALLBACK[name] || FALLBACK.white, base = spec[0], con = spec[1], mode = spec[2], seed = name.length * 97 + name.charCodeAt(0);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const n = tnoise(x / 8, y / 8, 16, seed) * 0.5 + tnoise(x / 3, y / 3, 43, seed + 5) * 0.3 + h2(x, y, seed) * 0.2; let k = 1 + con * (n - 0.5) * 2, a = 255;
      const u = x / N, v = y / N;
      if (name === 'planks' || name === 'timber') { const pl = Math.floor(v * 6); k *= 0.85 + 0.3 * h2(pl, 3, seed); if ((v * 6) % 1 < 0.06) k *= 0.45; k *= 0.9 + 0.2 * tnoise(x / 40, y / 2, 64, seed + 9); }
      if (name === 'stone') { const bx = (u * 4 + (Math.floor(v * 4) % 2) * 0.5) % 1, by = (v * 4) % 1; if (bx < 0.04 || by < 0.06) k *= 0.6; }
      if (name === 'roof') { if ((v * 10) % 1 < 0.12) k *= 0.6; }
      if (mode === 'tri') { const t = (u * 6) % 1, edge = 0.25 + 0.5 * Math.abs(t - 0.5) * 2; a = (v > 0.72 && (v - 0.72) / 0.28 > 1 - edge) ? 0 : 255; if (n < 0.33) a = v > 0.2 ? 0 : 255; k *= 0.6 + 0.8 * n; }
      if (mode === 'blob') { a = tnoise(x / 10, y / 10, 12, seed + 3) * 0.6 + tnoise(x / 4, y / 4, 32, seed + 4) * 0.4 > 0.42 ? 255 : 0; k = 0.7 + 0.6 * n; }
      if (mode === 'weave') { const row = Math.floor(v * 10), ph = (u * 6 + (row % 2) * 0.5) % 1; a = (v * 10) % 1 < 0.78 || ph < 0.12 ? 255 : 0; k *= 0.7 + 0.5 * Math.abs(ph - 0.5); }
      if (mode === 'blade') { const bl = Math.floor(u * 22), hh = 0.35 + 0.65 * h2(bl, 1, seed), cx = (bl + 0.5 + 0.35 * (h2(bl, 2, seed) - 0.5) * (1 - v) * 3) / 22; a = (1 - v) < hh && Math.abs(u - cx) < 0.016 * (0.4 + v) ? 255 : 0; k = 0.6 + 0.7 * (1 - v); }
      if (mode === 'star') { const dx = u - 0.5, dy = v - 0.5, r = Math.hypot(dx, dy), an = Math.atan2(dy, dx), st = 0.5 + 0.5 * Math.cos(an * 4); a = 255 * Math.max(0, Math.min(1, (0.46 * (0.25 + 0.75 * Math.pow(st, 3)) - r) * 14 + Math.max(0, 0.12 - r) * 30)); k = 1; }
      if (mode === 'star8') { const dx = u - 0.5, dy = v - 0.5, r = Math.hypot(dx, dy), an = Math.atan2(dy, dx), st = Math.pow(0.5 + 0.5 * Math.cos(an * 8), 0.8), lim = 0.20 + 0.26 * st; a = 255 * Math.max(0, Math.min(1, (lim - r) * 8)) * (0.6 + 0.4 * Math.max(0, 1 - r * 3.0)); k = 1; }
      if (mode === 'glow') { const r = Math.hypot(u - 0.5, v - 0.5); a = 255 * Math.pow(Math.max(0, 1 - r * 2), 2); k = 1; }
      const i = (y * N + x) * 4; d[i] = base[0] * k; d[i + 1] = base[1] * k; d[i + 2] = base[2] * k; d[i + 3] = a;
    }
    return { w: N, h: N, data: d };
  }
  function makeTex(name) {
    let t = null;
    try { if (name !== 'white' && window.TEXGEN && typeof window.TEXGEN[name] === 'function') t = window.TEXGEN[name](); } catch (e) { console.warn('TEXGEN.' + name + ' failed', e); }
    const real = !!(t && t.data && t.w); if (!real) t = fallbackTex(name);
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, t.w, t.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(t.data.buffer, t.data.byteOffset, t.w * t.h * 4));
    gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); aniso();
    if (name === 'blob') { gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); }   // [A r5]
    let r = 0, g = 0, b = 0, n = 0; for (let i = 0; i < t.w * t.h * 4; i += 16) if (t.data[i + 3] > 127) { r += t.data[i]; g += t.data[i + 1]; b += t.data[i + 2]; n++; }
    n = n || 1; TEX[name] = { tex, mean: [r / n / 255, g / n / 255, b / n / 255], real };
  }
  const TEXNAMES = ['blob', 'star8', 'dirt', 'litter', 'grass', 'stone', 'planks', 'rock', 'bark', 'conifer', 'leaves', 'wattle', 'roof', 'plaster', 'timber', 'tallgrass', 'spark', 'flame', 'smoke', 'white'];
  // [V-TEX] fork V: TEXNAMES.push('name'); FALLBACK.name = [[r,g,b], contrast, mode];
  TEXNAMES.push('leafcard', 'bough', 'daisy', 'leaf1');
  FALLBACK.leafcard = [[235, 235, 235], 0.35, 'blob']; FALLBACK.bough = [[30, 78, 34], 0.5, 'tri']; FALLBACK.daisy = [[240, 240, 230], 0.1, 'blob']; FALLBACK.leaf1 = [[240, 236, 220], 0.2, 'blob'];
  TEXNAMES.push('bladeleaf'); FALLBACK.bladeleaf = [[200, 225, 170], 0.2, 'blob'];
  TEXNAMES.push('leafspray'); FALLBACK.leafspray = [[235, 225, 205], 0.35, 'blob'];   // [T r5]
  // [V-TEX-END]
  // ----------------------------------------------------------------
  // [F-TEX] fork F: TEXNAMES.push('name'); FALLBACK.name = [[r,g,b], contrast, mode];
  // [F-TEX-END]
  // ----------------------------------------------------------------
  // [X-TEX] fork X: TEXNAMES.push('name'); FALLBACK.name = [[r,g,b], contrast, mode];
  TEXNAMES.push('starx'); FALLBACK.starx = [[255, 255, 255], 0, 'star8'];   // thin-arm 8-point asterisk (clip's skid sparks)
  TEXNAMES.push('logwood', 'logend', 'strata', 'wallstone', 'sand'); FALLBACK.sand = [[200, 174, 128], 0.25]; FALLBACK.logwood = [[130, 114, 96], 0.3]; FALLBACK.logend = [[172, 112, 62], 0.2]; FALLBACK.strata = [[120, 120, 118], 0.4]; FALLBACK.wallstone = [[152, 148, 138], 0.3];   // [R] log fence, rock cutting, parapet blocks
  // [X-TEX-END]

  // [A-TEX] fork A (round 4): TEXNAMES.push('name'); FALLBACK.name = [[r,g,b], contrast, mode];
  TEXNAMES.push('boards'); FALLBACK.boards = [[150, 104, 60], 0.3];   // [A r5] wall boards (1024 px) for the timber buildings
  // [A-TEX-END]
  // [M-TEX] main (round 4)
  TEXNAMES.push('needles'); FALLBACK.needles = [[34, 74, 44], 0.5, 'tri'];
  // [M-TEX-END]
  // ----------------------------------------------------------------

  // ---------------------------------------------------------------- render targets
  let fboScene, texScene, texDepth, fboB, texB, fboC, texC, fboShadow, texShadow, shSize = 0;
  function mkTex(w, h, ifmt, fmt, type, filt) { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, null); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filt); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filt); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t; }
  function makeTargets() {
    texScene = mkTex(W, H, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR); texDepth = mkTex(W, H, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
    fboScene = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboScene); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texScene, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, texDepth, 0);
    const w4 = Math.max(1, W >> 2), h4 = Math.max(1, H >> 2);
    texB = mkTex(w4, h4, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR); fboB = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboB); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texB, 0);
    texC = mkTex(w4, h4, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR); fboC = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboC); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texC, 0);
    if (AA.fbo) { gl.deleteFramebuffer(AA.fbo); gl.deleteRenderbuffer(AA.rc); gl.deleteRenderbuffer(AA.rd); AA.fbo = null; } AA.want = aaWant(); AA.n = AA.want;   // [A r5] multisampled scene target
    if (AA.n > 1) { AA.rc = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, AA.rc); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, AA.n, gl.RGBA8, W, H); AA.rd = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, AA.rd); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, AA.n, gl.DEPTH_COMPONENT24, W, H);
      AA.fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, AA.fbo); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, AA.rc); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, AA.rd);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { console.warn('multisampled scene target incomplete: anti-aliasing off'); AA.n = 0; } } else AA.n = 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  function makeShadow() {
    const s = LOOK.shadow.size | 0; if (s === shSize) return; shSize = s;
    texShadow = mkTex(s, s, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    fboShadow = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fboShadow); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, texShadow, 0); gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // ---------------------------------------------------------------- geometry builders
  const MATS = {   // name -> texture, flags
    bark: { tex: 'bark' }, conifer: { tex: 'conifer', alpha: 0.4, fol: 1, nf: 1 }, leavesSolid: { tex: 'leaves', fol: 1, solidLeaf: 1, nf: 1 }, leaves: { tex: 'leaves', alpha: 0.4, fol: 1, nf: 1 },
    tallgrass: { tex: 'tallgrass', alpha: 0.35, fol: 1, noShadow: 1 }, rock: { tex: 'rock' }, planks: { tex: 'planks' }, stone: { tex: 'stone' }, plaster: { tex: 'plaster' }, roof: { tex: 'roof' },
    timber: { tex: 'timber' }, wattle: { tex: 'wattle', alpha: 0.4, fol: 1 }, flat: { tex: 'white' },
  };
  // [V-MAT] fork V: MATS.name = { tex: 'name', ... };
  MATS.leafcard = { tex: 'leafcard', alpha: 0.45, fol: 1, nf: 1 }; MATS.bough = { tex: 'bough', alpha: 0.4, fol: 1, nf: 1 }; MATS.coniferSolid = { tex: 'conifer', fol: 1, nf: 1 }; MATS.litterObj = { tex: 'litter' };
  MATS.blade = { tex: 'white', fol: 1, noShadow: 1 }; MATS.daisy = { tex: 'daisy', alpha: 0.5, fol: 1, noShadow: 1 }; MATS.leaffall = { tex: 'leaf1', alpha: 0.5, fol: 1, noShadow: 1 };
  MATS.bladeleaf = { tex: 'bladeleaf', alpha: 0.5, fol: 1, noShadow: 1, nfd: 0.45 };
  MATS.tallgrass.nfd = 0.6; MATS.blade.nfd = 0.7; MATS.daisy.nfd = 1.5; MATS.leaffall.nfd = 1.2;   // [G r4] near-lens fade distances (m)
  MATS.leafspray = { tex: 'leafspray', alpha: 0.4, fol: 1, nf: 1, nfd: 3.0 };   // [T r5] small pinnate-leaf sprays of the broadleaf trees
  // [V-MAT-END]
  // ----------------------------------------------------------------
  // [F-MAT] fork F: MATS.name = { tex: 'name', ... };
  // [F-MAT-END]
  // ----------------------------------------------------------------
  // [X-MAT] fork X: MATS.name = { tex: 'name', ... };
  MATS.logwood = { tex: 'logwood' }; MATS.logend = { tex: 'logend' }; MATS.strata = { tex: 'strata' }; MATS.wallstone = { tex: 'wallstone' }; MATS.sand = { tex: 'sand' };   // [R]
  MATS.fshade = { tex: 'grass', noShadow: 1 }; MATS.logwood.emis = 0.4; MATS.logend.emis = 0.4; MATS.froof = { tex: 'roof', emis: 0.45 };   // [F r5] ground-shadow decal; emis = self-colour kept in shade (needs the drawBatches line requested from fork A)
  // [X-MAT-END]

  // [A-MAT] fork A (round 4): MATS.name = { tex: 'name', ... };
  // [A-MAT-END]
  // [M-MAT] main (round 4)
  MATS.needles = { tex: 'needles', alpha: 0.4, fol: 1, nf: 1 }; MATS.boards = { tex: 'planks' };
  // [M-MAT-END]
  MATS.rockE = { tex: 'rock', emis: 0.5 };   // [main r5] boulders that must keep their sunlit colour (stone row along the track, clip f690-f760)
  MATS.logwoodS = { tex: 'logwood', emis: 0.22 }; MATS.logendS = { tex: 'logend', emis: 0.12 };   // [main r5] log fences standing in baked shade (forest stretch f500-f620): dark weathered wood, not the sun-fence's warm tan
  // ----------------------------------------------------------------
  function newBatch() { return { v: [], i: [], n: 0 }; }
  function pushV(b, p, n, c, u, v) { b.v.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], u, v); return b.n++; }
  function quad(b, p0, p1, p2, p3, n, c, u0, v0, u1, v1) { const a = pushV(b, p0, n, c, u0, v1), d = pushV(b, p1, n, c, u1, v1), e = pushV(b, p2, n, c, u1, v0), f = pushV(b, p3, n, c, u0, v0); b.i.push(a, d, e, a, e, f); }
  function quadN(b, p0, p1, p2, p3, n0, n1, n2, n3, c, u0, v0, u1, v1) { const a = pushV(b, p0, n0, c, u0, v1), d = pushV(b, p1, n1, c, u1, v1), e = pushV(b, p2, n2, c, u1, v0), f = pushV(b, p3, n3, c, u0, v0); b.i.push(a, d, e, a, e, f); }
  function rotY(p, a) { const c = Math.cos(a), s = Math.sin(a); return [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c]; }
  function box(b, ctr, sz, rot, c, uvs, tf) {   // oriented box (rot about y, radians); uvs = metres per texture repeat; tf optional transform fn
    const hx = sz[0] / 2, hy = sz[1] / 2, hz = sz[2] / 2, k = 1 / (uvs || 2);
    const F = [[[1, 0, 0], [hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], sz[2], sz[1]], [[-1, 0, 0], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz], sz[2], sz[1]],
      [[0, 0, 1], [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz], sz[0], sz[1]], [[0, 0, -1], [hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz], sz[0], sz[1]],
      [[0, 1, 0], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz], sz[0], sz[2]], [[0, -1, 0], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz], sz[0], sz[2]]];
    for (const f of F) { const P = [1, 2, 3, 4].map(j => { let q = rotY(f[j], rot); q = [q[0] + ctr[0], q[1] + ctr[1], q[2] + ctr[2]]; return tf ? tf(q) : q; }); const n = rotY(f[0], rot); quad(b, P[0], P[1], P[2], P[3], n, c, 0, 0, f[5] * k, f[6] * k); }
  }
  function cyl(b, base, top, r0, r1, seg, c, uRep, vRep, v0) {   // vertical-ish frustum between two points; v runs v0..v0+vRep bottom->top (v=1 bottom of texture)
    const ax = [top[0] - base[0], top[1] - base[1], top[2] - base[2]], L = Math.hypot(ax[0], ax[1], ax[2]) || 1, start = b.n; v0 = v0 || 0;
    for (let s = 0; s <= seg; s++) {
      const a = s / seg * Math.PI * 2, cx = Math.cos(a), sz = Math.sin(a), sl = (r0 - r1) / L, nl = Math.hypot(1, sl), n = [cx / nl, sl / nl, sz / nl];
      pushV(b, [base[0] + cx * r0, base[1], base[2] + sz * r0], n, c, s / seg * uRep, v0 + vRep);
      pushV(b, [top[0] + cx * r1, top[1], top[2] + sz * r1], n, c, s / seg * uRep, v0);
    }
    for (let s = 0; s < seg; s++) { const a = start + s * 2; b.i.push(a, a + 1, a + 3, a, a + 3, a + 2); }
  }
  let ICO = null;
  function icoBase(sub) {
    const t = (1 + Math.sqrt(5)) / 2; let V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(norm);
    let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let s = 0; s < sub; s++) { const cache = {}, F2 = []; const mid = (a, b2) => { const k = a < b2 ? a + '_' + b2 : b2 + '_' + a; if (cache[k] == null) { cache[k] = V.length; V.push(norm([V[a][0] + V[b2][0], V[a][1] + V[b2][1], V[a][2] + V[b2][2]])); } return cache[k]; }; for (const f of F) { const a = mid(f[0], f[1]), b2 = mid(f[1], f[2]), c = mid(f[2], f[0]); F2.push([f[0], a, c], [f[1], b2, a], [f[2], c, b2], [a, b2, c]); } F = F2; }
    return { V, F };
  }
  function blob(b, ctr, rad, sub, c, amp, seed, uvk, sphN) {   // noisy ellipsoid; sphN: use radial normals
    ICO = ICO || [icoBase(0), icoBase(1), icoBase(2)]; const g = ICO[sub], start = b.n;
    for (const v of g.V) {
      const d = 1 + amp * (fbm(v[0] * 1.7 + seed, v[1] * 1.7 + v[2] * 1.3 + seed * 0.37, seed | 0) - 0.5) * 2;
      const p = [ctr[0] + v[0] * rad[0] * d, ctr[1] + v[1] * rad[1] * d, ctr[2] + v[2] * rad[2] * d];
      const n = norm([v[0] / rad[0], v[1] / rad[1] + (sphN ? 0.25 : 0), v[2] / rad[2]]);
      pushV(b, p, n, c, (Math.atan2(v[2], v[0]) / 6.283 + 0.5) * uvk * (rad[0] + rad[2]) * 0.5, (0.5 - v[1] * 0.5) * uvk * rad[1]);
    }
    for (const f of g.F) b.i.push(start + f[0], start + f[1], start + f[2]);
  }
  let simH = (x, z) => 0;
  const colOf = (c, name, def) => { if (!c) return def || [1, 1, 1]; const m = TEX[name] ? TEX[name].mean : [0.5, 0.5, 0.5], g = LOOK.objGain || 1; return [Math.min(3, c[0] / 255 / Math.max(0.04, m[0]) * g), Math.min(3, c[1] / 255 / Math.max(0.04, m[1]) * g), Math.min(3, c[2] / 255 / Math.max(0.04, m[2]) * g)]; };
  const flatC = c => [c[0] / 255, c[1] / 255, c[2] / 255];
  const BUILD = {
    conifer(B, o, R) {
      const p = o.p, h = o.h || 12, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], tr = 0.011 * h + 0.09, far = distRoadV(p[0], p[2]) > (LOOK.lodDist || 80), r = (o.r || h * 0.22) * (far ? 1.15 : 0.98);
      const oc = o.c || [44, 86, 60], c = colOf(oc, far ? 'bough' : 'needles'), cs = colOf(oc, 'conifer'), ht = h * 0.80, ur = Math.max(2, Math.round(6.283 * tr / 0.9));
      cyl(B.bark, [p[0], y0 - 0.3, p[2]], [p[0], y0 + ht, p[2]], far ? tr : tr * 0.74, tr * 0.35, far ? 5 : 7, far ? [0.62, 0.55, 0.48] : [0.40, 0.37, 0.36], ur, ht / 1.6);
      const onG = clsAtM(p[0], p[2]) === 0, mh = (0.35 + 0.04 * h) * (onG ? 0.4 : 0.8), mr = (tr * 2.0 + 0.30) * (onG ? 0.6 : 0.85);   // root / litter mound at the trunk base (small on grass: clip f150)
      cyl(B.litterObj, [p[0], y0 - 0.35, p[2]], [p[0], y0 + mh, p[2]], mr, tr * 0.9, far ? 6 : 9, [0.66, 0.64, 0.62], Math.max(2, Math.round(6.283 * mr / 1.5)), (mh + 0.35) / 1.2);
      const n = far ? 4 : Math.max(8, Math.min(15, Math.round(h / 1.9))), rot = R() * 6.28, y1 = y0 + h * (far ? 0.17 : 0.27), span = h * (far ? 0.80 : 0.71);
      for (let i = 0; i < n; i++) {
        const f = i / (n - 1), yb = y1 + span * f, rb = r * (1 - 0.88 * f) + 0.12, th = span / n * 1.5, k = 0.85 + 0.3 * R();
        const cc = [c[0] * k, c[1] * k, c[2] * k], dk = [cs[0] * 0.30 * k, cs[1] * 0.32 * k, cs[2] * 0.36 * k], start = B.coniferSolid.n, seg = far ? 5 : 6, rc = rb * 0.34 + 0.05;
        for (let s = 0; s <= seg; s++) { const a = rot + i * 0.7 + s / seg * 6.2832, cx = Math.cos(a), sz = Math.sin(a), nl = Math.hypot(th, rc), nn = [cx * th / nl, rc / nl + 0.2, sz * th / nl]; pushV(B.coniferSolid, [p[0] + cx * rc, yb - th * 0.15, p[2] + sz * rc], nn, dk, s / seg * 3, 0.6); pushV(B.coniferSolid, [p[0], Math.min(yb + th * 1.1, y0 + h), p[2]], nn, dk, s / seg * 3, 0); }
        for (let s = 0; s < seg; s++) { const a = start + s * 2; B.coniferSolid.i.push(a, a + 1, a + 3, a, a + 3, a + 2); }
        const nbr = far ? 5 : Math.round(6 + 5 * (1 - f));
        for (let j = 0; j < nbr; j++) {   // drooping boughs: wide at the trunk, pointed ragged tip (texture 'bough': tip = top row)
          const a = rot + i * 1.1 + (j + 0.6 * R()) / nbr * 6.2832, cx = Math.cos(a), sz = Math.sin(a), tx = -sz, tz = cx, L = rb * (0.95 + 0.35 * R()), w = Math.max(0.3, L * ((far ? 0.27 : 0.33) + 0.10 * R())), vr = 1, dr = L * (0.20 + 0.28 * R()), yt = yb + th * (0.30 + 0.35 * R()), tw = (R() - 0.5) * 0.5;
          const nn = norm([cx * 0.55, 0.8, sz * 0.55]), kk = 0.8 + 0.4 * R(), cb = [cc[0] * kk * 0.5, cc[1] * kk * 0.55, cc[2] * kk * 0.6], ct = [cc[0] * kk * 1.3, cc[1] * kk * 1.25, cc[2] * kk * 0.9];
          const b = far ? B.bough : B.needles, bx = p[0] + cx * rc * 0.3, bz = p[2] + sz * rc * 0.3, ex = p[0] + cx * L, ez = p[2] + sz * L, ey = yb - dr;
          const i0 = pushV(b, [bx - tx * w, yt + tw * w, bz - tz * w], nn, cb, 0, vr), i1 = pushV(b, [bx + tx * w, yt - tw * w, bz + tz * w], nn, cb, 1, vr), i2 = pushV(b, [ex + tx * w * 0.9, ey - tw * w, ez + tz * w * 0.9], nn, ct, 1, 0), i3 = pushV(b, [ex - tx * w * 0.9, ey + tw * w, ez - tz * w * 0.9], nn, ct, 0, 0);
          b.i.push(i0, i1, i2, i0, i2, i3);
        }
      }
    },
    tree(B, o, R) {   // [T r5] broadleaf: trunk + root flare -> limbs -> branches -> clusters of small pinnate-leaf spray cards on the branches (no solid crown lobes; sky shows between the clusters). Optional: o.tr trunk radius, o.fork fork height, o.cy / o.ry crown centre height / vertical semi-axis, o.lo lowest limb target (fraction of ry), o.rise, o.limbs, o.rs (replaces LOOK.treeScale), o.ls spray size factor, o.dens spray count factor, o.cap max sprays, o.cl cluster radius factor, o.droop, o.bk trunk tint, o.seed, o.inner extra low limbs
      if (o.seed != null) R = rng(o.seed);   // fixed shape for hand-placed trees (the default stream depends on the object's index)
      const p = o.p, h = o.h || 9, r = Math.max(o.r || h * 0.38, h * 0.21) * (o.rs || LOOK.treeScale || 1.25), y0 = p[1] == null ? simH(p[0], p[2]) : p[1], tr = o.tr || (0.012 * h + 0.10), far = distRoadV(p[0], p[2]) > (LOOK.lodDist || 80);
      const grn = o.c && o.c[1] >= o.c[0] ? 1 : 0, c0 = colOf(o.c, 'leafspray', [0.85, 0.45, 0.12]), c = grn ? [c0[0] * 1.12, c0[1] * 1.12, c0[2] * 1.05] : c0;   // green / yellow-green kinds: broader leaves -> larger, denser sprays
      const lean = [(R() - 0.5) * 0.9, 0, (R() - 0.5) * 0.9], ry = o.ry || Math.max(Math.min(r * 0.85, h * 0.36), Math.min(h * 0.24, r * 1.15)), cy = o.cy ? y0 + o.cy : y0 + h - ry * 1.05, C0 = [p[0] + lean[0], cy, p[2] + lean[2]];
      const fork = [p[0] + lean[0] * 0.6, o.fork ? y0 + o.fork : Math.max(y0 + h * 0.3, cy - ry * 0.9), p[2] + lean[2] * 0.6], bk = o.bk || [0.66, 0.58, 0.52], tl = fork[1] - y0 + 0.4, ur = Math.min(8, Math.max(2, Math.round(6.283 * tr / 0.9)));   // u must stay below 9 (uv.x > 9 marks falling-leaf vertices in the object shader)
      cyl(B.bark, [p[0], y0 - 0.4, p[2]], fork, tr * 1.1, tr * 0.72, far ? 6 : 9, bk, ur, tl / 1.6);
      { const fh = 0.8 + 0.03 * h, R3 = [1.75, 1.34, 1.14, 0], Y3 = [-0.45, fh * 0.28, fh * 0.62, fh]; R3[3] = (1.1 - 0.38 * Math.min(1, (fh + 0.4) / tl)) * 1.02; for (let k = 0; k < 3; k++) { const f0 = Math.min(1, (Y3[k] + 0.4) / tl), f1 = Math.min(1, (Y3[k + 1] + 0.4) / tl); cyl(B.bark, [p[0] + (fork[0] - p[0]) * Math.max(0, f0), y0 + Y3[k], p[2] + (fork[2] - p[2]) * Math.max(0, f0)], [p[0] + (fork[0] - p[0]) * f1, y0 + Y3[k + 1], p[2] + (fork[2] - p[2]) * f1], tr * R3[k], tr * R3[k + 1], far ? 6 : 10, bk, ur, (Y3[k + 1] - Y3[k]) / 1.6, (Y3[k] + 0.4) / 1.6); } }   // root flare (3 rings, concave)
      const bd = [0.50, 0.45, 0.43], tips = [], droop = o.droop == null ? 0.16 : o.droop, lmin = o.lmin || Math.max(1.7, Math.min(3.4, r * 0.3));
      const inside = q => { const ex = (q[0] - C0[0]) / r, ey = (q[1] - cy) / (ry * 1.02), ez = (q[2] - C0[2]) / r; return ex * ex + ey * ey + ez * ez; };
      const grow = (P, d, len, rad, lvl) => {   // one branch segment; splits until the pieces are short; every end piece carries a cluster of leaf sprays
        let E = [P[0] + d[0] * len, P[1] + d[1] * len, P[2] + d[2] * len]; for (let k = 0; k < 6 && lvl > 1 && inside(E) > 0.92 && len > 1.0; k++) { len *= 0.84; E = [P[0] + d[0] * len, P[1] + d[1] * len, P[2] + d[2] * len]; }
        tubeT(B.bark, P, E, rad, Math.max(0.025, rad * 0.62), lvl < 2 ? (far ? 5 : 7) : lvl < 3 ? 5 : 4, bd);
        if (len < lmin || lvl >= 5 || (far && lvl >= 2)) { tips.push([E, d]); return; }
        const nc = 2 + (R() < 0.55 ? 1 : 0);
        for (let j = 0; j < nc; j++) {
          const t = j === 0 ? 0.97 : 0.42 + 0.5 * R(), Q = [P[0] + d[0] * len * t, P[1] + d[1] * len * t, P[2] + d[2] * len * t], az = R() * 6.2832, sp = j === 0 ? 0.18 + 0.30 * R() : 0.62 + 0.50 * R();
          let px = Math.cos(az), py = (R() - 0.5) * 0.7, pz = Math.sin(az); const dt = px * d[0] + py * d[1] + pz * d[2]; px -= dt * d[0]; py -= dt * d[1]; pz -= dt * d[2]; const pl = Math.hypot(px, py, pz) || 1, cs = Math.cos(sp), sn = Math.sin(sp) / pl;
          const nd = norm([d[0] * cs + px * sn, (d[1] * cs + py * sn) * 0.82 - droop * (lvl - 1) * 0.5, d[2] * cs + pz * sn]);
          grow(Q, nd, len * (j === 0 ? 0.74 : 0.62) * (0.85 + 0.3 * R()), Math.max(0.03, rad * (j === 0 ? 0.62 : 0.5) * (1 - 0.25 * t)), lvl + 1);
        }
      };
      const NL = o.limbs || (far ? 4 : (r > 5.2 ? 6 : 5)), lo = o.lo == null ? -0.12 : o.lo, rise = o.rise == null ? 0.30 : o.rise;
      for (let i = 0; i < NL; i++) {   // limbs toward points on the crown ellipsoid; limb 0 is the leader
        const a = i * 2.39996 + R() * 0.7, f = NL > 1 ? i / (NL - 1) : 0, reach = i === 0 ? 0.10 : 0.60 + 0.30 * R(), yy = i === 0 ? 0.78 : 0.50 - (0.50 - lo) * f + 0.2 * (R() - 0.5);
        const E = [C0[0] + Math.cos(a) * reach * r, cy + yy * ry, C0[2] + Math.sin(a) * reach * r], dx = E[0] - fork[0], dy = E[1] - fork[1], dz = E[2] - fork[2], L = Math.hypot(dx, dy, dz) || 1;
        grow(fork, norm([dx / L, dy / L + (i === 0 ? 0 : rise), dz / L]), L * (i === 0 ? 0.62 : 0.58), tr * (i === 0 ? 0.60 : 0.46), 1);
      }
      for (let i = 0; i < (o.inner || 0); i++) {   // big trees: short low limbs that fill the underside of the crown near the trunk (the clip's sprays hang low over the road)
        const a = (NL + i) * 2.39996 + R() * 0.7, reach = 0.26 + 0.22 * R(), yy = -0.50 - 0.32 * R();
        const E = [C0[0] + Math.cos(a) * reach * r, cy + yy * ry, C0[2] + Math.sin(a) * reach * r], dx = E[0] - fork[0], dy = E[1] - fork[1], dz = E[2] - fork[2], L = Math.hypot(dx, dy, dz) || 1;
        grow(fork, norm([dx / L, dy / L + 0.15, dz / L]), L * 0.7, tr * 0.30, 1);
      }
      const s0 = Math.max(0.6, Math.min(0.9, 0.16 * r)) * (far ? 1.5 : 1) * (o.ls || (grn ? 1.3 : 1)), total = Math.round(Math.min(o.cap || (far ? 170 : 700), (far ? 3.8 : 10.5) * r * r / (s0 * s0)) * (o.dens || (grn ? 1.2 : 1))), per = Math.max(3, Math.round(total / Math.max(1, tips.length)));
      const rc = Math.max(1.1, Math.min(2.7, 0.24 * r)) * (o.cl || 1);
      for (const T of tips) { const e = T[0], d = T[1], kb = 0.80 + 0.40 * R(), hue = R() - 0.5;   // one leaf cluster per branch end: sprays radiating from around the tip, drooping, denser in the middle
        for (let k = 0; k < per; k++) {
          const a = R() * 6.2832, el = (R() - 0.35) * 1.4, rr = rc * Math.pow(R(), 0.6), al = (R() - 0.75) * rc * 1.2, ox = Math.cos(a) * Math.cos(el) * rr, oy = Math.sin(el) * rr * 0.62, oz = Math.sin(a) * Math.cos(el) * rr;
          const dr = R(), t2 = norm([ox / rc + d[0] * 0.5, oy / rc + d[1] * 0.3 + 0.10 - 0.8 * dr * dr, oz / rc + d[2] * 0.5]), s = s0 * (0.78 + 0.44 * R());
          const ctr = [e[0] + d[0] * al + ox + t2[0] * s * 0.5, e[1] + d[1] * al + oy + t2[1] * s * 0.5, e[2] + d[2] * al + oz + t2[2] * s * 0.5], n = norm([(R() - 0.5) * 1.5, 0.45 + 0.65 * R(), (R() - 0.5) * 1.5]);
          const depth = Math.sqrt(inside(ctr)), up = (ctr[1] - cy) / ry, k2 = (0.86 + 0.30 * R()) * kb * Math.min(1.05, 0.60 + 0.45 * depth) * (0.64 + 0.42 * Math.max(0, Math.min(1, up + 0.55))), h2c = hue * 0.6 + (R() - 0.5) * 0.5;
          const cc = [c[0] * k2 * (1 + 0.20 * h2c), c[1] * k2 * (1 - 0.25 * h2c), c[2] * k2 * (1 - 0.1 * h2c)];
          cardV(B.leafspray, ctr, n, t2, s, cc, [cc[0] * 0.78, cc[1] * 0.78, cc[2] * 0.78]);
        }
      }
      if (o.weep) for (const T of tips) { const e = T[0], ns = Math.max(2, Math.round(per * o.weep * 0.45));   // [main r5] weeping kind (the clip's yellow willow at f150-f300): strands of sprays hanging straight down from every branch end
        for (let k = 0; k < ns; k++) { const a = R() * 6.2832, rr = rc * 0.75 * Math.sqrt(R()), sx = e[0] + Math.cos(a) * rr, sz = e[2] + Math.sin(a) * rr, s = s0 * (0.8 + 0.4 * R()), len = Math.min(e[1] - (y0 + h * 0.16), ry * (0.9 + 0.9 * R())), nseg = Math.max(2, Math.floor(len / (s * 1.45))), kb = 0.82 + 0.36 * R(), sw = (R() - 0.5) * 0.25, na = R() * 6.2832;
          for (let q = 0; q < nseg; q++) { const yy = e[1] + 0.3 * rc - q * s * 1.45 - s, k2 = kb * (1.0 - 0.28 * q / nseg) * (0.9 + 0.2 * R()), cc = [c[0] * k2, c[1] * k2, c[2] * k2 * 0.9];
            cardV(B.leafspray, [sx + sw * q * 0.3, yy, sz + sw * q * 0.2], norm([Math.cos(na + q * 0.9), 0.25, Math.sin(na + q * 0.9)]), norm([sw * 0.4, -1, sw * 0.3]), s, cc, [cc[0] * 0.8, cc[1] * 0.8, cc[2] * 0.8]); } } }
    },
    bush(B, o, R) { const p = o.p, r = o.r || 1, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], cl = colOf(o.c, 'leafcard', [0.3, 0.55, 0.15]), nt = 4 + Math.floor(R() * 3), tw = [0.20, 0.14, 0.09];   // [G r4] leafy shrub: a few twigs carrying alpha-cut leaf cards, light on top, dark inside
      for (let i = 0; i < nt; i++) { const a = i / nt * 6.28 + R() * 0.8, el = 0.55 + 0.6 * R(), L = r * (0.7 + 0.4 * R()), dir = [Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el)], tip = [p[0] + dir[0] * L, y0 + dir[1] * L, p[2] + dir[2] * L];
        cyl(B.bark, [p[0] + dir[0] * 0.05, y0 - 0.05, p[2] + dir[2] * 0.05], tip, Math.max(0.012, r * 0.03), Math.max(0.006, r * 0.012), 4, tw, 1, 1);
        const nc = 5 + Math.floor(R() * 3); for (let j = 0; j < nc; j++) { const f = 0.35 + 0.7 * R(), ja = R() * 6.28, jr = r * 0.28 * R(), ctr = [p[0] + dir[0] * L * f + Math.cos(ja) * jr, y0 + dir[1] * L * f + r * 0.12 * R(), p[2] + dir[2] * L * f + Math.sin(ja) * jr], hk = Math.min(1, Math.max(0, (ctr[1] - y0) / (r * 0.9))), k = (0.5 + 0.7 * hk) * (0.85 + 0.3 * R());
          cardV(B.leafcard, ctr, norm([dir[0] * 0.6 + (R() - 0.5) * 0.5, 0.75, dir[2] * 0.6 + (R() - 0.5) * 0.5]), [dir[0] + (R() - 0.5) * 0.9, dir[1] * 0.6 + 0.25, dir[2] + (R() - 0.5) * 0.9], Math.max(0.3, r * 0.42) * (0.8 + 0.4 * R()), [cl[0] * k * 1.1, cl[1] * k * 1.1, cl[2] * k], [cl[0] * k * 0.7, cl[1] * k * 0.72, cl[2] * k * 0.75]); } }
      for (let i = 0; i < 5; i++) { const a = R() * 6.28, d = r * 0.35 * R(), k = 0.36 + 0.12 * R(); cardV(B.leafcard, [p[0] + Math.cos(a) * d, y0 + r * (0.25 + 0.25 * R()), p[2] + Math.sin(a) * d], norm([Math.cos(a) * 0.4, 0.9, Math.sin(a) * 0.4]), [Math.cos(a), 0.5, Math.sin(a)], Math.max(0.3, r * 0.45), [cl[0] * k, cl[1] * k, cl[2] * k]); } },
    grass(B, o, R) {
      const p = o.p, r = o.r || 1.5, c0 = colOf(o.c, 'tallgrass'), hv = R(), c = hv < 0.3 ? [c0[0] * 0.74, c0[1] * 0.84, c0[2] * 0.95] : hv > 0.62 ? [c0[0] * 1.24, c0[1] * 1.1, c0[2] * 0.72] : c0, n = Math.max(4, Math.min(90, Math.round(r * r * (o.dens || 6)))), hh = o.h || 0.9, fl = o.f || o.flowers, fc = fl ? colOf(fl, 'daisy') : null;
      for (let i = 0; i < n; i++) {
        const a = R() * 6.28, d = Math.sqrt(R()) * r, x = p[0] + Math.cos(a) * d, z = p[2] + Math.sin(a) * d, y = simH(x, z), w = (0.45 + 0.45 * R()) * Math.min(1.4, 0.7 + hh * 0.4), h = hh * (0.55 + 0.8 * R()), ro = R() * 3.14, k = 0.7 + 0.55 * R(), cc = [c[0] * k * 1.25, c[1] * k * 1.2, c[2] * k * 0.6], cd = [cc[0] * 0.45, cc[1] * 0.52, cc[2] * 0.5];
        for (let q = 0; q < 2; q++) { const an = ro + q * 1.571, dx = Math.cos(an) * w, dz = Math.sin(an) * w, lx = (R() - 0.5) * 0.5 * h, lz = (R() - 0.5) * 0.5 * h, b = B.tallgrass, N = norm([lx, 1, lz]), u0 = R();
          const i0 = pushV(b, [x - dx, y - 0.06, z - dz], N, cd, u0, 1), i1 = pushV(b, [x + dx, y - 0.06, z + dz], N, cd, u0 + 1, 1), i2 = pushV(b, [x + dx + lx, y + h, z + dz + lz], N, cc, u0 + 1, 0), i3 = pushV(b, [x - dx + lx, y + h, z - dz + lz], N, cc, u0, 0); b.i.push(i0, i1, i2, i0, i2, i3); }
        if (fc) for (let q = 0; q < 2; q++) { if (R() > 0.6) continue; const fa = R() * 6.28, ft = 0.2 + 0.9 * R(), nh = [Math.cos(fa) * Math.sin(ft), Math.cos(ft), Math.sin(fa) * Math.sin(ft)], k2 = 0.9 + 0.4 * R();
          cardV(B.daisy, [x + (R() - 0.5) * w * 1.4, y + h * (0.7 + 0.3 * R()), z + (R() - 0.5) * w * 1.4], nh, [0, 1, 0], 0.05 + 0.045 * R(), [fc[0] * k2, fc[1] * k2, fc[2] * k2]); }
      }
    },
    rock(B, o, R) { if (o.em) B = Object.assign(Object.create(B), { rock: B.rockE }); const p = o.p, s = o.s || [2, 1.5, 2], y0 = p[1] == null ? simH(p[0], p[2]) : p[1], c = colOf(o.c, 'rock'); const start = B.rock.n; blob(B.rock, [0, 0, 0], [s[0] / 2, s[1] / 2, s[2] / 2], 2, c, 0.28, R() * 99, 0.35, false); const a = (o.rot || 0) * DEG; for (let i = start; i < B.rock.n; i++) { const q = rotY([B.rock.v[i * 11], B.rock.v[i * 11 + 1], B.rock.v[i * 11 + 2]], a), n = rotY([B.rock.v[i * 11 + 3], B.rock.v[i * 11 + 4], B.rock.v[i * 11 + 5]], a); B.rock.v[i * 11] = q[0] + p[0]; B.rock.v[i * 11 + 1] = q[1] + y0 + s[1] * 0.3; B.rock.v[i * 11 + 2] = q[2] + p[2]; B.rock.v[i * 11 + 3] = n[0]; B.rock.v[i * 11 + 4] = n[1]; B.rock.v[i * 11 + 5] = n[2]; } },
    box(B, o) { if (o.mat === 'steel' || o.mat === 'flat') { box(B.flat, o.p, o.s || [1, 1, 1], (o.rot || 0) * DEG, o.c ? flatC(o.c) : [0.42, 0.44, 0.5], 2.5); return; }
      const m = { wood: 'planks', stone: 'stone', plaster: 'plaster', roof: 'roof', darkwood: 'timber', rock: 'rock', sleeper: 'planks' }[o.mat] || 'planks'; box(B[m], o.p, o.s || [1, 1, 1], (o.rot || 0) * DEG, o.mat === 'sleeper' && !o.c ? [1.5, 1.4, 1.25] : colOf(o.c, m), o.uv || 2.5); },
    rails(B, o) {   // railway track from a to b: two thin steel rails on pale sleepers lying on the deck/ground
      const a = o.a, b2 = o.b; if (!a || !b2) return; const L = Math.hypot(b2[0] - a[0], b2[2] - a[2]), ang = Math.atan2(b2[0] - a[0], b2[2] - a[2]), g = (o.gauge || 1.4) / 2, nx = Math.cos(ang), nz = -Math.sin(ang), n = Math.max(1, Math.round(L / 0.7)), yOf = t => (o.abs ? a[1] + (b2[1] - a[1]) * t : simH(a[0] + (b2[0] - a[0]) * t, a[2] + (b2[2] - a[2]) * t)) + (o.dy || 0);
      for (let i = 0; i <= n; i++) { const t = i / n; box(B.planks, [a[0] + (b2[0] - a[0]) * t, yOf(t) + 0.05, a[2] + (b2[2] - a[2]) * t], [g * 2 + 0.7, 0.1, 0.24], ang, [1.5, 1.4, 1.25], 2); }
      const dy = yOf(1) - yOf(0), mid = [(a[0] + b2[0]) / 2, (yOf(0) + yOf(1)) / 2 + 0.16, (a[2] + b2[2]) / 2];
      for (const sg of [1, -1]) box(B.flat, [mid[0] + nx * g * sg, mid[1], mid[2] + nz * g * sg], [0.07, 0.12, L], ang, [0.46, 0.48, 0.54], 2, v => [v[0], v[1] + dy * ((v[0] - mid[0]) * Math.sin(ang) + (v[2] - mid[2]) * Math.cos(ang)) / (L || 1), v[2]]);
    },
    house(B, o, R) {
      if (o.em) B = Object.assign(Object.create(B), { roof: B.froof });   // [main r5] far cottages seen backlit: roof keeps part of its own colour (MATS.froof, emis 0.45)
      const p = o.p, s = o.s || [8, 6, 6], rot = (o.rot || 0) * DEG, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], st = o.style || 'timber', w = s[0], d = s[2], hw = s[1] * (st === 'barn' ? 0.5 : 0.58), hr = s[1] - hw;
      const wm = st === 'halftimber' ? 'plaster' : 'timber', X = q => { const t = rotY(q, rot); return [t[0] + p[0], t[1] + y0, t[2] + p[2]]; };
      box(B[wm], [p[0], y0 + hw / 2 - 0.2, p[2]], [w, hw + 0.4, d], rot, st === 'barn' ? [1.3, 1.35, 1.5] : (o.wc || [1, 1, 1]), 3);
      const ov = st === 'barn' ? 1.0 : 0.5, hd = d / 2 + ov, hx = w / 2 + ov, nn = norm([0, d / 2, hr]);   // ridge along x
      quad(B.roof, X([-hx, hw - 0.15 * hr, hd]), X([hx, hw - 0.15 * hr, hd]), X([hx, hw + hr, 0]), X([-hx, hw + hr, 0]), rotY([0, nn[1], nn[2]], rot), o.rc || [1, 1, 1], 0, 0, w / 3, 2);
      quad(B.roof, X([hx, hw - 0.15 * hr, -hd]), X([-hx, hw - 0.15 * hr, -hd]), X([-hx, hw + hr, 0]), X([hx, hw + hr, 0]), rotY([0, nn[1], -nn[2]], rot), o.rc || [1, 1, 1], 0, 0, w / 3, 2);
      for (const sg of [1, -1]) { const a = pushV(B[wm], X([sg * w / 2, hw, d / 2]), rotY([sg, 0, 0], rot), [0.9, 0.9, 0.9], 0, 1), b2 = pushV(B[wm], X([sg * w / 2, hw, -d / 2]), rotY([sg, 0, 0], rot), [0.9, 0.9, 0.9], d / 3, 1), c2 = pushV(B[wm], X([sg * w / 2, hw + hr, 0]), rotY([sg, 0, 0], rot), [0.9, 0.9, 0.9], d / 6, 1 - hr / 3); B[wm].i.push(a, b2, c2); }
      if (st === 'halftimber') { const bc = [0.22, 0.15, 0.1]; for (let i = 0; i <= 4; i++) { const x = -w / 2 + w * i / 4; for (const sg of [1, -1]) box(B.flat, X([x, hw / 2, sg * (d / 2 + 0.03)]), [0.22, hw, 0.08], rot, bc, 2); } for (const sg of [1, -1]) { box(B.flat, X([0, hw * 0.52, sg * (d / 2 + 0.03)]), [w, 0.2, 0.08], rot, bc, 2); box(B.flat, X([0, hw - 0.1, sg * (d / 2 + 0.03)]), [w, 0.22, 0.08], rot, bc, 2); } }
      if (st === 'halftimber' && o.frame) { const bw = o.frame, bc2 = [0.15, 0.10, 0.07];   // [T4] village cottages: frame readable from across the valley
        const bar = (pl, sg, u0, v0, u1, v1, wd) => { const du = u1 - u0, dv = v1 - v0, l = Math.hypot(du, dv) || 1, hb = (wd || bw) / 2, ou = -dv / l * hb, ow = du / l * hb, P3 = (u, v) => pl ? X([sg * (w / 2 + 0.07), v, u]) : X([u, v, sg * (d / 2 + 0.07)]), nr = rotY(pl ? [sg, 0, 0] : [0, 0, sg], rot);
          const q0 = P3(u0 + ou, v0 + ow), q1 = P3(u1 + ou, v1 + ow), q2 = P3(u1 - ou, v1 - ow), q3 = P3(u0 - ou, v0 - ow); quad(B.flat, q0, q1, q2, q3, nr, bc2, 0, 0, 1, 1); quad(B.flat, q3, q2, q1, q0, nr, bc2, 0, 0, 1, 1); };
        const np = Math.max(2, Math.round(w / 3.4));
        for (const sg of [1, -1]) { for (let i = 0; i <= np; i++) { const x = -w / 2 + w * i / np; bar(0, sg, x, 0, x, hw); } for (const v of [bw * 0.5, hw * 0.5, hw - bw * 0.5]) bar(0, sg, -w / 2, v, w / 2, v);
          bar(0, sg, -w / 2, hw * 0.5, -w / 2 + w / np, hw - bw, bw * 0.8); bar(0, sg, w / 2, hw * 0.5, w / 2 - w / np, hw - bw, bw * 0.8); bar(0, sg, -w / 2, hw * 0.5, -w / 2 + w / np, bw, bw * 0.8); bar(0, sg, w / 2, hw * 0.5, w / 2 - w / np, bw, bw * 0.8);
          for (const z of [-d / 2, 0, d / 2]) bar(1, sg, z, 0, z, z === 0 ? hw + hr * 0.9 : hw); for (const v of [bw * 0.5, hw * 0.5, hw]) bar(1, sg, -d / 2, v, d / 2, v);
          bar(1, sg, -d / 2, hw, 0, hw + hr, bw * 1.1); bar(1, sg, d / 2, hw, 0, hw + hr, bw * 1.1); bar(1, sg, -d / 2, hw * 0.5, 0, hw, bw * 0.8); bar(1, sg, d / 2, hw * 0.5, 0, hw, bw * 0.8); bar(1, sg, -d / 4, hw + hr * 0.5, d / 4, hw + hr * 0.5, bw * 0.8); }
        box(B.flat, X([w * 0.18, hw * 0.32, d / 2 + 0.09]), [1.25, hw * 0.62, 0.08], rot, [0.30, 0.19, 0.11], 2);                                                    // door
        box(B.stone, X([-w * 0.24, hw + hr * 0.95, d * 0.12]), [0.95, hr * 0.9, 0.95], rot, [0.85, 0.72, 0.64], 2); }                                                // chimney
      if (st === 'barn') { const nl = Math.floor(hw / 0.92); const ns = Math.max(1, Math.ceil(w / 6)); for (let i = 1; i < nl; i++) for (const sg of [1, -1]) for (let k = 0; k < ns; k++) box(B.flat, X([-w / 2 + w * (k + 0.5) / ns, i * 0.92, sg * (d / 2 + 0.02)]), [w / ns, 0.09, 0.05], rot, [0.035, 0.03, 0.03], 2); }   // [X] dark gaps between the horizontal wall planks
      const nw = Math.max(1, Math.round(w / 3.5));
      for (let i = 0; i < nw; i++) for (const sg of [1, -1]) { const x = -w / 2 + w * (i + 0.5) / nw, zc = sg * (d / 2 + 0.06); const wk = o.frame ? 1.35 : 1, zf = o.frame ? sg * 0.05 : 0; box(B.flat, X([x, hw * (o.frame ? 0.72 : 0.55), zc + zf]), [1.0 * wk, 1.1 * wk, 0.06], rot, [0.92, 0.9, 0.82], 2); box(B.flat, X([x, hw * (o.frame ? 0.72 : 0.55), zc + zf + sg * 0.03]), [0.8 * wk, 0.9 * wk, 0.04], rot, o.frame ? [0.14, 0.20, 0.30] : [0.25, 0.4, 0.6], 2); }
    },
    fence(B, o) {
      const a = o.a, b2 = o.b; if (!a || !b2) return; const L = Math.hypot(b2[0] - a[0], b2[2] - a[2]), n = Math.max(1, Math.round(L / 1.9)), h = o.h || 1.1, st = o.style || 'rail', ang = Math.atan2(b2[0] - a[0], b2[2] - a[2]);
      if (st === 'wattle' || st === 'rail') { rLogFence(B, o); return; }   // [R] the clip has one log post-and-rail fence everywhere (no woven wattle)
      const P = []; for (let i = 0; i <= n; i++) { const t = i / n, x = a[0] + (b2[0] - a[0]) * t, z = a[2] + (b2[2] - a[2]) * t; let y = simH(x, z); if (o.abs) y = a[1] + (b2[1] - a[1]) * t; P.push([x, y, z]); }
      const nx = Math.cos(ang), nz = -Math.sin(ang);
      for (let i = 0; i < n; i++) {
        const p = P[i], q = P[i + 1], mid = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2], sl = Math.hypot(q[0] - p[0], q[2] - p[2]);
        if (st === 'parapet' && h >= 0.9) { rParapet(B, p, q, o, h); continue; }   // [R] massive bridge wall
        if (st === 'parapet') { const th = o.w || 0.5, dy = q[1] - p[1]; box(B.wallstone, [mid[0], mid[1] + h / 2 - 0.6, mid[2]], [th, h + 1.2, sl + 0.25], ang, colOf(o.c || [176, 168, 146], 'wallstone'), 3.2, v => [v[0], v[1] + dy * ((v[0] - mid[0]) * Math.sin(ang) + (v[2] - mid[2]) * Math.cos(ang)) / (sl || 1), v[2]]); continue; }
        if (st === 'wattle') { quad(B.wattle, [p[0], p[1] - 0.05, p[2]], [q[0], q[1] - 0.05, q[2]], [q[0], q[1] + h, q[2]], [p[0], p[1] + h, p[2]], [nx, 0.3, nz], [1, 1, 1], 0, 0, sl / 1.9, 1); }
        else { for (const f of [0.45, 0.85]) { const dy = q[1] - p[1]; box(B.timber, [mid[0], mid[1] + h * f, mid[2]], [0.13, 0.2, sl], ang, [0.82, 0.76, 0.70], 2, v => [v[0], v[1] + dy * ((v[0] - mid[0]) * Math.sin(ang) + (v[2] - mid[2]) * Math.cos(ang)) / (sl || 1), v[2]]); } }
      }
      for (let i = 0; i <= n; i++) { const p = P[i]; if (st !== 'parapet') { const pw = st === 'rail' ? 0.26 : 0.13; box(B.timber, [p[0], p[1] + h * 0.5, p[2]], [pw, h + (st === 'rail' ? 0.45 : 0.25), pw], ang, [0.78, 0.72, 0.66], 2); } }
    },
    cow(B, o, R) {
      const p = o.p, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], rot = (o.rot || 0) * DEG, k = o.k || 1.25, X = q => { const t = rotY([q[0] * k, q[1] * k, q[2] * k], rot); return [t[0] + p[0], t[1] + y0, t[2] + p[2]]; }, wh = [0.97, 0.96, 0.93], bk = [0.07, 0.07, 0.08], S3 = a => [a[0] * k, a[1] * k, a[2] * k];
      const bx = (c, sz, col) => box(B.flat, X(c), S3(sz), rot, col, 2);
      bx([0, 1.0, 0], [0.85, 0.8, 1.7], wh); bx([0, 1.35, 1.25], [0.95, 0.9, 0.85], wh); bx([0, 1.12, 1.72], [0.6, 0.42, 0.22], [0.5, 0.27, 0.12]);
      for (const sx of [-0.3, 0.3]) for (const sz of [-0.62, 0.62]) bx([sx, 0.3, sz], [0.2, 0.62, 0.2], wh);
      bx([0.435, 1.1, -0.3], [0.02, 0.55, 0.75], bk); bx([-0.435, 1.05, 0.3], [0.02, 0.5, 0.6], bk); bx([0, 1.41, -0.45], [0.55, 0.02, 0.7], bk); bx([0.3, 1.81, 1.2], [0.4, 0.02, 0.5], bk); bx([-0.485, 1.45, 1.2], [0.02, 0.4, 0.45], bk);
      for (const sx of [-1, 1]) { bx([sx * 0.56, 1.85, 1.2], [0.2, 0.09, 0.09], [0.85, 0.72, 0.2]); bx([sx * 0.67, 1.97, 1.2], [0.08, 0.22, 0.08], [0.85, 0.72, 0.2]); bx([sx * 0.22, 1.5, 1.685], [0.18, 0.2, 0.02], [1, 1, 1]); bx([sx * 0.22, 1.48, 1.7], [0.07, 0.09, 0.02], bk); }
      bx([0, 0.62, -0.45], [0.3, 0.14, 0.3], [0.95, 0.7, 0.72]); bx([0, 1.25, -0.9], [0.06, 0.5, 0.06], wh);
    },
  };

  // ---------------------------------------------------------------- world meshes
  let batches = {}, terrain = null, itemMesh = {}, kartMesh = null, wheelMesh = null, sim = null, mUni = null;
  // [V-BUILD] fork V: BUILD.newtype = function (B, o, R) { ... }; and helper functions
  // ---- fork V helpers / new plant builders (round 3)
  if (LOOK.mat) { const dm = { bough: [1.35, 0.85, 0.72], coniferSolid: [1.2, 0.9, 0.75], leafcard: [1.25, 1.1, 0.9], litterObj: [0.9, 0.9, 0.9], blade: [1.35, 1.3, 1.15], daisy: [1.15, 1.1, 1.0], leaffall: [1.2, 1.05, 0.85] }; for (const k in dm) if (!LOOK.mat[k]) LOOK.mat[k] = dm[k]; }
  function distRoadV(x, z) { const Rp = (SCENE.road && SCENE.road.pts) || []; if (!Rp.length) return 0; let b = 1e18; for (let i = 0; i < Rp.length; i++) { const dx = Rp[i][0] - x, dz = Rp[i][2] - z, d = dx * dx + dz * dz; if (d < b) b = d; } return Math.sqrt(b); }
  function cardV(b, ctr, n, t2, s, cc, cd, sy) {   // textured quad: twig base (v=1) at ctr - t2*s, tip (v=0) at ctr + t2*s
    let t1 = cross(t2, n); if (Math.hypot(t1[0], t1[1], t1[2]) < 1e-3) t1 = cross([0.31, 0.12, 0.94], n); t1 = norm(t1); const u2 = norm(cross(n, t1)), s2 = s * (sy || 1); cd = cd || cc;
    const q = (a, bb) => [ctr[0] + t1[0] * a * s + u2[0] * bb * s2, ctr[1] + t1[1] * a * s + u2[1] * bb * s2, ctr[2] + t1[2] * a * s + u2[2] * bb * s2];
    const i0 = pushV(b, q(-1, -1), n, cd, 0, 1), i1 = pushV(b, q(1, -1), n, cd, 1, 1), i2 = pushV(b, q(1, 1), n, cc, 1, 0), i3 = pushV(b, q(-1, 1), n, cc, 0, 0); b.i.push(i0, i1, i2, i0, i2, i3);
  }
  function bladeV(b, x, y, z, h, w, lx, lz, wa, cb, ct) {   // one tapering bent blade: 3 triangles
    const wx = Math.cos(wa) * w, wz = Math.sin(wa) * w, n = norm([lx * 0.6, h, lz * 0.6]), cm = [(cb[0] + ct[0]) / 2, (cb[1] + ct[1]) / 2, (cb[2] + ct[2]) / 2];
    const a = pushV(b, [x - wx, y, z - wz], n, cb, 0.5, 0.5), c = pushV(b, [x + wx, y, z + wz], n, cb, 0.5, 0.5), d = pushV(b, [x + lx * 0.3 - wx * 0.6, y + h * 0.55, z + lz * 0.3 - wz * 0.6], n, cm, 0.5, 0.5), e = pushV(b, [x + lx * 0.3 + wx * 0.6, y + h * 0.55, z + lz * 0.3 + wz * 0.6], n, cm, 0.5, 0.5), f = pushV(b, [x + lx, y + h, z + lz], n, ct, 0.5, 0.5);
    b.i.push(a, c, e, a, e, d, d, e, f);
  }
  function leafV(b, x, y, z, L, up, w, az, cb, ct) {   // [G r4] long folded leaf: two halves along a midrib, darker left half, tapering to a drooping tip
    const cx = Math.cos(az), cz = Math.sin(az), px = -cz, pz = cx, m1 = [x + cx * L * 0.42, y + L * up, z + cz * L * 0.42], tip = [x + cx * L, y + L * up * 0.55, z + cz * L], b0 = [x, y, z];
    for (const sg of [1, -1]) { const k = sg > 0 ? 1.12 : 0.74, c0 = [cb[0] * k, cb[1] * k, cb[2] * k], c1 = [ct[0] * k, ct[1] * k, ct[2] * k], e = [m1[0] + px * w * sg, m1[1] - w * 0.25, m1[2] + pz * w * sg], n = norm([px * sg * 0.35 - cx * 0.2, 1, pz * sg * 0.35 - cz * 0.2]);
      const i0 = pushV(b, b0, n, c0, 0.5, 0.5), i1 = pushV(b, m1, n, c1, 0.5, 0.5), i2 = pushV(b, e, n, c1, 0.5, 0.5), i3 = pushV(b, tip, n, c1, 0.5, 0.5); if (sg > 0) b.i.push(i0, i2, i1, i1, i2, i3); else b.i.push(i0, i1, i2, i1, i3, i2); }
  }
  function archLeafV(b, x, y, z, L, az, w, cb, ct) {   // [G r4] long arching leaf: 4-segment ribbon with the 'bladeleaf' outline/midrib texture, rises then bends over
    const cx = Math.cos(az), cz = Math.sin(az), px = -cz, pz = cx, n = norm([-cx * 0.35, 1, -cz * 0.35]), ids = [];
    for (let i = 0; i <= 4; i++) { const t = i / 4, d = L * 0.8 * t, h = L * 0.72 * Math.sin(2.95 * t) * (1 - 0.2 * t), ww = w * (0.85 + 0.3 * Math.sin(3.14 * t)), c = [cb[0] + (ct[0] - cb[0]) * t, cb[1] + (ct[1] - cb[1]) * t, cb[2] + (ct[2] - cb[2]) * t];
      ids.push(pushV(b, [x + cx * d - px * ww, y + h, z + cz * d - pz * ww], n, c, 0, 1 - t), pushV(b, [x + cx * d + px * ww, y + h - ww * 0.3, z + cz * d + pz * ww], n, c, 1, 1 - t)); }
    for (let i = 0; i < 4; i++) b.i.push(ids[i * 2], ids[i * 2 + 1], ids[i * 2 + 3], ids[i * 2], ids[i * 2 + 3], ids[i * 2 + 2]);
  }
  BUILD.stalks = function (B, o, R) {   // tall dry grass / reed stalks
    const p = o.p, r = o.r || 1.2, hh = o.h || 1.4, c0 = flatC(o.c || [128, 118, 62]), c = [c0[0] * 0.80, c0[1] * 0.72, c0[2] * 0.42], n = Math.max(6, Math.min(700, Math.round(r * r * 3.1416 * (o.dens || 30))));
    for (let i = 0; i < n; i++) {
      const a = R() * 6.28, d = Math.sqrt(R()) * r, x = p[0] + Math.cos(a) * d, z = p[2] + Math.sin(a) * d, y = simH(x, z), h = hh * (0.4 + 0.8 * R()), w = (0.010 + 0.016 * R()) * (o.w || 1), la = R() * 6.28, lm = h * (0.05 + 0.34 * R() * R()), k = 0.65 + 0.6 * R(), g = R();
      const cc = g < 0.18 ? [c[0] * 0.75, c[1] * 1.05, c[2] * 0.8] : c;
      bladeV(B.blade, x, y - 0.05, z, h, w, Math.cos(la) * lm, Math.sin(la) * lm, la + R() * 3, [cc[0] * k * 0.5, cc[1] * k * 0.5, cc[2] * k * 0.5], [cc[0] * k * 1.12, cc[1] * k * 1.1, cc[2] * k]);
    }
  };
  BUILD.flower = function (B, o, R) {   // cluster of tall flower stalks with daisy / sunflower-like heads
    const p = o.p, hh = o.h || 1.9, n = o.n || 5, rr = o.r == null ? 0.5 : o.r, pc = colOf(o.c || [240, 200, 30], 'daisy'), gs = [0.16, 0.30, 0.09], gt = [0.30, 0.50, 0.14];
    for (let i = 0; i < n; i++) {
      const a = R() * 6.28, d = Math.sqrt(R()) * rr, x = p[0] + Math.cos(a) * d, z = p[2] + Math.sin(a) * d, y = simH(x, z), h = hh * (0.65 + 0.5 * R()), la = R() * 6.28, lm = h * (0.04 + 0.2 * R());
      const tx = x + Math.cos(la) * lm, tz = z + Math.sin(la) * lm, ty = y + h, mx = x + (tx - x) * 0.3, mz = z + (tz - z) * 0.3, my = y + h * 0.55, sr = 0.013 + 0.007 * R();
      cyl(B.blade, [x, y - 0.05, z], [mx, my, mz], sr * 1.3, sr, 3, gs, 1, 1); cyl(B.blade, [mx, my, mz], [tx, ty, tz], sr, sr * 0.75, 3, gt, 1, 1);
      const nl = 3 + Math.floor(R() * 4);
      for (let j = 0; j < nl; j++) {   // long narrow leaves
        const f = 0.12 + 0.7 * R(), bx = f < 0.55 ? x + (mx - x) * f / 0.55 : mx + (tx - mx) * (f - 0.55) / 0.45, bz = f < 0.55 ? z + (mz - z) * f / 0.55 : mz + (tz - mz) * (f - 0.55) / 0.45, by = y + h * f;
        const az = R() * 6.28, L = (0.22 + 0.34 * R()) * (o.ll || 1), up = 0.25 + 0.5 * R(), k = 0.8 + 0.4 * R();
        if (o.lw > 1.01) archLeafV(B.bladeleaf, bx, by, bz, L, az, (0.02 + 0.016 * R()) * o.lw, [0.36 * k, 0.62 * k, 0.24 * k], [0.52 * k, 0.80 * k, 0.30 * k]); else bladeV(B.blade, bx, by, bz, L * up, (0.02 + 0.016 * R()) * (o.lw || 1), Math.cos(az) * L, Math.sin(az) * L, az + 1.5708, [gs[0] * k, gs[1] * k, gs[2] * k], [gt[0] * k * 1.1, gt[1] * k * 1.1, gt[2] * k]);
      }
      const ha = R() * 6.28, tilt = 0.45 + 0.75 * R(), nh = [Math.cos(ha) * Math.sin(tilt), Math.cos(tilt), Math.sin(ha) * Math.sin(tilt)], s = (o.hs || 0.13) * 0.68 * (0.8 + 0.5 * R()), k2 = 0.85 + 0.3 * R();
      cardV(B.daisy, [tx + nh[0] * 0.02, ty + 0.01, tz + nh[2] * 0.02], nh, [0, 1, 0], s, [pc[0] * k2, pc[1] * k2, pc[2] * k2]);
      if (R() < 0.45) { const f2 = 0.6 + 0.25 * R(), a2 = R() * 6.28, ex = x + (tx - x) * f2 + Math.cos(a2) * 0.16, ez = z + (tz - z) * f2 + Math.sin(a2) * 0.16, ey = y + h * (f2 + 0.08), n2 = norm([Math.cos(a2) * 0.8, 0.6, Math.sin(a2) * 0.8]);
        cyl(B.blade, [x + (tx - x) * f2, y + h * f2, z + (tz - z) * f2], [ex, ey, ez], sr * 0.7, sr * 0.5, 3, gt, 1, 1); cardV(B.daisy, [ex, ey + 0.01, ez], n2, [0, 1, 0], s * 0.7, [pc[0] * k2, pc[1] * k2, pc[2] * k2]); }
    }
  };
  BUILD.fern = function (B, o, R) {   // low forest-floor rosette of arching pinnate fronds
    const p = o.p, r = o.r || 0.8, c1 = colOf(o.c || [50, 96, 38], 'bough'), c = [c1[0], c1[1], c1[2] * 0.6], y0 = p[1] == null ? simH(p[0], p[2]) : p[1], nf = 7 + Math.floor(R() * 4), b = B.bough;
    for (let i = 0; i < nf; i++) {
      const a = i / nf * 6.28 + R() * 0.7, L = r * (0.7 + 0.6 * R()), cx = Math.cos(a), sz = Math.sin(a), tx = -sz, tz = cx, w = L * (0.20 + 0.08 * R()), k = 0.6 + 0.55 * R(), up = 0.45 + 0.4 * R(), nn = norm([cx * 0.3, 0.95, sz * 0.3]), n2 = norm([cx * 0.7, 0.7, sz * 0.7]);
      const cb = [c[0] * k * 0.4, c[1] * k * 0.45, c[2] * k * 0.45], cm = [c[0] * k * 0.9, c[1] * k * 0.9, c[2] * k * 0.9], ct = [c[0] * k * 1.25, c[1] * k * 1.25, c[2] * k];
      const mx = p[0] + cx * L * 0.55, mz = p[2] + sz * L * 0.55, my = y0 + L * up, ex = p[0] + cx * L, ez = p[2] + sz * L, ey = y0 + L * up * 0.55;
      const v0 = pushV(b, [p[0] - tx * w * 0.5, y0 + 0.02, p[2] - tz * w * 0.5], nn, cb, 0.1, 1), v1 = pushV(b, [p[0] + tx * w * 0.5, y0 + 0.02, p[2] + tz * w * 0.5], nn, cb, 0.9, 1), v2 = pushV(b, [mx - tx * w, my, mz - tz * w], nn, cm, 0, 0.5), v3 = pushV(b, [mx + tx * w, my, mz + tz * w], nn, cm, 1, 0.5), v4 = pushV(b, [ex - tx * w * 0.9, ey, ez - tz * w * 0.9], n2, ct, 0, 0), v5 = pushV(b, [ex + tx * w * 0.9, ey, ez + tz * w * 0.9], n2, ct, 1, 0);
      b.i.push(v0, v1, v3, v0, v3, v2, v2, v3, v5, v2, v5, v4);
    }
  };
  BUILD.leaffall = function (B, o, R) {   // falling leaves in a cylinder; animated in the progObj vertex shader (uv.x >= 10 marks a falling-leaf vertex; a_nrm = phase, fall speed, column height)
    const p = o.p, r = o.r || 8, H = o.h || 10, n = Math.min(600, o.n || 40), c = colOf(o.c || [226, 140, 34], 'leaf1'), y0 = p[1] == null ? simH(p[0], p[2]) : p[1], b = B.leaffall;
    for (let i = 0; i < n; i++) {
      const a = R() * 6.28, d = Math.sqrt(R()) * r, x = p[0] + Math.cos(a) * d, z = p[2] + Math.sin(a) * d, ph = R(), sp = 1.5 + 1.7 * R(), k = 0.8 + 0.45 * R(), hue = R() - 0.5, cc = [c[0] * k * (1 + 0.15 * hue), c[1] * k * (1 - 0.22 * hue), c[2] * k], P0 = [x, y0 + H, z], N0 = [ph, sp, H];
      const i0 = pushV(b, P0, N0, cc, 10, 1), i1 = pushV(b, P0, N0, cc, 11, 1), i2 = pushV(b, P0, N0, cc, 11, 0), i3 = pushV(b, P0, N0, cc, 10, 0); b.i.push(i0, i1, i2, i0, i2, i3);
    }
    const g = pushV(b, [p[0], y0, p[2]], [0, 1, 0], [0, 0, 0], 0, 0); b.i.push(g, g, g);   // degenerate: keeps the chunk bounds down to the ground
  };
  if (LOOK.mat && !LOOK.mat.leafspray) LOOK.mat.leafspray = [1.25, 1.1, 0.9];
  function tubeT(b, p0, p1, r0, r1, seg, c, v0) {   // [T r5] branch: frustum between any two points, rings perpendicular to its axis; bark uv (u around, v along in 1.6 m repeats)
    const L = Math.hypot(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]) || 1e-6, ax = [(p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L, (p1[2] - p0[2]) / L];
    const e1 = norm(cross(ax, Math.abs(ax[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0])), e2 = cross(ax, e1), start = b.n, ur = Math.min(8, Math.max(1, Math.round(6.283 * r0 / 0.9)));
    for (let s = 0; s <= seg; s++) { const a = s / seg * 6.2832, cx = Math.cos(a), sn = Math.sin(a), n = [e1[0] * cx + e2[0] * sn, e1[1] * cx + e2[1] * sn, e1[2] * cx + e2[2] * sn];
      pushV(b, [p0[0] + n[0] * r0, p0[1] + n[1] * r0, p0[2] + n[2] * r0], n, c, s / seg * ur, (v0 || 0) + L / 1.6); pushV(b, [p1[0] + n[0] * r1, p1[1] + n[1] * r1, p1[2] + n[2] * r1], n, c, s / seg * ur, v0 || 0); }
    for (let s = 0; s < seg; s++) { const a = start + s * 2; b.i.push(a, a + 1, a + 3, a, a + 3, a + 2); }
  }
  // [V-BUILD-END]
  // ----------------------------------------------------------------
  // [F-BUILD] fork F: BUILD.newtype = function (B, o, R) { ... }; and helper functions
  // ===== fork F: far valley as real distant geometry (hill layers with canopy + instanced crowns, haze, mist) and the viaduct =====
  BUILD.viaduct = function (B, o, R) {   // stone viaduct flanks with semicircular arches along the deck centreline o.pts ([x,y,z]...)
    const P = o.pts; if (!P || P.length < 2) return; const span = o.span || 12, pierW = o.pier || 2.2, ct = o.crown || 1.5, rec = o.recess || 1.4, bs = (FARS.via = { v: [], i: [] }); FARS.src = null;   // [F2] the viaduct is drawn with the far mesh (own shader: no shade-map stripes, no blue object fog)
    const pushV = (b, p, n, c, u, v) => { const id = b.v.length / 11; b.v.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], u, v); return id; };
    const S = [0]; for (let i = 1; i < P.length; i++) S.push(S[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][2] - P[i - 1][2]));
    const L = S[S.length - 1], US = o.us || 8, pH = o.parapet == null ? 1.3 : o.parapet;   // [T4] stone-block uv scale (m per texture repeat), parapet band height
    const at = (a) => { a = Math.max(0, Math.min(L, a)); let i = 1; while (i < S.length - 1 && S[i] < a) i++; const t = (a - S[i - 1]) / Math.max(1e-6, S[i] - S[i - 1]), p = P[i - 1], q = P[i], dx = q[0] - p[0], dz = q[2] - p[2], l = Math.hypot(dx, dz) || 1; return { x: p[0] + dx * t, y: p[1] + (q[1] - p[1]) * t, z: p[2] + dz * t, tx: dx / l, tz: dz / l }; };
    const cw = o.fc ? o.fc.map(x => x / 255) : colOf(o.c || [158, 150, 129], 'stone'), cp = [Math.min(1, cw[0] * 1.22), Math.min(1, cw[1] * 1.22), Math.min(1, cw[2] * 1.2)], cd = [cw[0] * 0.10, cw[1] * 0.11, cw[2] * 0.14], ci = [cw[0] * 0.42, cw[1] * 0.42, cw[2] * 0.46];
    for (const side of [{ sg: 1, w: o.left || [6.4, 12.2] }, { sg: -1, w: o.right || [9.7, 12.8] }]) {
      const sg = side.sg, wt = side.w[0], wb = side.w[1];
      const col = (a) => { const c = at(a), lx = sg * c.tz, lz = -sg * c.tx, yT = c.y - 0.12, gb = simH(c.x + lx * wb, c.z + lz * wb), yB = Math.min(yT - 0.4, gb - 0.4), Hw = yT - yB; return { c, lx, lz, yT, yB, Hw, a }; };
      const pt = (k, t, inw) => { const w = wt + (wb - wt) * t - (inw || 0); return [k.c.x + k.lx * w, k.yT - k.Hw * t, k.c.z + k.lz * w]; };
      const nrm = (k) => { const s = (wb - wt), l = Math.hypot(k.Hw, s) || 1; return [k.lx * k.Hw / l, s / l, k.lz * k.Hw / l]; };
      const strip = (k0, t0a, t0b, k1, t1a, t1b, c, inw, nn) => { if (t0b - t0a < 1e-4 && t1b - t1a < 1e-4) return; const n0 = nn || nrm(k0), n1 = nn || nrm(k1);
        const a = pushV(bs, pt(k0, t0a, inw), n0, c, k0.a / US, t0a * k0.Hw / US), b = pushV(bs, pt(k1, t1a, inw), n1, c, k1.a / US, t1a * k1.Hw / US), d = pushV(bs, pt(k1, t1b, inw), n1, c, k1.a / US, t1b * k1.Hw / US), e = pushV(bs, pt(k0, t0b, inw), n0, c, k0.a / US, t0b * k0.Hw / US); bs.i.push(a, b, d, a, d, e); };
      const jamb = (k, tA, c) => { const tE = k.tB == null ? 1 : k.tB; if (tA >= tE) return; const a = pushV(bs, pt(k, tA, 0), [k.c.tx, 0, k.c.tz], c, 0, 0), b = pushV(bs, pt(k, tA, rec), [k.c.tx, 0, k.c.tz], c, 0.4, 0), d = pushV(bs, pt(k, tE, rec), [k.c.tx, 0, k.c.tz], c, 0.4, 1), e = pushV(bs, pt(k, tE, 0), [k.c.tx, 0, k.c.tz], c, 0, 1); bs.i.push(a, b, d, a, d, e, a, d, b, a, e, d); };
      const SPN = []; { let a = 0; while (a < L - 0.5) { const hw0 = Math.min(col(Math.min(L, a + 5)).Hw, col(Math.min(L, a + 12)).Hw); let ro = Math.min(o.roMax || 6.2, (o.roK || 0.42) * (hw0 - ct - 1.5)); if (ro < (o.roMin || 3.0)) ro = 0;   // [T4] arch radius follows the wall height (big arches over the deep part, none at the abutments)
          let sp = ro > 0 ? 2 * ro + pierW : 8; if (a + sp > L - 2) { sp = L - a; if (ro > 0) { ro = Math.min(ro, (sp - pierW) / 2); if (ro < 2) ro = 0; } } SPN.push([a, sp, ro]); a += sp; } }
      for (const sn of SPN) {
        const a0 = sn[0], sp = sn[1], ro = sn[2], ac = a0 + sp / 2, cols = [[a0, 1e9], [ac - ro, 1e9]]; const K = 14;
        for (let j = 0; j <= K; j++) { const th = Math.PI * j / K, u = -ro * Math.cos(th); cols.push([ac + u, ct + ro - Math.sqrt(Math.max(0, ro * ro - u * u))]); }
        cols.push([ac + ro, 1e9]); cols.push([a0 + sp, 1e9]);
        const C = cols.map(q => { const k = col(q[0]); k.tA = (ro > 0 && k.Hw > ct + 2.5) ? Math.min(1, q[1] / k.Hw) : 1; k.tB = Math.min(1, (ct + ro * (1 + (o.leg == null ? 0.7 : o.leg))) / k.Hw); if (k.tA > k.tB) k.tA = k.tB; return k; });
        for (let j = 0; j < C.length - 1; j++) { const k0 = C[j], k1 = C[j + 1]; if (Math.abs(k1.a - k0.a) < 1e-4) { continue; }
          strip(k0, 0, k0.tA, k1, 0, k1.tA, cw, 0); if (pH > 0 && k0.Hw > 2 && k1.Hw > 2) { strip(k0, 0, Math.min(1, pH / k0.Hw), k1, 0, Math.min(1, pH / k1.Hw), cp, -0.4); const q0 = pt(k0, Math.min(1, pH / k0.Hw), -0.4), q1 = pt(k1, Math.min(1, pH / k1.Hw), -0.4), r1 = pt(k1, Math.min(1, pH / k1.Hw), 0), r0 = pt(k0, Math.min(1, pH / k0.Hw), 0), a = pushV(bs, q0, [0, -1, 0], cd, 0, 0), b = pushV(bs, q1, [0, -1, 0], cd, 0.2, 0), d = pushV(bs, r1, [0, -1, 0], cd, 0.2, 0.2), e = pushV(bs, r0, [0, -1, 0], cd, 0, 0.2); bs.i.push(a, b, d, a, d, e); }   // [T4] lighter parapet band standing proud of the wall, dark shadow line under it
          if (k0.Hw > 3 && k1.Hw > 3) { const cwd = Math.max(0, wt - (o.capTo || 11.0)), a = pushV(bs, pt(k0, 0, 0), [0, 1, 0], cw, k0.a / US, 0), b = pushV(bs, pt(k1, 0, 0), [0, 1, 0], cw, k1.a / US, 0), d = pushV(bs, pt(k1, 0, cwd), [0, 1, 0], cw, k1.a / US, cwd / US), e = pushV(bs, pt(k0, 0, cwd), [0, 1, 0], cw, k0.a / US, cwd / US); bs.i.push(a, b, d, a, d, e, a, d, b, a, e, d); }                                   // masonry above the arch / piers
          if (k0.tB < 1 || k1.tB < 1) strip(k0, k0.tB, 1, k1, k1.tB, 1, cw, 0);     // [T4] solid plinth below the opening
          if (k0.tA < k0.tB || k1.tA < k1.tB) { strip(k0, k0.tA, k0.tB, k1, k1.tA, k1.tB, cd, rec);     // dark opening (recessed)
            const p0 = pt(k0, k0.tA, 0), p1 = pt(k1, k1.tA, 0), q1 = pt(k1, k1.tA, rec), q0 = pt(k0, k0.tA, rec), a = pushV(bs, p0, [0, -1, 0], ci, 0, 0), b = pushV(bs, p1, [0, -1, 0], ci, 0.3, 0), d = pushV(bs, q1, [0, -1, 0], ci, 0.3, 0.4), e = pushV(bs, q0, [0, -1, 0], ci, 0, 0.4); bs.i.push(a, b, d, a, d, e); } }
        if (ro > 0) { jamb(C[2], C[2].tA, ci); jamb(C[2 + K], C[2 + K].tA, ci); }
      }
    }
  };
  const FARS = { src: null, meshes: [], tex: null, mist: [], mvb: null, mvao: null, mib: null };
  const progFar = program(`in vec3 a_pos; in vec3 a_nrm; in vec3 a_col; in vec2 a_uv; uniform mat4 u_vp; out vec3 v_wp; out vec3 v_n; out vec3 v_c; out vec2 v_uv;
void main(){ v_wp=a_pos; v_n=a_nrm; v_c=a_col; v_uv=a_uv; gl_Position=u_vp*vec4(a_pos,1.0); }`, `
in vec3 v_wp; in vec3 v_n; in vec3 v_c; in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; uniform vec3 u_sunDir,u_sunCol,u_amb,u_eye,u_haze,u_hazeSun; uniform float u_texK,u_hazeLen,u_hazeMax,u_mistY,u_mistH,u_mistK,u_mos,u_cs,u_nearA,u_nearB;
void main(){ vec3 t=texture(u_tex,v_uv).rgb*(0.72+0.5*texture(u_tex,v_uv*0.19+vec2(0.37,0.11)).g); vec3 alb=v_c*mix(vec3(1.0),t*1.5,u_texK); vec3 n=normalize(v_n);
  if(u_texK>0.5&&u_mos>0.0){   // [F2] per-tree canopy mosaic: one random cell per crown (rust / orange / yellow / dark conifer / green), lit on its sun side, dark gaps
    vec2 g=v_wp.xz/u_cs; vec2 ip=floor(g), fp=fract(g); float md=9.0; vec2 mi=ip; vec2 mr=vec2(0.0);
    for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){ vec2 q=vec2(float(i),float(j)); vec2 hh=fract(sin(vec2(dot(ip+q,vec2(127.1,311.7)),dot(ip+q,vec2(269.5,183.3))))*43758.5453); vec2 r=q+0.15+0.7*hh-fp; float dd=dot(r,r); if(dd<md){ md=dd; mi=ip+q; mr=r; } }
    float k=fract(sin(dot(mi,vec2(12.9898,78.233)))*43758.5453), k2=fract(k*57.31); float con=step(v_c.r*1.25,v_c.g)*step(v_c.g,0.34); vec3 tc=v_c;
    if(k<0.20) tc=mix(v_c,vec3(0.18,0.29,0.25),0.85); else if(k<0.32-0.08*con) tc=mix(v_c,vec3(0.56,0.28,0.20),0.8); else if(k<0.42-0.14*con) tc=mix(v_c,vec3(0.66,0.42,0.22),0.75); else if(k<0.48-0.18*con) tc=mix(v_c,vec3(0.66,0.58,0.30),0.7); else if(k<0.72) tc=mix(v_c,vec3(0.30,0.42,0.24),0.6);
    float rad=sqrt(md), dome=1.0-smoothstep(0.30,0.66,rad), sl=clamp(dot(-mr,normalize(u_sunDir.xz))*2.2,-1.0,1.0);
    float sh=mix(0.76,1.0,dome)*(1.0+0.24*sl)*(0.85+0.3*k2), fd=clamp(1.5-length(v_wp-u_eye)/1800.0,0.3,1.0);
    float nf=smoothstep(u_nearA,u_nearB,length(v_wp-u_eye)); alb=mix(v_c*mix(0.55,1.0,nf),tc*sh,u_mos*fd*nf)*(0.80+0.4*t.g); }
  float d=clamp(dot(n,u_sunDir)*0.72+0.30,0.0,1.0); vec3 c=alb*(u_amb+u_sunCol*d); { float lum=dot(c,vec3(0.30,0.59,0.11)); c=max(mix(vec3(lum),c,1.35),0.0)*1.14; }   // main: the clip's far forest is vivid and sunlit
  vec3 dv=v_wp-u_eye; float dist=length(dv); float f=min(u_hazeMax,1.0-exp(-dist/u_hazeLen));
  float m=u_mistK*exp(-max(v_wp.y-u_mistY,0.0)/u_mistH)*(1.0-exp(-dist/450.0)); f=clamp(f+m,0.0,0.97);
  float s=pow(max(dot(dv/dist,u_sunDir),0.0),6.0); o=vec4(mix(c,mix(u_haze,u_hazeSun,s),f),1.0); }`, ['a_pos', 'a_nrm', 'a_col', 'a_uv']);
  const progMist = program(`in vec3 a_pos; in vec3 a_nrm; in vec3 a_col; in vec2 a_uv; uniform mat4 u_vp; out vec4 v_c; out vec2 v_uv; void main(){ v_c=vec4(a_col,a_nrm.x); v_uv=a_uv; gl_Position=u_vp*vec4(a_pos,1.0); }`, `
in vec4 v_c; in vec2 v_uv; out vec4 o; void main(){ vec2 q=v_uv*2.0-1.0; float a=clamp(1.0-dot(q,q),0.0,1.0); a=a*a*(3.0-2.0*a); o=vec4(v_c.rgb,v_c.a*a); }`, ['a_pos', 'a_nrm', 'a_col', 'a_uv']);
  function farCanopyTex() {   // procedural canopy relief: many overlapping round crowns, lit from the upper left, dark gaps; neutral grey (vertex colours tint it)
    const S = 256, d = new Float32Array(S * S).fill(0.34), zb = new Float32Array(S * S).fill(-1), r = rng(9173);
    for (let i = 0; i < 420; i++) { const cx = r() * S, cy = r() * S, rad = 9 + r() * 12, top = 0.2 + r() * 0.8, tone = 0.82 + r() * 0.3;
      for (let y = Math.floor(cy - rad); y <= cy + rad; y++) for (let x = Math.floor(cx - rad); x <= cx + rad; x++) { const dx = (x - cx) / rad, dy = (y - cy) / rad, q = dx * dx + dy * dy; if (q >= 1) continue;
        const hgt = top + Math.sqrt(1 - q) * 0.6, k = ((y % S) + S) % S * S + ((x % S) + S) % S; if (hgt <= zb[k]) continue; zb[k] = hgt;
        const lit = 0.60 + 0.42 * Math.max(-0.6, Math.min(1, (-dx * 0.55 - dy * 0.65) + 0.25 * Math.sqrt(1 - q))); d[k] = tone * lit * (0.55 + 0.45 * Math.sqrt(1 - q * 0.85)); } }
    const px = new Uint8Array(S * S * 4); for (let i = 0; i < S * S; i++) { const v = Math.max(0, Math.min(255, Math.round(d[i] * 190 * (0.93 + 0.14 * h2(i % S, (i / S) | 0, 5))))); px[i * 4] = v; px[i * 4 + 1] = v; px[i * 4 + 2] = v; px[i * 4 + 3] = 255; }
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, px); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT); return tex;
  }
  function farTreeTex() {   // [T4] 512x256 RGBA atlas: u [0,.25) conifer A, [.25,.5) conifer B, [.5,1) round broadleaf crown; luminance pattern (vertex colour tints it), alpha = silhouette
    const W = 512, H = 256, px = new Uint8Array(W * H * 4), r = rng(5151);
    const put = (x, y, l, cr, cg, cb) => { if (x < 0 || y < 0 || x >= W || y >= H) return; const k = (y * W + x) * 4, q = v => Math.max(0, Math.min(255, Math.round(l * v))); px[k] = q(cr); px[k + 1] = q(cg); px[k + 2] = q(cb); px[k + 3] = 255; };
    for (let c = 0; c < 2; c++) { const ox = c * 128 + 64, NT = 7 + c, seed = 40 + c * 9;
      for (let y = 5; y < 251; y++) { const v = (y - 5) / 246;
        if (v > 0.9) { for (let x = -4; x <= 4; x++) put(ox + x, y, 255 * (0.26 + 0.1 * h2(x, y, 3)), 0.95, 0.66, 0.46); continue; }
        const env = 3 + 57 * Math.pow(v / 0.9, 0.82);
        for (let x = -62; x <= 62; x++) { const tv = Math.max(0, v / 0.9 * NT + 0.55 * (h2(x >> 2, c, seed + 5) - 0.5) + 0.25 * (h2(x, c, seed + 6) - 0.5)), ti = Math.floor(tv), tf = tv - ti, hwid = env * (0.46 + 0.54 * tf) * (0.9 + 0.2 * h2(ti, c, seed)), ax = Math.abs(x), jag = 0.70 + 0.5 * h2(x >> 1, ti, seed + 1), lim = hwid * (tf > 0.66 ? jag : 1); if (ax > lim) continue;   // tier phase varies per column: drooping, ragged bough edges
          const edge = ax / Math.max(1, lim), streak = 0.78 + 0.44 * h2(x, y >> 2, seed + 2);
          let l = (0.27 + 0.33 * (1 - tf) + 0.22 * edge * (x < 0 ? 1 : 0.3)) * streak; if (tf > 0.82) l *= 0.74;
          put(ox + x, y, 255 * l, 0.92, 1.0, 0.9); } } }
    { const ox = 384, cy0 = 102, cl = []; for (let i = 0; i < 300; i++) { const a = r() * 6.283, d = Math.pow(r(), 0.6), cx = ox + Math.cos(a) * d * 100, cy = cy0 + Math.sin(a) * d * 84, rad = 6 + r() * 9; cl.push([cx, cy, rad, 0.82 + 0.36 * r(), cy + r() * 20]); }
      cl.sort((a, b) => a[4] - b[4]);
      for (let y = 176; y < 252; y++) for (let x = -6; x <= 6; x++) put(ox + x, y, 255 * (0.22 + 0.1 * h2(x, y, 9)), 0.9, 0.62, 0.45);
      for (const c of cl) for (let y = Math.floor(c[1] - c[2]); y <= c[1] + c[2]; y++) for (let x = Math.floor(c[0] - c[2]); x <= c[0] + c[2]; x++) { const dx = (x - c[0]) / c[2], dy = (y - c[1]) / c[2], q = dx * dx + dy * dy; if (q >= 1) continue;
        const z = Math.sqrt(1 - q), lit = Math.max(0, Math.min(1, 0.48 + 0.6 * (-dx * 0.5 - dy * 0.75) + 0.22 * z)), l = c[3] * (0.36 + 0.32 * lit) * (0.72 + 0.56 * h2(x, y >> 1, 21)) * (q > 0.8 ? 0.8 : 1) * (0.86 + 0.28 * (1 - (y - 20) / 190));
        put(x, y, 255 * l, 1, 1, 1); } }
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, px); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return tex;
  }
  function farStoneTex() {   // [T4] coursed stone blocks (8 courses, half-bond), mortar joints, per-block tone; neutral grey
    const S = 256, px = new Uint8Array(S * S * 4);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const row = y >> 5, xo = (x + (row & 1) * 32) & 255, bl = xo >> 6, fx = xo & 63, fy = y & 31, joint = (fx < 2 || fy < 2) ? 0.52 : (fx < 4 || fy < 4) ? 0.8 : 1;
      const tone = 0.72 + 0.34 * h2(bl, row, 71), v = Math.max(0, Math.min(255, Math.round(168 * tone * joint * (0.88 + 0.24 * h2(x, y, 72)) * (0.92 + 0.16 * h2(x >> 3, y >> 3, 73))))), k = (y * S + x) * 4; px[k] = v; px[k + 1] = v; px[k + 2] = v; px[k + 3] = 255; }
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, px); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT); return tex;
  }
  const progFarTree = program(`in vec3 a_pos; in vec3 a_nrm; in vec3 a_col; in vec2 a_uv; uniform mat4 u_vp; out vec3 v_wp; out vec3 v_n; out vec3 v_c; out vec2 v_uv;
void main(){ v_wp=a_pos; v_n=a_nrm; v_c=a_col; v_uv=a_uv; gl_Position=u_vp*vec4(a_pos,1.0); }`, `
in vec3 v_wp; in vec3 v_n; in vec3 v_c; in vec2 v_uv; out vec4 o; uniform sampler2D u_tex; uniform vec3 u_sunDir,u_sunCol,u_amb,u_eye,u_haze,u_hazeSun; uniform float u_hazeLen,u_hazeMax,u_mistY,u_mistH,u_mistK,u_gain,u_a2c;
void main(){ vec4 t=texture(u_tex,v_uv); float cov=1.0; if(u_a2c>0.5){ cov=clamp((t.a-0.40)/max(fwidth(t.a),0.002)+0.5,0.0,1.0); if(cov<0.03) discard; } else if(t.a<0.40) discard; vec3 n=normalize(v_n); float d=clamp(dot(n,u_sunDir)*0.55+0.5,0.0,1.0);
  vec3 c=v_c*t.rgb*u_gain*(u_amb+u_sunCol*d); { float lum=dot(c,vec3(0.30,0.59,0.11)); c=max(mix(vec3(lum),c,1.25),0.0); }
  vec3 dv=v_wp-u_eye; float dist=length(dv); float f=min(u_hazeMax,1.0-exp(-dist/u_hazeLen));
  float m=u_mistK*exp(-max(v_wp.y-u_mistY,0.0)/u_mistH)*(1.0-exp(-dist/450.0)); f=clamp(f+m,0.0,0.97);
  float s=pow(max(dot(dv/dist,u_sunDir),0.0),6.0); o=vec4(mix(c,mix(u_haze,u_hazeSun,s),f),cov); }`, ['a_pos', 'a_nrm', 'a_col', 'a_uv']);
  function farBuild() {
    for (const m of FARS.meshes) freeMesh(m.mesh); FARS.meshes = []; FARS.src = SCENE; FARS.mist = []; if (!FARS.tex) FARS.tex = farCanopyTex(); if (!FARS.treeTex) FARS.treeTex = farTreeTex(); if (!FARS.stoneTex) FARS.stoneTex = farStoneTex();
    const F = SCENE.far; if (!F) return; const T = SCENE.terrain, RD = ((SCENE.road && SCENE.road.pts) || []), fl = F.floor == null ? 14 : F.floor;
    const tx1 = T ? T.x0 + (T.nx - 1) * T.cell : 0, tz1 = T ? T.z0 + (T.nz - 1) * T.cell : 0;
    const inGrid = (x, z, m) => T && x > T.x0 + m && x < tx1 - m && z > T.z0 + m && z < tz1 - m;
    const terr = (x, z) => { if (!T) return fl; const cx = Math.max(T.x0, Math.min(tx1, x)), cz = Math.max(T.z0, Math.min(tz1, z)), h = simH(cx, cz), dOut = Math.hypot(x - cx, z - cz); if (dOut <= 0) return h; const k = Math.exp(-dOut / (F.edgeDecay || 150)); return fl + (h - fl) * k; };
    const ridge = (x, z) => { let best = fl; for (const r of (F.ridges || [])) { const P = r.pts, w = r.w; for (let i = 0; i < P.length - 1; i++) { const p = P[i], q = P[i + 1], dx = q[0] - p[0], dz = q[1] - p[1], l2 = dx * dx + dz * dz || 1; let t = ((x - p[0]) * dx + (z - p[1]) * dz) / l2; t = t < 0 ? 0 : t > 1 ? 1 : t;
          const d = Math.hypot(x - (p[0] + dx * t), z - (p[1] + dz * t)); if (d >= w) continue; const hh = p[2] + (q[2] - p[2]) * t, y = fl + (hh - fl) * (r.round ? 1 - (d / w) * (d / w) : Math.pow(1 - d / w, r.e || 1.2)); if (y > best) best = y; } } return best; };
    const Mf = (x, z) => { const r = ridge(x, z), rel = r - fl; return r + (fbm(x / 95, z / 95, 31) - 0.5) * 2 * Math.min(16, rel * 0.24) + (fbm(x / 30, z / 30, 7) - 0.5) * Math.min(6, rel * 0.09); };
    const dPath = (x, z) => { let b = 1e18; for (let i = 0; i < RD.length; i++) { const dx = x - RD[i][0], dz = z - RD[i][2], d = dx * dx + dz * dz; if (d < b) b = d; } return Math.sqrt(b); };
    const PAL = F.palette || { conifer: [44, 70, 56], green: [86, 112, 62], yellow: [170, 148, 80], orange: [172, 112, 66], red: [146, 76, 60], meadow: [98, 150, 58] };
    const forestCol = (x, z, jit) => { const n1 = fbm(x / 150, z / 150, 3), n2 = fbm(x / 105 + 9, z / 105, 9), n3 = fbm(x / 34, z / 34, 17); let c;
      if (n1 < 0.46) c = (n3 > 0.64 ? PAL.green : PAL.conifer); else { const q = n2 + (n3 - 0.5) * 0.15; const MX = F.mix || [0.47, 0.515, 0.585, 0.68]; c = q < MX[0] ? PAL.green : q < MX[1] ? PAL.yellow : q < MX[2] ? PAL.orange : q < MX[3] ? PAL.red : (n3 > 0.5 ? PAL.orange : PAL.green); }
      const k = 0.88 + 0.24 * (jit == null ? n3 : jit); return [c[0] / 255 * k, c[1] / 255 * k, c[2] / 255 * k, c === PAL.conifer ? 1 : 0]; };
    // --- regular far grid
    const cs = F.cell || 10, x0 = F.box[0], z0 = F.box[1], nx = Math.floor((F.box[2] - x0) / cs) + 1, nz = Math.floor((F.box[3] - z0) / cs) + 1, pmin = F.pathMin == null ? 50 : F.pathMin;
    const Hh = new Float32Array(nx * nz), Up = new Float32Array(nx * nz), Out = new Uint8Array(nx * nz);
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { const x = x0 + i * cs, z = z0 + j * cs, k = j * nx + i, m = Mf(x, z);
      if (inGrid(x, z, 1)) { const t = simH(x, z), d = dPath(x, z); let w = (d - pmin) / 45; w = w < 0 ? 0 : w > 1 ? 1 : w; w = w * w * (3 - 2 * w); const up = w * (m - t); Up[k] = up; Hh[k] = up > 0 ? t + up + 0.3 * w : t - 0.6; }
      else { const t = terr(x, z); Out[k] = 1; Hh[k] = Math.max(t, m); Up[k] = Hh[k] - fl; } }
    const VF = [], IF = [], VM = [], IM = []; const vid = new Int32Array(nx * nz).fill(-1), vim = new Int32Array(nx * nz).fill(-1);
    const nrmAt = (i, j) => { const a = Hh[j * nx + Math.max(0, i - 1)], b = Hh[j * nx + Math.min(nx - 1, i + 1)], c = Hh[Math.max(0, j - 1) * nx + i], d = Hh[Math.min(nz - 1, j + 1) * nx + i], n = [(a - b) / (2 * cs), 1, (c - d) / (2 * cs)], l = Math.hypot(n[0], n[1], n[2]); return [n[0] / l, n[1] / l, n[2] / l]; };
    const isForest = (i, j) => { const k = j * nx + i, x = x0 + i * cs, z = z0 + j * cs; return (Hh[k] - fl) + (fbm(x / 70, z / 70, 41) - 0.5) * 16 > (F.forestMin == null ? 13 : F.forestMin); };
    const vert = (i, j, forest) => { const k = j * nx + i, arr = forest ? vid : vim; if (arr[k] >= 0) return arr[k]; const x = x0 + i * cs, z = z0 + j * cs, n = nrmAt(i, j), V = forest ? VF : VM, id = V.length / 11;
      let c; if (forest) c = forestCol(x, z); else { const g = 0.86 + 0.28 * fbm(x / 45, z / 45, 23); c = [PAL.meadow[0] / 255 * g, PAL.meadow[1] / 255 * g, PAL.meadow[2] / 255 * g]; }
      V.push(x, Hh[k], z, n[0], n[1], n[2], c[0], c[1], c[2], forest ? x / 17 : x / 46, forest ? z / 17 : z / 46); arr[k] = id; return id; };
    for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) { const k = j * nx + i, ks = [k, k + 1, k + nx, k + nx + 1]; let any = false; for (const q of ks) if (Out[q] || Up[q] > 0.8) { any = true; break; } if (!any) continue;
      const f = isForest(i, j) || isForest(i + 1, j + 1), a = vert(i, j, f), b = vert(i + 1, j, f), c = vert(i + 1, j + 1, f), d = vert(i, j + 1, f); (f ? IF : IM).push(a, c, b, a, d, c); }
    // --- far ring (polar), heights from the clip's skyline profile
    const sk = (SCENE.sky && SCENE.sky.mountains) || [], prof = new Float32Array(180).fill(9); for (const m of sk) { const i = Math.floor((((m.az0 + m.az1) / 2) % 360 + 360) % 360 / 2); if (i >= 0 && i < 180) prof[i] = m.elev; }
    const profS = (az) => { let s = 0, w = 0; for (let q = -4; q <= 4; q++) { const i = ((Math.floor(az / 2) + q) % 180 + 180) % 180, g = Math.exp(-q * q / 6); s += prof[i] * g; w += g; } return Math.max(F.ringMin || 6, Math.min(F.ringMax || 12.5, s / w)); };
    const RR = F.ring || [1700, 1950, 2250, 2600, 3000, 3500], RG = [0, 0.5, 0.88, 1, 0.8, 0.45], rc = F.center || [40, 330], base = VF.length / 11, NA = 180;
    for (let a = 0; a < NA; a++) { const az = a * 2, pk = 35 + RR[3] * Math.tan(profS(az) * (F.ringK || 1) * DEG) * (0.74 + 0.36 * fbm(az / 14, 3.3, 51) + 0.26 * fbm(az / 4.5, 7.7, 52)); for (let q = 0; q < RR.length; q++) { const r = RR[q], x = rc[0] + Math.sin(az * DEG) * r, z = rc[1] + Math.cos(az * DEG) * r, y = fl + (pk - fl) * RG[q] * (0.9 + 0.2 * fbm(x / 260, z / 260, 13));
        const c = forestCol(x, z), sl = q === 0 ? 0.2 : (q <= 3 ? 0.55 : -0.45); VF.push(x, y, z, -Math.sin(az * DEG) * sl, Math.sqrt(1 - sl * sl), -Math.cos(az * DEG) * sl, c[0], c[1], c[2], x / 26, z / 26); } }
    for (let a = 0; a < NA; a++) for (let q = 0; q < RR.length - 1; q++) { const a1 = (a + 1) % NA, p = base + a * RR.length + q, r = base + a1 * RR.length + q; IF.push(p, p + 1, r + 1, p, r + 1, r); }
    // --- instanced low-poly crowns on the nearer forest slopes (bumpy silhouettes, individual trees)
    const SPH = (() => { const V = [[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]], Fc = [[0, 3, 2], [0, 4, 3], [0, 5, 4], [0, 2, 5], [1, 2, 3], [1, 3, 4], [1, 4, 5], [1, 5, 2]], mid = {}, F2 = [];
      const m = (a, b) => { const k = a < b ? a + '_' + b : b + '_' + a; if (mid[k] == null) { const p = [V[a][0] + V[b][0], V[a][1] + V[b][1], V[a][2] + V[b][2]], l = Math.hypot(p[0], p[1], p[2]); V.push([p[0] / l, p[1] / l, p[2] / l]); mid[k] = V.length - 1; } return mid[k]; };
      for (const f of Fc) { const a = m(f[0], f[1]), b = m(f[1], f[2]), c = m(f[2], f[0]); F2.push([f[0], a, c], [a, f[1], b], [c, b, f[2]], [a, b, c]); } return { V, F: F2 }; })();
    const VC = [], IC = [], rr = rng(4242), cstep = F.crownStep || 9, vs0 = F.viewFrom == null ? 100 : F.viewFrom, VP = RD.slice(vs0);
    const dView = (x, z) => { let b = 1e18; for (let i = 0; i < VP.length; i += 2) { const dx = x - VP[i][0], dz = z - VP[i][2], d = dx * dx + dz * dz; if (d < b) b = d; } return Math.sqrt(b); };
    const hAt = (x, z) => { const fi = (x - x0) / cs, fj = (z - z0) / cs, i = Math.floor(fi), j = Math.floor(fj); if (i < 0 || j < 0 || i >= nx - 1 || j >= nz - 1) return null; const tx = fi - i, tz = fj - j, k = j * nx + i;
      const ok = Out[k] || Up[k] > 0.8 || Out[k + nx + 1] || Up[k + nx + 1] > 0.8; if (!ok || !(isForest(i, j) || isForest(i + 1, j + 1))) return null; return (Hh[k] * (1 - tx) + Hh[k + 1] * tx) * (1 - tz) + (Hh[k + nx] * (1 - tx) + Hh[k + nx + 1] * tx) * tz; };
    // [T4] far trees = two crossed alpha-cut cards with a generated tree texture (tiered conifer / round broadleaf crown, lit and shaded side), own shader (progFarTree)
    const VT = [], IT = [], TC = F.treeCols || { rust: [146, 38, 30], rust2: [166, 50, 32], orange: [178, 88, 40], yellow: [178, 152, 60], green: [86, 118, 58], conifer: [34, 58, 46] };
    const tcard = (px, y, pz, h, hw, col, kind, ang) => { const u0 = kind === 2 ? 0.504 : kind === 1 ? 0.254 : 0.004, u1 = kind === 2 ? 0.996 : kind === 1 ? 0.496 : 0.246;
      for (let q = 0; q < 2; q++) { const a = ang + q * 1.5708, dx = Math.cos(a), dz = Math.sin(a), b0 = VT.length / 11, k = q ? 0.9 : 1;
        VT.push(px - dx * hw, y, pz - dz * hw, -dx * 0.75, 0.55, -dz * 0.75, col[0] * k, col[1] * k, col[2] * k, u0, 1); VT.push(px + dx * hw, y, pz + dz * hw, dx * 0.75, 0.55, dz * 0.75, col[0] * k, col[1] * k, col[2] * k, u1, 1);
        VT.push(px + dx * hw, y + h, pz + dz * hw, dx * 0.45, 0.9, dz * 0.45, col[0] * k, col[1] * k, col[2] * k, u1, 0); VT.push(px - dx * hw, y + h, pz - dz * hw, -dx * 0.45, 0.9, -dz * 0.45, col[0] * k, col[1] * k, col[2] * k, u0, 0);
        IT.push(b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3); } };
    const tcol = (q, j) => [q[0] / 255 * (0.82 + 0.36 * j), q[1] / 255 * (0.82 + 0.36 * j), q[2] / 255 * (0.82 + 0.36 * j)];
    const gAny = (x, z) => { const fi = (x - x0) / cs, fj = (z - z0) / cs, i = Math.floor(fi), j = Math.floor(fj); if (i < 0 || j < 0 || i >= nx - 1 || j >= nz - 1) return -1e9; const tx = fi - i, tz = fj - j, k = j * nx + i; return (Hh[k] * (1 - tx) + Hh[k + 1] * tx) * (1 - tz) + (Hh[k + nx] * (1 - tx) + Hh[k + nx + 1] * tx) * tz; };
    const VQ = F.viewPts || null, dQ = (x, z, dflt) => { if (!VQ) return dflt; let b = 1e18; for (let i = 0; i < VQ.length; i++) { const dx = x - VQ[i][0], dz = z - VQ[i][1], d = dx * dx + dz * dz; if (d < b) b = d; } return Math.sqrt(b); };   // distance from the stretch of road the valley is seen from (colour mix)
    const inZone = (x, z) => { for (const q of (F.treeZones || [])) { const dx = x - q.x, dz = z - q.z; if (dx * dx + dz * dz < q.r * q.r) return true; } return false; };
    if ((LOOK.valley || {}).crowns !== 0) for (const bx of (F.crownBoxes || [])) for (let z = bx[1]; z < bx[3]; z += cstep) for (let x = bx[0]; x < bx[2]; x += cstep) {
      const px = x + (rr() - 0.5) * cstep * 0.95, pz = z + (rr() - 0.5) * cstep * 0.95, j1 = rr(), j2 = rr(), j3 = rr(); const dv = dView(px, pz); if (dv > (F.crownFar || 640)) continue; if (dv > (F.crownNear || 330) && j1 > 0.5) continue;
      let y = hAt(px, pz); if (y == null && inZone(px, pz) && dPath(px, pz) > (F.zonePathMin || 40)) y = Math.max(inGrid(px, pz, 1) ? simH(px, pz) : -1e9, gAny(px, pz)); if (y == null || y < -1e8) continue; const c0 = forestCol(px, pz, j2), km = (j3 * 7.13) % 1, ang = j3 * 6.283, st = fbm(px / 85, pz / 85, 77), st2 = fbm(px / 23, pz / 23, 78);
      const conZone = c0[3] > 0, dq = dQ(px, pz, dv), fc0 = Math.max(0, Math.min(1, (dq - (F.farA || 190)) / (F.farW || 150))), isCon = conZone ? km < 0.78 - 0.33 * fc0 : km < (F.conShare == null ? 0.24 : F.conShare) * (1 - 0.55 * fc0);
      if (isCon) { const h = (F.conH || 13) * (0.75 + 0.6 * j1) * (dv > 380 ? 1.15 : 1), hw = h * (0.17 + 0.04 * j2); tcard(px, y - 0.6, pz, h, hw, tcol(TC.conifer, j2), j3 > 0.5 ? 1 : 0, ang); }
      else { const ff = fc0, RA = (F.rustAt == null ? 0.46 : F.rustAt) + 0.24 * ff, q = st + (st2 - 0.5) * 0.35, g2 = fbm(px / 52, pz / 52, 81) + 0.16 * (km - 0.5), cc = q > RA ? (km > 0.86 ? TC.orange : km > 0.45 ? TC.rust2 : TC.rust) : q > RA - 0.06 ? (km > 0.6 ? TC.orange : km > 0.3 ? TC.rust : TC.yellow) : (g2 < 0.43 + 0.09 * ff ? TC.green : g2 < 0.50 + 0.07 * ff ? (km > 0.4 - 0.25 * ff ? TC.yellow : TC.green) : g2 < 0.57 + 0.06 * ff ? (km > 0.3 + 0.2 * ff ? TC.orange : TC.yellow) : (km > 0.75 - 0.4 * ff ? TC.orange : TC.rust));   // clustered patches, not salt-and-pepper
        const h = (F.broadH || 10.5) * (0.8 + 0.5 * j1), hw = h * (0.40 + 0.08 * j2); const tc2 = tcol(cc, j2), lk = 1 + (cc === TC.green || cc === TC.yellow ? 0.42 : 0.20) * ff; tcard(px, y - 0.8, pz, h, hw, [tc2[0] * lk, tc2[1] * lk, tc2[2] * lk], 2, ang); } }
    if (IF.length) FARS.meshes.push({ mesh: vaoFrom(VF, IF, false), texK: 1 }); if (IM.length) FARS.meshes.push({ mesh: vaoFrom(VM, IM, false), texK: 0.28 }); if (FARS.via && FARS.via.i.length) FARS.meshes.push({ mesh: vaoFrom(FARS.via.v, FARS.via.i, false), texK: 1, stone: 1 });
    FARS.tris = (IF.length + IM.length) / 3; window.__farTris = FARS.tris; if ((LOOK.valley || {}).log) console.warn('[F] far tris ' + FARS.tris + ' mist ' + FARS.mist.length);
    // --- mist puffs (static world positions along the valley lines)
    const hAny = (x, z) => { const fi = (x - x0) / cs, fj = (z - z0) / cs, i = Math.floor(fi), j = Math.floor(fj); if (i < 0 || j < 0 || i >= nx - 1 || j >= nz - 1) return -1e9; const tx = fi - i, tz = fj - j, k = j * nx + i; return (Hh[k] * (1 - tx) + Hh[k + 1] * tx) * (1 - tz) + (Hh[k + nx] * (1 - tx) + Hh[k + nx + 1] * tx) * tz; };
    // [F2] dense vertical dark conifer stands: closes the forest around the scene's own (sparse) conifers so a slope reads as one dark wall of pointed trees
    if (F.stands) { const sr = rng(9091), ST = F.stands, st = ST.step || 4.2, CO = (SCENE.objects || []).filter(q => q.t === 'conifer' && !q.hide && q.p), R2 = (ST.near || 15) * (ST.near || 15), sc = ST.c || [28, 44, 34], n0 = IT.length;
      for (let z = ST.box[1]; z < ST.box[3]; z += st) for (let x = ST.box[0]; x < ST.box[2]; x += st) { const px = x + (sr() - 0.5) * st * 0.9, pz = z + (sr() - 0.5) * st * 0.9, j1 = sr(), j2 = sr(), j3 = sr();
        if (dPath(px, pz) < (ST.pathMin || 13)) continue; let ok = false; for (const q of CO) { const dx = q.p[0] - px, dz = q.p[q.p.length - 1] - pz; if (dx * dx + dz * dz < R2) { ok = true; break; } } if (!ok) continue;
        const y = Math.max(inGrid(px, pz, 1) ? simH(px, pz) : -1e9, hAny(px, pz)) - 0.6, h = (ST.h || 13) + (ST.hv || 7) * j1, k = 0.8 + 0.4 * j3;
        tcard(px, y, pz, h, h * (0.19 + 0.05 * j2), [sc[0] / 255 * k, sc[1] / 255 * k, sc[2] / 255 * k], j3 > 0.5 ? 1 : 0, j3 * 6.283);
        if (ST.cover !== 0) { const rc = (ST.cover || 3.6) * (0.85 + 0.3 * j2), b0 = VT.length / 11, g = [sc[0] / 255 * 0.55, sc[1] / 255 * 0.6, sc[2] / 255 * 0.55], yc = y + 1.1; for (const q of [[-1, -1, 0.504, 0.02], [1, -1, 0.996, 0.02], [1, 1, 0.996, 0.72], [-1, 1, 0.504, 0.72]]) VT.push(px + q[0] * rc, yc, pz + q[1] * rc, 0, 1, 0, g[0], g[1], g[2], q[2], q[3]); IT.push(b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3); } }
      if ((LOOK.valley || {}).log) console.warn('[T4] stand tris ' + (IT.length - n0) / 3); }
    if (FARS.trees) { freeMesh(FARS.trees); FARS.trees = null; } if (IT.length) { FARS.trees = vaoFrom(VT, IT, false); FARS.tris += IT.length / 3; window.__farTris = FARS.tris; if ((LOOK.valley || {}).log) console.warn('[T4] far tree tris ' + IT.length / 3); }
    const mr = rng(77); for (const ln of (F.mist || [])) { const P = ln.pts, stp = ln.step || 28; for (let i = 0; i < P.length - 1; i++) { const p = P[i], q = P[i + 1], l = Math.hypot(q[0] - p[0], q[2] - p[2]), n = Math.max(1, Math.round(l / stp));
        for (let s = 0; s < n; s++) { const t = (s + mr() * 0.8) / n; const mp = [p[0] + (q[0] - p[0]) * t + (mr() - 0.5) * 30, p[1] + (q[1] - p[1]) * t + (mr() - 0.5) * (ln.jy || 6), p[2] + (q[2] - p[2]) * t + (mr() - 0.5) * 30], m2 = { p: mp, rx: (ln.rx || 60) * (0.7 + 0.6 * mr()), ry: (ln.ry || 8) * (0.7 + 0.6 * mr()), a: (ln.a || 0.4) * (0.6 + 0.4 * mr()) }; if (hAny(mp[0], mp[2]) < mp[1] + 12) FARS.mist.push(m2); } } }
  }
  EXT.drawFar = function (vp, eye, sd, tick, B3) {
    const Lf = LOOK.valley || {}; if (Lf.on === 0 || !SCENE || !SCENE.far) return; if (FARS.src !== SCENE) farBuild(); if (!FARS.meshes.length) return;
    const u = progFar.u, hz = (Lf.hazeCol || LOOK.sky.haze || [173, 193, 224]).map(x => x > 2 ? x / 255 : x), sc = LOOK.sun.col, si = Lf.sun == null ? 1.2 : Lf.sun, am = Lf.amb || [0.25, 0.32, 0.43], fs = LOOK.fog.sunCol || [1, 0.93, 0.78];
    gl.useProgram(progFar.p); gl.uniformMatrix4fv(u.u_vp, false, vp); gl.uniform3fv(u.u_sunDir, sd); gl.uniform3f(u.u_sunCol, sc[0] * si, sc[1] * si, sc[2] * si); gl.uniform3fv(u.u_amb, am); gl.uniform3fv(u.u_eye, eye);
    gl.uniform3fv(u.u_haze, hz); gl.uniform3f(u.u_hazeSun, hz[0] + (fs[0] - hz[0]) * 0.35, hz[1] + (fs[1] - hz[1]) * 0.35, hz[2] + (fs[2] - hz[2]) * 0.35);
    gl.uniform1f(u.u_hazeLen, Lf.hazeLen || 1100); gl.uniform1f(u.u_hazeMax, Lf.hazeMax == null ? 0.85 : Lf.hazeMax); gl.uniform1f(u.u_mistY, Lf.mistY == null ? 24 : Lf.mistY); gl.uniform1f(u.u_mistH, Lf.mistH || 14); gl.uniform1f(u.u_mistK, Lf.mist == null ? 0.5 : Lf.mist); gl.uniform1f(u.u_mos, Lf.mosaic == null ? 1 : Lf.mosaic); gl.uniform1f(u.u_cs, Lf.mosaicCell || 9);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, FARS.tex); gl.uniform1i(u.u_tex, 0);
    const cf2 = gl.isEnabled(gl.CULL_FACE); gl.disable(gl.CULL_FACE); gl.uniform1f(u.u_nearA, Lf.nearA == null ? 230 : Lf.nearA); gl.uniform1f(u.u_nearB, Lf.nearB == null ? 470 : Lf.nearB); for (const m of FARS.meshes) { gl.uniform1f(u.u_texK, m.texK * (Lf.texK == null ? 1 : Lf.texK)); gl.bindTexture(gl.TEXTURE_2D, m.stone ? FARS.stoneTex : FARS.tex); gl.uniform1f(u.u_mos, m.stone ? 0 : (Lf.mosaic == null ? 1 : Lf.mosaic)); gl.uniform3fv(u.u_amb, m.stone ? (Lf.stoneAmb || [0.26, 0.42, 0.78]) : am); { const sk = m.stone ? (Lf.stoneSun == null ? 0.3 : Lf.stoneSun) : 1; gl.uniform3f(u.u_sunCol, sc[0] * si * sk, sc[1] * si * sk, sc[2] * si * sk); } gl.bindVertexArray(m.mesh.vao); gl.drawElements(gl.TRIANGLES, m.mesh.count, gl.UNSIGNED_INT, 0); }
    if (FARS.trees) { const ut = progFarTree.u; gl.useProgram(progFarTree.p); gl.uniformMatrix4fv(ut.u_vp, false, vp); gl.uniform3fv(ut.u_sunDir, sd); gl.uniform3f(ut.u_sunCol, sc[0] * si, sc[1] * si, sc[2] * si); gl.uniform3fv(ut.u_amb, am); gl.uniform3fv(ut.u_eye, eye);
      gl.uniform3fv(ut.u_haze, hz); gl.uniform3f(ut.u_hazeSun, hz[0] + (fs[0] - hz[0]) * 0.35, hz[1] + (fs[1] - hz[1]) * 0.35, hz[2] + (fs[2] - hz[2]) * 0.35); gl.uniform1f(ut.u_hazeLen, Lf.hazeLen || 1100); gl.uniform1f(ut.u_hazeMax, Lf.hazeMax == null ? 0.85 : Lf.hazeMax);
      gl.uniform1f(ut.u_mistY, Lf.mistY == null ? 24 : Lf.mistY); gl.uniform1f(ut.u_mistH, Lf.mistH || 14); gl.uniform1f(ut.u_mistK, Lf.mist == null ? 0.5 : Lf.mist); gl.uniform1f(ut.u_gain, Lf.treeGain == null ? 2.0 : Lf.treeGain);
      const cv = AA.n > 1 && LOOK.a2c !== 0; gl.uniform1f(ut.u_a2c, cv ? 1 : 0); if (cv) gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);   // [A r5]
      gl.bindTexture(gl.TEXTURE_2D, FARS.treeTex); gl.uniform1i(ut.u_tex, 0); gl.bindVertexArray(FARS.trees.vao); gl.drawElements(gl.TRIANGLES, FARS.trees.count, gl.UNSIGNED_INT, 0); gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE); }
    if (cf2) gl.enable(gl.CULL_FACE);
    if (FARS.mist.length && Lf.mistPuffs !== 0) {   // translucent mist sheets lying in the valley (camera-facing, horizontal)
      const v = [], idx = []; let n = 0; const rl = Math.hypot(B3.r[0], B3.r[2]) || 1, rx = B3.r[0] / rl, rz = B3.r[2] / rl, mc = Lf.mistCol || [0.93, 0.95, 0.98], ma = Lf.mistPuffs == null ? 1 : Lf.mistPuffs;
      for (const m of FARS.mist) { for (const q of [[-1, -1, 0, 1], [1, -1, 1, 1], [1, 1, 1, 0], [-1, 1, 0, 0]]) v.push(m.p[0] + rx * q[0] * m.rx, m.p[1] + q[1] * m.ry, m.p[2] + rz * q[0] * m.rx, m.a * ma, 0, 0, mc[0], mc[1], mc[2], q[2], q[3]); idx.push(n, n + 1, n + 2, n, n + 2, n + 3); n += 4; }
      if (!FARS.mvao) { FARS.mvao = gl.createVertexArray(); FARS.mvb = gl.createBuffer(); FARS.mib = gl.createBuffer(); }
      gl.useProgram(progMist.p); gl.uniformMatrix4fv(progMist.u.u_vp, false, vp); gl.bindVertexArray(FARS.mvao); gl.bindBuffer(gl.ARRAY_BUFFER, FARS.mvb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
      for (let a = 0; a < 4; a++) gl.enableVertexAttribArray(a); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 44, 0); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 44, 12); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 44, 24); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 44, 36);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, FARS.mib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.DYNAMIC_DRAW);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0); gl.depthMask(true); gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);
  };
  // [F-BUILD-END]
  // ----------------------------------------------------------------
  // [X-BUILD] fork X: BUILD.newtype = function (B, o, R) { ... }; and helper functions
  // ---- fork X: steam locomotive (moves along SCENE.train), drawn as a dynamic mesh; smoke puffs are emitted in particles()
  function xTube(b, p0, p1, r0, r1, seg, c, cap0, cap1) {   // frustum along any axis, optional end caps, double-sided
    const ax = norm([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]), e1 = Math.abs(ax[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0], u = norm(cross(e1, ax)), w = cross(ax, u), start = b.n;
    for (let s2 = 0; s2 <= seg; s2++) { const a = s2 / seg * Math.PI * 2, cx = Math.cos(a), sn = Math.sin(a), n = [u[0] * cx + w[0] * sn, u[1] * cx + w[1] * sn, u[2] * cx + w[2] * sn];
      pushV(b, [p0[0] + n[0] * r0, p0[1] + n[1] * r0, p0[2] + n[2] * r0], n, c, s2 / seg, 1); pushV(b, [p1[0] + n[0] * r1, p1[1] + n[1] * r1, p1[2] + n[2] * r1], n, c, s2 / seg, 0); }
    for (let s2 = 0; s2 < seg; s2++) { const a = start + s2 * 2; b.i.push(a, a + 1, a + 3, a, a + 3, a + 2, a, a + 3, a + 1, a, a + 2, a + 3); }
    const cap = (pp, r, nd) => { const c0 = pushV(b, pp, nd, c, 0.5, 0.5), st = b.n; for (let s2 = 0; s2 <= seg; s2++) { const a = s2 / seg * Math.PI * 2, cx = Math.cos(a), sn = Math.sin(a); pushV(b, [pp[0] + (u[0] * cx + w[0] * sn) * r, pp[1] + (u[1] * cx + w[1] * sn) * r, pp[2] + (u[2] * cx + w[2] * sn) * r], nd, c, 0.5, 0.5); } for (let s2 = 0; s2 < seg; s2++) b.i.push(c0, st + s2, st + s2 + 1, c0, st + s2 + 1, st + s2); };
    if (cap0) cap(p0, r0, [-ax[0], -ax[1], -ax[2]]); if (cap1) cap(p1, r1, ax);
  }
  let xLoco = null;
  function xBuildLoco() {   // stubby black tank engine with red frame and three red spoked wheels a side, ~8.4 m long, front = +z
    const b = newBatch(), bk = [0.085, 0.082, 0.085], bk2 = [0.125, 0.12, 0.12], rd = [0.45, 0.06, 0.05], gy = [0.5, 0.5, 0.54], br = [0.22, 0.17, 0.08];
    box(b, [0, 1.15, 0.15], [2.1, 0.42, 8.0], 0, rd, 2);                                  // red frame
    xTube(b, [0, 2.45, -0.5], [0, 2.45, 3.5], 1.0, 1.0, 16, bk, false, false);            // boiler
    for (const z of [0.4, 1.5, 2.6]) xTube(b, [0, 2.45, z], [0, 2.45, z + 0.1], 1.025, 1.025, 16, br, false, false);   // boiler bands
    xTube(b, [0, 2.45, 3.5], [0, 2.45, 4.0], 1.06, 1.06, 16, bk2, false, true);           // smokebox + door
    xTube(b, [0, 2.45, 4.0], [0, 2.45, 4.06], 0.55, 0.5, 12, bk, false, true);
    xTube(b, [0, 3.35, 3.1], [0, 4.45, 3.1], 0.25, 0.36, 10, bk, false, true);            // funnel
    xTube(b, [0, 4.38, 3.1], [0, 4.5, 3.1], 0.42, 0.42, 10, bk2, false, true);
    xTube(b, [0, 3.35, 1.7], [0, 3.9, 1.7], 0.42, 0.34, 10, bk2, false, true);            // steam dome
    xTube(b, [0, 3.35, 0.5], [0, 3.7, 0.5], 0.3, 0.26, 8, bk2, false, true);              // sand dome
    box(b, [0, 2.75, -1.75], [2.5, 2.5, 2.3], 0, bk2, 2); box(b, [0, 4.07, -1.75], [2.85, 0.14, 2.9], 0, bk, 2);   // cab + roof
    box(b, [0, 2.1, -3.4], [2.4, 1.7, 1.0], 0, bk, 2);                                    // coal bunker
    box(b, [0, 1.2, 4.2], [2.45, 0.45, 0.2], 0, rd, 2); box(b, [0, 1.2, -3.95], [2.45, 0.45, 0.2], 0, rd, 2);      // buffer beams
    for (const sx of [-1, 1]) {
      xTube(b, [sx * 0.85, 1.25, 4.3], [sx * 0.85, 1.25, 4.62], 0.12, 0.12, 8, bk2, false, false); xTube(b, [sx * 0.85, 1.25, 4.62], [sx * 0.85, 1.25, 4.68], 0.24, 0.24, 10, gy, true, true);   // buffers
      for (const z of [2.3, 0.6, -1.1]) {                                                  // wheels: grey tyre, red rim + spokes, dark hub
        xTube(b, [sx * 1.02, 0.78, z], [sx * 1.2, 0.78, z], 0.78, 0.78, 16, gy, false, false); xTube(b, [sx * 1.2, 0.78, z], [sx * 1.21, 0.78, z], 0.78, 0.66, 16, rd, false, false);
        xTube(b, [sx * 1.16, 0.78, z], [sx * 1.17, 0.78, z], 0.66, 0.66, 16, [0.16, 0.03, 0.03], false, true);
        for (let k = 0; k < 6; k++) { const a = k * Math.PI / 6; box(b, [sx * 1.2, 0.78, z], [0.05, 1.32, 0.09], 0, rd, 2, v => { const dy = v[1] - 0.78, dz = v[2] - z; return [v[0], 0.78 + dy * Math.cos(a) - dz * Math.sin(a), z + dy * Math.sin(a) + dz * Math.cos(a)]; }); }
        xTube(b, [sx * 1.2, 0.78, z], [sx * 1.3, 0.78, z], 0.17, 0.15, 8, bk2, false, true);
      }
      box(b, [sx * 1.33, 0.62, 0.6], [0.07, 0.14, 3.7], 0, rd, 2);                         // coupling rod
      box(b, [sx * 1.16, 1.85, 1.5], [0.52, 0.9, 2.9], 0, bk, 2);                          // side tank
      xTube(b, [sx * 1.2, 1.05, 3.1], [sx * 1.2, 1.05, 3.9], 0.3, 0.3, 10, bk2, true, true);  // cylinder
      box(b, [sx * 1.262, 3.05, -1.75], [0.03, 0.75, 1.1], 0, [0.42, 0.52, 0.62], 2);      // cab window
    }
    box(b, [0, 3.0, 4.07], [0.34, 0.34, 0.2], 0, [0.9, 0.8, 0.45], 2);                     // headlamp
    return vaoFrom(b.v, b.i, false);
  }
  function xTrain(tick) {   // locomotive pose at a tick (pure function of tick) or null when it is out of its visible range
    const T = SCENE && SCENE.train; if (!T) return null; const t = T.t0 - T.speed * (tick - T.n0); if (t < T.tmin || t > T.tmax) return null;
    const hd = T.heading * DEG, ux = Math.sin(hd), uz = Math.cos(hd), H = T.h || [];
    const yAt = tt => { if (H.length < 2) return simH(T.a[0] - tt * ux, T.a[1] - tt * uz) + 0.4; let i = 0; while (i < H.length - 2 && H[i + 1][0] < tt) i++; const f = Math.max(0, Math.min(1, (tt - H[i][0]) / ((H[i + 1][0] - H[i][0]) || 1))); return H[i][1] + (H[i + 1][1] - H[i][1]) * f; };
    return { x: T.a[0] - t * ux, y: yAt(t) + 0.2, z: T.a[1] - t * uz, yaw: T.heading, pitch: Math.atan2(yAt(t - 2.5) - yAt(t + 2.5), 5) / DEG, t };
  }
  BUILD.cow = function (B, o, R) {   // [X] rounded black-and-white cow (barrel body, neck, head, pink muzzle, horns, ears, legs with hooves, udder, tail); head toward local +z, scale o.k
    const p = o.p, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], rot = (o.rot || 0) * DEG, k = o.k || 1.25, X = q => { const t = rotY([q[0] * k, q[1] * k, q[2] * k], rot); return [t[0] + p[0], t[1] + y0, t[2] + p[2]]; };
    const wh = [0.95, 0.94, 0.9], bk = [0.06, 0.06, 0.07], pk = [0.9, 0.66, 0.66], hn = [0.85, 0.7, 0.18], F = B.flat, T = (a, b, r0, r1, c, c0, c1, sg) => xTube(F, X(a), X(b), r0 * k, r1 * k, sg || 10, c, c0, c1);
    T([0, 1.08, -0.95], [0, 1.02, -0.2], 0.45, 0.52, wh, true, false); T([0, 1.02, -0.2], [0, 1.08, 0.85], 0.52, 0.44, wh, false, true);          // barrel body
    T([0, 1.06, -0.62], [0, 1.03, -0.05], 0.50, 0.535, bk, false, false); T([0, 1.08, -0.97], [0, 1.08, -0.8], 0.4, 0.475, bk, true, false);      // black saddle + rump
    T([0.2, 1.1, 0.35], [0.2, 1.1, 0.75], 0.36, 0.33, bk, false, false, 8);                                                                         // shoulder patch
    T([0, 1.2, 0.75], [0, 1.5, 1.25], 0.33, 0.24, wh, false, false); T([0, 1.56, 1.12], [0, 1.36, 1.62], 0.27, 0.22, wh, true, false);             // neck, head
    T([0, 1.36, 1.62], [0, 1.26, 1.9], 0.225, 0.17, [0.42, 0.24, 0.12], false, true);                                                                              // muzzle
    T([0, 1.6, 1.1], [0, 1.4, 1.6], 0.09, 0.07, wh, false, false, 6);                                                                               // white blaze ridge (inside head top)
    for (const sx of [-1, 1]) {
      T([sx * 0.16, 1.72, 1.18], [sx * 0.4, 1.8, 1.2], 0.06, 0.05, hn, false, false, 6); T([sx * 0.4, 1.8, 1.2], [sx * 0.46, 2.0, 1.22], 0.05, 0.012, hn, false, true, 6);                                                         // horn
      box(F, X([sx * 0.33, 1.6, 1.12]), [0.24 * k, 0.1 * k, 0.07 * k], rot, bk, 2);                                                                 // ear
      box(F, X([sx * 0.2, 1.52, 1.4]), [0.17 * k, 0.17 * k, 0.12 * k], rot, [0.03, 0.03, 0.03], 2); box(F, X([sx * 0.19, 1.54, 1.47]), [0.08 * k, 0.08 * k, 0.03 * k], rot, [1, 1, 1], 2);                                                 // eye
      for (const sz of [-0.68, 0.62]) { T([sx * 0.27, 0.75, sz], [sx * 0.27, 0.1, sz], 0.125, 0.085, wh, false, false, 8); T([sx * 0.27, 0.1, sz], [sx * 0.27, 0, sz], 0.095, 0.1, [0.12, 0.1, 0.09], false, true, 8); }
    }
    T([0, 0.68, -0.42], [0, 0.48, -0.42], 0.22, 0.12, pk, false, true, 8);                                                                          // udder
    T([0, 1.3, -0.95], [0, 0.62, -1.06], 0.035, 0.03, wh, false, false, 5); T([0, 0.62, -1.06], [0, 0.4, -1.08], 0.06, 0.03, bk, false, true, 5);   // tail + tuft
  };
  function xDrawDyn(pr, tick, shadowPass) {
    const tr = xTrain(tick); if (!tr) return; if (!xLoco) xLoco = xBuildLoco(); const u = pr.u, sc = (SCENE.train.scale || 1);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX.white.tex); gl.uniform1i(u.u_tex, 0); gl.uniform1f(u.u_alphaTest, 0); if (!shadowPass) { gl.uniform1f(u.u_emis, 0.0); gl.uniform3f(u.u_gain, 1, 1, 1); }
    gl.uniformMatrix4fv(u.u_model, false, mul(mul(mul(mT(tr.x, tr.y, tr.z), mRY(tr.yaw * DEG)), mRX(-tr.pitch * DEG)), mS(sc, sc, sc))); gl.bindVertexArray(xLoco.vao); gl.drawElements(gl.TRIANGLES, xLoco.count, gl.UNSIGNED_INT, 0);
  }
  // ---- fork G: near-field props: log fence post + log rails, level-crossing gate, striped barriers, thin railway track
  function gBar(b, a, e, w, th, nr, c) {   // box-section bar from a to e: w across, th along the direction closest to nr; double-sided
    const ax = norm([e[0] - a[0], e[1] - a[1], e[2] - a[2]]); if (Math.abs(ax[0] * nr[0] + ax[1] * nr[1] + ax[2] * nr[2]) > 0.95) nr = Math.abs(ax[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const sd = norm(cross(nr, ax)), n2 = norm(cross(ax, sd)), hw = w / 2, ht = th / 2, P = (q, s, t) => [q[0] + sd[0] * s * hw + n2[0] * t * ht, q[1] + sd[1] * s * hw + n2[1] * t * ht, q[2] + sd[2] * s * hw + n2[2] * t * ht], neg = v => [-v[0], -v[1], -v[2]];
    const F = (p0, p1, p2, p3, n) => { const i = pushV(b, p0, n, c, 0, 0), j = pushV(b, p1, n, c, 1, 0), k = pushV(b, p2, n, c, 1, 1), l = pushV(b, p3, n, c, 0, 1); b.i.push(i, j, k, i, k, l, i, k, j, i, l, k); };
    F(P(a, -1, 1), P(a, 1, 1), P(e, 1, 1), P(e, -1, 1), n2); F(P(a, -1, -1), P(a, 1, -1), P(e, 1, -1), P(e, -1, -1), neg(n2)); F(P(a, 1, -1), P(a, 1, 1), P(e, 1, 1), P(e, 1, -1), sd); F(P(a, -1, -1), P(a, -1, 1), P(e, -1, 1), P(e, -1, -1), neg(sd));
    F(P(a, -1, -1), P(a, 1, -1), P(a, 1, 1), P(a, -1, 1), neg(ax)); F(P(e, -1, -1), P(e, 1, -1), P(e, 1, 1), P(e, -1, 1), ax);
  }
  BUILD.gpost = function (B, o, R) {   // [G] big weathered log fence post with a carved top; o.rails = [{to:[x,z], h0, h1, r}] thick log rails leaving the post
    if (o.log) B = shadeWoodM(B, o.p[0], o.p[2]);
    const p = o.p, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], h = o.h || 2.1, r = o.r || 0.19, tn = o.log ? 'logwood' : (TEX.bark ? 'bark' : 'timber'), c = colOf(o.c || [158, 116, 72], tn), c2 = [c[0] * 0.8, c[1] * 0.8, c[2] * 0.8], T = B[tn];
    xTube(T, [p[0], y0 - 0.3, p[2]], [p[0], y0 + h, p[2]], r * 1.1, r * 0.95, 10, c, false, false);
    if (o.knob != null) { rLog(T, B.logend, [p[0], y0 + h - 0.02, p[2]], [p[0], y0 + h, p[2]], r * 0.95, r * 0.93, 10, c, [1, 1, 1], false, true, 1.2); const kl = r * 1.25, an = o.knob, kr = r * 0.6; rLog(T, B.logend, [p[0] - Math.cos(an) * kl, y0 + h + kr * 0.9, p[2] - Math.sin(an) * kl], [p[0] + Math.cos(an) * kl, y0 + h + kr * 0.9, p[2] + Math.sin(an) * kl], kr, kr * 0.94, 8, c, [1, 1, 1], true, true, 1.2); }   // [F r5] flat-cut top carrying a short log
    else if (o.plain) xTube(T, [p[0], y0 + h, p[2]], [p[0], y0 + h + 0.02, p[2]], r * 0.95, r * 0.6, 10, c, false, true); else { xTube(T, [p[0], y0 + h, p[2]], [p[0], y0 + h + 0.05, p[2]], r * 0.95, r * 0.74, 10, c2, false, false); xTube(T, [p[0], y0 + h + 0.05, p[2]], [p[0], y0 + h + 0.13, p[2]], r * 0.74, r * 0.9, 10, c, false, false); xTube(T, [p[0], y0 + h + 0.13, p[2]], [p[0], y0 + h + 0.24, p[2]], r * 0.9, r * 0.5, 10, c, false, true); }
    for (const q of (o.rails || [])) { const rr = q.r || 0.13, a = [p[0], y0 + (q.h0 || 1), p[2]], e = [q.to[0], simH(q.to[0], q.to[1]) + (q.h1 || 1), q.to[1]], n = Math.max(1, Math.round(Math.hypot(e[0] - a[0], e[2] - a[2]) / (o.seg || 0.7))), tp = (q.taper || 0.9) - 1, cc = q.dark ? c2 : c, L = t => [a[0] + (e[0] - a[0]) * t, a[1] + (e[1] - a[1]) * t, a[2] + (e[2] - a[2]) * t];
      const xe = (q.ext || 0) / (Math.hypot(e[0] - a[0], e[2] - a[2]) || 1); rLog(T, o.log ? B.logend : T, L(-xe), L(1 + xe), rr, rr * (1 + tp), 9, cc, o.log ? [1, 1, 1] : cc, true, true, 1.6); }
  };
  BUILD.ggate = function (B, o, R) {   // [G] level-crossing gate: tall dark posts with crossbuck, signal lamps, bells, machine boxes and raised thin booms
    const F = B.flat, fa = (o.face || 0) * DEG, nf = [Math.sin(fa), 0, Math.cos(fa)], sx = [Math.cos(fa), 0, -Math.sin(fa)], dk = [0.13, 0.1, 0.085], gy = [0.5, 0.52, 0.55], wh = [0.93, 0.92, 0.88], rd = [0.85, 0.1, 0.08], Y = q => (q[1] == null ? simH(q[0], q[2]) : q[1]);
    (o.posts || []).forEach((q, i) => {
      const y0 = Y(q), h = q[3] || o.h || 5.4, P = (s, y, n) => [q[0] + sx[0] * s + nf[0] * n, y0 + y, q[2] + sx[2] * s + nf[2] * n], sg = i ? 1 : -1, hl = h * 0.6;
      gBar(F, P(0, -0.4, 0), P(0, h, 0), 0.24, 0.24, nf, dk); gBar(F, P(0, h, 0), P(0, h + 0.1, 0), 0.34, 0.34, nf, [0.2, 0.17, 0.15]);
      box(F, P(0, 0.45, 0.1), [0.8, 0.9, 0.7], fa, gy, 2); box(F, P(0, 0.95, 0.1), [0.92, 0.12, 0.82], fa, [0.36, 0.37, 0.4], 2);
      gBar(F, P(0, hl, 0), P(sg * 0.75, hl, 0), 0.08, 0.08, nf, dk);
      xTube(F, P(sg * 0.75, hl - 0.05, 0.02), P(sg * 0.75, hl - 0.05, 0.12), 0.22, 0.22, 12, [0.07, 0.07, 0.08], true, true); xTube(F, P(sg * 0.75, hl - 0.05, 0.12), P(sg * 0.75, hl - 0.05, 0.16), 0.11, 0.1, 10, [0.7, 0.1, 0.08], false, true);
      xTube(F, P(-sg * 0.32, h * 0.5, 0), P(-sg * 0.32, h * 0.5 + 0.3, 0), 0.2, 0.07, 10, gy, true, true);
      if (o.cross == null || o.cross === i) for (const s of [1, -1]) { const a = P(-0.5, h * 0.87 - 0.5 * s, 0.15), e = P(0.5, h * 0.87 + 0.5 * s, 0.15), L = t => [a[0] + (e[0] - a[0]) * t, a[1] + (e[1] - a[1]) * t, a[2] + (e[2] - a[2]) * t], th = 0.05 + 0.012 * s;
        gBar(F, L(0.17), L(0.83), 0.17, th, nf, [0.74, 0.68, 0.56]); gBar(F, a, L(0.17), 0.17, th, nf, [0.7, 0.3, 0.12]); gBar(F, L(0.83), e, 0.17, th, nf, [0.7, 0.3, 0.12]); }
    });
    for (const m of (o.booms || [])) {   // [post index, azimuth deg, elevation deg, length]
      const q = o.posts[m[0]], y0 = Y(q), az = m[1] * DEG, el = m[2] * DEG, L = m[3], d = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)], a = [q[0] + nf[0] * 0.2, y0 + 1.2, q[2] + nf[2] * 0.2], at = t => [a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t];
      gBar(F, at(-0.7), at(0.2), 0.3, 0.16, nf, [0.3, 0.3, 0.33]); gBar(F, at(0.2), at(L * 0.5), 0.1, 0.08, nf, [0.2, 0.15, 0.12]); gBar(F, at(L * 0.5), at(L), 0.07, 0.06, nf, [0.24, 0.18, 0.14]);
    }
  };
  BUILD.gbarrier = function (B, o, R) {   // [G] red-white striped barrier boards on short posts with a round red no-entry sign on each panel
    const F = B.flat, a = o.a, e = o.b, n = o.n || 3, L = Math.hypot(e[0] - a[0], e[2] - a[2]) || 1, dx = (e[0] - a[0]) / L, dz = (e[2] - a[2]) / L, sgn = o.flip ? -1 : 1, nf = [-dz * sgn, 0, dx * sgn], wh = [0.95, 0.94, 0.9], rd = [0.86, 0.1, 0.08];
    const yA = t => (a[1] == null ? simH(a[0] + dx * L * t, a[2] + dz * L * t) : a[1] + (e[1] - a[1]) * t), P = (t, y, k) => [a[0] + dx * L * t + nf[0] * k, yA(t) + y, a[2] + dz * L * t + nf[2] * k];
    for (let i = 0; i < n; i++) { const t0 = (i + 0.04) / n, t1 = (i + 0.96) / n, ns = 6, tm = (t0 + t1) / 2, dt = 0.2 / L;
      for (const y of [0.6, 1.0]) for (let k = 0; k < ns; k++) gBar(F, P(t0 + (t1 - t0) * k / ns, y, 0), P(t0 + (t1 - t0) * (k + 1) / ns, y, 0), 0.28, 0.05, nf, (k + i) % 2 ? wh : rd);
      for (const t of [t0, t1]) gBar(F, P(t, -0.3, -0.06), P(t, 1.2, -0.06), 0.09, 0.07, nf, [0.75, 0.75, 0.72]);
      xTube(F, P(tm, 0.84, 0.03), P(tm, 0.84, 0.05), 0.36, 0.36, 14, wh, false, true); xTube(F, P(tm, 0.84, 0.05), P(tm, 0.84, 0.07), 0.31, 0.31, 14, rd, false, true); gBar(F, P(tm - dt, 0.84, 0.08), P(tm + dt, 0.84, 0.08), 0.1, 0.012, nf, wh);
    }
  };
  BUILD.gtrack = function (B, o, R) {   // [G] light railway track along a polyline [x, y|null, z]: thin steel-grey rails on small brown sleepers
    const pts = (o.pts || []).map(q => [q[0], (q[1] == null ? simH(q[0], q[2]) : q[1]) + (o.dy || 0), q[2]]), g = (o.gauge || 1.5) / 2, st = o.steel || [0.33, 0.335, 0.35], br = [0.36, 0.27, 0.18]; let carry = 0;
    for (let i = 0; i + 1 < pts.length; i++) { const a = pts[i], e = pts[i + 1], L = Math.hypot(e[0] - a[0], e[2] - a[2]); if (L < 0.01) continue; const dx = (e[0] - a[0]) / L, dz = (e[2] - a[2]) / L, sx = [dz, 0, -dx];
      for (const s of [1, -1]) gBar(B.flat, [a[0] + sx[0] * g * s, a[1] + 0.13, a[2] + sx[2] * g * s], [e[0] + sx[0] * g * s, e[1] + 0.13, e[2] + sx[2] * g * s], 0.07, 0.1, [0, 1, 0], st);
      let d = carry; if (!o.nosleep) for (; d < L; d += 0.85) { const t = d / L, c = [a[0] + (e[0] - a[0]) * t, a[1] + (e[1] - a[1]) * t + 0.04, a[2] + (e[2] - a[2]) * t], k = 0.85 + 0.3 * R(); gBar(B.flat, [c[0] - sx[0] * (g + 0.3), c[1], c[2] - sx[2] * (g + 0.3)], [c[0] + sx[0] * (g + 0.3), c[1], c[2] + sx[2] * (g + 0.3)], 0.2, 0.08, [0, 1, 0], [br[0] * k, br[1] * k, br[2] * k]); } carry = Math.max(0, d - L);
    }
  };
  function rLog(b, be, p0, p1, r0, r1, seg, c, ce, cap0, cap1, vs) {   // [R] log between two points; texture v runs along the length in metres (no restart per piece); end-grain caps go to batch be
    const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], L = Math.hypot(d[0], d[1], d[2]) || 1, ax = [d[0] / L, d[1] / L, d[2] / L], e1 = Math.abs(ax[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0], u = norm(cross(e1, ax)), w = cross(ax, u), start = b.n, v1 = L / (vs || 1.4);
    for (let s2 = 0; s2 <= seg; s2++) { const a = s2 / seg * 6.2832, cx = Math.cos(a), sn = Math.sin(a), n = [u[0] * cx + w[0] * sn, u[1] * cx + w[1] * sn, u[2] * cx + w[2] * sn];
      pushV(b, [p0[0] + n[0] * r0, p0[1] + n[1] * r0, p0[2] + n[2] * r0], n, c, s2 / seg * 2, 0); pushV(b, [p1[0] + n[0] * r1, p1[1] + n[1] * r1, p1[2] + n[2] * r1], n, c, s2 / seg * 2, v1); }
    for (let s2 = 0; s2 < seg; s2++) { const a = start + s2 * 2; b.i.push(a, a + 1, a + 3, a, a + 3, a + 2, a, a + 3, a + 1, a, a + 2, a + 3); }
    const cap = (pp, r, nd) => { const c0 = pushV(be, pp, nd, ce, 0.5, 0.5), st = be.n; for (let s2 = 0; s2 <= seg; s2++) { const a = s2 / seg * 6.2832, cx = Math.cos(a), sn = Math.sin(a); pushV(be, [pp[0] + (u[0] * cx + w[0] * sn) * r, pp[1] + (u[1] * cx + w[1] * sn) * r, pp[2] + (u[2] * cx + w[2] * sn) * r], nd, ce, 0.5 + 0.48 * cx, 0.5 + 0.48 * sn); } for (let s2 = 0; s2 < seg; s2++) be.i.push(c0, st + s2, st + s2 + 1, c0, st + s2 + 1, st + s2); };
    if (cap0) cap(p0, r0, [-ax[0], -ax[1], -ax[2]]); if (cap1) cap(p1, r1, ax);
  }
  const rHash = (x, z, k) => { const s2 = Math.sin(x * 12.9898 + z * 78.233 + k * 37.719) * 43758.5453; return s2 - Math.floor(s2); };
  function rLogFence(B, o) {   // [R] the clip's log post-and-rail fence; [F r5] heavier: fat posts with a flat-cut top (most carry a short log), three thick log rails with protruding cut ends, a band of short dark dry grass on the road side
    B = shadeWoodM(B, (o.a[0] + o.b[0]) / 2, (o.a[2] + o.b[2]) / 2);
    const a = o.a, b2 = o.b, L = Math.hypot(b2[0] - a[0], b2[2] - a[2]) || 1, n = Math.max(1, Math.round(L / 3.3)), dx = (b2[0] - a[0]) / L, dz = (b2[2] - a[2]) / L, sx = dz, sz = -dx;
    const cw = colOf(o.c || [100, 78, 54], 'logwood'), ce = [1, 1, 1], T = B.logwood, E = B.logend, P = [], K = o.k || 1;
    const mx = (a[0] + b2[0]) / 2, mz = (a[2] + b2[2]) / 2, rs = o.side || (distRoadV(mx + sx * 1.5, mz + sz * 1.5) < distRoadV(mx - sx * 1.5, mz - sz * 1.5) ? 1 : -1);   // which side the road is on
    for (let i = 0; i <= n; i++) { const t = i / n, x = a[0] + (b2[0] - a[0]) * t, z = a[2] + (b2[2] - a[2]) * t; P.push([x, o.abs ? a[1] + (b2[1] - a[1]) * t : simH(x, z), z]); }
    for (let i = 0; i <= n; i++) { const p = P[i], h1 = rHash(p[0], p[2], 1), ph = (2.15 + 0.2 * h1) * K, pr = (0.24 + 0.03 * rHash(p[0], p[2], 2)) * K, k = 0.86 + 0.26 * rHash(p[0], p[2], 3), c = [cw[0] * k, cw[1] * k, cw[2] * k];
      rLog(T, E, [p[0], p[1] - 0.25, p[2]], [p[0], p[1] + ph, p[2]], pr * 1.08, pr * 0.96, 8, c, ce, false, true, 1.2);
      if (h1 > 0.55) { const kl = (0.21 + 0.05 * rHash(p[0], p[2], 4)) * K, an = Math.atan2(sz, sx) + (rHash(p[0], p[2], 5) - 0.5) * 0.9, kx = Math.cos(an) * kl, kz = Math.sin(an) * kl, kr = 0.13 * K; rLog(T, E, [p[0] - kx, p[1] + ph + kr * 0.9, p[2] - kz], [p[0] + kx, p[1] + ph + kr * 0.9, p[2] + kz], kr, kr * 0.94, 8, c, ce, true, true, 1.2); } }
    for (let i = 0; i < n; i++) { const p = P[i], q = P[i + 1];
      [0.30, 0.80, 1.50].forEach((hh, j) => { const rr = ((j === 0 ? 0.115 : 0.18) + 0.02 * rHash(p[0], p[2], 7 + j)) * K, k = 0.84 + 0.3 * rHash(q[0], q[2], 10 + j), c = [cw[0] * k, cw[1] * k, cw[2] * k], sg = j === 1 ? -1 : 1, off = (0.2 + rr) * sg * K, e0 = 0.6 * (0.7 + 0.6 * rHash(p[0], p[2], 13 + j)), e1 = 0.6 * (0.7 + 0.6 * rHash(q[0], q[2], 16 + j));
        rLog(T, E, [p[0] - dx * e0 + sx * off, p[1] + hh * K + 0.03 * sg, p[2] - dz * e0 + sz * off], [q[0] + dx * e1 + sx * off, q[1] + hh * K - 0.03 * sg, q[2] + dz * e1 + sz * off], rr, rr * 0.93, 8, c, ce, true, true, 1.4); }); }
    const dens = (o.reeds == null ? 7 : o.reeds) * 9, nr = Math.round(L * dens), G = B.blade, gh = o.gh || 1;   // dry grass: short dark brown-black blades leaning in all directions, densest at the foot of the fence on the road side
    for (let i = 0; i < nr; i++) { const t = rHash(a[0], a[2], 30 + i), u = rHash(a[0], a[2], 130 + i), lat = rs * (-0.25 + 1.25 * u * u), x = a[0] + (b2[0] - a[0]) * t + sx * lat, z = a[2] + (b2[2] - a[2]) * t + sz * lat, y = simH(x, z), hh = (0.7 + 1.0 * rHash(a[0], a[2], 230 + i)) * gh * (1 - 0.35 * u), an = rHash(a[0], a[2], 330 + i) * 6.283, ln = (0.12 + 0.5 * rHash(a[0], a[2], 430 + i)) * hh, wd = 0.03 + 0.035 * rHash(a[0], a[2], 530 + i), k = 0.65 + 0.7 * rHash(a[0], a[2], 630 + i);
      bladeV(G, x, y - 0.05, z, hh, wd, Math.cos(an) * ln, Math.sin(an) * ln, an + 1.2, [0.13 * k, 0.095 * k, 0.055 * k], [0.30 * k, 0.21 * k, 0.11 * k]); }
  }
  function rParapet(B, p, q, o, h) {   // [R] massive bridge wall with a rounded top between two points (heights follow the deck); side faces carry a cool tint (the clip's deck-side face is in blue shade), top is pale stone
    const th = (o.w || 0.7) + 0.3, H = h + 0.22, dx = q[0] - p[0], dz = q[2] - p[2], L = Math.hypot(dx, dz) || 1, sx = dz / L, sz = -dx / L, bs = B.wallstone, bt = B.stone, cs = colOf(o.cs || [70, 96, 104], 'wallstone'), ct = colOf(o.c || [190, 182, 160], 'stone');
    const S = [[-0.5, -1.2], [-0.5, 0.78], [-0.4, 0.93], [-0.2, 1.0], [0.2, 1.0], [0.4, 0.93], [0.5, 0.78], [0.5, -1.2]], u1 = L / 4.6;
    for (let k = 0; k < S.length - 1; k++) { const s0 = S[k], s1 = S[k + 1], ds = (s1[0] - s0[0]) * th, dy = (s1[1] - s0[1]) * H, nl = Math.hypot(ds, dy) || 1, ns = dy / nl, ny = -ds / nl, sg = k < 3 ? -1 : 1, nn = k === 3 ? [0, 1, 0] : [sx * ns, ny, sz * ns], side = (k === 0 || k === 6), c = side ? cs : ct, b = side ? bs : bt;
      const V = (pt, sq, uu, vv) => pushV(b, [pt[0] + sx * sq[0] * th, pt[1] + sq[1] * H, pt[2] + sz * sq[0] * th], nn, c, uu, vv), v0 = side ? (s0[1] * H) / 2.3 : k * 0.11, v1 = side ? (s1[1] * H) / 2.3 : (k + 1) * 0.11;
      const i0 = V(p, s0, 0, v0), i1 = V(q, s0, u1, v0), i2 = V(q, s1, u1, v1), i3 = V(p, s1, 0, v1); b.i.push(i0, i1, i2, i0, i2, i3, i0, i2, i1, i0, i3, i2); }
  }
  BUILD.rpole = function (B, o, R) {   // [R] wooden utility pole with a short crossarm and insulators; o.to = [x, z] of the next pole: two wires sag between the crossarms
    const p = o.p, y0 = p[1] == null ? simH(p[0], p[2]) : p[1], h = o.h || 8, c = colOf(o.c || [86, 68, 52], 'logwood'), T = B.logwood, E = B.logend, F = B.flat, yaw = (o.rot || 0) * DEG, ax = Math.cos(yaw), az = -Math.sin(yaw), top = y0 + h;
    rLog(T, E, [p[0], y0 - 0.4, p[2]], [p[0], top, p[2]], 0.17, 0.11, 7, c, [1, 1, 1], false, true, 1.6);
    rLog(T, E, [p[0] - ax * 0.9, top - 0.55, p[2] - az * 0.9], [p[0] + ax * 0.9, top - 0.55, p[2] + az * 0.9], 0.06, 0.06, 5, c, c, true, true, 1.2);
    for (const sg of [-0.75, 0.75]) box(F, [p[0] + ax * sg, top - 0.42, p[2] + az * sg], [0.07, 0.16, 0.07], 0, [0.75, 0.8, 0.82], 2);
    if (o.to) { const q = o.to, qy = simH(q[0], q[1]) + (o.h2 || h) - 0.34, n = 14, sag = o.sag == null ? 1.3 : o.sag;
      for (const sg of [-0.75, 0.75]) { let prev = null; for (let i = 0; i <= n; i++) { const t = i / n, P = [p[0] + ax * sg + (q[0] - p[0]) * t, (top - 0.34) + (qy - (top - 0.34)) * t - sag * 4 * t * (1 - t), p[2] + az * sg + (q[1] - p[2]) * t]; if (prev) gBar(F, prev, P, 0.05, 0.05, [0, 1, 0], [0.05, 0.05, 0.06]); prev = P; } } }
  };
  BUILD.rmound = function (B, o, R) {   // [R] low lumpy heap (sand / ballast): o.p centre, o.s = [width, height, length], o.rot
    const p = o.p, s = o.s || [3, 0.5, 10], rot = (o.rot || 0) * DEG, c = colOf(o.c || [178, 150, 106], 'sand'), b = B.sand, nx = 7, nz = Math.max(6, Math.round(s[2] / 0.8)), G = [];
    for (let j = 0; j <= nz; j++) { const row = []; for (let i = 0; i <= nx; i++) { const u = i / nx - 0.5, v = j / nz - 0.5, e = Math.max(0, 1 - 4 * u * u) * Math.max(0, 1 - Math.pow(Math.abs(2 * v), 4)), l = rotY([u * s[0] * (1 + 0.3 * (rHash(j, 3, 5) - 0.5)), 0, v * s[2]], rot), x = p[0] + l[0], z = p[2] + l[2], hh = s[1] * Math.pow(e, 0.6) * (0.55 + 0.9 * rHash(i * 3.1 + 7, j * 1.7 + 3, 11)), k = 0.82 + 0.36 * rHash(i, j, 21); row.push([x, simH(x, z) - 0.05 + hh, z, (u + 0.5) * s[0] / 1.5, (v + 0.5) * s[2] / 1.5, [c[0] * k, c[1] * k, c[2] * k]]); } G.push(row); }
    const tri = (A, Bq, C) => { let n = norm(cross([Bq[0] - A[0], Bq[1] - A[1], Bq[2] - A[2]], [C[0] - A[0], C[1] - A[1], C[2] - A[2]])); if (n[1] < 0) n = [-n[0], -n[1], -n[2]]; n = norm([n[0] * 0.3, n[1] * 0.3 + 0.7, n[2] * 0.3]); const i0 = pushV(b, [A[0], A[1], A[2]], n, A[5], A[3], A[4]), i1 = pushV(b, [Bq[0], Bq[1], Bq[2]], n, Bq[5], Bq[3], Bq[4]), i2 = pushV(b, [C[0], C[1], C[2]], n, C[5], C[3], C[4]); b.i.push(i0, i1, i2, i0, i2, i1); };
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { tri(G[j][i], G[j][i + 1], G[j + 1][i + 1]); tri(G[j][i], G[j + 1][i + 1], G[j + 1][i]); }
  };
  BUILD.cutting = function (B, o, R) {   // [main r5] texture u = distance / 16.5 so it stays below 9 along the whole wall: the object vertex shader treats uv.x > 9 as a falling-leaf vertex, which is what tore the far end of the cutting into flying shards at f940-f960 (rounds 4 and before)
      // [R] cut rock face beside the road: o.pts = [[x, z, height, nx, nz], ...] foot line with the outward (road-facing) direction; faceted strata wall leaning back, mossy top sloping back to the ground
    const pts = o.pts || [], lean = o.lean == null ? 0.22 : o.lean, dep = o.depth || 4, tiers = 5, b = B.strata, c0 = colOf(o.c || [92, 108, 96], 'strata'), cm = colOf(o.cm || [70, 96, 50], 'strata'), cols = [];
    let acc = 0;
    for (let i = 0; i < pts.length; i++) { const q = pts[i]; if (i) acc += Math.hypot(q[0] - pts[i - 1][0], q[1] - pts[i - 1][1]); const col = [], y0 = simH(q[0], q[1]) - 0.6, h = q[2], amp = Math.min(1, h / 3);
      for (let t = 0; t <= tiers; t++) { const f = t / tiers, j1 = rHash(q[0], q[1], 40 + t) - 0.5, j2 = rHash(q[0], q[1], 60 + t) - 0.5, j3 = rHash(q[0], q[1], 80 + t) - 0.5, out = (t === 0 ? 0.5 : 0) + j1 * 0.5 * amp - lean * h * f, sl = j3 * 0.4 * amp, yy = y0 + (h + 0.6) * f + (t === tiers ? j2 * 0.7 * amp : j2 * 0.3 * amp), k = 0.84 + 0.32 * rHash(q[0], q[1], 100 + t), g = t === tiers ? 0.5 : 0;
        col.push([q[0] + q[3] * out + q[4] * sl, yy, q[1] + q[4] * out - q[3] * sl, acc / 16.5, (h + 0.6) * f / 8, [(c0[0] * (1 - g) + cm[0] * g) * k, (c0[1] * (1 - g) + cm[1] * g) * k, (c0[2] * (1 - g) + cm[2] * g) * k]]); }
      const tp = col[tiers], bx = tp[0] - q[3] * dep, bz = tp[2] - q[4] * dep, ex = tp[0] - q[3] * (dep + h * 0.75 + 1), ez = tp[2] - q[4] * (dep + h * 0.75 + 1);
      col.push([bx, Math.max(tp[1] + 0.3, simH(bx, bz) + 0.2), bz, acc / 16.5, tp[4] + dep / 8, cm]); col.push([ex, simH(ex, ez) - 0.4, ez, acc / 16.5, tp[4] + (dep + h) / 8, cm]); cols.push(col); }
    const fn = (A, Bq, C) => norm(cross([Bq[0] - A[0], Bq[1] - A[1], Bq[2] - A[2]], [C[0] - A[0], C[1] - A[1], C[2] - A[2]]));
    for (const col of cols) for (const v of col) v[6] = [0, 0, 0];
    for (let i = 0; i + 1 < cols.length; i++) for (let t = 0; t < tiers + 2; t++) { const Q = [cols[i][t], cols[i + 1][t], cols[i + 1][t + 1], cols[i][t + 1]]; let n = fn(Q[0], Q[1], Q[2]); const road = pts[i][3] * n[0] + pts[i][4] * n[2]; if (t < tiers ? road < 0 : n[1] < 0) n = [-n[0], -n[1], -n[2]]; for (const v of Q) { v[6][0] += n[0]; v[6][1] += n[1]; v[6][2] += n[2]; } }
    const tri = (A, Bq, C) => { const f = fn(A, Bq, C), P3 = [A, Bq, C], ids = P3.map(v => { const s = norm(v[6]), sgn = (f[0] * s[0] + f[1] * s[1] + f[2] * s[2]) < 0 ? -1 : 1, n = norm([s[0] * 0.75 + f[0] * sgn * 0.25, s[1] * 0.75 + f[1] * sgn * 0.25, s[2] * 0.75 + f[2] * sgn * 0.25]); return pushV(b, [v[0], v[1], v[2]], n, v[5], v[3], v[4]); }); b.i.push(ids[0], ids[1], ids[2], ids[0], ids[2], ids[1]); };
    for (let i = 0; i + 1 < cols.length; i++) for (let t = 0; t < tiers + 2; t++) { const A = cols[i][t], Bq = cols[i + 1][t], C = cols[i + 1][t + 1], D = cols[i][t + 1];
      if (rHash(A[0], A[2], 9) > 0.5) { tri(A, Bq, C); tri(A, C, D); } else { tri(A, Bq, D); tri(Bq, C, D); } }
  };
  BUILD.fwedge = function (B, o, R) {   // [F r5] flat dark wedge laid on the ground (reads as the long shadow of a post on grass): o.rows = [[lx, lz, rx, rz], ...] left / right edge points from the foot outward
    const rows = o.rows, dy = o.dy == null ? 0.04 : o.dy, c = (o.c || [34, 44, 66]).map(v => v / 255), b = B.fshade, ts = 3, nc = o.cols || 3; let prev = null;
    for (const r of rows) { const cur = []; for (let j = 0; j <= nc; j++) { const x = r[0] + (r[2] - r[0]) * j / nc, z = r[1] + (r[3] - r[1]) * j / nc; cur.push(pushV(b, [x, simH(x, z) + dy, z], [0, 1, 0], c, (x - rows[0][0]) / ts, (z - rows[0][1]) / ts)); }   // uv kept small: uv.x > 9 marks falling-leaf vertices in the vertex shader
      if (prev) for (let j = 0; j < nc; j++) b.i.push(prev[j], prev[j + 1], cur[j + 1], prev[j], cur[j + 1], cur[j], prev[j], cur[j + 1], prev[j + 1], prev[j], cur[j], cur[j + 1]);
      prev = cur; }
  };
  // [X-BUILD-END]

  // [A-BUILD] fork A (round 4): item / kart / effect helpers
  function aBanana(b) {   // [A] banana peel: three thick lobes spread on the ground + the stem end standing up (metres, divided by the item draw scale 3.2)
    const K = 1 / 3.2, ye = [1.0, 0.83, 0.09], yd = [0.88, 0.67, 0.05], cr = [1.0, 0.93, 0.6], br = [0.4, 0.28, 0.07], NS = 10, NT = 12;
    const lobe = (ang, P, W, H, colTop, colBot, tipDark) => {
      const ca = Math.cos(ang), sa = Math.sin(ang), S = [-sa, 0, ca], rings = [];
      for (let i = 0; i <= NT; i++) { const t = i / NT, q = P(t), q2 = P(Math.min(1, t + 0.02)), q1 = P(Math.max(0, t - 0.02));
        const T = norm([(q2[0] - q1[0]) * ca, q2[1] - q1[1], (q2[0] - q1[0]) * sa]), N = norm(cross(S, T)), c = [q[0] * ca, q[1], q[0] * sa], w = W(t), h = H(t), ring = [];
        for (let k = 0; k < NS; k++) { const f = k / NS * 6.2832, cf = Math.cos(f), sf = Math.sin(f);
          const pos = [(c[0] + S[0] * w * cf + N[0] * h * sf) * K, (c[1] + S[1] * w * cf + N[1] * h * sf) * K, (c[2] + S[2] * w * cf + N[2] * h * sf) * K];
          const nn = norm([S[0] * cf / w + N[0] * sf / h, S[1] * cf / w + N[1] * sf / h, S[2] * cf / w + N[2] * sf / h]);
          let col = sf > 0.2 ? colTop : sf < -0.2 ? colBot : yd; if (tipDark && t > tipDark) col = br; else if (tipDark && t > tipDark - 0.1) col = yd;
          ring.push(pushV(b, pos, nn, col, 0.5, 0.5)); }
        rings.push(ring); }
      for (let i = 0; i < NT; i++) for (let k = 0; k < NS; k++) { const a = rings[i][k], d = rings[i][(k + 1) % NS], e = rings[i + 1][(k + 1) % NS], f = rings[i + 1][k]; b.i.push(a, d, e, a, e, f); }
      for (const i of [0, NT]) { const q = P(i / NT), c = pushV(b, [q[0] * ca * K, q[1] * K, q[0] * sa * K], i ? norm([ca, 0.4, sa]) : [0, 1, 0], i && tipDark ? br : ye, 0.5, 0.5); for (let k = 0; k < NS; k++) b.i.push(c, rings[i][k], rings[i][(k + 1) % NS]); }
    };
    const gP = L => t => [0.10 + L * t, 0.07 + 0.24 * Math.pow(Math.max(0, 1 - t / 0.45), 2) + 0.03 * Math.pow(Math.max(0, (t - 0.8) / 0.2), 2)], gW = t => 0.07 + 0.22 * (1 - Math.pow(t, 2.2)), gH = t => 0.03 + 0.05 * (1 - t);
    lobe(0.35, gP(1.2), gW, gH, ye, cr, 0.94); lobe(2.45, gP(1.05), gW, gH, ye, cr, 0.94); lobe(4.5, gP(1.12), gW, gH, ye, cr, 0.94);
    lobe(3.5, t => [0.04 + 0.36 * Math.sin(t * 1.9), 0.14 + 1.45 * t - 0.12 * t * t], t => 0.05 + 0.19 * (1 - 0.85 * Math.pow(t, 1.5)), t => 0.045 + 0.16 * (1 - 0.85 * Math.pow(t, 1.5)), ye, ye, 0.92);
    blob(b, [0, 0.22 * K, 0], [0.3 * K, 0.2 * K, 0.3 * K], 2, ye, 0, 7, 1, true);
  }
  function aKartVis(k) {   // [A] drawn kart size vs speed: the clip's chase camera pulls back more with speed than the (frozen) rebuilt camera, so the kart is drawn smaller at speed; visual only
    const q = LOOK.kart.sizeVsSpeed; if (!q || !k || k.speed == null) return 1; return Math.max(q[3], Math.min(q[4], 1 / (q[0] + q[1] * (Math.abs(k.speed) - q[2])))); }
  function aSparkRamp(t) {   // [A] sparks build up over the first half second of a drift (none for the drift the run starts in)
    if (!sim || !sim.state || !sim.state.events) return 1; let f0 = -1; const ev = sim.state.events; for (let i = 0; i < ev.length; i++) { if (ev[i].type === 'sparks_on' && ev[i].f <= t) f0 = ev[i].f; else if (ev[i].f > t) break; }
    if (f0 <= 1) return 1; const r = LOOK.particles.rampT == null ? 0.55 : LOOK.particles.rampT; return Math.max(0.08, Math.min(1, (t - f0) / 60 / r)); }
  function aPreSeed(s) {   // [A] the clip starts mid-drift: lay the spark history the kart would have left behind it (visual only)
    if (LOOK.particles.preSeed === 0) return; const on = s.sparks != null ? s.sparks : s.skid; if (!on || !(s.speed > 15)) return; const sp = s.speed / 60, yw = s.yaw * DEG;
    for (let j = 45; j >= 1; j--) { const x = s.x - Math.sin(yw) * sp * j, z = s.z - Math.cos(yw) * sp * j; hist.push({ t: tickNo - j, x: x, y: simH(x, z), z: z, yaw: s.yaw + (s.drift || 0), skid: 1, amt: 1, skidTime: 1, nitroOn: 0, zip: 0, v: s.speed, spk: 1, rate: Math.min(1, Math.abs(s.drift || 0) / 39) }); } }
  // ---- [A r5] nitro cans modelled on the clip. Small = plump royal-blue gas capsule (domed ends, black neck, round valve knob), big = tall cylinder, royal blue above a pale cyan lower band;
  // white-cyan flame-ring logo on two sides. Meshes are in world units (item draw scale 1), axis = y.
  function aLathe(b, prof, seg) {   // prof = [[r, y, [r,g,b]], ...] bottom -> top; smooth normals from the profile tangent
    const n = prof.length, rows = [];
    for (let i = 0; i < n; i++) { const p = prof[i]; let a = prof[Math.max(0, i - 1)], c = prof[Math.min(n - 1, i + 1)]; if (a[0] === c[0] && a[1] === c[1]) { a = prof[Math.max(0, i - 2)]; c = prof[Math.min(n - 1, i + 2)]; }
      const tr = c[0] - a[0], ty = c[1] - a[1], tl = Math.hypot(tr, ty) || 1, nr = ty / tl, ny = -tr / tl, row = [];
      for (let j = 0; j <= seg; j++) { const t = j / seg * 6.2832, s = Math.sin(t), co = Math.cos(t); row.push(pushV(b, [s * p[0], p[1], co * p[0]], [s * nr, ny, co * nr], p[2], 0.5, 0.5)); } rows.push(row); }
    for (let i = 0; i + 1 < n; i++) for (let j = 0; j < seg; j++) { const a = rows[i][j], d = rows[i][j + 1], e = rows[i + 1][j + 1], f = rows[i + 1][j]; b.i.push(a, d, e, a, e, f); }
  }
  function aCanLogo(b, R, yc, k) {   // flame ring: annulus + four flame tongues streaming toward the valve, wrapped on the cylinder at +z and -z
    const cy = [0.45, 0.82, 1.0], wh = [0.94, 0.98, 1.0], rr = R + 0.005;
    for (const sg of [0, Math.PI]) {
      const V = (x, y, c) => { const a = x / R + sg; return pushV(b, [Math.sin(a) * rr, yc + y, Math.cos(a) * rr], [Math.sin(a), 0, Math.cos(a)], c, 0.5, 0.5); };
      const N = 20, ro = 0.085 * k, ri = 0.058 * k, rm = (ro + ri) / 2;
      for (let i = 0; i < N; i++) { const a0 = i / N * 6.2832, a1 = (i + 1) / N * 6.2832;
        const p0 = V(Math.cos(a0) * ro, Math.sin(a0) * ro, cy), p1 = V(Math.cos(a1) * ro, Math.sin(a1) * ro, cy), p2 = V(Math.cos(a1) * ri, Math.sin(a1) * ri, wh), p3 = V(Math.cos(a0) * ri, Math.sin(a0) * ri, wh); b.i.push(p0, p1, p2, p0, p2, p3); }
      for (const [ang, len, wd, bend] of [[0.75, 0.11, 0.030, 0.55], [1.25, 0.15, 0.034, 0.30], [1.75, 0.14, 0.032, 0.05], [2.3, 0.10, 0.028, -0.25]]) {   // tongues leave the upper arc and lick toward the cap
        const bx = Math.cos(ang) * rm, by = Math.sin(ang) * rm, d0 = ang + bend, d1 = d0 + bend * 0.9, L = len * k, w = wd * k;
        const mx = bx + Math.cos(d0) * L * 0.55, my = by + Math.sin(d0) * L * 0.55, tx = mx + Math.cos(d1) * L * 0.45, ty = my + Math.sin(d1) * L * 0.45, px = -Math.sin(d0), py = Math.cos(d0);
        const q0 = V(bx - px * w, by - py * w, wh), q1 = V(bx + px * w, by + py * w, wh), q2 = V(mx - px * w * 0.6, my - py * w * 0.6, cy), q3 = V(mx + px * w * 0.6, my + py * w * 0.6, cy), q4 = V(tx, ty, cy); b.i.push(q0, q1, q3, q0, q3, q2, q2, q3, q4); }
    }
  }
  function aCans() {
    const bl = [0.03, 0.105, 0.62], bd = [0.022, 0.07, 0.42], kn = [0.03, 0.07, 0.36], nk = [0.02, 0.02, 0.05];
    let b = newBatch(), pr = [], R = 0.172;
    for (let i = 0; i <= 6; i++) { const a = i / 6 * 1.5708; pr.push([Math.max(0.002, R * Math.sin(a)), -0.25 - 0.13 * Math.cos(a), i < 2 ? bd : bl]); }   // bottom dome
    pr.push([R, 0.19, bl]);
    for (let i = 1; i <= 6; i++) { const a = i / 6 * 1.36; pr.push([R * Math.cos(a), 0.19 + 0.13 * Math.sin(a), bl]); }   // shoulder dome up to the neck
    const rn = R * Math.cos(1.36), yn = 0.19 + 0.13 * Math.sin(1.36); pr.push([rn * 0.92, yn, nk], [rn * 0.92, yn + 0.03, nk]);
    for (let i = 0; i <= 6; i++) { const a = -0.9 + i / 6 * (1.5708 + 0.9); pr.push([Math.max(0.002, 0.048 * Math.cos(a)), yn + 0.03 + 0.040 * (Math.sin(a) + Math.sin(0.9)), kn]); }   // round valve knob
    aLathe(b, pr, 18); aCanLogo(b, R, -0.10, 0.92); itemMesh.nitro = vaoFrom(b.v, b.i, false);
    b = newBatch(); R = 0.36; const lo0 = [0.14, 0.38, 0.82], lo1 = [0.28, 0.66, 0.84];
    pr = [[0.002, -0.75, lo1], [0.27, -0.75, lo1], [0.33, -0.725, lo1], [R, -0.66, lo1], [R, -0.10, lo0], [R, -0.10, bl], [R, 0.56, bl], [0.345, 0.64, bl], [0.30, 0.70, bl], [0.22, 0.74, bl], [0.13, 0.755, bl], [0.125, 0.755, bd], [0.115, 0.785, bd], [0.002, 0.785, bd]];
    aLathe(b, pr, 22); aCanLogo(b, R, -0.12, 1.9); itemMesh.nitroBig = vaoFrom(b.v, b.i, false);
  }
  // collected cans stay in the world for LOOK.itemLinger frames after the pickup tick (the clip keeps a collected can until it has passed behind the camera: f868 -> f871, f584 -> f588, f514 -> f518);
  // SCENE.itemVis[i] = { x, z, fl, ph, tilt } optionally overrides where / how item i is DRAWN (its collider stays at items[i].p)
  let aTaken = [];
  function aTakenTick() { if (!sim) return; const t = sim.taken, f = sim.state.frame; for (let i = 0; i < t.length; i++) { if (t[i]) { if (aTaken[i] == null) aTaken[i] = f; } else aTaken[i] = null; } }
  function aItemShown(i, tick) { if (!sim || !sim.taken[i] || renderAllItems) return true; const it = (SCENE.items || [])[i]; if (!it || it.t === 'banana') return false; const t0 = aTaken[i]; if (t0 == null || tick < t0) return false; const dt = tick - t0; if (dt <= (LOOK.itemLinger == null ? 7 : LOOK.itemLinger)) return true;
    if (dt > (LOOK.itemLingerMax == null ? 45 : LOOK.itemLingerMax) || !lastCam) return false; const ps = aItemPose(i, tick), f = camBasis(lastCam).f; return !!ps && ((ps.c[0] - lastCam.x) * f[0] + (ps.c[1] - lastCam.y) * f[1] + (ps.c[2] - lastCam.z) * f[2]) > 0.3; }   // at low speed the can stays until the camera has passed it (never pops out in view), at most 45 frames
  function aItemPose(i, tick) {
    const it = SCENE.items[i], big = it.t === 'nitro_big', ban = it.t === 'banana', mesh = ban ? itemMesh.banana : big ? itemMesh.nitroBig : itemMesh.nitro; if (!mesh) return null;
    const vis = (SCENE.itemVis && SCENE.itemVis[i]) || {}, ip = it.p.length === 2 ? [it.p[0], null, it.p[1]] : it.p, x = vis.x != null ? vis.x : ip[0], z = vis.z != null ? vis.z : ip[2];
    const g = (vis.x != null || vis.z != null || ip[1] == null) ? simH(x, z) : ip[1], s = ban ? 3.2 : (LOOK.canScale || 1), ph = vis.ph != null ? vis.ph : i;
    const y = g + (ban ? 0.0 : (vis.fl != null ? vis.fl : big ? 0.99 : (LOOK.itemFloat == null ? 0.47 : LOOK.itemFloat)) + 0.08 * Math.sin(tick * 0.06 + i));
    let m = mul(mT(x, y, z), mRY(ban ? i * 1.3 : tick * 0.035 + ph)); if (!ban) m = mul(m, mRZ(vis.tilt != null ? vis.tilt : 0.6)); m = mul(m, mS(s, s, s));
    return { m, mesh, ban, c: [x, y, z], g };
  }
  function aItemShadows(vp, eye, tick) {   // soft dark blob on the ground beside each nearby can (the baked shade map replaces real-time shadows on the terrain, so cans cast none there)
    const its = SCENE.items || [], al = LOOK.itemShadow == null ? 0.5 : LOOK.itemShadow; if (!al || !its.length || !TEX.blob) return; const sd = sunDir(), sl = Math.hypot(sd[0], sd[2]) || 1, ox = -sd[0] / sl, oz = -sd[2] / sl, vv = [], idx = []; let n = 0;
    for (let i = 0; i < its.length; i++) { if (its[i].t === 'banana' || !aItemShown(i, tick)) continue; const ps = aItemPose(i, tick); if (!ps) continue; const dx = ps.c[0] - eye[0], dz = ps.c[2] - eye[2]; if (dx * dx + dz * dz > 4900) continue;
      const big = its[i].t === 'nitro_big', h = Math.max(0.1, ps.c[1] - ps.g), off = Math.min(0.5, h * 0.45) * (big ? 1.3 : 1), hx = big ? 0.6 : 0.36, hz = big ? 1.0 : 0.60, cx = ps.c[0] + ox * off, cz = ps.c[2] + oz * off;
      for (const q of [[-1, -1, 0, 1], [1, -1, 1, 1], [1, 1, 1, 0], [-1, 1, 0, 0]]) { const X = cx - oz * q[0] * hx + ox * q[1] * hz, Z = cz + ox * q[0] * hx + oz * q[1] * hz; vv.push(X, simH(X, Z) + 0.05, Z, al, 0, 0, 1, 0.94, 0.72, q[2], q[3]); } idx.push(n, n + 1, n + 2, n, n + 2, n + 3); n += 4; }
    if (!n) return;
    gl.useProgram(progPart.p); gl.uniformMatrix4fv(progPart.u.u_vp, false, vp); gl.enable(gl.BLEND); gl.blendFunc(gl.ZERO, gl.ONE_MINUS_SRC_COLOR); gl.depthMask(false); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-2, -4);
    gl.bindVertexArray(pdyn.vao); gl.bindBuffer(gl.ARRAY_BUFFER, pdyn.vb); for (let q = 0; q < 4; q++) gl.enableVertexAttribArray(q);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 44, 0); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 44, 12); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 44, 24); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 44, 36);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vv), gl.DYNAMIC_DRAW); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pdyn.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.DYNAMIC_DRAW);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX.blob.tex); gl.uniform1i(progPart.u.u_tex, 0); gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL); gl.depthMask(true); gl.disable(gl.BLEND); gl.bindVertexArray(null);
  }
  MATS.boards = { tex: 'boards', wall: 1 };   // [A r5] timber-building walls use the 1024 px 'boards' texture (was the terrain's 256 px 'planks')
  // [A-BUILD-END]
  // [M-BUILD] main (round 4)
  BUILD.blockhouse = function (B, o, R) {   // timber building block: front face from a along ex for len, body behind it (opposite to nrm); weathered boards, windows, door, balcony, tiled roof
    const a = [o.a[0], o.a[o.a.length - 1]], ex = o.ex, nz = o.nrm, len = o.len, dep = o.depth || 9, h = o.h || 9, y0 = o.y0 == null ? simH(a[0], a[1]) : o.y0, over = o.over == null ? 1.6 : o.over, rh = o.roofH == null ? 3.5 : o.roofH, us = o.us || 3.0, yb = -1.5;
    const P = (lx, ly, ln) => [a[0] + ex[0] * lx + nz[0] * ln, y0 + ly, a[1] + ex[1] * lx + nz[1] * ln];
    const N3 = [nz[0], 0, nz[1]], E3 = [ex[0], 0, ex[1]], neg = v => [-v[0], -v[1], -v[2]], bm = B.boards, rot = Math.atan2(-ex[1], ex[0]);
    const cw = colOf(o.c || [104, 96, 92], 'planks'), cd = [cw[0] * 0.42, cw[1] * 0.42, cw[2] * 0.42], cr = colOf(o.roofC || [112, 60, 44], 'roof');
    const wall = (p0, p1, n, lw, hh) => quad(bm, p0, p1, [p1[0], p1[1] + hh, p1[2]], [p0[0], p0[1] + hh, p0[2]], n, cw, 0, 0, lw / us, hh / us);
    const tri = (b, p0, p1, p2, n, c, u) => { const i0 = pushV(b, p0, n, c, u[0], u[1]), i1 = pushV(b, p1, n, c, u[2], u[3]), i2 = pushV(b, p2, n, c, u[4], u[5]); b.i.push(i0, i1, i2); };
    wall(P(0, yb, 0), P(len, yb, 0), N3, len, h - yb); wall(P(len, yb, -dep), P(0, yb, -dep), neg(N3), len, h - yb);
    wall(P(0, yb, -dep), P(0, yb, 0), neg(E3), dep, h - yb); wall(P(len, yb, 0), P(len, yb, -dep), E3, dep, h - yb);
    if (o.ridge === 'depth') {   // ridge runs front -> back above lx = len / 2: the front is a gable
      const m = len / 2, top = h + rh, sl = rh / m, e0 = h - over * sl, rl = Math.hypot(m + over, rh + over * sl);
      tri(bm, P(0, h, 0), P(len, h, 0), P(m, top, 0), N3, cw, [0, 0, len / us, 0, m / us, -rh / us]); tri(bm, P(len, h, -dep), P(0, h, -dep), P(m, top, -dep), neg(N3), cw, [0, 0, len / us, 0, m / us, -rh / us]);
      for (const sg of [-1, 1]) { const xe = sg < 0 ? -over : len + over, nn = norm([sg * rh * ex[0], m, sg * rh * ex[1]]);
        quad(B.froof, P(xe, e0, over), P(xe, e0, -dep - over), P(m, top + 0.03, -dep - over), P(m, top + 0.03, over), nn, cr, 0, 0, Math.min(8.5, (dep + 2 * over) / 3), rl / 2);
        quad(bm, P(xe, e0 - 0.14, -dep - over), P(xe, e0 - 0.14, over), P(m, top - 0.14, over), P(m, top - 0.14, -dep - over), neg(nn), cd, 0, 0, (dep + 2 * over) / us, rl / us); }
    } else {   // ridge runs along the front above ln = -dep / 2
      const m = dep / 2, top = h + rh, sl = rh / m, e0 = h - over * sl, rl = Math.hypot(m + over, rh + over * sl);
      tri(bm, P(0, h, -dep), P(0, h, 0), P(0, top, -m), neg(E3), cw, [0, 0, dep / us, 0, m / us, -rh / us]); tri(bm, P(len, h, 0), P(len, h, -dep), P(len, top, -m), E3, cw, [0, 0, dep / us, 0, m / us, -rh / us]);
      for (const sg of [1, -1]) { const ze = sg > 0 ? over : -dep - over, nn = norm([sg * rh * nz[0], m, sg * rh * nz[1]]);
        quad(B.froof, P(-over, e0, ze), P(len + over, e0, ze), P(len + over, top + 0.03, -m), P(-over, top + 0.03, -m), nn, cr, 0, 0, Math.min(8.5, (len + 2 * over) / 3), rl / 2);   // [main r5] u capped below 9 (falling-leaf marker): the long wing's roof was being torn at its far end
        quad(bm, P(len + over, e0 - 0.14, ze), P(-over, e0 - 0.14, ze), P(-over, top - 0.14, -m), P(len + over, top - 0.14, -m), neg(nn), cd, 0, 0, (len + 2 * over) / us, rl / us); }
      if (over > 0.5) for (let x = 0.4; x < len; x += 1.4) box(B.flat, P(x, h - 0.2 - over * sl * 0.5, over * 0.5), [0.14, 0.2, over], rot, [0.11, 0.095, 0.085], 2);   // rafter tails under the front eave
    }
    for (const w of o.wins || []) { const ww = w.w || 1.6, wh = w.h || 2.4, yc = w.y, s0 = w.s, fb = [0.19, 0.31, 0.78], pc = [0.88, 0.86, 0.60], t = 0.14, cols = w.cols || 2, rows = w.rows || 3;
      box(B.flat, P(s0, yc, 0.03), [ww, wh, 0.06], rot, pc, 2);
      box(B.flat, P(s0, yc + wh / 2, 0.07), [ww + t, t, 0.14], rot, fb, 2); box(B.flat, P(s0, yc - wh / 2, 0.07), [ww + t, t, 0.14], rot, fb, 2);
      box(B.flat, P(s0 - ww / 2, yc, 0.07), [t, wh + t, 0.14], rot, fb, 2); box(B.flat, P(s0 + ww / 2, yc, 0.07), [t, wh + t, 0.14], rot, fb, 2);
      for (let i = 1; i < cols; i++) box(B.flat, P(s0 - ww / 2 + ww * i / cols, yc, 0.07), [t * 0.6, wh, 0.1], rot, fb, 2);
      for (let i = 1; i < rows; i++) box(B.flat, P(s0, yc - wh / 2 + wh * i / rows, 0.07), [ww, t * 0.6, 0.1], rot, fb, 2); }
    for (const w of o.winsEnd || []) { const ww = w.w || 1.6, wh = w.h || 2.4, yc = w.y, z0 = -w.z, fb = [0.19, 0.31, 0.78], pc = [0.88, 0.86, 0.60], t = 0.14, sg = w.far ? 1 : -1, lx = w.far ? len + 0.03 : -0.03;   // [F r5] windows on an end face (lx = 0, or lx = len with far: 1); z = distance back from the front corner
      box(B.flat, P(lx, yc, z0), [0.06, wh, ww], rot, pc, 2); box(B.flat, P(lx + sg * 0.04, yc + wh / 2, z0), [0.14, t, ww + t], rot, fb, 2); box(B.flat, P(lx + sg * 0.04, yc - wh / 2, z0), [0.14, t, ww + t], rot, fb, 2);
      box(B.flat, P(lx + sg * 0.04, yc, z0 - ww / 2), [0.14, wh + t, t], rot, fb, 2); box(B.flat, P(lx + sg * 0.04, yc, z0 + ww / 2), [0.14, wh + t, t], rot, fb, 2); box(B.flat, P(lx + sg * 0.04, yc, z0), [0.1, wh, t * 0.6], rot, fb, 2); box(B.flat, P(lx + sg * 0.04, yc, z0), [0.1, t * 0.6, ww], rot, fb, 2); }
    if (o.door) { const d = o.door, dw = d.w || 2.4, dh = d.h || 5, s0 = d.s, dy = d.y || 0, wc = [0.80, 0.63, 0.56], fc = [0.50, 0.38, 0.33];
      box(B.flat, P(s0, dy + dh / 2, 0.04), [dw, dh, 0.08], rot, wc, 2); box(B.flat, P(s0, dy + dh * 0.72, 0.07), [dw * 0.7, dh * 0.42, 0.05], rot, [wc[0] * 0.9, wc[1] * 0.88, wc[2] * 0.86], 2); box(B.flat, P(s0, dy + dh * 0.25, 0.07), [dw * 0.7, dh * 0.36, 0.05], rot, [wc[0] * 0.9, wc[1] * 0.88, wc[2] * 0.86], 2);
      box(B.flat, P(s0 - dw / 2, dy + dh / 2, 0.09), [0.22, dh + 0.2, 0.18], rot, fc, 2); box(B.flat, P(s0 + dw / 2, dy + dh / 2, 0.09), [0.22, dh + 0.2, 0.18], rot, fc, 2); box(B.flat, P(s0, dy + dh + 0.1, 0.09), [dw + 0.44, 0.24, 0.2], rot, fc, 2);
      box(B.flat, P(s0, dy + dh * 0.48, 0.11), [dw * 0.74, 0.14, 0.07], rot, fc, 2); box(B.flat, P(s0 - dw * 0.38, dy + dh * 0.32, 0.14), [0.1, 0.5, 0.12], rot, [0.05, 0.05, 0.05], 2); }
    if (o.balc) { const bl = o.balc, by = bl.y, bd = bl.depth || 1.4, s0 = bl.s0 == null ? -0.3 : bl.s0, s1 = bl.s1 == null ? len + 0.3 : bl.s1, L2 = s1 - s0, mid = (s0 + s1) / 2, wd = [0.24, 0.2, 0.18];
      box(bm, P(mid, by - 0.2, bd / 2), [L2, 0.4, bd], rot, cd, us);
      box(B.flat, P(mid, by + 1.0, bd - 0.06), [L2, 0.1, 0.12], rot, wd, 2); box(B.flat, P(mid, by + 0.18, bd - 0.06), [L2, 0.08, 0.1], rot, wd, 2);
      for (let x = s0 + 0.1; x <= s1; x += 0.5) box(B.flat, P(x, by + 0.6, bd - 0.06), [0.07, 0.8, 0.07], rot, wd, 2);
      for (let x = s0 + 0.3; x <= s1; x += 4.2) { box(B.flat, P(x, by - 0.36, bd * 0.5), [0.2, 0.26, bd], rot, wd, 2); } }
    if (o.balcEnd) { const bl = o.balcEnd, by = bl.y, bd = bl.depth || 1.4, s0 = bl.s0 || 0, s1 = bl.s1 || 5, L2 = s1 - s0, mid = -(s0 + s1) / 2, wd = [0.24, 0.2, 0.18], rot2 = rot + 1.5708;   // balcony on the lx = 0 end face, s0..s1 measured back from the front corner, with a small tiled roof
      box(bm, P(-bd / 2, by - 0.2, mid), [bd, 0.4, L2], rot, cd, us);
      box(B.flat, P(-bd + 0.06, by + 1.0, mid), [0.12, 0.1, L2], rot, wd, 2); box(B.flat, P(-bd + 0.06, by + 0.18, mid), [0.1, 0.08, L2], rot, wd, 2);
      for (let z = s0 + 0.1; z <= s1; z += 0.5) box(B.flat, P(-bd + 0.06, by + 0.6, -z), [0.07, 0.8, 0.07], rot, wd, 2);
      for (const z of [s0, s1]) { box(B.flat, P(-bd / 2, by + 1.0, -z), [bd, 0.1, 0.1], rot, wd, 2); box(B.flat, P(-bd + 0.08, by + 1.3, -z), [0.16, 2.6, 0.16], rot, wd, 2); }
      const ry = by + 2.6, nn = norm([-ex[0] * 0.5, 1, -ex[1] * 0.5]); quad(B.froof, P(-bd - 0.4, ry - 0.5, -s0 + 0.4), P(-bd - 0.4, ry - 0.5, -s1 - 0.4), P(0, ry + 0.45, -s1 - 0.4), P(0, ry + 0.45, -s0 + 0.4), nn, cr, 0, 0, Math.min(8.5, (L2 + 0.8) / 3), (bd + 0.4) / 2); }
  };
  // [M-BUILD-END]
  // ----------------------------------------------------------------
  // [M5-BUILD] main (round 5)
  const shM = { src: null, d: null };
  function shadeAtM(x, z) {   // baked shade-map value at a world point: 0 (shade) .. 1 (sun), -1 where unknown
    const m = SCENE.shadeMap; if (!m || !m.data) return -1;
    if (shM.src !== m) { shM.src = m; if (typeof m.data === 'string') { const bin = atob(m.data), d = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) d[i] = bin.charCodeAt(i); shM.d = d; } else shM.d = Uint8Array.from(m.data); }
    const ix = Math.round((x - m.x0) / m.cell), iz = Math.round((z - m.z0) / m.cell); if (ix < 0 || iz < 0 || ix >= m.nx || iz >= m.nz) return -1; const v = shM.d[iz * m.nx + ix]; return v ? (v - 1) / 254 : -1;
  }
  function shadeWoodM(B, x, z) { const sh = shadeAtM(x, z); return (sh >= 0 && sh < 0.3) ? Object.assign(Object.create(B), { logwood: B.logwoodS, logend: B.logendS }) : B; }
  function clsAtM(x, z) { const T = SCENE.terrain; if (!T || !T.cls) return -1; const ix = Math.max(0, Math.min(T.nx - 1, Math.round((x - T.x0) / T.cell))), iz = Math.max(0, Math.min(T.nz - 1, Math.round((z - T.z0) / T.cell))); return T.cls[iz * T.nx + ix]; }
  BUILD.signboard = function (B, o, R) {   // direction sign of the clip (f300-f340): square tilted wooden panel on ONE thick post, a blocky bright-green chevron over a pale glow disc
    const p = o.p, w = o.w || 0.95, hh = w * 0.5, hc = o.hc || 1.1, yaw = (o.rot || 0) * DEG, tl = (o.tilt || 0) * DEG, ct = Math.cos(tl), st = Math.sin(tl);
    const ex = [Math.cos(yaw), 0, -Math.sin(yaw)], nz = [Math.sin(yaw), 0, Math.cos(yaw)], C = [p[0], p[1] + hc, p[2]];   // panel right axis (viewer's right), facing normal, panel centre
    const asp = o.asp || 0.72, P = (u, v, d) => { u *= asp; const a = u * ct - v * st, b = u * st + v * ct; return [C[0] + ex[0] * a + nz[0] * d, C[1] + b, C[2] + ex[2] * a + nz[2] * d]; };   // panel is taller than wide (clip f324: 65 x 95 px)
    const wood = colOf(o.c || [166, 112, 58], 'planks'), rim = flatC(o.rc || [104, 70, 38]), pc = colOf(o.pc || [186, 146, 92], 'planks'), th = 0.04, nb = [-nz[0], 0, -nz[2]];
    const rq = (m, x0, y0, x1, y1, d, n, c) => quad(m, P(x0, y0, d), P(x1, y0, d), P(x1, y1, d), P(x0, y1, d), n, c, 0.1 + x0 / w, 0.1 + y0 / w, 0.1 + x1 / w, 0.1 + y1 / w);
    const pw = w * 0.115; for (const sg of [1, -1]) quad(B.planks, [p[0] - ex[0] * pw - nz[0] * (0.09 - 0.05 * sg), p[1] - 0.3, p[2] - ex[2] * pw - nz[2] * (0.09 - 0.05 * sg)], [p[0] + ex[0] * pw - nz[0] * (0.09 - 0.05 * sg), p[1] - 0.3, p[2] + ex[2] * pw - nz[2] * (0.09 - 0.05 * sg)], [p[0] + ex[0] * pw - nz[0] * (0.09 - 0.05 * sg), p[1] + hc + hh * 0.5, p[2] + ex[2] * pw - nz[2] * (0.09 - 0.05 * sg)], [p[0] - ex[0] * pw - nz[0] * (0.09 - 0.05 * sg), p[1] + hc + hh * 0.5, p[2] - ex[2] * pw - nz[2] * (0.09 - 0.05 * sg)], sg > 0 ? nz : nb, pc, 0, 0, 1.6, 0.3);
    for (const sx of [1, -1]) quad(B.planks, [p[0] + ex[0] * pw * sx - nz[0] * 0.04, p[1] - 0.3, p[2] + ex[2] * pw * sx - nz[2] * 0.04], [p[0] + ex[0] * pw * sx - nz[0] * 0.14, p[1] - 0.3, p[2] + ex[2] * pw * sx - nz[2] * 0.14], [p[0] + ex[0] * pw * sx - nz[0] * 0.14, p[1] + hc + hh * 0.5, p[2] + ex[2] * pw * sx - nz[2] * 0.14], [p[0] + ex[0] * pw * sx - nz[0] * 0.04, p[1] + hc + hh * 0.5, p[2] + ex[2] * pw * sx - nz[2] * 0.04], [ex[0] * sx, 0, ex[2] * sx], [pc[0] * 0.7, pc[1] * 0.7, pc[2] * 0.7], 0, 0, 0.15, 1.6);
    const hw = w / 2, r = w * 0.07, ring = [[-hw + r, -hh], [hw - r, -hh], [hw, -hh + r], [hw, hh - r], [hw - r, hh], [-hw + r, hh], [-hw, hh - r], [-hw, -hh + r]];
    for (const sg of [1, -1]) { const n = sg > 0 ? nz : nb, c0 = pushV(B.planks, P(0, 0, th * sg), n, wood, 0.5, 0.5), idx = ring.map(q => pushV(B.planks, P(q[0], q[1], th * sg), n, wood, 0.5 + q[0] / w * 0.8, 0.5 + q[1] / w * 0.8)); for (let i = 0; i < 8; i++) B.planks.i.push(c0, idx[i], idx[(i + 1) % 8]); }
    for (let i = 0; i < 8; i++) { const a = ring[i], b = ring[(i + 1) % 8]; quad(B.flat, P(a[0], a[1], -th), P(b[0], b[1], -th), P(b[0], b[1], th), P(a[0], a[1], th), [0, 1, 0], rim, 0, 0, 1, 1); }
    const fr = w * 0.045; rq(B.flat, -hw + r, hh - fr, hw - r, hh, th + 0.004, nz, rim); rq(B.flat, -hw + r, -hh, hw - r, -hh + fr, th + 0.004, nz, rim); rq(B.flat, -hw, -hh + r, -hw + fr, hh - r, th + 0.004, nz, rim); rq(B.flat, hw - fr, -hh + r, hw, hh - r, th + 0.004, nz, rim);   // dark frame
    const K = o.glow == null ? 1.5 : o.glow, g = [0.10 * K, 0.95 * K, 0.16 * K], gd = [0.60 * K * 0.9, 0.98 * K * 0.9, 0.36 * K * 0.9], dir = o.dir || 1, d = th + 0.01;   // over-bright vertex colours: the sign stays lit in shade and feeds the bloom
    { const c0 = pushV(B.flat, P(0.02 * w * dir, 0, d), nz, gd, 0.5, 0.5), nn = 14, rr = w * 0.27, id = []; for (let i = 0; i < nn; i++) { const a = i / nn * 6.2832; id.push(pushV(B.flat, P(0.02 * w * dir + Math.cos(a) * rr, Math.sin(a) * rr, d), nz, [gd[0] * 0.9, gd[1] * 0.95, gd[2] * 0.8], 0.5, 0.5)); } for (let i = 0; i < nn; i++) B.flat.i.push(c0, id[i], id[(i + 1) % nn]); }   // pale glow disc
    const bs = w * 0.145, n4 = 4; for (let k = 0; k < n4; k++) for (const sy of [1, -1]) { const x = (-0.30 * w + k * bs * 1.02) * dir, y = sy * (0.40 * w - k * bs * 0.80); rq(B.flat, x - bs * 0.62 * dir, y - bs * 0.62, x + bs * 0.62 * dir, y + bs * 0.62, d + 0.006, nz, g); }   // stair-step chevron '>' (tip at the viewer's right for dir = 1)
    rq(B.flat, (0.26 * w - bs * 0.5) * dir, -bs * 0.62, (0.26 * w + bs * 0.7) * dir, bs * 0.62, d + 0.006, nz, g);
  };
  BUILD.mrail = function (B, o, R) {   // thick log rail between two points with a DARK top and a lit flank (clip f262-f274: the rail the camera crosses reads as a blue-grey wedge with a brown left edge). o.darkEnd: the end at b is cut on a slant facing the ground with a notch in the top, so no log end faces the lens
    const a = o.a, e = o.b, r = o.r || 0.3, ya = (a[1] == null ? simH(a[0], a[2]) : a[1]) + (o.h || 1.0), yb = (e[1] == null ? simH(e[0], e[2]) : e[1]) + (o.h1 == null ? (o.h || 1.0) : o.h1), dx = e[0] - a[0], dz = e[2] - a[2], L = Math.hypot(dx, dz) || 1, tx = dx / L, tz = dz / L, sx = -tz, sz = tx;
    const top = colOf(o.top || [44, 54, 78], 'logwood'), side = colOf(o.side || [150, 108, 66], 'logwood'), seg = 12, n = Math.max(2, Math.round(L / 0.8)), fl = o.flat || 1;
    const pos = (k, j) => { const t = k / n, an = j / seg * 6.2832, c = Math.cos(an), s = Math.sin(an); const fk = o.darkEnd ? Math.max(0, (k - (n - 3)) / 3) : 0, ext = -(o.notch == null ? 0.5 : o.notch) * (1 - Math.abs(c)) * fk * fk * fk, yy = s * r * fl * (1 - fk) + r * fl * fk; return [a[0] + dx * t + tx * ext + sx * c * r, ya + (yb - ya) * t + yy, a[2] + dz * t + tz * ext + sz * c * r]; };   // darkEnd: over the last three rings the log flattens into a horizontal blade at the top height with a V notch and turns dark all round (the taper is flatter than the camera's line of sight, so from above only the dark top shows)
    let prev = null;
    for (let k = 0; k <= n; k++) { const ring = [], fk = o.darkEnd ? Math.max(0, (k - (n - 3)) / 3) : 0;
      for (let j = 0; j <= seg; j++) { const an = j / seg * 6.2832, c = Math.cos(an), s = Math.sin(an), w = Math.max(fk * (s < 0.3 ? 1 : 0.6), Math.max(0, Math.min(1, (s - 0.15) / 0.5)) * Math.max(0, Math.min(1, (0.62 - c * (o.litSide || 0)) / 0.3))), col = [side[0] + (top[0] - side[0]) * w, side[1] + (top[1] - side[1]) * w, side[2] + (top[2] - side[2]) * w]; ring.push(pushV(B.logwood, pos(k, j), [sx * c, s, sz * c], col, j / seg * 2, k / n * L / 1.6)); }
      if (prev) for (let j = 0; j < seg; j++) B.logwood.i.push(prev[j], prev[j + 1], ring[j + 1], prev[j], ring[j + 1], ring[j]);
      prev = ring; }
    { const c0 = pushV(B.logend, [a[0], ya, a[2]], [-tx, 0, -tz], [1, 1, 1], 0.5, 0.5), id = []; for (let j = 0; j <= seg; j++) { const an = j / seg * 6.2832; id.push(pushV(B.logend, pos(0, j), [-tx, 0, -tz], [1, 1, 1], 0.5 + Math.cos(an) * 0.5, 0.5 + Math.sin(an) * 0.5)); } for (let j = 0; j < seg; j++) B.logend.i.push(c0, id[j], id[j + 1]); }
    if (!o.darkEnd) { const dk = [1, 1, 1], bt = B.logend, nn = [tx, 0, tz], c0 = pushV(bt, [e[0], yb, e[2]], nn, dk, 0.5, 0.5), id = []; for (let j = 0; j <= seg; j++) { const an = j / seg * 6.2832; id.push(pushV(bt, pos(n, j), nn, dk, 0.5 + Math.cos(an) * 0.5, 0.5 + Math.sin(an) * 0.5)); } for (let j = 0; j < seg; j++) bt.i.push(c0, id[j], id[j + 1]); }
  };
  // [M5-BUILD-END]
  function vaoFrom(v, idx, stride4) {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, v instanceof Float32Array ? v : new Float32Array(v), gl.STATIC_DRAW);
    const st = stride4 ? 12 * 4 : 11 * 4; gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, st, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, st, 12); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, st, 24); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, stride4 ? 3 : 2, gl.FLOAT, false, st, 36);
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx instanceof Uint32Array ? idx : new Uint32Array(idx), gl.STATIC_DRAW); gl.bindVertexArray(null);
    return { vao, count: idx.length, vb, ib };
  }
  function freeMesh(m) { if (!m) return; gl.deleteVertexArray(m.vao); gl.deleteBuffer(m.vb); gl.deleteBuffer(m.ib); }
  function buildTerrain() {
    freeMesh(terrain); terrain = null; const T = SCENE.terrain; if (!T || !T.h) return;
    const nx = T.nx, nz = T.nz, v = new Float32Array(nx * nz * 12), H2 = (ix, iz) => T.h[Math.max(0, Math.min(nz - 1, iz)) * nx + Math.max(0, Math.min(nx - 1, ix))];
    for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
      const o = (iz * nx + ix) * 12, n = norm([H2(ix - 1, iz) - H2(ix + 1, iz), 2 * T.cell, H2(ix, iz - 1) - H2(ix, iz + 1)]), c = T.cls ? T.cls[iz * nx + ix] : 0;
      v[o] = T.x0 + ix * T.cell; v[o + 1] = T.h[iz * nx + ix]; v[o + 2] = T.z0 + iz * T.cell; v[o + 3] = n[0]; v[o + 4] = n[1]; v[o + 5] = n[2];
      const map = [0, 1, 2, 3, 4, 5][c] == null ? 0 : c; v[o + 6 + (map === 0 ? 0 : map === 1 ? 1 : map === 2 ? 2 : map === 3 ? 3 : map === 4 ? 4 : 5)] = 1;
    }
    const idx = new Uint32Array((nx - 1) * (nz - 1) * 6); let k = 0;
    for (let iz = 0; iz < nz - 1; iz++) for (let ix = 0; ix < nx - 1; ix++) { const a = iz * nx + ix, b2 = a + 1, c = a + nx, d = c + 1; idx[k++] = a; idx[k++] = c; idx[k++] = b2; idx[k++] = b2; idx[k++] = c; idx[k++] = d; }
    terrain = vaoFrom(v, idx, true);
  }
  const CHUNK = 48;
  function buildObjects() {
    for (const k in batches) for (const c of batches[k].chunks) freeMesh(c.mesh); batches = {}; const CH = {};
    const objs = SCENE.objects || [];
    const fix3 = (q, dy) => { if (!q) return q; if (q.length === 2) q = [q[0], null, q[1]]; if (q[1] == null) q = [q[0], simH(q[0], q[2]) + (dy || 0), q[2]]; return q; };
    for (let i = 0; i < objs.length; i++) {
      let o = objs[i]; if (!o || o.hide || !BUILD[o.t]) continue; o = Object.assign({}, o); if (o.p) o.p = fix3(o.p, o.dy); if (o.a) o.a = fix3(o.a, 0); if (o.b) o.b = fix3(o.b, 0);
      const q = o.p || o.a || [0, 0, 0], key = Math.floor(q[0] / CHUNK) + '|' + Math.floor(q[2] / CHUNK); let B = CH[key]; if (!B) { B = CH[key] = {}; for (const k in MATS) B[k] = newBatch(); }
      try { BUILD[o.t](B, o, rng(i * 7919 + 17)); } catch (e) { console.warn('object', i, o.t, e.message); }
    }
    const trapM = {};   // [main r5] diagnostic: the object vertex shader treats uv.x > 9 as a falling-leaf vertex; any other mesh with such a vertex is torn apart
    for (const key in CH) for (const k in CH[key]) { const b = CH[key][k]; if (!b.i.length) continue; if (k !== 'leaffall') for (let i = 9; i < b.v.length; i += 11) if (b.v[i] > 9) trapM[k] = (trapM[k] || 0) + 1;
      let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, z0 = 1e9, z1 = -1e9; for (let i = 0; i < b.v.length; i += 11) { const x = b.v[i], y = b.v[i + 1], z = b.v[i + 2]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z; }
      if (!batches[k]) batches[k] = { mat: MATS[k], tris: 0, chunks: [] };
      batches[k].chunks.push({ mesh: vaoFrom(b.v, b.i, false), c: [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], r: 0.5 * Math.hypot(x1 - x0, y1 - y0, z1 - z0) }); batches[k].tris += b.i.length / 3; }
    if (Object.keys(trapM).length) console.warn('uv.x > 9 outside leaffall (vertices): ' + JSON.stringify(trapM));
  }
  function buildItems() {
    for (const k in itemMesh) freeMesh(itemMesh[k]); itemMesh = {};
    aCans();   // [A r5] nitro cans: small rounded capsule + tall two-tone cylinder (was one stubby cylinder with a cone shoulder)
    let b;
    b = newBatch(); aBanana(b);   // [A] 3D peel (round 4); was two arcs on flat quads
    itemMesh.banana = vaoFrom(b.v, b.i, false);
  }
  function fallbackKart() {
    const b = newBatch(), bl = [0.16, 0.2, 0.85], pu = [0.5, 0.25, 0.75], dk = [0.08, 0.08, 0.1];
    box(b, [0, 0.3, 0], [0.7, 0.22, 1.5], 0, bl, 2); box(b, [0, 0.45, -0.25], [0.6, 0.25, 0.7], 0, bl, 2); box(b, [0, 0.62, -0.72], [1.15, 0.05, 0.3], 0, pu, 2); box(b, [0.5, 0.5, -0.72], [0.04, 0.28, 0.3], 0, pu, 2); box(b, [-0.5, 0.5, -0.72], [0.04, 0.28, 0.3], 0, pu, 2);
    box(b, [0, 0.28, 0.85], [0.95, 0.06, 0.25], 0, pu, 2); blob(b, [0, 0.82, -0.1], [0.2, 0.22, 0.2], 1, [0.95, 0.75, 0.6], 0, 1, 1, false); blob(b, [0, 0.98, -0.12], [0.22, 0.14, 0.22], 1, pu, 0, 1, 1, false); box(b, [0, 0.6, -0.1], [0.36, 0.3, 0.26], 0, [0.8, 0.3, 0.5], 2);
    box(b, [0.25, 0.33, -0.76], [0.14, 0.08, 0.02], 0, [1, 0.1, 0.1], 2); box(b, [-0.25, 0.33, -0.76], [0.14, 0.08, 0.02], 0, [1, 0.1, 0.1], 2); box(b, [0, 0.3, -0.765], [0.26, 0.1, 0.02], 0, [0.95, 0.95, 0.95], 2); box(b, [0, 0.22, 0], [0.9, 0.06, 1.2], 0, dk, 2);
    return { mesh: vaoFrom(b.v, b.i, false), wheels: [{ c: [0.47, 0.22, 0.55], r: 0.22, w: 0.2 }, { c: [-0.47, 0.22, 0.55], r: 0.22, w: 0.2 }, { c: [0.5, 0.24, -0.5], r: 0.24, w: 0.24 }, { c: [-0.5, 0.24, -0.5], r: 0.24, w: 0.24 }], ownWheels: true };
  }
  function buildKart() {
    kartMesh = null;
    try {
      if (window.KARTMODEL && window.KARTMODEL.build) {
        const k = window.KARTMODEL.build(), n = k.pos.length / 3, v = new Float32Array(n * 11);
        const KC = LOOK.kartCol || {}, hc = (KC.head || [176, 112, 192]).map(x => x / 255), bc = (KC.body || [58, 58, 176]).map(x => x / 255);
        const hs = KC.headScale == null ? 0.58 : KC.headScale, ws = KC.wingScale == null ? 0.575 : KC.wingScale, P = Float32Array.from(k.pos); let zc = 0, nz = 0;
        if (KC.remap !== 0) {   // shrink the driver's head/hat and narrow the rear wing to the clip's proportions (head ~26 px, wing narrower than the tyres)
          for (let i = 0; i < n; i++) if (P[i * 3 + 1] > 0.6 && Math.abs(P[i * 3]) < 0.4 && P[i * 3 + 2] > -0.6 && P[i * 3 + 2] < 0.25) { zc += P[i * 3 + 2]; nz++; } zc = nz ? zc / nz : -0.2;
          for (let i = 0; i < n; i++) { const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
            if (y > 0.4 && Math.abs(x) < 0.4 && z > -0.6 && z < 0.25) { const t = Math.max(0, Math.min(1, (y - 0.4) / 0.2)), sc = 1 + (hs - 1) * t * t * (3 - 2 * t); P[i * 3] = x * sc; P[i * 3 + 2] = zc + (z - zc) * sc; P[i * 3 + 1] = 0.4 + (y - 0.4) * (0.5 + 0.5 * hs); }
            else if (y > 0.52 && y < 0.74 && z < -0.25 && z > -0.98) P[i * 3] = x * ws; }
        }
        for (let i = 0; i < n; i++) {
          let r = k.col[i * 3], g = k.col[i * 3 + 1], b = k.col[i * 3 + 2], em = 0, al = 0; const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
          if (KC.remap !== 0 && mx > 0.25) {
            if (r > g * 1.15 && b > g * 1.15 && mx - mn > 0.12 && Math.abs(r - b) < 0.35 && k.pos[i * 3 + 1] > 0.3) { const f = 0.85 + 0.3 * ((r + b) / 2 - 0.5); r = hc[0] * f; g = hc[1] * f; b = hc[2] * f; em = KC.headEmis == null ? 0.8 : KC.headEmis; al = KC.headAlpha == null ? 0.88 : KC.headAlpha; }
            else if (b > r * 1.4 && b > g * 1.25) { const f = 0.7 + 0.5 * b; r = bc[0] * f; g = bc[1] * f; b = bc[2] * f; em = KC.bodyEmis == null ? 0.6 : KC.bodyEmis; al = KC.bodyAlpha == null ? 0.8 : KC.bodyAlpha; }
          }
          v.set([P[i * 3], P[i * 3 + 1], P[i * 3 + 2], k.nrm[i * 3], k.nrm[i * 3 + 1], k.nrm[i * 3 + 2], r, g, b, em, al], i * 11);
        }
        let bx = 0; for (let i = 0; i < n; i++) bx = Math.max(bx, Math.abs(k.pos[i * 3])); kartMesh = { mesh: vaoFrom(v, new Uint32Array(k.idx), false), wheels: k.wheels || [], ownWheels: !k.wheelsIncluded, real: true, bboxW: bx * 2 };
        if (k.wheelMesh) { const wm = k.wheelMesh, m = wm.pos.length / 3, w = new Float32Array(m * 11); for (let i = 0; i < m; i++) w.set([wm.pos[i * 3], wm.pos[i * 3 + 1], wm.pos[i * 3 + 2], wm.nrm[i * 3], wm.nrm[i * 3 + 1], wm.nrm[i * 3 + 2], wm.col[i * 3], wm.col[i * 3 + 1], wm.col[i * 3 + 2], 0.5, 0.5], i * 11); kartMesh.wheelMesh = vaoFrom(w, new Uint32Array(wm.idx), false); kartMesh.wheelUnit = wm.unit !== false; kartMesh.ownWheels = true; }
      }
    } catch (e) { console.warn('KARTMODEL failed', e); kartMesh = null; }
    if (!kartMesh) kartMesh = fallbackKart();
    { let wx = 0; for (const w of kartMesh.wheels) wx = Math.max(wx, Math.abs(w.c[0]) + (w.w || 0.2) / 2); kartMesh.modelW = (LOOK.kart.fitBBox ? Math.max(wx * 2, kartMesh.bboxW || 0) : wx * 2) || kartMesh.bboxW || 1.2; kartMesh.fit = LOOK.kart.width ? LOOK.kart.width / kartMesh.modelW : 1; }
    const b = newBatch(), ty = [0.07, 0.07, 0.08], hub = [0.75, 0.75, 0.8];   // unit wheel: axis x, radius 1, width 1
    const seg = 14; for (let s = 0; s < seg; s++) { const a0 = s / seg * 6.2832, a1 = (s + 1) / seg * 6.2832, c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1), cc = s % 2 ? ty : [0.11, 0.11, 0.12];
      quadN(b, [-0.5, c0, s0], [0.5, c0, s0], [0.5, c1, s1], [-0.5, c1, s1], [0, c0, s0], [0, c0, s0], [0, c1, s1], [0, c1, s1], cc, 0, 0, 1, 1);
      for (const sg of [1, -1]) { const i0 = pushV(b, [sg * 0.5, 0, 0], [sg, 0, 0], hub, 0.5, 0.5), i1 = pushV(b, [sg * 0.5, c0 * 0.6, s0 * 0.6], [sg, 0, 0], s % 2 ? hub : [0.5, 0.5, 0.55], 0.5, 0.5), i2 = pushV(b, [sg * 0.5, c1 * 0.6, s1 * 0.6], [sg, 0, 0], hub, 0.5, 0.5), i3 = pushV(b, [sg * 0.5, c0, s0], [sg, 0, 0], ty, 0.5, 0.5), i4 = pushV(b, [sg * 0.5, c1, s1], [sg, 0, 0], ty, 0.5, 0.5); b.i.push(i0, i1, i2, i1, i3, i4, i1, i4, i2); } }
    wheelMesh = vaoFrom(b.v, b.i, false);
  }
  const bake = { tex: null, on: 0, xf: [0, 0, 1, 1], half: [0, 0] };
  function buildBake() {
    const m = SCENE.shadeMap; bake.on = 0; if (!m || !m.data || !m.nx) return;
    let d; if (typeof m.data === 'string') { const bin = atob(m.data); d = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) d[i] = bin.charCodeAt(i); } else d = Uint8Array.from(m.data);
    const nx = m.nx, nz = m.nz; if (d.length < nx * nz) { console.warn('shadeMap size mismatch'); return; }
    let val = new Uint8Array(d);
    for (let pass = 0; pass < 3; pass++) { const nv = new Uint8Array(val); for (let z = 1; z < nz - 1; z++) for (let x = 1; x < nx - 1; x++) { const i = z * nx + x; if (val[i]) continue; let sum = 0, n = 0; const a = val[i - 1], b = val[i + 1], c = val[i - nx], e = val[i + nx]; if (a) { sum += a; n++; } if (b) { sum += b; n++; } if (c) { sum += c; n++; } if (e) { sum += e; n++; } if (n) nv[i] = Math.round(sum / n); } val = nv; }
    const out = new Uint8Array(nx * nz * 2); for (let i = 0; i < nx * nz; i++) { out[i * 2] = val[i] ? Math.round((val[i] - 1) * 255 / 254) : 255; out[i * 2 + 1] = d[i] ? 255 : 0; }
    if (!bake.tex) bake.tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, bake.tex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, nx, nz, 0, gl.RG, gl.UNSIGNED_BYTE, out); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    bake.xf = [m.x0, m.z0, 1 / (nx * m.cell), 1 / (nz * m.cell)]; bake.half = [0.5 / nx, 0.5 / nz]; bake.on = 1;
  }
  function rebuildWorld() {
    sim = window.KARTPHYS.create(SCENE, window.PHYS_OVERRIDE || {}); simH = sim.height;
    buildTerrain(); buildObjects(); buildItems(); buildBake();
    // minimap fallback from the road polyline
    mUni = null; const R = (SCENE.road && SCENE.road.pts) || [];
    if (R.length > 1) { let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9; for (const p of R) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); z0 = Math.min(z0, p[2]); z1 = Math.max(z1, p[2]); } const s = Math.max(x1 - x0, z1 - z0) || 1; mUni = { f: (x, z) => [0.5 - (x - (x0 + x1) / 2) / s * 0.9, 0.5 - (z - (z0 + z1) / 2) / s * 0.9] }; mUni.pts = R.map(p => mUni.f(p[0], p[2])); }
    hist.length = 0; tickNo = 0; partT = 0;
  }

  // ---------------------------------------------------------------- frame rendering
  let lastCam = null, lastKart = null, tickNo = 0, partT = 0; const hist = [], mProf = { tex: null, src: null };
  const pdyn = { vb: gl.createBuffer(), vao: gl.createVertexArray(), ib: gl.createBuffer(), cap: 0 };
  function sunDir() { const d = (LOOK.sun.dir || (SCENE.sky && SCENE.sky.sunDir) || [0.5, 0.35, 0.8]); return norm(d); }
  function skyVal(k, def) { const s = SCENE.sky || {}; const v = (LOOK.sky && LOOK.sky[k]) || s[k] || def; return v.map(x => x > 2 ? x / 255 : x); }
  function matGain(nm) {   // gain so that (texture mean) * (light on sunlit flat ground) = LOOK.targets[nm] (clip-measured sRGB), times LOOK.mat[nm]
    const m = (LOOK.mat && LOOK.mat[nm]) || [1, 1, 1], t = LOOK.targets && LOOK.targets[nm]; if (!t || !TEX[nm]) return m;
    const sd = sunDir(), d = Math.pow(Math.max(sd[1], 0), LOOK.sun.pow == null ? 0.45 : LOOK.sun.pow), si = LOOK.sun.intensity, ai = LOOK.ambient.intensity, mean = TEX[nm].mean, g = [0, 0, 0];
    for (let i = 0; i < 3; i++) { const L = LOOK.ambient.sky[i] * ai + LOOK.sun.col[i] * si * d; g[i] = Math.min(4, t[i] / 255 / Math.max(0.02, mean[i] * L)) * m[i]; }
    return g;
  }
  function setCommon(pr, eye, shadowMat, shCenter) {
    const u = pr.u, sd = sunDir(), si = LOOK.sun.intensity, sc = (SCENE.sky && SCENE.sky.sunCol ? SCENE.sky.sunCol.map(x => x > 2 ? x / 255 : x) : LOOK.sun.col);
    gl.uniform3fv(u.u_sunDir, sd); gl.uniform3f(u.u_sunCol, LOOK.sun.col[0] * si, LOOK.sun.col[1] * si, LOOK.sun.col[2] * si); gl.uniform3f(u.u_matAmb, 1, 1, 1);
    const ai = LOOK.ambient.intensity; gl.uniform3f(u.u_ambSky, LOOK.ambient.sky[0] * ai, LOOK.ambient.sky[1] * ai, LOOK.ambient.sky[2] * ai); gl.uniform3f(u.u_ambGnd, LOOK.ambient.ground[0] * ai, LOOK.ambient.ground[1] * ai, LOOK.ambient.ground[2] * ai);
    gl.uniform3fv(u.u_eye, eye); const fc = fogCol(); gl.uniform3fv(u.u_fogCol, fc); const st = LOOK.fog.sunTint, fs = LOOK.fog.sunCol; gl.uniform3f(u.u_fogSun, fc[0] + (fs[0] - fc[0]) * st, fc[1] + (fs[1] - fc[1]) * st, fc[2] + (fs[2] - fc[2]) * st);
    gl.uniform1f(u.u_fogDen, LOOK.fog.density != null ? LOOK.fog.density : ((SCENE.sky && SCENE.sky.fogDensity) || 0.004));
    gl.uniform1f(u.u_sunPow, pr === progObj ? (LOOK.sun.objPow == null ? 1.0 : LOOK.sun.objPow) : (LOOK.sun.pow == null ? 0.45 : LOOK.sun.pow)); gl.uniform1f(u.u_ambK, pr === progObj ? (LOOK.ambient.objBoost == null ? 1.35 : LOOK.ambient.objBoost) : 1); gl.uniform1f(u.u_sunK, pr === progObj ? (LOOK.sun.objK == null ? 0.62 : LOOK.sun.objK) : 1);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, bake.tex || TEX.white.tex); gl.uniform1i(u.u_bake, 6); gl.uniform1f(u.u_bakeOn, bake.on && LOOK.shadow.bake !== 0 ? 1 : 0); gl.uniform4fv(u.u_bakeXf, bake.xf); gl.uniform2fv(u.u_bakeHalf, bake.half); gl.uniform1f(u.u_bakeMode, pr === progObj ? 1 : 0); gl.uniform1f(u.u_bakeObj, LOOK.shadow.bakeObj == null ? 0.85 : LOOK.shadow.bakeObj); gl.uniform1f(u.u_flecks, LOOK.shadow.flecks == null ? 0.9 : LOOK.shadow.flecks); gl.uniform1f(u.u_bias, LOOK.shadow.bias); gl.uniform1f(u.u_shStr, LOOK.shadow.on ? LOOK.shadow.strength : 0); gl.uniform1f(u.u_shRange, LOOK.shadow.range); gl.uniform2f(u.u_shTexel, 1 / shSize, 1 / shSize);
    gl.uniformMatrix4fv(u.u_shadowMat, false, shadowMat); gl.uniform3fv(u.u_shCenter, shCenter);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, texShadow); gl.uniform1i(u.u_shadow, 7);
  }
  function fogCol() { const s = SCENE.sky || {}; const v = (LOOK.fog.col || s.fog || s.horizon || [0.72, 0.82, 0.92]).map(x => x > 2 ? x / 255 : x), hz = (LOOK.sky.haze || [173, 193, 224]).map(x => x > 2 ? x / 255 : x), k = LOOK.fog.hazeMix == null ? 0.5 : LOOK.fog.hazeMix; return [v[0] + (hz[0] - v[0]) * k, v[1] + (hz[1] - v[1]) * k, v[2] + (hz[2] - v[2]) * k]; }
  function kartMatrix(k) { const sc = (LOOK.kart.scale || 1) * (kartMesh.fit || 1) * aKartVis(k); return mul(mul(mul(mul(mT(k.x, k.y, k.z), mRY((k.yaw + (k.drift || 0) + (k.spinA || 0)) * DEG)), mRX(-(k.pitch || 0) * DEG)), mRZ((k.roll || 0) * DEG)), mS(sc, sc, sc)); }
  function drawDyn(pr, kart, tick, shadowPass, what) {
    const u = pr.u; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX.white.tex); gl.uniform1i(u.u_tex, 0); gl.uniform1f(u.u_alphaTest, 0);
    if (!shadowPass) { gl.uniform1f(u.u_fol, 0); gl.uniform1f(u.u_solidLeaf, 0); gl.uniform1f(u.u_emis, 0); gl.uniform3f(u.u_gain, 1, 1, 1); }
    if (kart && LOOK.kart.show && what !== 'items') {
      if (!shadowPass) gl.uniform1f(u.u_emis, LOOK.kart.emis == null ? 0.3 : LOOK.kart.emis);
      const M = kartMatrix(kart); gl.uniformMatrix4fv(u.u_model, false, M); if (!shadowPass) gl.uniform1f(u.u_kartMode, 1); gl.bindVertexArray(kartMesh.mesh.vao); gl.drawElements(gl.TRIANGLES, kartMesh.mesh.count, gl.UNSIGNED_INT, 0); if (!shadowPass) gl.uniform1f(u.u_kartMode, 0);
      if (kartMesh.ownWheels) for (let i = 0; i < kartMesh.wheels.length; i++) {
        const w = kartMesh.wheels[i], front = w.front != null ? !!w.front : w.c[2] > 0, wm = kartMesh.wheelMesh || wheelMesh;
        let m = mul(M, mT(w.c[0], w.c[1], w.c[2])); if (front) m = mul(m, mRY(-(kart.steer || 0) * 0.45)); m = mul(m, mRX(kart.wheelRot || 0)); m = mul(m, (kartMesh.wheelMesh && kartMesh.wheelUnit === false) ? m4() : mS(w.w || 0.2, w.r, w.r));
        gl.uniformMatrix4fv(u.u_model, false, m); gl.bindVertexArray(wm.vao); gl.drawElements(gl.TRIANGLES, wm.count, gl.UNSIGNED_INT, 0);
      }
    }
    if (what === 'kart') return;
    const its = SCENE.items || []; if (!shadowPass) gl.uniform1f(u.u_emis, 0.25); if (!shadowPass) gl.uniform1f(u.u_nearFade, LOOK.itemNearFade == null ? 2.0 : LOOK.itemNearFade);   // [M] items dissolve when the camera passes within ~1 m (no screen-filling banana)
    for (let i = 0; i < its.length; i++) {
      if (!aItemShown(i, tick)) continue; const ps = aItemPose(i, tick); if (!ps) continue; const ban = ps.ban;   // [A r5] collected cans linger; SCENE.itemVis draw overrides
      if (!shadowPass) { gl.uniform1f(u.u_emis, ban ? (LOOK.bananaEmis == null ? 0.55 : LOOK.bananaEmis) : (LOOK.canEmis == null ? 0.45 : LOOK.canEmis)); gl.uniform1f(u.u_nearFade, ban ? (LOOK.itemNearFade == null ? 2.0 : LOOK.itemNearFade) : (LOOK.canNearFade == null ? 0.5 : LOOK.canNearFade)); }   // [A] bananas stay bright yellow in shade; cans stay solid until ~0.5 m
      gl.uniformMatrix4fv(u.u_model, false, ps.m); gl.bindVertexArray(ps.mesh.vao); gl.drawElements(gl.TRIANGLES, ps.mesh.count, gl.UNSIGNED_INT, 0);
    }
    if (!shadowPass) gl.uniform1f(u.u_nearFade, 0);
    xDrawDyn(pr, tick, shadowPass);   // fork X: locomotive
  }
  let renderAllItems = false;
  let drawn = 0;
  function drawBatches(pr, shadowPass, cull) {
    const u = pr.u; gl.uniformMatrix4fv(u.u_model, false, m4());
    if (u.u_tickV) gl.uniform1f(u.u_tickV, tickNo);   // fork V: falling-leaf animation clock (sim tick)
    for (const k in batches) {
      const b = batches[k], m = b.mat; if (shadowPass && m.noShadow) continue; let bound = false;
      for (const ch of b.chunks) {
        if (cull && LOOK.cull !== 0) { const dx = ch.c[0] - cull.e[0], dy = ch.c[1] - cull.e[1], dz = ch.c[2] - cull.e[2];
          if (shadowPass) { if (Math.abs(dx * cull.lr[0] + dy * cull.lr[1] + dz * cull.lr[2]) > cull.R + ch.r || Math.abs(dx * cull.lu[0] + dy * cull.lu[1] + dz * cull.lu[2]) > cull.R + ch.r) continue; }
          else { const dist = Math.hypot(dx, dy, dz); if (dist > ch.r + 4) { if (dist - ch.r > cull.far) continue; const cs = (dx * cull.f[0] + dy * cull.f[1] + dz * cull.f[2]) / dist; if (Math.acos(Math.max(-1, Math.min(1, cs))) > cull.half + Math.asin(Math.min(1, ch.r / dist))) continue; } } }
        if (!bound) { bound = true; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX[m.tex].tex); gl.uniform1i(u.u_tex, 0); gl.uniform1f(u.u_alphaTest, m.alpha || 0);
          if (!shadowPass && AA.n > 1 && LOOK.a2c !== 0) { const cv = m.alpha ? 1 : 0; gl.uniform1f(u.u_a2c, cv); if (cv) gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE); else gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE); }   // [A r5]
          if (!shadowPass) { gl.uniform1f(u.u_nearFade, m.nfd != null ? m.nfd : (m.nf ? (LOOK.nearFade == null ? 5.0 : LOOK.nearFade) : 0)); gl.uniform1f(u.u_fol, m.fol || 0); gl.uniform1f(u.u_solidLeaf, m.solidLeaf || 0); gl.uniform1f(u.u_emis, m.emis || 0); const g = (LOOK.mat && LOOK.mat[k]) || [1, 1, 1]; gl.uniform3fv(u.u_gain, g); gl.uniform3fv(u.u_matAmb, (LOOK.matAmb && LOOK.matAmb[k]) || m.amb || [1, 1, 1]); gl.uniform2f(u.u_wall, m.wall || 0, m.wall ? Math.max(0.05, (TEX[m.tex].mean[0] + TEX[m.tex].mean[1] + TEX[m.tex].mean[2]) / 3) : 1); } }
        gl.bindVertexArray(ch.mesh.vao); gl.drawElements(gl.TRIANGLES, ch.mesh.count, gl.UNSIGNED_INT, 0); drawn += ch.mesh.count / 3;
      }
    }
    if (!shadowPass) { gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE); gl.uniform1f(u.u_a2c, 0); gl.uniform3f(u.u_matAmb, 1, 1, 1); if (u.u_wall) gl.uniform2f(u.u_wall, 0, 1); }   // [A r5]
  }
  // time the current drift-spark run has lasted at tick t -> 0..1 'hot' factor (clip: stars turn from yellow to orange after ~1.3 s)
  function sparkHot(t) { if (t < 1) t = 1; const Pp = LOOK.particles, at = Pp.hotAt == null ? 1.2 : Pp.hotAt; if (!sim || !sim.state || !sim.state.events) return 0; let f0 = -1; const ev = sim.state.events; for (let i = 0; i < ev.length; i++) { if (ev[i].type === 'sparks_on' && ev[i].f <= t) f0 = ev[i].f; else if (ev[i].f > t) break; } if (f0 < 0) return 0;
    const run = (t - f0) / 60 + (f0 <= 1 ? (Pp.firstSkidAge == null ? 1.5 : Pp.firstSkidAge) : 0); return Math.max(0, Math.min(1, (run - at) / 0.15)); }
  const XPART = [];   // fork X: extra soft-puff emitters, fn(tick, cam) -> [[pos, size, rgb, alpha], ...] drawn with normal alpha blending
  XPART.push(function (tick) {   // locomotive smoke: round white puffs left behind the funnel, rising and growing
    const T = SCENE && SCENE.train; if (!T) return null; const out = [], life = T.puffLife || 0.4, every = 1, sc = T.scale || 1;
    for (let e = tick - (tick % every); e > tick - life * 60; e -= every) { const tr = xTrain(e); if (!tr) continue; const age = (tick - e) / 60, k = age / life, hd = tr.yaw * DEG, j1 = h2(e, 3, 71), j2 = h2(e, 5, 73), j3 = h2(e, 7, 79);
      const pp = [tr.x + Math.sin(hd) * 3.1 * sc + (j1 - 0.5) * 0.5 * (0.3 + k), tr.y + 4.7 * sc + 1.8 * age + (j2 - 0.5) * 0.4, tr.z + Math.cos(hd) * 3.1 * sc + (j3 - 0.5) * 0.5 * (0.3 + k)], sz = (0.62 + 0.75 * k + 0.2 * j2) * sc, al = Math.min(1, 2.2 * (1 - k));
      out.push([pp, sz, [0.78, 0.78, 0.81], al * 0.85]); out.push([pp, sz * 0.62, [0.88, 0.88, 0.9], al]); }
    return out; });
  function particles(cam, B3, vp, kart, tick) {
    // deterministic: a pure function of the recent kart history (hist), so parallel workers agree
    const v = [], idx = []; let n = 0; const r = B3.r, uu = B3.u;
    const add = (p, s, c, a, tx) => { const u0 = tx * 0.5, u1 = u0 + 0.5; for (const q of [[-1, -1, u0, 1], [1, -1, u1, 1], [1, 1, u1, 0], [-1, 1, u0, 0]]) v.push(p[0] + (r[0] * q[0] + uu[0] * q[1]) * s, p[1] + (r[1] * q[0] + uu[1] * q[1]) * s, p[2] + (r[2] * q[0] + uu[2] * q[1]) * s, a, 0, 0, c[0], c[1], c[2], q[2], q[3]); idx.push(n, n + 1, n + 2, n, n + 2, n + 3); n += 4; };
    const sparks = [], flames = [], cores = [], streak = [], xparts = [], smokeA = []; for (const fn of XPART) { const a = fn(tick, cam); if (a) for (const e of a) xparts.push(e); }
    if (EXT.partV) EXT.partV(add, cam, kart, tick);   // [V-PARTHOOK]
    if (EXT.partF) EXT.partF(add, cam, kart, tick);   // [F-PARTHOOK]
    if (EXT.partA) EXT.partA(add, cam, kart, tick);   // [A-PARTHOOK]
    for (let j = 0; j < hist.length; j++) {
      const hh = hist[j], age = (tick - hh.t) / 60; if (age < 0 || age > 1.0) continue;
      const yw = hh.yaw * DEG, fx = Math.sin(yw), fz = Math.cos(yw), lx = Math.cos(yw), lz = -Math.sin(yw);
      const kw = LOOK.kart.width || 1.0, life = LOOK.particles.sparkLife || 0.6;
      if (hh.spk && LOOK.particles.sparks && age < life) { const NS = LOOK.particles.sparkN || 6, hotK = sparkHot(hh.t), rampK = aSparkRamp(hh.t) * Math.max(0.12, Math.min(1, ((hh.v == null ? 60 : Math.abs(hh.v)) - 36) / 14)), carry = (LOOK.particles.sparkCarry == null ? 0.75 : LOOK.particles.sparkCarry), spread = (LOOK.particles.sparkSpread == null ? 3.2 : LOOK.particles.sparkSpread);
        for (const sg of [1, -1]) for (let q = 0; q < NS; q++) {   // thin 8-arm stars in two trails that start at the rear wheels, follow their path and scatter sideways with age; yellow, orange once the drift has lasted hotAt seconds
        const sd = sg * 16 + q, j1 = h2(hh.t, sd + 3, 11), j2 = h2(hh.t, sd + 5, 23), j3 = h2(hh.t, sd + 9, 31); if (h2(hh.t, sd + 13, 57) > (LOOK.particles.sparkRate || 1.0) * (0.45 + 0.55 * (hh.rate == null ? 1 : hh.rate)) * rampK) continue;
        const back = (1 - carry) * (age * 60 + q / NS) + j2 * 0.3, fi = (hist.length - 1) - (tick - hist[hist.length - 1].t) - back, i0 = Math.max(0, Math.min(hist.length - 1, Math.floor(fi))), i1 = Math.min(hist.length - 1, i0 + 1), ft = Math.max(0, Math.min(1, fi - i0)), a0 = hist[i0], a1 = hist[i1];
        const px = a0.x + (a1.x - a0.x) * ft, py = a0.y + (a1.y - a0.y) * ft, pz = a0.z + (a1.z - a0.z) * ft, yw2 = (a0.yaw + (a1.yaw - a0.yaw) * ft) * DEG, f2x = Math.sin(yw2), f2z = Math.cos(yw2), l2x = Math.cos(yw2), l2z = -Math.sin(yw2);
        const lat = sg * 0.40 * kw + (j1 - 0.5) * (0.10 + spread * age);
        const p = [px - f2x * 0.42 * kw + l2x * lat, py + 0.07 + 0.04 * j3 + age * 0.10, pz - f2z * 0.42 * kw + l2z * lat];
        const k = age / life, tw = 0.85 + 0.15 * Math.sin(tick * 0.9 + hh.t * 1.7 + q), c = [1.0, 0.90 - 0.48 * hotK, 0.32 - 0.24 * hotK];
        const sz = (LOOK.particles.sparkSize || 0.09) * (0.8 + 0.5 * j2) * (1 - 0.35 * k) * (1 + (LOOK.particles.sparkHotSize || 0) * hotK), al = (1 - k * k) * tw * (LOOK.particles.sparkAlpha == null ? 0.6 : LOOK.particles.sparkAlpha) * (0.45 + 0.55 * rampK) * (1 - (LOOK.particles.hotDim || 0) * hotK);
        sparks.push([p, sz, c, al]); if (hotK > 0.3) cores.push([p, sz * 0.34, [1.0, 0.82, 0.25], Math.min(1, al * 1.3) * (LOOK.particles.coreK == null ? 1 : LOOK.particles.coreK)]);
      } }
      if (hh.spk && LOOK.particles.smoke !== 0 && age < life) for (const sg of [1, 0, -1]) {   // [A] pale blue-white smoke along both spark trails (soft puffs under the stars)
        const j1 = h2(hh.t, sg + 60, 101), j2 = h2(hh.t, sg + 61, 103); const cS = (LOOK.particles.sparkCarry == null ? 0.75 : LOOK.particles.sparkCarry);
        const back = (1 - cS) * (age * 60) + j2 * 0.3, fi = (hist.length - 1) - (tick - hist[hist.length - 1].t) - back, i0 = Math.max(0, Math.min(hist.length - 1, Math.floor(fi))), i1 = Math.min(hist.length - 1, i0 + 1), ft = Math.max(0, Math.min(1, fi - i0)), a0 = hist[i0], a1 = hist[i1];
        const yw2 = (a0.yaw + (a1.yaw - a0.yaw) * ft) * DEG, lat = sg * 0.40 * kw + (j1 - 0.5) * 0.22, k = age / life;
        smokeA.push([[a0.x + (a1.x - a0.x) * ft - Math.sin(yw2) * 0.5 * kw + Math.cos(yw2) * lat, a0.y + (a1.y - a0.y) * ft + 0.10 + age * 0.45, a0.z + (a1.z - a0.z) * ft - Math.cos(yw2) * 0.5 * kw - Math.sin(yw2) * lat], 0.20 + 0.65 * k, [0.80, 0.87, 0.98], (LOOK.particles.smoke == null ? 0.11 : LOOK.particles.smoke) * (1 - k) * Math.min(1, k / 0.04) * aSparkRamp(hh.t)]);
      }
      if (hh.nitroOn && LOOK.particles.flame && age < 0.3 && (hh.t & 1) === 0) for (let q = 0; q < 2; q++) {
        const j1 = h2(hh.t, q, 41), j2 = h2(hh.t, q, 43), k = age / 0.3;
        const p = [hh.x - fx * (0.8 + age * 2.0) + lx * (j1 - 0.5) * 0.25, hh.y + 0.32 + (j2 - 0.5) * 0.15 + age * 0.4, hh.z - fz * (0.8 + age * 2.0) + lz * (j1 - 0.5) * 0.25];
        flames.push([p, 0.20 * (1 - k * 0.6), [0.55 + 0.45 * (1 - k), 0.75 + 0.25 * (1 - k), 1.0], (1 - k) * 0.45]);
      }
    }
    const dots = [];   // fine cyan-white sparkle trail while nitro is on (follows the kart's path)
    if (LOOK.particles.nitroDots !== 0) for (let j = 0; j < hist.length; j++) { const hh = hist[j], age = (tick - hh.t) / 60, life = 0.55; if (!hh.nitroOn || age < 0 || age > life) continue; const kw = LOOK.kart.width || 1.0;
      for (let q = 0; q < 3; q++) { const j1 = h2(hh.t, q, 81), j2 = h2(hh.t, q, 83), j3 = h2(hh.t, q, 87), back = 0.25 * (age * 60 + q * 0.33) + j2 * 0.4, fi = (hist.length - 1) - (tick - hist[hist.length - 1].t) - back, i0 = Math.max(0, Math.min(hist.length - 1, Math.floor(fi))), i1 = Math.min(hist.length - 1, i0 + 1), ft = Math.max(0, Math.min(1, fi - i0)), a0 = hist[i0], a1 = hist[i1];
        const yw2 = (a0.yaw + (a1.yaw - a0.yaw) * ft) * DEG, k = age / life; dots.push([[a0.x + (a1.x - a0.x) * ft - Math.sin(yw2) * 0.5 * kw + Math.cos(yw2) * (j1 - 0.5) * 0.8 * kw, a0.y + (a1.y - a0.y) * ft + 0.05 + 0.3 * j3 * (0.3 + k), a0.z + (a1.z - a0.z) * ft - Math.cos(yw2) * 0.5 * kw - Math.sin(yw2) * (j1 - 0.5) * 0.8 * kw], 0.018 + 0.022 * j2, [0.72, 0.92, 1.0], (1 - k) * 0.8]); } }
    if (LOOK.particles.nitroStreak !== 0) for (let j = 0; j < hist.length; j++) { const hh = hist[j], age = (tick - hh.t) / 60, life = LOOK.particles.nitroLife || 0.55; if (!hh.nitroOn || age < 0 || age > life) continue; const kw = LOOK.kart.width || 1.0;   // white-cyan nitro streak left behind the kart
      for (let q = 0; q < 3; q++) { const j1 = h2(hh.t, q, 91), j2 = h2(hh.t, q, 93), back = (LOOK.particles.nitroBack == null ? 0.5 : LOOK.particles.nitroBack) * (age * 60 + q * 0.33), fi = (hist.length - 1) - (tick - hist[hist.length - 1].t) - back, i0 = Math.max(0, Math.min(hist.length - 1, Math.floor(fi))), i1 = Math.min(hist.length - 1, i0 + 1), ft = Math.max(0, Math.min(1, fi - i0)), a0 = hist[i0], a1 = hist[i1];
        const yw2 = (a0.yaw + (a1.yaw - a0.yaw) * ft) * DEG, k = age / life; streak.push([[a0.x + (a1.x - a0.x) * ft - Math.sin(yw2) * 0.6 * kw + Math.cos(yw2) * (j1 - 0.5) * 0.45 * kw, a0.y + (a1.y - a0.y) * ft + 0.14 + 0.16 * j2, a0.z + (a1.z - a0.z) * ft - Math.cos(yw2) * 0.6 * kw - Math.sin(yw2) * (j1 - 0.5) * 0.45 * kw], 0.30 + 0.34 * k, [0.36, 0.80, 0.92], (1 - k) * (LOOK.particles.nitroStreak == null ? 0.36 : LOOK.particles.nitroStreak)]); if (LOOK.particles.nitroSmoke !== 0) smokeA.push([[a0.x + (a1.x - a0.x) * ft - Math.sin(yw2) * 0.75 * kw + Math.cos(yw2) * (j1 - 0.5) * 0.7 * kw, a0.y + (a1.y - a0.y) * ft + 0.16 + 0.2 * j2 + 0.3 * k, a0.z + (a1.z - a0.z) * ft - Math.cos(yw2) * 0.75 * kw - Math.sin(yw2) * (j1 - 0.5) * 0.7 * kw], 0.46 + 0.7 * k, [0.54, 0.85, 0.94], (1 - k) * (LOOK.particles.nitroSmoke == null ? 0.2 : LOOK.particles.nitroSmoke)]);   // [A] pale blue-white exhaust haze (alpha-blended)
      } }
    const drawSet = (arr, texName) => {
      if (!arr.length) return; v.length = 0; idx.length = 0; n = 0; for (const a of arr) add(a[0], a[1], a[2], a[3], 0);
      for (let i = 9; i < v.length; i += 11) { v[i] = v[i] > 0.25 ? 1 : 0; }
      gl.bindVertexArray(pdyn.vao); gl.bindBuffer(gl.ARRAY_BUFFER, pdyn.vb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
      for (let a = 0; a < 4; a++) gl.enableVertexAttribArray(a); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 44, 0); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 44, 12); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 44, 24); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 44, 36);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pdyn.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.DYNAMIC_DRAW);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX[texName].tex); gl.uniform1i(progPart.u.u_tex, 0); gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0);
    };
    const drawSetA = (arr, texName) => {   // far-to-near sorted soft puffs: pass 1 multiplies the background by (1 - a), pass 2 adds colour * a
      arr.sort((p, q) => { const dp = (p[0][0] - cam.x) ** 2 + (p[0][1] - cam.y) ** 2 + (p[0][2] - cam.z) ** 2, dq = (q[0][0] - cam.x) ** 2 + (q[0][1] - cam.y) ** 2 + (q[0][2] - cam.z) ** 2; return dq - dp; });
      gl.blendFunc(gl.ZERO, gl.ONE_MINUS_SRC_COLOR); drawSet(arr.map(e => [e[0], e[1], [1, 1, 1], e[3]]), texName); gl.blendFunc(gl.ONE, gl.ONE); drawSet(arr, texName); };
    if (!sparks.length && !flames.length && !dots.length && !streak.length && !xparts.length && !smokeA.length) return;
    gl.useProgram(progPart.p); gl.uniformMatrix4fv(progPart.u.u_vp, false, vp); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false);
    if (smokeA.length) { drawSetA(smokeA, 'blob'); gl.blendFunc(gl.ONE, gl.ONE); }   // [A] smoke first, stars on top
    drawSet(streak, 'blob'); if (LOOK.particles.sparkBlend) { drawSetA(sparks, LOOK.particles.sparkTex || 'starx'); gl.blendFunc(gl.ONE, gl.ONE); if (LOOK.particles.sparkAdd) drawSet(sparks.map(e => [e[0], e[1], e[2], e[3] * LOOK.particles.sparkAdd]), LOOK.particles.sparkTex || 'starx'); } else drawSet(sparks, LOOK.particles.sparkTex || 'starx');   // [A] sparkBlend: stars alpha-blended (opaque yellow on bright ground like the clip) instead of additive drawSet(cores, 'blob'); drawSet(dots, 'blob'); drawSet(flames, 'flame');
    if (xparts.length) drawSetA(xparts, 'blob');   // soft opaque-ish puffs (locomotive smoke)
    gl.depthMask(true); gl.disable(gl.BLEND); gl.bindVertexArray(null);
  }
  function render(cam, kart, tick, speed) {
    lastCam = cam; lastKart = kart; makeShadow();
    const B3 = camBasis(cam), eye = [cam.x, cam.y, cam.z], fov = cam.fov || LOOK.fovY, asp = W / H;
    const vp = mul(persp(fov, asp, LOOK.near, LOOK.far), viewFrom(eye, B3.r, B3.u, B3.f));
    // --- shadow pass
    const sd = sunDir(), R = LOOK.shadow.range, ctr = [eye[0] + B3.f[0] * R * 0.55, kart ? kart.y : eye[1] - 1.4, eye[2] + B3.f[2] * R * 0.55];
    const lr = norm(cross([0, 1, 0], sd)), lu = cross(sd, lr), tex = 2 * R / (shSize || 2048);
    const cx = Math.round((ctr[0] * lr[0] + ctr[1] * lr[1] + ctr[2] * lr[2]) / tex) * tex, cy = Math.round((ctr[0] * lu[0] + ctr[1] * lu[1] + ctr[2] * lu[2]) / tex) * tex, cz = ctr[0] * sd[0] + ctr[1] * sd[1] + ctr[2] * sd[2];
    const sc = [lr[0] * cx + lu[0] * cy + sd[0] * cz, lr[1] * cx + lu[1] * cy + sd[1] * cz, lr[2] * cx + lu[2] * cy + sd[2] * cz], le = [sc[0] + sd[0] * 200, sc[1] + sd[1] * 200, sc[2] + sd[2] * 200];
    const lvp = mul(ortho(-R, R, -R, R, 1, 400), viewFrom(le, lr, lu, [-sd[0], -sd[1], -sd[2]]));
    if (LOOK.shadow.on) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboShadow); gl.viewport(0, 0, shSize, shSize); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT); gl.disable(gl.CULL_FACE);
      gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(2.0, 4.0);
      gl.useProgram(progShadow.p); gl.uniformMatrix4fv(progShadow.u.u_vp, false, lvp); gl.uniformMatrix4fv(progShadow.u.u_model, false, m4()); gl.uniform1f(progShadow.u.u_alphaTest, 0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX.white.tex); gl.uniform1i(progShadow.u.u_tex, 0);
      if (terrain) { gl.bindVertexArray(terrain.vao); gl.drawElements(gl.TRIANGLES, terrain.count, gl.UNSIGNED_INT, 0); }
      drawBatches(progShadow, true, { e: sc, lr, lu, R }); drawDyn(progShadow, kart, tick, true, LOOK.kart.shadow === 0 ? 'items' : null); gl.disable(gl.POLYGON_OFFSET_FILL);
    }
    // --- scene pass
    if (aaWant() !== AA.want) makeTargets();
    const post = LOOK.post.on, msaa = post && AA.n > 1; gl.bindFramebuffer(gl.FRAMEBUFFER, post ? (msaa ? AA.fbo : fboScene) : null); gl.viewport(0, 0, W, H); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (terrain) {
      const pr = progTerrain, u = pr.u; gl.useProgram(pr.p); setCommon(pr, eye, lvp, sc); gl.uniformMatrix4fv(u.u_vp, false, vp);
      ['grass', 'dirt', 'litter', 'stone', 'planks', 'rock'].forEach((nm, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, TEX[nm].tex); gl.uniform1i(u['u_t' + i], i); gl.uniform3fv(u['u_g' + i], matGain(nm)); });
      gl.uniform1f(u.u_texScale, LOOK.terrain.texScale); gl.uniform1f(u.u_tintNoise, LOOK.terrain.tintNoise); gl.uniform1f(u.u_sharp, LOOK.terrain.sharp); gl.uniform1f(u.u_stoneDetail, LOOK.terrain.stoneDetail == null ? 0.35 : LOOK.terrain.stoneDetail); gl.uniform1f(u.u_detail, LOOK.terrain.detail == null ? 1.0 : LOOK.terrain.detail); gl.uniform1f(u.u_leafEm, LOOK.terrain.leafEm == null ? 0.2 : LOOK.terrain.leafEm); gl.uniform1f(u.u_floorK, LOOK.terrain.floorK == null ? 1.25 : LOOK.terrain.floorK);
      gl.bindVertexArray(terrain.vao); gl.drawElements(gl.TRIANGLES, terrain.count, gl.UNSIGNED_INT, 0);
    }
    gl.useProgram(progObj.p); setCommon(progObj, eye, lvp, sc); gl.uniformMatrix4fv(progObj.u.u_vp, false, vp);
    gl.uniform1f(progObj.u.u_alpha, 1); const ka = LOOK.kartAlpha == null ? 0.6 : LOOK.kartAlpha;
    drawn = 0; drawBatches(progObj, false, { e: eye, f: B3.f, half: Math.atan(Math.tan(fov * DEG / 2) * Math.hypot(1, asp)) + 0.06, far: LOOK.drawDist || 1500 }); GAME.drawn = drawn; drawDyn(progObj, kart, tick, false, ka < 0.999 ? 'items' : null);
    if (EXT.drawFar) EXT.drawFar(vp, eye, sd, tick, B3);   // [F-DRAW] far valley geometry + mist (fork F)
    // sky
    gl.depthFunc(gl.LEQUAL); gl.depthMask(false); gl.useProgram(progSky.p); const us = progSky.u;
    gl.uniform3fv(us.u_r, B3.r); gl.uniform3fv(us.u_u, B3.u); gl.uniform3fv(us.u_f, B3.f); const th = Math.tan(fov * DEG / 2); gl.uniform2f(us.u_tan, th * asp, th);
    gl.uniform3fv(us.u_sunDir, sd); const si = LOOK.sun.intensity; gl.uniform3f(us.u_sunCol, LOOK.sun.col[0] * si, LOOK.sun.col[1] * si, LOOK.sun.col[2] * si);
    gl.uniform3fv(us.u_zenith, skyVal('zenith', [0.16, 0.36, 0.78])); gl.uniform3fv(us.u_horizon, skyVal('horizon', [0.72, 0.84, 0.95])); gl.uniform3fv(us.u_fogCol, fogCol()); gl.uniform3fv(us.u_farGround, LOOK.sky.farGround);
    gl.uniform3fv(us.u_haze, (LOOK.sky.haze || [173, 193, 224]).map(x => x > 2 ? x / 255 : x)); gl.uniform1f(us.u_hazeK, LOOK.sky.hazeK == null ? 9 : LOOK.sky.hazeK);
    gl.uniform3fv(us.u_eyeP, eye);
    gl.uniform1f(us.u_pow, LOOK.sky.pow); gl.uniform1f(us.u_sunSize, LOOK.sky.sunSize); gl.uniform1f(us.u_glow, LOOK.sky.glow);
    let M = (SCENE.sky && SCENE.sky.mountains) || [{ az0: -180, az1: 180, elev: 7, col: [70, 95, 120], haze: 0.75 }, { az0: -180, az1: 180, elev: 4.5, col: [60, 90, 70], haze: 0.5 }, { az0: -180, az1: 180, elev: 2.5, col: [45, 80, 45], haze: 0.25 }];
    let prof = 0; if (LOOK.sky.mountains && M.length > 16) {
      if (mProf.src !== M) { const N = M.length, d = new Uint8Array(N * 4); for (const m of M) { const i = Math.max(0, Math.min(N - 1, Math.round(((((m.az0 + m.az1) / 2) % 360 + 360) % 360) / 360 * N - 0.5))), c = m.col || [90, 100, 70]; d[i * 4] = c[0]; d[i * 4 + 1] = c[1]; d[i * 4 + 2] = c[2]; d[i * 4 + 3] = Math.max(0, Math.min(255, Math.round((m.elev || 0) / 45 * 255))); }
        if (!mProf.tex) mProf.tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, mProf.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, N, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, d); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); mProf.src = M; }
      prof = 1; }
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, mProf.tex || TEX.white.tex); gl.uniform1i(us.u_profTex, 3); gl.uniform1f(us.u_prof, prof);
    if (!LOOK.sky.mountains) M = []; M = M.slice(0, 16); const mA = new Float32Array(64), mC = new Float32Array(48);
    M.forEach((m, i) => { let a0 = m.az0, a1 = m.az1; if (a1 < a0) a1 += 360; mA[i * 4] = (a0 + a1) / 2; mA[i * 4 + 1] = Math.min(180, (a1 - a0) / 2); mA[i * 4 + 2] = m.elev; mA[i * 4 + 3] = m.haze != null ? m.haze : 0.45; const c = m.col || [70, 100, 80]; mC[i * 3] = c[0] / 255; mC[i * 3 + 1] = c[1] / 255; mC[i * 3 + 2] = c[2] / 255; });
    gl.uniform1f(us.u_mN, M.length); gl.uniform4fv(us.u_mA, mA); gl.uniform3fv(us.u_mC, mC);
    gl.bindVertexArray(null); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.depthMask(true); gl.depthFunc(gl.LESS);
    if (kart && LOOK.kart.show) {   // soft dark blob under the kart + ground glows (skid orange, nitro white-cyan, zipper/boost red-orange)
      const kw = LOOK.kart.width || 1.0, yw = (kart.yaw + (kart.drift || 0)) * DEG, fx = Math.sin(yw), fz = Math.cos(yw), lx = Math.cos(yw), lz = -Math.sin(yw), G = LOOK.glow || {};
      const blobQ = (back, hx, hz, col, a, add) => { const vv = [], cx = kart.x - fx * back, cz = kart.z - fz * back;
        for (const q of [[-1, -1, 0, 1], [1, -1, 1, 1], [1, 1, 1, 0], [-1, 1, 0, 0]]) { const X = cx + lx * q[0] * hx + fx * q[1] * hz, Z = cz + lz * q[0] * hx + fz * q[1] * hz; vv.push(X, simH(X, Z) + 0.05, Z, a, 0, 0, col[0], col[1], col[2], q[2], q[3]); }
        gl.blendFunc(add ? gl.ONE : gl.ZERO, add ? gl.ONE : gl.ONE_MINUS_SRC_COLOR); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vv), gl.DYNAMIC_DRAW); gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_INT, 0); };
      gl.useProgram(progPart.p); gl.uniformMatrix4fv(progPart.u.u_vp, false, vp); gl.enable(gl.BLEND); gl.depthMask(false); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-2, -4);
      gl.bindVertexArray(pdyn.vao); gl.bindBuffer(gl.ARRAY_BUFFER, pdyn.vb); for (let q = 0; q < 4; q++) gl.enableVertexAttribArray(q);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 44, 0); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 44, 12); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 44, 24); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 44, 36);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pdyn.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array([0, 1, 2, 0, 2, 3]), gl.DYNAMIC_DRAW);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, TEX.blob.tex); gl.uniform1i(progPart.u.u_tex, 0);
      if (LOOK.kart.blob !== 0) blobQ(0, 0.8 * kw, 1.15 * kw, [1, 1, 1], LOOK.kart.blob == null ? 0.7 : LOOK.kart.blob, false);
      const fl = 0.85 + 0.15 * Math.sin(tick * 1.7);
      if ((kart.sparks != null ? kart.sparks : kart.skid) && G.skid !== 0) { const k = Math.min(1, (kart.skidTime || 0) / 0.5) * (G.skid == null ? 0.55 : G.skid) * fl, hot = sparkHot(tick); blobQ(0.75 * kw, 0.95 * kw, 1.3 * kw + 0.6 * hot * kw, [1.0, 0.5 - 0.22 * hot, 0.1 - 0.05 * hot], k * (1 + (G.skidHot == null ? 1.2 : G.skidHot) * hot), true); }
      if (kart.nitroOn && G.nitro !== 0) { const k = (G.nitro == null ? 0.8 : G.nitro) * fl; blobQ(0.8 * kw, 1.0 * kw, 1.5 * kw, [0.30, 0.72, 1.0], k * 0.6, true); blobQ(0.55 * kw, 0.42 * kw, 0.65 * kw, [0.65, 0.9, 1.0], k * 0.4, true); }
      if (kart.zip && G.zip !== 0) { const k = (G.zip == null ? 0.9 : G.zip) * fl; blobQ(1.0 * kw, 1.0 * kw, 1.9 * kw, [1.0, 0.26, 0.04], k, true); blobQ(0.55 * kw, 0.7 * kw, 1.0 * kw, [1.0, 0.55, 0.15], k * 0.6, true); }
      gl.disable(gl.POLYGON_OFFSET_FILL); gl.depthMask(true); gl.disable(gl.BLEND); gl.bindVertexArray(null);
    }
    aItemShadows(vp, eye, tick);   // [A r5]
    if (ka < 0.999 && kart && LOOK.kart.show) {   // translucent 'ghost' kart: depth pre-pass, then one blended layer
      gl.useProgram(progObj.p); gl.colorMask(false, false, false, false); drawDyn(progObj, kart, tick, false, 'kart');
      gl.colorMask(true, true, true, true); gl.depthFunc(gl.EQUAL); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.uniform1f(progObj.u.u_alpha, ka);
      drawDyn(progObj, kart, tick, false, 'kart'); gl.uniform1f(progObj.u.u_alpha, 1); gl.disable(gl.BLEND); gl.depthFunc(gl.LESS);
    }
    particles(cam, B3, vp, kart, tick);
    if (!post) return;
    if (msaa) { gl.bindFramebuffer(gl.READ_FRAMEBUFFER, AA.fbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fboScene); gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT, gl.NEAREST); }   // [A r5] resolve colour + depth
    // --- post
    gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(null); const w4 = Math.max(1, W >> 2), h4 = Math.max(1, H >> 2);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboB); gl.viewport(0, 0, w4, h4); gl.useProgram(progBright.p); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texScene); gl.uniform1i(progBright.u.u_tex, 0); gl.uniform2f(progBright.u.u_px, 1 / W, 1 / H); gl.uniform1f(progBright.u.u_thr, LOOK.post.bloomThreshold); gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.useProgram(progBlur.p); gl.uniform1i(progBlur.u.u_tex, 0);
    for (let it = 0; it < 2; it++) { gl.bindFramebuffer(gl.FRAMEBUFFER, fboC); gl.bindTexture(gl.TEXTURE_2D, texB); gl.uniform2f(progBlur.u.u_dir, (1 + it) / w4, 0); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindFramebuffer(gl.FRAMEBUFFER, fboB); gl.bindTexture(gl.TEXTURE_2D, texC); gl.uniform2f(progBlur.u.u_dir, 0, (1 + it) / h4); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H); gl.useProgram(progPost.p); const up = progPost.u, P = LOOK.post;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texScene); gl.uniform1i(up.u_scene, 0); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texB); gl.uniform1i(up.u_bloom, 1); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texDepth); gl.uniform1i(up.u_depth, 2);
    const sv = [sd[0] * B3.r[0] + sd[1] * B3.r[1] + sd[2] * B3.r[2], sd[0] * B3.u[0] + sd[1] * B3.u[1] + sd[2] * B3.u[2], sd[0] * B3.f[0] + sd[1] * B3.f[1] + sd[2] * B3.f[2]];
    const on = sv[2] > 0.05, sx = 0.5 + 0.5 * sv[0] / sv[2] / (th * asp), sy = 0.5 + 0.5 * sv[1] / sv[2] / th;
    gl.uniform1f(up.u_sunOn, on && sx > -0.3 && sx < 1.3 && sy > -0.3 && sy < 1.3 ? 1 : 0); gl.uniform2f(up.u_sunUV, sx, sy); gl.uniform3f(up.u_sunCol, LOOK.sun.col[0], LOOK.sun.col[1], LOOK.sun.col[2]);
    gl.uniform1f(up.u_bloomStr, P.bloom); gl.uniform1f(up.u_glare, P.glare); { const Fl = LOOK.flare || {}; gl.uniform4f(up.u_flare, Fl.core == null ? 1 : Fl.core, Fl.halo == null ? 0.46 : Fl.halo, Fl.rim == null ? 0.06 : Fl.rim, 0); gl.uniform2f(up.u_flare2, Fl.haloR == null ? 0.17 : Fl.haloR, Fl.ellip == null ? 1.6 : Fl.ellip); } const zipK = (sim && sim.state.zip > 0 && tick === sim.state.frame) ? Math.min(1, sim.state.zip / 0.25) : (kart && kart.zip ? 1 : 0);
    gl.uniform1f(up.u_mb, P.motionBlur * Math.min(1.5, Math.abs(speed || 0) / (LOOK.post.mbSpeed || 65)) * (1 + 0.5 * zipK)); gl.uniform1f(up.u_lines, zipK * (P.speedLines == null ? 0.12 : P.speedLines)); gl.uniform1f(up.u_time, tick / 60); gl.uniform1f(up.u_vig, P.vignette); gl.uniform1f(up.u_exp, P.exposure); gl.uniform1f(up.u_con, P.contrast); gl.uniform1f(up.u_sat, P.saturation); gl.uniform3fv(up.u_tint, P.tint); gl.uniform1f(up.u_asp, asp);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // ---------------------------------------------------------------- HUD
  const hctx = hudc.getContext('2d'), octx = outc.getContext('2d');
  function hudState(over) {
    const s = sim.state, mm = SCENE.minimap || {}; let player = null;
    if (mm.xf) { const a = mm.xf; player = [a[0] * s.x + a[1] * s.z + a[2], a[3] * s.x + a[4] * s.z + a[5]]; } else if (mm.player && mm.player[tickNo - 1]) player = mm.player[tickNo - 1]; else if (mUni && !mm.pts) player = mUni.f(s.x, s.z);
    const st = { clock: s.clock, speed: s.speed, maxSpeed: sim.P.vmax * sim.P.nitroVmaxMul, nitro: s.nitro, rank: 1, lap: 1, laps: 1, minimap: Object.assign({}, mm, { pts: mm.pts || (mUni && mUni.pts) || [], player: undefined }), player, skid: s.skid, nitroOn: s.nitroOn, banner: banner, item: s.item === undefined ? null : s.item };
    if (s.speedFrac != null) st.speedFrac = s.speedFrac;
    const tr = SCENE.hudTrack; if (tr) for (const k in tr) { const v = tr[k][tickNo - 1]; if (v !== undefined) st[k] = v; }
    if (over && over.speedFrac == null && over.speed != null) delete st.speedFrac;
    return Object.assign(st, over || {});
  }
  let banner = null;
  function fallbackHud(c, s, w, h) {
    const k = h / 1080; c.lineJoin = 'round';
    const pts = s.minimap.pts; if (pts && pts.length > 1) { const x0 = 0.012 * w, y0 = 0.655 * h, sw = 0.21 * w, sh = 0.32 * h; c.strokeStyle = 'rgba(255,255,255,0.9)'; c.lineWidth = 2.2 * k; c.beginPath(); pts.forEach((p, i) => { const x = x0 + p[0] * sw, y = y0 + p[1] * sh; if (i) c.lineTo(x, y); else c.moveTo(x, y); }); c.stroke(); if (s.player) { c.fillStyle = '#f7b6e6'; c.strokeStyle = '#fff'; c.beginPath(); c.arc(x0 + s.player[0] * sw, y0 + s.player[1] * sh, 6 * k, 0, 6.3); c.fill(); c.stroke(); } }
    const cx = w - 150 * k, cy = h - 150 * k, r0 = 78 * k, r1 = 128 * k, f = Math.max(0, Math.min(1, s.speed / (s.maxSpeed || 28))), a0 = Math.PI * 0.72, a1 = -Math.PI * 0.35, N = 12;
    for (let i = 0; i < N; i++) { const t0 = i / N, t1 = (i + 0.92) / N, b0 = a0 + (a1 - a0 + (a1 < a0 ? 0 : 0)) * 0, A0 = a0 - t0 * (a0 - a1 + 0) * 1.0 - 0, A1 = a0 - t1 * (a0 - a1); const on = t0 < f; c.fillStyle = on ? `rgb(255,${Math.round(225 - 190 * t0)},${Math.round(20 - 10 * t0)})` : 'rgba(60,40,30,0.35)'; c.beginPath(); c.arc(cx, cy, r1, -A0, -A1, false); c.arc(cx, cy, r0, -A1, -A0, true); c.closePath(); c.fill(); }
    c.fillStyle = '#fff'; c.font = `bold ${64 * k}px sans-serif`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.lineWidth = 6 * k; c.strokeStyle = 'rgba(0,0,0,0.6)'; c.strokeText(String(s.rank), cx + 28 * k, cy + 2 * k); c.fillText(String(s.rank), cx + 28 * k, cy + 2 * k);
    if (s.nitro > 0.01) { c.fillStyle = '#2a8cff'; c.fillRect(cx - 10 * k, cy + 96 * k, 60 * k * s.nitro, 20 * k); }
    const t = Math.max(0, s.clock), mi = Math.floor(t / 60), se = Math.floor(t % 60), ms = Math.floor((t * 1000) % 1000); const txt = `${String(mi).padStart(2, '0')}:${String(se).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
    c.font = `bold ${40 * k}px monospace`; c.textAlign = 'right'; c.lineWidth = 6 * k; c.strokeStyle = 'rgba(0,0,0,0.75)'; c.strokeText(txt, w - 24 * k, 48 * k); c.fillStyle = '#fff'; c.fillText(txt, w - 24 * k, 48 * k);
    c.font = `bold ${34 * k}px monospace`; c.strokeText(`${s.lap} ${s.laps}`, w - 70 * k, 152 * k); c.fillText(`${s.lap} ${s.laps}`, w - 70 * k, 152 * k);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { c.fillStyle = (i + j) % 2 ? '#111' : '#fff'; c.fillRect(w - 56 * k + i * 10 * k, 134 * k + j * 10 * k, 10 * k, 10 * k); }
  }
  function drawHud(over) {
    hctx.clearRect(0, 0, W, H); if (!LOOK.hud.show) return; const s = hudState(over);
    try { if (window.HUD && window.HUD.draw) window.HUD.draw(hctx, s, W, H); else fallbackHud(hctx, s, W, H); } catch (e) { console.warn('HUD.draw failed', e); hctx.setTransform(1, 0, 0, 1, 0, 0); fallbackHud(hctx, s, W, H); }
    if (s.banner) { const k = H / 1080; hctx.font = `bold ${72 * k}px sans-serif`; hctx.textAlign = 'center'; hctx.textBaseline = 'middle'; hctx.lineWidth = 8 * k; hctx.strokeStyle = 'rgba(0,0,0,0.7)'; hctx.strokeText(s.banner, W / 2, H * 0.4); hctx.fillStyle = '#ffd21e'; hctx.fillText(s.banner, W / 2, H * 0.4); }
  }

  // ---------------------------------------------------------------- game API
  function kartFromSim() { const s = sim.state; return { nitroOn: s.nitroOn, zip: s.zip > 0, boost: s.boost > 0, skid: s.skid, sparks: s.sparks != null ? s.sparks : s.skid, skidTime: s.skidTime, speed: s.speed, x: s.x, y: s.y, z: s.z, yaw: s.yaw, pitch: s.pitch, roll: s.roll, steer: s.steer, drift: s.drift, wheelRot: s.wheelRot, spinA: s.spin > 0 ? (1 - s.spin / sim.P.bananaTime) * 720 : 0 }; }
  function pushHist() { const s = sim.state; if (!hist.length && tickNo === 1) aPreSeed(s); hist.push({ t: tickNo, x: s.x, y: s.y, z: s.z, yaw: s.yaw + (s.drift || 0), skid: s.skid ? 1 : 0, amt: s.skidAmt == null ? 1 : s.skidAmt, skidTime: s.skidTime, nitroOn: s.nitroOn ? 1 : 0, zip: s.zip > 0 ? 1 : 0, v: s.speed, spk: s.sparks != null ? (s.sparks ? 1 : 0) : (s.skid ? 1 : 0), rate: s.sparks != null ? Math.min(1, Math.abs(s.drift || 0) / 39) : (s.skidAmt == null ? 1 : s.skidAmt) }); if (hist.length > 70) hist.shift(); }
  function tick(inp) { sim.step(inp); tickNo = sim.state.frame; aTakenTick(); pushHist(); return sim.state; }
  function draw() { const c = sim.camera(); render(c, kartFromSim(), tickNo, sim.state.speed); drawHud(); }
  function step(inp) { tick(inp); draw(); return state(true); }
  function state(noEv) { const s = sim.pub(), c = sim.camera(); const o = Object.assign({}, s, { cam: c }); for (const k in o) if (typeof o[k] === 'number') o[k] = +o[k].toFixed(5); for (const k in o.cam) o.cam[k] = +o.cam[k].toFixed(5); if (!noEv) o.events = sim.state.events.slice(); return o; }
  function reset(start) { sim.reset(start); hist.length = 0; tickNo = 0; banner = null; aTaken = []; }
  function renderPose(p) {
    const k = p.kart || null, t = p.tick || 0; hist.length = 0; if (k && k.y == null) k.y = simH(k.x, k.z);
    if (k && (k.skid || k.sparks || k.nitroOn || k.zip)) { const sp = (k.speed || 20) / 60, yw = k.yaw * DEG; for (let j = 60; j >= 0; j--) hist.push({ t: t - j, x: k.x - Math.sin(yw) * sp * j, y: k.y, z: k.z - Math.cos(yw) * sp * j, yaw: k.yaw, skid: k.skid ? 1 : 0, amt: k.skidAmt == null ? 1 : k.skidAmt, skidTime: k.skidTime || 1, nitroOn: k.nitroOn ? 1 : 0, zip: k.zip ? 1 : 0, v: sp * 60, spk: (k.sparks != null ? k.sparks : k.skid) ? 1 : 0, rate: k.rate == null ? (k.skidAmt == null ? 1 : k.skidAmt) : k.rate }); }
    renderAllItems = !!p.allItems; tickNo = t; if (k && k.y == null) k.y = simH(k.x, k.z);
    render(p.cam, k, t, p.speed != null ? p.speed : (k && k.speed) || 0); renderAllItems = false;
    hctx.clearRect(0, 0, W, H); if (p.hud !== false && LOOK.hud.show) { const hs = Object.assign({ clock: ((SCENE.start && SCENE.start.clock) || 0) + t / 60, speed: (k && k.speed) || 0 }, p.hud || {}); if (k) { sim.state.x = k.x; sim.state.z = k.z; } drawHud(hs); }
  }
  function capture(q) { octx.drawImage(glc, 0, 0); octx.drawImage(hudc, 0, 0); return outc.toDataURL('image/jpeg', q || 0.92); }
  function setLook(o) { merge(LOOK, o || {}); if (o && (o.objGain != null)) buildObjects(); }
  function setPhys(o) { window.PHYS_OVERRIDE = Object.assign(window.PHYS_OVERRIDE || {}, o || {}); Object.assign(sim.P, o || {}); }
  function setScene(o) { SCENE = o; window.SCENE = o; rebuildWorld(); }
  function profile(n) { const px = new Uint8Array(4), t = []; const run = (lbl, f) => { const t0 = performance.now(); for (let i = 0; i < n; i++) { f(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); } t.push(lbl + ' ' + ((performance.now() - t0) / n).toFixed(0) + 'ms'); };
    const L = JSON.parse(JSON.stringify(LOOK)); run('full', draw); t.push('drawn ' + GAME.drawn); LOOK.post.on = 0; run('nopost', draw); LOOK.shadow.on = 0; run('noshadow', draw); const b = batches; batches = {}; run('noobjects', draw); batches = b; merge(LOOK, L); const t0 = performance.now(); for (let i = 0; i < n; i++) capture(0.92); t.push('capture ' + ((performance.now() - t0) / n).toFixed(0) + 'ms'); return t.join(' | '); }
  const GAME = window.GAME = { reset, step, tick, draw, state, renderPose, capture, setLook, setPhys, setScene, setSize, glInfo, profile, get sim() { return sim; }, get tris() { let n = terrain ? terrain.count / 3 : 0; for (const k in batches) n += batches[k].tris; return n; } };
  GAME.ready = new Promise((res, rej) => {
    try { setSize(W, H); TEXNAMES.forEach(makeTex); makeShadow(); buildKart(); rebuildWorld(); res(true); } catch (e) { console.error(e); rej(e); }
  });

  // ---------------------------------------------------------------- play mode
  if (!REPLAY) GAME.ready.then(() => {
    const keys = {}, ui = document.getElementById('ui'); if (ui) ui.style.display = 'block';
    addEventListener('keydown', e => { keys[e.code] = 1; if (e.code === 'KeyR') restart(); if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) e.preventDefault(); });
    addEventListener('keyup', e => { keys[e.code] = 0; });
    let steerCmd = 0, acc = 0, last = performance.now(), countdown = 0, finished = false, raceT = 0, ps = Q.get('scale') ? SCALE : Math.max(0.3, Math.min(1, innerWidth / 1920, innerHeight / 1080)), ft = 0, fn = 0;
    setSize(Math.round(1920 * ps), Math.round(1080 * ps));
    function fit() { const s = Math.min(innerWidth / W, innerHeight / H); for (const c of [glc, hudc]) { c.style.width = (W * s) + 'px'; c.style.height = (H * s) + 'px'; c.style.left = ((innerWidth - W * s) / 2) + 'px'; c.style.top = ((innerHeight - H * s) / 2) + 'px'; } }
    addEventListener('resize', fit); fit();
    function restart() { const st = Object.assign({}, SCENE.start || {}, { speed: 0, nitro: 0, clock: 0, steer: 0 }); reset(st); countdown = 3.2; finished = false; raceT = 0; banner = 'Ready?'; }
    restart();
    function frame(now) {
      const dtf = (now - last) / 1000; acc += Math.min(0.25, dtf); last = now; let n = 0;
      ft += dtf; if (++fn >= 20) { if (ft / fn > 0.05 && ps > 0.3 && !Q.get('scale')) { ps = Math.max(0.3, ps * 0.75); setSize(Math.round(1920 * ps), Math.round(1080 * ps)); fit(); } ft = 0; fn = 0; }
      while (acc >= 1 / 60 && n < 10) {
        acc -= 1 / 60; n++;
        if (countdown > 0) { countdown -= 1 / 60; banner = countdown > 2.1 ? 'Ready?' : countdown > 1.0 ? 'Set!' : countdown > 0 ? 'Go!' : null; if (countdown > 1.0) { sim.state.clock0 = -sim.state.frame / 60; continue; } }
        else if (!finished) banner = null;
        const sk = (keys.KeyV || keys.Space) ? 1 : 0, dir = ((keys.ArrowRight || keys.KeyD) ? 1 : 0) - ((keys.ArrowLeft || keys.KeyA) ? 1 : 0), tgt = dir * (sk ? 0.75 : (sim.P.keySteer || 0.34)); steerCmd += Math.max(-1 / 6 * 0.75, Math.min(1 / 6 * 0.75, tgt - steerCmd));
        const inp = finished ? { accel: 0, brake: 1 } : { steer: steerCmd, accel: (keys.ArrowUp || keys.KeyW) ? 1 : 0, brake: (keys.ArrowDown || keys.KeyS) ? 1 : 0, nitro: (keys.KeyN || keys.ShiftLeft || keys.ShiftRight) ? 1 : 0, skid: (keys.KeyV || keys.Space) ? 1 : 0, use: (keys.KeyE || keys.ControlLeft || keys.ControlRight) ? 1 : 0 };
        tick(inp); if (!finished) raceT = sim.state.clock;
        const R = (SCENE.road && SCENE.road.pts) || []; if (!finished && R.length > 2 && sim.state.progress >= R.length - 2.05) { finished = true; banner = 'Finished!  ' + raceT.toFixed(3) + ' s   (R = restart)'; }
      }
      const c = sim.camera(); render(c, kartFromSim(), tickNo, sim.state.speed); drawHud(finished ? { clock: raceT } : null);
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  });
})();
