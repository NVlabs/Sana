// kartmodel.js -- code-built low-poly kart + driver (fork H). No clip pixels; shapes/colours redrawn from what the clip shows:
// a low dark-blue kart with thin sideways wings (pink/white feather trailing edge), orange-red tail-light bars, pale plate,
// very fat dark tyres with white hubs, and a small mauve pear-shaped bird driver. In the clip it is the translucent ghost kart (alpha ~0.6).
// API: KARTMODEL.build() -> {pos,nrm,col:Float32Array, idx:Uint32Array, wheels:[{c:[x,y,z],r,w}], wheelMesh:{pos,nrm,col,idx}, size:[w,h,l]}
// Units metres. Kart faces +z, y up, origin on the ground under the centre. col = rgb 0..1 per vertex: sRGB display
// colours (use them like texture texels; no gamma decode). build().alpha = 0.6 = suggested kart opacity (ghost kart in the clip).
(function (root) {
  'use strict';
  function Mesh() { this.p = []; this.n = []; this.c = []; this.i = []; }
  Mesh.prototype.tri = function (a, b, c, col, na, nb, nc) { // flat normal unless given
    var ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    var nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    var base = this.p.length / 3, v = [a, b, c], ns = [na, nb, nc];
    for (var k = 0; k < 3; k++) { this.p.push(v[k][0], v[k][1], v[k][2]); var q = ns[k] || [nx, ny, nz]; this.n.push(q[0], q[1], q[2]); this.c.push(col[0], col[1], col[2]); }
    this.i.push(base, base + 1, base + 2);
  };
  Mesh.prototype.quad = function (a, b, c, d, col) { this.tri(a, b, c, col); this.tri(a, c, d, col); };
  function rotM(rx, ry, rz) { // degrees; R = Ry * Rx * Rz
    var d = Math.PI / 180, cx = Math.cos(rx * d), sx = Math.sin(rx * d), cy = Math.cos(ry * d), sy = Math.sin(ry * d), cz = Math.cos(rz * d), sz = Math.sin(rz * d);
    var Rz = [cz, -sz, 0, sz, cz, 0, 0, 0, 1], Rx = [1, 0, 0, 0, cx, -sx, 0, sx, cx], Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
    function mm(A, B) { var o = []; for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) o.push(A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c]); return o; }
    return mm(Ry, mm(Rx, Rz));
  }
  function xf(M, c, v) { return [c[0] + M[0] * v[0] + M[1] * v[1] + M[2] * v[2], c[1] + M[3] * v[0] + M[4] * v[1] + M[5] * v[2], c[2] + M[6] * v[0] + M[7] * v[1] + M[8] * v[2]]; }
  // generic 8-corner hexahedron: corners given as [x,y,z] in local space: bottom 4 (ccw seen from above: -x-z, +x-z, +x+z, -x+z) then top 4
  Mesh.prototype.hexa = function (c, P, col, rot, cols) {
    var M = rot ? rotM(rot[0], rot[1], rot[2]) : rotM(0, 0, 0); cols = cols || {};
    // keep outward winding for mirrored corner lists: det(q1-q0, q3-q0, q4-q0) must be negative
    var e1 = [P[1][0] - P[0][0], P[1][1] - P[0][1], P[1][2] - P[0][2]], e2 = [P[3][0] - P[0][0], P[3][1] - P[0][1], P[3][2] - P[0][2]], e3 = [P[4][0] - P[0][0], P[4][1] - P[0][1], P[4][2] - P[0][2]];
    var det = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1]) - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0]) + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
    if (det > 0) P = [P[1], P[0], P[3], P[2], P[5], P[4], P[7], P[6]];
    var q = P.map(function (v) { return xf(M, c, v); });
    this.quad(q[4], q[7], q[6], q[5], cols.top || col);       // top (+y)
    this.quad(q[0], q[1], q[2], q[3], cols.bottom || col);    // bottom
    this.quad(q[3], q[2], q[6], q[7], cols.front || col);     // +z
    this.quad(q[1], q[0], q[4], q[5], cols.back || col);      // -z
    this.quad(q[2], q[1], q[5], q[6], cols.right || col);     // +x
    this.quad(q[0], q[3], q[7], q[4], cols.left || col);      // -x
  };
  // box with optional taper: top scaled by tx,tz
  Mesh.prototype.box = function (c, s, col, rot, taper, cols) {
    var hx = s[0] / 2, hy = s[1] / 2, hz = s[2] / 2, tx = taper ? taper[0] : 1, tz = taper ? taper[1] : 1, oz = taper && taper[2] ? taper[2] : 0;
    this.hexa(c, [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz], [-hx * tx, hy, -hz * tz + oz], [hx * tx, hy, -hz * tz + oz], [hx * tx, hy, hz * tz + oz], [-hx * tx, hy, hz * tz + oz]], col, rot, cols);
  };
  Mesh.prototype.sphere = function (c, r, col, seg, sc, colFn) { // smooth normals; sc = [sx,sy,sz] scale
    seg = seg || 10; sc = sc || [1, 1, 1]; var rings = Math.max(4, (seg >> 1) + 1), self = this;
    function pt(i, j) { var th = Math.PI * j / rings, ph = 2 * Math.PI * i / seg, n = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)]; return { p: [c[0] + n[0] * r * sc[0], c[1] + n[1] * r * sc[1], c[2] + n[2] * r * sc[2]], n: n }; }
    for (var j = 0; j < rings; j++) for (var i = 0; i < seg; i++) {
      var a = pt(i, j), b = pt(i + 1, j), d = pt(i, j + 1), e = pt(i + 1, j + 1), cc = colFn ? colFn((a.n[0] + e.n[0]) / 2, (a.n[1] + e.n[1]) / 2, (a.n[2] + e.n[2]) / 2) : col;
      if (j > 0) self.tri(a.p, b.p, e.p, cc, a.n, b.n, e.n);
      if (j < rings - 1) self.tri(a.p, e.p, d.p, cc, a.n, e.n, d.n);
    }
  };
  Mesh.prototype.cylX = function (c, r, w, col, seg, capCol, hubR, hubCol) { // axis along x
    seg = seg || 14; var x0 = c[0] - w / 2, x1 = c[0] + w / 2;
    for (var i = 0; i < seg; i++) {
      var a0 = 2 * Math.PI * i / seg, a1 = 2 * Math.PI * (i + 1) / seg, y0 = Math.cos(a0), z0 = Math.sin(a0), y1 = Math.cos(a1), z1 = Math.sin(a1);
      var A = [x0, c[1] + r * y0, c[2] + r * z0], B = [x1, c[1] + r * y0, c[2] + r * z0], C = [x1, c[1] + r * y1, c[2] + r * z1], D = [x0, c[1] + r * y1, c[2] + r * z1];
      var tread = (i % 2) ? col : [col[0] * 1.35 + 0.01, col[1] * 1.35 + 0.01, col[2] * 1.35 + 0.01];
      this.tri(A, C, B, tread, [0, y0, z0], [0, y1, z1], [0, y0, z0]); this.tri(A, D, C, tread, [0, y0, z0], [0, y1, z1], [0, y1, z1]);
      // caps: tyre side wall ring + hub disc
      var hr = hubR || r * 0.55, hc = hubCol || capCol || col, cc = capCol || col;
      var Ah = [x0, c[1] + hr * y0, c[2] + hr * z0], Dh = [x0, c[1] + hr * y1, c[2] + hr * z1], Bh = [x1, c[1] + hr * y0, c[2] + hr * z0], Ch = [x1, c[1] + hr * y1, c[2] + hr * z1];
      this.tri(A, Ah, Dh, cc); this.tri(A, Dh, D, cc); this.tri([x0 - 0.02, c[1], c[2]], Dh, Ah, hc);
      this.tri(B, Ch, Bh, cc); this.tri(B, C, Ch, cc); this.tri([x1 + 0.02, c[1], c[2]], Bh, Ch, hc);
    }
  };
  Mesh.prototype.out = function () { return { pos: new Float32Array(this.p), nrm: new Float32Array(this.n), col: new Float32Array(this.c), idx: new Uint32Array(this.i) }; };

  // palette (albedo 0..1), measured by eye from 8K crops of the clip (dark royal-blue kart, mauve bird driver)
  var C = {
    body: [0.09, 0.13, 0.60], bodyLight: [0.19, 0.27, 0.80], bodyDark: [0.045, 0.06, 0.30], swirl: [0.30, 0.40, 0.92],
    wing: [0.11, 0.16, 0.68], wingLight: [0.22, 0.30, 0.84], featherP: [0.93, 0.42, 0.50], featherW: [0.95, 0.91, 0.95],
    black: [0.035, 0.035, 0.045], tyre: [0.10, 0.085, 0.075], tyreSide: [0.13, 0.11, 0.10], hub: [0.90, 0.90, 0.93], grey: [0.40, 0.40, 0.44], chrome: [0.62, 0.62, 0.66],
    light: [0.96, 0.27, 0.07], plate: [0.93, 0.82, 0.88], plateText: [0.46, 0.16, 0.52], seat: [0.14, 0.08, 0.10],
    bird: [0.64, 0.41, 0.69], birdLight: [0.76, 0.55, 0.80], birdDark: [0.46, 0.27, 0.53], beak: [0.98, 0.62, 0.10], eye: [0.98, 0.98, 0.98]
  };
  var WHEELS = [
    { c: [0.56, 0.24, 0.62], r: 0.24, w: 0.34, front: true }, { c: [-0.56, 0.24, 0.62], r: 0.24, w: 0.34, front: true },
    { c: [0.55, 0.27, -0.55], r: 0.27, w: 0.40, front: false }, { c: [-0.55, 0.27, -0.55], r: 0.27, w: 0.40, front: false }
  ];
  function build() {
    var m = new Mesh(), s, i;
    // floor pan + main body tub (dark royal blue, lighter top)
    m.box([0, 0.17, 0.02], [0.62, 0.10, 1.84], C.bodyDark);
    m.box([0, 0.35, -0.22], [0.66, 0.30, 1.08], C.body, null, [0.88, 0.94, 0], { top: C.bodyLight, back: C.bodyDark, bottom: C.bodyDark });
    // light swirl accents on the flanks and rear deck
    for (s = -1; s <= 1; s += 2) { m.box([s * 0.332, 0.36, -0.30], [0.012, 0.05, 0.50], C.swirl, [0, 0, s * -6]); m.box([s * 0.15, 0.503, -0.50], [0.10, 0.008, 0.30], C.swirl, [0, s * 20, 0]); }
    // nose: tapered wedge sloping down to the front + front bumper
    m.hexa([0, 0.22, 0.60], [[-0.30, 0, -0.30], [0.30, 0, -0.30], [0.19, 0, 0.36], [-0.19, 0, 0.36], [-0.28, 0.26, -0.30], [0.28, 0.26, -0.30], [0.15, 0.07, 0.36], [-0.15, 0.07, 0.36]], C.body, null, { top: C.bodyLight });
    m.box([0, 0.19, 0.99], [0.80, 0.05, 0.14], C.bodyLight);
    // axles
    m.box([0, 0.24, 0.62], [0.90, 0.05, 0.05], C.grey); m.box([0, 0.27, -0.55], [0.90, 0.06, 0.06], C.grey);
    // rear: black panel, wide orange-red light bars, pale-pink plate with purple lettering, exhaust stubs
    m.box([0, 0.33, -0.79], [0.70, 0.30, 0.06], C.black);
    for (s = -1; s <= 1; s += 2) {
      m.hexa([s * 0.245, 0.405, -0.825], [[-0.11, -0.035, -0.012], [0.11, -0.05, -0.012], [0.11, -0.05, 0.012], [-0.11, -0.035, 0.012], [-0.11, 0.04, -0.012], [0.11, 0.035, -0.012], [0.11, 0.035, 0.012], [-0.11, 0.04, 0.012]].map(function (v) { return [v[0] * s, v[1], v[2]]; }), C.light);
      m.cylX([s * 0.17, 0.21, -0.80], 0.05, 0.07, C.chrome, 8, C.grey, 0.03, C.black);
    }
    m.box([0, 0.275, -0.826], [0.30, 0.10, 0.012], C.plate);
    var letters = [-0.11, -0.065, -0.02, 0.025, 0.07, 0.11];
    for (i = 0; i < letters.length; i++) m.box([letters[i], 0.275 + (i % 2 ? 0.006 : -0.004), -0.834], [0.026, (i % 3 === 1) ? 0.062 : 0.044, 0.004], C.plateText);
    // rear deck behind the seat
    m.box([0, 0.52, -0.62], [0.52, 0.08, 0.30], C.bodyDark, null, null, { top: C.body });
    // wings: thin, nearly horizontal, stretched sideways past the wheels; blue top, pink/white striped feather trailing edge
    for (s = -1; s <= 1; s += 2) {
      var xs = [0.16, 0.44, 0.74, 1.04], ys = [0.60, 0.665, 0.675, 0.615], zf = [-0.28, -0.34, -0.42, -0.52], zb = [-0.64, -0.66, -0.68, -0.68], th = 0.035;
      for (i = 0; i < 3; i++) {
        m.hexa([0, 0, 0], [[s * xs[i], ys[i] - th, zb[i]], [s * xs[i + 1], ys[i + 1] - th, zb[i + 1]], [s * xs[i + 1], ys[i + 1] - th, zf[i + 1]], [s * xs[i], ys[i] - th, zf[i]],
          [s * xs[i], ys[i], zb[i]], [s * xs[i + 1], ys[i + 1], zb[i + 1]], [s * xs[i + 1], ys[i + 1], zf[i + 1]], [s * xs[i], ys[i], zf[i]]], C.wing, null, { top: i === 1 ? C.wingLight : C.wing, bottom: C.bodyDark });
      }
      var nf = 11;
      for (i = 0; i < nf; i++) { // feathers along the trailing edge
        var t0 = i / nf, t1 = (i + 0.86) / nf, x0 = 0.20 + t0 * 0.88, x1 = 0.20 + t1 * 0.88;
        var yy = function (x) { var k = 0; while (k < 2 && x > xs[k + 1]) k++; var u = (x - xs[k]) / (xs[k + 1] - xs[k]); return ys[k] + (ys[k + 1] - ys[k]) * u; };
        var zz = function (x) { var k = 0; while (k < 2 && x > xs[k + 1]) k++; var u = (x - xs[k]) / (xs[k + 1] - xs[k]); return zb[k] + (zb[k + 1] - zb[k]) * u; };
        var len = 0.13 - 0.05 * t0, fc = (i % 2) ? C.featherW : C.featherP, ya = yy(x0) + 0.004, yb = yy(x1) + 0.004, za = zz(x0), zc = zz(x1);
        m.hexa([0, 0, 0], [[s * x0, ya - 0.02, za - len], [s * x1, yb - 0.02, zc - len], [s * x1, yb - 0.02, zc + 0.02], [s * x0, ya - 0.02, za + 0.02],
          [s * x0, ya - 0.012, za - len], [s * x1, yb - 0.012, zc - len], [s * x1, yb, zc + 0.02], [s * x0, ya, za + 0.02]], fc);
      }
    }
    // seat back + steering column
    m.box([0, 0.56, -0.46], [0.44, 0.30, 0.07], C.seat, [-10, 0, 0]);
    m.box([0, 0.56, 0.22], [0.26, 0.03, 0.03], C.black); m.box([0, 0.50, 0.28], [0.04, 0.14, 0.04], C.grey, [35, 0, 0]);
    // driver: mauve pear-shaped bird (wide body, round head, small tuft), beak + eyes at the front
    m.sphere([0, 0.56, -0.20], 0.27, C.bird, 12, [1.0, 1.12, 0.95], function (nx, ny, nz) { return nz > 0.5 && ny < 0.4 ? C.birdLight : (ny < -0.45 ? C.birdDark : C.bird); });
    m.sphere([0, 0.88, -0.18], 0.205, C.bird, 12, [0.98, 1.02, 0.98], function (nx, ny, nz) { return ny > 0.75 ? C.birdDark : C.bird; });
    m.box([0, 1.09, -0.20], [0.05, 0.10, 0.13], C.birdDark, [-28, 0, 0], [0.4, 0.5, -0.03]);
    m.hexa([0, 0.86, 0.0], [[-0.07, -0.04, 0], [0.07, -0.04, 0], [0.02, -0.02, 0.15], [-0.02, -0.02, 0.15], [-0.07, 0.04, 0], [0.07, 0.04, 0], [0.02, 0.0, 0.15], [-0.02, 0.0, 0.15]], C.beak);
    for (s = -1; s <= 1; s += 2) {
      m.sphere([s * 0.085, 0.94, -0.005], 0.05, C.eye, 6); m.sphere([s * 0.09, 0.94, 0.035], 0.022, C.black, 5);
      m.box([s * 0.26, 0.58, -0.04], [0.08, 0.08, 0.30], C.birdDark, [-16, s * 14, 0]);
    }
    var o = m.out();
    // wheel mesh (unit instance): tyre along x, centred at origin, radius 1, width 1 -> engine scales by (w, r, r)
    var wm = new Mesh(); wm.cylX([0, 0, 0], 1, 1, C.tyre, 16, C.tyreSide, 0.50, C.hub);
    o.wheels = WHEELS.map(function (w) { return { c: w.c.slice(), r: w.r, w: w.w, front: w.front }; });
    o.wheelMesh = wm.out(); o.wheelMesh.unit = true;   // scale x by wheel.w, y/z by wheel.r; spin about x; front wheels steer about y
    o.size = [2.08, 1.15, 1.92];        // bounding size incl. wings [x,y,z]; tyre-to-tyre width 1.5
    o.alpha = 0.6;                      // the clip's kart is the benchmark's translucent ghost kart
    return o;
  }
  var cache = null, KARTMODEL = { build: function () { return cache || (cache = build()); }, colors: C };
  if (typeof module !== 'undefined' && module.exports) module.exports = KARTMODEL;
  root.KARTMODEL = KARTMODEL;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
