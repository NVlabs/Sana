// texgen.js -- procedural textures for the kart-racing rebuild (fork H).
// No clip pixels: only palettes / sizes measured from the clip, everything is drawn in code.
// API: TEXGEN[name]() -> {w,h,data:Uint8ClampedArray RGBA}; deterministic; results cached.
// names: dirt, litter, grass, stone, planks, rock, bark, conifer(a), leaves(a), wattle(a), roof,
//        plaster, timber, tallgrass(a), spark(a), flame(a), smoke(a)   ((a) = has alpha)
// Conventions: row 0 = top of the image. Opaque textures tile seamlessly in x and y.
//   conifer, leaves: tile in x and y (alpha cut-out, binary alpha, colour bleeds under the holes)
//   wattle: tiles in x only (posts at u=0 and u=0.5, ragged top, solid to the bottom row)
//   tallgrass: tiles in x only, blades rooted at the bottom row
//   spark, flame, smoke: single sprites with soft alpha (premultiply = no)
(function (root) {
  'use strict';
  // ---- palette (albedo, sRGB 0..255). Sunlit clip colours ~= albedo * 1.0, shadow ~= albedo * 0.35 (bluish)
  var PAL = {
    dirt: [166, 98, 38], dirtDark: [112, 62, 24], dirtLight: [206, 136, 60],
    litter: [96, 58, 28], leafO: [214, 120, 30], leafY: [226, 176, 48], leafR: [168, 62, 24],
    grass: [104, 142, 42], grassDark: [58, 100, 28], grassLight: [150, 178, 62],
    stone: [158, 148, 128], stoneDark: [96, 90, 82], stoneLight: [190, 180, 158],
    plank: [150, 104, 60], plankDark: [88, 58, 34], plankLight: [190, 146, 92],
    rock: [128, 128, 120], rockDark: [78, 80, 80], moss: [92, 124, 46],
    bark: [70, 50, 36], barkDark: [36, 26, 20],
    conifer: [44, 86, 60], coniferDark: [18, 46, 38], coniferLight: [78, 122, 78],
    wattle: [92, 60, 34], wattleDark: [48, 30, 18], wattleLight: [140, 98, 58],
    roof: [66, 54, 50], roofDark: [36, 30, 30], roofLight: [98, 82, 72],
    plaster: [226, 216, 196], beam: [70, 46, 30],
    timber: [74, 56, 44], timberDark: [38, 30, 26], timberLight: [112, 88, 66],
    tallgrass: [86, 150, 36], tallgrassDark: [40, 96, 24], tallgrassLight: [150, 196, 70]
  };
  function rng(seed) { var a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  function mul(a, k) { return [a[0] * k, a[1] * k, a[2] * k]; }
  function makeNoise(seed, P) {
    var r = rng(seed), g = new Float32Array(P * P), i; for (i = 0; i < P * P; i++) g[i] = r();
    return function (x, y) {
      var xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
      var x0 = ((xi % P) + P) % P, x1 = (x0 + 1) % P, y0 = ((yi % P) + P) % P, y1 = (y0 + 1) % P;
      return (g[y0 * P + x0] * (1 - fx) + g[y0 * P + x1] * fx) * (1 - fy) + (g[y1 * P + x0] * (1 - fx) + g[y1 * P + x1] * fx) * fy;
    };
  }
  // periodic fbm over the unit tile: u,v in 0..1 (wraps)
  function fbm(seed, base, oct) {
    var ns = [], o; for (o = 0; o < oct; o++) ns.push(makeNoise(seed + o * 101, base << o));
    return function (u, v) { var s = 0, amp = 1, tot = 0; for (var o = 0; o < oct; o++) { var f = base << o; s += amp * ns[o](u * f, v * f); tot += amp; amp *= 0.5; } return s / tot; };
  }
  function Tex(w, h, fill) {
    this.w = w; this.h = h; this.d = new Float32Array(w * h * 4);
    if (fill) for (var i = 0; i < w * h; i++) { this.d[i * 4] = fill[0]; this.d[i * 4 + 1] = fill[1]; this.d[i * 4 + 2] = fill[2]; this.d[i * 4 + 3] = fill.length > 3 ? fill[3] : 255; }
  }
  Tex.prototype.px = function (x, y, c, a, noWrapY) {
    var w = this.w, h = this.h; if (noWrapY && (y < 0 || y >= h)) return;
    x = ((x % w) + w) % w; y = ((y % h) + h) % h; var i = (y * w + x) * 4, d = this.d;
    d[i] += (c[0] - d[i]) * a; d[i + 1] += (c[1] - d[i + 1]) * a; d[i + 2] += (c[2] - d[i + 2]) * a; d[i + 3] += (255 - d[i + 3]) * a;
  };
  // filled ellipse; c = colour or function(u,v,q) -> colour (u,v in -1..1 ellipse coords); soft = edge softness 0..1
  Tex.prototype.ell = function (cx, cy, rx, ry, ang, c, a, soft, noWrapY) {
    var R = Math.ceil(Math.max(rx, ry)) + 1, ca = Math.cos(ang), sa = Math.sin(ang), fn = typeof c === 'function';
    var bx = Math.floor(cx), by = Math.floor(cy);
    for (var dy = -R; dy <= R; dy++) for (var dx = -R; dx <= R; dx++) {
      var ex = bx + dx + 0.5 - cx, ey = by + dy + 0.5 - cy;
      var u = (ex * ca + ey * sa) / rx, v = (-ex * sa + ey * ca) / ry, q = u * u + v * v; if (q >= 1) continue;
      var k = a; if (soft) k *= Math.min(1, (1 - q) / soft);
      this.px(bx + dx, by + dy, fn ? c(u, v, q) : c, k, noWrapY);
    }
  };
  // capsule line of half-width wd
  Tex.prototype.line = function (x0, y0, x1, y1, wd, c, a, noWrapY) {
    var minx = Math.floor(Math.min(x0, x1) - wd - 1), maxx = Math.ceil(Math.max(x0, x1) + wd + 1), miny = Math.floor(Math.min(y0, y1) - wd - 1), maxy = Math.ceil(Math.max(y0, y1) + wd + 1);
    var dx = x1 - x0, dy = y1 - y0, L2 = dx * dx + dy * dy || 1e-9;
    for (var y = miny; y <= maxy; y++) for (var x = minx; x <= maxx; x++) {
      var t = ((x + 0.5 - x0) * dx + (y + 0.5 - y0) * dy) / L2; t = t < 0 ? 0 : t > 1 ? 1 : t;
      var ex = x + 0.5 - (x0 + dx * t), ey = y + 0.5 - (y0 + dy * t), dist = Math.sqrt(ex * ex + ey * ey); if (dist > wd + 0.5) continue;
      var k = a * Math.min(1, wd + 0.5 - dist);
      this.px(x, y, typeof c === 'function' ? c(t) : c, k, noWrapY);
    }
  };
  Tex.prototype.each = function (fn) { // fn(u,v,x,y,rgbaIndex,d)
    var w = this.w, h = this.h, d = this.d; for (var y = 0; y < h; y++) for (var x = 0; x < w; x++) fn((x + 0.5) / w, (y + 0.5) / h, x, y, (y * w + x) * 4, d);
  };
  Tex.prototype.out = function (binaryAlpha, bleed) {
    var w = this.w, h = this.h, d = this.d, o = new Uint8ClampedArray(w * h * 4), i;
    for (i = 0; i < w * h * 4; i++) o[i] = d[i];
    if (binaryAlpha) for (i = 0; i < w * h; i++) {
      var a = d[i * 4 + 3] >= 128;
      o[i * 4 + 3] = a ? 255 : 0;
      if (!a && bleed) { o[i * 4] = bleed[0]; o[i * 4 + 1] = bleed[1]; o[i * 4 + 2] = bleed[2]; }
    }
    return { w: w, h: h, data: o };
  };
  function shadeAll(t, n, lo, hi) { // multiply rgb by lo..hi according to noise n(u,v)
    t.each(function (u, v, x, y, i, d) { var k = lo + (hi - lo) * n(u, v); d[i] *= k; d[i + 1] *= k; d[i + 2] *= k; });
  }

  var G = {};
  // ------------------------------------------------------------------ ground
  G.dirt = function () {
    var S = 256, t = new Tex(S, S, PAL.dirt), r = rng(11), n1 = fbm(21, 4, 5), n2 = fbm(22, 16, 3), n3 = fbm(23, 2, 3), i;
    t.each(function (u, v, x, y, k, d) {
      var a = n1(u, v), b = n2(u, v), c = n3(u, v);
      var col = mix(PAL.dirtDark, PAL.dirtLight, Math.min(1, Math.max(0, 0.5 + (a - 0.5) * 1.5 + (c - 0.5) * 0.6)));
      col = mix(PAL.dirt, col, 0.75); var g = 0.88 + 0.24 * b;
      d[k] = col[0] * g; d[k + 1] = col[1] * g; d[k + 2] = col[2] * g;
    });
    // packed-earth clods: soft darker rims / lighter tops
    for (i = 0; i < 260; i++) { var x = r() * S, y = r() * S, rr = 3 + r() * 7; t.ell(x + 1, y + 1.5, rr, rr * (0.6 + r() * 0.3), r() * 3.14, mul(PAL.dirtDark, 0.8), 0.22, 0.8); t.ell(x, y, rr * 0.8, rr * 0.5, r() * 3.14, PAL.dirtLight, 0.16, 0.9); }
    // pebbles
    for (i = 0; i < 150; i++) { var px = r() * S, py = r() * S, pr = 0.8 + r() * 2.2, g2 = 120 + r() * 90; t.ell(px + 0.6, py + 0.8, pr, pr * 0.8, r() * 3, mul(PAL.dirtDark, 0.6), 0.5, 0.6); t.ell(px, py, pr, pr * 0.75, r() * 3, [g2, g2 * 0.86, g2 * 0.66], 0.85, 0.5); }
    // fallen-leaf specks (orange / yellow / red-brown)
    for (i = 0; i < 70; i++) { var c2 = [PAL.leafO, PAL.leafY, PAL.leafR][Math.floor(r() * 3)], lr = 1.6 + r() * 2.6; t.ell(r() * S, r() * S, lr, lr * 0.5, r() * 3.14, mix(c2, PAL.dirt, 0.25), 0.8, 0.4); }
    // faint tyre-polish streaks along v (driving direction)
    var ns = makeNoise(31, 16); t.each(function (u, v, x, y, k, d) { var s = 0.95 + 0.1 * ns(u * 16, v * 2); d[k] *= s; d[k + 1] *= s; d[k + 2] *= s; });
    return t.out();
  };
  G.litter = function () {
    var S = 256, t = new Tex(S, S, PAL.litter), r = rng(41), n1 = fbm(42, 4, 5), i;
    t.each(function (u, v, x, y, k, d) { var g = 0.6 + 0.8 * n1(u, v); d[k] *= g; d[k + 1] *= g; d[k + 2] *= g; });
    for (i = 0; i < 300; i++) { var x0 = r() * S, y0 = r() * S, a = r() * 6.28, L = 3 + r() * 8; t.line(x0, y0, x0 + Math.cos(a) * L, y0 + Math.sin(a) * L, 0.5, mul(PAL.litter, 0.45), 0.7); } // twigs
    var cols = [PAL.leafO, PAL.leafY, PAL.leafR, [150, 96, 40], [120, 70, 30]];
    for (i = 0; i < 420; i++) {
      var c = cols[Math.floor(r() * cols.length)], k2 = 0.55 + r() * 0.6, lr = 3 + r() * 4.5, x = r() * S, y = r() * S, ang = r() * 3.14;
      t.ell(x + 1, y + 1.2, lr, lr * 0.55, ang, mul(PAL.litter, 0.35), 0.45, 0.5);
      (function (c, k2) { t.ell(x, y, lr, lr * 0.5, ang, function (u, v) { return mul(c, k2 * (Math.abs(v) < 0.12 ? 0.75 : 1) * (0.85 + 0.15 * u)); }, 0.95, 0.25); })(c, k2);
    }
    return t.out();
  };
  G.grass = function () {
    var S = 256, t = new Tex(S, S, PAL.grass), r = rng(51), n1 = fbm(52, 4, 4), n2 = fbm(53, 2, 3), i;
    t.each(function (u, v, x, y, k, d) { var a = n1(u, v), b = n2(u, v); var c = mix(PAL.grassDark, PAL.grassLight, Math.min(1, Math.max(0, 0.42 + (a - 0.5) * 1.1 + (b - 0.5) * 0.7))); c = mix(PAL.grass, c, 0.7); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; });
    for (i = 0; i < 5200; i++) { // blades
      var x = r() * S, y = r() * S, a = -1.57 + (r() - 0.5) * 1.3, L = 4 + r() * 9, q = r();
      var c = q < 0.45 ? mul(PAL.grassDark, 0.8 + r() * 0.4) : q < 0.9 ? mix(PAL.grass, PAL.grassLight, r()) : [170 + r() * 40, 200 + r() * 30, 70 + r() * 40];
      t.line(x, y, x + Math.cos(a) * L, y + Math.sin(a) * L, 0.45, c, 0.55);
    }
    return t.out();
  };
  G.stone = function () {
    var S = 256, t = new Tex(S, S, PAL.stone), r = rng(61), n1 = fbm(62, 8, 4), n2 = fbm(63, 32, 2), rows = 4, rh = S / rows, yy, i;
    for (yy = 0; yy < rows; yy++) {
      var off = r() * S, x = 0;
      var widths = []; var tot = 0; while (tot < S - 30) { var wv = 44 + r() * 50; widths.push(wv); tot += wv; } widths.push(S - tot);
      for (i = 0; i < widths.length; i++) {
        var tint = 0.86 + r() * 0.26, warm = r() * 0.1, x0 = off + x, x1 = x0 + widths[i], y0 = yy * rh, y1 = y0 + rh;
        for (var py = Math.floor(y0); py < y1; py++) for (var px = Math.floor(x0); px < x1; px++) {
          var ex = Math.min(px + 0.5 - x0, x1 - px - 0.5), ey = Math.min(py + 0.5 - y0, y1 - py - 0.5), e = Math.min(ex, ey);
          var u = ((px % S) + S) % S / S, v = py / S, g = tint * (0.86 + 0.28 * n1(u, v)) * (0.94 + 0.12 * n2(u, v));
          var c = [PAL.stone[0] * g * (1 + warm), PAL.stone[1] * g, PAL.stone[2] * g * (1 - warm)];
          if (e < 2.2) c = mix(PAL.stoneDark, c, Math.max(0, e - 0.6) / 1.6 * 0.8); else if (e < 4.5) c = mix(c, PAL.stoneLight, 0.25 * (1 - (e - 2.2) / 2.3));
          t.px(px, py, c, 1);
        }
        x += widths[i];
      }
    }
    for (i = 0; i < 26; i++) { var cx = r() * S, cy = r() * S, a = r() * 6.28, L = 6 + r() * 16; t.line(cx, cy, cx + Math.cos(a) * L, cy + Math.sin(a) * L, 0.35, PAL.stoneDark, 0.5); } // cracks
    return t.out();
  };
  G.planks = function () { // boards run along u (x); board joints are horizontal lines; a few butt joints
    var S = 256, t = new Tex(S, S, PAL.plank), r = rng(71), nb = 6, bh = S / nb, n2 = fbm(73, 32, 2), b;
    for (b = 0; b < nb; b++) {
      var tint = 0.78 + r() * 0.4, ng = makeNoise(700 + b, 8), butt = r() * S, hue = r() * 0.12 - 0.06;
      for (var y = Math.floor(b * bh); y < (b + 1) * bh; y++) for (var x = 0; x < S; x++) {
        var u = x / S, v = y / S, fy = (y + 0.5 - b * bh) / bh;
        var grain = ng(u * 8 + 3 * ng(u * 2, fy * 3 + b), fy * 9 + b * 7), g = tint * (0.8 + 0.4 * grain) * (0.94 + 0.12 * n2(u, v));
        var c = [PAL.plank[0] * g * (1 + hue), PAL.plank[1] * g, PAL.plank[2] * g * (1 - hue)];
        var e = Math.min(fy, 1 - fy) * bh; if (e < 1.6) c = mix(mul(PAL.plankDark, 0.5), c, e / 1.6 * 0.7);
        var dbx = Math.abs(((x - butt + S * 1.5) % S) - S / 2); if (dbx < 1.3) c = mix(mul(PAL.plankDark, 0.5), c, dbx / 1.3 * 0.6);
        t.px(x, y, c, 1);
      }
      for (var k = 0; k < 2; k++) { var kx = r() * S, ky = (b + 0.25 + r() * 0.5) * bh; t.ell(kx, ky, 3 + r() * 2, 2 + r(), 0, PAL.plankDark, 0.7, 0.6); } // knots
      for (k = 0; k < 2; k++) { var nx = (butt + (k ? 5 : -5) + S) % S; t.ell(nx, (b + 0.2) * bh, 1.2, 1.2, 0, [50, 44, 40], 0.9, 0.5); t.ell(nx, (b + 0.8) * bh, 1.2, 1.2, 0, [50, 44, 40], 0.9, 0.5); } // nails
    }
    return t.out();
  };
  G.rock = function () {
    var S = 256, t = new Tex(S, S, PAL.rock), r = rng(81), n1 = fbm(82, 4, 5), n2 = fbm(83, 8, 4), n3 = fbm(84, 2, 4), i;
    t.each(function (u, v, x, y, k, d) {
      var a = n1(u, v), b = n2(u + 0.3 * a, v), m = n3(u, v);
      var ridged = 1 - Math.abs(2 * b - 1); var g = 0.6 + 0.55 * a + 0.25 * (ridged - 0.5);
      var c = mul(PAL.rock, g); if (ridged > 0.93) c = mix(c, PAL.rockDark, 0.6);
      var mo = Math.min(1, Math.max(0, (m - 0.56) * 6)); c = mix(c, mul(PAL.moss, 0.7 + 0.6 * a), mo * 0.85);
      d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2];
    });
    for (i = 0; i < 40; i++) { var x = r() * S, y = r() * S, a = r() * 6.28, L = 8 + r() * 26, bend = (r() - 0.5) * 0.8; for (var s = 0; s < 4; s++) { var x1 = x + Math.cos(a) * L / 4, y1 = y + Math.sin(a) * L / 4; t.line(x, y, x1, y1, 0.5, PAL.rockDark, 0.6); x = x1; y = y1; a += bend * (r() - 0.3); } }
    return t.out();
  };
  G.bark = function () { // ridges run along v (vertical)
    var S = 128, t = new Tex(S, S, PAL.bark), ng = makeNoise(91, 16), n2 = fbm(92, 8, 3);
    t.each(function (u, v, x, y, k, d) {
      var w = ng(u * 16 + 1.5 * ng(u * 4, v * 4), v * 4), rid = 1 - Math.abs(2 * w - 1), g = 0.45 + 0.9 * rid * (0.7 + 0.6 * n2(u, v));
      var c = mix(mul(PAL.barkDark, 0.7), mul(PAL.bark, 1.9), Math.min(1, Math.max(0, g * 0.85 - 0.12))); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2];
    });
    return t.out();
  };
  // ------------------------------------------------------------------ foliage (alpha cut-out)
  G.conifer = function () { // drooping needle fronds, tiles in x and y, ~22% holes
    var S = 128, t = new Tex(S, S, [PAL.coniferDark[0], PAL.coniferDark[1], PAL.coniferDark[2], 0]), r = rng(101), i, j;
    for (var layer = 0; layer < 3; layer++) {
      var cnt = [70, 60, 46][layer], shade = [0.55, 0.85, 1.15][layer];
      for (i = 0; i < cnt; i++) {
        var x = r() * S, y = r() * S, dir = 1.57 + (r() - 0.5) * 1.5, L = 14 + r() * 16, bx = Math.cos(dir), by = Math.sin(dir);
        var base = mul(mix(PAL.conifer, r() < 0.3 ? PAL.coniferLight : PAL.coniferDark, r() * 0.7), shade);
        t.line(x, y, x + bx * L, y + by * L, 0.6, mul(PAL.bark, 0.7), 0.9);
        for (j = 0; j < L; j += 1.3) { // needles both sides
          var px = x + bx * j, py = y + by * j, nl = (3.5 + r() * 3) * (1 - 0.5 * j / L);
          for (var s = -1; s <= 1; s += 2) { var na = dir + s * (0.9 + r() * 0.4); t.line(px, py, px + Math.cos(na) * nl, py + Math.sin(na) * nl, 0.55, mul(base, 0.8 + r() * 0.5), 1); }
        }
      }
    }
    return t.out(true, PAL.coniferDark);
  };
  G.leaves = function () { // neutral (tintable) leaf cluster: luminance ~0.45..1.0, slight warm/cool variation, ~30% holes
    var S = 128, t = new Tex(S, S, [120, 120, 112, 0]), r = rng(111), i;
    for (var layer = 0; layer < 3; layer++) {
      var cnt = [85, 75, 60][layer], lum = [0.5, 0.74, 0.98][layer];
      for (i = 0; i < cnt; i++) {
        var x = r() * S, y = r() * S, a = r() * 6.28, lr = 5 + r() * 4.5, k = lum * (0.85 + r() * 0.3), warm = (r() - 0.5) * 0.14;
        var c0 = [255 * k * (1 + warm), 255 * k, 240 * k * (1 - warm)];
        (function (c0) { t.ell(x, y, lr, lr * 0.52, a, function (u, v) { var m = Math.abs(v) < 0.14 ? 0.8 : 1; return mul(c0, m * (0.82 + 0.18 * (v > 0 ? 1 : 0.6))); }, 1, 0); })(c0);
      }
    }
    return t.out(true, [110, 110, 100]);
  };
  G.wattle = function () { // woven sticks: tiles in x; posts at u=0 and 0.5; top ragged; binary alpha
    var S = 256, t = new Tex(S, S, [PAL.wattleDark[0], PAL.wattleDark[1], PAL.wattleDark[2], 0]), r = rng(121), i;
    var rows = 22, top = 26;
    for (i = 0; i < rows; i++) {
      var y0 = top + (S - top) * (i + 0.5) / rows, ph = (i % 2) * Math.PI, th = 4.2 + r() * 1.6, tint = 0.7 + r() * 0.6, col = mul(mix(PAL.wattle, PAL.wattleLight, r() * 0.5), tint), wob = r() * 6.28;
      for (var x = 0; x < S; x++) {
        var wv = Math.sin(x / S * 4 * Math.PI + ph), y = y0 + 2.4 * wv + 1.2 * Math.sin(x / S * 2 * Math.PI * 3 + wob);
        var behind = Math.cos(x / S * 4 * Math.PI + ph) * 0 + wv; // stick passes behind the post where wv<0 near posts
        for (var dy = -th; dy <= th; dy++) { var q = Math.abs(dy) / th, sh = (1 - 0.55 * q * q) * (dy < 0 ? 1.1 : 0.8) * (0.8 + 0.2 * behind); t.px(x, Math.round(y + dy), mul(col, sh), 1, true); }
      }
    }
    for (var p = 0; p < 2; p++) { // posts (in front of every other stick)
      var pxc = p * S / 2 + (p ? 0 : 0), pw = 7;
      for (var yy = 4 + p * 9; yy < S; yy++) for (var dx = -pw; dx <= pw; dx++) { var q2 = dx / pw, sh2 = (0.75 + 0.5 * (1 - q2 * q2)) * (0.85 + 0.15 * Math.sin(yy * 0.9 + dx)); var rowi = Math.floor((yy - top) / ((S - top) / rows)); if (yy > top && ((rowi + p) % 2 === 0) && Math.abs(q2) < 1) { /* stick in front here */ continue; } t.px(Math.round(pxc + dx), yy, mul(PAL.wattle, sh2 * 0.9), 1, true); }
    }
    return t.out(true, PAL.wattleDark);
  };
  G.tallgrass = function () { // blades rooted at the bottom row, tiles in x
    var S = 128, t = new Tex(S, S, [PAL.tallgrassDark[0], PAL.tallgrassDark[1], PAL.tallgrassDark[2], 0]), r = rng(131), i;
    for (i = 0; i < 125; i++) {
      var x = r() * S, hr = r(), h = S * (0.24 + 0.72 * hr * hr), lean = (r() - 0.5) * 46 * (0.4 + h / S), w0 = 1.2 + r() * 1.5, q = r();
      var c = q < 0.4 ? mul(PAL.tallgrassDark, 0.8 + r() * 0.5) : q < 0.85 ? mix(PAL.tallgrass, PAL.tallgrassLight, r() * 0.6) : PAL.tallgrassLight, px = x, py = S, seg = 8;
      for (var s = 1; s <= seg; s++) { var f = s / seg, nx = x + lean * f * f, ny = S - h * f; (function (f, c) { t.line(px, py, nx, ny, Math.max(0.5, w0 * (1 - f * 0.85)), mul(c, 0.7 + 0.5 * f), 1, true); })(f, c); px = nx; py = ny; }
    }
    return t.out(true, PAL.tallgrassDark);
  };
  // ------------------------------------------------------------------ buildings
  G.roof = function () {
    var S = 256, t = new Tex(S, S, PAL.roof), r = rng(141), rows = 10, rh = S / rows, n2 = fbm(142, 16, 3);
    for (var j = 0; j < rows; j++) {
      var cols = 8, cw = S / cols, off = (j % 2) * cw / 2;
      for (var i = 0; i < cols; i++) {
        var tint = 0.72 + r() * 0.5, x0 = off + i * cw, y0 = j * rh;
        for (var y = Math.floor(y0); y < y0 + rh; y++) for (var x = Math.floor(x0); x < x0 + cw; x++) {
          var fy = (y + 0.5 - y0) / rh, fx = (x + 0.5 - x0) / cw, g = tint * (0.75 + 0.45 * fy) * (0.9 + 0.2 * n2(((x % S) + S) % S / S, y / S));
          var c = mul(PAL.roof, g); if (fx < 0.05 || fx > 0.95) c = mul(PAL.roofDark, 0.8); if (fy > 0.9) c = mul(PAL.roofDark, 0.6); else if (fy < 0.1) c = mix(c, PAL.roofLight, 0.5);
          t.px(x, y, c, 1);
        }
      }
    }
    return t.out();
  };
  G.plaster = function () { // half-timbered wall panel: off-white plaster + dark beams (frame, mid rail, posts, braces)
    var S = 256, t = new Tex(S, S, PAL.plaster), r = rng(151), n1 = fbm(152, 4, 4), n2 = fbm(153, 32, 2);
    t.each(function (u, v, x, y, k, d) { var g = 0.86 + 0.2 * n1(u, v) + 0.06 * (n2(u, v) - 0.5); d[k] *= g; d[k + 1] *= g; d[k + 2] *= g * 0.98; });
    var ng = makeNoise(154, 32);
    function beam(x0, y0, x1, y1, w) { t.line(x0, y0, x1, y1, w, function (tt) { return mul(PAL.beam, 0.75 + 0.5 * ng(tt * 20 + x0, y0 * 0.1)); }, 1); }
    beam(-10, 6, S + 10, 6, 7); beam(-10, S - 6, S + 10, S - 6, 7); beam(-10, S / 2, S + 10, S / 2, 5);     // top/bottom plate, mid rail
    beam(0, 0, 0, S, 6); beam(S / 2, 0, S / 2, S, 5);                                                     // posts at u=0, 0.5
    beam(6, S / 2 - 6, S / 2 - 6, 12, 4); beam(S / 2 + 6, 12, S - 6, S / 2 - 6, 4);                        // upper braces
    beam(6, S / 2 + 6, S / 2 - 6, S - 12, 4); beam(S / 2 + 6, S - 12, S - 6, S / 2 + 6, 4);                // lower braces
    return t.out();
  };
  G.timber = function () { // dark horizontal boards / logs
    var S = 256, t = new Tex(S, S, PAL.timber), r = rng(161), nb = 8, bh = S / nb, n2 = fbm(162, 32, 2);
    for (var b = 0; b < nb; b++) {
      var tint = 0.75 + r() * 0.5, ng = makeNoise(1600 + b, 8), butt = r() * S;
      for (var y = Math.floor(b * bh); y < (b + 1) * bh; y++) for (var x = 0; x < S; x++) {
        var u = x / S, v = y / S, fy = (y + 0.5 - b * bh) / bh, grain = ng(u * 8 + 2 * ng(u * 2, fy * 2 + b), fy * 7 + b * 5);
        var g = tint * (0.7 + 0.5 * grain) * (0.94 + 0.12 * n2(u, v)) * (0.75 + 0.5 * Math.sin(fy * Math.PI));
        var c = mix(PAL.timberDark, PAL.timberLight, Math.min(1, Math.max(0, g - 0.35)));
        if (fy > 0.9 || fy < 0.04) c = mul(PAL.timberDark, 0.55);
        var dbx = Math.abs(((x - butt + S * 1.5) % S) - S / 2); if (dbx < 1.2) c = mul(PAL.timberDark, 0.6);
        t.px(x, y, c, 1);
      }
    }
    return t.out();
  };
  // ------------------------------------------------------------------ sprites (soft alpha)
  G.spark = function () { // dull-yellow 8-arm asterisk with a brighter core (the clip's skid/nitro sparkles)
    var S = 64, t = new Tex(S, S, [226, 214, 70, 0]), c = S / 2;
    t.each(function (u, v, x, y, k, d) {
      var dx = (x + 0.5 - c) / c, dy = (y + 0.5 - c) / c, rr = Math.sqrt(dx * dx + dy * dy), th = Math.atan2(dy, dx), a = 0;
      for (var i = 0; i < 8; i++) {
        var ang = i * Math.PI / 4 + 0.2, dd = Math.abs(Math.sin(th - ang)) * rr, along = Math.cos(th - ang) * rr, L = (i % 2) ? 0.72 : 0.95;
        if (along > 0 && along < L) { var wdt = 0.085 * (1 - 0.55 * along / L) + 0.02; a = Math.max(a, Math.min(1, (wdt - dd) / 0.03)); }
      }
      var core = Math.max(0, 1 - rr * 4.2); a = Math.min(1, Math.max(a, core * 1.6));
      var w = Math.min(1, core * 1.3);
      d[k] = 226 + 29 * w; d[k + 1] = 212 + 40 * w; d[k + 2] = 64 + 150 * w; d[k + 3] = 255 * Math.max(0, a);
    });
    return t.out();
  };
  G.flame = function () { // white-blue nitro flame, tail towards +v (bottom)
    var S = 64, t = new Tex(S, S, [120, 190, 255, 0]), n = fbm(171, 4, 3);
    t.each(function (u, v, x, y, k, d) {
      var dx = (u - 0.5) * 2, dy = v, wdt = 0.55 * (1 - dy * 0.8) + 0.05, q = Math.abs(dx) / wdt;
      var a = Math.max(0, 1 - q * q) * Math.min(1, dy * 8) * (1 - dy * dy) * (0.75 + 0.5 * n(u, v));
      a = Math.min(1, a * 1.5); var w = Math.min(1, Math.max(0, 1.4 - q * 2.2 - dy * 1.2));
      d[k] = 110 + 145 * w; d[k + 1] = 180 + 75 * w; d[k + 2] = 255; d[k + 3] = 255 * a;
    });
    return t.out();
  };
  G.smoke = function () {
    var S = 64, t = new Tex(S, S, [150, 140, 128, 0]), n = fbm(181, 4, 3), c = S / 2;
    t.each(function (u, v, x, y, k, d) {
      var dx = (x + 0.5 - c) / c, dy = (y + 0.5 - c) / c, rr = Math.sqrt(dx * dx + dy * dy), nn = n(u, v);
      var a = Math.max(0, 1 - rr * (0.9 + 0.5 * nn)); a = a * a * (3 - 2 * a) * 0.8; var g = 0.8 + 0.35 * nn;
      d[k] = 168 * g; d[k + 1] = 150 * g; d[k + 2] = 128 * g; d[k + 3] = 255 * a;
    });
    return t.out();
  };

  // [V-TEXGEN] fork V: add new generators below this line (G.name = function () {...};)
  G.leafcard = function () { // spray of twigs carrying many small pointed leaflets (neutral, tintable); binary alpha; twig base at the bottom row centre; does not tile
    var S = 256, t = new Tex(S, S, [150, 148, 138, 0]), r = rng(211), i, sd;
    function leaflet(cx, cy, ang, L, W, lum, warm) {
      var c0 = [255 * lum * (1 + warm), 248 * lum, 232 * lum * (1 - warm)], ca = Math.cos(ang), sa = Math.sin(ang);
      var fn = function (u, v) { return mul(c0, (Math.abs(v) < 0.17 ? 0.76 : 1) * (v > 0 ? 1 : 0.80)); };
      t.ell(cx, cy, L * 0.42, W * 0.5, ang, fn, 1, 0, true);
      t.ell(cx + ca * L * 0.36, cy + sa * L * 0.36, L * 0.19, W * 0.25, ang, fn, 1, 0, true);   // pointed tip
    }
    function twig(x0, y0, ang, len, wd, skip) {
      var j, n = Math.floor((len - skip) / 10.5), ca = Math.cos(ang), sa = Math.sin(ang), k = 0;
      t.line(x0, y0, x0 + ca * len, y0 + sa * len, wd, [78, 62, 48], 1, true);
      for (j = 0; j <= n; j++) {
        var d = skip + j * 10.5 + (r() - 0.5) * 3, f = d / len;
        for (sd = -1; sd <= 1; sd += 2) {
          if (r() < 0.10) continue;
          var la = ang + sd * (0.95 - 0.25 * f + (r() - 0.5) * 0.4), L = (25 - 6 * f) * (0.8 + 0.4 * r()), W = L * (0.44 + 0.12 * r());
          leaflet(x0 + ca * d + Math.cos(la) * L * 0.5, y0 + sa * d + Math.sin(la) * L * 0.5, la, L, W, 0.62 + 0.42 * r(), (r() - 0.5) * 0.18); k++;
        }
      }
      leaflet(x0 + ca * (len + 9), y0 + sa * (len + 9), ang + (r() - 0.5) * 0.3, 24, 11, 0.95, 0.04);
    }
    var nodes = [[216, 100, 0.80], [186, 92, 0.74], [152, 82, 0.68], [118, 68, 0.62], [86, 52, 0.56]];
    for (i = 0; i < nodes.length; i++) for (sd = -1; sd <= 1; sd += 2) twig(128, nodes[i][0] + (sd > 0 ? 7 : 0), -1.5708 + sd * (nodes[i][2] + (r() - 0.5) * 0.12), nodes[i][1] * (0.9 + 0.2 * r()), 1.3, 12);
    twig(128, 255, -1.5708, 212, 2.0, 30);
    return t.out(true, [120, 116, 104]);
  };
  G.bough = function () { // spruce bough: wide at the bottom row (trunk side), pointed ragged tip at the top; twigs + needles; binary alpha
    var S = 128, t = new Tex(S, S, [PAL.coniferDark[0], PAL.coniferDark[1], PAL.coniferDark[2], 0]), r = rng(223), i, j, pass;
    for (pass = 0; pass < 2; pass++) {
      for (i = 0; i < 30; i++) {
        var f = i / 29, y0 = 126 - f * 118, side;
        for (side = -1; side <= 1; side += 2) {
          var L = (54 * Math.pow(1 - f, 0.75) + 5) * (0.8 + 0.35 * r()), ang = -1.5708 + side * (1.02 - 0.25 * f + (r() - 0.5) * 0.25), bx = Math.cos(ang), by = Math.sin(ang) + 0.12;
          var lit = 0.55 + 0.75 * f + (r() - 0.5) * 0.3, base = mul(mix(PAL.conifer, PAL.coniferLight, Math.min(1, 0.25 + 0.6 * f + 0.3 * r())), pass ? lit * 1.15 : lit * 0.6);
          if (!pass) t.line(64, y0, 64 + bx * L, y0 + by * L, 0.7, mul(PAL.bark, 0.8), 1, true);
          for (j = 2; j < L; j += pass ? 2.2 : 1.5) {
            var px = 64 + bx * j, py = y0 + by * j, nl = (5.5 + r() * 3.5) * (1 - 0.45 * j / L) * (pass ? 0.8 : 1), s;
            for (s = -1; s <= 1; s += 2) { var na = ang + s * (0.75 + r() * 0.5); t.line(px, py, px + Math.cos(na) * nl, py + Math.sin(na) * nl, pass ? 0.5 : 0.75, mul(base, 0.75 + r() * 0.5 + (pass ? 0.25 * j / L : 0)), 1, true); }
          }
        }
      }
      if (!pass) t.line(64, 127, 64, 6, 1.2, mul(PAL.bark, 0.9), 1, true);
    }
    return t.out(true, PAL.coniferDark);
  };
  G.daisy = function () { // flower head face-on: neutral petals (tintable) around a dark centre; binary alpha
    var S = 64, t = new Tex(S, S, [240, 236, 220, 0]), r = rng(233), i, n = 13;
    for (i = 0; i < n; i++) { var a = i / n * 6.2832 + (r() - 0.5) * 0.12, L = 21 + r() * 5, k = 0.86 + r() * 0.18;
      (function (a, L, k) { t.ell(32 + Math.cos(a) * L * 0.62, 32 + Math.sin(a) * L * 0.62, L * 0.52, 4.6, a, function (u, v) { return mul([255, 250, 236], k * (0.80 + 0.2 * (u + 1) / 2) * (Math.abs(v) < 0.18 ? 0.9 : 1)); }, 1, 0, true); })(a, L, k); }
    t.ell(32, 32, 8.5, 8.5, 0, function (u, v, q) { return mul([92, 58, 30], 0.75 + 0.5 * (1 - q)); }, 1, 0, true);
    return t.out(true, [236, 230, 210]);
  };
  G.leaf1 = function () { // one big autumn leaf (neutral, tintable) with stalk and veins; tip at the top; binary alpha
    var S = 64, t = new Tex(S, S, [236, 228, 210, 0]), n = fbm(241, 4, 3);
    var fn = function (u, v) { var vein = Math.abs(v) < 0.07 ? 0.62 : (Math.abs(((u * 3.5 + Math.abs(v) * 2.0) % 1 + 1) % 1 - 0.5) < 0.06 ? 0.78 : 1); return mul([255, 246, 228], vein * (v > 0 ? 1 : 0.86)); };
    t.ell(32, 36, 22, 15, -1.5708, fn, 1, 0, true); t.ell(32, 20, 12, 9.5, -1.5708, fn, 1, 0, true); t.ell(32, 11, 7, 4.5, -1.5708, fn, 1, 0, true);
    t.line(32, 58, 32, 63, 1.0, [150, 120, 90], 1, true);
    t.each(function (u, v, x, y, i, d) { var k = 0.78 + 0.4 * n(u, v); d[i] *= k; d[i + 1] *= k; d[i + 2] *= k; });
    return t.out(true, [220, 206, 180]);
  };
  G.tallgrass = function () { // [G r4] 512 px: many thin blades rooted at the bottom row, tiles in x; light tips, dark bases
    var S = 512, t = new Tex(S, S, [PAL.tallgrassDark[0], PAL.tallgrassDark[1], PAL.tallgrassDark[2], 0]), r = rng(131), i;
    for (i = 0; i < 250; i++) {
      var x = r() * S, hr = r(), h = S * (0.2 + 0.78 * Math.pow(hr, 1.45)), lean = (r() - 0.5) * 170 * (0.35 + h / S), w0 = 2.6 + r() * 3.6, q = r();
      var c = q < 0.22 ? mul(PAL.tallgrassDark, 0.95 + r() * 0.5) : q < 0.72 ? mix(PAL.tallgrass, PAL.tallgrassLight, 0.2 + r() * 0.7) : mul(PAL.tallgrassLight, 0.95 + 0.2 * r()), px = x, py = S, seg = 12;
      for (var s = 1; s <= seg; s++) { var f = s / seg, nx = x + lean * f * f, ny = S - h * f; (function (f, c) { t.line(px, py, nx, ny, Math.max(1.0, w0 * (1 - f * 0.88)), mul(c, 0.62 + 0.62 * f), 1, true); })(f, c); px = nx; py = ny; }
    }
    return t.out(true, PAL.tallgrassDark);
  };
  G.bladeleaf = function () { // [G r4] one long lanceolate leaf, base at the bottom row, pointed tip at the top; pale midrib, faint parallel veins, darker margin; binary alpha
    var W = 64, H = 256, t = new Tex(W, H, [150, 190, 110, 0]);
    t.each(function (u, v, x, y, i, d) { var tt = 1 - (y + 0.5) / H, hw = 0.47 * Math.pow(Math.max(tt, 0), 0.42) * Math.pow(Math.max(1 - tt, 0), 0.8) / 0.602 + 0.02 * (tt < 0.06 ? 1 : 0), dx = Math.abs((x + 0.5) / W - 0.5);
      if (dx > hw) return; var e = dx / Math.max(hw, 1e-4), rib = dx < 0.035 ? 1.18 : 1, vein = 0.94 + 0.06 * Math.cos(dx * W * 1.3), k = rib * vein * (1 - 0.28 * e * e) * (0.9 + 0.14 * tt);
      d[i] = Math.min(255, 196 * k); d[i + 1] = Math.min(255, 232 * k); d[i + 2] = Math.min(255, 150 * k); d[i + 3] = 255; });
    return t.out(true, [150, 190, 110]);
  };
  G.leafspray = function () { // [T r5] twig carrying ~17 pinnate (rowan-like) compound leaves of small leaflets with gaps between them; neutral (tintable); twig base at the bottom-row centre; binary alpha; does not tile
    var S = 512, t = new Tex(S, S, [150, 140, 120, 0]), r = rng(733), i, sd, n = 9, pts = [];
    function leaflet(cx, cy, ang, L, W, lum, warm) {
      var c0 = [255 * lum * (1 + warm), 244 * lum, 222 * lum * (1 - warm)], ca = Math.cos(ang), sa = Math.sin(ang);
      var fn = function (u, v) { return mul(c0, (Math.abs(v) < 0.16 ? 0.74 : 1) * (v > 0 ? 1 : 0.82) * (0.9 + 0.1 * u)); };
      t.ell(cx, cy, L * 0.5, W * 0.5, ang, fn, 1, 0, true);
      t.ell(cx + ca * L * 0.40, cy + sa * L * 0.40, L * 0.2, W * 0.27, ang, fn, 1, 0, true);   // pointed tip
    }
    function compound(x0, y0, ang, len, pairs, sc) {   // one pinnate leaf: stalk + opposite leaflet pairs + terminal leaflet
      var ca = Math.cos(ang), sa = Math.sin(ang), j, s2, lum = 0.66 + 0.36 * r(), warm = (r() - 0.5) * 0.16;
      t.line(x0, y0, x0 + ca * len, y0 + sa * len, 1.1, [92, 66, 44], 1, true);
      for (j = 1; j <= pairs; j++) {
        var f = j / (pairs + 0.6), d = len * (0.16 + 0.84 * f);
        for (s2 = -1; s2 <= 1; s2 += 2) {
          if (r() < 0.06) continue;
          var la = ang + s2 * (1.0 - 0.28 * f + (r() - 0.5) * 0.25), L = (44 - 10 * f) * sc * (0.88 + 0.24 * r()), W = L * (0.36 + 0.06 * r());
          leaflet(x0 + ca * d + Math.cos(la) * L * 0.52, y0 + sa * d + Math.sin(la) * L * 0.52, la, L, W, lum * (0.9 + 0.2 * r()), warm);
        }
      }
      leaflet(x0 + ca * (len + 17 * sc), y0 + sa * (len + 17 * sc), ang, 38 * sc, 15 * sc, lum, warm);
    }
    for (i = 0; i <= n; i++) { var f = i / n; pts.push([256 + 26 * Math.sin(f * 3.3) - 8 * f, 508 - 400 * f]); }
    for (i = 0; i < n; i++) t.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], 3.0 - 1.6 * i / n, [84, 60, 42], 1, true);
    for (i = 1; i < n; i++) for (sd = -1; sd <= 1; sd += 2) {
      if (i === 1 && sd < 0) continue;
      compound(pts[i][0], pts[i][1] - (sd > 0 ? 0 : 14), -1.5708 + sd * (1.22 - 0.07 * i + (r() - 0.5) * 0.22), (150 - 5 * i) * (0.86 + 0.24 * r()), 5, 1);
    }
    compound(pts[n][0], pts[n][1], -1.5708 + (r() - 0.5) * 0.3, 62, 3, 0.95);
    return t.out(true, [118, 100, 80]);
  };
  // [V-TEXGEN-END]
  // ----------------------------------------------------------------
  // [F-TEXGEN] fork F: add new generators below this line (G.name = function () {...};)
  // [F-TEXGEN-END]
  // ----------------------------------------------------------------
  // [X-TEXGEN] fork X: add new generators below this line (G.name = function () {...};)
  G.starx = function () {   // thin-armed 8-point asterisk, white; colour comes from the particle
    var S = 64, t = new Tex(S, S, [255, 255, 255, 0]);
    t.each(function (u, v, x, y, k, d) {
      var dx = (x + 0.5) / S - 0.5, dy = (y + 0.5) / S - 0.5, r = Math.sqrt(dx * dx + dy * dy), an = Math.atan2(dy, dx), q = Math.PI / 4;
      var da = Math.abs(((an % q) + q) % q - q / 2), da2 = q / 2 - da, perp = r * Math.sin(da2), w = 0.046 * (1 - 0.5 * r / 0.43) + 0.010;
      var arm = Math.max(0, Math.min(1, (w - perp) / 0.024)) * Math.max(0, Math.min(1, (0.43 - r) / 0.05));
      var ctr = Math.max(0, Math.min(1, (0.12 - r) / 0.05)), a = Math.max(arm, ctr);
      d[k] = 255; d[k + 1] = 255; d[k + 2] = 255; d[k + 3] = Math.round(255 * a);
    });
    return t.out();
  };
  G.logwood = function () {   // [R] weathered log / hewn timber: grain and cracks run along v
    var S = 128, t = new Tex(S, S, [130, 114, 96]), n1 = fbm(611, 4, 3), n2 = fbm(612, 4, 4), n3 = fbm(613, 2, 3);
    t.each(function (u, v, x, y, k, d) {
      var uu = (u * 5 + 0.35 * n2(u, v)) % 1, w = n1(uu, v), rid = 1 - Math.abs(2 * w - 1), b = n3(u, v);
      var g = 0.66 + 0.5 * rid * (0.6 + 0.8 * n2(u, v)) + 0.3 * (b - 0.5); if (rid < 0.09) g *= 0.5;
      d[k] = 130 * g; d[k + 1] = 114 * g; d[k + 2] = 96 * g;
    });
    return t.out();
  };
  G.logend = function () {   // [R] cut end of a log: orange-brown growth rings with radial cracks
    var S = 64, t = new Tex(S, S, [172, 112, 62]), n = fbm(621, 4, 3);
    t.each(function (u, v, x, y, k, d) {
      var dx = u - 0.5, dy = v - 0.5, r = Math.sqrt(dx * dx + dy * dy) * (1 + 0.3 * (n(u, v) - 0.5)), ring = 0.5 + 0.5 * Math.sin(r * 64), an = Math.atan2(dy, dx);
      var crack = (Math.abs(Math.sin(an * 2.5 + 3 * n(v, u))) < 0.06 && r > 0.07) ? 0.45 : 1, g = (0.74 + 0.36 * ring) * crack * (r > 0.45 ? 0.6 : 1);
      d[k] = 172 * g; d[k + 1] = 112 * g; d[k + 2] = 62 * g;
    });
    return t.out();
  };
  G.strata = function () {   // [R] cut rock face: slanted strata bands, cracks, a little moss; neutral grey
    var S = 256, t = new Tex(S, S, [120, 120, 118]), n1 = fbm(631, 4, 5), n2 = fbm(632, 8, 4), n3 = fbm(633, 2, 4), r = rng(634), i;
    t.each(function (u, v, x, y, k, d) {
      var a = n1(u, v), w = n3(u, v), sv = v * 4 + u * 2 + 1.8 * a, band = sv - Math.floor(sv), edge = band < 0.07 ? 0.38 : (band < 0.2 ? 0.7 : 1), ridged = 1 - Math.abs(2 * n2((u + 0.2 * a) % 1, v) - 1);
      var g = (0.5 + 0.8 * a + 0.4 * (ridged - 0.5)) * edge, mo = Math.min(1, Math.max(0, (w - 0.62) * 7)), mg = 0.7 + 0.6 * a;
      d[k] = 120 * g * (1 - mo) + 70 * mg * mo; d[k + 1] = 120 * g * (1 - mo) + 96 * mg * mo; d[k + 2] = 118 * g * (1 - mo) + 50 * mg * mo;
    });
    for (i = 0; i < 90; i++) { var x = r() * S, y = r() * S, a = r() * 6.28, L = 10 + r() * 34, bend = (r() - 0.5) * 0.8; for (var q = 0; q < 4; q++) { var x1 = x + Math.cos(a) * L / 4, y1 = y + Math.sin(a) * L / 4; t.line(x, y, x1, y1, 0.7, [30, 32, 36], 0.8); x = x1; y = y1; a += bend * (r() - 0.3); } }
    return t.out();
  };
  G.sand = function () {   // [R] pale tan sand / ballast with grain
    var S = 128, t = new Tex(S, S, [200, 174, 128]), n1 = fbm(651, 8, 4), n2 = fbm(652, 32, 2), r = rng(653);
    t.each(function (u, v, x, y, k, d) { var g = 0.78 + 0.3 * n1(u, v) + 0.2 * (n2(u, v) - 0.5) + 0.1 * (r() - 0.5); d[k] = 200 * g; d[k + 1] = 174 * g; d[k + 2] = 128 * g; });
    return t.out();
  };
  G.wallstone = function () {   // [R] coursed stone blocks with dark joints (bridge parapets)
    var S = 256, t = new Tex(S, S, [152, 148, 138]), n1 = fbm(641, 8, 4), r = rng(642), rows = 4, j, bl = [];
    for (j = 0; j < rows; j++) { var xs = [], x = (j % 2) * 0.13; while (x < 1 + (j % 2) * 0.13 - 0.1) { xs.push([x, 0.78 + 0.44 * r()]); x += 0.2 + 0.16 * r(); } bl.push(xs); }
    t.each(function (u, v, x, y, k, d) {
      var j = Math.min(rows - 1, Math.floor(v * rows)), fv = v * rows - j, xs = bl[j], g = 1, fu = 1, q, uu = u < xs[0][0] ? u + 1 : u;
      for (q = 0; q < xs.length; q++) { var x0 = xs[q][0], x1 = q + 1 < xs.length ? xs[q + 1][0] : xs[0][0] + 1; if (uu >= x0 && uu < x1) { g = xs[q][1]; fu = Math.min(uu - x0, x1 - uu); break; } }
      var m = (fv < 0.04 || fv > 0.96 || fu < 0.007) ? 0.9 : 1, c = (0.72 + 0.56 * n1(u, v)) * (0.9 + 0.1 * g) * m; d[k] = 152 * c; d[k + 1] = 148 * c; d[k + 2] = 138 * c;
    });
    return t.out();
  };
  // [X-TEXGEN-END]

  // [A-TEXGEN] fork A (round 4): add new generators below this line (G.name = function () {...};)
  G.boards = function () {   // [A r5] weathered wall boards for the timber buildings: 6 boards per tile running along u, 1024 px so a wall 2-3 m from the camera still shows grain.
    // Dark gap above each board with a pale lit lip under it, per-board tone, long wavy grain, cracks, knots, staggered butt joints with nail heads. Mean colour normalised to the 'planks' mean (the builders tint by it).
    var S = 1024, t = new Tex(S, S, PAL.plank), d = t.d, r = rng(4217), nb = 6, bh = S / nb, b, x, y, k, i;
    var nA = makeNoise(911, 64), nB = makeNoise(912, 256), nC = makeNoise(913, 16);
    for (b = 0; b < nb; b++) {
      var tint = 0.74 + r() * 0.5, hue = r() * 0.10 - 0.05, off = r() * 97, y0 = Math.round(b * bh), y1 = Math.round((b + 1) * bh), H = y1 - y0;
      for (y = y0; y < y1; y++) {
        var fy = (y + 0.5 - y0) / H, e0 = y - y0, e1 = y1 - 1 - y, edge = 1;
        if (e0 < 7) edge = 0.20 + 0.06 * e0; else if (e0 < 17) edge = 1.0 + 0.75 * (1 - (e0 - 7) / 10);   // gap shadow, then the pale top lip
        if (e1 < 3) edge *= 0.5;
        for (x = 0; x < S; x++) {
          var warp = nA(x / 16 + off, fy * 3 + b * 5) * 1.1;
          var g1 = nB(x / 180 + off, fy * 22 + warp + b * 31), g2 = nB(x / 55 + off * 3, fy * 60 + warp * 1.3 + b * 17), g3 = nC(x / 64, y / 64);
          var g = tint * (0.68 + 0.36 * g1 + 0.22 * g2) * (0.90 + 0.20 * g3) * (0.90 + 0.16 * fy) * edge;
          i = (y * S + x) * 4; d[i] = PAL.plank[0] * g * (1 + hue); d[i + 1] = PAL.plank[1] * g; d[i + 2] = PAL.plank[2] * g * (1 - hue);
        }
      }
      for (k = 0; k < 7; k++) { var cx = r() * S, cyy = y0 + 18 + r() * (H - 30), L = 50 + r() * 300, sl = (r() - 0.5) * 6; t.line(cx, cyy, cx + L, cyy + sl, 0.35 + r() * 0.5, mul(PAL.plankDark, 0.45), 0.75, true); }   // cracks along the grain
      for (k = 0; k < 2; k++) { var kx = r() * S, ky = y0 + 30 + r() * (H - 60), kr = 8 + r() * 7; t.ell(kx, ky, kr * 1.9, kr * 1.25, 0, mul(PAL.plankLight, 0.9), 0.30, 0.9, true); t.ell(kx, ky, kr * 1.3, kr * 0.85, 0, PAL.plankDark, 0.75, 0.5, true); t.ell(kx, ky, kr * 0.5, kr * 0.35, 0, mul(PAL.plankDark, 0.4), 0.9, 0.6, true); }   // knots
      var butt = r() * S, nj = r() < 0.5 ? 1 : 2, j;
      for (j = 0; j < nj; j++) { var bxp = (butt + j * (S * 0.5 + r() * 120)) % S; t.line(bxp, y0 + 6, bxp, y1 - 3, 1.3, mul(PAL.plankDark, 0.35), 0.85, true);
        for (k = 0; k < 4; k++) t.ell(bxp + (k < 2 ? -13 : 13), y0 + (k % 2 ? 0.24 : 0.80) * H, 3.2, 3.2, 0, [34, 30, 30], 0.9, 0.5, true); }   // butt joints + nail heads
      for (x = 128; x < S; x += 256) for (k = 0; k < 2; k++) t.ell(x + (r() - 0.5) * 6, y0 + (k ? 0.24 : 0.80) * H, 2.8, 2.8, 0, [38, 33, 32], 0.8, 0.5, true);   // nail rows on the studs
    }
    var pm = [0, 0, 0], bm = [0, 0, 0], P = G.planks().data, n = S * S;
    for (i = 0; i < P.length; i += 4) { pm[0] += P[i]; pm[1] += P[i + 1]; pm[2] += P[i + 2]; } for (k = 0; k < 3; k++) pm[k] /= P.length / 4;
    for (i = 0; i < n * 4; i += 4) { bm[0] += d[i]; bm[1] += d[i + 1]; bm[2] += d[i + 2]; }
    for (k = 0; k < 3; k++) bm[k] = pm[k] / (bm[k] / n); for (i = 0; i < n * 4; i += 4) { d[i] *= bm[0]; d[i + 1] *= bm[1]; d[i + 2] *= bm[2]; }
    return t.out();
  };
  // [A-TEXGEN-END]

  // [M-TEXGEN] main (round 4)
  G.needles = function () { // [round 5] spruce bough seen from above: a stem (bottom -> tip at the top row) carrying ~11 separate BRANCHLETS per side, each with its own twiglets and short needles; deep notches between the branchlets (was one smooth feather of 62 twigs); binary alpha
    var S = 512, t = new Tex(S, S, [PAL.coniferDark[0], PAL.coniferDark[1], PAL.coniferDark[2], 0]), r = rng(977), pass, i, s, N = 11, C = S / 2;
    function spray(x0, y0, ang, L, wd, pass, depth) {   // one branchlet: slightly curved axis, needles on both sides, optional twiglets
      var x = x0, y = y0, a = ang, st = 2.0, d, e, nl, na, base, lit = pass ? 1.0 + 0.5 * r() : 0.55 + 0.3 * r(), nextTw = 16 + r() * 10;
      for (d = 0; d < L; d += st) {
        e = d / L; var nx = x + Math.cos(a) * st, ny = y + Math.sin(a) * st;
        if (!pass) t.line(x, y, nx, ny, wd * (1 - 0.6 * e) + 0.8, mul(PAL.bark, 0.8), 1, true);
        base = mul(mix(PAL.coniferDark, mix(PAL.conifer, PAL.coniferLight, Math.min(1, 0.15 + 0.85 * e)), pass ? 1 : 0.5 + 0.4 * e), lit);
        nl = (depth ? 7.5 : 9.5) * (1 - 0.35 * e) * (0.8 + 0.4 * r()) * (pass ? 0.8 : 1);
        for (s = -1; s <= 1; s += 2) { na = a + s * (0.75 + r() * 0.45); t.line(x, y, x + Math.cos(na) * nl, y + Math.sin(na) * nl, pass ? 0.9 : 1.7, mul(base, 0.8 + r() * 0.4), 1, true); }
        if (!depth && d > nextTw && e < 0.8) { var sd = r() < 0.5 ? -1 : 1; spray(x, y, a + sd * (0.62 + 0.2 * r()), (L - d) * (0.34 + 0.2 * r()), wd * 0.5, pass, 1); nextTw = d + 15 + r() * 12; }
        x = nx; y = ny; a += (r() - 0.5) * 0.05;
      }
    }
    for (pass = 0; pass < 2; pass++) {
      r = rng(977 + pass * 0);   // same layout in both passes (dark base, then lit needles on top)
      for (i = 0; i < N; i++) {
        var f = (i + 0.35 + 0.3 * r()) / N, y0 = 500 - f * 478, side;
        for (side = -1; side <= 1; side += 2) {
          var ang = -1.5708 + side * (0.98 - 0.30 * f + (r() - 0.5) * 0.16), L = (228 * Math.pow(1 - f, 0.9) + 24) * (0.85 + 0.3 * r());
          spray(C, y0, ang, Math.min(L, (C - 8) / Math.max(0.25, Math.abs(Math.cos(ang)))), 3.2, pass, 0);
        }
      }
      spray(C, 40, -1.5708, 34, 2.4, pass, 1);
      if (!pass) t.line(C, 508, C, 12, 4.2, mul(PAL.bark, 0.75), 1, true);
    }
    return t.out(true, PAL.coniferDark);
  };
  // [M-TEXGEN-END]
  // ----------------------------------------------------------------
  var cache = {}, TEXGEN = { PAL: PAL, names: Object.keys(G) };
  TEXGEN.names.forEach(function (name) { TEXGEN[name] = function () { return cache[name] || (cache[name] = G[name]()); }; });
  if (typeof module !== 'undefined' && module.exports) module.exports = TEXGEN;
  root.TEXGEN = TEXGEN;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
