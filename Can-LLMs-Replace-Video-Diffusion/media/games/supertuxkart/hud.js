// hud.js -- code-drawn race HUD (fork H). Geometry measured from the clip at 1920x1080 (px) and scaled by H/1080.
// No clip pixels: every element is redrawn with canvas paths; digits are stroked vector glyphs (font independent).
// API: HUD.draw(ctx, s, W, H)
//   s = { clock (s), speed (m/s), maxSpeed, nitro (0..1), rank, lap, laps,
//         minimap:{pts:[[u,v],..] main loop (closed), lines?:[[[u,v],..],..] all strokes, box?:[x0,y0,x1,y1] (1080p px), start?:[u,v]},
//         player:[u,v] (same normalised box coords), skid, fpsText? (null hides the bar), item? ('zipper'|null; undefined -> shown),
//         speedFrac? (0..1, overrides speed/maxSpeed; 1 = all 7 gauge segments lit), kartIcon? (false hides the top-left icon) }
(function (root) {
  'use strict';
  var GEO = {
    gauge: { cx: 1754, cy: 917, ri: 104, ro: 186, a0: 134, seg: 21.5, nseg: 7, bgSeg: 13 },   // angles: deg, atan2(y,x) with y down; lit clockwise from a0
    gaugeCols: [[0, [255, 255, 0]], [16, [255, 255, 0]], [36, [255, 210, 2]], [46, [255, 180, 2]], [66, [255, 130, 2]], [96, [255, 113, 0]], [116, [255, 90, 0]], [136, [255, 59, 0]], [150.5, [222, 48, 22]]],
    rank: { cx: 1750, cy: 904, h: 56 },
    nitro: { r0: 92, r1: 123, a0: 123, full: 90, col: [38, 138, 216], colEdge: [22, 100, 182] },   // annular sector, shrinking angle = more nitro
    clock: { left: 1645, top: 37, h: 29, adv: 32.6, punct: 15, sw: 9.4 },
    lap: { top: 145, h: 27, x1: 1779, x2: 1830, sw: 9, flag: [1871, 132, 33, 27] },
    fps: { x0: 640, x1: 1277, y1: 35, col: 'rgba(98,86,205,0.66)', text: 'rgba(214,208,246,0.95)', px: 21 },
    chev: { cx: 958, top: 72, bottom: 179, halfW: 73, notchY: 127, inner: 0.55 },
    minimap: { box: [22, 708, 427, 1057], lw: 4.4, col: 'rgba(236,240,246,0.58)' }
  };
  function lerp(a, b, t) { return a + (b - a) * t; }
  function gaugeCol(deg) {
    var T = GEO.gaugeCols; for (var i = 1; i < T.length; i++) if (deg <= T[i][0]) { var t = (deg - T[i - 1][0]) / (T[i][0] - T[i - 1][0]), a = T[i - 1][1], b = T[i][1]; return [Math.round(lerp(a[0], b[0], t)), Math.round(lerp(a[1], b[1], t)), Math.round(lerp(a[2], b[2], t))]; }
    return T[T.length - 1][1];
  }
  var D2R = Math.PI / 180;
  // ---- vector glyphs: unit box x 0..1 (advance set by caller), y 0..1 (top..bottom of the cap height)
  var GLY = {
    '0': function (c) { c.ellipse(0.5, 0.5, 0.5, 0.5, 0, 0, 6.2832); },
    '1': function (c) { c.moveTo(0.10, 0.22); c.lineTo(0.62, 0.0); c.lineTo(0.62, 1.0); },
    '2': function (c) { c.moveTo(0.04, 0.24); c.bezierCurveTo(0.08, -0.10, 0.98, -0.10, 0.94, 0.28); c.bezierCurveTo(0.92, 0.52, 0.30, 0.66, 0.04, 1.0); c.lineTo(1.0, 1.0); },
    '3': function (c) { c.moveTo(0.04, 0.12); c.bezierCurveTo(0.28, -0.08, 0.96, -0.06, 0.92, 0.26); c.bezierCurveTo(0.90, 0.44, 0.66, 0.48, 0.40, 0.48); c.bezierCurveTo(0.70, 0.48, 0.98, 0.56, 0.98, 0.74); c.bezierCurveTo(0.98, 1.08, 0.26, 1.08, 0.0, 0.84); },
    '4': function (c) { c.moveTo(0.74, 1.0); c.lineTo(0.74, 0.0); c.lineTo(0.0, 0.70); c.lineTo(1.0, 0.70); },
    '5': function (c) { c.moveTo(0.94, 0.0); c.lineTo(0.20, 0.0); c.lineTo(0.12, 0.42); c.bezierCurveTo(0.40, 0.30, 0.98, 0.36, 0.98, 0.68); c.bezierCurveTo(0.98, 1.08, 0.26, 1.08, 0.0, 0.84); },
    '6': function (c) { c.ellipse(0.5, 0.66, 0.47, 0.34, 0, 0, 6.2832); c.moveTo(0.03, 0.66); c.bezierCurveTo(0.03, 0.30, 0.34, 0.02, 0.84, 0.0); },
    '7': function (c) { c.moveTo(0.0, 0.0); c.lineTo(1.0, 0.0); c.lineTo(0.36, 1.0); },
    '8': function (c) { c.ellipse(0.5, 0.24, 0.38, 0.24, 0, 0, 6.2832); c.moveTo(1.0, 0.73); c.ellipse(0.5, 0.73, 0.5, 0.27, 0, 0, 6.2832); },
    '9': function (c) { c.ellipse(0.5, 0.34, 0.47, 0.34, 0, 0, 6.2832); c.moveTo(0.97, 0.34); c.bezierCurveTo(0.97, 0.70, 0.66, 0.98, 0.16, 1.0); },
    ':': function (c, dot) { dot(0.5, 0.22); dot(0.5, 0.84); },
    '.': function (c, dot) { dot(0.5, 0.90); }
  };
  // draw text with stroked glyphs (font independent). x = left, y = top; h = cap height (outer); adv = advance of wide digits,
  // '1' is narrower (proportional like the clip's font), punct = advance of ':' and '.'; sw = stroke width.
  function advOf(ch, adv, punct) { return (ch === ':' || ch === '.') ? punct : (ch === '1' ? adv * 0.80 : adv); }
  function loopPoint(pts, idx) { var n = pts.length, a = ((Math.floor(idx) % n) + n) % n, t = idx - Math.floor(idx), b = (a + 1) % n; return [pts[a][0] + (pts[b][0] - pts[a][0]) * t, pts[a][1] + (pts[b][1] - pts[a][1]) * t]; }
  function fatOne(ctx, x, y, w, h) { // blocky '1': thick stem with a short thick arm at the upper left
    ctx.beginPath(); ctx.moveTo(x + 0.34 * w, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + h); ctx.lineTo(x + 0.42 * w, y + h); ctx.lineTo(x + 0.42 * w, y + 0.40 * h); ctx.lineTo(x, y + 0.40 * h); ctx.lineTo(x, y + 0.15 * h); ctx.closePath();
  }
  function glyphText(ctx, str, x, y, h, adv, punct, sw, fill, outline, ow, oneW) {
    var gh = h - sw, passes = [[outline, sw + 2 * ow, ow], [fill, sw, 0]];
    for (var p = 0; p < 2; p++) {
      var cx = x; ctx.lineCap = 'butt'; ctx.lineJoin = 'round'; ctx.strokeStyle = passes[p][0]; ctx.fillStyle = passes[p][0];
      for (var i = 0; i < str.length; i++) {
        var ch = str[i], g = GLY[ch], a = advOf(ch, adv, punct), lwPx = passes[p][1];
        if (ch === '1') {
          var w1 = Math.min(a * 0.94, h * (oneW || 0.62)), r = h * 0.07; ctx.lineWidth = 2 * r + 2 * passes[p][2];
          fatOne(ctx, cx + (a - w1) / 2 + r, y + r, w1 - 2 * r, h - 2 * r); ctx.fill(); ctx.stroke();
        } else if (g) {
          var w = (ch === ':' || ch === '.') ? Math.max(1, punct - sw) : a - sw * 1.06, dots = [];
          ctx.save(); ctx.translate(cx + (a - w) / 2, y + sw / 2); ctx.scale(w, gh); ctx.beginPath();
          g(ctx, function (u, v) { dots.push([u, v]); });
          ctx.restore();   // path was built in scaled space; stroking after restore keeps a uniform pixel width
          ctx.lineWidth = lwPx; if (!dots.length) ctx.stroke();
          for (var d = 0; d < dots.length; d++) { ctx.beginPath(); ctx.arc(cx + a / 2, y + sw / 2 + dots[d][1] * gh, lwPx * 0.52, 0, 6.2832); ctx.fill(); }
        }
        cx += a;
      }
    }
  }
  function textWidth(str, adv, punct) { var w = 0; for (var i = 0; i < str.length; i++) w += advOf(str[i], adv, punct); return w; }
  function fmtClock(t) {
    t = Math.max(0, t || 0); var ms = Math.floor(t * 1000 + 1e-6), m = Math.floor(ms / 60000), s = Math.floor(ms / 1000) % 60, r = ms % 1000;
    return (m < 10 ? '0' : '') + m + ':' + (s < 10 ? '0' : '') + s + '.' + (r < 100 ? '0' : '') + (r < 10 ? '0' : '') + r;
  }
  function ringSector(ctx, cx, cy, r0, r1, a0, a1) { // a0<a1 in degrees (canvas angles, clockwise on screen)
    ctx.beginPath(); ctx.arc(cx, cy, r1, a0 * D2R, a1 * D2R, false); ctx.arc(cx, cy, r0, a1 * D2R, a0 * D2R, true); ctx.closePath();
  }
  function drawGauge(ctx, s, k, ox) {
    var g = GEO.gauge, cx = ox + g.cx * k, cy = g.cy * k, ri = g.ri * k, ro = g.ro * k, full = g.seg * g.nseg;
    var frac = s.speedFrac != null ? s.speedFrac : (s.maxSpeed > 0 ? (s.speed || 0) / s.maxSpeed : 0); frac = Math.max(0, Math.min(1, frac));
    var lit = frac * full;
    // faint dark meter background ring
    ctx.fillStyle = 'rgba(10,8,6,0.24)'; ringSector(ctx, cx, cy, ri, ro, g.a0 + lit, g.a0 + g.seg * g.bgSeg); ctx.fill();
    ctx.strokeStyle = 'rgba(10,8,6,0.14)'; ctx.lineWidth = 1.5 * k;
    for (var j = Math.ceil(lit / g.seg + 1e-6); j <= g.bgSeg; j++) { var aa = (g.a0 + j * g.seg) * D2R; ctx.beginPath(); ctx.moveTo(cx + ri * Math.cos(aa), cy + ri * Math.sin(aa)); ctx.lineTo(cx + ro * Math.cos(aa), cy + ro * Math.sin(aa)); ctx.stroke(); }
    // lit part: thin angular slices with the measured colour ramp
    var step = 1.5;
    for (var a = 0; a < lit; a += step) {
      var a1 = Math.min(lit, a + step + 0.35), c = gaugeCol(a + step / 2);
      ctx.fillStyle = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')'; ringSector(ctx, cx, cy, ri, ro, g.a0 + a, g.a0 + a1); ctx.fill();
    }
    // radial shading: lighter inner half / darker outer rim, like the clip's flat-but-banded meter
    if (lit > 0.5) {
      var gr = ctx.createRadialGradient(cx, cy, ri, cx, cy, ro);
      gr.addColorStop(0, 'rgba(255,255,255,0.10)'); gr.addColorStop(0.5, 'rgba(255,255,255,0.0)'); gr.addColorStop(1, 'rgba(120,30,0,0.16)');
      ctx.fillStyle = gr; ringSector(ctx, cx, cy, ri, ro, g.a0, g.a0 + lit); ctx.fill();
    }
    // segment separators + outer rim ticks
    ctx.strokeStyle = 'rgba(40,14,0,0.85)'; ctx.lineWidth = 2.2 * k;
    for (var i = 1; i * g.seg < lit - 0.5; i++) { var as = (g.a0 + i * g.seg) * D2R; ctx.beginPath(); ctx.moveTo(cx + (ri - 1) * Math.cos(as), cy + (ri - 1) * Math.sin(as)); ctx.lineTo(cx + (ro + 1) * Math.cos(as), cy + (ro + 1) * Math.sin(as)); ctx.stroke(); }
    ctx.strokeStyle = 'rgba(60,20,0,0.55)'; ctx.lineWidth = 1.3 * k;
    for (var t = g.seg / 4; t < lit - 0.5; t += g.seg / 4) { if (Math.abs(t / g.seg - Math.round(t / g.seg)) < 0.01) continue; var at = (g.a0 + t) * D2R; ctx.beginPath(); ctx.moveTo(cx + (ro - 9 * k) * Math.cos(at), cy + (ro - 9 * k) * Math.sin(at)); ctx.lineTo(cx + ro * Math.cos(at), cy + ro * Math.sin(at)); ctx.stroke(); }
    // nitro meter: blue annular sector under the ring hole, grows from 123 deg towards the right with s.nitro
    var nz = GEO.nitro, nv = Math.max(0, Math.min(1, s.nitro || 0));
    if (nv > 0.004) {
      var n0 = nz.a0 - nv * nz.full, gn = ctx.createRadialGradient(cx, cy, nz.r0 * k, cx, cy, nz.r1 * k), ce = nz.colEdge, cm = nz.col;
      gn.addColorStop(0, 'rgb(' + ce[0] + ',' + ce[1] + ',' + ce[2] + ')'); gn.addColorStop(0.5, 'rgb(' + cm[0] + ',' + cm[1] + ',' + cm[2] + ')'); gn.addColorStop(1, 'rgb(' + ce[0] + ',' + ce[1] + ',' + ce[2] + ')');
      ctx.fillStyle = gn; ringSector(ctx, cx, cy, nz.r0 * k, nz.r1 * k, n0, nz.a0); ctx.fill();
    }
    // rank digit
    var rk = GEO.rank, str = String(s.rank == null ? 1 : s.rank), h = rk.h * k, adv = h * 0.95, w = textWidth(str, adv, adv * 0.5);
    glyphText(ctx, str, ox + rk.cx * k - w / 2 - 0.02 * h, rk.cy * k - h / 2, h, adv, adv * 0.5, h * 0.30, '#ffffff', 'rgba(20,16,12,0.85)', 1.6 * k, 0.74);
  }
  function drawClock(ctx, s, k, ox) {
    var c = GEO.clock, str = fmtClock(s.clock);
    glyphText(ctx, str, ox + c.left * k, c.top * k, c.h * k, c.adv * k, c.punct * k, c.sw * k, '#ffffff', 'rgba(40,40,44,0.80)', 1.5 * k);
    var l = GEO.lap, hh = l.h * k, adv = hh * 1.1;
    glyphText(ctx, String(s.lap == null ? 1 : s.lap), ox + l.x1 * k - adv * 0.4, l.top * k, hh, adv, adv * 0.5, l.sw * k, '#ffffff', 'rgba(40,40,44,0.80)', 1.4 * k, 0.76);
    glyphText(ctx, String(s.laps == null ? 1 : s.laps), ox + l.x2 * k - adv * 0.4, l.top * k, hh, adv, adv * 0.5, l.sw * k, '#ffffff', 'rgba(40,40,44,0.80)', 1.4 * k, 0.76);
    // small waving checkered flag
    var f = l.flag, fx = ox + f[0] * k, fy = f[1] * k, fw = f[2] * k, fh = f[3] * k, n = 4;
    ctx.strokeStyle = 'rgba(16,16,18,0.95)'; ctx.lineWidth = 2.2 * k; ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(fx + 1 * k, fy + 3 * k); ctx.lineTo(fx - 1.5 * k, fy + fh + 13 * k); ctx.stroke();
    ctx.save(); ctx.translate(fx + fw / 2, fy + fh / 2); ctx.rotate(-0.16); ctx.translate(-fw / 2, -fh / 2);
    ctx.fillStyle = 'rgba(20,20,22,0.9)'; ctx.fillRect(-1.5 * k, -1.5 * k, fw + 3 * k, fh + 3 * k);
    for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) { ctx.fillStyle = ((i + j) & 1) ? '#16161a' : '#ffffff'; var wob = Math.sin((i + 0.5) / n * 3.1416) * 1.6 * k; ctx.fillRect(i * fw / n, j * fh / n + wob, fw / n + 0.5, fh / n + 0.5); }
    ctx.restore();
  }
  function drawFps(ctx, s, k, W) {
    var f = GEO.fps, x0 = W / 2 + (f.x0 - 960) * k, x1 = W / 2 + (f.x1 - 960) * k;
    ctx.fillStyle = f.col; ctx.fillRect(x0, 0, x1 - x0, f.y1 * k);
    ctx.fillStyle = f.text; ctx.font = (f.px * k).toFixed(1) + 'px "Cantarell","DejaVu Sans","Noto Sans","Liberation Sans",Arial,sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    ctx.fillText(s.fpsText || ('FPS: 58/63/70 ' + String.fromCharCode(8211) + ' 390 Tsd. Dreiecke, Ping: 0 ms'), x0 + 3 * k, f.y1 * k * 0.5);
  }
  function drawChevron(ctx, k, W) { // item icon (speed-boost chevron): red apex -> orange -> yellow -> pale tips, dark outline
    var c = GEO.chev, cx = W / 2 + (c.cx - 960) * k, y0 = c.top * k, y1 = c.bottom * k, hw = c.halfW * k, ny = c.notchY * k;
    ctx.beginPath(); ctx.moveTo(cx, y0); ctx.lineTo(cx + hw, y1); ctx.lineTo(cx + hw * c.inner, y1 + 1 * k); ctx.lineTo(cx, ny); ctx.lineTo(cx - hw * c.inner, y1 + 1 * k); ctx.lineTo(cx - hw, y1); ctx.closePath();
    var g = ctx.createLinearGradient(0, y0, 0, y1);
    g.addColorStop(0, 'rgb(200,41,37)'); g.addColorStop(0.10, 'rgb(224,53,29)'); g.addColorStop(0.33, 'rgb(230,122,26)'); g.addColorStop(0.50, 'rgb(230,170,26)'); g.addColorStop(0.66, 'rgb(229,216,29)'); g.addColorStop(0.78, 'rgb(232,236,70)'); g.addColorStop(1, 'rgb(252,250,225)');
    ctx.lineJoin = 'round'; ctx.strokeStyle = 'rgba(30,18,10,0.9)'; ctx.lineWidth = 5 * k; ctx.stroke(); ctx.fillStyle = g; ctx.fill();
  }
  function drawMinimap(ctx, s, k) {
    var mm = s.minimap || {}, b = mm.box || GEO.minimap.box, x0 = b[0] * k, y0 = b[1] * k, w = (b[2] - b[0]) * k, h = (b[3] - b[1]) * k;
    var lines = mm.lines || (mm.pts ? [mm.pts.concat([mm.pts[0]])] : []);
    ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.strokeStyle = GEO.minimap.col; ctx.lineWidth = GEO.minimap.lw * k;
    ctx.beginPath(); // one path for all strokes so overlaps do not double the alpha
    for (var i = 0; i < lines.length; i++) { var L = lines[i]; for (var j = 0; j < L.length; j++) { var x = x0 + L[j][0] * w, y = y0 + L[j][1] * h; if (j) ctx.lineTo(x, y); else ctx.moveTo(x, y); } }
    ctx.stroke();
    if (mm.start) { // start/finish marker: short red bar on the line
      var sx = x0 + mm.start[0] * w, sy = y0 + mm.start[1] * h, sa = mm.start[2] || 0.9;
      ctx.save(); ctx.translate(sx, sy); ctx.rotate(sa); ctx.fillStyle = 'rgba(200,30,40,0.9)'; ctx.fillRect(-5.5 * k, -2.6 * k, 11 * k, 5.2 * k); ctx.restore();
    }
    if (s.player) { // player marker: small purple bird head with eyes and beak
      var px = x0 + s.player[0] * w, py = y0 + s.player[1] * h, r = 7.2 * k;
      ctx.fillStyle = 'rgb(170,118,206)'; ctx.beginPath(); ctx.ellipse(px - 1.5 * k, py - 1 * k, r * 0.9, r * 1.45, 0.1, 0, 6.2832); ctx.fill();
      ctx.fillStyle = 'rgb(126,82,170)'; ctx.beginPath(); ctx.ellipse(px - 3.2 * k, py + 1.5 * k, r * 0.5, r * 1.0, 0.1, 0, 6.2832); ctx.fill();
      ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(px + 1.0 * k, py - 5.5 * k, 2.6 * k, 0, 6.2832); ctx.arc(px + 5.0 * k, py - 4.5 * k, 2.4 * k, 0, 6.2832); ctx.fill();
      ctx.fillStyle = '#101014'; ctx.beginPath(); ctx.arc(px + 1.6 * k, py - 5.2 * k, 1.1 * k, 0, 6.2832); ctx.arc(px + 5.4 * k, py - 4.3 * k, 1.0 * k, 0, 6.2832); ctx.fill();
      ctx.fillStyle = 'rgb(240,120,30)'; ctx.beginPath(); ctx.moveTo(px + 2.5 * k, py - 1.5 * k); ctx.lineTo(px + 9.5 * k, py + 1.0 * k); ctx.lineTo(px + 3.0 * k, py + 2.8 * k); ctx.closePath(); ctx.fill();
    }
  }
  function drawKartIcon(ctx, k) { // top-left rank-list icon: translucent lilac bird head (measured: x 20..62, y 16..77 at 1080p, ~55% opaque)
    var cx = 41 * k, cy = 48 * k;
    ctx.save(); ctx.globalAlpha = 0.58;
    ctx.fillStyle = 'rgb(214,150,196)'; ctx.beginPath(); ctx.moveTo(cx - 12 * k, cy - 20 * k); ctx.lineTo(cx - 9 * k, cy - 34 * k); ctx.lineTo(cx - 2 * k, cy - 25 * k); ctx.lineTo(cx + 3 * k, cy - 33 * k); ctx.lineTo(cx + 6 * k, cy - 22 * k); ctx.closePath(); ctx.fill();   // tuft
    ctx.fillStyle = 'rgb(168,130,204)'; ctx.beginPath(); ctx.ellipse(cx, cy + 2 * k, 20 * k, 27 * k, 0, 0, 6.2832); ctx.fill();
    ctx.fillStyle = 'rgb(132,96,172)'; ctx.beginPath(); ctx.ellipse(cx - 7 * k, cy + 12 * k, 10 * k, 15 * k, 0.15, 0, 6.2832); ctx.fill();
    ctx.globalAlpha = 0.8;
    ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(cx + 4 * k, cy - 7 * k, 8 * k, 0, 6.2832); ctx.arc(cx + 16 * k, cy - 5 * k, 7.2 * k, 0, 6.2832); ctx.fill();
    ctx.fillStyle = '#15151a'; ctx.beginPath(); ctx.arc(cx + 6.5 * k, cy - 5.5 * k, 3 * k, 0, 6.2832); ctx.arc(cx + 17.5 * k, cy - 4 * k, 2.8 * k, 0, 6.2832); ctx.fill();
    ctx.fillStyle = 'rgb(236,128,40)'; ctx.beginPath(); ctx.moveTo(cx + 3 * k, cy + 3 * k); ctx.lineTo(cx + 24 * k, cy + 6 * k); ctx.lineTo(cx + 14 * k, cy + 20 * k); ctx.closePath(); ctx.fill();
    ctx.restore();
  }
  function draw(ctx, s, W, H) {
    s = s || {}; var k = H / 1080, ox = W - 1920 * k;   // right-anchored elements shift with the width
    ctx.save();
    drawMinimap(ctx, s, k);
    if (s.kartIcon !== false) drawKartIcon(ctx, k);
    drawGauge(ctx, s, k, ox);
    drawClock(ctx, s, k, ox);
    if (s.fpsText !== null) drawFps(ctx, s, k, W);
    if (s.item === 'zipper' || (s.item === undefined && s.chevron !== false)) drawChevron(ctx, k, W);
    ctx.restore();
  }
  var HUD = { draw: draw, GEO: GEO, fmtClock: fmtClock, loopPoint: loopPoint };   // loopPoint(minimap.pts, fractionalIndex) -> [u,v]
  if (typeof module !== 'undefined' && module.exports) module.exports = HUD;
  root.HUD = HUD;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
