/* Rebuild of the opening of SuperTux "Welcome to Antarctica", made from a gameplay clip alone.
 * Everything here (level, physics constants, sprites) was measured from / redrawn after the clip;
 * no code, data or art of the original game is used. Pure state + step(state,input) + render(ctx,state).
 * Works in a browser (index.html) and in Node (tools/render.js with a canvas implementation). */
(function (root) {
  'use strict';
  var W = 1280, H = 800, TILE = 32, DT = 1 / 60, LEVEL_W = 2400, GROUND_Y = 608;

  // ---- constants measured from the clip (px, s). See README / metrics.json for how each was measured.
  var P = {
    RUN_MAX: 333,        // top run speed px/s
    WALK_KICK: 100,      // speed given instantly when starting to walk
    ACC: 470,            // ground/air acceleration px/s^2 (closed-loop scan 350..580: 470 fits the clip best)
    FRICTION: 520,       // deceleration with no direction held
    SKID: 1000,          // deceleration when reversing
    GRAV: 1076,          // gravity px/s^2
    JUMP_V: 560,         // jump take-off speed (slow)
    JUMP_V_RUN: 604,     // jump take-off speed when running fast
    JUMP_RUN_THRESH: 250,
    EARLY_FACTOR: 3.0,   // gravity multiplier while rising after jump released
    VY_MAX: 830,
    STOMP_BOUNCE: 311,
    STOMP_BOUNCE_HELD: 560,
    BACKFLIP_V: 600,       // backflip take-off speed (clip: blob centre peaks 33.5 frames after take-off, ~169 px up)
    BACKFLIP_GRAV: 1.0,    // gravity multiplier during the backflip (a parabola fit to the clip's blob centre gives ordinary gravity)
    BACKFLIP_VX: 92,       // backwards drift during the flip (the clip's camera moves 2.75 px/frame from the first flight frame)
    BACKFLIP_DELAY: 0,
    ENEMY_SPEED: 85,
    ENEMY_ACT_DIST: 1290,
    EGG_SPEED: 105,
    EGG_RISE: 50.5,
    SQUISH_TIME: 1.85,
    MSG_TIME: 2.1,
    CAM_K: 1.8, CAM_L: 514, CAM_R: 765,     // Tux sits at screen x 514 going right, 765 going left (tracked blob centre in the clip: 513.5 / 765)
    TUX_W: 24              // width of Tux's collision box
  };

  function mkBlock(col, row, type, content) {
    return { x: col * TILE, y: row * TILE, type: type, content: content || null, bounce: 0, alive: true };
  }
  function mkCoin(col, row) { return { x: col * TILE, y: row * TILE, alive: true }; }

  function newState() {
    var s = {
      frame: 0,
      tux: { x: 108 - P.TUX_W / 2, y: GROUND_Y - 31, w: P.TUX_W, h: 31, vx: 0, vy: 0, onGround: true, facing: 1, big: false,
             duck: false, jumping: false, early: false, backflip: 0, bfDir: 0, walkPhase: 0, dead: 0, inv: 0, grow: 0 },
      prevJump: false,
      cam: 0, coins: 100, coinsShown: 100, lastInc: -99, stomps: 0, msgCount: 0,
      solids: [ { x: 0, y: GROUND_Y, w: LEVEL_W, h: H - GROUND_Y },
                { x: 1728, y: 544, w: 128, h: 64 },
                { x: 2176, y: 480, w: 128, h: 128 } ],
      blocks: [],
      coinsList: [],
      enemies: [
        { kind: 'pink', x: 1088, y: GROUND_Y - 32, w: 32, h: 32, vx: 0, vy: 0, dir: -1, active: false, state: 'walk', t: 0 },
        { kind: 'snow', x: 1696, y: GROUND_Y - 32, w: 32, h: 32, vx: 0, vy: 0, dir: -1, active: false, state: 'walk', t: 0 },
        { kind: 'snow', x: 1990, y: GROUND_Y - 32, w: 32, h: 32, vx: 0, vy: 0, dir: -1, active: false, state: 'walk', t: 0 }
      ],
      items: [],      // eggs
      fx: [],         // bouncy coins, crate pieces
      msg: null,      // {x,y,t}
      events: []      // events of the current frame (for logging / sound)
    };
    var r1 = ['info', 'crate', 'bonus', 'crate', 'bonus', 'crate', 'bonus'];
    var r2 = ['bonus', 'crate', 'info', 'crate', 'bonus', 'crate', 'bonus'];
    for (var i = 0; i < 7; i++) s.blocks.push(mkBlock(12 + i, 15, r1[i], r1[i] === 'bonus' ? 'coin' : null));
    for (i = 0; i < 7; i++) s.blocks.push(mkBlock(40 + i, 15, r2[i], r2[i] === 'bonus' ? (i === 0 ? 'egg' : 'coin') : null));
    for (i = 41; i <= 45; i++) s.coinsList.push(mkCoin(i, 13));
    for (i = 54; i <= 57; i++) s.coinsList.push(mkCoin(i, 15));
    for (i = 68; i <= 71; i++) s.coinsList.push(mkCoin(i, 13));
    return s;
  }

  function overlap(a, b) { return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y; }
  function eachSolid(s, fn) {
    var i, b;
    for (i = 0; i < s.solids.length; i++) fn(s.solids[i], null);
    for (i = 0; i < s.blocks.length; i++) { b = s.blocks[i]; if (b.alive) fn({ x: b.x, y: b.y, w: TILE, h: TILE }, b); }
  }
  // move a body along one axis and resolve against solids; returns list of touched blocks + flags
  function moveBody(s, o, dx, dy) {
    var res = { hitL: false, hitR: false, hitTop: false, hitBottom: false, headBlocks: [] };
    if (dx !== 0) {
      o.x += dx;
      eachSolid(s, function (r) {
        if (overlap(o, r)) { if (dx > 0) { o.x = r.x - o.w; res.hitR = true; } else { o.x = r.x + r.w; res.hitL = true; } }
      });
      if (o.x < 0) { o.x = 0; res.hitL = true; }
      if (o.x + o.w > LEVEL_W) { o.x = LEVEL_W - o.w; res.hitR = true; }
    }
    if (dy !== 0) {
      o.y += dy;
      var hits = [];
      eachSolid(s, function (r, b) { if (overlap(o, r)) hits.push([r, b]); });
      for (var i = 0; i < hits.length; i++) {
        var r = hits[i][0], b = hits[i][1];
        if (dy > 0) { if (o.y + o.h > r.y) { o.y = r.y - o.h; } res.hitBottom = true; }
        else { if (o.y < r.y + r.h) { o.y = r.y + r.h; } res.hitTop = true; if (b) res.headBlocks.push(b); }
      }
    }
    return res;
  }

  function hitBlock(s, b) {
    var t = s.tux;
    if (b.type === 'bonus') {
      b.bounce = 1;
      if (b.content === 'coin') {
        s.coins++; s.fx.push({ kind: 'coin', x: b.x, y: b.y - 16, vy: -340, t: 0 });
        s.events.push({ e: 'bonus_coin', x: b.x });
      } else if (b.content === 'egg') {
        s.items.push({ kind: 'egg', x: b.x, y: b.y, w: 32, h: 32, vx: 0, vy: 0, rise: 32, dir: 1 });
        s.events.push({ e: 'egg_spawn', x: b.x });
      }
      b.type = 'empty'; b.content = null;
      s.events.push({ e: 'block_empty', x: b.x });
    } else if (b.type === 'crate') {
      if (t.big) {
        b.alive = false; s.fx.push({ kind: 'ghost', x: b.x, y: b.y, t: 0 });      // the breaking crate stays visible for 7 frames
        for (var k = 0; k < 4; k++) s.fx.push({ kind: 'piece', x: b.x + 8 + (k % 2) * 16, y: b.y + 8 + (k >> 1) * 16,
          vx: (k % 2 ? 1 : -1) * (40 + 40 * (k >> 1)), vy: -330 - 90 * (1 - (k >> 1)), t: 0 });
        s.events.push({ e: 'crate_break', x: b.x });
      } else { b.bounce = 1; s.events.push({ e: 'block_bump', x: b.x }); }
    } else if (b.type === 'info') {
      b.bounce = 1;
      s.msgCount++;
      if (!s.msg) s.msg = { x: b.x + 16, y: b.y, t: P.MSG_TIME, known: b.x === 42 * TILE };
      s.events.push({ e: 'info', x: b.x });
    } else if (b.type === 'empty') { b.bounce = 1; s.events.push({ e: 'block_bump', x: b.x }); }
  }

  function setTuxHeight(s, h) {
    var t = s.tux, bottom = t.y + t.h;
    t.h = h; t.y = bottom - h;
  }
  function canStandUp(s) {
    var t = s.tux, probe = { x: t.x, y: t.y + t.h - 62, w: t.w, h: 62 }, ok = true;
    eachSolid(s, function (r) { if (overlap(probe, r)) ok = false; });
    return ok;
  }

  function stepTux(s, inp) {
    var t = s.tux, dir = (inp.right ? 1 : 0) - (inp.left ? 1 : 0), jumpPressed = inp.jump && !s.prevJump;
    if (t.dead > 0) {            // death animation: pop up, fall off screen
      t.dead += DT; t.vy += P.GRAV * DT; t.y += t.vy * DT; return;
    }
    if (t.inv > 0) t.inv -= DT;
    if (t.grow > 0) t.grow -= DT;
    // duck (big Tux only, on ground)
    if (t.big && t.onGround && !t.backflip) {
      if (inp.down && !t.duck) { t.duck = true; setTuxHeight(s, 31); }
      else if (!inp.down && t.duck && canStandUp(s)) { t.duck = false; setTuxHeight(s, 62); }
    }
    // horizontal
    if (t.backflip) {
      t.backflip += DT;
      t.vx = t.backflip > P.BACKFLIP_DELAY ? t.bfDir * P.BACKFLIP_VX : 0;
    } else if (t.duck && t.onGround) {
      var f0 = P.FRICTION * DT; t.vx = Math.abs(t.vx) <= f0 ? 0 : t.vx - Math.sign(t.vx) * f0;
      if (dir) t.facing = dir;
    } else if (dir !== 0) {
      t.facing = dir;
      if (t.vx * dir < 0) { t.vx += dir * P.SKID * DT; }
      else {
        if (Math.abs(t.vx) < P.WALK_KICK) t.vx = dir * P.WALK_KICK;
        t.vx += dir * P.ACC * DT;
      }
      if (Math.abs(t.vx) > P.RUN_MAX) t.vx = Math.sign(t.vx) * P.RUN_MAX;
    } else {
      var f = P.FRICTION * DT; t.vx = Math.abs(t.vx) <= f ? 0 : t.vx - Math.sign(t.vx) * f;
    }
    // jump / backflip
    if (jumpPressed && t.onGround) {
      if (t.duck && t.big) {
        t.vy = -P.BACKFLIP_V; t.backflip = DT; t.bfDir = -t.facing; t.vx = 0;
        s.events.push({ e: 'backflip' });
      } else {
        t.vy = -(Math.abs(t.vx) > P.JUMP_RUN_THRESH ? P.JUMP_V_RUN : P.JUMP_V);
        s.events.push({ e: 'jump' });
      }
      t.jumping = true; t.early = false; t.onGround = false;
    }
    if (t.jumping && !inp.jump && t.vy < 0 && !t.backflip) t.early = true;
    if (t.vy >= 0) { t.early = false; }
    t.vy += P.GRAV * (t.backflip ? P.BACKFLIP_GRAV : t.early ? P.EARLY_FACTOR : 1) * DT;
    if (t.vy > P.VY_MAX) t.vy = P.VY_MAX;
    // move
    var r = moveBody(s, t, t.vx * DT, 0);
    if (r.hitL || r.hitR) t.vx = 0;
    var wasGround = t.onGround;
    r = moveBody(s, t, 0, t.vy * DT);
    t.onGround = false;
    if (r.hitBottom) {
      t.onGround = true; t.vy = 0; t.jumping = false;
      if (t.backflip) { t.backflip = 0; if (!inp.down && canStandUp(s)) { t.duck = false; setTuxHeight(s, 62); } }
      if (!wasGround) s.events.push({ e: 'land' });
    }
    if (r.hitTop) {
      t.vy = 0; t.early = false;
      // every block whose span overlaps Tux gets hit
      var done = [];
      for (var i = 0; i < r.headBlocks.length; i++) if (done.indexOf(r.headBlocks[i]) < 0) { done.push(r.headBlocks[i]); hitBlock(s, r.headBlocks[i]); }
      s.events.push({ e: 'bonk' });
    }
    if (t.onGround && Math.abs(t.vx) > 1) t.walkPhase += Math.abs(t.vx) * DT / 44; else if (t.onGround) t.walkPhase = 0;
    // coins
    for (i = 0; i < s.coinsList.length; i++) {
      var c = s.coinsList[i];
      if (c.alive && overlap(t, { x: c.x, y: c.y + 2, w: 32, h: 28 })) {      // reach measured in the clip: the coin's whole 32 px tile
        c.alive = false; s.coins++; s.events.push({ e: 'coin', x: c.x, y: c.y });
      }
    }
    // items
    for (i = s.items.length - 1; i >= 0; i--) {
      var it = s.items[i];
      if (it.rise <= 20 && overlap(t, it)) {
        s.items.splice(i, 1);
        if (!t.big) { t.big = true; t.grow = 0.36; setTuxHeight(s, 62); }
        s.events.push({ e: 'grow' });
      }
    }
    // enemies
    for (i = 0; i < s.enemies.length; i++) {
      var e = s.enemies[i];
      if (e.state !== 'walk' || !overlap(t, e)) continue;
      if (t.vy > 0 && t.y + t.h < e.y + 20) {
        e.state = 'squished'; e.t = P.SQUISH_TIME; s.stomps++;
        t.vy = -(inp.jump ? P.STOMP_BOUNCE_HELD : P.STOMP_BOUNCE); t.jumping = !!inp.jump; t.early = false;
        t.y = e.y - t.h;
        s.events.push({ e: 'stomp', kind: e.kind, x: e.x });
      } else if (t.inv <= 0) {
        if (t.big) {
          t.big = false; t.duck = false; t.backflip = 0; setTuxHeight(s, 31); t.inv = 1.5; s.events.push({ e: 'hurt' });
        } else { t.dead = DT; t.vy = -520; t.vx = 0; s.events.push({ e: 'death' }); }
      }
    }
  }

  function stepWorld(s) {
    var i, t = s.tux, tcx = t.x + t.w / 2;
    for (i = 0; i < s.blocks.length; i++) if (s.blocks[i].bounce > 0) s.blocks[i].bounce = Math.max(0, s.blocks[i].bounce - DT / 0.2);
    for (i = s.enemies.length - 1; i >= 0; i--) {
      var e = s.enemies[i];
      if (e.state === 'squished') { e.t -= DT; if (e.t <= 0) s.enemies.splice(i, 1); continue; }
      if (!e.active) { if (e.x - tcx < P.ENEMY_ACT_DIST) e.active = true; else continue; }
      e.vy += P.GRAV * DT;
      var r = moveBody(s, e, e.dir * P.ENEMY_SPEED * DT, 0);
      if (r.hitL) e.dir = 1; if (r.hitR) e.dir = -1;
      r = moveBody(s, e, 0, e.vy * DT);
      if (r.hitBottom || r.hitTop) e.vy = 0;
      e.t += DT;
    }
    for (i = s.items.length - 1; i >= 0; i--) {
      var it = s.items[i];
      if (it.rise > 0) { var d = P.EGG_RISE * DT; it.rise -= d; it.y -= d; continue; }
      it.vy += P.GRAV * DT;
      // temporarily exclude nothing: eggs collide with blocks like other bodies
      var r2 = moveBody(s, it, it.dir * P.EGG_SPEED * DT, 0);
      if (r2.hitL) it.dir = 1; if (r2.hitR) it.dir = -1;
      r2 = moveBody(s, it, 0, it.vy * DT);
      if (r2.hitBottom || r2.hitTop) it.vy = 0;
    }
    for (i = s.fx.length - 1; i >= 0; i--) {
      var p = s.fx[i]; p.t += DT;
      if (p.kind === 'coin') { p.vy += 620 * DT; p.y += p.vy * DT; if (p.t > 0.45) s.fx.splice(i, 1); }
      else if (p.kind === 'ghost') { if (p.t > 0.125) s.fx.splice(i, 1); }
      else { p.vy += P.GRAV * DT; p.x += p.vx * DT; p.y += p.vy * DT; if (p.t > 0.42) s.fx.splice(i, 1); }
    }
    if (s.msg) { s.msg.t -= DT; if (s.msg.t <= 0) s.msg = null; }
    // the counter in the corner counts up one step at a time, at most one step every 3 frames (seen in the clip when two
    // coins are taken in the same frame)
    if (s.coinsShown < s.coins && s.frame - s.lastInc >= 3) { s.coinsShown++; s.lastInc = s.frame; s.events.push({ e: 'score', v: s.coinsShown }); }
  }

  function stepCamera(s, prevCx) {
    var t = s.tux, cx = t.x + t.w / 2, dx = cx - prevCx, cam = s.cam;
    if (t.dead > 0) return;
    if (dx > 0 && cx - cam > P.CAM_L) cam = Math.min(cam + P.CAM_K * dx, cx - P.CAM_L);
    else if (dx < 0 && cx - cam < P.CAM_R) cam = Math.max(cam + P.CAM_K * dx, cx - P.CAM_R);
    if (cx - cam > P.CAM_R) cam = cx - P.CAM_R;
    if (cx - cam < P.CAM_L) cam = cx - P.CAM_L;
    s.cam = Math.max(0, Math.min(LEVEL_W - W, cam));
  }

  function step(s, inp) {
    s.events = [];
    var prevCx = s.tux.x + s.tux.w / 2;
    stepTux(s, inp);
    stepWorld(s);
    stepCamera(s, prevCx);
    s.prevJump = !!inp.jump;
    s.frame++;
    return s;
  }

  // =====================================================================================
  // Rendering: every sprite is drawn with canvas paths (no bitmaps from the clip or the game)
  // =====================================================================================
  var R = null; // render cache
  function rgb(r, g, b) { return 'rgb(' + r + ',' + g + ',' + b + ')'; }
  function ell(c, x, y, rx, ry, rot) { c.beginPath(); c.ellipse(x, y, rx, ry, rot || 0, 0, Math.PI * 2); }
  function rrect(c, x, y, w, h, r) {
    c.beginPath(); c.moveTo(x + r, y); c.lineTo(x + w - r, y); c.quadraticCurveTo(x + w, y, x + w, y + r);
    c.lineTo(x + w, y + h - r); c.quadraticCurveTo(x + w, y + h, x + w - r, y + h); c.lineTo(x + r, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - r); c.lineTo(x, y + r); c.quadraticCurveTo(x, y, x + r, y); c.closePath();
  }
  function poly(c, pts) { c.beginPath(); c.moveTo(pts[0][0], pts[0][1]); for (var i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]); c.closePath(); }

  function buildCache(makeCanvas) {
    R = { makeCanvas: makeCanvas };
    // --- ice tile (32x32, exactly periodic in the clip). A vector redraw: about thirty "/" strokes whose end points, widths
    //     and three tones were read off a 12x zoom of the clip's tile (a long thin line, a thick dark diamond, a blob on
    //     the left edge that wraps around, pale elongated patches). No pixels are copied; colours are the clip's deciles.
    var ice = makeCanvas(32, 32), c = ice.getContext('2d');
    c.fillStyle = rgb(150, 248, 249); c.fillRect(0, 0, 32, 32);
    c.lineCap = 'round';
    function st(x1, y1, x2, y2, w, col) {          // stroke drawn with wrap-around so the tile stays seamless
      c.strokeStyle = col; c.lineWidth = w;
      for (var ox = -32; ox <= 32; ox += 32) for (var oy = -32; oy <= 32; oy += 32) {
        c.beginPath(); c.moveTo(x1 + ox + 0.5, y1 + oy + 0.5); c.lineTo(x2 + ox + 0.5, y2 + oy + 0.5); c.stroke();   // +0.5: coordinates below are pixel indices
      }
    }
    var LT = rgb(198, 254, 251), MD = rgb(104, 218, 242), DK = rgb(50, 172, 230), i;
    var light = [[3.5, 5.5, 6, -3, 7], [12.5, 5.5, 16.5, 1.5, 4], [9, 11.5, 11.5, 9.5, 3.4], [30, 30, 33, 25, 4], [18.5, 24, 19.5, 23, 2.2], [23.5, 5.2, 24.5, 4.8, 1.8]];
    var mid = [[8, 18.6, 13.2, 12.6, 2], [3.8, 22, 8, 18.6, 2.2], [2.8, 28.2, 4.2, 25.8, 1.4], [22.3, 3.2, 26.8, -0.6, 1.4], [9, 35, 16.5, 27.5, 1.2], [16, 27.8, 21, 26.8, 1.8],
               [27.5, 18.5, 31.5, 14, 3], [1.6, 12.2, 6, 6.6, 1.8], [28.3, 7.5, 30, 5, 2.2], [17.5, 30.5, 20, 28.8, 1.6], [22, 16.3, 25.2, 12.8, 1.2],
               [0.5, 14.6, 4.2, 13.6, 1.4]];
    // [x1, y1, x2, y2, width, halo]: halo = extra width of a mid-tone fringe around the big dark shapes
    var dark = [[13, 26.5, 14.5, 19.6, 5.2, 1], [9, 29.6, 11.6, 27, 2, 0], [15.2, 19.2, 19.6, 14.6, 2.3, 0.3], [20.3, 13.6, 21.6, 10.4, 2, 0], [21.6, 10.4, 24.3, 8.2, 1.7, 0],
                [19.2, 7.8, 20.7, 4.5, 3.2, 0.8], [14, 12.4, 15.6, 10, 2, 0], [15.6, 10, 18, 8.8, 1.8, 0], [4.8, 22.3, 6, 20.8, 1.8, 0], [9.4, 17, 10.2, 15.6, 1.4, 0],
                [0.2, 18.6, 2.8, 15.2, 3.2, 0.8], [-2, 21.4, 0.2, 18.6, 1.6, 0], [21, 26.6, 24.4, 21.6, 1.6, 0], [27, 17.4, 28.2, 13.2, 1.6, 0], [27.3, 10.3, 28.3, 8.2, 2.6, 0.8],
                [15.2, 28.6, 16, 28, 2, 0], [18.8, 30.2, 19.4, 29.6, 1.6, 0]];
    for (i = 0; i < light.length; i++) st(light[i][0], light[i][1], light[i][2], light[i][3], light[i][4], LT);
    for (i = 0; i < mid.length; i++) st(mid[i][0], mid[i][1], mid[i][2], mid[i][3], mid[i][4], MD);
    for (i = 0; i < dark.length; i++) if (dark[i][5]) st(dark[i][0], dark[i][1], dark[i][2], dark[i][3], dark[i][4] + 2 * dark[i][5], MD);
    for (i = 0; i < dark.length; i++) st(dark[i][0], dark[i][1], dark[i][2], dark[i][3], dark[i][4], DK);
    R.ice = ice;
    // --- mountains (parallax 0.5 layer). Skyline and light/shade regions are polygons whose corners were read off the
    //     clip's parallax-compensated panorama; six flat tones measured there. Drawn at quarter size and scaled up, which
    //     gives the soft painted edges.
    var MW = 1900, MH = 620, m = makeCanvas(MW / 4, MH / 4); c = m.getContext('2d'); c.scale(0.25, 0.25);
    var LIT = rgb(221, 238, 242), MID = rgb(212, 232, 242), SOFT = rgb(200, 223, 236), DEEP = rgb(186, 216, 233),
        BRIGHT = rgb(230, 241, 243), FRONT = rgb(223, 237, 243), FLANK = rgb(216, 235, 243), RIM = rgb(198, 224, 240);
    function fillPoly(col, pts) { c.fillStyle = col; poly(c, pts); c.fill(); }
    var SIL = [[-10, 350], [20, 352], [45, 345], [60, 335], [80, 322], [100, 308], [120, 298], [140, 287], [160, 273], [180, 265], [200, 256], [220, 245], [240, 233],
      [260, 222], [280, 211], [300, 202], [320, 196], [340, 194], [360, 196], [380, 205], [400, 215], [420, 226], [440, 237], [460, 248], [480, 260], [500, 273],
      [520, 283], [540, 299], [560, 313], [580, 325], [600, 332], [620, 339], [640, 351], [660, 358], [690, 370], [700, 376],
      [745, 372], [760, 364], [790, 354], [832, 340], [868, 326], [900, 312], [932, 300], [955, 296], [980, 303], [1000, 306], [1040, 314], [1080, 328], [1100, 336],
      [1140, 355], [1165, 363], [1185, 360],
      [1200, 348], [1240, 340], [1290, 332], [1335, 322], [1365, 310], [1400, 296], [1440, 283], [1480, 273], [1500, 274], [1540, 280], [1560, 286], [1580, 292],
      [1600, 298], [1620, 310], [1640, 316], [1660, 321], [1700, 325], [1720, 332],
      [1740, 320], [1760, 310], [1780, 301], [1800, 291], [1840, 276], [1900, 258], [1900, 620], [-10, 620]];
    // hazy rim: the outline at half opacity, then everything else clipped to the outline moved 7 px down
    c.globalAlpha = 0.5; fillPoly(MID, SIL); c.globalAlpha = 1;
    c.save(); c.beginPath(); c.moveTo(SIL[0][0], SIL[0][1] + 7);
    for (var q = 1; q < SIL.length; q++) c.lineTo(SIL[q][0], SIL[q][1] + (q < SIL.length - 2 ? 7 : 0));
    c.closePath(); c.clip();
    fillPoly(MID, SIL);
    fillPoly(LIT, [[60, 335], [80, 322], [100, 308], [120, 298], [140, 287], [160, 273], [180, 265], [200, 256], [220, 245], [240, 233], [260, 222], [280, 211],
      [300, 202], [320, 196], [340, 194], [360, 197], [375, 215], [375, 340], [350, 360], [330, 372], [300, 392], [255, 405], [225, 400], [215, 345], [180, 330],
      [150, 335], [120, 345], [105, 380], [80, 400], [40, 425], [-10, 435], [-10, 352], [20, 353], [45, 346]]);
    fillPoly(SOFT, [[345, 194], [360, 196], [380, 205], [400, 215], [420, 226], [440, 237], [460, 248], [480, 260], [500, 273], [520, 283], [540, 299], [560, 313],
      [580, 325], [590, 335], [560, 326], [480, 322], [420, 325], [375, 335], [375, 215]]);
    fillPoly(DEEP, [[375, 335], [420, 325], [480, 322], [560, 326], [590, 335], [690, 380], [705, 396], [728, 410], [760, 424], [795, 438], [845, 452], [880, 466], [905, 480],
      [1010, 545], [1090, 600], [1090, 620], [250, 620], [260, 592], [285, 550], [300, 500], [315, 452], [345, 400]]);
    fillPoly(RIM, [[588, 329], [620, 339], [660, 358], [700, 376], [688, 384], [650, 368], [610, 350], [584, 338]]);
    fillPoly(FLANK, [[690, 380], [700, 376], [745, 372], [760, 364], [790, 354], [832, 342], [1045, 372], [1050, 395], [1065, 410], [1050, 470], [1030, 540], [1010, 545],
      [905, 480], [880, 466], [845, 452], [795, 438], [760, 424], [728, 410], [705, 396]]);
    fillPoly(BRIGHT, [[832, 342], [868, 327], [900, 313], [932, 301], [955, 297], [985, 306], [1010, 318], [1030, 340], [1045, 372], [1050, 395], [1030, 415], [1015, 432],
      [960, 422], [900, 402], [840, 392], [795, 374], [806, 354]]);
    fillPoly(DEEP, [[1095, 394], [1190, 396], [1215, 410], [1275, 438], [1335, 452], [1335, 480], [1275, 508], [1215, 536], [1150, 565], [1100, 600], [1090, 620], [1000, 620],
      [1010, 545], [1030, 540], [1050, 470], [1065, 410]]);
    fillPoly(LIT, [[1335, 324], [1365, 311], [1400, 297], [1440, 284], [1480, 274], [1500, 275], [1540, 281], [1560, 287], [1580, 293], [1600, 299], [1620, 311], [1600, 330],
      [1545, 345], [1520, 362], [1490, 380], [1460, 372], [1440, 345], [1400, 338], [1380, 345], [1350, 340]]);
    fillPoly(DEEP, [[1540, 348], [1600, 343], [1665, 348], [1695, 358], [1665, 378], [1635, 392], [1575, 402], [1545, 416], [1500, 432], [1462, 430], [1462, 392], [1490, 378], [1515, 362]]);
    fillPoly(LIT, [[1720, 334], [1740, 320], [1760, 310], [1780, 301], [1800, 291], [1840, 276], [1900, 258], [1900, 400], [1760, 400], [1700, 356]]);
    fillPoly(FRONT, [[1700, 356], [1665, 378], [1635, 392], [1575, 402], [1545, 420], [1520, 438], [1485, 452], [1450, 466], [1420, 480], [1385, 494], [1350, 508], [1320, 518],
      [1290, 526], [1255, 532], [1215, 538], [1150, 567], [1100, 602], [1095, 620], [1900, 620], [1900, 384], [1760, 374]]);
    c.restore();
    R.mtn = m; R.mtnW = MW;
    R.sprites = {};
  }

  function drawSky(c) {
    var g = c.createLinearGradient(0, 0, 0, 620);
    g.addColorStop(0, rgb(114, 180, 209)); g.addColorStop(0.5, rgb(160, 211, 231)); g.addColorStop(1, rgb(206, 240, 252));
    c.fillStyle = g; c.fillRect(0, 0, W, H);
  }
  function drawCloud(c, x, y, w, h) {
    // lumpy cumulus: many small lobes, pale blue-grey underside and inner shadows (bbox measured in the clip: 125 x 57)
    if (x > W + 10 || x + w < -10) return;
    var L = [[0.5, 0.45, 0.2], [0.2, 0.56, 0.16], [0.8, 0.54, 0.16], [0.33, 0.36, 0.16], [0.64, 0.34, 0.17], [0.4, 0.64, 0.15], [0.62, 0.64, 0.15], [0.1, 0.6, 0.09], [0.91, 0.58, 0.08]];
    var i;
    c.fillStyle = rgb(196, 222, 236);
    for (i = 0; i < L.length; i++) { ell(c, x + L[i][0] * w, y + L[i][1] * h + 1.5, L[i][2] * w, L[i][2] * w * 0.8); c.fill(); }
    c.fillStyle = rgb(247, 251, 251);
    for (i = 0; i < L.length; i++) { ell(c, x + L[i][0] * w - 1, y + L[i][1] * h - 1.5, L[i][2] * w * 0.9, L[i][2] * w * 0.7); c.fill(); }
    c.fillStyle = 'rgba(214,232,242,0.5)';
    ell(c, x + 0.46 * w, y + 0.68 * h, 0.16 * w, 0.06 * w, 0.1); c.fill(); ell(c, x + 0.72 * w, y + 0.6 * h, 0.1 * w, 0.045 * w, -0.2); c.fill();
    ell(c, x + 0.26 * w, y + 0.6 * h, 0.09 * w, 0.04 * w, 0.3); c.fill();
  }
  function drawSnowCap(c, x0, x1, top, overhang, round) {
    // rows measured in the clip (ground top = 608): thin black outline at 600, white snow 602-610, blue shade 611-617, thin dark line at 618
    var a = x0 - overhang, b = x1 + overhang, r = (overhang || round) ? 9 : 0.01;
    c.fillStyle = rgb(24, 30, 34); rrect(c, a - 1.5, top - 8.6, b - a + 3, 20.2, r + 1); c.fill();
    var g = c.createLinearGradient(0, top - 7, 0, top + 10);
    g.addColorStop(0, rgb(245, 247, 245)); g.addColorStop(0.36, rgb(226, 238, 239)); g.addColorStop(0.5, rgb(214, 232, 241));
    g.addColorStop(0.64, rgb(184, 217, 237)); g.addColorStop(0.78, rgb(148, 195, 227)); g.addColorStop(1, rgb(148, 196, 230));
    c.fillStyle = g; rrect(c, a, top - 7, b - a, 17, r); c.fill();
  }
  function drawIce(c, x, y, w, h) {       // ice body: periodic tile anchored to the world, darker right under the snow
    c.fillStyle = c.createPattern(R.ice, 'repeat'); c.fillRect(x, y + 10, w, h - 10);
    var g = c.createLinearGradient(0, y + 11, 0, y + 25);
    g.addColorStop(0, 'rgba(58,128,168,0.96)'); g.addColorStop(0.3, 'rgba(62,150,188,0.85)'); g.addColorStop(0.65, 'rgba(84,190,222,0.5)'); g.addColorStop(1, 'rgba(110,222,244,0)');
    c.fillStyle = g; c.fillRect(x, y + 10, w, 15);
  }
  function drawSide(c, sx, d, y, h) {      // thin dark outline with a pale snowy band inside it
    var gs = c.createLinearGradient(sx, 0, sx + d * 11, 0);
    gs.addColorStop(0, 'rgba(246,255,255,0.97)'); gs.addColorStop(0.35, 'rgba(240,255,255,0.85)'); gs.addColorStop(1, 'rgba(220,252,253,0)');
    c.fillStyle = gs; c.fillRect(Math.min(sx, sx + d * 11), y + 10, 11, h - 10);
    c.fillStyle = rgb(40, 52, 56); c.fillRect(sx - 0.8, y + 8, 1.6, h - 8);
  }
  function drawTerrain(c, s, cam) {
    // order as seen in the clip: ground ice, then the raised platforms (their ice runs down into the ground without a seam),
    // then the ground's snow cap, which stops with a rounded end against each platform wall
    var g = s.solids[0], i, r, plats = s.solids.slice(1).sort(function (p, q) { return p.x - q.x; });
    c.save(); c.translate(-cam, 0);
    drawIce(c, Math.max(g.x, cam - 32 - (cam % 32)), g.y, Math.min(g.w, W + 96), g.h);
    if (g.x - cam > -20) drawSide(c, g.x + 1, 1, g.y, g.h);
    for (i = 0; i < plats.length; i++) {
      r = plats[i]; if (r.x + r.w - cam < -40 || r.x - cam > W + 40) continue;
      drawIce(c, r.x, r.y, r.w, r.h + 30);
      drawSide(c, r.x + 1, 1, r.y, r.h - 6); drawSide(c, r.x + r.w - 1, -1, r.y, r.h - 6);
    }
    c.restore();
    for (i = 0; i < plats.length; i++) { r = plats[i]; if (r.x + r.w - cam >= -40 && r.x - cam <= W + 40) drawSnowCap(c, r.x - cam, r.x + r.w - cam, r.y, 6); }
    var x0 = g.x;
    for (i = 0; i <= plats.length; i++) {
      var x1 = i < plats.length ? plats[i].x + 5 : g.x + g.w;
      var a = Math.max(x0 - cam, -30), b = Math.min(x1 - cam, W + 30);
      if (b > a) drawSnowCap(c, a, b, g.y, 0, true);
      if (i < plats.length) x0 = plats[i].x + plats[i].w - 5;
    }
  }
  function drawBlock(c, b, cam, frame) {
    var x = b.x - cam, y = b.y;
    if (x < -40 || x > W + 8) return;
    var bo = Math.sin(b.bounce * Math.PI) * 9;
    c.save(); c.translate(x + 16, y + 16 - bo); if (b.bounce > 0) c.rotate(-0.16 * Math.sin(b.bounce * Math.PI));
    var col, edge, sym = null;
    if (b.type === 'bonus') {
      var p = ((frame - 6) % 39 + 39) % 39, a = p < 12 ? p / 12 : p < 22 ? 1 - (p - 12) / 10 : 0;   // shimmer measured in the clip (39-frame cycle)
      col = rgb(Math.round(68 + 100 * a), Math.round(208 + 40 * a), Math.round(222 + 28 * a)); edge = rgb(30, 76, 112); sym = '?';
    }
    else if (b.type === 'info') { col = rgb(70, 176, 64); edge = rgb(26, 84, 30); sym = '!'; }
    else if (b.type === 'empty') { col = rgb(160, 209, 224); edge = rgb(52, 80, 98); }
    else { col = rgb(144, 104, 50); edge = rgb(74, 50, 20); }
    c.fillStyle = edge; rrect(c, -16, -16, 32, 32, 5); c.fill();
    c.fillStyle = col; rrect(c, -14.6, -14.6, 29.2, 29.2, 4); c.fill();
    if (b.type === 'crate') {
      c.strokeStyle = rgb(112, 78, 34); c.lineWidth = 2.4; c.strokeRect(-12, -12, 24, 24);
      c.beginPath(); c.moveTo(-11.5, -11.5); c.lineTo(11.5, 11.5); c.moveTo(11.5, -11.5); c.lineTo(-11.5, 11.5); c.stroke();
      c.strokeStyle = rgb(176, 134, 72); c.lineWidth = 1; c.beginPath(); c.moveTo(-13.5, -13.6); c.lineTo(13.5, -13.6); c.moveTo(-8, -6); c.lineTo(8, -6); c.moveTo(-8, 6.5); c.lineTo(8, 6.5); c.stroke();
    } else {
      c.fillStyle = 'rgba(255,255,255,0.6)'; rrect(c, -13.4, -13.4, 26.8, 3, 1.5); c.fill(); rrect(c, -13.4, -13.4, 3, 20, 1.5); c.fill();
      c.fillStyle = 'rgba(0,50,80,0.14)'; rrect(c, -13.4, 10.6, 26.8, 2.8, 1.4); c.fill();
    }
    if (sym) {
      c.font = 'bold 22px "DejaVu Sans", Verdana, Arial, sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.lineJoin = 'round'; c.lineWidth = 3; c.strokeStyle = b.type === 'bonus' ? rgb(38, 104, 160) : rgb(34, 104, 36);
      c.strokeText(sym, 0, 1.5); c.fillStyle = '#ffffff'; c.fillText(sym, 0, 1.5);
    }
    c.restore();
  }
  // coin spin measured in the clip: 4 sprite steps per half-turn (edge-on, 26 px, 32 px, 21 px wide), 23.07 frames per half-turn,
  // edge-on views centred on frames 345 + 23.07 k
  function coinPhase(frame) {
    var k = Math.floor(((((frame - 342.1) % 23.07) + 23.07) % 23.07) / 5.7675);
    return Math.asin([0.17, 0.82, 1, 0.66][Math.min(3, k)]);
  }
  function drawCoin(c, x, y, phase) {
    // spinning gold coin, solid disc with a darker rim and an embossed mark; width follows |sin(phase)|
    var wx = Math.max(0.14, Math.abs(Math.sin(phase)));
    c.save(); c.translate(x + 16, y + 16);
    c.fillStyle = rgb(150, 112, 20); ell(c, 0, 0, 13.6 * wx + 0.9, 15.4); c.fill();
    c.fillStyle = rgb(236, 196, 44); ell(c, 0, 0, 12.6 * wx, 14.4); c.fill();
    if (wx > 0.3) {
      c.fillStyle = rgb(250, 232, 92); ell(c, 0, 0, 10.6 * wx, 12.4); c.fill();
      c.fillStyle = rgb(255, 246, 150); ell(c, -2 * wx, -2.5, 6.4 * wx, 7.6); c.fill();
      c.strokeStyle = rgb(226, 190, 60); c.lineWidth = 1.6; c.lineCap = 'round';
      c.beginPath(); c.moveTo(3.5 * wx, -5); c.quadraticCurveTo(-4 * wx, 0, 3.5 * wx, 5); c.stroke();
    }
    c.restore();
  }
  function drawEyes(c, dir, ex, ey) {
    c.fillStyle = '#fff'; ell(c, dir * ex, ey, 4.3, 5.3); c.fill(); ell(c, dir * (ex - 8.5), ey, 4.3, 5.3); c.fill();
    c.fillStyle = '#05080c'; ell(c, dir * (ex + 1.4), ey + 0.8, 1.9, 2.5); c.fill(); ell(c, dir * (ex - 7.1), ey + 0.8, 1.9, 2.5); c.fill();
  }
  function drawEnemy(c, e, cam) {
    var x = e.x - cam + 16, y = e.y + 32;
    if (x < -40 || x > W + 40) return;
    c.save(); c.translate(x, y);
    var pink = e.kind === 'pink';
    var body = pink ? rgb(226, 166, 214) : rgb(214, 228, 238), edge = pink ? rgb(118, 48, 100) : rgb(44, 62, 82),
        shoe = pink ? rgb(78, 150, 70) : rgb(120, 28, 30), shadeC = pink ? rgb(190, 112, 176) : rgb(150, 178, 204);
    if (e.state === 'squished') {
      c.fillStyle = edge; ell(c, 0, -6, 17, 7); c.fill();
      c.fillStyle = body; ell(c, 0, -6.5, 15.5, 5.5); c.fill();
      c.strokeStyle = '#111'; c.lineWidth = 1.6;
      for (var k = -1; k <= 1; k += 2) { c.beginPath(); c.moveTo(k * 6 - 3, -9); c.lineTo(k * 6 + 3, -4); c.moveTo(k * 6 + 3, -9); c.lineTo(k * 6 - 3, -4); c.stroke(); }
      c.restore(); return;
    }
    var ph = Math.sin(e.t * 11), d = e.dir;
    c.fillStyle = '#16181c'; ell(c, -7 + ph * 3, -2.5, 8, 4); c.fill(); ell(c, 8 - ph * 3, -2.5, 8, 4); c.fill();
    c.fillStyle = shoe; ell(c, -7 + ph * 3, -3, 6.5, 2.8); c.fill(); ell(c, 8 - ph * 3, -3, 6.5, 2.8); c.fill();
    c.fillStyle = edge; ell(c, 0, -19, 18, 17); c.fill();
    c.fillStyle = shadeC; ell(c, 0, -19, 16.3, 15.3); c.fill();
    c.fillStyle = body; ell(c, -1.5 * d, -21, 13.5, 12.5); c.fill();
    c.fillStyle = 'rgba(255,255,255,0.75)'; ell(c, -4 * d, -27, 6, 4); c.fill();
    drawEyes(c, d, 12.5, -18.5);
    if (pink) {
      c.fillStyle = rgb(120, 16, 30); ell(c, -8 * d, -34, 7.5, 5.5, 0.5 * d); c.fill(); ell(c, 1 * d, -37, 6, 5, -0.4 * d); c.fill();
      c.fillStyle = rgb(224, 40, 54); ell(c, -8 * d, -34, 6, 4.2, 0.5 * d); c.fill(); ell(c, 1 * d, -37, 4.6, 3.6, -0.4 * d); c.fill();
    }
    c.restore();
  }
  function drawEgg(c, it, cam) {
    var x = it.x - cam + 16, y = it.y + 16;
    c.save(); c.translate(x, y);
    c.fillStyle = rgb(74, 118, 134); ell(c, 0, 0, 15.2, 15.2); c.fill();
    c.fillStyle = rgb(150, 184, 200); ell(c, 0, 0, 14, 14); c.fill();
    c.fillStyle = rgb(196, 220, 230); ell(c, -2, -2.5, 10.5, 10); c.fill();
    c.fillStyle = '#fff'; ell(c, -5, -6, 4.5, 3.5, -0.5); c.fill();
    c.restore();
  }
  // Tux in side view, origin at the collision box's bottom centre, facing right. big: tall version; pose: 'stand','walk','jump','duck'
  function drawTuxShape(c, big, pose, phase) {
    var BL = '#06080b', GL = rgb(92, 98, 108), WG = rgb(38, 42, 48), YE = rgb(240, 204, 36), YEd = rgb(190, 138, 14), WH = '#fbfbf8';
    var sw = pose === 'walk' ? Math.sin(phase * Math.PI * 2) : 0, air = pose === 'jump';
    function foot(x, y, rot) { c.fillStyle = YEd; ell(c, x, y, 7.5, 2.9, rot); c.fill(); c.fillStyle = YE; ell(c, x, y - 0.7, 6.6, 2, rot); c.fill(); }
    function head(hx, hy, r) {       // one eye, long flat beak
      c.fillStyle = BL; ell(c, hx, hy, r, r); c.fill();
      c.fillStyle = YEd; ell(c, hx + r + 2.5, hy + 2.6, 7.2, 2.6, 0.1); c.fill();
      c.fillStyle = YE; ell(c, hx + r + 2.5, hy + 1.9, 6.6, 1.9, 0.1); c.fill();
      c.fillStyle = WH; ell(c, hx + r * 0.5, hy - 1.6, 2.7, 3.3, 0.2); c.fill();
      c.fillStyle = BL; ell(c, hx + r * 0.5 + 1, hy - 1.2, 1.2, 1.6); c.fill();
      c.fillStyle = GL; ell(c, hx - r * 0.35, hy - r * 0.62, r * 0.42, r * 0.17, -0.5); c.fill();
    }
    if (!big) {
      // small Tux: dark blob about 29 wide, 37 tall (as tracked in the clip)
      if (air) { foot(-8, -3, 0.6); foot(8, -4, -0.5); } else { foot(-3 + sw * 6, -1.6 - Math.max(0, sw) * 2, 0); foot(5 - sw * 6, -1.6 - Math.max(0, -sw) * 2, 0); }
      c.fillStyle = BL;
      ell(c, -1.5, -14.5, 13.8, 13.2, -0.12); c.fill();                       // body, leaning forward
      if (air) { ell(c, -12, -22, 3.6, 9, 1.0); c.fill(); ell(c, 10, -20, 3.4, 8, -1.1); c.fill(); }
      c.fillStyle = WH; ell(c, 6.8, -11.5, 4.3, 8.6, -0.14); c.fill();          // belly: narrow crescent at the front
      c.fillStyle = WG; ell(c, -0.5, -14 + sw * 1.5, 3.3, 7.6, 0.25 + sw * 0.35); c.fill();   // flipper
      c.fillStyle = GL; ell(c, -8.5, -19, 2.2, 6, 0.35); c.fill();              // gloss on the back
      head(3, -28.2, 9.2);
    } else if (pose === 'duck') {
      foot(-6, -1.6, 0); foot(8, -1.6, 0);
      c.fillStyle = BL; ell(c, -1, -14, 15.5, 13); c.fill();
      c.fillStyle = WH; ell(c, 9.5, -10, 4.8, 7.5, -0.1); c.fill();
      c.fillStyle = WG; ell(c, -1, -13, 4, 8, 0.5); c.fill();
      c.fillStyle = GL; ell(c, -10, -18, 2.4, 6, 0.4); c.fill();
      head(7, -24, 9.6);
    } else {
      // big Tux: dark blob about 31 wide standing, 47 in the air, 62 tall
      if (air) { foot(-9, -4, 0.7); foot(9, -5, -0.6); } else { foot(-3 + sw * 7, -1.6 - Math.max(0, sw) * 2.5, 0); foot(6 - sw * 7, -1.6 - Math.max(0, -sw) * 2.5, 0); }
      c.fillStyle = BL;
      ell(c, -0.5, -26, 16.4, 23.8, -0.04); c.fill();                         // body
      if (air) { ell(c, -15, -36, 4, 12.5, 1.0); c.fill(); ell(c, 14, -34, 3.8, 12, -1.05); c.fill(); }
      c.fillStyle = WH; ell(c, 9.2, -22.5, 6.4, 17.5, -0.07); c.fill();           // belly crescent
      c.fillStyle = WG; ell(c, -1, -27 + sw * 2, 3.8, 12.5, 0.14 + sw * 0.3); c.fill();
      c.fillStyle = GL; ell(c, -9, -33, 2.4, 9.5, 0.14); c.fill();
      head(3, -52.6, 10.4);
    }
  }
  function drawTux(c, s) {
    var t = s.tux, x = t.x + t.w / 2 - Math.round(s.cam), y = t.y + t.h;
    if (t.inv > 0 && (s.frame & 4)) return;
    var pose = t.dead ? 'jump' : t.duck ? 'duck' : !t.onGround ? 'jump' : Math.abs(t.vx) > 1 ? 'walk' : 'stand';
    c.save(); c.translate(Math.round(x + (t.big ? 1.4 : 1) * t.facing), Math.round(y));
    if (t.backflip) {
      // the clip shows the whole (slightly tucked) penguin turning once during the flight: a 27..53 px blob
      c.translate(0, -23); c.rotate(-t.facing * Math.min(1, t.backflip / 0.82) * Math.PI * 2); c.scale(t.facing * 0.86, 0.86); c.translate(0, 31);
      drawTuxShape(c, true, 'stand', 0); c.restore(); return;
    }
    if (t.dead) { c.translate(0, -16); c.rotate(Math.PI); c.translate(0, 16); }
    c.scale(t.facing, 1);
    if (t.grow > 0 && (s.frame & 2)) c.scale(1, 0.7);
    drawTuxShape(c, t.big, pose, t.walkPhase);
    c.restore();
  }
  function drawBillboard(c, cam) {
    var x = 930 - cam, y = 418;
    if (x > W || x + 290 < 0) return;
    c.fillStyle = rgb(92, 94, 98); c.fillRect(x + 38, y + 152, 17, 32); c.fillRect(x + 230, y + 152, 17, 32);
    c.fillStyle = rgb(168, 172, 172); c.fillRect(x + 42, y + 152, 6, 32); c.fillRect(x + 234, y + 152, 6, 32);
    c.fillStyle = rgb(60, 52, 26); rrect(c, x, y, 286, 157, 10); c.fill();           // thin olive frame with a bevel
    c.fillStyle = rgb(150, 138, 90); rrect(c, x + 1.5, y + 1.5, 283, 154, 9); c.fill();
    c.fillStyle = rgb(88, 78, 42); rrect(c, x + 4.5, y + 4.5, 277, 148, 7); c.fill();
    var g = c.createLinearGradient(0, y + 6, 0, y + 151);
    g.addColorStop(0, rgb(244, 247, 247)); g.addColorStop(1, rgb(226, 234, 236));
    c.fillStyle = g; rrect(c, x + 6.5, y + 6.5, 273, 144, 5); c.fill();
    // pictogram: small tux + egg = big tux (positions measured in the clip)
    c.save(); c.translate(x + 54, y + 113); drawTuxShape(c, false, 'stand', 0); c.restore();
    c.fillStyle = '#0c0c0c'; c.fillRect(x + 85, y + 77, 30, 4); c.fillRect(x + 98, y + 64, 4, 30);
    drawEgg(c, { x: x + 143 - 16, y: y + 79 - 16 }, 0);
    c.fillStyle = '#0c0c0c'; c.fillRect(x + 171, y + 72.5, 28, 4); c.fillRect(x + 171, y + 82.5, 28, 4);
    c.save(); c.translate(x + 229, y + 113); drawTuxShape(c, true, 'stand', 0); c.restore();
  }
  function drawPillar(c, x, cam) {
    // snow pillar: domed top with a lumpy white cap, pale textured body, blue-grey outline
    var sx = x - cam, i; if (sx > W || sx + 70 < 0) return;
    c.fillStyle = rgb(128, 148, 170); rrect(c, sx - 0.5, 511.5, 64, 100, 27); c.fill();
    c.fillStyle = rgb(233, 241, 244); rrect(c, sx + 1.2, 513, 60.6, 100, 26); c.fill();
    c.strokeStyle = 'rgba(206,222,234,0.9)'; c.lineWidth = 1.6; c.lineCap = 'round';
    for (i = 0; i < 9; i++) { var px = sx + 9 + (i * 17) % 46, py = 548 + (i * 23) % 44; c.beginPath(); c.moveTo(px, py); c.lineTo(px + 5, py - 7); c.stroke(); }
    c.fillStyle = rgb(214, 228, 240); c.fillRect(sx + 50, 540, 10, 62);
    c.fillStyle = rgb(120, 142, 166);                                              // wavy lower edge of the cap
    for (i = 0; i < 4; i++) { ell(c, sx + 9.5 + i * 14.5, 531.5 - (i === 1 || i === 2 ? 3 : 0), 9, 6.5); c.fill(); }
    c.fillStyle = rgb(250, 252, 253); rrect(c, sx + 1.6, 513.4, 59.8, 24, 23); c.fill();
    for (i = 0; i < 4; i++) { ell(c, sx + 9.5 + i * 14.5, 530 - (i === 1 || i === 2 ? 3 : 0), 8.4, 6); c.fill(); }
  }
  function drawGrass(c, x, cam) {
    // tuft of thin blades (clip: 52 px wide, 24 px tall, mean colour (56,189,116))
    var sx = x - cam; if (sx > W || sx + 60 < 0) return;
    var cols = [rgb(24, 142, 80), rgb(48, 190, 112), rgb(112, 232, 150), rgb(34, 164, 92)];
    var hs = [9, 13, 16, 15, 20, 17, 22, 19, 23, 20, 21, 18, 21, 17, 19, 15, 17, 13, 11, 8, 6, 4];
    for (var i = 0; i < hs.length; i++) {
      var bx = sx - 1 + i * 2.4, lean = ((i * 5) % 7 - 3) * 1.3 + 1.5;
      c.fillStyle = cols[(i * 3) % 4]; c.beginPath(); c.moveTo(bx - 1.9, 602); c.lineTo(bx + lean, 602 - hs[i]); c.lineTo(bx + 2.3, 602); c.closePath(); c.fill();
    }
  }
  function drawMound(c, x, cam) {
    var sx = x - cam; if (sx > W || sx + 90 < 0) return;
    c.fillStyle = rgb(96, 116, 136); ell(c, sx + 38, 603, 38, 37); c.fill();
    c.fillStyle = rgb(240, 247, 250); ell(c, sx + 38, 604, 37.3, 36.3); c.fill();
  }
  function drawHUD(c, s) {
    // measured in the clip: round coin icon at x 1190-1205, a tiny dim "x", thin pale-yellow digits with a black outline and
    // drop shadow, digit centres 16.5 px apart, the last one at x = 1260.5, rows 12..25
    c.fillStyle = rgb(120, 86, 10); ell(c, 1197.5, 18.5, 8.3, 8.8); c.fill();
    c.fillStyle = rgb(250, 214, 50); ell(c, 1197.5, 18.5, 7.3, 7.8); c.fill();
    c.fillStyle = rgb(255, 238, 110); ell(c, 1196.5, 17.2, 4.6, 5); c.fill();
    c.fillStyle = rgb(236, 190, 40); ell(c, 1198.5, 19.5, 2.6, 2.2, 0.5); c.fill();
    c.save();
    c.textAlign = 'center'; c.textBaseline = 'alphabetic'; c.lineJoin = 'round';
    c.font = 'bold 11px "DejaVu Sans", Verdana, Arial, sans-serif'; c.lineWidth = 2.5; c.strokeStyle = 'rgba(0,0,0,0.9)';
    c.strokeText('x', 1214.5, 23); c.fillStyle = rgb(196, 196, 120); c.fillText('x', 1214.5, 23);
    c.font = '19px "DejaVu Sans", Verdana, Arial, sans-serif';
    var txt = String(s.coinsShown), x0 = 1260.5 - (txt.length - 1) * 16.5, i;
    c.fillStyle = '#000'; c.strokeStyle = '#000'; c.lineWidth = 3.4;
    for (i = 0; i < txt.length; i++) { c.strokeText(txt[i], x0 + i * 16.5 + 1.3, 26.3); c.strokeText(txt[i], x0 + i * 16.5, 25.4); }
    c.fillStyle = rgb(255, 255, 160);
    for (i = 0; i < txt.length; i++) c.fillText(txt[i], x0 + i * 16.5, 25.4);
    c.restore();
  }
  function fitText(c, txt, x, y, width) {      // the clip's font is wide and letter-spaced: stretch to the measured width
    var w = c.measureText(txt).width || 1;
    c.save(); c.translate(x, y); c.scale(width / w, 1); c.strokeText(txt, 0, 0); c.fillText(txt, 0, 0); c.restore();
  }
  function drawMsg(c, s) {
    if (!s.msg) return;
    var a = Math.min(1, s.msg.t / 0.17, (P.MSG_TIME - s.msg.t) / 0.3), x = s.msg.x - Math.round(s.cam), y = s.msg.y;   // fades in over 0.3 s, out over 0.17 s (clip)
    var bw = 416, bh = 135, bx = x - bw / 2, by = y + 3 - bh;
    c.save(); c.globalAlpha = Math.max(0, a);
    c.fillStyle = 'rgba(110,134,160,0.20)'; rrect(c, bx, by, bw, bh, 8); c.fill();
    c.lineJoin = 'round'; c.textBaseline = 'middle'; c.textAlign = 'left';
    // title: pale yellow, 58 x 14 px in the clip. Its outline is dark olive, not black, so that the Tux tracker (which looks
    // for black next to orange) cannot mistake it for the penguin.
    c.font = 'bold 19px "DejaVu Sans", Verdana, Arial, sans-serif';
    c.lineWidth = 3; c.strokeStyle = rgb(58, 60, 44); c.fillStyle = rgb(236, 246, 160);
    fitText(c, s.msg.known ? 'Eggs' : 'Info', x - 31.5, by + 15.5, 58);
    if (s.msg.known) drawEgg(c, { x: x - 16, y: by + 29 }, 0);
    c.font = '16px "DejaVu Sans", Verdana, Arial, sans-serif'; c.lineWidth = 3; c.strokeStyle = '#000'; c.fillStyle = '#fff';
    var lines = s.msg.known ? [['The egg makes Tux grow larger.', 380], ['Tux can then smash wooden', 322], ['blocks with his head.', 250]]
                            : [['(This sign is never opened in the', 380], ['clip, so its text is unknown.)', 340], ['', 1]];
    for (var i = 0; i < 3; i++) if (lines[i][0]) fitText(c, lines[i][0], bx + 9, by + 75 + i * 22, lines[i][1]);
    c.restore();
  }

  function render(ctx, s, makeCanvas) {
    if (!R) buildCache(makeCanvas);
    var c = ctx, cam = Math.round(s.cam), i;
    drawSky(c);
    c.imageSmoothingEnabled = true;
    c.drawImage(R.mtn, -Math.floor(cam / 2), 0, R.mtnW, 620);
    drawCloud(c, 735 - cam, 228, 125, 57); drawCloud(c, 1385 - cam, 260, 123, 58);      // the two clouds the clip shows (they scroll with the world)
    drawPillar(c, 768, cam); drawPillar(c, 896, cam);
    drawBillboard(c, cam);
    drawMound(c, 2025, cam);
    drawTerrain(c, s, cam);
    drawGrass(c, 132, cam); drawGrass(c, 1380, cam);
    for (i = 0; i < s.items.length; i++) drawEgg(c, s.items[i], cam);
    for (i = 0; i < s.blocks.length; i++) if (s.blocks[i].alive) drawBlock(c, s.blocks[i], cam, s.frame);
    var ph = coinPhase(s.frame);
    for (i = 0; i < s.coinsList.length; i++) { var k = s.coinsList[i]; if (k.alive && k.x - cam > -40 && k.x - cam < W + 8) drawCoin(c, k.x - cam, k.y, ph); }
    for (i = 0; i < s.enemies.length; i++) drawEnemy(c, s.enemies[i], cam);
    drawTux(c, s);
    for (i = 0; i < s.fx.length; i++) {
      var p = s.fx[i];
      if (p.kind === 'coin') drawCoin(c, p.x - cam, p.y - 16, Math.PI / 2 + p.t * 14);
      else if (p.kind === 'ghost') drawBlock(c, { x: p.x, y: p.y, type: 'crate', bounce: 0.5, alive: true }, cam, s.frame);
      else { c.save(); c.translate(p.x - cam, p.y); c.rotate(p.t * 5); c.fillStyle = rgb(74, 50, 20); c.fillRect(-6.5, -6.5, 13, 13); c.fillStyle = rgb(144, 104, 50); c.fillRect(-5.2, -5.2, 10.4, 10.4); c.restore(); }
    }
    drawMsg(c, s);
    drawHUD(c, s);
  }

  var api = { W: W, H: H, DT: DT, LEVEL_W: LEVEL_W, P: P, newState: newState, step: step, render: render,
              resetCache: function () { R = null; }, _iceTile: function (mk) { if (!R) buildCache(mk); return R.ice; } };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.TuxRebuild = api;
})(typeof window !== 'undefined' ? window : this);
