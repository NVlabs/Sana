// Look constants (all tunable; the harness can override any key with --look look.json, deep-merged).
window.LOOK = {
  fovY: 80, near: 0.15, far: 4000,
  sun: { dir: null, col: [1.0, 0.83, 0.38], intensity: 1.42, pow: 0.45, objK: 0.8, objPow: 1.0 },          // clip: sun+ambient on flat ground = neutral, shadows = blue ambient only          // dir null -> SCENE.sky.sunDir
  ambient: { sky: [0.10, 0.25, 0.66], ground: [0.46, 0.40, 0.30], intensity: 0.9, objBoost: 1.35 },   // sky: clip cast-shadow colour; ground: warm bounce on vertical/down faces
  shadow: { size: 2048, range: 90, bias: 0.0005, strength: 0.96, fadeStart: 0.8, on: 1, bake: 1, bakeObj: 0.85, flecks: 1.0 },   // flecks: small sparse sun flecks (amp 0.6) only where baked visibility < 0.3   // bake: use SCENE.shadeMap (clip-measured sun visibility on the ground)
  fog: { density: null, col: null, sunTint: 0.5, sunCol: [1.0, 0.93, 0.78] },   // null -> SCENE.sky values
  sky: { zenith: null, horizon: null, haze: [173, 193, 224], hazeK: 9, pow: 0.9, sunSize: 1.5, glow: 1.0, mountains: 1, farGround: [0.16, 0.30, 0.20] },
  post: { bloom: 0.7, bloomThreshold: 0.80, glare: 1.0, motionBlur: 0.24, vignette: 0.30, exposure: 1.05, contrast: 1.0, saturation: 1.04, speedLines: 0.12, mbSpeed: 65, tint: [1, 1, 1], on: 1 },
  terrain: { texScale: 1.6, tintNoise: 0.07, sharp: 5.0, stoneDetail: 0.28, detail: 1.0 },   // detail: strength of the procedural 0.3-3 m ground variation (damp patches, dust, pebbles, fallen leaves)
  mat: { conifer: [2.0, 1.22, 0.82], bark: [1.2, 1.0, 0.8], tallgrass: [0.5, 0.62, 0.36], leaves: [1.3, 1.15, 0.9], leavesSolid: [1.3, 1.15, 0.9], timber: [0.72, 0.68, 0.62], wattle: [0.62, 0.58, 0.52], roof: [1.0, 0.9, 0.8] },
  targets: { dirt: [120, 68, 25], litter: [86, 48, 20], grass: [120, 138, 40], stone: [146, 138, 114], planks: [128, 96, 60], rock: [128, 128, 112] },   // sunlit sRGB colours measured from the clip -> terrain texture gains                                   // per-material rgb gain, e.g. {dirt:[1.1,1,0.9], leaves:[1,1,1]}
  objGain: 1.0,                              // gain applied to object 'c' colours
  kart: { scale: 1.0, show: 1, width: 0.95, emis: 0.3, shadow: 1, blob: 0.7 },
  nearFade: 5.0,                             // foliage closer than this to the camera is dithered away (camera inside a crown)
  kartAlpha: 0.6,                            // the clip's kart is a translucent ghost   // width: outer width in m the kart model is scaled to (0 = model units)
  treeScale: 1.25,
  particles: { sparks: 1, flame: 0, sparkHot: 0, sparkSize: 0.05, sparkAlpha: 0.52, sparkLife: 0.8, sparkCarry: 0.72, sparkRate: 1.0, sparkTex: 'starx', sparkN: 8, sparkSpread: 3.2, hotAt: 1.2, firstSkidAge: 1.5, nitroStreak: 0.36 },   // sparkN candidates per wheel per tick; stars turn orange after hotAt s of drift (firstSkidAge: the clip starts mid-drift)
  kartCol: { remap: 1, head: [176, 112, 192], headEmis: 0.8, headAlpha: 0.88, body: [58, 58, 176], bodyEmis: 0.6, bodyAlpha: 0.8, headScale: 0.58, wingScale: 0.575 },   // clip-measured kart colours (driver head purple-pink, body blue-violet)
  glow: { skid: 0.55, nitro: 0.8, zip: 0.9 },   // additive ground glows under/behind the kart
  hud: { show: 1 },
  keyTurn: 1.0,
  // [V-LOOK] fork V: add new LOOK keys below this line (key: value,)
  lodDist: 55,                               // trees/conifers farther than this from the road polyline are built with fewer cards
  // [V-LOOK-END]
  // ----------------------------------------------------------------
  // [F-LOOK] fork F: add new LOOK keys below this line (key: value,)
  valley: { on: 1, crowns: 1, hazeLen: 1100, hazeMax: 0.85, sun: 1.2, amb: [0.25, 0.32, 0.43], texK: 1.0, mist: 0.7, mistY: 28, mistH: 16, mistPuffs: 1.0, mistCol: [0.86, 0.90, 0.96] },   // far valley: real hill geometry (SCENE.far), aerial haze, valley mist (fork F)
  // [F-LOOK-END]
  // ----------------------------------------------------------------
  // [X-LOOK] fork X: add new LOOK keys below this line (key: value,)
  flare: { core: 1.0, halo: 0.42, rim: 0.06, haloR: 0.17, ellip: 1.6 },   // sun lens glare (post pass, additive): white core + warm translucent halo ellipse (short semi-axis in frame heights, stretch along centre->sun); reads white over sky, yellow over dark objects
  // [X-LOOK-END]

  // [A-LOOK] fork A (round 4): add new LOOK keys below this line (key: value,)
  aa: 4, aniso: 8, a2c: 1,          // [A r5] MSAA samples for the scene pass (0 = off; ?aa=0 in the URL), anisotropic filtering, alpha-to-coverage for cut-out foliage
  itemLinger: 7, canNearFade: 0.5, canEmis: 0.35, itemShadow: 0.95,   // [A r5] collected cans stay drawn this many frames; cans dissolve only this close to the lens; blob shadow strength
  // [A-LOOK-END]
  // ----------------------------------------------------------------
};
