(() => {
  "use strict";

  const canvas = document.getElementById("sky-canvas");
  const ctx = canvas.getContext("2d", { alpha: false });

  const heroCard = document.getElementById("hero-card");
  const controlDock = document.getElementById("control-dock");
  const tunePanel = document.getElementById("tune-panel");
  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const starBadge = document.getElementById("star-badge");
  const dropOverlay = document.getElementById("drop-overlay");
  const errorToast = document.getElementById("error-toast");

  const fileInput = document.getElementById("file-input");
  const uploadHeroBtn = document.getElementById("upload-hero-btn");
  const uploadDockBtn = document.getElementById("upload-dock-btn");
  const sampleBtn = document.getElementById("sample-btn");
  const replayBtn = document.getElementById("replay-btn");
  const peekBtn = document.getElementById("peek-btn");
  const tuneBtn = document.getElementById("tune-btn");
  const saveBtn = document.getElementById("save-btn");
  const resetBtn = document.getElementById("reset-btn");

  const detailSlider = document.getElementById("detail-slider");
  const detailVal = document.getElementById("detail-val");
  const countVal = document.getElementById("count-val");
  const invertToggle = document.getElementById("invert-toggle");
  const moonToggle = document.getElementById("moon-toggle");

  // Application state
  const state = {
    width: window.innerWidth,
    height: window.innerHeight,
    dpr: Math.min(window.devicePixelRatio || 1, 2),
    mode: "sky", // "sky" | "image"
    starCount: 10000,
    detailBoost: 0.35,
    focusMode: "auto", // "auto" | "subject" | "full"
    starStyle: "auto", // "auto" | "constellation"
    invert: false,
    showMoon: true,
    colorMode: "color", // "starlight" | "tint" | "color"
    peekOriginal: false,
    peekAlpha: 0,
    isProcessing: false,
    stars: [],
    imageAspect: 1,
    cropBox: [0, 0, 1, 1],
    currentFile: null,
    originalImage: null,
    originalObjectUrl: null,
    morphActive: false,
    morphStartTime: 0,
    colorBlendActive: false,
    colorBlendStart: 0,
    pointer: { x: -9999, y: -9999, active: false },
    moon: {
      x: 0.80,
      y: 0.21,
      scale: 1.0,
      alpha: 1.0,
      targetX: 0.80,
      targetY: 0.21,
      targetScale: 1.0,
      targetAlpha: 1.0,
    },
    meteors: [],
    nextMeteorAt: performance.now() + 3000,
  };

  // Offscreen caches
  const backdropCanvas = document.createElement("canvas");
  const backdropCtx = backdropCanvas.getContext("2d");
  const moonCanvas = document.createElement("canvas");
  const moonCtx = moonCanvas.getContext("2d");
  let moonCanvasRadius = 0;

  const spriteCache = new Map();
  let errorTimer = null;
  let dragDepth = 0;
  let detailDebounce = null;

  function showStatus(message) {
    statusText.textContent = message;
    statusPill.classList.remove("hidden");
  }

  function hideStatus() {
    statusPill.classList.add("hidden");
  }

  function showError(message) {
    errorToast.textContent = message;
    errorToast.classList.remove("hidden");
    clearTimeout(errorTimer);
    errorTimer = setTimeout(() => {
      errorToast.classList.add("hidden");
    }, 3600);
  }

  function updateBadge() {
    starBadge.textContent = `${state.starCount.toLocaleString()} stars`;
    countVal.textContent = state.starCount.toLocaleString();
  }

  // Quantized radial glow star sprite cache (ultra-fast GPU-accelerated drawImage)
  function getStarSprite(r, g, b) {
    const qr = Math.min(255, Math.round(r / 20) * 20);
    const qg = Math.min(255, Math.round(g / 20) * 20);
    const qb = Math.min(255, Math.round(b / 20) * 20);
    const key = (qr << 16) | (qg << 8) | qb;

    let sprite = spriteCache.get(key);
    if (sprite) return sprite;

    if (spriteCache.size > 450) {
      spriteCache.clear();
    }

    const dim = 20;
    const half = dim / 2;
    sprite = document.createElement("canvas");
    sprite.width = dim;
    sprite.height = dim;
    const sctx = sprite.getContext("2d");

    const coreR = Math.min(255, Math.round(qr * 0.65 + 255 * 0.35));
    const coreG = Math.min(255, Math.round(qg * 0.65 + 255 * 0.35));
    const coreB = Math.min(255, Math.round(qb * 0.65 + 255 * 0.35));

    const grad = sctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, `rgba(${coreR}, ${coreG}, ${coreB}, 1.0)`);
    grad.addColorStop(0.28, `rgba(${qr}, ${qg}, ${qb}, 0.94)`);
    grad.addColorStop(0.54, `rgba(${qr}, ${qg}, ${qb}, 0.38)`);
    grad.addColorStop(0.80, `rgba(${qr}, ${qg}, ${qb}, 0.08)`);
    grad.addColorStop(1.0, `rgba(${qr}, ${qg}, ${qb}, 0.0)`);

    sctx.fillStyle = grad;
    sctx.fillRect(0, 0, dim, dim);
    spriteCache.set(key, sprite);
    return sprite;
  }

  function buildBackdropCache() {
    const w = state.width;
    const h = state.height;
    backdropCanvas.width = w;
    backdropCanvas.height = h;

    // Deep midnight sky gradient
    const skyGrad = backdropCtx.createLinearGradient(0, 0, 0, h);
    skyGrad.addColorStop(0.0, "#02040c");
    skyGrad.addColorStop(0.48, "#050b1c");
    skyGrad.addColorStop(1.0, "#0b1430");
    backdropCtx.fillStyle = skyGrad;
    backdropCtx.fillRect(0, 0, w, h);

    // Subtle Milky Way nebula diagonal band
    backdropCtx.save();
    const puffs = [
      { t: 0.12, spread: 0.22, color: "rgba(56, 86, 168, 0.055)" },
      { t: 0.30, spread: 0.26, color: "rgba(98, 78, 164, 0.048)" },
      { t: 0.50, spread: 0.24, color: "rgba(62, 108, 182, 0.058)" },
      { t: 0.70, spread: 0.22, color: "rgba(88, 92, 168, 0.050)" },
      { t: 0.88, spread: 0.20, color: "rgba(52, 82, 152, 0.042)" },
    ];
    for (const p of puffs) {
      const cx = p.t * w;
      const cy = (0.84 - 0.68 * p.t + 0.05 * Math.sin(p.t * Math.PI * 2)) * h;
      const rad = Math.max(w, h) * p.spread;
      const g = backdropCtx.createRadialGradient(cx, cy, 0, cx, cy, rad);
      g.addColorStop(0, p.color);
      g.addColorStop(1, "rgba(0, 0, 0, 0)");
      backdropCtx.fillStyle = g;
      backdropCtx.fillRect(0, 0, w, h);
    }
    backdropCtx.restore();
  }

  // Deterministic pseudo-random helper for realistic lunar craters & maria
  function seededValue(seed) {
    let s = seed % 2147483647;
    if (s <= 0) s += 2147483646;
    return () => {
      s = (s * 16807) % 2147483647;
      return (s - 1) / 2147483646;
    };
  }

  function buildMoonCache() {
    const baseR = Math.max(36, Math.min(82, Math.min(state.width, state.height) * 0.082));
    moonCanvasRadius = baseR;
    const haloPad = baseR * 2.8;
    const totalDim = Math.ceil((baseR + haloPad) * 2);

    moonCanvas.width = totalDim;
    moonCanvas.height = totalDim;
    const cx = totalDim / 2;
    const cy = totalDim / 2;
    const mctx = moonCtx;
    mctx.clearRect(0, 0, totalDim, totalDim);

    // Outer silver-blue atmospheric halo
    const halo = mctx.createRadialGradient(cx, cy, baseR * 0.85, cx, cy, baseR + haloPad);
    halo.addColorStop(0.0, "rgba(232, 240, 255, 0.34)");
    halo.addColorStop(0.28, "rgba(180, 206, 255, 0.14)");
    halo.addColorStop(0.62, "rgba(120, 158, 232, 0.045)");
    halo.addColorStop(1.0, "rgba(80, 120, 210, 0.0)");
    mctx.fillStyle = halo;
    mctx.beginPath();
    mctx.arc(cx, cy, baseR + haloPad, 0, Math.PI * 2);
    mctx.fill();

    // Clip to moon disc
    mctx.save();
    mctx.beginPath();
    mctx.arc(cx, cy, baseR, 0, Math.PI * 2);
    mctx.clip();

    // Base lunar surface gradient (upper-left illuminated)
    const surf = mctx.createRadialGradient(
      cx - baseR * 0.32,
      cy - baseR * 0.32,
      baseR * 0.1,
      cx + baseR * 0.12,
      cy + baseR * 0.12,
      baseR * 1.15
    );
    surf.addColorStop(0.0, "#fffdf6");
    surf.addColorStop(0.55, "#ebe5d7");
    surf.addColorStop(0.88, "#cfc7b7");
    surf.addColorStop(1.0, "#b4ac9e");
    mctx.fillStyle = surf;
    mctx.fillRect(cx - baseR, cy - baseR, baseR * 2, baseR * 2);

    // Lunar maria (soft dark basalt regions)
    const maria = [
      { dx: -0.25, dy: -0.18, rx: 0.34, ry: 0.26, rot: 0.4, a: 0.14 },
      { dx: 0.16, dy: -0.22, rx: 0.24, ry: 0.20, rot: -0.3, a: 0.12 },
      { dx: 0.24, dy: 0.08, rx: 0.28, ry: 0.22, rot: 0.8, a: 0.11 },
      { dx: -0.12, dy: 0.24, rx: 0.30, ry: 0.18, rot: -0.2, a: 0.10 },
      { dx: -0.38, dy: 0.12, rx: 0.22, ry: 0.28, rot: 0.2, a: 0.09 },
    ];
    for (const m of maria) {
      mctx.save();
      mctx.translate(cx + m.dx * baseR, cy + m.dy * baseR);
      mctx.rotate(m.rot);
      const mg = mctx.createRadialGradient(0, 0, 0, 0, 0, baseR * Math.max(m.rx, m.ry));
      mg.addColorStop(0, `rgba(116, 112, 108, ${m.a})`);
      mg.addColorStop(0.7, `rgba(120, 116, 112, ${m.a * 0.5})`);
      mg.addColorStop(1, "rgba(120, 116, 112, 0)");
      mctx.fillStyle = mg;
      mctx.scale(m.rx / Math.max(m.rx, m.ry), m.ry / Math.max(m.rx, m.ry));
      mctx.beginPath();
      mctx.arc(0, 0, baseR * Math.max(m.rx, m.ry), 0, Math.PI * 2);
      mctx.fill();
      mctx.restore();
    }

    // Subtle multi-scale craters
    const rand = seededValue(4219);
    for (let i = 0; i < 36; i++) {
      const ang = rand() * Math.PI * 2;
      const radDist = Math.sqrt(rand()) * 0.84 * baseR;
      const crX = cx + Math.cos(ang) * radDist;
      const crY = cy + Math.sin(ang) * radDist;
      const crR = baseR * (0.025 + Math.pow(rand(), 2) * 0.095);

      mctx.fillStyle = "rgba(112, 108, 104, 0.14)";
      mctx.beginPath();
      mctx.arc(crX, crY, crR, 0, Math.PI * 2);
      mctx.fill();

      // Sunlit rim highlight
      mctx.strokeStyle = "rgba(255, 253, 245, 0.22)";
      mctx.lineWidth = Math.max(0.8, crR * 0.2);
      mctx.beginPath();
      mctx.arc(crX - crR * 0.12, crY - crR * 0.12, crR * 0.9, Math.PI * 0.85, Math.PI * 1.85);
      mctx.stroke();
    }

    // Subtle crescent shadow along lower-right limb for depth
    const limb = mctx.createRadialGradient(
      cx - baseR * 0.38,
      cy - baseR * 0.34,
      baseR * 0.55,
      cx,
      cy,
      baseR * 1.05
    );
    limb.addColorStop(0.62, "rgba(12, 18, 38, 0)");
    limb.addColorStop(0.92, "rgba(10, 16, 36, 0.26)");
    limb.addColorStop(1.0, "rgba(8, 12, 28, 0.42)");
    mctx.fillStyle = limb;
    mctx.fillRect(cx - baseR, cy - baseR, baseR * 2, baseR * 2);

    mctx.restore();
  }

  function resizeCanvas() {
    state.width = window.innerWidth;
    state.height = window.innerHeight;
    state.dpr = Math.min(window.devicePixelRatio || 1, 2);

    canvas.width = Math.floor(state.width * state.dpr);
    canvas.height = Math.floor(state.height * state.dpr);
    canvas.style.width = `${state.width}px`;
    canvas.style.height = `${state.height}px`;

    buildBackdropCache();
    buildMoonCache();

    if (state.mode === "image") {
      recomputeImageTargets(true);
    }
  }

  // Compute centered viewport rectangle preserving uploaded image aspect ratio
  function getFittedImageRect() {
    const padX = state.width < 640 ? 28 : 80;
    const padTop = 74;
    const padBottom = 104;
    const availW = Math.max(120, state.width - padX * 2);
    const availH = Math.max(120, state.height - padTop - padBottom);
    const aspect = state.imageAspect || 1;

    let rectW = availW;
    let rectH = rectW / aspect;
    if (rectH > availH) {
      rectH = availH;
      rectW = rectH * aspect;
    }

    const rectX = (state.width - rectW) / 2;
    const rectY = padTop + (availH - rectH) / 2;
    return { rectX, rectY, rectW, rectH };
  }

  function mapImagePointToSky(normX, normY, isBg) {
    if (isBg) {
      return { x: normX, y: normY };
    }
    const { rectX, rectY, rectW, rectH } = getFittedImageRect();
    return {
      x: (rectX + normX * rectW) / state.width,
      y: (rectY + normY * rectH) / state.height,
    };
  }

  function getTargetColorForMode(star) {
    if (state.colorMode === "starlight") {
      return [star.starR, star.starG, star.starB];
    }
    if (state.colorMode === "color") {
      return [star.imgR, star.imgG, star.imgB];
    }
    // "tint": luminous 35% photo color + 65% celestial starlight
    return [
      Math.round(star.starR * 0.65 + star.imgR * 0.35),
      Math.round(star.starG * 0.65 + star.imgG * 0.35),
      Math.round(star.starB * 0.65 + star.imgB * 0.35),
    ];
  }

  function recomputeImageTargets(immediateIfSettled = false) {
    for (const s of state.stars) {
      if (s.imgNormX === undefined) continue;
      const mapped = mapImagePointToSky(s.imgNormX, s.imgNormY, s.imgIsBg);
      s.toX = mapped.x;
      s.toY = mapped.y;
      if (immediateIfSettled && !state.morphActive) {
        s.x = mapped.x;
        s.y = mapped.y;
      }
    }
  }

  // Serpentine spatial ordering so nearby stars travel coherently without tangling
  function serpentineOrder(items, getX, getY) {
    const strips = 28;
    const idx = new Array(items.length);
    const keys = new Float64Array(items.length);
    for (let i = 0; i < items.length; i++) {
      idx[i] = i;
      const x = Math.max(0, Math.min(0.9999, getX(items[i], i)));
      const y = Math.max(0, Math.min(1, getY(items[i], i)));
      const col = Math.floor(x * strips);
      keys[i] = col + (col % 2 === 0 ? y : 1 - y);
    }
    idx.sort((a, b) => keys[a] - keys[b]);
    return idx;
  }

  function applySkyPayload(payload) {
    const s = payload.stars;
    const count = payload.count;
    state.starCount = count;
    updateBadge();

    const list = new Array(count);
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      list[i] = {
        x: s.x[i],
        y: s.y[i],
        size: s.size[i],
        alpha: s.alpha[i],
        r: s.star_r[i],
        g: s.star_g[i],
        b: s.star_b[i],
        skyX: s.x[i],
        skyY: s.y[i],
        skySize: s.size[i],
        skyAlpha: s.alpha[i],
        skyR: s.star_r[i],
        skyG: s.star_g[i],
        skyB: s.star_b[i],
        fromX: s.x[i],
        fromY: s.y[i],
        fromSize: s.size[i],
        fromAlpha: s.alpha[i],
        fromR: s.star_r[i],
        fromG: s.star_g[i],
        fromB: s.star_b[i],
        toX: s.x[i],
        toY: s.y[i],
        toSize: s.size[i],
        toAlpha: s.alpha[i],
        toR: s.star_r[i],
        toG: s.star_g[i],
        toB: s.star_b[i],
        starR: s.star_r[i],
        starG: s.star_g[i],
        starB: s.star_b[i],
        imgR: s.img_r[i],
        imgG: s.img_g[i],
        imgB: s.img_b[i],
        imgNormX: s.x[i],
        imgNormY: s.y[i],
        imgIsBg: true,
        twinkleSpeed: s.twinkle_speed[i],
        twinklePhase: s.twinkle_phase[i],
        driftAngle: ang,
        driftSpeed: 0.15 + Math.random() * 0.25,
        arcX: 0,
        arcY: 0,
        delay: 0,
        duration: 2.0,
      };
    }
    state.stars = list;
  }

  function assignCosmicFlight(star, index, scatterRandomDelay = false) {
    const dx = star.toX - star.fromX;
    const dy = star.toY - star.fromY;
    const dist = Math.hypot(dx, dy);
    const nx = -dy / (dist || 1);
    const ny = dx / (dist || 1);
    const swirlSign = (index % 2 === 0 ? 1 : -1) * (0.18 + Math.random() * 0.20);
    star.arcX = (star.fromX + star.toX) * 0.5 + nx * dist * swirlSign;
    star.arcY = (star.fromY + star.toY) * 0.5 + ny * dist * swirlSign;

    star.delay = scatterRandomDelay
      ? Math.random() * 1.35
      : 0.08 + 1.35 * star.fromX + Math.random() * 0.65;
    star.duration = 4.2 + Math.min(2.2, dist * 2.8) + Math.random() * 0.5;
  }

  function transitionStarsToImage(payload) {
    const s = payload.stars;
    const count = payload.count;
    state.imageAspect = payload.aspect || 1;
    state.cropBox = Array.isArray(payload.crop_box) && payload.crop_box.length === 4
      ? payload.crop_box
      : [0, 0, 1, 1];

    // Ensure local star array matches count seamlessly
    if (state.stars.length !== count) {
      while (state.stars.length < count) {
        const cloneSrc = state.stars[Math.floor(Math.random() * Math.max(1, state.stars.length))];
        state.stars.push(
          cloneSrc
            ? {
              ...cloneSrc,
              skyX: Math.random(),
              skyY: Math.random(),
              twinklePhase: Math.random() * Math.PI * 2,
              driftAngle: Math.random() * Math.PI * 2,
            }
            : {
              x: Math.random(),
              y: Math.random(),
              size: 0.9,
              alpha: 0.4,
              r: 255,
              g: 255,
              b: 255,
              skyX: Math.random(),
              skyY: Math.random(),
              skySize: 0.9,
              skyAlpha: 0.45,
              skyR: 255,
              skyG: 255,
              skyB: 255,
              twinkleSpeed: 1.4,
              twinklePhase: Math.random() * Math.PI * 2,
              driftAngle: Math.random() * Math.PI * 2,
              driftSpeed: 0.2,
            }
        );
      }
      if (state.stars.length > count) {
        state.stars.length = count;
      }
      state.starCount = count;
      updateBadge();
    }

    // Build target coords in sky space
    const targetSkyCoords = new Array(count);
    for (let j = 0; j < count; j++) {
      const isBg = s.is_bg[j] === 1;
      const mapped = mapImagePointToSky(s.x[j], s.y[j], isBg);
      targetSkyCoords[j] = {
        idx: j,
        x: mapped.x,
        y: mapped.y,
        isBg,
      };
    }

    // Pair existing sky stars spatially to target image stars
    const currentOrder = serpentineOrder(state.stars, (st) => st.x, (st) => st.y);
    const targetOrder = serpentineOrder(targetSkyCoords, (t) => t.x, (t) => t.y);

    for (let k = 0; k < count; k++) {
      const star = state.stars[currentOrder[k]];
      const j = targetOrder[k];
      const tgt = targetSkyCoords[j];

      star.fromX = star.x;
      star.fromY = star.y;
      star.fromSize = star.size;
      star.fromAlpha = star.alpha;
      star.fromR = star.r;
      star.fromG = star.g;
      star.fromB = star.b;

      star.imgNormX = s.x[j];
      star.imgNormY = s.y[j];
      star.imgIsBg = tgt.isBg;
      star.toX = tgt.x;
      star.toY = tgt.y;
      star.toSize = s.size[j];
      star.toAlpha = s.alpha[j];
      star.starR = s.star_r[j];
      star.starG = s.star_g[j];
      star.starB = s.star_b[j];
      star.imgR = s.img_r[j];
      star.imgG = s.img_g[j];
      star.imgB = s.img_b[j];

      const [tr, tg, tb] = getTargetColorForMode(star);
      star.toR = tr;
      star.toG = tg;
      star.toB = tb;

      assignCosmicFlight(star, k, false);
    }

    state.mode = "image";
    state.morphActive = true;
    state.morphStartTime = performance.now();

    // Gently shift the Moon to upper-right corner so the center artwork shines
    state.moon.targetX = 0.90;
    state.moon.targetY = 0.13;
    state.moon.targetScale = 0.66;
    state.moon.targetAlpha = 0.72;

    heroCard.classList.add("hidden");
    controlDock.classList.remove("hidden");
  }

  function transitionStarsToSky() {
    state.mode = "sky";
    state.peekOriginal = false;
    peekBtn.classList.remove("active");
    tunePanel.classList.add("hidden");
    tuneBtn.setAttribute("aria-expanded", "false");

    for (let i = 0; i < state.stars.length; i++) {
      const star = state.stars[i];
      star.fromX = star.x;
      star.fromY = star.y;
      star.fromSize = star.size;
      star.fromAlpha = star.alpha;
      star.fromR = star.r;
      star.fromG = star.g;
      star.fromB = star.b;

      star.toX = star.skyX;
      star.toY = star.skyY;
      star.toSize = star.skySize;
      star.toAlpha = star.skyAlpha;
      star.toR = star.skyR;
      star.toG = star.skyG;
      star.toB = star.skyB;

      assignCosmicFlight(star, i, true);
    }

    state.morphActive = true;
    state.morphStartTime = performance.now();

    state.moon.targetX = 0.80;
    state.moon.targetY = 0.21;
    state.moon.targetScale = 1.0;
    state.moon.targetAlpha = 1.0;

    controlDock.classList.add("hidden");
    heroCard.classList.remove("hidden");
  }

  function replayAssembly() {
    if (state.mode !== "image" || state.stars.length === 0) return;

    // Scatter outward temporarily into each star's night-sky home, then swoop back in
    for (let i = 0; i < state.stars.length; i++) {
      const star = state.stars[i];
      star.fromX = star.skyX;
      star.fromY = star.skyY;
      star.fromSize = star.skySize;
      star.fromAlpha = star.skyAlpha;
      star.fromR = star.skyR;
      star.fromG = star.skyG;
      star.fromB = star.skyB;
      star.x = star.skyX;
      star.y = star.skyY;

      assignCosmicFlight(star, i, false);
    }

    state.morphActive = true;
    state.morphStartTime = performance.now();
  }

  function applyColorModeSmoothly() {
    if (state.mode !== "image") return;
    for (const star of state.stars) {
      star.colorFromR = star.r;
      star.colorFromG = star.g;
      star.colorFromB = star.b;
      const [tr, tg, tb] = getTargetColorForMode(star);
      star.toR = tr;
      star.toG = tg;
      star.toB = tb;
    }
    state.colorBlendActive = true;
    state.colorBlendStart = performance.now();
  }

  function quinticEaseInOut(t) {
    return t * t * t * (t * (t * 6 - 15) + 10);
  }

  function spawnMeteor(now) {
    const startX = 0.15 + Math.random() * 0.65;
    const startY = 0.04 + Math.random() * 0.35;
    const len = 0.14 + Math.random() * 0.14;
    const angle = Math.PI * (0.16 + Math.random() * 0.14);
    state.meteors.push({
      x: startX,
      y: startY,
      vx: Math.cos(angle) * len,
      vy: Math.sin(angle) * len,
      start: now,
      duration: 650 + Math.random() * 350,
    });
  }

  function drawDiffractionSpike(x, y, radius, alpha, r, g, b) {
    const spikeLen = radius * 3.4;
    ctx.save();
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha * 0.45})`;
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.moveTo(x - spikeLen, y);
    ctx.lineTo(x + spikeLen, y);
    ctx.moveTo(x, y - spikeLen);
    ctx.lineTo(x, y + spikeLen);
    ctx.stroke();
    ctx.restore();
  }

  function renderFrame(now) {
    const tSec = now * 0.001;
    const w = state.width;
    const h = state.height;

    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);

    // 1. Night sky backdrop
    ctx.drawImage(backdropCanvas, 0, 0, w, h);

    // 2. Smoothly update and draw Moon
    const lerpRate = 0.022;
    state.moon.x += (state.moon.targetX - state.moon.x) * lerpRate;
    state.moon.y += (state.moon.targetY - state.moon.y) * lerpRate;
    state.moon.scale += (state.moon.targetScale - state.moon.scale) * lerpRate;
    const targetVisAlpha = state.showMoon ? state.moon.targetAlpha : 0.0;
    state.moon.alpha += (targetVisAlpha - state.moon.alpha) * lerpRate;

    if (state.moon.alpha > 0.01 && moonCanvas.width > 0) {
      const mx = state.moon.x * w;
      const my = state.moon.y * h;
      const pulse = 1.0 + 0.012 * Math.sin(tSec * 0.7);
      const drawW = moonCanvas.width * state.moon.scale * pulse;
      const drawH = moonCanvas.height * state.moon.scale * pulse;
      ctx.save();
      ctx.globalAlpha = state.moon.alpha;
      ctx.drawImage(moonCanvas, mx - drawW / 2, my - drawH / 2, drawW, drawH);
      ctx.restore();
    }

    // 3. Occasional subtle shooting star in idle sky mode
    if (state.mode === "sky" && !state.morphActive) {
      if (now >= state.nextMeteorAt) {
        spawnMeteor(now);
        state.nextMeteorAt = now + 4500 + Math.random() * 5500;
      }
    }
    for (let i = state.meteors.length - 1; i >= 0; i--) {
      const m = state.meteors[i];
      const p = (now - m.start) / m.duration;
      if (p >= 1) {
        state.meteors.splice(i, 1);
        continue;
      }
      const headX = (m.x + m.vx * p) * w;
      const headY = (m.y + m.vy * p) * h;
      const tailP = Math.max(0, p - 0.35);
      const tailX = (m.x + m.vx * tailP) * w;
      const tailY = (m.y + m.vy * tailP) * h;
      const mAlpha = Math.sin(p * Math.PI) * 0.75;

      const mg = ctx.createLinearGradient(tailX, tailY, headX, headY);
      mg.addColorStop(0, "rgba(210, 230, 255, 0)");
      mg.addColorStop(1, `rgba(255, 252, 240, ${mAlpha})`);
      ctx.save();
      ctx.strokeStyle = mg;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(tailX, tailY);
      ctx.lineTo(headX, headY);
      ctx.stroke();
      ctx.restore();
    }

    // 4. Optional "Peek Original" faint image comparison layer (aligned to face crop if active)
    const peekTarget = state.peekOriginal && state.mode === "image" ? 0.42 : 0.0;
    state.peekAlpha += (peekTarget - state.peekAlpha) * 0.12;
    if (state.peekAlpha > 0.008 && state.originalImage) {
      const { rectX, rectY, rectW, rectH } = getFittedImageRect();
      const [cx, cy, cw, ch] = state.cropBox;
      const imgW = state.originalImage.naturalWidth || state.originalImage.width;
      const imgH = state.originalImage.naturalHeight || state.originalImage.height;
      ctx.save();
      ctx.globalAlpha = state.peekAlpha;
      ctx.drawImage(
        state.originalImage,
        cx * imgW,
        cy * imgH,
        cw * imgW,
        ch * imgH,
        rectX,
        rectY,
        rectW,
        rectH
      );
      ctx.restore();
    }

    // 5. Update star migration & color blending
    let stillMorphing = false;
    const elapsedMorph = (now - state.morphStartTime) * 0.001;
    let colorProgress = 1;
    if (state.colorBlendActive) {
      colorProgress = Math.min(1, (now - state.colorBlendStart) / 750);
      if (colorProgress >= 1) state.colorBlendActive = false;
    }

    const stars = state.stars;
    const len = stars.length;

    // Screen compositing in image mode preserves star hues without blowing highlights out;
    // additive lighter compositing makes the open night sky sparkle.
    ctx.save();
    ctx.globalCompositeOperation = state.mode === "image" ? "screen" : "lighter";

    const pointerActive = state.pointer.active;
    const px = state.pointer.x;
    const py = state.pointer.y;
    const viewScale = Math.max(0.95, Math.min(1.65, Math.min(w, h) / 650));

    for (let i = 0; i < len; i++) {
      const s = stars[i];

      if (state.morphActive) {
        const localT = (elapsedMorph - s.delay) / s.duration;
        if (localT <= 0) {
          stillMorphing = true;
        } else if (localT < 1) {
          stillMorphing = true;
          const e = quinticEaseInOut(localT);
          const inv = 1 - e;
          s.x = inv * inv * s.fromX + 2 * inv * e * s.arcX + e * e * s.toX;
          s.y = inv * inv * s.fromY + 2 * inv * e * s.arcY + e * e * s.toY;
          s.size = s.fromSize + (s.toSize - s.fromSize) * e;
          s.alpha = s.fromAlpha + (s.toAlpha - s.fromAlpha) * e;
          s.r = s.fromR + (s.toR - s.fromR) * e;
          s.g = s.fromG + (s.toG - s.fromG) * e;
          s.b = s.fromB + (s.toB - s.fromB) * e;
        } else {
          s.x = s.toX;
          s.y = s.toY;
          s.size = s.toSize;
          s.alpha = s.toAlpha;
          s.r = s.toR;
          s.g = s.toG;
          s.b = s.toB;
        }
      } else if (state.colorBlendActive && s.colorFromR !== undefined) {
        const ce = quinticEaseInOut(colorProgress);
        s.r = s.colorFromR + (s.toR - s.colorFromR) * ce;
        s.g = s.colorFromG + (s.toG - s.colorFromG) * ce;
        s.b = s.colorFromB + (s.toB - s.colorFromB) * ce;
      }

      // Gentle ambient motion in sky mode; steady twinkle in image mode
      let drawX = s.x * w;
      let drawY = s.y * h;
      if (!state.morphActive && (state.mode === "sky" || s.imgIsBg)) {
        const driftAmp = 1.6;
        drawX += Math.cos(tSec * s.driftSpeed + s.driftAngle) * driftAmp;
        drawY += Math.sin(tSec * s.driftSpeed * 0.8 + s.driftAngle) * driftAmp;
      }

      // Twinkle modulation
      const twinkleAmp = state.mode === "image" && !s.imgIsBg ? 0.14 : 0.24;
      let starAlpha = s.alpha * (1 - twinkleAmp * 0.5 + twinkleAmp * 0.5 * Math.sin(tSec * s.twinkleSpeed + s.twinklePhase));
      let starSize = s.size;

      // Subtle cursor stardust shimmer
      if (pointerActive) {
        const dx = drawX - px;
        const dy = drawY - py;
        const d2 = dx * dx + dy * dy;
        if (d2 < 8100) {
          const boost = 1 - Math.sqrt(d2) / 90;
          starAlpha = Math.min(1.0, starAlpha + boost * 0.35);
          starSize += boost * 0.55;
        }
      }

      if (state.mode === "image") {
        starAlpha = s.imgIsBg ? starAlpha * 0.50 : Math.min(1.0, starAlpha * 1.12);
      }
      starAlpha = Math.max(0.05, Math.min(1.0, starAlpha));
      const sprite = getStarSprite(s.r, s.g, s.b);
      const starScale = state.mode === "image" ? (state.starCount >= 9000 ? 3.2 : 4.2) : 4.6;
      const drawDim = starSize * starScale * viewScale;

      ctx.globalAlpha = starAlpha;
      ctx.drawImage(sprite, drawX - drawDim * 0.5, drawY - drawDim * 0.5, drawDim, drawDim);

      if (starSize > 1.85 && starAlpha > 0.78) {
        drawDiffractionSpike(drawX, drawY, starSize * viewScale, starAlpha, Math.round(s.r), Math.round(s.g), Math.round(s.b));
      }
    }

    ctx.restore();

    if (state.morphActive && !stillMorphing) {
      state.morphActive = false;
    }

    requestAnimationFrame(renderFrame);
  }

  // API Helpers
  async function readErrorDetail(resp, fallback) {
    const rawText = await resp.text().catch(() => "");
    try {
      const parsed = JSON.parse(rawText);
      if (parsed && parsed.detail) return String(parsed.detail);
    } catch {
      // Non-JSON response (e.g., proxy 504/413/500)
    }
    const clean = rawText.replace(/<[^>]+>/g, " ").trim().slice(0, 120);
    return clean ? `HTTP ${resp.status}: ${clean}` : `${fallback} (HTTP ${resp.status})`;
  }

  async function loadInitialSky(starCount = state.starCount) {
    showStatus("Illuminating night sky...");
    try {
      const resp = await fetch(`/api/sky?star_count=${encodeURIComponent(starCount)}`);
      if (!resp.ok) throw new Error(await readErrorDetail(resp, "Failed to load initial starfield."));
      const data = await resp.json();
      applySkyPayload(data);
    } catch (err) {
      showError(err.message || "Could not connect to Python backend.");
    } finally {
      hideStatus();
    }
  }

  async function prepareUploadFile(file) {
    const MAX_UPLOAD_BYTES = 1.4 * 1024 * 1024;
    if (file.size <= MAX_UPLOAD_BYTES) {
      return file;
    }

    const imgUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error("Could not read image."));
        el.src = imgUrl;
      });

      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      const maxDim = 1500;
      const scale = Math.min(1, maxDim / Math.max(w, h));
      const outW = Math.max(1, Math.round(w * scale));
      const outH = Math.max(1, Math.round(h * scale));

      const off = document.createElement("canvas");
      off.width = outW;
      off.height = outH;
      const octx = off.getContext("2d");
      octx.drawImage(img, 0, 0, outW, outH);

      const mime = file.type === "image/png" ? "image/png" : "image/jpeg";
      const blob = await new Promise((resolve) => off.toBlob(resolve, mime, 0.90));
      if (!blob) return file;

      if (blob.size > MAX_UPLOAD_BYTES && mime === "image/png") {
        const jpgBlob = await new Promise((resolve) => off.toBlob(resolve, "image/jpeg", 0.90));
        if (jpgBlob) return new File([jpgBlob], "upload.jpg", { type: "image/jpeg" });
      }
      return new File([blob], file.name || "upload.jpg", { type: blob.type });
    } finally {
      URL.revokeObjectURL(imgUrl);
    }
  }

  async function processImageFile(file) {
    if (!file) return;
    if (state.isProcessing) return;

    state.isProcessing = true;

    showStatus("Weaving your image with stars...");

    try {
      const uploadFile = await prepareUploadFile(file);
      state.currentFile = uploadFile;

      // Load image for optional "Peek Original" comparison
      if (state.originalObjectUrl) {
        URL.revokeObjectURL(state.originalObjectUrl);
      }
      state.originalObjectUrl = URL.createObjectURL(uploadFile);
      const previewImg = new Image();
      previewImg.onload = () => {
        state.originalImage = previewImg;
      };
      previewImg.src = state.originalObjectUrl;

      const form = new FormData();
      form.append("file", uploadFile);
      form.append("star_count", String(state.starCount));
      form.append("detail_boost", String(state.detailBoost));
      form.append("bg_fraction", "0.025");
      form.append("invert", state.invert ? "true" : "false");
      form.append("focus_mode", state.focusMode);
      form.append("star_style", state.starStyle);

      const resp = await fetch("/api/transform", {
        method: "POST",
        body: form,
      });

      if (!resp.ok) {
        throw new Error(await readErrorDetail(resp, "Unable to transform this image."));
      }

      const payload = await resp.json();
      transitionStarsToImage(payload);
    } catch (err) {
      showError(err.message || "Failed to process image.");
    } finally {
      state.isProcessing = false;
      hideStatus();
    }
  }

  // Generate a crisp luminous sample flower image and send it through the real backend pipeline
  function generateAndRunSample() {
    const off = document.createElement("canvas");
    off.width = 640;
    off.height = 640;
    const octx = off.getContext("2d");

    // Dark cosmic canvas
    const bg = octx.createRadialGradient(320, 310, 30, 320, 320, 320);
    bg.addColorStop(0, "#1d1035");
    bg.addColorStop(0.65, "#090814");
    bg.addColorStop(1, "#000000");
    octx.fillStyle = bg;
    octx.fillRect(0, 0, 640, 640);

    // Layered luminous rose petals
    octx.save();
    octx.translate(320, 295);
    const rings = [
      { count: 10, r: 155, pw: 92, ph: 120, c1: "#ff88a8", c2: "#5a1432" },
      { count: 8, r: 112, pw: 74, ph: 95, c1: "#ffb0c8", c2: "#8d204c" },
      { count: 6, r: 72, pw: 55, ph: 72, c1: "#ffd6e4", c2: "#b83264" },
      { count: 5, r: 36, pw: 34, ph: 44, c1: "#fff2f6", c2: "#df5886" },
    ];
    rings.forEach((ring, rIdx) => {
      for (let i = 0; i < ring.count; i++) {
        const ang = (i / ring.count) * Math.PI * 2 + rIdx * 0.35;
        octx.save();
        octx.rotate(ang);
        octx.translate(0, -ring.r * 0.52);
        const pg = octx.createRadialGradient(0, -ring.ph * 0.25, 6, 0, 0, ring.ph);
        pg.addColorStop(0, ring.c1);
        pg.addColorStop(1, ring.c2);
        octx.fillStyle = pg;
        octx.beginPath();
        octx.ellipse(0, 0, ring.pw * 0.55, ring.ph * 0.65, 0, 0, Math.PI * 2);
        octx.fill();
        octx.strokeStyle = "rgba(255, 240, 246, 0.35)";
        octx.lineWidth = 1.6;
        octx.stroke();
        octx.restore();
      }
    });

    // Radiant center
    const core = octx.createRadialGradient(0, 0, 2, 0, 0, 42);
    core.addColorStop(0, "#fff8e8");
    core.addColorStop(0.5, "#ffd08a");
    core.addColorStop(1, "rgba(255, 160, 120, 0)");
    octx.fillStyle = core;
    octx.beginPath();
    octx.arc(0, 0, 42, 0, Math.PI * 2);
    octx.fill();
    octx.restore();

    // Stem & leaves
    octx.strokeStyle = "#76d6a2";
    octx.lineWidth = 7;
    octx.lineCap = "round";
    octx.beginPath();
    octx.moveTo(320, 445);
    octx.quadraticCurveTo(312, 520, 326, 595);
    octx.stroke();

    const drawLeaf = (lx, ly, rot) => {
      octx.save();
      octx.translate(lx, ly);
      octx.rotate(rot);
      const lg = octx.createLinearGradient(-40, 0, 40, 0);
      lg.addColorStop(0, "#31805a");
      lg.addColorStop(0.6, "#88f0b8");
      lg.addColorStop(1, "#256044");
      octx.fillStyle = lg;
      octx.beginPath();
      octx.ellipse(0, 0, 46, 20, 0, 0, Math.PI * 2);
      octx.fill();
      octx.restore();
    };
    drawLeaf(270, 515, -0.45);
    drawLeaf(368, 540, 0.42);

    off.toBlob((blob) => {
      if (!blob) return;
      const sampleFile = new File([blob], "celestial-rose.png", { type: "image/png" });
      processImageFile(sampleFile);
    }, "image/png");
  }

  function downloadArtwork() {
    const link = document.createElement("a");
    link.download = "nocturne-starlight.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  // Event wiring
  uploadHeroBtn.addEventListener("click", () => fileInput.click());
  uploadDockBtn.addEventListener("click", () => fileInput.click());
  sampleBtn.addEventListener("click", generateAndRunSample);
  replayBtn.addEventListener("click", replayAssembly);
  saveBtn.addEventListener("click", downloadArtwork);
  resetBtn.addEventListener("click", transitionStarsToSky);

  peekBtn.addEventListener("click", () => {
    state.peekOriginal = !state.peekOriginal;
    peekBtn.classList.toggle("active", state.peekOriginal);
  });

  tuneBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isHidden = tunePanel.classList.toggle("hidden");
    tuneBtn.setAttribute("aria-expanded", String(!isHidden));
  });

  document.addEventListener("click", (e) => {
    if (!tunePanel.classList.contains("hidden") && !tunePanel.contains(e.target) && e.target !== tuneBtn) {
      tunePanel.classList.add("hidden");
      tuneBtn.setAttribute("aria-expanded", "false");
    }
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) {
      processImageFile(file);
    }
    fileInput.value = "";
  });

  // Color mode segmented control
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.colorMode = btn.dataset.colorMode;
      applyColorModeSmoothly();
    });
  });

  function bindModeChips(selector, stateKey, dataProp) {
    document.querySelectorAll(selector).forEach((chip) => {
      chip.addEventListener("click", () => {
        const nextVal = chip.dataset[dataProp];
        if (nextVal === state[stateKey]) return;
        document.querySelectorAll(selector).forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        state[stateKey] = nextVal;
        if (state.mode === "image" && state.currentFile) {
          processImageFile(state.currentFile);
        }
      });
    });
  }

  bindModeChips("[data-focus-mode]", "focusMode", "focusMode");
  bindModeChips("[data-star-style]", "starStyle", "starStyle");

  // Star count presets
  document.querySelectorAll("[data-star-count]").forEach((chip) => {
    chip.addEventListener("click", async () => {
      const nextCount = Number(chip.dataset.starCount);
      if (nextCount === state.starCount) return;

      document.querySelectorAll("[data-star-count]").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.starCount = nextCount;
      updateBadge();

      if (state.mode === "image" && state.currentFile) {
        await processImageFile(state.currentFile);
        try {
          const skyResp = await fetch(`/api/sky?star_count=${nextCount}`);
          if (skyResp.ok) {
            const skyData = await skyResp.json();
            const skyStars = skyData.stars;
            for (let i = 0; i < Math.min(state.stars.length, skyData.count); i++) {
              state.stars[i].skyX = skyStars.x[i];
              state.stars[i].skyY = skyStars.y[i];
              state.stars[i].skySize = skyStars.size[i];
              state.stars[i].skyAlpha = skyStars.alpha[i];
              state.stars[i].skyR = skyStars.star_r[i];
              state.stars[i].skyG = skyStars.star_g[i];
              state.stars[i].skyB = skyStars.star_b[i];
            }
          }
        } catch {
          // Existing sky homes remain valid fallback
        }
      } else {
        loadInitialSky(nextCount);
      }
    });
  });

  // Detail focus slider
  detailSlider.addEventListener("input", () => {
    const pct = Number(detailSlider.value);
    detailVal.textContent = `${pct}%`;
    state.detailBoost = pct / 100;
    if (state.mode === "image" && state.currentFile) {
      clearTimeout(detailDebounce);
      detailDebounce = setTimeout(() => {
        processImageFile(state.currentFile);
      }, 220);
    }
  });

  invertToggle.addEventListener("change", () => {
    state.invert = invertToggle.checked;
    if (state.mode === "image" && state.currentFile) {
      processImageFile(state.currentFile);
    }
  });

  moonToggle.addEventListener("change", () => {
    state.showMoon = moonToggle.checked;
  });

  // Full-window drag & drop
  window.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth++;
    dropOverlay.classList.remove("hidden");
  });

  window.addEventListener("dragover", (e) => {
    e.preventDefault();
  });

  window.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      dropOverlay.classList.add("hidden");
    }
  });

  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay.classList.add("hidden");
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      if (!file.type.startsWith("image/")) {
        showError("Please drop an image file (PNG, JPG, WebP, etc.).");
        return;
      }
      processImageFile(file);
    }
  });

  // Pointer shimmer tracking
  canvas.addEventListener("pointermove", (e) => {
    state.pointer.x = e.clientX;
    state.pointer.y = e.clientY;
    state.pointer.active = true;
  });

  canvas.addEventListener("pointerleave", () => {
    state.pointer.active = false;
  });

  window.addEventListener("resize", resizeCanvas);

  // Boot
  resizeCanvas();
  loadInitialSky(state.starCount).then(() => {
    requestAnimationFrame(renderFrame);
  });
})();
