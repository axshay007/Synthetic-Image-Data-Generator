/* Client-side Synthetic Image Data Generator Engine (Canvas + Pure JS).
 * Mirrors the Python engine (realism_ops.py, augmenter.py, quality_filter.py,
 * visualization_utils.py) so the full studio runs directly on GitHub Pages
 * with zero backend server and complete privacy (images stay in the browser).
 */
(function (global) {
  const PRESETS = {
    photoreal_medical: {
      maxRotDeg: 18,
      hflip: true,
      vflip: true,
      cropMin: 0.76,
      cropMax: 0.94,
      brightMin: 0.88,
      brightMax: 1.12,
      contrastMin: 0.90,
      contrastMax: 1.12,
      satMin: 0.90,
      satMax: 1.10,
      blurProb: 0.14,
      noiseStrength: 4.2,
      elasticStrength: 0.042,
      lightingStrength: 0.22,
      tempShift: 0.075,
      vignetteStrength: 0.18,
    },
    photoreal_face: {
      maxRotDeg: 12,
      hflip: true,
      vflip: false,
      cropMin: 0.80,
      cropMax: 0.95,
      brightMin: 0.88,
      brightMax: 1.10,
      contrastMin: 0.90,
      contrastMax: 1.12,
      satMin: 0.90,
      satMax: 1.10,
      blurProb: 0.10,
      noiseStrength: 3.8,
      elasticStrength: 0.032,
      lightingStrength: 0.18,
      tempShift: 0.065,
      vignetteStrength: 0.14,
    },
    medical_skin: {
      maxRotDeg: 25,
      hflip: true,
      vflip: true,
      cropMin: 0.78,
      cropMax: 0.98,
      brightMin: 0.82,
      brightMax: 1.18,
      contrastMin: 0.85,
      contrastMax: 1.18,
      satMin: 0.85,
      satMax: 1.15,
      blurProb: 0.18,
      noiseStrength: 6.5,
      elasticStrength: 0.05,
      lightingStrength: 0.24,
      tempShift: 0.08,
      vignetteStrength: 0.2,
    },
    general: {
      maxRotDeg: 35,
      hflip: true,
      vflip: false,
      cropMin: 0.70,
      cropMax: 0.98,
      brightMin: 0.72,
      brightMax: 1.28,
      contrastMin: 0.75,
      contrastMax: 1.30,
      satMin: 0.75,
      satMax: 1.25,
      blurProb: 0.22,
      noiseStrength: 8.5,
      elasticStrength: 0.055,
      lightingStrength: 0.26,
      tempShift: 0.10,
      vignetteStrength: 0.22,
    },
    strict: {
      maxRotDeg: 12,
      hflip: true,
      vflip: false,
      cropMin: 0.88,
      cropMax: 0.99,
      brightMin: 0.90,
      brightMax: 1.10,
      contrastMin: 0.92,
      contrastMax: 1.10,
      satMin: 0.92,
      satMax: 1.08,
      blurProb: 0.08,
      noiseStrength: 3.0,
      elasticStrength: 0.025,
      lightingStrength: 0.14,
      tempShift: 0.04,
      vignetteStrength: 0.12,
    },
  };

  function createRng(seed) {
    let s = (seed >>> 0) || 42;
    return function next() {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randRange(rng, min, max) {
    return min + rng() * (max - min);
  }

  function randGauss(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function clamp255(v) {
    return v <= 0 ? 0 : (v >= 255 ? 255 : Math.round(v));
  }

  function makeCanvas(w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    return c;
  }

  function channelStats(imageData) {
    const d = imageData.data;
    const n = d.length / 4;
    let rSum = 0, gSum = 0, bSum = 0;
    for (let i = 0; i < d.length; i += 4) {
      rSum += d[i];
      gSum += d[i + 1];
      bSum += d[i + 2];
    }
    const rMean = rSum / n, gMean = gSum / n, bMean = bSum / n;
    let rVar = 0, gVar = 0, bVar = 0;
    for (let i = 0; i < d.length; i += 4) {
      rVar += (d[i] - rMean) ** 2;
      gVar += (d[i + 1] - gMean) ** 2;
      bVar += (d[i + 2] - bMean) ** 2;
    }
    return {
      mean: [rMean, gMean, bMean],
      std: [Math.sqrt(rVar / n) || 1, Math.sqrt(gVar / n) || 1, Math.sqrt(bVar / n) || 1],
    };
  }

  function applyToneTransfer(srcData, refStats, strength) {
    const srcStats = channelStats(srcData);
    const d = srcData.data;
    const alpha = Math.max(0, Math.min(1, strength));
    const ratio = [0, 1, 2].map((c) => {
      const r = Math.max(0.72, Math.min(1.38, refStats.std[c] / srcStats.std[c]));
      return 1 * (1 - alpha) + r * alpha;
    });
    const targetMean = [0, 1, 2].map((c) => srcStats.mean[c] * (1 - alpha) + refStats.mean[c] * alpha);
    for (let i = 0; i < d.length; i += 4) {
      d[i] = clamp255((d[i] - srcStats.mean[0]) * ratio[0] + targetMean[0]);
      d[i + 1] = clamp255((d[i + 1] - srcStats.mean[1]) * ratio[1] + targetMean[1]);
      d[i + 2] = clamp255((d[i + 2] - srcStats.mean[2]) * ratio[2] + targetMean[2]);
    }
  }

  function applyElasticWarp(canvas, rng, strength) {
    const w = canvas.width, h = canvas.height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const src = ctx.getImageData(0, 0, w, h);
    const dst = ctx.createImageData(w, h);
    const sd = src.data, dd = dst.data;

    const ampX = w * strength * randRange(rng, 0.55, 1.0);
    const ampY = h * strength * randRange(rng, 0.55, 1.0);
    const freqX = randRange(rng, 1.2, 2.6) * Math.PI / w;
    const freqY = randRange(rng, 1.2, 2.6) * Math.PI / h;
    const ph1 = randRange(rng, 0, Math.PI * 2);
    const ph2 = randRange(rng, 0, Math.PI * 2);

    for (let y = 0; y < h; y++) {
      // Taper warp to 0 near borders so edges remain naturally anchored
      const ey = Math.sin((y / (h - 1)) * Math.PI);
      for (let x = 0; x < w; x++) {
        const ex = Math.sin((x / (w - 1)) * Math.PI);
        const env = ex * ey;
        const sx = x + Math.sin(y * freqY + ph1) * ampX * env;
        const sy = y + Math.cos(x * freqX + ph2) * ampY * env;

        const x0 = Math.max(0, Math.min(w - 1, Math.floor(sx)));
        const y0 = Math.max(0, Math.min(h - 1, Math.floor(sy)));
        const x1 = Math.min(w - 1, x0 + 1);
        const y1 = Math.min(h - 1, y0 + 1);
        const fx = Math.max(0, Math.min(1, sx - x0));
        const fy = Math.max(0, Math.min(1, sy - y0));

        const i00 = (y0 * w + x0) * 4;
        const i10 = (y0 * w + x1) * 4;
        const i01 = (y1 * w + x0) * 4;
        const i11 = (y1 * w + x1) * 4;
        const di = (y * w + x) * 4;

        for (let c = 0; c < 3; c++) {
          const top = sd[i00 + c] * (1 - fx) + sd[i10 + c] * fx;
          const bot = sd[i01 + c] * (1 - fx) + sd[i11 + c] * fx;
          dd[di + c] = top * (1 - fy) + bot * fy;
        }
        dd[di + 3] = 255;
      }
    }
    ctx.putImageData(dst, 0, 0);
  }

  function applyPhotometricAndRealismOps(canvas, p, rng, useRealism) {
    const w = canvas.width, h = canvas.height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;

    const bright = randRange(rng, p.brightMin, p.brightMax);
    const contrast = randRange(rng, p.contrastMin, p.contrastMax);
    const sat = randRange(rng, p.satMin, p.satMax);
    const tempShift = useRealism && rng() < 0.65 ? randRange(rng, -p.tempShift, p.tempShift) : 0;
    const rGain = 1 + tempShift;
    const gGain = 1 + tempShift * 0.12;
    const bGain = 1 - tempShift;
    const gamma = useRealism && rng() < 0.60 ? randRange(rng, 0.88, 1.15) : 1.0;

    // Directional or radial lighting parameters
    const doLight = useRealism && rng() < 0.80;
    const lightMode = rng() < 0.5 ? "linear" : "radial";
    const lightStrength = randRange(rng, 0.08, p.lightingStrength);
    const lightAngle = randRange(rng, 0, Math.PI * 2);
    const ldx = Math.cos(lightAngle), ldy = Math.sin(lightAngle);
    const lcx = randRange(rng, 0.2, 0.8), lcy = randRange(rng, 0.2, 0.8);
    const brightCenter = rng() < 0.65;

    // Lens vignette
    const doVignette = useRealism && rng() < 0.55;
    const vigStrength = randRange(rng, 0.06, p.vignetteStrength);

    // Camera noise
    const doNoise = useRealism ? rng() < 0.72 : rng() < 0.22;
    const sigma = useRealism ? randRange(rng, 1.2, p.noiseStrength) : randRange(rng, 2.5, p.noiseStrength);

    for (let y = 0; y < h; y++) {
      const ny = y / (h - 1);
      const cy = ny * 2 - 1;
      for (let x = 0; x < w; x++) {
        const nx = x / (w - 1);
        const cx = nx * 2 - 1;
        const i = (y * w + x) * 4;

        let r = d[i], g = d[i + 1], b = d[i + 2];

        // Brightness + contrast + saturation
        r = ((r * bright - 128) * contrast + 128) * rGain;
        g = ((g * bright - 128) * contrast + 128) * gGain;
        b = ((b * bright - 128) * contrast + 128) * bGain;
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        r = lum + (r - lum) * sat;
        g = lum + (g - lum) * sat;
        b = lum + (b - lum) * sat;

        // Gamma
        if (gamma !== 1.0) {
          r = 255 * Math.pow(Math.max(0, Math.min(1, r / 255)), gamma);
          g = 255 * Math.pow(Math.max(0, Math.min(1, g / 255)), gamma);
          b = 255 * Math.pow(Math.max(0, Math.min(1, b / 255)), gamma);
        }

        // Directional / radial illumination gradient
        if (doLight) {
          let gain = 1.0;
          if (lightMode === "linear") {
            const proj = (cx * ldx + cy * ldy) / 1.414;
            gain = 1.0 + proj * lightStrength;
          } else {
            const dist = Math.hypot(nx - lcx, ny - lcy);
            const falloff = Math.min(1.0, dist / 0.95);
            gain = brightCenter
              ? 1.0 + lightStrength * 0.6 - falloff * lightStrength
              : 1.0 - lightStrength * 0.5 + falloff * lightStrength;
          }
          r *= gain;
          g *= gain;
          b *= gain;
        }

        // Optical vignetting
        if (doVignette) {
          const r2 = cx * cx + cy * cy;
          const vGain = Math.max(0.55, 1.0 - vigStrength * Math.pow(r2 / 2.0, 1.35));
          r *= vGain;
          g *= vGain;
          b *= vGain;
        }

        // Signal-aware camera ISP noise
        if (doNoise) {
          const lNorm = Math.max(0, Math.min(1, lum / 255));
          const scale = useRealism ? (1.15 - 0.5 * lNorm) : 1.0;
          const n = randGauss(rng) * sigma * scale;
          const cr = useRealism ? randGauss(rng) * sigma * 0.25 : 0;
          const cb = useRealism ? randGauss(rng) * sigma * 0.25 : 0;
          r += n + cr;
          g += n;
          b += n + cb;
        }

        d[i] = clamp255(r);
        d[i + 1] = clamp255(g);
        d[i + 2] = clamp255(b);
        d[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function synthesizeVariant(seedCanvas, refCanvas, options, rng) {
    const p = PRESETS[options.preset] || PRESETS.photoreal_medical;
    const size = options.imageSize;
    const useRealism = options.mode === "realistic" && options.enableRealismOps;
    const useTone = options.mode === "realistic" && options.enableToneTransfer && refCanvas && refCanvas !== seedCanvas;

    const work = makeCanvas(size, size);
    const wctx = work.getContext("2d", { willReadFrequently: true });
    wctx.drawImage(seedCanvas, 0, 0, size, size);

    // Optional cross-seed skin/lighting tone transfer before geometry
    if (useTone && rng() < 0.78) {
      const refTmp = makeCanvas(size, size);
      const rctx = refTmp.getContext("2d", { willReadFrequently: true });
      rctx.drawImage(refCanvas, 0, 0, size, size);
      const refStats = channelStats(rctx.getImageData(0, 0, size, size));
      const srcData = wctx.getImageData(0, 0, size, size);
      const strength = randRange(rng, options.toneStrength * 0.45, options.toneStrength);
      applyToneTransfer(srcData, refStats, strength);
      wctx.putImageData(srcData, 0, 0);
    }

    // Geometry: flips + rotation (with interior trim in realistic mode) + crop
    const geom = makeCanvas(size, size);
    const gctx = geom.getContext("2d");
    // Edge mean color fill
    const edgeSample = wctx.getImageData(0, 0, size, 1).data;
    gctx.fillStyle = `rgb(${edgeSample[0]},${edgeSample[1]},${edgeSample[2]})`;
    gctx.fillRect(0, 0, size, size);

    const hflip = p.hflip && rng() < 0.5 ? -1 : 1;
    const vflip = p.vflip && rng() < 0.5 ? -1 : 1;
    const angleDeg = randRange(rng, -p.maxRotDeg, p.maxRotDeg);
    const rad = (angleDeg * Math.PI) / 180;
    const absRad = Math.abs(rad);
    const safeZoom = useRealism ? Math.max(1.04, Math.cos(absRad) + Math.sin(absRad)) : 1.0;

    gctx.save();
    gctx.translate(size / 2, size / 2);
    gctx.rotate(rad);
    gctx.scale(hflip * safeZoom, vflip * safeZoom);
    gctx.drawImage(work, -size / 2, -size / 2, size, size);
    gctx.restore();

    // Random crop / zoom
    const cropScale = rng() < 0.85 ? randRange(rng, p.cropMin, p.cropMax) : 1.0;
    const cw = Math.max(8, Math.round(size * cropScale));
    const ch = Math.max(8, Math.round(size * cropScale));
    const left = Math.floor(rng() * (size - cw + 1));
    const top = Math.floor(rng() * (size - ch + 1));

    const out = makeCanvas(size, size);
    const octx = out.getContext("2d", { willReadFrequently: true });
    if (rng() < p.blurProb) {
      octx.filter = `blur(${randRange(rng, 0.3, 0.8).toFixed(2)}px)`;
    }
    octx.drawImage(geom, left, top, cw, ch, 0, 0, size, size);
    octx.filter = "none";

    // Smooth elastic organic contour deformation
    if (useRealism && rng() < 0.75) {
      applyElasticWarp(out, rng, p.elasticStrength);
    }

    // Photometric + lighting gradient + white balance + vignette + camera ISP noise
    applyPhotometricAndRealismOps(out, p, rng, useRealism);

    return out;
  }

  function canvasToGrayArray(canvas, w, h) {
    const tmp = makeCanvas(w, h);
    const ctx = tmp.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, w, h);
    const d = ctx.getImageData(0, 0, w, h).data;
    const gray = new Float32Array(w * h);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      gray[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    }
    return gray;
  }

  function computeDHash(canvas) {
    const gray = canvasToGrayArray(canvas, 9, 8);
    let bits = 0n;
    for (let r = 0; r < 8; r++) {
      const off = r * 9;
      for (let c = 0; c < 8; c++) {
        bits = (bits << 1n) | (gray[off + c] < gray[off + c + 1] ? 1n : 0n);
      }
    }
    return bits;
  }

  function hammingDistance(h1, h2) {
    let x = h1 ^ h2;
    let count = 0;
    while (x > 0n) {
      count += Number(x & 1n);
      x >>= 1n;
    }
    return count;
  }

  function evaluateQuality(canvas, seedHashes, keptHashes, thresholds) {
    const probe = 64;
    const gray = canvasToGrayArray(canvas, probe, probe);

    // Contrast std & clipped ratio
    let sum = 0, clipped = 0;
    for (let i = 0; i < gray.length; i++) {
      sum += gray[i];
      if (gray[i] <= 3 || gray[i] >= 252) clipped++;
    }
    const mean = sum / gray.length;
    let vSum = 0;
    for (let i = 0; i < gray.length; i++) vSum += (gray[i] - mean) ** 2;
    const contrastStd = Math.sqrt(vSum / gray.length);
    const clippedRatio = clipped / gray.length;

    // Sharpness (mean spatial gradient energy)
    let gradSum = 0, gradCount = 0;
    for (let y = 0; y < probe - 1; y++) {
      for (let x = 0; x < probe - 1; x++) {
        const cur = gray[y * probe + x];
        gradSum += Math.abs(gray[y * probe + x + 1] - cur) + Math.abs(gray[(y + 1) * probe + x] - cur);
        gradCount++;
      }
    }
    const sharpness = gradSum / Math.max(1, gradCount);

    const dhash = computeDHash(canvas);
    const dhashHex = dhash.toString(16).padStart(16, "0");

    let nearestSeed = seedHashes.length ? Infinity : null;
    for (const sh of seedHashes) {
      const dist = hammingDistance(dhash, sh);
      if (dist < nearestSeed) nearestSeed = dist;
    }
    let nearestKept = keptHashes.length ? Infinity : null;
    for (const kh of keptHashes) {
      const dist = hammingDistance(dhash, kh);
      if (dist < nearestKept) nearestKept = dist;
    }

    // Composite 0-100 Realism Score matching Python quality_filter.py
    const sharpS = sharpness <= 0 ? 0 : (sharpness < 18 ? Math.min(1, sharpness / 9) : Math.max(0.6, 1 - (sharpness - 18) / 60));
    const contrastS = contrastStd < 8 ? (contrastStd / 8) * 0.35 : (contrastStd <= 68 ? Math.min(1, 0.35 + (contrastStd - 8) / 30) : Math.max(0.65, 1 - (contrastStd - 68) / 80));
    const exposureS = Math.max(0, 1 - clippedRatio * 3.5);
    const noveltyS = nearestSeed === null ? 0.85 : (nearestSeed <= 32 ? Math.min(1, 0.35 + nearestSeed / 14) : Math.max(0.65, 1 - (nearestSeed - 32) / 40));
    const realismScore = Math.round(Math.max(0, Math.min(100, (0.30 * sharpS + 0.25 * contrastS + 0.25 * exposureS + 0.20 * noveltyS) * 100)) * 10) / 10;

    let rejectReason = null;
    if (contrastStd < thresholds.minContrastStd) rejectReason = "low_contrast";
    else if (sharpness < thresholds.minSharpness) rejectReason = "blurry";
    else if (clippedRatio > 0.25) rejectReason = "clipped_exposure";
    else if (nearestSeed !== null && thresholds.minSeedHashDistance > 0 && nearestSeed < thresholds.minSeedHashDistance) rejectReason = "near_seed_duplicate";
    else if (nearestKept !== null && thresholds.minHashDistance > 0 && nearestKept < thresholds.minHashDistance) rejectReason = "duplicate";

    return {
      accepted: rejectReason === null,
      rejectReason,
      dhash,
      dhashHex,
      contrastStd: Math.round(contrastStd * 100) / 100,
      sharpness: Math.round(sharpness * 100) / 100,
      clippedRatio: Math.round(clippedRatio * 10000) / 10000,
      realismScore,
      nearestSeedDistance: nearestSeed,
      nearestKeptDistance: nearestKept,
    };
  }

  function createDemoSeeds(size = 128) {
    const rng = createRng(123);
    const classes = ["fungal_infection", "injury"];
    const result = {};

    for (const cls of classes) {
      result[cls] = [];
      for (let i = 0; i < 10; i++) {
        const c = makeCanvas(size, size);
        const ctx = c.getContext("2d");
        const br = Math.floor(randRange(rng, 195, 228));
        const bg = Math.floor(randRange(rng, 150, 185));
        const bb = Math.floor(randRange(rng, 120, 155));
        ctx.fillStyle = `rgb(${br},${bg},${bb})`;
        ctx.fillRect(0, 0, size, size);

        // Soft mottled background skin tone
        for (let m = 0; m < 18; m++) {
          const bx = randRange(rng, 0, size);
          const by = randRange(rng, 0, size);
          const rad = randRange(rng, 8, 28);
          const delta = Math.floor(randRange(rng, -18, 18));
          ctx.fillStyle = `rgba(${clamp255(br + delta)},${clamp255(bg + delta)},${clamp255(bb + delta)},0.55)`;
          ctx.beginPath();
          ctx.arc(bx, by, rad, 0, Math.PI * 2);
          ctx.fill();
        }

        const cx = size / 2 + randRange(rng, -14, 14);
        const cy = size / 2 + randRange(rng, -14, 14);

        if (cls === "injury") {
          const rx = randRange(rng, 22, 36);
          const ry = randRange(rng, 8, 16);
          ctx.fillStyle = "rgba(165,72,78,0.88)";
          ctx.beginPath();
          ctx.ellipse(cx, cy, rx + 7, ry + 7, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "rgb(115,28,34)";
          ctx.beginPath();
          ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "rgb(198,62,55)";
          ctx.lineWidth = randRange(rng, 2, 4);
          ctx.beginPath();
          ctx.moveTo(cx - rx + 6, cy + randRange(rng, -3, 3));
          ctx.lineTo(cx + rx - 6, cy + randRange(rng, -3, 3));
          ctx.stroke();
        } else {
          const ro = randRange(rng, 22, 34);
          const ri = Math.max(8, ro - randRange(rng, 8, 13));
          ctx.fillStyle = "rgb(168,62,68)";
          ctx.beginPath();
          ctx.arc(cx, cy, ro, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = `rgb(${clamp255(br + 5)},${clamp255(bg + 8)},${clamp255(bb + 5)})`;
          ctx.beginPath();
          ctx.arc(cx, cy, ri, 0, Math.PI * 2);
          ctx.fill();
          for (let d = 0; d < 14; d++) {
            const ang = randRange(rng, 0, Math.PI * 2);
            const dist = randRange(rng, ri, ro);
            ctx.fillStyle = "rgba(232,202,188,0.9)";
            ctx.beginPath();
            ctx.arc(cx + Math.cos(ang) * dist, cy + Math.sin(ang) * dist, randRange(rng, 2, 4.5), 0, Math.PI * 2);
            ctx.fill();
          }
        }

        result[cls].push({
          filename: `${cls}_seed_${String(i + 1).padStart(3, "0")}.png`,
          canvas: c,
          dataUrl: c.toDataURL("image/png"),
        });
      }
    }
    return result;
  }

  function buildContactSheet(samplesByClass, tileSize = 112, maxPerSide = 6) {
    const margin = 12, labelW = 148, rowGap = 8, sectionGap = 20, headerH = 44;
    const classes = Object.keys(samplesByClass);
    const canvasW = labelW + margin + maxPerSide * (tileSize + margin);
    const sectionH = 2 * tileSize + rowGap + 22;
    const canvasH = headerH + Math.max(1, classes.length) * (sectionH + sectionGap) + margin;

    const out = makeCanvas(canvasW, canvasH);
    const ctx = out.getContext("2d");
    ctx.fillStyle = "#12141a";
    ctx.fillRect(0, 0, canvasW, canvasH);

    ctx.fillStyle = "#ebeef5";
    ctx.font = "600 12px monospace";
    ctx.fillText("Synthetic Image Studio  |  Seed (Blue)  vs  Realistic / Augment (Teal/Green)", margin, 26);

    let y = headerH;
    for (const clsName of classes) {
      const { seeds, generated } = samplesByClass[clsName];
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 12px monospace";
      ctx.fillText(`CLASS: ${clsName}`, margin, y + 10);

      const ySeed = y + 18;
      const yGen = ySeed + tileSize + rowGap;
      ctx.fillStyle = "#78afff";
      ctx.font = "600 11px monospace";
      ctx.fillText("REAL SEEDS", margin, ySeed + tileSize / 2 + 4);
      ctx.fillStyle = "#6edc96";
      ctx.fillText("GENERATED", margin, yGen + tileSize / 2 + 4);

      seeds.slice(0, maxPerSide).forEach((s, i) => {
        const x = labelW + margin + i * (tileSize + margin);
        ctx.drawImage(s.canvas, x, ySeed, tileSize, tileSize);
        ctx.strokeStyle = "#4b91ff";
        ctx.lineWidth = 2;
        ctx.strokeRect(x, ySeed, tileSize, tileSize);
      });

      generated.slice(0, maxPerSide).forEach((g, i) => {
        const x = labelW + margin + i * (tileSize + margin);
        ctx.drawImage(g.canvas, x, yGen, tileSize, tileSize);
        const color = g.source === "realistic" ? "#2dd4a8" : "#46d27d";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, yGen, tileSize, tileSize);
        ctx.fillStyle = "rgba(15,18,24,0.85)";
        ctx.fillRect(x + 4, yGen + 4, 34, 16);
        ctx.fillStyle = color;
        ctx.font = "700 10px monospace";
        ctx.fillText(g.source === "realistic" ? "REA" : g.source.toUpperCase().slice(0, 3), x + 8, yGen + 15);
      });

      y += sectionH + sectionGap;
    }

    return out;
  }

  function dataUrlToBytes(dataUrl) {
    const b64 = dataUrl.split(",")[1];
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  global.StudioEngine = {
    createRng,
    makeCanvas,
    synthesizeVariant,
    computeDHash,
    evaluateQuality,
    createDemoSeeds,
    buildContactSheet,
    dataUrlToBytes,
  };
})(window);
