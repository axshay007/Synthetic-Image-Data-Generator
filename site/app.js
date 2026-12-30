(() => {
  const {
    createRng,
    makeCanvas,
    synthesizeVariant,
    computeDHash,
    evaluateQuality,
    createDemoSeeds,
    buildContactSheet,
    dataUrlToBytes,
  } = window.StudioEngine;

  const state = {
    mode: "realistic",
    seedsByClass: {}, // { className: [{ filename, canvas, dataUrl }] }
    lastRun: null,    // { runId, elapsedSeconds, items, stats, notes, contactDataUrl }
    excluded: new Set(),
    activeTab: "seeds",
    inspectedItem: null,
  };

  const els = {
    demoBtnTop: document.getElementById("demoBtnTop"),
    demoBtnEmpty: document.getElementById("demoBtnEmpty"),
    browseBtnEmpty: document.getElementById("browseBtnEmpty"),
    clearSeedsBtn: document.getElementById("clearSeedsBtn"),
    classNameInput: document.getElementById("classNameInput"),
    existingClasses: document.getElementById("existingClasses"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    classSummaryList: document.getElementById("classSummaryList"),
    modeHint: document.getElementById("modeHint"),
    presetSelect: document.getElementById("presetSelect"),
    imageSizeSelect: document.getElementById("imageSizeSelect"),
    targetCountInput: document.getElementById("targetCountInput"),
    targetCountNumber: document.getElementById("targetCountNumber"),
    realismOpsCheck: document.getElementById("realismOpsCheck"),
    toneTransferCheck: document.getElementById("toneTransferCheck"),
    includeSeedsCheck: document.getElementById("includeSeedsCheck"),
    minHashInput: document.getElementById("minHashInput"),
    minSeedHashInput: document.getElementById("minSeedHashInput"),
    minSharpnessInput: document.getElementById("minSharpnessInput"),
    minContrastInput: document.getElementById("minContrastInput"),
    toneStrengthInput: document.getElementById("toneStrengthInput"),
    generateBtn: document.getElementById("generateBtn"),
    generateSpinner: document.getElementById("generateSpinner"),
    generateBtnLabel: document.getElementById("generateBtnLabel"),
    emptyState: document.getElementById("emptyState"),
    activeWorkspace: document.getElementById("activeWorkspace"),
    runSummaryBar: document.getElementById("runSummaryBar"),
    runNotesBox: document.getElementById("runNotesBox"),
    metricGenerated: document.getElementById("metricGenerated"),
    metricRealism: document.getElementById("metricRealism"),
    metricKept: document.getElementById("metricKept"),
    metricAccepted: document.getElementById("metricAccepted"),
    metricTime: document.getElementById("metricTime"),
    downloadZipBtn: document.getElementById("downloadZipBtn"),
    tabSeeds: document.getElementById("tabSeeds"),
    tabGallery: document.getElementById("tabGallery"),
    tabContact: document.getElementById("tabContact"),
    tabSeedsCount: document.getElementById("tabSeedsCount"),
    tabGalleryCount: document.getElementById("tabGalleryCount"),
    galleryFilters: document.getElementById("galleryFilters"),
    filterClassSelect: document.getElementById("filterClassSelect"),
    filterSourceSelect: document.getElementById("filterSourceSelect"),
    sortGallerySelect: document.getElementById("sortGallerySelect"),
    restoreExcludedBtn: document.getElementById("restoreExcludedBtn"),
    seedsView: document.getElementById("seedsView"),
    galleryView: document.getElementById("galleryView"),
    galleryGrid: document.getElementById("galleryGrid"),
    contactView: document.getElementById("contactView"),
    contactSheetImg: document.getElementById("contactSheetImg"),
    inspectorModal: document.getElementById("inspectorModal"),
    inspectorTitle: document.getElementById("inspectorTitle"),
    inspectorSubtitle: document.getElementById("inspectorSubtitle"),
    inspectorImg: document.getElementById("inspectorImg"),
    inspectorStats: document.getElementById("inspectorStats"),
    toggleExcludeModalBtn: document.getElementById("toggleExcludeModalBtn"),
    closeModalBtn: document.getElementById("closeModalBtn"),
    toastStack: document.getElementById("toastStack"),
  };

  function toast(message, kind = "default") {
    const node = document.createElement("div");
    node.className = `toast ${kind === "default" ? "" : kind}`;
    node.textContent = message;
    els.toastStack.appendChild(node);
    setTimeout(() => node.remove(), 3400);
  }

  function sanitizeLabel(raw) {
    return (raw || "").trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^[-_]+|[-_]+$/g, "").slice(0, 48) || "default";
  }

  function totalSeedCount() {
    return Object.values(state.seedsByClass).reduce((sum, list) => sum + list.length, 0);
  }

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    els.modeHint.textContent = mode === "realistic"
      ? "Elastic contours, directional lighting, WB shift, lens vignette, ISP noise & cross-seed tone matching."
      : "Fast geometric/color augmentation with perceptual dHash deduplication.";
  }

  function setTab(tab) {
    state.activeTab = tab;
    [
      ["seeds", els.tabSeeds, els.seedsView],
      ["gallery", els.tabGallery, els.galleryView],
      ["contact", els.tabContact, els.contactView],
    ].forEach(([name, btn, panel]) => {
      const active = name === tab;
      btn.classList.toggle("active", active);
      panel.classList.toggle("hidden", !active);
    });
    els.galleryFilters.classList.toggle("hidden", tab !== "gallery");
  }

  function renderSeeds() {
    const classNames = Object.keys(state.seedsByClass).sort();
    const total = totalSeedCount();

    els.tabSeedsCount.textContent = total;
    els.generateBtn.disabled = total === 0;
    els.clearSeedsBtn.classList.toggle("hidden", total === 0);

    const hasContent = total > 0 || state.lastRun !== null;
    els.emptyState.classList.toggle("hidden", hasContent);
    els.activeWorkspace.classList.toggle("hidden", !hasContent);

    els.existingClasses.innerHTML = "";
    classNames.forEach((cls) => {
      const opt = document.createElement("option");
      opt.value = cls;
      els.existingClasses.appendChild(opt);
    });

    els.classSummaryList.innerHTML = "";
    els.classSummaryList.classList.toggle("hidden", classNames.length === 0);
    classNames.forEach((cls) => {
      const list = state.seedsByClass[cls];
      const pill = document.createElement("div");
      pill.className = "class-pill";

      const info = document.createElement("div");
      info.className = "class-pill-info";
      const nameRow = document.createElement("div");
      nameRow.className = "class-pill-name";
      nameRow.textContent = cls;
      const countSpan = document.createElement("span");
      countSpan.className = "class-pill-count";
      countSpan.textContent = `${list.length} imgs`;
      nameRow.appendChild(countSpan);
      info.appendChild(nameRow);

      if (list.length < 20) {
        const warn = document.createElement("div");
        warn.className = "class-pill-warn";
        warn.textContent = "Small set — Realistic mode + tone matching maximizes diversity.";
        info.appendChild(warn);
      }

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "link-btn";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", () => {
        delete state.seedsByClass[cls];
        renderSeeds();
      });

      pill.append(info, delBtn);
      els.classSummaryList.appendChild(pill);
    });

    els.seedsView.innerHTML = "";
    if (classNames.length === 0) {
      const p = document.createElement("p");
      p.style.color = "var(--ink-muted)";
      p.textContent = "No seed images loaded yet. Add images from the left panel.";
      els.seedsView.appendChild(p);
      return;
    }

    classNames.forEach((cls) => {
      const list = state.seedsByClass[cls];
      const section = document.createElement("div");
      section.className = "seed-group";

      const head = document.createElement("div");
      head.className = "seed-group-head";
      const title = document.createElement("h3");
      title.className = "seed-group-title";
      title.textContent = cls;
      const tag = document.createElement("span");
      tag.className = "seed-count-tag";
      tag.textContent = `${list.length} seed${list.length === 1 ? "" : "s"}`;
      title.appendChild(tag);

      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = "link-btn";
      addBtn.textContent = "+ Add more to class";
      addBtn.addEventListener("click", () => {
        els.classNameInput.value = cls;
        els.fileInput.click();
      });

      head.append(title, addBtn);
      section.appendChild(head);

      const grid = document.createElement("div");
      grid.className = "image-grid";
      list.forEach((img, idx) => {
        const tile = document.createElement("div");
        tile.className = "img-tile";

        const imgEl = document.createElement("img");
        imgEl.src = img.dataUrl;
        imgEl.alt = `${cls} seed ${img.filename}`;

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "tile-action";
        removeBtn.title = "Remove seed";
        removeBtn.textContent = "×";
        removeBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          state.seedsByClass[cls].splice(idx, 1);
          if (state.seedsByClass[cls].length === 0) delete state.seedsByClass[cls];
          renderSeeds();
        });

        const cap = document.createElement("div");
        cap.className = "tile-caption";
        cap.textContent = img.filename;
        cap.title = img.filename;

        tile.append(imgEl, removeBtn, cap);
        grid.appendChild(tile);
      });

      section.appendChild(grid);
      els.seedsView.appendChild(section);
    });
  }

  function loadImageFileToCanvas(file, maxDim = 512) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const w = Math.max(16, Math.round(img.width * scale));
        const h = Math.max(16, Math.round(img.height * scale));
        const c = makeCanvas(w, h);
        c.getContext("2d").drawImage(img, 0, 0, w, h);
        resolve({ filename: file.name, canvas: c, dataUrl: c.toDataURL("image/png") });
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error(`Invalid image: ${file.name}`));
      };
      img.src = url;
    });
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
    if (!files.length) {
      toast("No valid image files selected.", "error");
      return;
    }
    const cls = sanitizeLabel(els.classNameInput.value);
    if (!state.seedsByClass[cls]) state.seedsByClass[cls] = [];

    let added = 0;
    for (const file of files) {
      try {
        const entry = await loadImageFileToCanvas(file);
        state.seedsByClass[cls].push(entry);
        added++;
      } catch (err) {
        toast(err.message, "error");
      }
    }
    els.fileInput.value = "";
    renderSeeds();
    setTab("seeds");
    if (added > 0) toast(`Added ${added} image(s) to "${cls}" (local only).`, "success");
  }

  function loadDemo() {
    state.seedsByClass = createDemoSeeds(128);
    state.lastRun = null;
    els.runSummaryBar.classList.add("hidden");
    els.runNotesBox.classList.add("hidden");
    els.tabGallery.classList.add("hidden");
    els.tabContact.classList.add("hidden");
    renderSeeds();
    setTab("seeds");
    toast("Loaded demo seeds (injury & fungal_infection).", "success");
  }

  function updateSummaryMetrics() {
    if (!state.lastRun) return;
    const total = state.lastRun.items.length;
    const kept = total - state.excluded.size;
    els.metricGenerated.textContent = total;
    els.metricKept.textContent = kept;
    els.tabGalleryCount.textContent = state.excluded.size > 0 ? `${kept}/${total}` : `${total}`;
    els.downloadZipBtn.textContent = `Download ZIP (${kept})`;
    els.downloadZipBtn.disabled = kept === 0;
    els.restoreExcludedBtn.classList.toggle("hidden", state.excluded.size === 0);

    const scores = state.lastRun.items
      .filter((it) => !state.excluded.has(it.relPath) && Number.isFinite(it.realismScore))
      .map((it) => it.realismScore);
    els.metricRealism.textContent = scores.length
      ? (scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1)
      : "—";

    els.metricAccepted.textContent = `${state.lastRun.stats.accepted}/${state.lastRun.stats.evaluated}`;
    els.metricTime.textContent = `${state.lastRun.elapsedSeconds}s`;
  }

  function renderGallery() {
    if (!state.lastRun) return;
    const classFilter = els.filterClassSelect.value;
    const sourceFilter = els.filterSourceSelect.value;
    const sortBy = els.sortGallerySelect.value;

    const filtered = state.lastRun.items.filter((item) => {
      if (classFilter !== "all" && item.className !== classFilter) return false;
      if (sourceFilter !== "all" && item.source !== sourceFilter) return false;
      return true;
    });

    if (sortBy === "realism_desc") {
      filtered.sort((a, b) => (b.realismScore || 0) - (a.realismScore || 0));
    } else if (sortBy === "novelty_desc") {
      filtered.sort((a, b) => (b.nearestSeedDistance || 0) - (a.nearestSeedDistance || 0));
    }

    els.galleryGrid.innerHTML = "";
    if (filtered.length === 0) {
      const p = document.createElement("p");
      p.style.color = "var(--ink-muted)";
      p.textContent = "No generated images match the current filter.";
      els.galleryGrid.appendChild(p);
      return;
    }

    filtered.forEach((item) => {
      const isExcluded = state.excluded.has(item.relPath);
      const tile = document.createElement("div");
      tile.className = `img-tile${isExcluded ? " excluded" : ""}`;

      const img = document.createElement("img");
      img.src = item.dataUrl;
      img.alt = `${item.className} ${item.source} sample`;
      img.loading = "lazy";
      img.addEventListener("click", () => openInspector(item));

      const badge = document.createElement("span");
      const badgeCls = item.source === "realistic" ? "realistic" : (item.source === "seed" ? "seed" : "aug");
      badge.className = `tile-badge ${badgeCls}`;
      badge.textContent = item.source === "realistic" ? "REA" : (item.source === "seed" ? "SEED" : "AUG");

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "tile-action";
      toggleBtn.title = isExcluded ? "Include in ZIP" : "Exclude from ZIP";
      toggleBtn.textContent = isExcluded ? "+" : "×";
      toggleBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleExclude(item.relPath);
      });

      const cap = document.createElement("div");
      cap.className = "tile-caption";
      cap.textContent = item.className;
      cap.title = item.relPath;

      tile.append(img, badge, toggleBtn, cap);
      if (Number.isFinite(item.realismScore)) {
        const scoreTag = document.createElement("span");
        scoreTag.className = "tile-score";
        scoreTag.textContent = `${Math.round(item.realismScore)}`;
        tile.appendChild(scoreTag);
      }

      els.galleryGrid.appendChild(tile);
    });
  }

  function toggleExclude(relPath) {
    if (state.excluded.has(relPath)) state.excluded.delete(relPath);
    else state.excluded.add(relPath);
    updateSummaryMetrics();
    renderGallery();
    if (state.inspectedItem && state.inspectedItem.relPath === relPath) {
      els.toggleExcludeModalBtn.textContent = state.excluded.has(relPath) ? "Include back in ZIP" : "Exclude from ZIP";
    }
  }

  function openInspector(item) {
    state.inspectedItem = item;
    els.inspectorTitle.textContent = item.className;
    els.inspectorSubtitle.textContent = item.relPath;
    els.inspectorImg.src = item.dataUrl;

    const pairs = [
      ["Source", item.source.toUpperCase()],
      ["Realism score", Number.isFinite(item.realismScore) ? `${item.realismScore} / 100` : "—"],
      ["Parent seed", item.parentImage || "—"],
      ["Sharpness", item.sharpness ?? "—"],
      ["Contrast std", item.contrastStd ?? "—"],
      ["Clipped pixels", item.clippedRatio != null ? `${(item.clippedRatio * 100).toFixed(1)}%` : "—"],
      ["Seed dHash dist", item.nearestSeedDistance ?? "—"],
      ["Nearest fake dist", item.nearestKeptDistance ?? "—"],
      ["Perceptual dHash", item.dhashHex || "—"],
    ];
    els.inspectorStats.innerHTML = "";
    pairs.forEach(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = String(v);
      els.inspectorStats.append(dt, dd);
    });
    els.toggleExcludeModalBtn.textContent = state.excluded.has(item.relPath) ? "Include back in ZIP" : "Exclude from ZIP";
    els.inspectorModal.classList.remove("hidden");
  }

  function closeInspector() {
    els.inspectorModal.classList.add("hidden");
    state.inspectedItem = null;
  }

  async function runGeneration() {
    const classNames = Object.keys(state.seedsByClass).sort();
    if (classNames.length === 0) return;

    els.generateBtn.disabled = true;
    els.generateSpinner.classList.remove("hidden");
    els.generateBtnLabel.textContent = "Generating…";

    const t0 = performance.now();
    const targetPerClass = Math.max(1, Math.min(500, parseInt(els.targetCountNumber.value, 10) || 24));
    const options = {
      mode: state.mode,
      preset: els.presetSelect.value,
      imageSize: parseInt(els.imageSizeSelect.value, 10) || 128,
      enableRealismOps: els.realismOpsCheck.checked,
      enableToneTransfer: els.toneTransferCheck.checked,
      toneStrength: Math.max(0, Math.min(1, parseFloat(els.toneStrengthInput.value) || 0.45)),
      includeSeeds: els.includeSeedsCheck.checked,
    };
    const thresholds = {
      minHashDistance: Math.max(0, parseInt(els.minHashInput.value, 10) || 0),
      minSeedHashDistance: Math.max(0, parseInt(els.minSeedHashInput.value, 10) || 0),
      minSharpness: Math.max(0, parseFloat(els.minSharpnessInput.value) || 0),
      minContrastStd: Math.max(0, parseFloat(els.minContrastInput.value) || 0),
    };

    const items = [];
    const notes = [];
    const contactSamples = {};
    const aggStats = { evaluated: 0, accepted: 0, rejected: 0 };

    for (let cIdx = 0; cIdx < classNames.length; cIdx++) {
      const cls = classNames[cIdx];
      const seeds = state.seedsByClass[cls];
      const rng = createRng(42 + cIdx * 1009);
      const seedHashes = seeds.map((s) => computeDHash(s.canvas));
      const keptHashes = [];
      const previewGen = [];
      let counter = 0;

      if (options.includeSeeds) {
        seeds.forEach((s) => {
          counter++;
          const relPath = `${cls}/${cls}_seed_${String(counter).padStart(5, "0")}.png`;
          items.push({
            className: cls,
            relPath,
            source: "seed",
            parentImage: s.filename,
            dataUrl: s.dataUrl,
            canvas: s.canvas,
            dhashHex: "",
            contrastStd: null,
            sharpness: null,
            clippedRatio: null,
            realismScore: NaN,
            nearestSeedDistance: 0,
            nearestKeptDistance: null,
          });
        });
      }

      let saved = 0;
      let attempts = 0;
      const maxAttempts = targetPerClass * 6;
      while (saved < targetPerClass && attempts < maxAttempts) {
        const srcIdx = attempts % seeds.length;
        attempts++;
        const refIdx = seeds.length > 1
          ? (srcIdx + 1 + ((Math.floor(attempts / seeds.length) + srcIdx) % (seeds.length - 1))) % seeds.length
          : srcIdx;

        const outCanvas = synthesizeVariant(seeds[srcIdx].canvas, seeds[refIdx].canvas, options, rng);
        const q = evaluateQuality(outCanvas, seedHashes, keptHashes, thresholds);
        aggStats.evaluated++;

        if (q.accepted) {
          aggStats.accepted++;
          keptHashes.push(q.dhash);
          saved++;
          counter++;
          const srcLabel = options.mode === "realistic" ? "realistic" : "augment";
          const relPath = `${cls}/${cls}_${srcLabel}_${String(counter).padStart(5, "0")}.png`;
          const dataUrl = outCanvas.toDataURL("image/png");
          items.push({
            className: cls,
            relPath,
            source: srcLabel,
            parentImage: seeds[srcIdx].filename,
            dataUrl,
            canvas: outCanvas,
            dhashHex: q.dhashHex,
            contrastStd: q.contrastStd,
            sharpness: q.sharpness,
            clippedRatio: q.clippedRatio,
            realismScore: q.realismScore,
            nearestSeedDistance: q.nearestSeedDistance,
            nearestKeptDistance: q.nearestKeptDistance,
          });
          if (previewGen.length < 6) previewGen.push({ canvas: outCanvas, source: srcLabel });
        } else {
          aggStats.rejected++;
        }

        // Yield occasionally so UI stays responsive on large targets
        if (attempts % 6 === 0) await new Promise((r) => setTimeout(r, 0));
      }

      if (saved < targetPerClass) {
        notes.push(`${cls}: generated ${saved}/${targetPerClass} unique samples. Add more seeds or lower Min duplicate dist.`);
      }
      if (seeds.length < 20) {
        notes.push(`${cls}: small seed set (${seeds.length} images). For photorealistic novel synthesis, run Diffusion + LoRA from the GitHub repo.`);
      }
      contactSamples[cls] = { seeds, generated: previewGen };
    }

    const contactCanvas = buildContactSheet(contactSamples, Math.min(128, Math.max(64, options.imageSize)), 6);
    const contactDataUrl = contactCanvas.toDataURL("image/png");
    const elapsedSeconds = ((performance.now() - t0) / 1000).toFixed(2);

    state.lastRun = {
      runId: Date.now().toString(36),
      elapsedSeconds,
      items,
      stats: aggStats,
      notes,
      options,
      thresholds,
      contactDataUrl,
    };
    state.excluded = new Set();

    els.runSummaryBar.classList.remove("hidden");
    els.tabGallery.classList.remove("hidden");
    els.tabContact.classList.remove("hidden");
    els.contactSheetImg.src = contactDataUrl;

    els.filterClassSelect.innerHTML = '<option value="all">All classes</option>';
    classNames.forEach((cls) => {
      const opt = document.createElement("option");
      opt.value = cls;
      opt.textContent = cls;
      els.filterClassSelect.appendChild(opt);
    });

    els.runNotesBox.innerHTML = "";
    if (notes.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "notes-list";
      notes.forEach((m) => {
        const li = document.createElement("li");
        li.textContent = m;
        ul.appendChild(li);
      });
      els.runNotesBox.appendChild(ul);
      els.runNotesBox.classList.remove("hidden");
    } else {
      els.runNotesBox.classList.add("hidden");
    }

    updateSummaryMetrics();
    renderGallery();
    setTab("gallery");

    els.generateBtn.disabled = false;
    els.generateSpinner.classList.add("hidden");
    els.generateBtnLabel.textContent = "Generate Dataset";
    toast(`Generated ${items.length} images locally in ${elapsedSeconds}s.`, "success");
  }

  function downloadZip() {
    if (!state.lastRun) return;
    const kept = state.lastRun.items.filter((it) => !state.excluded.has(it.relPath));
    if (kept.length === 0) return;

    const entries = [];
    const csvLines = [
      "class_name,filename,source,parent_image,dhash,contrast_std,sharpness,clipped_ratio,realism_score,nearest_seed_distance,nearest_kept_distance",
    ];
    for (const it of kept) {
      entries.push({ name: it.relPath, data: dataUrlToBytes(it.dataUrl) });
      csvLines.push([
        it.className,
        it.relPath,
        it.source,
        it.parentImage || "",
        it.dhashHex || "",
        it.contrastStd ?? "",
        it.sharpness ?? "",
        it.clippedRatio ?? "",
        Number.isFinite(it.realismScore) ? it.realismScore : "",
        it.nearestSeedDistance ?? "",
        it.nearestKeptDistance ?? "",
      ].join(","));
    }
    entries.push({ name: "manifest.csv", data: window.SimpleZip.toUtf8Bytes(csvLines.join("\n")) });
    entries.push({
      name: "summary_report.json",
      data: window.SimpleZip.toUtf8Bytes(JSON.stringify({
        engine: "browser-canvas-v1.2",
        exported_images: kept.length,
        excluded_count: state.excluded.size,
        filter_stats: state.lastRun.stats,
        options: state.lastRun.options,
        thresholds: state.lastRun.thresholds,
      }, null, 2)),
    });
    entries.push({ name: "contact_sheet.png", data: dataUrlToBytes(state.lastRun.contactDataUrl) });

    const blob = window.SimpleZip.buildZipBlob(entries);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `synthetic_dataset_${state.lastRun.runId}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast(`ZIP downloaded (${kept.length} images + manifest + contact sheet).`, "success");
  }

  function bindEvents() {
    els.demoBtnTop.addEventListener("click", loadDemo);
    els.demoBtnEmpty.addEventListener("click", loadDemo);
    els.browseBtnEmpty.addEventListener("click", () => els.fileInput.click());
    els.clearSeedsBtn.addEventListener("click", () => {
      state.seedsByClass = {};
      renderSeeds();
      toast("Cleared uploaded seeds.");
    });
    els.generateBtn.addEventListener("click", runGeneration);
    els.downloadZipBtn.addEventListener("click", downloadZip);

    document.querySelectorAll(".quick-chip").forEach((chip) => {
      chip.addEventListener("click", () => { els.classNameInput.value = chip.dataset.class; });
    });
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    els.targetCountInput.addEventListener("input", () => { els.targetCountNumber.value = els.targetCountInput.value; });
    els.targetCountNumber.addEventListener("input", () => {
      const v = Math.max(1, Math.min(500, parseInt(els.targetCountNumber.value, 10) || 1));
      els.targetCountInput.value = Math.min(200, v);
    });

    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));

    ["dragenter", "dragover"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.dropzone.classList.remove("drag-over");
      });
    });
    els.dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files) uploadFiles(e.dataTransfer.files);
    });

    els.tabSeeds.addEventListener("click", () => setTab("seeds"));
    els.tabGallery.addEventListener("click", () => setTab("gallery"));
    els.tabContact.addEventListener("click", () => setTab("contact"));
    els.filterClassSelect.addEventListener("change", renderGallery);
    els.filterSourceSelect.addEventListener("change", renderGallery);
    els.sortGallerySelect.addEventListener("change", renderGallery);
    els.restoreExcludedBtn.addEventListener("click", () => {
      state.excluded.clear();
      updateSummaryMetrics();
      renderGallery();
    });

    els.closeModalBtn.addEventListener("click", closeInspector);
    els.inspectorModal.addEventListener("click", (e) => {
      if (e.target === els.inspectorModal) closeInspector();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeInspector();
    });
    els.toggleExcludeModalBtn.addEventListener("click", () => {
      if (state.inspectedItem) toggleExclude(state.inspectedItem.relPath);
    });
  }

  bindEvents();
  renderSeeds();
})();
