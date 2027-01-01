(() => {
  const state = {
    sessionId: null,
    ganAvailable: false,
    ganStatus: "",
    diffusionAvailable: false,
    diffusionStatus: "",
    mode: "hybrid",
    seeds: { total_seeds: 0, classes: [] },
    lastRun: null,
    excluded: new Set(),
    activeTab: "seeds",
    inspectedItem: null,
  };

  const els = {
    engineStatus: document.getElementById("engineStatus"),
    demoBtnTop: document.getElementById("demoBtnTop"),
    demoBtnEmpty: document.getElementById("demoBtnEmpty"),
    browseBtnEmpty: document.getElementById("browseBtnEmpty"),
    clearSeedsBtn: document.getElementById("clearSeedsBtn"),
    classNameInput: document.getElementById("classNameInput"),
    existingClasses: document.getElementById("existingClasses"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    classSummaryList: document.getElementById("classSummaryList"),
    ganModeBtn: document.getElementById("ganModeBtn"),
    diffusionModeBtn: document.getElementById("diffusionModeBtn"),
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
    diffusionModeSelect: document.getElementById("diffusionModeSelect"),
    diffusionStrengthInput: document.getElementById("diffusionStrengthInput"),
    diffusionPromptInput: document.getElementById("diffusionPromptInput"),
    loraPathInput: document.getElementById("loraPathInput"),
    loraScaleInput: document.getElementById("loraScaleInput"),
    ganRatioInput: document.getElementById("ganRatioInput"),
    ganEpochsInput: document.getElementById("ganEpochsInput"),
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
    localTelemetryStrip: document.getElementById("localTelemetryStrip"),
    telThroughput: document.getElementById("telThroughput"),
    telLatency: document.getElementById("telLatency"),
    telMemory: document.getElementById("telMemory"),
    telDevice: document.getElementById("telDevice"),
    telSkipDiff: document.getElementById("telSkipDiff"),
    telSkew: document.getElementById("telSkew"),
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

  async function api(url, options = {}) {
    const res = await fetch(url, options);
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const data = await res.json();
        detail = data.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function updateModeHints() {
    const hints = {
      hybrid: state.diffusionAvailable
        ? "Blends Stable Diffusion Img2Img + physics-based Realistic synthesis."
        : state.ganAvailable
          ? "Blends DiffAugment GAN + physics-based Realistic synthesis."
          : "Auto-uses physics-based Realistic CPU synthesis (install Diffusers or TensorFlow to enable AI synthesis).",
      realistic: "Fast CPU engine: elastic contours, directional lighting, WB shift, lens vignette, ISP noise & cross-seed tone matching.",
      augment: "Classic CPU geometric/color augmentation with perceptual deduplication.",
      diffusion: "Pretrained Stable Diffusion Img2Img + optional LoRA adapter (requires GPU + requirements-diffusion.txt).",
      gan: "Trains a per-class DiffAugment DCGAN from scratch (requires TensorFlow + 200+ seeds recommended).",
    };
    els.modeHint.textContent = hints[state.mode] || "";
  }

  function setMode(mode) {
    if (mode === "gan" && !state.ganAvailable) {
      toast("TensorFlow is not installed on this server. Try Realistic or Hybrid mode.", "error");
      return;
    }
    if (mode === "diffusion" && !state.diffusionAvailable) {
      toast("Diffusers/PyTorch not installed on this server. Install requirements-diffusion.txt on a GPU machine.", "error");
      return;
    }
    state.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    updateModeHints();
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
    const { total_seeds, classes } = state.seeds;
    els.tabSeedsCount.textContent = total_seeds;
    els.generateBtn.disabled = total_seeds === 0;
    els.clearSeedsBtn.classList.toggle("hidden", total_seeds === 0);

    const hasContent = total_seeds > 0 || state.lastRun !== null;
    els.emptyState.classList.toggle("hidden", hasContent);
    els.activeWorkspace.classList.toggle("hidden", !hasContent);

    els.existingClasses.innerHTML = "";
    classes.forEach((cls) => {
      const opt = document.createElement("option");
      opt.value = cls.class_name;
      els.existingClasses.appendChild(opt);
    });

    els.classSummaryList.innerHTML = "";
    els.classSummaryList.classList.toggle("hidden", classes.length === 0);
    classes.forEach((cls) => {
      const pill = document.createElement("div");
      pill.className = "class-pill";

      const info = document.createElement("div");
      info.className = "class-pill-info";
      const nameRow = document.createElement("div");
      nameRow.className = "class-pill-name";
      nameRow.textContent = cls.class_name;
      const countSpan = document.createElement("span");
      countSpan.className = "class-pill-count";
      countSpan.textContent = `${cls.count} imgs`;
      nameRow.appendChild(countSpan);
      info.appendChild(nameRow);

      if (cls.warning) {
        const warn = document.createElement("div");
        warn.className = "class-pill-warn";
        warn.textContent = cls.warning;
        info.appendChild(warn);
      }

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "link-btn";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", () => deleteClass(cls.class_name));

      pill.append(info, delBtn);
      els.classSummaryList.appendChild(pill);
    });

    els.seedsView.innerHTML = "";
    if (classes.length === 0) {
      const p = document.createElement("p");
      p.style.color = "var(--ink-muted)";
      p.textContent = "No seed images uploaded yet. Add images from the left panel.";
      els.seedsView.appendChild(p);
      return;
    }

    classes.forEach((cls) => {
      const section = document.createElement("div");
      section.className = "seed-group";

      const head = document.createElement("div");
      head.className = "seed-group-head";
      const title = document.createElement("h3");
      title.className = "seed-group-title";
      title.textContent = cls.class_name;
      const tag = document.createElement("span");
      tag.className = "seed-count-tag";
      tag.textContent = `${cls.count} seed${cls.count === 1 ? "" : "s"}`;
      title.appendChild(tag);

      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.className = "link-btn";
      useBtn.textContent = "+ Add more to class";
      useBtn.addEventListener("click", () => {
        els.classNameInput.value = cls.class_name;
        els.fileInput.click();
      });

      head.append(title, useBtn);
      section.appendChild(head);

      const grid = document.createElement("div");
      grid.className = "image-grid";
      cls.images.forEach((img) => {
        const tile = document.createElement("div");
        tile.className = "img-tile";

        const imageEl = document.createElement("img");
        imageEl.src = img.url;
        imageEl.alt = `${cls.class_name} seed ${img.filename}`;
        imageEl.loading = "lazy";

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "tile-action";
        removeBtn.title = "Remove seed image";
        removeBtn.textContent = "×";
        removeBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          deleteSingleSeed(cls.class_name, img.filename);
        });

        const cap = document.createElement("div");
        cap.className = "tile-caption";
        cap.textContent = img.filename;
        cap.title = img.filename;

        tile.append(imageEl, removeBtn, cap);
        grid.appendChild(tile);
      });

      section.appendChild(grid);
      els.seedsView.appendChild(section);
    });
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
      .filter((it) => !state.excluded.has(it.rel_path) && it.realism_score !== "" && it.realism_score != null)
      .map((it) => parseFloat(it.realism_score))
      .filter((n) => Number.isFinite(n));
    els.metricRealism.textContent = scores.length
      ? `${(scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1)}`
      : "—";

    let evaluated = 0;
    let accepted = 0;
    Object.values(state.lastRun.classes || {}).forEach((cls) => {
      if (cls.filter_stats) {
        evaluated += cls.filter_stats.evaluated || 0;
        accepted += cls.filter_stats.accepted || 0;
      }
    });
    els.metricAccepted.textContent = `${accepted}/${evaluated}`;
    els.metricTime.textContent = `${state.lastRun.elapsed_seconds}s`;
  }

  function sourceBadgeInfo(source) {
    if (source === "gan") return { cls: "gan", label: "GAN" };
    if (source === "diffusion") return { cls: "diffusion", label: "DIF" };
    if (source === "realistic") return { cls: "realistic", label: "REA" };
    if (source === "seed") return { cls: "seed", label: "SEED" };
    return { cls: "aug", label: "AUG" };
  }

  function renderGallery() {
    if (!state.lastRun) return;
    const classFilter = els.filterClassSelect.value;
    const sourceFilter = els.filterSourceSelect.value;
    const sortBy = els.sortGallerySelect.value;

    const filtered = state.lastRun.items.filter((item) => {
      if (classFilter !== "all" && item.class_name !== classFilter) return false;
      if (sourceFilter !== "all" && item.source !== sourceFilter) return false;
      return true;
    });

    if (sortBy === "realism_desc") {
      filtered.sort((a, b) => (parseFloat(b.realism_score) || 0) - (parseFloat(a.realism_score) || 0));
    } else if (sortBy === "novelty_desc") {
      filtered.sort((a, b) => (parseFloat(b.nearest_seed_distance) || 0) - (parseFloat(a.nearest_seed_distance) || 0));
    }

    els.galleryGrid.innerHTML = "";
    if (filtered.length === 0) {
      const empty = document.createElement("p");
      empty.style.color = "var(--ink-muted)";
      empty.textContent = "No generated images match the current filter.";
      els.galleryGrid.appendChild(empty);
      return;
    }

    filtered.forEach((item) => {
      const isExcluded = state.excluded.has(item.rel_path);
      const tile = document.createElement("div");
      tile.className = `img-tile${isExcluded ? " excluded" : ""}`;

      const img = document.createElement("img");
      img.src = item.url;
      img.alt = `${item.class_name} ${item.source} sample`;
      img.loading = "lazy";
      img.addEventListener("click", () => openInspector(item));

      const badgeMeta = sourceBadgeInfo(item.source);
      const badge = document.createElement("span");
      badge.className = `tile-badge ${badgeMeta.cls}`;
      badge.textContent = badgeMeta.label;

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "tile-action";
      toggleBtn.title = isExcluded ? "Include in ZIP" : "Exclude from ZIP";
      toggleBtn.textContent = isExcluded ? "+" : "×";
      toggleBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleExclude(item.rel_path);
      });

      const cap = document.createElement("div");
      cap.className = "tile-caption";
      cap.textContent = item.class_name;
      cap.title = item.rel_path;

      tile.append(img, badge, toggleBtn, cap);

      if (item.realism_score !== "" && item.realism_score != null) {
        const scoreTag = document.createElement("span");
        scoreTag.className = "tile-score";
        scoreTag.title = "Realism Score (0-100)";
        scoreTag.textContent = `${Math.round(parseFloat(item.realism_score))}`;
        tile.appendChild(scoreTag);
      }

      els.galleryGrid.appendChild(tile);
    });
  }

  function renderRunResult(run) {
    state.lastRun = run;
    state.excluded = new Set();

    els.runSummaryBar.classList.remove("hidden");
    els.tabGallery.classList.remove("hidden");
    els.tabContact.classList.toggle("hidden", !run.contact_sheet_url);

    els.filterClassSelect.innerHTML = '<option value="all">All classes</option>';
    Object.keys(run.classes || {}).forEach((clsName) => {
      const opt = document.createElement("option");
      opt.value = clsName;
      opt.textContent = clsName;
      els.filterClassSelect.appendChild(opt);
    });

    const notes = [];
    Object.entries(run.classes || {}).forEach(([clsName, info]) => {
      (info.notes || []).forEach((n) => notes.push(`${clsName}: ${n}`));
    });
    const uniqueNotes = [...new Set(notes)];
    els.runNotesBox.innerHTML = "";
    if (uniqueNotes.length > 0) {
      const list = document.createElement("ul");
      list.className = "notes-list";
      uniqueNotes.forEach((msg) => {
        const li = document.createElement("li");
        li.textContent = msg;
        list.appendChild(li);
      });
      els.runNotesBox.appendChild(list);
      els.runNotesBox.classList.remove("hidden");
    } else {
      els.runNotesBox.classList.add("hidden");
    }

    if (run.contact_sheet_url) {
      els.contactSheetImg.src = `${run.contact_sheet_url}?t=${Date.now()}`;
    }

    // Telemetry strip: hide internal memory/latency/compute in server mode
    const isLocal = run.studio_mode !== "server" && Boolean(run.resource_metrics);
    els.localTelemetryStrip.classList.remove("hidden");
    els.telThroughput.textContent = run.throughput_img_per_sec != null ? `${run.throughput_img_per_sec} img/s` : "—";
    document.querySelectorAll(".local-only").forEach((node) => {
      node.classList.toggle("hidden", !isLocal);
    });
    if (isLocal) {
      const rm = run.resource_metrics;
      els.telLatency.textContent = `${rm.avg_latency_ms} ms (${Math.round(rm.avg_latency_us)} µs)`;
      els.telMemory.textContent = `${rm.peak_memory_mb} MB`;
      els.telDevice.textContent = String(rm.compute_device || "cpu").toUpperCase();
    }
    if (run.evaluation_summary) {
      const es = run.evaluation_summary;
      els.telSkipDiff.textContent = `${es.could_skip_diffusion_count}/${es.total_images} (${es.could_skip_diffusion_pct}%)`;
      els.telSkew.textContent = `${es.max_skew_stretch_ratio}×`;
    } else {
      els.telSkipDiff.textContent = "—";
      els.telSkew.textContent = "—";
    }

    updateSummaryMetrics();
    renderGallery();
    setTab("gallery");
  }

  function toggleExclude(relPath) {
    if (state.excluded.has(relPath)) {
      state.excluded.delete(relPath);
    } else {
      state.excluded.add(relPath);
    }
    updateSummaryMetrics();
    renderGallery();
    if (state.inspectedItem && state.inspectedItem.rel_path === relPath) {
      updateInspectorButton();
    }
  }

  function updateInspectorButton() {
    if (!state.inspectedItem) return;
    const isExcluded = state.excluded.has(state.inspectedItem.rel_path);
    els.toggleExcludeModalBtn.textContent = isExcluded ? "Include back in ZIP" : "Exclude from ZIP";
  }

  function openInspector(item) {
    state.inspectedItem = item;
    els.inspectorTitle.textContent = item.class_name;
    els.inspectorSubtitle.textContent = item.rel_path;
    els.inspectorImg.src = item.url;

    const pairs = [
      ["Source", item.source.toUpperCase()],
      ["Realism score", item.realism_score !== "" && item.realism_score != null ? `${item.realism_score} / 100` : "—"],
      ["Triage bucket", item.triage_bucket || "—"],
      ["Skip diffusion?", item.could_skip_diffusion === "True" ? "YES (CPU sufficient)" : (item.could_skip_diffusion === "False" ? "NO" : "—")],
      ["SSIM vs parent", item.ssim_vs_parent !== "" && item.ssim_vs_parent != null ? item.ssim_vs_parent : "—"],
      ["Edge similarity", item.edge_similarity !== "" && item.edge_similarity != null ? item.edge_similarity : "—"],
      ["Skew / stretch", item.skew_stretch_ratio !== "" && item.skew_stretch_ratio != null ? `${item.skew_stretch_ratio}×` : "—"],
      ["Parent seed", item.parent_image || "—"],
      ["Sharpness", item.sharpness || "—"],
      ["Contrast std", item.contrast_std || "—"],
      ["Clipped pixels", item.clipped_ratio !== "" && item.clipped_ratio != null ? `${(parseFloat(item.clipped_ratio) * 100).toFixed(1)}%` : "—"],
      ["Seed dHash dist", item.nearest_seed_distance || "—"],
      ["Perceptual dHash", item.dhash || "—"],
    ];
    els.inspectorStats.innerHTML = "";
    pairs.forEach(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      els.inspectorStats.append(dt, dd);
    });
    updateInspectorButton();
    els.inspectorModal.classList.remove("hidden");
  }

  function closeInspector() {
    els.inspectorModal.classList.add("hidden");
    state.inspectedItem = null;
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const className = els.classNameInput.value.trim() || "default";
    const form = new FormData();
    form.append("class_name", className);
    files.forEach((f) => form.append("files", f));

    try {
      const data = await api(`/api/sessions/${state.sessionId}/upload`, {
        method: "POST",
        body: form,
      });
      state.seeds = data;
      renderSeeds();
      setTab("seeds");
      const msg = `Added ${data.uploaded_count} image(s) to "${data.target_class}".`;
      toast(msg, data.uploaded_count > 0 ? "success" : "error");
      if (data.rejected && data.rejected.length > 0) {
        toast(`Skipped ${data.rejected.length} invalid file(s).`, "error");
      }
    } catch (err) {
      toast(err.message, "error");
    } finally {
      els.fileInput.value = "";
    }
  }

  async function loadDemo() {
    try {
      const data = await api(`/api/sessions/${state.sessionId}/demo`, { method: "POST" });
      state.seeds = data;
      state.lastRun = null;
      els.runSummaryBar.classList.add("hidden");
      els.runNotesBox.classList.add("hidden");
      els.tabGallery.classList.add("hidden");
      els.tabContact.classList.add("hidden");
      renderSeeds();
      setTab("seeds");
      toast("Loaded demo seeds (injury & fungal_infection).", "success");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function deleteClass(className) {
    try {
      state.seeds = await api(`/api/sessions/${state.sessionId}/seeds/${encodeURIComponent(className)}`, {
        method: "DELETE",
      });
      renderSeeds();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function deleteSingleSeed(className, filename) {
    try {
      state.seeds = await api(
        `/api/sessions/${state.sessionId}/seeds/${encodeURIComponent(className)}/${encodeURIComponent(filename)}`,
        { method: "DELETE" }
      );
      renderSeeds();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function clearAllSeeds() {
    try {
      state.seeds = await api(`/api/sessions/${state.sessionId}/seeds`, { method: "DELETE" });
      renderSeeds();
      toast("Cleared all uploaded seeds.");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function runGeneration() {
    if (!state.sessionId || state.seeds.total_seeds === 0) return;
    els.generateBtn.disabled = true;
    els.generateSpinner.classList.remove("hidden");
    els.generateBtnLabel.textContent = "Generating…";

    const payload = {
      mode: state.mode,
      preset: els.presetSelect.value,
      target_per_class: Math.max(1, Math.min(500, parseInt(els.targetCountNumber.value, 10) || 40)),
      image_size: parseInt(els.imageSizeSelect.value, 10) || 128,
      enable_realism_ops: els.realismOpsCheck.checked,
      enable_tone_transfer: els.toneTransferCheck.checked,
      tone_transfer_strength: Math.max(0, Math.min(1, parseFloat(els.toneStrengthInput.value) || 0.45)),
      include_original_seeds: els.includeSeedsCheck.checked,
      min_hash_distance: Math.max(0, parseInt(els.minHashInput.value, 10) || 0),
      min_seed_hash_distance: Math.max(0, parseInt(els.minSeedHashInput.value, 10) || 0),
      min_sharpness: Math.max(0, parseFloat(els.minSharpnessInput.value) || 0),
      min_contrast_std: Math.max(0, parseFloat(els.minContrastInput.value) || 0),
      diffusion_mode: els.diffusionModeSelect ? els.diffusionModeSelect.value : "auto",
      diffusion_prompt: els.diffusionPromptInput.value.trim() || null,
      diffusion_strength: Math.max(0.15, Math.min(0.85, parseFloat(els.diffusionStrengthInput.value) || 0.45)),
      lora_path: els.loraPathInput.value.trim() || null,
      lora_scale: els.loraScaleInput ? Math.max(0.1, Math.min(1.5, parseFloat(els.loraScaleInput.value) || 0.85)) : 0.85,
      gan_ratio: Math.max(0, Math.min(1, parseFloat(els.ganRatioInput.value) || 0.5)),
      gan_epochs: Math.max(1, parseInt(els.ganEpochsInput.value, 10) || 100),
    };

    try {
      const result = await api(`/api/sessions/${state.sessionId}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderRunResult(result);
      toast(`Generated ${result.total_generated_images} images in ${result.elapsed_seconds}s.`, "success");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      els.generateBtn.disabled = state.seeds.total_seeds === 0;
      els.generateSpinner.classList.add("hidden");
      els.generateBtnLabel.textContent = "Generate Dataset";
    }
  }

  async function downloadZip() {
    if (!state.lastRun) return;
    els.downloadZipBtn.disabled = true;
    try {
      const res = await fetch(state.lastRun.download_url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ excluded: Array.from(state.excluded) }),
      });
      if (!res.ok) throw new Error(`Download failed (${res.status})`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `synthetic_dataset_${state.lastRun.run_id}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      toast("ZIP download started.", "success");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      updateSummaryMetrics();
    }
  }

  function bindEvents() {
    els.demoBtnTop.addEventListener("click", loadDemo);
    els.demoBtnEmpty.addEventListener("click", loadDemo);
    els.browseBtnEmpty.addEventListener("click", () => els.fileInput.click());
    els.clearSeedsBtn.addEventListener("click", clearAllSeeds);
    els.generateBtn.addEventListener("click", runGeneration);
    els.downloadZipBtn.addEventListener("click", downloadZip);

    document.querySelectorAll(".quick-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        els.classNameInput.value = chip.dataset.class;
      });
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    els.targetCountInput.addEventListener("input", () => {
      els.targetCountNumber.value = els.targetCountInput.value;
    });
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
      if (state.inspectedItem) toggleExclude(state.inspectedItem.rel_path);
    });
  }

  async function init() {
    bindEvents();
    try {
      const [status, session] = await Promise.all([
        api("/api/status"),
        api("/api/sessions", { method: "POST" }),
      ]);
      state.ganAvailable = Boolean(status.gan_available);
      state.ganStatus = status.gan_status || "";
      state.diffusionAvailable = Boolean(status.diffusion_available);
      state.diffusionStatus = status.diffusion_status || "";
      state.sessionId = session.session_id;
      state.seeds = session;

      const caps = ["CPU Realistic"];
      if (state.diffusionAvailable) caps.push("Diffusion");
      if (state.ganAvailable) caps.push("GAN");
      const modeTag = status.studio_mode === "server" ? "Server" : "Local · Private";
      els.engineStatus.textContent = `${modeTag} · ${caps.join(" + ")}`;
      els.engineStatus.classList.add("ready");
      els.engineStatus.title = `${state.diffusionStatus}\n${state.ganStatus}`;
      if (!state.ganAvailable) els.ganModeBtn.title = state.ganStatus;
      if (!state.diffusionAvailable) els.diffusionModeBtn.title = state.diffusionStatus;
      updateModeHints();
      renderSeeds();
    } catch (err) {
      els.engineStatus.textContent = "Server Error";
      toast(`Failed to connect: ${err.message}`, "error");
    }
  }

  init();
})();
