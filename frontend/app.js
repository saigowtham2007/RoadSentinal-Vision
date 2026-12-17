(() => {
  "use strict";

  const VIOLATION_META = [
    { type: "NO_HELMET", label: "Helmet Non-Compliance", color: "#F59E0B" },
    { type: "TRIPLE_RIDING", label: "Triple Riding", color: "#F97316" },
    { type: "WRONG_SIDE", label: "Wrong-Side Driving", color: "#F43F5E" },
    { type: "ILLEGAL_PARKING", label: "Illegal Parking", color: "#8B5CF6" },
  ];

  const state = {
    activeTab: "vision",
    activeCategory: "ALL",
    searchQuery: "",
    selectedViolationId: null,
    pollTimer: null,
    violations: [],
    stats: {},
  };

  const el = (id) => document.getElementById(id);

  function showToast(msg) {
    const banner = el("toastBanner");
    banner.textContent = msg;
    banner.classList.remove("hidden");
    window.clearTimeout(banner._hideTimer);
    banner._hideTimer = window.setTimeout(() => {
      banner.classList.add("hidden");
    }, 3200);
  }

  function formatBadgeLabel(vtype) {
    const hit = VIOLATION_META.find((m) => m.type === vtype);
    return hit ? hit.label : vtype;
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  function switchTab(tab) {
    state.activeTab = tab;
    const isVision = tab === "vision";
    el("viewVision").classList.toggle("hidden", !isVision);
    el("viewEvidence").classList.toggle("hidden", isVision);
    el("tabBtnVision").classList.toggle("active", isVision);
    el("tabBtnEvidence").classList.toggle("active", !isVision);
    el("tabBtnVision").setAttribute("aria-selected", String(isVision));
    el("tabBtnEvidence").setAttribute("aria-selected", String(!isVision));
  }

  async function loadConfig() {
    const cfg = await apiJson("/api/config");
    const thresholds = cfg.thresholds || {};
    const conf = Number(thresholds.conf_threshold ?? 0.4).toFixed(2);
    const dwell = Number(thresholds.parking_dwell_seconds ?? 15).toFixed(0);

    el("confSlider").value = conf;
    el("confBadge").textContent = conf;
    el("dwellSlider").value = dwell;
    el("dwellBadge").textContent = `${dwell}s`;

    const select = el("sampleSelect");
    const prev = select.value;
    select.replaceChildren();
    const videos = cfg.sample_videos || [];
    if (videos.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No video uploaded yet";
      select.appendChild(opt);
      el("launchBtn").disabled = true;
    } else {
      for (const name of videos) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        select.appendChild(opt);
      }
      if (prev && videos.includes(prev)) {
        select.value = prev;
      }
      el("launchBtn").disabled = false;
    }

    // Populate ROI legend safely using textContent
    const legend = el("roiLegendList");
    legend.replaceChildren();

    const npChip = document.createElement("div");
    npChip.className = "roi-chip";
    const npTitle = document.createElement("strong");
    npTitle.textContent = `No-Parking Polygons: ${cfg.no_parking_count || 0}`;
    npChip.appendChild(npTitle);
    legend.appendChild(npChip);

    for (const lane of cfg.lane_zones || []) {
      const chip = document.createElement("div");
      chip.className = "roi-chip";
      const title = document.createElement("strong");
      title.textContent = lane.name;
      const vec = document.createElement("div");
      vec.className = "mono-value";
      const v0 = Number(lane.expected_vector?.[0] ?? 0).toFixed(2);
      const v1 = Number(lane.expected_vector?.[1] ?? -1).toFixed(2);
      vec.textContent = `Expected Vector: [${v0}, ${v1}]`;
      chip.appendChild(title);
      chip.appendChild(vec);
      legend.appendChild(chip);
    }
  }

  async function saveThresholds() {
    const conf = parseFloat(el("confSlider").value);
    const dwell = parseFloat(el("dwellSlider").value);
    el("confBadge").textContent = conf.toFixed(2);
    el("dwellBadge").textContent = `${dwell.toFixed(0)}s`;
    await apiJson("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conf_threshold: conf,
        parking_dwell_seconds: dwell,
      }),
    });
  }

  async function uploadVideoFile(file) {
    const status = el("uploadStatus");
    status.classList.remove("error");
    status.textContent = "Validating header & uploading...";
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await apiJson("/api/upload", { method: "POST", body: form });
      status.textContent = res.message;
      await loadConfig();
      el("sampleSelect").value = res.filename;
      el("launchBtn").disabled = false;
      if (el("roiToggle").checked) {
        refreshRoiPreview();
      }
      showToast(`Uploaded securely: ${res.filename}`);
    } catch (err) {
      status.classList.add("error");
      status.textContent = `Rejected: ${err.message}`;
      showToast(`Upload rejected: ${err.message}`);
    }
  }

  function refreshRoiPreview() {
    const card = el("roiPreviewCard");
    const enabled = el("roiToggle").checked;
    card.classList.toggle("hidden", !enabled);
    if (!enabled) return;

    const video = encodeURIComponent(el("sampleSelect").value || "");
    el("roiPreviewImg").src = `/api/roi-preview?video=${video}&t=${Date.now()}`;
  }

  function refreshHeatmap() {
    const alpha = parseFloat(el("heatmapOpacity").value).toFixed(2);
    const cmap = el("heatmapColormap").value;
    el("heatmapOpacityVal").textContent = alpha;

    const img = el("heatmapImg");
    const placeholder = el("heatmapPlaceholder");
    img.onload = () => {
      img.classList.remove("hidden");
      placeholder.classList.add("hidden");
    };
    img.onerror = () => {
      img.classList.add("hidden");
      placeholder.classList.remove("hidden");
    };
    img.src = `/api/heatmap?alpha=${alpha}&colormap=${encodeURIComponent(cmap)}&t=${Date.now()}`;
  }

  function renderKpis(stats, total) {
    const share = (count) => {
      if (!total) return "0% of total";
      return `${Math.round((count / total) * 100)}% of total`;
    };
    const cHelmet = stats.NO_HELMET || 0;
    const cTriple = stats.TRIPLE_RIDING || 0;
    const cWrong = stats.WRONG_SIDE || 0;
    const cPark = stats.ILLEGAL_PARKING || 0;

    el("kpiTotal").textContent = String(total);
    el("kpiTotalSub").textContent = total ? "Active enforcement shift" : "Awaiting telemetry";
    el("kpiHelmet").textContent = String(cHelmet);
    el("kpiHelmetSub").textContent = share(cHelmet);
    el("kpiTriple").textContent = String(cTriple);
    el("kpiTripleSub").textContent = share(cTriple);
    el("kpiWrongSide").textContent = String(cWrong);
    el("kpiWrongSideSub").textContent = share(cWrong);
    el("kpiParking").textContent = String(cPark);
    el("kpiParkingSub").textContent = share(cPark);

    el("analyticsSummaryBadge").textContent = `${total} Logged Events`;

    // Category distribution bars
    const barsRoot = el("categoryBars");
    barsRoot.replaceChildren();
    for (const meta of VIOLATION_META) {
      const val = stats[meta.type] || 0;
      const pct = total > 0 ? Math.round((val / total) * 100) : 0;

      const item = document.createElement("div");
      item.className = "cat-bar-item";

      const top = document.createElement("div");
      top.className = "cat-bar-top";
      const lbl = document.createElement("span");
      lbl.textContent = meta.label;
      const cnt = document.createElement("span");
      cnt.className = "mono-value";
      cnt.textContent = `${val} (${pct}%)`;
      top.appendChild(lbl);
      top.appendChild(cnt);

      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill";
      fill.style.width = `${pct}%`;
      fill.style.background = meta.color;
      track.appendChild(fill);

      item.appendChild(top);
      item.appendChild(track);
      barsRoot.appendChild(item);
    }
  }

  function renderStudio(record) {
    if (!record) {
      el("studioEmpty").classList.remove("hidden");
      el("studioGrid").classList.add("hidden");
      el("studioTitle").textContent = "Select a violation above to inspect evidence";
      el("studioMetaBadge").textContent = "Standby";
      return;
    }

    state.selectedViolationId = record.id;
    el("studioEmpty").classList.add("hidden");
    el("studioGrid").classList.remove("hidden");

    const idCode = `RS-${String(record.id).padStart(6, "0")}`;
    el("studioTitle").textContent = `Challan ${idCode} — ${formatBadgeLabel(record.violation_type)}`;
    el("studioMetaBadge").textContent = `Track #${record.track_id} · ${record.fine_amount || "INR 1,000"}`;

    const cacheBust = `t=${Date.now()}`;
    el("studioVehImg").src = `/api/evidence/vehicle/${record.id}?${cacheBust}`;
    el("studioRawPlateImg").src = `/api/evidence/raw_plate/${record.id}?${cacheBust}`;
    el("studioClahePlateImg").src = `/api/evidence/plate/${record.id}?${cacheBust}`;

    el("studioMetaText").textContent = `Source: ${record.video_source} | Class: ${record.vehicle_class}`;
    const confPct = Math.min(100, Math.max(0, Number(record.ocr_confidence || 0) * 100));
    el("studioConfText").textContent = `${confPct.toFixed(1)}%`;
    el("studioConfBar").style.width = `${confPct.toFixed(1)}%`;

    el("verifyPlateInput").value = record.plate_number || "UNREADABLE";
    el("downloadPdfBtn").href = `/api/violations/${record.id}/challan`;
  }

  function renderViolationsTable(violations) {
    const tbody = el("violationsTbody");
    tbody.replaceChildren();
    el("tableCountBadge").textContent = `${violations.length} records`;
    el("tableEmptyNote").classList.toggle("hidden", violations.length > 0);

    for (const rec of violations) {
      const tr = document.createElement("tr");

      const tdId = document.createElement("td");
      tdId.className = "mono-value";
      tdId.textContent = `RS-${String(rec.id).padStart(6, "0")}`;

      const tdTs = document.createElement("td");
      tdTs.className = "mono-value";
      tdTs.textContent = String(rec.timestamp || "").slice(0, 19);

      const tdTrack = document.createElement("td");
      tdTrack.className = "mono-value";
      tdTrack.textContent = `#${rec.track_id}`;

      const tdType = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = `v-pill v-pill-${rec.violation_type}`;
      pill.textContent = formatBadgeLabel(rec.violation_type);
      tdType.appendChild(pill);

      const tdVeh = document.createElement("td");
      tdVeh.textContent = String(rec.vehicle_class || "vehicle");

      const tdPlate = document.createElement("td");
      tdPlate.className = "mono-value";
      tdPlate.textContent = rec.plate_number || "UNREADABLE";

      const tdConf = document.createElement("td");
      tdConf.className = "mono-value";
      tdConf.textContent = `${(Number(rec.ocr_confidence || 0) * 100).toFixed(1)}%`;

      const tdFine = document.createElement("td");
      tdFine.textContent = rec.fine_amount || "INR 1,000";

      const tdAction = document.createElement("td");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-inspect";
      btn.textContent = "Inspect";
      btn.addEventListener("click", () => renderStudio(rec));
      tdAction.appendChild(btn);

      tr.append(tdId, tdTs, tdTrack, tdType, tdVeh, tdPlate, tdConf, tdFine, tdAction);
      tbody.appendChild(tr);
    }

    if (violations.length > 0) {
      const selected = violations.find((v) => v.id === state.selectedViolationId) || violations[0];
      renderStudio(selected);
    } else {
      renderStudio(null);
    }
  }

  async function refreshViolations() {
    const params = new URLSearchParams({
      violation_type: state.activeCategory,
      search: state.searchQuery,
    });
    const data = await apiJson(`/api/violations?${params.toString()}`);
    state.stats = data.stats || {};
    state.violations = data.violations || [];
    renderKpis(state.stats, data.total || 0);
    renderViolationsTable(state.violations);
  }

  async function refreshStatus() {
    const st = await apiJson("/api/status");
    const pct = Math.round((Number(st.progress || 0)) * 100);
    el("progressPct").textContent = `${pct}%`;
    el("progressBar").style.width = `${pct}%`;
    el("hudFps").textContent = Number(st.fps || 0).toFixed(1);
    el("hudVehicles").textContent = String(st.active_vehicles || 0);
    el("hudAlerts").textContent = String(st.live_violations || 0);

    if (st.running) {
      el("enginePillText").textContent = `YOLOv11n + ByteTrack • PROCESSING FRAME ${st.frame_idx}`;
      el("launchBtn").disabled = true;
      el("hudTicker").textContent = st.latest_violation
        ? `Latest: ${st.latest_violation.violation_type} (#${st.latest_violation.track_id})`
        : "Scanning frames & tracking vehicles...";
    } else {
      el("enginePillText").textContent = "YOLOv11n + ByteTrack • ENGINE READY";
      el("launchBtn").disabled = !el("sampleSelect").value;
      if (st.error) {
        el("hudTicker").textContent = `Error: ${st.error}`;
      } else if (st.completed_at) {
        el("hudTicker").textContent = `Last run complete (${st.frame_idx} frames).`;
      }
    }

    if (st.has_annotated_video) {
      const video = el("annotatedVideo");
      const vph = el("videoPlaceholder");
      if (!video.dataset.loaded || (!st.running && state.wasRunning)) {
        video.src = `/api/video?t=${Date.now()}`;
        video.dataset.loaded = "1";
      }
      video.classList.remove("hidden");
      vph.classList.add("hidden");
    }

    if (st.has_heatmap && (!el("heatmapImg").dataset.loaded || (!st.running && state.wasRunning))) {
      el("heatmapImg").dataset.loaded = "1";
      refreshHeatmap();
    }

    if (!st.running && state.wasRunning) {
      state.wasRunning = false;
      window.clearInterval(state.pollTimer);
      state.pollTimer = null;
      await refreshViolations();
      showToast("Sentinel analysis and ALPR extraction completed.");
    } else {
      state.wasRunning = Boolean(st.running);
    }
  }

  async function launchAnalysis() {
    const videoName = el("sampleSelect").value;
    if (!videoName) return;

    try {
      await apiJson("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video: videoName,
          conf_threshold: parseFloat(el("confSlider").value),
          parking_dwell_seconds: parseFloat(el("dwellSlider").value),
        }),
      });
      state.wasRunning = true;
      showToast(`Started Sentinel analysis on ${videoName}`);
      if (state.pollTimer) window.clearInterval(state.pollTimer);
      state.pollTimer = window.setInterval(() => {
        refreshStatus().catch(() => {});
        refreshViolations().catch(() => {});
      }, 900);
      await refreshStatus();
    } catch (err) {
      showToast(err.message);
    }
  }

  function bindEvents() {
    el("tabBtnVision").addEventListener("click", () => switchTab("vision"));
    el("tabBtnEvidence").addEventListener("click", () => switchTab("evidence"));

    const dropZone = el("dropZone");
    const fileInput = el("videoFileInput");
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) {
        uploadVideoFile(e.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files?.length) {
        uploadVideoFile(fileInput.files[0]);
      }
    });

    el("sampleSelect").addEventListener("change", () => {
      el("launchBtn").disabled = !el("sampleSelect").value;
      if (el("roiToggle").checked) refreshRoiPreview();
    });
    el("roiToggle").addEventListener("change", refreshRoiPreview);

    el("confSlider").addEventListener("input", () => {
      el("confBadge").textContent = parseFloat(el("confSlider").value).toFixed(2);
    });
    el("confSlider").addEventListener("change", saveThresholds);
    el("dwellSlider").addEventListener("input", () => {
      el("dwellBadge").textContent = `${parseFloat(el("dwellSlider").value).toFixed(0)}s`;
    });
    el("dwellSlider").addEventListener("change", saveThresholds);

    el("launchBtn").addEventListener("click", launchAnalysis);

    el("heatmapOpacity").addEventListener("input", refreshHeatmap);
    el("heatmapColormap").addEventListener("change", refreshHeatmap);

    for (const pill of document.querySelectorAll(".filter-pill")) {
      pill.addEventListener("click", () => {
        for (const p of document.querySelectorAll(".filter-pill")) {
          p.classList.remove("active");
        }
        pill.classList.add("active");
        state.activeCategory = pill.dataset.cat || "ALL";
        refreshViolations().catch(() => {});
      });
    }

    el("searchInput").addEventListener("input", () => {
      state.searchQuery = el("searchInput").value;
      refreshViolations().catch(() => {});
    });

    el("verifyPlateBtn").addEventListener("click", async () => {
      if (!state.selectedViolationId) return;
      const plate = el("verifyPlateInput").value.trim().toUpperCase();
      if (!plate) return;
      try {
        await apiJson(`/api/violations/${state.selectedViolationId}/verify`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ plate_number: plate }),
        });
        await refreshViolations();
        showToast(`Verified plate ${plate}`);
      } catch (err) {
        showToast(err.message);
      }
    });

    el("downloadPdfBtn").addEventListener("click", () => {
      if (state.selectedViolationId) {
        showToast(`Downloading E-Challan RS-${String(state.selectedViolationId).padStart(6, "0")}`);
      }
    });

    el("resetTriggerBtn").addEventListener("click", () => {
      el("resetConfirmBox").classList.toggle("hidden");
    });
    el("resetCheckbox").addEventListener("change", () => {
      el("resetConfirmBtn").disabled = !el("resetCheckbox").checked;
    });
    el("resetConfirmBtn").addEventListener("click", async () => {
      try {
        await apiJson("/api/reset", { method: "POST" });
        el("resetCheckbox").checked = false;
        el("resetConfirmBtn").disabled = true;
        el("resetConfirmBox").classList.add("hidden");
        await refreshViolations();
        showToast("Shift violation logs and evidence snapshots cleared.");
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  async function init() {
    bindEvents();
    await Promise.all([loadConfig(), refreshViolations(), refreshStatus()]);
  }

  init().catch((err) => {
    showToast(`Initialization error: ${err.message}`);
  });
})();
