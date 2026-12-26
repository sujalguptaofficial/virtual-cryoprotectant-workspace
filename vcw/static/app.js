/* Virtual Cryoprotectant Workspace by Sujal Gupta | SPDX-License-Identifier: AGPL-3.0-only */
(function () {
  "use strict";

  const MAX_ORCA_FILES = 20;
  const MAX_ORCA_FILE_BYTES = 2 * 1024 * 1024;
  const NOTIFICATION_AUTO_DISMISS_MS = 4000;

  const STAGE_SCRIPT_META = {
    stage1: {
      title: "Stage 1 Python script: RDKit catalog curation",
      subtitle: "Canonical SMILES and InChIKey deduplication, reactive SMARTS and PAINS quarantine, and 2D coordinate depiction."
    },
    stage2: {
      title: "Stage 2 Python script: sigma-profile and ternary solvation",
      subtitle: "Klamt surface charge averaging, binary and ternary COSMO-SAC (VT-2005) and openCOSMO-RS (openCOSMORS24a), and ORCA 6 CPCM decks."
    },
    stage3: {
      title: "Stage 3 Python script: 3D conformer, rheology & Tg, and live GROMACS TIP4P/Ice",
      subtitle: "ETKDGv3 3D conformers, pure/aqueous viscosity and Gordon-Taylor Tg, live GROMACS Steepest-Descent PME minimization, and 253.15 K cocktail NPT."
    },
    stage4: {
      title: "Stage 4 Python script: 96-well recipe, Kleinhans 2P biophysics, and CWR generator",
      subtitle: "Multi-component 100.0 wt% recipe synthesis, Kleinhans 2P cell volume osmotic bounds, Gordon-Taylor Tg & viscosity, and LightGBM ensemble ranking."
    }
  };

  const PREFLIGHT_STORAGE_KEY = "vcw_preflight_ok_v1";
  const WORKSPACE_STORAGE_KEY = "vcw_workspace_state_v1";
  const WORKSPACE_EPOCH_KEY = "vcw_workspace_reset_epoch_v1";
  const TAB_SESSION_STORAGE_KEY = "vcw_tab_session_v1";
  const WORKSPACE_IDB_NAME = "vcw_workspace_db_v1";
  const WORKSPACE_IDB_STORE = "snapshots";
  const WORKSPACE_IDB_KEY = "active_project";
  const PERSISTED_DETAILS_IDS = [
    "stage1-quarantine-details",
    "stage1-console-details",
    "s2-orca-upload-details",
    "stage2-console-details",
    "stage3-gmx-log-details",
    "stage4-calibration-details",
    "stage4-cv-details",
    "stage4-console-details"
  ];

  let persistReady = false;
  let persistDirty = false;
  let persistSeq = 0;
  let persistDebounceTimer = null;
  let memoryResetEpoch = 0;
  let cachedIdbDb = null;

  const state = {
    systemStatus: {
      serverBootId: "",
      isLocalhost: false,
      rdkitAvailable: true,
      lightgbmAvailable: true,
      vt2005Available: false,
      gmxAvailable: false,
      opencosmorsAvailable: false,
      waterOrcacosmoAvailable: false,
      orcaAvailable: false,
      orcaMode: "inp_deck_export",
      osLabel: "Host"
    },
    preflight: {
      readyToWork: true,
      verified: false,
      alreadyVerified: false,
      missingRequired: [],
      deletedOptional: []
    },
    enginesDetail: {},
    demoData: {
      vendorCatalogCsv: "",
      pubchemBenchmarkCsv: "",
      samplePlateCsv: "",
      hopkinsCwrCsv: "",
      literatureVitrificationCsv: ""
    },
    userCatalogUploaded: false,
    uploadedCatalogFilename: "",
    activeDatasetName: "",
    committedStage1Inputs: null,
    userPlateUploaded: false,
    activeTab: "stage1",
    busyTask: null,
    lockedFieldValues: null,
    hasCompletedAllFourOnce: false,
    activeOrcaJobId: 0,
    consumedOrcaJobId: 0,
    initialOrcaJob: null,
    pipelineBusy: false,
    orcaBusy: false,
    customMixBusy: false,
    stage2UsedOrca: false,
    stage1RunId: 0,
    stage2RunId: 0,
    stage1Signature: "",
    stage2Signature: "",
    stage3Signature: "",
    stage4Signature: "",
    stage2ForRunId: -1,
    stage3ForRunId: -1,
    stage3CocktailForRunId: -1,
    stage4ForRunId: -1,
    stage4ForStage2RunId: -1,
    stage1ExecutedBounds: null,
    stage1Result: null,
    stage2Result: null,
    stage3Result: null,
    stage3CocktailResult: null,
    s3CocktailExtraSolutes: [],
    stage3ViewMode: "single",
    lastStage3SingleIdx: 0,
    stage3InspectorTab: "log",
    cocktailBusy: false,
    stage4Result: null,
    stage4Mode: "literature",
    plateMetric: "cooling_state",
    selectedWellId: "A1",
    activeVesselWell: null,
    customPourDirty: false,
    s4CustomConsoleLog: "",
    workspaceRestored: false,
    plateAnim: {
      running: false,
      phase: "idle",
      filledCol: 12,
      tempC: -140,
      timerId: null
    },
    orcaFiles: [],
    activeDrawerModule: "stage1",
    activeDrawerView: "live",
    currentDrawerSource: "",
    currentDrawerFilename: "run_stage1_live.py",
    cachedEngineSources: {},
    currentOrcaDeck: { filename: "solute_orca6.inp", content: "" },
    stage2InspectAll: false,
    sigmaHoverX: null,
    viewer3d: {
      rotX: -0.38,
      rotY: 0.62,
      zoom: 1.0,
      dragging: false,
      lastX: 0,
      lastY: 0,
      autoSpin: true,
      showHbonds: true,
      shellRadius: 4.2,
      animHandle: null
    }
  };

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function $(id) {
    return document.getElementById(id);
  }

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isNum(val) {
    return val !== null && val !== undefined && val !== "" && Number.isFinite(Number(val));
  }

  function fmtNum(val, digits) {
    return isNum(val) ? Number(val).toFixed(digits) : "-";
  }

  function pick(obj, keys) {
    if (!obj) return null;
    for (let i = 0; i < keys.length; i++) {
      const parts = keys[i].split(".");
      let cur = obj;
      for (let p = 0; p < parts.length && cur !== null && cur !== undefined; p++) {
        cur = cur[parts[p]];
      }
      if (cur !== null && cur !== undefined && cur !== "") return cur;
    }
    return null;
  }

  function missingHtml(reason) {
    return '<span class="val-missing" title="' + esc(reason || "Not available") + '">-</span>';
  }

  function numOrMissing(val, digits, reason, suffix) {
    return isNum(val) ? esc(Number(val).toFixed(digits) + (suffix || "")) : missingHtml(reason);
  }

  function setMissing(el, reason) {
    if (!el) return;
    el.innerHTML = missingHtml(reason);
  }

  const PROVENANCE = {
    cosmo_sac_vt2005: { label: "COSMO-SAC (VT-2005)", cls: "prov-cosmosac" },
    cosmo_sac_ud2017: { label: "COSMO-SAC (UD-2017)", cls: "prov-cosmosac" },
    opencosmors_orca: { label: "openCOSMO-RS (ORCA)", cls: "prov-orca" },
    pending_external_qc: { label: "Pending ORCA .inp", cls: "prov-pending" },
    literature_measured: { label: "Literature prior", cls: "prov-lit" },
    uploaded_assay: { label: "Lab plate CSV", cls: "prov-user" },
    model_prediction: { label: "Pre-lab preview", cls: "prov-model" },
    computed_rdkit: { label: "RDKit 2D/3D", cls: "prov-rdkit" },
    display_placement_not_md: { label: "Static placement (pre-MD)", cls: "prov-display" },
    gromacs_solvate: { label: "gmx solvate box", cls: "prov-orca" }
  };

  function provBadge(kind, labelOverride, title) {
    const spec = PROVENANCE[kind] || { label: kind || "Source", cls: "prov-lit" };
    const label = labelOverride || spec.label;
    const tip = title ? ' title="' + esc(title) + '"' : "";
    return '<span class="prov-badge ' + spec.cls + '"' + tip + ">" + esc(label) + "</span>";
  }

  function sanitizeSvgMarkup(rawSvg) {
    if (!rawSvg || typeof rawSvg !== "string") return "";
    try {
      const doc = new DOMParser().parseFromString(rawSvg, "image/svg+xml");
      const svgEl = doc.querySelector("svg");
      if (!svgEl) return "";
      doc.querySelectorAll(
        "script, foreignObject, iframe, object, embed, style, animate, set, animateTransform, animateMotion, use, a"
      ).forEach(function (n) {
        n.remove();
      });
      [svgEl].concat(Array.from(svgEl.querySelectorAll("*"))).forEach(function (el) {
        Array.from(el.attributes || []).forEach(function (attr) {
          const name = attr.name.toLowerCase();
          const val = String(attr.value || "").trim();
          const isHref = name === "href" || name === "xlink:href" || name.endsWith(":href");
          if (name.startsWith("on") || name === "attributename" || (isHref && !val.startsWith("#"))) {
            el.removeAttribute(attr.name);
          }
        });
      });
      svgEl.removeAttribute("width");
      svgEl.removeAttribute("height");
      return new XMLSerializer().serializeToString(svgEl);
    } catch (_err) {
      return "";
    }
  }

  function downloadTextFile(filename, content, mimeType) {
    const blob = new Blob([content || ""], { type: mimeType || "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 800);
  }

  let bannerAutoDismissTimer = null;
  let demoToastAutoDismissTimer = null;

  function clearBannerTimer() {
    if (bannerAutoDismissTimer !== null) {
      clearTimeout(bannerAutoDismissTimer);
      bannerAutoDismissTimer = null;
    }
  }

  function showBanner(message, kind) {
    clearBannerTimer();
    const banner = $("status-banner");
    if (!banner) return;
    const textEl = $("status-banner-text");
    if (!message) {
      banner.hidden = true;
      if (textEl) {
        textEl.textContent = "";
        if (!banner.children || banner.children.length === 0) banner.textContent = "";
      } else {
        banner.textContent = "";
      }
      banner.className = "status-banner";
      return;
    }
    banner.hidden = false;
    if (textEl) {
      textEl.textContent = message;
      if (!banner.children || banner.children.length === 0) banner.textContent = message;
    } else {
      banner.textContent = message;
    }
    banner.className = "status-banner" + (kind === "error" ? " is-error" : kind === "ok" ? " is-ok" : "");
    bannerAutoDismissTimer = setTimeout(function () {
      bannerAutoDismissTimer = null;
      const closeBtn = $("btn-status-close");
      if (closeBtn && typeof closeBtn.click === "function") {
        closeBtn.click();
      } else {
        showBanner("", "");
      }
    }, NOTIFICATION_AUTO_DISMISS_MS);
  }

  function clearDemoToastTimer() {
    if (demoToastAutoDismissTimer !== null) {
      clearTimeout(demoToastAutoDismissTimer);
      demoToastAutoDismissTimer = null;
    }
  }

  function hideDemoSampleToast() {
    clearDemoToastTimer();
    const toast = $("demo-sample-toast");
    if (!toast) return;
    toast.hidden = true;
    toast.classList.remove("is-alert");
    const titleEl = $("demo-sample-toast-title");
    if (titleEl) titleEl.textContent = "Demo sample dataset active";
    const textEl = $("demo-sample-toast-text");
    if (textEl) textEl.textContent = "";
  }

  function normCsv(str) {
    return String(str || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim();
  }

  function systemFileManagerLabel() {
    return "your file browser";
  }

  function isUsingBuiltInDemoCatalog() {
    if (state.userCatalogUploaded) return false;
    const inputEl = $("stage1-csv-input");
    const cur = normCsv((inputEl && inputEl.value) || "");
    if (!cur) return true;
    const demo1 = normCsv(state.demoData.vendorCatalogCsv);
    const demo2 = normCsv(state.demoData.pubchemBenchmarkCsv);
    if (demo1 && cur === demo1) return true;
    if (demo2 && cur === demo2) return true;
    return false;
  }

  function activeBuiltInCatalogPath() {
    const inputEl = $("stage1-csv-input");
    const cur = normCsv((inputEl && inputEl.value) || "");
    const pubchem = normCsv(state.demoData.pubchemBenchmarkCsv);
    if (cur && pubchem && cur === pubchem) {
      return "data/pubchem_cryo_benchmark.csv";
    }
    return "data/demo_vendor_catalog.csv";
  }

  function showPopupToast(title, message, isAlert) {
    clearDemoToastTimer();
    const toast = $("demo-sample-toast");
    if (!toast) return;
    if (!message) {
      hideDemoSampleToast();
      return;
    }
    toast.classList.toggle("is-alert", Boolean(isAlert));
    const titleEl = $("demo-sample-toast-title");
    if (titleEl) {
      titleEl.textContent = title || "Workspace notification";
    }
    const textEl = $("demo-sample-toast-text");
    if (textEl) {
      textEl.textContent = message;
    } else {
      toast.textContent = message;
    }
    toast.hidden = false;
    demoToastAutoDismissTimer = setTimeout(function () {
      demoToastAutoDismissTimer = null;
      const closeBtn = $("btn-demo-toast-close");
      if (closeBtn && typeof closeBtn.click === "function") {
        closeBtn.click();
      } else {
        hideDemoSampleToast();
      }
    }, NOTIFICATION_AUTO_DISMISS_MS);
  }

  function showDemoSampleToast(message) {
    showPopupToast("Demo sample dataset active", message, false);
  }

  function notifyWorkflowBlock(_title, message) {
    hideDemoSampleToast();
    showBanner(message, "error");
  }

  const STAGE1_LOCK_FIELD_IDS = [
    "stage1-csv-input",
    "s1-max-pen-mw",
    "s1-max-logp",
    "s1-min-hbonds",
    "s1-max-extra-mw"
  ];

  function captureStage1Fields() {
    const fields = {};
    STAGE1_LOCK_FIELD_IDS.forEach(function (id) {
      const el = $(id);
      if (el) fields[id] = String(el.value ?? "");
    });
    return {
      fields: fields,
      userCatalogUploaded: Boolean(state.userCatalogUploaded),
      uploadedCatalogFilename: String(state.uploadedCatalogFilename || "")
    };
  }

  function restoreCommittedStage1Fields() {
    const snap = state.committedStage1Inputs;
    if (!snap || !snap.fields) return;
    STAGE1_LOCK_FIELD_IDS.forEach(function (id) {
      const el = $(id);
      if (el && Object.prototype.hasOwnProperty.call(snap.fields, id)) {
        el.value = snap.fields[id];
      }
    });
    state.userCatalogUploaded = Boolean(snap.userCatalogUploaded);
    state.uploadedCatalogFilename = String(snap.uploadedCatalogFilename || "");
    syncStage1CatalogButtons();
  }

  function resolveCurrentStage1DatasetName() {
    if (state.userCatalogUploaded && state.uploadedCatalogFilename) {
      return String(state.uploadedCatalogFilename);
    }
    const inputEl = $("stage1-csv-input");
    const cur = normCsv((inputEl && inputEl.value) || "");
    const demo1 = normCsv(state.demoData.vendorCatalogCsv);
    const demo2 = normCsv(state.demoData.pubchemBenchmarkCsv);
    if (!state.userCatalogUploaded && cur && demo2 && cur === demo2) {
      return "pubchem_cryo_benchmark.csv";
    }
    if (!state.userCatalogUploaded && (!cur || (demo1 && cur === demo1))) {
      return "demo_vendor_catalog.csv";
    }
    return "custom Stage 1 catalog CSV";
  }

  function activeDatasetLabel() {
    return String(state.activeDatasetName || resolveCurrentStage1DatasetName() || "demo_vendor_catalog.csv");
  }

  function furthestDownstreamStageNum() {
    if (state.stage4Result && Array.isArray(state.stage4Result.wells) && state.stage4Result.wells.length > 0) {
      return 4;
    }
    if ((state.stage3Result && getStage3Records().length > 0) || Boolean(state.stage3CocktailResult)) {
      return 3;
    }
    if (state.stage2Result && getStage2Records().length > 0) {
      return 2;
    }
    return 0;
  }

  function blockIfStageLockedByDownstream(stageNum) {
    const furthest = furthestDownstreamStageNum();
    if (stageNum === 1 && furthest >= 2) {
      restoreCommittedStage1Fields();
      const dsName = activeDatasetLabel();
      const stageLbl = "Stage " + furthest;
      notifyWorkflowBlock(
        "Dataset active in " + stageLbl,
        "Dataset '" + dsName + "' is currently active in " + stageLbl +
          ". You cannot execute or load another dataset in Stage 1 right now; complete the stages or click 'Start new run' above to use a new dataset."
      );
      return true;
    }
    if (stageNum === 2 && furthest >= 3) {
      const dsName = activeDatasetLabel();
      const stageLbl = "Stage " + furthest;
      notifyWorkflowBlock(
        "Dataset active in " + stageLbl,
        "Dataset '" + dsName + "' has already advanced to " + stageLbl +
          ". Complete the stages or click 'Start new run' in Stage 1 to start a fresh run."
      );
      return true;
    }
    if (stageNum === 3 && furthest >= 4) {
      const dsName = activeDatasetLabel();
      notifyWorkflowBlock(
        "Dataset active in Stage 4",
        "Dataset '" + dsName + "' is currently active in Stage 4. Click 'Start new run' to start a fresh run."
      );
      return true;
    }
    return false;
  }

  const LOCKABLE_FIELD_IDS = [
    "stage1-csv-input",
    "s1-max-pen-mw",
    "s1-max-logp",
    "s1-min-hbonds",
    "s1-max-extra-mw",
    "s3-cocktail-preset",
    "s3-ck-cpa-pct",
    "s3-ck-amide-pct",
    "s3-ck-sugar-pct",
    "s3-ck-cpa-select",
    "s3-ck-amide-select",
    "s3-ck-sugar-select",
    "s4-plate-csv-input",
    "s4-beta",
    "s4-viability-floor",
    "pour-cpa",
    "pour-cpa2",
    "pour-amide",
    "pour-sugar",
    "pour-cpa-select",
    "pour-cpa2-select",
    "pour-amide-select",
    "pour-sugar-select"
  ];

  function captureLockableFields() {
    const out = {};
    LOCKABLE_FIELD_IDS.forEach(function (id) {
      const el = $(id);
      if (el) out[id] = String(el.value ?? "");
    });
    return out;
  }

  function setBusyTask(stageNum, detail) {
    state.busyTask = {
      stageNum: stageNum,
      stageName: "Stage " + stageNum,
      detail: detail || ""
    };
    state.lockedFieldValues = captureLockableFields();
  }

  function clearBusyTask() {
    state.busyTask = null;
    state.lockedFieldValues = null;
  }

  function isAnyStageBusy() {
    return Boolean(
      state.busyTask ||
      state.pipelineBusy ||
      state.orcaBusy ||
      state.cocktailBusy ||
      state.customMixBusy
    );
  }

  function activeBusyTaskDescription() {
    if (state.busyTask) {
      return state.busyTask.detail
        ? (state.busyTask.stageName + " (" + state.busyTask.detail + ")")
        : state.busyTask.stageName;
    }
    if (state.orcaBusy) return "Stage 2 (ORCA 6 quantum solvation)";
    if (state.cocktailBusy) return "Stage 3 (253.15 K cocktail MD)";
    if (state.customMixBusy) return "Stage 4 (custom formulation scoring)";
    return "the previous request";
  }

  function blockIfWorkspaceBusy(targetLabel) {
    if (!isAnyStageBusy()) return false;
    const activeDesc = activeBusyTaskDescription();
    const title = state.busyTask && state.busyTask.stageName
      ? (state.busyTask.stageName + " is currently running")
      : "System is currently executing";
    const suffix = targetLabel ? (" before working on " + targetLabel + ".") : ".";
    const msg = "The system is currently executing " + activeDesc + ". Please wait for it to complete" + suffix;
    notifyWorkflowBlock(title, msg);
    return true;
  }

  function guardFieldMutationWhileBusy(fieldId, targetLabel) {
    if (!isAnyStageBusy()) return false;
    const el = $(fieldId);
    if (el && state.lockedFieldValues && Object.prototype.hasOwnProperty.call(state.lockedFieldValues, fieldId)) {
      el.value = state.lockedFieldValues[fieldId];
    }
    blockIfWorkspaceBusy(targetLabel);
    return true;
  }

  function notifyDemoSampleExecution(stageLabel, samplePathOverride) {
    const samplePath = samplePathOverride || activeBuiltInCatalogPath();
    const fmLabel = systemFileManagerLabel();
    const stageTxt = stageLabel ? (" for " + stageLabel) : "";
    showDemoSampleToast(
      "As you have not uploaded a CSV file, the built-in demo sample (" +
        samplePath +
        ") is being executed" +
        stageTxt +
        ". You can find this sample dataset in the workspace data folder in " +
        fmLabel +
        "."
    );
  }

  function syncFixedHeaderOffset() {
    const hdr = $("top-header");
    if (!hdr || typeof hdr.getBoundingClientRect !== "function") return;
    const rect = hdr.getBoundingClientRect();
    if (!rect || !Number.isFinite(rect.height) || rect.height < 36 || rect.height > 240) return;
    const narrow = typeof window !== "undefined" && window.innerWidth && window.innerWidth <= 640;
    const topGap = narrow ? 8 : 12;
    const bottomGap = narrow ? 12 : 16;
    const totalPx = Math.ceil(rect.height + topGap + bottomGap);
    const shieldPx = Math.ceil(topGap + rect.height * 0.5);
    if (
      document.documentElement &&
      document.documentElement.style &&
      typeof document.documentElement.style.setProperty === "function"
    ) {
      document.documentElement.style.setProperty("--header-fixed-offset", totalPx + "px");
      document.documentElement.style.setProperty("--header-shield-height", shieldPx + "px");
    }
  }

  function setDismissibleBox(boxEl, textEl, message, baseClass, isOk) {
    if (!boxEl) return;
    if (!message) {
      boxEl.hidden = true;
      if (textEl) {
        textEl.textContent = "";
        if (!boxEl.children || boxEl.children.length === 0) boxEl.textContent = "";
      } else {
        boxEl.textContent = "";
      }
      if (baseClass) boxEl.className = baseClass;
      return;
    }
    boxEl.hidden = false;
    if (baseClass) boxEl.className = baseClass + (isOk ? " is-ok" : "");
    if (textEl) {
      textEl.textContent = message;
      if (!boxEl.children || boxEl.children.length === 0) boxEl.textContent = message;
    } else {
      boxEl.textContent = message;
    }
  }

  const MODAL_IDS = ["preflight-modal", "engine-modal", "orca-modal", "code-drawer"];

  function openModal(id) {
    if (id !== "preflight-modal" && state.preflight && state.preflight.readyToWork === false) {
      const pf = $("preflight-modal");
      if (pf) pf.hidden = false;
      return;
    }
    for (let i = 0; i < MODAL_IDS.length; i++) {
      if (MODAL_IDS[i] !== id) {
        const other = $(MODAL_IDS[i]);
        if (other) other.hidden = true;
      }
    }
    const el = $(id);
    if (el) el.hidden = false;
  }

  function closeModal(id) {
    if (id === "preflight-modal" && state.preflight && state.preflight.readyToWork === false) {
      return;
    }
    const el = $(id);
    if (el) el.hidden = true;
    if (state.preflight && state.preflight.readyToWork === false) {
      const pf = $("preflight-modal");
      if (pf) pf.hidden = false;
    }
  }

  /* Ambient background: subtle hexagonal water lattice relaxing into amorphous glass near the pointer */
  function initAmbientCryoCanvas() {
    const canvas = $("cryo-ambient-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let nodes = [];
    let edges = [];
    let solutes = [];
    const pointer = { x: -9999, y: -9999, sx: -9999, sy: -9999 };

    const soluteTemplates = [
      { label: "DMSO", atoms: [[0, 0, "#c59b38"], [0, -10, "#b91c1c"], [-9, 7, "#374151"], [9, 7, "#374151"]] },
      { label: "Ethylene glycol", atoms: [[-7, -3, "#374151"], [7, 3, "#374151"], [-14, 5, "#b91c1c"], [14, -5, "#b91c1c"]] },
      { label: "Formamide", atoms: [[0, 0, "#374151"], [0, -10, "#b91c1c"], [9, 6, "#0f766e"]] },
      { label: "Glycerol", atoms: [[-8, 2, "#374151"], [0, -3, "#374151"], [8, 2, "#374151"], [0, -12, "#b91c1c"]] }
    ];

    function buildLattice() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      nodes = [];
      edges = [];
      const spacing = 74;
      const rowStep = spacing * 0.866;
      const cols = Math.ceil(width / spacing) + 2;
      const rows = Math.ceil(height / rowStep) + 2;
      const grid = [];

      for (let r = 0; r < rows; r++) {
        const rowArr = [];
        for (let c = 0; c < cols; c++) {
          const hx = (c - 0.5) * spacing + (r % 2 === 1 ? spacing * 0.5 : 0);
          const hy = (r - 0.5) * rowStep;
          const phase = (r * 13.7 + c * 7.3) % (Math.PI * 2);
          const amp = 14 + ((r * 5 + c * 11) % 10);
          rowArr.push(nodes.length);
          nodes.push({ hx: hx, hy: hy, x: hx, y: hy, gx: Math.cos(phase) * amp, gy: Math.sin(phase * 1.3) * amp, phase: phase, glass: 0 });
        }
        grid.push(rowArr);
      }

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const i = grid[r][c];
          if (c + 1 < cols && (r + c) % 3 !== 0) edges.push([i, grid[r][c + 1]]);
          if (r + 1 < rows) {
            edges.push([i, grid[r + 1][c]]);
            const diagCol = r % 2 === 1 ? c + 1 : c - 1;
            if (diagCol >= 0 && diagCol < cols && (r + c) % 2 === 0) edges.push([i, grid[r + 1][diagCol]]);
          }
        }
      }

      solutes = soluteTemplates.map(function (tpl, i) {
        return {
          label: tpl.label,
          atoms: tpl.atoms,
          x: ((i + 0.6) / soluteTemplates.length) * width,
          y: ((i * 0.37 + 0.18) % 0.85) * height + 40,
          vx: (i % 2 === 0 ? 1 : -1) * (0.10 + (i % 3) * 0.03),
          vy: (i % 3 === 0 ? 1 : -1) * (0.07 + (i % 2) * 0.03),
          angle: i * 1.1,
          spin: (i % 2 === 0 ? 1 : -1) * 0.0018
        };
      });
    }

    function drawFrame(ts) {
      const t = ts * 0.0005;
      if (pointer.sx < -5000) {
        pointer.sx = pointer.x;
        pointer.sy = pointer.y;
      } else {
        pointer.sx += (pointer.x - pointer.sx) * 0.08;
        pointer.sy += (pointer.y - pointer.sy) * 0.08;
      }

      ctx.clearRect(0, 0, width, height);

      const radius = 230;
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const dx = n.hx - pointer.sx;
        const dy = n.hy - pointer.sy;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const targetGlass = dist < radius ? Math.pow(1 - dist / radius, 1.8) : 0;
        n.glass += (targetGlass - n.glass) * 0.09;
        n.x = n.hx + Math.sin(t + n.phase) * 1.8 + n.gx * n.glass;
        n.y = n.hy + Math.cos(t * 0.9 + n.phase) * 1.8 + n.gy * n.glass;
      }

      ctx.lineWidth = 0.8;
      for (let e = 0; e < edges.length; e++) {
        const a = nodes[edges[e][0]];
        const b = nodes[edges[e][1]];
        const g = (a.glass + b.glass) * 0.5;
        ctx.strokeStyle = g > 0.08
          ? "rgba(197, 155, 56, " + (0.06 + g * 0.11).toFixed(3) + ")"
          : "rgba(20, 20, 20, 0.035)";
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }

      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        ctx.fillStyle = n.glass > 0.12 ? "rgba(15, 118, 110, 0.15)" : "rgba(20, 20, 20, 0.055)";
        ctx.beginPath();
        ctx.arc(n.x, n.y, 1.4 + n.glass * 0.8, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.font = "500 10px 'Fraunces', Georgia, serif";
      for (let s = 0; s < solutes.length; s++) {
        const mol = solutes[s];
        if (!reducedMotion) {
          mol.x += mol.vx;
          mol.y += mol.vy;
          mol.angle += mol.spin;
        }
        if (mol.x < -40) mol.x = width + 40;
        if (mol.x > width + 40) mol.x = -40;
        if (mol.y < -40) mol.y = height + 40;
        if (mol.y > height + 40) mol.y = -40;

        ctx.save();
        ctx.translate(mol.x, mol.y);
        ctx.globalAlpha = 0.075;
        ctx.rotate(mol.angle);
        ctx.strokeStyle = "#374151";
        ctx.lineWidth = 1.2;
        for (let k = 1; k < mol.atoms.length; k++) {
          ctx.beginPath();
          ctx.moveTo(mol.atoms[0][0], mol.atoms[0][1]);
          ctx.lineTo(mol.atoms[k][0], mol.atoms[k][1]);
          ctx.stroke();
        }
        for (let k = 0; k < mol.atoms.length; k++) {
          ctx.fillStyle = mol.atoms[k][2];
          ctx.beginPath();
          ctx.arc(mol.atoms[k][0], mol.atoms[k][1], 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    }

    window.addEventListener("resize", function () {
      buildLattice();
      if (reducedMotion) drawFrame(0);
    });
    window.addEventListener("mousemove", function (ev) {
      pointer.x = ev.clientX;
      pointer.y = ev.clientY;
    });
    window.addEventListener("mouseleave", function () {
      pointer.x = -9999;
      pointer.y = -9999;
    });

    buildLattice();

    if (reducedMotion) {
      drawFrame(0);
      return;
    }

    function step(ts) {
      if (!document.hidden) drawFrame(ts);
      requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  /* API access, one-time startup preflight, and deleted-file diagnostics */
  function readStoredPreflightOk() {
    try {
      return Boolean(typeof localStorage !== "undefined" && localStorage && localStorage.getItem(PREFLIGHT_STORAGE_KEY) === "1");
    } catch (_e) {
      return false;
    }
  }

  function writeStoredPreflightOk(ok) {
    try {
      if (typeof localStorage === "undefined" || !localStorage) return;
      if (ok) {
        localStorage.setItem(PREFLIGHT_STORAGE_KEY, "1");
      } else if (typeof localStorage.removeItem === "function") {
        localStorage.removeItem(PREFLIGHT_STORAGE_KEY);
      } else {
        localStorage.setItem(PREFLIGHT_STORAGE_KEY, "0");
      }
    } catch (_e) {
      // Ignore storage restrictions
    }
  }

  function hasLocalStorage() {
    try {
      return Boolean(
        typeof localStorage !== "undefined" &&
        localStorage &&
        typeof localStorage.getItem === "function" &&
        typeof localStorage.setItem === "function"
      );
    } catch (_e) {
      return false;
    }
  }

  function hasIndexedDb() {
    try {
      return Boolean(typeof indexedDB !== "undefined" && indexedDB && typeof indexedDB.open === "function");
    } catch (_e) {
      return false;
    }
  }

  function hasBrowserPersistence() {
    return hasLocalStorage() || hasIndexedDb();
  }

  function hasSessionStorage() {
    try {
      return Boolean(
        typeof sessionStorage !== "undefined" &&
        sessionStorage &&
        typeof sessionStorage.getItem === "function" &&
        typeof sessionStorage.setItem === "function"
      );
    } catch (_e) {
      return false;
    }
  }

  function readResetEpoch() {
    if (hasLocalStorage()) {
      try {
        const raw = localStorage.getItem(WORKSPACE_EPOCH_KEY);
        const parsed = raw !== null ? parseInt(raw, 10) : 0;
        if (Number.isFinite(parsed) && parsed > memoryResetEpoch) {
          memoryResetEpoch = parsed;
        }
      } catch (_e) {
        // Ignore storage read errors
      }
    }
    return memoryResetEpoch;
  }

  function bumpResetEpoch() {
    memoryResetEpoch = readResetEpoch() + 1;
    if (hasLocalStorage()) {
      try {
        localStorage.setItem(WORKSPACE_EPOCH_KEY, String(memoryResetEpoch));
      } catch (_e) {
        // Ignore storage write errors
      }
    }
    return memoryResetEpoch;
  }

  function openWorkspaceIdb() {
    if (!hasIndexedDb()) return Promise.resolve(null);
    if (cachedIdbDb) return Promise.resolve(cachedIdbDb);
    return new Promise(function (resolve) {
      let settled = false;
      function finish(db) {
        if (settled) {
          if (db && db !== cachedIdbDb && typeof db.close === "function") {
            try { db.close(); } catch (_e) {}
          }
          return;
        }
        settled = true;
        if (db) {
          cachedIdbDb = db;
          try {
            db.onversionchange = function () {
              if (cachedIdbDb === db) cachedIdbDb = null;
              try { db.close(); } catch (_e) {}
            };
            db.onclose = function () {
              if (cachedIdbDb === db) cachedIdbDb = null;
            };
          } catch (_e) {
            // Mock IDB handles without lifecycle setters continue cleanly
          }
        }
        resolve(db || null);
      }
      const guardTimer = setTimeout(function () {
        finish(null);
      }, 500);
      try {
        const req = indexedDB.open(WORKSPACE_IDB_NAME, 1);
        req.onupgradeneeded = function () {
          const db = req.result;
          if (db && !db.objectStoreNames.contains(WORKSPACE_IDB_STORE)) {
            db.createObjectStore(WORKSPACE_IDB_STORE);
          }
        };
        req.onsuccess = function () {
          clearTimeout(guardTimer);
          finish(req.result || null);
        };
        req.onerror = function () {
          clearTimeout(guardTimer);
          finish(null);
        };
        req.onblocked = function () {
          clearTimeout(guardTimer);
          finish(null);
        };
      } catch (_e) {
        clearTimeout(guardTimer);
        finish(null);
      }
    });
  }

  function writeIdbSnapshot(snap) {
    if (!hasIndexedDb()) return Promise.resolve(false);
    return openWorkspaceIdb().then(function (db) {
      if (!db) return false;
      if (snap.epoch !== readResetEpoch()) {
        return false;
      }
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(WORKSPACE_IDB_STORE, "readwrite");
          tx.objectStore(WORKSPACE_IDB_STORE).put(snap, WORKSPACE_IDB_KEY);
          tx.oncomplete = function () {
            resolve(true);
          };
          tx.onerror = function () {
            resolve(false);
          };
          tx.onabort = function () {
            resolve(false);
          };
        } catch (_e) {
          if (cachedIdbDb === db) cachedIdbDb = null;
          try { db.close(); } catch (_err) {}
          resolve(false);
        }
      });
    });
  }

  function readIdbSnapshot() {
    if (!hasIndexedDb()) return Promise.resolve(null);
    return openWorkspaceIdb().then(function (db) {
      if (!db) return null;
      return new Promise(function (resolve) {
        let done = false;
        function finish(val) {
          if (done) return;
          done = true;
          resolve(val || null);
        }
        const guardTimer = setTimeout(function () {
          finish(null);
        }, 500);
        try {
          const tx = db.transaction(WORKSPACE_IDB_STORE, "readonly");
          const req = tx.objectStore(WORKSPACE_IDB_STORE).get(WORKSPACE_IDB_KEY);
          req.onsuccess = function () {
            clearTimeout(guardTimer);
            finish(req.result || null);
          };
          req.onerror = function () {
            clearTimeout(guardTimer);
            finish(null);
          };
        } catch (_e) {
          if (cachedIdbDb === db) cachedIdbDb = null;
          try { db.close(); } catch (_err) {}
          clearTimeout(guardTimer);
          finish(null);
        }
      });
    });
  }

  function deleteIdbSnapshot() {
    if (!hasIndexedDb()) return Promise.resolve(false);
    return openWorkspaceIdb().then(function (db) {
      if (!db) return false;
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(WORKSPACE_IDB_STORE, "readwrite");
          tx.objectStore(WORKSPACE_IDB_STORE).delete(WORKSPACE_IDB_KEY);
          tx.oncomplete = function () {
            resolve(true);
          };
          tx.onerror = function () {
            resolve(false);
          };
        } catch (_e) {
          if (cachedIdbDb === db) cachedIdbDb = null;
          try { db.close(); } catch (_err) {}
          resolve(false);
        }
      });
    });
  }

  function rehydrateCompactGroFromIdb(primarySnap, idbSnap) {
    if (!primarySnap || !primarySnap.isCompact || !idbSnap) return primarySnap;
    const out = Object.assign({}, primarySnap);
    if (
      out.stage3Result &&
      Array.isArray(out.stage3Result.records) &&
      idbSnap.stage3Result &&
      Array.isArray(idbSnap.stage3Result.records) &&
      Number(out.stage3ForRunId) === Number(idbSnap.stage3ForRunId)
    ) {
      const idbGroByKey = new Map();
      idbSnap.stage3Result.records.forEach(function (r) {
        if (r && typeof r.gro_content === "string" && r.gro_content.length > 0) {
          const key = String(r.catalog_id || r.canonical_smiles || r.chemical_name || "");
          if (key) idbGroByKey.set(key, r.gro_content);
        }
      });
      out.stage3Result = Object.assign({}, out.stage3Result, {
        records: out.stage3Result.records.map(function (r) {
          if (r && (!r.gro_content || r.gro_content.length === 0)) {
            const key = String(r.catalog_id || r.canonical_smiles || r.chemical_name || "");
            const restoredGro = key ? idbGroByKey.get(key) : null;
            if (restoredGro) {
              return Object.assign({}, r, { gro_content: restoredGro });
            }
          }
          return r;
        })
      });
    }
    if (
      out.stage3CocktailResult &&
      (!out.stage3CocktailResult.gro_content || out.stage3CocktailResult.gro_content.length === 0) &&
      idbSnap.stage3CocktailResult &&
      typeof idbSnap.stage3CocktailResult.gro_content === "string" &&
      idbSnap.stage3CocktailResult.gro_content.length > 0 &&
      out.stage3CocktailResult.top_content === idbSnap.stage3CocktailResult.top_content
    ) {
      out.stage3CocktailResult = Object.assign({}, out.stage3CocktailResult, {
        gro_content: idbSnap.stage3CocktailResult.gro_content
      });
    }
    return out;
  }

  function compactSnapshotForLocalStorage(snap) {
    const clone = Object.assign({}, snap, { isCompact: true });
    if (clone.stage3Result && Array.isArray(clone.stage3Result.records)) {
      clone.stage3Result = Object.assign({}, clone.stage3Result, {
        records: clone.stage3Result.records.map(function (r) {
          if (r && typeof r.gro_content === "string" && r.gro_content.length > 20000) {
            return Object.assign({}, r, { gro_content: "" });
          }
          return r;
        })
      });
    }
    if (clone.stage3CocktailResult && typeof clone.stage3CocktailResult.gro_content === "string" && clone.stage3CocktailResult.gro_content.length > 20000) {
      clone.stage3CocktailResult = Object.assign({}, clone.stage3CocktailResult, { gro_content: "" });
    }
    return clone;
  }

  function buildWorkspaceSnapshot() {
    persistSeq += 1;
    return {
      version: 1,
      seq: persistSeq,
      epoch: readResetEpoch(),
      serverBootId: String((state.systemStatus && state.systemStatus.serverBootId) || ""),
      savedAt: typeof Date !== "undefined" && typeof Date.now === "function" ? Date.now() : persistSeq,
      isCompact: false,
      activeTab: state.activeTab || "stage1",
      userCatalogUploaded: Boolean(state.userCatalogUploaded),
      uploadedCatalogFilename: String(state.uploadedCatalogFilename || ""),
      activeDatasetName: String(state.activeDatasetName || ""),
      userPlateUploaded: Boolean(state.userPlateUploaded),
      stage1CsvInput: $("stage1-csv-input") ? $("stage1-csv-input").value : "",
      s1MaxPenMw: $("s1-max-pen-mw") ? $("s1-max-pen-mw").value : "180.0",
      s1MaxLogp: $("s1-max-logp") ? $("s1-max-logp").value : "0.5",
      s1MinHbonds: $("s1-min-hbonds") ? $("s1-min-hbonds").value : "1",
      s1MaxExtraMw: $("s1-max-extra-mw") ? $("s1-max-extra-mw").value : "600.0",
      stage1RunId: state.stage1RunId,
      stage2RunId: state.stage2RunId,
      stage1Signature: state.stage1Signature,
      stage2Signature: state.stage2Signature,
      stage3Signature: state.stage3Signature,
      stage4Signature: state.stage4Signature,
      stage2ForRunId: state.stage2ForRunId,
      stage3ForRunId: state.stage3ForRunId,
      stage3CocktailForRunId: state.stage3CocktailForRunId,
      stage4ForRunId: state.stage4ForRunId,
      stage4ForStage2RunId: state.stage4ForStage2RunId,
      stage1ExecutedBounds: state.stage1ExecutedBounds,
      activeDrawerView: state.activeDrawerView || "live",
      stage1Result: state.stage1Result,
      stage2Result: state.stage2Result,
      stage3Result: state.stage3Result,
      stage3CocktailResult: state.stage3CocktailResult,
      stage4Result: state.stage4Result,
      orcaFiles: Array.isArray(state.orcaFiles) ? state.orcaFiles.map(function (f) { return Object.assign({}, f); }) : [],
      stage2UsedOrca: Boolean(state.stage2UsedOrca),
      hasCompletedAllFourOnce: Boolean(state.hasCompletedAllFourOnce),
      activeOrcaJobId: Number(state.activeOrcaJobId || 0),
      consumedOrcaJobId: Number(state.consumedOrcaJobId || 0),
      stage2CompoundSelect: $("stage2-compound-select") ? $("stage2-compound-select").value : "",
      stage2InspectAll: Boolean(state.stage2InspectAll),
      stage3CompoundSelect: state.stage3ViewMode === "cocktail"
        ? String(state.lastStage3SingleIdx || 0)
        : ($("stage3-compound-select") ? $("stage3-compound-select").value : ""),
      stage3ViewMode: state.stage3ViewMode || "single",
      stage3InspectorTab: state.stage3InspectorTab || "log",
      viewer3dShellRadius: state.viewer3d.shellRadius,
      viewer3dAutoSpin: Boolean(state.viewer3d.autoSpin),
      viewer3dShowHbonds: Boolean(state.viewer3d.showHbonds),
      s3CocktailPreset: $("s3-cocktail-preset") ? $("s3-cocktail-preset").value : "trehalose_glass",
      s3CkCpaSelect: $("s3-ck-cpa-select") ? $("s3-ck-cpa-select").value : "Dimethyl sulfoxide",
      s3CkCpaPct: $("s3-ck-cpa-pct") ? $("s3-ck-cpa-pct").value : "24.0",
      s3CkAmideSelect: $("s3-ck-amide-select") ? $("s3-ck-amide-select").value : "Formamide",
      s3CkAmidePct: $("s3-ck-amide-pct") ? $("s3-ck-amide-pct").value : "14.0",
      s3CkSugarSelect: $("s3-ck-sugar-select") ? $("s3-ck-sugar-select").value : "D-(+)-Trehalose",
      s3CkSugarPct: $("s3-ck-sugar-pct") ? $("s3-ck-sugar-pct").value : "6.0",
      s3CocktailExtraSolutes: Array.isArray(state.s3CocktailExtraSolutes) ? state.s3CocktailExtraSolutes.slice() : [],
      stage4Mode: state.stage4Mode || "literature",
      s4PlateCsvInput: $("s4-plate-csv-input") ? $("s4-plate-csv-input").value : "",
      s4Beta: $("s4-beta") ? $("s4-beta").value : "1.2",
      s4ViabilityFloor: $("s4-viability-floor") ? $("s4-viability-floor").value : "70",
      plateMetric: state.plateMetric || "cooling_state",
      selectedWellId: state.selectedWellId || "A1",
      activeVesselWell: state.activeVesselWell || null,
      customPourDirty: Boolean(state.customPourDirty),
      s4CustomConsoleLog: String(state.s4CustomConsoleLog || ""),
      pourCpaSelect: $("pour-cpa-select") ? $("pour-cpa-select").value : "",
      pourCpa: $("pour-cpa") ? $("pour-cpa").value : "0",
      pourCpa2Select: $("pour-cpa2-select") ? $("pour-cpa2-select").value : "None",
      pourCpa2: $("pour-cpa2") ? $("pour-cpa2").value : "0",
      pourAmideSelect: $("pour-amide-select") ? $("pour-amide-select").value : "",
      pourAmide: $("pour-amide") ? $("pour-amide").value : "0",
      pourSugarSelect: $("pour-sugar-select") ? $("pour-sugar-select").value : "",
      pourSugar: $("pour-sugar") ? $("pour-sugar").value : "0",
      detailsOpen: PERSISTED_DETAILS_IDS.reduce(function (acc, id) {
        const el = $(id);
        if (el) acc[id] = Boolean(el.open);
        return acc;
      }, {})
    };
  }

  function saveWorkspaceSnapshotNow() {
    if (!persistReady || !hasBrowserPersistence()) return;
    if (persistDebounceTimer !== null) {
      clearTimeout(persistDebounceTimer);
      persistDebounceTimer = null;
    }
    persistDirty = false;
    const snap = buildWorkspaceSnapshot();
    if (hasSessionStorage()) {
      try {
        sessionStorage.setItem(TAB_SESSION_STORAGE_KEY, snap.serverBootId || "active");
      } catch (_e) {
        // Ignore sessionStorage restrictions
      }
    }
    if (hasLocalStorage()) {
      try {
        localStorage.setItem(WORKSPACE_STORAGE_KEY, JSON.stringify(snap));
      } catch (_quotaErr) {
        try {
          localStorage.setItem(WORKSPACE_STORAGE_KEY, JSON.stringify(compactSnapshotForLocalStorage(snap)));
        } catch (_e2) {
          // IndexedDB still stores the full workspace snapshot
        }
      }
    }
    if (hasIndexedDb()) {
      writeIdbSnapshot(snap);
    }
  }

  function flushWorkspaceSnapshotOnUnload() {
    if (!persistReady || !persistDirty) return;
    saveWorkspaceSnapshotNow();
  }

  function scheduleWorkspaceSave() {
    if (!persistReady || !hasBrowserPersistence()) return;
    persistDirty = true;
    if (persistDebounceTimer !== null) {
      clearTimeout(persistDebounceTimer);
    }
    persistDebounceTimer = setTimeout(function () {
      persistDebounceTimer = null;
      saveWorkspaceSnapshotNow();
    }, 180);
  }

  function clearWorkspaceSnapshot() {
    if (persistDebounceTimer !== null) {
      clearTimeout(persistDebounceTimer);
      persistDebounceTimer = null;
    }
    persistDirty = false;
    bumpResetEpoch();
    persistSeq = 0;
    if (hasSessionStorage()) {
      try {
        if (typeof sessionStorage.removeItem === "function") {
          sessionStorage.removeItem(TAB_SESSION_STORAGE_KEY);
        } else {
          sessionStorage.setItem(TAB_SESSION_STORAGE_KEY, "");
        }
      } catch (_e) {
        // Ignore sessionStorage restrictions
      }
    }
    if (hasLocalStorage()) {
      try {
        if (typeof localStorage.removeItem === "function") {
          localStorage.removeItem(WORKSPACE_STORAGE_KEY);
        } else {
          localStorage.setItem(WORKSPACE_STORAGE_KEY, "");
        }
      } catch (_e) {
        // Ignore storage restrictions
      }
    }
    if (hasIndexedDb()) {
      deleteIdbSnapshot();
    }
  }

  function readLocalStorageSnapshot(expectedEpoch) {
    if (!hasLocalStorage()) return null;
    try {
      const raw = localStorage.getItem(WORKSPACE_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || parsed.version !== 1) return null;
      if (Number(parsed.epoch || 0) !== expectedEpoch) return null;
      return parsed;
    } catch (_e) {
      return null;
    }
  }

  async function restoreWorkspaceSnapshot() {
    if (!hasBrowserPersistence()) {
      state.workspaceRestored = true;
      return false;
    }
    const expectedEpoch = readResetEpoch();
    const lsSnap = readLocalStorageSnapshot(expectedEpoch);
    let idbSnap = null;
    if (hasIndexedDb()) {
      const candidate = await readIdbSnapshot();
      if (candidate && typeof candidate === "object" && candidate.version === 1 && Number(candidate.epoch || 0) === expectedEpoch) {
        idbSnap = candidate;
      }
    }

    let snap = null;
    if (idbSnap && lsSnap) {
      const idbSeq = Number(idbSnap.seq) || 0;
      const lsSeq = Number(lsSnap.seq) || 0;
      snap = idbSeq >= lsSeq ? idbSnap : rehydrateCompactGroFromIdb(lsSnap, idbSnap);
    } else {
      snap = idbSnap || lsSnap;
    }

    if (!snap) {
      state.workspaceRestored = true;
      return false;
    }

    const curBootId = String((state.systemStatus && state.systemStatus.serverBootId) || "");
    if (curBootId && String(snap.serverBootId || "") !== curBootId) {
      clearWorkspaceSnapshot();
      state.workspaceRestored = true;
      return false;
    }
    if (hasSessionStorage()) {
      let tabSessionToken = "";
      try {
        tabSessionToken = String(sessionStorage.getItem(TAB_SESSION_STORAGE_KEY) || "");
      } catch (_e) {
        tabSessionToken = "";
      }
      const expectedToken = curBootId || "active";
      if (!tabSessionToken || tabSessionToken !== expectedToken) {
        clearWorkspaceSnapshot();
        state.workspaceRestored = true;
        return false;
      }
    }

    persistSeq = Math.max(persistSeq, Number(snap.seq) || 0);
    state.userCatalogUploaded = Boolean(snap.userCatalogUploaded);
    state.uploadedCatalogFilename = typeof snap.uploadedCatalogFilename === "string" ? snap.uploadedCatalogFilename : "";
    state.activeDatasetName = typeof snap.activeDatasetName === "string" ? snap.activeDatasetName : "";
    state.userPlateUploaded = Boolean(snap.userPlateUploaded);

    if (typeof snap.stage1CsvInput === "string" && $("stage1-csv-input")) {
      $("stage1-csv-input").value = snap.stage1CsvInput;
    }
    if (snap.s1MaxPenMw !== undefined && $("s1-max-pen-mw")) $("s1-max-pen-mw").value = String(snap.s1MaxPenMw);
    if (snap.s1MaxLogp !== undefined && $("s1-max-logp")) $("s1-max-logp").value = String(snap.s1MaxLogp);
    if (snap.s1MinHbonds !== undefined && $("s1-min-hbonds")) $("s1-min-hbonds").value = String(snap.s1MinHbonds);
    if (snap.s1MaxExtraMw !== undefined && $("s1-max-extra-mw")) $("s1-max-extra-mw").value = String(snap.s1MaxExtraMw);

    state.stage1RunId = Number.isFinite(Number(snap.stage1RunId)) ? Number(snap.stage1RunId) : 0;
    state.stage2RunId = Number.isFinite(Number(snap.stage2RunId)) ? Number(snap.stage2RunId) : (snap.stage2Result ? 1 : 0);
    state.stage1Signature = typeof snap.stage1Signature === "string" ? snap.stage1Signature : "";
    state.stage2Signature = typeof snap.stage2Signature === "string" ? snap.stage2Signature : "";
    state.stage3Signature = typeof snap.stage3Signature === "string" ? snap.stage3Signature : "";
    state.stage4Signature = typeof snap.stage4Signature === "string" ? snap.stage4Signature : "";
    state.stage2ForRunId = Number.isFinite(Number(snap.stage2ForRunId)) ? Number(snap.stage2ForRunId) : -1;
    state.stage3ForRunId = Number.isFinite(Number(snap.stage3ForRunId)) ? Number(snap.stage3ForRunId) : -1;
    state.stage3CocktailForRunId = Number.isFinite(Number(snap.stage3CocktailForRunId)) ? Number(snap.stage3CocktailForRunId) : -1;
    state.stage4ForRunId = Number.isFinite(Number(snap.stage4ForRunId)) ? Number(snap.stage4ForRunId) : -1;
    state.stage4ForStage2RunId = Number.isFinite(Number(snap.stage4ForStage2RunId))
      ? Number(snap.stage4ForStage2RunId)
      : (snap.stage2Result ? state.stage2RunId : 0);
    state.stage1ExecutedBounds = (snap.stage1ExecutedBounds && typeof snap.stage1ExecutedBounds === "object")
      ? snap.stage1ExecutedBounds
      : null;
    if (snap.activeDrawerView === "engine" || snap.activeDrawerView === "live") {
      state.activeDrawerView = snap.activeDrawerView;
    }

    if (snap.stage1Result && typeof snap.stage1Result === "object") {
      state.stage1Result = snap.stage1Result;
      if (!state.activeDatasetName) {
        state.activeDatasetName = resolveCurrentStage1DatasetName();
      }
      state.committedStage1Inputs = captureStage1Fields();
      renderStage1Result(state.stage1Result);
      refreshSmilesDatalist();
      syncCustomPourSoluteOptions();
      syncCocktailSoluteOptions();
    }

    state.orcaFiles = Array.isArray(snap.orcaFiles) ? snap.orcaFiles : [];
    renderOrcaFileTable();
    state.stage2UsedOrca = Boolean(snap.stage2UsedOrca || snap.stage2RunOrca);
    state.hasCompletedAllFourOnce = Boolean(snap.hasCompletedAllFourOnce);
    state.activeOrcaJobId = Number.isFinite(Number(snap.activeOrcaJobId)) ? Number(snap.activeOrcaJobId) : 0;
    state.consumedOrcaJobId = Number.isFinite(Number(snap.consumedOrcaJobId)) ? Number(snap.consumedOrcaJobId) : 0;

    if (snap.stage2Result && typeof snap.stage2Result === "object") {
      state.stage2Result = snap.stage2Result;
      state.stage2InspectAll = Boolean(snap.stage2InspectAll);
      renderStage2Result(state.stage2Result);
      if (snap.stage2CompoundSelect !== undefined && snap.stage2CompoundSelect !== "" && $("stage2-compound-select")) {
        $("stage2-compound-select").value = String(snap.stage2CompoundSelect);
      }
      drawSigmaCanvas();
    }

    if (snap.viewer3dAutoSpin !== undefined) {
      state.viewer3d.autoSpin = Boolean(snap.viewer3dAutoSpin);
      if ($("s3-autospin")) $("s3-autospin").checked = state.viewer3d.autoSpin;
    }
    if (snap.viewer3dShowHbonds !== undefined) {
      state.viewer3d.showHbonds = Boolean(snap.viewer3dShowHbonds);
      if ($("s3-show-hbonds")) $("s3-show-hbonds").checked = state.viewer3d.showHbonds;
    }

    syncCocktailSoluteOptions();
    if (snap.s3CocktailPreset && $("s3-cocktail-preset")) $("s3-cocktail-preset").value = String(snap.s3CocktailPreset);
    if (snap.s3CkCpaSelect) populateSoluteSelect("s3-ck-cpa-select", buildCustomPourPalettes().cpa, String(snap.s3CkCpaSelect));
    if (snap.s3CkAmideSelect) populateSoluteSelect("s3-ck-amide-select", buildCustomPourPalettes().amide, String(snap.s3CkAmideSelect));
    if (snap.s3CkSugarSelect) populateSoluteSelect("s3-ck-sugar-select", buildCustomPourPalettes().sugar, String(snap.s3CkSugarSelect));
    if (snap.s3CkCpaPct !== undefined && $("s3-ck-cpa-pct")) $("s3-ck-cpa-pct").value = String(snap.s3CkCpaPct);
    if (snap.s3CkAmidePct !== undefined && $("s3-ck-amide-pct")) $("s3-ck-amide-pct").value = String(snap.s3CkAmidePct);
    if (snap.s3CkSugarPct !== undefined && $("s3-ck-sugar-pct")) $("s3-ck-sugar-pct").value = String(snap.s3CkSugarPct);
    state.s3CocktailExtraSolutes = Array.isArray(snap.s3CocktailExtraSolutes) ? snap.s3CocktailExtraSolutes.slice() : [];
    syncCocktailWaterLabel();

    if (snap.stage3Result && typeof snap.stage3Result === "object") {
      state.stage3Result = snap.stage3Result;
      renderStage3Result(state.stage3Result);
      if (snap.stage3CompoundSelect !== undefined && snap.stage3CompoundSelect !== "" && $("stage3-compound-select")) {
        $("stage3-compound-select").value = String(snap.stage3CompoundSelect);
      }
    }
    if (snap.stage3CocktailResult && typeof snap.stage3CocktailResult === "object") {
      state.stage3CocktailResult = snap.stage3CocktailResult;
      renderCocktailResult(state.stage3CocktailResult, { skipViewSwitch: true });
    }
    state.stage3ViewMode = snap.stage3ViewMode === "cocktail" && state.stage3CocktailResult ? "cocktail" : "single";
    if (isNum(snap.viewer3dShellRadius)) {
      state.viewer3d.shellRadius = Number(snap.viewer3dShellRadius);
      if ($("s3-shell-radius")) $("s3-shell-radius").value = String(state.viewer3d.shellRadius);
      if ($("s3-shell-radius-val")) $("s3-shell-radius-val").textContent = state.viewer3d.shellRadius.toFixed(1) + " A";
    }
    setStage3InspectorTab(snap.stage3InspectorTab || "log");
    if (state.stage3Result || state.stage3CocktailResult) {
      syncSelectedStage3Details({ preserveShellRadius: true });
    }

    state.stage4Mode = snap.stage4Mode === "upload" ? "upload" : "literature";
    document.querySelectorAll("[data-s4-mode]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-s4-mode") === state.stage4Mode);
    });
    if ($("s4-upload-box")) $("s4-upload-box").hidden = state.stage4Mode !== "upload";
    if ($("s4-mode-caption")) {
      $("s4-mode-caption").textContent = state.stage4Mode === "upload"
        ? "Upload measured 96-well outcomes (glass, haze, ice, empty) to re-fit the ensemble and rank the next experimental plate."
        : "Pre-lab mode calibrates binary wt% glass thresholds on 23 records derived from Hopkins et al. 2012 Tables 1-2 (18 tabulated values plus 5 ice labels inferred from them) and synthesizes 96 candidate mixtures from your Stage 1 solutes.";
    }
    if (typeof snap.s4PlateCsvInput === "string" && $("s4-plate-csv-input")) {
      $("s4-plate-csv-input").value = snap.s4PlateCsvInput;
    }
    if (snap.s4Beta !== undefined && $("s4-beta")) {
      $("s4-beta").value = String(snap.s4Beta);
      if ($("s4-beta-val")) $("s4-beta-val").textContent = parseFloat(String(snap.s4Beta)).toFixed(1);
    }
    if (snap.s4ViabilityFloor !== undefined && $("s4-viability-floor")) {
      $("s4-viability-floor").value = String(snap.s4ViabilityFloor);
      if ($("s4-viability-val")) $("s4-viability-val").textContent = String(snap.s4ViabilityFloor) + "%";
    }
    if (snap.selectedWellId) state.selectedWellId = String(snap.selectedWellId);
    state.s4CustomConsoleLog = typeof snap.s4CustomConsoleLog === "string" ? snap.s4CustomConsoleLog : "";

    const pCpa = parseFloat(String(snap.pourCpa || "0")) || 0;
    const pCpa2 = parseFloat(String(snap.pourCpa2 || "0")) || 0;
    const pAm = parseFloat(String(snap.pourAmide || "0")) || 0;
    const pSug = parseFloat(String(snap.pourSugar || "0")) || 0;

    if (snap.stage4Result && typeof snap.stage4Result === "object") {
      state.stage4Result = snap.stage4Result;
      state.plateAnim.filledCol = 12;
      state.plateAnim.tempC = -140;
      renderStage4Result(state.stage4Result, { noAnimate: true });
      if (snap.plateMetric) setPlateMetric(String(snap.plateMetric));
      if (snap.activeVesselWell && snap.activeVesselWell.well_id === "CUSTOM") {
        pourWellIntoVessel(snap.activeVesselWell, false);
      } else if (snap.customPourDirty) {
        if (snap.pourCpaSelect) populateSoluteSelect("pour-cpa-select", buildCustomPourPalettes().cpa, String(snap.pourCpaSelect));
        if (snap.pourCpa2Select) populateSoluteSelect("pour-cpa2-select", buildCoCpaOptions(), String(snap.pourCpa2Select));
        if (snap.pourAmideSelect) populateSoluteSelect("pour-amide-select", buildCustomPourPalettes().amide, String(snap.pourAmideSelect));
        if (snap.pourSugarSelect) populateSoluteSelect("pour-sugar-select", buildCustomPourPalettes().sugar, String(snap.pourSugarSelect));
        if ($("pour-cpa")) $("pour-cpa").value = String(pCpa);
        if ($("pour-cpa2")) $("pour-cpa2").value = String(pCpa2);
        if ($("pour-amide")) $("pour-amide").value = String(pAm);
        if ($("pour-sugar")) $("pour-sugar").value = String(pSug);
        handleCustomPourSliders("", { fromRestore: true });
      }
    } else {
      syncCustomPourSoluteOptions();
      if (snap.pourCpaSelect) populateSoluteSelect("pour-cpa-select", buildCustomPourPalettes().cpa, String(snap.pourCpaSelect));
      if (snap.pourCpa2Select) populateSoluteSelect("pour-cpa2-select", buildCoCpaOptions(), String(snap.pourCpa2Select));
      if (snap.pourAmideSelect) populateSoluteSelect("pour-amide-select", buildCustomPourPalettes().amide, String(snap.pourAmideSelect));
      if (snap.pourSugarSelect) populateSoluteSelect("pour-sugar-select", buildCustomPourPalettes().sugar, String(snap.pourSugarSelect));
      if (snap.activeVesselWell && snap.activeVesselWell.well_id === "CUSTOM") {
        pourWellIntoVessel(snap.activeVesselWell, false);
      } else if (snap.customPourDirty || pCpa > 0 || pCpa2 > 0 || pAm > 0 || pSug > 0) {
        if ($("pour-cpa")) $("pour-cpa").value = String(pCpa);
        if ($("pour-cpa2")) $("pour-cpa2").value = String(pCpa2);
        if ($("pour-amide")) $("pour-amide").value = String(pAm);
        if ($("pour-sugar")) $("pour-sugar").value = String(pSug);
        handleCustomPourSliders("", { fromRestore: true });
      }
      if (state.s4CustomConsoleLog) {
        setStageConsoleOutput("s4-console-pre", "s4-log-badge", "s4-copy-feedback", state.s4CustomConsoleLog, state.s4CustomConsoleLog);
      }
    }

    if (snap.detailsOpen && typeof snap.detailsOpen === "object") {
      PERSISTED_DETAILS_IDS.forEach(function (id) {
        if (Object.prototype.hasOwnProperty.call(snap.detailsOpen, id) && $(id)) {
          $(id).open = Boolean(snap.detailsOpen[id]);
        }
      });
    }

    updateStageTabProgress();
    const validTabs = ["stage1", "stage2", "stage3", "stage4"];
    const targetTab = validTabs.indexOf(snap.activeTab) !== -1 ? snap.activeTab : "stage1";
    switchTab(targetTab);
    state.workspaceRestored = true;
    return true;
  }

  function copyCommandText(cmd, feedbackId) {
    if (!cmd) return;
    const fb = feedbackId ? $(feedbackId) : null;
    if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      Promise.resolve(navigator.clipboard.writeText(cmd)).then(
        function () {
          if (fb) fb.textContent = "Copied command to clipboard. Paste it into your terminal.";
        },
        function () {
          if (fb) fb.textContent = "Select and copy the command shown above.";
        }
      );
    } else if (fb) {
      fb.textContent = "Select and copy the command shown above.";
    }
  }

  function renderCmdBoxHtml(osTag, cmdText, allowCopy) {
    const copyBtn = allowCopy
      ? '<button type="button" class="btn btn-outline btn-xs btn-copy-cmd" data-copy-cmd="' + esc(cmdText) + '">Copy</button>'
      : "";
    return (
      '<div class="cmd-box">' +
        "<span><strong>" + esc(osTag) + ":</strong> <code>" + esc(cmdText) + "</code></span>" +
        copyBtn +
      "</div>"
    );
  }

  function renderOsCommandBoxes(item, allowCopy) {
    const macCmd = String((item && (item.install_mac || item.install_hint)) || "uv sync --inexact").trim();
    const linuxCmd = String((item && item.install_linux) || macCmd).trim();
    const winCmd = String((item && item.install_windows) || macCmd).trim();
    if (linuxCmd && linuxCmd !== macCmd) {
      return (
        renderCmdBoxHtml("macOS", macCmd, allowCopy) +
        renderCmdBoxHtml("Linux", linuxCmd, allowCopy) +
        renderCmdBoxHtml("Windows (PowerShell)", winCmd, allowCopy)
      );
    }
    return (
      renderCmdBoxHtml("macOS / Linux", macCmd, allowCopy) +
      renderCmdBoxHtml("Windows (PowerShell)", winCmd, allowCopy)
    );
  }

  let modalPollTimer = null;

  function isDiagnosticModalOpen() {
    const pf = $("preflight-modal");
    const eng = $("engine-modal");
    return Boolean((pf && !pf.hidden) || (eng && !eng.hidden));
  }

  function scheduleModalAutoRefresh() {
    if (modalPollTimer !== null) {
      clearTimeout(modalPollTimer);
      modalPollTimer = null;
    }
    if (!isDiagnosticModalOpen()) return;
    modalPollTimer = setTimeout(async function () {
      modalPollTimer = null;
      if (!isDiagnosticModalOpen()) return;
      if (!document.hidden && !state.pipelineBusy && !state.customMixBusy && !state.cocktailBusy) {
        await refreshSystemStatus({ fromFocus: true });
      }
      if (isDiagnosticModalOpen()) {
        scheduleModalAutoRefresh();
      }
    }, 2500);
  }

  async function diagnoseAfterUnexpectedError(fallbackMsg) {
    try {
      const resp = await fetch("/api/system/diagnose", { method: "GET", credentials: "same-origin" });
      if (!resp.ok) return;
      const diag = await resp.json();
      const hasMissing =
        diag.ready_to_work === false ||
        (Array.isArray(diag.missing_required) && diag.missing_required.length > 0) ||
        (Array.isArray(diag.deleted_optional) && diag.deleted_optional.length > 0);
      if (hasMissing) {
        presentPreflightModal(diag, { fromError: true, fallbackMessage: fallbackMsg });
      }
    } catch (_e) {
      // Server unreachable; banner already informs user
    }
  }

  async function apiFetch(url, options) {
    const opts = Object.assign({ method: "GET", headers: {} }, options || {});
    opts.credentials = "same-origin";
    const headers = Object.assign({}, opts.headers);

    if (opts.body && typeof opts.body === "object" && (typeof FormData === "undefined" || !(opts.body instanceof FormData))) {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    opts.headers = headers;

    const resp = await fetch(url, opts);
    let data = {};
    const ctype = resp.headers.get("content-type") || "";
    if (ctype.includes("application/json")) {
      try {
        data = await resp.json();
      } catch (_e) {
        data = {};
      }
    }

    if (!resp.ok) {
      const detailCode = typeof data.detail === "string" ? data.detail : (data.detail && data.detail.detail) || "";
      let errMsg = data.message || (typeof data.detail === "string" ? data.detail : "");
      if (!errMsg && Array.isArray(data.detail) && data.detail.length > 0) {
        errMsg = data.detail.map(function (d) { return d.msg || ""; }).join("; ");
      }
      if (!errMsg) errMsg = "Request failed (HTTP " + resp.status + ").";

      if (
        resp.status === 503 ||
        detailCode === "MISSING_DEPENDENCY" ||
        detailCode === "MISSING_REQUIRED_FILES"
      ) {
        presentPreflightModal(data, { fromError: true, fallbackMessage: errMsg });
      } else if (resp.status >= 500 && url.indexOf("/api/system/") === -1) {
        diagnoseAfterUnexpectedError(errMsg);
      }

      const err = new Error(errMsg);
      err.status = resp.status;
      err.detailCode = detailCode;
      err.payload = data;
      throw err;
    }

    return data;
  }

  function isQuietError(err) {
    return (
      err.status === 503 ||
      err.detailCode === "MISSING_DEPENDENCY" ||
      err.detailCode === "MISSING_REQUIRED_FILES"
    );
  }

  function setWorkspaceLocked(locked) {
    document.body.setAttribute("data-locked", locked ? "true" : "false");
    const verifyBtn = $("btn-verify-system");
    if (verifyBtn) {
      verifyBtn.textContent = locked ? "System check: action needed" : "System check";
    }
  }

  function normalizeDiagnosticItems(payload) {
    if (payload && Array.isArray(payload.missing_required) && payload.missing_required.length > 0) {
      return payload.missing_required;
    }
    const out = [];
    if (payload && Array.isArray(payload.deleted_files)) {
      payload.deleted_files.forEach(function (f) {
        out.push({
          kind: "file",
          name: f,
          status: "deleted_or_removed",
          reason: "Required workspace file '" + f + "' was deleted or removed.",
          install_mac: payload.install_mac || ("git checkout HEAD -- " + f),
          install_linux: payload.install_linux || payload.install_mac || ("git checkout HEAD -- " + f),
          install_windows: payload.install_windows || ("git checkout HEAD -- '" + f + "'")
        });
      });
    }
    if (payload && payload.missing_package) {
      out.push({
        kind: "package",
        name: payload.missing_package,
        status: "deleted_or_removed",
        reason: payload.message || ("Required Python package '" + payload.missing_package + "' is missing."),
        install_mac: payload.install_mac || "uv sync --inexact",
        install_linux: payload.install_linux || payload.install_mac || "uv sync --inexact",
        install_windows: payload.install_windows || "uv sync --inexact"
      });
    }
    return out;
  }

  function presentPreflightModal(payload, opts) {
    const options = opts || {};
    const reqItems = normalizeDiagnosticItems(payload);
    const optItems = (payload && Array.isArray(payload.deleted_optional)) ? payload.deleted_optional : [];
    const blocking = Boolean(
      (payload && payload.ready_to_work === false) ||
      reqItems.length > 0
    );

    state.preflight.readyToWork = !blocking;
    state.preflight.missingRequired = reqItems;
    state.preflight.deletedOptional = optItems;

    const titleEl = $("preflight-modal-title");
    const subEl = $("preflight-modal-subtitle");
    const closeBtn = $("btn-preflight-close");
    const alertBox = $("preflight-modal-alert");
    const alertText = $("preflight-modal-alert-text");
    const grid = $("preflight-items-grid");
    const fb = $("preflight-copy-feedback");
    if (fb) fb.textContent = "";

    if (blocking) {
      writeStoredPreflightOk(false);
      setWorkspaceLocked(true);
      if (closeBtn) closeBtn.hidden = true;
      if (titleEl) titleEl.textContent = "Required files or packages missing";
      if (subEl) {
        subEl.textContent =
          "One or more required workspace files or scientific Python packages were deleted or are not installed. Paste the command below into your terminal, then click Re-check system now.";
      }
      const alertMsg =
        (payload && (payload.message || payload.summary_message)) ||
        options.fallbackMessage ||
        "Required files were deleted or removed. Restore them with the command below.";
      setDismissibleBox(alertBox, alertText, alertMsg, "modal-alert", false);
    } else if (optItems.length > 0) {
      setWorkspaceLocked(false);
      if (closeBtn) closeBtn.hidden = false;
      if (titleEl) titleEl.textContent = "Solvation or MD engine files removed";
      if (subEl) {
        subEl.textContent =
          "Previously detected external profile or binary files were deleted or removed. Paste the command below in your terminal to download them again.";
      }
      const optMsg =
        (payload && (payload.message || payload.summary_message)) ||
        "External solvation or MD files were deleted or removed. Paste the command below in your terminal to restore them.";
      setDismissibleBox(alertBox, alertText, optMsg, "modal-alert", false);
    } else {
      writeStoredPreflightOk(true);
      setWorkspaceLocked(false);
      if (closeBtn) closeBtn.hidden = false;
      if (titleEl) titleEl.textContent = "System check, runtime engines, and install guide";
      if (subEl) {
        subEl.textContent =
          "Required workspace files and packages are verified automatically, and live runtime engines with copy-paste setup commands are listed below.";
      }
      setDismissibleBox(
        alertBox,
        alertText,
        (payload && payload.summary_message) || "All required workspace files and scientific Python packages are present and ready.",
        "modal-alert",
        true
      );
    }

    const displayItems = reqItems.concat(optItems);
    if (grid) {
      if (displayItems.length === 0) {
        grid.className = "engine-guide-grid preflight-grid-single";
        grid.innerHTML =
          '<div class="engine-guide-card">' +
            '<div class="engine-card-top">' +
              "<strong>Core Python runtime and 6 reference datasets</strong>" +
              '<span class="prov-badge prov-cosmosac">Verified</span>' +
            "</div>" +
            '<p class="helper-note">RDKit, LightGBM, scikit-learn, SciPy, NumPy, pandas, Stage 1 to 4 Python modules, and all 6 reference dataset files are intact on disk.</p>' +
          "</div>";
      } else {
        grid.className = "engine-guide-grid" + (displayItems.length === 1 ? " preflight-grid-single" : "");
        grid.innerHTML = displayItems.map(function (item) {
          const isDeleted = item.status === "deleted_or_removed";
          const badgeHtml = isDeleted
            ? '<span class="prov-badge prov-alert">Deleted or removed</span>'
            : '<span class="prov-badge prov-alert">Install required</span>';
          return (
            '<div class="engine-guide-card is-highlighted">' +
              '<div class="engine-card-top">' +
                "<strong>" + esc(item.name || "Required component") + "</strong>" +
                badgeHtml +
              "</div>" +
              '<p class="helper-note">' + esc(item.reason || "Component is missing from disk.") + "</p>" +
              renderOsCommandBoxes(item, true) +
            "</div>"
          );
        }).join("");
      }
    }

    const pfEnginesGrid = $("preflight-engines-grid");
    if (pfEnginesGrid) {
      pfEnginesGrid.innerHTML = renderEngineGuideCardsHtml(options.focusEngine || "");
    }

    openModal("preflight-modal");
    scheduleModalAutoRefresh();
  }

  /* Runtime engines modal and live detection badges */
  const DEFAULT_ENGINE_CARDS = [
    {
      key: "rdkit",
      title: "RDKit cheminformatics",
      required: true,
      role: "2D structure curation, SMARTS quarantine, ETKDGv3 3D conformers, and MMFF94 relaxation.",
      install_mac: "uv sync --inexact",
      install_linux: "uv sync --inexact",
      install_windows: "uv sync --inexact"
    },
    {
      key: "lightgbm",
      title: "LightGBM + scikit-learn",
      required: true,
      role: "Stage 4 formulation scoring ensemble and 5-fold out-of-fold validation.",
      install_mac: "uv sync --inexact",
      install_linux: "uv sync --inexact",
      install_windows: "uv sync --inexact"
    },
    {
      key: "cosmo_sac_vt2005",
      title: "COSMO-SAC + NIST VT-2005",
      required: false,
      role: "Pure-Python COSMO-SAC solver reading local NIST VT-2005 and UD sigma profiles in Stage 2.",
      install_mac: "mkdir -p \"$HOME/.vcw_local\" && rm -rf \"$HOME/.vcw_local/COSMOSAC\" && git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git \"$HOME/.vcw_local/COSMOSAC\" && git -C \"$HOME/.vcw_local/COSMOSAC\" sparse-checkout set profiles/VT2005 profiles/UD",
      install_linux: "mkdir -p \"$HOME/.vcw_local\" && rm -rf \"$HOME/.vcw_local/COSMOSAC\" && git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git \"$HOME/.vcw_local/COSMOSAC\" && git -C \"$HOME/.vcw_local/COSMOSAC\" sparse-checkout set profiles/VT2005 profiles/UD",
      install_windows: "New-Item -ItemType Directory -Force \"$HOME\\.vcw_local\" | Out-Null; if (Test-Path \"$HOME\\.vcw_local\\COSMOSAC\") { Remove-Item -Recurse -Force \"$HOME\\.vcw_local\\COSMOSAC\" }; git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/COSMOSAC.git \"$HOME\\.vcw_local\\COSMOSAC\"; git -C \"$HOME\\.vcw_local\\COSMOSAC\" sparse-checkout set profiles/VT2005 profiles/UD"
    },
    {
      key: "opencosmors",
      title: "openCOSMO-RS (openCOSMORS24a)",
      required: false,
      role: "Continuum solvation solver plus TU Hamburg ORCA .orcacosmo solvent and solute reference profiles.",
      install_mac: "uv sync --extra cosmors --inexact && mkdir -p \"$HOME/.vcw_local\" && rm -rf \"$HOME/.vcw_local/openCOSMO-RS_py\" && git clone --depth 1 --filter=blob:none --sparse https://github.com/TUHH-TVT/openCOSMO-RS_py.git \"$HOME/.vcw_local/openCOSMO-RS_py\" && git -C \"$HOME/.vcw_local/openCOSMO-RS_py\" sparse-checkout set tests/COSMO_ORCA",
      install_linux: "uv sync --extra cosmors --inexact && mkdir -p \"$HOME/.vcw_local\" && rm -rf \"$HOME/.vcw_local/openCOSMO-RS_py\" && git clone --depth 1 --filter=blob:none --sparse https://github.com/TUHH-TVT/openCOSMO-RS_py.git \"$HOME/.vcw_local/openCOSMO-RS_py\" && git -C \"$HOME/.vcw_local/openCOSMO-RS_py\" sparse-checkout set tests/COSMO_ORCA",
      install_windows: "uv sync --extra cosmors --inexact; New-Item -ItemType Directory -Force \"$HOME\\.vcw_local\" | Out-Null; if (Test-Path \"$HOME\\.vcw_local\\openCOSMO-RS_py\") { Remove-Item -Recurse -Force \"$HOME\\.vcw_local\\openCOSMO-RS_py\" }; git clone --depth 1 --filter=blob:none --sparse https://github.com/TUHH-TVT/openCOSMO-RS_py.git \"$HOME\\.vcw_local\\openCOSMO-RS_py\"; git -C \"$HOME\\.vcw_local\\openCOSMO-RS_py\" sparse-checkout set tests/COSMO_ORCA"
    },
    {
      key: "gromacs",
      title: "GROMACS (gmx solvate / grompp)",
      required: false,
      role: "Explicit 4-site TIP4P/Ice box packing in Stage 3 paired with automated ligand .itp/.top exports.",
      install_mac: "brew install gromacs",
      install_linux: "sudo apt-get update && sudo apt-get install -y gromacs",
      install_windows: "wsl --install -d Ubuntu   # then run this workspace inside Ubuntu and install GROMACS with: sudo apt-get update && sudo apt-get install -y gromacs"
    },
    {
      key: "orca",
      title: "ORCA 6 quantum chemistry",
      required: false,
      role: "Stage 2 exports ready-to-run ORCA 6 .inp decks built in; local binary execution is optional.",
      install_mac: "Optional: Stage 2 exports .inp decks built in (or add local orca binary from https://orcaforum.kofo.mpg.de to PATH)",
      install_linux: "Optional: Stage 2 exports .inp decks built in (or add local orca binary from https://orcaforum.kofo.mpg.de to PATH)",
      install_windows: "Optional: Stage 2 exports .inp decks built in (or add local orca.exe from https://orcaforum.kofo.mpg.de to PATH)",
      isNoteOnly: true
    }
  ];

  function renderEngineGuideCardsHtml(focusKey) {
    return DEFAULT_ENGINE_CARDS.map(function (card) {
      const srv = (state.enginesDetail && state.enginesDetail[card.key]) || {};
      const req = srv.required !== undefined ? Boolean(srv.required) : card.required;
      let avail = srv.available !== undefined ? Boolean(srv.available) : false;
      if (card.key === "rdkit") avail = state.systemStatus.rdkitAvailable;
      if (card.key === "lightgbm") avail = state.systemStatus.lightgbmAvailable;
      if (card.key === "cosmo_sac_vt2005") avail = state.systemStatus.vt2005Available;
      if (card.key === "opencosmors") avail = state.systemStatus.opencosmorsAvailable && state.systemStatus.waterOrcacosmoAvailable;
      if (card.key === "gromacs") avail = state.systemStatus.gmxAvailable;
      if (card.key === "orca") avail = state.systemStatus.orcaAvailable;

      let statusBadge = "";
      if (card.key === "orca" && !avail) {
        statusBadge = '<span class="prov-badge prov-orca">.inp deck export ready</span>';
      } else if (card.key === "opencosmors" && state.systemStatus.opencosmorsAvailable && !state.systemStatus.waterOrcacosmoAvailable) {
        statusBadge = '<span class="prov-badge prov-lit">Solver ready (add .orcacosmo)</span>';
      } else if (avail) {
        statusBadge = '<span class="prov-badge prov-cosmosac">Detected</span>';
      } else if (req) {
        statusBadge = '<span class="prov-badge prov-alert">Install required</span>';
      } else {
        statusBadge = '<span class="prov-badge prov-lit">Optional</span>';
      }

      const tierTag = req ? "Auto-detected (required)" : "Auto-detected (optional)";
      const roleTxt = srv.role || card.role;
      const macCmd = (srv.install_mac || srv.install_hint || card.install_mac).trim();
      const linuxCmd = (srv.install_linux || card.install_linux || macCmd).trim();
      const winCmd = (srv.install_windows || card.install_windows).trim();
      const canCopy = !card.isNoteOnly && macCmd.indexOf("Optional:") !== 0;
      const highlight = focusKey && String(focusKey).toLowerCase().indexOf(card.key.split("_")[0]) !== -1
        ? " is-highlighted"
        : "";

      return (
        '<div class="engine-guide-card' + highlight + '" data-engine-card="' + esc(card.key) + '">' +
          '<div class="engine-card-top">' +
            "<strong>" + esc(card.title) + "</strong> " +
            statusBadge +
          "</div>" +
          '<div class="muted-meta">' + esc(tierTag) + "</div>" +
          '<p class="helper-note">' + esc(roleTxt) + "</p>" +
          renderOsCommandBoxes({ install_mac: macCmd, install_linux: linuxCmd, install_windows: winCmd }, canCopy) +
        "</div>"
      );
    }).join("");
  }

  function focusEngineCardInPreflight(focusKey) {
    const pfGrid = $("preflight-engines-grid");
    if (!pfGrid) return;
    pfGrid.innerHTML = renderEngineGuideCardsHtml(focusKey || "");
    if (!focusKey || typeof pfGrid.querySelector !== "function") return;
    const cardEl = pfGrid.querySelector(".engine-guide-card.is-highlighted");
    if (cardEl && typeof cardEl.scrollIntoView === "function") {
      try {
        cardEl.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "nearest" });
      } catch (_e) {
        cardEl.scrollIntoView(true);
      }
    }
  }

  function openEngineModal(focusKey, depErrorPayload) {
    const alertBox = $("engine-modal-alert");
    const alertText = $("engine-modal-alert-text");
    const fb = $("engine-copy-feedback");
    if (fb) fb.textContent = "";

    if (depErrorPayload && (depErrorPayload.message || depErrorPayload.missing_package)) {
      setDismissibleBox(
        alertBox,
        alertText,
        depErrorPayload.message || ("Required package '" + depErrorPayload.missing_package + "' is missing."),
        "modal-alert",
        false
      );
    } else {
      setDismissibleBox(alertBox, alertText, "", "modal-alert", false);
    }

    const grid = $("engine-guide-grid");
    if (grid) {
      grid.innerHTML = renderEngineGuideCardsHtml(focusKey);
    }
    openModal("engine-modal");
    scheduleModalAutoRefresh();
  }

  function setEngineBadge(id, text, stateClass) {
    const el = $(id);
    if (!el) return;
    el.textContent = text;
    el.className = "engine-badge " + stateClass;
  }

  function engineFlag(data, flatKeys, engineKey) {
    const flat = pick(data, flatKeys);
    if (flat !== null) return Boolean(flat);
    const eng = data && data.engines ? data.engines[engineKey] : null;
    if (eng && typeof eng === "object") return Boolean(eng.available);
    return Boolean(eng);
  }

  async function refreshSystemStatus(opts) {
    const options = opts || {};
    try {
      const data = await apiFetch("/api/system/status");
      const rdkitOk = engineFlag(data, ["rdkit_available"], "rdkit");
      const lgbmOk = engineFlag(data, ["lightgbm_available"], "lightgbm");
      const vtOk = engineFlag(data, ["vt2005_available"], "cosmo_sac_vt2005");
      const cosmoOk = engineFlag(data, ["opencosmors_available"], "opencosmors");
      const waterOrcaOk = Boolean(
        data.water_orcacosmo_available ??
        (data.engines && data.engines.opencosmors && data.engines.opencosmors.water_orcacosmo_available)
      );
      const gmxOk = engineFlag(data, ["gromacs_available", "gmx_available"], "gromacs");
      const orcaOk = engineFlag(data, ["orca_available"], "orca");
      const orcaMode = data.orca_mode || (data.engines && data.engines.orca && data.engines.orca.mode) || (orcaOk ? "binary_ready" : "inp_deck_export");
      const osLabel = data.os_label || "Host";

      state.enginesDetail = data.engines || {};
      state.systemStatus = {
        serverBootId: String(data.server_boot_id || ""),
        isLocalhost: Boolean(data.is_localhost),
        rdkitAvailable: rdkitOk,
        lightgbmAvailable: lgbmOk,
        vt2005Available: vtOk,
        gmxAvailable: gmxOk,
        opencosmorsAvailable: cosmoOk,
        waterOrcacosmoAvailable: waterOrcaOk,
        orcaAvailable: orcaOk,
        orcaMode: orcaMode,
        osLabel: osLabel
      };

      setEngineBadge("badge-rdkit", rdkitOk ? "RDKit: detected" : "RDKit: missing", rdkitOk ? "is-ready" : "is-missing");
      setEngineBadge("badge-lightgbm", lgbmOk ? "LightGBM: detected" : "LightGBM: missing", lgbmOk ? "is-ready" : "is-missing");
      setEngineBadge("badge-vt2005", vtOk ? "COSMO-SAC: detected" : "COSMO-SAC: optional", vtOk ? "is-ready" : "is-optional");
      setEngineBadge(
        "badge-opencosmors",
        cosmoOk ? (waterOrcaOk ? "openCOSMO-RS: profiles ready" : "openCOSMO-RS: detected") : "openCOSMO-RS: optional",
        cosmoOk ? "is-ready" : "is-optional"
      );
      setEngineBadge("badge-gromacs", gmxOk ? "GROMACS: detected" : "GROMACS: optional", gmxOk ? "is-ready" : "is-optional");
      setEngineBadge(
        "badge-orca",
        orcaOk || orcaMode === "binary_ready" ? "ORCA 6: detected" : "ORCA 6: .inp export",
        orcaOk || orcaMode === "binary_ready" ? "is-ready" : "is-export"
      );
      const osBadge = $("badge-os");
      osBadge.textContent = "OS: " + osLabel;
      osBadge.className = "engine-badge engine-os is-ready";

      const localGmxOk = Boolean(gmxOk && state.systemStatus.isLocalhost);
      $("s3-gmx-pill").textContent = localGmxOk
        ? "TIP4P/Ice: auto gmx solvate"
        : (gmxOk ? "TIP4P/Ice: pre-MD shell (local gmx only)" : "TIP4P/Ice: pre-MD shell (gmx optional)");
      if (data && data.orca_job && typeof data.orca_job === "object") {
        state.initialOrcaJob = data.orca_job;
      }
      syncStage2OrcaButton();
      $("btn-open-terminal").hidden = !state.systemStatus.isLocalhost;

      const preflight = data.preflight || null;
      const readyNow = preflight
        ? Boolean(preflight.ready_to_work)
        : Boolean(rdkitOk && lgbmOk);

      const wasBlocked = state.preflight.readyToWork === false;
      state.preflight = {
        readyToWork: readyNow,
        verified: preflight ? Boolean(preflight.verified) : readyNow,
        alreadyVerified: preflight ? Boolean(preflight.already_verified) : readStoredPreflightOk(),
        missingRequired: preflight && Array.isArray(preflight.missing_required) ? preflight.missing_required : [],
        deletedOptional: preflight && Array.isArray(preflight.deleted_optional) ? preflight.deleted_optional : []
      };

      if (!readyNow) {
        presentPreflightModal(
          preflight || {
            ready_to_work: false,
            missing_package: !rdkitOk ? "rdkit" : "lightgbm",
            message: "Required Python dependencies are missing. Run uv sync in your terminal."
          },
          { fromStartup: true }
        );
      } else {
        writeStoredPreflightOk(true);
        setWorkspaceLocked(false);
        const pfModal = $("preflight-modal");
        if (wasBlocked && pfModal && !pfModal.hidden) {
          closeModal("preflight-modal");
          showBanner("All required files and dependencies verified. Workspace ready.", "ok");
        } else if (options.openManualCheck) {
          presentPreflightModal(preflight || { ready_to_work: true }, { fromManual: true });
        }
        if ((options.fromFocus || options.fromRecheck || wasBlocked) && !state.demoData.vendorCatalogCsv) {
          await loadDemoDataBundle(false);
          if (!state.workspaceRestored) {
            await restoreWorkspaceSnapshot();
            persistReady = true;
          }
        }
      }

      const pfOpen = $("preflight-modal");
      if (pfOpen && !pfOpen.hidden && $("preflight-engines-grid")) {
        $("preflight-engines-grid").innerHTML = renderEngineGuideCardsHtml("");
      }
      const engModal = $("engine-modal");
      if (engModal && !engModal.hidden && (options.fromRecheck || options.fromFocus)) {
        openEngineModal("", null);
      }
      syncFixedHeaderOffset();
      return data;
    } catch (err) {
      if (err.status === undefined) {
        showBanner("Cannot reach the local workspace API. Run 'uv run vcw on' in virtual-cryoprotectant-workspace to start the local server.", "error");
      }
      return null;
    }
  }

  async function loadDemoDataBundle(showErrorOnFail) {
    try {
      const d = await apiFetch("/api/demo-data");
      state.demoData.vendorCatalogCsv = d.demo_vendor_catalog_csv || d.catalog_csv || "";
      state.demoData.pubchemBenchmarkCsv = d.pubchem_cryo_benchmark_csv || "";
      state.demoData.samplePlateCsv = d.sample_96well_upload_csv || d.sample_plate_csv || "";
      state.demoData.hopkinsCwrCsv = d.hopkins2012_cwr_benchmark_csv || "";
      state.demoData.literatureVitrificationCsv = d.literature_vitrification_csv || d.literature_csv || "";
      if (state.demoData.vendorCatalogCsv && !$("stage1-csv-input").value.trim()) {
        $("stage1-csv-input").value = state.demoData.vendorCatalogCsv;
      }
      if (!state.stage4Result && state.demoData.literatureVitrificationCsv) {
        renderCalibrationFromCsvText(state.demoData.literatureVitrificationCsv);
      }
      syncStageFlowButtons();
      return d;
    } catch (err) {
      if (showErrorOnFail && !isQuietError(err)) {
        showBanner(err.message, "error");
      }
      return null;
    }
  }

  /* Tabs and cross-stage progression */
  function scrollWorkspaceTop() {
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      try {
        window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
      } catch (_e) {
        window.scrollTo(0, 0);
      }
    }
  }

  function isStage1Ready() {
    const cands = stage1Candidates();
    return Boolean(
      cands &&
      cands.length > 0 &&
      state.stage1Signature &&
      state.stage1Signature === currentStage1Signature()
    );
  }

  function isStage2Ready() {
    const recs = getStage2Records();
    return Boolean(
      isStage1Ready() &&
      state.stage2Result &&
      recs.length > 0 &&
      state.stage2ForRunId === state.stage1RunId &&
      state.stage2Signature === currentStage2Signature()
    );
  }

  function isStage3Ready() {
    const recs = getStage3Records();
    return Boolean(
      isStage2Ready() &&
      state.stage3Result &&
      recs.length > 0 &&
      state.stage3ForRunId === state.stage1RunId &&
      state.stage3Signature === currentStage3Signature()
    );
  }

  function isStage1SignatureFresh() {
    return Boolean(
      state.stage1Result &&
      state.stage1Signature &&
      state.stage1Signature === currentStage1Signature()
    );
  }

  function currentStage4Signature() {
    const upCsv = state.stage4Mode === "upload" && $("s4-plate-csv-input")
      ? $("s4-plate-csv-input").value.trim()
      : "";
    return JSON.stringify([
      state.stage1RunId,
      state.stage2Result ? state.stage2RunId : 0,
      state.stage4Mode || "literature",
      upCsv,
      parseNumericField("s4-beta", 1.2, false),
      parseNumericField("s4-viability-floor", 70.0, false)
    ]);
  }

  function isStage4Ready() {
    const wells = state.stage4Result && Array.isArray(state.stage4Result.wells) ? state.stage4Result.wells : [];
    const s2LinkedOk = isStage2Ready() && state.stage4ForStage2RunId === state.stage2RunId;
    const s4SigOk = !state.stage4Signature || state.stage4Signature === currentStage4Signature();
    return Boolean(
      isStage3Ready() &&
      state.stage4Result &&
      wells.length > 0 &&
      state.stage4ForRunId === state.stage1RunId &&
      s2LinkedOk &&
      s4SigOk
    );
  }

  function requireStagePrerequisites(targetStageNum) {
    if (targetStageNum >= 2 && !isStage1Ready()) {
      if (!state.stage1Result) {
        notifyWorkflowBlock(
          "Complete Stage 1 first",
          "Please execute Stage 1 first before running Stage " + targetStageNum + "."
        );
      } else if ((stage1Candidates() || []).length === 0) {
        notifyWorkflowBlock(
          "No Stage 1 candidates",
          "Zero compounds passed Stage 1 curation bounds. Adjust Stage 1 bounds and execute Stage 1 first."
        );
      } else {
        notifyWorkflowBlock(
          "Execute Stage 1 first",
          "Stage 1 catalog or bounds were changed. Please execute Stage 1 first before running Stage " + targetStageNum + "."
        );
      }
      return false;
    }
    if (targetStageNum >= 3 && !isStage2Ready()) {
      if (state.stage2Result && state.stage2ForRunId === state.stage1RunId && state.stage2Signature !== currentStage2Signature()) {
        notifyWorkflowBlock(
          "Execute Stage 2 first",
          "Stage 2 .orcacosmo files were changed. Please execute Stage 2 solvation first before running Stage " + targetStageNum + "."
        );
      } else {
        notifyWorkflowBlock(
          "Complete Stage 2 first",
          "Please execute Stage 2 first before running Stage " + targetStageNum + "."
        );
      }
      return false;
    }
    if (targetStageNum >= 4 && !isStage3Ready()) {
      notifyWorkflowBlock(
        "Complete Stage 3 first",
        "Please execute Stage 3 first before running Stage 4."
      );
      return false;
    }
    return true;
  }

  function currentStage1Params() {
    const rawText = ($("stage1-csv-input") && $("stage1-csv-input").value.trim()) || "";
    const curCsv = normCsv(rawText);
    const demo1 = normCsv(state.demoData.vendorCatalogCsv);
    const demo2 = normCsv(state.demoData.pubchemBenchmarkCsv);
    let catalogLabel = "22-compound demo catalog";
    let catalogFile = "demo_vendor_catalog.csv";
    if (state.userCatalogUploaded || (curCsv && curCsv !== demo1 && curCsv !== demo2)) {
      catalogLabel = "custom catalog CSV";
      catalogFile = "";
    } else if (curCsv && demo2 && curCsv === demo2) {
      catalogLabel = "32-row PubChem benchmark";
      catalogFile = "pubchem_cryo_benchmark.csv";
    }
    return {
      catalogLabel: catalogLabel,
      catalogFile: catalogFile,
      csvText: rawText,
      maxPenMw: parseNumericField("s1-max-pen-mw", 180.0, false),
      maxLogp: parseNumericField("s1-max-logp", 0.5, false),
      minHbonds: parseNumericField("s1-min-hbonds", 1, true),
      maxExtraMw: parseNumericField("s1-max-extra-mw", 600.0, false)
    };
  }

  const SIGMA_MULTI_PALETTE = [
    "#2563eb",
    "#dc2626",
    "#7c3aed",
    "#d97706",
    "#059669",
    "#db2777",
    "#4f46e5",
    "#ea580c",
    "#0284c7",
    "#9333ea",
    "#65a30d",
    "#be123c",
    "#0891b2",
    "#b45309",
    "#1d4ed8",
    "#c026d3",
    "#15803d",
    "#b91c1c",
    "#4338ca",
    "#a16207",
    "#0369a1",
    "#6d28d9",
    "#be185d",
    "#374151"
  ];

  function getStage2ProfileEntries() {
    const recs = getStage2Records();
    const entries = [];
    for (let i = 0; i < recs.length; i++) {
      const r = recs[i];
      if (r && Array.isArray(r.sigma_profile) && r.sigma_profile.length > 0) {
        entries.push({
          rec: r,
          idx: i,
          color: SIGMA_MULTI_PALETTE[entries.length % SIGMA_MULTI_PALETTE.length]
        });
      }
    }
    return entries;
  }

  function canInspectAllStage2Profiles() {
    return Boolean(isStage2Ready() && getStage2ProfileEntries().length > 0);
  }

  function areAllFourStagesWorkedOn() {
    const allNow = Boolean(
      state.stage1Result &&
      (state.stage1RunId > 0 || (Array.isArray(state.stage1Result.candidates) && state.stage1Result.candidates.length > 0)) &&
      state.stage2Result &&
      getStage2Records().length > 0 &&
      state.stage3Result &&
      getStage3Records().length > 0 &&
      state.stage4Result &&
      Array.isArray(state.stage4Result.wells) &&
      state.stage4Result.wells.length > 0
    );
    if (allNow) {
      state.hasCompletedAllFourOnce = true;
    }
    return Boolean(allNow || state.hasCompletedAllFourOnce);
  }

  function applyPresetButtonStyle(btn, isActive, sizeCls) {
    if (!btn) return;
    btn.className = isActive
      ? ("btn btn-secondary is-active-preset " + sizeCls)
      : ("btn btn-outline " + sizeCls);
    btn.setAttribute("aria-pressed", isActive ? "true" : "false");
  }

  function syncStage1CatalogButtons() {
    const btnDemo = $("btn-load-demo-catalog");
    const btnPub = $("btn-load-pubchem-catalog");
    const cur = normCsv(($("stage1-csv-input") && $("stage1-csv-input").value) || "");
    const demo1 = normCsv(state.demoData.vendorCatalogCsv);
    const demo2 = normCsv(state.demoData.pubchemBenchmarkCsv);
    const isPubActive = !state.userCatalogUploaded && Boolean(cur && demo2 && cur === demo2);
    const isDemoActive = !state.userCatalogUploaded && !isPubActive && (!cur || Boolean(demo1 && cur === demo1));
    applyPresetButtonStyle(btnDemo, isDemoActive, "btn-sm");
    applyPresetButtonStyle(btnPub, isPubActive, "btn-sm");
  }

  function syncStage4PresetButtons() {
    const btnHop = $("btn-load-hopkins-plate");
    const btnSam = $("btn-load-sample-plate");
    const cur = normCsv(($("s4-plate-csv-input") && $("s4-plate-csv-input").value) || "");
    const hop = normCsv(state.demoData.hopkinsCwrCsv);
    const sam = normCsv(state.demoData.samplePlateCsv);
    const isHop = !state.userPlateUploaded && Boolean(cur && hop && cur === hop);
    const isSam = !state.userPlateUploaded && !isHop && Boolean(cur && sam && cur === sam);
    applyPresetButtonStyle(btnHop, isHop, "btn-xs");
    applyPresetButtonStyle(btnSam, isSam, "btn-xs");
  }

  function syncNewProjectButtons() {
    const s4Visible = areAllFourStagesWorkedOn();
    const s1Visible = Boolean(furthestDownstreamStageNum() >= 2 || s4Visible);
    const btnS1 = $("btn-new-project-stage1");
    if (btnS1) {
      btnS1.hidden = !s1Visible;
      btnS1.disabled = !s1Visible;
    }
    const btnS4 = $("btn-new-project-stage4");
    if (btnS4) {
      btnS4.hidden = !s4Visible;
      btnS4.disabled = !s4Visible;
    }
  }

  function pendingStage2OrcaRecords() {
    if (!isStage2Ready()) return [];
    const records = getStage2Records();
    return records.filter(function (r) {
      if (r && r.opencosmors && r.opencosmors.has_cpcm_profile === true) return false;
      const hasOcrs = isNum(lnGammaFor(r, "opencosmors", "298k")) && isNum(lnGammaFor(r, "opencosmors", "253k"));
      const qcLvl = r && r.opencosmors && r.opencosmors.qc_level ? String(r.opencosmors.qc_level).toUpperCase() : "";
      return !hasOcrs || qcLvl !== "CPCM";
    });
  }

  function hideStage2OrcaProgress() {
    const box = $("s2-orca-live-progress");
    if (box) box.hidden = true;
    const bar = $("s2-orca-live-bar");
    if (bar && bar.style) bar.style.width = "0%";
    const pct = $("s2-orca-live-pct");
    if (pct) pct.textContent = "0%";
    const head = $("s2-orca-live-headline");
    if (head) head.textContent = "ORCA 6 running in backend";
    const detail = $("s2-orca-live-detail");
    if (detail) detail.textContent = "";
    const fill = $("s2-orca-btn-fill");
    if (fill && fill.style) fill.style.width = "0%";
  }

  function syncStage2OrcaButton(busyOverride) {
    const btn = $("btn-stage2-run-orca");
    if (!btn) return;
    const canShow = Boolean(state.systemStatus.orcaAvailable && state.systemStatus.isLocalhost);
    btn.hidden = !canShow;
    if (!canShow) return;
    if (state.orcaBusy) return;

    const busy = busyOverride !== undefined
      ? Boolean(busyOverride)
      : isAnyStageBusy();
    const labelEl = $("s2-orca-btn-label");
    const fillEl = $("s2-orca-btn-fill");
    btn.classList.remove("is-running");
    if (fillEl && fillEl.style) fillEl.style.width = "0%";

    if (!isStage2Ready()) {
      btn.disabled = true;
      btn.title = "Run Execute Stage 2 solvation first to unlock local ORCA calculations.";
      if (labelEl) labelEl.textContent = "Run ORCA locally (slow)";
      return;
    }

    const records = getStage2Records();
    const pending = pendingStage2OrcaRecords();
    if (records.length > 0 && pending.length === 0) {
      btn.disabled = true;
      btn.title = "All Stage 1 candidates now have ORCA 6 CPCM openCOSMO-RS activity coefficients.";
      if (labelEl) labelEl.textContent = "ORCA 6 complete (" + records.length + "/" + records.length + ")";
      return;
    }

    btn.disabled = busy || records.length === 0;
    btn.title = "Run local ORCA 6 DFT (BP86/def2-TZVPD CPCM) with live progress to compute missing openCOSMO-RS profiles.";
    if (labelEl) labelEl.textContent = "Run ORCA locally (slow)";
  }

  function syncStageFlowButtons() {
    const busy = isAnyStageBusy();
    const b2 = $("btn-next-stage2");
    const b3 = $("btn-next-stage3");
    const b4 = $("btn-next-stage4");
    if (b2) b2.disabled = busy || !isStage1Ready();
    if (b3) b3.disabled = busy || !isStage2Ready();
    if (b4) b4.disabled = busy || !isStage3Ready();
    syncNewProjectButtons();

    const s2Entries = isStage2Ready() ? getStage2ProfileEntries() : [];
    const s2CanInspect = s2Entries.length > 0;
    const wasInspectAll = Boolean(state.stage2InspectAll);
    if (!s2CanInspect && state.stage2InspectAll) {
      state.stage2InspectAll = false;
    }
    const inspectAllBtn = $("btn-s2-inspect-all");
    if (inspectAllBtn) {
      const enabled = !busy && s2CanInspect;
      const active = Boolean(enabled && state.stage2InspectAll);
      inspectAllBtn.disabled = !enabled;
      inspectAllBtn.classList.toggle("is-active", active);
      inspectAllBtn.setAttribute("aria-pressed", active ? "true" : "false");
      if (active) {
        inspectAllBtn.textContent = "Single-compound view (" + s2Entries.length + " overlaid)";
      } else if (s2CanInspect) {
        inspectAllBtn.textContent = "Inspect all Stage 1 compounds (" + s2Entries.length + " with sigma profiles)";
      } else {
        inspectAllBtn.textContent = "Inspect all Stage 1 compounds";
      }
    }
    if (wasInspectAll && !state.stage2InspectAll) {
      const multiLegend = $("s2-multi-legend");
      if (multiLegend) multiLegend.hidden = true;
      const singleLegend = $("s2-single-legend");
      if (singleLegend) singleLegend.hidden = false;
      const singleSoluteItem = $("s2-legend-solute-item");
      if (singleSoluteItem) singleSoluteItem.hidden = false;
      if (state.activeTab === "stage2") drawSigmaCanvas();
    }

    const dlClean = $("btn-download-clean-csv");
    if (dlClean) {
      dlClean.disabled = busy || !isStage1Ready() || !(state.stage1Result && state.stage1Result.clean_csv);
    }
    const dlQuar = $("btn-download-quarantined-csv");
    if (dlQuar) {
      const quarRows = state.stage1Result && Array.isArray(state.stage1Result.quarantined) ? state.stage1Result.quarantined : [];
      dlQuar.disabled = busy || !isStage1SignatureFresh() || quarRows.length === 0 || !(state.stage1Result && state.stage1Result.quarantined_csv);
    }
    syncStage1CatalogButtons();
    syncStage4PresetButtons();
    syncStage2OrcaButton(busy);
    refreshOpenCodeDrawerLiveScript();
  }

  function updateStageTabProgress() {
    const s1Fresh = isStage1Ready();
    const s1Count = s1Fresh ? state.stage1Result.candidates.length : 0;
    const s2Fresh = isStage2Ready();
    const s2Recs = s2Fresh ? getStage2Records() : [];
    const s2Verified = s2Recs.filter(function (r) { return recordProvenance(r) !== "pending_external_qc"; }).length;
    const s3Fresh = isStage3Ready();
    const s3Count = s3Fresh ? getStage3Records().length : 0;
    const s4Fresh = isStage4Ready();
    const s4Count = s4Fresh && Array.isArray(state.stage4Result.wells) ? state.stage4Result.wells.length : 0;

    const specs = [
      ["tab-stage1", "step-label-stage1", s1Fresh && s1Count > 0, s1Fresh ? ("Stage 01 | " + s1Count + " kept") : "Stage 01"],
      ["tab-stage2", "step-label-stage2", s2Fresh && s2Recs.length > 0, s2Fresh ? ("Stage 02 | " + s2Verified + "/" + s2Recs.length + " profiles") : "Stage 02"],
      ["tab-stage3", "step-label-stage3", s3Fresh && s3Count > 0, s3Fresh ? ("Stage 03 | " + s3Count + " boxes") : "Stage 03"],
      ["tab-stage4", "step-label-stage4", s4Fresh && s4Count > 0, s4Fresh ? ("Stage 04 | " + s4Count + " wells") : "Stage 04"]
    ];
    specs.forEach(function (item) {
      const tabEl = $(item[0]);
      const lblEl = $(item[1]);
      if (tabEl) tabEl.classList.toggle("is-done", item[2]);
      if (lblEl) lblEl.textContent = item[3];
    });
    syncStageFlowButtons();
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    document.querySelectorAll(".stage-tab").forEach(function (btn) {
      const active = btn.getAttribute("data-tab") === tabId;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    ["stage1", "stage2", "stage3", "stage4"].forEach(function (id) {
      const panel = $("panel-" + id);
      panel.hidden = id !== tabId;
      panel.classList.toggle("is-active", id === tabId);
    });
    if (tabId === "stage2") {
      refreshSmilesDatalist();
      drawSigmaCanvas();
    } else if (tabId === "stage3") {
      syncCocktailSoluteOptions();
      ensureViewer3dLoop();
      drawViewer3dFrame();
    } else if (tabId === "stage4") {
      syncCustomPourSoluteOptions();
      renderPlateSvg();
    }
    syncStageFlowButtons();
    saveWorkspaceSnapshotNow();
  }

  function clearStage1ResultsDisplay() {
    state.stage1Result = null;
    state.stage1Signature = "";
    state.stage1ExecutedBounds = null;
    ["kpi-s1-total", "kpi-s1-retained", "kpi-s1-pen", "kpi-s1-extra", "kpi-s1-quar"].forEach(function (id) {
      if ($(id)) $(id).textContent = "0";
    });
    if ($("s1-retained-caption")) $("s1-retained-caption").textContent = "Run Stage 1 to inspect curated 2D molecular structures.";
    if ($("stage1-cards-grid")) {
      $("stage1-cards-grid").innerHTML =
        '<div class="empty-state-card">Click <strong>Execute Stage 1 filter</strong> to generate 2D RDKit depictions and dual-class assignments for the active catalog.</div>';
    }
    if ($("s1-quarantine-badge")) $("s1-quarantine-badge").textContent = "0 rows";
    if ($("stage1-quarantine-tbody")) {
      $("stage1-quarantine-tbody").innerHTML = '<tr><td colspan="4" class="empty-cell">No quarantined rows recorded yet.</td></tr>';
    }
    if ($("stage1-quarantine-details")) $("stage1-quarantine-details").open = false;
    if ($("btn-download-clean-csv")) $("btn-download-clean-csv").disabled = true;
    if ($("btn-download-quarantined-csv")) $("btn-download-quarantined-csv").disabled = true;
    if ($("stage1-console-details")) $("stage1-console-details").open = false;
    if ($("s1-log-badge")) $("s1-log-badge").textContent = "Waiting for Stage 1 run";
    if ($("s1-copy-feedback")) $("s1-copy-feedback").textContent = "";
    if ($("s1-console-pre")) {
      $("s1-console-pre").textContent =
        "Run Stage 1 above to inspect the RDKit catalog normalization, SMARTS and PAINS hazard screening, and physicochemical classification console output.";
    }
  }

  function clearStage2ResultsDisplay(preserveOrcaUploads) {
    state.stage2Result = null;
    state.stage2ForRunId = -1;
    state.stage2Signature = "";
    state.stage2UsedOrca = false;
    state.stage2InspectAll = false;
    state.sigmaHoverX = null;
    hideStage2OrcaProgress();
    if (!preserveOrcaUploads) {
      state.orcaFiles = [];
      if ($("s2-orca-file-input")) $("s2-orca-file-input").value = "";
      if ($("s2-orca-upload-details")) $("s2-orca-upload-details").open = false;
      renderOrcaFileTable();
    }
    if ($("stage2-compound-select")) {
      $("stage2-compound-select").innerHTML = '<option value="">Run Stage 2 to populate profiles</option>';
    }
    const cands = stage1Candidates();
    if ($("s2-candidate-source")) {
      if (cands && cands.length > 0 && isStage1Ready()) {
        const penCount = cands.filter(function (c) { return c.cryo_role === "penetrating_solute"; }).length;
        const extraCount = cands.filter(function (c) { return c.cryo_role === "extracellular_protectant"; }).length;
        $("s2-candidate-source").textContent =
          "Active Stage 1 input: " + cands.length + " curated compounds (" + penCount + " penetrating, " + extraCount + " extracellular).";
      } else {
        $("s2-candidate-source").textContent =
          "Uses the curated Stage 1 candidates. Execute Stage 1 first to unlock Stage 2 solvation.";
      }
    }
    if ($("s2-plot-provenance")) $("s2-plot-provenance").innerHTML = "";
    if ($("s2-multi-legend")) {
      $("s2-multi-legend").hidden = true;
      $("s2-multi-legend").innerHTML = "";
    }
    if ($("s2-single-legend")) $("s2-single-legend").hidden = false;
    if ($("s2-legend-solute-item")) $("s2-legend-solute-item").hidden = false;
    if ($("s2-legend-solute")) $("s2-legend-solute").textContent = "Selected candidate";
    if ($("stage2-table-body")) {
      $("stage2-table-body").innerHTML =
        '<tr><td colspan="10" class="empty-cell">Click <strong>Execute Stage 2 solvation</strong> to evaluate COSMO-RS screening charge profiles and aqueous activity coefficients.</td></tr>';
    }
    if ($("s2-ternary-badge")) $("s2-ternary-badge").textContent = "0 pairs";
    if ($("btn-download-ternary-csv")) $("btn-download-ternary-csv").disabled = true;
    if ($("stage2-ternary-tbody")) {
      $("stage2-ternary-tbody").innerHTML =
        '<tr><td colspan="8" class="empty-cell">Run Stage 2 on candidates containing both penetrating solutes and amides to evaluate ternary cocktail thermodynamics.</td></tr>';
    }
    if ($("stage2-console-details")) $("stage2-console-details").open = false;
    if ($("s2-log-badge")) $("s2-log-badge").textContent = "Waiting for Stage 2 run";
    if ($("s2-copy-feedback")) $("s2-copy-feedback").textContent = "";
    if ($("s2-console-pre")) {
      $("s2-console-pre").textContent =
        "Run Stage 2 above to inspect the Klamt surface-charge integration, binary COSMO-SAC and openCOSMO-RS ln(gamma), and 253.15 K ternary cocktail solvation console output.";
    }
    refreshSmilesDatalist();
    drawSigmaCanvas();
  }

  function clearStage3ResultsDisplay(resetControls) {
    state.stage3Result = null;
    state.stage3CocktailResult = null;
    if (resetControls) state.s3CocktailExtraSolutes = [];
    state.stage3ForRunId = -1;
    state.stage3CocktailForRunId = -1;
    state.stage3Signature = "";
    state.stage3ViewMode = "single";
    state.lastStage3SingleIdx = 0;
    if ($("stage3-compound-select")) {
      $("stage3-compound-select").innerHTML = '<option value="">Run Stage 3 to populate conformers</option>';
    }
    if ($("s3-viewer-title")) $("s3-viewer-title").textContent = "3D conformer and TIP4P/Ice hydration shell";
    if ($("s3-viewer-caption")) {
      $("s3-viewer-caption").textContent =
        "Drag to rotate, scroll to zoom. Dashed teal lines mark polar solute-water hydrogen-bond contacts under 2.9 A after GROMACS Steepest-Descent relaxation.";
    }
    if ($("s3-viewer-provenance")) $("s3-viewer-provenance").innerHTML = "";
    if ($("s3-hbond-count")) $("s3-hbond-count").textContent = "0 H-bonds < 2.9 A";
    if (resetControls) {
      state.viewer3d.rotX = -0.38;
      state.viewer3d.rotY = 0.62;
      state.viewer3d.zoom = 1.0;
      state.viewer3d.autoSpin = true;
      state.viewer3d.showHbonds = true;
      state.viewer3d.shellRadius = 4.2;
      if ($("s3-shell-radius")) $("s3-shell-radius").value = "4.2";
      if ($("s3-shell-radius-val")) $("s3-shell-radius-val").textContent = "4.2 A";
      if ($("s3-autospin")) $("s3-autospin").checked = true;
      if ($("s3-show-hbonds")) $("s3-show-hbonds").checked = true;
      if ($("s3-cocktail-preset")) $("s3-cocktail-preset").value = "trehalose_glass";
      applyCocktailPreset("trehalose_glass");
    }
    if ($("s3-selected-meta")) {
      $("s3-selected-meta").textContent =
        "Select any compound row below to inspect its viscosity, Gordon-Taylor Tg estimate, EM-snapshot solute-water real-space energy, and full terminal log.";
    }
    ["btn-download-gro", "btn-download-itp", "btn-download-top", "btn-download-mdp"].forEach(function (id) {
      if ($(id)) $(id).disabled = true;
    });
    ["s3-m-visc", "s3-m-tg", "s3-m-eint", "s3-m-density", "s3-m-ff", "s3-m-rg", "s3-m-src"].forEach(function (id) {
      if ($(id)) $(id).textContent = "-";
    });
    if ($("s3-m-box")) $("s3-m-box").textContent = "3.0 x 3.0 x 3.0 nm";
    if ($("stage3-table-body")) {
      $("stage3-table-body").innerHTML =
        '<tr><td colspan="9" class="empty-cell">Click <strong>Run Stage 3 GROMACS &amp; viscosity</strong> to compare chemical viscosities, Gordon-Taylor Tg estimates, and live GROMACS EM-snapshot energies.</td></tr>';
    }
    ["s3-ck-tier", "s3-ck-visc", "s3-ck-tg", "s3-ck-density", "s3-ck-counts", "s3-ck-epot"].forEach(function (id) {
      if ($(id)) {
        $(id).textContent = "-";
        $(id).title = "";
      }
    });
    ["btn-view-cocktail-3d", "btn-dl-cocktail-gro", "btn-dl-cocktail-top"].forEach(function (id) {
      if ($(id)) $(id).disabled = true;
    });
    if ($("stage3-gmx-log-details")) $("stage3-gmx-log-details").open = false;
    setStage3InspectorTab("log");
    drawViewer3dFrame();
  }

  function clearStage4ResultsDisplay(preserveInputs) {
    stopPlateAnimation(false);
    state.stage4Result = null;
    state.stage4ForRunId = -1;
    state.stage4ForStage2RunId = -1;
    state.stage4Signature = "";
    state.selectedWellId = "A1";
    state.activeVesselWell = null;
    state.customPourDirty = false;
    state.s4CustomConsoleLog = "";
    state.plateAnim.filledCol = 12;
    state.plateAnim.tempC = -140;
    if (!preserveInputs) {
      state.userPlateUploaded = false;
      state.stage4Mode = "literature";
      document.querySelectorAll("[data-s4-mode]").forEach(function (b) {
        b.classList.toggle("is-active", b.getAttribute("data-s4-mode") === "literature");
      });
      if ($("s4-upload-box")) $("s4-upload-box").hidden = true;
      if ($("s4-plate-csv-input")) $("s4-plate-csv-input").value = "";
      if ($("s4-file-input")) $("s4-file-input").value = "";
      if ($("s4-mode-caption")) {
        $("s4-mode-caption").textContent =
          "Pre-lab mode calibrates binary wt% glass thresholds on 23 records derived from Hopkins et al. 2012 Tables 1-2 (18 tabulated values plus 5 ice labels inferred from them) and synthesizes 96 candidate mixtures from your Stage 1 solutes.";
      }
      if ($("s4-beta")) $("s4-beta").value = "1.2";
      if ($("s4-beta-val")) $("s4-beta-val").textContent = "1.2";
      if ($("s4-viability-floor")) {
        $("s4-viability-floor").value = "70";
        $("s4-viability-floor").disabled = false;
      }
      if ($("s4-viability-val")) $("s4-viability-val").textContent = "70%";
    }
    if ($("s4-viability-control")) $("s4-viability-control").classList.remove("is-disabled");
    if ($("s4-viability-note")) $("s4-viability-note").hidden = true;
    if ($("btn-animate-plate")) {
      $("btn-animate-plate").disabled = true;
      $("btn-animate-plate").textContent = "Animate plate preview";
    }
    if ($("btn-export-plate-csv")) $("btn-export-plate-csv").disabled = true;
    if ($("plate-anim-badge")) $("plate-anim-badge").textContent = "Ready";
    const viabMetricBtn = typeof document.querySelector === "function"
      ? document.querySelector('[data-plate-metric="viability"]')
      : null;
    if (viabMetricBtn) {
      viabMetricBtn.disabled = false;
      viabMetricBtn.title = "";
    }
    setPlateMetric("cooling_state");
    resetEmptyVesselState({ noAnimate: true });
    if ($("kpi-s4-rows")) $("kpi-s4-rows").textContent = "23";
    if ($("kpi-s4-source")) {
      $("kpi-s4-source").textContent = "Hopkins et al. (2012, % w/w)";
      $("kpi-s4-source").title = "";
    }
    if ($("kpi-s4-masked")) $("kpi-s4-masked").textContent = "0";
    if ($("kpi-s4-indomain")) $("kpi-s4-indomain").textContent = "-";
    if ($("s4-recipe-count")) $("s4-recipe-count").textContent = "0 recipes";
    if ($("stage4-recipes-tbody")) {
      $("stage4-recipes-tbody").innerHTML =
        '<tr><td colspan="12" class="empty-cell">Click <strong>Generate 96-well recipes</strong> above to build the formulation schedule.</td></tr>';
    }
    if ($("stage4-calibration-details")) $("stage4-calibration-details").open = false;
    if (state.demoData.literatureVitrificationCsv) {
      renderCalibrationFromCsvText(state.demoData.literatureVitrificationCsv);
    }
    if ($("s4-domain-badge")) {
      $("s4-domain-badge").textContent = "Not run";
      $("s4-domain-badge").className = "prov-badge prov-lit";
    }
    if ($("s4-domain-summary")) {
      $("s4-domain-summary").textContent =
        "Shows how many of the 96 generated recipes interpolate within measured solute wt% bounds versus exploring multi-solute combinations.";
    }
    if ($("stage4-cv-details")) $("stage4-cv-details").open = false;
    if ($("s4-cv-status")) {
      $("s4-cv-status").textContent = "Not run";
      $("s4-cv-status").className = "prov-badge prov-model";
    }
    ["kpi-s4-auc", "kpi-s4-brier", "kpi-s4-spearman", "kpi-s4-baseline"].forEach(function (id) {
      if ($(id)) $(id).textContent = "-";
    });
    if ($("s4-cv-baseline-note")) $("s4-cv-baseline-note").textContent = "";
    if ($("s4-cv-illustrative-note")) $("s4-cv-illustrative-note").hidden = true;
    if ($("s4-cv-reason")) {
      $("s4-cv-reason").textContent =
        "Generate 96-well recipes or upload a >= 20-well lab plate CSV to inspect internal cross-validation metrics.";
    }
    if ($("s4-viability-status")) $("s4-viability-status").textContent = "";
    if ($("stage4-console-details")) $("stage4-console-details").open = false;
    if ($("s4-log-badge")) $("s4-log-badge").textContent = "Waiting for Stage 4 run";
    if ($("s4-copy-feedback")) $("s4-copy-feedback").textContent = "";
    if ($("s4-console-pre")) {
      $("s4-console-pre").textContent =
        "Run Stage 4 above to inspect the 5-seed LightGBM calibration, Kleinhans 2P osmotic excursion bounds, Hopkins 2012 CWR scaling, and 96-well zone synthesis console output.";
    }
  }

  function resetWorkspaceForNewProject() {
    if (blockIfWorkspaceBusy("Start new run")) return;
    persistReady = false;
    clearWorkspaceSnapshot();
    stopPlateAnimation(false);
    hideDemoSampleToast();
    ["engine-modal", "orca-modal", "code-drawer"].forEach(closeModal);

    state.userCatalogUploaded = false;
    state.uploadedCatalogFilename = "";
    state.activeDatasetName = "";
    state.committedStage1Inputs = null;
    state.userPlateUploaded = false;
    state.hasCompletedAllFourOnce = false;
    state.consumedOrcaJobId = Math.max(
      Number(state.consumedOrcaJobId || 0),
      Number((state.initialOrcaJob && state.initialOrcaJob.job_id) || 0)
    );
    state.activeOrcaJobId = 0;
    state.stage1RunId = 0;
    state.stage2RunId = 0;
    state.activeDrawerModule = "stage1";
    state.currentDrawerSource = "";
    if ($("terminal-feedback")) $("terminal-feedback").textContent = "";
    state.currentOrcaDeck = { filename: "solute_orca6.inp", content: "" };
    state.orcaBusy = false;

    if ($("stage1-csv-input")) $("stage1-csv-input").value = state.demoData.vendorCatalogCsv || "";
    if ($("stage1-file-input")) $("stage1-file-input").value = "";
    if ($("s1-max-pen-mw")) $("s1-max-pen-mw").value = "180.0";
    if ($("s1-max-logp")) $("s1-max-logp").value = "0.5";
    if ($("s1-min-hbonds")) $("s1-min-hbonds").value = "1";
    if ($("s1-max-extra-mw")) $("s1-max-extra-mw").value = "600.0";

    clearStage1ResultsDisplay();
    if ($("stage1-cards-grid")) {
      $("stage1-cards-grid").innerHTML =
        '<div class="empty-state-card">Load the 22-compound demo catalog and click <strong>Execute Stage 1 filter</strong> to generate 2D RDKit depictions and dual-class assignments.</div>';
    }
    clearStage2ResultsDisplay(false);
    clearStage3ResultsDisplay(true);
    clearStage4ResultsDisplay(false);

    updateStageTabProgress();
    switchTab("stage1");
    scrollWorkspaceTop();
    persistReady = true;
    showBanner("Workspace cleared. Ready to start a new run from Stage 1.", "ok");
  }

  const STAGE_FLOW_BUTTON_IDS = ["btn-next-stage2", "btn-next-stage3", "btn-next-stage4", "btn-s2-inspect-all"];

  function setStageFlowButtonsDisabled(disabled) {
    if (disabled) {
      STAGE_FLOW_BUTTON_IDS.forEach(function (id) {
        const el = $(id);
        if (el) el.disabled = true;
      });
    } else {
      syncStageFlowButtons();
    }
  }

  function parseNumericField(id, emptyFallback, asInt) {
    const raw = String($(id).value ?? "").trim();
    if (!raw) return emptyFallback;
    const parsed = asInt ? parseInt(raw, 10) : parseFloat(raw);
    return Number.isNaN(parsed) ? emptyFallback : parsed;
  }

  async function runStage(stageNum, stageDetail, btnId, busyText, idleText, url, payload, onResult, okText) {
    if (blockIfWorkspaceBusy("Stage " + stageNum)) return false;
    const isStage4 = url.indexOf("stage4") !== -1;
    if (!isStage4 && state.systemStatus.rdkitAvailable === false) {
      const rdSrv = (state.enginesDetail && state.enginesDetail.rdkit) || {};
      presentPreflightModal({
        ready_to_work: false,
        missing_package: "rdkit",
        install_mac: rdSrv.install_mac,
        install_linux: rdSrv.install_linux,
        install_windows: rdSrv.install_windows,
        message: "RDKit is required for Stages 1 to 3. Paste the recovery command below into your terminal and click Re-check system now."
      });
      return false;
    }
    if (isStage4 && state.systemStatus.lightgbmAvailable === false) {
      const lgbSrv = (state.enginesDetail && state.enginesDetail.lightgbm) || {};
      presentPreflightModal({
        ready_to_work: false,
        missing_package: "lightgbm",
        install_mac: lgbSrv.install_mac,
        install_linux: lgbSrv.install_linux,
        install_windows: lgbSrv.install_windows,
        message: "LightGBM is required for Stage 4 recipe scoring. Paste the recovery command below into your terminal and click Re-check system now."
      });
      return false;
    }
    state.pipelineBusy = true;
    setBusyTask(stageNum, stageDetail);
    const btn = $(btnId);
    btn.disabled = true;
    setStageFlowButtonsDisabled(true);
    btn.textContent = busyText;
    showBanner("", "");
    try {
      const res = await apiFetch(url, { method: "POST", body: payload });
      onResult(res);
      showBanner(okText(res), "ok");
      return true;
    } catch (err) {
      if (!isQuietError(err)) showBanner(err.message, "error");
      return false;
    } finally {
      state.pipelineBusy = false;
      clearBusyTask();
      btn.disabled = false;
      setStageFlowButtonsDisabled(false);
      btn.textContent = idleText;
    }
  }

  function stage1Candidates() {
    return state.stage1Result && Array.isArray(state.stage1Result.candidates) ? state.stage1Result.candidates : null;
  }

  function currentStage1Signature() {
    const csvText = $("stage1-csv-input").value.trim();
    return JSON.stringify([
      csvText,
      parseNumericField("s1-max-pen-mw", 180.0, false),
      parseNumericField("s1-max-logp", 0.5, false),
      parseNumericField("s1-min-hbonds", 1, true),
      parseNumericField("s1-max-extra-mw", 600.0, false)
    ]);
  }

  function currentStage2Signature() {
    return JSON.stringify([
      state.stage1RunId,
      state.orcaFiles.map(function (f) {
        return [f.name, f.size, String(f.smiles || "").trim(), String(f.text || "")];
      })
    ]);
  }

  function currentStage3Signature() {
    return JSON.stringify([
      state.stage1RunId,
      Boolean(state.systemStatus.gmxAvailable && state.systemStatus.isLocalhost)
    ]);
  }

  /* Stage 1: catalog curation */
  async function executeStage1(opts) {
    if (blockIfWorkspaceBusy("Stage 1") || blockIfStageLockedByDownstream(1)) return false;
    const options = opts && typeof opts === "object" && !opts.target ? opts : {};
    let csvText = $("stage1-csv-input").value.trim();
    if (!csvText) {
      state.userCatalogUploaded = false;
      state.uploadedCatalogFilename = "";
      if (!state.demoData.vendorCatalogCsv) {
        await loadDemoDataBundle(false);
      }
      if (state.demoData.vendorCatalogCsv) {
        $("stage1-csv-input").value = state.demoData.vendorCatalogCsv;
        csvText = state.demoData.vendorCatalogCsv.trim();
      }
    }
    if (!options.fromDownstreamStage && isUsingBuiltInDemoCatalog()) {
      notifyDemoSampleExecution("Stage 1");
    }
    const sig = currentStage1Signature();
    const payload = {
      csv_text: csvText || null,
      max_penetrating_mw: parseNumericField("s1-max-pen-mw", 180.0, false),
      max_penetrating_logp: parseNumericField("s1-max-logp", 0.5, false),
      min_h_bonds: parseNumericField("s1-min-hbonds", 1, true),
      max_extracellular_mw: parseNumericField("s1-max-extra-mw", 600.0, false)
    };
    return await runStage(1, "RDKit catalog curation", "btn-run-stage1", "Running RDKit curation...", "Execute Stage 1 filter", "/api/pipeline/stage1", payload,
      function (res) {
        state.stage1Result = res;
        state.stage1RunId += 1;
        state.stage1Signature = sig;
        state.stage1ExecutedBounds = currentStage1Params();
        state.activeDatasetName = resolveCurrentStage1DatasetName();
        state.committedStage1Inputs = captureStage1Fields();
        clearStage2ResultsDisplay(true);
        clearStage3ResultsDisplay(false);
        clearStage4ResultsDisplay(true);
        renderStage1Result(res);
        refreshSmilesDatalist();
        syncCustomPourSoluteOptions();
        syncCocktailSoluteOptions();
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
      },
      function (res) { return "Stage 1 complete: " + (res.candidates || []).length + " cryoprotectant candidates retained."; });
  }

  function setStageConsoleOutput(preId, badgeId, feedbackId, logText, fallbackText) {
    const pre = $(preId);
    const badge = $(badgeId);
    const fb = feedbackId ? $(feedbackId) : null;
    if (fb) fb.textContent = "";
    if (!pre) return;
    const text = String(logText || "").trim();
    if (!text) {
      pre.textContent = fallbackText;
      if (badge) badge.textContent = "Ready";
      return;
    }
    pre.textContent = text;
    const lineCount = text.split(/\r?\n/).length;
    if (badge) badge.textContent = lineCount + " console lines";
  }

  function renderStage1Result(res) {
    const candidates = res.candidates || [];
    const quarantined = res.quarantined || [];
    const penCount = candidates.filter(function (c) { return c.cryo_role === "penetrating_solute"; }).length;
    const extraCount = candidates.filter(function (c) { return c.cryo_role === "extracellular_protectant"; }).length;

    $("kpi-s1-total").textContent = String(res.total_rows ?? (candidates.length + quarantined.length));
    $("kpi-s1-retained").textContent = String(candidates.length);
    $("kpi-s1-pen").textContent = String(penCount);
    $("kpi-s1-extra").textContent = String(extraCount);
    $("kpi-s1-quar").textContent = String(quarantined.length);

    $("btn-download-clean-csv").disabled = candidates.length === 0 || !res.clean_csv;
    $("btn-download-quarantined-csv").disabled = quarantined.length === 0 || !res.quarantined_csv;
    $("s1-retained-caption").textContent =
      candidates.length + " compounds kept (" + penCount + " penetrating, " + extraCount + " extracellular). Properties computed by RDKit.";
    $("s1-quarantine-badge").textContent = quarantined.length + " rows";
    $("s2-candidate-source").textContent = candidates.length > 0
      ? ("Active Stage 1 input: " + candidates.length + " curated compounds (" + penCount + " penetrating, " + extraCount + " extracellular).")
      : "Zero Stage 1 candidates passed curation. Relax Stage 1 bounds or load another catalog.";

    const grid = $("stage1-cards-grid");
    if (candidates.length === 0) {
      grid.innerHTML = '<div class="empty-state-card">No compounds passed the current Stage 1 thresholds.</div>';
    } else {
      grid.innerHTML = candidates.map(function (c) {
        const isExtra = c.cryo_role === "extracellular_protectant";
        const safeSvg = sanitizeSvgMarkup(c.svg_2d);
        const hbonds = Number(c.hbd || 0) + Number(c.hba || 0);
        return (
          '<article class="' + (isExtra ? "mol-card molecule-card is-extracellular" : "mol-card molecule-card") + '">' +
            '<div class="mol-card-top">' +
              "<div>" +
                '<div class="mol-name">' + esc(c.chemical_name || c.name) + "</div>" +
                '<div class="muted-meta mono">' + esc(c.catalog_id || "") + "</div>" +
              "</div>" +
              '<span class="role-badge ' + (isExtra ? "role-extracellular" : "role-penetrating") + '">' +
                (isExtra ? "Extracellular" : "Penetrating") + "</span>" +
            "</div>" +
            '<div class="mol-svg-frame chem-svg-well">' + (safeSvg || '<span class="muted-meta">2D drawing not available</span>') + "</div>" +
            '<div class="mol-smiles mono" title="' + esc(c.canonical_smiles) + '">' + esc(c.canonical_smiles) + "</div>" +
            '<div class="mol-props-grid">' +
              '<div class="mol-prop-item"><span>MW</span><strong>' + fmtNum(c.mw, 1) + "</strong></div>" +
              '<div class="mol-prop-item"><span>LogP</span><strong>' + fmtNum(c.logp, 2) + "</strong></div>" +
              '<div class="mol-prop-item"><span>HBD/A</span><strong>' + esc(c.hbd) + "/" + esc(c.hba) + " (" + hbonds + ")</strong></div>" +
              '<div class="mol-prop-item"><span>TPSA</span><strong>' + fmtNum(c.tpsa, 1) + "</strong></div>" +
            "</div>" +
            '<div class="prov-row">' + provBadge("computed_rdkit") + "</div>" +
          "</article>"
        );
      }).join("");
    }

    const qBody = $("stage1-quarantine-tbody");
    if (quarantined.length === 0) {
      qBody.innerHTML = '<tr><td colspan="4" class="empty-cell">No compounds quarantined.</td></tr>';
    } else {
      qBody.innerHTML = quarantined.map(function (q) {
        return (
          "<tr>" +
            '<td class="mono">' + esc(q.row_number ?? "-") + "</td>" +
            "<td>" + esc(q.chemical_name || q.catalog_id || "-") + "</td>" +
            '<td class="mono">' + esc(q.raw_smiles || "-") + "</td>" +
            '<td><span class="prov-badge prov-alert">' + esc(q.reason_code || "QUARANTINED") + "</span> " +
              '<span class="muted-meta">' + esc(q.reason_detail || q.matched_rule || "") + "</span></td>" +
          "</tr>"
        );
      }).join("");
    }
    setStageConsoleOutput(
      "s1-console-pre",
      "s1-log-badge",
      "s1-copy-feedback",
      res && res.console_log,
      "Stage 1 RDKit curation complete (" + candidates.length + " retained, " + quarantined.length + " quarantined)."
    );
  }

  /* Stage 2: sigma profiles, COSMO-SAC and openCOSMO-RS */
  function refreshSmilesDatalist() {
    let dl = $("s2-smiles-datalist");
    if (!dl) {
      dl = document.createElement("datalist");
      dl.id = "s2-smiles-datalist";
      document.body.appendChild(dl);
    }
    const opts = [{ smiles: "O", name: "Water" }];
    (stage1Candidates() || []).forEach(function (c) {
      opts.push({ smiles: c.canonical_smiles, name: c.chemical_name });
    });
    dl.innerHTML = opts.map(function (o) {
      return '<option value="' + esc(o.smiles) + '">' + esc(o.name) + "</option>";
    }).join("");
  }

  function guessSmilesForFile(fileName) {
    let stem = fileName.toLowerCase().replace(/\.orcacosmo$/, "");
    stem = stem.replace(/_cnfs\d+_c\d+$/, "").replace(/_c\d+$/, "").replace(/_conf\d+$/, "");
    stem = stem.replace(/^[a-z0-9]+_\d+_/, "");
    const base = stem.replace(/[^a-z0-9]/g, "");
    if (base === "water" || base === "h2o") return "O";
    const cands = stage1Candidates() || [];
    for (let i = 0; i < cands.length; i++) {
      const nm = String(cands[i].chemical_name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
      if (nm && nm === base) return cands[i].canonical_smiles;
    }
    return "";
  }

  function renderOrcaFileTable() {
    const tbody = $("s2-orca-file-tbody");
    if (state.orcaFiles.length === 0) {
      tbody.innerHTML = '<tr><td colspan="3" class="empty-cell">No .orcacosmo files added.</td></tr>';
      return;
    }
    tbody.innerHTML = state.orcaFiles.map(function (f, idx) {
      return (
        "<tr>" +
          '<td class="mono">' + esc(f.name) + "</td>" +
          '<td class="mono">' + (f.size / 1024).toFixed(1) + " KB</td>" +
          '<td><input type="text" class="select-input mono" list="s2-smiles-datalist" data-orca-file-idx="' + idx +
            '" value="' + esc(f.smiles) + '" placeholder="SMILES, for example O for water" aria-label="SMILES for ' + esc(f.name) + '"></td>' +
        "</tr>"
      );
    }).join("");
  }

  function addOrcaFiles(fileList) {
    if (blockIfWorkspaceBusy("Stage 2") || blockIfStageLockedByDownstream(2)) return;
    const files = Array.from(fileList || []);
    const rejected = [];
    const readers = files.map(function (file) {
      return new Promise(function (resolve) {
        if (!/\.orcacosmo$/i.test(file.name)) {
          rejected.push(file.name + " (not .orcacosmo)");
          resolve(null);
          return;
        }
        if (file.size > MAX_ORCA_FILE_BYTES) {
          rejected.push(file.name + " (over 2 MB)");
          resolve(null);
          return;
        }
        const reader = new FileReader();
        reader.onload = function (ev) {
          resolve({ name: file.name, size: file.size, text: String(ev.target.result || ""), smiles: guessSmilesForFile(file.name) });
        };
        reader.onerror = function () {
          rejected.push(file.name + " (could not be read)");
          resolve(null);
        };
        reader.readAsText(file);
      });
    });
    Promise.all(readers).then(function (results) {
      let addedCount = 0;
      results.forEach(function (r) {
        if (!r) return;
        if (state.orcaFiles.length >= MAX_ORCA_FILES) {
          rejected.push(r.name + " (limit is 20 files)");
          return;
        }
        state.orcaFiles.push(r);
        addedCount += 1;
      });
      renderOrcaFileTable();
      updateStageTabProgress();
      saveWorkspaceSnapshotNow();
      if (rejected.length > 0) {
        showBanner("Some files were not added: " + rejected.join(", ") + ".", "error");
      } else if (addedCount > 0) {
        showBanner(
          "Loaded " + addedCount + " .orcacosmo profile" + (addedCount === 1 ? "" : "s") +
            ". Confirm SMILES mapping and click Execute Stage 2 solvation.",
          "ok"
        );
      }
    });
  }

  function buildUploadedProfiles() {
    const out = {};
    const unmapped = [];
    const duplicates = [];
    state.orcaFiles.forEach(function (f) {
      const smi = String(f.smiles || "").trim();
      if (!smi) {
        unmapped.push(f.name);
      } else if (Object.prototype.hasOwnProperty.call(out, smi)) {
        if (duplicates.indexOf(smi) === -1) duplicates.push(smi);
      } else {
        out[smi] = f.text;
      }
    });
    return { profiles: out, unmapped: unmapped, duplicates: duplicates };
  }

  async function executeStage2(opts) {
    if (blockIfWorkspaceBusy("Stage 2") || blockIfStageLockedByDownstream(2)) return false;
    if (!requireStagePrerequisites(2)) return false;
    const options = opts && typeof opts === "object" && !opts.target ? opts : {};
    const uploads = buildUploadedProfiles();
    if (uploads.unmapped.length > 0) {
      showBanner("Pick a SMILES for each .orcacosmo file before running Stage 2: " + uploads.unmapped.join(", "), "error");
      return false;
    }
    if (uploads.duplicates.length > 0) {
      showBanner(
        "Keep one lowest-energy .orcacosmo conformer per SMILES (duplicate mappings: " + uploads.duplicates.join(", ") + ").",
        "error"
      );
      return false;
    }
    if (!options.fromDownstreamStage && isUsingBuiltInDemoCatalog()) {
      notifyDemoSampleExecution("Stage 2");
    }
    const activeRunId = state.stage1RunId;
    const activeS2Sig = currentStage2Signature();
    const payload = {
      candidates: stage1Candidates(),
      temps_k: [298.15, 253.15]
    };
    if (Object.keys(uploads.profiles).length > 0) payload.uploaded_orcacosmo = uploads.profiles;
    hideStage2OrcaProgress();

    return await runStage(2, "continuum solvation", "btn-run-stage2", "Computing activity coefficients...", "Execute Stage 2 solvation", "/api/pipeline/stage2", payload,
      function (res) {
        state.stage2InspectAll = false;
        state.stage2UsedOrca = false;
        state.stage2Result = res;
        state.stage2RunId += 1;
        state.stage2ForRunId = activeRunId;
        state.stage2Signature = activeS2Sig;
        if (state.stage4Result) {
          clearStage4ResultsDisplay(true);
        }
        renderStage2Result(res);
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
        if (res && Array.isArray(res.deleted_engine_alert) && res.deleted_engine_alert.length > 0) {
          presentPreflightModal(
            { ready_to_work: true, deleted_optional: res.deleted_engine_alert },
            { fromError: true }
          );
        }
      },
      function (res) {
        if (res && Array.isArray(res.warnings) && res.warnings.length > 0) {
          return "Stage 2 complete with notes: " + res.warnings.join(" ");
        }
        const recs = (res && (res.records || res.results)) || [];
        return "Stage 2 solvation complete: evaluated " + recs.length + " Stage 1 candidates.";
      });
  }

  function waitNextUiTick() {
    if (typeof requestAnimationFrame === "function") {
      return new Promise(function (resolve) {
        let done = false;
        function finish() {
          if (!done) {
            done = true;
            resolve();
          }
        }
        requestAnimationFrame(finish);
        if (typeof setImmediate === "function") {
          setImmediate(finish);
        }
      });
    }
    return Promise.resolve();
  }

  function waitOrcaPollDelay(ms) {
    return new Promise(function (resolve) {
      let settled = false;
      function done() {
        if (!settled) {
          settled = true;
          resolve();
        }
      }
      const tid = setTimeout(done, ms);
      if (
        typeof setImmediate === "function" &&
        typeof tid === "number" &&
        tid === 1 &&
        String(setTimeout).indexOf("[native code]") === -1
      ) {
        setImmediate(done);
      }
    });
  }

  function updateOrcaProgressDom(pctVal, btnText, headlineText, detailText) {
    const orcaFill = $("s2-orca-btn-fill");
    const orcaLabel = $("s2-orca-btn-label");
    const progHead = $("s2-orca-live-headline");
    const progPct = $("s2-orca-live-pct");
    const progBar = $("s2-orca-live-bar");
    const progDetail = $("s2-orca-live-detail");
    const clamped = Math.max(0, Math.min(100, Math.round(Number(pctVal) || 0)));
    if (orcaFill && orcaFill.style) orcaFill.style.width = clamped + "%";
    if (orcaLabel && btnText) orcaLabel.textContent = btnText;
    if (progPct) progPct.textContent = clamped + "%";
    if (progBar && progBar.style) progBar.style.width = Math.max(3, clamped) + "%";
    if (progHead && headlineText) progHead.textContent = headlineText;
    if (progDetail && detailText !== undefined) progDetail.textContent = detailText;
  }

  function applyCompletedOrcaStage2Payload(res, jobId, stage1RunIdOverride) {
    state.stage2InspectAll = false;
    state.stage2UsedOrca = true;
    state.stage2Result = res;
    state.stage2RunId += 1;
    state.stage2ForRunId = Number.isFinite(Number(stage1RunIdOverride)) ? Number(stage1RunIdOverride) : state.stage1RunId;
    state.stage2Signature = currentStage2Signature();
    if (Number.isFinite(Number(jobId)) && Number(jobId) > 0) {
      state.consumedOrcaJobId = Math.max(Number(state.consumedOrcaJobId || 0), Number(jobId));
    }
    state.activeOrcaJobId = 0;
    if (state.stage4Result) {
      clearStage4ResultsDisplay(true);
    }
    renderStage2Result(res);
    const recs = getStage2Records();
    const ocrsSolved = recs.filter(function (r) {
      return isNum(lnGammaFor(r, "opencosmors", "298k")) || isNum(lnGammaFor(r, "opencosmors", "253k"));
    }).length;
    const surfSolved = recs.filter(function (r) {
      return Array.isArray(r.sigma_profile) && r.sigma_profile.length > 0;
    }).length;
    const ternVer = res && res.summary ? res.summary.ternary_verified_count : 0;
    const ternTot = res && res.summary ? res.summary.ternary_cocktails_evaluated : 0;
    return ocrsSolved > 0
      ? ("ORCA 6 complete: " + ocrsSolved + " / " + recs.length + " openCOSMO-RS profiles and " + ternVer + " / " + ternTot + " ternary pairs solved.")
      : ("ORCA 6 complete: " + surfSolved + " / " + recs.length + " quantum surfaces computed (install opencosmorspy via System check for openCOSMO-RS ln(gamma)).");
  }

  function buildStage1JobContext() {
    return {
      stage1RunId: state.stage1RunId,
      stage1Signature: state.stage1Signature,
      stage1ExecutedBounds: state.stage1ExecutedBounds,
      stage1Result: state.stage1Result,
      userCatalogUploaded: Boolean(state.userCatalogUploaded),
      uploadedCatalogFilename: String(state.uploadedCatalogFilename || ""),
      activeDatasetName: String(state.activeDatasetName || ""),
      stage1CsvInput: $("stage1-csv-input") ? $("stage1-csv-input").value : "",
      s1MaxPenMw: $("s1-max-pen-mw") ? $("s1-max-pen-mw").value : "180.0",
      s1MaxLogp: $("s1-max-logp") ? $("s1-max-logp").value : "0.5",
      s1MinHbonds: $("s1-min-hbonds") ? $("s1-min-hbonds").value : "1",
      s1MaxExtraMw: $("s1-max-extra-mw") ? $("s1-max-extra-mw").value : "600.0"
    };
  }

  function restoreStage1FromJobContext(ctx) {
    if (!ctx || typeof ctx !== "object" || !ctx.stage1Result) return;
    state.userCatalogUploaded = Boolean(ctx.userCatalogUploaded);
    state.uploadedCatalogFilename = typeof ctx.uploadedCatalogFilename === "string" ? ctx.uploadedCatalogFilename : "";
    state.activeDatasetName = typeof ctx.activeDatasetName === "string" ? ctx.activeDatasetName : "";
    if (typeof ctx.stage1CsvInput === "string" && $("stage1-csv-input")) {
      $("stage1-csv-input").value = ctx.stage1CsvInput;
    }
    if (ctx.s1MaxPenMw !== undefined && $("s1-max-pen-mw")) $("s1-max-pen-mw").value = String(ctx.s1MaxPenMw);
    if (ctx.s1MaxLogp !== undefined && $("s1-max-logp")) $("s1-max-logp").value = String(ctx.s1MaxLogp);
    if (ctx.s1MinHbonds !== undefined && $("s1-min-hbonds")) $("s1-min-hbonds").value = String(ctx.s1MinHbonds);
    if (ctx.s1MaxExtraMw !== undefined && $("s1-max-extra-mw")) $("s1-max-extra-mw").value = String(ctx.s1MaxExtraMw);
    state.stage1RunId = Number(ctx.stage1RunId) || 1;
    state.stage1Signature = typeof ctx.stage1Signature === "string" ? ctx.stage1Signature : currentStage1Signature();
    state.stage1ExecutedBounds = ctx.stage1ExecutedBounds || currentStage1Params();
    state.stage1Result = ctx.stage1Result;
    if (!state.activeDatasetName) {
      state.activeDatasetName = resolveCurrentStage1DatasetName();
    }
    state.committedStage1Inputs = captureStage1Fields();
    renderStage1Result(state.stage1Result);
    refreshSmilesDatalist();
    syncCustomPourSoluteOptions();
    syncCocktailSoluteOptions();
  }

  async function monitorStage2OrcaJob(initialJob) {
    const orcaBtn = $("btn-stage2-run-orca");
    const runS2Btn = $("btn-run-stage2");
    const progBox = $("s2-orca-live-progress");

    state.orcaBusy = true;
    state.pipelineBusy = true;
    state.activeOrcaJobId = Number(initialJob && initialJob.job_id) || 1;
    setBusyTask(2, "ORCA 6 quantum solvation");
    if (runS2Btn) runS2Btn.disabled = true;
    if (orcaBtn) {
      orcaBtn.disabled = true;
      orcaBtn.classList.add("is-running");
    }
    setStageFlowButtonsDisabled(true);
    if (progBox) progBox.hidden = false;

    let curJob = initialJob;
    try {
      while (curJob && curJob.status === "running") {
        updateOrcaProgressDom(
          curJob.percent,
          curJob.btn_label || ("Running ORCA... " + Math.round(Number(curJob.percent) || 0) + "%"),
          curJob.headline || "ORCA 6 DFT running in backend",
          curJob.detail || ""
        );
        await waitOrcaPollDelay(350);
        curJob = await apiFetch("/api/orca-job/status");
      }

      if (curJob && curJob.status === "completed" && curJob.result) {
        updateOrcaProgressDom(
          100,
          "Running ORCA... 100%",
          "ORCA 6 + openCOSMO-RS complete (100%)",
          curJob.detail || "All quantum surfaces solved."
        );
        const bannerMsg = applyCompletedOrcaStage2Payload(
          curJob.result,
          curJob.job_id,
          curJob.stage1_run_id || state.stage1RunId
        );
        showBanner(bannerMsg, "ok");
        return true;
      }

      const failMsg = (curJob && curJob.error) || "ORCA 6 calculation did not complete.";
      notifyWorkflowBlock("ORCA 6 calculation failed", failMsg);
      return false;
    } catch (err) {
      if (!isQuietError(err)) showBanner(err.message, "error");
      return false;
    } finally {
      hideStage2OrcaProgress();
      state.orcaBusy = false;
      state.pipelineBusy = false;
      state.activeOrcaJobId = 0;
      clearBusyTask();
      if (runS2Btn) runS2Btn.disabled = false;
      if (orcaBtn) orcaBtn.classList.remove("is-running");
      setStageFlowButtonsDisabled(false);
      updateStageTabProgress();
      saveWorkspaceSnapshotNow();
    }
  }

  async function resumeBackendOrcaJobIfActive(bootJob) {
    if (!(state.systemStatus.orcaAvailable && state.systemStatus.isLocalhost)) return;
    const job = bootJob && typeof bootJob === "object" ? bootJob : null;
    if (!job || !job.status || job.status === "idle") return;
    if (job.status === "running") {
      if (!state.stage1Result && job.stage1_snapshot) {
        restoreStage1FromJobContext(job.stage1_snapshot);
      }
      if (state.activeTab !== "stage2") {
        switchTab("stage2");
      }
      monitorStage2OrcaJob(job);
    } else if (
      job.status === "completed" &&
      job.result &&
      Number(job.job_id) > Number(state.consumedOrcaJobId || 0) &&
      state.stage1RunId > 0 &&
      Number(job.stage1_run_id) === Number(state.stage1RunId) &&
      (!job.stage1_snapshot || !job.stage1_snapshot.stage1Signature || job.stage1_snapshot.stage1Signature === state.stage1Signature)
    ) {
      const bannerMsg = applyCompletedOrcaStage2Payload(job.result, job.job_id, state.stage1RunId);
      updateStageTabProgress();
      saveWorkspaceSnapshotNow();
      showBanner(bannerMsg, "ok");
    }
  }

  async function executeStage2Orca() {
    if (blockIfWorkspaceBusy("Stage 2 ORCA") || blockIfStageLockedByDownstream(2)) return false;
    if (!(state.systemStatus.orcaAvailable && state.systemStatus.isLocalhost)) {
      showBanner("Local ORCA 6 binary is not detected on this computer.", "error");
      return false;
    }
    if (!requireStagePrerequisites(2)) return false;
    if (!isStage2Ready()) {
      notifyWorkflowBlock(
        "Execute Stage 2 first",
        "Please click Execute Stage 2 solvation first before running local ORCA."
      );
      return false;
    }
    const uploads = buildUploadedProfiles();
    if (uploads.unmapped.length > 0) {
      showBanner("Pick a SMILES for each .orcacosmo file first: " + uploads.unmapped.join(", "), "error");
      return false;
    }
    if (uploads.duplicates.length > 0) {
      showBanner("Keep one .orcacosmo conformer per SMILES: " + uploads.duplicates.join(", "), "error");
      return false;
    }
    const queue = pendingStage2OrcaRecords();
    if (queue.length === 0) {
      showBanner("All Stage 1 candidates already have ORCA 6 CPCM openCOSMO-RS profiles.", "ok");
      syncStage2OrcaButton();
      return true;
    }

    const queueItems = queue.map(function (item, idx) {
      return {
        catalog_id: String(item.catalog_id || ("CAND_" + (idx + 1))),
        chemical_name: String(item.chemical_name || item.catalog_id || ("Molecule " + (idx + 1))),
        canonical_smiles: String(item.canonical_smiles || item.smiles || "")
      };
    });
    const s2Prev = state.stage2Result || {};
    const s2Tern = (s2Prev && s2Prev.ternary_composition_wt_pct) || {};
    const startPayload = {
      candidates: stage1Candidates(),
      queue: queueItems,
      temps_k: Array.isArray(s2Prev.temps_k) && s2Prev.temps_k.length > 0 ? s2Prev.temps_k : [298.15, 253.15],
      solute_mole_fraction: isNum(s2Prev.solute_mole_fraction) ? Number(s2Prev.solute_mole_fraction) : 0.20,
      ternary_cpa_wt_pct: isNum(s2Tern.penetrating_cpa_wt_pct) ? Number(s2Tern.penetrating_cpa_wt_pct) : 30.0,
      ternary_amide_wt_pct: isNum(s2Tern.amide_modulator_wt_pct) ? Number(s2Tern.amide_modulator_wt_pct) : 20.0,
      stage1_run_id: state.stage1RunId,
      stage1_snapshot: buildStage1JobContext()
    };
    if (Object.keys(uploads.profiles).length > 0) {
      startPayload.uploaded_orcacosmo = uploads.profiles;
    }
    if (state.uploadedVt2005 && Object.keys(state.uploadedVt2005).length > 0) {
      startPayload.uploaded_vt2005 = state.uploadedVt2005;
    }
    if (state.uploadedSigmaProfiles && Object.keys(state.uploadedSigmaProfiles).length > 0) {
      startPayload.uploaded_sigma_profiles = state.uploadedSigmaProfiles;
    }

    saveWorkspaceSnapshotNow();
    showBanner("", "");
    try {
      const job = await apiFetch("/api/orca-job/start", {
        method: "POST",
        body: startPayload
      });
      if (job && job.status) {
        state.activeOrcaJobId = Number(job.job_id) || 1;
        saveWorkspaceSnapshotNow();
        return await monitorStage2OrcaJob(job);
      }
    } catch (err) {
      if (!isQuietError(err)) showBanner(err.message, "error");
      return false;
    }
    return false;
  }

  function getStage2Records() {
    if (!state.stage2Result) return [];
    return state.stage2Result.records || state.stage2Result.results || [];
  }

  function recordProvenance(r) {
    return pick(r, ["provenance", "engine", "engine_provenance", "status", "data_origin"]) || "pending_external_qc";
  }

  function lnGammaFor(r, engine, tempTag) {
    const prov = recordProvenance(r);
    if (engine === "cosmo_sac") {
      const v = pick(r, [
        "cosmo_sac.ln_gamma_" + tempTag, "cosmo_sac_ln_gamma_" + tempTag, "cosmosac_ln_gamma_" + tempTag
      ]);
      if (v !== null) return v;
      return (prov === "cosmo_sac_vt2005" || prov === "cosmo_sac_ud2017") ? pick(r, ["ln_gamma_" + tempTag]) : null;
    }
    const w = pick(r, [
      "opencosmors.ln_gamma_" + tempTag, "opencosmors_ln_gamma_" + tempTag, "ocrs_ln_gamma_" + tempTag
    ]);
    if (w !== null) return w;
    return prov === "opencosmors_orca" ? pick(r, ["ln_gamma_" + tempTag]) : null;
  }

  function lnGammaReason(r, engine) {
    if (engine === "cosmo_sac") {
      return pick(r, ["cosmo_sac.reason", "cosmo_sac_reason", "cosmo_sac.null_reason", "null_reason", "reason"]) ||
        "No local VT-2005 sigma profile was found for this molecule (use Install guide to download VT-2005).";
    }
    return pick(r, ["opencosmors.reason", "opencosmors_reason", "opencosmors.null_reason", "opencosmors_null_reason"]) ||
      "openCOSMO-RS needs real .orcacosmo files for this molecule and for water (use Install guide or upload .orcacosmo).";
  }

  function formatStage2OptionLabel(r) {
    const ocrs298 = lnGammaFor(r, "opencosmors", "298k");
    const sac298 = lnGammaFor(r, "cosmo_sac", "298k");
    if (isNum(ocrs298) && isNum(sac298)) {
      return r.chemical_name + " (openCOSMO-RS 298 K: " + Number(ocrs298).toFixed(3) + " | COSMO-SAC: " + Number(sac298).toFixed(3) + ")";
    }
    if (isNum(ocrs298)) {
      return r.chemical_name + " (openCOSMO-RS 298 K: " + Number(ocrs298).toFixed(3) + ")";
    }
    if (isNum(sac298)) {
      return r.chemical_name + " (COSMO-SAC 298 K: " + Number(sac298).toFixed(3) + ")";
    }
    const hasProfile = Array.isArray(r.sigma_profile) && r.sigma_profile.length > 0;
    return r.chemical_name + (hasProfile ? "" : " (pending ORCA .inp)");
  }

  function renderStage2Result(res) {
    const records = getStage2Records();

    const sel = $("stage2-compound-select");
    if (records.length === 0) {
      sel.innerHTML = '<option value="">No candidates evaluated</option>';
    } else {
      sel.innerHTML = records.map(function (r, idx) {
        return '<option value="' + idx + '">' + esc(formatStage2OptionLabel(r)) + "</option>";
      }).join("");
      const firstOcrs = records.findIndex(function (r) { return isNum(lnGammaFor(r, "opencosmors", "298k")) && Array.isArray(r.sigma_profile) && r.sigma_profile.length > 0; });
      const firstWithProfile = records.findIndex(function (r) { return Array.isArray(r.sigma_profile) && r.sigma_profile.length > 0; });
      if (firstOcrs >= 0) sel.value = String(firstOcrs);
      else if (firstWithProfile >= 0) sel.value = String(firstWithProfile);
    }

    const tbody = $("stage2-table-body");
    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="10" class="empty-cell">No solvation records returned.</td></tr>';
    } else {
      tbody.innerHTML = records.map(function (r, idx) {
        const prov = recordProvenance(r);
        const areaReason = "No sigma profile for this molecule, so surface areas are not available.";
        const sacReason = lnGammaReason(r, "cosmo_sac");
        const ocrsReason = lnGammaReason(r, "opencosmors");

        const badges = [];
        const hasSac = isNum(lnGammaFor(r, "cosmo_sac", "298k")) || isNum(lnGammaFor(r, "cosmo_sac", "253k"));
        const hasOcrs = isNum(lnGammaFor(r, "opencosmors", "298k")) || isNum(lnGammaFor(r, "opencosmors", "253k"));
        const sacEngineKind = pick(r, ["cosmo_sac.engine"]) || (prov === "cosmo_sac_ud2017" ? "cosmo_sac_ud2017" : "cosmo_sac_vt2005");
        const sacNote = pick(r, ["cosmo_sac.profile_source", "profile_source"]) || "NIST VT-2005 sigma profile";
        const ocrsNote = pick(r, ["opencosmors.profile_source", "profile_source"]) || "";
        const hlEngine = pick(r, ["headline_engine"]) || prov;
        if (hasSac) badges.push(provBadge(sacEngineKind, null, sacNote + (hlEngine === sacEngineKind ? " (headline)" : "")));
        if (hasOcrs) badges.push(provBadge("opencosmors_orca", null, ocrsNote + (hlEngine === "opencosmors_orca" ? " (headline)" : "")));
        if (!hasSac && !hasOcrs) badges.push(provBadge(prov === "pending_external_qc" ? "pending_external_qc" : prov));

        const hasDeck = Boolean(r.orca_inp_content);
        const deckBtn = hasDeck
          ? '<button type="button" class="' + (prov === "pending_external_qc" ? "btn btn-amber btn-xs" : "btn btn-ghost btn-xs") +
            '" data-orca-idx="' + idx + '">' + (prov === "pending_external_qc" ? "Get ORCA 6 .inp" : "View .inp") + "</button>"
          : missingHtml("No ORCA input deck returned.");

        return (
          "<tr>" +
            "<td><strong>" + esc(r.chemical_name) + '</strong><div class="muted-meta mono">' + esc(r.canonical_smiles) + "</div></td>" +
            '<td class="mono">' + numOrMissing(r.hbd_area_a2, 2, areaReason) + "</td>" +
            '<td class="mono">' + numOrMissing(r.nonpolar_area_a2, 2, areaReason) + "</td>" +
            '<td class="mono">' + numOrMissing(r.hba_area_a2, 2, areaReason) + "</td>" +
            '<td class="mono">' + numOrMissing(lnGammaFor(r, "cosmo_sac", "298k"), 3, sacReason) + "</td>" +
            '<td class="mono">' + numOrMissing(lnGammaFor(r, "cosmo_sac", "253k"), 3, sacReason) + "</td>" +
            '<td class="mono">' + numOrMissing(lnGammaFor(r, "opencosmors", "298k"), 3, ocrsReason) + "</td>" +
            '<td class="mono">' + numOrMissing(lnGammaFor(r, "opencosmors", "253k"), 3, ocrsReason) + "</td>" +
            '<td><div class="prov-row">' + badges.join("") + "</div></td>" +
            "<td>" + deckBtn + "</td>" +
          "</tr>"
        );
      }).join("");
    }

    const ternRows = Array.isArray(res && res.ternary_cocktails) ? res.ternary_cocktails : [];
    const ternVerified = ternRows.filter(function (t) { return t.status !== "pending_external_qc"; }).length;
    const ternPossible = Number((res && res.summary && res.summary.ternary_pairs_possible) || ternRows.length);
    const ternTrunc = Boolean(res && res.summary && res.summary.ternary_pairs_truncated);
    $("s2-ternary-badge").textContent = ternTrunc
      ? (ternVerified + " / " + ternRows.length + " verified (" + ternRows.length + " of " + ternPossible + " pairs)")
      : (ternVerified + " / " + ternRows.length + " verified");
    $("btn-download-ternary-csv").disabled = ternRows.length === 0;
    const ternBody = $("stage2-ternary-tbody");
    if (ternRows.length === 0) {
      ternBody.innerHTML = '<tr><td colspan="8" class="empty-cell">Include at least one penetrating solute and one amide modulator in Stage 1 to evaluate ternary cocktails.</td></tr>';
    } else {
      ternBody.innerHTML = ternRows.map(function (t) {
        const missReason = t.reason || "Ternary solvation needs sigma profiles for CPA, amide, and water.";
        const rowEngine = t.engine || t.status || "pending_external_qc";
        const badges = [provBadge(rowEngine)];
        const deltaVal = t.synergy_delta_lng_cpa_253k;
        const deltaHtml = isNum(deltaVal)
          ? '<span class="' + (Number(deltaVal) < -0.05 ? "accent-green" : "") + '">' + (Number(deltaVal) >= 0 ? "+" : "") + Number(deltaVal).toFixed(3) + "</span>"
          : missingHtml(missReason);
        return (
          "<tr>" +
            "<td><strong>" + esc(t.penetrating_cpa_name) + "</strong></td>" +
            "<td>" + esc(t.amide_modulator_name) + "</td>" +
            '<td class="mono">' + numOrMissing(t.ln_gamma_cpa_253k, 3, missReason) + "</td>" +
            '<td class="mono">' + numOrMissing(t.ln_gamma_amide_253k, 3, missReason) + "</td>" +
            '<td class="mono">' + deltaHtml + "</td>" +
            '<td class="mono">' + numOrMissing(t.water_activity_253k, 3, missReason) + "</td>" +
            '<td class="mono">' + numOrMissing(t.excess_gibbs_ge_rt_253k, 3, missReason) + "</td>" +
            '<td><div class="prov-row">' + badges.join("") + "</div></td>" +
          "</tr>"
        );
      }).join("");
    }

    setStageConsoleOutput(
      "s2-console-pre",
      "s2-log-badge",
      "s2-copy-feedback",
      res && res.console_log,
      "Stage 2 solvation complete (" + records.length + " binary records, " + ternRows.length + " ternary pairs)."
    );
    drawSigmaCanvas();
  }

  function classifyProfileSource(srcStr, fallbackProv) {
    if (!srcStr) return fallbackProv || "cosmo_sac_vt2005";
    const low = String(srcStr).toLowerCase();
    if (low in PROVENANCE) return low;
    if (low.indexOf("ud-2017") !== -1 || low.indexOf("ud_2017") !== -1) return "cosmo_sac_ud2017";
    if (low.indexOf("orca") !== -1) return "opencosmors_orca";
    return "cosmo_sac_vt2005";
  }

  function profileSourceBadge(r) {
    const prov = recordProvenance(r);
    if (prov === "pending_external_qc") return "";
    const src = pick(r, ["sigma_profile_source", "profile_source", "profile_provenance"]);
    const kind = classifyProfileSource(src, prov);
    return provBadge(kind, null, src || "");
  }

  function drawSigmaCanvas() {
    const canvas = $("sigma-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(rect.width || 880, 300);
    const cssH = Math.max(rect.height || 330, 220);
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const axisInk = "#2e3239";
    const gridInk = "rgba(20, 20, 20, 0.08)";
    const thresholdInk = "#b45309";
    const waterColor = "#0f766e";
    const soluteColor = "#141414";
    const narrow = cssW < 560;

    ctx.fillStyle = "#faf9f5";
    ctx.fillRect(0, 0, cssW, cssH);

    const pad = { left: narrow ? 58 : 70, right: 16, top: 34, bottom: 42 };
    const plotW = cssW - pad.left - pad.right;
    const plotH = cssH - pad.top - pad.bottom;

    const res = state.stage2Result;
    const records = getStage2Records();
    const profileEntries = getStage2ProfileEntries();
    const multiActive = Boolean(state.stage2InspectAll && canInspectAllStage2Profiles());
    const selIdx = parseInt($("stage2-compound-select").value, 10);
    const activeRec = !Number.isNaN(selIdx) && records[selIdx] ? records[selIdx] : null;
    if (activeRec) {
      const ocrsVal = lnGammaFor(activeRec, "opencosmors", "298k");
      $("s2-legend-solute").textContent = isNum(ocrsVal)
        ? activeRec.chemical_name + " (openCOSMO-RS 298 K: " + Number(ocrsVal).toFixed(3) + ")"
        : activeRec.chemical_name;
    } else {
      $("s2-legend-solute").textContent = "Selected candidate";
    }

    const singleLegend = $("s2-single-legend");
    if (singleLegend) singleLegend.hidden = multiActive;
    const singleSoluteItem = $("s2-legend-solute-item");
    if (singleSoluteItem) singleSoluteItem.hidden = multiActive;

    const multiLegend = $("s2-multi-legend");
    if (multiLegend) {
      multiLegend.hidden = !multiActive;
      if (multiActive) {
        const pendingCount = Math.max(0, records.length - profileEntries.length);
        const chips = [
          '<span class="multi-legend-chip is-static"><span class="multi-legend-swatch-water"></span><span>Water reference</span></span>'
        ];
        profileEntries.forEach(function (entry) {
          chips.push(
            '<button type="button" class="multi-legend-chip" data-s2-chip-idx="' + entry.idx +
              '" title="Click to inspect ' + esc(entry.rec.chemical_name) + ' individually">' +
              '<span class="multi-legend-swatch" style="background:' + entry.color + '"></span>' +
              "<span>" + esc(entry.rec.chemical_name) + "</span>" +
            "</button>"
          );
        });
        if (pendingCount > 0) {
          chips.push(
            '<span class="multi-legend-chip is-static muted-meta">+' + pendingCount + " pending ORCA .inp</span>"
          );
        }
        multiLegend.innerHTML = chips.join("");
      }
    }

    const sigmaGrid = res && Array.isArray(res.sigma_grid) ? res.sigma_grid : [];
    const waterProfile = res && Array.isArray(res.water_sigma_profile) ? res.water_sigma_profile : [];
    const soluteProfile = activeRec && Array.isArray(activeRec.sigma_profile) ? activeRec.sigma_profile : [];

    const provRow = $("s2-plot-provenance");
    const provParts = [];
    if (waterProfile.length > 0) {
      const wSrc = pick(res, ["water_profile_source", "water_sigma_profile_source"]);
      const wKind = classifyProfileSource(wSrc, "cosmo_sac_vt2005");
      provParts.push('<span class="muted-meta">Water:</span>' + provBadge(wKind, null, wSrc || ""));
    }
    if (multiActive) {
      provParts.push(
        '<span class="prov-badge prov-cosmosac">All ' + profileEntries.length + " Stage 1 profiles overlaid</span>"
      );
    } else if (activeRec && soluteProfile.length > 0) {
      provParts.push('<span class="muted-meta">' + esc(activeRec.chemical_name) + ":</span>" + profileSourceBadge(activeRec));
    }
    provRow.innerHTML = provParts.join(" ");

    const xMin = sigmaGrid.length > 0 ? Math.min(sigmaGrid[0], -0.025) : -0.025;
    const xMax = sigmaGrid.length > 0 ? Math.max(sigmaGrid[sigmaGrid.length - 1], 0.025) : 0.025;
    let yMax = 0;
    waterProfile.forEach(function (v) {
      if (isNum(v) && Number(v) > yMax) yMax = Number(v);
    });
    if (multiActive) {
      profileEntries.forEach(function (entry) {
        entry.rec.sigma_profile.forEach(function (v) {
          if (isNum(v) && Number(v) > yMax) yMax = Number(v);
        });
      });
    } else {
      soluteProfile.forEach(function (v) {
        if (isNum(v) && Number(v) > yMax) yMax = Number(v);
      });
    }
    yMax = yMax > 0 ? yMax * 1.12 : 1.0;

    function xToPx(sigma) {
      return pad.left + ((sigma - xMin) / (xMax - xMin)) * plotW;
    }
    function yToPx(pVal) {
      return pad.top + plotH - (Math.max(0, pVal) / yMax) * plotH;
    }

    const xNeg01 = xToPx(-0.01);
    const xPos01 = xToPx(0.01);
    ctx.fillStyle = "rgba(197, 155, 56, 0.06)";
    ctx.fillRect(pad.left, pad.top, xNeg01 - pad.left, plotH);
    ctx.fillStyle = "rgba(15, 118, 110, 0.05)";
    ctx.fillRect(xPos01, pad.top, pad.left + plotW - xPos01, plotH);

    ctx.strokeStyle = gridInk;
    ctx.lineWidth = 1;
    ctx.font = "11px 'Fraunces', Georgia, serif";
    ctx.fillStyle = axisInk;
    if (waterProfile.length > 0 || soluteProfile.length > 0 || (multiActive && profileEntries.length > 0)) {
      for (let g = 0; g <= 4; g++) {
        const val = (yMax * g) / 4;
        const py = yToPx(val);
        ctx.beginPath();
        ctx.moveTo(pad.left, py);
        ctx.lineTo(pad.left + plotW, py);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(val.toFixed(1), pad.left - 6, py + 4);
      }
    }

    const ticks = narrow ? [-0.02, 0.0, 0.02] : [-0.02, -0.01, 0.0, 0.01, 0.02];
    ticks.forEach(function (xv) {
      const px = xToPx(xv);
      ctx.beginPath();
      ctx.moveTo(px, pad.top + plotH);
      ctx.lineTo(px, pad.top + plotH + 5);
      ctx.strokeStyle = axisInk;
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText((xv > 0 ? "+" : "") + xv.toFixed(2), px, pad.top + plotH + 18);
    });

    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = thresholdInk;
    ctx.lineWidth = 1.3;
    [xNeg01, xPos01].forEach(function (px) {
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
    });
    ctx.restore();

    ctx.font = "600 11.5px 'Fraunces', Georgia, serif";
    ctx.fillStyle = axisInk;
    ctx.textAlign = "center";
    ctx.fillText(narrow ? "HBD" : "H-bond donor (< -0.01)", (pad.left + xNeg01) * 0.5, pad.top - 10);
    ctx.fillText("Nonpolar", (xNeg01 + xPos01) * 0.5, pad.top - 10);
    ctx.fillText(narrow ? "HBA" : "H-bond acceptor (> +0.01)", (xPos01 + pad.left + plotW) * 0.5, pad.top - 10);

    ctx.font = "11.5px 'Fraunces', Georgia, serif";
    ctx.fillText("sigma (e/A^2)", pad.left + plotW * 0.5, cssH - 6);
    ctx.save();
    ctx.translate(16, pad.top + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("P(sigma) (A^2)", 0, 0);
    ctx.restore();

    function drawCurve(profileArr, strokeCol, fillRgba, lineDash, lineWidthPx) {
      const n = Math.min(profileArr.length, sigmaGrid.length);
      if (n === 0) return;
      ctx.save();
      if (lineDash && lineDash.length > 0) ctx.setLineDash(lineDash);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const sx = xToPx(sigmaGrid[i]);
        const sy = yToPx(Number(profileArr[i]) || 0);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = lineWidthPx || 2.2;
      ctx.stroke();
      if (fillRgba) {
        ctx.setLineDash([]);
        ctx.lineTo(xToPx(sigmaGrid[n - 1]), pad.top + plotH);
        ctx.lineTo(xToPx(sigmaGrid[0]), pad.top + plotH);
        ctx.closePath();
        ctx.fillStyle = fillRgba;
        ctx.fill();
      }
      ctx.restore();
    }

    if (multiActive) {
      if (waterProfile.length > 0) drawCurve(waterProfile, waterColor, "rgba(15, 118, 110, 0.11)", [6, 4], 2.35);
      profileEntries.forEach(function (entry) {
        drawCurve(entry.rec.sigma_profile, entry.color, null, null, 1.95);
      });
    } else {
      if (waterProfile.length > 0) drawCurve(waterProfile, waterColor, "rgba(15, 118, 110, 0.14)", null, 2.2);
      if (soluteProfile.length > 0) drawCurve(soluteProfile, soluteColor, "rgba(20, 20, 20, 0.10)", null, 2.2);
    }

    ctx.textAlign = "center";
    if (!res) {
      ctx.fillStyle = axisInk;
      ctx.font = "13px 'Fraunces', Georgia, serif";
      ctx.fillText("Run Stage 2 to plot sigma profiles.", pad.left + plotW * 0.5, pad.top + plotH * 0.5);
    } else if (waterProfile.length === 0 && soluteProfile.length === 0 && (!multiActive || profileEntries.length === 0)) {
      ctx.fillStyle = thresholdInk;
      ctx.font = "600 12.5px 'Fraunces', Georgia, serif";
      ctx.fillText("No VT-2005 or ORCA sigma profiles found. Set VCW_VT2005_DIR or upload .orcacosmo files above.", pad.left + plotW * 0.5, pad.top + plotH * 0.5);
    } else if (!multiActive && activeRec && soluteProfile.length === 0) {
      ctx.fillStyle = thresholdInk;
      ctx.font = "600 12.5px 'Fraunces', Georgia, serif";
      ctx.fillText(activeRec.chemical_name + ": no cached profile yet (export ORCA 6 .inp below).", pad.left + plotW * 0.5, pad.top + 28);
    }

    const readout = $("sigma-hover-readout");
    const hasAnyPlotted = waterProfile.length > 0 || (multiActive ? profileEntries.length > 0 : soluteProfile.length > 0);
    if (state.sigmaHoverX !== null && sigmaGrid.length > 0 && hasAnyPlotted) {
      const clampedPx = Math.max(pad.left, Math.min(pad.left + plotW, state.sigmaHoverX));
      const hoverSigma = xMin + ((clampedPx - pad.left) / plotW) * (xMax - xMin);
      let nearestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < sigmaGrid.length; i++) {
        const d = Math.abs(sigmaGrid[i] - hoverSigma);
        if (d < bestDist) {
          bestDist = d;
          nearestIdx = i;
        }
      }
      const snapX = xToPx(sigmaGrid[nearestIdx]);
      ctx.save();
      ctx.strokeStyle = axisInk;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(snapX, pad.top);
      ctx.lineTo(snapX, pad.top + plotH);
      ctx.stroke();
      if (multiActive) {
        ctx.setLineDash([]);
        profileEntries.forEach(function (entry) {
          const pv = entry.rec.sigma_profile.length > nearestIdx ? Number(entry.rec.sigma_profile[nearestIdx]) : null;
          if (isNum(pv)) {
            ctx.beginPath();
            ctx.arc(snapX, yToPx(pv), 2.8, 0, Math.PI * 2);
            ctx.fillStyle = entry.color;
            ctx.fill();
          }
        });
      }
      ctx.restore();
      const wVal = waterProfile.length > nearestIdx ? waterProfile[nearestIdx] : null;
      if (multiActive) {
        const rankedAtSigma = profileEntries
          .map(function (entry) {
            const val = entry.rec.sigma_profile.length > nearestIdx ? Number(entry.rec.sigma_profile[nearestIdx]) : 0;
            return { name: entry.rec.chemical_name, val: isNum(val) ? val : 0 };
          })
          .sort(function (a, b) { return b.val - a.val; });
        const topSummary = rankedAtSigma.slice(0, 3).map(function (it) {
          return it.name + " (" + it.val.toFixed(3) + ")";
        }).join(", ");
        readout.textContent =
          "sigma = " + Number(sigmaGrid[nearestIdx]).toFixed(4) + " e/A^2 | water = " +
          (isNum(wVal) ? Number(wVal).toFixed(3) + " A^2" : "-") + " | Top at sigma: " + (topSummary || "-");
      } else {
        const sVal = soluteProfile.length > nearestIdx ? soluteProfile[nearestIdx] : null;
        readout.textContent =
          "sigma = " + Number(sigmaGrid[nearestIdx]).toFixed(4) + " e/A^2 | water P(sigma) = " +
          (isNum(wVal) ? Number(wVal).toFixed(3) + " A^2" : "-") + " | " +
          (activeRec ? activeRec.chemical_name : "candidate") + " P(sigma) = " + (isNum(sVal) ? Number(sVal).toFixed(3) + " A^2" : "-");
      }
    } else if (!res) {
      readout.textContent = "Move the cursor across the plot to read sigma and P(sigma) values.";
    } else if (multiActive) {
      readout.textContent =
        "Overlaying " + profileEntries.length + " Stage 1 candidate sigma profiles vs water. Move cursor across plot or click a compound chip above to isolate one molecule.";
    }
  }

  /* Stage 3: 3D conformers, viscosity & Gordon-Taylor Tg, live GROMACS EM, and concentrated cocktail NPT */
  function viscosityTierBadgeHtml(tier) {
    const t = String(tier || "").toLowerCase();
    if (t === "low") return '<span class="prov-badge prov-cosmosac">Low</span>';
    if (t === "moderate") return '<span class="prov-badge prov-orca">Moderate</span>';
    if (t === "high") return '<span class="prov-badge prov-pending">High</span>';
    if (t === "very_high") return '<span class="prov-badge prov-alert">Very high</span>';
    return missingHtml("Viscosity tier not computed.");
  }

  async function executeStage3() {
    if (blockIfWorkspaceBusy("Stage 3") || blockIfStageLockedByDownstream(3)) return false;
    if (!requireStagePrerequisites(3)) return false;
    if (isUsingBuiltInDemoCatalog()) {
      notifyDemoSampleExecution("Stage 3");
    }
    const activeRunId = state.stage1RunId;
    const activeS3Sig = currentStage3Signature();
    const payload = {
      candidates: stage1Candidates(),
      run_gmx_solvate: Boolean(state.systemStatus.gmxAvailable && state.systemStatus.isLocalhost)
    };
    return await runStage(3, "GROMACS & viscosity", "btn-run-stage3", "Running GROMACS EM & rheology...", "Run Stage 3 GROMACS & viscosity", "/api/pipeline/stage3", payload,
      function (res) {
        state.stage3Result = res;
        state.stage3ViewMode = "single";
        state.stage3ForRunId = activeRunId;
        state.stage3Signature = activeS3Sig;
        syncCocktailSoluteOptions();
        renderStage3Result(res);
        ensureViewer3dLoop();
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
        if (res && Array.isArray(res.deleted_engine_alert) && res.deleted_engine_alert.length > 0) {
          presentPreflightModal(
            { ready_to_work: true, deleted_optional: res.deleted_engine_alert },
            { fromError: true }
          );
        }
      },
      function (res) {
        const recs = (res && (res.records || res.results)) || [];
        const emCount = (res && res.summary && res.summary.gmx_em_count) || 0;
        return "Stage 3 complete: " + recs.length + " compounds analyzed" +
          (emCount > 0 ? " (" + emCount + " live GROMACS PME energy minimizations)." : ".");
      });
  }

  function getStage3Records() {
    if (!state.stage3Result) return [];
    return state.stage3Result.records || state.stage3Result.results || [];
  }

  function getActiveStage3Record() {
    const records = getStage3Records();
    const idx = parseInt($("stage3-compound-select").value, 10);
    if (!Number.isNaN(idx) && records[idx]) return records[idx];
    const saved = state.lastStage3SingleIdx || 0;
    if (records[saved]) return records[saved];
    return records[0] || null;
  }

  function getActiveViewer3dSubject() {
    if (state.stage3ViewMode === "cocktail" && state.stage3CocktailResult && state.stage3CocktailResult.viewer_3d) {
      return state.stage3CocktailResult;
    }
    return getActiveStage3Record();
  }

  function shellProvenance(r) {
    if (!r) return null;
    const p = pick(r, ["shell_provenance", "hydration_provenance", "water_provenance", "viewer_3d.shell_provenance", "viewer_3d.provenance"]);
    if (p) return p;
    return r.gmx_solvated ? "gromacs_solvate" : "display_placement_not_md";
  }

  function renderStage3TableRows() {
    const records = getStage3Records();
    const tbody = $("stage3-table-body");
    const activeIdx = parseInt($("stage3-compound-select").value, 10);
    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="9" class="empty-cell">No conformer records returned.</td></tr>';
      return;
    }
    tbody.innerHTML = records.map(function (r, idx) {
      const eInit = pick(r, ["energy_initial_kcal_mol", "energy_initial"]);
      const eMin = pick(r, ["energy_minimized_kcal_mol", "energy_minimized"]);
      const dE = pick(r, ["energy_delta_kcal_mol"]) ?? (isNum(eInit) && isNum(eMin) ? eMin - eInit : null);
      const shellCount = pick(r, ["water_molecules_in_box"]) ?? (r.viewer_3d && r.viewer_3d.shell_waters ? r.viewer_3d.shell_waters.length : null);
      const pureEta = r.pure_viscosity_298k_mpas;
      const pureCell = isNum(pureEta)
        ? esc(Number(pureEta).toFixed(2) + " mPa.s")
        : '<span class="muted-meta" title="Crystalline solid at 25 C; compare 40 wt% aqueous viscosity.">Solid (25 C)</span>';
      const aq40_25 = r.aq_viscosity_40wt_298k_mpas;
      const aq40_m20 = r.aq_viscosity_40wt_253k_mpas;
      const aqTip = (r.rheology_source ? r.rheology_source + " | " : "") + "-20 C VFT viscosity is an estimate (model_prediction).";
      const aqCell = isNum(aq40_25)
        ? '<span title="' + esc(aqTip) + '">' +
          esc(Number(aq40_25).toFixed(2) + " / " + (isNum(aq40_m20) ? Number(aq40_m20).toFixed(1) : "-") + " mPa.s") + "</span>"
        : missingHtml("Aqueous viscosity not computed.");
      const tgPure = r.tg_pure_c;
      const tg40 = r.tg_40wt_c;
      const tgTip = "Gordon-Taylor Tg estimate (model_prediction)." + (r.rheology_source ? (" " + r.rheology_source) : "");
      const tgCell = isNum(tgPure)
        ? '<span title="' + esc(tgTip) + '">' +
          esc((Number(tgPure) > 0 ? "+" : "") + Number(tgPure).toFixed(0) + " / " + (isNum(tg40) ? Number(tg40).toFixed(0) : "-") + " C") + "</span>"
        : missingHtml("Tg not computed.");
      const eint = pick(r, ["gmx_em_snapshot_solute_water_sr_kj_mol", "gmx_solute_water_interaction_kj_mol"]);
      const coulVal = pick(r, ["gmx_solute_water_coul_kj_mol", "gmx_coul_sr_cpa_sol_kj_mol"]);
      const ljVal = pick(r, ["gmx_solute_water_lj_kj_mol", "gmx_lj_sr_cpa_sol_kj_mol"]);
      const eintTip = isNum(eint)
        ? "EM-snapshot solute-water real-space energy (single minimized frame; PME reciprocal part excluded; not a hydration energy). Coul-SR = " + fmtNum(coulVal, 1) +
          " kJ/mol, LJ-SR = " + fmtNum(ljVal, 1) +
          " kJ/mol, EM E_pot = " + fmtNum(r.gmx_em_potential_kj_mol, 0) + " kJ/mol"
        : "";
      const eintCell = isNum(eint)
        ? '<span title="' + esc(eintTip) + '">' +
          esc(Number(eint).toFixed(1) + " kJ/mol") + "</span>"
        : missingHtml("Install GROMACS locally to run PME energy minimization and EM-snapshot solute-water real-space energy.");
      const mmffTip = isNum(eInit) && isNum(eMin)
        ? (r.force_field || "MMFF94") + " " + Number(eInit).toFixed(2) + " -> " + Number(eMin).toFixed(2) +
          " kcal/mol | Rg = " + fmtNum(r.radius_of_gyration_a, 2) + " A"
        : "Force field relaxation.";
      const mmffCell = isNum(dE)
        ? '<span title="' + esc(mmffTip) + '">' + esc(Number(dE).toFixed(2)) + "</span>"
        : missingHtml("Force field setup failed for this molecule.");
      const boxWatersCell = r.gmx_solvated && isNum(shellCount)
        ? '<span title="Initial packing density (gmx solvate, TIP4P template): ' + esc(fmtNum(r.gmx_box_density_g_l, 1)) + ' g/L | H-bonds < 2.9 A: ' + esc(r.hbond_contacts_2p9a ?? "-") + '">' +
          esc(shellCount) + "</span>"
        : missingHtml("Solute-only .gro box (install GROMACS locally to auto-pack explicit 4-site TIP4P/Ice waters).");
      const sp = shellProvenance(r);
      const spShort = r.gmx_em_converged ? "GROMACS PME EM" : (sp === "gromacs_solvate" ? "TIP4P/Ice (gmx)" : "Static pre-MD");
      const isSel = state.stage3ViewMode === "single" && (idx === activeIdx || (Number.isNaN(activeIdx) && idx === 0));
      return (
        '<tr class="s3-row-select' + (isSel ? " is-selected" : "") + '" data-s3-idx="' + idx + '">' +
          "<td><strong>" + esc(r.chemical_name) + "</strong></td>" +
          "<td>" + viscosityTierBadgeHtml(r.viscosity_tier) + "</td>" +
          '<td class="mono">' + pureCell + "</td>" +
          '<td class="mono">' + aqCell + "</td>" +
          '<td class="mono">' + tgCell + "</td>" +
          '<td class="mono">' + eintCell + "</td>" +
          '<td class="mono">' + mmffCell + "</td>" +
          '<td class="mono">' + boxWatersCell + "</td>" +
          "<td>" + provBadge(sp, spShort) + "</td>" +
        "</tr>"
      );
    }).join("");
  }

  function syncStage3CompoundSelectOptions() {
    const sel = $("stage3-compound-select");
    if (!sel) return;
    const records = getStage3Records();
    const curVal = String(sel.value || "");
    if (curVal !== "" && curVal !== "cocktail") {
      const parsed = parseInt(curVal, 10);
      if (!Number.isNaN(parsed) && parsed >= 0) {
        state.lastStage3SingleIdx = parsed;
      }
    }
    const isCocktail = Boolean(state.stage3ViewMode === "cocktail" && state.stage3CocktailResult);
    if (records.length === 0 && !isCocktail) {
      sel.innerHTML = '<option value="">No 3D conformers returned</option>';
      sel.value = "";
      return;
    }
    const opts = [];
    if (isCocktail) {
      opts.push('<option value="cocktail">Viewing cocktail box</option>');
    }
    records.forEach(function (r, idx) {
      const vTag = r.viscosity_tier ? (" | " + r.viscosity_tier.replace("_", " ") + " visc") : "";
      opts.push('<option value="' + idx + '">' + esc(r.chemical_name) + " (" + esc(r.force_field) + esc(vTag) + ")</option>");
    });
    sel.innerHTML = opts.join("");
    if (isCocktail) {
      sel.value = "cocktail";
    } else if (records.length > 0) {
      const idx = Math.min(Math.max(0, state.lastStage3SingleIdx || 0), records.length - 1);
      state.lastStage3SingleIdx = idx;
      sel.value = String(idx);
    }
  }

  function renderStage3Result(_res) {
    state.lastStage3SingleIdx = 0;
    syncStage3CompoundSelectOptions();
    renderStage3TableRows();
    syncSelectedStage3Details();
  }

  function renderStage3InspectorPanel() {
    const pre = $("s3-gmx-log-pre");
    const badge = $("s3-log-badge");
    const titleEl = $("s3-log-title");
    if (!pre) return;
    const isCocktail = state.stage3ViewMode === "cocktail" && state.stage3CocktailResult;
    const subj = isCocktail ? state.stage3CocktailResult : getActiveStage3Record();
    if (!subj) {
      if (titleEl) titleEl.textContent = "GROMACS console output";
      pre.textContent =
        "Run Stage 3 above to inspect the complete GROMACS solvation (gmx solvate), compilation (gmx grompp), Steepest-Descent PME energy minimization (gmx mdrun), and EM-snapshot solute-water real-space energy (gmx energy) console output.";
      if (badge) badge.textContent = "Waiting for Stage 3 run";
      return;
    }
    const label = isCocktail ? "Concentrated multi-solute cocktail (253.15 K)" : (subj.chemical_name || "Selected solute");
    if (titleEl) {
      titleEl.textContent = "GROMACS console output: " + label;
    }
    const tab = state.stage3InspectorTab || "log";
    let text = "";
    if (tab === "gro") {
      text = subj.gro_content || "# No .gro coordinates available.";
      if (badge) badge.textContent = subj.gro_filename || "box.gro";
    } else if (tab === "itp") {
      text = subj.itp_content || "# Multi-solute cocktail embeds per-solute [ moleculetype ] definitions directly inside the .top system topology tab.";
      if (badge) badge.textContent = subj.itp_filename || "ligand.itp";
    } else if (tab === "top") {
      text = subj.top_content || "# No .top topology available.";
      if (badge) badge.textContent = subj.top_filename || "topol.top";
    } else if (tab === "mdp") {
      text = subj.mdp_content || "# No .mdp deck available.";
      if (badge) badge.textContent = subj.mdp_filename || "equilibration.mdp";
    } else {
      text = subj.gmx_terminal_log ||
        (subj.gmx_solvated || subj.gmx_md_executed
          ? "# GROMACS completed without console diagnostics."
          : "# GROMACS binary not detected on PATH; showing deterministic pre-MD topology package.\n# Install GROMACS via the System check button in the top header to run live gmx solvate + gmx grompp + gmx mdrun.");
      const lineCount = text ? text.split(/\r?\n/).length : 0;
      if (badge) badge.textContent = lineCount + " console lines";
    }
    pre.textContent = text;
  }

  function setStage3InspectorTab(tabName) {
    state.stage3InspectorTab = tabName || "log";
    document.querySelectorAll("[data-s3-tab]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-s3-tab") === state.stage3InspectorTab);
    });
    const fb = $("s3-copy-feedback");
    if (fb) fb.textContent = "";
    renderStage3InspectorPanel();
  }

  function syncSelectedStage3Details(opts) {
    const options = opts || {};
    syncStage3CompoundSelectOptions();
    const rec = getActiveStage3Record();
    $("btn-download-gro").disabled = !rec || !rec.gro_content;
    $("btn-download-itp").disabled = !rec || !rec.itp_content;
    $("btn-download-top").disabled = !rec || !rec.top_content;
    $("btn-download-mdp").disabled = !rec || !rec.mdp_content;
    const provRow = $("s3-viewer-provenance");
    const capEl = $("s3-viewer-caption");

    renderStage3TableRows();

    if (state.stage3ViewMode === "cocktail" && state.stage3CocktailResult) {
      const ck = state.stage3CocktailResult;
      const comp = ck.composition_wt_pct || {};
      const parts = [];
      if (Number(comp.penetrating_cpa_pct) > 0) parts.push(comp.penetrating_cpa_name + " " + fmtNum(comp.penetrating_cpa_pct, 1) + "%");
      if (Number(comp.amide_modulator_pct) > 0) parts.push(comp.amide_modulator_name + " " + fmtNum(comp.amide_modulator_pct, 1) + "%");
      if (Number(comp.extracellular_sugar_pct) > 0) parts.push(comp.extracellular_sugar_name + " " + fmtNum(comp.extracellular_sugar_pct, 1) + "%");
      parts.push("Water " + fmtNum(comp.water_pct, 1) + "%");
      $("s3-viewer-title").textContent = "253.15 K concentrated cocktail box (" + fmtNum(ck.box_nm || 2.6, 2) + " nm)";
      if (capEl) {
        capEl.textContent =
          "Multi-solute periodic box: slate carbons = penetrating CPA, gold-amber carbons = amide modulator, violet carbons = extracellular sugar, teal = TIP4P/Ice waters.";
      }
      const emWarnHtml = ck.em_converged === false
        ? ' <span class="prov-badge prov-alert" title="Steepest-descent energy minimization did not reach Fmax tolerance before NPT.">EM not converged (Fmax ' + esc(fmtNum(ck.em_fmax_kj_mol_nm, 0)) + ")</span>"
        : "";
      provRow.innerHTML =
        '<span class="muted-meta">Cocktail:</span>' + provBadge(ck.gmx_md_executed ? "gromacs_solvate" : "display_placement_not_md",
          ck.gmx_md_executed ? "GROMACS 253.15 K short NPT" : "Pre-MD lattice",
          parts.join(" + ")) + emWarnHtml;
      if (!options.preserveShellRadius && $("s3-shell-radius") && parseFloat($("s3-shell-radius").value) < 6.5) {
        state.viewer3d.shellRadius = 6.5;
        $("s3-shell-radius").value = "6.5";
        $("s3-shell-radius-val").textContent = "6.5 A";
      }
    }

    if (!rec) {
      ["s3-m-visc", "s3-m-tg", "s3-m-eint", "s3-m-density", "s3-m-ff", "s3-m-rg", "s3-m-src"].forEach(function (id) {
        const el = $(id);
        if (el) el.textContent = "-";
      });
      $("s3-m-box").textContent = "3.0 x 3.0 x 3.0 nm";
      if (state.stage3ViewMode !== "cocktail") provRow.innerHTML = "";
      renderStage3InspectorPanel();
      drawViewer3dFrame();
      return;
    }

    const boxNm = fmtNum(rec.box_nm || 3.0, 1);
    const shellProv = shellProvenance(rec);
    if (state.stage3ViewMode !== "cocktail") {
      $("s3-viewer-title").textContent = (rec.gmx_em_converged ? "GROMACS PME-minimized 3D box: " : "3D conformer: ") + rec.chemical_name;
      if (capEl) {
        capEl.textContent =
          "Drag to rotate, scroll to zoom. Dashed teal lines mark polar solute-water hydrogen-bond contacts under 2.9 A.";
      }
      provRow.innerHTML =
        '<span class="muted-meta">Solute:</span>' + provBadge("computed_rdkit", "RDKit " + String(rec.force_field || "MMFF94") + " .itp") +
        ' <span class="muted-meta">Solvent:</span>' + provBadge(shellProv,
          rec.gmx_em_converged ? "TIP4P/Ice (gmx solvate + PME EM)" : (shellProv === "gromacs_solvate" ? "TIP4P/Ice (gmx solvate)" : null),
          shellProv === "display_placement_not_md"
            ? "Static geometric placement for pre-MD steric check; .itp/.top export includes 4-site TIP4P/Ice topology."
            : "4-site TIP4P/Ice box packed by gmx solvate and relaxed with Steepest-Descent PME energy minimization.");
    }

    $("s3-selected-meta").textContent =
      rec.canonical_smiles + " | " + (rec.atom_count_with_h || "-") + " atoms | " +
      (rec.viscosity_tier ? ("viscosity tier: " + rec.viscosity_tier.replace("_", " ")) : "") +
      " | " + (rec.water_model || "TIP4P/Ice");
    $("s3-m-visc").textContent = isNum(rec.aq_viscosity_40wt_298k_mpas)
      ? (fmtNum(rec.aq_viscosity_40wt_298k_mpas, 2) + " / " + fmtNum(rec.aq_viscosity_40wt_253k_mpas, 1) + " mPa.s")
      : "-";
    $("s3-m-visc").title = "-20 C VFT viscosity is an estimate (model_prediction). " + (rec.rheology_source || "");
    const pureTxt = isNum(rec.pure_viscosity_298k_mpas) ? (fmtNum(rec.pure_viscosity_298k_mpas, 2) + " mPa.s") : "Solid";
    const tgTxt = isNum(rec.tg_pure_c) ? ((Number(rec.tg_pure_c) > 0 ? "+" : "") + fmtNum(rec.tg_pure_c, 0) + " C") : "-";
    $("s3-m-tg").textContent = pureTxt + " | " + tgTxt;
    $("s3-m-tg").title = "Gordon-Taylor Tg is an estimate (model_prediction). " + (rec.rheology_source || "");
    const recEsr = pick(rec, ["gmx_em_snapshot_solute_water_sr_kj_mol", "gmx_solute_water_interaction_kj_mol"]);
    $("s3-m-eint").textContent = isNum(recEsr)
      ? (fmtNum(recEsr, 1) + " kJ/mol")
      : (rec.gmx_solvated ? "Solvated" : "Pre-MD");
    $("s3-m-eint").title = isNum(recEsr)
      ? "EM-snapshot solute-water real-space energy (single minimized frame; PME reciprocal part excluded; not a hydration energy). Coul-SR = " +
        fmtNum(rec.gmx_solute_water_coul_kj_mol, 1) + " kJ/mol, LJ-SR = " + fmtNum(rec.gmx_solute_water_lj_kj_mol, 1) + " kJ/mol"
      : "EM-snapshot solute-water real-space energy requires local GROMACS.";
    $("s3-m-density").textContent = isNum(rec.water_molecules_in_box)
      ? (rec.water_molecules_in_box + " H2O" + (isNum(rec.gmx_box_density_g_l) ? (" (" + fmtNum(rec.gmx_box_density_g_l, 0) + " g/L)") : ""))
      : "Solute only";
    $("s3-m-density").title = "Initial packing density (gmx solvate, TIP4P template)";
    $("s3-m-ff").textContent = (rec.force_field || "-") + " (.itp/.top)";
    $("s3-m-ff").title = rec.force_field_note || "MMFF94-derived 12-6 approximation (LB mixing, AMBER 1-4 scaling; stretch-bend and out-of-plane terms omitted)";
    $("s3-m-rg").textContent = isNum(rec.radius_of_gyration_a) ? fmtNum(rec.radius_of_gyration_a, 2) + " A" : "-";
    $("s3-m-box").textContent = boxNm + " x " + boxNm + " x " + boxNm + " nm";
    $("s3-m-src").textContent = rec.gmx_em_converged
      ? "GROMACS PME EM"
      : (shellProv === "gromacs_solvate" ? "TIP4P/Ice (gmx)" : "Static pre-MD");
    renderStage3InspectorPanel();
    drawViewer3dFrame();
  }

  function getActiveS3ExtraSolutes() {
    if (!Array.isArray(state.s3CocktailExtraSolutes)) return [];
    return state.s3CocktailExtraSolutes.filter(function (it) {
      return it && Number(it.pct) > 0 && it.name && it.name !== "None";
    });
  }

  function syncCocktailWaterLabel() {
    const cpa = Math.max(0, parseFloat(($("s3-ck-cpa-pct") && $("s3-ck-cpa-pct").value) || "0") || 0);
    const am = Math.max(0, parseFloat(($("s3-ck-amide-pct") && $("s3-ck-amide-pct").value) || "0") || 0);
    const sug = Math.max(0, parseFloat(($("s3-ck-sugar-pct") && $("s3-ck-sugar-pct").value) || "0") || 0);
    const extras = getActiveS3ExtraSolutes();
    const extra = Number(extras.reduce(function (acc, it) { return acc + (Number(it.pct) || 0); }, 0).toFixed(1));
    const wat = Number((100.0 - cpa - am - sug - extra).toFixed(1));
    const lbl = $("s3-ck-water-lbl");
    if (lbl) {
      if (extra > 0) {
        const extraNames = extras.map(function (it) { return it.name + " " + Number(it.pct).toFixed(1) + "%"; }).join(" + ");
        lbl.textContent = "+ " + extraNames + ", Water " + wat.toFixed(1) + "%";
      } else {
        lbl.textContent = "Water " + wat.toFixed(1) + "%";
      }
      lbl.className = "mono " + (wat < 5.0 ? "accent-crimson" : "");
    }
    return { cpa: cpa, am: am, sug: sug, extra: extra, wat: wat };
  }

  function pruneConflictingS3ExtraSolutes(cpaPct, amPct, sugPct) {
    if (!Array.isArray(state.s3CocktailExtraSolutes) || state.s3CocktailExtraSolutes.length === 0) return;
    const activeNames = new Set();
    const activeSmiles = new Set();
    [
      ["s3-ck-cpa-select", cpaPct],
      ["s3-ck-amide-select", amPct],
      ["s3-ck-sugar-select", sugPct]
    ].forEach(function (pair) {
      const sel = $(pair[0]);
      const pct = Number(pair[1] || 0);
      if (!sel || !sel.value || sel.value === "None" || pct <= 0) return;
      activeNames.add(String(sel.value).trim().toLowerCase());
      const smi = selectedOptionSmiles(pair[0], sel.value);
      if (smi) activeSmiles.add(String(smi).trim());
    });
    if (activeNames.size === 0 && activeSmiles.size === 0) return;
    state.s3CocktailExtraSolutes = state.s3CocktailExtraSolutes.filter(function (it) {
      if (!it || Number(it.pct) <= 0 || !it.name || it.name === "None") return false;
      const nm = String(it.name).trim().toLowerCase();
      const smi = String(it.smiles || "").trim();
      if (activeNames.has(nm)) return false;
      if (smi && activeSmiles.has(smi)) return false;
      return true;
    });
  }

  function handleCocktailBuilderInput(changedId, evType) {
    let cpa = Math.max(0, parseFloat(($("s3-ck-cpa-pct") && $("s3-ck-cpa-pct").value) || "0") || 0);
    let am = Math.max(0, parseFloat(($("s3-ck-amide-pct") && $("s3-ck-amide-pct").value) || "0") || 0);
    let sug = Math.max(0, parseFloat(($("s3-ck-sugar-pct") && $("s3-ck-sugar-pct").value) || "0") || 0);
    pruneConflictingS3ExtraSolutes(cpa, am, sug);
    const extra = getActiveS3ExtraSolutes().reduce(function (acc, it) { return acc + (Number(it.pct) || 0); }, 0);

    if (changedId === "s3-ck-cpa-pct") {
      if (cpa > 0) ensureNonEmptySoluteSelected("s3-ck-cpa-select");
      else if (evType === "change") {
        if ($("s3-ck-cpa-select")) $("s3-ck-cpa-select").value = "None";
        if ($("s3-ck-cpa-pct")) $("s3-ck-cpa-pct").value = "0.0";
      }
    }
    if (changedId === "s3-ck-amide-pct") {
      if (am > 0) ensureNonEmptySoluteSelected("s3-ck-amide-select");
      else if (evType === "change") {
        if ($("s3-ck-amide-select")) $("s3-ck-amide-select").value = "None";
        if ($("s3-ck-amide-pct")) $("s3-ck-amide-pct").value = "0.0";
      }
    }
    if (changedId === "s3-ck-sugar-pct") {
      if (sug > 0) ensureNonEmptySoluteSelected("s3-ck-sugar-select");
      else if (evType === "change") {
        if ($("s3-ck-sugar-select")) $("s3-ck-sugar-select").value = "None";
        if ($("s3-ck-sugar-pct")) $("s3-ck-sugar-pct").value = "0.0";
      }
    }

    if (changedId === "s3-ck-cpa-select" && $("s3-ck-cpa-select")) {
      if ($("s3-ck-cpa-select").value === "None") {
        cpa = 0;
        $("s3-ck-cpa-pct").value = "0.0";
      } else if (cpa <= 0) {
        const room = Math.max(0, 95.0 - extra - am - sug);
        if (room >= 0.5) {
          cpa = Math.min(20.0, room);
        } else if (am >= sug && am >= 5.0) {
          am -= 5.0;
          $("s3-ck-amide-pct").value = am.toFixed(1);
          cpa = 5.0;
        } else if (sug >= 5.0) {
          sug -= 5.0;
          $("s3-ck-sugar-pct").value = sug.toFixed(1);
          cpa = 5.0;
        }
        $("s3-ck-cpa-pct").value = cpa.toFixed(1);
      }
    }
    if (changedId === "s3-ck-amide-select" && $("s3-ck-amide-select")) {
      if ($("s3-ck-amide-select").value === "None") {
        am = 0;
        $("s3-ck-amide-pct").value = "0.0";
      } else if (am <= 0) {
        const room = Math.max(0, 95.0 - extra - cpa - sug);
        if (room >= 0.5) {
          am = Math.min(10.0, room);
        } else if (cpa >= sug && cpa >= 5.0) {
          cpa -= 5.0;
          $("s3-ck-cpa-pct").value = cpa.toFixed(1);
          am = 5.0;
        } else if (sug >= 5.0) {
          sug -= 5.0;
          $("s3-ck-sugar-pct").value = sug.toFixed(1);
          am = 5.0;
        }
        $("s3-ck-amide-pct").value = am.toFixed(1);
      }
    }
    if (changedId === "s3-ck-sugar-select" && $("s3-ck-sugar-select")) {
      if ($("s3-ck-sugar-select").value === "None") {
        sug = 0;
        $("s3-ck-sugar-pct").value = "0.0";
      } else if (sug <= 0) {
        const room = Math.max(0, 95.0 - extra - cpa - am);
        if (room >= 0.5) {
          sug = Math.min(6.0, room);
        } else if (cpa >= am && cpa >= 5.0) {
          cpa -= 5.0;
          $("s3-ck-cpa-pct").value = cpa.toFixed(1);
          sug = 5.0;
        } else if (am >= 5.0) {
          am -= 5.0;
          $("s3-ck-amide-pct").value = am.toFixed(1);
          sug = 5.0;
        }
        $("s3-ck-sugar-pct").value = sug.toFixed(1);
      }
    }

    pruneConflictingS3ExtraSolutes(cpa, am, sug);

    if ($("s3-cocktail-preset") && $("s3-cocktail-preset").value !== "stage4_active") {
      $("s3-cocktail-preset").value = "stage4_active";
    }
    syncCocktailWaterLabel();
  }

  function syncCocktailSoluteOptions() {
    const palettes = buildCustomPourPalettes();
    const pickInList = function (list, curVal, fallbackName) {
      if (curVal && list.some(function (it) { return it.name === curVal; })) return curVal;
      if (fallbackName && list.some(function (it) { return it.name === fallbackName; })) return fallbackName;
      return list[0] ? list[0].name : "None";
    };
    populateSoluteSelect("s3-ck-cpa-select", palettes.cpa, pickInList(palettes.cpa, $("s3-ck-cpa-select") && $("s3-ck-cpa-select").value, "Dimethyl sulfoxide"));
    populateSoluteSelect("s3-ck-amide-select", palettes.amide, pickInList(palettes.amide, $("s3-ck-amide-select") && $("s3-ck-amide-select").value, "Formamide"));
    populateSoluteSelect("s3-ck-sugar-select", palettes.sugar, pickInList(palettes.sugar, $("s3-ck-sugar-select") && $("s3-ck-sugar-select").value, "D-(+)-Trehalose"));
    if ($("s3-ck-cpa-select") && $("s3-ck-cpa-select").value === "None" && $("s3-ck-cpa-pct")) $("s3-ck-cpa-pct").value = "0.0";
    if ($("s3-ck-amide-select") && $("s3-ck-amide-select").value === "None" && $("s3-ck-amide-pct")) $("s3-ck-amide-pct").value = "0.0";
    if ($("s3-ck-sugar-select") && $("s3-ck-sugar-select").value === "None" && $("s3-ck-sugar-pct")) $("s3-ck-sugar-pct").value = "0.0";
    syncCocktailWaterLabel();
  }

  function applyCocktailPreset(presetKey) {
    syncCocktailSoluteOptions();
    if (presetKey === "trehalose_glass") {
      populateSoluteSelect("s3-ck-cpa-select", buildCustomPourPalettes().cpa, "Dimethyl sulfoxide");
      populateSoluteSelect("s3-ck-amide-select", buildCustomPourPalettes().amide, "Formamide");
      populateSoluteSelect("s3-ck-sugar-select", buildCustomPourPalettes().sugar, "D-(+)-Trehalose");
      $("s3-ck-cpa-pct").value = "24.0";
      $("s3-ck-amide-pct").value = "14.0";
      $("s3-ck-sugar-pct").value = "6.0";
      state.s3CocktailExtraSolutes = [];
    } else if (presetKey === "amide_low_visc") {
      populateSoluteSelect("s3-ck-cpa-select", buildCustomPourPalettes().cpa, "Ethylene glycol");
      populateSoluteSelect("s3-ck-amide-select", buildCustomPourPalettes().amide, "Formamide");
      populateSoluteSelect("s3-ck-sugar-select", buildCustomPourPalettes().sugar, "None");
      $("s3-ck-cpa-pct").value = "30.0";
      $("s3-ck-amide-pct").value = "18.0";
      $("s3-ck-sugar-pct").value = "0.0";
      state.s3CocktailExtraSolutes = [];
    } else if (presetKey === "high_visc_syrup") {
      populateSoluteSelect("s3-ck-cpa-select", buildCustomPourPalettes().cpa, "Glycerol");
      populateSoluteSelect("s3-ck-amide-select", buildCustomPourPalettes().amide, "None");
      populateSoluteSelect("s3-ck-sugar-select", buildCustomPourPalettes().sugar, "Sucrose");
      $("s3-ck-cpa-pct").value = "42.0";
      $("s3-ck-amide-pct").value = "0.0";
      $("s3-ck-sugar-pct").value = "10.0";
      state.s3CocktailExtraSolutes = [];
    } else if (presetKey === "stage4_active") {
      const cpaPct = parseFloat(($("pour-cpa") && $("pour-cpa").value) || "0") || 0;
      const cpa2Pct = parseFloat(($("pour-cpa2") && $("pour-cpa2").value) || "0") || 0;
      const cpa2Name = ($("pour-cpa2-select") && $("pour-cpa2-select").value) || "None";
      const amPct = parseFloat(($("pour-amide") && $("pour-amide").value) || "0") || 0;
      const sugPct = parseFloat(($("pour-sugar") && $("pour-sugar").value) || "0") || 0;
      const activeWell = getWellById(state.selectedWellId);
      state.s3CocktailExtraSolutes = [];
      if (cpaPct + cpa2Pct + amPct + sugPct > 0.5) {
        let s3Cpa = cpaPct;
        let s3Cpa2 = (cpa2Pct > 0 && cpa2Name !== "None") ? cpa2Pct : 0;
        let s3Am = amPct;
        let s3Sug = sugPct;
        if (s3Cpa + s3Cpa2 + s3Am + s3Sug > 95.0) {
          const scale = 95.0 / (s3Cpa + s3Cpa2 + s3Am + s3Sug);
          s3Cpa = Number((s3Cpa * scale).toFixed(1));
          s3Cpa2 = Number((s3Cpa2 * scale).toFixed(1));
          s3Am = Number((s3Am * scale).toFixed(1));
          s3Sug = Math.max(0, Number((95.0 - s3Cpa - s3Cpa2 - s3Am).toFixed(1)));
        }
        populateSoluteSelect("s3-ck-cpa-select", buildCustomPourPalettes().cpa, ($("pour-cpa-select") && $("pour-cpa-select").value) || "None");
        populateSoluteSelect("s3-ck-amide-select", buildCustomPourPalettes().amide, ($("pour-amide-select") && $("pour-amide-select").value) || "None");
        populateSoluteSelect("s3-ck-sugar-select", buildCustomPourPalettes().sugar, ($("pour-sugar-select") && $("pour-sugar-select").value) || "None");
        $("s3-ck-cpa-pct").value = s3Cpa.toFixed(1);
        $("s3-ck-amide-pct").value = s3Am.toFixed(1);
        $("s3-ck-sugar-pct").value = s3Sug.toFixed(1);
        if (s3Cpa2 > 0 && cpa2Name !== "None") {
          state.s3CocktailExtraSolutes = [{
            name: cpa2Name,
            smiles: selectedOptionSmiles("pour-cpa2-select", cpa2Name),
            pct: s3Cpa2,
            role: "penetrating"
          }];
        }
      } else if (activeWell) {
        populateSoluteSelect("s3-ck-cpa-select", buildCustomPourPalettes().cpa, activeWell.penetrating_cpa_name || "None");
        populateSoluteSelect("s3-ck-amide-select", buildCustomPourPalettes().amide, activeWell.amide_modulator_name || "None");
        populateSoluteSelect("s3-ck-sugar-select", buildCustomPourPalettes().sugar, activeWell.extracellular_sugar_name || "None");
        $("s3-ck-cpa-pct").value = Number(activeWell.penetrating_cpa_pct || 0).toFixed(1);
        $("s3-ck-amide-pct").value = Number(activeWell.amide_modulator_pct || 0).toFixed(1);
        $("s3-ck-sugar-pct").value = Number(activeWell.extracellular_sugar_pct || 0).toFixed(1);
        if (Array.isArray(activeWell.extra_solutes) && activeWell.extra_solutes.length > 0) {
          state.s3CocktailExtraSolutes = activeWell.extra_solutes
            .filter(function (ex) { return ex && Number(ex.pct) > 0 && ex.name && ex.name !== "None"; })
            .map(function (ex) {
              return {
                name: String(ex.name),
                smiles: String(ex.smiles || ""),
                pct: Number(Number(ex.pct).toFixed(1)),
                role: String(ex.role || "penetrating")
              };
            });
        }
      }
    } else {
      state.s3CocktailExtraSolutes = [];
    }
    syncCocktailWaterLabel();
  }

  function renderCocktailResult(ck, opts) {
    if (!ck) return;
    const options = opts || {};
    $("s3-ck-tier").innerHTML = viscosityTierBadgeHtml(ck.viscosity_tier);
    $("s3-ck-visc").textContent =
      fmtNum(ck.est_viscosity_298k_mpas, 2) + " / " + fmtNum(ck.est_viscosity_253k_mpas, 1) + " mPa.s";
    $("s3-ck-visc").title = (ck.pipetting_note ? ck.pipetting_note + " " : "") + "-20 C VFT viscosity is an estimate (model_prediction).";
    $("s3-ck-tg").textContent = fmtNum(ck.est_tg_c, 1) + " C";
    $("s3-ck-tg").title = "Multi-component Gordon-Taylor Tg estimate (model_prediction).";
    if (isNum(ck.npt_density_kg_m3)) {
      const driftTxt = isNum(ck.npt_density_drift_kg_m3)
        ? (", drift " + (Number(ck.npt_density_drift_kg_m3) >= 0 ? "+" : "") + fmtNum(ck.npt_density_drift_kg_m3, 1))
        : "";
      $("s3-ck-density").textContent = fmtNum(ck.npt_density_kg_m3, 1) + " kg/m^3 (short NPT" + driftTxt + ")";
    } else {
      $("s3-ck-density").textContent = "Pre-MD lattice";
    }
    $("s3-ck-density").title = ck.density_note || "Box density after short NPT (<= 5 ps, not equilibrated; not a material property).";
    const countsObj = ck.molecule_counts || {};
    const actualWt = ck.actual_box_wt_pct || {};
    const compTarget = ck.composition_wt_pct || {};
    const targetByName = {};
    if (Number(compTarget.penetrating_cpa_pct) > 0 && compTarget.penetrating_cpa_name) {
      targetByName[compTarget.penetrating_cpa_name] = Number(compTarget.penetrating_cpa_pct);
    }
    if (Number(compTarget.amide_modulator_pct) > 0 && compTarget.amide_modulator_name) {
      targetByName[compTarget.amide_modulator_name] = Number(compTarget.amide_modulator_pct);
    }
    if (Number(compTarget.extracellular_sugar_pct) > 0 && compTarget.extracellular_sugar_name) {
      targetByName[compTarget.extracellular_sugar_name] = Number(compTarget.extracellular_sugar_pct);
    }
    if (Array.isArray(compTarget.extra_solutes)) {
      compTarget.extra_solutes.forEach(function (ex) {
        if (ex && Number(ex.pct) > 0 && ex.name) {
          targetByName[ex.name] = Number(ex.pct);
        }
      });
    }
    if (isNum(compTarget.water_pct)) {
      targetByName["TIP4P/Ice H2O"] = Number(compTarget.water_pct);
    }
    const countBits = Object.keys(countsObj).map(function (k) {
      const act = actualWt[k];
      const tgt = targetByName[k];
      const wtInfo = isNum(act) && isNum(tgt) ? (" (" + fmtNum(act, 1) + "% vs " + fmtNum(tgt, 1) + "%)") : "";
      return countsObj[k] + " " + k + wtInfo;
    });
    const actualWtBits = Object.keys(actualWt).map(function (k) {
      return k + " " + fmtNum(actualWt[k], 1) + "%";
    });
    $("s3-ck-counts").textContent = countBits.join(" + ") || "-";
    $("s3-ck-counts").title = countBits.join(" + ") +
      (actualWtBits.length > 0 ? (" | Packed box wt%: " + actualWtBits.join(" + ")) : "");
    const epotBase = isNum(ck.npt_potential_kj_mol)
      ? (fmtNum(ck.npt_potential_kj_mol, 0) + " kJ/mol (" + fmtNum(ck.npt_temp_k ?? ck.npt_temperature_k, 1) + " K)")
      : (isNum(ck.em_potential_kj_mol) ? (fmtNum(ck.em_potential_kj_mol, 0) + " kJ/mol (EM)") : "Pre-MD");
    if (ck.em_converged === false) {
      $("s3-ck-epot").innerHTML =
        esc(epotBase) + ' <span class="prov-badge prov-alert">EM not converged (Fmax ' + esc(fmtNum(ck.em_fmax_kj_mol_nm, 0)) + ")</span>";
    } else {
      $("s3-ck-epot").textContent = epotBase;
    }
    const pTxt = isNum(ck.npt_pressure_bar) ? ("Mean P = " + fmtNum(ck.npt_pressure_bar, 1) + " bar") : "";
    const durTxt = isNum(ck.npt_duration_ps) && Number(ck.npt_duration_ps) > 0 ? (fmtNum(ck.npt_duration_ps, 2) + " ps short NPT") : "";
    $("s3-ck-epot").title = [durTxt, pTxt, ck.force_field_note || ""].filter(Boolean).join(" | ");

    $("btn-view-cocktail-3d").disabled = false;
    $("btn-dl-cocktail-gro").disabled = !ck.gro_content;
    $("btn-dl-cocktail-top").disabled = !ck.top_content;
    if (!options.skipViewSwitch) {
      state.stage3ViewMode = "cocktail";
      syncSelectedStage3Details();
    }
  }

  async function executeCocktailSimulation() {
    if (blockIfWorkspaceBusy("Stage 3")) return false;
    if (!requireStagePrerequisites(3)) return false;
    const pcts = syncCocktailWaterLabel();
    if (pcts.cpa + pcts.am + pcts.sug + pcts.extra <= 0.1) {
      showBanner("Add at least one non-water solute (> 0 wt%) to simulate a concentrated recipe.", "error");
      return false;
    }
    if (pcts.wat < 5.0) {
      showBanner("Keep at least 5.0 wt% water so total solute + water balances to 100.0 wt%.", "error");
      return false;
    }
    let cpaName = ($("s3-ck-cpa-select") && $("s3-ck-cpa-select").value) || "None";
    let amName = ($("s3-ck-amide-select") && $("s3-ck-amide-select").value) || "None";
    let sugName = ($("s3-ck-sugar-select") && $("s3-ck-sugar-select").value) || "None";
    if (pcts.cpa > 0 && cpaName === "None") {
      showBanner("Choose a penetrating CPA in the dropdown or set its wt% to 0.0.", "error");
      return false;
    }
    if (pcts.am > 0 && amName === "None") {
      showBanner("Choose an amide modulator in the dropdown or set its wt% to 0.0.", "error");
      return false;
    }
    if (pcts.sug > 0 && sugName === "None") {
      showBanner("Choose an extracellular sugar in the dropdown or set its wt% to 0.0.", "error");
      return false;
    }
    if (pcts.cpa <= 0) {
      cpaName = "None";
      if ($("s3-ck-cpa-select")) $("s3-ck-cpa-select").value = "None";
    }
    if (pcts.am <= 0) {
      amName = "None";
      if ($("s3-ck-amide-select")) $("s3-ck-amide-select").value = "None";
    }
    if (pcts.sug <= 0) {
      sugName = "None";
      if ($("s3-ck-sugar-select")) $("s3-ck-sugar-select").value = "None";
    }
    if (isUsingBuiltInDemoCatalog()) {
      notifyDemoSampleExecution("Stage 3 GROMACS");
    }

    const btn = $("btn-run-cocktail-md");
    state.cocktailBusy = true;
    setBusyTask(3, "253.15 K cocktail MD");
    syncStageFlowButtons();
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Simulating 253 K NPT...";
    }
    showBanner("", "");
    try {
      const canRunMd = Boolean(state.systemStatus.isLocalhost && state.systemStatus.gmxAvailable);
      const activeExtras = getActiveS3ExtraSolutes();
      const ckBody = {
        penetrating_cpa_name: cpaName,
        penetrating_cpa_smiles: cpaName !== "None" ? selectedOptionSmiles("s3-ck-cpa-select", cpaName) : "",
        penetrating_cpa_pct: pcts.cpa,
        amide_modulator_name: amName,
        amide_modulator_smiles: amName !== "None" ? selectedOptionSmiles("s3-ck-amide-select", amName) : "",
        amide_modulator_pct: pcts.am,
        extracellular_sugar_name: sugName,
        extracellular_sugar_smiles: sugName !== "None" ? selectedOptionSmiles("s3-ck-sugar-select", sugName) : "",
        extracellular_sugar_pct: pcts.sug,
        water_pct: pcts.wat,
        box_nm: 2.6,
        npt_steps: 250,
        run_gmx_md: canRunMd,
        candidates: stage1Candidates()
      };
      if (activeExtras.length > 0) {
        ckBody.extra_solutes = activeExtras;
      }
      const res = await apiFetch("/api/pipeline/stage3/cocktail-md", {
        method: "POST",
        body: ckBody
      });
      state.stage3CocktailResult = res;
      state.stage3CocktailForRunId = state.stage1RunId;
      renderCocktailResult(res);
      refreshOpenCodeDrawerLiveScript();
      ensureViewer3dLoop();
      saveWorkspaceSnapshotNow();
      showBanner(
        res.gmx_md_executed
          ? ("Concentrated 253.15 K GROMACS NPT complete: " + res.total_solute_molecules + " solute molecules + " +
             res.water_molecules_in_box + " TIP4P/Ice waters (eta_25C = " + fmtNum(res.est_viscosity_298k_mpas, 2) +
             " mPa.s, Tg = " + fmtNum(res.est_tg_c, 1) + " C).")
          : ("Prepared concentrated recipe box and rheology (eta_25C = " + fmtNum(res.est_viscosity_298k_mpas, 2) +
             " mPa.s, Tg = " + fmtNum(res.est_tg_c, 1) + " C)."),
        "ok"
      );
      return true;
    } catch (err) {
      if (!isQuietError(err)) showBanner(err.message, "error");
      return false;
    } finally {
      state.cocktailBusy = false;
      clearBusyTask();
      syncStageFlowButtons();
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Simulate recipe in GROMACS (253 K)";
      }
    }
  }

  const ATOM_PALETTE = {
    C: { fill: "#374151", r: 7.4 },
    O: { fill: "#dc2626", r: 6.9 },
    N: { fill: "#2563eb", r: 7.0 },
    S: { fill: "#d97706", r: 8.2 },
    P: { fill: "#ea580c", r: 8.0 },
    F: { fill: "#10b981", r: 6.4 },
    Cl: { fill: "#059669", r: 7.8 },
    H: { fill: "#cbd5e1", r: 4.3 }
  };

  function rotatePoint3d(x, y, z, rx, ry) {
    const cosY = Math.cos(ry);
    const sinY = Math.sin(ry);
    const x1 = x * cosY + z * sinY;
    const z1 = -x * sinY + z * cosY;
    const cosX = Math.cos(rx);
    const sinX = Math.sin(rx);
    return { x: x1, y: y * cosX - z1 * sinX, z: y * sinX + z1 * cosX };
  }

  function drawViewer3dFrame() {
    const canvas = $("viewer3d-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(rect.width || 520, 260);
    const cssH = Math.max(rect.height || 370, 220);
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#faf9f5";
    ctx.fillRect(0, 0, cssW, cssH);

    const rec = getActiveViewer3dSubject();
    if (!rec || !rec.viewer_3d || !Array.isArray(rec.viewer_3d.solute_atoms) || rec.viewer_3d.solute_atoms.length === 0) {
      ctx.fillStyle = "#45484f";
      ctx.font = "13px 'Fraunces', Georgia, serif";
      ctx.textAlign = "center";
      ctx.fillText("Click Run Stage 3 GROMACS & viscosity to inspect 3D hydration geometry.", cssW * 0.5, cssH * 0.5);
      $("s3-hbond-count").textContent = "0 H-bonds < 2.9 A";
      return;
    }

    const v3 = rec.viewer_3d;
    const isCocktailBox = Boolean(v3.is_cocktail);
    const rawAtoms = v3.solute_atoms;
    const rawBonds = v3.solute_bonds || [];
    const rawWaters = v3.shell_waters || [];

    let cx0 = 0;
    let cy0 = 0;
    let cz0 = 0;
    for (let i = 0; i < rawAtoms.length; i++) {
      cx0 += rawAtoms[i][1];
      cy0 += rawAtoms[i][2];
      cz0 += rawAtoms[i][3];
    }
    cx0 /= rawAtoms.length;
    cy0 /= rawAtoms.length;
    cz0 /= rawAtoms.length;

    let maxExtent = 3.5;
    for (let i = 0; i < rawAtoms.length; i++) {
      const dxE = rawAtoms[i][1] - cx0;
      const dyE = rawAtoms[i][2] - cy0;
      const dzE = rawAtoms[i][3] - cz0;
      const distE = Math.sqrt(dxE * dxE + dyE * dyE + dzE * dzE);
      if (distE > maxExtent) maxExtent = distE;
    }

    const polar = new Array(rawAtoms.length).fill(false);
    for (let i = 0; i < rawAtoms.length; i++) {
      const el = String(rawAtoms[i][0]);
      if (el === "O" || el === "N" || el === "F" || el === "S") polar[i] = true;
    }
    for (let b = 0; b < rawBonds.length; b++) {
      const i = rawBonds[b][0];
      const j = rawBonds[b][1];
      if (!rawAtoms[i] || !rawAtoms[j]) continue;
      const eli = String(rawAtoms[i][0]);
      const elj = String(rawAtoms[j][0]);
      if (eli === "H" && (elj === "O" || elj === "N" || elj === "S")) polar[i] = true;
      if (elj === "H" && (eli === "O" || eli === "N" || eli === "S")) polar[j] = true;
    }

    const baseScale = isCocktailBox ? Math.min(18.0, 145.0 / Math.max(maxExtent, 6.0)) : 27.0;
    const atomScale = isCocktailBox ? 0.62 : 1.0;
    const scale = baseScale * state.viewer3d.zoom * Math.min(1, cssW / 520);
    const centerX = cssW * 0.5;
    const centerY = cssH * 0.5;
    const fov = isCocktailBox ? 36.0 : 26.0;

    function project(pt) {
      const persp = fov / Math.max(6.0, fov - pt.z * 0.35);
      return { sx: centerX + pt.x * scale * persp, sy: centerY - pt.y * scale * persp, z: pt.z, persp: persp };
    }

    function toView(xyz) {
      const r = rotatePoint3d(xyz[0] - cx0, xyz[1] - cy0, xyz[2] - cz0, state.viewer3d.rotX, state.viewer3d.rotY);
      const p = project(r);
      return { wx: xyz[0], wy: xyz[1], wz: xyz[2], sx: p.sx, sy: p.sy, z: p.z, persp: p.persp };
    }

    const projSolute = rawAtoms.map(function (a) {
      const p = toView([a[1], a[2], a[3]]);
      p.el = String(a[0]);
      p.role = a[5] ? String(a[5]) : "";
      return p;
    });

    const visibleWaters = [];
    for (let w = 0; w < rawWaters.length; w++) {
      const entry = rawWaters[w];
      if (Number(entry[0]) <= state.viewer3d.shellRadius && entry[1] && entry[2] && entry[3]) {
        visibleWaters.push({ o: toView(entry[1]), h1: toView(entry[2]), h2: toView(entry[3]) });
      }
    }

    const hbonds = [];
    for (let i = 0; i < projSolute.length; i++) {
      if (!polar[i]) continue;
      const sa = projSolute[i];
      for (let w = 0; w < visibleWaters.length; w++) {
        const wm = visibleWaters[w];
        const targets = sa.el === "H" ? [wm.o] : [wm.o, wm.h1, wm.h2];
        for (let t = 0; t < targets.length; t++) {
          const wa = targets[t];
          const dx = sa.wx - wa.wx;
          const dy = sa.wy - wa.wy;
          const dz = sa.wz - wa.wz;
          const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (d >= 1.35 && d < 2.9) {
            hbonds.push({ a: sa, b: wa, z: (sa.z + wa.z) * 0.5 });
            break;
          }
        }
      }
    }
    $("s3-hbond-count").textContent = hbonds.length + " H-bonds < 2.9 A";

    const drawList = [];
    for (let b = 0; b < rawBonds.length; b++) {
      const a = projSolute[rawBonds[b][0]];
      const c = projSolute[rawBonds[b][1]];
      if (a && c) drawList.push({ kind: "solute_bond", z: (a.z + c.z) * 0.5, a: a, b: c, order: rawBonds[b][2] || 1 });
    }
    for (let w = 0; w < visibleWaters.length; w++) {
      const wm = visibleWaters[w];
      drawList.push({ kind: "water_stick", z: (wm.o.z + wm.h1.z) * 0.5, a: wm.o, b: wm.h1 });
      drawList.push({ kind: "water_stick", z: (wm.o.z + wm.h2.z) * 0.5, a: wm.o, b: wm.h2 });
      drawList.push({ kind: "water_atom", z: wm.o.z, p: wm.o, el: "O" });
      drawList.push({ kind: "water_atom", z: wm.h1.z, p: wm.h1, el: "H" });
      drawList.push({ kind: "water_atom", z: wm.h2.z, p: wm.h2, el: "H" });
    }
    if (state.viewer3d.showHbonds) {
      for (let h = 0; h < hbonds.length; h++) drawList.push({ kind: "hbond", z: hbonds[h].z, a: hbonds[h].a, b: hbonds[h].b });
    }
    for (let i = 0; i < projSolute.length; i++) {
      drawList.push({ kind: "solute_atom", z: projSolute[i].z, p: projSolute[i], el: projSolute[i].el });
    }
    drawList.sort(function (u, v) { return u.z - v.z; });

    for (let k = 0; k < drawList.length; k++) {
      const item = drawList[k];
      if (item.kind === "solute_bond") {
        const dx = item.b.sx - item.a.sx;
        const dy = item.b.sy - item.a.sy;
        const len = Math.sqrt(dx * dx + dy * dy) || 1;
        const nx = (-dy / len) * 2.6;
        const ny = (dx / len) * 2.6;
        ctx.strokeStyle = "#4b5563";
        ctx.lineCap = "round";
        ctx.beginPath();
        if (item.order >= 2) {
          ctx.lineWidth = 2.1;
          ctx.moveTo(item.a.sx + nx, item.a.sy + ny);
          ctx.lineTo(item.b.sx + nx, item.b.sy + ny);
          ctx.moveTo(item.a.sx - nx, item.a.sy - ny);
          ctx.lineTo(item.b.sx - nx, item.b.sy - ny);
        } else {
          ctx.lineWidth = 3.2;
          ctx.moveTo(item.a.sx, item.a.sy);
          ctx.lineTo(item.b.sx, item.b.sy);
        }
        ctx.stroke();
      } else if (item.kind === "water_stick") {
        ctx.strokeStyle = "rgba(100, 116, 139, 0.34)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(item.a.sx, item.a.sy);
        ctx.lineTo(item.b.sx, item.b.sy);
        ctx.stroke();
      } else if (item.kind === "hbond") {
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#0f766e";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(item.a.sx, item.a.sy);
        ctx.lineTo(item.b.sx, item.b.sy);
        ctx.stroke();
        ctx.restore();
      } else if (item.kind === "water_atom") {
        ctx.fillStyle = item.el === "O" ? "rgba(15, 118, 110, 0.58)" : "rgba(148, 163, 184, 0.65)";
        ctx.beginPath();
        ctx.arc(item.p.sx, item.p.sy, (item.el === "O" ? 4.0 : 2.5) * atomScale * item.p.persp, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const spec = ATOM_PALETTE[item.el] || { fill: "#4b5563", r: 7.0 };
        let fillColor = spec.fill;
        if (isCocktailBox && item.el === "C") {
          if (item.p.role === "amide_modulator") fillColor = "#b45309";
          else if (item.p.role === "extracellular_sugar") fillColor = "#7c3aed";
        }
        const rad = spec.r * atomScale * item.p.persp * Math.min(1.25, Math.max(0.8, state.viewer3d.zoom));
        const grad = ctx.createRadialGradient(item.p.sx - rad * 0.32, item.p.sy - rad * 0.32, rad * 0.1, item.p.sx, item.p.sy, rad);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.32, fillColor);
        grad.addColorStop(1, "#111827");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(item.p.sx, item.p.sy, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function ensureViewer3dLoop() {
    if (state.viewer3d.animHandle !== null || reducedMotion) return;
    function tick() {
      if (state.activeTab !== "stage3") {
        state.viewer3d.animHandle = null;
        return;
      }
      if (state.viewer3d.autoSpin && !state.viewer3d.dragging && (state.stage3Result || state.stage3CocktailResult)) {
        state.viewer3d.rotY += 0.0085;
        drawViewer3dFrame();
      }
      state.viewer3d.animHandle = requestAnimationFrame(tick);
    }
    state.viewer3d.animHandle = requestAnimationFrame(tick);
  }

  /* Stage 4: 96-well recipe generator, cooling preview animation, and cryovial */
  function viabilityAvailable() {
    const res = state.stage4Result;
    if (!res) return true;
    return res.viability_model_status !== "no_viability_data";
  }

  function predictedPhysicalState(prob, explicitState) {
    if (explicitState === "glass" || explicitState === "haze" || explicitState === "ice") {
      return explicitState;
    }
    if (!isNum(prob)) return "pending";
    const p = Number(prob);
    if (p >= 0.65) return "glass";
    if (p >= 0.38) return "haze";
    return "ice";
  }

  function wellRoleLabel(role) {
    if (role === "boundary_titration") return "Titration";
    if (role === "positive_control") return "Pos control";
    if (role === "ice_control") return "Ice control";
    return "Primary";
  }

  async function executeStage4() {
    if (blockIfWorkspaceBusy("Stage 4")) return false;
    if (!requireStagePrerequisites(4)) return false;
    let uploadedCsv = null;
    let notifiedDemo = false;
    if (state.stage4Mode === "upload") {
      uploadedCsv = $("s4-plate-csv-input").value.trim();
      if (!uploadedCsv) {
        state.userPlateUploaded = false;
        if (!state.demoData.samplePlateCsv) {
          await loadDemoDataBundle(false);
        }
        if (state.demoData.samplePlateCsv) {
          $("s4-plate-csv-input").value = state.demoData.samplePlateCsv;
          uploadedCsv = state.demoData.samplePlateCsv.trim();
          syncStage4PresetButtons();
          notifyDemoSampleExecution("Stage 4", "data/sample_96well_upload.csv");
          notifiedDemo = true;
        } else {
          showBanner("Paste or upload a lab plate CSV, or switch to Pre-lab recipe synthesis.", "error");
          return false;
        }
      } else if (!state.userPlateUploaded) {
        if (!state.demoData.samplePlateCsv) {
          await loadDemoDataBundle(false);
        }
        const upNorm = normCsv(uploadedCsv);
        const sampleNorm = normCsv(state.demoData.samplePlateCsv);
        const hopkinsNorm = normCsv(state.demoData.hopkinsCwrCsv);
        if (sampleNorm && upNorm === sampleNorm) {
          notifyDemoSampleExecution("Stage 4", "data/sample_96well_upload.csv");
          notifiedDemo = true;
        } else if (hopkinsNorm && upNorm === hopkinsNorm) {
          notifyDemoSampleExecution("Stage 4", "data/hopkins2012_cwr_benchmark.csv");
          notifiedDemo = true;
        }
      }
    }
    if (!notifiedDemo && isUsingBuiltInDemoCatalog()) {
      notifyDemoSampleExecution("Stage 4");
    }
    const activeRunId = state.stage1RunId;
    const betaVal = parseNumericField("s4-beta", 1.2, false);
    const viabVal = parseNumericField("s4-viability-floor", 70.0, false);
    const stage2Recs = getStage2Records();
    const activeStage2RunId = state.stage2RunId;
    const activeS4Sig = currentStage4Signature();
    const s4Uploads = buildUploadedProfiles();
    const payload = {
      candidates: stage1Candidates(),
      solvation_records: stage2Recs.length > 0 ? stage2Recs : null,
      uploaded_plate_csv: uploadedCsv,
      exploration_beta: betaVal,
      viability_floor_pct: viabVal
    };
    if (Object.keys(s4Uploads.profiles).length > 0) {
      payload.uploaded_orcacosmo = s4Uploads.profiles;
    }
    stopPlateAnimation();
    return await runStage(4, "96-well recipe generation", "btn-run-stage4", "Generating 96 recipes...", "Generate 96-well recipes", "/api/pipeline/stage4", payload,
      function (res) {
        state.stage4Result = res;
        state.stage4ForRunId = activeRunId;
        state.stage4ForStage2RunId = activeStage2RunId;
        state.stage4Signature = activeS4Sig;
        state.s4CustomConsoleLog = "";
        state.plateAnim.filledCol = 12;
        state.plateAnim.tempC = -140;
        renderStage4Result(res);
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
      },
      function (res) { return "Stage 4 complete: " + (res.wells || []).length + " recipes generated across A1..H12."; });
  }

  async function advanceToStage2() {
    if (blockIfWorkspaceBusy("Stage 2")) return;
    if (!requireStagePrerequisites(2)) return;
    if (isStage2Ready()) {
      switchTab("stage2");
      scrollWorkspaceTop();
      return;
    }
    switchTab("stage2");
    scrollWorkspaceTop();
    await executeStage2();
  }

  async function advanceToStage3() {
    if (blockIfWorkspaceBusy("Stage 3")) return;
    if (!requireStagePrerequisites(3)) return;
    if (isStage3Ready()) {
      switchTab("stage3");
      scrollWorkspaceTop();
      return;
    }
    switchTab("stage3");
    scrollWorkspaceTop();
    await executeStage3();
  }

  async function advanceToStage4() {
    if (blockIfWorkspaceBusy("Stage 4")) return;
    if (!requireStagePrerequisites(4)) return;
    if (isStage4Ready()) {
      switchTab("stage4");
      scrollWorkspaceTop();
      return;
    }
    switchTab("stage4");
    scrollWorkspaceTop();
    await executeStage4();
  }

  function buildTernaryCsv(rows) {
    const headers = [
      "cocktail_id",
      "penetrating_cpa_name",
      "penetrating_cpa_smiles",
      "penetrating_cpa_wt_pct",
      "amide_modulator_name",
      "amide_modulator_smiles",
      "amide_modulator_wt_pct",
      "water_wt_pct",
      "ln_gamma_cpa_253k",
      "ln_gamma_amide_253k",
      "synergy_delta_lng_cpa_253k",
      "water_activity_253k",
      "excess_gibbs_ge_rt_253k",
      "status"
    ];
    function csvCell(val) {
      if (val === null || val === undefined) return "";
      if (typeof val === "number") return Number.isFinite(val) ? String(val) : "";
      let s = String(val);
      const isPlainNumber = /^ *[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)? *$/.test(s);
      if (!isPlainNumber && (/^[\t\r]/.test(s) || /^[=+\-@\t\r]/.test(s.replace(/^[ \n]+/, "")))) {
        s = "'" + s;
      }
      return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    }
    const lines = [headers.join(",")];
    rows.forEach(function (r) {
      lines.push(headers.map(function (k) { return csvCell(r[k]); }).join(","));
    });
    return lines.join("\n") + "\n";
  }

  function cvReasonText(res) {
    return pick(res, ["cv_reason", "cv_metrics.reason", "cv_metrics.status_reason", "cv_status_reason", "cv_metrics_reason"]);
  }

  function dataSourceLabel(src, _nRows, res) {
    if (res && res.calibration_source_label) return String(res.calibration_source_label);
    const s = String(src || "");
    if (!s) return "-";
    if (s.indexOf("upload") !== -1) return "Uploaded lab plate CSV";
    if (s.indexOf("literature") !== -1) return "Hopkins et al. (2012, % w/w)";
    return s;
  }

  function parseCsvObjects(csvText) {
    if (!csvText || typeof csvText !== "string") return [];
    const rows = [];
    let cur = [];
    let field = "";
    let inQuotes = false;
    for (let i = 0; i < csvText.length; i++) {
      const ch = csvText[i];
      if (inQuotes) {
        if (ch === '"') {
          if (csvText[i + 1] === '"') {
            field += '"';
            i += 1;
          } else {
            inQuotes = false;
          }
        } else {
          field += ch;
        }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        cur.push(field);
        field = "";
      } else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && csvText[i + 1] === "\n") i += 1;
        cur.push(field);
        field = "";
        if (cur.some(function (cell) { return cell.trim().length > 0; })) rows.push(cur);
        cur = [];
      } else {
        field += ch;
      }
    }
    if (field.length > 0 || cur.length > 0) {
      cur.push(field);
      if (cur.some(function (cell) { return cell.trim().length > 0; })) rows.push(cur);
    }
    if (rows.length < 2) return [];
    const headers = rows[0].map(function (h) { return h.replace(/^\ufeff/, "").trim(); });
    return rows.slice(1).map(function (vals) {
      const obj = {};
      headers.forEach(function (h, idx) {
        obj[h] = vals[idx] !== undefined ? vals[idx].trim() : "";
      });
      return obj;
    });
  }

  function renderCalibrationRecordsTable(records, isUploadedMode) {
    const tbody = $("stage4-calibration-tbody");
    const badge = $("s4-cal-badge");
    const caption = $("s4-cal-caption");
    if (!tbody) return;
    if (!Array.isArray(records) || records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="9" class="empty-cell">No calibration records available.</td></tr>';
      if (badge) badge.textContent = "0 rows";
      return;
    }

    let wtActiveCount = 0;
    records.forEach(function (r) {
      const flag = r.in_wt_pct_model;
      const inWt = flag === undefined || flag === null || flag === true || String(flag).toLowerCase() === "true";
      if (inWt) wtActiveCount += 1;
    });

    if (badge) {
      badge.textContent = isUploadedMode
        ? (records.length + " active plate rows")
        : (wtActiveCount + " % w/w + " + (records.length - wtActiveCount) + " ref");
    }
    if (caption) {
      caption.innerHTML = isUploadedMode
        ? "Active calibration rows parsed from your uploaded <code>100.0 +/- 0.1 wt%</code> lab plate CSV (empty control wells masked out automatically)."
        : "Pre-lab synthesis trains on <strong>" + wtActiveCount + "</strong> records derived from Hopkins et al. 2012 Tables 1-2 (18 tabulated values plus 5 ice labels inferred from them, PMC3500404). <strong>" +
          (records.length - wtActiveCount) +
          "</strong> records (six cocktails: <code>DP6</code>, <code>VS1</code>, <code>VS4</code>, <code>VS55</code>, <code>VS83</code>, <code>M22</code>) in molar or <code>% w/v</code> units are listed alongside without assuming unmeasured solution densities.";
    }

    tbody.innerHTML = records.map(function (r, idx) {
      const recId = r.record_id || r.well_id || ("ROW_" + (idx + 1));
      const flag = r.in_wt_pct_model;
      const inWt = isUploadedMode || flag === undefined || flag === null || flag === true || String(flag).toLowerCase() === "true";
      const formName = r.formulation_name || [
        r.penetrating_cpa_name && r.penetrating_cpa_name !== "None" && Number(r.penetrating_cpa_pct) > 0
          ? r.penetrating_cpa_name + " " + fmtNum(r.penetrating_cpa_pct, 1) + "%"
          : "",
        r.amide_modulator_name && r.amide_modulator_name !== "None" && Number(r.amide_modulator_pct) > 0
          ? r.amide_modulator_name + " " + fmtNum(r.amide_modulator_pct, 1) + "%"
          : "",
        r.extracellular_sugar_name && r.extracellular_sugar_name !== "None" && Number(r.extracellular_sugar_pct) > 0
          ? r.extracellular_sugar_name + " " + fmtNum(r.extracellular_sugar_pct, 1) + "%"
          : ""
      ].filter(Boolean).join(" + ") || "-";

      const compText = r.composition_as_published || (
        inWt && isNum(r.water_pct)
          ? (formName + ", water " + fmtNum(r.water_pct, 1) + "%")
          : "-"
      );
      const unitsRaw = String(r.units || "% w/w");
      const unitsShort = unitsRaw.length > 20 ? unitsRaw.slice(0, 18).trim() + "..." : unitsRaw;
      const unitsCell = unitsRaw.length > 20
        ? '<span title="' + esc(unitsRaw) + '">' + esc(unitsShort) + "</span>"
        : esc(unitsRaw);
      const stRaw = String(r.state || "").toLowerCase();
      const stCls = stRaw === "glass" ? "prov-cosmosac" : stRaw === "haze" ? "prov-pending" : stRaw === "ice" ? "prov-lit" : "prov-display";
      const stHtml = stRaw
        ? '<span class="prov-badge ' + stCls + '">' + esc(stRaw) + "</span>"
        : missingHtml("No cooling-rate state reported in source table.");

      const coolTxt = r.cooling_rate_as_published ||
        (isNum(r.cooling_rate_c_min) ? fmtCwr(r.cooling_rate_c_min) : "-");
      const cwrBits = [];
      if (isNum(r.critical_warming_rate_c_min)) cwrBits.push("CWR " + fmtCwr(r.critical_warming_rate_c_min));
      if (isNum(r.tg_celsius)) cwrBits.push("Tg " + fmtNum(r.tg_celsius, 0) + " C");
      if (isNum(r.viability_pct)) cwrBits.push("Viab " + fmtNum(r.viability_pct, 1) + "%");
      const cwrTgRaw = cwrBits.length > 0 ? cwrBits.join(" | ") : String(r.properties_as_published || "-").split("(")[0].trim();
      const cwrTgCell = r.properties_as_published
        ? '<span title="' + esc(String(r.properties_as_published)) + '">' + esc(cwrTgRaw) + "</span>"
        : esc(cwrTgRaw);

      const roleBadge = isUploadedMode
        ? '<span class="prov-badge prov-user">Uploaded plate</span>'
        : (inWt
          ? '<span class="prov-badge prov-cosmosac">Active % w/w fit</span>'
          : '<span class="prov-badge prov-lit">Molar / w-v ref</span>');

      const doiVal = String(r.doi || "").trim();
      const rawCite = String(r.citation || "").trim();
      let citeShort = isUploadedMode ? "Lab plate CSV" : "-";
      if (rawCite) {
        const firstAuthor = rawCite.split(",")[0].split(/\s+/)[0];
        const yearMatch = rawCite.match(/\b(19|20)\d{2}\b/);
        const hasEtAl = rawCite.indexOf(",") !== -1;
        citeShort = firstAuthor + (hasEtAl ? " et al." : "") + (yearMatch ? " (" + yearMatch[0] + ")" : "");
      }
      const doiLink = doiVal && /^10\.\S+$/.test(doiVal)
        ? '<br><a href="https://doi.org/' + encodeURIComponent(doiVal).replace(/%2F/gi, "/") + '" target="_blank" rel="noopener noreferrer" class="author-link mono">' + esc(doiVal) + "</a>"
        : "";
      const citeCell = rawCite
        ? '<span title="' + esc(rawCite) + '">' + esc(citeShort) + "</span>" + doiLink
        : esc(citeShort) + doiLink;

      return (
        "<tr>" +
          '<td class="mono"><strong>' + esc(recId) + "</strong></td>" +
          "<td><strong>" + esc(formName) + "</strong></td>" +
          "<td>" + esc(compText) + "</td>" +
          '<td class="mono">' + unitsCell + "</td>" +
          "<td>" + stHtml + "</td>" +
          '<td class="mono">' + esc(coolTxt) + "</td>" +
          '<td class="mono">' + cwrTgCell + "</td>" +
          "<td>" + roleBadge + "</td>" +
          "<td>" + citeCell + "</td>" +
        "</tr>"
      );
    }).join("");
  }

  function renderCalibrationFromCsvText(csvText) {
    const parsed = parseCsvObjects(csvText);
    if (parsed.length > 0) renderCalibrationRecordsTable(parsed, false);
  }

  function renderStage4Result(res, opts) {
    const options = opts || {};
    const nRows = pick(res, ["n_training_rows", "training_rows_used"]);
    $("kpi-s4-rows").textContent = isNum(nRows) ? String(nRows) : "-";
    $("kpi-s4-source").textContent = dataSourceLabel(res.data_source, nRows, res);
    $("kpi-s4-source").title = String(res.calibration_source_label || res.data_source || "");
    $("kpi-s4-masked").textContent = isNum(res.empty_wells_masked) ? String(res.empty_wells_masked) : "-";

    if (res.data_source === "uploaded_assay" && Array.isArray(res.training_records)) {
      renderCalibrationRecordsTable(res.training_records, true);
    } else if (Array.isArray(res.literature_records) && res.literature_records.length > 0) {
      renderCalibrationRecordsTable(res.literature_records, false);
    } else if (Array.isArray(res.training_records) && res.training_records.length > 0) {
      renderCalibrationRecordsTable(res.training_records, false);
    }

    const wells = res.wells || [];
    const totalWells = wells.length || 96;
    const nInDom = isNum(res.n_wells_in_domain)
      ? Number(res.n_wells_in_domain)
      : wells.filter(function (w) { return w.in_training_domain === true; }).length;
    const nExtrap = Math.max(0, totalWells - nInDom);
    $("kpi-s4-indomain").textContent = wells.length > 0 ? (nInDom + " / " + totalWells) : "-";

    const domBadge = $("s4-domain-badge");
    domBadge.textContent = nExtrap > 0 ? (nExtrap + " exploratory") : "All in domain";
    domBadge.className = "prov-badge " + (nExtrap > 0 ? "prov-display" : "prov-cosmosac");
    $("s4-domain-summary").textContent = pick(res, ["domain_summary"]) ||
      (nInDom + " of " + totalWells + " recipes lie inside measured single-solute bounds; " +
       nExtrap + " explore multi-solute formulations.");

    const cv = res.cv_metrics || {};
    const auc = pick(cv, ["oof_roc_auc", "roc_auc"]);
    const brier = pick(cv, ["oof_brier", "brier"]);
    const baseAuc = pick(cv, ["baseline_auc"]);
    const baseBrier = pick(cv, ["baseline_brier"]);
    const rho = pick(cv, ["oof_spearman_rho", "spearman_rho"]);
    const reason = cvReasonText(res) || "Cross-validation was not computed for this dataset.";
    const rhoReason = pick(cv, ["viability_reason"]) || reason;
    const anyCv = isNum(auc) || isNum(brier) || isNum(rho);
    if (isNum(auc)) $("kpi-s4-auc").textContent = Number(auc).toFixed(3); else setMissing($("kpi-s4-auc"), reason);
    if (isNum(brier)) $("kpi-s4-brier").textContent = Number(brier).toFixed(3); else setMissing($("kpi-s4-brier"), reason);
    if (isNum(rho)) $("kpi-s4-spearman").textContent = Number(rho).toFixed(3); else setMissing($("kpi-s4-spearman"), rhoReason);
    if ($("kpi-s4-baseline")) {
      if (isNum(baseAuc) && isNum(baseBrier)) {
        $("kpi-s4-baseline").textContent = "LR " + Number(baseAuc).toFixed(3) + " / " + Number(baseBrier).toFixed(3);
        const featList = Array.isArray(cv.baseline_features) ? cv.baseline_features.join(" + ") : "total_solute_pct";
        $("kpi-s4-baseline").title = "Logistic-regression baseline on " + featList + " (identical CV folds): AUC = " + Number(baseAuc).toFixed(3) + ", Brier = " + Number(baseBrier).toFixed(3);
      } else {
        setMissing($("kpi-s4-baseline"), reason);
      }
    }
    if ($("s4-cv-baseline-note")) {
      if (isNum(auc) && isNum(brier) && isNum(baseAuc) && isNum(baseBrier)) {
        const featList = Array.isArray(cv.baseline_features) ? cv.baseline_features.join(" + ") : "total_solute_pct";
        const baseWins = Number(baseAuc) >= Number(auc) || Number(baseBrier) <= Number(brier);
        $("s4-cv-baseline-note").textContent = baseWins
          ? "Baseline outperforms model on current data (logistic regression on " + featList + ": AUC " + Number(baseAuc).toFixed(3) + ", Brier " + Number(baseBrier).toFixed(3) + ")."
          : "Bagged monotone model outperforms logistic-regression baseline on " + featList + " (baseline AUC " + Number(baseAuc).toFixed(3) + ", Brier " + Number(baseBrier).toFixed(3) + ").";
      } else {
        $("s4-cv-baseline-note").textContent = "";
      }
    }
    if ($("s4-cv-illustrative-note")) {
      const isIllust = Boolean(res.is_illustrative_sample || cv.is_illustrative_sample);
      $("s4-cv-illustrative-note").hidden = !isIllust;
    }
    $("s4-cv-status").textContent = anyCv ? "Computed" : "Not computed";
    $("s4-cv-status").className = "prov-badge " + (anyCv ? "prov-cosmosac" : "prov-pending");
    $("s4-cv-reason").textContent = anyCv
      ? (cvReasonText(res) || "Out-of-fold 5-bootstrap bagged calibration on " + (isNum(nRows) ? nRows : "the") + " reference rows.")
      : reason;

    const viabOk = viabilityAvailable();
    const control = $("s4-viability-control");
    control.classList.toggle("is-disabled", !viabOk);
    $("s4-viability-floor").disabled = !viabOk;
    $("s4-viability-note").hidden = viabOk;
    $("s4-viability-status").textContent = viabOk
      ? "Viability gate active: formulations predicted below the floor are down-weighted."
      : (res.data_source === "uploaded_assay"
        ? "Uploaded plate carries physical states without a viability_pct column, so cell viability is left blank."
        : "Pre-lab mode carries physical vitrification data only, so cell viability is left blank until a plate CSV with viability_pct is uploaded.");
    const viabBtn = document.querySelector('[data-plate-metric="viability"]');
    if (viabBtn) {
      viabBtn.disabled = !viabOk;
      viabBtn.title = viabOk ? "" : "Upload plate CSV with viability to activate";
      if (!viabOk && state.plateMetric === "viability") setPlateMetric("cooling_state");
    }

    $("btn-export-plate-csv").disabled = !res.plate_csv;
    $("btn-animate-plate").disabled = wells.length === 0;
    $("plate-anim-badge").textContent = wells.length + " wells ready (-140 C)";

    if (wells.length > 0 && !wells.some(function (w) { return w.well_id === state.selectedWellId; })) {
      state.selectedWellId = wells[0].well_id || "A1";
    }
    renderPlateSvg();
    renderStage4RecipesTable(wells);
    const activeWell = getWellById(state.selectedWellId);
    if (activeWell) pourWellIntoVessel(activeWell, !options.noAnimate);
    const combinedLog = (res && res.console_log && state.s4CustomConsoleLog)
      ? (res.console_log + "\n\n" + state.s4CustomConsoleLog)
      : ((res && res.console_log) || state.s4CustomConsoleLog || "");
    setStageConsoleOutput(
      "s4-console-pre",
      "s4-log-badge",
      "s4-copy-feedback",
      combinedLog,
      "Stage 4 complete (" + wells.length + " wells generated)."
    );
  }

  function fmtCwr(val) {
    if (!isNum(val)) return "Out of range";
    const n = Number(val);
    if (n >= 1.0e4) {
      let exp = Math.floor(Math.log10(n));
      let mant = n / Math.pow(10, exp);
      if (mant >= 9.95) {
        mant = 1.0;
        exp += 1;
      }
      return mant.toFixed(1) + " x 10^" + exp + " C/min";
    }
    if (n >= 100) return n.toFixed(0) + " C/min";
    return n.toFixed(1) + " C/min";
  }

  function renderStage4RecipesTable(wells) {
    $("s4-recipe-count").textContent = (wells ? wells.length : 0) + " recipes";
    const tbody = $("stage4-recipes-tbody");
    if (!wells || wells.length === 0) {
      tbody.innerHTML = '<tr><td colspan="12" class="empty-cell">No recipes generated yet.</td></tr>';
      return;
    }
    tbody.innerHTML = wells.map(function (w) {
      const pState = predictedPhysicalState(w.pred_glass_prob, w.predicted_state);
      const badgeCls = pState === "glass" ? "prov-cosmosac" : pState === "haze" ? "prov-pending" : "prov-lit";
      const isControl = w.well_role === "positive_control" || w.well_role === "ice_control";
      const roleTxt = wellRoleLabel(w.well_role) + (isControl && w.in_training_domain === false ? " (extrapolated)" : "");
      const penTxt = w.penetrating_cpa_name && w.penetrating_cpa_name !== "None" && Number(w.penetrating_cpa_pct) > 0
        ? "<strong>" + esc(w.penetrating_cpa_name) + "</strong> (" + fmtNum(w.penetrating_cpa_pct, 1) + "%)"
        : "-";
      const amTxt = w.amide_modulator_name && w.amide_modulator_name !== "None" && Number(w.amide_modulator_pct) > 0
        ? esc(w.amide_modulator_name) + " (" + fmtNum(w.amide_modulator_pct, 1) + "%)"
        : "-";
      const sugTxt = w.extracellular_sugar_name && w.extracellular_sugar_name !== "None" && Number(w.extracellular_sugar_pct) > 0
        ? esc(w.extracellular_sugar_name) + " (" + fmtNum(w.extracellular_sugar_pct, 1) + "%)"
        : "-";
      const lngEngineLabel = w.solute_ln_gamma_source === "opencosmors_orca"
        ? "openCOSMO-RS (openCOSMORS24a, 253.15 K, supercooled-liquid reference)"
        : (w.solute_ln_gamma_source === "cosmo_sac_ud2017"
          ? "COSMO-SAC (UD-2017, 253.15 K, supercooled-liquid reference)"
          : "COSMO-SAC (VT-2005, 253.15 K, supercooled-liquid reference)");
      const lngTip = isNum(w.ternary_ge_rt_253k)
        ? ' title="' + esc(lngEngineLabel + " G^E/RT = " + Number(w.ternary_ge_rt_253k).toFixed(4)) + '"'
        : ' title="' + esc(lngEngineLabel) + '"';
      const lngCell = isNum(w.solute_ln_gamma_253k)
        ? "<span" + lngTip + ">" + esc(Number(w.solute_ln_gamma_253k).toFixed(3)) + "</span>"
        : missingHtml("One or more solutes in this recipe await a QC-consistent ORCA or VT-2005/UD-2017 sigma profile.");
      const vTier = String(w.viscosity_tier || "");
      const vCls = vTier === "low" ? "accent-green" : vTier === "moderate" ? "accent-teal" : vTier === "high" ? "accent-amber" : "accent-crimson";
      const viscTip = isNum(w.est_viscosity_253k_mpas)
        ? "25 C: " + fmtNum(w.est_viscosity_298k_mpas, 2) + " mPa.s | -20 C estimate (model_prediction): " + fmtNum(w.est_viscosity_253k_mpas, 1) +
          " mPa.s (" + vTier.replace("_", " ") + ") | Est. Tg (model_prediction) = " + fmtNum(w.est_tg_c, 1) + " C"
        : "";
      const viscCell = isNum(w.est_viscosity_298k_mpas)
        ? '<span class="' + vCls + '" title="' + esc(viscTip) + '">' +
          esc(Number(w.est_viscosity_298k_mpas).toFixed(2) + " mPa.s | " + fmtNum(w.est_tg_c, 0) + " C") + "</span>"
        : missingHtml("Viscosity not computed.");
      const osmTip = isNum(w.cell_vmin_protocol_ratio)
        ? "Ideal solute osmolality (excludes 0.29 Osm/kg carrier). Kleinhans (1998) 2P model (unreferenced empirical/illustrative generic mammalian reference-cell defaults, not cell-line specific; permeability determined from molecular structure): Vmin = " + fmtNum(w.cell_vmin_protocol_ratio, 2) +
          " V0 (1-step: " + fmtNum(w.cell_vmin_1step_ratio, 2) +
          " V0), washout Vmax = " + fmtNum(w.cell_vmax_washout_ratio, 2) +
          " V0 (" + (w.osmotic_safety_verdict || "safe") + ")"
        : "Ideal solute osmolality (excludes 0.29 Osm/kg carrier).";
      const osmCell = isNum(w.osmolality_osm_kg)
        ? '<span title="' + esc(osmTip) + '">' +
          esc(Number(w.osmolality_osm_kg).toFixed(1) + " (" + (w.loading_protocol || "1-step") + ")") + "</span>"
        : missingHtml("Osmolality not computed.");
      const riskCls = w.devitrification_risk === "low" ? "accent-green" : w.devitrification_risk === "moderate" ? "accent-amber" : "accent-crimson";
      const cwrCell = isNum(w.est_cwr_c_min)
        ? '<span class="' + riskCls + '" title="' + esc(w.cwr_method_note || "") + '">' + esc(fmtCwr(w.est_cwr_c_min)) + " (" + esc(w.devitrification_risk || "-") + ")</span>"
        : '<span class="muted-meta" title="' + esc(w.cwr_method_note || "Outside fitted Hopkins 2012 Table 1 range; no CWR estimate.") + '">Out of range</span>';
      const selCls = w.well_id === state.selectedWellId ? " is-selected" : "";
      return (
        '<tr class="recipe-row' + selCls + '" data-recipe-well="' + esc(w.well_id) + '">' +
          '<td class="mono"><strong>' + esc(w.well_id) + "</strong></td>" +
          '<td><span class="prov-badge prov-model">' + esc(roleTxt) + "</span></td>" +
          "<td>" + penTxt + "</td>" +
          "<td>" + amTxt + "</td>" +
          "<td>" + sugTxt + "</td>" +
          '<td class="mono">' + fmtNum(w.water_pct, 1) + "%</td>" +
          '<td class="mono">' + lngCell + "</td>" +
          '<td class="mono">' + viscCell + "</td>" +
          '<td class="mono">' + osmCell + "</td>" +
          '<td class="mono">' + cwrCell + "</td>" +
          '<td><span class="prov-badge ' + badgeCls + '">' + esc(pState) + "</span></td>" +
          '<td class="mono" title="Regression score on {glass=1, haze=0.45, ice=0}; not a calibrated probability.">' + fmtNum(w.pred_glass_prob, 3) + "</td>" +
        "</tr>"
      );
    }).join("");
  }

  function stopPlateAnimation(finalizePlate) {
    const wasRunning = Boolean(state.plateAnim.running || state.plateAnim.timerId !== null);
    if (state.plateAnim.timerId !== null) {
      clearInterval(state.plateAnim.timerId);
      state.plateAnim.timerId = null;
    }
    state.plateAnim.running = false;
    state.plateAnim.phase = "idle";
    if (finalizePlate && wasRunning) {
      state.plateAnim.filledCol = 12;
      state.plateAnim.tempC = -140;
      const wells = (state.stage4Result && state.stage4Result.wells) || [];
      const badge = $("plate-anim-badge");
      if (badge && wells.length > 0) badge.textContent = wells.length + " wells ready (-140 C)";
    }
    const btn = $("btn-animate-plate");
    if (btn && state.stage4Result && (state.stage4Result.wells || []).length > 0) {
      btn.textContent = "Animate plate preview";
    }
    return wasRunning;
  }

  function startPlateAnimation() {
    const wells = (state.stage4Result && state.stage4Result.wells) || [];
    if (wells.length === 0) return;

    if (state.plateAnim.running) {
      stopPlateAnimation();
      state.plateAnim.filledCol = 12;
      state.plateAnim.tempC = -140;
      $("plate-anim-badge").textContent = "Preview complete (-140 C)";
      renderPlateSvg();
      return;
    }

    setPlateMetric("cooling_state");
    const controlsCard = $("stage4-controls-card");
    const previewGrid = $("stage4-plate-vessel-grid");
    if (
      previewGrid &&
      controlsCard &&
      typeof previewGrid.getBoundingClientRect === "function" &&
      typeof controlsCard.scrollIntoView === "function" &&
      typeof window !== "undefined" &&
      window.innerHeight
    ) {
      const gridRect = previewGrid.getBoundingClientRect();
      if (gridRect.bottom > window.innerHeight || gridRect.top < 0) {
        try {
          controlsCard.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
        } catch (_e) {
          controlsCard.scrollIntoView(true);
        }
      }
    }
    state.plateAnim.running = true;
    state.plateAnim.phase = "dispense";
    state.plateAnim.filledCol = 0;
    state.plateAnim.tempC = 22;
    $("btn-animate-plate").textContent = "Stop animation";
    $("plate-anim-badge").textContent = "Dispensing col 1 / 12 (+22 C)";
    renderPlateSvg();

    const coolSteps = [22, 4, -18, -48, -82, -115, -140];
    let coolIdx = 0;

    state.plateAnim.timerId = setInterval(function () {
      if (state.plateAnim.phase === "dispense") {
        state.plateAnim.filledCol += 1;
        const sampleWellId = "A" + Math.min(12, state.plateAnim.filledCol);
        const sampleWell = getWellById(sampleWellId);
        if (sampleWell) {
          state.selectedWellId = sampleWellId;
          pourWellIntoVessel(sampleWell, true);
        }
        $("plate-anim-badge").textContent = "Dispensing col " + state.plateAnim.filledCol + " / 12 (+22 C)";
        renderPlateSvg();
        if (state.plateAnim.filledCol >= 12) {
          state.plateAnim.phase = "cool";
          coolIdx = 0;
        }
      } else if (state.plateAnim.phase === "cool") {
        coolIdx += 1;
        state.plateAnim.tempC = coolSteps[Math.min(coolIdx, coolSteps.length - 1)];
        $("plate-anim-badge").textContent = "Plunge cooling: " + state.plateAnim.tempC + " C";
        renderPlateSvg();
        if (coolIdx >= coolSteps.length - 1) {
          stopPlateAnimation();
          state.selectedWellId = "A1";
          const topWell = getWellById("A1");
          if (topWell) pourWellIntoVessel(topWell, true);
          $("plate-anim-badge").textContent = "Vitrified preview (-140 C)";
          renderPlateSvg();
          renderStage4RecipesTable(wells);
        }
      }
    }, reducedMotion ? 60 : 210);
  }

  function getWellById(wellId) {
    if (!state.stage4Result || !Array.isArray(state.stage4Result.wells)) return null;
    return state.stage4Result.wells.find(function (w) { return w.well_id === wellId; }) || null;
  }

  function wellViability(w) {
    return pick(w, ["pred_viability_pct", "pred_cell_viability_pct"]);
  }

  function interpolateWellColor(metric, val) {
    const t = Math.max(0, Math.min(1, val));
    if (metric === "cwr_risk" || metric === "viscosity") {
      // Green (low CWR / low viscosity) -> amber -> crimson (high CWR / thick viscous syrup)
      if (t <= 0.5) {
        const u = t * 2.0;
        return "rgb(" + Math.round(21 + (217 - 21) * u) + "," + Math.round(128 + (119 - 128) * u) + "," + Math.round(61 + (6 - 61) * u) + ")";
      }
      const u = (t - 0.5) * 2.0;
      return "rgb(" + Math.round(217 + (185 - 217) * u) + "," + Math.round(119 + (28 - 119) * u) + "," + Math.round(6 + (28 - 6) * u) + ")";
    }
    if (metric === "uncertainty") {
      return "rgb(" + Math.round(254 - t * 57) + "," + Math.round(243 - t * 88) + "," + Math.round(199 - t * 143) + ")";
    }
    if (metric === "viability") {
      return "rgb(" + Math.round(220 - t * 205) + "," + Math.round(252 - t * 134) + "," + Math.round(231 - t * 121) + ")";
    }
    // Warm alabaster -> emerald-jade vitrification ramp
    if (t <= 0.5) {
      const u = t * 2.0;
      return "rgb(" + Math.round(243 + (52 - 243) * u) + "," + Math.round(241 + (211 - 241) * u) + "," + Math.round(234 + (153 - 234) * u) + ")";
    }
    const u = (t - 0.5) * 2.0;
    return "rgb(" + Math.round(52 + (15 - 52) * u) + "," + Math.round(211 + (118 - 211) * u) + "," + Math.round(153 + (110 - 153) * u) + ")";
  }

  function setPlateMetric(metric) {
    state.plateMetric = metric;
    document.querySelectorAll("[data-plate-metric]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-plate-metric") === metric);
    });
    const isStateView = metric === "cooling_state";
    $("plate-state-legend").hidden = !isStateView;
    $("plate-continuous-scale").hidden = isStateView;
    renderPlateSvg();
  }

  function svgEl(ns, tag, attrs) {
    const el = document.createElementNS(ns, tag);
    Object.keys(attrs).forEach(function (k) {
      el.setAttribute(k, String(attrs[k]));
    });
    return el;
  }

  function appendIceCrystalGlyph(ns, parent, cx, cy, alpha) {
    const arms = 3;
    for (let a = 0; a < arms; a++) {
      const ang = (a * Math.PI) / 3;
      const dx = Math.cos(ang) * 9.5;
      const dy = Math.sin(ang) * 9.5;
      parent.appendChild(svgEl(ns, "line", {
        x1: (cx - dx).toFixed(1),
        y1: (cy - dy).toFixed(1),
        x2: (cx + dx).toFixed(1),
        y2: (cy + dy).toFixed(1),
        stroke: "rgba(255,255,255," + alpha.toFixed(2) + ")",
        "stroke-width": 1.5,
        "stroke-linecap": "round"
      }));
    }
  }

  function renderPlateSvg() {
    const svg = $("plate-96-svg");
    if (!svg) return;
    const ns = "http://www.w3.org/2000/svg";
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const wells = (state.stage4Result && state.stage4Result.wells) || [];
    const wellMap = {};
    wells.forEach(function (w) {
      wellMap[w.well_id] = w;
    });

    let maxUncert = 0;
    wells.forEach(function (w) {
      if (isNum(w.model_uncertainty) && Number(w.model_uncertainty) > maxUncert) maxUncert = Number(w.model_uncertainty);
    });
    if (maxUncert <= 0) maxUncert = 1;

    const track = $("plate-gradient-track");
    if (state.plateMetric === "uncertainty") {
      track.style.background = "linear-gradient(90deg, rgb(254,243,199) 0%, rgb(197,155,56) 100%)";
      $("plate-scale-min").textContent = "0.00";
      $("plate-scale-max").textContent = maxUncert.toFixed(2);
      $("plate-scale-caption").textContent = "Color: ensemble spread";
    } else if (state.plateMetric === "viability") {
      track.style.background = "linear-gradient(90deg, rgb(220,252,231) 0%, rgb(15,118,110) 100%)";
      $("plate-scale-min").textContent = "0%";
      $("plate-scale-max").textContent = "100%";
      $("plate-scale-caption").textContent = "Color: predicted cell viability";
    } else if (state.plateMetric === "cwr_risk") {
      track.style.background = "linear-gradient(90deg, #15803d 0%, #d97706 50%, #b91c1c 100%)";
      $("plate-scale-min").textContent = "Low CWR";
      $("plate-scale-max").textContent = "High CWR";
      $("plate-scale-caption").textContent = "Color: warming devitrification risk (log10 CWR)";
    } else if (state.plateMetric === "viscosity") {
      track.style.background = "linear-gradient(90deg, #15803d 0%, #d97706 50%, #b91c1c 100%)";
      $("plate-scale-min").textContent = "1.0 mPa.s";
      $("plate-scale-max").textContent = "12+ mPa.s";
      $("plate-scale-caption").textContent = "Color: recipe dynamic viscosity at 25 C (mPa.s)";
    } else if (state.plateMetric === "glass_prob") {
      track.style.background = "linear-gradient(90deg, #f3f1ea 0%, #34d399 52%, #0f766e 100%)";
      $("plate-scale-min").textContent = "0.00";
      $("plate-scale-max").textContent = "1.00";
      $("plate-scale-caption").textContent = "Color: predicted glass score (0-1)";
    }

    svg.appendChild(svgEl(ns, "polygon", {
      points: "28,10 746,10 746,498 28,498 12,482 12,26",
      fill: "#ffffff",
      stroke: "#cfc9b8",
      "stroke-width": 2
    }));
    svg.appendChild(svgEl(ns, "rect", {
      x: 52, y: 42, width: 676, height: 440, rx: 10,
      fill: "#f5f3ec",
      stroke: "#e4e0d4",
      "stroke-width": 1.2
    }));

    const rows = ["A", "B", "C", "D", "E", "F", "G", "H"];
    const startX = 86;
    const stepX = 55.2;
    const startY = 74;
    const stepY = 53.2;
    const labelColor = "#374151";

    for (let c = 1; c <= 12; c++) {
      const txt = svgEl(ns, "text", {
        x: startX + (c - 1) * stepX, y: 31, "text-anchor": "middle", fill: labelColor,
        "font-family": "'Fraunces', Georgia, serif", "font-size": 12, "font-weight": 600
      });
      txt.textContent = String(c);
      svg.appendChild(txt);
    }

    const animRunning = state.plateAnim.running;
    const filledCol = animRunning ? state.plateAnim.filledCol : 12;
    const activeTempC = animRunning ? state.plateAnim.tempC : -140;

    for (let rIdx = 0; rIdx < 8; rIdx++) {
      const rLetter = rows[rIdx];
      const cy = startY + rIdx * stepY;
      const rTxt = svgEl(ns, "text", {
        x: 34, y: cy + 4, "text-anchor": "middle", fill: labelColor,
        "font-family": "'Fraunces', Georgia, serif", "font-size": 12.5, "font-weight": 600
      });
      rTxt.textContent = rLetter;
      svg.appendChild(rTxt);

      for (let c = 1; c <= 12; c++) {
        const wellId = rLetter + c;
        const cx = startX + (c - 1) * stepX;
        const rec = wellMap[wellId] || null;
        const isDispensed = c <= filledCol;
        const isSelected = state.selectedWellId === wellId;
        const isExtrap = Boolean(rec && rec.in_training_domain === false);

        const g = svgEl(ns, "g", {
          class: "plate-well-group" + (isSelected ? " is-selected" : "") + (isExtrap ? " is-extrapolated" : ""),
          tabindex: 0, role: "gridcell", "aria-label": "Well " + wellId
        });

        let fillCol = "#ebe7dc";
        let darkFill = false;
        let showGlassRing = false;
        let showHazeCloud = false;
        let showIceCrystal = false;
        const pState = rec ? predictedPhysicalState(rec.pred_glass_prob, rec.predicted_state) : "pending";

        if (rec && isDispensed) {
          if (state.plateMetric === "cooling_state") {
            if (activeTempC > -5) {
              fillCol = "#ccfbf1";
              darkFill = false;
            } else if (activeTempC > -40) {
              fillCol = "#67e8f9";
              darkFill = false;
            } else if (activeTempC > -75) {
              if (pState === "ice") {
                fillCol = "#64748b";
                darkFill = true;
                showIceCrystal = true;
              } else {
                fillCol = "#5eead4";
                darkFill = false;
              }
            } else if (activeTempC > -125) {
              if (pState === "ice") {
                fillCol = "#64748b";
                darkFill = true;
                showIceCrystal = true;
              } else if (pState === "haze") {
                fillCol = "#d97706";
                darkFill = true;
                showHazeCloud = true;
              } else {
                fillCol = "#14b8a6";
                darkFill = true;
              }
            } else if (pState === "glass") {
              fillCol = "#0f766e";
              darkFill = true;
              showGlassRing = true;
            } else if (pState === "haze") {
              fillCol = "#d97706";
              darkFill = true;
              showHazeCloud = true;
            } else {
              fillCol = "#64748b";
              darkFill = true;
              showIceCrystal = true;
            }
          } else {
            let norm = null;
            if (state.plateMetric === "uncertainty") {
              norm = isNum(rec.model_uncertainty) ? Number(rec.model_uncertainty) / maxUncert : null;
            } else if (state.plateMetric === "viability") {
              const v = wellViability(rec);
              norm = isNum(v) ? Number(v) / 100.0 : null;
            } else if (state.plateMetric === "cwr_risk") {
              norm = isNum(rec.est_cwr_c_min)
                ? Math.max(0, Math.min(1, (Math.log10(Math.max(1, Number(rec.est_cwr_c_min))) - 1.5) / 5.5))
                : null;
            } else if (state.plateMetric === "viscosity") {
              norm = isNum(rec.est_viscosity_298k_mpas)
                ? Math.max(0, Math.min(1, (Number(rec.est_viscosity_298k_mpas) - 1.0) / 8.5))
                : null;
            } else {
              norm = isNum(rec.pred_glass_prob) ? Number(rec.pred_glass_prob) : null;
            }
            if (norm !== null) {
              fillCol = interpolateWellColor(state.plateMetric, norm);
              darkFill = (state.plateMetric === "cwr_risk" || state.plateMetric === "viscosity") ? true : norm > 0.45;
            }
          }
        }

        const titleEl = document.createElementNS(ns, "title");
        if (rec) {
          const v = wellViability(rec);
          const compBits = [];
          if (componentName(rec.penetrating_cpa_name, "") && Number(rec.penetrating_cpa_pct) > 0) {
            compBits.push(rec.penetrating_cpa_name + " " + fmtNum(rec.penetrating_cpa_pct, 1) + "%");
          }
          if (componentName(rec.amide_modulator_name, "") && Number(rec.amide_modulator_pct) > 0) {
            compBits.push(rec.amide_modulator_name + " " + fmtNum(rec.amide_modulator_pct, 1) + "%");
          }
          if (componentName(rec.extracellular_sugar_name, "") && Number(rec.extracellular_sugar_pct) > 0) {
            compBits.push(rec.extracellular_sugar_name + " " + fmtNum(rec.extracellular_sugar_pct, 1) + "%");
          }
          compBits.push("water " + fmtNum(rec.water_pct, 1) + "%");
          titleEl.textContent =
            wellId + " (" + pState + "): " + compBits.join(" + ") +
            " | glass score " + fmtNum(rec.pred_glass_prob, 2) +
            (isNum(rec.est_viscosity_298k_mpas) ? " | visc " + fmtNum(rec.est_viscosity_298k_mpas, 2) + " mPa.s" : "") +
            (isNum(rec.est_tg_c) ? " | Tg " + fmtNum(rec.est_tg_c, 0) + " C" : "") +
            (isNum(v) ? " | viability " + fmtNum(v, 1) + "%" : "");
        } else {
          titleEl.textContent = wellId + ": click Generate 96-well recipes to populate";
        }
        g.appendChild(titleEl);

        if (isExtrap && isDispensed) {
          g.appendChild(svgEl(ns, "circle", {
            class: "plate-well-extrap-ring", cx: cx, cy: cy, r: 24.0,
            fill: "none",
            stroke: "#c59b38",
            "stroke-width": 1.4,
            "stroke-dasharray": "3.2 2.6"
          }));
        }

        g.appendChild(svgEl(ns, "circle", {
          class: "plate-well-rim", cx: cx, cy: cy, r: 21.2,
          fill: "#ffffff",
          stroke: isSelected ? "#141414" : "#cfc9b8",
          "stroke-width": isSelected ? 3.0 : 1.4
        }));
        g.appendChild(svgEl(ns, "circle", { cx: cx, cy: cy, r: 17.8, fill: fillCol }));

        if (rec && isDispensed && state.plateMetric === "cooling_state") {
          if (showGlassRing) {
            g.appendChild(svgEl(ns, "circle", {
              cx: cx, cy: cy, r: 13.5, fill: "none",
              stroke: "rgba(153, 246, 228, 0.55)", "stroke-width": 1.4
            }));
          } else if (showHazeCloud) {
            g.appendChild(svgEl(ns, "circle", {
              cx: cx, cy: cy, r: 11.5, fill: "rgba(254, 243, 199, 0.34)"
            }));
          } else if (showIceCrystal) {
            appendIceCrystalGlyph(ns, g, cx, cy, 0.42);
          }
        }

        g.appendChild(svgEl(ns, "path", {
          d: "M " + (cx - 11) + " " + (cy - 6) + " A 13 13 0 0 1 " + (cx + 11) + " " + (cy - 6),
          fill: "none", stroke: "rgba(255,255,255,0.48)", "stroke-width": 1.4, "stroke-linecap": "round"
        }));

        const wText = svgEl(ns, "text", {
          x: cx, y: cy + 3.5, "text-anchor": "middle", "font-family": "'Fraunces', Georgia, serif",
          "font-size": 9.5, "font-weight": 600,
          fill: darkFill ? "#ffffff" : "#141414"
        });
        wText.textContent = wellId;
        g.appendChild(wText);

        const onSelect = function () {
          stopPlateAnimation(true);
          state.selectedWellId = wellId;
          renderPlateSvg();
          if (state.stage4Result && state.stage4Result.wells) {
            renderStage4RecipesTable(state.stage4Result.wells);
          }
          if (rec) pourWellIntoVessel(rec, true);
          else $("vessel-well-id").textContent = "Well " + wellId;
          saveWorkspaceSnapshotNow();
        };
        g.addEventListener("click", onSelect);
        g.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            onSelect();
          }
        });
        svg.appendChild(g);
      }
    }

    if (animRunning && state.plateAnim.phase === "dispense" && filledCol >= 1 && filledCol <= 12) {
      const barX = startX + (filledCol - 1) * stepX;
      svg.appendChild(svgEl(ns, "rect", {
        x: (barX - 4).toFixed(1),
        y: 44,
        width: 8,
        height: 436,
        rx: 4,
        fill: "rgba(197, 155, 56, 0.42)"
      }));
    }
  }

  function updateVesselLayersSvg(cpaPct, amidePct, sugarPct, waterPct, animateStream, cpa2Pct) {
    const c2 = Number(cpa2Pct || 0);
    const bottomY = 318;
    const fullHeight = 270;
    const hWater = (Math.max(0, waterPct) / 100.0) * fullHeight;
    const hSugar = (Math.max(0, sugarPct) / 100.0) * fullHeight;
    const hAmide = (Math.max(0, amidePct) / 100.0) * fullHeight;
    const hCpa2 = (Math.max(0, c2) / 100.0) * fullHeight;
    const hCpa = (Math.max(0, cpaPct) / 100.0) * fullHeight;
    const yWater = bottomY - hWater;
    const ySugar = yWater - hSugar;
    const yAmide = ySugar - hAmide;
    const yCpa2 = yAmide - hCpa2;
    const yCpa = yCpa2 - hCpa;

    const stream = $("vial-pour-stream");
    if (animateStream && stream && !reducedMotion) {
      stream.classList.add("is-pouring");
      setTimeout(function () {
        stream.classList.remove("is-pouring");
      }, 280);
    }

    [["layer-water", yWater, hWater], ["layer-sugar", ySugar, hSugar], ["layer-amide", yAmide, hAmide], ["layer-cpa2", yCpa2, hCpa2], ["layer-cpa", yCpa, hCpa]]
      .forEach(function (spec) {
        const el = $(spec[0]);
        if (!el) return;
        el.setAttribute("y", spec[1].toFixed(2));
        el.setAttribute("height", spec[2].toFixed(2));
      });
    $("vial-meniscus").setAttribute("cy", Math.max(44, yCpa).toFixed(2));

    $("val-cpa-pct").textContent = cpaPct.toFixed(1) + "%";
    if ($("val-cpa2-pct")) $("val-cpa2-pct").textContent = c2.toFixed(1) + "%";
    if ($("fraction-row-cpa2")) $("fraction-row-cpa2").hidden = c2 <= 0;
    $("val-amide-pct").textContent = amidePct.toFixed(1) + "%";
    $("val-sugar-pct").textContent = sugarPct.toFixed(1) + "%";
    $("val-water-pct").textContent = waterPct.toFixed(1) + "%";
    $("val-total-pct").textContent = (cpaPct + c2 + amidePct + sugarPct + waterPct).toFixed(1) + " wt%";
  }

  function componentName(name, fallback) {
    return name && name !== "None" ? name : fallback;
  }

  const DEFAULT_CUSTOM_SOLUTES = {
    cpa: [
      { name: "Dimethyl sulfoxide", smiles: "CS(C)=O" },
      { name: "Ethylene glycol", smiles: "OCCO" },
      { name: "Propylene glycol", smiles: "CC(O)CO" },
      { name: "Glycerol", smiles: "OCC(O)CO" },
      { name: "3-Methoxy-1,2-propanediol", smiles: "COCC(O)CO" },
      { name: "1,3-Propanediol", smiles: "OCCCO" },
      { name: "None", smiles: "" }
    ],
    amide: [
      { name: "None", smiles: "" },
      { name: "Formamide", smiles: "NC=O" },
      { name: "Acetamide", smiles: "CC(N)=O" },
      { name: "N-Methylformamide", smiles: "CNC=O" }
    ],
    sugar: [
      { name: "None", smiles: "" },
      { name: "D-(+)-Trehalose", smiles: "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O" },
      { name: "Sucrose", smiles: "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O" }
    ]
  };

  function isAmideCandidate(cand) {
    const smi = String((cand && cand.canonical_smiles) || "");
    const nm = String((cand && cand.chemical_name) || "").toLowerCase();
    return (
      nm.indexOf("amide") !== -1 ||
      nm.indexOf("pyrrolidone") !== -1 ||
      nm === "urea" ||
      /C\(=O\)N|NC=O|N\(C\)C=O|N1CCCC1=O|O=C1CCCN1/.test(smi)
    );
  }

  function buildCustomPourPalettes() {
    const cands = stage1Candidates();
    if (!cands || cands.length === 0) return DEFAULT_CUSTOM_SOLUTES;
    const cpa = [];
    const amide = [{ name: "None", smiles: "" }];
    const sugar = [{ name: "None", smiles: "" }];
    cands.forEach(function (c) {
      const entry = { name: c.chemical_name || c.catalog_id, smiles: c.canonical_smiles || "" };
      if (c.cryo_role === "extracellular_protectant") sugar.push(entry);
      else if (isAmideCandidate(c)) amide.push(entry);
      else cpa.push(entry);
    });
    if (cpa.length === 0 && amide.length > 1) {
      amide.slice(1).forEach(function (a) { cpa.push(a); });
      amide.length = 1;
    }
    cpa.push({ name: "None", smiles: "" });
    return { cpa: cpa, amide: amide, sugar: sugar };
  }

  function populateSoluteSelect(selectId, items, preferredName) {
    const sel = $(selectId);
    if (!sel) return;
    const list = items.slice();
    if (preferredName && !list.some(function (it) { return it.name === preferredName; })) {
      list.unshift({ name: preferredName, smiles: "" });
    }
    const prev = preferredName || sel.value || (list[0] ? list[0].name : "None");
    sel.innerHTML = list.map(function (it) {
      return '<option value="' + esc(it.name) + '" data-smiles="' + esc(it.smiles || "") + '">' + esc(it.name) + "</option>";
    }).join("");
    if (list.some(function (it) { return it.name === prev; })) {
      sel.value = prev;
    } else if (list[0]) {
      sel.value = list[0].name;
    }
  }

  function buildCoCpaOptions() {
    const palettes = buildCustomPourPalettes();
    const list = [{ name: "None", smiles: "" }];
    palettes.cpa.forEach(function (it) {
      if (it.name !== "None") list.push(it);
    });
    return list;
  }

  function syncCustomPourSoluteOptions(well) {
    const palettes = buildCustomPourPalettes();
    const firstExtra = (well && Array.isArray(well.extra_solutes) && well.extra_solutes.length > 0) ? well.extra_solutes[0] : null;
    populateSoluteSelect("pour-cpa-select", palettes.cpa, well ? (well.penetrating_cpa_name || "None") : null);
    populateSoluteSelect("pour-cpa2-select", buildCoCpaOptions(), firstExtra ? (firstExtra.name || "None") : "None");
    populateSoluteSelect("pour-amide-select", palettes.amide, well ? (well.amide_modulator_name || "None") : null);
    populateSoluteSelect("pour-sugar-select", palettes.sugar, well ? (well.extracellular_sugar_name || "None") : null);
  }

  function selectedOptionSmiles(selectId, soluteName) {
    const sel = $(selectId);
    const palettes = buildCustomPourPalettes();
    const all = palettes.cpa.concat(palettes.amide).concat(palettes.sugar)
      .concat(DEFAULT_CUSTOM_SOLUTES.cpa)
      .concat(DEFAULT_CUSTOM_SOLUTES.amide)
      .concat(DEFAULT_CUSTOM_SOLUTES.sugar);
    const hit = all.find(function (it) { return it.name === soluteName && it.smiles; });
    if (hit) return hit.smiles;
    if (sel && sel.selectedOptions && sel.selectedOptions[0]) {
      return sel.selectedOptions[0].getAttribute("data-smiles") || "";
    }
    return "";
  }

  function pourWellIntoVessel(well, animateStream) {
    if (!well) return;
    state.activeVesselWell = well;
    state.customPourDirty = false;
    const cpa = Number(well.penetrating_cpa_pct || 0);
    const firstExtra = (Array.isArray(well.extra_solutes) && well.extra_solutes.length > 0) ? well.extra_solutes[0] : null;
    const cpa2 = firstExtra ? Number(firstExtra.pct || 0) : 0;
    const amide = Number(well.amide_modulator_pct || 0);
    const sugar = Number(well.extracellular_sugar_pct || 0);
    const water = isNum(well.water_pct) ? Number(well.water_pct) : Math.max(0, 100 - cpa - cpa2 - amide - sugar);

    syncCustomPourSoluteOptions(well);
    $("vessel-well-id").textContent = well.well_id === "CUSTOM" ? "Custom mix" : ("Well " + well.well_id);
    $("lbl-cpa-name").textContent = componentName(well.penetrating_cpa_name, "Penetrating CPA");
    if ($("lbl-cpa2-name")) $("lbl-cpa2-name").textContent = firstExtra ? componentName(firstExtra.name, "Co-penetrating CPA") : "Co-penetrating CPA";
    $("lbl-amide-name").textContent = componentName(well.amide_modulator_name, "Amide modulator");
    $("lbl-sugar-name").textContent = componentName(well.extracellular_sugar_name, "Extracellular sugar");

    const parts = [];
    if (cpa > 0 && componentName(well.penetrating_cpa_name, "")) parts.push(well.penetrating_cpa_name);
    if (Array.isArray(well.extra_solutes)) {
      well.extra_solutes.forEach(function (ex) {
        if (ex && Number(ex.pct) > 0 && componentName(ex.name, "")) parts.push(ex.name);
      });
    }
    if (amide > 0 && componentName(well.amide_modulator_name, "")) parts.push(well.amide_modulator_name);
    if (sugar > 0 && componentName(well.extracellular_sugar_name, "")) parts.push(well.extracellular_sugar_name);
    parts.push("water");
    $("vessel-components-title").textContent = (well.well_id === "CUSTOM" ? "Scored custom mix: " : "Recipe: ") + parts.join(" + ");

    const pState = predictedPhysicalState(well.pred_glass_prob, well.predicted_state);
    const stateBadge = $("pred-state-badge");
    stateBadge.textContent = pState === "glass" ? "Predicted: clear glass" : pState === "haze" ? "Predicted: haze" : "Predicted: ice";
    stateBadge.className = "prov-badge " + (pState === "glass" ? "prov-cosmosac" : pState === "haze" ? "prov-pending" : "prov-lit");

    const v = wellViability(well);
    const viabReason = state.stage4Result && state.stage4Result.viability_model_status === "no_viability_data"
      ? "No viability data in pre-lab calibration, so viability is left blank."
      : "Not predicted for this well.";
    const lngReason = "One or more solutes in this recipe lack a QC-consistent ORCA or VT-2005/UD-2017 sigma profile.";
    const gertReason = "Mixture G^E/RT requires homogeneous VT-2005/UD-2017 or QC-consistent ORCA .orcacosmo profiles for every active solute in this recipe.";
    const gertEngineName = well.solute_ln_gamma_source === "opencosmors_orca"
      ? "openCOSMO-RS (openCOSMORS24a)"
      : (well.solute_ln_gamma_source === "cosmo_sac_ud2017" ? "COSMO-SAC (UD-2017)" : "COSMO-SAC (VT-2005)");
    $("pred-glass").innerHTML = isNum(well.pred_glass_prob)
      ? '<span title="Regression score on {glass=1, haze=0.45, ice=0}; not a calibrated probability.">' + esc(Number(well.pred_glass_prob).toFixed(3)) + "</span>"
      : missingHtml("Not predicted.");
    $("pred-uncert").innerHTML = numOrMissing(well.model_uncertainty, 3, "Not predicted.");
    $("pred-lngamma").innerHTML = isNum(well.solute_ln_gamma_253k)
      ? '<span title="' + esc(gertEngineName + " solute-mole-weighted ln(gamma, 253.15 K, supercooled-liquid reference)") + '">' +
        esc(Number(well.solute_ln_gamma_253k).toFixed(3)) +
        "</span>"
      : missingHtml(lngReason);
    $("pred-gert").innerHTML = isNum(well.ternary_ge_rt_253k)
      ? '<span title="' + esc("Mixture " + gertEngineName + " G^E/RT (253.15 K) = " + Number(well.ternary_ge_rt_253k).toFixed(4)) + '">' +
        esc(Number(well.ternary_ge_rt_253k).toFixed(3)) +
        "</span>"
      : missingHtml(gertReason);
    $("pred-osmolality").innerHTML = isNum(well.osmolality_osm_kg)
      ? '<span title="Ideal solute osmolality (excludes 0.29 Osm/kg isotonic carrier).">' +
        esc(Number(well.osmolality_osm_kg).toFixed(1) + " Osm/kg (" + (well.loading_protocol || "1-step") + ")") +
        "</span>"
      : missingHtml("Osmolality not available.");
    $("pred-cellvol").innerHTML = isNum(well.cell_vmin_protocol_ratio)
      ? '<span title="Molar Kleinhans (1998) 2P model using unreferenced empirical/illustrative generic mammalian reference-cell defaults (not cell-line specific); permeability determined from molecular structure (neutral, MW <= 180 Da, TPSA < 95 A^2). 1-step Vmin = ' + esc(fmtNum(well.cell_vmin_1step_ratio, 2)) +
        ' V0; protocol Vmin = ' + esc(fmtNum(well.cell_vmin_protocol_ratio, 2)) +
        ' V0; washout Vmax = ' + esc(fmtNum(well.cell_vmax_washout_ratio, 2)) + ' V0">' +
        esc(Number(well.cell_vmin_protocol_ratio).toFixed(2) + " / " + fmtNum(well.cell_vmax_washout_ratio, 2) + " V0 (" + (well.osmotic_safety_verdict || "safe") + ")") +
        "</span>"
      : missingHtml("Cell osmotic excursion not computed.");
    $("pred-viscosity").innerHTML = isNum(well.est_viscosity_298k_mpas)
      ? '<span title="Viscosity tier: ' + esc((well.viscosity_tier || "").replace("_", " ")) + '. -20 C VFT viscosity and Gordon-Taylor Tg are estimates (model_prediction).">' +
        esc(Number(well.est_viscosity_298k_mpas).toFixed(2) + " / " + fmtNum(well.est_viscosity_253k_mpas, 1) + " mPa.s (Tg " + fmtNum(well.est_tg_c, 0) + " C)") +
        "</span>"
      : missingHtml("Viscosity and Tg not computed.");
    $("pred-cwr").innerHTML = isNum(well.est_cwr_c_min)
      ? '<span title="' + esc(well.cwr_method_note || "") + '">' + esc(fmtCwr(well.est_cwr_c_min) + " (" + (well.devitrification_risk || "unknown") + ")") + "</span>"
      : '<span class="muted-meta" title="' + esc(well.cwr_method_note || "Outside fitted Hopkins 2012 Table 1 range; no CWR estimate.") + '">Out of range</span>';
    $("pred-viab").innerHTML = numOrMissing(v, 1, viabReason, "%");
    $("pred-ucb").innerHTML = numOrMissing(pick(well, ["acquisition_score", "active_learning_score"]), 3, "Not computed.");

    const isExtrap = well.in_training_domain === false;
    const extrapBadge = $("pred-extrap-badge");
    const domNoteEl = $("pred-domain-note");
    extrapBadge.hidden = !isExtrap;
    if (isExtrap || well.domain_note) {
      domNoteEl.hidden = false;
      domNoteEl.className = "pred-domain-note" + (isExtrap ? "" : " is-in-domain");
      domNoteEl.textContent = well.domain_note || (isExtrap ? "Multi-solute exploration outside single-solute prior." : "Within measured range.");
    } else {
      domNoteEl.hidden = true;
      domNoteEl.textContent = "";
    }

    $("pour-cpa").value = String(cpa);
    if ($("pour-cpa2")) $("pour-cpa2").value = String(cpa2);
    $("pour-amide").value = String(amide);
    $("pour-sugar").value = String(sugar);
    $("pour-cpa-lbl").textContent = cpa.toFixed(1) + "%";
    if ($("pour-cpa2-lbl")) $("pour-cpa2-lbl").textContent = cpa2.toFixed(1) + "%";
    $("pour-amide-lbl").textContent = amide.toFixed(1) + "%";
    $("pour-sugar-lbl").textContent = sugar.toFixed(1) + "%";

    updateVesselLayersSvg(cpa, amide, sugar, water, animateStream, cpa2);
  }

  function ensureNonEmptySoluteSelected(selectId, excludeValue) {
    const sel = $(selectId);
    if (!sel || sel.value !== "None" || !sel.options) return;
    let fallbackVal = "";
    for (let i = 0; i < sel.options.length; i++) {
      const optVal = sel.options[i].value;
      if (!optVal || optVal === "None") continue;
      if (!fallbackVal) fallbackVal = optVal;
      if (!excludeValue || optVal !== excludeValue) {
        sel.value = optVal;
        return;
      }
    }
    if (fallbackVal) sel.value = fallbackVal;
  }

  function handleCustomPourSliders(changedId, opts) {
    const options = opts || {};
    if (stopPlateAnimation(true)) renderPlateSvg();
    let cpa = parseFloat($("pour-cpa").value) || 0;
    let cpa2 = parseFloat(($("pour-cpa2") && $("pour-cpa2").value) || "0") || 0;
    let amide = parseFloat($("pour-amide").value) || 0;
    let sugar = parseFloat($("pour-sugar").value) || 0;
    if (changedId === "pour-cpa" && cpa > 0) {
      const curCpa2 = ($("pour-cpa2-select") && $("pour-cpa2-select").value) || "";
      ensureNonEmptySoluteSelected("pour-cpa-select", curCpa2 !== "None" ? curCpa2 : "");
      if ($("pour-cpa-select") && $("pour-cpa-select").value === "None") { cpa = 0; $("pour-cpa").value = "0"; }
    }
    if (changedId === "pour-cpa2" && cpa2 > 0) {
      const curCpa = ($("pour-cpa-select") && $("pour-cpa-select").value) || "";
      ensureNonEmptySoluteSelected("pour-cpa2-select", curCpa !== "None" ? curCpa : "");
      if ($("pour-cpa2-select") && $("pour-cpa2-select").value === "None") { cpa2 = 0; if ($("pour-cpa2")) $("pour-cpa2").value = "0"; }
    }
    if (changedId === "pour-amide" && amide > 0) {
      ensureNonEmptySoluteSelected("pour-amide-select");
      if ($("pour-amide-select") && $("pour-amide-select").value === "None") { amide = 0; $("pour-amide").value = "0"; }
    }
    if (changedId === "pour-sugar" && sugar > 0) {
      ensureNonEmptySoluteSelected("pour-sugar-select");
      if ($("pour-sugar-select") && $("pour-sugar-select").value === "None") { sugar = 0; $("pour-sugar").value = "0"; }
    }

    if (changedId === "pour-cpa-select" && $("pour-cpa-select")) {
      if ($("pour-cpa-select").value === "None") {
        cpa = 0;
        $("pour-cpa").value = "0";
      } else if (cpa <= 0) {
        const room = Math.max(0, 95.0 - cpa2 - amide - sugar);
        if (room >= 0.5) cpa = Math.min(20.0, room);
        else if (amide >= sugar && amide >= 5.0) { amide -= 5.0; $("pour-amide").value = String(amide); cpa = 5.0; }
        else if (sugar >= 5.0) { sugar -= 5.0; $("pour-sugar").value = String(sugar); cpa = 5.0; }
        $("pour-cpa").value = String(cpa);
      }
    }
    if (changedId === "pour-cpa2-select" && $("pour-cpa2-select")) {
      if ($("pour-cpa2-select").value === "None") {
        cpa2 = 0;
        if ($("pour-cpa2")) $("pour-cpa2").value = "0";
      } else if (cpa2 <= 0) {
        const room = Math.max(0, 95.0 - cpa - amide - sugar);
        if (room >= 0.5) cpa2 = Math.min(15.0, room);
        else if (cpa >= 5.0) { cpa -= 5.0; $("pour-cpa").value = String(cpa); cpa2 = 5.0; }
        if ($("pour-cpa2")) $("pour-cpa2").value = String(cpa2);
      }
    }
    if (changedId === "pour-amide-select" && $("pour-amide-select")) {
      if ($("pour-amide-select").value === "None") {
        amide = 0;
        $("pour-amide").value = "0";
      } else if (amide <= 0) {
        const room = Math.max(0, 95.0 - cpa - cpa2 - sugar);
        if (room >= 0.5) amide = Math.min(10.0, room);
        else if (cpa >= sugar && cpa >= 5.0) { cpa -= 5.0; $("pour-cpa").value = String(cpa); amide = 5.0; }
        else if (sugar >= 5.0) { sugar -= 5.0; $("pour-sugar").value = String(sugar); amide = 5.0; }
        $("pour-amide").value = String(amide);
      }
    }
    if (changedId === "pour-sugar-select" && $("pour-sugar-select")) {
      if ($("pour-sugar-select").value === "None") {
        sugar = 0;
        $("pour-sugar").value = "0";
      } else if (sugar <= 0) {
        const room = Math.max(0, 95.0 - cpa - cpa2 - amide);
        if (room >= 0.5) sugar = Math.min(5.0, room);
        else if (cpa >= amide && cpa >= 5.0) { cpa -= 5.0; $("pour-cpa").value = String(cpa); sugar = 5.0; }
        else if (amide >= 5.0) { amide -= 5.0; $("pour-amide").value = String(amide); sugar = 5.0; }
        $("pour-sugar").value = String(sugar);
      }
    }
    if (cpa + cpa2 + amide + sugar > 95.0) {
      if (changedId === "pour-cpa" || changedId === "pour-cpa-select") {
        cpa = Math.max(0, 95.0 - cpa2 - amide - sugar);
        $("pour-cpa").value = String(cpa);
      } else if (changedId === "pour-cpa2" || changedId === "pour-cpa2-select") {
        cpa2 = Math.max(0, 95.0 - cpa - amide - sugar);
        if ($("pour-cpa2")) $("pour-cpa2").value = String(cpa2);
      } else if (changedId === "pour-amide" || changedId === "pour-amide-select") {
        amide = Math.max(0, 95.0 - cpa - cpa2 - sugar);
        $("pour-amide").value = String(amide);
      } else {
        sugar = Math.max(0, 95.0 - cpa - cpa2 - amide);
        $("pour-sugar").value = String(sugar);
      }
    }
    const cpaName = ($("pour-cpa-select") && $("pour-cpa-select").value) || "Penetrating CPA";
    const cpa2Name = ($("pour-cpa2-select") && $("pour-cpa2-select").value) || "None";
    const amideName = ($("pour-amide-select") && $("pour-amide-select").value) || "Amide modulator";
    const sugarName = ($("pour-sugar-select") && $("pour-sugar-select").value) || "Extracellular sugar";
    $("lbl-cpa-name").textContent = cpa > 0 && cpaName !== "None" ? cpaName : "Penetrating CPA";
    if ($("lbl-cpa2-name")) $("lbl-cpa2-name").textContent = cpa2 > 0 && cpa2Name !== "None" ? cpa2Name : "Co-penetrating CPA";
    $("lbl-amide-name").textContent = amide > 0 && amideName !== "None" ? amideName : "Amide modulator";
    $("lbl-sugar-name").textContent = sugar > 0 && sugarName !== "None" ? sugarName : "Extracellular sugar";

    const water = Math.max(0, 100.0 - cpa - cpa2 - amide - sugar);
    $("pour-cpa-lbl").textContent = cpa.toFixed(1) + "%";
    if ($("pour-cpa2-lbl")) $("pour-cpa2-lbl").textContent = cpa2.toFixed(1) + "%";
    $("pour-amide-lbl").textContent = amide.toFixed(1) + "%";
    $("pour-sugar-lbl").textContent = sugar.toFixed(1) + "%";
    $("vessel-well-id").textContent = "Custom mix";
    $("vessel-components-title").textContent = "Custom manual pour (click Score custom mix to evaluate).";
    $("pred-state-badge").textContent = "Custom mix";
    $("pred-state-badge").className = "prov-badge prov-lit";
    ["pred-glass", "pred-uncert", "pred-lngamma", "pred-gert", "pred-osmolality", "pred-cellvol", "pred-viscosity", "pred-cwr", "pred-viab", "pred-ucb"].forEach(function (id) {
      setMissing($(id), "Click Score custom mix to evaluate this pour.");
    });
    $("pred-extrap-badge").hidden = true;
    $("pred-domain-note").hidden = true;
    state.activeVesselWell = null;
    state.customPourDirty = true;
    updateVesselLayersSvg(cpa, amide, sugar, water, false, cpa2);
    if (!options.fromRestore) {
      scheduleWorkspaceSave();
    }
  }

  async function scoreCustomMix() {
    if (blockIfWorkspaceBusy("Stage 4")) return;
    if (!requireStagePrerequisites(4)) return;
    if (stopPlateAnimation(true)) renderPlateSvg();
    const btn = $("btn-score-custom-pour");
    const cpaPct = parseFloat($("pour-cpa").value) || 0;
    const cpa2Pct = parseFloat(($("pour-cpa2") && $("pour-cpa2").value) || "0") || 0;
    const amidePct = parseFloat($("pour-amide").value) || 0;
    const sugarPct = parseFloat($("pour-sugar").value) || 0;
    const waterPct = Math.max(0, Number((100.0 - cpaPct - cpa2Pct - amidePct - sugarPct).toFixed(1)));

    if (waterPct < 5.0) {
      showBanner("Keep at least 5.0 wt% water so total solute + water balances cleanly.", "error");
      return;
    }
    let cpaName = ($("pour-cpa-select") && $("pour-cpa-select").value) || "None";
    let cpa2Name = ($("pour-cpa2-select") && $("pour-cpa2-select").value) || "None";
    let amideName = ($("pour-amide-select") && $("pour-amide-select").value) || "None";
    let sugarName = ($("pour-sugar-select") && $("pour-sugar-select").value) || "None";
    if (cpaPct > 0 && cpaName === "None") {
      showBanner("Choose a penetrating CPA in the dropdown or set Penetrating CPA to 0.0%.", "error");
      return;
    }
    if (cpa2Pct > 0 && cpa2Name === "None") {
      showBanner("Choose a co-penetrating CPA in the dropdown or set Co-CPA to 0.0%.", "error");
      return;
    }
    if (cpaPct > 0 && cpa2Pct > 0 && cpaName !== "None" && cpaName === cpa2Name) {
      showBanner("Penetrating CPA and Co-CPA cannot be the same solute; choose a different Co-CPA or set Co-CPA to 0.0%.", "error");
      return;
    }
    if (amidePct > 0 && amideName === "None") {
      showBanner("Choose an amide modulator in the dropdown or set Amide modulator to 0.0%.", "error");
      return;
    }
    if (sugarPct > 0 && sugarName === "None") {
      showBanner("Choose an extracellular sugar in the dropdown or set Extracellular sugar to 0.0%.", "error");
      return;
    }
    if (cpaPct <= 0) cpaName = "None";
    if (cpa2Pct <= 0) cpa2Name = "None";
    if (amidePct <= 0) amideName = "None";
    if (sugarPct <= 0) sugarName = "None";
    let uploadedCsv = null;
    let notifiedDemo = false;
    if (state.stage4Mode === "upload") {
      let rawUp = $("s4-plate-csv-input").value.trim();
      if (!rawUp) {
        state.userPlateUploaded = false;
        if (!state.demoData.samplePlateCsv) {
          await loadDemoDataBundle(false);
        }
        if (state.demoData.samplePlateCsv) {
          $("s4-plate-csv-input").value = state.demoData.samplePlateCsv;
          rawUp = state.demoData.samplePlateCsv.trim();
          syncStage4PresetButtons();
          notifyDemoSampleExecution("Stage 4", "data/sample_96well_upload.csv");
          notifiedDemo = true;
        }
      } else if (!state.userPlateUploaded) {
        if (!state.demoData.samplePlateCsv) {
          await loadDemoDataBundle(false);
        }
        const upNorm = normCsv(rawUp);
        const sampleNorm = normCsv(state.demoData.samplePlateCsv);
        const hopkinsNorm = normCsv(state.demoData.hopkinsCwrCsv);
        if (sampleNorm && upNorm === sampleNorm) {
          notifyDemoSampleExecution("Stage 4", "data/sample_96well_upload.csv");
          notifiedDemo = true;
        } else if (hopkinsNorm && upNorm === hopkinsNorm) {
          notifyDemoSampleExecution("Stage 4", "data/hopkins2012_cwr_benchmark.csv");
          notifiedDemo = true;
        }
      }
      if (rawUp) uploadedCsv = rawUp;
    }
    if (!notifiedDemo && isUsingBuiltInDemoCatalog()) {
      notifyDemoSampleExecution("Stage 4");
    }
    const stage2Recs = getStage2Records();
    const mixUploads = buildUploadedProfiles();

    state.customMixBusy = true;
    setBusyTask(4, "custom formulation scoring");
    syncStageFlowButtons();
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Scoring...";
    }
    showBanner("", "");
    try {
      const extraSolutesPayload = (cpa2Pct > 0 && cpa2Name !== "None")
        ? [{
          name: cpa2Name,
          smiles: selectedOptionSmiles("pour-cpa2-select", cpa2Name),
          pct: cpa2Pct,
          role: "penetrating"
        }]
        : [];
      const mixBody = {
        penetrating_cpa_name: cpaName,
        penetrating_cpa_smiles: cpaName !== "None" ? selectedOptionSmiles("pour-cpa-select", cpaName) : "",
        penetrating_cpa_pct: cpaPct,
        amide_modulator_name: amideName,
        amide_modulator_smiles: amideName !== "None" ? selectedOptionSmiles("pour-amide-select", amideName) : "",
        amide_modulator_pct: amidePct,
        extracellular_sugar_name: sugarName,
        extracellular_sugar_smiles: sugarName !== "None" ? selectedOptionSmiles("pour-sugar-select", sugarName) : "",
        extracellular_sugar_pct: sugarPct,
        extra_solutes: extraSolutesPayload,
        water_pct: waterPct,
        candidates: stage1Candidates(),
        solvation_records: stage2Recs && stage2Recs.length > 0 ? stage2Recs : null,
        uploaded_plate_csv: uploadedCsv,
        exploration_beta: parseNumericField("s4-beta", 1.2, false),
        viability_floor_pct: parseNumericField("s4-viability-floor", 70.0, false)
      };
      if (Object.keys(mixUploads.profiles).length > 0) {
        mixBody.uploaded_orcacosmo = mixUploads.profiles;
      }
      const res = await apiFetch("/api/pipeline/stage4/score-mix", {
        method: "POST",
        body: mixBody
      });
      if (res && res.well) {
        pourWellIntoVessel(res.well, true);
        if (res.console_log) {
          state.s4CustomConsoleLog = String(res.console_log);
          const baseLog = (state.stage4Result && state.stage4Result.console_log)
            ? (state.stage4Result.console_log + "\n\n" + res.console_log)
            : res.console_log;
          setStageConsoleOutput("s4-console-pre", "s4-log-badge", "s4-copy-feedback", baseLog, res.console_log);
        }
        saveWorkspaceSnapshotNow();
        showBanner("Scored custom 100.0 wt% formulation in the cryovial.", "ok");
      }
    } catch (err) {
      if (!isQuietError(err)) showBanner(err.message, "error");
    } finally {
      state.customMixBusy = false;
      clearBusyTask();
      syncStageFlowButtons();
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Score custom mix";
      }
    }
  }

  function resetEmptyVesselState(opts) {
    const options = opts || {};
    state.activeVesselWell = null;
    state.customPourDirty = false;
    const palettes = buildCustomPourPalettes();
    const defaultCpa = (palettes.cpa && palettes.cpa[0] && palettes.cpa[0].name) || "None";
    syncCustomPourSoluteOptions({
      penetrating_cpa_name: defaultCpa,
      amide_modulator_name: "None",
      extracellular_sugar_name: "None"
    });
    $("vessel-well-id").textContent = "Well A1";
    $("lbl-cpa-name").textContent = "Penetrating CPA";
    if ($("lbl-cpa2-name")) $("lbl-cpa2-name").textContent = "Co-penetrating CPA";
    $("lbl-amide-name").textContent = "Amide modulator";
    $("lbl-sugar-name").textContent = "Extracellular sugar";
    $("vessel-components-title").textContent = "Click any well on the plate or adjust sliders to test custom pours.";
    $("pred-state-badge").textContent = "Model preview";
    $("pred-state-badge").className = "prov-badge prov-model";
    ["pred-glass", "pred-uncert", "pred-lngamma", "pred-gert", "pred-osmolality", "pred-cellvol", "pred-viscosity", "pred-cwr", "pred-viab", "pred-ucb"].forEach(function (id) {
      const el = $(id);
      if (el) el.textContent = "-";
    });
    $("pred-extrap-badge").hidden = true;
    $("pred-domain-note").hidden = true;
    $("pour-cpa").value = "0";
    if ($("pour-cpa2")) $("pour-cpa2").value = "0";
    $("pour-amide").value = "0";
    $("pour-sugar").value = "0";
    $("pour-cpa-lbl").textContent = "0.0%";
    if ($("pour-cpa2-lbl")) $("pour-cpa2-lbl").textContent = "0.0%";
    $("pour-amide-lbl").textContent = "0.0%";
    $("pour-sugar-lbl").textContent = "0.0%";
    updateVesselLayersSvg(0, 0, 0, 100, !options.noAnimate, 0);
  }

  /* Stage-focused Python script drawer (dynamic live script + read-only backend module) */
  const BACKEND_MODULE_FILENAMES = {
    stage1: "stage1_curation.py",
    stage2: "stage2_solvation.py",
    stage3: "stage3_gromacs.py",
    stage4: "pipeline_al.py"
  };

  function pyJsonLiteral(val) {
    return "json.loads(" + JSON.stringify(JSON.stringify(val)) + ")";
  }

  function pyStage1LoaderBlock(p) {
    const lines = [
      "# Live Stage 1 curation parameters carried across the pipeline",
      "MAX_PENETRATING_MW = " + Number(p.maxPenMw).toFixed(1),
      "MAX_PENETRATING_LOGP = " + Number(p.maxLogp).toFixed(2),
      "MIN_H_BONDS = " + Number(p.minHbonds),
      "MAX_EXTRACELLULAR_MW = " + Number(p.maxExtraMw).toFixed(1)
    ];
    if (p.catalogFile) {
      lines.push('CATALOG_PATH = resolve_data_dir() / "' + p.catalogFile + '"');
      lines.push('CATALOG_CSV_TEXT = CATALOG_PATH.read_text(encoding="utf-8")');
    } else {
      lines.push("CATALOG_CSV_TEXT = " + pyJsonLiteral(p.csvText || ""));
    }
    return lines;
  }

  function buildLiveStagePythonScript(moduleName) {
    const mod = moduleName || state.activeTab || "stage1";
    const p = currentStage1Params();
    const header = [
      "# Virtual Cryoprotectant Workspace | Live reproducible Python script (" + mod.toUpperCase() + ")",
      "# Updates dynamically whenever you change parameters or carry data across Stages 1 to 4.",
      "# Run from the workspace folder: uv run python run_" + mod + "_live.py",
      "",
      "from __future__ import annotations",
      "",
      "import json"
    ];

    if (mod === "stage1") {
      return header.concat([
        "from vcw.stage1_curation import curate_catalog_csv",
        "from vcw.system_preflight import resolve_data_dir",
        ""
      ], pyStage1LoaderBlock(p), [
        "",
        "stage1_out = curate_catalog_csv(",
        "    csv_text=CATALOG_CSV_TEXT,",
        "    max_penetrating_mw=MAX_PENETRATING_MW,",
        "    max_penetrating_logp=MAX_PENETRATING_LOGP,",
        "    min_h_bonds=MIN_H_BONDS,",
        "    max_extracellular_mw=MAX_EXTRACELLULAR_MW,",
        ")",
        'candidates = stage1_out["candidates"]',
        'quarantined = stage1_out["quarantined"]',
        "print(",
        '    f"Stage 1 retained {len(candidates)} / {stage1_out[\'total_rows\']} compounds "',
        '    f"(Pen MW < {MAX_PENETRATING_MW:.1f} g/mol, LogP < {MAX_PENETRATING_LOGP:.2f}, "',
        '    f"H-bonds >= {MIN_H_BONDS}, Extra MW <= {MAX_EXTRACELLULAR_MW:.1f} g/mol; "',
        '    f"{len(quarantined)} quarantined)."',
        ")",
        "for row in candidates:",
        '    print(f"  - {row[\'chemical_name\']} ({row[\'cryo_role\']}): MW={row[\'mw\']:.1f}, LogP={row[\'logp\']:.2f}")',
        ""
      ]).join("\n");
    }

    if (mod === "stage2") {
      const uploads = buildUploadedProfiles();
      const hasUploads = Object.keys(uploads.profiles).length > 0;
      const runOrcaFlag = Boolean(state.systemStatus.orcaAvailable && state.stage2UsedOrca);
      return header.concat([
        "from vcw.stage1_curation import curate_catalog_csv",
        "from vcw.stage2_solvation import evaluate_solvation_stage",
        "from vcw.system_preflight import resolve_data_dir",
        ""
      ], pyStage1LoaderBlock(p), [
        "",
        "TEMPS_K = [298.15, 253.15]",
        "RUN_ORCA_LOCALLY = " + (runOrcaFlag ? "True" : "False"),
        "UPLOADED_ORCACOSMO = " + (hasUploads ? pyJsonLiteral(uploads.profiles) : "None"),
        "",
        "stage1_out = curate_catalog_csv(",
        "    csv_text=CATALOG_CSV_TEXT,",
        "    max_penetrating_mw=MAX_PENETRATING_MW,",
        "    max_penetrating_logp=MAX_PENETRATING_LOGP,",
        "    min_h_bonds=MIN_H_BONDS,",
        "    max_extracellular_mw=MAX_EXTRACELLULAR_MW,",
        ")",
        "stage2_out = evaluate_solvation_stage(",
        '    candidates=stage1_out["candidates"],',
        "    temps_k=TEMPS_K,",
        "    uploaded_orcacosmo=UPLOADED_ORCACOSMO,",
        "    run_orca=RUN_ORCA_LOCALLY,",
        ")",
        'records = stage2_out["records"]',
        'ternary = stage2_out.get("ternary_cocktails", [])',
        'print(f"Stage 2 evaluated {len(records)} Stage 1 candidates and {len(ternary)} ternary 253.15 K pairs.")',
        "for rec in records:",
        '    print(f"  - {rec[\'chemical_name\']}: status={rec.get(\'status\')}, ln_gamma_253k={rec.get(\'ln_gamma_253k\')}")',
        ""
      ]).join("\n");
    }

    if (mod === "stage3") {
      const gmxOk = Boolean(state.systemStatus.gmxAvailable && state.systemStatus.isLocalhost);
      const ckPcts = syncCocktailWaterLabel();
      let ckCpaName = ($("s3-ck-cpa-select") && $("s3-ck-cpa-select").value) || "None";
      let ckAmName = ($("s3-ck-amide-select") && $("s3-ck-amide-select").value) || "None";
      let ckSugName = ($("s3-ck-sugar-select") && $("s3-ck-sugar-select").value) || "None";
      if (ckPcts.cpa <= 0) ckCpaName = "None";
      if (ckPcts.am <= 0) ckAmName = "None";
      if (ckPcts.sug <= 0) ckSugName = "None";
      const effCkCpaPct = ckCpaName === "None" ? 0.0 : ckPcts.cpa;
      const effCkAmPct = ckAmName === "None" ? 0.0 : ckPcts.am;
      const effCkSugPct = ckSugName === "None" ? 0.0 : ckPcts.sug;
      const ckExtras = getActiveS3ExtraSolutes();
      const effCkExtraPct = ckExtras.reduce(function (acc, it) { return acc + (Number(it.pct) || 0); }, 0);
      const effCkWatPct = Math.max(0, Number((100.0 - effCkCpaPct - effCkAmPct - effCkSugPct - effCkExtraPct).toFixed(1)));
      const ckCpaSmiles = ckCpaName !== "None" ? selectedOptionSmiles("s3-ck-cpa-select", ckCpaName) : "";
      const ckAmSmiles = ckAmName !== "None" ? selectedOptionSmiles("s3-ck-amide-select", ckAmName) : "";
      const ckSugSmiles = ckSugName !== "None" ? selectedOptionSmiles("s3-ck-sugar-select", ckSugName) : "";
      return header.concat([
        "from vcw.stage1_curation import curate_catalog_csv",
        "from vcw.stage3_gromacs import prepare_3d_solvation_stage, simulate_cocktail_md_box",
        "from vcw.system_preflight import resolve_data_dir",
        ""
      ], pyStage1LoaderBlock(p), [
        "",
        "RUN_GMX_LOCAL = " + (gmxOk ? "True" : "False"),
        "COCKTAIL_CPA_NAME = " + pyJsonLiteral(ckCpaName),
        "COCKTAIL_CPA_SMILES = " + pyJsonLiteral(ckCpaSmiles),
        "COCKTAIL_CPA_WT_PCT = " + Number(effCkCpaPct).toFixed(1),
        "COCKTAIL_AMIDE_NAME = " + pyJsonLiteral(ckAmName),
        "COCKTAIL_AMIDE_SMILES = " + pyJsonLiteral(ckAmSmiles),
        "COCKTAIL_AMIDE_WT_PCT = " + Number(effCkAmPct).toFixed(1),
        "COCKTAIL_SUGAR_NAME = " + pyJsonLiteral(ckSugName),
        "COCKTAIL_SUGAR_SMILES = " + pyJsonLiteral(ckSugSmiles),
        "COCKTAIL_SUGAR_WT_PCT = " + Number(effCkSugPct).toFixed(1),
        "COCKTAIL_EXTRA_SOLUTES = " + pyJsonLiteral(ckExtras),
        "COCKTAIL_WATER_WT_PCT = " + Number(effCkWatPct).toFixed(1),
        "",
        "stage1_out = curate_catalog_csv(",
        "    csv_text=CATALOG_CSV_TEXT,",
        "    max_penetrating_mw=MAX_PENETRATING_MW,",
        "    max_penetrating_logp=MAX_PENETRATING_LOGP,",
        "    min_h_bonds=MIN_H_BONDS,",
        "    max_extracellular_mw=MAX_EXTRACELLULAR_MW,",
        ")",
        "stage3_out = prepare_3d_solvation_stage(",
        '    candidates=stage1_out["candidates"],',
        "    run_gmx_solvate=RUN_GMX_LOCAL,",
        ")",
        'print(f"Stage 3 prepared {len(stage3_out[\'records\'])} conformer and rheology packages.")',
        "if COCKTAIL_CPA_WT_PCT + COCKTAIL_AMIDE_WT_PCT + COCKTAIL_SUGAR_WT_PCT + sum(x['pct'] for x in COCKTAIL_EXTRA_SOLUTES) > 0.1 and COCKTAIL_WATER_WT_PCT >= 5.0:",
        "    cocktail_out = simulate_cocktail_md_box(",
        "        penetrating_cpa_name=COCKTAIL_CPA_NAME,",
        "        penetrating_cpa_smiles=COCKTAIL_CPA_SMILES,",
        "        penetrating_cpa_pct=COCKTAIL_CPA_WT_PCT,",
        "        amide_modulator_name=COCKTAIL_AMIDE_NAME,",
        "        amide_modulator_smiles=COCKTAIL_AMIDE_SMILES,",
        "        amide_modulator_pct=COCKTAIL_AMIDE_WT_PCT,",
        "        extracellular_sugar_name=COCKTAIL_SUGAR_NAME,",
        "        extracellular_sugar_smiles=COCKTAIL_SUGAR_SMILES,",
        "        extracellular_sugar_pct=COCKTAIL_SUGAR_WT_PCT,",
        "        extra_solutes=COCKTAIL_EXTRA_SOLUTES,",
        "        water_pct=COCKTAIL_WATER_WT_PCT,",
        "        box_nm=2.6,",
        "        npt_steps=250,",
        "        run_gmx_md=RUN_GMX_LOCAL,",
        '        candidates=stage1_out["candidates"],',
        "    )",
        "    print(",
        '        f"Cocktail 253.15 K rheology: eta_25C={cocktail_out[\'est_viscosity_298k_mpas\']:.2f} mPa.s, "',
        '        f"Tg={cocktail_out[\'est_tg_c\']:.1f} C, gmx_md={cocktail_out[\'gmx_md_executed\']}"',
        "    )",
        ""
      ]).join("\n");
    }

    // stage4
    const betaVal = parseNumericField("s4-beta", 1.2, false);
    const viabVal = parseNumericField("s4-viability-floor", 70.0, false);
    const isUploadMode = state.stage4Mode === "upload";
    const rawPlateTxt = normCsv(($("s4-plate-csv-input") && $("s4-plate-csv-input").value) || "");
    const sampleTrim = normCsv(state.demoData.samplePlateCsv);
    const hopkinsTrim = normCsv(state.demoData.hopkinsCwrCsv);
    const plateLines = [];
    if (!isUploadMode) {
      plateLines.push("UPLOADED_PLATE_CSV = None");
    } else if (!state.userPlateUploaded && (!rawPlateTxt || (sampleTrim && rawPlateTxt === sampleTrim))) {
      plateLines.push('UPLOADED_PLATE_CSV = (resolve_data_dir() / "sample_96well_upload.csv").read_text(encoding="utf-8")');
    } else if (!state.userPlateUploaded && hopkinsTrim && rawPlateTxt === hopkinsTrim) {
      plateLines.push('UPLOADED_PLATE_CSV = (resolve_data_dir() / "hopkins2012_cwr_benchmark.csv").read_text(encoding="utf-8")');
    } else {
      plateLines.push("UPLOADED_PLATE_CSV = " + pyJsonLiteral(rawPlateTxt));
    }

    let pourCpaPct = parseFloat(($("pour-cpa") && $("pour-cpa").value) || "0") || 0;
    let pourCpa2Pct = parseFloat(($("pour-cpa2") && $("pour-cpa2").value) || "0") || 0;
    let pourAmPct = parseFloat(($("pour-amide") && $("pour-amide").value) || "0") || 0;
    let pourSugPct = parseFloat(($("pour-sugar") && $("pour-sugar").value) || "0") || 0;
    let pourCpaName = ($("pour-cpa-select") && $("pour-cpa-select").value) || "None";
    let pourCpa2Name = ($("pour-cpa2-select") && $("pour-cpa2-select").value) || "None";
    let pourAmName = ($("pour-amide-select") && $("pour-amide-select").value) || "None";
    let pourSugName = ($("pour-sugar-select") && $("pour-sugar-select").value) || "None";
    if (pourCpaPct <= 0 || pourCpaName === "None") { pourCpaName = "None"; pourCpaPct = 0; }
    if (pourCpa2Pct <= 0 || pourCpa2Name === "None") { pourCpa2Name = "None"; pourCpa2Pct = 0; }
    if (pourAmPct <= 0 || pourAmName === "None") { pourAmName = "None"; pourAmPct = 0; }
    if (pourSugPct <= 0 || pourSugName === "None") { pourSugName = "None"; pourSugPct = 0; }
    const pourWaterPct = Math.max(0, Number((100.0 - pourCpaPct - pourCpa2Pct - pourAmPct - pourSugPct).toFixed(1)));
    const pourCpaSmi = pourCpaName !== "None" ? selectedOptionSmiles("pour-cpa-select", pourCpaName) : "";
    const pourCpa2Smi = pourCpa2Name !== "None" ? selectedOptionSmiles("pour-cpa2-select", pourCpa2Name) : "";
    const pourAmSmi = pourAmName !== "None" ? selectedOptionSmiles("pour-amide-select", pourAmName) : "";
    const pourSugSmi = pourSugName !== "None" ? selectedOptionSmiles("pour-sugar-select", pourSugName) : "";
    const pourExtraList = pourCpa2Pct > 0
      ? [{ name: pourCpa2Name, smiles: pourCpa2Smi, pct: pourCpa2Pct, role: "penetrating" }]
      : [];
    const s4Uploads = buildUploadedProfiles();
    const s4HasUploads = Object.keys(s4Uploads.profiles).length > 0;
    const s4RunOrca = Boolean(state.systemStatus.orcaAvailable && state.stage2UsedOrca);

    return header.concat([
      "from vcw.pipeline_al import run_active_learning_plate, score_custom_formulation",
      "from vcw.stage1_curation import curate_catalog_csv",
      "from vcw.stage2_solvation import evaluate_solvation_stage",
      "from vcw.system_preflight import resolve_data_dir",
      ""
    ], pyStage1LoaderBlock(p), [
      "",
      "INCLUDE_STAGE2_SOLVATION = " + (state.stage2Result ? "True" : "False"),
      "RUN_ORCA_LOCALLY = " + (s4RunOrca ? "True" : "False"),
      "UPLOADED_ORCACOSMO = " + (s4HasUploads ? pyJsonLiteral(s4Uploads.profiles) : "None"),
      "EXPLORATION_BETA = " + Number(betaVal).toFixed(2),
      "VIABILITY_FLOOR_PCT = " + Number(viabVal).toFixed(1)
    ], plateLines, [
      "",
      "stage1_out = curate_catalog_csv(",
      "    csv_text=CATALOG_CSV_TEXT,",
      "    max_penetrating_mw=MAX_PENETRATING_MW,",
      "    max_penetrating_logp=MAX_PENETRATING_LOGP,",
      "    min_h_bonds=MIN_H_BONDS,",
      "    max_extracellular_mw=MAX_EXTRACELLULAR_MW,",
      ")",
      "solvation_records = (",
      "    evaluate_solvation_stage(",
      '        stage1_out["candidates"],',
      "        uploaded_orcacosmo=UPLOADED_ORCACOSMO,",
      "        run_orca=RUN_ORCA_LOCALLY,",
      '    )["records"]',
      "    if INCLUDE_STAGE2_SOLVATION",
      "    else None",
      ")",
      "stage4_out = run_active_learning_plate(",
      '    candidates=stage1_out["candidates"],',
      "    solvation_records=solvation_records,",
      "    uploaded_orcacosmo=UPLOADED_ORCACOSMO,",
      "    uploaded_plate_csv=UPLOADED_PLATE_CSV,",
      "    exploration_beta=EXPLORATION_BETA,",
      "    viability_floor_pct=VIABILITY_FLOOR_PCT,",
      ")",
      'top_well = stage4_out["wells"][0]',
      'top_cwr = f"{top_well[\'est_cwr_c_min\']} C/min" if top_well.get("est_cwr_c_min") is not None else "out of range"',
      "print(",
      '    f"Stage 4 generated {len(stage4_out[\'wells\'])} recipes (top well {top_well[\'well_id\']}: "',
      '    f"glass_score={top_well[\'pred_glass_prob\']:.3f}, CWR={top_cwr})."',
      ")",
      "CUSTOM_CPA_WT_PCT = " + Number(pourCpaPct).toFixed(1),
      "CUSTOM_EXTRA_SOLUTES = " + pyJsonLiteral(pourExtraList),
      "CUSTOM_AMIDE_WT_PCT = " + Number(pourAmPct).toFixed(1),
      "CUSTOM_SUGAR_WT_PCT = " + Number(pourSugPct).toFixed(1),
      "CUSTOM_WATER_WT_PCT = " + Number(pourWaterPct).toFixed(1),
      "if CUSTOM_CPA_WT_PCT + sum(x['pct'] for x in CUSTOM_EXTRA_SOLUTES) + CUSTOM_AMIDE_WT_PCT + CUSTOM_SUGAR_WT_PCT > 0.0 and CUSTOM_WATER_WT_PCT >= 5.0:",
      "    custom_out = score_custom_formulation(",
      "        penetrating_cpa_name=" + pyJsonLiteral(pourCpaName) + ",",
      "        penetrating_cpa_smiles=" + pyJsonLiteral(pourCpaSmi) + ",",
      "        penetrating_cpa_pct=CUSTOM_CPA_WT_PCT,",
      "        amide_modulator_name=" + pyJsonLiteral(pourAmName) + ",",
      "        amide_modulator_smiles=" + pyJsonLiteral(pourAmSmi) + ",",
      "        amide_modulator_pct=CUSTOM_AMIDE_WT_PCT,",
      "        extracellular_sugar_name=" + pyJsonLiteral(pourSugName) + ",",
      "        extracellular_sugar_smiles=" + pyJsonLiteral(pourSugSmi) + ",",
      "        extracellular_sugar_pct=CUSTOM_SUGAR_WT_PCT,",
      "        extra_solutes=CUSTOM_EXTRA_SOLUTES,",
      "        water_pct=CUSTOM_WATER_WT_PCT,",
      '        candidates=stage1_out["candidates"],',
      "        solvation_records=solvation_records,",
      "        uploaded_orcacosmo=UPLOADED_ORCACOSMO,",
      "        uploaded_plate_csv=UPLOADED_PLATE_CSV,",
      "        exploration_beta=EXPLORATION_BETA,",
      "        viability_floor_pct=VIABILITY_FLOOR_PCT,",
      "    )",
      '    w = custom_out["well"]',
      '    print(f"Active cryovial mix: glass_score={w[\'pred_glass_prob\']:.3f}, state={w[\'predicted_state\']}, Osm={w[\'osmolality_osm_kg\']}")',
      ""
    ]).join("\n");
  }

  function refreshOpenCodeDrawerLiveScript() {
    const drawer = $("code-drawer");
    if (!drawer || drawer.hidden || state.activeDrawerView !== "live") return;
    const mod = state.activeDrawerModule || state.activeTab || "stage1";
    const liveSrc = buildLiveStagePythonScript(mod);
    state.currentDrawerSource = liveSrc;
    state.currentDrawerFilename = "run_" + mod + "_live.py";
    if ($("code-drawer-code")) {
      $("code-drawer-code").textContent = liveSrc;
    }
  }

  async function renderCodeDrawerActiveView() {
    const mod = state.activeDrawerModule || state.activeTab || "stage1";
    document.querySelectorAll("[data-drawer-view]").forEach(function (b) {
      b.classList.toggle("is-active", b.getAttribute("data-drawer-view") === state.activeDrawerView);
    });
    $("btn-open-terminal").hidden = !state.systemStatus.isLocalhost;

    if (state.activeDrawerView === "live") {
      const liveSrc = buildLiveStagePythonScript(mod);
      state.currentDrawerSource = liveSrc;
      state.currentDrawerFilename = "run_" + mod + "_live.py";
      $("code-drawer-code").textContent = liveSrc;
      return;
    }

    state.currentDrawerFilename = BACKEND_MODULE_FILENAMES[mod] || (mod + ".py");
    if (state.cachedEngineSources[mod]) {
      state.currentDrawerSource = state.cachedEngineSources[mod];
      $("code-drawer-code").textContent = state.currentDrawerSource;
      return;
    }
    $("code-drawer-code").textContent = "Loading backend engine module...";
    try {
      const data = await apiFetch("/api/code/" + encodeURIComponent(mod));
      const src = pick(data, ["source_code", "content", "source"]) || "";
      state.cachedEngineSources[mod] = src;
      if (state.activeDrawerModule === mod && state.activeDrawerView === "engine") {
        state.currentDrawerSource = src;
        $("code-drawer-code").textContent = src;
      }
      const localOk = data.is_localhost === undefined ? state.systemStatus.isLocalhost : Boolean(data.is_localhost);
      $("btn-open-terminal").hidden = !localOk;
    } catch (err) {
      $("code-drawer-code").textContent = "Could not load script: " + err.message;
    }
  }

  async function openCodeDrawer(moduleName) {
    const mod = moduleName || state.activeTab || "stage1";
    state.activeDrawerModule = mod;
    state.activeDrawerView = "live";
    const meta = STAGE_SCRIPT_META[mod] || {
      title: "Stage Python script",
      subtitle: "Focused backend Python implementation for this stage."
    };
    $("code-drawer-title").textContent = meta.title;
    $("code-drawer-subtitle").textContent = meta.subtitle;
    $("terminal-feedback").textContent = "";
    openModal("code-drawer");

    $("code-drawer-content").hidden = false;
    await renderCodeDrawerActiveView();
  }

  async function launchSystemTerminal() {
    const fb = $("terminal-feedback");
    fb.textContent = "Opening system terminal with script...";
    const body = { module_name: state.activeDrawerModule, show_source: true };
    if (state.activeDrawerView === "live") {
      body.live_script_source = buildLiveStagePythonScript(state.activeDrawerModule);
    }
    try {
      const res = await apiFetch("/api/code/open-terminal", {
        method: "POST",
        body: body
      });
      fb.textContent = res.message || "Opened complete Python script inside system terminal.";
    } catch (err) {
      fb.textContent = "Terminal did not open: " + err.message;
    }
  }

  /* Event wiring */
  function readFileInto(file, textarea, nextHint, uploadKind) {
    const stageTargetLabel = uploadKind === "stage1" ? "Stage 1" : "Stage 4";
    if (blockIfWorkspaceBusy(stageTargetLabel)) return;
    if (uploadKind === "stage1" && blockIfStageLockedByDownstream(1)) return;
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) {
      showBanner("CSV file exceeds 5 MB limit (" + file.name + ").", "error");
      return;
    }
    const reader = new FileReader();
    reader.onload = function (ev) {
      if (blockIfWorkspaceBusy(stageTargetLabel)) return;
      if (uploadKind === "stage1" && blockIfStageLockedByDownstream(1)) return;
      const text = String(ev.target.result || "");
      if (text.indexOf("\x00") !== -1) {
        showBanner("Selected file is binary; upload a plain-text CSV (" + file.name + ").", "error");
        return;
      }
      const prevNorm = normCsv(textarea.value);
      textarea.value = text;
      if (uploadKind === "stage1") {
        state.userCatalogUploaded = true;
        state.uploadedCatalogFilename = String(file.name || "");
        hideDemoSampleToast();
        if (normCsv(text) !== prevNorm) {
          clearStage1ResultsDisplay();
          clearStage2ResultsDisplay(true);
          clearStage3ResultsDisplay(false);
          clearStage4ResultsDisplay(true);
        }
      } else if (uploadKind === "stage4") {
        state.userPlateUploaded = true;
        hideDemoSampleToast();
      }
      updateStageTabProgress();
      saveWorkspaceSnapshotNow();
      const nonEmptyLines = text.split(/\r?\n/).filter(function (ln) { return ln.trim().length > 0; });
      const dataRows = Math.max(0, nonEmptyLines.length - 1);
      showBanner("Loaded " + file.name + " (" + dataRows + " data rows). " + (nextHint || ""), "ok");
    };
    reader.onerror = function () {
      showBanner("Could not read file " + file.name + ".", "error");
    };
    reader.readAsText(file);
  }

  function wireCsvFileUpload(fileInputId, textareaId, dropzoneId, nextHint, uploadKind) {
    const stageTargetLabel = uploadKind === "stage1" ? "Stage 1" : "Stage 4";
    const fInput = $(fileInputId);
    const tArea = $(textareaId);
    fInput.addEventListener("change", function () {
      if (blockIfWorkspaceBusy(stageTargetLabel) || (uploadKind === "stage1" && blockIfStageLockedByDownstream(1))) {
        fInput.value = "";
        return;
      }
      if (fInput.files && fInput.files[0]) readFileInto(fInput.files[0], tArea, nextHint, uploadKind);
      fInput.value = "";
    });
    if (!dropzoneId) return;
    const dz = $(dropzoneId);
    dz.addEventListener("dragenter", function (ev) {
      ev.preventDefault();
      const s1Locked = uploadKind === "stage1" && furthestDownstreamStageNum() >= 2;
      if (!isAnyStageBusy() && !s1Locked) dz.classList.add("is-dragover");
    });
    dz.addEventListener("dragover", function (ev) {
      ev.preventDefault();
      const s1Locked = uploadKind === "stage1" && furthestDownstreamStageNum() >= 2;
      if (!isAnyStageBusy() && !s1Locked) dz.classList.add("is-dragover");
    });
    dz.addEventListener("dragleave", function (ev) {
      if (!ev.relatedTarget || !dz.contains || !dz.contains(ev.relatedTarget)) {
        dz.classList.remove("is-dragover");
      }
    });
    dz.addEventListener("drop", function (ev) {
      ev.preventDefault();
      dz.classList.remove("is-dragover");
      if (blockIfWorkspaceBusy(stageTargetLabel)) return;
      if (uploadKind === "stage1" && blockIfStageLockedByDownstream(1)) return;
      const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (file) readFileInto(file, tArea, nextHint, uploadKind);
    });
  }

  function bindEvents() {
    const statusCloseBtn = $("btn-status-close");
    if (statusCloseBtn) {
      statusCloseBtn.addEventListener("click", function () {
        showBanner("", "");
      });
    }
    const demoToastCloseBtn = $("btn-demo-toast-close");
    if (demoToastCloseBtn) {
      demoToastCloseBtn.addEventListener("click", function () {
        hideDemoSampleToast();
      });
    }
    document.querySelectorAll("[data-dismiss-alert]").forEach(function (closeBtn) {
      closeBtn.addEventListener("click", function () {
        const targetId = closeBtn.getAttribute("data-dismiss-alert");
        const box = targetId ? $(targetId) : null;
        if (box) box.hidden = true;
      });
    });

    document.querySelectorAll(".stage-tab").forEach(function (tabBtn) {
      tabBtn.addEventListener("click", function () {
        switchTab(tabBtn.getAttribute("data-tab"));
      });
    });

    document.querySelectorAll("[data-close-modal]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        closeModal(btn.getAttribute("data-close-modal"));
      });
    });
    window.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        MODAL_IDS.forEach(closeModal);
      }
    });

    document.querySelectorAll("[data-engine-open]").forEach(function (pill) {
      pill.addEventListener("click", function () {
        const key = pill.getAttribute("data-engine-open");
        const pf = $("preflight-modal");
        if (pf && !pf.hidden) {
          focusEngineCardInPreflight(key);
          return;
        }
        openEngineModal(key, null);
      });
    });
    $("btn-engine-guide").addEventListener("click", function () {
      const pf = $("preflight-modal");
      if (pf && !pf.hidden) {
        focusEngineCardInPreflight("");
        const pfGrid = $("preflight-engines-grid");
        if (pfGrid && typeof pfGrid.scrollIntoView === "function") {
          try {
            pfGrid.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "nearest" });
          } catch (_e) {
            pfGrid.scrollIntoView(true);
          }
        }
        return;
      }
      openEngineModal("", null);
    });
    $("btn-verify-system").addEventListener("click", async function () {
      await refreshSystemStatus({ openManualCheck: true });
    });
    $("btn-preflight-recheck").addEventListener("click", async function () {
      const btn = $("btn-preflight-recheck");
      if (btn) btn.textContent = "Checking...";
      try {
        const rawDiag = await apiFetch("/api/system/preflight");
        const diag = rawDiag && rawDiag.preflight ? rawDiag.preflight : rawDiag;
        await refreshSystemStatus({ fromRecheck: true });
        if (diag && diag.ready_to_work && (!Array.isArray(diag.deleted_optional) || diag.deleted_optional.length === 0)) {
          closeModal("preflight-modal");
          if (!state.demoData.vendorCatalogCsv) {
            await loadDemoDataBundle(false);
          }
          showBanner("All required files and packages verified. Workspace ready.", "ok");
        } else if (diag) {
          presentPreflightModal(diag, { fromManual: true });
        }
      } catch (_e) {
        // Handled by apiFetch
      } finally {
        if (btn) btn.textContent = "Re-check system now";
      }
    });
    $("btn-engine-recheck").addEventListener("click", async function () {
      const btn = $("btn-engine-recheck");
      if (btn) btn.textContent = "Checking...";
      try {
        await refreshSystemStatus({ fromRecheck: true });
        const fb = $("engine-copy-feedback");
        if (fb) fb.textContent = "Refreshed engine detection.";
      } finally {
        if (btn) btn.textContent = "Re-check engines now";
      }
    });
    $("engine-guide-grid").addEventListener("click", function (ev) {
      const copyBtn = ev.target && ev.target.closest ? ev.target.closest("[data-copy-cmd]") : null;
      if (copyBtn) copyCommandText(copyBtn.getAttribute("data-copy-cmd"), "engine-copy-feedback");
    });
    $("preflight-items-grid").addEventListener("click", function (ev) {
      const copyBtn = ev.target && ev.target.closest ? ev.target.closest("[data-copy-cmd]") : null;
      if (copyBtn) copyCommandText(copyBtn.getAttribute("data-copy-cmd"), "preflight-copy-feedback");
    });
    const pfEnginesGrid = $("preflight-engines-grid");
    if (pfEnginesGrid) {
      pfEnginesGrid.addEventListener("click", function (ev) {
        const copyBtn = ev.target && ev.target.closest ? ev.target.closest("[data-copy-cmd]") : null;
        if (copyBtn) copyCommandText(copyBtn.getAttribute("data-copy-cmd"), "preflight-copy-feedback");
      });
    }

    window.addEventListener("focus", function () {
      if (!state.pipelineBusy && !state.customMixBusy && !state.cocktailBusy) {
        refreshSystemStatus({ fromFocus: true });
      }
    });
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden && !state.pipelineBusy && !state.customMixBusy && !state.cocktailBusy) {
        refreshSystemStatus({ fromFocus: true });
      }
    });

    let resizeTimer = null;
    window.addEventListener("resize", function () {
      syncFixedHeaderOffset();
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        syncFixedHeaderOffset();
        if (state.activeTab === "stage2") drawSigmaCanvas();
        if (state.activeTab === "stage3") drawViewer3dFrame();
      }, 120);
    });

    // Stage 1
    [
      ["lbl-stage1-file-input", "Stage 1", 1],
      ["lbl-s2-orca-file-input", "Stage 2", 2],
      ["lbl-s4-file-input", "Stage 4", 0]
    ].forEach(function (pair) {
      const lbl = $(pair[0]);
      if (lbl) {
        lbl.addEventListener("click", function (ev) {
          if (blockIfWorkspaceBusy(pair[1]) || (pair[2] > 0 && blockIfStageLockedByDownstream(pair[2]))) {
            ev.preventDefault();
          }
        });
      }
    });
    $("btn-load-demo-catalog").addEventListener("click", async function () {
      if (blockIfWorkspaceBusy("Stage 1") || blockIfStageLockedByDownstream(1)) return;
      const d = await loadDemoDataBundle(true);
      if (d && state.demoData.vendorCatalogCsv) {
        const prevNorm = normCsv($("stage1-csv-input").value);
        state.userCatalogUploaded = false;
        state.uploadedCatalogFilename = "";
        $("stage1-csv-input").value = state.demoData.vendorCatalogCsv;
        if (normCsv(state.demoData.vendorCatalogCsv) !== prevNorm) {
          clearStage1ResultsDisplay();
          clearStage2ResultsDisplay(true);
          clearStage3ResultsDisplay(false);
          clearStage4ResultsDisplay(true);
        }
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
        showBanner("Loaded the 22-compound demo catalog. Click Execute Stage 1 filter to curate candidates.", "ok");
      }
    });
    $("btn-load-pubchem-catalog").addEventListener("click", async function () {
      if (blockIfWorkspaceBusy("Stage 1") || blockIfStageLockedByDownstream(1)) return;
      const d = await loadDemoDataBundle(true);
      if (d && state.demoData.pubchemBenchmarkCsv) {
        const prevNorm = normCsv($("stage1-csv-input").value);
        state.userCatalogUploaded = false;
        state.uploadedCatalogFilename = "";
        $("stage1-csv-input").value = state.demoData.pubchemBenchmarkCsv;
        if (normCsv(state.demoData.pubchemBenchmarkCsv) !== prevNorm) {
          clearStage1ResultsDisplay();
          clearStage2ResultsDisplay(true);
          clearStage3ResultsDisplay(false);
          clearStage4ResultsDisplay(true);
        }
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
        showBanner("Loaded the 32-row PubChem PUG-REST benchmark catalog. Click Execute Stage 1 filter to curate candidates.", "ok");
      }
    });
    $("stage1-csv-input").addEventListener("input", function () {
      if (guardFieldMutationWhileBusy("stage1-csv-input", "Stage 1") || blockIfStageLockedByDownstream(1)) return;
      const cur = normCsv($("stage1-csv-input").value);
      const demo1 = normCsv(state.demoData.vendorCatalogCsv);
      const demo2 = normCsv(state.demoData.pubchemBenchmarkCsv);
      if (!cur || (demo1 && cur === demo1) || (demo2 && cur === demo2)) {
        state.userCatalogUploaded = false;
        state.uploadedCatalogFilename = "";
      }
      updateStageTabProgress();
      scheduleWorkspaceSave();
    });
    ["s1-max-pen-mw", "s1-max-logp", "s1-min-hbonds", "s1-max-extra-mw"].forEach(function (fieldId) {
      $(fieldId).addEventListener("input", function () {
        if (guardFieldMutationWhileBusy(fieldId, "Stage 1") || blockIfStageLockedByDownstream(1)) return;
        updateStageTabProgress();
        scheduleWorkspaceSave();
      });
      $(fieldId).addEventListener("change", function () {
        if (guardFieldMutationWhileBusy(fieldId, "Stage 1") || blockIfStageLockedByDownstream(1)) return;
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
      });
    });
    wireCsvFileUpload(
      "stage1-file-input",
      "stage1-csv-input",
      "stage1-dropzone",
      "Click Execute Stage 1 filter to curate candidates.",
      "stage1"
    );
    wireCsvFileUpload(
      "s4-file-input",
      "s4-plate-csv-input",
      "s4-upload-box",
      "Click Generate 96-well recipes.",
      "stage4"
    );
    $("btn-run-stage1").addEventListener("click", executeStage1);
    $("btn-next-stage2").addEventListener("click", advanceToStage2);
    $("btn-next-stage3").addEventListener("click", advanceToStage3);
    $("btn-next-stage4").addEventListener("click", advanceToStage4);
    $("btn-download-clean-csv").addEventListener("click", function () {
      if (state.stage1Result && state.stage1Result.clean_csv) {
        downloadTextFile("vcw_curated_candidates.csv", state.stage1Result.clean_csv, "text/csv;charset=utf-8");
      }
    });
    $("btn-download-quarantined-csv").addEventListener("click", function (ev) {
      ev.preventDefault();
      ev.stopPropagation();
      if (state.stage1Result && state.stage1Result.quarantined_csv) {
        downloadTextFile("vcw_quarantined_audit.csv", state.stage1Result.quarantined_csv, "text/csv;charset=utf-8");
      }
    });

    // Stage 2
    $("btn-run-stage2").addEventListener("click", executeStage2);
    $("btn-download-ternary-csv").addEventListener("click", function () {
      const ternRows = state.stage2Result && Array.isArray(state.stage2Result.ternary_cocktails)
        ? state.stage2Result.ternary_cocktails
        : [];
      if (ternRows.length > 0) {
        downloadTextFile("vcw_stage2_ternary_cocktails_253k.csv", buildTernaryCsv(ternRows), "text/csv;charset=utf-8");
      }
    });
    $("stage2-compound-select").addEventListener("change", function () {
      if (state.stage2InspectAll) {
        state.stage2InspectAll = false;
        syncStageFlowButtons();
      }
      drawSigmaCanvas();
      saveWorkspaceSnapshotNow();
    });
    const inspectAllBtn = $("btn-s2-inspect-all");
    if (inspectAllBtn) {
      inspectAllBtn.addEventListener("click", function () {
        if (inspectAllBtn.disabled || !canInspectAllStage2Profiles()) return;
        state.stage2InspectAll = !state.stage2InspectAll;
        syncStageFlowButtons();
        drawSigmaCanvas();
        saveWorkspaceSnapshotNow();
      });
    }
    const multiLegendBox = $("s2-multi-legend");
    if (multiLegendBox) {
      multiLegendBox.addEventListener("click", function (ev) {
        const chip = ev.target && ev.target.closest ? ev.target.closest("[data-s2-chip-idx]") : null;
        if (!chip) return;
        const idx = chip.getAttribute("data-s2-chip-idx");
        if (idx !== null) {
          $("stage2-compound-select").value = String(idx);
          state.stage2InspectAll = false;
          syncStageFlowButtons();
          drawSigmaCanvas();
          saveWorkspaceSnapshotNow();
        }
      });
    }
    $("s2-orca-file-input").addEventListener("change", function (ev) {
      if (blockIfWorkspaceBusy("Stage 2") || blockIfStageLockedByDownstream(2)) {
        ev.target.value = "";
        return;
      }
      addOrcaFiles(ev.target.files);
      ev.target.value = "";
    });
    const orcaDrop = $("s2-orca-upload-details");
    if (orcaDrop) {
      orcaDrop.addEventListener("dragenter", function (ev) {
        ev.preventDefault();
        if (!isAnyStageBusy() && furthestDownstreamStageNum() < 3) orcaDrop.classList.add("is-dragover");
      });
      orcaDrop.addEventListener("dragover", function (ev) {
        ev.preventDefault();
        if (!isAnyStageBusy() && furthestDownstreamStageNum() < 3) orcaDrop.classList.add("is-dragover");
      });
      orcaDrop.addEventListener("dragleave", function (ev) {
        if (!ev.relatedTarget || !orcaDrop.contains || !orcaDrop.contains(ev.relatedTarget)) {
          orcaDrop.classList.remove("is-dragover");
        }
      });
      orcaDrop.addEventListener("drop", function (ev) {
        ev.preventDefault();
        orcaDrop.classList.remove("is-dragover");
        if (blockIfWorkspaceBusy("Stage 2") || blockIfStageLockedByDownstream(2)) return;
        orcaDrop.open = true;
        if (ev.dataTransfer && ev.dataTransfer.files) addOrcaFiles(ev.dataTransfer.files);
      });
    }
    $("btn-s2-clear-orca").addEventListener("click", function () {
      if (blockIfWorkspaceBusy("Stage 2") || blockIfStageLockedByDownstream(2)) return;
      state.orcaFiles = [];
      renderOrcaFileTable();
      updateStageTabProgress();
      saveWorkspaceSnapshotNow();
    });
    $("s2-orca-file-tbody").addEventListener("input", function (ev) {
      const idx = ev.target.getAttribute("data-orca-file-idx");
      if (idx !== null && state.orcaFiles[Number(idx)]) {
        if (blockIfWorkspaceBusy("Stage 2") || blockIfStageLockedByDownstream(2)) {
          ev.target.value = state.orcaFiles[Number(idx)].smiles || "";
          return;
        }
        state.orcaFiles[Number(idx)].smiles = ev.target.value;
        updateStageTabProgress();
        scheduleWorkspaceSave();
      }
    });
    $("btn-stage2-run-orca").addEventListener("click", executeStage2Orca);

    const sigmaCanvas = $("sigma-canvas");
    sigmaCanvas.addEventListener("mousemove", function (ev) {
      state.sigmaHoverX = ev.clientX - sigmaCanvas.getBoundingClientRect().left;
      drawSigmaCanvas();
    });
    sigmaCanvas.addEventListener("mouseleave", function () {
      state.sigmaHoverX = null;
      drawSigmaCanvas();
    });

    $("stage2-table-body").addEventListener("click", function (ev) {
      const btn = ev.target.closest("[data-orca-idx]");
      if (!btn) return;
      const rec = getStage2Records()[parseInt(btn.getAttribute("data-orca-idx"), 10)];
      if (!rec) return;
      state.currentOrcaDeck = { filename: rec.orca_inp_filename || "solute_orca6.inp", content: rec.orca_inp_content || "" };
      $("orca-modal-title").textContent = "ORCA 6 input deck: " + rec.chemical_name;
      $("orca-deck-pre").textContent = state.currentOrcaDeck.content;
      openModal("orca-modal");
    });
    $("btn-copy-orca").addEventListener("click", function () {
      if (!state.currentOrcaDeck.content) return;
      if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        Promise.resolve(navigator.clipboard.writeText(state.currentOrcaDeck.content)).then(
          function () {
            showBanner("Copied ORCA 6 .inp deck to clipboard.", "ok");
          },
          function () {
            showBanner("Select and copy the ORCA 6 .inp deck text from the dialog.", "error");
          }
        );
      }
    });
    $("btn-download-orca").addEventListener("click", function () {
      downloadTextFile(state.currentOrcaDeck.filename, state.currentOrcaDeck.content, "text/plain;charset=utf-8");
    });

    // Stage 3
    $("btn-run-stage3").addEventListener("click", executeStage3);
    $("stage3-compound-select").addEventListener("change", function () {
      const v = $("stage3-compound-select").value;
      if (v === "cocktail" && state.stage3CocktailResult) {
        state.stage3ViewMode = "cocktail";
      } else {
        const parsed = parseInt(v, 10);
        if (!Number.isNaN(parsed) && parsed >= 0) {
          state.lastStage3SingleIdx = parsed;
        }
        state.stage3ViewMode = "single";
      }
      syncSelectedStage3Details();
      saveWorkspaceSnapshotNow();
    });
    $("stage3-table-body").addEventListener("click", function (ev) {
      const row = ev.target && ev.target.closest ? ev.target.closest("[data-s3-idx]") : null;
      if (!row) return;
      const idx = row.getAttribute("data-s3-idx");
      if (idx !== null) {
        state.lastStage3SingleIdx = parseInt(idx, 10) || 0;
        $("stage3-compound-select").value = String(idx);
        state.stage3ViewMode = "single";
        syncSelectedStage3Details();
        saveWorkspaceSnapshotNow();
      }
    });
    $("s3-cocktail-preset").addEventListener("change", function (ev) {
      if (guardFieldMutationWhileBusy("s3-cocktail-preset", "Stage 3")) return;
      applyCocktailPreset(ev.target.value);
      refreshOpenCodeDrawerLiveScript();
      saveWorkspaceSnapshotNow();
    });
    ["s3-ck-cpa-pct", "s3-ck-amide-pct", "s3-ck-sugar-pct"].forEach(function (inpId) {
      $(inpId).addEventListener("input", function () {
        if (guardFieldMutationWhileBusy(inpId, "Stage 3")) return;
        handleCocktailBuilderInput(inpId, "input");
        refreshOpenCodeDrawerLiveScript();
        scheduleWorkspaceSave();
      });
      $(inpId).addEventListener("change", function () {
        if (guardFieldMutationWhileBusy(inpId, "Stage 3")) return;
        handleCocktailBuilderInput(inpId, "change");
        refreshOpenCodeDrawerLiveScript();
        saveWorkspaceSnapshotNow();
      });
    });
    ["s3-ck-cpa-select", "s3-ck-amide-select", "s3-ck-sugar-select"].forEach(function (selId) {
      $(selId).addEventListener("change", function () {
        if (guardFieldMutationWhileBusy(selId, "Stage 3")) return;
        handleCocktailBuilderInput(selId, "change");
        refreshOpenCodeDrawerLiveScript();
        saveWorkspaceSnapshotNow();
      });
    });
    $("btn-run-cocktail-md").addEventListener("click", executeCocktailSimulation);
    $("btn-view-cocktail-3d").addEventListener("click", function () {
      if (state.stage3CocktailResult) {
        state.stage3ViewMode = "cocktail";
        syncSelectedStage3Details();
        saveWorkspaceSnapshotNow();
      }
    });
    $("btn-dl-cocktail-gro").addEventListener("click", function () {
      const ck = state.stage3CocktailResult;
      if (ck && ck.gro_content) downloadTextFile(ck.gro_filename || "vcw_cocktail_253k.gro", ck.gro_content, "text/plain;charset=utf-8");
    });
    $("btn-dl-cocktail-top").addEventListener("click", function () {
      const ck = state.stage3CocktailResult;
      if (ck && ck.top_content) downloadTextFile(ck.top_filename || "vcw_cocktail_topol.top", ck.top_content, "text/plain;charset=utf-8");
    });
    $("s3-inspector-tabs").addEventListener("click", function (ev) {
      const tabBtn = ev.target && ev.target.closest ? ev.target.closest("[data-s3-tab]") : null;
      if (tabBtn) {
        setStage3InspectorTab(tabBtn.getAttribute("data-s3-tab"));
        saveWorkspaceSnapshotNow();
      }
    });
    function copyTextWithFeedback(txt, feedbackId, okMsg) {
      if (!txt) return;
      const fbEl = feedbackId ? $(feedbackId) : null;
      if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        Promise.resolve(navigator.clipboard.writeText(txt)).then(
          function () {
            if (fbEl) fbEl.textContent = okMsg;
          },
          function () {
            if (fbEl) fbEl.textContent = "Select and copy the console text below.";
          }
        );
      } else if (fbEl) {
        fbEl.textContent = "Select and copy the console text below.";
      }
    }
    [
      ["btn-copy-s1-log", "s1-console-pre", "s1-copy-feedback", "Copied Stage 1 console output."],
      ["btn-copy-s2-log", "s2-console-pre", "s2-copy-feedback", "Copied Stage 2 console output."],
      ["btn-copy-s4-log", "s4-console-pre", "s4-copy-feedback", "Copied Stage 4 console output."]
    ].forEach(function (entry) {
      const btnEl = $(entry[0]);
      if (btnEl) {
        btnEl.addEventListener("click", function () {
          const txt = ($(entry[1]) && $(entry[1]).textContent) || "";
          copyTextWithFeedback(txt, entry[2], entry[3]);
        });
      }
    });
    $("btn-copy-s3-log").addEventListener("click", function () {
      const txt = ($("s3-gmx-log-pre") && $("s3-gmx-log-pre").textContent) || "";
      copyTextWithFeedback(txt, "s3-copy-feedback", "Copied active Stage 3 output.");
    });
    $("s3-shell-radius").addEventListener("input", function (ev) {
      state.viewer3d.shellRadius = parseFloat(ev.target.value) || 0;
      $("s3-shell-radius-val").textContent = state.viewer3d.shellRadius.toFixed(1) + " A";
      drawViewer3dFrame();
      scheduleWorkspaceSave();
    });
    $("s3-autospin").addEventListener("change", function (ev) {
      state.viewer3d.autoSpin = ev.target.checked;
      if (ev.target.checked) ensureViewer3dLoop();
      saveWorkspaceSnapshotNow();
    });
    $("s3-show-hbonds").addEventListener("change", function (ev) {
      state.viewer3d.showHbonds = ev.target.checked;
      drawViewer3dFrame();
      saveWorkspaceSnapshotNow();
    });
    $("btn-s3-reset-view").addEventListener("click", function () {
      state.viewer3d.rotX = -0.38;
      state.viewer3d.rotY = 0.62;
      state.viewer3d.zoom = 1.0;
      drawViewer3dFrame();
    });

    const v3Canvas = $("viewer3d-canvas");
    v3Canvas.addEventListener("pointerdown", function (ev) {
      state.viewer3d.dragging = true;
      state.viewer3d.lastX = ev.clientX;
      state.viewer3d.lastY = ev.clientY;
      v3Canvas.setPointerCapture(ev.pointerId);
    });
    v3Canvas.addEventListener("pointermove", function (ev) {
      if (!state.viewer3d.dragging) return;
      state.viewer3d.rotY += (ev.clientX - state.viewer3d.lastX) * 0.011;
      state.viewer3d.rotX = Math.max(-1.45, Math.min(1.45, state.viewer3d.rotX + (ev.clientY - state.viewer3d.lastY) * 0.011));
      state.viewer3d.lastX = ev.clientX;
      state.viewer3d.lastY = ev.clientY;
      drawViewer3dFrame();
    });
    v3Canvas.addEventListener("pointerup", function () {
      state.viewer3d.dragging = false;
    });
    v3Canvas.addEventListener("pointercancel", function () {
      state.viewer3d.dragging = false;
    });
    v3Canvas.addEventListener("lostpointercapture", function () {
      state.viewer3d.dragging = false;
    });
    v3Canvas.addEventListener("wheel", function (ev) {
      ev.preventDefault();
      state.viewer3d.zoom = Math.max(0.5, Math.min(2.4, state.viewer3d.zoom * (ev.deltaY < 0 ? 1.08 : 0.92)));
      drawViewer3dFrame();
    }, { passive: false });

    $("btn-download-gro").addEventListener("click", function () {
      const rec = getActiveStage3Record();
      if (rec && rec.gro_content) downloadTextFile(rec.gro_filename || "solute_box.gro", rec.gro_content, "text/plain;charset=utf-8");
    });
    $("btn-download-itp").addEventListener("click", function () {
      const rec = getActiveStage3Record();
      if (rec && rec.itp_content) downloadTextFile(rec.itp_filename || "solute.itp", rec.itp_content, "text/plain;charset=utf-8");
    });
    $("btn-download-top").addEventListener("click", function () {
      const rec = getActiveStage3Record();
      if (rec && rec.top_content) downloadTextFile(rec.top_filename || "topol.top", rec.top_content, "text/plain;charset=utf-8");
    });
    $("btn-download-mdp").addEventListener("click", function () {
      const rec = getActiveStage3Record();
      if (rec && rec.mdp_content) downloadTextFile(rec.mdp_filename || "equilibration.mdp", rec.mdp_content, "text/plain;charset=utf-8");
    });

    // Stage 4
    document.querySelectorAll("[data-s4-mode]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (blockIfWorkspaceBusy("Stage 4")) return;
        state.stage4Mode = btn.getAttribute("data-s4-mode");
        document.querySelectorAll("[data-s4-mode]").forEach(function (b) {
          b.classList.toggle("is-active", b === btn);
        });
        $("s4-upload-box").hidden = state.stage4Mode !== "upload";
        $("s4-mode-caption").textContent = state.stage4Mode === "upload"
          ? "Upload measured 96-well outcomes (glass, haze, ice, empty) to re-fit the ensemble and rank the next experimental plate."
          : "Pre-lab mode calibrates binary wt% glass thresholds on 23 records derived from Hopkins et al. 2012 Tables 1-2 (18 tabulated values plus 5 ice labels inferred from them) and synthesizes 96 candidate mixtures from your Stage 1 solutes.";
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
      });
    });
    $("s4-plate-csv-input").addEventListener("input", function () {
      if (guardFieldMutationWhileBusy("s4-plate-csv-input", "Stage 4")) return;
      const cur = normCsv($("s4-plate-csv-input").value);
      const s1 = normCsv(state.demoData.samplePlateCsv);
      const s2 = normCsv(state.demoData.hopkinsCwrCsv);
      if (!cur || (s1 && cur === s1) || (s2 && cur === s2)) {
        state.userPlateUploaded = false;
      }
      updateStageTabProgress();
      scheduleWorkspaceSave();
    });
    $("btn-load-hopkins-plate").addEventListener("click", async function () {
      if (blockIfWorkspaceBusy("Stage 4")) return;
      const d = await loadDemoDataBundle(true);
      if (d && state.demoData.hopkinsCwrCsv) {
        state.userPlateUploaded = false;
        $("s4-plate-csv-input").value = state.demoData.hopkinsCwrCsv;
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
        showBanner("Loaded the 51-row Hopkins et al. (Cryobiology 2012, PMC3500404) CWR benchmark plate.", "ok");
      }
    });
    $("btn-load-sample-plate").addEventListener("click", async function () {
      if (blockIfWorkspaceBusy("Stage 4")) return;
      const d = await loadDemoDataBundle(true);
      if (d && state.demoData.samplePlateCsv) {
        state.userPlateUploaded = false;
        $("s4-plate-csv-input").value = state.demoData.samplePlateCsv;
        updateStageTabProgress();
        saveWorkspaceSnapshotNow();
        showBanner("Loaded the example plate format (illustrative values).", "ok");
      }
    });
    $("s4-beta").addEventListener("input", function (ev) {
      if (guardFieldMutationWhileBusy("s4-beta", "Stage 4")) return;
      $("s4-beta-val").textContent = parseFloat(ev.target.value).toFixed(1);
      updateStageTabProgress();
      scheduleWorkspaceSave();
    });
    $("s4-viability-floor").addEventListener("input", function (ev) {
      if (guardFieldMutationWhileBusy("s4-viability-floor", "Stage 4")) return;
      $("s4-viability-val").textContent = ev.target.value + "%";
      updateStageTabProgress();
      scheduleWorkspaceSave();
    });
    $("btn-run-stage4").addEventListener("click", executeStage4);
    $("btn-animate-plate").addEventListener("click", startPlateAnimation);
    $("btn-export-plate-csv").addEventListener("click", function () {
      if (state.stage4Result && state.stage4Result.plate_csv) {
        downloadTextFile("vcw_96well_plate.csv", state.stage4Result.plate_csv, "text/csv;charset=utf-8");
      }
    });
    document.querySelectorAll("[data-plate-metric]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (!btn.disabled) {
          setPlateMetric(btn.getAttribute("data-plate-metric"));
          saveWorkspaceSnapshotNow();
        }
      });
    });
    $("stage4-recipes-tbody").addEventListener("click", function (ev) {
      const row = ev.target.closest("[data-recipe-well]");
      if (!row) return;
      const wId = row.getAttribute("data-recipe-well");
      const rec = getWellById(wId);
      if (!rec) return;
      stopPlateAnimation(true);
      state.selectedWellId = wId;
      renderPlateSvg();
      renderStage4RecipesTable(state.stage4Result ? state.stage4Result.wells : []);
      pourWellIntoVessel(rec, true);
      saveWorkspaceSnapshotNow();
    });
    ["pour-cpa", "pour-cpa2", "pour-amide", "pour-sugar"].forEach(function (sliderId) {
      if (!$(sliderId)) return;
      $(sliderId).addEventListener("input", function () {
        if (guardFieldMutationWhileBusy(sliderId, "Stage 4")) return;
        handleCustomPourSliders(sliderId);
        refreshOpenCodeDrawerLiveScript();
      });
    });
    ["pour-cpa-select", "pour-cpa2-select", "pour-amide-select", "pour-sugar-select"].forEach(function (selectId) {
      if (!$(selectId)) return;
      $(selectId).addEventListener("change", function () {
        if (guardFieldMutationWhileBusy(selectId, "Stage 4")) return;
        handleCustomPourSliders(selectId);
        refreshOpenCodeDrawerLiveScript();
      });
    });
    $("btn-score-custom-pour").addEventListener("click", scoreCustomMix);
    $("btn-send-to-stage3-md").addEventListener("click", async function () {
      if (blockIfWorkspaceBusy("Stage 3")) return;
      if (!requireStagePrerequisites(3)) return;
      if ($("s3-cocktail-preset")) $("s3-cocktail-preset").value = "stage4_active";
      applyCocktailPreset("stage4_active");
      switchTab("stage3");
      const ckCard = $("stage3-cocktail-card");
      if (ckCard && typeof ckCard.scrollIntoView === "function") {
        try {
          ckCard.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
        } catch (_e) {
          ckCard.scrollIntoView(true);
        }
      }
      await executeCocktailSimulation();
    });
    $("btn-reset-well-pour").addEventListener("click", function () {
      if (stopPlateAnimation(true)) renderPlateSvg();
      const well = getWellById(state.selectedWellId);
      if (well) pourWellIntoVessel(well, true);
      else resetEmptyVesselState();
      saveWorkspaceSnapshotNow();
    });
    ["btn-new-project-stage1", "btn-new-project-stage4"].forEach(function (btnId) {
      const btn = $(btnId);
      if (btn) btn.addEventListener("click", resetWorkspaceForNewProject);
    });
    PERSISTED_DETAILS_IDS.forEach(function (detailsId) {
      const detailsEl = $(detailsId);
      if (detailsEl) {
        detailsEl.addEventListener("toggle", function () {
          scheduleWorkspaceSave();
        });
      }
    });
    window.addEventListener("pagehide", flushWorkspaceSnapshotOnUnload);
    window.addEventListener("beforeunload", flushWorkspaceSnapshotOnUnload);
    $("btn-inspect-calibration").addEventListener("click", function () {
      const calDetails = $("stage4-calibration-details");
      if (calDetails) {
        calDetails.open = true;
        saveWorkspaceSnapshotNow();
        if (typeof calDetails.scrollIntoView === "function") {
          try {
            calDetails.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
          } catch (_e) {
            calDetails.scrollIntoView(true);
          }
        }
      }
    });
    $("btn-download-calibration-csv").addEventListener("click", function (ev) {
      ev.preventDefault();
      ev.stopPropagation();
      if (state.stage4Result && state.stage4Result.data_source === "uploaded_assay") {
        const upTxt = $("s4-plate-csv-input").value.trim();
        if (upTxt) {
          downloadTextFile("vcw_active_calibration_plate.csv", upTxt, "text/csv;charset=utf-8");
          return;
        }
      }
      if (state.demoData.literatureVitrificationCsv) {
        downloadTextFile("vcw_literature_vitrification_calibration.csv", state.demoData.literatureVitrificationCsv, "text/csv;charset=utf-8");
      }
    });

    // Stage-focused Python script drawer
    document.querySelectorAll(".btn-code-preview").forEach(function (btn) {
      btn.addEventListener("click", function () {
        openCodeDrawer(btn.getAttribute("data-code-module"));
      });
    });
    const drawerViewGroup = $("code-drawer-view-group");
    if (drawerViewGroup) {
      drawerViewGroup.addEventListener("click", function (ev) {
        const viewBtn = ev.target && ev.target.closest ? ev.target.closest("[data-drawer-view]") : null;
        if (!viewBtn) return;
        const nextView = viewBtn.getAttribute("data-drawer-view");
        if (nextView && nextView !== state.activeDrawerView) {
          state.activeDrawerView = nextView;
          $("terminal-feedback").textContent = "";
          renderCodeDrawerActiveView();
          saveWorkspaceSnapshotNow();
        }
      });
    }
    $("btn-copy-python").addEventListener("click", function () {
      if (!state.currentDrawerSource) return;
      if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        Promise.resolve(navigator.clipboard.writeText(state.currentDrawerSource)).then(
          function () {
            $("terminal-feedback").textContent = "Copied Python script (" + (state.currentDrawerFilename || "script.py") + ").";
          },
          function () {
            $("terminal-feedback").textContent = "Select and copy the Python script shown below.";
          }
        );
      } else {
        $("terminal-feedback").textContent = "Select and copy the Python script shown below.";
      }
    });
    const dlPyBtn = $("btn-download-python");
    if (dlPyBtn) {
      dlPyBtn.addEventListener("click", function () {
        if (!state.currentDrawerSource) return;
        const fname = state.currentDrawerFilename || ("run_" + (state.activeDrawerModule || "stage1") + "_live.py");
        downloadTextFile(fname, state.currentDrawerSource, "text/x-python;charset=utf-8");
        $("terminal-feedback").textContent = "Downloaded " + fname + ".";
      });
    }
    $("btn-open-terminal").addEventListener("click", launchSystemTerminal);
  }

  async function init() {
    document.documentElement.setAttribute("data-theme", "light");
    const wf = $("vcw-webfonts");
    if (wf && wf.media === "print") {
      wf.media = "all";
    }
    if (readStoredPreflightOk()) {
      setWorkspaceLocked(false);
    }
    initAmbientCryoCanvas();
    renderPlateSvg();
    syncCustomPourSoluteOptions();
    syncCocktailSoluteOptions();
    updateVesselLayersSvg(0, 0, 0, 100, false);
    refreshSmilesDatalist();
    bindEvents();
    syncFixedHeaderOffset();
    if (typeof document.fonts !== "undefined" && document.fonts && document.fonts.ready) {
      Promise.resolve(document.fonts.ready).then(syncFixedHeaderOffset, function () {});
    }
    if (typeof ResizeObserver === "function" && $("top-header")) {
      try {
        new ResizeObserver(syncFixedHeaderOffset).observe($("top-header"));
      } catch (_e) {
        // Ignore observer limits
      }
    }
    syncStageFlowButtons();
    await refreshSystemStatus({});
    if (state.preflight.readyToWork) {
      await loadDemoDataBundle(false);
      const restored = await restoreWorkspaceSnapshot();
      if (!restored && state.initialOrcaJob && state.initialOrcaJob.status === "completed") {
        state.consumedOrcaJobId = Math.max(
          Number(state.consumedOrcaJobId || 0),
          Number(state.initialOrcaJob.job_id || 0)
        );
      }
      syncStage1CatalogButtons();
      syncStage4PresetButtons();
      persistReady = true;
      await resumeBackendOrcaJobIfActive(state.initialOrcaJob);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
