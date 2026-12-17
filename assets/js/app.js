/**
 * LoRA / QLoRA Fine-Tuning Planner — UI Controller
 * Connects DOM controls, sliders, Chart.js visualizations, JSON import/export,
 * and clipboard actions to the pure calculation modules in scripts/.
 */
(function (global) {
  "use strict";

  const planner = global.QLoraPlanner || {};
  const loraCalc = planner.lora;
  const qloraCalc = planner.qlora;
  const memEngine = planner.memory;
  const tpEngine = planner.throughput;
  const recEngine = planner.recommendations;

  if (!loraCalc || !qloraCalc || !memEngine || !tpEngine || !recEngine) {
    console.error("Missing required QLoraPlanner calculation modules.");
    return;
  }

  let distChart = null;
  let compChart = null;
  let latestEstimate = null;
  let latestThroughput = null;
  let customModulesState = [];

  const els = {};

  function cacheElements() {
    const ids = [
      "select-example",
      "btn-import-json",
      "input-import-file",
      "btn-export-json",
      "btn-reset",
      "btn-copy",
      "btn-copy-label",
      "input-model-preset",
      "model-preset-note",
      "badge-model-params",
      "input-model-name",
      "input-params-b",
      "input-base-precision",
      "input-layers",
      "input-hidden-dim",
      "input-attn-heads",
      "input-kv-heads",
      "input-head-dim",
      "input-intermediate-dim",
      "input-vocab-size",
      "slider-seq-len",
      "input-max-seq-len",
      "input-qlora-toggle",
      "badge-qlora-state",
      "input-fourbit-type",
      "input-compute-dtype",
      "input-double-quant",
      "qlora-note",
      "badge-lora-params",
      "lora-scaling-badge",
      "slider-lora-rank",
      "input-lora-rank",
      "input-lora-alpha",
      "input-lora-dropout",
      "badge-target-count",
      "target-modules-container",
      "btn-add-custom-module",
      "custom-modules-list",
      "badge-effective-batch",
      "slider-micro-batch",
      "input-micro-batch",
      "slider-grad-accum",
      "input-grad-accum",
      "input-grad-checkpointing",
      "input-optimizer",
      "input-optimizer-precision",
      "input-mixed-precision",
      "input-runtime-override",
      "input-gpu-preset",
      "gpu-preset-note",
      "badge-gpu-pool",
      "input-gpu-name",
      "input-num-gpus",
      "input-gpu-vram",
      "input-system-ram",
      "input-multigpu-strategy",
      "error-banner",
      "error-list",
      "warning-banner",
      "warning-list",
      "fit-status-card",
      "status-headline",
      "status-detail",
      "util-bar",
      "kpi-total-gib",
      "kpi-total-mib",
      "kpi-avail-gib",
      "kpi-cluster-vram",
      "kpi-rem-gib",
      "kpi-rem-mib",
      "kpi-util-pct",
      "kpi-trainable-params",
      "chart-distribution",
      "chart-dist-meta",
      "chart-components",
      "memory-breakdown-tbody",
      "lora-summary-meta",
      "lora-breakdown-tbody",
      "recommendations-list",
      "input-tokens-per-sec",
      "input-epochs",
      "input-dataset-size",
      "input-avg-tokens",
      "tp-total-examples",
      "tp-total-tokens",
      "tp-steps-epoch",
      "tp-total-steps",
      "tp-duration",
      "tp-note"
    ];

    ids.forEach((id) => {
      els[id] = document.getElementById(id);
    });
  }

  function fmt(num, dec = 2) {
    if (!Number.isFinite(num)) return "—";
    return num.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  function fmtInt(num) {
    if (!Number.isFinite(num)) return "—";
    return Math.round(num).toLocaleString("en-US");
  }

  function refreshIcons() {
    if (global.lucide && typeof global.lucide.createIcons === "function") {
      global.lucide.createIcons();
    }
  }

  function showToast(msg) {
    let toast = document.getElementById("global-toast");
    if (!toast) {
      toast = document.createElement("div");
      toast.id = "global-toast";
      toast.className = "toast";
      toast.setAttribute("role", "status");
      document.body.appendChild(toast);
    }
    toast.textContent = msg;
    toast.classList.add("is-visible");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => toast.classList.remove("is-visible"), 2500);
  }

  function populateDropdowns() {
    els["input-model-preset"].innerHTML = Object.values(memEngine.MODEL_PRESETS)
      .map((m) => `<option value="${m.id}">${m.name}</option>`)
      .join("");

    els["input-base-precision"].innerHTML = Object.values(qloraCalc.BASE_PRECISIONS)
      .map((p) => `<option value="${p.id}">${p.label}</option>`)
      .join("");

    els["input-optimizer"].innerHTML = Object.values(memEngine.OPTIMIZERS)
      .map((o) => `<option value="${o.id}">${o.label}</option>`)
      .join("");

    els["input-mixed-precision"].innerHTML = Object.values(memEngine.MIXED_PRECISION_MODES)
      .map((m) => `<option value="${m.id}">${m.label}</option>`)
      .join("");

    els["input-gpu-preset"].innerHTML = Object.values(memEngine.GPU_PRESETS)
      .map((g) => `<option value="${g.id}">${g.name}</option>`)
      .join("");

    els["target-modules-container"].innerHTML = loraCalc.STANDARD_TARGET_MODULES.map(
      (mod) => `
      <label class="module-check" for="mod-chk-${mod.id}">
        <span style="display:inline-flex;align-items:center;gap:7px;">
          <input type="checkbox" id="mod-chk-${mod.id}" data-module-id="${mod.id}" />
          <span>${mod.id}</span>
        </span>
        <span class="module-check-dim" id="mod-dim-${mod.id}"></span>
      </label>`
    ).join("");
  }

  function renderCustomModulesList() {
    if (customModulesState.length === 0) {
      els["custom-modules-list"].innerHTML = "";
      return;
    }
    els["custom-modules-list"].innerHTML = customModulesState
      .map(
        (cm, idx) => `
        <div class="custom-module-row" data-idx="${idx}">
          <input type="text" data-field="name" value="${cm.name || ""}" placeholder="Name (e.g. lm_head)" />
          <input type="number" data-field="dIn" min="1" step="1" value="${cm.dIn || ""}" placeholder="d_in" title="Input dim (d_in)" />
          <input type="number" data-field="dOut" min="1" step="1" value="${cm.dOut || ""}" placeholder="d_out" title="Output dim (d_out)" />
          <input type="number" data-field="instances" min="1" step="1" value="${cm.instances || ""}" placeholder="layers" title="Layer count" />
          <button type="button" class="btn btn-ghost btn-sm" data-action="remove-custom" aria-label="Remove custom module">&times;</button>
        </div>`
      )
      .join("");
  }

  function applyConfigToForm(cfg) {
    els["input-model-preset"].value = cfg.modelPresetId || "custom";
    els["input-model-name"].value = cfg.modelName || "";
    els["input-params-b"].value = cfg.paramsB ?? "";
    els["input-base-precision"].value = cfg.basePrecision || "INT4";
    els["input-layers"].value = cfg.numLayers ?? "";
    els["input-hidden-dim"].value = cfg.hiddenDim ?? "";
    els["input-attn-heads"].value = cfg.numAttentionHeads ?? "";
    els["input-kv-heads"].value = cfg.numKvHeads ?? "";
    els["input-head-dim"].value = cfg.headDim ?? "";
    els["input-intermediate-dim"].value = cfg.intermediateDim ?? "";
    els["input-vocab-size"].value = cfg.vocabSize === "" || cfg.vocabSize == null ? "" : cfg.vocabSize;
    els["input-max-seq-len"].value = cfg.maxSeqLen ?? 2048;
    els["slider-seq-len"].value = Math.min(16384, Number(cfg.maxSeqLen || 2048));

    els["input-fourbit-type"].value = cfg.fourBitType || "NF4";
    els["input-compute-dtype"].value = cfg.computeDtype || "BF16";
    els["input-double-quant"].checked = Boolean(cfg.doubleQuant);
    els["input-qlora-toggle"].checked = (cfg.basePrecision || "INT4") === "INT4";

    els["input-lora-rank"].value = cfg.loraRank ?? 16;
    els["slider-lora-rank"].value = Math.min(256, Number(cfg.loraRank || 16));
    els["input-lora-alpha"].value = cfg.loraAlpha ?? 32;
    els["input-lora-dropout"].value = cfg.loraDropout ?? 0.05;

    const selected = new Set(cfg.targetModules || []);
    loraCalc.STANDARD_TARGET_MODULES.forEach((m) => {
      const cb = document.getElementById(`mod-chk-${m.id}`);
      if (cb) cb.checked = selected.has(m.id);
    });

    customModulesState = Array.isArray(cfg.customModules)
      ? cfg.customModules.map((c) => ({ ...c }))
      : [];
    renderCustomModulesList();

    els["input-micro-batch"].value = cfg.microBatchSize ?? 2;
    els["slider-micro-batch"].value = Math.min(32, Number(cfg.microBatchSize || 2));
    els["input-grad-accum"].value = cfg.gradAccumSteps ?? 8;
    els["slider-grad-accum"].value = Math.min(64, Number(cfg.gradAccumSteps || 8));
    els["input-grad-checkpointing"].checked = Boolean(cfg.gradientCheckpointing);
    els["input-optimizer"].value = cfg.optimizer || "paged_adamw_8bit";
    els["input-optimizer-precision"].value = cfg.optimizerPrecision || "auto";
    els["input-mixed-precision"].value = cfg.mixedPrecision || "bf16_mixed";
    els["input-runtime-override"].value =
      cfg.runtimeOverheadOverrideGB === "" || cfg.runtimeOverheadOverrideGB == null
        ? ""
        : cfg.runtimeOverheadOverrideGB;

    els["input-gpu-preset"].value = cfg.gpuPresetId || "custom";
    els["input-gpu-name"].value = cfg.gpuName || "";
    els["input-num-gpus"].value = cfg.numGpus ?? 1;
    els["input-gpu-vram"].value = cfg.gpuVramPerDeviceGB ?? 24;
    els["input-system-ram"].value = cfg.systemRamGB ?? 64;
    els["input-multigpu-strategy"].value = cfg.multiGpuStrategy || "ddp";

    els["input-tokens-per-sec"].value =
      cfg.tokensPerSec === "" || cfg.tokensPerSec == null ? "" : cfg.tokensPerSec;
    els["input-epochs"].value = cfg.epochs ?? 3;
    els["input-dataset-size"].value = cfg.datasetSize ?? 10000;
    els["input-avg-tokens"].value =
      cfg.avgTokensPerExample === "" || cfg.avgTokensPerExample == null ? "" : cfg.avgTokensPerExample;

    syncQLoRAControlStates();
  }

  function readConfigFromForm() {
    const selectedModules = [];
    loraCalc.STANDARD_TARGET_MODULES.forEach((m) => {
      const cb = document.getElementById(`mod-chk-${m.id}`);
      if (cb && cb.checked) selectedModules.push(m.id);
    });

    return {
      modelPresetId: els["input-model-preset"].value,
      modelName: els["input-model-name"].value.trim(),
      paramsB: els["input-params-b"].value,
      basePrecision: els["input-base-precision"].value,
      fourBitType: els["input-fourbit-type"].value,
      doubleQuant: els["input-double-quant"].checked,
      computeDtype: els["input-compute-dtype"].value,
      numLayers: els["input-layers"].value,
      hiddenDim: els["input-hidden-dim"].value,
      numAttentionHeads: els["input-attn-heads"].value,
      numKvHeads: els["input-kv-heads"].value,
      headDim: els["input-head-dim"].value,
      intermediateDim: els["input-intermediate-dim"].value,
      vocabSize: els["input-vocab-size"].value.trim(),
      maxSeqLen: els["input-max-seq-len"].value,
      loraRank: els["input-lora-rank"].value,
      loraAlpha: els["input-lora-alpha"].value,
      loraDropout: els["input-lora-dropout"].value,
      targetModules: selectedModules,
      customModules: customModulesState.map((c) => ({ ...c })),
      microBatchSize: els["input-micro-batch"].value,
      gradAccumSteps: els["input-grad-accum"].value,
      gradientCheckpointing: els["input-grad-checkpointing"].checked,
      optimizer: els["input-optimizer"].value,
      optimizerPrecision: els["input-optimizer-precision"].value,
      mixedPrecision: els["input-mixed-precision"].value,
      runtimeOverheadOverrideGB: els["input-runtime-override"].value.trim(),
      gpuPresetId: els["input-gpu-preset"].value,
      gpuName: els["input-gpu-name"].value.trim(),
      numGpus: els["input-num-gpus"].value,
      gpuVramPerDeviceGB: els["input-gpu-vram"].value,
      systemRamGB: els["input-system-ram"].value,
      multiGpuStrategy: els["input-multigpu-strategy"].value,
      tokensPerSec: els["input-tokens-per-sec"].value.trim(),
      epochs: els["input-epochs"].value,
      datasetSize: els["input-dataset-size"].value,
      avgTokensPerExample: els["input-avg-tokens"].value.trim()
    };
  }

  function syncQLoRAControlStates() {
    const is4Bit = els["input-base-precision"].value === "INT4";
    els["input-qlora-toggle"].checked = is4Bit;
    els["input-fourbit-type"].disabled = !is4Bit;
    els["input-double-quant"].disabled = !is4Bit;
    els["input-compute-dtype"].disabled = !is4Bit;

    const qProfile = qloraCalc.getQuantizationProfile({
      basePrecision: els["input-base-precision"].value,
      fourBitType: els["input-fourbit-type"].value,
      doubleQuant: els["input-double-quant"].checked,
      computeDtype: els["input-compute-dtype"].value,
      hiddenDim: Number(els["input-hidden-dim"].value) || 4096
    });

    els["badge-qlora-state"].textContent = is4Bit
      ? `Active (${els["input-fourbit-type"].value}${els["input-double-quant"].checked ? " + DQ" : ""})`
      : `Standard LoRA (${els["input-base-precision"].value})`;
    els["qlora-note"].textContent = qProfile.explanation;
  }

  function syncModuleDimensionLabels(cfg) {
    const dims = loraCalc.getStandardModuleDimensions({
      hiddenDim: Number(cfg.hiddenDim) || 0,
      numAttentionHeads: Number(cfg.numAttentionHeads) || 0,
      numKvHeads: Number(cfg.numKvHeads) || 0,
      headDim: Number(cfg.headDim) || 0,
      intermediateDim: Number(cfg.intermediateDim) || 0
    });
    loraCalc.STANDARD_TARGET_MODULES.forEach((m) => {
      const span = document.getElementById(`mod-dim-${m.id}`);
      if (span && dims[m.id]) {
        span.textContent = `${dims[m.id].dIn}→${dims[m.id].dOut}`;
      }
    });

    const preset = memEngine.MODEL_PRESETS[cfg.modelPresetId] || memEngine.MODEL_PRESETS.custom;
    els["model-preset-note"].textContent = preset.note;

    const gpuPreset = memEngine.GPU_PRESETS[cfg.gpuPresetId] || memEngine.GPU_PRESETS.custom;
    els["gpu-preset-note"].textContent = gpuPreset.spec;

    const rank = Number(cfg.loraRank) || 0;
    const alpha = Number(cfg.loraAlpha) || 0;
    els["lora-scaling-badge"].textContent =
      rank > 0 ? `Scaling (α/r): ${(alpha / rank).toFixed(2)}×` : "Scaling (α/r): —";
    els["badge-target-count"].textContent = `${cfg.targetModules.length + customModulesState.length} selected`;
    els["badge-model-params"].textContent = cfg.paramsB ? `${cfg.paramsB}B` : "—";
    els["badge-gpu-pool"].textContent = `${cfg.gpuVramPerDeviceGB || 0} GiB / GPU`;
  }

  function renderValidation(est) {
    const fieldMap = {
      paramsB: "input-params-b",
      numLayers: "input-layers",
      hiddenDim: "input-hidden-dim",
      numAttentionHeads: "input-attn-heads",
      numKvHeads: "input-kv-heads",
      headDim: "input-head-dim",
      intermediateDim: "input-intermediate-dim",
      vocabSize: "input-vocab-size",
      maxSeqLen: "input-max-seq-len",
      loraRank: "input-lora-rank",
      loraAlpha: "input-lora-alpha",
      loraDropout: "input-lora-dropout",
      microBatchSize: "input-micro-batch",
      gradAccumSteps: "input-grad-accum",
      numGpus: "input-num-gpus",
      gpuVramPerDeviceGB: "input-gpu-vram",
      systemRamGB: "input-system-ram",
      runtimeOverheadOverrideGB: "input-runtime-override"
    };

    Object.values(fieldMap).forEach((id) => els[id]?.classList.remove("is-invalid"));
    est.invalidFields.forEach((f) => els[fieldMap[f]]?.classList.add("is-invalid"));

    if (est.errors.length > 0) {
      els["error-banner"].classList.remove("is-hidden");
      els["error-list"].innerHTML = est.errors.map((e) => `<div>${e}</div>`).join("");
    } else {
      els["error-banner"].classList.add("is-hidden");
    }

    if (est.warnings.length > 0) {
      els["warning-banner"].classList.remove("is-hidden");
      els["warning-list"].innerHTML = est.warnings.map((w) => `<div>${w}</div>`).join("");
    } else {
      els["warning-banner"].classList.add("is-hidden");
    }
  }

  function renderCharts(m) {
    const c = m.components;
    const headroom = Math.max(0, m.totals.remainingPerGpu.gib);

    const distLabels = [
      "Base Model",
      "LoRA Adapters",
      "LoRA Gradients",
      "Optimizer States",
      "Activations (Approx)",
      "Gradient Buffers (Approx)",
      "Runtime Overhead (Approx)"
    ];
    const distValues = [
      c.baseModel.gib,
      c.adapterWeights.gib,
      c.loraGradients.gib,
      c.optimizerStates.gib,
      c.activations.gib,
      c.gradientRelated.gib,
      c.runtimeOverhead.gib
    ];
    const distColors = ["#6366f1", "#06b6d4", "#14b8a6", "#a855f7", "#f59e0b", "#ec4899", "#64748b"];

    if (typeof global.Chart !== "function") {
      return;
    }

    const pieLabels = [...distLabels];
    const pieValues = [...distValues];
    const pieColors = [...distColors];
    if (headroom > 0) {
      pieLabels.push("Free Headroom");
      pieValues.push(headroom);
      pieColors.push("#1e293b");
    }

    els["chart-dist-meta"].textContent = `${fmt(m.totals.utilizationPct, 1)}% used`;

    if (distChart) {
      distChart.data.labels = pieLabels;
      distChart.data.datasets[0].data = pieValues;
      distChart.data.datasets[0].backgroundColor = pieColors;
      distChart.update("none");
    } else {
      distChart = new global.Chart(els["chart-distribution"], {
        type: "doughnut",
        data: {
          labels: pieLabels,
          datasets: [{ data: pieValues, backgroundColor: pieColors, borderColor: "#0f1623", borderWidth: 2 }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "60%",
          plugins: {
            legend: {
              position: "right",
              labels: { color: "#cbd5e1", boxWidth: 10, padding: 9, font: { size: 11 } }
            },
            tooltip: {
              callbacks: {
                label(ctx) {
                  const val = Number(ctx.raw || 0);
                  return ` ${ctx.label}: ${val.toFixed(3)} GiB (${(val * 1024).toFixed(1)} MiB)`;
                }
              }
            }
          }
        }
      });
    }

    const barLabels = ["Base", "Adapters", "Grads", "Optimizer", "Activations", "Grad Buf", "Runtime"];
    if (compChart) {
      compChart.data.datasets[0].data = distValues.map((v) => Number(v.toFixed(4)));
      compChart.update("none");
    } else {
      compChart = new global.Chart(els["chart-components"], {
        type: "bar",
        data: {
          labels: barLabels,
          datasets: [
            {
              label: "Memory (GiB)",
              data: distValues.map((v) => Number(v.toFixed(4))),
              backgroundColor: distColors,
              borderRadius: 5
            }
          ]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: {
              beginAtZero: true,
              grid: { color: "rgba(148,163,184,0.08)" },
              ticks: { color: "#94a3b8", callback: (v) => `${v} GiB`, font: { size: 10 } }
            },
            y: {
              grid: { display: false },
              ticks: { color: "#cbd5e1", font: { size: 11 } }
            }
          },
          plugins: {
            legend: { display: false }
          }
        }
      });
    }
  }

  function renderMemoryResults(est) {
    latestEstimate = est;
    renderValidation(est);

    if (!est.valid || !est.metrics) {
      els["fit-status-card"].className = "status-banner status-red";
      els["status-headline"].textContent = "Invalid Configuration";
      els["status-detail"].textContent = "Resolve highlighted input errors to calculate memory feasibility.";
      els["util-bar"].innerHTML = "";
      return;
    }

    const m = est.metrics;
    const c = m.components;
    const avail = m.totals.availablePerGpu.gib;

    els["badge-effective-batch"].textContent =
      est.resolved.numGpus > 1
        ? `Eff. Batch: ${m.batch.perDeviceEffectiveBatch}/GPU (${m.batch.globalEffectiveBatch} global)`
        : `Eff. Batch: ${m.batch.perDeviceEffectiveBatch}`;
    els["badge-lora-params"].textContent = `${(m.lora.trainableParams / 1e6).toFixed(2)}M (${m.lora.trainablePct.toFixed(2)}%)`;

    // Status banner & proportional bar
    els["fit-status-card"].className = `status-banner ${m.fitStatus.className}`;
    els["status-headline"].textContent = `${m.fitStatus.level}: ${m.fitStatus.headline}`;
    els["status-detail"].textContent = m.fitStatus.detail;

    const barScale = Math.max(avail, m.totals.perGpuUsed.gib);
    const barItems = [
      { v: c.baseModel.gib, color: "var(--c-base)", label: "Base Model" },
      { v: c.adapterWeights.gib, color: "var(--c-adapter)", label: "LoRA Adapters" },
      { v: c.loraGradients.gib, color: "var(--c-grad)", label: "LoRA Gradients" },
      { v: c.optimizerStates.gib, color: "var(--c-optim)", label: "Optimizer" },
      { v: c.activations.gib, color: "var(--c-act)", label: "Activations" },
      { v: c.gradientRelated.gib, color: "var(--c-gradrel)", label: "Gradient Buffers" },
      { v: c.runtimeOverhead.gib, color: "var(--c-runtime)", label: "Runtime" }
    ];
    els["util-bar"].innerHTML = barItems
      .filter((s) => s.v > 0)
      .map((s) => `<div class="util-seg" style="width:${((s.v / barScale) * 100).toFixed(2)}%;background:${s.color}" title="${s.label}: ${fmt(s.v, 3)} GiB"></div>`)
      .join("");

    // KPIs
    els["kpi-total-gib"].textContent = `${fmt(m.totals.perGpuUsed.gib, 2)} GiB`;
    els["kpi-total-mib"].textContent = `${fmt(m.totals.perGpuUsed.mib, 1)} MiB`;
    els["kpi-avail-gib"].textContent = `${fmt(avail, 1)} GiB`;
    els["kpi-cluster-vram"].textContent =
      est.resolved.numGpus > 1
        ? `${est.resolved.numGpus} GPUs (${m.totals.shardedModel ? "FSDP sharded" : "DDP replicated"})`
        : est.resolved.gpuName || "Single GPU";

    const rem = m.totals.remainingPerGpu;
    const sign = rem.bytes < 0 ? "" : "+";
    els["kpi-rem-gib"].textContent = `${sign}${fmt(rem.gib, 2)} GiB`;
    els["kpi-rem-mib"].textContent = `${sign}${fmt(rem.mib, 1)} MiB`;
    els["kpi-rem-gib"].style.color = rem.bytes < 0 ? "var(--status-red)" : "var(--text-primary)";

    els["kpi-util-pct"].textContent = `${fmt(m.totals.utilizationPct, 1)}%`;
    els["kpi-trainable-params"].textContent = `${fmtInt(m.lora.trainableParams)} trainable params`;

    // 7-component table
    const rows = [
      {
        name: "1. Base Model Weights",
        color: "var(--c-base)",
        tuple: c.baseModel,
        approx: false,
        note: `${m.quantization.quantProfile.effectiveBytesPerParam.toFixed(4)} B/param${
          m.quantization.quantProfile.isQLoRA
            ? ` (${m.quantization.quantProfile.fourBitType}${m.quantization.quantProfile.doubleQuant ? ", DQ" : ""})`
            : ""
        }${m.totals.shardedModel ? ` ÷ ${est.resolved.numGpus} GPUs` : ""}`
      },
      {
        name: "2. LoRA Adapter Weights",
        color: "var(--c-adapter)",
        tuple: c.adapterWeights,
        approx: false,
        note: `${fmtInt(m.lora.trainableParams)} params × ${m.lora.adapterBytesPerParam} B`
      },
      {
        name: "3. LoRA Gradients",
        color: "var(--c-grad)",
        tuple: c.loraGradients,
        approx: false,
        note: `${fmtInt(m.lora.trainableParams)} params × ${m.lora.adapterBytesPerParam} B`
      },
      {
        name: "4. Optimizer States",
        color: "var(--c-optim)",
        tuple: c.optimizerStates,
        approx: false,
        note: `${m.optimizer.optimizerSpec.label} (${m.optimizer.totalBytesPerParam.toFixed(2)} B/param)`
      },
      {
        name: "5. Activation Memory",
        color: "var(--c-act)",
        tuple: c.activations,
        approx: true,
        note: m.assumptions.activation
      },
      {
        name: "6. Gradient-Related Buffers",
        color: "var(--c-gradrel)",
        tuple: c.gradientRelated,
        approx: true,
        note:
          est.resolved.vocabSize > 0
            ? `Unchunked FP32 logits (${fmt(m.assumptions.logitBufferMiB, 1)} MiB) + grad accum buffer`
            : "Backward residual gradient + grad accum buffer"
      },
      {
        name: "7. Workspace & Runtime Overhead",
        color: "var(--c-runtime)",
        tuple: c.runtimeOverhead,
        approx: true,
        note: m.assumptions.runtime
      }
    ];

    els["memory-breakdown-tbody"].innerHTML =
      rows
        .map(
          (row) => `
          <tr>
            <td>
              <span class="swatch" style="background:${row.color}"></span>${row.name}
              ${row.approx ? '<span class="tag-approx">Approx</span>' : ""}
            </td>
            <td class="num">${fmt(row.tuple.mib, 1)}</td>
            <td class="num">${fmt(row.tuple.gib, 3)}</td>
            <td class="num">${fmt((row.tuple.gib / avail) * 100, 1)}%</td>
            <td style="color: var(--text-secondary);">${row.note}</td>
          </tr>`
        )
        .join("") +
      `
      <tr class="row-total">
        <td>Total Estimated Training Memory (Per GPU)</td>
        <td class="num">${fmt(m.totals.perGpuUsed.mib, 1)}</td>
        <td class="num">${fmt(m.totals.perGpuUsed.gib, 3)}</td>
        <td class="num">${fmt(m.totals.utilizationPct, 1)}%</td>
        <td style="color: var(--text-secondary);">Compared against ${fmt(avail, 2)} GiB per GPU</td>
      </tr>`;

    // LoRA target breakdown
    els["lora-summary-meta"].textContent = `${m.lora.activeTargetModuleTypes} module types · ${fmtInt(m.lora.totalAdaptedInstances)} layers`;
    els["lora-breakdown-tbody"].innerHTML =
      m.lora.moduleBreakdown.length === 0
        ? `<tr><td colspan="5" style="color: var(--text-muted);">No target modules selected.</td></tr>`
        : m.lora.moduleBreakdown
            .map(
              (mb) => `
            <tr>
              <td class="mono">${mb.label}</td>
              <td class="num">${mb.dIn} → ${mb.dOut}</td>
              <td class="num">${mb.instances}</td>
              <td class="num">${fmtInt(mb.paramsPerInstance)}</td>
              <td class="num">${fmtInt(mb.totalParams)}</td>
            </tr>`
            )
            .join("") +
          `<tr class="row-total">
            <td colspan="4">Total Trainable LoRA Parameters (${m.lora.trainablePct.toFixed(3)}% of base) · α/r = ${m.lora.scalingFactor.toFixed(2)}×</td>
            <td class="num">${fmtInt(m.lora.trainableParams)}</td>
          </tr>`;

    // Recommendations
    const recs = recEngine.generateRecommendations(est);
    els["recommendations-list"].innerHTML = recs
      .map(
        (rec) => `
        <div class="rec-item rec-${rec.severity}">
          <div class="rec-title">${rec.title}</div>
          <div class="rec-body">${rec.body}</div>
        </div>`
      )
      .join("");

    renderCharts(m);
  }

  function renderThroughput(cfg, est) {
    const effBatch =
      est && est.valid && est.metrics
        ? est.metrics.batch.globalEffectiveBatch
        : Math.max(1, (Number(cfg.microBatchSize) || 1) * (Number(cfg.gradAccumSteps) || 1) * (Number(cfg.numGpus) || 1));

    const tp = tpEngine.calculateThroughput({
      datasetSize: cfg.datasetSize,
      epochs: cfg.epochs,
      effectiveBatchSize: effBatch,
      avgTokensPerExample: cfg.avgTokensPerExample,
      tokensPerSec: cfg.tokensPerSec
    });
    latestThroughput = tp;

    if (!tp.valid || !tp.metrics) {
      els["tp-total-examples"].textContent = "—";
      els["tp-total-tokens"].textContent = "—";
      els["tp-steps-epoch"].textContent = "—";
      els["tp-total-steps"].textContent = "—";
      els["tp-duration"].textContent = "—";
      els["tp-note"].textContent = tp.errors.join(" ");
      return;
    }

    const tm = tp.metrics;
    els["tp-total-examples"].textContent = fmtInt(tm.totalTrainingExamples);
    els["tp-total-tokens"].textContent = tm.hasTokenEstimate ? fmtInt(tm.totalTrainingTokens) : "Need avg tok/ex";
    els["tp-steps-epoch"].textContent = fmtInt(tm.stepsPerEpoch);
    els["tp-total-steps"].textContent = fmtInt(tm.totalOptimizerSteps);
    els["tp-duration"].textContent = tm.hasBenchmark ? tm.estimatedDurationFormatted : "Need tok/s";

    if (!tm.hasTokenEstimate) {
      els["tp-note"].textContent =
        "Steps are calculated from Dataset Size and Effective Batch Size. Enter Average Tokens per Example to compute total training tokens.";
    } else if (!tm.hasBenchmark) {
      els["tp-note"].textContent =
        "No measured tokens/sec benchmark entered. Hardware throughput is never fabricated — run a short benchmark step and enter tok/s above to estimate wall-clock duration.";
    } else {
      els["tp-note"].textContent = `Duration estimate based strictly on user benchmark (${fmtInt(
        tm.tokensPerSec
      )} tok/s) across ${fmtInt(tm.totalTrainingTokens)} tokens and ${fmtInt(
        tm.totalOptimizerSteps
      )} optimizer steps (global effective batch = ${effBatch}).`;
    }
  }

  function recalculateAll() {
    const cfg = readConfigFromForm();
    syncQLoRAControlStates();
    syncModuleDimensionLabels(cfg);
    const est = memEngine.estimateTrainingMemory(cfg);
    renderMemoryResults(est);
    renderThroughput(cfg, est);
  }

  function bindEvents() {
    // Model Preset
    els["input-model-preset"].addEventListener("change", () => {
      const p = memEngine.MODEL_PRESETS[els["input-model-preset"].value];
      if (p && p.id !== "custom") {
        els["input-model-name"].value = p.name;
        els["input-params-b"].value = p.paramsB;
        els["input-layers"].value = p.numLayers;
        els["input-hidden-dim"].value = p.hiddenDim;
        els["input-attn-heads"].value = p.numAttentionHeads;
        els["input-kv-heads"].value = p.numKvHeads;
        els["input-head-dim"].value = p.headDim;
        els["input-intermediate-dim"].value = p.intermediateDim;
        els["input-vocab-size"].value = p.vocabSize;
        els["input-max-seq-len"].value = p.maxSeqLen;
        els["slider-seq-len"].value = Math.min(16384, p.maxSeqLen);
      }
      recalculateAll();
    });

    // Editing architecture switches preset to custom
    [
      "input-model-name",
      "input-params-b",
      "input-layers",
      "input-hidden-dim",
      "input-attn-heads",
      "input-kv-heads",
      "input-head-dim",
      "input-intermediate-dim",
      "input-vocab-size"
    ].forEach((id) => {
      els[id].addEventListener("input", () => {
        els["input-model-preset"].value = "custom";
        recalculateAll();
      });
    });

    // GPU Preset
    els["input-gpu-preset"].addEventListener("change", () => {
      const g = memEngine.GPU_PRESETS[els["input-gpu-preset"].value];
      if (g && g.id !== "custom") {
        els["input-gpu-name"].value = g.name;
        els["input-gpu-vram"].value = g.vramGB;
        els["input-system-ram"].value = g.systemRamGB;
      }
      recalculateAll();
    });

    els["input-gpu-vram"].addEventListener("input", () => {
      els["input-gpu-preset"].value = "custom";
      recalculateAll();
    });

    // QLoRA toggle <-> Base Precision sync
    els["input-qlora-toggle"].addEventListener("change", () => {
      els["input-base-precision"].value = els["input-qlora-toggle"].checked ? "INT4" : "BF16";
      recalculateAll();
    });

    // Slider <-> Number pairs
    const sliderPairs = [
      ["slider-seq-len", "input-max-seq-len"],
      ["slider-lora-rank", "input-lora-rank"],
      ["slider-micro-batch", "input-micro-batch"],
      ["slider-grad-accum", "input-grad-accum"]
    ];
    sliderPairs.forEach(([sId, nId]) => {
      els[sId].addEventListener("input", () => {
        els[nId].value = els[sId].value;
        recalculateAll();
      });
      els[nId].addEventListener("input", () => {
        const max = Number(els[sId].max);
        const val = Number(els[nId].value);
        if (Number.isFinite(val)) els[sId].value = Math.min(max, Math.max(1, val));
        recalculateAll();
      });
    });

    // Remaining inputs
    [
      "input-base-precision",
      "input-fourbit-type",
      "input-compute-dtype",
      "input-double-quant",
      "input-lora-alpha",
      "input-lora-dropout",
      "input-grad-checkpointing",
      "input-optimizer",
      "input-optimizer-precision",
      "input-mixed-precision",
      "input-runtime-override",
      "input-gpu-name",
      "input-num-gpus",
      "input-system-ram",
      "input-multigpu-strategy",
      "input-tokens-per-sec",
      "input-epochs",
      "input-dataset-size",
      "input-avg-tokens"
    ].forEach((id) => {
      const ev = els[id].tagName === "SELECT" || els[id].type === "checkbox" ? "change" : "input";
      els[id].addEventListener(ev, recalculateAll);
    });

    els["target-modules-container"].addEventListener("change", recalculateAll);

    // Custom Target Modules
    els["btn-add-custom-module"].addEventListener("click", () => {
      customModulesState.push({
        name: `custom_proj_${customModulesState.length + 1}`,
        dIn: Number(els["input-hidden-dim"].value) || 4096,
        dOut: Number(els["input-hidden-dim"].value) || 4096,
        instances: Number(els["input-layers"].value) || 32
      });
      renderCustomModulesList();
      recalculateAll();
    });

    els["custom-modules-list"].addEventListener("input", (e) => {
      const row = e.target.closest(".custom-module-row");
      if (!row) return;
      const idx = Number(row.dataset.idx);
      const field = e.target.dataset.field;
      if (customModulesState[idx] && field) {
        customModulesState[idx][field] =
          field === "name" ? e.target.value : Number(e.target.value);
        recalculateAll();
      }
    });

    els["custom-modules-list"].addEventListener("click", (e) => {
      const btn = e.target.closest('[data-action="remove-custom"]');
      if (!btn) return;
      const row = btn.closest(".custom-module-row");
      const idx = Number(row.dataset.idx);
      customModulesState.splice(idx, 1);
      renderCustomModulesList();
      recalculateAll();
    });

    // Examples, Reset, JSON Export/Import, Copy
    els["select-example"].addEventListener("change", () => {
      const key = els["select-example"].value;
      if (key && memEngine.EXAMPLE_CONFIGS[key]) {
        applyConfigToForm(memEngine.EXAMPLE_CONFIGS[key]);
        recalculateAll();
        showToast(`Loaded example: ${memEngine.EXAMPLE_CONFIGS[key].modelName}`);
      }
      els["select-example"].value = "";
    });

    els["btn-reset"].addEventListener("click", () => {
      applyConfigToForm(memEngine.DEFAULT_CONFIG);
      recalculateAll();
      showToast("Reset to default configuration.");
    });

    els["btn-export-json"].addEventListener("click", () => {
      const cfg = readConfigFromForm();
      const blob = new Blob([JSON.stringify(cfg, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "qlora-planner-config.json";
      a.click();
      URL.revokeObjectURL(url);
      showToast("Exported configuration as JSON.");
    });

    els["btn-import-json"].addEventListener("click", () => {
      els["input-import-file"].click();
    });

    els["input-import-file"].addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      try {
        const text = await file.text();
        const parsed = JSON.parse(text);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("Invalid configuration object.");
        }
        applyConfigToForm({ ...memEngine.DEFAULT_CONFIG, ...parsed });
        recalculateAll();
        showToast(`Imported configuration from ${file.name}`);
      } catch (err) {
        showToast(`JSON import failed: ${err.message}`);
      } finally {
        els["input-import-file"].value = "";
      }
    });

    els["btn-copy"].addEventListener("click", async () => {
      if (!latestEstimate || !latestEstimate.valid) {
        showToast("Fix validation errors before copying results.");
        return;
      }
      const r = latestEstimate.resolved;
      const m = latestEstimate.metrics;
      const c = m.components;
      const summary = [
        "LoRA / QLoRA Fine-Tuning Planner — OpenMadurAI Tool 02",
        "------------------------------------------------------",
        `Model          : ${r.modelName} (${r.paramsB}B, ${r.basePrecision}${m.quantization.quantProfile.isQLoRA ? ` ${r.fourBitType}${r.doubleQuant ? "+DQ" : ""}` : ""})`,
        `LoRA           : rank=${r.loraRank}, alpha=${r.loraAlpha}, trainable=${fmtInt(m.lora.trainableParams)} (${m.lora.trainablePct.toFixed(3)}%)`,
        `Batch / Seq    : micro=${r.microBatchSize}, grad_accum=${r.gradAccumSteps}, eff_batch=${m.batch.globalEffectiveBatch}, seq=${r.maxSeqLen}`,
        `Hardware       : ${r.numGpus}x ${r.gpuName || "GPU"} (${r.gpuVramPerDeviceGB} GiB/GPU, ${r.multiGpuStrategy.toUpperCase()})`,
        "",
        "Per-GPU Memory Breakdown:",
        `- Base Model           : ${fmt(c.baseModel.gib, 3)} GiB`,
        `- LoRA Adapters        : ${fmt(c.adapterWeights.gib, 3)} GiB`,
        `- LoRA Gradients       : ${fmt(c.loraGradients.gib, 3)} GiB`,
        `- Optimizer States     : ${fmt(c.optimizerStates.gib, 3)} GiB`,
        `- Activations (Approx) : ${fmt(c.activations.gib, 3)} GiB`,
        `- Grad Buffers (Approx): ${fmt(c.gradientRelated.gib, 3)} GiB`,
        `- Runtime (Approx)     : ${fmt(c.runtimeOverhead.gib, 3)} GiB`,
        `- TOTAL / GPU          : ${fmt(m.totals.perGpuUsed.gib, 3)} GiB (${fmt(m.totals.utilizationPct, 1)}%) -> ${m.fitStatus.level}`
      ].join("\n");

      try {
        await navigator.clipboard.writeText(summary);
        els["btn-copy-label"].textContent = "Copied";
        showToast("Results copied to clipboard.");
        setTimeout(() => {
          els["btn-copy-label"].textContent = "Copy Results";
        }, 1600);
      } catch (_err) {
        showToast("Clipboard unavailable.");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    cacheElements();
    populateDropdowns();
    applyConfigToForm(memEngine.DEFAULT_CONFIG);
    bindEvents();
    recalculateAll();
    refreshIcons();
  });
})(window);
