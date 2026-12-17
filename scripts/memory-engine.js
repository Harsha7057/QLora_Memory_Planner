/**
 * LoRA / QLoRA Fine-Tuning Planner — Core Memory Estimation Engine
 * Integrates base/QLoRA model weights, LoRA adapters, gradients, optimizer states,
 * activation memory approximations, gradient-related buffers, and runtime overhead.
 * Zero DOM dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    const lora = require("./lora-calculator.js");
    const qlora = require("./qlora-calculator.js");
    module.exports = factory(lora, qlora);
  } else {
    root.QLoraPlanner = root.QLoraPlanner || {};
    root.QLoraPlanner.memory = factory(root.QLoraPlanner.lora, root.QLoraPlanner.qlora);
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function (loraCalc, qloraCalc) {
  "use strict";

  const BYTES_PER_MIB = 1024 ** 2;
  const BYTES_PER_GIB = 1024 ** 3;

  /**
   * Representative open-weight model presets (from published config.json files).
   */
  const MODEL_PRESETS = {
    "llama-3.1-8b": {
      id: "llama-3.1-8b",
      name: "Llama-3.1 8B",
      paramsB: 8.03,
      numLayers: 32,
      hiddenDim: 4096,
      numAttentionHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      intermediateDim: 14336,
      vocabSize: 128256,
      maxSeqLen: 2048,
      note: "Representative Llama-3.1 8B dense GQA (4:1) architecture with SwiGLU MLP (intermediate=14,336)."
    },
    "llama-3.1-70b": {
      id: "llama-3.1-70b",
      name: "Llama-3.1 70B",
      paramsB: 70.55,
      numLayers: 80,
      hiddenDim: 8192,
      numAttentionHeads: 64,
      numKvHeads: 8,
      headDim: 128,
      intermediateDim: 28672,
      vocabSize: 128256,
      maxSeqLen: 2048,
      note: "Representative Llama-3.1 70B GQA (8:1) configuration. Requires >40 GB VRAM even in 4-bit QLoRA."
    },
    "mistral-7b-v0.3": {
      id: "mistral-7b-v0.3",
      name: "Mistral 7B v0.3",
      paramsB: 7.25,
      numLayers: 32,
      hiddenDim: 4096,
      numAttentionHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      intermediateDim: 14336,
      vocabSize: 32768,
      maxSeqLen: 2048,
      note: "Representative Mistral 7B v0.3 architecture (32k vocab, GQA 4:1)."
    },
    "qwen-2.5-7b": {
      id: "qwen-2.5-7b",
      name: "Qwen-2.5 7B",
      paramsB: 7.62,
      numLayers: 28,
      hiddenDim: 3584,
      numAttentionHeads: 28,
      numKvHeads: 4,
      headDim: 128,
      intermediateDim: 18944,
      vocabSize: 152064,
      maxSeqLen: 2048,
      note: "Representative Qwen-2.5 7B config (28 layers, 7:1 GQA, 152k vocab)."
    },
    "qwen-2.5-14b": {
      id: "qwen-2.5-14b",
      name: "Qwen-2.5 14B",
      paramsB: 14.77,
      numLayers: 48,
      hiddenDim: 5120,
      numAttentionHeads: 40,
      numKvHeads: 8,
      headDim: 128,
      intermediateDim: 13824,
      vocabSize: 152064,
      maxSeqLen: 2048,
      note: "Representative Qwen-2.5 14B config (48 layers, 5:1 GQA)."
    },
    "gemma-2-9b": {
      id: "gemma-2-9b",
      name: "Gemma-2 9B",
      paramsB: 9.24,
      numLayers: 42,
      hiddenDim: 3584,
      numAttentionHeads: 16,
      numKvHeads: 8,
      headDim: 256,
      intermediateDim: 14336,
      vocabSize: 256000,
      maxSeqLen: 2048,
      note: "Representative Gemma-2 9B config. Uses explicit head_dim=256 (Q proj=4,096 > hidden=3,584) and 256k vocab."
    },
    "phi-3.5-mini": {
      id: "phi-3.5-mini",
      name: "Phi-3.5 Mini 3.8B",
      paramsB: 3.82,
      numLayers: 32,
      hiddenDim: 3072,
      numAttentionHeads: 32,
      numKvHeads: 32,
      headDim: 96,
      intermediateDim: 8192,
      vocabSize: 32064,
      maxSeqLen: 2048,
      note: "Representative Phi-3.5 Mini 3.8B dense MHA architecture (32 heads, head_dim=96)."
    },
    custom: {
      id: "custom",
      name: "Custom Model Architecture",
      paramsB: null,
      numLayers: null,
      hiddenDim: null,
      numAttentionHeads: null,
      numKvHeads: null,
      headDim: null,
      intermediateDim: null,
      vocabSize: null,
      maxSeqLen: null,
      note: "Editable custom model configuration. Adjust dimensions to match your model's config.json."
    }
  };

  /**
   * Representative GPU Hardware Presets with documented specs.
   */
  const GPU_PRESETS = {
    "t4-16": {
      id: "t4-16",
      name: "NVIDIA T4 16GB",
      vramGB: 16,
      systemRamGB: 32,
      spec: "16 GB GDDR6 · 300 GB/s · Turing (FP16/INT8; no native BF16 Tensor Cores)"
    },
    "l4-24": {
      id: "l4-24",
      name: "NVIDIA L4 24GB",
      vramGB: 24,
      systemRamGB: 64,
      spec: "24 GB GDDR6 · 300 GB/s · Ada Lovelace (BF16/FP16/FP8)"
    },
    "a10g-24": {
      id: "a10g-24",
      name: "NVIDIA A10G 24GB",
      vramGB: 24,
      systemRamGB: 64,
      spec: "24 GB GDDR6 · 600 GB/s · Ampere (BF16/FP16)"
    },
    "rtx-3060-12": {
      id: "rtx-3060-12",
      name: "NVIDIA RTX 3060 12GB",
      vramGB: 12,
      systemRamGB: 32,
      spec: "12 GB GDDR6 · 360 GB/s · Ampere (consumer PCIe)"
    },
    "rtx-3090-24": {
      id: "rtx-3090-24",
      name: "NVIDIA RTX 3090 24GB",
      vramGB: 24,
      systemRamGB: 64,
      spec: "24 GB GDDR6X · 936 GB/s · Ampere"
    },
    "rtx-4090-24": {
      id: "rtx-4090-24",
      name: "NVIDIA RTX 4090 24GB",
      vramGB: 24,
      systemRamGB: 64,
      spec: "24 GB GDDR6X · 1,008 GB/s · Ada Lovelace"
    },
    "a100-40": {
      id: "a100-40",
      name: "NVIDIA A100 40GB",
      vramGB: 40,
      systemRamGB: 128,
      spec: "40 GB HBM2e · 1,555 GB/s · Ampere"
    },
    "a100-80": {
      id: "a100-80",
      name: "NVIDIA A100 80GB",
      vramGB: 80,
      systemRamGB: 256,
      spec: "80 GB HBM2e · 2,039 GB/s · Ampere"
    },
    "h100-80": {
      id: "h100-80",
      name: "NVIDIA H100 80GB",
      vramGB: 80,
      systemRamGB: 256,
      spec: "80 GB HBM3 · 3,350 GB/s · Hopper (FP8/BF16)"
    },
    custom: {
      id: "custom",
      name: "Custom GPU Hardware",
      vramGB: null,
      systemRamGB: null,
      spec: "Enter custom per-device GPU VRAM and host system RAM."
    }
  };

  const OPTIMIZERS = {
    adamw_fp32: {
      id: "adamw_fp32",
      label: "AdamW (FP32 States)",
      momentBytesPerParam: 8, // 4B exp_avg + 4B exp_avg_sq
      supportsMasterCopy: true,
      pagedToHost: false,
      description: "2 FP32 moment buffers (8 B/trainable param) + 4 B FP32 master weights when mixed precision is active."
    },
    adamw_8bit: {
      id: "adamw_8bit",
      label: "8-bit AdamW (bitsandbytes)",
      momentBytesPerParam: 2 + 4 / 256, // 2B int8/uint8 moments + FP32 blockwise scale per 256 params
      supportsMasterCopy: true,
      pagedToHost: false,
      description: "Block-quantized 8-bit first & second moments (~2.016 B/trainable param) + FP32 master copy if mixed precision."
    },
    paged_adamw_8bit: {
      id: "paged_adamw_8bit",
      label: "Paged AdamW 8-bit (QLoRA)",
      momentBytesPerParam: 2 + 4 / 256,
      supportsMasterCopy: true,
      pagedToHost: true,
      description:
        "8-bit AdamW states (~2.016 B/param) allocated via CUDA Unified Memory so spikes page to System RAM rather than crashing VRAM."
    },
    sgd: {
      id: "sgd",
      label: "SGD (with Momentum)",
      momentBytesPerParam: 4, // 1 momentum buffer
      supportsMasterCopy: true,
      pagedToHost: false,
      description: "Single momentum buffer (4 B/trainable param in FP32, or 2 B in pure 16-bit) + master weights if mixed precision."
    }
  };

  const MIXED_PRECISION_MODES = {
    bf16_mixed: {
      id: "bf16_mixed",
      label: "BF16 Mixed Precision (AMP)",
      adapterBytes: 2,
      gradBytes: 2,
      usesFp32MasterWeights: true,
      computeBytes: 2,
      description: "BF16 forward/backward & gradients (2 B), with FP32 master weights for optimizer updates."
    },
    fp16_mixed: {
      id: "fp16_mixed",
      label: "FP16 Mixed Precision (AMP)",
      adapterBytes: 2,
      gradBytes: 2,
      usesFp32MasterWeights: true,
      computeBytes: 2,
      description: "FP16 forward/backward & gradients (2 B) with GradScaler and FP32 master weights."
    },
    pure_16: {
      id: "pure_16",
      label: "Pure BF16 / FP16 (No FP32 Master)",
      adapterBytes: 2,
      gradBytes: 2,
      usesFp32MasterWeights: false,
      computeBytes: 2,
      description: "Adapters, gradients, and updates stay in 16-bit without an extra FP32 master copy."
    },
    fp32_full: {
      id: "fp32_full",
      label: "FP32 Full Precision",
      adapterBytes: 4,
      gradBytes: 4,
      usesFp32MasterWeights: false,
      computeBytes: 4,
      description: "Full 32-bit adapters, gradients, and optimizer states (highest memory)."
    }
  };

  const DEFAULT_CONFIG = {
    modelPresetId: "llama-3.1-8b",
    modelName: "Llama-3.1 8B",
    paramsB: 8.03,
    basePrecision: "INT4",
    fourBitType: "NF4",
    doubleQuant: true,
    computeDtype: "BF16",
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    intermediateDim: 14336,
    vocabSize: 128256,
    maxSeqLen: 2048,

    loraRank: 16,
    loraAlpha: 32,
    loraDropout: 0.05,
    targetModules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    customModules: [],

    microBatchSize: 2,
    gradAccumSteps: 8,
    epochs: 3,
    datasetSize: 10000,
    avgTokensPerExample: 512,
    gradientCheckpointing: true,
    optimizer: "paged_adamw_8bit",
    optimizerPrecision: "auto", // 'auto', 'fp32', '8bit', '16bit'
    mixedPrecision: "bf16_mixed",

    gpuPresetId: "rtx-4090-24",
    gpuName: "NVIDIA RTX 4090 24GB",
    numGpus: 1,
    gpuVramPerDeviceGB: 24,
    systemRamGB: 64,
    multiGpuStrategy: "ddp", // 'ddp' (no VRAM pooling) or 'sharded' (FSDP/ZeRO-3)

    tokensPerSec: "",
    runtimeOverheadOverrideGB: "",
    warningThresholdPct: 80,
    criticalThresholdPct: 100
  };

  const EXAMPLE_CONFIGS = {
    qlora_rtx4090: {
      ...DEFAULT_CONFIG,
      modelPresetId: "llama-3.1-8b",
      modelName: "Llama-3.1 8B",
      paramsB: 8.03,
      basePrecision: "INT4",
      fourBitType: "NF4",
      doubleQuant: true,
      computeDtype: "BF16",
      maxSeqLen: 2048,
      loraRank: 16,
      loraAlpha: 32,
      microBatchSize: 2,
      gradAccumSteps: 8,
      gradientCheckpointing: true,
      optimizer: "paged_adamw_8bit",
      mixedPrecision: "bf16_mixed",
      gpuPresetId: "rtx-4090-24",
      gpuName: "NVIDIA RTX 4090 24GB",
      numGpus: 1,
      gpuVramPerDeviceGB: 24,
      systemRamGB: 64,
      tokensPerSec: 1850
    },
    lora_bf16_a100: {
      ...DEFAULT_CONFIG,
      modelPresetId: "qwen-2.5-14b",
      modelName: "Qwen-2.5 14B",
      paramsB: 14.77,
      numLayers: 48,
      hiddenDim: 5120,
      numAttentionHeads: 40,
      numKvHeads: 8,
      headDim: 128,
      intermediateDim: 13824,
      vocabSize: 152064,
      basePrecision: "BF16",
      doubleQuant: false,
      computeDtype: "BF16",
      maxSeqLen: 4096,
      loraRank: 32,
      loraAlpha: 64,
      microBatchSize: 2,
      gradAccumSteps: 8,
      gradientCheckpointing: true,
      optimizer: "adamw_fp32",
      mixedPrecision: "bf16_mixed",
      gpuPresetId: "a100-80",
      gpuName: "NVIDIA A100 80GB",
      numGpus: 1,
      gpuVramPerDeviceGB: 80,
      systemRamGB: 256,
      tokensPerSec: 3200
    },
    oom_t4_7b: {
      ...DEFAULT_CONFIG,
      modelPresetId: "mistral-7b-v0.3",
      modelName: "Mistral 7B v0.3",
      paramsB: 7.25,
      numLayers: 32,
      hiddenDim: 4096,
      numAttentionHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      intermediateDim: 14336,
      vocabSize: 32768,
      basePrecision: "FP16",
      maxSeqLen: 4096,
      loraRank: 32,
      loraAlpha: 64,
      microBatchSize: 4,
      gradAccumSteps: 4,
      gradientCheckpointing: false,
      optimizer: "adamw_fp32",
      mixedPrecision: "fp16_mixed",
      gpuPresetId: "t4-16",
      gpuName: "NVIDIA T4 16GB",
      numGpus: 1,
      gpuVramPerDeviceGB: 16,
      systemRamGB: 32,
      tokensPerSec: ""
    }
  };

  function validateConfig(raw) {
    const cfg = { ...DEFAULT_CONFIG, ...raw };
    const errors = [];
    const warnings = [];
    const invalidFields = new Set();

    const paramsB = Number(cfg.paramsB);
    const numLayers = Number(cfg.numLayers);
    const hiddenDim = Number(cfg.hiddenDim);
    const numAttentionHeads = Number(cfg.numAttentionHeads);
    const numKvHeads = Number(cfg.numKvHeads);
    const headDim = Number(cfg.headDim);
    const intermediateDim = Number(cfg.intermediateDim);
    const maxSeqLen = Number(cfg.maxSeqLen);
    const loraRank = Number(cfg.loraRank);
    const loraAlpha = Number(cfg.loraAlpha);
    const loraDropout = Number(cfg.loraDropout);
    const microBatchSize = Number(cfg.microBatchSize);
    const gradAccumSteps = Number(cfg.gradAccumSteps);
    const numGpus = Number(cfg.numGpus);
    const gpuVramPerDeviceGB = Number(cfg.gpuVramPerDeviceGB);
    const systemRamGB = Number(cfg.systemRamGB);

    if (!Number.isFinite(paramsB) || paramsB <= 0) {
      errors.push("Base model parameters (B) must be greater than 0.");
      invalidFields.add("paramsB");
    }
    if (!Number.isInteger(numLayers) || numLayers < 1) {
      errors.push("Number of transformer layers must be a positive integer.");
      invalidFields.add("numLayers");
    }
    if (!Number.isInteger(hiddenDim) || hiddenDim < 1) {
      errors.push("Hidden dimension must be a positive integer.");
      invalidFields.add("hiddenDim");
    }
    if (!Number.isInteger(numAttentionHeads) || numAttentionHeads < 1) {
      errors.push("Attention heads must be a positive integer.");
      invalidFields.add("numAttentionHeads");
    }
    if (!Number.isInteger(numKvHeads) || numKvHeads < 1 || numKvHeads > numAttentionHeads) {
      errors.push("KV heads must be an integer between 1 and Attention Heads.");
      invalidFields.add("numKvHeads");
    }
    if (!Number.isInteger(headDim) || headDim < 1) {
      errors.push("Head dimension must be a positive integer.");
      invalidFields.add("headDim");
    }
    if (!Number.isInteger(intermediateDim) || intermediateDim < 1) {
      errors.push("MLP intermediate dimension must be a positive integer.");
      invalidFields.add("intermediateDim");
    }
    if (!Number.isInteger(maxSeqLen) || maxSeqLen < 1) {
      errors.push("Maximum sequence length must be a positive integer.");
      invalidFields.add("maxSeqLen");
    }
    if (!Number.isInteger(loraRank) || loraRank < 1) {
      errors.push("LoRA rank (r) must be a positive integer (>= 1).");
      invalidFields.add("loraRank");
    }
    if (!Number.isFinite(loraAlpha) || loraAlpha <= 0) {
      errors.push("LoRA alpha must be greater than 0.");
      invalidFields.add("loraAlpha");
    }
    if (!Number.isFinite(loraDropout) || loraDropout < 0 || loraDropout >= 1) {
      errors.push("LoRA dropout must be between 0 and < 1.");
      invalidFields.add("loraDropout");
    }
    if (!Number.isInteger(microBatchSize) || microBatchSize < 1) {
      errors.push("Micro-batch size must be a positive integer (>= 1).");
      invalidFields.add("microBatchSize");
    }
    if (!Number.isInteger(gradAccumSteps) || gradAccumSteps < 1) {
      errors.push("Gradient accumulation steps must be a positive integer (>= 1).");
      invalidFields.add("gradAccumSteps");
    }
    if (!Number.isInteger(numGpus) || numGpus < 1) {
      errors.push("Number of GPUs must be a positive integer (>= 1).");
      invalidFields.add("numGpus");
    }
    if (!Number.isFinite(gpuVramPerDeviceGB) || gpuVramPerDeviceGB <= 0) {
      errors.push("GPU VRAM per device must be greater than 0 GB.");
      invalidFields.add("gpuVramPerDeviceGB");
    }
    if (!Number.isFinite(systemRamGB) || systemRamGB < 0) {
      errors.push("System RAM must be 0 or greater.");
      invalidFields.add("systemRamGB");
    }

    const vocabSize =
      cfg.vocabSize === "" || cfg.vocabSize === null || cfg.vocabSize === undefined
        ? 0
        : Number(cfg.vocabSize);
    if (!Number.isFinite(vocabSize) || vocabSize < 0) {
      errors.push("Vocabulary size must be empty or a non-negative integer.");
      invalidFields.add("vocabSize");
    }

    const runtimeOverrideRaw =
      cfg.runtimeOverheadOverrideGB === "" ||
      cfg.runtimeOverheadOverrideGB === null ||
      cfg.runtimeOverheadOverrideGB === undefined
        ? null
        : Number(cfg.runtimeOverheadOverrideGB);
    if (runtimeOverrideRaw !== null && (!Number.isFinite(runtimeOverrideRaw) || runtimeOverrideRaw < 0)) {
      errors.push("Runtime overhead override must be empty or >= 0 GB.");
      invalidFields.add("runtimeOverheadOverrideGB");
    }

    const selectedModules = Array.isArray(cfg.targetModules) ? cfg.targetModules : [];
    const customModules = Array.isArray(cfg.customModules) ? cfg.customModules : [];
    if (selectedModules.length === 0 && customModules.length === 0) {
      warnings.push("No LoRA target modules are selected; trainable parameters and adapter memory are 0.");
    }

    if (numGpus > 1 && cfg.multiGpuStrategy === "ddp") {
      warnings.push(
        `DDP across ${numGpus} GPUs replicates the model on each GPU and does NOT pool VRAM. Feasibility is evaluated per device (${gpuVramPerDeviceGB} GiB).`
      );
    }

    return {
      valid: errors.length === 0,
      errors,
      warnings,
      invalidFields: Array.from(invalidFields),
      resolved: {
        ...cfg,
        paramsB,
        baseParamsCount: paramsB * 1e9,
        numLayers,
        hiddenDim,
        numAttentionHeads,
        numKvHeads,
        headDim,
        intermediateDim,
        vocabSize,
        maxSeqLen,
        loraRank,
        loraAlpha,
        loraDropout,
        microBatchSize,
        gradAccumSteps,
        numGpus,
        gpuVramPerDeviceGB,
        systemRamGB,
        runtimeOverrideRaw,
        selectedModules,
        customModules
      }
    };
  }

  function resolveOptimizerBytesPerParam(optimizerId, optimizerPrecision, mixedPrecSpec) {
    const opt = OPTIMIZERS[optimizerId] || OPTIMIZERS.adamw_fp32;
    let momentBytes = opt.momentBytesPerParam;

    if (optimizerPrecision === "fp32") {
      momentBytes = optimizerId === "sgd" ? 4 : 8;
    } else if (optimizerPrecision === "16bit") {
      momentBytes = optimizerId === "sgd" ? 2 : 4;
    } else if (optimizerPrecision === "8bit") {
      momentBytes = optimizerId === "sgd" ? 1 : 2 + 4 / 256;
    }

    const masterBytes = opt.supportsMasterCopy && mixedPrecSpec.usesFp32MasterWeights ? 4 : 0;
    return {
      optimizerSpec: opt,
      momentBytesPerParam: momentBytes,
      masterBytesPerParam: masterBytes,
      totalBytesPerParam: momentBytes + masterBytes
    };
  }

  /**
   * Analytical activation & gradient-buffer approximation per GPU.
   * Explicitly distinguishes checkpointed vs non-checkpointed forward saves.
   */
  function estimateActivationsAndBuffers(r, computeBytes, isQLoRA, trainableParams) {
    // Saved activation bytes assuming SDPA / FlashAttention (O(S) attention state, no S^2 score matrix):
    // Per layer intermediate saves: ~ (10 * d_model + 2 * d_ff) * B_micro * S * computeBytes
    const perLayerFullActBytes =
      r.microBatchSize * r.maxSeqLen * (10 * r.hiddenDim + 2 * r.intermediateDim) * computeBytes;

    let activationBytes;
    let activationAssumption;

    if (r.gradientCheckpointing) {
      // Checkpoint only layer boundary inputs across all L layers + 1 active recomputed layer
      const boundarySaves =
        r.numLayers * r.microBatchSize * r.maxSeqLen * r.hiddenDim * computeBytes;
      activationBytes = boundarySaves + perLayerFullActBytes;
      activationAssumption =
        "Analytical approx (Gradient Checkpointing ON + SDPA/FlashAttention): saves L layer-boundary tensors plus 1 active recomputation layer.";
    } else {
      activationBytes = r.numLayers * perLayerFullActBytes;
      activationAssumption =
        "Analytical approx (Checkpointing OFF + SDPA/FlashAttention): saves full intermediate activations across all L layers.";
    }

    // Component 6: Gradient-related memory (unchunked FP32 output logits / cross-entropy buffer + backward grad workspace)
    // In HuggingFace Trainer, logits = [B_micro, S, vocab] in FP32 can dominate memory on large vocab models.
    const logitOrResidualGradBytes =
      r.vocabSize > 0
        ? r.microBatchSize * r.maxSeqLen * r.vocabSize * 4
        : r.microBatchSize * r.maxSeqLen * r.hiddenDim * 4;

    const gradAccumBufferBytes = trainableParams * computeBytes * (r.gradAccumSteps > 1 ? 0.5 : 0);
    const gradientRelatedBytes = logitOrResidualGradBytes + gradAccumBufferBytes;

    // Component 7: Temporary workspace & runtime overhead
    let runtimeOverheadBytes;
    let runtimeNote;
    if (r.runtimeOverrideRaw !== null) {
      runtimeOverheadBytes = r.runtimeOverrideRaw * BYTES_PER_GIB;
      runtimeNote = "User-specified runtime & framework overhead override.";
    } else {
      const cudaContextBytes = 0.75 * BYTES_PER_GIB;
      const layerWeightsApprox = r.baseParamsCount / Math.max(1, r.numLayers);
      // QLoRA dequantizes one layer's weights into compute dtype on the fly
      const dequantScratchBytes = isQLoRA ? layerWeightsApprox * computeBytes : 0;
      const ncclCommBytes = r.numGpus > 1 ? 0.25 * BYTES_PER_GIB : 0;
      runtimeOverheadBytes = cudaContextBytes + dequantScratchBytes + ncclCommBytes;
      runtimeNote = isQLoRA
        ? "Approx: ~0.75 GiB CUDA/PyTorch context + 1-layer QLoRA dequantization buffer" +
          (r.numGpus > 1 ? " + 0.25 GiB NCCL comm buffer." : ".")
        : "Approx: ~0.75 GiB CUDA/PyTorch context & cuBLAS workspace" +
          (r.numGpus > 1 ? " + 0.25 GiB NCCL comm buffer." : ".");
    }

    return {
      activationBytes,
      activationAssumption,
      gradientRelatedBytes,
      logitBufferBytes: logitOrResidualGradBytes,
      runtimeOverheadBytes,
      runtimeNote
    };
  }

  function toTuple(bytes) {
    return {
      bytes,
      mib: bytes / BYTES_PER_MIB,
      gib: bytes / BYTES_PER_GIB
    };
  }

  function estimateTrainingMemory(rawConfig) {
    const validation = validateConfig(rawConfig);
    if (!validation.valid) {
      return {
        valid: false,
        errors: validation.errors,
        warnings: validation.warnings,
        invalidFields: validation.invalidFields,
        resolved: validation.resolved,
        metrics: null
      };
    }

    const r = validation.resolved;
    const mixedPrec = MIXED_PRECISION_MODES[r.mixedPrecision] || MIXED_PRECISION_MODES.bf16_mixed;

    // 1. Base model & QLoRA calculation
    const baseResult = qloraCalc.calculateBaseModelMemory({
      baseParamsCount: r.baseParamsCount,
      basePrecision: r.basePrecision,
      fourBitType: r.fourBitType,
      doubleQuant: r.doubleQuant,
      computeDtype: r.computeDtype,
      hiddenDim: r.hiddenDim,
      vocabSize: r.vocabSize
    });

    // When QLoRA is active, compute dtype governs adapter/compute activations unless FP32 full is chosen
    const effectiveComputeBytes = baseResult.quantProfile.isQLoRA
      ? baseResult.quantProfile.computeBytes
      : mixedPrec.computeBytes;
    const adapterBytesPerParam = baseResult.quantProfile.isQLoRA
      ? baseResult.quantProfile.computeBytes
      : mixedPrec.adapterBytes;
    const gradBytesPerParam = adapterBytesPerParam;

    // 2. LoRA parameter & adapter weights
    const loraResult = loraCalc.calculateLora({
      numLayers: r.numLayers,
      hiddenDim: r.hiddenDim,
      numAttentionHeads: r.numAttentionHeads,
      numKvHeads: r.numKvHeads,
      headDim: r.headDim,
      intermediateDim: r.intermediateDim,
      baseParamsCount: r.baseParamsCount,
      loraRank: r.loraRank,
      loraAlpha: r.loraAlpha,
      loraDropout: r.loraDropout,
      selectedModules: r.selectedModules,
      customModules: r.customModules,
      adapterBytesPerParam
    });

    // 3. LoRA gradients
    const loraGradientBytesRaw = loraResult.trainableParams * gradBytesPerParam;

    // 4. Optimizer states
    const optProfile = resolveOptimizerBytesPerParam(
      r.optimizer,
      r.optimizerPrecision,
      mixedPrec
    );
    const optimizerStateBytesRaw = loraResult.trainableParams * optProfile.totalBytesPerParam;

    // Multi-GPU handling: DDP replicates model/adapter/grad/optim per GPU; FSDP/Sharded divides static states across numGpus
    const shardDivisor = r.multiGpuStrategy === "sharded" ? r.numGpus : 1;

    const baseModelBytes = baseResult.baseModelBytes / shardDivisor;
    const adapterWeightBytes = loraResult.adapterWeightBytes / shardDivisor;
    const loraGradientBytes = loraGradientBytesRaw / shardDivisor;
    const optimizerStateBytes = optimizerStateBytesRaw / shardDivisor;

    // 5, 6, 7. Activations, gradient-related buffers, runtime overhead (per GPU)
    const dyn = estimateActivationsAndBuffers(
      r,
      effectiveComputeBytes,
      baseResult.quantProfile.isQLoRA,
      loraResult.trainableParams / shardDivisor
    );

    const totalPerGpuBytes =
      baseModelBytes +
      adapterWeightBytes +
      loraGradientBytes +
      optimizerStateBytes +
      dyn.activationBytes +
      dyn.gradientRelatedBytes +
      dyn.runtimeOverheadBytes;

    const availablePerGpuBytes = r.gpuVramPerDeviceGB * BYTES_PER_GIB;
    const remainingPerGpuBytes = availablePerGpuBytes - totalPerGpuBytes;
    const utilizationPct = (totalPerGpuBytes / availablePerGpuBytes) * 100;

    // Effective batch sizes
    const perDeviceEffectiveBatch = r.microBatchSize * r.gradAccumSteps;
    const globalEffectiveBatch = perDeviceEffectiveBatch * r.numGpus;

    // Feasibility status
    const warnPct = Number(r.warningThresholdPct || 80);
    const critPct = Number(r.criticalThresholdPct || 100);
    let fitStatus;
    if (utilizationPct > critPct || remainingPerGpuBytes < 0) {
      fitStatus = {
        level: "RED",
        className: "status-red",
        headline: "Exceeds Available GPU VRAM",
        detail: `Estimated per-GPU memory (${(totalPerGpuBytes / BYTES_PER_GIB).toFixed(2)} GiB) exceeds ${r.gpuVramPerDeviceGB} GiB per device.`
      };
    } else if (utilizationPct > warnPct) {
      fitStatus = {
        level: "YELLOW",
        className: "status-yellow",
        headline: "Close to Memory Limit — Tight Headroom",
        detail: `Per-GPU utilization (${utilizationPct.toFixed(1)}%) sits between ${warnPct}% and ${critPct}%. Transient CUDA spikes or long prompts may trigger OOM.`
      };
    } else {
      fitStatus = {
        level: "GREEN",
        className: "status-green",
        headline: "Configuration Fits Comfortably",
        detail: `Per-GPU utilization (${utilizationPct.toFixed(1)}%) leaves ${(remainingPerGpuBytes / BYTES_PER_GIB).toFixed(2)} GiB headroom.`
      };
    }

    return {
      valid: true,
      errors: [],
      warnings: validation.warnings,
      invalidFields: [],
      resolved: r,
      metrics: {
        components: {
          baseModel: toTuple(baseModelBytes),
          adapterWeights: toTuple(adapterWeightBytes),
          loraGradients: toTuple(loraGradientBytes),
          optimizerStates: toTuple(optimizerStateBytes),
          activations: toTuple(dyn.activationBytes),
          gradientRelated: toTuple(dyn.gradientRelatedBytes),
          runtimeOverhead: toTuple(dyn.runtimeOverheadBytes)
        },
        totals: {
          perGpuUsed: toTuple(totalPerGpuBytes),
          availablePerGpu: toTuple(availablePerGpuBytes),
          remainingPerGpu: toTuple(remainingPerGpuBytes),
          utilizationPct,
          clusterTotalVramGiB: r.gpuVramPerDeviceGB * r.numGpus,
          shardedModel: r.multiGpuStrategy === "sharded"
        },
        batch: {
          microBatchSize: r.microBatchSize,
          gradAccumSteps: r.gradAccumSteps,
          perDeviceEffectiveBatch,
          globalEffectiveBatch
        },
        lora: loraResult,
        quantization: baseResult,
        optimizer: optProfile,
        mixedPrecision: mixedPrec,
        assumptions: {
          activation: dyn.activationAssumption,
          runtime: dyn.runtimeNote,
          logitBufferMiB: dyn.logitBufferBytes / BYTES_PER_MIB
        },
        fitStatus
      }
    };
  }

  return {
    BYTES_PER_MIB,
    BYTES_PER_GIB,
    MODEL_PRESETS,
    GPU_PRESETS,
    OPTIMIZERS,
    MIXED_PRECISION_MODES,
    DEFAULT_CONFIG,
    EXAMPLE_CONFIGS,
    validateConfig,
    estimateTrainingMemory
  };
});
