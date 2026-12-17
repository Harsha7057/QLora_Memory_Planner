/**
 * LoRA / QLoRA Fine-Tuning Planner — Base Weight & QLoRA Quantization Calculator
 * Models FP32, FP16, BF16, INT8 (LLM.int8), and QLoRA 4-bit (NF4 / FP4) with
 * realistic bitsandbytes block-scale and double-quantization metadata overhead.
 * Zero DOM dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.QLoraPlanner = root.QLoraPlanner || {};
    root.QLoraPlanner.qlora = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // bitsandbytes default block parameters (Dettmers et al., 2023)
  const BNB_BLOCK_SIZE_1 = 64; // 64 weights share 1 FP32 absmax constant
  const BNB_BLOCK_SIZE_2 = 256; // 256 absmax constants share 1 FP32 second-level scale

  const BASE_PRECISIONS = {
    FP32: {
      id: "FP32",
      label: "FP32 (32-bit float)",
      payloadBytesPerParam: 4,
      isQuantized4Bit: false,
      description: "Full 32-bit floating-point base weights (4.0000 B/param)."
    },
    FP16: {
      id: "FP16",
      label: "FP16 (16-bit half)",
      payloadBytesPerParam: 2,
      isQuantized4Bit: false,
      description: "Standard 16-bit IEEE half precision (2.0000 B/param)."
    },
    BF16: {
      id: "BF16",
      label: "BF16 (bfloat16)",
      payloadBytesPerParam: 2,
      isQuantized4Bit: false,
      description: "16-bit brain float with FP32 dynamic range (2.0000 B/param)."
    },
    INT8: {
      id: "INT8",
      label: "INT8 (8-bit LLM.int8)",
      payloadBytesPerParam: 1,
      isQuantized4Bit: false,
      description: "8-bit integer storage (1.0 B/param) plus row-wise FP16 scale metadata."
    },
    INT4: {
      id: "INT4",
      label: "INT4 / QLoRA (4-bit)",
      payloadBytesPerParam: 0.5,
      isQuantized4Bit: true,
      description: "4-bit packed weights (0.5 B/param) plus blockwise absmax metadata (NF4 or FP4)."
    }
  };

  const FOUR_BIT_TYPES = {
    NF4: {
      id: "NF4",
      label: "NF4 (NormalFloat4)",
      description:
        "Information-theoretically optimal 4-bit quantile bins for zero-mean normal weight distributions (recommended for QLoRA)."
    },
    FP4: {
      id: "FP4",
      label: "FP4 (4-bit Float)",
      description:
        "Standard 4-bit floating-point representation; identical memory footprint to NF4 with different quantization bin spacing."
    }
  };

  const COMPUTE_DTYPES = {
    BF16: { id: "BF16", label: "BF16 (bfloat16)", bytes: 2 },
    FP16: { id: "FP16", label: "FP16 (float16)", bytes: 2 },
    FP32: { id: "FP32", label: "FP32 (float32)", bytes: 4 }
  };

  /**
   * Computes exact effective bytes per parameter including quantization metadata.
   */
  function getQuantizationProfile(options) {
    const {
      basePrecision = "INT4",
      fourBitType = "NF4",
      doubleQuant = true,
      computeDtype = "BF16",
      hiddenDim = 4096
    } = options;

    const prec = BASE_PRECISIONS[basePrecision] || BASE_PRECISIONS.BF16;
    const comp = COMPUTE_DTYPES[computeDtype] || COMPUTE_DTYPES.BF16;

    if (prec.id === "FP32" || prec.id === "FP16" || prec.id === "BF16") {
      return {
        precisionId: prec.id,
        isQLoRA: false,
        fourBitType: null,
        doubleQuant: false,
        computeDtype: comp.id,
        computeBytes: comp.bytes,
        payloadBytesPerParam: prec.payloadBytesPerParam,
        metadataBytesPerParam: 0,
        effectiveBytesPerParam: prec.payloadBytesPerParam,
        effectiveBitsPerParam: prec.payloadBytesPerParam * 8,
        overheadPctOverNaive: 0,
        explanation: prec.description
      };
    }

    if (prec.id === "INT8") {
      // Row-wise FP16 scale factor per output row (~2 bytes per hiddenDim weights) + minor outlier index overhead
      const rowScaleOverhead = hiddenDim > 0 ? 2 / hiddenDim : 0.0005;
      const metadataBytesPerParam = Math.max(rowScaleOverhead, 0.004);
      const effectiveBytesPerParam = 1 + metadataBytesPerParam;
      return {
        precisionId: "INT8",
        isQLoRA: false,
        fourBitType: null,
        doubleQuant: false,
        computeDtype: comp.id,
        computeBytes: comp.bytes,
        payloadBytesPerParam: 1,
        metadataBytesPerParam,
        effectiveBytesPerParam,
        effectiveBitsPerParam: effectiveBytesPerParam * 8,
        overheadPctOverNaive: metadataBytesPerParam * 100,
        explanation: `INT8 payload (1.0000 B/param) + row-wise FP16 scale & state metadata (~${metadataBytesPerParam.toFixed(
          4
        )} B/param) = ${effectiveBytesPerParam.toFixed(4)} B/param.`
      };
    }

    // 4-bit QLoRA (NF4 or FP4) with bitsandbytes blocksize=64
    const payloadBytesPerParam = 0.5;
    let metadataBytesPerParam;
    let explanation;

    if (doubleQuant) {
      // Level 1: 64 weights share 1 FP8 quantized absmax (1 byte / 64 = 0.015625 B/param)
      // Level 2: 256 quantized absmax values share 1 FP32 scale (4 bytes / (64 * 256) = 0.000244140625 B/param)
      const level1Bytes = 1 / BNB_BLOCK_SIZE_1;
      const level2Bytes = 4 / (BNB_BLOCK_SIZE_1 * BNB_BLOCK_SIZE_2);
      metadataBytesPerParam = level1Bytes + level2Bytes; // 0.015869140625 B/param (~0.127 bits/param)
      explanation = `${fourBitType} 4-bit weights (0.5000 B/param) + Double Quantization (FP8 absmax/64 + FP32 scale/16,384 = ${metadataBytesPerParam.toFixed(
        6
      )} B/param) => ${(payloadBytesPerParam + metadataBytesPerParam).toFixed(4)} B/param (~4.127 bits/param).`;
    } else {
      // Standard single quantization: 64 weights share 1 FP32 absmax (4 bytes / 64 = 0.0625 B/param = 0.5 bits/param)
      metadataBytesPerParam = 4 / BNB_BLOCK_SIZE_1;
      explanation = `${fourBitType} 4-bit weights (0.5000 B/param) + FP32 absmax per 64 weights (${metadataBytesPerParam.toFixed(
        4
      )} B/param) => ${(payloadBytesPerParam + metadataBytesPerParam).toFixed(4)} B/param (4.500 bits/param, +12.5% metadata).`;
    }

    const effectiveBytesPerParam = payloadBytesPerParam + metadataBytesPerParam;
    return {
      precisionId: "INT4",
      isQLoRA: true,
      fourBitType,
      doubleQuant,
      computeDtype: comp.id,
      computeBytes: comp.bytes,
      payloadBytesPerParam,
      metadataBytesPerParam,
      effectiveBytesPerParam,
      effectiveBitsPerParam: effectiveBytesPerParam * 8,
      overheadPctOverNaive: (metadataBytesPerParam / payloadBytesPerParam) * 100,
      explanation
    };
  }

  /**
   * Computes base model memory bytes and estimates unquantized embedding/lm_head delta note.
   */
  function calculateBaseModelMemory(params) {
    const {
      baseParamsCount,
      basePrecision,
      fourBitType,
      doubleQuant,
      computeDtype,
      hiddenDim,
      vocabSize
    } = params;

    const quantProfile = getQuantizationProfile({
      basePrecision,
      fourBitType,
      doubleQuant,
      computeDtype,
      hiddenDim
    });

    const payloadBytes = baseParamsCount * quantProfile.payloadBytesPerParam;
    const metadataBytes = baseParamsCount * quantProfile.metadataBytesPerParam;
    const baseModelBytes = baseParamsCount * quantProfile.effectiveBytesPerParam;

    // Informational note: in bitsandbytes QLoRA, embed_tokens + lm_head remain in compute dtype (e.g. BF16)
    let embeddingUnquantizedNoteBytes = 0;
    if (quantProfile.isQLoRA && vocabSize > 0 && hiddenDim > 0) {
      const embedParams = 2 * vocabSize * hiddenDim; // input embeddings + output lm_head (untied worst-case)
      const deltaPerParam = Math.max(0, quantProfile.computeBytes - quantProfile.effectiveBytesPerParam);
      embeddingUnquantizedNoteBytes = embedParams * deltaPerParam;
    }

    return {
      baseParamsCount,
      payloadBytes,
      metadataBytes,
      baseModelBytes,
      embeddingUnquantizedNoteBytes,
      quantProfile
    };
  }

  return {
    BNB_BLOCK_SIZE_1,
    BNB_BLOCK_SIZE_2,
    BASE_PRECISIONS,
    FOUR_BIT_TYPES,
    COMPUTE_DTYPES,
    getQuantizationProfile,
    calculateBaseModelMemory
  };
});
