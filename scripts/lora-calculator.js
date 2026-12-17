/**
 * LoRA / QLoRA Fine-Tuning Planner — LoRA Parameter & Adapter Calculator
 * Computes architecture-aware trainable parameters across standard & custom target modules.
 * Zero DOM dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.QLoraPlanner = root.QLoraPlanner || {};
    root.QLoraPlanner.lora = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const STANDARD_TARGET_MODULES = [
    { id: "q_proj", label: "Query (q_proj)", group: "attention" },
    { id: "k_proj", label: "Key (k_proj)", group: "attention" },
    { id: "v_proj", label: "Value (v_proj)", group: "attention" },
    { id: "o_proj", label: "Output (o_proj)", group: "attention" },
    { id: "gate_proj", label: "MLP Gate (gate_proj)", group: "mlp" },
    { id: "up_proj", label: "MLP Up (up_proj)", group: "mlp" },
    { id: "down_proj", label: "MLP Down (down_proj)", group: "mlp" }
  ];

  /**
   * Derives true input/output dimensions for each standard transformer projection,
   * accounting for GQA/MQA (k_proj/v_proj use numKvHeads * headDim) and explicit headDim.
   */
  function getStandardModuleDimensions(arch) {
    const hiddenDim = Number(arch.hiddenDim);
    const numAttentionHeads = Number(arch.numAttentionHeads);
    const numKvHeads = Number(arch.numKvHeads || arch.numAttentionHeads);
    const headDim = Number(arch.headDim || hiddenDim / numAttentionHeads);
    const intermediateDim = Number(arch.intermediateDim || Math.round(hiddenDim * 3.5));

    const qOutDim = numAttentionHeads * headDim;
    const kvOutDim = numKvHeads * headDim;

    return {
      q_proj: { dIn: hiddenDim, dOut: qOutDim },
      k_proj: { dIn: hiddenDim, dOut: kvOutDim },
      v_proj: { dIn: hiddenDim, dOut: kvOutDim },
      o_proj: { dIn: qOutDim, dOut: hiddenDim },
      gate_proj: { dIn: hiddenDim, dOut: intermediateDim },
      up_proj: { dIn: hiddenDim, dOut: intermediateDim },
      down_proj: { dIn: intermediateDim, dOut: hiddenDim }
    };
  }

  /**
   * LoRA parameter count for one linear layer W (d_in -> d_out) of rank r:
   *   A: r x d_in, B: d_out x r  =>  r * (d_in + d_out)
   * Note: loraAlpha affects forward scaling (alpha / r), NOT parameter count.
   */
  function computeLinearLayerLoraParams(rank, dIn, dOut) {
    return rank * (dIn + dOut);
  }

  /**
   * Calculates total trainable LoRA parameters, layer/module breakdown, and adapter weight bytes.
   */
  function calculateLora(params) {
    const {
      numLayers,
      hiddenDim,
      numAttentionHeads,
      numKvHeads,
      headDim,
      intermediateDim,
      baseParamsCount,
      loraRank,
      loraAlpha,
      loraDropout = 0,
      selectedModules = [],
      customModules = [],
      adapterBytesPerParam = 2
    } = params;

    const dims = getStandardModuleDimensions({
      hiddenDim,
      numAttentionHeads,
      numKvHeads,
      headDim,
      intermediateDim
    });

    const moduleBreakdown = [];
    let trainableParams = 0;
    let totalAdaptedInstances = 0;

    STANDARD_TARGET_MODULES.forEach((mod) => {
      if (!selectedModules.includes(mod.id)) return;
      const { dIn, dOut } = dims[mod.id];
      const paramsPerLayer = computeLinearLayerLoraParams(loraRank, dIn, dOut);
      const totalParams = paramsPerLayer * numLayers;

      trainableParams += totalParams;
      totalAdaptedInstances += numLayers;

      moduleBreakdown.push({
        id: mod.id,
        label: mod.label,
        dIn,
        dOut,
        instances: numLayers,
        paramsPerInstance: paramsPerLayer,
        totalParams
      });
    });

    customModules.forEach((cm, idx) => {
      const dIn = Number(cm.dIn);
      const dOut = Number(cm.dOut);
      const instances = Number(cm.instances || numLayers);
      if (dIn > 0 && dOut > 0 && instances > 0) {
        const paramsPerInstance = computeLinearLayerLoraParams(loraRank, dIn, dOut);
        const totalParams = paramsPerInstance * instances;
        trainableParams += totalParams;
        totalAdaptedInstances += instances;

        moduleBreakdown.push({
          id: `custom_${idx}`,
          label: cm.name || `Custom Module ${idx + 1}`,
          dIn,
          dOut,
          instances,
          paramsPerInstance,
          totalParams
        });
      }
    });

    const trainablePct = baseParamsCount > 0 ? (trainableParams / baseParamsCount) * 100 : 0;
    const scalingFactor = loraRank > 0 ? loraAlpha / loraRank : 0;
    const adapterWeightBytes = trainableParams * adapterBytesPerParam;

    return {
      trainableParams,
      trainablePct,
      activeTargetModuleTypes: moduleBreakdown.length,
      totalAdaptedInstances,
      scalingFactor,
      loraAlpha,
      loraDropout,
      adapterBytesPerParam,
      adapterWeightBytes,
      moduleBreakdown,
      dimensionsUsed: dims
    };
  }

  return {
    STANDARD_TARGET_MODULES,
    getStandardModuleDimensions,
    computeLinearLayerLoraParams,
    calculateLora
  };
});
