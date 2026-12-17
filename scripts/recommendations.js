/**
 * LoRA / QLoRA Fine-Tuning Planner — Contextual Optimization Recommendations
 * Generates actionable, technically justified recommendations based on actual memory breakdown.
 * Zero DOM dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.QLoraPlanner = root.QLoraPlanner || {};
    root.QLoraPlanner.recommendations = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function generateRecommendations(estimateResult) {
    if (!estimateResult || !estimateResult.valid || !estimateResult.metrics) {
      return [];
    }

    const r = estimateResult.resolved;
    const m = estimateResult.metrics;
    const c = m.components;
    const availGiB = m.totals.availablePerGpu.gib;
    const usedGiB = m.totals.perGpuUsed.gib;
    const util = m.totals.utilizationPct;
    const isOver = m.fitStatus.level === "RED";
    const isTight = m.fitStatus.level === "YELLOW";

    const recs = [];

    // 1. Base model precision vs QLoRA
    if ((isOver || isTight) && !m.quantization.quantProfile.isQLoRA) {
      const potentialSavingsGiB = c.baseModel.gib - (r.baseParamsCount * 0.5159) / (1024 ** 3);
      if (potentialSavingsGiB > 0.5) {
        recs.push({
          severity: isOver ? "high" : "med",
          title: "Switch Base Model to QLoRA 4-bit (NF4 + Double Quantization)",
          body: `Base weights currently consume ${c.baseModel.gib.toFixed(2)} GiB (${((c.baseModel.gib / usedGiB) * 100).toFixed(
            0
          )}% of total). Switching to 4-bit NF4 with double quantization reduces base weights to ~${(
            (r.baseParamsCount * 0.5159) /
            (1024 ** 3)
          ).toFixed(2)} GiB (saving ~${potentialSavingsGiB.toFixed(2)} GiB).`
        });
      }
    } else if ((isOver || isTight) && m.quantization.quantProfile.isQLoRA && !r.doubleQuant) {
      recs.push({
        severity: "med",
        title: "Enable Double Quantization",
        body: `Enabling double quantization reduces 4-bit scale metadata from 0.50 bits/param to ~0.127 bits/param, trimming ~${(
          (r.baseParamsCount * (0.0625 - 0.015869)) /
          (1024 ** 3)
        ).toFixed(2)} GiB from base weights.`
      });
    }

    // 2. Activation memory & gradient checkpointing
    if ((isOver || isTight) && !r.gradientCheckpointing && c.activations.gib > 1.0) {
      recs.push({
        severity: isOver ? "high" : "med",
        title: "Enable Gradient Checkpointing",
        body: `Estimated activation memory is ${c.activations.gib.toFixed(2)} GiB. Enabling gradient checkpointing trades ~20–30% extra backward compute to save only layer boundaries plus 1 active layer.`
      });
    }

    // 3. Micro-batch size & Sequence length (clarifying grad accumulation distinction!)
    if ((isOver || isTight) && (c.activations.gib + c.gradientRelated.gib > 0.25 * availGiB || isOver)) {
      if (r.microBatchSize > 1) {
        recs.push({
          severity: isOver ? "high" : "med",
          title: "Reduce Micro-Batch Size (and Compensate with Gradient Accumulation)",
          body: `Activations + logit buffers currently take ${(c.activations.gib + c.gradientRelated.gib).toFixed(
            2
          )} GiB at micro-batch=${r.microBatchSize}. Halving micro-batch size while doubling gradient accumulation steps preserves effective batch size (${m.batch.globalEffectiveBatch}) while halving activation memory. Note: increasing gradient accumulation alone without lowering micro-batch size does NOT reduce VRAM.`
        });
      }
      if (r.maxSeqLen > 1024) {
        recs.push({
          severity: isOver ? "high" : "med",
          title: "Lower Maximum Sequence Length",
          body: `Activation and logit buffers scale linearly (or quadratically without FlashAttention) with sequence length (currently ${r.maxSeqLen} tokens). Trimming max_seq_len directly lowers activation pressure.`
        });
      }
    }

    // 4. Optimizer memory
    const optimShare = usedGiB > 0 ? c.optimizerStates.gib / usedGiB : 0;
    if ((isOver || isTight) && (r.optimizer === "adamw_fp32" || optimShare > 0.1)) {
      recs.push({
        severity: "med",
        title: "Use 8-bit AdamW or Paged AdamW 8-bit",
        body: `Optimizer states currently occupy ${c.optimizerStates.gib.toFixed(2)} GiB (${(optimShare * 100).toFixed(
          1
        )}% of total). Moving from FP32 AdamW to 8-bit / Paged 8-bit AdamW cuts optimizer state bytes by ~75%.`
      });
    }

    // 5. Adapter rank if adapter + grad + optim combined are substantial
    const adapterFootprintGiB = c.adapterWeights.gib + c.loraGradients.gib + c.optimizerStates.gib;
    if ((isOver || isTight) && adapterFootprintGiB > 1.0 && r.loraRank > 8) {
      recs.push({
        severity: "med",
        title: "Reduce LoRA Rank (r)",
        body: `Trainable adapter weights, gradients, and optimizer states total ${adapterFootprintGiB.toFixed(
          2
        )} GiB at rank r=${r.loraRank}. Lowering rank (e.g., to 8 or 16) scales adapter, gradient, and optimizer memory proportionally.`
      });
    }

    // 6. Multi-GPU sharding note if over budget on DDP with >1 GPUs
    if (isOver && r.numGpus > 1 && r.multiGpuStrategy === "ddp") {
      recs.push({
        severity: "high",
        title: "Switch Multi-GPU Strategy from DDP to FSDP / ZeRO-3",
        body: `With ${r.numGpus} GPUs in DDP mode, each GPU holds a full ${c.baseModel.gib.toFixed(
          2
        )} GiB model replica. Using FSDP or DeepSpeed ZeRO-3 shards base weights, gradients, and optimizer states across the ${m.totals.clusterTotalVramGiB} GiB cluster.`
      });
    }

    // 7. Large vocab logit buffer advisory
    if (r.vocabSize >= 100000 && m.assumptions.logitBufferMiB > 700) {
      recs.push({
        severity: "info",
        title: "Use Chunked / Fused Cross-Entropy Loss for Large Vocabularies",
        body: `With vocab_size=${r.vocabSize.toLocaleString("en-US")}, materializing full FP32 logits allocates ~${(
          m.assumptions.logitBufferMiB / 1024
        ).toFixed(2)} GiB per micro-batch. Tools like Liger Kernel or Unsloth chunked cross-entropy avoid this spike.`
      });
    }

    // 8. Paged optimizer System RAM check
    if (m.optimizer.optimizerSpec.pagedToHost && r.systemRamGB < usedGiB) {
      recs.push({
        severity: "med",
        title: "Verify Host System RAM for Paged Optimizer",
        body: `Paged AdamW spills optimizer pages to System RAM during memory spikes; ensure host RAM (${r.systemRamGB} GB) has ample headroom alongside dataset loaders.`
      });
    }

    // 9. Comfortable fit note
    if (recs.length === 0 && util <= 75) {
      recs.push({
        severity: "info",
        title: "Healthy Headroom Available",
        body: `Estimated per-GPU utilization is ${util.toFixed(
          1
        )}%, leaving ${(m.totals.remainingPerGpu.gib).toFixed(
          2
        )} GiB free. You have room to test higher micro-batch size for better GPU occupancy or enable FlashAttention-2 / sequence packing.`
      });
    }

    return recs;
  }

  return {
    generateRecommendations
  };
});
