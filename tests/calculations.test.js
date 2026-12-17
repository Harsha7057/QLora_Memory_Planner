const test = require("node:test");
const assert = require("node:assert/strict");

const loraCalc = require("../scripts/lora-calculator.js");
const qloraCalc = require("../scripts/qlora-calculator.js");
const memEngine = require("../scripts/memory-engine.js");
const tpEngine = require("../scripts/throughput-engine.js");
const recEngine = require("../scripts/recommendations.js");

test("Base model memory across FP32, FP16, BF16, INT8, INT4", () => {
  const N = 8e9;
  const fp32 = qloraCalc.calculateBaseModelMemory({ baseParamsCount: N, basePrecision: "FP32" });
  const fp16 = qloraCalc.calculateBaseModelMemory({ baseParamsCount: N, basePrecision: "FP16" });
  const bf16 = qloraCalc.calculateBaseModelMemory({ baseParamsCount: N, basePrecision: "BF16" });
  const int8 = qloraCalc.calculateBaseModelMemory({ baseParamsCount: N, basePrecision: "INT8", hiddenDim: 4096 });

  assert.equal(fp32.baseModelBytes, 32e9);
  assert.equal(fp16.baseModelBytes, 16e9);
  assert.equal(bf16.baseModelBytes, 16e9);
  assert.ok(int8.baseModelBytes > 8e9, "INT8 includes scale metadata above naive 1.0 B/param");
});

test("QLoRA quantization overhead: Single Quant vs Double Quant", () => {
  const N = 8.03e9;
  const single = qloraCalc.calculateBaseModelMemory({
    baseParamsCount: N,
    basePrecision: "INT4",
    fourBitType: "NF4",
    doubleQuant: false,
    computeDtype: "BF16"
  });
  const dbl = qloraCalc.calculateBaseModelMemory({
    baseParamsCount: N,
    basePrecision: "INT4",
    fourBitType: "NF4",
    doubleQuant: true,
    computeDtype: "BF16"
  });

  // Naive 4-bit = 0.5 B/param; Single quant = 0.5 + 4/64 = 0.5625 B/param
  assert.equal(single.quantProfile.effectiveBytesPerParam, 0.5625);
  assert.ok(single.baseModelBytes > N * 0.5);

  // Double quant = 0.5 + 1/64 + 4/16384 = 0.515869140625 B/param
  assert.ok(Math.abs(dbl.quantProfile.effectiveBytesPerParam - 0.515869140625) < 1e-12);
  assert.ok(dbl.baseModelBytes < single.baseModelBytes);
  assert.ok(dbl.baseModelBytes > N * 0.5);
});

test("Architecture-aware LoRA parameters: GQA k/v projections, Gemma head_dim=256, custom modules, alpha independence", () => {
  // Llama-3.1 8B: d=4096, q_out=4096, kv_out=1024, ff=14336, L=32, r=16
  // Per layer q/o: 16*(4096+4096) = 131,072 each
  // Per layer k/v: 16*(4096+1024) = 81,920 each
  // Per layer gate/up/down: 16*(4096+14336) = 294,912 each
  // Total per layer = 2*131072 + 2*81920 + 3*294912 = 1,310,720
  // Across 32 layers = 41,943,040 trainable params!
  const resA = loraCalc.calculateLora({
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    intermediateDim: 14336,
    baseParamsCount: 8.03e9,
    loraRank: 16,
    loraAlpha: 32,
    selectedModules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
  });
  assert.equal(resA.trainableParams, 41943040);

  // Changing alpha from 32 to 64 changes scalingFactor (2 -> 4) but NOT trainableParams
  const resAlpha = loraCalc.calculateLora({
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    intermediateDim: 14336,
    baseParamsCount: 8.03e9,
    loraRank: 16,
    loraAlpha: 64,
    selectedModules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
  });
  assert.equal(resAlpha.trainableParams, resA.trainableParams);
  assert.equal(resAlpha.scalingFactor, 4);

  // Custom module adds exact r * (d_in + d_out) * instances
  const resCustom = loraCalc.calculateLora({
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    intermediateDim: 14336,
    baseParamsCount: 8.03e9,
    loraRank: 16,
    loraAlpha: 32,
    selectedModules: [],
    customModules: [{ name: "lm_head", dIn: 4096, dOut: 128256, instances: 1 }]
  });
  assert.equal(resCustom.trainableParams, 16 * (4096 + 128256));
});

test("Optimizers, gradient checkpointing, sequence length, micro-batch & grad accumulation", () => {
  const base = { ...memEngine.DEFAULT_CONFIG };

  const adamFp32 = memEngine.estimateTrainingMemory({ ...base, optimizer: "adamw_fp32" });
  const adam8bit = memEngine.estimateTrainingMemory({ ...base, optimizer: "adamw_8bit" });
  const sgd = memEngine.estimateTrainingMemory({ ...base, optimizer: "sgd" });

  assert.ok(adamFp32.metrics.components.optimizerStates.bytes > adam8bit.metrics.components.optimizerStates.bytes);
  assert.ok(adam8bit.metrics.components.optimizerStates.bytes < sgd.metrics.components.optimizerStates.bytes || adamFp32.metrics.components.optimizerStates.bytes > sgd.metrics.components.optimizerStates.bytes);

  // Gradient checkpointing ON vs OFF dramatically reduces activation memory
  const ckptOn = memEngine.estimateTrainingMemory({ ...base, gradientCheckpointing: true });
  const ckptOff = memEngine.estimateTrainingMemory({ ...base, gradientCheckpointing: false });
  assert.ok(ckptOff.metrics.components.activations.bytes > ckptOn.metrics.components.activations.bytes * 5);

  // Sequence length & micro-batch scaling
  const seq2k = memEngine.estimateTrainingMemory({ ...base, maxSeqLen: 2048, microBatchSize: 1 });
  const seq4k = memEngine.estimateTrainingMemory({ ...base, maxSeqLen: 4096, microBatchSize: 1 });
  assert.equal(seq4k.metrics.components.activations.bytes, seq2k.metrics.components.activations.bytes * 2);

  const mb2 = memEngine.estimateTrainingMemory({ ...base, maxSeqLen: 2048, microBatchSize: 2 });
  assert.equal(mb2.metrics.components.activations.bytes, seq2k.metrics.components.activations.bytes * 2);

  // Gradient accumulation increases effective batch without changing activation memory
  const ga1 = memEngine.estimateTrainingMemory({ ...base, microBatchSize: 2, gradAccumSteps: 1 });
  const ga16 = memEngine.estimateTrainingMemory({ ...base, microBatchSize: 2, gradAccumSteps: 16 });
  assert.equal(ga16.metrics.components.activations.bytes, ga1.metrics.components.activations.bytes);
  assert.equal(ga16.metrics.batch.perDeviceEffectiveBatch, 32);
});

test("Single-GPU vs Multi-GPU DDP (no VRAM pooling) vs FSDP Sharded", () => {
  const single = memEngine.estimateTrainingMemory({
    ...memEngine.DEFAULT_CONFIG,
    numGpus: 1,
    gpuVramPerDeviceGB: 24,
    multiGpuStrategy: "ddp"
  });
  const ddp4 = memEngine.estimateTrainingMemory({
    ...memEngine.DEFAULT_CONFIG,
    numGpus: 4,
    gpuVramPerDeviceGB: 24,
    multiGpuStrategy: "ddp"
  });
  const fsdp4 = memEngine.estimateTrainingMemory({
    ...memEngine.DEFAULT_CONFIG,
    numGpus: 4,
    gpuVramPerDeviceGB: 24,
    multiGpuStrategy: "sharded"
  });

  // DDP does NOT shard base model across GPUs
  assert.equal(ddp4.metrics.components.baseModel.bytes, single.metrics.components.baseModel.bytes);
  assert.equal(ddp4.metrics.batch.globalEffectiveBatch, single.metrics.batch.globalEffectiveBatch * 4);
  assert.ok(ddp4.warnings.some((w) => w.includes("does NOT pool VRAM")));

  // FSDP shards base model across 4 GPUs
  assert.equal(fsdp4.metrics.components.baseModel.bytes, single.metrics.components.baseModel.bytes / 4);
});

test("Throughput engine calculates steps & tokens accurately and never fabricates tok/s", () => {
  const noBench = tpEngine.calculateThroughput({
    datasetSize: 10000,
    epochs: 3,
    effectiveBatchSize: 16,
    avgTokensPerExample: 512,
    tokensPerSec: ""
  });
  assert.equal(noBench.valid, true);
  assert.equal(noBench.metrics.totalTrainingExamples, 30000);
  assert.equal(noBench.metrics.totalTrainingTokens, 15360000);
  assert.equal(noBench.metrics.stepsPerEpoch, 625);
  assert.equal(noBench.metrics.totalOptimizerSteps, 1875);
  assert.equal(noBench.metrics.hasBenchmark, false);
  assert.equal(noBench.metrics.estimatedSeconds, null);

  const withBench = tpEngine.calculateThroughput({
    datasetSize: 10000,
    epochs: 3,
    effectiveBatchSize: 16,
    avgTokensPerExample: 512,
    tokensPerSec: 2000
  });
  assert.equal(withBench.metrics.hasBenchmark, true);
  assert.equal(withBench.metrics.estimatedSeconds, 7680); // 2h 8m 0s
  assert.equal(withBench.metrics.estimatedDurationFormatted, "2h 8m 0s");
});

test("Recommendations engine flags OOM causes accurately", () => {
  const oom = memEngine.estimateTrainingMemory(memEngine.EXAMPLE_CONFIGS.oom_t4_7b);
  assert.equal(oom.metrics.fitStatus.level, "RED");
  const recs = recEngine.generateRecommendations(oom);
  assert.ok(recs.some((r) => r.title.includes("QLoRA 4-bit")));
  assert.ok(recs.some((r) => r.title.includes("Gradient Checkpointing")));
});

test("Validation rejects invalid inputs", () => {
  const badVram = memEngine.estimateTrainingMemory({ ...memEngine.DEFAULT_CONFIG, gpuVramPerDeviceGB: 0 });
  assert.equal(badVram.valid, false);
  assert.ok(badVram.invalidFields.includes("gpuVramPerDeviceGB"));

  const badKv = memEngine.estimateTrainingMemory({
    ...memEngine.DEFAULT_CONFIG,
    numAttentionHeads: 8,
    numKvHeads: 16
  });
  assert.equal(badKv.valid, false);
  assert.ok(badKv.invalidFields.includes("numKvHeads"));
});
