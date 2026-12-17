/**
 * LoRA / QLoRA Fine-Tuning Planner — Throughput & Training Duration Engine
 * Calculates steps, tokens, and estimated duration strictly from user-provided benchmarks.
 * Never fabricates hardware tokens/sec figures. Zero DOM dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.QLoraPlanner = root.QLoraPlanner || {};
    root.QLoraPlanner.throughput = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function formatDuration(totalSeconds) {
    if (!Number.isFinite(totalSeconds) || totalSeconds < 0) return "—";
    if (totalSeconds < 60) return `${totalSeconds.toFixed(1)}s`;
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const seconds = Math.round(totalSeconds % 60);
    if (hours >= 24) {
      const days = Math.floor(hours / 24);
      const remHours = hours % 24;
      return `${days}d ${remHours}h ${minutes}m`;
    }
    return hours > 0 ? `${hours}h ${minutes}m ${seconds}s` : `${minutes}m ${seconds}s`;
  }

  function calculateThroughput(params) {
    const datasetSize = Number(params.datasetSize);
    const epochs = Number(params.epochs);
    const effectiveBatchSize = Number(params.effectiveBatchSize);
    const avgTokensRaw =
      params.avgTokensPerExample === "" ||
      params.avgTokensPerExample === null ||
      params.avgTokensPerExample === undefined
        ? null
        : Number(params.avgTokensPerExample);
    const tokensPerSecRaw =
      params.tokensPerSec === "" ||
      params.tokensPerSec === null ||
      params.tokensPerSec === undefined
        ? null
        : Number(params.tokensPerSec);

    const errors = [];
    if (!Number.isInteger(datasetSize) || datasetSize < 1) {
      errors.push("Dataset size must be a positive integer (>= 1 example).");
    }
    if (!Number.isFinite(epochs) || epochs <= 0) {
      errors.push("Number of epochs must be greater than 0.");
    }
    if (!Number.isInteger(effectiveBatchSize) || effectiveBatchSize < 1) {
      errors.push("Effective batch size must be a positive integer (>= 1).");
    }
    if (avgTokensRaw !== null && (!Number.isFinite(avgTokensRaw) || avgTokensRaw <= 0)) {
      errors.push("Average tokens per example must be empty or greater than 0.");
    }
    if (tokensPerSecRaw !== null && (!Number.isFinite(tokensPerSecRaw) || tokensPerSecRaw <= 0)) {
      errors.push("Benchmark tokens/sec must be empty or greater than 0.");
    }

    if (errors.length > 0) {
      return { valid: false, errors, metrics: null };
    }

    const totalTrainingExamples = datasetSize * epochs;
    const stepsPerEpoch = Math.ceil(datasetSize / effectiveBatchSize);
    const totalOptimizerSteps = Math.ceil(stepsPerEpoch * epochs);

    const hasTokenEstimate = avgTokensRaw !== null;
    const totalTrainingTokens = hasTokenEstimate ? totalTrainingExamples * avgTokensRaw : null;

    const hasBenchmark = tokensPerSecRaw !== null && hasTokenEstimate;
    const estimatedSeconds = hasBenchmark ? totalTrainingTokens / tokensPerSecRaw : null;

    return {
      valid: true,
      errors: [],
      metrics: {
        totalTrainingExamples,
        stepsPerEpoch,
        totalOptimizerSteps,
        hasTokenEstimate,
        totalTrainingTokens,
        hasBenchmark,
        tokensPerSec: tokensPerSecRaw,
        estimatedSeconds,
        estimatedDurationFormatted: hasBenchmark ? formatDuration(estimatedSeconds) : null
      }
    };
  }

  return {
    formatDuration,
    calculateThroughput
  };
});
