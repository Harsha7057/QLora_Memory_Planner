# LoRA / QLoRA Fine-Tuning Planner

An independent, browser-native ML engineering utility for estimating GPU memory footprints, quantization overhead, multi-GPU feasibility, and training throughput for **LoRA** and **QLoRA** fine-tuning runs.

> **Tool 02 of the OpenMadurAI ML Engineering Toolkit** — built as a standalone repository ready for GitHub Pages deployment.

---

## Features

- **Base Model & Architecture Presets**: Editable presets for Llama-3.1 (8B, 70B), Mistral 7B v0.3, Qwen-2.5 (7B, 14B), Gemma-2 9B (explicit `head_dim = 256`), Phi-3.5 Mini 3.8B, plus Custom architectures.
- **Architecture-Aware LoRA Calculator**: Computes `r × (d_in + d_out)` across GQA/MHA/MQA attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), MLP projections (`gate_proj`, `up_proj`, `down_proj`), and user-defined custom target modules.
- **Realistic QLoRA Quantization Accounting**: Models 4-bit NF4/FP4 packed weights (`0.5 B/param`) plus bitsandbytes `absmax` block scales (`blocksize = 64`) and **Double Quantization** (`blocksize = 256`, `~4.127 bits/param`), rather than naive `0.5 B/param`.
- **7-Component Per-GPU Memory Engine**:
  1. Base model weights
  2. LoRA adapter weights
  3. LoRA gradients
  4. Optimizer states (AdamW FP32, 8-bit AdamW, Paged AdamW 8-bit, SGD)
  5. Activation memory (analytical approximation with Gradient Checkpointing support)
  6. Gradient-related buffers (unchunked FP32 logits / residual backward buffers)
  7. Workspace & runtime overhead (CUDA/PyTorch context + QLoRA 1-layer dequant scratchpad)
- **Hardware Presets & Multi-GPU Semantics**: Includes T4 16GB, L4 24GB, A10G 24GB, RTX 3060 12GB, RTX 3090 24GB, RTX 4090 24GB, A100 40GB/80GB, and H100 80GB. Distinguishes DDP (full replica per GPU, no VRAM pooling) from FSDP/ZeRO-3 sharding.
- **Optimization Recommendations & Throughput Planner**: Bottleneck-driven tuning guidance and benchmark-driven step/token/duration calculations (never fabricates GPU speed).
- **Workflow Utilities**: Interactive sliders, Chart.js distribution & component bar charts, JSON export/import, copy summary, Reset, and Load Example configurations.

---

## Technology Stack

- HTML5 & CSS3 (dark-first engineering dashboard)
- Vanilla JavaScript (ES6+), modular calculation engines separated from UI
- [Chart.js](https://www.chartjs.org/) (CDN)
- [Lucide Icons](https://lucide.dev/) (CDN)
- Zero backend, zero database, zero build step

---

## Mathematical Formulas & Assumptions

Full derivations are documented in [`docs/formulas.md`](docs/formulas.md):

- **Base Memory**: `Model Parameters × Effective Bytes Per Parameter` (`0.5625 B/param` single-quant QLoRA, `0.515869 B/param` double-quant QLoRA).
- **LoRA Parameters**: `r × (d_in + d_out)` per adapted linear layer; `lora_alpha` controls forward scaling (`alpha / r`) without altering parameter count.
- **Effective Batch Size**: `Micro-Batch Size × Gradient Accumulation Steps × Num GPUs` (DDP).
- **Approximations**: Activation memory, unchunked logit buffers, and runtime overhead are explicitly labeled `[Approx]` in the dashboard because exact PyTorch allocations depend on framework version, kernel selection (SDPA/FlashAttention), and memory fragmentation.

---

## Installation & Local Usage

Clone or download this repository and serve it with any static HTTP server:

```bash
cd qlora-memory-planner
python -m http.server 8080
```

Open `http://localhost:8080/` in your browser.

### Run Unit Tests

Requires Node.js v18+:

```bash
node --test tests/calculations.test.js
```

---

## GitHub Pages Deployment

1. Push the contents of `qlora-memory-planner/` to its own GitHub repository (`main` branch).
2. Open **Settings &rarr; Pages** in the repository.
3. Under **Source**, choose **Deploy from a branch**, select `main` and `/ (root)`, then click **Save**.
4. The app uses relative paths (`./assets/...`, `./scripts/...`) and runs cleanly at `https://<username>.github.io/<repo-name>/`.

---

## Limitations & Disclaimers

- Memory feasibility indicators (**GREEN / YELLOW / RED**) are **planning estimates**, not guarantees against CUDA Out-of-Memory (OOM) errors.
- In `bitsandbytes` QLoRA, `embed_tokens` and `lm_head` layers typically remain in BF16/FP16; models with very large vocabularies (e.g., Gemma-2 256k, Qwen-2.5 152k) may consume slightly more base memory than uniform 4-bit scaling predicts.
- Training duration estimates require a user-measured `tokens/sec` benchmark; no hardware speeds are guessed or fabricated.
