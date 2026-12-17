# Mathematical Formulas & Modeling Assumptions

## 1. Base Model Memory & QLoRA Quantization Overhead

$$\text{Base Model Bytes} = N_{\text{params}} \times B_{\text{eff}}$$

| Precision / Mode | Payload (B/param) | Quantization Metadata | Effective $B_{\text{eff}}$ |
| :--- | :---: | :--- | :---: |
| `FP32` | `4.0` | None | `4.0000` (32 bits) |
| `FP16` / `BF16` | `2.0` | None | `2.0000` (16 bits) |
| `INT8` | `1.0` | Row-wise FP16 scales ($\max(2/d_{\text{model}}, 0.004)$) | `~1.0040` (~8.03 bits) |
| `QLoRA 4-bit (NF4/FP4)` (Double Quant OFF) | `0.5` | 1 FP32 `absmax` (4 B) per 64 weights = `0.0625` | `0.5625` (4.500 bits) |
| `QLoRA 4-bit (NF4/FP4)` (Double Quant ON) | `0.5` | 1 FP8 `absmax`/64 (`0.015625`) + 1 FP32 scale/16,384 (`0.00024414`) | `0.515869` (~4.127 bits) |

## 2. Architecture-Aware LoRA Parameter Count

For any linear projection $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ with rank $r$:
$$\text{Params}(W) = r \times (d_{\text{in}} + d_{\text{out}})$$

Note that `lora_alpha` sets the forward scaling factor $\alpha / r$ and does **not** alter parameter count.

Projection dimensions account for Grouped-Query Attention (GQA) and explicit `head_dim`:
- `q_proj`: $d_{\text{in}} = d_{\text{model}},\; d_{\text{out}} = H_q \cdot d_{\text{head}}$
- `k_proj`, `v_proj`: $d_{\text{in}} = d_{\text{model}},\; d_{\text{out}} = H_{kv} \cdot d_{\text{head}}$
- `o_proj`: $d_{\text{in}} = H_q \cdot d_{\text{head}},\; d_{\text{out}} = d_{\text{model}}$
- `gate_proj`, `up_proj`: $d_{\text{in}} = d_{\text{model}},\; d_{\text{out}} = d_{ff}$
- `down_proj`: $d_{\text{in}} = d_{ff},\; d_{\text{out}} = d_{\text{model}}$

## 3. Adapter, Gradient & Optimizer State Memory

- **LoRA Adapter Weights**: $N_{\text{LoRA}} \times b_{\text{adapter}}$ (2 B for BF16/FP16, 4 B for FP32).
- **LoRA Gradients**: $N_{\text{LoRA}} \times b_{\text{adapter}}$.
- **Optimizer States**:
  - `AdamW FP32`: $8\text{ B}$ moments + $4\text{ B}$ FP32 master copy (under mixed precision) = $12\text{ B/param}$.
  - `8-bit AdamW` / `Paged AdamW 8-bit`: $2 + \frac{4}{256} \approx 2.0156\text{ B}$ quantized moments + $4\text{ B}$ master copy (under mixed precision) = $6.0156\text{ B/param}$ (or $2.0156\text{ B/param}$ without FP32 master copy).
  - `SGD`: $4\text{ B}$ momentum + $4\text{ B}$ master copy (under mixed precision).

## 4. Analytical Activation & Buffer Approximations

Assuming SDPA / FlashAttention ($O(S)$ attention state):
- **Checkpointing OFF**:
  $$M_{\text{act}} \approx L \cdot B_{\text{micro}} \cdot S \cdot (10 d_{\text{model}} + 2 d_{ff}) \cdot b_{\text{compute}}$$
- **Checkpointing ON**:
  $$M_{\text{act}} \approx \left(L \cdot B_{\text{micro}} \cdot S \cdot d_{\text{model}} \cdot b_{\text{compute}}\right) + \left(B_{\text{micro}} \cdot S \cdot (10 d_{\text{model}} + 2 d_{ff}) \cdot b_{\text{compute}}\right)$$

**Gradient-Related Buffers**: Unchunked FP32 output logits ($B_{\text{micro}} \cdot S \cdot V \cdot 4$ when `vocab_size` is provided) plus gradient accumulation workspace.

**Runtime Overhead**: $\approx 0.75\text{ GiB}$ CUDA/PyTorch context + 1-layer dequantization buffer in QLoRA ($+0.25\text{ GiB}$ NCCL buffer when `num_gpus > 1`), unless overridden by the user.

## 5. Throughput & Multi-GPU Semantics

- **Effective Batch Size**: $B_{\text{eff}} = B_{\text{micro}} \times \text{GradAccum} \times N_{\text{GPU}}$ (in DDP).
- **DDP vs Sharding**: DDP replicates static weights/adapters/gradients/optimizer states on each GPU (**no VRAM pooling**). FSDP/ZeRO-3 shards static states across $N_{\text{GPU}}$ devices while per-micro-batch activations remain per device.
- **Training Duration**: Computed only when the user supplies a measured `tokens/sec` benchmark and `avg_tokens_per_example`.
