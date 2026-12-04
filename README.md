# LingSante-3.1-air-VL (`124.85B / 5.5B`) — Pure-C++17 / `gfx906` HIP & Blackhole `P150A`

**License:** `Apache-2.0` ([LICENSE](./LICENSE), [NOTICE](./NOTICE), [CITATION.cff](./CITATION.cff))  
**Co-Authors:** `bespoke ontology` (`the kitchen`) and `Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon` & `Antigravity`)  
**Calibrated `WHT128-HLUT4` Weights (`65.5602 GiB`, `16` Unsplit Shards):** [`kapitoshkina-ai/LingSante-3.1-air-VL-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/LingSante-3.1-air-VL-WHT128-HLUT4)  
**Companion Cloud TPU `v6e` Runtime:** [`bespokeontology/lingsante-air-vl-tpu`](https://github.com/bespokeontology/lingsante-air-vl-tpu)

Zero-Python (`-std=c++17 -O3 -Wall -Wextra -Werror`, `0` `.py` files, `0` JIT, `0` P2P kernel modules) bare-metal multimodal inference engine for `inclusionAI/LingSante-3.1-air-VL` (`42L` `5:1` Kimi Delta Attention + Absorbed Gated MLA, `512` routed top-8 experts + `1` shared expert, `27L` `1152`-dim `Qwen3VLMoeVisionModel` ViT with `3D M-RoPE [8,12,12]`) running across **`3× AMD Instinct MI50 32 GB` (`TP=3`, Host-Ring All-Reduce)** and **`2× Tenstorrent Blackhole P150A` (`TT-Metalium --hifi4`)** on **`AMD EPYC 7542`**.

## Measured Bare-Metal Performance & Parity (`engine_speedup_ledger.json`)

- **`3× MI50 32 GB` (`TP=3`, `131,072` Native Lossless KV Context, `~26.18 GiB/GPU`):**
  - **`45.82 tok/s` peak** (multimodal Step 1, `10K` context) / **`42.61 tok/s` sustained** (`20`-step `30K` average; `+48.44%` vs initial `30.87 tok/s` baseline), **`38.33 tok/s`** at `60K`, and **`35.63 tok/s`** up to `106K` context (`0 B` DDR4 spill).
  - **`60` zero-scratch `gfx906` HIP kernels** (`ScratchSize == 0`, `fdot2 = 264`): 16-column-block CU-saturated `k_kda_fused_recurrent`, fused `QKV3` GEMV + `conv1d_silu_step` (`-140` launches/token), fused `Gate+Up+SwiGLU`, `256`-entry LDS centroid-pair LUT MoE, zero-atomic `k_moe_m1_down_fdot2` (`-839k atomicAdds/token`), and `96`-split `Wave64` `MLA` causal attention.
- **`2× Blackhole P150A` (`--hifi4`):** Static `100.88 / 180.00 MiB/card` L1 SRAM pin (`17.50 MiB` 35L KDA recurrent states + `50.00 MiB` 40L BF16 routers + `1.88 MiB` 61,440 HLUT4 headers + `31.50 MiB` 8K Gated MLA latent KV).
- **Numerical & Protocol Verification:**
  - `lingsante_kernel_parity_test` (`MOE` / `KDA` / `MLA` / `TOPK`): **`cos = 1.000000`** (`PARITY ALL PASS`).
  - `LSKVBLK1` KV hot-swap: **`kvblk_boundary_cos = 1.000000`** (`SSE4.2 CRC32C` bit-exact at `23,246` tokens, tamper fail-closed `HTTP 400`).
  - `Ling3StreamParser`: `<think>` + XML tool-call streaming with `Read -> read` canonicalization, generated-only `rep_penalty = 1.08`, and `8/8` unit tests PASS.

## Build & Verification

```bash
make all
make audit-gfx906
./bin/lingsante_kernel_parity_test
./bin/lingsante_sanitize_verifier .
```
