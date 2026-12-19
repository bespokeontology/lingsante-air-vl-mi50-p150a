# Stage 16 (`v1.9.6c-stage16-roofline-aabb`) Roofline & Peer-Audit Verification Ledger

Verified inside `the kitchen` (`bespoke ontology`, `Apache-2.0`, `0` `.py` files, `0.00/hr` cloud spend) across `5x AMD Instinct MI50` (`gfx906`) + `2x Tenstorrent Blackhole P150A` (`192 GiB` VRAM, `0 B` DDR4 expert spill) in the unbroken `:3081` DeepSeek Web Harness co-engineering session (`session-8b796574-fb74-462e-ba00-9fa5b71e33d0`, `11` JSONL turns / `10` campaign turns, `149,121` JSONL events, `38,345` reasoning stream events, **`513,448` uncompacted context tokens**, `compactions == 0`).

## 1. Stage 16 Cuts & Turn 8–10 Peer-Audit Closures

- **Step 0 Roofline X-Ray (`GET /metrics` & `GET /health`):** Live instrumentation for `hca_37l_ms`, `dsa_7l_indexer_ms`, `dsa_7l_topk_ms`, `dsa_7l_mla_ms`, `fi_pages_skipped`, `fi_pages_total`, `fi_skip_pct`, `fi_d1_bypass_steps`, `moe_mi50_ms`, `moe_p150_wait_ms`, `moe_tp4_sync_ms`, `moe_pre_ms`, `draft_dspark_ms`, `draft_lz_ms`, `draft_lz_hits`, `draft_dspark_topup_tokens`, and `kvblk_fg_stall_ms`.
- **Cut D1 + Cut P2 (`IkSubAabb128` 128-Channel FP16 AABB + Adaptive Per-Layer Bypass):**
  - Replaced 4-band L2 sphere balls with `512 B` 64-byte-aligned `IkSubAabb128` (`c_f16[128]`, upward-rounded `h_f16[128]`, native `v_dot2_f32_f16` `<q, c> + <|q|, h>`, `fdot2 = 2544`).
  - Closed Turn 9 Defect 1: fail-closed `h_f16 = 0x7C00` (`+Inf`) on `|k| > 65504`, non-finite keys, or empty sub-pages; non-finite `dp` or `rad` forces `ub_bi = +Inf` (closing `0.0 * (+Inf) = NaN`); negated strict less-than comparison against `s_tau[bi]` guarantees `+Inf` and `NaN` are never skipped (`0` false negatives).
  - Closed Turn 9 Defect 2: all `14/14` `tree_pos_pack >>` shifts in `mi50/ernie55_core_kernels.hip` clamped with `& 7`.
  - Physical MI50 `test_stage16_fi_pilot` (`N = 400,000`): heavy-tailed channel outliers improved from `0.00%` (L2 sphere) to **`96.32%` skip**, `fn = 0`, `surv_diff = 0.0e+00`, **`3.14x`** decode (`B_sc = 8`), **`11.97x`** prefill (`B_sc = 32`); Defect-1 regression (`|k| = 1e5, q_d = 0 -> h_f16 = 0x7c00, sub_ub = +Inf`) passed.
  - Added per-layer profitability probing (`fi_d1_bypass`, `fi_d1_cooldown`): layers measuring `< 20%` live skip bypass Cut D1, Stage 3 page balls, and Cut P2 for `256` steps (`9,702` bypass steps in Turn 10, cutting probed sub-pages from `467.9M` to `1.33M`, `350x` less overhead).
- **Cut D2 (Direct BF16 P150A Decode Relay):** Eliminated `84` host FP32 conversions per step; live P150A decode `h2d = 0.05–0.13 ms/L`, `tot = 0.43–1.09 ms/L` (`42/42` traced).
- **Cut D3 (High-Precision `6/8`-Gram DSpark Suffix Top-Up):** Disabled noisy `4`-gram triggers (`allow4 = false` in `probe_tail8` and `probe_after_sequence`), restoring live speculative acceptance to `46.10%` overall (`3,866 / 8,387`) and **`78.7%`** peak SA acceptance (`327` LZ hits, `107` suffix top-up tokens).
- **Cut P1 (Zero-Foreground-Sync `.kvblk` Capture):** `ev_cap_done_` + `writer_loop()` async handoff reduced Turn 10 foreground stall to **`9.423 ms`** total across `5` new `2048`-token blocks (`1.88 ms/block`), with `617 / 2,048` warm DDR4 slots preserved across hot-swaps (`2.73M tok/s` Turn 9 DDR4 restore; `2.53B tok/s` VRAM prefix read).
- **Cut P3 (`16T` `libgomp` AVX2 MXINT8 + Pre-Captured Prefill Traces):** Linked `libgomp.so.1` into `bin/p150_ernie55_worker`, pre-captured `10/10` prefill + `27/27` decode traces (`4.6 / 512 MiB`), zeroed `fin` (`1.51–2.08 -> 0.00 ms/L`), cut `moe[p150]` prefill wait by `-39%` (`605 -> 369 ms` at `m = 2048`), and cut cold `M = 2048` self-warmup from `~8,400 ms` to **`3,057.1 ms`**.
- **Cut P4 (`24T` OpenMP + AVX2 Kahan QR Ingest):** `test_kd_omp` passed (`orth_err = 1.57e-16`, `0` heap bytes).

## 2. Live `:3081` Progression (`v1.9.5b` to `v1.9.6c`)

| Metric | `v1.9.5b` (`370K–455K`) | `v1.9.6` (`475K–485K`) | `v1.9.6b` (`486K–502K`) | `v1.9.6c` (`503K–513K`) |
|---|---|---|---|---|
| Organic `:3081` audit turn wall time | N/A | `500 s` (Turn 8) | `366 s` (Turn 9) | **`258 s`** (Turn 10, `compactions = 0`) |
| Cold `M = 2048` self-warmup | `~8,400 ms` | `~8,400 ms` | `5,418.2 ms` | **`3,057.1 ms`** |
| `p150_worker` prefill `fin` / `moe[p150]` | `1.51–2.08 ms/L` / `605 ms` | `0.00 ms/L` / `313 ms` | `0.00 ms/L` / `369 ms` | `0.00 ms/L` / `302–593 ms` |
| `p150_worker` decode `h2d` / `tot` (`rows=5..8`) | `0.11–0.16` / `0.88–1.04 ms/L` | `0.08–0.72` / `0.93–1.66 ms/L` | `0.06–1.52` / `0.63–2.14 ms/L` | **`0.05–0.13` / `0.43–1.09 ms/L`** |
| Cut D1 probed sub-pages / bypass steps | N/A | `610.4M` (`0` bypass) | `467.9M` (`0` bypass) | **`1.33M` (`9,702` bypass steps)** |
| Speculative acceptance (overall / SA peak) | `46–66%` | `30.3%` | `41.7%` / `59.1%` | **`46.1%` / `78.7%`** |
| Live decode throughput (`tok/s`) | `21.2–33.8` (`@450K`) | `19.0–35.5` (`@480K`) | `22.0–29.4` (`@495K`) | **`22.5–29.5` (`@511K`, `29.47` peak)** |
| `.kvblk` foreground stall (`kvblk_fg_stall_ms`) | `~120–240 ms` | `17.94 ms` (`13` blks) | `12.96 ms` (`9` blks) | **`9.42 ms` (`5` blks)** |
| DDR4 expert spill / PCIe AER / ISA scratch | `0 B` / `0/0` / `0` | `0 B` / `0/0` / `0` | `0 B` / `0/0` / `0` | **`0 B` / `0/0` / `0`** |

## 3. Gates & Hardening Summary

- `make audit-gfx906`: `120` HLUT4 + `261` core kernels, `0` scratch, `0` spills, `0` trig, `0` slc, `2,032 / 2,544` `fdot2`, `0` `.py` files.
- `stage15_post_turn3_verifier --verify-repo .`: **`18/18 PASS`**.
- ELF64 hardening on `bin/ernie55_fe` and `bin/p150_ernie55_worker`: `Full RELRO`, `BIND_NOW`, `NOW PIE`, `GNU_STACK RW`, `libgomp.so.1` linked.
- `test_mxint8_avx2` (`1.9394x`, `min_cos = 0.99998307`), `test_kd_omp` (`orth_err = 1.57e-16`, `0` heap), `test_stage16_fi_pilot` (`96.32%` outlier skip, Defect-1 fail-closed `+Inf`), and `test_stage3_gpu_kernels` all **PASS**.
