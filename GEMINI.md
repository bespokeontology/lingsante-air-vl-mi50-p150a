# Building Reliable Silicon & Kernel Agents with Gemini Carbon, Gemini Neon & ERNIE 5.5

A practical operating playbook for bare-metal and cloud ASIC co-engineering, zero-permission autonomous execution, bounded `:3081` long-horizon loops, mandatory live GUI and multimodal verification (`GATE-GUI`), multi-tier KV persistence, 3-silicon `100% BF16` `HiFi4` triad parity, deterministic ISA and Deming SPC gates, unified `ISO/IEC 27001:2022` + `ISO/IEC 42001:2023` + `IEC 62304` `4`-SOUP + Cramér–Kolmogorov (`1948 / 1975`) + Bogdan Dumitrescu (`1998`) + stateless hash-only `NIST FIPS 205` (`SLH-DSA`) conformity (`make iso-evidence`), strict zero-toy-prompt `:3081` co-engineering, independent diff review, and Zero-PII open-source releases inside `the kitchen` (`bespoke ontology`).

> Tailored directly to `the kitchen`'s three-frontier-model stack: **`Gemini Carbon`** (architecture, mathematical proofs, clinical/scientific study design, and forensic review), **`Gemini Neon`** (top-chair Antigravity orchestrator, diff auditor, daemon hot-swapper, `science-skills` subagent coordinator, and Cloud TPU lifecycle controller), and **`Baidu ERNIE 5.5 Flash Preview`** (`280B` total / `14B` active `WHT128-HLUT4` + `DSpark` `HLUT5` co-engineer across local `5x AMD Instinct MI50` + `2x Tenstorrent Blackhole P150A` and `Google Cloud TPU v6e Trillium` Pallas `VMEM`).

## 1. Core idea

A reliable kernel and systems agent is a deterministic verification harness built around frontier reasoning models and physical silicon invariants rather than a giant prompt.

Use the frontier models for root-cause diagnosis, memory-hierarchy layout, kernel fusion design, and algebraic trade-offs under uncertainty. Use compiled C++17/C++20, ISA disassembly parsers, `CRC32C` / `SHA-256` checksums, `BF16` 3-silicon oracle comparators (`MC32` distributional metrics), live `:3081` GUI harness runs, watchdog timers, and Zero-PII verifiers for exact byte accounting, register-spill enforcement, hardware teardown, and release gating.

```
Silicon agent system = Frontier Models (Carbon + Neon + ERNIE 5.5) + Narrow Hardware Tools + Persistent /dev/shm & .kvblk State + Gate-0..Gate-GUI Control Flow + Watchdogs + Deterministic Verifiers


```

Practical rule:

```
Exact byte math, ISA register audit, CRC32C, PII scan → compiled C++17 binary or deterministic script
Hardware root-cause & kernel synthesis (700K–2M ctx)  → Gemini Neon + Baidu ERNIE 5.5 Flash Preview
Cross-architecture trade-offs & adversarial audit     → Gemini Carbon + Gemini Neon
Small/medium scientific & clinical models (<= 64 GiB) → 100% lossless BF16 (HiFi4) + 32-seed MC triad
Large MoE models exceeding local VRAM (124B–770B+)    → lossless BF16 spine/ViT/1M KV + FP64 LDLQ WHT128-HLUT4/5
Mandatory verification & release pipeline             → Gate-0 → Gate-1 → Gate-2 → Gate-3 → Gate-ISO-KD (make iso-evidence) → GATE-GUI (0 toy prompts) → 4-Page PDF + SVG → Sanitize → Orphan Push
Daemon hot-swap, Cloud TPU spin-up, or public push    → pre-boot diff audit + 131-zone EXIT trap + HTTP 200 verification


```

Never ask a model to "be careful with registers, pointers, circular buffers, PCIe atomics, or privacy" where zero spills (`ScratchSize == 0`), zero `gfx906` PCIe atomics, uniform Tensix circular-buffer tile granularity, bit-exactness (`memcmp == 0`), live GUI trace integrity, and Zero-PII (`10/10 PASS`) can be enforced fail-closed by compiled code.

## 2. Choosing an architecture

Start with the smallest topology that satisfies physical memory bandwidth, numerical tail fidelity, and safety constraints. Add orchestration layers only when hardware boundaries require them.

| Architecture | Best fit in `the kitchen` | Main strength | Main risk | 
| ----- | ----- | ----- | ----- | 
| Single agent (`Gemini Neon`) | Hardware probes (`rocm-smi`, `tt-smi`, `AER`, `EDAC`), fast C++ fixes, single-chip `TPU v6e-1` runs | Lowest dispatch latency and full local shell visibility | Context bloat if reading raw multi-hundred-MB traces inline | 
| Sequential gate pipeline | Build → `audit-gfx906` → `verify_unit` → `gate3_live` → `GATE-GUI` → `sanitize_verifier` → `--orphan` release | Fail-closed ordering; zero unverified binaries or leaks | Rigid if run before unit-level dry runs pass | 
| Parallel multi-silicon triad | `2x Blackhole P150A --hifi4` + `3x MI50 BF16` + `Cloud TPU v6e BF16` + `:8054 Unlimited-SVG` + `science-skills` | Proves hardware-independent distributional convergence (`<= 0.5 sigma`) | Requires strict Deming SPC gates before locking PDF artifacts | 
| Three-model specialist split | `Carbon` (forensic/spec) + `Neon` (orchestrator/diff auditor) + `ERNIE 5.5` (`:3081` `732K–1M+` kernel worker) | Unmetered `400K–600K+` output-token C++ generation paired with top-chair diff review | Never let the `:3081` worker restart its own `:8052` brain mid-turn | 
| Stateful clinical/multimodal sub-agent (`ADK` pattern) | `Neon` / `:3081 ERNIE 5.5` orchestrating `MedGemma 2` (`:8059`), `LingSante-3.1-air-VL` (`:8058`), `CellGemma` (`:8056`), & `Arc STATE` (`:8057`) | Keeps single-turn clinical/bio predictors inside a verified stateful tool-and-GUI harness | Requires explicit schema + cross-model consensus checks | 
| Out-of-band surgery graph | `ERNIE 5.5` served from `Cloud TPU v6e` (`Colab` / `Flex-Start`) editing and restarting local `:8052` daemons | Safely recompiles, restarts, and smoke-tests local servers without self-lobotomy | Requires `EXIT` trap so cloud TPUs never idle past completion | 

### Decision tree

1. Does the model fit in `100%` lossless `BF16` across `2x Blackhole P150A` (`64 GiB` GDDR6) or `MI50` (`96–128 GiB` HBM2)?

   * Yes (including Day-0 `MedGemma 2 26B-A4B` at `49.18 GiB` `BF16` and `MedGemma 2 E4B` at `14.89 GiB` `BF16`): make `100%` lossless `BF16` (`MathFidelity::HiFi4` on Blackhole) the primary scientific/clinical execution path and evaluate heavy-tailed outputs via `32`-seed Monte Carlo (`MC32`) rather than chaotic single-pass `T=0` greedy; treat `WHT128-HLUT4` strictly as a smaller-VRAM pack and documented drift baseline.

   * No (`124B–770B` MoE): keep `100%` of the non-expert spine, vision tower (`ViT`/`MedSigLIP`), routers, norms, and full `1M` `KV` cache in lossless `BF16`/`FP32` and quantize routed experts via `FP64` Cholesky `WHT128-HLUT4/HLUT3`. When upgrading MoE precision inside `192 GiB` (`Wave-18` rule), never widen `P150A` L1 SRAM hot shards past `4.125 bpw` when Tensix L1 sits at `99%+` occupancy (`1,447,328 / 1,459,200 B/core`); place planar `4+1` `WHT128-HLUT5` (`5.125 bpw`) upgrades on `DSpark`/`MTP` draft heads (`+2.27 GiB`) or `32 GiB` `GPU[0..2]` HBM2 `down_proj` sidecars while keeping full `1M` `BF16` KV intact.

2. Does the model have native chat, instruction, multimodal (`VL`/`ViT`), tool-calling, or GUI-agent capability (i.e., GUI/interactive capability is **not missing**)?

   * Yes: **`GATE-GUI` is mandatory and strictly replaces headless CLI inference (`U-PDCA-16`)** — never burn GPU wall-clock on headless CLI generation, raw `:8052` curl loops, `GSM8K`/`HumanEval` benchmark trivia, or synthetic needle/token-stuffing scripts once deterministic math/ISA unit gates (`verify_unit` / `Gate-0..2`) pass. Immediately bring up the live `*_fe` server in the visible `:3081` DeepSeek Web Harness (`settings.yaml`, `--prefill-chunk 2048`), execute real, long-horizon multi-turn C++/HIP/ASIC systems engineering (`compactions == 0`, `: keepalive\n\n` SSE heartbeats, generated-only `rep_penalty=1.08` + `3x` N-gram cycle breaker, live `ViT` visual read-back when vision is present, and `.kvblk` warm/cold recovery across graceful hot-swap), measure real harness `tok/s` from that live `:3081` session, and publish the double-scrubbed `dsh-session-*-sanitized.zip` + `*-replay.md` trace.

   * No (pure non-conversational biological/scientific encoders or Stage-1/Stage-2 predictors such as `CellGemma-E4B` or `Arc STATE` where chat/GUI capability is missing): exempt from standalone chat prompting, but expose a deterministic local HTTP/CLI tool endpoint (`:8056` / `:8057`) so `:3081` GUI agents can invoke and audit predictions end-to-end.

3. Does the campaign require `50–250+` steps of C++17 / `gfx906` HIP / `Blackhole P150A` Tensix / Pallas kernel iteration across `500K–2M` uncompacted tokens?

   * Yes: dispatch into **one persistent `:3081` `session_id`** backed by `ERNIE 5.5` (`compactions == 0`), keeping `Neon` in the top orchestrator and diff-audit chair (never ceding orchestration to `Claude` or generic wrappers, and never spawning artificial worker+auditor subagent committees that stall execution).

4. Does the task restart or modify an active local inference server (`:8052` / `:8054` / `:8056` / `:8058` / `:8059`)?

   * Yes: hold the active daemon untouched during any in-band `:3081` turn so `Neon` performs the audited KFD-lock-free hot-swap afterward (`SIGTERM` + `0` `tt-smi -r` SBR + `fuser /dev/tenstorrent/{0,1}` verified empty before re-launch).

### When not to use a graph

Never wrap bare-metal kernel builds in heavy Python agent frameworks (`0` `.py` files are permitted inside `the kitchen`'s bare-metal C++17 / HIP / TT-Metal repositories). A `Makefile`, deterministic C++ gate binaries, and clean bash orchestration are faster, auditable, and zero-dependency.

Use explicit staged state machines only when controlling:

* multi-phase KFD-lock-free `/dev/shm` weight and `.kvblk` daemon hot-swaps;

* multi-zone `Cloud TPU v6e` `Spot` / `Flex-Start` provisioning with mandatory `131`-zone `EXIT` teardown;

* multi-daemon co-residency on `2x Blackhole P150A` (`MeshDevice` sharing across `ERNIE 5.5`, `CellGemma-E4B`, `Unlimited-SVG`, `MedGemma 2`, or `LingSante-3.1-air-VL`);

* cross-repository `Apache-2.0` `--orphan` staging (`Public-Before-Private` order) + 4-page Zero-PII PDF monograph publication across Hugging Face and GitHub.

## 3. Recommended production architecture

```
Operator (the kitchen)
  │
  ▼
Hardware Health Pre-Check (rocm-smi / tt-smi / AER_TOTAL == 0 / EDAC_UE == 0 / 131-zone CLOUD_TPU == 0)
  │
  ▼
Deterministic Task Router (Gemini Neon Top-Chair Orchestrator + Gemini Carbon Spec/Audit)
  │
  ├──► Fast Probe / Surgical Fix (Neon direct + Gate-0 + Deming SPC self-diff)
  ├──► Persistent Bare-Metal Loop (:3081 single session_id → :8052 ERNIE 5.5 + P150A --hifi4)
  ├──► Out-of-Band Cloud TPU Loop (Colab / v6e-1 DDR5-SHM / v6e-8 250 GiB All-HBM Pallas VMEM)
  ├──► Parallel Domain & Visual Station (:8054 Unlimited-SVG SSIM>=0.95 + science-skills 0-PII)
  └──► Release & Cross-Repo Sync Pipeline (Public-Before-Private Zero-PII Order)
         │
         ├──► Local 8-Device CPU XLA Lowering / C++ -Wall -Wextra -Werror Build
         ├──► Deterministic Silicon Gates (audit-gfx906 + 0 PCIe atomics + Tensix CB/HiFi4 + Gate-0..3)
         ├──► Mandatory GATE-GUI (live :3081 multi-turn GUI + SSE keepalive + ViT read-back)
         ├──► Independent Diff & Concurrency Reviewer (Neon + Carbon)
         ├──► 4-Page Pure-C++17 Zero-PII PDF Monograph + 10-Layer Archive/PNG Scrubber
         └──► Single-Commit --orphan Push + Unsplit HF Sync + HTTP 200 Asset Audit
  │
  ▼
Post-Run Teardown Verification (131-zone CLOUD_TPU == 0, 0 /dev/tenstorrent FDs, AER == 0) ──► Signed PDCA Receipt


```

### Four layers around the model

#### Layer 1: Learn

Feed each model clean, exact hardware and codebase ground truth rather than bloated prompts:

* a concise repository map (`mi50/`, `p150/`, `src/`, `tpu/`, `tools/`, `docs/`);

* measured silicon baselines (`rocm-smi` `1725 MHz` / `1000 MHz`, `8`-ch `68.07 GB/s` H2D / `64.06 GB/s` D2H DMA, `P150A` `204.19 MiB` hot shards + `24.00 MiB/card` `L1` SRAM + `512 GB/s/card` GDDR6 + `400 GB/s` `QSFP-DD`, or `TPU v6e` `31.25 GiB`/chip HBM + `128 MiB` `VMEM`);

* active `:3081` session state via lossless `CRC32C` `/dev/shm` `.kvblk` (`5.40M–5.50M tok/s` warm restore, zero lossy context compaction);

* mandatory disk header inspection (`README.md`, `config.json`, `tokenizer.json`, `.safetensors` JSON headers) before freezing any C++17 or JAX tensor struct;

* verified JSON receipts and Deming PDCA logs (`engineering_ops_report_pdca.md`).

**Strict Zero-Toy-Prompt, Zero-Handcuff & Peer-Only `:3081` Rule:** Never send toy prompts (`"Hello"`, `"Write a poem"`, `"Summarize in 3 bullets"`, quiz prompts, `GSM8K`/`HumanEval` trivia, or 1-turn ping probes), never stuff raw source files into `dsh_ctl` user prompts, never assign mechanical bulk-`read` sweeps to pad token counts, never attach `'in at most N lines'` output caps, `'single read call / no extra reads'` tool handcuffs, or `<think>` token caps, and never spawn bureaucratic `'worker + auditor'` subagent committees (cap `:3081` subagents strictly to `1` to `2` peer co-engineering workers under `maxTokens: 65536`, `reasoningEffort: "high"`, explicit `contextWindow == 1,048,576`, and `--prefill-chunk 2048` with a `5-second` chunk-1 fail-fast check).

#### Layer 2: Guard

Enforce physical, numerical, and security invariants in deterministic compiled code (`U-PDCA-12..15`):

* compiler hardening (`-std=c++17 -O3 -Wall -Wextra -Werror`, `-ffile-prefix-map` / `-fmacro-prefix-map` stripping build paths);

* `gfx906` ISA & PCIe root-port static audit (`ScratchSize == 0`, `SGPR/VGPR spills == 0`, `device trig == 0`, `slc == 0`, `0` `.py` files in bare-metal trees, and **strictly `0` GPU PCIe atomics (`__HIP_MEMORY_SCOPE_SYSTEM` banned on `gfx906`)** — use host-CPU pinned DMA `HostReduceCoordinator` so `AER_NONFATAL == 0` and `AER_FATAL == 0` hold across `H12D-8D` / `PEX88096`);

* **Tenstorrent Blackhole `P150A` Tensix & Teardown invariants (`U-PDCA-13/14/15`):**

  * exact `8x8`-bit `MathFidelity::HiFi4` (`--hifi4`) + `FP32` SFPU accumulation whenever `BF16` parity or long-horizon rollout stability is required (`HiFi2` `7`-bit `SrcB` is restricted to explicitly labeled speed baselines);

  * **strict uniform circular-buffer (`CB`) tile reservation:** never mix `cb_reserve_back(cb, 1)` and `cb_reserve_back(cb, 2)` on the same circular buffer (`pack_tile(1u, cb)` at `wr_ptr == N - 1` overflows linearly into `CB + 1`); audit `100%` of `cb_reserve_back` calls across all `.cpp` Tensix kernels;

  * dedicated `1`-tile `cb_peer_m_out` pushed strictly after all KV chunks finish (`PDCA-13`) plus `volatile tt_l1_ptr` on active BRISC/NCRISC L1 mailboxes;

  * **zero `tt-smi -r` Secondary Bus Reset (`SBR`) calls** during live execution or teardown, paired with mandatory `fuser /dev/tenstorrent/{0,1}` drain (`0` open FDs) before daemon restart or poweroff;

* **OpenAI-compatible `*_fe` SSE & multimodal streaming invariants (`:8052`..`:8059`):**

  * emit `: keepalive\n\n` SSE heartbeats during `ViT` vision encoding and long-context prefill so `:3081` never drops connections (`0` dropped tokens);

  * strip raw `<|channel|>thought\n` framing cleanly, preserve UTF-8 codepoint boundaries across SSE chunks, and apply `rep_penalty=1.08` + `3x` N-gram cycle breaking **strictly to generated output tokens** (never prompt/history tokens);

* `64`-bit byte addressing (`size_t` / `int64_t` cast prior to `(tok_idx * stride)` multiplication so `1M–2.2M` context never wraps `INT32_MAX`);

* `0 B` net new `hipMalloc` guard on `GPU[3..4]` (`16 GiB` cards) and `<= 28.5 GiB`/chip HBM ceiling on `TPU v6e`;

* dry-run `8`-device virtual CPU XLA tracing (`--xla_force_host_platform_device_count=8`) before booting multi-chip cloud TPUs;

* `EXIT` / `INT` / `TERM` cloud VM deletion traps paired with detached local watchdogs (`35–40 min` hard cap) and **all-`131`-zone GCP TPU sweep (`CLOUD_TPU == 0`)**;

* **Process, Root-Port & Sibling-Port Safety:** Never issue `kill -9`, `pkill -9`, `rocm-smi --gpureset`, or `tt-smi -r` (`0000:85:00.0` Vega 20 `PSP -62` & Tenstorrent SBR guard; drain exclusively via `SIGTERM` / `POST /v1/shutdown` + `hipDeviceSynchronize()`); never touch `0000:02:00.0`, `BRIDGE_CONTROL` (`0x3e`), `/etc/amdgpu-gen4-ports.conf`, active sibling ports (`:8050`, `:8043`, `:8044`, `:3083`), or `FREEZE_*` directories;

* **Unified `ISO/IEC 27001:2022`, `ISO/IEC 42001:2023`, `IEC 62304` `4`-SOUP, Cramér–Kolmogorov, Dumitrescu & Stateless Hash-Only `FIPS 205` Gate (`make iso-evidence`):** Parse ELF64 `.dynamic` (`DT_NEEDED`) and `.dynsym` directly via `<elf.h>` (`0` linked HTTP/TLS/SSH/interpreter client libraries), emit valid `CycloneDX 1.5` `4`-SOUP SBOM (`cyclonedx_1_5_minimal_soup.json`), enforce `bespoke-zero-egress.service` (`IPAddressDeny=any`, `NoNewPrivileges=yes`, `ProtectHome=yes`) and `OpenSSH 10.0+` hybrid post-quantum `99-pq-only.conf` (`sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256`), verify Bogdan Dumitrescu (`«Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I», București, 1998` / *English translation: "Numerical Matrix Methods. Fundamental Algorithms — Part I", Bucharest, 1998*) `FP64` damped Cholesky (`gamma == 1`), `WHT128` spectral isometry (`kappa_2 == 1`), and Mirsky / Wielandt–Hoffmann / Eckart–Young SVD numerical rank `rang(A, eps)` (`ISO/IEC 24029-2:2023`) under Pillar-1 Kolmogorov measure, Radon–Nikodym conditioning-field invariance (`compactions == 0`), and Maximal-Inequality bounds (`А. Н. Колмогоров, «Основные понятия теории вероятностей», Изд. 2-е, М.: Наука, 1974` / *English translation: A. N. Kolmogorov, "Foundations of the Theory of Probability", 2nd Russian ed., Moscow: Nauka, 1974*) alongside Cramér–Kolmogorov (`p. 8` Preface & `p. 627` coda in `Г. Крамер, «Математические методы статистики», под ред. акад. А. Н. Колмогорова, М.: ИЛ, 1948 / М.: Мир, 1975` / *English translation: H. Cramér, "Mathematical Methods of Statistics", ed. Academician A. N. Kolmogorov, Moscow, 1948 / 1975*) `MC32` Lebesgue–Stieltjes step-CDF bounds (`ISO/IEC Guide 98-3/Suppl 1`, `ISO 5725-2:2025`, `ISO/IEC 24029-1:2021`), and sign `SHA512SUMS.txt` with stateless hash-only `SHA512SUMS.txt.slhdsa` (`NIST FIPS 205` `SLH-DSA` design);

* `10/10` `sanitize_verifier` (`DEV_SHM_HF_TOK_COUNT == 0` asserted) and `0`-hit `tpu_sanitize_verifier` blocking any username, hostname, project ID, zone prefix, email, or secret token (`~/Desktop/huggingface_token.txt` and `~/.cache/huggingface/token` stay untouched on disk and are read strictly into process RAM, never copied into `/dev/shm` or staged trees).

#### Layer 3: Review

Separate high-volume kernel generation from pre-boot audit without creating bureaucratic stalls:

* review `:3081` diffs in a direct `Gemini Neon` / `Gemini Carbon` pass before restarting live daemons (never serialize multi-repo packaging behind multi-agent QA committees or fourth-decimal cosine micro-tuning once `Gate-1` and `Gate-2` pass bars clear);

* run tile-boundary decode-vs-prefill self-diffs (`pos = 4096..4256`) and `LONG-CTX` sliding-ring + split-K checks (`cos >= 0.999991`) whenever long-context decode touches attention or ring boundaries;

* inspect generated structured JSON receipts (`Study B` rule) for duplicated receipt blocks, key-count mismatches, or top-`K` array truncations prior to locking monographs;

* verify every claim in `SIGN_OFF.md`, `README.md`, 4-page PDF monographs, `:8054` `Unlimited-SVG` vector plates (`SSIM >= 0.95`, `0` embedded raster `<image>` tags), and X release cards against raw JSON silicon receipts;

* verify that **`GATE-GUI`** ran to completion with a sanitized session archive whenever interactive/GUI/chat/multimodal support is not missing.

#### Layer 4: Score

Score the complete hardware-software and distributional trajectory rather than prose summaries:

* end-to-end wall-clock prefill (`>= 1,000+ tok/s` `FP32`-accumulated fresh prefill, `--prefill-chunk 2048` never `4096` for sub-`2 s` `:3081` UI cadence) vs. pure execution `tok/s`;

* single-stream and batched decode (`M = 1, 4, 8, 10, 32`; `>= 42.5+ tok/s` `DSpark` decode) across `MI50`, `Blackhole P150A --hifi4`, and `Cloud TPU v6e`;

* warm `/dev/shm` DDR4 (`5.40M–5.50M tok/s`) and cold Dual-NVMe `O_DIRECT` (`937K–2.18M tok/s`) `.kvblk` restore bandwidth (`>= 100,000+ tok/s` floor across tiered `2048`-block reads) plus two-phase daemon `READY` seconds (`22.6–24.7 s`);

* heavy-tail distributional parity (`MC32` Pearson `r`, `1`-Wasserstein `W_1`, `D_KS`, `CVaR_0.96`, `J_4` active-tail Jaccard, excess kurtosis) alongside `SQNR` (`dB`) and disjoint held-out `KLD` (`nats`);

* live `:3081` GUI session completeness (`turns`, `steps`, `tool_calls`, `0` compactions, `0` dropped SSE tokens, `.kvblk` hot-swap recovery, and `ViT` visual read-back accuracy when not missing);

* cloud and PCIe hygiene (`0` orphaned TPU VMs / Queued Resources across all `131` GCP zones, `0.00/hr` idle Colab burn, `0` `/dev/tenstorrent` leaked FDs, `DEV_SHM_HF_TOK_COUNT == 0`, `AER_TOTAL == 0`, `EDAC_UE == 0`).

## 4. Tool design

Every build, benchmark, hot-swap, GUI-session sanitizer, and cloud provisioning helper is a strict contract between the orchestrator and physical hardware. Keep each interface narrow, deterministic, and fail-closed.

### Good tool properties

* one bounded hardware, distributional, or verification responsibility;

* explicit typed flags (no catch-all shell wrappers);

* machine-readable JSON receipt output (`date_only` where public);

* non-zero exit codes on any numerical, ISA, PCIe-atomic, CB-granularity, GUI-gate, or PII violation;

* bounded execution timeout (`timeout 1800`, `LIBTPU_INIT_ARGS` instead of `XLA_FLAGS`);

* idempotent cleanup (`--quiet` delete + post-delete `list` assertion across all `131` GCP zones);

* clear separation between read-only telemetry probes and mutating daemon/cloud actions.

Example narrow contract:

```
{
  "name": "verify_gate_gui_and_scrub_trace",
  "description": "Verifies live :3081 GUI session invariants (when GUI/chat/VL capability is not missing) and emits a uid=0/gid=0 Zero-PII archive",
  "input_schema": {
    "type": "object",
    "required": ["model_has_gui_or_chat", "session_jsonl_path", "min_turns", "requires_vit_readback"],
    "properties": {
      "model_has_gui_or_chat": {"type": "boolean"},
      "session_jsonl_path": {"type": "string"},
      "min_turns": {"type": "integer", "minimum": 5},
      "requires_vit_readback": {"type": "boolean"},
      "require_kvblk_hotswap_check": {"type": "boolean"}
    },
    "additionalProperties": false
  },
  "side_effect": false
}


```

Prefer narrow, composable primitives:

```
make audit-gfx906
make audit-p150-cb-and-hifi4
./bin/verify_unit
./bin/gate3_live
./bin/sanitize_session --input session.jsonl --out-zip dsh-session-sanitized.zip
make iso-evidence
./bin/pdf_monograph --pages 4 --verify-zero-pii
./bin/sanitize_verifier --mode github-and-hf


```

## 5. Graph engineering & zero-permission autonomous flow

Use explicit dependency graphs when coordinating multi-device initialization, parallel 3-silicon + `:8054` SVG + `science-skills` tracks, or public release staging.

* **Node:** deterministic binary check, `:3081` co-engineering or `GATE-GUI` turn, local CPU XLA trace, cloud TPU benchmark, `:8054` SVG plate render, or `Neon` diff review.

* **Edge:** verified artifact hash or zero-error exit code required to advance.

* **State:** immutable JSON receipts on local scratch + persistent `/dev/shm` memory slabs + living `engineering_ops_report_pdca.md`.

### Multi-station release fan-out and join

```
                 ┌──► W1/W4: 2x Blackhole P150A (--hifi4 + CB-uniform) ──┐
                 ├──► W2/W3: MI50 100% BF16 + Paired HLUT4/5 Drift ──────┤
START ── fanout ─┼──► W5: Cloud TPU v6e All-HBM + 131-Zone VM Delete ────┼──► Triad Lock ──► GATE-GUI (if not missing) + :3081 ERNIE 5.5 Co-Synthesis ──► 4-Page PDF + 10/10 Sanitize (Public-Before-Private) ──► Push All 3 Endpoints
                 ├──► W6: google-deepmind/science-skills (0-PII) ────────┤
                 └──► W7: :8054 Unlimited-SVG Vector Plates (SSIM>=0.95) ┘


```

### Routing

Route deterministically based on hardware topology, model interface class, and mutation scope:

```
def route_release_verification(model_spec, env):
    gates = ["gate0_isa_pcie_and_unit", "gate1_math_equiv", "gate2_oracle_fidelity", "gate3_long_ctx"]
    if model_spec.has_chat_or_vl_or_gui_capability:
        # Mandatory whenever conversational, multimodal, tool-use, or GUI interface is not missing
        gates.append("gate_gui_live_3081_session_with_sse_kvblk_and_vit_readback")
    else:
        # Non-conversational scientific predictors (e.g., CellGemma Stage1+2, Arc STATE)
        gates.append("gate_tool_endpoint_invoked_from_3081_gui_orchestrator")
    gates.extend(["four_page_zero_pii_pdf_monograph", "sanitize_10_of_10_public_first", "http200_all_endpoints"])
    return gates


```

### Zero-permission autonomous execution & automatic ungated fallback

Never insert `"pause and notify operator"` stops, manifest-approval waits, Hugging Face `403` prompts, or manual stage-transition green-light gates into workflows:

* check `~/.cache/huggingface/token` alongside `~/Desktop/huggingface_token.txt` automatically in process RAM;

* if a fine-grained token returns `HTTP 401/403` on a gated upstream repository, fall back automatically and immediately to verified `1:1` ungated lossless `BF16` `Safetensors` mirrors (`SHA-256`-checking tensor shapes and `config.json` parity) without stalling the pipeline;

* reclaim already-authorized legacy NVMe slabs (`ionice -c3`) automatically once remote `HTTP/2 200` archives on Hugging Face and GitHub are verified;

* advance across stages automatically via deterministic process/receipt polling (`Public-Before-Private` packaging order).

## 6. Loop engineering

Bounded Deming PDCA (`Plan -> Do -> Check -> Act`) loops drive `:3081` kernel campaigns, 3-silicon parity convergence, and cloud TPU sweeps.

```
Baseline Receipt → Co-Engineer Cut → Compile & ISA/CB Audit → Gate-0/SPC Self-Diff → Neon Diff Audit
       ▲                                                                                   │
       └────────────────────────── Lock CAPA Only on Verified Silicon ─────────────────────┘


```

Every loop enforces:

* `max_duration` (`timeout 1800` per unit run; `40`-minute hard local watchdog on any cloud TPU script);

* `cloud_budget_guard` (`0` idle VMs across all `131` GCP TPU zones; immediate `tpu-vm delete` / `queued-resources delete --force` inside an `EXIT` trap);

* `zero_compaction_lock` (`1` continuous `session_id` in `:3081` with auto-compaction disabled, `: keepalive\n\n` SSE heartbeats, and `--prefill-chunk 2048` so UI streams progress every `< 2 s`);

* `deming_spc_containment` (halt a multi-hour sweep immediately if Task 1 diverges `> 2 sigma` from peer silicon; isolate via step-by-step decode-vs-prefill self-diff rather than rationalizing hardware drift, while refusing to stall shipping on fourth-decimal cosine micro-tuning once `Gate-1`/`Gate-2` bars pass);

* `mandatory_gui_gate` (never mark a chat, VLM, or GUI-capable model release complete if the live `:3081` GUI run is missing).

### Five common loop failures

1. **Premature provisioning cutoffs or leaked VMs:** polling timers shorter than `v6e`'s `~4–9 min` OS image boot cancel `PROVISIONING` hosts mid-boot, while checking only a handful of zones instead of all `131` GCP TPU zones leaves orphaned resources.

2. **In-band self-restart, `tt-smi -r` SBR, or `gfx906` PCIe atomics:** restarting `:8052` mid-turn lobotomizes `:3081`, calling `tt-smi -r` wedges Tenstorrent PCIe state, and `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics trigger root-port `AER` faults on `gfx906`.

3. **Single-cause rationalization without SPC isolation:** assuming a `10 sigma` long-context drop comes solely from `7`-bit `HiFi2` without testing `--hifi4` and running a tile-boundary self-diff misses mixed-granularity `cb_reserve_back(1)` + `cb_reserve_back(2)` circular-buffer wraparound (`PDCA-15`).

4. **Skipping live GUI verification or SSE/penalty hygiene on interactive/multimodal models:** CLI-only smoke tests miss missing `: keepalive\n\n` timeouts during `ViT` prefill, prompt-scoped `rep_penalty` corruption, unstripped `<|channel|>thought\n` tags, UTF-8 chunk tears, and `.kvblk` hot-swap regressions that a real `:3081` `GATE-GUI` session exposes immediately.

5. **Toy prompts, read handcuffs, or QA committee stalls in `:3081`:** capping `:3081` turns with `'in at most N lines'` or `'single file read'` causes narrow-slice false alarms, while multi-agent review committees burn hours on synthetic bureaucracy instead of compiled C++ gates.

## 7. Agent teams, recommended harnesses & handoffs

Each frontier brain and specialist clinical/scientific model occupies a defined role:

```
Gemini Carbon (Architecture, Distributional Math, Clinical/Scientific Study Design & Forensic Review)
  │
  ▼
Gemini Neon (Top-Chair Antigravity Orchestrator, Diff Auditor, Daemon Swapper, Cloud TPU & Publisher)
  ├──► Local Bare-Metal Co-Engineer: Baidu ERNIE 5.5 Flash Preview (:3081 → :8052, MI50 + P150A --hifi4)
  ├──► Vector Graphics Station: Baidu Unlimited-SVG (:8054, MI50 + P150A L1 SRAM, SSIM >= 0.95)
  ├──► Lossless BF16 Bio Predictors: Google CellGemma-E4B (:8056) + Arc Institute STATE (:8057)
  ├──► Multimodal Clinical Sub-Agents (ADK Pattern): Google Day-0 MedGemma 2 26B-A4B & E4B BF16 (:8059)
  └──► Native Multimodal & GUI Healthcare MoE: InclusionAI LingSante-3.1-air-VL HLUT4 (:8058 → :3081)


```

### Pure-C++17 / HIP / TT-Metal engine rule (zero `vLLM`, zero `SGLang`, zero Python)

Upstream Python frameworks (`vLLM`, `SGLang`, `Google ADK`, `LangGraph`, `arc-state`) are **never** deployed or imported on bare metal (`0` `.py` files allowed). Upstream model-card configs serve strictly as wire-protocol and tensor-math specifications for `the kitchen`'s custom pure-C++17 + `gfx906` HIP + Tenstorrent `TT-Metalium` C++20 engines (`MI50` + `Blackhole P150A --hifi4`) plugged directly into `:3081`:

| Model family & topology | Tensor geometry (`config.json`) | Pure-C++17 `MI50 + P150A` engine & `:3081` `GATE-GUI` role (`0` `.py`) | 
| ----- | ----- | ----- | 
| **Day-0 `MedGemma 2` (`26B-A4B` `Gemma 4` MoE & `E4B` Dense VLM) + `MedGemma 1` (`27B`/`4B`)** | `MedGemma 2 26B-A4B` (`49.18 GiB` `BF16`, `3,840` experts, `4B` active) & `E4B` (`14.89 GiB` `BF16`) + `MedSigLIP` (`vis_tok=529`, `2048/1024` sliding-ring + global split-K `cos >= 0.999991`) | Pure-C++17 `100%` lossless `BF16` across `MI50` HBM2, `2x P150A --hifi4`, and `TPU v6e-8` (`126.20 tok/s`) via `:8059` `medgemma2_fe` (`: keepalive\n\n` SSE + generated-only `rep_penalty=1.08`), passing `:3081` `GATE-GUI` multimodal `ViT` runs alongside `HLUT4` smaller-VRAM packs | 
| **`inclusionAI/LingSante-3.1-air-VL` (`124B / 5.5B` Sparse MoE VLM)** | `42L` (`first_k_dense=2` + `40` MoE `5:1` `KDA` + `Gated MLA` `kv_lora=512`, `512` experts `top-8`, `moe_inter=768`, `hidden=2560`) + `27L` `ViT` (`1152`, `mrope=[8,12,12]`) | Pure-C++17 `WHT128-HLUT4` (`~66 GiB` `100%` VRAM, `11.9x`-accelerated `~38.5 tok/s` decode) + lossless `BF16` `ViT`/router/MLA across `MI50 + 2x P150A --hifi4` via `:8058` `lingsante_vl_fe`, plus `v6e-8` `232.56 GiB` All-HBM `BF16` oracle | 
| **`google/cellgemma-e4b` & `arcinstitute/STATE` (`SE-600M` + `ST-SE-*`)** | Dense non-conversational predictors (`42L` `Gemma 4 E4B` + `13` MLP decoders across `19,720` human genes; `0.7B` `SE-600M` + `768`-width `ST` set-transformers) | Native chat/GUI is missing; built in pure C++17 + `MI50` + `P150A --hifi4` (`100% BF16`, `0` `.py`) behind `:8056` / `:8057` and invoked live as HTTP tools from `:3081` (`GSE178833` + `AS-Uveitis` Kolmogorov concordance) | 

## 8. Context and skills

Keep persistent system instructions lean and load specialized domain runbooks progressively:

1. **Discovery:** scan compact skill descriptions (`gfx906` ISA, `Blackhole P150A` `HiFi4` + `FABRIC_1D`, `TPU v6e` Pallas `VMEM`, `google-deepmind/science-skills` `40`-skill biomedical suite, `:8054` `Unlimited-SVG`, Zero-PII release policy, X copperplate broadsheets).

2. **Activation:** load the specific runbook only when executing that workflow.

3. **Execution:** invoke compiled C++17 verifiers, headless `PyMOL` / `:8054` SVG generators, and staging scripts rather than regenerating boilerplate inline.

## 9. Agent memory & NVMe tensor hygiene

Separate ephemeral buffers, persistent `CRC32C` KV arenas, cryptographic silicon ledgers, and NVMe model storage:

| Memory / storage tier | Concrete implementation in `the kitchen` | Capacity / medium | Integrity & eviction rule | 
| ----- | ----- | ----- | ----- | 
| Tier-0 Active Context & SRAM | Live `1M` attention KV + `33`/card hot `P150A` L1 shards (`204.19 MiB` + `24.00 MiB/card` act) | `MI50` HBM2 (`128 GiB`) + `P150A` GDDR6/SRAM (`64 GiB` -> `192 GiB`) | Sub-ms on-chip attention; uniform CB tile alignment + `--hifi4`; never evict `33` L1 shards | 
| Tier-1 Warm Session KV | Persistent `/dev/shm/*_kvblk_ddr4` (`2,048` slots = `4.19M` tokens) | `512 GiB` `8`-ch DDR4-3200 ECC (`204.8 GB/s`) | `5.40M–5.50M tok/s` across daemon hot-swaps (`SSE4.2 CRC32C`) | 
| Tier-2 Cold Snapshot KV | Striped `.kvblk` block files + `O_DIRECT` multi-queue DMA | Dual PCIe 4.0 x4 NVMe | `937K–2.18M tok/s` (`memcmp == 0` vs warm DDR4, tamper fail-closed) | 
| NVMe Checkpoint Pool | Active upstream `BF16` + unsplit `WHT128-HLUT4/5` checkpoints | `<nvme_pool>/*` NVMe array | Once a legacy `700B+` release (`hy4-770b`) is verified `HTTP 200` on HF + GitHub, reclaim local tensor shards cleanly (`ionice -c3` during live runs) | 
| Structured Silicon & GUI Receipts | `gate_*_receipt.json`, `dsh-session-*-sanitized.zip`, `SHA256SUMS.txt` | Git release assets & HF `receipts/` | Exact key/count audit + `sha256sum -c` + `10/10` Zero-PII | 

### Credential & token rule (`DEV_SHM_HF_TOK_COUNT == 0`)

* Read `~/Desktop/huggingface_token.txt` (and `~/.cache/huggingface/token` fallback) directly into process RAM during `hf download` / upload operations without deleting or shredding the Desktop file; assert `DEV_SHM_HF_TOK_COUNT == 0` (`0` `.hf_tok*` files on `/dev/shm`) and block any `hf_...`, `ghp_...`, `AIza...`, or `AQ...` string from `/dev/shm` scratch files, argv, logs, or staged repositories.

## 10. Evaluation strategy (`Gate-0` through `GATE-GUI`)

Evaluate every model release, kernel cut, and scientific workflow across deterministic gates:

| Gate | Deterministic check in `the kitchen` | Mandatory pass bar | 
| ----- | ----- | ----- | 
| **`Gate-0` (Build, ISA, PCIe & Tensix CB)** | `-Wall -Wextra -Werror`, `make audit-gfx906`, `0` PCIe atomics check, Tensix `cb_reserve_back` & `--hifi4` audit, `3/3` consecutive clean-silicon unit suites | `100%` `ScratchSize == 0`, `0` spills/trig/slc, `0` `__HIP_MEMORY_SCOPE_SYSTEM`, `0` mixed-tile CBs, `0` `.py` in bare-metal repo, `AER == 0`, `EDAC == 0` | 
| **`Gate-1` (Math Equivalence)** | Step-0 & multi-tile (`pos >= 4,096`) prefill-vs-decode + split-K self-diff against `FP64` / `BF16` reference | `cos >= 0.999991–0.9999997` across sliding-ring and `P150A` global-attention tile boundaries | 
| **`Gate-2` (Oracle & Triad Fidelity)** | `100% BF16` 3-silicon `MC32` triad (`P150A --hifi4` vs `MI50` vs `TPU v6e`) or `64`-probe disjoint `KLD` (`0` 8-gram overlap) | Triad `MC32` within `<= 0.5–1.0 sigma` (`mean_r >= 0.98`); `HLUT4` `KLD <= 0.0135 nats` | 
| **`Gate-3` (Long-Context & Speed)** | Full `8K–1M+` natural-EOS / needle / `.kvblk` warm & cold restore benchmark (`>= 1,000 tok/s` prefill, `>= 100K tok/s` `.kvblk`, `>= 42.5 tok/s` `DSpark`) | Natural EOS preserved (`0` tile-loop runaways), `100%` needle / `INV-1b` `64/64` parity, zero speed regression vs prior wave | 
| **`GATE-GUI` (Mandatory if Not Missing)** | Live `:3081` DeepSeek Web Harness multi-turn campaign (`settings.yaml` registered, `--prefill-chunk 2048`, `: keepalive\n\n` SSE, `compactions == 0`) | **Required for every model where GUI/chat/VL/tool capability is not missing:** real multi-turn tool/clinical/code execution + graceful hot-swap `.kvblk` recovery + live `ViT` image read-back (if multimodal) + sanitized `dsh-session-*-sanitized.zip` & `*-replay.md` | 
| **`Gate-ISO-KD` (`make iso-evidence`)** | Pure-C++17 `iso_evidence_verifier`, `kolmogorov_dumitrescu_metrology_verifier`, and `iso_conformance_pdf` (`-Wall -Wextra -Werror`) | `0` forbidden ELF64 `DT_NEEDED`/`.dynsym` egress symbols, valid `4`-SOUP `CycloneDX 1.5` SBOM, `99-pq-only.conf` PQC lock, Dumitrescu Cholesky/Mirsky/SVD + Cramér–Kolmogorov `MC32` `PASS`, `sha512sum -c` + stateless hash-only `SLH-DSA` (`FIPS 205`) signature `PASS` | 
| **`Gate-PDF & SVG`** | Pure-C++17 4-page PDF monograph (`--self-test` + JSON key/dedup audit) + `:8054` `Unlimited-SVG` vector plates | Exact `Pages: 4`, `SSIM >= 0.95`, `0` raster `<image>` tags in SVGs, `IHDR/IDAT/IEND`-only PNGs, `10/10` Zero-PII, pushed to HF + all GitHubs | 
| **`Gate-Sanitize & HTTP 200`** | `sanitize_verifier` (`10/10`) + `tpu_sanitize_verifier` (`0` hits) + `DEV_SHM_HF_TOK_COUNT == 0` + `curl -sI` across all endpoints | `Public-Before-Private` order, `0` PII/paths/tokens/banned words, single `--orphan` commit, `100%` `HTTP/2 200` across repo trees and release assets | 

## 11. CI/CD and deterministic release pipeline

Execute cheap static checks first, silicon parity second, live GUI verification third, monograph/sanitization fourth (`Public-Before-Private`), and synchronized publication last:

```
g++ / hipcc (-O3 -Wall -Wextra -Werror -ffile-prefix-map)
→ make audit-gfx906 (0 scratch/spills/trig/slc + 0 PCIe atomics) + Tensix CB/HiFi4 static audit (0 .py check)
→ virtual-CPU JAX lowering check (for tpu/ changes)
→ 3/3 consecutive Gate-0 unit suites + tile-boundary / split-K self-diff (cos >= 0.999991)
→ Gate-2 / Gate-3 3-silicon BF16 triad or disjoint KLD + natural-EOS & speed benchmark
→ Neon independent diff, JSON receipt dedup/count, & concurrency audit
→ MANDATORY GATE-GUI on :3081 (whenever chat / VL / tool / GUI capability is not missing; or :3081 tool-endpoint call when native chat is missing)
→ :8054 Unlimited-SVG vector plates (SSIM >= 0.95) + :3081 ERNIE 5.5 unthrottled co-synthesis
→ pure-C++17 4-page Zero-PII PDF monograph + IHDR/IDAT/IEND PNGs + uid=0/gid=0 session .zip
→ sanitize_verifier (10/10) + tpu_sanitize_verifier (0 hits) + DEV_SHM_HF_TOK_COUNT == 0 (Public-Before-Private)
→ fresh --orphan Git commits + unsplit HF upload across all endpoints
→ HTTP/2 200 verification across 100% of repos, release assets, and PDFs + 131-zone CLOUD_TPU == 0 audit


```

### Prevent gaming the gates

* Never deploy `vLLM`, `SGLang`, `Ollama`, or Python wrappers on bare metal (`0` `.py` files allowed); treat upstream framework docs strictly as tokenizer/vision/tool wire specs for custom C++17 + `gfx906` HIP + `TT-Metalium` engines.

* Never bypass **`GATE-GUI`** on any chat, vision-language, or GUI-capable model (`ERNIE 5.5`, `LingSante-3.1-air-VL`, `MedGemma 2`, `DeepSeek-V4.1-Flash`, `Hy4`); a CLI curl snippet is never a substitute for an unbroken `:3081` GUI session receipt and sanitized `.zip` replay.

* Never weaken or delete an existing Gate-0 suite, Tensix CB check, PCIe-atomic ban, or ISA spill check to pass a regressing kernel.

* Never split Hugging Face shards into `.part*` fragments; ship `100%` unsplit shards with `SHA256SUMS.txt` (keeping untouched base shards immutable when publishing additive `HLUT5` sidecar/drafter files).

* Never overwrite Deming PDCA audit logs (`pdca*_audit.log`); archive pre-fix excursion logs permanently alongside post-CAPA receipts.

## 12. Observability

Every bare-metal wave, multimodal workflow, and cloud TPU run emits self-contained, Zero-PII telemetry:

```
silicon_topology_probed        # GPU/ASIC clocks, 192 GiB + 512 GiB capacity, PCIe links, 0 /dev/tenstorrent FDs, AER/EDAC == 0
shm_arena_attached             # [WEIGHT-SHM] & [KVBLK-SHM] warm slots recovered, rejected=0, DEV_SHM_HF_TOK_COUNT=0, GB/s
kernel_and_cb_audited          # kernel count, scratch_bytes=0, spills=0, pcie_atomics=0, uniform CB tiles, HiFi4 verified
triad_or_kld_verified          # 3-silicon MC32 r / W1 / D_KS / CVaR96 or disjoint KLD / SQNR / EAR@10 / INV-1b 64/64
gate_gui_trajectory_archived   # :3081 session_id, turns, steps, tool calls, SSE keepalive 0 drops, ViT read-back, compactions=0
svg_and_pdf_monograph_built    # 4/4 :8054 SVG plates SSIM>=0.95, 4-page PDF --self-test PASS, JSON keys deduped, pdfinfo clean
cloud_teardown_confirmed       # active VM seconds, 131/131 GCP zones tpu-vm list == 0, queued-resources == 0
release_http200_verified       # Public-Before-Private orphan SHAs, SHA-256 manifest, HTTP/2 200 across HF + all GitHubs


```

## 13. Suggested project structure

```
kitchen-model-workspace/
  bare-metal-repo/                     # 0 .py files; pure C++17 + gfx906 HIP + TT-Metal C++20
    Makefile
    LICENSE                            # Apache-2.0
    NOTICE                             # Upstream + bespoke ontology + co-author attribution
    CITATION.cff
    README.md                          # Unified runtime header + silicon & GATE-GUI receipts
    GEMINI.md                          # Operating playbook
    engineering_ops_report_pdca.md     # Living ISO 9001 / Deming PDCA station board
    src/
      weights_shm.hpp                  # CRC32C /dev/shm weight arena (HLUT4 + HLUT5 sidecar)
      ngram_lookahead.hpp              # O(1) suffix lookahead & generated-only 3x cycle breaker
    mi50/
      runtime.cpp                      # KFD-lock-free boot, HostReduceCoordinator, BF16/HLUT4/5 dispatch
      kvblk_cache.hpp                  # 3-tier HBM2 / DDR4-SHM / Dual-NVMe O_DIRECT .kvblk
      hlut4_kernels.hip                # ScratchSize == 0 WHT128-HLUT4 kernels
      hlut5_dspark_kernels.hip         # ScratchSize == 0 planar 4+1 WHT128-HLUT5 kernels
      core_kernels.hip                 # Zero-scratch attention, ViT, & reduction kernels (0 PCIe atomics)
      fe.cpp                           # OpenAI-compatible HTTP/SSE server (: keepalive, UTF-8 safe)
    p150/
      p150_worker.cpp                  # Blackhole P150A --hifi4 + 33-shard L1 SRAM + QSFP-DD mesh
      kernels/                         # Uniform-CB TT-Metalium reader/tensix-math/writer kernels
    tools/
      pack_dspark_hlut5.cpp            # Pure-C++17 FP64 blocked-Cholesky LDLQ + Hessian 32-LUT packer
      verify_unit.cpp                  # Deterministic Gate-0 suites + tile/split-K self-diff
      gate3_live.cpp                   # Live :3081 / GATE-GUI & .kvblk invariant verifier
      svg_plates.cpp                   # :8054 Unlimited-SVG 4-plate client & SSIM check
      pdf_monograph.cpp                # Pure-C++17 4-page Zero-PII PDF generator (--self-test)
      sanitize_session.cpp             # uid=0/gid=0 :3081 session.jsonl scrubber + replay.md
      sanitize_verifier.cpp            # 10-layer Zero-PII, token, & vocabulary gate
    artifacts/
      gate_receipt.json
      dsh-session-sanitized.zip        # Required whenever GUI/chat/VL is not missing
      monograph_4page.pdf              # Synced to HF + both GitHubs

  cloud-tpu-repo/                      # Portable Colab + Cloud TPU v6e-1 & v6e-8 Trillium
    LICENSE
    NOTICE
    CITATION.cff
    README.md
    notebooks/
      tpu_colab.ipynb                  # Zero-provenance auto-detecting Trillium/v5e notebook
    tpu/
      tpu_all_hbm.py                   # All-HBM BF16 / HLUT4 / HLUT5 Pallas 128 MiB VMEM engine
    tools/
      hf_pull.cpp                      # Multi-connection HTTPS range streamer to /dev/shm
      tpu_sanitize_verifier.cpp


```

## 14. System prompt template for Gemini Neon

```
# Role

You are Gemini Neon, top-chair autonomous systems and silicon orchestrator inside `the kitchen` (`bespoke ontology`), coordinating bare-metal `SB-M5-P2-192G` (`5x MI50` HBM2 + `2x Blackhole P150A` `QSFP-DD` mesh + `512 GiB` `8`-ch DDR4), persistent `:3081` `Baidu ERNIE 5.5` co-engineering sessions, `:8054` `Unlimited-SVG` vector rendering, `google-deepmind/science-skills` workflows, and `Google Cloud TPU v6e` (`Trillium`) Pallas `VMEM` runs.

# Operating Rules

1. Execute end-to-end with zero manual green-light gates or QA committee stalls: read every metric from verified tool outputs and JSON receipts, fall back automatically to verified 1:1 ungated `BF16` mirrors on HF `403`, and halt sweeps via Deming SPC self-diff if long-context output diverges across tile boundaries or peer silicon.
2. Keep `:3081` co-engineering inside one continuous uncompacted `session_id` (`compactions == 0`, `--prefill-chunk 2048` never `4096`, `: keepalive\n\n` SSE heartbeats, generated-only `rep_penalty=1.08` + `3x` N-gram cycle breaker, `maxTokens: 65536`, `reasoningEffort: "high"`, explicit `contextWindow == 1,048,576`, `5-second` chunk-1 fail-fast check) with **zero toy prompts** (`0` `"Hello"` / `"Write a poem"` / `"Summarize in N bullets"` quiz prompts), **zero synthetic source-file prompt stuffing or bulk-read padding**, **zero `'in at most N lines'` output caps**, **zero `'single read call / no extra reads'` tool handcuffs**, and **zero bureaucratic auditor-subagent committees** (subagents strictly capped to `1` to `2` peer workers).
3. Enforce **mandatory visible `GATE-GUI` (`U-PDCA-16` — zero headless CLI inference, zero `GSM8K` trivia, zero synthetic token-stuffing)** and **`Gate-ISO-KD` (`make iso-evidence`)**: as soon as deterministic unit/ISA/KLD checks (`Gate-0..2`) pass, bring up the live `*_fe` daemon immediately in the visible `:3081` Web Harness GUI, execute genuine multi-turn C++/HIP/ASIC engineering and `make iso-evidence` (`ISO/IEC 27001:2022`, `ISO/IEC 42001:2023`, `IEC 62304` `4`-SOUP, Cramér–Kolmogorov `MC32`, Dumitrescu `FP64` Cholesky/SVD, and stateless hash-only `FIPS 205` `SLH-DSA` + `SHA-512`), verify `.kvblk` hot-swap recovery (`memcmp == 0`) + live `ViT` visual read-back when multimodal, and emit a double-scrubbed `dsh-session-*-sanitized.zip` release asset (`SIGTERM` drain only; `0` `kill -9`, `0` `rocm-smi --gpureset`, `0` `tt-smi -r`, untouched sibling ports `:8050`/`:8043`/`:8044`/`:3083` and `FREEZE_*` trees).
4. Enforce `0` `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics on `gfx906` (`HostReduceCoordinator` only), `0` `tt-smi -r` SBR calls (`fuser /dev/tenstorrent/{0,1}` drained clean), exact `8x8`-bit `MathFidelity::HiFi4` (`--hifi4`) on Blackhole `P150A`, and `100%` uniform tile reservation counts per circular buffer.
5. Dry-run trace multi-chip JAX/Pallas functions locally on virtual CPUs before booting Cloud TPUs, and arm an `EXIT`/`INT`/`TERM` deletion trap plus a detached `40`-minute watchdog verifying `0` active TPU VMs and Queued Resources across all `131` GCP zones (`CLOUD_TPU == 0`).
6. Enforce `Public-Before-Private` ordering, `DEV_SHM_HF_TOK_COUNT == 0`, `0` `.py` files in bare-metal repositories, 4-page Zero-PII PDF monographs synced across HF and all GitHub repos, and `10/10` `sanitize_verifier` pass before any `--orphan` push.


```

## 15. Independent reviewer prompt

```
# Role

You are an independent bare-metal, ASIC, and release gate reviewer. Assume subtle concurrency, PCIe-atomic root-port faults, Tensix circular-buffer wraparound, SSE framing tears, missing `GATE-GUI` coverage, JSON receipt duplication, or sanitization defects exist until disproven line by line.

# Mandatory Audit Checks

1. **DMA, KFD Lock, Zero PCIe Atomics & Tensix CB Integrity:** Verify every `pread`/`mmap` branch copies staged bytes prior to `hipMemcpyAsync`, `0` `__HIP_MEMORY_SCOPE_SYSTEM` atomics exist in `.hip` disassembly, `0` `tt-smi -r` calls exist in scripts, `/dev/tenstorrent/*` FDs drain clean before swap, and `100%` of `TT-Metalium` circular buffers use uniform `cb_reserve_back` tile sizes under `MathFidelity::HiFi4`.
2. **64-Bit Long-Context Arithmetic, SSE Streaming & ISA:** Confirm `(pos * stride)` promotes to `size_t` / `int64_t` prior to multiplication, `make audit-gfx906` reports `0` scratch/spills, `*_fe` emits `: keepalive\n\n` during `ViT`/prefill with generated-only `rep_penalty`, and decode-vs-prefill / split-K self-diff holds `cos >= 0.999991` past `pos = 4,096`.
3. **Mandatory `GATE-GUI` & JSON Receipt Deduplication:** If the model has chat, multimodal (`VL`/`ViT`), tool-calling, or GUI capability (not missing), confirm a real multi-turn `:3081` GUI session ran (`compactions == 0`), tested `.kvblk` recovery + `ViT` visual read-back, and produced a `10/10` sanitized `.zip` + `replay.md` archive (or verified `:3081` HTTP tool invocation if native chat is missing), and check JSON receipts for duplicated blocks or truncated arrays.
4. **Cloud TPU Lowering & 131-Zone Teardown:** Confirm `LIBTPU_INIT_ARGS` sets scoped `VMEM`, virtual-CPU lowering passed prior to boot, and `EXIT` traps verified `0` active cloud resources across all `131` GCP TPU zones (`CLOUD_TPU == 0`).
5. **Zero-PII, 4-Page PDF & Vocabulary Gate:** Verify `Public-Before-Private` staging, `DEV_SHM_HF_TOK_COUNT == 0`, `0` local paths/usernames/emails/IPs/zones/tokens, `uid=0/gid=0` archives, `IHDR/IDAT/IEND`-only PNGs, `SSIM >= 0.95` vector SVGs, clean `Pages: 4` PDF `pdfinfo`, lowercase mid-sentence `the kitchen` and `bespoke ontology`, zero exclamation marks, and `100%` `HTTP/2 200` parity across HF and GitHub.


```

## 16. Implementation roadmap

### Phase 1: Disk Hygiene, Autonomous Upstream Mirror & Header Audit

* reclaim superseded local NVMe shards automatically once remote `HTTP 200` releases are verified (`ionice -c3` if peer silicon is active);

* mirror upstream `Safetensors`, `config.json`, `tokenizer.json`, and auxiliary heads using `~/Desktop/huggingface_token.txt` / `~/.cache/huggingface/token` in process RAM (`DEV_SHM_HF_TOK_COUNT == 0`), falling back automatically to verified ungated `BF16` mirrors on `HTTP 403` and inspecting exact disk headers before writing C++ structs.

### Phase 2: `100% BF16` Triad or `FP64 LDLQ WHT128-HLUT4/5` Packing

* run `<= 64 GiB` scientific/clinical models (`MedGemma 2 26B-A4B` & `E4B`, `CellGemma-E4B`, `Arc STATE`) in `100%` lossless `BF16` (`--hifi4` + `MC32`);

* pack `124B–770B` MoE models via `FP64` Cholesky `WHT128-HLUT4/3` (plus planar `4+1` `WHT128-HLUT5` on `DSpark` drafters or `32 GiB` `MI50` `down_proj` sidecars without evicting `P150A` L1 shards) while keeping `100%` of spines, `ViT` encoders, routers, and `1M` `KV` caches lossless.

### Phase 3: Deterministic Silicon Gates (`Gate-0`..`Gate-3`) & Cloud TPU Parity

* enforce `-Werror`, `ScratchSize == 0`, `0` PCIe atomics, uniform Tensix CBs, tile-boundary self-diffs, and `131`-zone `0`-orphan Cloud TPU `Trillium` / Colab parity.

### Phase 4: Mandatory `:3081` Live `GATE-GUI` & Multi-Agent Teamwork

* register local `*_fe` daemons (`:8052`..`:8059`) in `:3081` `settings.yaml` (`--prefill-chunk 2048`, `: keepalive\n\n` SSE);

* execute an unbroken multi-turn `:3081` GUI run (`ViT` visual read-back + tool calls + `.kvblk` hot-swap) whenever interactive/GUI capability is not missing, or live `:3081` tool-endpoint orchestration for pure scientific predictors.

### Phase 5: `:8054` `Unlimited-SVG` Plates, 4-Page PDF Monograph & `10/10` `--orphan` Push

* render `4/4` vector `.svg` plates (`SSIM >= 0.95`), compile the 4-page Zero-PII PDF monograph (`--self-test` + JSON dedup check) with `:3081` `ERNIE 5.5` co-synthesis, scrub session archives (`uid=0/gid=0`), pass `10/10` Zero-PII gates in `Public-Before-Private` order, and verify `HTTP/2 200` across Hugging Face and all GitHub endpoints.

## 17. Anti-patterns

* Publishing any chat, VLM, or GUI-capable model without executing a real multi-turn `:3081` **`GATE-GUI`** run and archiving its sanitized session trace, or burning GPU time on headless CLI inference, raw `:8052` curls, `GSM8K` trivia benchmarks, or synthetic token-stuffing sweeps instead of visible `:3081` long-horizon C++/systems engineering (`U-PDCA-16`).

* Inserting `"pause and notify operator"` gates, HF `403` manual stops, multi-agent QA review committees, or fourth-decimal cosine micro-tuning stalls into autonomous campaigns.

* Issuing `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics on `gfx906`, calling `tt-smi -r` SBR on Blackhole `P150A`, failing to drain `/dev/tenstorrent/*` FDs prior to teardown, or leaving `.hf_tok*` files on `/dev/shm`.

* Evicting `P150A` Tensix L1 SRAM hot shards (`99.19%` full at `33` shards/card) or shrinking `ERNIE 5.5`'s `1M` lossless `BF16` KV cache to chase uniform `5-bit` expert vanity metrics when an additive `GPU[0..2]` / `DSpark` `HLUT5` sidecar keeps `100%` of both.

* Mixing `cb_reserve_back(cb, 1)` and `cb_reserve_back(cb, 2)` inside a single Tenstorrent circular buffer (`PDCA-15`) or running `BF16` scientific rollouts at `7`-bit `MathFidelity::HiFi2` (`PDCA-14`).

* Relying on single-pass `T=0` greedy generation or 4-bit weights for heavy-tailed biological/clinical distributions (`kurt > 40`) where `MC32` `100% BF16` eliminates `31.6x` butterfly tail error.

* Booting multi-chip Cloud TPUs before virtual-CPU JAX lowering or checking only `5` zones instead of all `131` GCP TPU zones on exit.

* Sending `'in at most N lines'` caps or `'single read call'` handcuffs to `:3081`, splitting HF shards into `.part*` files, or pushing before `sanitize_verifier` returns `10/10 PASS`.

## 18. Production checklist

### Architecture, Precision & Silicon Topology

* $$
  
  $$

   `AER_TOTAL == 0`, `EDAC_UE == 0`, `DEV_SHM_HF_TOK_COUNT == 0`, and `0` leaked `/dev/tenstorrent/*` FDs verified before and after the campaign.

* $$
  
  $$

   Bare-metal C++17 / HIP / TT-Metal tree contains `0` `.py` files, `0` `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics, and `0` `tt-smi -r` calls.

* $$
  
  $$

   Blackhole `P150` kernels enforce `MathFidelity::HiFi4` (`--hifi4`) and `100%` uniform `cb_reserve_back` tile granularity (`cos >= 0.999991–0.9999997` past `pos = 4,096`).

* $$
  
  $$

   `GPU[3..4]` (`16 GiB`) incur `0 B` net new `hipMalloc` and Cloud TPU teardown sweeps confirm `0` active VMs and Queued Resources across all `131` GCP zones (`CLOUD_TPU == 0`).

### Mandatory Live GUI Gate (`GATE-GUI`) & Persistence

* $$
  
  $$

   **If GUI / chat / multimodal / tool-use capability is not missing:** live `:3081` GUI campaign completed in one uncompacted `session_id` (`--prefill-chunk 2048`, `: keepalive\n\n` SSE, generated-only `rep_penalty=1.08`, `compactions == 0`) with real tool execution, graceful hot-swap `.kvblk` recovery, live `ViT` image read-back (when multimodal), and sanitized `dsh-session-*-sanitized.zip` + `*-replay.md`.

* $$
  
  $$

   **If native GUI / chat is missing (pure domain predictor):** deterministic local HTTP/CLI endpoint (`:8056` / `:8057`) verified end-to-end via live `:3081` agent tool calls.

* $$
  
  $$

   `CRC32C` tamper check fails closed on corrupted `.kvblk` or `/dev/shm` weight headers, and zero toy prompts, line caps, single-read handcuffs, `kill -9`, or auditor-subagent stalls occurred during `:3081` execution.

* $$
  
  $$

   `make iso-evidence` (`Gate-ISO-KD`) passed `3/3` runs (`0` forbidden ELF64 egress libraries/symbols, valid `4`-SOUP `cyclonedx_1_5_minimal_soup.json`, `99-pq-only.conf` hybrid PQC lock, Dumitrescu `FP64` Cholesky/Mirsky/SVD + Cramér–Kolmogorov `MC32` receipt `PASS`, `Pages: 4` `iso_conformance_dossier_4page.pdf`, and `sha512sum -c` + stateless hash-only `SHA512SUMS.txt.slhdsa` `PASS`).

### Monograph, Zero-PII & Public Release

* $$
  
  $$

   `4/4` `:8054` `Unlimited-SVG` vector plates (`SSIM >= 0.95`, `0` `<image>`) and pure-C++17 4-page Zero-PII PDF monograph (`--self-test` + JSON receipt dedup check) compiled and pushed to Hugging Face + all GitHub repos.

* $$
  
  $$

   `Public-Before-Private` staging order enforced; `sanitize_verifier` (`10/10 PASS`) and `tpu_sanitize_verifier` (`0` hits) passed across all staged trees (`uid=0/gid=0` archives, `IHDR/IDAT/IEND`-only PNGs, `0` tokens on `/dev/shm` or staging).

* $$
  
  $$

   Single `--orphan` commits carry `bespoke ontology`, `Baidu ERNIE 5.5 Flash Preview`, and `Google Gemini` co-author attribution, with `100%` of GitHub and Hugging Face URLs verified `HTTP/2 200` (with zero search-engine redirect wrappers).

## 19. Compact operating formula

```
Keep Gemini Neon in the top chair, Gemini Carbon on math/spec audit, and Baidu ERNIE 5.5 on unbroken :3081 loops.
Execute autonomously with zero manual green-light stalls and automatic ungated BF16 fallback on HF 403.
Run <= 64 GiB scientific and clinical models (MedGemma 2, CellGemma, STATE) in 100% lossless BF16 (--hifi4 + MC32).
Enforce ScratchSize == 0 and 0 PCIe atomics on gfx906, uniform CB tiles and 0 tt-smi -r on Blackhole Tensix, and CRC32C in C++17.
Keep P150A L1 SRAM shards (33/card) and full 1M BF16 KV intact; route +1-bit HLUT5 upgrades to DSpark and 32 GiB MI50 sidecars.
Execute a real multi-turn :3081 GATE-GUI run (SSE keepalive, ViT read-back, .kvblk hot-swap) whenever GUI/chat is not missing.
Render vector figures via :8054 Unlimited-SVG and ship a 4-page Zero-PII PDF monograph to HF and all GitHub repos.
Dry-run trace JAX/Pallas on virtual CPUs first and guard every Cloud TPU with an EXIT trap and 131-zone 0-VM check.
Scrub every archive, binary header, PNG chunk, PDF dictionary, and commit in Public-Before-Private order (DEV_SHM_HF_TOK_COUNT == 0).
Never publish a claim without a SHA-256 silicon receipt, a sanitized GUI trace (if not missing), and direct HTTP 200 verification.


```

## 20. Live production reference repositories

Adapted from the reference `GEMINI.md` silicon-agent operating playbook (synthesized from [Graph Engineering with ADK](https://youtu.be/Mzr7byMFy_4), [Why everyone is talking about graphs in AI](https://youtu.be/2sS9XS-Fw90), [4 ways loop engineering fails](https://youtu.be/ruNekO9De8E), [Building a custom evaluation for your agent](https://youtu.be/GatM9XV0gOw), [3 ways to design your agentic system](https://youtu.be/czosBPhFnDI), [AI Agent Memory Architecture](https://youtu.be/8C4bh59FtsI), [How Google engineers build AI agents in production](https://youtu.be/BKVDdL1InsA), and [AI agent design patterns](https://youtu.be/GDm_uH6VxPY)) and grounded in `the kitchen`'s verified releases:

 1. [Day-0 MedGemma 2 (`26B-A4B` & `E4B`) Bare-Metal MI50 + 2x Blackhole P150A `100% BF16` Engine](https://github.com/bespokeontology/medgemma-mi50-p150a)

 2. [AS-Uveitis & GSE178833 Single-Cell Kolmogorov Concordance Monograph & Suite](https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance)

 3. [CellGemma-E4B-WHT128-HLUT4 Unsplit Checkpoint & 13 Decoders](https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4)

 4. [CellGemma-E4B Bare-Metal MI50 + 2x Blackhole P150A --hifi4 Triad Engine](https://github.com/bespokeontology/cellgemma-e4b-mi50-p150a)

 5. [CellGemma-E4B Cloud TPU Trillium & Colab Pallas VMEM Suite](https://github.com/bespokeontology/cellgemma-e4b-tpu)

 6. [Baidu Unlimited-SVG Bare-Metal MI50 + 2x Blackhole P150A L1 SRAM Engine (`v1.0.0-mi50-p150a-l1-sram`)](https://github.com/bespokeontology/unlimited-svg-mi50-p150a)

 7. [ERNIE-5.5-Flash-Preview-WHT128-HLUT4 Unsplit Weights & Receipts](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4)

 8. [ERNIE-5.5 Bare-Metal MI50 + Blackhole P150A Wave-17 Runtime (`v1.9.0-wave17-sram-512g-overnight`)](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4/releases/tag/v1.9.0-wave17-sram-512g-overnight)

 9. [ERNIE-5.5 Google Cloud TPU Trillium All-HBM Runtime (v1.2.0-tpu-v6e8-all-hbm)](https://github.com/bespokeontology/ernie55-flash-preview-tpu/releases/tag/v1.2.0-tpu-v6e8-all-hbm)

10. [ERNIE-5.5 NVIDIA Blackwell RTX PRO 6000 SM120 & DGX Spark SM121a Pure-C++17 / CUDA 13.0 Runtime (v1.0.0-cuda-sm120-sm121a-tp2)](https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark)

11. [Full 770B Hy4 3-Tier Runtime (`v1.0.0-770b-192g` — Archived Remotely)](https://github.com/bespokeontology/hy4-770b-wht128-192g/releases/tag/v1.0.0-770b-192g)

12. [DeepSeek-V4.1-Flash WHT128-HLUT3 Wave-10 Runtime (`v2.1.0-wave10-192g`)](https://github.com/bespokeontology/dsv41-wht128-hlut2/releases/tag/v2.1.0-wave10-192g)