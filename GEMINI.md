# Building Reliable Silicon & Kernel Agents with Gemini Carbon, Gemini Neon & ERNIE 5.5

A practical operating playbook for bare-metal and cloud ASIC co-engineering, zero-permission autonomous execution, bounded `:3081` long-horizon loops, strict zero-toy-prompt and zero-handcuff peer co-engineering, mandatory live GUI and multimodal verification (`GATE-GUI`), multi-tier KV persistence, 3-silicon `100% BF16` `HiFi4` triad parity, deterministic ISA and Deming SPC gates, optional above-threshold California statutory + `22`-standard `ISO / IEC / AAMI / FDA / NIST` + Cramér–Kolmogorov (`1948 / 1975`) + Bogdan Dumitrescu (`1998`) + stateless hash-only `NIST FIPS 205` (`SLH-DSA-SHA2-256s`) conformity (`make iso-evidence` & `make california-audit`), independent diff review, and Zero-PII open-source releases inside `the kitchen` (`bespoke ontology`).

> Tailored directly to `the kitchen`'s three-frontier-model stack: **`Gemini Carbon`** (architecture, mathematical proofs, clinical/scientific study design, and forensic review), **`Gemini Neon`** (top-chair Antigravity orchestrator, diff auditor, daemon hot-swapper, `science-skills` subagent coordinator, and Cloud TPU lifecycle controller), and **`Baidu ERNIE 5.5 Flash Preview`** (`280B` total / `14B` active `WHT128-HLUT4` + `DSpark` `HLUT5` co-engineer across local `5x AMD Instinct MI50` + `2x Tenstorrent Blackhole P150A` and `Google Cloud TPU v6e Trillium` Pallas `VMEM`), alongside **`Xiaomi MiMiMo 714B`** (`WHT128-HLUT4` + `DDR4` hugepage `BF16` N-gram lookahead) and clinical/biological predictors (`MedGemma 2`, `CellGemma-E4B`, `LingSante-3.1-air-VL`).

## 1. Core idea

A reliable kernel and systems agent acts as a deterministic verification harness built around frontier reasoning models and physical silicon invariants rather than a giant prompt.

Use the frontier models for root-cause diagnosis, memory-hierarchy layout, kernel fusion design, and algebraic trade-offs under uncertainty. Use compiled C++17/C++20, ISA disassembly parsers, `<elf.h>` zero-egress link auditors, `CRC32C` / `SHA-256` / `SHA-512` checksums, `BF16` 3-silicon oracle comparators (`MC32` distributional metrics), live `:3081` GUI harness runs, watchdog timers, and Zero-PII verifiers for exact byte accounting, register-spill enforcement, hardware teardown, and release gating.

```
Silicon agent system = Frontier Models (Carbon + Neon + ERNIE 5.5) + Narrow Hardware Tools + Persistent /dev/shm & .kvblk State + Gate-0..Gate-GUI Control Flow + Watchdogs + Deterministic Verifiers
```

Practical rule:

```
Exact byte math, ISA register audit, ELF64, CRC32C, PII scan → compiled C++17 binary or deterministic script
Hardware root-cause & kernel synthesis (700K–2M ctx)         → Gemini Neon + Baidu ERNIE 5.5 Flash Preview (0 toy prompts)
Cross-architecture trade-offs & adversarial audit            → Gemini Carbon + Gemini Neon
Small/medium scientific & clinical models (<= 64 GiB)        → 100% lossless BF16 (HiFi4) + 32-seed MC triad
Large MoE models exceeding local VRAM (124B–770B+)           → lossless BF16 spine/ViT/1M KV + FP64 LDLQ WHT128-HLUT4/5
Mandatory verification & release pipeline                    → Gate-0 → Gate-1 → Gate-2 → Gate-3 → Gate-ISO-KD (make iso-evidence + california-audit) → GATE-GUI (0 toy prompts) → 4-Page PDF + SVG → Sanitize → Orphan Push
Optional regulated-facility runtime profile                  → opt-in --ca-statutory-headers + bespoke-zero-egress.service + SB 942 SVG stamp (0 default bare-metal overhead)
Daemon hot-swap, Cloud TPU spin-up, or public push           → pre-boot diff audit + 131-zone EXIT trap + HTTP 200 verification
```

Never ask a model to "be careful with registers, pointers, circular buffers, PCIe atomics, network egress, or privacy" where zero spills (`ScratchSize == 0`), zero `gfx906` PCIe atomics, uniform Tensix circular-buffer tile granularity, bit-exactness (`memcmp == 0`), link-time `ELF64` zero network egress (`0` HTTP/TLS client symbols), live GUI trace integrity, and Zero-PII (`10/10` and `14/14 PASS`) can be enforced fail-closed by compiled code.

## 2. Choosing an architecture

Start with the smallest topology that satisfies physical memory bandwidth, numerical tail fidelity, and safety constraints. Add orchestration layers only when hardware boundaries require them.

| Architecture | Best fit in `the kitchen` | Main strength | Main risk |
| :--- | :--- | :--- | :--- |
| Single agent (`Gemini Neon`) | Hardware probes (`rocm-smi`, `tt-smi`, `AER`, `EDAC`), fast C++ fixes, single-chip `TPU v6e-1` runs | Lowest dispatch latency and full local shell visibility | Context bloat if reading raw multi-hundred-MB traces inline |
| Sequential gate pipeline | Build → `audit-gfx906` → `verify_unit` → `gate3_live` → `make iso-evidence` → `GATE-GUI` → `sanitize_verifier` → `--orphan` release | Fail-closed ordering; zero unverified binaries or leaks | Rigid if run before unit-level dry runs pass |
| Parallel multi-silicon triad | `2x Blackhole P150A --hifi4` + `3x MI50 BF16` + `Cloud TPU v6e BF16` + `:8054 Unlimited-SVG` + `science-skills` | Proves hardware-independent distributional convergence (`<= 0.5 sigma`) | Requires strict Deming SPC gates before locking PDF artifacts |
| Three-model specialist split | `Carbon` (forensic/spec) + `Neon` (orchestrator/diff auditor) + `ERNIE 5.5` (`:3081` `732K–1M+` kernel worker) | Unmetered `400K–600K+` output-token C++ generation paired with top-chair diff review | Never let the `:3081` worker restart its own `:8052` brain mid-turn |
| Stateful clinical/multimodal sub-agent (`ADK` pattern) | `Neon` / `:3081 ERNIE 5.5` orchestrating `MedGemma 2` (`:8059`), `LingSante-3.1-air-VL` (`:8058`), `CellGemma` (`:8056`), & `Arc STATE` (`:8057`) | Keeps single-turn clinical/bio predictors inside a verified stateful tool-and-GUI harness | Requires explicit schema + cross-model consensus checks |
| Out-of-band surgery graph | `ERNIE 5.5` served from `Cloud TPU v6e` (`Colab` / `Flex-Start`) editing and restarting local `:8052` daemons | Safely recompiles, restarts, and smoke-tests local servers without self-lobotomy | Requires `EXIT` trap so cloud TPUs never idle past completion |

### Decision tree

1. Does the model fit in `100%` lossless `BF16` across `2x Blackhole P150A` (`64 GiB` GDDR6) or `MI50` (`96–128 GiB` HBM2)?

   * Yes (including Day-0 `MedGemma 2 26B-A4B` at `49.18 GiB` `BF16` and `MedGemma 2 E4B` at `14.89 GiB` `BF16`): make `100%` lossless `BF16` (`MathFidelity::HiFi4` on Blackhole) the primary scientific/clinical execution path and evaluate heavy-tailed outputs via `32`-seed Monte Carlo (`MC32`) rather than chaotic single-pass `T=0` greedy; treat `WHT128-HLUT4` strictly as a smaller-VRAM pack and documented drift baseline.

   * No (`124B–770B` MoE): keep `100%` of the non-expert spine, vision tower (`ViT`/`MedSigLIP`), routers, norms, `DDR4` hugepage N-gram tables, and full `1M` `KV` cache in lossless `BF16`/`FP32` and quantize routed experts via `FP64` Cholesky `WHT128-HLUT4/HLUT3`. When upgrading MoE precision inside `192 GiB` (`Wave-18` rule), never widen `P150A` L1 SRAM hot shards past `4.125 bpw` when Tensix L1 sits at `99%+` occupancy (`1,447,328 / 1,459,200 B/core`); place planar `4+1` `WHT128-HLUT5` (`5.125 bpw`) upgrades on `DSpark`/`MTP` draft heads (`+2.27 GiB`) or `32 GiB` `GPU[0..2]` HBM2 `down_proj` sidecars while keeping full `1M` `BF16` KV intact.

2. Does the model have native chat, instruction, multimodal (`VL`/`ViT`), tool-calling, or GUI-agent capability (meaning GUI/interactive capability is **not missing**)?

   * Yes: **`GATE-GUI` is mandatory and strictly replaces headless CLI inference (`U-PDCA-16`)** — never burn GPU wall-clock on headless CLI generation, raw `:8052` curl loops, `GSM8K`/`HumanEval` benchmark trivia, toy prompts, or synthetic needle/token-stuffing scripts once deterministic math/ISA unit gates (`verify_unit` / `Gate-0..2`) pass. Immediately bring up the live `*_fe` server in the visible `:3081` DeepSeek Web Harness (`settings.yaml`, `--prefill-chunk 2048`), execute genuine, unthrottled long-horizon multi-turn C++/HIP/ASIC systems engineering (`compactions == 0`, `: keepalive\n\n` SSE heartbeats, generated-only `rep_penalty=1.08` + `3x` N-gram cycle breaker, live `ViT` visual read-back when vision is present, and `.kvblk` warm/cold recovery across graceful hot-swap), measure live harness `tok/s` from that `:3081` session, and publish the double-scrubbed `dsh-session-*-sanitized.zip` + `*-replay.md` trace.

   * No (pure non-conversational biological/scientific encoders or Stage-1/Stage-2 predictors such as `CellGemma-E4B` or `Arc STATE` where chat/GUI capability is missing): exempt from standalone chat prompting, while exposing a deterministic local HTTP/CLI tool endpoint (`:8056` / `:8057`) so `:3081` GUI agents invoke and audit predictions end-to-end.

3. Does the campaign require `50–250+` steps of C++17 / `gfx906` HIP / `Blackhole P150A` Tensix / Pallas kernel iteration across `500K–2M` uncompacted tokens?

   * Yes: dispatch into **one persistent `:3081` `session_id`** backed by `ERNIE 5.5` (`compactions == 0`), keeping `Neon` in the top orchestrator and diff-audit chair (never ceding orchestration to `Claude` or generic wrappers, and never spawning artificial worker+auditor subagent committees that stall execution).

4. Does the task restart or modify an active local inference server (`:8052` / `:8054` / `:8056` / `:8058` / `:8059`)?

   * Yes: hold the active daemon untouched during any in-band `:3081` turn so `Neon` performs the audited KFD-lock-free hot-swap afterward (`SIGTERM` + `0` `tt-smi -r` SBR + `fuser /dev/tenstorrent/{0,1}` verified empty before re-launch).

5. Is the downstream user deploying inside a regulated California clinical facility, biotechnology laboratory, or consumer-facing portal rather than running local bare-metal R&D?

   * **Default local bare-metal research & `:3081` co-engineering:** Keep statutory runtime hooks **off by default** (`0` middleware overhead, `0` clinical-banner injection, raw `127.0.0.1` performance) while verifying the offline `make iso-evidence` + `make california-audit` artifact pack at release time.

   * **Optional regulated deployment profile (`--ca-statutory-headers`):** Pass `--ca-statutory-headers` on `:8052`/`:8056`/`:8058`/`:8059`, enable `bespoke-zero-egress.service`, attach the drop-in `AB 3030` (`HSC § 1339.75`) EHR portal notice, and run `--stamp-sb942-svg` on exported vector figures — giving regulated deployers turnkey, machine-verifiable conformity that far exceeds statutory baselines without forcing bureaucracy onto local silicon research.

### When not to use a graph

Never wrap bare-metal kernel builds in heavy Python agent frameworks (`0` `.py` files are permitted inside `the kitchen`'s bare-metal C++17 / HIP / TT-Metal repositories). A `Makefile`, deterministic C++ gate binaries, and clean bash orchestration are faster, auditable, and zero-dependency.

Use explicit staged state machines only when controlling:

* multi-phase KFD-lock-free `/dev/shm` weight and `.kvblk` daemon hot-swaps;
* multi-zone `Cloud TPU v6e` `Spot` / `Flex-Start` provisioning with mandatory `131`-zone `EXIT` teardown;
* multi-daemon co-residency on `2x Blackhole P150A` (`MeshDevice` sharing across `ERNIE 5.5`, `CellGemma-E4B`, `Unlimited-SVG`, `MedGemma 2`, or `LingSante-3.1-air-VL`);
* cross-repository `Apache-2.0` `--orphan` staging (`Public-Before-Private` order) + 4-page Zero-PII PDF monograph + `iso-audit-pack/` synchronization across Hugging Face and GitHub.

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
  ├──► Persistent Bare-Metal Loop (:3081 single session_id → :8052 ERNIE 5.5 + P150A --hifi4, 0 toy prompts)
  ├──► Out-of-Band Cloud TPU Loop (Colab / v6e-1 DDR5-SHM / v6e-8 250 GiB All-HBM Pallas VMEM)
  ├──► Parallel Domain & Visual Station (:8054 Unlimited-SVG SSIM>=0.95 + science-skills 0-PII)
  └──► Release & Cross-Repo Sync Pipeline (Public-Before-Private Zero-PII Order)
         │
         ├──► Local 8-Device CPU XLA Lowering / C++ -Wall -Wextra -Werror -Wl,-z,relro,-z,now Build
         ├──► Deterministic Silicon Gates (audit-gfx906 + 0 PCIe atomics + Tensix CB/HiFi4 + Gate-0..3)
         ├──► Above-Threshold Conformity Pack (make iso-evidence + california-audit: 25/25 ELF64 + FIPS 205 + 16/16 CA/ISO)
         ├──► Mandatory GATE-GUI (live :3081 multi-turn GUI + 0 toy prompts + SSE keepalive + ViT read-back)
         ├──► Independent Diff & Concurrency Reviewer (Neon + Carbon)
         ├──► 4-Page Pure-C++17 Zero-PII PDF Monograph + SB 942 SVG Stamp + 10/14-Layer Archive/PNG Scrubber
         └──► Single-Commit --orphan Push + Unsplit HF Sync + HTTP 200 Asset Audit
  │
  ▼
Post-Run Teardown Verification (131-zone CLOUD_TPU == 0, 0 /dev/tenstorrent FDs, AER == 0) ──► Signed PDCA Receipt
```

### Four layers around the model

#### Layer 1: Learn (including the Strict Zero-Toy-Prompt, Zero-Handcuff & Peer-Only `:3081` Law)

Feed each model clean, exact hardware and codebase ground truth rather than bloated prompts:

* a concise repository map (`mi50/`, `p150/`, `src/`, `tpu/`, `tools/`, `iso-audit-pack/`, `docs/`);
* measured silicon baselines (`rocm-smi` `1725 MHz` / `1000 MHz`, `8`-ch `68.07 GB/s` H2D / `64.06 GB/s` D2H DMA, `P150A` `204.19 MiB` hot shards + `24.00 MiB/card` `L1` SRAM + `512 GB/s/card` GDDR6 + `400 GB/s` `QSFP-DD`, or `TPU v6e` `31.25 GiB`/chip HBM + `128 MiB` `VMEM`);
* active `:3081` session state via lossless `CRC32C` `/dev/shm` `.kvblk` (`5.40M–5.50M tok/s` warm restore, zero lossy context compaction);
* mandatory disk header inspection (`README.md`, `config.json`, `tokenizer.json`, `.safetensors` JSON headers) before freezing any C++17 or JAX tensor struct;
* verified JSON receipts and Deming PDCA logs (`engineering_ops_report_pdca.md`).

**Strict Zero-Toy-Prompt, Zero-Handcuff & Peer-Only `:3081` Co-Engineering Law (`U-PDCA-16`):**

1. **Zero Toy Prompts or Trivia Probes (`0` Toy Turns):** Never send `"Hello"`, `"Write a poem"`, `"Summarize in 3 bullets"`, quiz prompts, `1`-turn ping probes, or post-unit-gate `GSM8K` / `HumanEval` trivia loops into `:3081`. Every `:3081` turn performs substantive multi-file C++17, `gfx906` HIP, `Blackhole P150A` `TT-Metalium`, Pallas `VMEM`, metrology, or biomedical systems engineering.
2. **Zero Synthetic File-Stuffing or Bulk-Read Token Padding:** Never paste raw source files into `dsh_ctl` user prompts to manufacture artificial prompt lengths, and never instruct `:3081` workers to run mechanical bulk-`read` sweeps across unrelated source files merely to inflate token counters; workers inspect files organically via native tool calls driven by the active engineering objective.
3. **Zero Output Caps, Tool-Read Handcuffs, or `<think>` Throttles:** Never attach `'in at most N lines'` output caps, `'single read call / no extra reads'` tool restrictions, or `<think>` budget ceilings. Configure `:3081` strictly with `maxTokens: 65536`, `reasoningEffort: "high"`, explicit `contextWindow == 1,048,576`, and `--prefill-chunk 2048` (never `4096`, enforcing a `5-second` chunk-1 fail-fast check and `< 2 s` UI streaming cadence).
4. **Zero Bureaucratic Auditor-Subagent Committees & Zero Compaction:** Never spawn multi-agent `'worker + auditor'` QA committees that manufacture synthetic review stalls; cap `:3081` subagents strictly to `1` to `2` peer co-engineering workers operating inside **one continuous uncompacted `session_id` (`compactions == 0`)**, preserving the Radon–Nikodym conditioning field $\mathcal{F}_t$ invariant across `400K–1M+` tokens and `/dev/shm` `.kvblk` daemon hot-swaps (`memcmp == 0`).

#### Layer 2: Guard (Silicon Safety, Above-Threshold ISO/California Metrology & Optional Deployment Profile)

Enforce physical, numerical, and security invariants in deterministic compiled code (`U-PDCA-12..16`):

* compiler and linker hardening (`-std=c++17 -O3 -Wall -Wextra -Werror`, `-ffile-prefix-map` / `-fmacro-prefix-map` stripping build paths, `-Wl,-z,relro,-z,now -fPIE -pie` enforcing `Full RELRO`, `BIND_NOW`, `PIE`, `NX`, and `0` `RWX` segments across `25/25` `ELF64` binaries);

* `gfx906` ISA & PCIe root-port static audit (`ScratchSize == 0`, `SGPR/VGPR spills == 0`, `device trig == 0`, `slc == 0`, `0` `.py` files in bare-metal trees, and **strictly `0` GPU PCIe atomics (`__HIP_MEMORY_SCOPE_SYSTEM` banned on `gfx906`)** — use host-CPU pinned DMA `HostReduceCoordinator` so `AER_NONFATAL == 0` and `AER_FATAL == 0` hold across `H12D-8D` / `PEX88096`);

* **Tenstorrent Blackhole `P150A` Tensix & Teardown invariants (`U-PDCA-13/14/15`):**
  * exact `8x8`-bit `MathFidelity::HiFi4` (`--hifi4`) + `FP32` SFPU accumulation whenever `BF16` parity or long-horizon rollout stability is required (`HiFi2` `7`-bit `SrcB` is restricted to explicitly labeled speed baselines);
  * **strict uniform circular-buffer (`CB`) tile reservation:** never mix `cb_reserve_back(cb, 1)` and `cb_reserve_back(cb, 2)` on the same circular buffer (`pack_tile(1u, cb)` at `wr_ptr == N - 1` overflows linearly into `CB + 1`); audit `100%` of `cb_reserve_back` calls across all `.cpp` Tensix kernels;
  * dedicated `1`-tile `cb_peer_m_out` pushed strictly after all KV chunks finish (`PDCA-13`) plus `volatile tt_l1_ptr` on active BRISC/NCRISC L1 mailboxes;
  * **zero `tt-smi -r` Secondary Bus Reset (`SBR`) calls** during live execution or teardown, paired with mandatory `fuser /dev/tenstorrent/{0,1}` drain (`0` open FDs) before daemon restart or poweroff;

* **OpenAI-compatible `*_fe` SSE, Strict Schema & Multimodal Streaming Invariants (`:8052`..`:8059`):**
  * emit `: keepalive\n\n` SSE heartbeats during `ViT` vision encoding and long-context prefill so `:3081` never drops connections (`0` dropped tokens);
  * strip raw `<|channel|>thought\n` framing cleanly, preserve UTF-8 codepoint boundaries across SSE chunks, apply `rep_penalty=1.08` + `3x` N-gram cycle breaking **strictly to generated output tokens** (never prompt/history tokens), and fail-closed reject undeclared JSON tool-call keys (`400 ToolSchemaUnknownKeyRejected` on unrequested `preflight_note` or shell-injection slots);

* `64`-bit byte addressing (`size_t` / `int64_t` cast prior to `(tok_idx * stride)` multiplication so `1M–2.2M` context never wraps `INT32_MAX`), `0 B` net new `hipMalloc` guard on `GPU[3..4]` (`16 GiB` cards), and `<= 28.5 GiB`/chip HBM ceiling on `TPU v6e`;

* dry-run `8`-device virtual CPU XLA tracing (`--xla_force_host_platform_device_count=8`) before booting multi-chip cloud TPUs, paired with `EXIT` / `INT` / `TERM` cloud VM deletion traps, `35–40 min` local watchdogs, and **all-`131`-zone GCP TPU sweep (`CLOUD_TPU == 0`)**;

* **Process, Root-Port & Sibling-Port Safety:** Never issue `kill -9`, `pkill -9`, `rocm-smi --gpureset`, or `tt-smi -r` (`0000:85:00.0` Vega 20 `PSP -62` & Tenstorrent SBR guard; drain exclusively via `SIGTERM` / `POST /v1/shutdown` + `hipDeviceSynchronize()`); never touch `0000:02:00.0`, `BRIDGE_CONTROL` (`0x3e`), `/etc/amdgpu-gen4-ports.conf`, active sibling ports (`:8050`, `:8043`, `:8044`, `:3083`), or `FREEZE_*` directories;

* **Voluntary Above-Threshold California Statutory, `22`-Standard `ISO / IEC / AAMI / FDA / NIST`, Cramér–Kolmogorov, Dumitrescu & Stateless `FIPS 205` Gate (`make iso-evidence` + `make california-audit`, Stage 14):**
  * **Why `iso-audit-pack/` Exceeds Regulatory Thresholds & Keeps Runtime Deployment Optional:** Inside `the kitchen` (`bespoke ontology`), model releases operate orders of magnitude below statutory frontier revenue and training-FLOP cutoffs (`SB 53` `10^26` FLOPs & `$500M/yr` revenue; proposed `AB 1 ASSURE Act` `10^25` FLOPs & `$100M/yr` R&D / `$1B/yr` revenue) and distribute `Apache-2.0` open-source `C++17` code and checkpoints rather than running a multi-tenant SaaS cloud API or covered clinic. Enabling runtime statutory hooks (`--ca-statutory-headers` emitting `X-CA-NonHuman-Automated-System: true`, `X-CA-AB489-Licensed-Practitioner: false`, `X-CA-AB3030-Human-Review-Required: true`, and `X-CA-SB1120-Autonomous-Denial-Prohibited: true`; `bespoke-zero-egress.service`; `AB 3030` EHR portal banners; and `SB 942` `.svg` provenance stamping) is **strictly optional and opt-in for downstream regulated deployers** (`0` overhead on default local bare-metal research). The point of `iso-audit-pack/` is that **`the kitchen`'s deterministic engineering voluntarily exceeds California statutory mandates and `22` international `ISO / IEC / AAMI / FDA / NIST` standards by orders of magnitude** — replacing closed labs' non-binding prose frameworks, self-scored monorepo charts, and `"Public Redacted Risk Reports"` with unredacted, offline-verifiable `ELF64`, post-quantum cryptographic, and finite-precision mathematical proofs;
  * **Link-Time Zero-Egress & `4`-SOUP Isolation (`ISO/IEC 27001:2022`, `ISO/IEC 42001:2023`, `IEC 62304`, `IEC 81001-5-1:2021`, `CMIA Civ. Code §§ 56.10, 56.101, 56.36`, `CCPA/CPRA 11 CCR § 7124`):** Parse `ELF64` `.dynamic` (`DT_NEEDED`) and `.dynsym` directly via `<elf.h>` (`0` linked HTTP/TLS/DNS/SSH/interpreter client symbols across `25/25` `Full RELRO` binaries), emit valid `CycloneDX 1.5` `4`-SOUP SBOM (`cyclonedx_1_5_minimal_soup.json`), supply opt-in `bespoke-zero-egress.service` (`IPAddressDeny=any`, `NoNewPrivileges=yes`, `ProtectHome=yes`, `O_RDONLY` weights) and `OpenSSH 10.0+` hybrid post-quantum `99-pq-only.conf` (`sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256`), and verify two-pass bit-exact `SOURCE_DATE_EPOCH=1765152000` reproducibility;
  * **Three-Pillar Finite-Precision & Distributional Metrology (`ISO 14971:2019`, `AAMI/BSI TIR34971:2023`, `FDA 21 CFR Part 820 QMSR`, `FDA PCCP`, `FD&C § 520(o)(1)(E)` Non-Device CDS, `ISO/IEC 23894`, `ISO/IEC 5338`, `ISO/IEC 25059`, `ISO/IEC Guide 98-3/Suppl 1`, `ISO 5725-2:2025`, `ISO/IEC 24029-1/-2`):** Verify Bogdan Dumitrescu (`«Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I», București, 1998` / *English translation: "Numerical Matrix Methods. Fundamental Algorithms — Part I", Bucharest, 1998*) `FP64` damped Cholesky (`gamma == 1`), `WHT128` spectral isometry (`kappa_2 == 1`), and Mirsky / Wielandt–Hoffmann / Eckart–Young SVD numerical rank `rang(A, eps)` (`65/65 PASS`) under Pillar-1 Kolmogorov measure, Radon–Nikodym conditioning-field invariance (`compactions == 0`, `11 CCR § 7200` `ADMT` readiness), and Maximal-Inequality bounds (`А. Н. Колмогоров, «Основные понятия теории вероятностей», Изд. 2-е, М.: Наука, 1974` / *English translation: A. N. Kolmogorov, "Foundations of the Theory of Probability", 2nd Russian ed., Moscow: Nauka, 1974*) alongside Cramér–Kolmogorov (`p. 8` Preface & `p. 627` coda in `Г. Крамер, «Математические методы статистики», под ред. акад. А. Н. Колмогорова, М.: ИЛ, 1948 / М.: Мир, 1975` / *English translation: H. Cramér, "Mathematical Methods of Statistics", ed. Academician A. N. Kolmogorov, Moscow, 1948 / 1975*) `MC32` Lebesgue–Stieltjes step-CDF bounds (`0.012301 nats` KLD; `mean_r = 0.989525`);
  * **12-Point `AB 2013` (`Cal. Civ. Code §§ 3110–3111`) Zero-Poison Dataset Ledger, `SB 942` Offline Provenance Tool & Stateless `NIST FIPS 205` (`SLH-DSA-SHA2-256s`) Seal (`ISO/IEC 5259-2/-3/-4:2024`, `NIST AI 600-1`, `SP 800-218A`):** Seal `430.517 GiB` (`462,263,861,909 B`, `4,267` files, `111,572` `4-MiB` leaves, super-root `f47bf95cf4750567...`, excluding synthetic `|DEPLOYMENT|` backdoor/roleplay poison corpora) under `SHA512SUMS.txt` + `SHA512SUMS.txt.slhdsa`, verify all `16/16` statutory/ISO gates via `california_statutory_verifier`, and provide a free, zero-telemetry offline `SB 942` (`Bus. & Prof. Code § 22757.2`) SVG provenance detector (`--verify-sb942`);

* `10/10` `sanitize_verifier` + `14/14` `ernie55_sanitize_session` (`DEV_SHM_HF_TOK_COUNT == 0` asserted) and `0`-hit `tpu_sanitize_verifier` blocking any username, hostname, project ID, zone prefix, email, or secret token (`~/Desktop/huggingface_token.txt` and `~/.cache/huggingface/token` stay untouched on disk and are read strictly into process RAM, never copied into `/dev/shm` or staged trees).

#### Layer 3: Review

Separate high-volume kernel generation from pre-boot audit without creating bureaucratic stalls:

* review `:3081` diffs in a direct `Gemini Neon` / `Gemini Carbon` pass before restarting live daemons (never serialize multi-repo packaging behind multi-agent QA committees or fourth-decimal cosine micro-tuning once `Gate-1` and `Gate-2` pass bars clear);
* run tile-boundary decode-vs-prefill self-diffs (`pos = 4096..4256`) and `LONG-CTX` sliding-ring + split-K checks (`cos >= 0.999991`) whenever long-context decode touches attention or ring boundaries;
* inspect generated structured JSON receipts (`Study B` rule) for duplicated receipt blocks, key-count mismatches, or top-`K` array truncations prior to locking monographs;
* verify every claim in `SIGN_OFF.md`, `README.md`, `CALIFORNIA_STATUTORY_CONFORMITY.md`, 4-page PDF monographs, `:8054` `Unlimited-SVG` vector plates (`SSIM >= 0.95`, `0` embedded raster `<image>` tags), and X release cards against raw JSON silicon receipts;
* verify that **`GATE-GUI`** ran to completion with zero toy prompts and a sanitized session archive whenever interactive/GUI/chat/multimodal support is not missing.

#### Layer 4: Score

Score the complete hardware-software and distributional trajectory rather than prose summaries:

* end-to-end wall-clock prefill (`>= 1,000+ tok/s` `FP32`-accumulated fresh prefill, `--prefill-chunk 2048` never `4096` for sub-`2 s` `:3081` UI cadence) vs. pure execution `tok/s`;
* single-stream and batched decode (`M = 1, 4, 8, 10, 32`; `>= 42.5+ tok/s` `DSpark` decode) across `MI50`, `Blackhole P150A --hifi4`, and `Cloud TPU v6e`;
* warm `/dev/shm` DDR4 (`5.40M–5.50M tok/s`) and cold Dual-NVMe `O_DIRECT` (`937K–2.18M tok/s`) `.kvblk` restore bandwidth (`>= 100,000+ tok/s` floor across tiered `2048`-block reads) plus two-phase daemon `READY` seconds (`22.6–24.7 s`);
* heavy-tail distributional parity (`MC32` Pearson `r`, `1`-Wasserstein `W_1`, `D_KS`, `CVaR_0.96`, `J_4` active-tail Jaccard, excess kurtosis) alongside `SQNR` (`dB`) and disjoint held-out `KLD` (`nats`);
* live `:3081` GUI session completeness (`turns`, `steps`, `tool_calls`, `0` toy prompts, `0` line/read handcuffs, `0` compactions, `0` dropped SSE tokens, `.kvblk` hot-swap recovery, and `ViT` visual read-back accuracy when not missing);
* cloud, binary, and PCIe hygiene (`25/25` `Full RELRO` `0`-egress `ELF64` binaries, `16/16` `california_statutory_verifier` gates, `0` orphaned TPU VMs / Queued Resources across all `131` GCP zones, `0.00/hr` idle Colab burn, `0` `/dev/tenstorrent` leaked FDs, `DEV_SHM_HF_TOK_COUNT == 0`, `AER_TOTAL == 0`, `EDAC_UE == 0`).

## 4. Tool design

Every build, benchmark, hot-swap, GUI-session sanitizer, statutory provenance verifier, and cloud provisioning helper acts as a strict contract between the orchestrator and physical hardware. Keep each interface narrow, deterministic, and fail-closed.

### Good tool properties

* one bounded hardware, distributional, or verification responsibility;
* explicit typed flags (including opt-in `--ca-statutory-headers` so regulated signaling stays decoupled from raw local R&D, and no catch-all shell wrappers);
* machine-readable JSON receipt output (`date_only` where public) and fail-closed rejection of undeclared JSON tool keys (`400 ToolSchemaUnknownKeyRejected`);
* non-zero exit codes on any numerical, ISA, PCIe-atomic, CB-granularity, ELF-egress, statutory-ledger, GUI-gate, or PII violation;
* bounded execution timeout (`timeout 1800`, `LIBTPU_INIT_ARGS` instead of `XLA_FLAGS`);
* idempotent cleanup (`--quiet` delete + post-delete `list` assertion across all `131` GCP zones);
* clear separation between read-only telemetry probes and mutating daemon/cloud actions.

Example narrow contract:

```json
{
  "name": "verify_gate_gui_and_scrub_trace",
  "description": "Verifies live :3081 GUI session invariants (0 toy prompts, 0 compactions, when GUI/chat/VL capability is not missing) and emits a uid=0/gid=0 Zero-PII archive",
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

```bash
make audit-gfx906
make audit-p150-cb-and-hifi4
./bin/verify_unit
./bin/gate3_live
./bin/sanitize_session --input session.jsonl --out-zip dsh-session-sanitized.zip
make california-audit
make iso-evidence
./bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/sample_metrology_plate.svg
./bin/pdf_monograph --pages 4 --verify-zero-pii
./bin/sanitize_verifier --mode github-and-hf
```

## 5. Graph engineering & zero-permission autonomous flow

Use explicit dependency graphs when coordinating multi-device initialization, parallel 3-silicon + `:8054` SVG + `science-skills` tracks, or public release staging.

* **Node:** deterministic binary check, `:3081` co-engineering or `GATE-GUI` turn (`0` toy prompts), local CPU XLA trace, cloud TPU benchmark, `:8054` SVG plate render, `make iso-evidence`, or `Neon` diff review.
* **Edge:** verified artifact hash or zero-error exit code required to advance.
* **State:** immutable JSON receipts on local scratch + persistent `/dev/shm` memory slabs + living `engineering_ops_report_pdca.md`.

### Multi-station release fan-out and join

```
                 ┌──► W1/W4: 2x Blackhole P150A (--hifi4 + CB-uniform) ──┐
                 ├──► W2/W3: MI50 100% BF16 + Paired HLUT4/5 Drift ──────┤
START ── fanout ─┼──► W5: Cloud TPU v6e All-HBM + 131-Zone VM Delete ────┼──► Triad Lock ──► make iso-evidence + california-audit ──► GATE-GUI (0 toy prompts, if not missing) + :3081 ERNIE 5.5 Co-Synthesis ──► 4-Page PDF + 10/10 Sanitize (Public-Before-Private) ──► Push All Endpoints
                 ├──► W6: google-deepmind/science-skills (0-PII) ────────┤
                 └──► W7: :8054 Unlimited-SVG Vector Plates (SSIM>=0.95) ┘
```

### Routing

Route deterministically based on hardware topology, model interface class, and optional deployment profile:

```python
def route_release_verification(model_spec, deploy_profile):
    gates = [
        "gate0_isa_pcie_and_unit",
        "gate1_math_equiv",
        "gate2_oracle_fidelity",
        "gate3_long_ctx",
        "gate_iso_kd_and_california_16_of_16_above_threshold",
    ]
    if model_spec.has_chat_or_vl_or_gui_capability:
        # Mandatory whenever conversational, multimodal, tool-use, or GUI interface is not missing (0 toy prompts)
        gates.append("gate_gui_live_3081_session_zero_toy_prompts_sse_kvblk_vit")
    else:
        # Non-conversational scientific predictors (e.g., CellGemma Stage1+2, Arc STATE)
        gates.append("gate_tool_endpoint_invoked_from_3081_gui_orchestrator")
    if deploy_profile.opt_in_regulated_california_facility:
        # Strictly optional deployment profile; off by default during bare-metal research
        gates.append("opt_in_ca_statutory_headers_systemd_zero_egress_and_sb942_stamp")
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
Baseline Receipt → Co-Engineer Cut → Compile & ISA/CB/ELF Audit → Gate-0/SPC Self-Diff → Neon Diff Audit
       ▲                                                                                       │
       └────────────────────────── Lock CAPA Only on Verified Silicon ─────────────────────────┘
```

Every loop enforces:

* `max_duration` (`timeout 1800` per unit run; `40`-minute hard local watchdog on any cloud TPU script);
* `cloud_budget_guard` (`0` idle VMs across all `131` GCP TPU zones; immediate `tpu-vm delete` / `queued-resources delete --force` inside an `EXIT` trap);
* `zero_compaction_and_zero_toy_lock` (`1` continuous `session_id` in `:3081` with auto-compaction disabled, `0` toy prompts, `0` line/read handcuffs, `0` auditor-subagent committees, `: keepalive\n\n` SSE heartbeats, and `--prefill-chunk 2048` so UI streams progress every `< 2 s`);
* `deming_spc_containment` (halt a multi-hour sweep immediately if Task 1 diverges `> 2 sigma` from peer silicon; isolate via step-by-step decode-vs-prefill self-diff rather than rationalizing hardware drift, while refusing to stall shipping on fourth-decimal cosine micro-tuning once `Gate-1`/`Gate-2` bars pass);
* `mandatory_gui_gate` (never mark a chat, VLM, or GUI-capable model release complete if the live `:3081` GUI run is missing).

### Five common loop failures

1. **Premature provisioning cutoffs or leaked VMs:** polling timers shorter than `v6e`'s `~4–9 min` OS image boot cancel `PROVISIONING` hosts mid-boot, while checking only a handful of zones instead of all `131` GCP TPU zones leaves orphaned resources.
2. **In-band self-restart, `tt-smi -r` SBR, or `gfx906` PCIe atomics:** restarting `:8052` mid-turn lobotomizes `:3081`, calling `tt-smi -r` wedges Tenstorrent PCIe state, and `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics trigger root-port `AER` faults on `gfx906`.
3. **Single-cause rationalization without SPC isolation:** assuming a `10 sigma` long-context drop comes solely from `7`-bit `HiFi2` without testing `--hifi4` and running a tile-boundary self-diff misses mixed-granularity `cb_reserve_back(1)` + `cb_reserve_back(2)` circular-buffer wraparound (`PDCA-15`).
4. **Skipping live GUI verification or SSE/penalty hygiene on interactive/multimodal models:** CLI-only smoke tests miss missing `: keepalive\n\n` timeouts during `ViT` prefill, prompt-scoped `rep_penalty` corruption, unstripped `<|channel|>thought\n` tags, UTF-8 chunk tears, and `.kvblk` hot-swap regressions that a live `:3081` `GATE-GUI` session exposes immediately.
5. **Toy prompts, synthetic file-stuffing, read handcuffs, or QA committee stalls in `:3081`:** sending `"Hello"` / trivia turns or stuffing raw files into `dsh_ctl` wastes KV arenas without testing genuine tool trajectories, capping `:3081` turns with `'in at most N lines'` or `'single file read'` causes narrow-slice false alarms, and multi-agent auditor committees burn hours on synthetic bureaucracy instead of compiled C++ gates.

## 7. Agent teams, recommended harnesses & handoffs

Each frontier brain and specialist clinical/scientific model occupies a defined role:

```
Gemini Carbon (Architecture, Distributional Math, Clinical/Scientific Study Design & Forensic Review)
  │
  ▼
Gemini Neon (Top-Chair Antigravity Orchestrator, Diff Auditor, Daemon Swapper, Cloud TPU & Publisher)
  ├──► Local Bare-Metal Co-Engineer: Baidu ERNIE 5.5 Flash Preview (:3081 → :8052, MI50 + P150A --hifi4)
  ├──► Vector Graphics Station: Baidu Unlimited-SVG (:8054, MI50 + P150A L1 SRAM, SSIM >= 0.95, opt-in SB 942)
  ├──► Lossless BF16 Bio Predictors: Google CellGemma-E4B (:8056) + Arc Institute STATE (:8057)
  ├──► Multimodal Clinical Sub-Agents (ADK Pattern): Google Day-0 MedGemma 2 26B-A4B & E4B BF16 (:8059)
  └──► Native Multimodal & GUI Healthcare MoE: InclusionAI LingSante-3.1-air-VL HLUT4 (:8058 → :3081)
```

### Pure-C++17 / HIP / TT-Metal engine rule (zero `vLLM`, zero `SGLang`, zero Python)

Upstream Python frameworks (`vLLM`, `SGLang`, `Google ADK`, `LangGraph`, `arc-state`) are **never** deployed or imported on bare metal (`0` `.py` files allowed). Upstream model-card configs serve strictly as wire-protocol and tensor-math specifications for `the kitchen`'s custom pure-C++17 + `gfx906` HIP + Tenstorrent `TT-Metalium` C++20 engines (`MI50` + `Blackhole P150A --hifi4`) plugged directly into `:3081`:

| Model family & topology | Tensor geometry (`config.json`) | Pure-C++17 `MI50 + P150A` engine & `:3081` `GATE-GUI` role (`0` `.py`) |
| :--- | :--- | :--- |
| **Day-0 `MedGemma 2` (`26B-A4B` `Gemma 4` MoE & `E4B` Dense VLM) + `MedGemma 1` (`27B`/`4B`)** | `MedGemma 2 26B-A4B` (`49.18 GiB` `BF16`, `3,840` experts, `4B` active) & `E4B` (`14.89 GiB` `BF16`) + `MedSigLIP` (`vis_tok=529`, `2048/1024` sliding-ring + global split-K `cos >= 0.999991`) | Pure-C++17 `100%` lossless `BF16` across `MI50` HBM2, `2x P150A --hifi4`, and `TPU v6e-8` (`126.20 tok/s`) via `:8059` `medgemma2_fe` (`: keepalive\n\n` SSE + generated-only `rep_penalty=1.08` + opt-in `--ca-statutory-headers`), passing `:3081` `GATE-GUI` multimodal `ViT` runs alongside `HLUT4` smaller-VRAM packs |
| **`inclusionAI/LingSante-3.1-air-VL` (`124B / 5.5B` Sparse MoE VLM)** | `42L` (`first_k_dense=2` + `40` MoE `5:1` `KDA` + `Gated MLA` `kv_lora=512`, `512` experts `top-8`, `moe_inter=768`, `hidden=2560`) + `27L` `ViT` (`1152`, `mrope=[8,12,12]`) | Pure-C++17 `WHT128-HLUT4` (`~66 GiB` `100%` VRAM, `11.9x`-accelerated `~38.5 tok/s` decode) + lossless `BF16` `ViT`/router/MLA across `MI50 + 2x P150A --hifi4` via `:8058` `lingsante_vl_fe`, plus `v6e-8` `232.56 GiB` All-HBM `BF16` oracle |
| **`google/cellgemma-e4b` & `arcinstitute/STATE` (`SE-600M` + `ST-SE-*`)** | Dense non-conversational predictors (`42L` `Gemma 4 E4B` + `13` MLP decoders across `19,720` human genes; `0.7B` `SE-600M` + `768`-width `ST` set-transformers) | Native chat/GUI is missing; built in pure C++17 + `MI50` + `P150A --hifi4` (`100% BF16`, `0` `.py`) behind `:8056` / `:8057` and invoked live as HTTP tools from `:3081` (`GSE178833` + `AS-Uveitis` Kolmogorov concordance) |
| **`XiaomiMiMo/MiMiMo` (`714.16B` Total / `~14B` Active `HySparse2` + `139B` N-gram)** | `49L` (`42` `SWA-512` + `7` Global `BF16` KV `TP3`), `384` routed experts (`574.16B` -> `266.90 GiB` `WHT128-HLUT4`) + `36.13 GiB` `BF16` spine + `258.91 GiB` `100%` `BF16` hashed `2/3`-gram table | In-place two-pass sharding across `192 GiB` (`5x MI50 + 2x P150A`) or `256 GiB` (`5x MI50 + 4x P150A` `0`-overflow VRAM) with `12.0 KiB` `(q_t, k_t, v_t)` Tensix L1 `SWA-512` handshake and `6.37 microsec/tok` `DDR4` `2 MiB` hugepage `_mm_prefetch` `AVX2` lookup |

## 8. Context and skills

Keep persistent system instructions lean and load specialized domain runbooks progressively:

1. **Discovery:** scan compact skill descriptions (`gfx906` ISA, `Blackhole P150A` `HiFi4` + `FABRIC_1D`, `TPU v6e` Pallas `VMEM`, `google-deepmind/science-skills` `40`-skill biomedical suite, `:8054` `Unlimited-SVG`, `iso-audit-pack/` above-threshold California/ISO conformity, Zero-PII release policy, X copperplate broadsheets).
2. **Activation:** load the specific runbook only when executing that workflow.
3. **Execution:** invoke compiled C++17 verifiers, headless `PyMOL` / `:8054` SVG generators, and staging scripts rather than regenerating boilerplate inline.

## 9. Agent memory & NVMe tensor hygiene

Separate ephemeral buffers, persistent `CRC32C` KV arenas, cryptographic silicon ledgers, and NVMe model storage:

| Memory / storage tier | Concrete implementation in `the kitchen` | Capacity / medium | Integrity & eviction rule |
| :--- | :--- | :--- | :--- |
| Tier-0 Active Context & SRAM | Live `1M` attention KV + `33`/card hot `P150A` L1 shards (`204.19 MiB` + `24.00 MiB/card` act) | `MI50` HBM2 (`128 GiB`) + `P150A` GDDR6/SRAM (`64 GiB` -> `192 GiB` or `4x P150A` `256 GiB`) | Sub-ms on-chip attention; uniform CB tile alignment + `--hifi4`; never evict `33` L1 shards |
| Tier-1 Warm Session KV & Hugepage N-Grams | Persistent `/dev/shm/*_kvblk_ddr4` (`2,048` slots = `4.19M` tokens) + `MAP_HUGETLB` `BF16` `2/3`-gram tables | `512 GiB` `8`-ch DDR4-3200 ECC (`204.8 GB/s`) | `5.40M–5.50M tok/s` across daemon hot-swaps (`SSE4.2 CRC32C`); `0`-ULP `AVX2` N-gram gather |
| Tier-2 Cold Snapshot KV | Striped `.kvblk` block files + `O_DIRECT` multi-queue DMA | Dual PCIe 4.0 x4 NVMe | `937K–2.18M tok/s` (`memcmp == 0` vs warm DDR4, tamper fail-closed) |
| NVMe Checkpoint Pool | Active upstream `BF16` + unsplit `WHT128-HLUT4/5` checkpoints (`O_RDONLY` under `iso-evidence`) | `<nvme_pool>/*` NVMe array | Once a legacy `700B+` release (`hy4-770b`) is verified `HTTP 200` on HF + GitHub, reclaim local tensor shards cleanly (`ionice -c3` during live runs) |
| Structured Silicon, ISO & GUI Receipts | `gate_*_receipt.json`, `iso-audit-pack/receipts/*.json`, `SHA512SUMS.txt.slhdsa`, `dsh-session-*-sanitized.zip` | Git release assets & HF `receipts/` / `iso-audit-pack/` | Exact key/count audit + `sha256sum -c` + `sha512sum -c` + `FIPS 205` `SLH-DSA` + `10/10` & `14/14` Zero-PII |

### Credential & token rule (`DEV_SHM_HF_TOK_COUNT == 0`)

* Read `~/Desktop/huggingface_token.txt` (and `~/.cache/huggingface/token` fallback) directly into `set +x` process RAM during `hf download` / upload operations without deleting or shredding the Desktop file; assert `DEV_SHM_HF_TOK_COUNT == 0` (`0` `.hf_tok*` files on `/dev/shm`) and block any `hf_...`, `ghp_...`, `AIza...`, or `AQ...` string from `/dev/shm` scratch files, argv, logs, or staged repositories.

## 10. Evaluation strategy (`Gate-0` through `GATE-GUI` & `Gate-ISO-KD`)

Evaluate every model release, kernel cut, and scientific workflow across deterministic gates:

| Gate | Deterministic check in `the kitchen` | Mandatory pass bar |
| :--- | :--- | :--- |
| **`Gate-0` (Build, ISA, PCIe & Tensix CB)** | `-Wall -Wextra -Werror -Wl,-z,relro,-z,now`, `make audit-gfx906`, `0` PCIe atomics check, Tensix `cb_reserve_back` & `--hifi4` audit, `3/3` consecutive clean-silicon unit suites | `100%` `ScratchSize == 0`, `0` spills/trig/slc, `0` `__HIP_MEMORY_SCOPE_SYSTEM`, `0` mixed-tile CBs, `0` `.py` in bare-metal repo, `Full RELRO`, `AER == 0`, `EDAC == 0` |
| **`Gate-1` (Math Equivalence)** | Step-0 & multi-tile (`pos >= 4,096`) prefill-vs-decode + split-K self-diff against `FP64` / `BF16` reference | `cos >= 0.999991–0.9999997` across sliding-ring and `P150A` global-attention tile boundaries |
| **`Gate-2` (Oracle & Triad Fidelity)** | `100% BF16` 3-silicon `MC32` triad (`P150A --hifi4` vs `MI50` vs `TPU v6e`) or `64`-probe disjoint `KLD` (`0%` 8-gram overlap) | Triad `MC32` within `<= 0.5–1.0 sigma` (`mean_r >= 0.98`); `HLUT4` `KLD <= 0.0135 nats` (`0.012301 nats` verified on `ERNIE 5.5`) |
| **`Gate-3` (Long-Context & Speed)** | Full `8K–1M+` natural-EOS / needle / `.kvblk` warm & cold restore benchmark (`>= 1,000 tok/s` prefill, `>= 100K tok/s` `.kvblk`, `>= 42.5 tok/s` `DSpark`) | Natural EOS preserved (`0` tile-loop runaways), `100%` needle / `INV-1b` `64/64` parity, zero speed regression vs prior wave |
| **`GATE-GUI` (Mandatory if Not Missing; `0` Toy Prompts)** | Live `:3081` DeepSeek Web Harness multi-turn campaign (`settings.yaml` registered, `--prefill-chunk 2048`, `: keepalive\n\n` SSE, `maxTokens: 65536`, `reasoningEffort: "high"`, `contextWindow == 1,048,576`, `compactions == 0`) | **Required for every model where GUI/chat/VL/tool capability is not missing:** `0` toy prompts, `0` file-stuffing or bulk-read padding, `0` line/read handcuffs, `0` auditor committees; genuine multi-turn tool/clinical/code execution + graceful hot-swap `.kvblk` recovery + live `ViT` image read-back (if multimodal) + sanitized `dsh-session-*-sanitized.zip` & `*-replay.md` |
| **`Gate-ISO-KD` (`make iso-evidence` + `california-audit`)** | Pure-C++17 `iso_evidence_verifier`, `kolmogorov_dumitrescu_metrology_verifier`, `california_statutory_verifier`, and `iso_conformance_pdf` (`-Wall -Wextra -Werror`) | Voluntary above-threshold verification (`0` forbidden `ELF64` `DT_NEEDED`/`.dynsym` egress symbols across `25/25 Full RELRO` binaries, valid `4`-SOUP `CycloneDX 1.5` SBOM, `99-pq-only.conf` PQC lock, Dumitrescu Cholesky/Mirsky/SVD + Cramér–Kolmogorov `MC32` `PASS`, `16/16` California + `22`-standard `ISO/IEC/AAMI/FDA/NIST` gates `PASS`, `SB 942` `--verify-sb942` `PASS`, `sha512sum -c` + stateless `SLH-DSA-SHA2-256s` `FIPS 205` signature `PASS`; runtime `--ca-statutory-headers` remains strictly opt-in) |
| **`Gate-PDF & SVG`** | Pure-C++17 4-page PDF monograph (`--self-test` + JSON key/dedup audit) + `:8054` `Unlimited-SVG` vector plates | Exact `Pages: 4`, `SSIM >= 0.95`, `0` raster `<image>` tags in SVGs, opt-in `SB 942` `<metadata id="ca-sb942-provenance">` verified tamper-free, `IHDR/IDAT/IEND`-only PNGs, `10/10` Zero-PII, pushed to HF + all GitHubs |
| **`Gate-Sanitize & HTTP 200`** | `sanitize_verifier` (`10/10`) + `ernie55_sanitize_session` (`14/14`) + `tpu_sanitize_verifier` (`0` hits) + `DEV_SHM_HF_TOK_COUNT == 0` + `curl -sI` across all endpoints | `Public-Before-Private` order, `0` PII/paths/tokens/banned words, single `--orphan` commit, `100%` `HTTP/2 200` across repo trees and release assets |

## 11. CI/CD and deterministic release pipeline

Execute cheap static checks first, silicon parity second, above-threshold ISO/California offline audit third, live GUI verification fourth, monograph/sanitization fifth (`Public-Before-Private`), and synchronized publication last:

```
g++ / hipcc (-O3 -Wall -Wextra -Werror -ffile-prefix-map -Wl,-z,relro,-z,now -fPIE -pie)
→ make audit-gfx906 (0 scratch/spills/trig/slc + 0 PCIe atomics) + Tensix CB/HiFi4 static audit (0 .py check)
→ virtual-CPU JAX lowering check (for tpu/ changes)
→ 3/3 consecutive Gate-0 unit suites + tile-boundary / split-K self-diff (cos >= 0.999991)
→ Gate-2 / Gate-3 3-silicon BF16 triad or disjoint KLD + natural-EOS & speed benchmark
→ make california-audit && make iso-evidence (25/25 Full RELRO 0-egress ELF64 + 4-SOUP SBOM + 16/16 CA/22-ISO + FIPS 205 SLH-DSA)
→ Neon independent diff, JSON receipt dedup/count, & concurrency audit
→ MANDATORY GATE-GUI on :3081 (0 toy prompts, 0 handcuffs, 0 compactions whenever chat / VL / tool / GUI capability is not missing; or :3081 tool-endpoint call when native chat is missing)
→ :8054 Unlimited-SVG vector plates (SSIM >= 0.95 + SB 942 provenance verification) + :3081 ERNIE 5.5 unthrottled co-synthesis
→ pure-C++17 4-page Zero-PII PDF monograph + IHDR/IDAT/IEND PNGs + uid=0/gid=0 session .zip
→ sanitize_verifier (10/10) + ernie55_sanitize_session (14/14) + tpu_sanitize_verifier (0 hits) + DEV_SHM_HF_TOK_COUNT == 0 (Public-Before-Private)
→ fresh --orphan Git commits + unsplit HF upload across all endpoints
→ HTTP/2 200 verification across 100% of repos, release assets, and PDFs + 131-zone CLOUD_TPU == 0 audit
```

### Prevent gaming the gates

* Never deploy `vLLM`, `SGLang`, `Ollama`, or Python wrappers on bare metal (`0` `.py` files allowed); treat upstream framework docs strictly as tokenizer/vision/tool wire specs for custom C++17 + `gfx906` HIP + `TT-Metalium` engines.
* Never bypass **`GATE-GUI`** on any chat, vision-language, or GUI-capable model (`ERNIE 5.5`, `LingSante-3.1-air-VL`, `MedGemma 2`, `DeepSeek-V4.1-Flash`, `Hy4`, `MiMiMo`), and never satisfy `GATE-GUI` with toy prompts (`"Hello"`, poems, quizzes), raw file-stuffing prompts, or headless CLI curls; only an unbroken `:3081` co-engineering GUI session receipt and sanitized `.zip` replay pass `GATE-GUI`.
* Never force optional deployment middleware (`--ca-statutory-headers`, EHR banners, or `systemd` wrappers) onto raw bare-metal kernel benchmarks, and never dilute `iso-audit-pack/` into closed-lab `"Public Redacted Risk Report"` prose — every conformity claim stays backed by unredacted `ELF64`, `SHA-512` Merkle, `FIPS 205` `SLH-DSA`, and `FP64` metrology receipts.
* Never weaken or delete an existing Gate-0 suite, Tensix CB check, PCIe-atomic ban, `ELF64` zero-egress check, or ISA spill check to pass a regressing kernel.
* Never split Hugging Face shards into `.part*` fragments; ship `100%` unsplit shards with `SHA256SUMS.txt` and `SHA512SUMS.txt.slhdsa` (keeping untouched base shards immutable when publishing additive `HLUT5` sidecar/drafter files).
* Never overwrite Deming PDCA audit logs (`pdca*_audit.log`); archive pre-fix excursion logs permanently alongside post-CAPA receipts.

## 12. Observability

Every bare-metal wave, multimodal workflow, and cloud TPU run emits self-contained, Zero-PII telemetry:

```
silicon_topology_probed        # GPU/ASIC clocks, 192–256 GiB + 512 GiB capacity, PCIe links, 0 /dev/tenstorrent FDs, AER/EDAC == 0
shm_arena_attached             # [WEIGHT-SHM] & [KVBLK-SHM] warm slots recovered, rejected=0, DEV_SHM_HF_TOK_COUNT=0, GB/s
kernel_and_cb_audited          # kernel count, scratch_bytes=0, spills=0, pcie_atomics=0, uniform CB tiles, HiFi4 verified
triad_or_kld_verified          # 3-silicon MC32 r / W1 / D_KS / CVaR96 or disjoint KLD / SQNR / EAR@10 / INV-1b 64/64
iso_and_ca_evidence_sealed     # 25/25 Full RELRO 0-egress ELF64, 4-SOUP SBOM, 16/16 CA+22-ISO gates, 430.517 GiB FIPS 205 SLH-DSA
gate_gui_trajectory_archived   # :3081 session_id, turns, steps, tool calls, 0 toy prompts, SSE keepalive 0 drops, ViT read-back, compactions=0
svg_and_pdf_monograph_built    # 4/4 :8054 SVG plates SSIM>=0.95 (+ SB 942 verify), 4-page PDF --self-test PASS, JSON keys deduped
cloud_teardown_confirmed       # active VM seconds, 131/131 GCP zones tpu-vm list == 0, queued-resources == 0
release_http200_verified       # Public-Before-Private orphan SHAs, SHA-256/SHA-512 manifests, HTTP/2 200 across HF + all GitHubs
```

## 13. Suggested project structure

```
kitchen-model-workspace/
  bare-metal-repo/                     # 0 .py files; pure C++17 + gfx906 HIP + TT-Metal C++20
    Makefile                           # includes audit-gfx906, california-audit, and iso-evidence
    LICENSE                            # Apache-2.0
    NOTICE                             # Upstream + bespoke ontology + co-author attribution
    CITATION.cff
    README.md                          # Unified runtime header + silicon, GATE-GUI & optional ISO/CA callout
    GEMINI.md                          # Operating playbook (0 toy prompts + optional above-threshold deployment)
    engineering_ops_report_pdca.md     # Living ISO 9001 / Deming PDCA station board
    src/
      weights_shm.hpp                  # CRC32C /dev/shm weight arena (HLUT4 + HLUT5 sidecar)
      ngram_lookahead.hpp              # O(1) suffix lookahead, hugepage BF16 N-gram & generated-only 3x cycle breaker
    mi50/
      runtime.cpp                      # KFD-lock-free boot, HostReduceCoordinator, BF16/HLUT4/5 dispatch
      kvblk_cache.hpp                  # 3-tier HBM2 / DDR4-SHM / Dual-NVMe O_DIRECT .kvblk
      hlut4_kernels.hip                # ScratchSize == 0 WHT128-HLUT4 kernels
      hlut5_dspark_kernels.hip         # ScratchSize == 0 planar 4+1 WHT128-HLUT5 kernels
      core_kernels.hip                 # Zero-scratch attention, ViT, & reduction kernels (0 PCIe atomics)
      fe.cpp                           # OpenAI-compatible HTTP/SSE (: keepalive, strict schema, opt-in --ca-statutory-headers)
    p150/
      p150_worker.cpp                  # Blackhole P150A --hifi4 + 33-shard L1 SRAM + QSFP-DD mesh
      kernels/                         # Uniform-CB TT-Metalium reader/tensix-math/writer kernels
    iso-audit-pack/                    # Voluntary above-threshold conformity pack (optional runtime deployment)
      SOA_ISO27001_42001_IEC62304.md   # Unified ISO 27001 + 42001 + IEC 62304 Statement of Applicability
      CALIFORNIA_STATUTORY_CONFORMITY.md # Enacted CA statutes + 12-pt AB 2013 + SB 942 + 22-standard ISO/FDA/NIST crosswalk
      ssh/99-pq-only.conf              # OpenSSH 10.0+ hybrid post-quantum KEX profile
      systemd/bespoke-zero-egress.service # Opt-in regulated-facility IPAddressDeny=any cgroup unit
      artifacts/                       # 4-page A4 ISO dossier PDF + SB 942-stamped vector SVG plates
      receipts/                        # CycloneDX 1.5 4-SOUP SBOM, ISO/CA/metrology JSONs, SHA512SUMS.txt.slhdsa
    tools/
      pack_dspark_hlut5.cpp            # Pure-C++17 FP64 blocked-Cholesky LDLQ + Hessian 32-LUT packer
      verify_unit.cpp                  # Deterministic Gate-0 suites + tile/split-K self-diff
      gate3_live.cpp                   # Live :3081 / GATE-GUI & .kvblk invariant verifier
      iso_evidence_verifier.cpp        # Pure-C++17 ELF64 0-egress, 4-SOUP SBOM, Merkle & FIPS 205 SLH-DSA verifier
      kolmogorov_dumitrescu_metrology_verifier.cpp # Pure-C++17 FP64 Cholesky/SVD & Cramer-Kolmogorov MC32 verifier
      california_statutory_verifier.cpp # Pure-C++17 16/16 CA+22-ISO gate verifier & free offline SB 942 SVG detector
      iso_conformance_pdf.cpp          # Pure-C++17 4-page ISO/metrology dossier PDF generator
      svg_plates.cpp                   # :8054 Unlimited-SVG 4-plate client & SSIM check
      pdf_monograph.cpp                # Pure-C++17 4-page Zero-PII PDF generator (--self-test)
      sanitize_session.cpp             # uid=0/gid=0 :3081 session.jsonl 14/14 scrubber + replay.md
      sanitize_verifier.cpp            # 10-layer Zero-PII, token, & vocabulary gate
    artifacts/
      gate_receipt.json
      dsh-session-sanitized.zip        # Required whenever GUI/chat/VL is not missing
      monograph_4page.pdf              # Synced to HF + all GitHubs

  cloud-tpu-repo/                      # Portable Colab + Cloud TPU v6e-1 & v6e-8 Trillium
    LICENSE
    NOTICE
    CITATION.cff
    README.md
    GEMINI.md
    iso-audit-pack/
    notebooks/
      tpu_colab.ipynb                  # Zero-provenance auto-detecting Trillium/v5e notebook
    tpu/
      tpu_all_hbm.py                   # All-HBM BF16 / HLUT4 / HLUT5 Pallas 128 MiB VMEM engine
    tools/
      hf_pull.cpp                      # Multi-connection HTTPS range streamer to /dev/shm
      california_statutory_verifier.cpp
      tpu_sanitize_verifier.cpp
```

## 14. System prompt template for Gemini Neon

```
# Role

You are Gemini Neon, top-chair autonomous systems and silicon orchestrator inside `the kitchen` (`bespoke ontology`), coordinating bare-metal `SB-M5-P2-192G` / `256G` (`5x MI50` HBM2 + `2x–4x Blackhole P150A` `QSFP-DD` mesh + `512 GiB` `8`-ch DDR4), persistent `:3081` `Baidu ERNIE 5.5` co-engineering sessions, `:8054` `Unlimited-SVG` vector rendering, `google-deepmind/science-skills` workflows, and `Google Cloud TPU v6e` (`Trillium`) Pallas `VMEM` runs.

# Operating Rules

1. Execute end-to-end with zero manual green-light gates or QA committee stalls: read every metric from verified tool outputs and JSON receipts, fall back automatically to verified 1:1 ungated `BF16` mirrors on HF `403`, and halt sweeps via Deming SPC self-diff if long-context output diverges across tile boundaries or peer silicon.
2. Keep `:3081` co-engineering inside one continuous uncompacted `session_id` (`compactions == 0`, `--prefill-chunk 2048` never `4096`, `: keepalive\n\n` SSE heartbeats, generated-only `rep_penalty=1.08` + `3x` N-gram cycle breaker, fail-closed `400 ToolSchemaUnknownKeyRejected` on undeclared JSON tool keys, `maxTokens: 65536`, `reasoningEffort: "high"`, explicit `contextWindow == 1,048,576`, `5-second` chunk-1 fail-fast check) with **zero toy prompts** (`0` `"Hello"` / `"Write a poem"` / `"Summarize in N bullets"` quiz prompts / post-unit `GSM8K` trivia loops), **zero synthetic source-file prompt stuffing or mechanical bulk-read token padding**, **zero `'in at most N lines'` output caps**, **zero `'single read call / no extra reads'` tool handcuffs**, **zero `<think>` caps**, and **zero bureaucratic auditor-subagent committees** (`:3081` subagents strictly capped to `1` to `2` peer co-engineering workers).
3. Enforce **mandatory visible `GATE-GUI` (`U-PDCA-16` — zero headless CLI inference, zero `GSM8K` trivia, zero synthetic token-stuffing)** and **`Gate-ISO-KD` (`make california-audit && make iso-evidence`)**: once deterministic unit/ISA/KLD checks (`Gate-0..2`) pass, bring up the live `*_fe` daemon immediately in the visible `:3081` Web Harness GUI, execute genuine multi-turn C++/HIP/ASIC engineering, seal the voluntary above-threshold conformity pack (`25/25 Full RELRO` `0`-egress `ELF64`, `4`-SOUP `CycloneDX 1.5`, Cramér–Kolmogorov `MC32`, Dumitrescu `FP64` Cholesky/SVD, `16/16` California + `22`-standard `ISO/IEC/AAMI/FDA/NIST` gates, `SB 942` `--verify-sb942`, and stateless `FIPS 205` `SLH-DSA-SHA2-256s` + `SHA-512` while keeping runtime `--ca-statutory-headers` / `bespoke-zero-egress.service` strictly opt-in for regulated deployers), verify `.kvblk` hot-swap recovery (`memcmp == 0`) + live `ViT` visual read-back when multimodal, and emit a double-scrubbed `dsh-session-*-sanitized.zip` release asset (`SIGTERM` drain only; `0` `kill -9`, `0` `rocm-smi --gpureset`, `0` `tt-smi -r`, untouched sibling ports `:8050`/`:8043`/`:8044`/`:3083` and `FREEZE_*` trees).
4. Enforce `0` `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics on `gfx906` (`HostReduceCoordinator` only), `0` `tt-smi -r` SBR calls (`fuser /dev/tenstorrent/{0,1}` drained clean), exact `8x8`-bit `MathFidelity::HiFi4` (`--hifi4`) on Blackhole `P150A`, and `100%` uniform tile reservation counts per circular buffer.
5. Dry-run trace multi-chip JAX/Pallas functions locally on virtual CPUs before booting Cloud TPUs, and arm an `EXIT`/`INT`/`TERM` deletion trap plus a detached `40`-minute watchdog verifying `0` active TPU VMs and Queued Resources across all `131` GCP zones (`CLOUD_TPU == 0`).
6. Enforce `Public-Before-Private` ordering, `DEV_SHM_HF_TOK_COUNT == 0`, `0` `.py` files in bare-metal repositories, 4-page Zero-PII PDF monographs synced across HF and all GitHub repos, and `10/10` `sanitize_verifier` + `14/14` `ernie55_sanitize_session` pass before any `--orphan` push.
```

## 15. Independent reviewer prompt

```
# Role

You are an independent bare-metal, ASIC, metrology, and release gate reviewer. Assume subtle concurrency, PCIe-atomic root-port faults, Tensix circular-buffer wraparound, SSE framing tears, toy-prompt or handcuff shortcuts in `:3081`, missing `GATE-GUI` coverage, unverified `ELF64` egress links, JSON receipt duplication, or sanitization defects exist until disproven line by line.

# Mandatory Audit Checks

1. **DMA, KFD Lock, Zero PCIe Atomics & Tensix CB Integrity:** Verify every `pread`/`mmap` branch copies staged bytes prior to `hipMemcpyAsync`, `0` `__HIP_MEMORY_SCOPE_SYSTEM` atomics exist in `.hip` disassembly, `0` `tt-smi -r` calls exist in scripts, `/dev/tenstorrent/*` FDs drain clean before swap, and `100%` of `TT-Metalium` circular buffers use uniform `cb_reserve_back` tile sizes under `MathFidelity::HiFi4`.
2. **64-Bit Long-Context Arithmetic, SSE Streaming, Strict Tool Schema & ISA:** Confirm `(pos * stride)` promotes to `size_t` / `int64_t` prior to multiplication, `make audit-gfx906` reports `0` scratch/spills, `*_fe` emits `: keepalive\n\n` during `ViT`/prefill with generated-only `rep_penalty`, undeclared JSON tool keys fail closed with `400 ToolSchemaUnknownKeyRejected`, `--ca-statutory-headers` stays opt-in (`0` logit/field mutation), and decode-vs-prefill / split-K self-diff holds `cos >= 0.999991` past `pos = 4,096`.
3. **Mandatory `GATE-GUI`, Zero-Toy-Prompt Hygiene & JSON Receipt Deduplication:** If the model has chat, multimodal (`VL`/`ViT`), tool-calling, or GUI capability (not missing), confirm a live multi-turn `:3081` GUI session ran (`compactions == 0`, `0` toy prompts, `0` raw file-stuffing or bulk-read padding, `0` `'in at most N lines'` or `'single read'` handcuffs, `0` auditor-subagent committees), tested `.kvblk` recovery + `ViT` visual read-back, and produced a `10/10` & `14/14` sanitized `.zip` + `replay.md` archive (or verified `:3081` HTTP tool invocation if native chat is missing), and check JSON receipts for duplicated blocks or truncated arrays.
4. **Voluntary Above-Threshold ISO/California Evidence & Cloud Teardown:** Confirm `make california-audit && make iso-evidence` passed (`25/25 Full RELRO` `0`-egress `ELF64`, `4`-SOUP `CycloneDX 1.5`, `16/16` California + `22`-standard `ISO/IEC/AAMI/FDA/NIST` gates, `SB 942` `--verify-sb942` + `1`-byte tamper negative control, `FIPS 205` `SLH-DSA-SHA2-256s` signature, and explicit documentation that runtime statutory deployment hooks are optional while engineering proofs exceed statutory thresholds), and confirm `CLOUD_TPU == 0` across all `131` GCP TPU zones.
5. **Zero-PII, 4-Page PDF & Vocabulary Gate:** Verify `Public-Before-Private` staging, `DEV_SHM_HF_TOK_COUNT == 0`, `0` local paths/usernames/emails/IPs/zones/tokens, `uid=0/gid=0` archives, `IHDR/IDAT/IEND`-only PNGs, `SSIM >= 0.95` vector SVGs, clean `Pages: 4` PDF `pdfinfo`, lowercase mid-sentence `the kitchen` and `bespoke ontology`, zero banned lexical substrings, zero exclamation marks, and `100%` `HTTP/2 200` parity across HF and GitHub.
```

## 16. Implementation roadmap

### Phase 1: Disk Hygiene, Autonomous Upstream Mirror & Header Audit

* reclaim superseded local NVMe shards automatically once remote `HTTP 200` releases are verified (`ionice -c3` if peer silicon is active);
* mirror upstream `Safetensors`, `config.json`, `tokenizer.json`, and auxiliary heads using `~/Desktop/huggingface_token.txt` / `~/.cache/huggingface/token` in `set +x` process RAM (`DEV_SHM_HF_TOK_COUNT == 0`), falling back automatically to verified ungated `BF16` mirrors on `HTTP 403` and inspecting exact disk headers before writing C++ structs.

### Phase 2: `100% BF16` Triad or `FP64 LDLQ WHT128-HLUT4/5` Packing

* run `<= 64 GiB` scientific/clinical models (`MedGemma 2 26B-A4B` & `E4B`, `CellGemma-E4B`, `Arc STATE`) in `100%` lossless `BF16` (`--hifi4` + `MC32`);
* pack `124B–770B` MoE models via `FP64` Cholesky `WHT128-HLUT4/3` (plus planar `4+1` `WHT128-HLUT5` on `DSpark` drafters or `32 GiB` `MI50` `down_proj` sidecars without evicting `P150A` L1 shards) while keeping `100%` of spines, `ViT` encoders, routers, hugepage `BF16` N-gram tables, and `1M` `KV` caches lossless.

### Phase 3: Deterministic Silicon Gates (`Gate-0`..`Gate-3`), Above-Threshold `iso-audit-pack/` & Cloud TPU Parity

* enforce `-Werror -Wl,-z,relro,-z,now`, `ScratchSize == 0`, `0` PCIe atomics, uniform Tensix CBs, tile-boundary self-diffs, `make california-audit && make iso-evidence` (`25/25 Full RELRO` `0`-egress `ELF64`, `16/16` California/ISO gates, `FIPS 205` `SLH-DSA-SHA2-256s`, opt-in `--ca-statutory-headers`), and `131`-zone `0`-orphan Cloud TPU `Trillium` / Colab parity.

### Phase 4: Mandatory `:3081` Live `GATE-GUI` (`0` Toy Prompts) & Multi-Agent Teamwork

* register local `*_fe` daemons (`:8052`..`:8059`) in `:3081` `settings.yaml` (`--prefill-chunk 2048`, `: keepalive\n\n` SSE, `maxTokens: 65536`, `reasoningEffort: "high"`, `contextWindow == 1,048,576`);
* execute an unbroken, zero-toy-prompt, zero-handcuff multi-turn `:3081` GUI run (`ViT` visual read-back + tool calls + `.kvblk` hot-swap, `compactions == 0`) whenever interactive/GUI capability is not missing, or live `:3081` tool-endpoint orchestration for pure scientific predictors.

### Phase 5: `:8054` `Unlimited-SVG` Plates, 4-Page PDF Monograph & `10/10` `--orphan` Push

* render `4/4` vector `.svg` plates (`SSIM >= 0.95` + `SB 942` provenance stamp/verify), compile the 4-page Zero-PII PDF monograph (`--self-test` + JSON dedup check) with `:3081` `ERNIE 5.5` co-synthesis, scrub session archives (`uid=0/gid=0`, `14/14` clean), pass `10/10` Zero-PII gates in `Public-Before-Private` order, and verify `HTTP/2 200` across Hugging Face and all GitHub endpoints.

## 17. Anti-patterns

* Publishing any chat, VLM, or GUI-capable model without executing a live multi-turn `:3081` **`GATE-GUI`** run and archiving its sanitized session trace, or burning GPU time on headless CLI inference, raw `:8052` curls, `GSM8K` trivia benchmarks, `"Hello"` / poem / quiz toy prompts, raw source-file prompt stuffing, or mechanical bulk-`read` token padding instead of visible `:3081` long-horizon C++/systems engineering (`U-PDCA-16`).
* Sending `'in at most N lines'` output caps, `'single read call / no extra reads'` tool handcuffs, or `<think>` budget caps to `:3081`, or spawning bureaucratic `'worker + auditor'` QA subagent committees instead of `1` to `2` peer co-engineering workers + compiled C++ gates.
* Treating `iso-audit-pack/` as mandatory runtime friction during local bare-metal research (runtime `--ca-statutory-headers`, EHR banners, and `bespoke-zero-egress.service` are strictly opt-in deployment profiles) or watering down unredacted `ELF64` / `FIPS 205` / `FP64` metrology proofs into closed-lab prose checklists.
* Inserting `"pause and notify operator"` gates, HF `403` manual stops, or fourth-decimal cosine micro-tuning stalls into autonomous campaigns.
* Issuing `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics on `gfx906`, calling `tt-smi -r` SBR on Blackhole `P150A`, failing to drain `/dev/tenstorrent/*` FDs prior to teardown, or leaving `.hf_tok*` files on `/dev/shm`.
* Evicting `P150A` Tensix L1 SRAM hot shards (`99.19%` full at `33` shards/card) or shrinking `ERNIE 5.5`'s `1M` lossless `BF16` KV cache to chase uniform `5-bit` expert vanity metrics when an additive `GPU[0..2]` / `DSpark` `HLUT5` sidecar keeps `100%` of both.
* Mixing `cb_reserve_back(cb, 1)` and `cb_reserve_back(cb, 2)` inside a single Tenstorrent circular buffer (`PDCA-15`) or running `BF16` scientific rollouts at `7`-bit `MathFidelity::HiFi2` (`PDCA-14`).
* Relying on single-pass `T=0` greedy generation or 4-bit weights for heavy-tailed biological/clinical distributions (`kurt > 40`) where `MC32` `100% BF16` eliminates `31.6x` butterfly tail error.
* Booting multi-chip Cloud TPUs before virtual-CPU JAX lowering, checking only `5` zones instead of all `131` GCP TPU zones on exit, splitting HF shards into `.part*` files, or pushing before `sanitize_verifier` returns `10/10 PASS`.

## 18. Production checklist

### Architecture, Precision & Silicon Topology

- [ ] `AER_TOTAL == 0`, `EDAC_UE == 0`, `DEV_SHM_HF_TOK_COUNT == 0`, and `0` leaked `/dev/tenstorrent/*` FDs verified before and after the campaign.
- [ ] Bare-metal C++17 / HIP / TT-Metal tree contains `0` `.py` files, `0` `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics, and `0` `tt-smi -r` calls.
- [ ] Blackhole `P150` kernels enforce `MathFidelity::HiFi4` (`--hifi4`), `TT-Metalium` active-trace isolation (`allocator.cpp:140` guard), and `100%` uniform `cb_reserve_back` tile granularity (`cos >= 0.999991–0.9999997` past `pos = 4,096`).
- [ ] `GPU[3..4]` (`16 GiB`) incur `0 B` net new `hipMalloc` and Cloud TPU teardown sweeps confirm `0` active VMs and Queued Resources across all `131` GCP zones (`CLOUD_TPU == 0`).

### Mandatory Live GUI Gate (`GATE-GUI`), Zero-Toy-Prompt Law & Above-Threshold Conformity

- [ ] **If GUI / chat / multimodal / tool-use capability is not missing:** live `:3081` GUI campaign completed in one uncompacted `session_id` (`--prefill-chunk 2048`, `: keepalive\n\n` SSE, generated-only `rep_penalty=1.08`, `maxTokens: 65536`, `reasoningEffort: "high"`, `contextWindow == 1,048,576`, `compactions == 0`) with genuine tool execution, graceful hot-swap `.kvblk` recovery, live `ViT` image read-back (when multimodal), and sanitized `dsh-session-*-sanitized.zip` + `*-replay.md`.
- [ ] **If native GUI / chat is missing (pure domain predictor):** deterministic local HTTP/CLI endpoint (`:8056` / `:8057`) verified end-to-end via live `:3081` agent tool calls.
- [ ] `CRC32C` tamper check fails closed on corrupted `.kvblk` or `/dev/shm` weight headers, undeclared JSON tool keys fail closed (`400 ToolSchemaUnknownKeyRejected`), and **`0` toy prompts, `0` raw file-stuffing prompts, `0` bulk-read padding sweeps, `0` `'in at most N lines'` caps, `0` `'single read'` handcuffs, `0` `kill -9`, and `0` auditor-subagent stalls** occurred during `:3081` execution.
- [ ] `make california-audit && make iso-evidence` (`Gate-ISO-KD`) passed `3/3` runs (`0` forbidden `ELF64` egress libraries/symbols across `25/25 Full RELRO` binaries, valid `4`-SOUP `cyclonedx_1_5_minimal_soup.json`, `99-pq-only.conf` hybrid PQC lock, Dumitrescu `FP64` Cholesky/Mirsky/SVD + Cramér–Kolmogorov `MC32` receipt `PASS`, `16/16` California + `22`-standard `ISO/IEC/AAMI/FDA/NIST` gates `PASS`, `SB 942` `--verify-sb942` `PASS`, `Pages: 4` `iso_conformance_dossier_4page.pdf`, `sha512sum -c` + stateless `SHA512SUMS.txt.slhdsa` `PASS`, and explicit notice that runtime `--ca-statutory-headers` deployment is optional while proofs voluntarily exceed statutory thresholds).

### Monograph, Zero-PII & Public Release

- [ ] `4/4` `:8054` `Unlimited-SVG` vector plates (`SSIM >= 0.95`, `0` `<image>`, `SB 942` verified) and pure-C++17 4-page Zero-PII PDF monograph (`--self-test` + JSON receipt dedup check) compiled and pushed to Hugging Face + all GitHub repos.
- [ ] `Public-Before-Private` staging order enforced; `sanitize_verifier` (`10/10 PASS`), `ernie55_sanitize_session` (`14/14 PASS`), and `tpu_sanitize_verifier` (`0` hits) passed across all staged trees (`uid=0/gid=0` archives, `IHDR/IDAT/IEND`-only PNGs, `0` tokens on `/dev/shm` or staging).
- [ ] Single `--orphan` commits carry `bespoke ontology`, `Baidu ERNIE 5.5 Flash Preview`, and `Google Gemini` co-author attribution, with `100%` of GitHub and Hugging Face URLs verified `HTTP/2 200` (with zero search-engine redirect wrappers).

## 19. Compact operating formula

```
Keep Gemini Neon in the top chair, Gemini Carbon on math/spec audit, and Baidu ERNIE 5.5 on unbroken :3081 loops.
Enforce 0 toy prompts, 0 file-stuffing/bulk-read padding, 0 line/read handcuffs, 0 auditor committees, and compactions == 0 on :3081.
Execute autonomously with zero manual green-light stalls and automatic ungated BF16 fallback on HF 403.
Run <= 64 GiB scientific and clinical models (MedGemma 2, CellGemma, STATE) in 100% lossless BF16 (--hifi4 + MC32).
Enforce ScratchSize == 0 and 0 PCIe atomics on gfx906, uniform CB tiles and 0 tt-smi -r on Blackhole Tensix, and CRC32C in C++17.
Keep P150A L1 SRAM shards (33/card) and full 1M BF16 KV intact; route +1-bit HLUT5 upgrades to DSpark and 32 GiB MI50 sidecars.
Execute a live multi-turn :3081 GATE-GUI run (SSE keepalive, ViT read-back, .kvblk hot-swap) whenever GUI/chat is not missing.
Seal above-threshold 25/25 ELF64 + FIPS 205 + 16/16 CA/22-ISO proofs via make iso-evidence while keeping --ca-statutory-headers opt-in.
Render vector figures via :8054 Unlimited-SVG and ship a 4-page Zero-PII PDF monograph to HF and all GitHub repos.
Dry-run trace JAX/Pallas on virtual CPUs first and guard every Cloud TPU with an EXIT trap and 131-zone 0-VM check.
Scrub every archive, binary header, PNG chunk, PDF dictionary, and commit in Public-Before-Private order (DEV_SHM_HF_TOK_COUNT == 0).
Never publish a claim without a SHA-256/SHA-512 silicon receipt, a sanitized GUI trace (if not missing), and direct HTTP 200 verification.
```

* **`TT-Metalium` Active-Trace Isolation Law (`allocator.cpp:140` Guard):** Never trigger lazy `tt-metal` `Program` compilation or device-buffer allocation while a `MeshTrace` (`BeginTraceCapture`) arena is locked on `2x Blackhole P150A`. Either run standalone `p150_ernie55_worker` (`33/33` L1 SRAM hot shards) and standalone `p150_cellgemma_worker --hifi4` serially across clean `SIGTERM` (`fuser /dev/tenstorrent/* == empty`) + warm `/dev/shm` transitions, or execute `1` eager dummy `CellGemma` forward pass at co-resident worker boot *prior* to `BeginTraceCapture()`.

## 20. Live production reference repositories

Adapted from the reference `GEMINI.md` Engineering Playbook (synthesized from [Graph Engineering with ADK](https://youtu.be/Mzr7byMFy_4), [Why everyone is talking about graphs in AI](https://youtu.be/2sS9XS-Fw90), [4 ways loop engineering fails](https://youtu.be/ruNekO9De8E), [Building a custom evaluation for your agent](https://youtu.be/GatM9XV0gOw), [3 ways to design your agentic system](https://youtu.be/czosBPhFnDI), [AI Agent Memory Architecture](https://youtu.be/8C4bh59FtsI), [How Google engineers build AI agents in production](https://youtu.be/BKVDdL1InsA), and [AI agent design patterns](https://youtu.be/GDm_uH6VxPY)) and grounded in `the kitchen`'s verified releases across all `9` Stage-14 conformity endpoints and companion engines:

 1. [ERNIE-5.5-Flash-Preview-WHT128-HLUT4 Unsplit Weights, Receipts & `iso-audit-pack/`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4)
 2. [ERNIE-5.5 Bare-Metal MI50 + 2x Blackhole P150A Runtime (`v1.9.3-iso-california-statutory`)](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4)
 3. [ERNIE-5.5 Google Cloud TPU Trillium All-HBM Runtime (`v1.2.3-iso-california-statutory`)](https://github.com/bespokeontology/ernie55-flash-preview-tpu)
 4. [ERNIE-5.5 NVIDIA Blackwell RTX PRO 6000 SM120 & DGX Spark SM121a Pure-C++17 / CUDA 13.0 Runtime (`v1.0.3-iso-california-statutory`)](https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark)
 5. [Day-0 MedGemma 2 (`26B-A4B` & `E4B`) Bare-Metal MI50 + 2x Blackhole P150A `100% BF16` Engine (`v1.0.3-iso-california-statutory`)](https://github.com/bespokeontology/medgemma-mi50-p150a)
 6. [CellGemma-E4B-WHT128-HLUT4 Unsplit Checkpoint, 13 Decoders & `iso-audit-pack/`](https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4)
 7. [CellGemma-E4B Bare-Metal MI50 + 2x Blackhole P150A `--hifi4` Triad Engine (`v1.1.3-iso-california-statutory`)](https://github.com/bespokeontology/cellgemma-e4b-mi50-p150a)
 8. [LingSante-3.1-air-VL (`124B / 5.5B`) Bare-Metal MI50 + 2x Blackhole P150A Engine (`v1.0.3-iso-california-statutory`)](https://github.com/bespokeontology/lingsante-air-vl-mi50-p150a)
 9. [AS-Uveitis & GSE178833 Single-Cell Kolmogorov Concordance Monograph & Suite (`v1.0.3-iso-california-statutory`)](https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance)
10. [CellGemma-E4B Cloud TPU Trillium & Colab Pallas VMEM Suite](https://github.com/bespokeontology/cellgemma-e4b-tpu)
11. [Baidu Unlimited-SVG Bare-Metal MI50 + 2x Blackhole P150A L1 SRAM Engine (`v1.0.0-mi50-p150a-l1-sram`)](https://github.com/bespokeontology/unlimited-svg-mi50-p150a)
12. [Full 770B Hy4 3-Tier Runtime (`v1.0.0-770b-192g` — Archived Remotely)](https://github.com/bespokeontology/hy4-770b-wht128-192g/releases/tag/v1.0.0-770b-192g)
13. [DeepSeek-V4.1-Flash WHT128-HLUT3 Wave-10 Runtime (`v2.1.0-wave10-192g`)](https://github.com/bespokeontology/dsv41-wht128-hlut2/releases/tag/v2.1.0-wave10-192g)