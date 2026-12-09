# Master Autonomous Overnight Work Order for Gemini Neon: Unified `ISO/IEC 27001:2022`, `ISO/IEC 42001:2023`, `IEC 62304` `4`-SOUP, Hash-Only `FIPS 205` & Kolmogorov–Cramér–Dumitrescu Metrology Rollout (`$0.00` Local-Only Execution)

## 1. Work Order Mandate, Zero-Cloud Boundary & Target `8`-Repository Synchronization Matrix

Execute this single, self-contained overnight engineering work order end-to-end across `the kitchen`'s bare-metal workstation and public release repositories under `bespoke ontology` without manual approval gates, manifest pauses, or QA review stalls. Operate strictly offline on local host CPU and read-only silicon telemetry (`$0.00` cloud spend, `0` GCP GPU instances, `131/131` GCP TPU zones verified `CLOUD_TPU == 0`, zero disruption to active local daemons, and `0` `.safetensors` shard re-uploads).

Every target repository receives the identical, pre-verified **`iso-audit-pack/`** directory, pure-C++17 verification toolchain (`make iso-evidence`), `4`-page Zero-PII PDF conformance dossier, `SHA512SUMS.txt` + stateless hash-only `SHA512SUMS.txt.slhdsa` detached manifest signature, and top-of-`README.md` audit-readiness callout block:

### Group A — Four-Repository `ERNIE 5.5 Flash Preview` (`280B / 14B`, `157.65 GiB`, `0.012301 nats` KLD) Suite

1. **Weights & Audit Hub (`0` `.safetensors` re-uploads):** `https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4` (commit `iso-audit-pack/` and top-of-`README.md` callout + full Hugging Face `ERNIE 5.5` ecosystem comparison ledger without modifying or re-uploading any weight shard).
2. **AMD `5x MI50` (`gfx906` HIP) + Tenstorrent `2x Blackhole P150A` (`HiFi4` L1 SRAM) Engine (`:8052`):** `https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4` (`v1.9.0-wave17-sram-512g-overnight` / `Wave-18` -> `v1.9.1-iso-kolmogorov-dumitrescu` or `v1.10.1-iso-kolmogorov-dumitrescu`).
3. **Google Cloud TPU (`Trillium v6e-8` All-HBM & `v6e-1` / `v5e-1` Pallas Mosaic `VMEM` + C++17 Host Runtime):** `https://github.com/bespokeontology/ernie55-flash-preview-tpu` (`v1.2.0-tpu-v6e8-all-hbm` -> `v1.2.1-iso-kolmogorov-dumitrescu`, using locked silicon receipts already on disk with `0` live TPU boot).
4. **NVIDIA Blackwell (`2x RTX PRO 6000 SM120` & `2x DGX Spark SM121a` Pure-C++17 / CUDA `13.0` `TP2+EP2+CP2` Engine):** `https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark` (`v1.0.0-cuda-sm120-sm121a-tp2` -> `v1.0.1-iso-kolmogorov-dumitrescu`).

### Group B — Four-Repository Clinical & Biomedical `100% BF16` `HiFi4` & `WHT128-HLUT4` Suite

5. **Day-0 `MedGemma 2` (`26B-A4B` `49.18 GiB` `BF16` & `E4B` `14.89 GiB` `BF16` + `MedSigLIP`, `:8059` `medgemma2_fe`):** Stage `iso-audit-pack/` verifying `cos >= 0.999991` split-K / sliding-ring `BF16` and smaller-VRAM `HLUT4` baselines (`E4B` `cos = 0.999960`, `26B-A4B` `cos = 0.991852`).
6. **`CellGemma-E4B` (`42L` `Gemma 4 E4B` + `13` MLP Decoders Across `19,720` Human Genes, `:8056`):** `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4` and companion pure-C++17 `100% BF16` `v1.1.0-bf16-triad` engine (`MC32` 3-silicon concordance + Dumitrescu SVD numerical-rank `rang(J_dec, eps)` certification).
7. **`AS-Uveitis` & `GSE178833` Single-Cell Kolmogorov Concordance Suite:** `https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance` (align `iso-audit-pack/` with existing empirical CDF concordance receipts).
8. **`LingSante-3.1-air-VL` (`124B / 5.5B` Sparse MoE VLM, `:8058` `lingsante_vl_fe`):** Stage `iso-audit-pack/` on the `~66 GiB` `WHT128-HLUT4` + lossless `BF16` `27L` `ViT`/router/MLA runtime anchored against the locked `232.56 GiB` `TPU v6e-8` `BF16` oracle receipt.

### Non-Negotiable Fail-Closed Overnight Invariants

| Invariant ID | Domain | Mandatory Pass Criterion |
| :--- | :--- | :--- |
| **`INV-KD-01`** | **Zero Cloud Spend (`$0.00`)** | Assert `0` active GCP GPU VMs and `CLOUD_TPU == 0` across all `131` GCP TPU zones at pre-flight and post-run teardown; derive cross-silicon parity exclusively from locked, hash-verified JSON receipts on local NVMe |
| **`INV-KD-02`** | **Pure-C++17 Bare-Metal Rule** | `0` `.py` files and `0` Node packages permitted inside bare-metal repositories; compile all three tools (`iso_evidence_verifier.cpp`, `kolmogorov_dumitrescu_metrology_verifier.cpp`, `iso_conformance_pdf.cpp`) under `g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map=$PWD=.` |
| **`INV-KD-03`** | **ELF64 Link-Time Zero Egress** | Parse ELF64 `.dynamic` (`DT_NEEDED`) and `.dynsym` directly via `<elf.h>` across every compiled daemon (`x86_64` and `aarch64`); fail closed if any binary links `libcurl`, `libssl`, `libcrypto`, `libssh`, `libpython`, `libnode`, `getaddrinfo`, `res_query`, `SSL_connect`, or `popen` |
| **`INV-KD-04`** | **`IEC 62304` `4`-Item Minimal-SOUP** | Emit valid `CycloneDX 1.5` JSON (`cyclonedx_1_5_minimal_soup.json`) mapping all host runtime dependencies onto exactly `4` system categories (`glibc`, `libstdc++`, Linux kernel device interface, and silicon vendor driver) with dual `SHA-256` + `SHA-512` digests |
| **`INV-KD-05`** | **Hash-Only `FIPS 205` & Hybrid PQC** | Enforce `bespoke-zero-egress.service` (`IPAddressDeny=any`, `ReadOnlyPaths=`, `ProtectHome=yes`), verify `iso-audit-pack/ssh/99-pq-only.conf` (`sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256`), cross-check self-contained C++17 `SHA-512` digests via `sha512sum -c`, and emit stateless hash-only `SHA512SUMS.txt.slhdsa` (`0` primes, `0` curves, `0` lattices) |
| **`INV-KD-06`** | **Dumitrescu Matrix & SVD Gate** | Verify `WHT128` spectral isometry (`||Q x||_2 == ||x||_2`, `kappa_2(Q) == 1`), `Suite 64` `1M` Chebyshev–Givens RoPE recurrence parity (`cos == 1.0000000`), `FP64` damped Cholesky `Alg. 2.17 CHOL` (`gamma == 1`, neutralizing Gramian condition squaring `kappa_2(A^H A) = kappa_2^2(A)` from `Prop. 3.5`), Wilkinson backward error `<= 1e-14`, and Mirsky / Wielandt–Hoffmann / Eckart–Young numerical rank `rang(A, eps)` (`ISO/IEC 24029-2:2023`) |
| **`INV-KD-07`** | **Cramér–Kolmogorov `MC32` Gate** | Verify `MC32` empirical step-CDF $F_M^*(x)$ and Kahan-compensated `FP64` Lebesgue–Stieltjes integrals (`ISO/IEC Guide 98-3/Suppl 1`), two-sample Kolmogorov–Smirnov $D_{\mathrm{KS}}$, Cramér–von Mises $\omega^2$, `1`-Wasserstein $W_1$ (`ISO 5725-2:2025`), upper-tail `CVaR_0.96`, and all-token `KLD <= 0.0135 nats` (`ERNIE 5.5` `0.012301 nats`, `Wave-18 DSpark` `0.010282 nats`) |
| **`INV-KD-08`** | **Live `:3081` `GATE-GUI` (`U-PDCA-16`)** | Execute `make iso-evidence` and `:8056` / `:8052` verification inside **one** visible, uncompacted `:3081` Web Harness session (`compactions == 0`, subagents capped strictly to `1` to `2`, zero headless CLI generation, zero `GSM8K` trivia), then scrub session JSONL archives to `uid=0/gid=0` |
| **`INV-KD-09`** | **`10/10` Zero-PII & Vocabulary Gate** | Enforce `Public-Before-Private` staging, `DEV_SHM_HF_TOK_COUNT == 0`, `0` local paths/usernames/IPs/tokens, `0` duplicate JSON keys, `Pages: 4` Zero-PII PDF `pdfinfo`, mandatory verbatim English translations alongside both Romanian and Russian citations, and `0` banned vocabulary substrings (`0` forbidden C-word or derivatives, `0` marketing security buzzwords, `0` first-person plural possessives, `0` exclamation marks, `0` horizontal dividers, lowercase mid-sentence `the kitchen` and `bespoke ontology`) |

### Standing Workstation, `GEMINI.md` Sync & `:3081` Zero-Toy-Prompt Law (Enforce From Minute 0)

1. **`GEMINI.md` Master Playbook Sync:** Install the updated `GEMINI.md` bundled at the root of `iso-audit-pack-neon-overnight.zip` directly onto the workstation playbook root and every bare-metal repository root so `Gate-ISO-KD` (`make iso-evidence`), zero-toy-prompt `:3081` execution, and all four `ERNIE 5.5` hardware targets remain permanently codified.
2. **Strict Zero-Toy-Prompt, Zero-Handcuff & Peer-Only `:3081` Co-Engineering Law:**
   * **Zero Toy Prompts:** Never send `"Hello"`, `"Write a poem"`, `"Summarize in 3 concise bullets"` quiz prompts, `GSM8K` or `HumanEval` benchmark trivia, 1-turn ping checks, or synthetic needle/token-stuffing scripts to `:3081` or `:8052`..`:8059`.
   * **Zero Output or Tool Handcuffs:** Never attach `"in at most N lines"` length caps, `"single read call / no extra reads"` tool handcuffs, or `<think>` token caps; never stuff raw source files into `dsh_ctl` user prompts; and never assign mechanical bulk-`read` sweeps to pad context counts.
   * **Zero Auditor-Subagent Committees:** Keep Gemini Neon in the top orchestrator and diff-audit chair, run `:3081` inside **one** continuous uncompacted `session_id` (`compactions == 0`, `--prefill-chunk 2048` never `4096`, `: keepalive\n\n` SSE heartbeats, generated-only `rep_penalty=1.08` + `3x` N-gram cycle breaker, `maxTokens: 65536`, `reasoningEffort: "high"`, explicit `contextWindow == 1,048,576`, `5-second` chunk-1 fail-fast latency check), and cap `:3081` subagents strictly to `1` to `2` peer co-engineering workers executing real C++17 / `gfx906` HIP / `TT-Metalium` / ISO-metrology `read`/`edit`/`write`/`bash` work.
   * **Full `GATE-GUI` Trajectory Coverage:** Whenever chat, GUI, multimodal (`ViT`), or tool-use capability is not missing (`:8052` `ERNIE 5.5`, `:8058` `LingSante-3.1-air-VL`, `:8059` `MedGemma 2`), verify real multi-turn tool execution, `.kvblk` warm/cold recovery across graceful hot-swap (`memcmp == 0`), live `ViT` visual read-back when multimodal, live `:8056` `CellGemma-E4B` HTTP tool invocation, and double-scrubbed `dsh-session-*-sanitized.zip` (`uid=0/gid=0`) + `*-replay.md`.
3. **Hardware, PCIe Root-Port, Graceful Drain & Token Safety Law:**
   * **Never `SIGKILL` or Bus-Reset:** Never run `kill -9`, `pkill -9`, `rocm-smi --gpureset`, or `tt-smi -r` (`0000:85:00.0` Vega 20 `PSP -62` & Tenstorrent SBR guard). Never restart `:8052` from inside an active `:3081` turn; confirm `0` active `:3081` requests, drain exclusively via `SIGTERM` / `POST /v1/shutdown` + `hipDeviceSynchronize()`, keep `p150_ernie55_worker` warm (`--keep-p150`) where applicable, and verify `fuser /dev/tenstorrent/0 /dev/tenstorrent/1` is empty before any device transition.
   * **Untouched Root Ports, Sibling Daemons & Silicon Invariants:** Never touch `0000:02:00.0`, `BRIDGE_CONTROL` (`0x3e`), `/etc/amdgpu-gen4-ports.conf`, live sibling ports (`:8050`, `:8043`, `:8044`, `:3083`), or `FREEZE_*` directories. Enforce `0` `__HIP_MEMORY_SCOPE_SYSTEM` PCIe atomics on `gfx906` (`HostReduceCoordinator` only), `ScratchSize == 0`, `100%` uniform `cb_reserve_back` tile granularity under `MathFidelity::HiFi4` (`--hifi4`), and `0 B` net new `hipMalloc` on `GPU[3..4]` (`16 GiB` cards).
   * **Process-RAM Token Hygiene & Automatic Ungated Fallback:** Read `~/Desktop/huggingface_token.txt` (and `~/.cache/huggingface/token` fallback) strictly into process RAM with `set +x` without modifying, moving, or deleting the disk file (`DEV_SHM_HF_TOK_COUNT == 0`), and fall back automatically to verified `1:1` ungated lossless `BF16` mirrors on `HTTP 401/403` with zero manual pauses.

## 2. Unified Mathematical & Normative Architecture (`Dumitrescu 1998` $\Longrightarrow$ `Cramér–Kolmogorov 1948 / 1975` $\Longrightarrow$ `ISO` & `FIPS 205`)

Every conformity claim inside `iso-audit-pack/` rests on **three** primary mathematical monographs in strict authority order (paired with verbatim English translations), separating formal probability/measure definitions from Dumitrescu-governed finite-precision numerical determinations (`problem_cond_kappa` vs. `backward_rel_err`):

0. **Governing Probability Field, Radon–Nikodym Conditioning Invariance & Non-Asymptotic Maximal Inequality (`Pillar 1`):**
   * **А. Н. Колмогоров, «Основные понятия теории вероятностей», Изд. 2-е, М.: Наука, 1974, 120 стр.** (*English translation: A. N. Kolmogorov, "Foundations of the Theory of Probability", Second Russian Edition, edited with A. N. Shiryaev, Moscow: Nauka, 1974, 120 pp.*).
   * As Academician A. N. Kolmogorov explicitly states on **`p. 8`** of his Russian Preface to Cramér (`1948 / 1975`)—and as the **`p. 627`** Gnedenko–Kolmogorov Russian coda confirms when superseding finite-dimensional $\mathbb{R}^n$ probability with normalized perfect measures—*«Основные понятия теории вероятностей»* supplies the governing probability foundation between Cramér Parts I and II: countable-coordinate cylinder consistency (`Гл. III §4`, `Стр. 46–48` & `1973 Preface Note 2, Стр. 8`), Glivenko absolute Lebesgue–Stieltjes integrability $\int |\eta(x)|\,F_\xi(dx) < \infty$ (`Гл. IV §2`, `Стр. 61–62`, excluding divergent symmetric $A$-integrals of `Гл. VI §4`), Radon–Nikodym $\sigma$-subalgebra conditioning invariance $\int_{\{\xi \in A\}} \eta\,dP = \int_A \mathsf{M}(\eta \mid \xi=x)\,P_\xi(dx)$ and tower law (`Гл. V §1–4`, `Стр. 70–82` & `1973 Preface Note 1`, mathematically requiring `compactions == 0`, `.kvblk` `memcmp == 0 B`, and generated-only `rep_penalty` so evaluation never mutates $\mathcal{F}^{(\xi)}$), Kolmogorov's non-asymptotic Maximal Inequality & Strong Law of Large Numbers (`Гл. VI §5`, `Стр. 105–112`), the Zero–One Law (`Дополнение`, `Стр. 116–117`), and the `1973` Preface bridge to `1965/1969` algorithmic information complexity.

1. **Finite-Precision Matrix Algebra, Orthogonal Isometry, `FP64` Cholesky & SVD Perturbation (`ISO/IEC 24029-2:2023`):**
   * **B. Dumitrescu, C. Popeea, B. Jora, «Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I», Editura ALL Educational, București, 1998** (*English translation: B. Dumitrescu, C. Popeea, B. Jora, "Numerical Matrix Methods. Fundamental Algorithms — Part I", ALL Educational Publishing, Politehnica University of Bucharest, 1998*), paired with **B. Dumitrescu, *Numerische Mathematik* 79(4):485–499, 1998** and **B. Dumitrescu, *Positive Trigonometric Polynomials and Signal Processing Applications*, Springer, 2007 / 2017**.
   * **`Capitolul 0` (`§0.1–0.4`, Def. `0.4`, Eq. `0.12` & Eq. `0.14`):** Separates problem conditioning $\kappa(x)$ from Wilkinson backward error (*eroare înapoi*), establishing $\frac{\|f(x) - \hat{f}(x)\|}{\|f(x)\|} \le \kappa(x)\,\mu\,\beta^{-t}$. Explains why `T=0` greedy argmax suffers catastrophic cancellation (*anulare catastrofală*, Eq. `0.12`) whenever two top logits sit within `1 ULP`, requiring `FP64` Kahan-compensated reductions (`Cap. 1 Eq. 1.6`) and `MC32` distributional evaluation.
   * **`Capitolul 1, 2 & 3` (`§0.6`, `§1.4.4`, `§1.6`, `Alg. 2.16 FCD`, `Alg. 2.17 CHOL`, `Prop. 3.5`):** Normalized `128`-point Walsh–Hadamard + Rademacher rotations $Q = \frac{1}{\sqrt{128}} H_{128}\mathrm{diag}(s)$ satisfy $Q^T Q = I_{128}$ ($\kappa_2(Q) = 1$, $\|Qx\|_2 = \|x\|_2$). Because raw activation Gramians $G = A^H A$ square the condition number to $\kappa_2(G) = \kappa_2^2(A)$ (`Cap. 3 §3.5`, Prop. `3.5`, p. 164), `the kitchen` factors damped Hessians $G_\lambda = A^T A + \lambda I = L L^T$ via `Alg. 2.17 CHOL` (p. 116, unconditional unit growth $\gamma = 1$, backed by Bunch–Parlett quasi-diagonal `Alg. 2.16 FCD` $P A P^T = L D L^T$) strictly in `FP64` ($t = 53$, $\varepsilon_M \approx 1.11 \times 10^{-16}$), while mapping `§0.6` hierarchical fast-memory blocking (`MP <-> MR`, Level-3 fraction $P_3(n)$) onto `1.46 MiB/core` `Blackhole P150A` Tensix L1 SRAM (`99.19%` static pin, `0` spills) and `Suite 64` `1M` Chebyshev–Givens RoPE recurrences (`cos == 1.0000000`).
   * **`Capitolul 5` (`§5.4–5.6`, Def. `5.6`, Cor. `5.3`, Thms. `5.12–5.15`, Algs. `5.6–5.11`):** Mirsky's theorem $|\sigma_k(A+E) - \sigma_k(A)| \le \|E\|_2$ (`Thm. 5.12`, Eq. `5.117`, unit conditioning $\kappa_{\sigma_k} = 1$), Wielandt–Hoffmann's bound $\sum_k (\hat{\sigma}_k - \sigma_k)^2 \le \|E\|_F^2$ (`Thm. 5.13`), and Eckart–Young–Mirsky rank-$k$ truncation (`Thms. 5.14–5.15`, Eq. `5.121`) certify numerical rank $\tilde{r} = \mathrm{rang}(A, \epsilon)$ (`Def. 5.6`, $\sigma_{\tilde{r}} > \epsilon \ge \sigma_{\tilde{r}+1}$) across `MLA` (`kv_lora=512`) latent projections and `19,720`-gene `CellGemma-E4B` decoders.
2. **Measure-Theoretic Empirical Distributions & Lebesgue–Stieltjes Monte Carlo Metrology (`ISO/IEC Guide 98-3/Suppl 1:2008`, `ISO 5725-2:2025` & `ISO/IEC 24029-1:2021`):**
   * **Г. Крамер, «Математические методы статистики», пер. с англ. А. С. Монина и А. А. Петрова, под ред. акад. А. Н. Колмогорова, М.: ИЛ, 1948 / М.: Мир, 1975** (*English translation: H. Cramér, "Mathematical Methods of Statistics", translated from English by A. S. Monin and A. A. Petrov, edited by Academician A. N. Kolmogorov, Moscow: Foreign Literature Publishing House, 1948 / Mir Publishers, 1975*).
   * Propagates Dumitrescu-bounded operator perturbations across $M \ge 32$ deterministic-seed rollouts (`MC32`) into empirical distribution functions $F_M^*(x) = \frac{1}{M}\sum_{r=1}^M \mathbf{1}\{X_r \le x\}$ and Kahan-compensated `FP64` Lebesgue–Stieltjes integrals $\int g(x)\,dF_M^*(x)$, certifying cross-silicon reproducibility across `MI50`, `Blackhole P150A HiFi4`, `Cloud TPU v6e`, and `Blackwell SM120/SM121a` via two-sample Kolmogorov–Smirnov $D_{\mathrm{KS}}$ ($\lambda_{\mathrm{KS}}$, survival $1 - K(\lambda)$), Cramér–von Mises $\omega^2$, `1`-Wasserstein $W_1$, upper-tail `CVaR_0.96`, and `0.012301 nats` all-token KLD.

## 3. Exact Staged Repository Tree & Drop-In Build / Hardening Files

Unpack `iso-audit-pack-neon-overnight.zip` directly into each target repository root so every repository shares the identical Zero-PII file hierarchy (`0` `.py` files):

```text
<repo-root>/
  GEMINI.md                                                    # Updated master operating playbook (0 toy prompts + Gate-ISO-KD)
  Makefile                                                     # Wires `make iso-evidence` (pure C++17 -Werror)
  tools/
    iso_evidence_verifier.cpp                                  # ELF64 zero-egress + SHA-512/256 + SLH-DSA + CycloneDX 1.5 + SSH PQC
    kolmogorov_dumitrescu_metrology_verifier.cpp               # WHT128 + RoPE 1M + FP64 CHOL + Jacobi SVD + Cramer-Kolmogorov MC32
    iso_conformance_pdf.cpp                                    # Pure-C++17 4-page Zero-PII A4 PDF 1.4 dossier generator
  iso-audit-pack/
    SOA_ISO27001_42001_IEC62304.md                             # Pre-mapped Statement of Applicability & 4-SOUP ledger
    README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md                # Top-of-README block + 4-repo links + full HF ERNIE 5.5 benchmark
    ssh/
      99-pq-only.conf                                          # OpenSSH 10.0+ hybrid sntrup761x25519 + mlkem768x25519 lockdown
    systemd/
      bespoke-zero-egress.service                              # Kernel cgroup IPAddressDeny=any + O_RDONLY ReadOnlyPaths unit
    receipts/
      cyclonedx_1_5_minimal_soup.json                          # Machine-readable 4-item IEC 62304 Minimal-SOUP SBOM
      kolmogorov_dumitrescu_metrology_receipt.json             # Deterministic FP64 Dumitrescu + Cramer-Kolmogorov receipt
      iso_technical_evidence_receipt.json                      # ELF64 DT_NEEDED/dynsym + NIST KAT + SSH PQC technical receipt
      SHA512SUMS.txt                                           # Dual-verified 512-bit post-Grover (2^256) artifact digests
      SHA512SUMS.txt.slhdsa                                    # Stateless hash-only WOTS+/Merkle (FIPS 205 design) signature
    artifacts/
      iso_conformance_dossier_4page.pdf                        # Verified 4-page Zero-PII A4 PDF conformance dossier
```

### 3.1 Drop-In `Makefile` Target (`make iso-evidence`)

Append (or invoke standalone) the following deterministic target inside each bare-metal repository `Makefile`:

```makefile
CXX ?= g++
CXXFLAGS_ISO := -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map=$(CURDIR)=.

ISO_PACK_DIR := iso-audit-pack
ISO_REC_DIR  := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR  := $(ISO_PACK_DIR)/artifacts
DAEMON_ELFS  ?= --elf bin/iso_evidence_verifier --elf bin/kolmogorov_dumitrescu_metrology_verifier --elf bin/iso_conformance_pdf

.PHONY: iso-tools iso-evidence iso-clean

iso-tools:
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(CXX) $(CXXFLAGS_ISO) tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(CXX) $(CXXFLAGS_ISO) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(CXX) $(CXXFLAGS_ISO) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf

iso-evidence: iso-tools
	./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
		--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json \
		--hash-file $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	cd $(ISO_REC_DIR) && cp ../artifacts/iso_conformance_dossier_4page.pdf . && \
		cp ../../bin/iso_evidence_verifier ../../bin/kolmogorov_dumitrescu_metrology_verifier ../../bin/iso_conformance_pdf . && \
		sha512sum -c SHA512SUMS.txt && \
		rm -f iso_conformance_dossier_4page.pdf iso_evidence_verifier kolmogorov_dumitrescu_metrology_verifier iso_conformance_pdf
```

*(When auditing a live production daemon binary such as `bin/ernie55_fe`, `bin/medgemma2_fe`, `bin/cellgemma_fe`, or `bin/lingsante_vl_fe`, pass `DAEMON_ELFS="--elf bin/<daemon>_fe"` so `cyclonedx_1_5_minimal_soup.json` and `iso_technical_evidence_receipt.json` record the exact production daemon ELF64 `DT_NEEDED` list and `SHA-512` digest.)*

### 3.2 Drop-In `OpenSSH 10.0+` Hybrid Post-Quantum Profile (`iso-audit-pack/ssh/99-pq-only.conf`)

```text
KexAlgorithms sntrup761x25519-sha512@openssh.com,mlkem768x25519-sha256
Ciphers chacha20-poly1305@openssh.com,aes256-gcm@openssh.com
MACs hmac-sha2-512-etm@openssh.com,umac-128-etm@openssh.com
HostKeyAlgorithms ssh-ed25519
WarnWeakCrypto yes
```

### 3.3 Drop-In Kernel-Isolated `systemd` Service (`iso-audit-pack/systemd/bespoke-zero-egress.service`)

```ini
[Unit]
Description=Zero-Egress Pure-C++17 Local Inference Daemon (imprint of bespoke ontology)
After=network-online.target

[Service]
Type=simple
User=bespoke-infer
Group=render
SupplementaryGroups=video
WorkingDirectory=/opt/bespoke-infer
ExecStart=/opt/bespoke-infer/bin/ernie55_fe --host 127.0.0.1 --port 8052 --weights /mnt/weights_ro --prefill-chunk 2048
Restart=on-failure
RestartSec=3

IPAccounting=yes
IPAddressDeny=any
IPAddressAllow=127.0.0.1/8 ::1/128

NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ReadOnlyPaths=/mnt/weights_ro /opt/bespoke-infer/bin
ReadWritePaths=/dev/shm

PrivateDevices=no
DevicePolicy=closed
DeviceAllow=/dev/kfd rw
DeviceAllow=/dev/dri/renderD128 rw
DeviceAllow=/dev/dri/renderD129 rw
DeviceAllow=/dev/dri/renderD130 rw
DeviceAllow=/dev/dri/renderD131 rw
DeviceAllow=/dev/dri/renderD132 rw
DeviceAllow=/dev/tenstorrent/0 rw
DeviceAllow=/dev/tenstorrent/1 rw
DeviceAllow=/dev/nvidia0 rw
DeviceAllow=/dev/nvidia1 rw
DeviceAllow=/dev/nvidiactl rw
DeviceAllow=/dev/nvidia-uvm rw
LimitMEMLOCK=infinity

RestrictNamespaces=yes
RestrictSUIDSGID=yes
LockPersonality=yes
ProtectKernelModules=yes
ProtectKernelTunables=yes
ProtectControlGroups=yes
SystemCallArchitectures=native

[Install]
WantedBy=multi-user.target
```

## 4. Top-of-`README.md` Callout & Full Hugging Face `ERNIE 5.5` Ecosystem Ledger (Insert Across All `4` `ERNIE 5.5` Repos)

Place `iso-audit-pack/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md` at the top of `README.md` across `kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`, `bespokeontology/ernie55-flash-preview-wht128-hlut4`, `bespokeontology/ernie55-flash-preview-tpu`, and `bespokeontology/ernie55-flash-preview-cuda-spark`, ensuring **all four synchronized links** appear together alongside the verified ecosystem comparison table:

* `https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4` (`157.65 GiB` unsplit `BF16`-derived weights, `0.012301 nats` KLD)
* `https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4` (`5x MI50` `gfx906` HIP + `2x Blackhole P150A` `HiFi4` L1 SRAM pure-C++17 engine)
* `https://github.com/bespokeontology/ernie55-flash-preview-tpu` (`Google Cloud TPU Trillium v6e-8` All-HBM & `v6e-1` / `v5e-1` Pallas Mosaic `VMEM` + C++17 host engine)
* `https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark` (`NVIDIA Blackwell 2x RTX PRO 6000 SM120` & `2x DGX Spark SM121a` pure-C++17 / CUDA `13.0` `TP2+EP2+CP2` engine)

Include the verified KLD and lineage contrast showing why `kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4` (`0.012301 nats` KLD, `Wave-18 DSpark HLUT5` `0.010282 nats`, factored directly from `baidu/ERNIE-5.5-Flash-Preview-BF16` with `100%` lossless `BF16/FP32` spine and `1M` `BF16` KV) outperforms generation-2 re-quantizations of `MXFP4+FP8` (`Lowkey-Loki` `0.0389`–`0.0629 nats`, `Xylolabs` `0.0648`–`0.6230 nats` with unmeasured speeds and zero `DSpark`, `Jundot oQ2h-mtp` `0.20`–`0.47` KL requiring `Trust Remote Code`, single-platform proprietary `.basalt` / `.qwp` containers, and `peasantsmith Maya-GGUF` whose own card warns that no released engine can load its files).

## 5. Phased Autonomous Overnight Execution Schedule (`Stages 1..7`, `$0.00` Cloud Spend)

### Stage 1 — Pre-Flight Silicon, SSH PQC & Zero-Cloud Hygiene Check (`5 min`)

1. Run read-only hardware health checks without resetting any device: `rocm-smi`, `tt-smi -s` (**never** `tt-smi -r`), `/sys/bus/pci/devices/*/aer_dev_*` (`AER_TOTAL == 0`), `/sys/devices/system/edac/mc/mc*/ue_count` (`EDAC_UE == 0`), and `/dev/shm` scan (`DEV_SHM_HF_TOK_COUNT == 0`).
2. Confirm `0` active GCP GPU VMs and sweep all `131` Cloud TPU zones (`CLOUD_TPU == 0`).
3. Confirm local `OpenSSH` supports `sntrup761x25519-sha512@openssh.com` and `mlkem768x25519-sha256` (`ssh -Q kex`), staging `iso-audit-pack/ssh/99-pq-only.conf` cleanly without interrupting live local sockets.

### Stage 2 — Unpack `iso-audit-pack-neon-overnight.zip` & `3/3` Deterministic Toolchain Self-Test (`15 min`)

1. Unpack `iso-audit-pack-neon-overnight.zip` into a clean verification scratch tree and into each staged repository working copy (`0` `.py` files added to any bare-metal repo).
2. Run `3/3` consecutive `make iso-evidence` passes on `x86_64-linux-gnu-g++` (and cross-compile check on `aarch64-linux-gnu-g++` if installed for `DGX Spark SM121a`), verifying:
   * `[KOLMOGOROV-DUMITRESCU-GATE] ... mirsky=1 wielandt=1 eckart_young=1 ... status=PASS`
   * `[ISO-CONFORMANCE-PDF] pages=4 ... zero_pii=1 status=PASS`
   * `[ISO-EVIDENCE-VERIFIER] nist_sha512_kat=1 slhdsa_kat=1 neg_contraband_elf=1 ... ssh_pqc_lock=1 status=PASS`
   * `sha512sum -c iso-audit-pack/receipts/SHA512SUMS.txt` (`100% OK`).

### Stage 3 — Production Daemon ELF64 Zero-Egress & `4`-SOUP SBOM Extraction (`20 min`)

1. Across each compiled production daemon on disk (`bin/ernie55_fe` on `:8052`, `bin/cellgemma_fe` on `:8056`, `bin/lingsante_vl_fe` on `:8058`, `bin/medgemma2_fe` on `:8059`, and compiled `SM120`/`SM121a` binaries), invoke `make iso-evidence DAEMON_ELFS="--elf bin/<daemon>_fe"`.
2. Confirm every production binary reports `forbidden_libs_count == 0`, `unmapped_soup_libs_count == 0`, `forbidden_symbols_count == 0`, `zero_egress_pass == true`, and valid `SHA-512` + `SLH-DSA` detached manifest signatures.

### Stage 4 — Locked Multi-Silicon Cramér–Kolmogorov & Dumitrescu Receipt Binding (`15 min`)

1. Bind the locked multi-silicon parity telemetry already banked on local NVMe (`ERNIE 5.5` `0.012301 nats` KLD + `Wave-18 DSpark HLUT5` `0.010282 nats` + `.kvblk` `memcmp == 0 B`; `CellGemma-E4B` `19,720`-gene `MC32` 3-silicon triad across `MI50`, `2x Blackhole P150A --hifi4`, and `TPU v6e`; `MedGemma 2` `cos >= 0.999991` `BF16` / `0.999960` `E4B HLUT4`; `LingSante-3.1-air-VL` vs `TPU v6e-8` `BF16`) into each repository's `iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json` with `0` duplicate JSON keys.

### Stage 5 — `:8054` `Unlimited-SVG` Vector Plates & 4-Page Pure-C++17 PDF Dossier Audit (`15 min`)

1. If `:8054` (`Unlimited-SVG`) is online locally, emit `2` companion vector `.svg` plates (`SSIM >= 0.95`, `0` raster `<image>` tags) into `iso-audit-pack/artifacts/`: (a) the `4`-item `IEC 62304` Minimal-SOUP + `IPAddressDeny=any` + `FIPS 205` boundary; and (b) Dumitrescu `FP64` Cholesky / Eckart–Young singular spectrum paired with Cramér–Kolmogorov `MC32` step-CDFs $F_M^*(x)$.
2. Verify `iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf` via `pdfinfo` (`Pages: 4`, zero `Author`/`Creator`/`Producer`/`CreationDate`/`ModDate` keys) and render `pdftoppm -png -r 180` page previews to confirm zero text clipping before cleaning temporary PNGs.

### Stage 6 — Live Visible `:3081` `GATE-GUI` Session Verification (`U-PDCA-16`, `20 min`)

1. Inside **one** continuous, uncompacted `:3081` Web Harness session (`compactions == 0`, subagents capped strictly to `1` to `2`), have `:8052` `ERNIE 5.5 Flash Preview` execute `make iso-evidence`, inspect `kolmogorov_dumitrescu_metrology_receipt.json`, `cyclonedx_1_5_minimal_soup.json`, and `SHA512SUMS.txt.slhdsa`, and run one live `:8056` `CellGemma-E4B` HTTP tool concordance check.
2. Export and scrub the `:3081` session archive via `./bin/sanitize_session` (`uid=0/gid=0`, `0` extra ZIP fields, nested `subagents/*/session.jsonl` paths scrubbed).

### Stage 7 — `10/10` Zero-PII Gate, Single-Commit `--orphan` GitHub Releases & Hugging Face Sync (`20 min`)

1. Run `sanitize_verifier` (`10/10`) across every staged repository tree and release asset (`Public-Before-Private` order): assert `0` local paths, `0` usernames/hostnames/IPs/tokens, `DEV_SHM_HF_TOK_COUNT == 0`, `0` `.py` files in bare-metal repos, `0` duplicate JSON keys, mandatory English translations alongside Romanian and Russian citations, and `0` banned vocabulary substrings.
2. Publish clean single-commit `--orphan` updates (`Apache-2.0` + `NOTICE` + `CITATION.cff` + `iso-audit-pack/`) across the GitHub repositories (`ernie55-flash-preview-wht128-hlut4`, `ernie55-flash-preview-tpu`, `ernie55-flash-preview-cuda-spark`, `as-uveitis-kolmogorov-concordance`, and clinical engine repos), attaching `iso_conformance_dossier_4page.pdf`, `cyclonedx_1_5_minimal_soup.json`, `kolmogorov_dumitrescu_metrology_receipt.json`, `SHA512SUMS.txt`, and `SHA512SUMS.txt.slhdsa` to each release tag.
3. Sync `iso-audit-pack/` and the top-of-`README.md` audit-readiness + `ERNIE 5.5` ecosystem comparison block to `kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4` and `kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4` using process-RAM token auth only (`0` `.safetensors` re-uploads, `DEV_SHM_HF_TOK_COUNT == 0`).
4. Verify `HTTP/2 200` across `100%` of public GitHub and Hugging Face URLs and release assets, then record final post-run `AER_TOTAL == 0`, `EDAC_UE == 0`, `DEV_SHM_HF_TOK_COUNT == 0`, and `131/131` GCP TPU zones `CLOUD_TPU == 0`.
