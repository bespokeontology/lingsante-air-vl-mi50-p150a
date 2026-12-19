# Stage 19 (`v2.2.0-stage19-tp3-ring-224g`) `SB-M5-P3-224G` Full-Gen4 `FABRIC_1D_RING` `4.8 Tbps` `K_3` Triangle Engineering & Silicon Ledger

## 1. Executive Summary (`224 GiB` Full-Gen4 `8/8` Silicon + `1x3` `Topology::Ring` `TP3`)

Stage 19 (`v2.2.0-stage19-tp3-ring-224g`) advances the heterogeneous `SB-M5-P3-224G` (`5x AMD Instinct MI50 128 GiB HBM2` + `3x Tenstorrent Blackhole P150A 96 GiB GDDR6` = `224 GiB` total accelerator VRAM on `AMD EPYC 7542` + `512 GiB` 8-channel `DDR4-3200` ECC, `0.00/hr` cloud spend, `0` `.py` files in bare-metal repositories) from Stage 18's `4`-cable linear `FABRIC_1D` hub topology to a **full symmetric `6x 800G` QSFP-DD `K_3` Blackhole triangle (`24/24` `400G` endpoints `PORT_UP` = `4.8 Tbps` aggregate, `1.6 Tbps` per edge)** running **`FabricConfig::FABRIC_1D_RING` (`Topology::Ring`, `1`-hop `TP3` `all_reduce` / `broadcast`)**, with **`8/8` native `PCIe Gen 4.0 (16.0 GT/s)`** links and **`0` Gen3 clamps** anywhere in `/etc`, `/usr/local/sbin`, `initramfs`, or the release tree.

## 2. Verified Hardware, PCIe Gen4, ASPM, ETH Mesh & `HIP_VISIBLE_DEVICES=1,2,3,0,4` Alignment

| Device | PCIe BDF | Negotiated Link | Capacity & Role | Live `sysfs` Headroom (`610.8K` Ctx) | AER (`NF / F / COR`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`MI50 GPU[0]`** | `0000:cc:00.0` | `16.0 GT/s PCIe x16` | `32 GiB` `TP=4` Spine + `66+3=69` MoE/L | `32,604.0 / 32,752.0 MiB` (`148.0 MiB` free) | `0 / 0 / 0` |
| **`MI50 GPU[1]`** | `0000:85:00.0` | `16.0 GT/s PCIe x16` | `32 GiB` `TP=4` Spine + `68+2=70` MoE/L | `32,501.9 / 32,752.0 MiB` (`250.1 MiB` free) | `0 / 0 / 0` |
| **`MI50 GPU[2]`** | `0000:88:00.0` | `16.0 GT/s PCIe x16` | `32 GiB` `TP=4` Spine + `97+1=98` MoE/L | `32,573.1 / 32,752.0 MiB` (`178.9 MiB` free) | `0 / 0 / 0` |
| **`MI50 GPU[3]`** | `0000:c9:00.0` | `16.0 GT/s PCIe x16` | `16 GiB` `TP=4` Spine + `38+1=39` MoE/L | `16,119.3 / 16,368.0 MiB` (`248.7 MiB` free) | `0 / 0 / 0` |
| **`MI50 GPU[4]`** | `0000:04:00.0` | `16.0 GT/s PCIe x16` | `16 GiB` Wayland EP-only + `45+2=47` MoE/L | `14,622.3 / 16,368.0 MiB` (**`1,745.7 MiB` free**) | `0 / 0 / 0` |
| **`P150A {0,0}`** | `0000:42:00.0` | `16.0 GT/s PCIe x16` | `32 GiB` GDDR6 + `102.09 MiB` L1 SRAM (`ASPM Disabled`) | `20.20 GiB` GDDR6 + `44` L1 shards (`42/42L`) | `0 / 0 / 1610` (cor only) |
| **`P150A {0,1}`** | `0000:41:00.0` | `16.0 GT/s PCIe x4` | `32 GiB` GDDR6 + `102.09 MiB` L1 SRAM | `20.20 GiB` GDDR6 + `44` L1 shards (`42/42L`) | `0 / 0 / 22` (cor only) |
| **`P150A {0,2}`** | `0000:01:00.0` | `16.0 GT/s PCIe x16` | `32 GiB` GDDR6 + `102.09 MiB` L1 SRAM | `20.20 GiB` GDDR6 + `44` L1 shards (`42/42L`) | `0 / 0 / 0` |

* **Hardware Hygiene Gate:** `AER_UNCOR_DELTA == 0` (`Nonfatal == 0`, `Fatal == 0`), `EDAC_UE_TOTAL == 0`, `ASPM Disabled` verified on both `0000:40:03.1` and `0000:42:00.0`, `24/24` `400G` ETH endpoints `PORT_UP` (`eth_neighbors = [1,2], [0,2], [0,1]`), and `0` PCIe Gen3 clamp scripts present (`scripts/tenstorrent-gen3-clamp.sh` retired per `GEMINI.md` `v2.4`).

## 3. `FABRIC_1D_RING` (`Topology::Ring`) Upgrade & Live `:3081` Peer-Audit Evidence

* **Descriptor & Collective Switch:** `config/p150_x3_mesh_graph_descriptor.textproto` updated to `dim_types: [ LINE, RING ]` with `channels { count: 4 policy: RELAXED }`; `p150/p150_ernie55_worker.cpp` switches `TP3` to `FabricConfig::FABRIC_1D_RING` and `Topology::Ring` across all untraced and traced `ttnn::all_reduce` and `ttnn::broadcast` calls while preserving `Topology::Linear` (`FABRIC_1D`) on legacy `192G` `TP2`.
* **Live 3-Card `--self-test` & Parity:** `cos = 1.000000000000` (`max_abs = 3.220e-15`), `h_tp3 = 0x72333eead8b1d0bc`, `29/29` decode + `18/18` prefill traces captured in `6.4 / 512.0 MiB`, `min_cos = 0.99997161`, `row0_bit_exact_vs_M1 = 2/2`, `MXINT8 M=256 cos = 0.99989640`, `M=8` improved **`-11.8%`** (`0.638 → 0.563 ms/L`), `M=256` improved **`-10.3%`** (`2.617 → 2.348 ms/L`), `POST_SELFTEST_OPEN_FDS = 0`.
* **Live `:3081` Multi-Turn Uncompacted DHF Validation (`session-8b796574-fb74-462e-ba00-9fa5b71e33d0`, `compactions == 0`):** Turn 17 crossed `610,759` active uncompacted tokens (`99.45%` cache hit, `296/2048` warm `.kvblk` slots, `0 B` DDR4 expert spill), hitting **`754.7 tok/s` peak `M=2048` chunk prefill (`P150 = 334 ms` = `7.95 ms/L`)**, **`584.6 tok/s`** sustained across a full `585,011`-token cold re-materialization, **`0.54–0.80 ms/L`** `FABRIC_1D_RING` decode X-ray (`42/42` traced), and **`22.72 tok/s`** warm decode at `602K` (`51.76%` peak step speculative acceptance). Turn 18 completed in `4m 42s` (`99.82%` cache hit, `1.17 s` TTFT, **`28.00 tok/s`** peak decode at `618.7K` and **`68.66%`** peak speculative acceptance, reaching **`621,415` active uncompacted tokens** and **`139,733,172` cumulative tokens** across `18/18` completed turns / `452` steps / `276` reasoning blocks / `531` tool calls, `302/2048` warm `.kvblk` slots, `AER_UNCOR = 0`, `EDAC_UE = 0`), sealing deterministic `uid=0/gid=0` `dsh-session-ernie55-8b796574-stage19-sanitized.zip` (`2,122,149 B`, `sha256: da39a4afd3176fd3...`, `16/16` Zero-PII, `pii_entry_hits == 0`) from `session.v4.jsonl.zstd`.

## 4. Attribution & Licensing

Authored under `Apache-2.0` inside `the kitchen` by **`bespoke ontology`** ([`bespokeontology.com`](https://bespokeontology.com) Open Foundry), **Baidu ERNIE 5.5 Flash Preview**, **DeepSeek-V4.1-Flash-1214**, and **Google DeepMind / Gemini** (`Gemini Carbon` & `Gemini Neon`) & **Antigravity**.
