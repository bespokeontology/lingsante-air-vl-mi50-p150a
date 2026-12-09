#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Idempotent Stage-7 GitHub Topics Applicator across all 7 bespokeontology repositories
set -euo pipefail

apply_gh_topics() {
  local repo="$1"
  local payload="$2"
  if gh repo view "$repo" >/dev/null 2>&1; then
    printf '%s\n' "$payload" | gh api -X PUT "repos/${repo}/topics" -H "Accept: application/vnd.github+json" --input - >/dev/null
    echo "[TOPICS-OK] ${repo} (20 ISO + FIPS-205 + Kolmogorov-Dumitrescu + Silicon topics applied)"
  else
    echo "[TOPICS-SKIP] ${repo} not present on remote; check staged_gh remote slug"
  fi
}

apply_gh_topics "bespokeontology/ernie55-flash-preview-wht128-hlut4" '{"names": ["iso-27001", "iso-42001", "iso-24029", "iso-5725", "iec-62304", "fips-205", "slh-dsa", "kolmogorov", "measure-theory", "backward-stability", "numerical-linear-algebra", "zero-egress", "zero-pii", "cpp17", "bare-metal", "rocm-hip", "tt-metal", "blackhole-p150a", "wht128-hlut4", "ernie-5-5"]}'
apply_gh_topics "bespokeontology/ernie55-flash-preview-tpu" '{"names": ["iso-27001", "iso-42001", "iso-24029", "iso-5725", "iec-62304", "fips-205", "slh-dsa", "kolmogorov", "measure-theory", "backward-stability", "numerical-linear-algebra", "zero-egress", "zero-pii", "cpp17", "google-cloud-tpu", "tpu-v6e", "trillium", "pallas", "wht128-hlut4", "ernie-5-5"]}'
apply_gh_topics "bespokeontology/ernie55-flash-preview-cuda-spark" '{"names": ["iso-27001", "iso-42001", "iso-24029", "iso-5725", "iec-62304", "fips-205", "slh-dsa", "kolmogorov", "measure-theory", "backward-stability", "numerical-linear-algebra", "zero-egress", "zero-pii", "cpp17", "cuda", "nvidia-blackwell", "sm120", "sm121a", "wht128-hlut4", "ernie-5-5"]}'
apply_gh_topics "bespokeontology/medgemma2-mi50-p150a" '{"names": ["iso-27001", "iso-42001", "iso-13485", "iso-14971", "iec-62304", "iso-5725", "fips-205", "slh-dsa", "kolmogorov", "backward-stability", "cyclonedx-sbom", "zero-egress", "zero-pii", "cpp17", "rocm-hip", "tt-metal", "blackhole-p150a", "bf16", "wht128-hlut4", "medgemma"]}'
apply_gh_topics "bespokeontology/medgemma-mi50-p150a" '{"names": ["iso-27001", "iso-42001", "iso-13485", "iso-14971", "iec-62304", "iso-5725", "fips-205", "slh-dsa", "kolmogorov", "backward-stability", "cyclonedx-sbom", "zero-egress", "zero-pii", "cpp17", "rocm-hip", "tt-metal", "blackhole-p150a", "bf16", "wht128-hlut4", "medgemma"]}'
apply_gh_topics "bespokeontology/cellgemma-e4b-mi50-p150a" '{"names": ["iso-27001", "iso-42001", "iso-13485", "iso-14971", "iec-62304", "iso-5725", "fips-205", "slh-dsa", "kolmogorov", "backward-stability", "svd-numerical-rank", "zero-egress", "zero-pii", "cpp17", "rocm-hip", "tt-metal", "blackhole-p150a", "bf16", "single-cell-genomics", "cellgemma"]}'
apply_gh_topics "bespokeontology/lingsante-air-vl-mi50-p150a" '{"names": ["iso-27001", "iso-42001", "iso-13485", "iso-24029", "iec-62304", "iso-5725", "fips-205", "slh-dsa", "kolmogorov", "backward-stability", "cyclonedx-sbom", "zero-egress", "zero-pii", "cpp17", "rocm-hip", "tt-metal", "blackhole-p150a", "wht128-hlut4", "medical-vlm", "vision-language-model"]}'
apply_gh_topics "bespokeontology/as-uveitis-kolmogorov-concordance" '{"names": ["iso-27001", "iso-42001", "iso-13485", "iso-14971", "iec-62304", "iso-5725", "fips-205", "slh-dsa", "kolmogorov", "kolmogorov-smirnov", "cramer-von-mises", "measure-theory", "backward-stability", "zero-egress", "zero-pii", "cpp17", "single-cell-rna-seq", "erap1", "hla-b27", "uveitis"]}'
