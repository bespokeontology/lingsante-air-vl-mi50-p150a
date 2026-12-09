// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 ELF64 Memory-Hardening (Full RELRO, NX Stack, 0 RWX, PIE) Auditor
// Parses Elf64_Ehdr, Elf64_Phdr, and SHT_DYNAMIC directly via <elf.h> (0 external libs).
// Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map="$PWD"=. -Wl,-z,relro,-z,now -Wl,-z,noexecstack iso_elf_hardening_auditor.cpp -o iso_elf_hardening_auditor
// Attribution: bespoke ontology (the kitchen), Baidu ERNIE 5.5 Flash Preview, Google Gemini

#include <elf.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct HardeningResult {
  std::string category;
  std::string basename;
  std::string arch = "unknown";
  size_t bytes = 0;
  bool valid_elf64 = false;
  bool is_pie = false;
  int pt_load_count = 0;
  int rwx_pt_load_count = 0;
  bool has_gnu_stack = false;
  bool nx_stack = false;
  bool has_gnu_relro = false;
  bool has_bind_now = false;
  bool full_relro = false;
  bool zero_rwx_and_nx = false;
  bool all_hardening_pass = false;
};

HardeningResult inspect_elf(const std::string& category, const fs::path& p) {
  HardeningResult r{};
  r.category = category;
  r.basename = p.filename().string();
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs.is_open()) return r;
  std::vector<uint8_t> img((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  r.bytes = img.size();
  if (img.size() < sizeof(Elf64_Ehdr)) return r;

  Elf64_Ehdr eh{};
  std::memcpy(&eh, img.data(), sizeof(eh));
  if (eh.e_ident[EI_MAG0] != ELFMAG0 || eh.e_ident[EI_MAG1] != ELFMAG1 ||
      eh.e_ident[EI_MAG2] != ELFMAG2 || eh.e_ident[EI_MAG3] != ELFMAG3 ||
      eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_ident[EI_DATA] != ELFDATA2LSB) {
    return r;
  }
  r.valid_elf64 = true;
  if (eh.e_machine == EM_X86_64) r.arch = "x86_64";
  else if (eh.e_machine == EM_AARCH64) r.arch = "aarch64";
  r.is_pie = (eh.e_type == ET_DYN);

  // Parse Program Headers (Elf64_Phdr)
  if (eh.e_phoff > 0 && eh.e_phentsize == sizeof(Elf64_Phdr) &&
      eh.e_phoff + static_cast<uint64_t>(eh.e_phnum) * sizeof(Elf64_Phdr) <= img.size()) {
    for (uint16_t i = 0; i < eh.e_phnum; ++i) {
      Elf64_Phdr ph{};
      std::memcpy(&ph, img.data() + eh.e_phoff + static_cast<size_t>(i) * sizeof(Elf64_Phdr), sizeof(ph));
      if (ph.p_type == PT_LOAD) {
        ++r.pt_load_count;
        if ((ph.p_flags & (PF_W | PF_X)) == (PF_W | PF_X)) {
          ++r.rwx_pt_load_count;
        }
      } else if (ph.p_type == PT_GNU_STACK) {
        r.has_gnu_stack = true;
        r.nx_stack = ((ph.p_flags & PF_X) == 0);
      } else if (ph.p_type == PT_GNU_RELRO) {
        r.has_gnu_relro = true;
      }
    }
  }

  // Parse SHT_DYNAMIC for DT_BIND_NOW / DT_FLAGS(DF_BIND_NOW) / DT_FLAGS_1(DF_1_NOW)
  if (eh.e_shoff > 0 && eh.e_shentsize == sizeof(Elf64_Shdr) &&
      eh.e_shoff + static_cast<uint64_t>(eh.e_shnum) * sizeof(Elf64_Shdr) <= img.size()) {
    for (uint16_t i = 0; i < eh.e_shnum; ++i) {
      Elf64_Shdr sh{};
      std::memcpy(&sh, img.data() + eh.e_shoff + static_cast<size_t>(i) * sizeof(Elf64_Shdr), sizeof(sh));
      if (sh.sh_type == SHT_DYNAMIC && sh.sh_offset + sh.sh_size <= img.size()) {
        const size_t cnt = static_cast<size_t>(sh.sh_size / sizeof(Elf64_Dyn));
        for (size_t d = 0; d < cnt; ++d) {
          Elf64_Dyn dyn{};
          std::memcpy(&dyn, img.data() + sh.sh_offset + d * sizeof(Elf64_Dyn), sizeof(dyn));
          if (dyn.d_tag == DT_NULL) break;
          if (dyn.d_tag == DT_BIND_NOW) r.has_bind_now = true;
          if (dyn.d_tag == DT_FLAGS && (dyn.d_un.d_val & DF_BIND_NOW) != 0) r.has_bind_now = true;
#ifdef DF_1_NOW
          if (dyn.d_tag == DT_FLAGS_1 && (dyn.d_un.d_val & DF_1_NOW) != 0) r.has_bind_now = true;
#endif
        }
      }
    }
  }

  r.full_relro = r.has_gnu_relro && r.has_bind_now;
  r.zero_rwx_and_nx = r.valid_elf64 && (r.rwx_pt_load_count == 0) && r.has_gnu_stack && r.nx_stack;
  r.all_hardening_pass = r.zero_rwx_and_nx && r.full_relro;
  return r;
}

} // namespace

int main(int argc, char** argv) {
  std::vector<std::pair<std::string, std::string>> targets;
  std::string json_out;
  bool strict_relro = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--elf" && i + 1 < argc) {
      const std::string s = argv[++i];
      const size_t eq = s.find('=');
      if (eq != std::string::npos) targets.emplace_back(s.substr(0, eq), s.substr(eq + 1));
      else targets.emplace_back("daemon", s);
    } else if (a == "--json" && i + 1 < argc) {
      json_out = argv[++i];
    } else if (a == "--strict-full-relro") {
      strict_relro = true;
    }
  }

  int n_rwx_nx = 0, n_full_relro = 0, n_partial_relro = 0, n_pie = 0;
  std::ostringstream j;
  j << "{\n";
  j << "  \"schema\": \"bespoke-ontology.elf64-memory-hardening-audit.v1\",\n";
  j << "  \"normative_controls\": [\"ISO/IEC 27001:2022 A.8.25\", \"ISO/IEC 27001:2022 A.8.26\", \"ISO/IEC 27001:2022 A.8.28\", \"IEC 62304 Clause 5.1.7\"],\n";
  j << "  \"binaries_audited\": " << targets.size() << ",\n";
  j << "  \"binaries\": [\n";

  bool fail = false;
  for (size_t i = 0; i < targets.size(); ++i) {
    const auto r = inspect_elf(targets[i].first, targets[i].second);
    if (r.zero_rwx_and_nx) ++n_rwx_nx;
    if (r.full_relro) ++n_full_relro;
    else if (r.has_gnu_relro) ++n_partial_relro;
    if (r.is_pie) ++n_pie;
    if (!r.zero_rwx_and_nx || (strict_relro && !r.full_relro)) fail = true;

    std::printf("[ELF-HARDEN] %-10s %-34s %-7s pie=%d rwx=%d nx=%d relro=%s\n",
                r.category.c_str(), r.basename.c_str(), r.arch.c_str(),
                r.is_pie ? 1 : 0, r.rwx_pt_load_count, (r.has_gnu_stack && r.nx_stack) ? 1 : 0,
                r.full_relro ? "FULL" : (r.has_gnu_relro ? "PARTIAL" : "NONE"));

    j << "    {\"category\": \"" << r.category << "\", \"basename\": \"" << r.basename
      << "\", \"arch\": \"" << r.arch << "\", \"bytes\": " << r.bytes
      << ", \"valid_elf64\": " << (r.valid_elf64 ? "true" : "false")
      << ", \"pie_et_dyn\": " << (r.is_pie ? "true" : "false")
      << ", \"pt_load_count\": " << r.pt_load_count
      << ", \"rwx_pt_load_count\": " << r.rwx_pt_load_count
      << ", \"has_pt_gnu_stack\": " << (r.has_gnu_stack ? "true" : "false")
      << ", \"nx_stack\": " << (r.nx_stack ? "true" : "false")
      << ", \"has_pt_gnu_relro\": " << (r.has_gnu_relro ? "true" : "false")
      << ", \"has_bind_now\": " << (r.has_bind_now ? "true" : "false")
      << ", \"relro_mode\": \"" << (r.full_relro ? "full" : (r.has_gnu_relro ? "partial" : "none")) << "\""
      << ", \"zero_rwx_and_nx_pass\": " << (r.zero_rwx_and_nx ? "true" : "false")
      << ", \"full_hardening_pass\": " << (r.all_hardening_pass ? "true" : "false")
      << "}" << (i + 1 < targets.size() ? "," : "") << "\n";
  }

  j << "  ],\n";
  j << "  \"summary\": {\n";
  j << "    \"total\": " << targets.size() << ",\n";
  j << "    \"zero_rwx_and_nx_count\": " << n_rwx_nx << ",\n";
  j << "    \"full_relro_count\": " << n_full_relro << ",\n";
  j << "    \"partial_relro_count\": " << n_partial_relro << ",\n";
  j << "    \"pie_count\": " << n_pie << "\n";
  j << "  },\n";
  j << "  \"overall_status\": \"" << (fail ? "FAIL" : "PASS") << "\"\n";
  j << "}\n";

  if (!json_out.empty()) {
    std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
    ofs << j.str();
  }
  return fail ? 1 : 0;
}
