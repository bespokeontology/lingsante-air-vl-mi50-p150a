# Pure-C++17 / gfx906 HIP Build System
# Model: inclusionAI/LingSante-3.1-air-VL (124.85B, 42L 5:1 KDA + Gated MLA, 512 MoE WHT128-HLUT4, 27L ViT)
# Zero Python anywhere inside engine source, kernel, or tools trees.

CXX      ?= g++
HIPCC    ?= /opt/rocm/bin/hipcc
GCC_DIR  ?= /usr/lib/gcc/x86_64-linux-gnu/11

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -march=native -fopenmp -pthread -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP)
HIPFLAGS := --gcc-install-dir=$(GCC_DIR) -fPIC -std=c++17 -O3 --offload-arch=gfx906 -fno-gpu-rdc \
            -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-command-line-argument $(PREFIX_MAP)
ROCM_INC := -I/opt/rocm/include -Isrc -Imi50
ROCM_LIB := -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lpcre2-8 -lz -ldl -fopenmp -pthread -lrt

BUILD := build
BIN   := bin

CORE_OBJS := $(BUILD)/ls_hlut4_kernels.o \
             $(BUILD)/ls_core_kernels.o \
             $(BUILD)/ls_tokenizer.o \
             $(BUILD)/ls_vit.o \
             $(BUILD)/ls_runtime.o

BINS := $(BIN)/lingsante_vl_fe \
        $(BIN)/lingsante_inspect \
        $(BIN)/lingsante_pack_weights \
        $(BIN)/lingsante_sanitize_verifier \
        $(BIN)/lingsante_sanitize_session \
        $(BIN)/lingsante_session_to_md \
        $(BIN)/lingsante_vit_selftest \
        $(BIN)/lingsante_sse_keepalive_test \
        $(BIN)/lingsante_prefix_cache_test \
        $(BIN)/lingsante_kernel_parity_test

.PHONY: all audit-gfx906 clean

all: $(BINS)

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BUILD)/ls_tokenizer.o: src/ls_tokenizer.cpp src/ls_tokenizer.hpp src/ls_config.hpp src/ls_json.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/ls_hlut4_kernels.o: mi50/ls_hlut4_kernels.hip mi50/ls_hlut4_kernels.hpp src/ls_hlut4_pack.hpp src/ls_config.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/ls_core_kernels.o: mi50/ls_core_kernels.hip mi50/ls_core_kernels.hpp src/ls_config.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/ls_vit.o: mi50/ls_vit.cpp mi50/ls_vit.hpp src/ls_config.hpp src/ls_safetensors.hpp src/ls_json.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BUILD)/ls_runtime.o: mi50/ls_runtime.cpp mi50/ls_runtime.hpp mi50/ls_core_kernels.hpp mi50/ls_hlut4_kernels.hpp mi50/ls_kvblk_cache.hpp mi50/ls_vit.hpp src/ls_config.hpp src/ls_hlut4_pack.hpp src/ls_safetensors.hpp src/ls_tokenizer.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BIN)/lingsante_vl_fe: mi50/lingsante_vl_fe.cpp src/ls_chat_prefix_cache.hpp src/ls_live_progress.hpp src/ls_sse_keepalive.hpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/lingsante_inspect: tools/lingsante_inspect.cpp src/ls_config.hpp src/ls_json.hpp src/ls_safetensors.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/lingsante_pack_weights: tools/lingsante_pack_weights.cpp src/ls_config.hpp src/ls_json.hpp src/ls_safetensors.hpp src/ls_safetensors_writer.hpp src/ls_hlut4_pack.hpp | $(BUILD) $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -fopenmp -pthread -o $@

$(BIN)/lingsante_sanitize_verifier: tools/lingsante_sanitize_verifier.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/lingsante_sanitize_session: tools/lingsante_sanitize_session.cpp src/ls_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/lingsante_session_to_md: tools/lingsante_session_to_md.cpp src/ls_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/lingsante_vit_selftest: tools/lingsante_vit_selftest.cpp $(BUILD)/ls_vit.o mi50/ls_vit.hpp src/ls_config.hpp src/ls_json.hpp src/ls_safetensors.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc -Imi50 $< $(BUILD)/ls_vit.o -lz -fopenmp -pthread -o $@

$(BIN)/lingsante_sse_keepalive_test: tools/lingsante_sse_keepalive_test.cpp src/ls_sse_keepalive.hpp src/ls_live_progress.hpp src/ls_json.hpp src/ls_tokenizer.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -pthread -o $@

$(BIN)/lingsante_prefix_cache_test: tools/lingsante_prefix_cache_test.cpp src/ls_chat_prefix_cache.hpp src/ls_json.hpp src/ls_tokenizer.hpp $(BUILD)/ls_tokenizer.o | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/ls_tokenizer.o -lpcre2-8 -fopenmp -pthread -o $@

$(BIN)/lingsante_kernel_parity_test: tools/lingsante_kernel_parity_test.cpp $(BUILD)/ls_hlut4_kernels.o $(BUILD)/ls_core_kernels.o mi50/ls_hlut4_kernels.hpp mi50/ls_core_kernels.hpp src/ls_hlut4_pack.hpp src/ls_config.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(BUILD)/ls_hlut4_kernels.o $(BUILD)/ls_core_kernels.o $(ROCM_LIB) -o $@

audit-gfx906: | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 --cuda-device-only -S mi50/ls_hlut4_kernels.hip -o $(BUILD)/ls_hlut4_kernels.s
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 --cuda-device-only -S mi50/ls_core_kernels.hip -o $(BUILD)/ls_core_kernels.s
	@tot_fd=0; \
	for f in $(BUILD)/ls_hlut4_kernels.s $(BUILD)/ls_core_kernels.s; do \
	  echo "=== ISA AUDIT $$f ==="; \
	  k=$$(grep -c '\.amdhsa_kernel' "$$f"); \
	  sc=$$(grep -E 'ScratchSize:|private_segment_fixed_size' "$$f" | grep -v -E '[: ]0$$' | wc -l); \
	  sp=$$(grep -E 'scratch_load|scratch_store' "$$f" | wc -l); \
	  tr=$$(grep -E 'v_sin_f32|v_cos_f32' "$$f" | wc -l); \
	  sl=$$(grep -E '\bslc\b' "$$f" | wc -l); \
	  fd=$$(grep -c 'v_dot2_f32_f16' "$$f" || true); \
	  tot_fd=$$((tot_fd + fd)); \
	  echo "  kernels=$$k NZ=$$sc SPILL=$$sp TRIG=$$tr SLC=$$sl FDOT2=$$fd"; \
	  (test "$$sc" -eq 0 && test "$$sp" -eq 0 && test "$$tr" -eq 0 && test "$$sl" -eq 0) || exit 1; \
	done; \
	test "$$tot_fd" -gt 0 || exit 1; \
	pycnt=$$(find src mi50 tools -maxdepth 4 -name '*.py' 2>/dev/null | wc -l); \
	if [ -d scripts ]; then pycnt=$$((pycnt + $$(find scripts -maxdepth 4 -name '*.py' 2>/dev/null | wc -l))); fi; \
	echo "  PYCNT=$$pycnt TOTAL_FDOT2=$$tot_fd"; \
	test "$$pycnt" -eq 0
	@echo "=== GFX906 ISA AUDIT & ZERO-PYTHON CHECK PASSED 100% ==="

clean:
	rm -rf $(BUILD)/*.o $(BUILD)/*.s $(BINS)
