// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ls_config.hpp"
#include "ls_core_kernels.hpp"
#include "ls_hlut4_kernels.hpp"
#include "ls_hlut4_pack.hpp"
#include "ls_kvblk_cache.hpp"
#include "ls_live_progress.hpp"
#include "ls_tokenizer.hpp"
#include "ls_vit.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace lingsante {

struct LsRuntimeOptions {
    std::string model_dir;
    std::string packed_dir;
    std::string kvblk_shm_dir  = "/dev/shm/lingsante_kvblk";
    std::string kvblk_nvme_dir = "/tmp/lingsante_kvblk";
    std::string mode           = "tp4"; // "tp4" | "tp3" | "mi50"
    int max_seq_len            = 8192;
    std::vector<std::string> pci_buses = {
        kPreferredMi50PciBuses[0],
        kPreferredMi50PciBuses[1],
        kPreferredMi50PciBuses[2],
        kPreferredMi50PciBuses[3],
    };
};

struct LsGenerateRequest {
    std::string request_id;
    std::vector<int32_t> prompt_ids;
    std::vector<ChatSegment> segments;
    std::vector<std::string> image_urls;
    const JsonValue* tools = nullptr;
    bool enable_thinking = true;
    bool parallel_tool_calls = true;
    std::string reasoning_effort = "high";
    int max_tokens = 2048;
    SamplingParams sampling;
    bool stream = false;
    bool use_kv_cache = true;
};

struct LsGenerateResult {
    bool ok = false;
    std::string error;
    std::string content;
    std::string reasoning_content;
    std::vector<ParsedToolCall> tool_calls;
    std::string finish_reason = "stop";
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int vision_tokens = 0;
    double vision_rms_norm = 0.0;
    double ttft_ms = 0.0;
    double elapsed_ms = 0.0;
};

struct LsMetricsSnapshot {
    uint64_t requests_total = 0;
    uint64_t requests_ok = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t kv_hits = 0;
    uint64_t kv_misses = 0;
    uint64_t active_seq_len = 0;
    double avg_decode_tps = 0.0;
    int tp_world = 0;
    std::vector<std::string> active_pci_buses;
    bool model_loaded = false;
};

// Binary packed header metadata (legacy reference; primary pack uses unsplit planar SoA .safetensors)
#pragma pack(push, 1)
struct Hlut4PackHeader {
    char     magic[8];        // "LSHLUT41"
    uint32_t version;         // 1
    uint32_t num_layers;      // 42
    uint32_t first_moe_layer; // 2
    uint32_t num_experts;     // 512
    uint32_t hidden_size;     // 2560
    uint32_t moe_inter_size;  // 768
    uint32_t reserved;
};
#pragma pack(pop)

class LsRuntime {
public:
    LsRuntime();
    ~LsRuntime();

    LsRuntime(const LsRuntime&) = delete;
    LsRuntime& operator=(const LsRuntime&) = delete;

    // Pure host construction; all HIP device discovery/alloc happens exclusively inside init()
    bool init(const LsRuntimeOptions& opt, std::string& err);
    void shutdown();

    bool is_ready() const { return ready_.load(std::memory_order_acquire); }
    int tp_world() const { return tp_world_; }
    const LsTokenizer& tokenizer() const { return tokenizer_; }

    // Synchronous / streaming chat generation serialized cleanly over runtime mutex
    using StreamDeltaCallback = std::function<void(const std::string& content_delta,
                                                   const std::string& reasoning_delta,
                                                   const std::vector<StreamToolCallDelta>& tool_deltas,
                                                   const JsonValue& progress_json)>;

    LsGenerateResult generate_chat(const LsGenerateRequest& req,
                                   const StreamDeltaCallback& on_delta,
                                   LsLiveProgress* live_prog = nullptr,
                                   const std::atomic<bool>* cancel_flag = nullptr);

    // Hybrid 7-MLA + 35-KDA KV persistence endpoints
    bool save_kv_state(const std::string& path, std::string& err);
    bool load_kv_state(const std::string& path, std::string& err);
    void reset_kv_state();

    LsMetricsSnapshot metrics() const;

    // Build M-RoPE [8,12,12] cosine/sine tables [M, 32] purely on CPU (zero device trig)
    static void compute_mrope_cos_sin_tables(const std::vector<int>& pos_t,
                                             const std::vector<int>& pos_h,
                                             const std::vector<int>& pos_w,
                                             std::vector<float>& out_cos,
                                             std::vector<float>& out_sin);

private:
    struct RankResources;

    bool init_single_rank(int rank, const std::string& pci_bus,
                          const class SafeTensorsShards& sf, const class SafeTensorsShards* pack_sf,
                          std::string& err);
    bool run_step_tokens(const std::vector<int32_t>& tokens,
                         const std::vector<int>& pos_t,
                         const std::vector<int>& pos_h,
                         const std::vector<int>& pos_w,
                         const std::vector<uint16_t>& image_embeds_bf16,
                         const std::vector<int>& image_token_positions,
                         int start_pos,
                         int32_t& out_next_token,
                         const SamplingParams& samp,
                         const std::vector<int32_t>& history_tokens);

    void forward_rank_tokens(int rank,
                             const std::vector<int32_t>& tokens,
                             const std::vector<float>& rope_cos,
                             const std::vector<float>& rope_sin,
                             const std::vector<uint16_t>& image_embeds_bf16,
                             const std::vector<int>& image_token_positions,
                             int start_pos);

    void snapshot_device_kv(HybridKvSnapshot& snap);
    bool restore_device_kv(const HybridKvSnapshot& snap, std::string& err);
    void start_rank_workers();
    void stop_rank_workers();

    enum class StepSampleMode { FullLogits, GpuTopK };

    LsRuntimeOptions opt_;
    LsModelConfig model_cfg_;
    LsTokenizer tokenizer_;
    LsVisionEncoder vit_;
    KvBlkCacheManager kv_mgr_;
    HostRingAllReduceSlot allreduce_;

    std::atomic<bool> ready_{false};
    int tp_world_ = 0;
    std::vector<std::string> active_buses_;
    std::vector<std::unique_ptr<RankResources>> ranks_;

    // Persistent TP rank worker threads (spawned once in init(), joined in shutdown())
    std::vector<std::thread> rank_threads_;
    std::mutex worker_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_done_cv_;
    bool workers_stop_ = false;
    uint64_t work_epoch_ = 0;
    int workers_pending_ = 0;

    // Step dispatch arguments & preallocated sampling buffers
    const std::vector<int32_t>* step_tokens_ = nullptr;
    std::vector<float> step_cos_;
    std::vector<float> step_sin_;
    const std::vector<uint16_t>* step_img_embeds_ = nullptr;
    const std::vector<int>* step_img_pos_ = nullptr;
    int step_start_pos_ = 0;
    StepSampleMode step_sample_mode_ = StepSampleMode::FullLogits;
    int step_top_k_ = 0;
    std::vector<float> full_logits_;
    std::vector<std::vector<float>> rank_topk_vals_;
    std::vector<std::vector<int32_t>> rank_topk_idxs_;

    // Host state of current cached sequence on GPUs
    std::vector<int32_t> cached_tokens_;
    std::vector<std::string> cached_image_urls_;
    std::vector<std::pair<int, int>> cached_image_grids_;
    int cached_rope_cursor_ = 0;

    // Boundary KDA+MLA snapshot right before generation prompt (<role>ASSISTANT</role>...)
    HybridKvSnapshot boundary_snap_;
    std::vector<std::string> boundary_image_urls_;
    std::vector<std::pair<int, int>> boundary_image_grids_;

    mutable std::mutex exec_mtx_;
    mutable std::mutex metrics_mtx_;
    LsMetricsSnapshot stats_;
};

} // namespace lingsante
