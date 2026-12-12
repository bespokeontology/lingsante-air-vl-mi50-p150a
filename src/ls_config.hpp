// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Exact Architectural Constants & Config for inclusionAI/LingSante-3.1-air-VL
// Model Type: bailing_moe_v3_vl (124.85B total / 5.5B active, 42L 5:1 KDA + Gated MLA, 512 MoE, 27L ViT 1152)
// Zero Python anywhere.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#ifndef __HIPCC__
#include "ls_json.hpp"
#include <cctype>
#include <filesystem>
#endif

namespace lingsante {

// ---- Core Transformer Dimensions ----
inline constexpr int   kVocabSize             = 157184;
inline constexpr int   kHiddenSize            = 2560;
inline constexpr int   kNumLayers             = 42;
inline constexpr int   kDenseInterSize        = 6144;
inline constexpr int   kFirstKDenseReplace    = 2;     // L00, L01 dense SwiGLU MLP; L02..L41 sparse MoE
inline constexpr int   kNumMoeLayers          = kNumLayers - kFirstKDenseReplace; // 40
inline constexpr int   kLayerGroupSize        = 6;     // 5:1 KDA + Gated MLA at {5, 11, 17, 23, 29, 35, 41}
inline constexpr int   kNumMlaLayers          = kNumLayers / kLayerGroupSize;   // 7
inline constexpr int   kNumKdaLayers          = kNumLayers - kNumMlaLayers;     // 35
inline constexpr float kRmsNormEps            = 1e-6f;
inline constexpr int   kMaxPositionEmbeddings = 131072;
inline constexpr int   kMaxPositionYarn       = 262144;
inline constexpr double kRopeTheta            = 6000000.0;

// ---- 3D M-RoPE [T, H, W] = [8, 12, 12] ----
inline constexpr int   kMropeSection[3]       = {8, 12, 12};
inline constexpr int   kMropeTotalPairs       = 32;    // qk_rope_head_dim / 2

// ---- KDA (Kimi Delta Attention, 35 Linear-Attention Layers) ----
inline constexpr int   kKdaHeads              = 32;
inline constexpr int   kKdaHeadDim            = 128;
inline constexpr int   kKdaProjDim            = kKdaHeads * kKdaHeadDim; // 4096
inline constexpr int   kKdaConvKernel         = 4;
inline constexpr float kKdaLowerBound         = -5.0f;
inline constexpr bool  kKdaLinearSilu         = true;
inline constexpr bool  kKdaNoLora             = true;
inline constexpr float kKdaQScale             = 0.08838834764831844655f; // 1 / sqrt(128)

// ---- Absorbed Gated MLA (7 Full-Attention Layers) ----
inline constexpr int   kMlaHeads              = 32;
inline constexpr int   kMlaKvLoraRank         = 512;
inline constexpr int   kMlaQkNopeDim          = 128;
inline constexpr int   kMlaQkRopeDim          = 64;
inline constexpr int   kMlaQkHeadDim          = 192;   // 128 + 64
inline constexpr int   kMlaVHeadDim           = 128;
inline constexpr int   kMlaKvLatentDim        = 576;   // 512 + 64
inline constexpr int   kMlaQProjOutDim        = kMlaHeads * kMlaQkHeadDim;              // 6144
inline constexpr int   kMlaKvBProjOutDim      = kMlaHeads * (kMlaQkNopeDim + kMlaVHeadDim); // 8192
inline constexpr float kMlaAttnScale          = 0.07216878364870322f; // 1 / sqrt(192)

// ---- Sparse MoE (Layers 2..41: 512 Routed Top-8 + 1 Shared) ----
inline constexpr int   kNumExperts            = 512;
inline constexpr int   kNumExpertsPerTok      = 8;
inline constexpr int   kMoeInterSize          = 768;
inline constexpr int   kNumSharedExperts      = 1;
inline constexpr int   kSharedInterSize       = 768;
inline constexpr int   kRouterNGroup          = 8;
inline constexpr int   kRouterTopkGroup       = 4;
inline constexpr int   kRouterGroupSize       = kNumExperts / kRouterNGroup; // 64
inline constexpr float kRoutedScalingFactor   = 2.5f;

// Per-layer SwiGLU limit clamping arrays (config.json):
//   expert_swiglu_limit_list:       0 for L0..34, 4.0 for L35..41
//   share_expert_swiglu_limit_list: 0 for L0..33, 5.0 for L34..39, 7.0 for L40..41
inline constexpr std::array<float, kNumLayers> kExpertSwigluLimit = {
    0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,4,4,4,4,4, 4,4
};
inline constexpr std::array<float, kNumLayers> kSharedSwigluLimit = {
    0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0, 0,0,0,0,5,5,5,5,5,5, 7,7
};

// ---- 27-Layer 1152-dim ViT (Qwen3VLMoeVisionModel) & linear_proj ----
inline constexpr int   kVitDepth              = 27;
inline constexpr int   kVitHidden             = 1152;
inline constexpr int   kVitHeads              = 16;
inline constexpr int   kVitHeadDim            = 72;    // 1152 / 16
inline constexpr int   kVitInter              = 4304;
inline constexpr int   kVitPatch              = 16;
inline constexpr int   kVitTemporalPatch      = 2;
inline constexpr int   kVitMerge              = 2;
inline constexpr int   kVitInChannels         = 3;
inline constexpr int   kVitPatchFlatDim       = kVitInChannels * kVitTemporalPatch * kVitPatch * kVitPatch; // 1536
inline constexpr int   kVitPosNum             = 2304;  // 48 * 48
inline constexpr int   kVitPosGrid            = 48;
inline constexpr int   kVitMergeDim           = kVitHidden * kVitMerge * kVitMerge; // 4608
inline constexpr float kVitLnEps              = 1e-6f;
inline constexpr double kVitRopeTheta         = 10000.0;
inline constexpr float kClipMean[3]           = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float kClipStd[3]            = {0.26862954f, 0.26130258f, 0.27577711f};
inline constexpr int   kVitMinPixels          = 4096;
inline constexpr int   kVitMaxPixels          = 4194304;
inline constexpr int   kVitResampleNearest    = 0;
inline constexpr int   kVitResampleBilinear   = 2;
inline constexpr int   kVitResampleBicubic    = 3;

// ---- WHT128-HLUT4 Planar SoA Constants & Multi-Tier SRAM Pinning ----
inline constexpr int      kWhtBlock              = 128;
inline constexpr uint64_t kMoeLayers             = uint64_t(kNumMoeLayers);   // 40
inline constexpr uint64_t kRoutedExperts         = uint64_t(kNumExperts);     // 512
inline constexpr uint64_t kBlocksGate            = uint64_t(kMoeInterSize) * (uint64_t(kHiddenSize) / kWhtBlock);   // 15,360
inline constexpr uint64_t kBlocksUp              = uint64_t(kMoeInterSize) * (uint64_t(kHiddenSize) / kWhtBlock);   // 15,360
inline constexpr uint64_t kBlocksDown            = uint64_t(kHiddenSize)   * (uint64_t(kMoeInterSize) / kWhtBlock); // 15,360
static_assert(kBlocksGate == 15360 && kBlocksUp == 15360 && kBlocksDown == 15360, "Symmetric 15,360 blocks");

inline constexpr uint64_t kBlocksPerExpert       = kBlocksGate + kBlocksUp + kBlocksDown;            // 46,080
inline constexpr uint64_t kParamsPerExpert       = kBlocksPerExpert * uint64_t(kWhtBlock);           // 5,898,240
inline constexpr uint64_t kTotalRoutedMatrices   = kMoeLayers * kRoutedExperts * 3ULL;               // 61,440
inline constexpr uint64_t kTotalRoutedBlocks     = kMoeLayers * kRoutedExperts * kBlocksPerExpert;   // 943,718,400
inline constexpr uint64_t kTotalRoutedParams     = kTotalRoutedBlocks * uint64_t(kWhtBlock);         // 120,795,955,200

inline constexpr uint64_t kPackedBlockBytes      = 64ULL;  // PackedBlockIndices64: 16 x uint32_t
inline constexpr uint64_t kScaleBytes            = 2ULL;   // 1x128 FP16 row-block scale
inline constexpr uint64_t kMatrixHeaderBytes     = 64ULL;  // MatrixHlut4Header64
inline constexpr uint64_t kBytesIndicesTotal     = kTotalRoutedBlocks * kPackedBlockBytes;           // 60,397,977,600 B
inline constexpr uint64_t kBytesScalesTotal      = kTotalRoutedBlocks * kScaleBytes;                 //  1,887,436,800 B
inline constexpr uint64_t kBytesHeadersTotal     = kTotalRoutedMatrices * kMatrixHeaderBytes;        //      3,932,160 B
inline constexpr uint64_t kBytesRoutedTotal      = kBytesIndicesTotal + kBytesScalesTotal + kBytesHeadersTotal; // 62,289,346,560 B (58.0115 GiB)
inline constexpr uint64_t kBytesOneExpert        = kBlocksPerExpert * (kPackedBlockBytes + kScaleBytes) + 3ULL * kMatrixHeaderBytes; // 3,041,472 B (2.9006 MiB)
inline constexpr double   kSpineUntouchedGiB     = 7.5520;
inline constexpr double   kPackTotalGiB          = 65.5635;

struct SramPinMapP150A {
    // 2x Blackhole P150A (TP=2): 120 active Tensix cores/card * 1,536 KiB = 180.0 MiB/card L1 SRAM
    static constexpr uint64_t kKdaState35LPerCardBytes   = (35ULL * 16 * 128 * 128 * 2); // 17.50 MiB/card (BF16, 0 GDDR6 R/W at 256K ctx)
    static constexpr uint64_t kRouters40LPerCardBytes    = (40ULL * 256 * 2560 * 2);     // 50.00 MiB/card (all 40 BF16 routers pinned in L1)
    static constexpr uint64_t kAllCodebooksPerCardBytes  = kBytesHeadersTotal / 2;       //  1.88 MiB/card (all 61,440 HLUT4 tables in L1)
    static constexpr uint64_t kMlaKv8kPerCardBytes       = (7ULL * 576 * 2 * 8192) / 2;  // 31.50 MiB/card (8K Gated MLA latent KV in L1)
    static constexpr uint64_t kTotalStaticPinPerCard     =
        kKdaState35LPerCardBytes + kRouters40LPerCardBytes + kAllCodebooksPerCardBytes + kMlaKv8kPerCardBytes; // 100.88 MiB / 180 MiB
};
static_assert(SramPinMapP150A::kTotalStaticPinPerCard < 110ULL * 1024 * 1024, "Leaves >70 MiB/card L1 for CB streams");

inline constexpr uint64_t kWhtSeedIn             = 0x4C53333157485431ULL;
inline constexpr uint64_t kWhtSeedInter          = 0x4C53333157485432ULL;

inline constexpr uint64_t splitmix64_const(uint64_t x) noexcept {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline constexpr void layer_wht_seed_pair(int layer_idx, bool is_inter, uint64_t& out_lo, uint64_t& out_hi) noexcept {
    const uint64_t base = (is_inter ? kWhtSeedInter : kWhtSeedIn) ^ (uint64_t(layer_idx + 1) * 0xD6E8FEB86659FD93ULL);
    out_lo = splitmix64_const(base);
    out_hi = splitmix64_const(out_lo ^ 0xA0761D6478BD642FULL);
}

// ---- Special Token IDs (inclusionAI/LingSante-3.1-air-VL tokenizer.json) ----
inline constexpr int32_t kBosId               = 156891; // <|startoftext|>
inline constexpr int32_t kPadId               = 156892; // <|endoftext|>
inline constexpr int32_t kEosId               = 156892; // <|endoftext|>
inline constexpr int32_t kRoleEndId           = 156895; // <|role_end|>
inline constexpr int32_t kToolCallStartId     = 156896; // <tool_call>
inline constexpr int32_t kToolCallEndId       = 156897; // </tool_call>
inline constexpr int32_t kToolRespStartId     = 156898; // <tool_response>
inline constexpr int32_t kToolRespEndId       = 156899; // </tool_response>
inline constexpr int32_t kThinkStartId        = 156903; // <think>
inline constexpr int32_t kThinkEndId          = 156904; // </think>
inline constexpr int32_t kArgKeyStartId       = 156905; // <arg_key>
inline constexpr int32_t kArgKeyEndId         = 156906; // </arg_key>
inline constexpr int32_t kArgValStartId       = 156907; // <arg_value>
inline constexpr int32_t kArgValEndId         = 156908; // </arg_value>
inline constexpr int32_t kVideoPadId          = 156909; // <|video_pad|>
inline constexpr int32_t kRoleStartId         = 157151; // <role>
inline constexpr int32_t kRoleTagEndId        = 157152; // </role>
inline constexpr int32_t kImagePadId          = 157157; // <|image_pad|>
inline constexpr int32_t kVisionStartId       = 157158; // <|vision_start|>
inline constexpr int32_t kVisionEndId         = 157159; // <|vision_end|>
inline constexpr int32_t kVideoStartId        = 157160; // <|video_start|>
inline constexpr int32_t kVideoEndId          = 157161; // <|video_end|>

// ---- Explicit PCI Bus Ordering Skipping GPU[3] (0000:05:00.0, :8054) ----
inline constexpr const char* kPreferredMi50PciBuses[4] = {
    "0000:88:00.0", // GPU[2] 32 GiB
    "0000:08:00.0", // GPU[4] 32 GiB
    "0000:c7:00.0", // GPU[0] 32 GiB
    "0000:85:00.0"  // GPU[1] 16 GiB
};
inline constexpr const char* kForbiddenMi50PciBus = "0000:05:00.0"; // GPU[3] :8054 unlimited_svg_fe

inline constexpr bool is_mla_layer(int layer_idx) noexcept {
    return ((layer_idx + 1) % kLayerGroupSize) == 0;
}

inline constexpr bool is_kda_layer(int layer_idx) noexcept {
    return !is_mla_layer(layer_idx);
}

inline constexpr bool is_moe_layer(int layer_idx) noexcept {
    return layer_idx >= kFirstKDenseReplace;
}

inline constexpr int mla_layer_ordinal(int layer_idx) noexcept {
    return is_mla_layer(layer_idx) ? (layer_idx / kLayerGroupSize) : -1;
}

inline constexpr int kda_layer_ordinal(int layer_idx) noexcept {
    return is_kda_layer(layer_idx) ? (layer_idx - (layer_idx / kLayerGroupSize)) : -1;
}

struct LsModelConfig {
    int vocab_size = kVocabSize;
    int hidden_size = kHiddenSize;
    int num_layers = kNumLayers;
    int max_position_embeddings = kMaxPositionEmbeddings;
    double rope_theta = kRopeTheta;
    float rms_norm_eps = kRmsNormEps;
    int num_experts = kNumExperts;
    int num_experts_per_tok = kNumExpertsPerTok;
    int moe_intermediate_size = kMoeInterSize;
    float routed_scaling_factor = kRoutedScalingFactor;
    bool tie_word_embeddings = false;
    bool no_kda_lora = kKdaNoLora;
    bool use_kda_lora = !kKdaNoLora;
    bool kda_safe_gate = true;
    float kda_lower_bound = kKdaLowerBound;
    bool disable_merger_proj = true;
    bool has_config_json = false;
    bool has_preprocessor_config_json = false;
    int vit_min_pixels = kVitMinPixels;
    int vit_max_pixels = kVitMaxPixels;
    int vit_resample = kVitResampleBicubic;
    int vit_patch_size = kVitPatch;
    int vit_temporal_patch_size = kVitTemporalPatch;
    int vit_merge_size = kVitMerge;
    bool yarn_enabled = false;
    double yarn_factor = 1.0;

#ifndef __HIPCC__
    static bool load_preprocessor_from_dir(const std::string& model_dir, LsModelConfig& out, std::string& err) {
        const std::string pp_path = model_dir + "/preprocessor_config.json";
        std::error_code ec;
        if (!std::filesystem::exists(pp_path, ec)) {
            return true;
        }
        JsonValue pp;
        try {
            pp = JsonParser::parse_file(pp_path);
        } catch (const std::exception& e) {
            err = std::string("Failed parsing preprocessor_config.json: ") + e.what();
            return false;
        }
        if (!pp.is_object()) {
            err = "preprocessor_config.json root is not a JSON object";
            return false;
        }
        out.has_preprocessor_config_json = true;
        if (pp.has("size") && pp.get("size").is_object()) {
            const JsonValue& sz = pp.get("size");
            if (sz.has("shortest_edge") && sz.get("shortest_edge").is_number()) {
                const int v = int(sz.get("shortest_edge").as_int(kVitMinPixels));
                if (v > 0) out.vit_min_pixels = v;
            }
            if (sz.has("longest_edge") && sz.get("longest_edge").is_number()) {
                const int v = int(sz.get("longest_edge").as_int(kVitMaxPixels));
                if (v > 0) out.vit_max_pixels = v;
            }
        }
        if (pp.has("min_pixels") && pp.get("min_pixels").is_number()) {
            const int v = int(pp.get("min_pixels").as_int(kVitMinPixels));
            if (v > 0) out.vit_min_pixels = v;
        }
        if (pp.has("max_pixels") && pp.get("max_pixels").is_number()) {
            const int v = int(pp.get("max_pixels").as_int(kVitMaxPixels));
            if (v > 0) out.vit_max_pixels = v;
        }
        if (pp.has("patch_size") && pp.get("patch_size").is_number()) {
            const int v = int(pp.get("patch_size").as_int(kVitPatch));
            if (v > 0) out.vit_patch_size = v;
        }
        if (pp.has("temporal_patch_size") && pp.get("temporal_patch_size").is_number()) {
            const int v = int(pp.get("temporal_patch_size").as_int(kVitTemporalPatch));
            if (v > 0) out.vit_temporal_patch_size = v;
        }
        if (pp.has("merge_size") && pp.get("merge_size").is_number()) {
            const int v = int(pp.get("merge_size").as_int(kVitMerge));
            if (v > 0) out.vit_merge_size = v;
        }
        if (pp.has("resample")) {
            const JsonValue& rs = pp.get("resample");
            if (rs.is_number()) {
                out.vit_resample = int(rs.as_int(kVitResampleBicubic));
            } else if (rs.is_string()) {
                std::string s = rs.as_str();
                for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                if (s == "nearest") out.vit_resample = kVitResampleNearest;
                else if (s == "bilinear") out.vit_resample = kVitResampleBilinear;
                else if (s == "bicubic") out.vit_resample = kVitResampleBicubic;
            }
        }
        return true;
    }

    static bool load_from_dir(const std::string& model_dir, LsModelConfig& out, std::string& err) {
        out = LsModelConfig{};
        const std::string cfg_path = model_dir + "/config.json";
        std::error_code ec;
        if (!std::filesystem::exists(cfg_path, ec)) {
            return load_preprocessor_from_dir(model_dir, out, err);
        }
        JsonValue root;
        try {
            root = JsonParser::parse_file(cfg_path);
        } catch (const std::exception& e) {
            err = std::string("Failed parsing config.json: ") + e.what();
            return false;
        }
        if (!root.is_object()) {
            err = "config.json root is not a JSON object";
            return false;
        }
        out.has_config_json = true;
        if (root.has("tie_word_embeddings") && root.get("tie_word_embeddings").is_bool()) {
            out.tie_word_embeddings = root.get("tie_word_embeddings").as_bool(false);
        }

        const JsonValue& tc = (root.has("text_config") && root.get("text_config").is_object())
                                  ? root.get("text_config")
                                  : root;
        if (tc.has("vocab_size") && tc.get("vocab_size").is_number())
            out.vocab_size = int(tc.get("vocab_size").as_int(kVocabSize));
        if (tc.has("hidden_size") && tc.get("hidden_size").is_number())
            out.hidden_size = int(tc.get("hidden_size").as_int(kHiddenSize));
        if (tc.has("num_hidden_layers") && tc.get("num_hidden_layers").is_number())
            out.num_layers = int(tc.get("num_hidden_layers").as_int(kNumLayers));
        if (tc.has("max_position_embeddings") && tc.get("max_position_embeddings").is_number())
            out.max_position_embeddings = int(tc.get("max_position_embeddings").as_int(kMaxPositionEmbeddings));
        if (tc.has("rope_theta") && tc.get("rope_theta").is_number())
            out.rope_theta = tc.get("rope_theta").as_double(kRopeTheta);
        if (tc.has("rms_norm_eps") && tc.get("rms_norm_eps").is_number())
            out.rms_norm_eps = float(tc.get("rms_norm_eps").as_double(kRmsNormEps));
        if (tc.has("num_experts") && tc.get("num_experts").is_number())
            out.num_experts = int(tc.get("num_experts").as_int(kNumExperts));
        if (tc.has("num_experts_per_tok") && tc.get("num_experts_per_tok").is_number())
            out.num_experts_per_tok = int(tc.get("num_experts_per_tok").as_int(kNumExpertsPerTok));
        if (tc.has("moe_intermediate_size") && tc.get("moe_intermediate_size").is_number())
            out.moe_intermediate_size = int(tc.get("moe_intermediate_size").as_int(kMoeInterSize));
        if (tc.has("routed_scaling_factor") && tc.get("routed_scaling_factor").is_number())
            out.routed_scaling_factor = float(tc.get("routed_scaling_factor").as_double(kRoutedScalingFactor));
        if (!root.has("tie_word_embeddings") && tc.has("tie_word_embeddings") && tc.get("tie_word_embeddings").is_bool())
            out.tie_word_embeddings = tc.get("tie_word_embeddings").as_bool(false);

        if (tc.has("no_kda_lora") && tc.get("no_kda_lora").is_bool()) {
            out.no_kda_lora = tc.get("no_kda_lora").as_bool(kKdaNoLora);
            out.use_kda_lora = tc.has("use_kda_lora") && tc.get("use_kda_lora").is_bool()
                                   ? tc.get("use_kda_lora").as_bool(!out.no_kda_lora)
                                   : !out.no_kda_lora;
        } else if (tc.has("use_kda_lora") && tc.get("use_kda_lora").is_bool()) {
            out.use_kda_lora = tc.get("use_kda_lora").as_bool(!kKdaNoLora);
            out.no_kda_lora = !out.use_kda_lora;
        }
        if (tc.has("kda_safe_gate") && tc.get("kda_safe_gate").is_bool()) {
            out.kda_safe_gate = tc.get("kda_safe_gate").as_bool(true);
        }
        if (tc.has("kda_lower_bound") && tc.get("kda_lower_bound").is_number()) {
            out.kda_lower_bound = float(tc.get("kda_lower_bound").as_double(kKdaLowerBound));
        }

        if (root.has("vision_config") && root.get("vision_config").is_object()) {
            const JsonValue& vc = root.get("vision_config");
            if (vc.has("disable_merger_proj") && vc.get("disable_merger_proj").is_bool()) {
                out.disable_merger_proj = vc.get("disable_merger_proj").as_bool(true);
            }
        }
        return load_preprocessor_from_dir(model_dir, out, err);
    }
#endif
};

struct SamplingParams {
    float temperature = 0.35f;
    float top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 42ULL;
    float repetition_penalty = 1.08f;
};

} // namespace lingsante
