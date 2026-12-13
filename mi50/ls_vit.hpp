// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ls_config.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace lingsante {

struct DecodedImageRgb {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // RGBRGB... [height * width * 3]
};

struct VitImageTokens {
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int merged_h = 0;
    int merged_w = 0;
    int num_merged_tokens = 0;          // merged_h * merged_w
    std::vector<uint16_t> embeddings_bf16; // [num_merged_tokens, kHiddenSize]
};

// Pure-C++17 base64 + PNG/PPM/BMP decoders (zero Python)
bool decode_image_bytes(const std::vector<uint8_t>& raw, DecodedImageRgb& out, std::string& err);
bool decode_image_url_or_data_uri(const std::string& url, DecodedImageRgb& out, std::string& err);
void smart_resize_hw(int h, int w, int factor, int min_pixels, int max_pixels, int& out_h, int& out_w);
void resize_rgb_f32(const uint8_t* src_rgb, int src_h, int src_w, int dst_h, int dst_w, int resample,
                    std::vector<float>& out_rgb);
void vit_linear_cpu(const float* x, const float* w_nk, const float* bias, float* y, int M, int N, int K);

class LsVisionEncoder {
public:
    LsVisionEncoder() = default;

    // Load visual.* weights directly from model safetensors directory (CPU FP32, zero GPU calls)
    bool load_from_safetensors(const std::string& model_dir, std::string& err);
    bool load_preprocessor_config(const std::string& model_dir, std::string& err);
    bool is_loaded() const { return loaded_; }

    int min_pixels() const { return min_pixels_; }
    int max_pixels() const { return max_pixels_; }
    int resample() const { return resample_; }

    // Encode decoded RGB image -> [num_merged_tokens, out_hidden_size] BF16 + grid dimensions
    bool encode_image(const DecodedImageRgb& img, VitImageTokens& out, std::string& err,
                      const std::atomic<bool>* cancel_flag = nullptr) const;

    // Precompute patch counts without full encode (for prompt reservation)
    static void compute_image_grid(int src_h, int src_w, int& merged_h, int& merged_w, int& num_merged);
    void compute_image_grid_for_encoder(int src_h, int src_w, int& merged_h, int& merged_w, int& num_merged) const;

private:
    struct BlockWeights {
        std::vector<float> norm1_w, norm1_b;
        std::vector<float> qkv_w, qkv_b;     // [3*H, H]
        std::vector<float> proj_w, proj_b;   // [H, H]
        std::vector<float> norm2_w, norm2_b;
        std::vector<float> fc1_w, fc1_b;     // [I, H]
        std::vector<float> fc2_w, fc2_b;     // [H, I]
    };

    bool loaded_ = false;
    int depth_ = kVitDepth;
    int hidden_ = kVitHidden;
    int heads_ = kVitHeads;
    int head_dim_ = kVitHeadDim;
    int inter_ = kVitInter;
    int patch_ = kVitPatch;
    int t_patch_ = kVitTemporalPatch;
    int merge_ = kVitMerge;
    int pos_grid_ = kVitPosGrid;
    int min_pixels_ = kVitMinPixels;
    int max_pixels_ = kVitMaxPixels;
    int resample_ = kVitResampleBicubic;
    int merger_norm_dim_ = kVitHidden;
    int merger_mid_dim_ = kVitHidden * 4;
    int merger_out_dim_ = kHiddenSize;

    std::vector<float> patch_proj_w_; // [H, 3*2*16*16]
    std::vector<float> patch_proj_b_; // [H]
    std::vector<float> pos_embed_;    // [48*48, H]
    std::vector<BlockWeights> blocks_;

    std::vector<float> merger_norm_w_, merger_norm_b_;
    std::vector<float> merger_fc1_w_, merger_fc1_b_;
    std::vector<float> merger_fc2_w_, merger_fc2_b_;
};

} // namespace lingsante
