#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct SRHTContext {
    std::string mode = "none";
    int input_dim = 0;
    int work_dim = 0;
    uint32_t transform_version = 1;
    unsigned int seed = 42;
    uint64_t permutation_seed = 0;
    int d_orig = 0;
    int d_padded = 0;
    int trunc_dim = 0;
    bool is_pow2 = false;
    std::vector<std::vector<float>> round_signs;
    // Output coordinate j receives transformed coordinate perm[j].
    std::vector<uint32_t> perm;
};

void init_rotation(SRHTContext& ctx, const std::string& mode, int input_dim,
                   unsigned int seed);
void validate_rotation(const SRHTContext& ctx);
void fwht_inplace(float* vector, int n);
void apply_rotation(const SRHTContext& ctx, const float* input, float* output,
                    std::vector<float>& scratch);
// Explicit row_capacity must cover both input_dim and work_dim. Such rows are
// transformed in place and retain their new[] ownership and pointer identity.
// With row_capacity=0, equal-dimensional rows are also transformed in place;
// dimension-expanding calls retain the historical allocation/replacement path.
void apply_rotation_batch(const SRHTContext& ctx, float**& data, long count,
                          int threads = 1, int row_capacity = 0);
void save_rotation_state(const SRHTContext& ctx, const std::string& path);
SRHTContext load_rotation_state(const std::string& path);
std::string rotation_fingerprint(const SRHTContext& ctx);
size_t rotation_state_bytes(const SRHTContext& ctx);
