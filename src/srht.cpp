#include "srht.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <new>
#include <omp.h>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
bool is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

int lower_power_of_two(int n) {
    int power = 1;
    while (power <= n / 2) power *= 2;
    return power;
}

uint64_t permutation_stream_seed(unsigned int seed) {
    // SplitMix64 finalizer of seed XOR ASCII "SUCO_PER". This independent
    // stream leaves the original mt19937 sign generator sequence unchanged.
    uint64_t value = uint64_t(seed) ^ UINT64_C(0x5355434f5f504552);
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

uint64_t bounded_random(std::mt19937_64& generator, uint64_t bound) {
    // Rejection removes modulo bias and fixes the shuffle algorithm explicitly.
    const uint64_t threshold = (uint64_t(0) - bound) % bound;
    uint64_t value;
    do { value = generator(); } while (value < threshold);
    return value % bound;
}

void paired_mix(float* vector, int n) {
    const int half = n / 2;
    for (int i = 0; i < half; ++i) {
        const float first = vector[i];
        const float second = vector[i + half];
        vector[i] = first + second;
        vector[i + half] = first - second;
    }
}

void initialize_dimensions(SRHTContext& ctx) {
    if (ctx.input_dim <= 0) {
        throw std::invalid_argument("Rotation input dimension must be positive.");
    }
    ctx.d_orig = ctx.input_dim;
    ctx.is_pow2 = is_power_of_two(ctx.input_dim);
    ctx.trunc_dim = lower_power_of_two(ctx.input_dim);
    ctx.d_padded = ctx.input_dim;
    ctx.work_dim = ctx.input_dim;
    if (ctx.mode == "padded-hadamard") {
        if (!ctx.is_pow2 && ctx.trunc_dim > std::numeric_limits<int>::max() / 2) {
            throw std::invalid_argument("Padded output dimension exceeds the supported integer range.");
        }
        ctx.work_dim = ctx.is_pow2 ? ctx.input_dim : ctx.trunc_dim * 2;
        ctx.d_padded = ctx.work_dim;
    } else if (ctx.mode == "structured-permuted") {
        if (ctx.input_dim > 1 && ctx.input_dim % 2) {
            throw std::invalid_argument("structured-permuted rejects odd input dimension " +
                std::to_string(ctx.input_dim) + "; use padded-hadamard.");
        }
    } else if (ctx.mode != "none") {
        throw std::invalid_argument("Unknown rotation mode: " + ctx.mode);
    }
}

std::string state_payload(const SRHTContext& ctx) {
    std::ostringstream out;
    out << "SUCO_ROTATION " << ctx.transform_version << '\n'
        << ctx.mode << ' ' << ctx.input_dim << ' ' << ctx.work_dim << ' '
        << ctx.seed << ' ' << ctx.permutation_seed << '\n'
        << ctx.round_signs.size() << '\n';
    for (const auto& signs : ctx.round_signs) {
        out << signs.size();
        for (float sign : signs) out << ' ' << int(sign);
        out << '\n';
    }
    out << ctx.perm.size();
    for (uint32_t coordinate : ctx.perm) out << ' ' << coordinate;
    out << '\n';
    return out.str();
}

std::string hash_payload(const std::string& payload) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (unsigned char byte : payload) {
        hash ^= byte;
        hash *= UINT64_C(1099511628211);
    }
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}
} // namespace

void fwht_inplace(float* vector, int n) {
    if (!is_power_of_two(n)) {
        throw std::invalid_argument("FWHT dimension must be a positive power of two.");
    }
    for (int length = 1; length < n; length <<= 1) {
        for (int begin = 0; begin < n; begin += length << 1) {
            for (int j = 0; j < length; ++j) {
                const float first = vector[begin + j];
                const float second = vector[begin + j + length];
                vector[begin + j] = first + second;
                vector[begin + j + length] = first - second;
            }
        }
    }
}

void init_rotation(SRHTContext& ctx, const std::string& mode, int input_dim,
                   unsigned int seed) {
    ctx = SRHTContext{};
    ctx.mode = mode;
    ctx.input_dim = input_dim;
    ctx.seed = seed;
    initialize_dimensions(ctx);
    if (mode == "none") return;

    const bool full_hadamard = ctx.is_pow2 || mode == "padded-hadamard";
    const int rounds = full_hadamard ? 1 : 4;
    std::mt19937 signs_generator(seed);
    std::uniform_int_distribution<int> coin(0, 1);
    ctx.round_signs.assign(rounds, std::vector<float>(ctx.d_padded));
    for (auto& signs : ctx.round_signs) {
        for (float& sign : signs) sign = coin(signs_generator) ? 1.0f : -1.0f;
    }
    if (mode == "structured-permuted") {
        ctx.permutation_seed = permutation_stream_seed(seed);
        std::mt19937_64 permutation_generator(ctx.permutation_seed);
        ctx.perm.resize(input_dim);
        std::iota(ctx.perm.begin(), ctx.perm.end(), uint32_t(0));
        for (size_t count = ctx.perm.size(); count > 1; --count) {
            std::swap(ctx.perm[count - 1], ctx.perm[bounded_random(permutation_generator, count)]);
        }
    }
    validate_rotation(ctx);
}

void validate_rotation(const SRHTContext& ctx) {
    if (ctx.transform_version != 1) throw std::invalid_argument("Unsupported transform version.");
    SRHTContext expected;
    expected.mode = ctx.mode;
    expected.input_dim = ctx.input_dim;
    initialize_dimensions(expected);
    if (ctx.work_dim != expected.work_dim || ctx.d_orig != expected.d_orig ||
        ctx.d_padded != expected.d_padded || ctx.trunc_dim != expected.trunc_dim ||
        ctx.is_pow2 != expected.is_pow2) {
        throw std::invalid_argument("Rotation dimensions disagree with mode/input dimension.");
    }
    const size_t rounds = ctx.mode == "none" ? 0 :
        (ctx.is_pow2 || ctx.mode == "padded-hadamard" ? 1 : 4);
    if (ctx.round_signs.size() != rounds) throw std::invalid_argument("Invalid rotation sign rounds.");
    for (const auto& signs : ctx.round_signs) {
        if (signs.size() != size_t(ctx.d_padded)) throw std::invalid_argument("Invalid sign vector length.");
        for (float sign : signs) {
            if (sign != 1.0f && sign != -1.0f) throw std::invalid_argument("Rotation sign must be +1 or -1.");
        }
    }
    if (ctx.mode == "structured-permuted") {
        if (ctx.permutation_seed != permutation_stream_seed(ctx.seed) ||
            ctx.perm.size() != size_t(ctx.work_dim)) {
            throw std::invalid_argument("Invalid permutation state/stream.");
        }
        std::vector<bool> seen(ctx.work_dim, false);
        for (uint32_t coordinate : ctx.perm) {
            if (coordinate >= uint32_t(ctx.work_dim) || seen[coordinate]) {
                throw std::invalid_argument("Rotation permutation is not a bijection.");
            }
            seen[coordinate] = true;
        }
    } else if (!ctx.perm.empty() || ctx.permutation_seed != 0) {
        throw std::invalid_argument("Unexpected permutation for rotation mode.");
    }
}

void apply_rotation(const SRHTContext& ctx, const float* input, float* output,
                    std::vector<float>& scratch) {
    if (ctx.mode == "none") {
        std::memmove(output, input, size_t(ctx.input_dim) * sizeof(float));
        return;
    }
    scratch.resize(ctx.d_padded);
    const bool full_hadamard = ctx.is_pow2 || ctx.mode == "padded-hadamard";
    if (full_hadamard) {
        for (int j = 0; j < ctx.input_dim; ++j) {
            scratch[j] = input[j] * ctx.round_signs[0][j];
        }
        std::fill(scratch.begin() + ctx.input_dim, scratch.end(), 0.0f);
        fwht_inplace(scratch.data(), ctx.d_padded);
        const float scale = 1.0f / std::sqrt(float(ctx.d_padded));
        for (int j = 0; j < ctx.work_dim; ++j) {
            const int coordinate = ctx.perm.empty() ? j : int(ctx.perm[j]);
            output[j] = scratch[coordinate] * scale;
        }
    } else {
        std::memcpy(scratch.data(), input, size_t(ctx.input_dim) * sizeof(float));
        std::fill(scratch.begin() + ctx.input_dim, scratch.end(), 0.0f);
        const float scale = 1.0f / std::sqrt(float(ctx.trunc_dim));
        for (int round = 0; round < 4; ++round) {
            for (int j = 0; j < ctx.d_padded; ++j) scratch[j] *= ctx.round_signs[round][j];
            const int begin = round % 2 ? ctx.d_padded - ctx.trunc_dim : 0;
            fwht_inplace(scratch.data() + begin, ctx.trunc_dim);
            for (int j = begin; j < begin + ctx.trunc_dim; ++j) scratch[j] *= scale;
            paired_mix(scratch.data(), ctx.d_padded);
        }
        for (int j = 0; j < ctx.d_padded; ++j) scratch[j] *= 0.25f;
        for (int j = 0; j < ctx.work_dim; ++j) {
            output[j] = scratch[ctx.perm.empty() ? j : int(ctx.perm[j])];
        }
    }
}

void apply_rotation_batch(const SRHTContext& ctx, float**& data, long count, int threads,
                          int row_capacity) {
    validate_rotation(ctx);
    if (count < 0 || threads <= 0) throw std::invalid_argument("Invalid batch size or thread count.");
    if (row_capacity < 0 || (row_capacity != 0 &&
        row_capacity < std::max(ctx.input_dim, ctx.work_dim)))
        throw std::invalid_argument("Explicit rotation row capacity must cover input and output dimensions.");
    if (uint64_t(count) > std::numeric_limits<size_t>::max() / sizeof(float*))
        throw std::length_error("Rotation batch pointer table size overflows.");
    if (count > 0 && !data) throw std::invalid_argument("Rotation batch has a null row table.");
    for (long row = 0; row < count; ++row)
        if (!data[row]) throw std::invalid_argument("Rotation batch contains a null row.");
    if (ctx.mode == "none" || count == 0) return;
    constexpr size_t scratch_padding_floats = 64 / sizeof(float);
    if (size_t(ctx.d_padded) > std::numeric_limits<size_t>::max() - scratch_padding_floats)
        throw std::length_error("Rotation scratch capacity overflows.");
    const size_t scratch_capacity = size_t(ctx.d_padded) + scratch_padding_floats;
    if (size_t(threads) > std::numeric_limits<size_t>::max() / sizeof(float) / scratch_capacity)
        throw std::length_error("Rotation scratch size overflows.");

    // Allocate before starting OpenMP: allocation failures propagate normally,
    // and workers neither contend on scratch allocation nor share scratch.
    std::vector<std::vector<float>> workspaces(threads);
    for (auto& scratch : workspaces) {
        // Leave 64 unused bytes after the active values so neighboring heap
        // allocations cannot make two workers write the same 64-byte cache line.
        // Keep size (and therefore the scalar transform) exactly d_padded.
        scratch.reserve(scratch_capacity);
        scratch.resize(ctx.d_padded);
    }
    const bool in_place = row_capacity != 0 || ctx.work_dim <= ctx.input_dim;
    std::atomic<bool> allocation_failed{false};
#pragma omp parallel num_threads(threads)
    {
        auto& scratch = workspaces[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (long row = 0; row < count; ++row) {
            if (in_place) {
                // The scalar kernel reads the entire input into scratch before
                // writing any output, including permuted and padded outputs.
                apply_rotation(ctx, data[row], data[row], scratch);
            } else {
                // Compatibility for callers that own only input_dim floats per
                // row. Production callers reserve work_dim during loading.
                // On failure all rows remain valid owned allocations, though
                // already completed rows have been transformed.
                if (allocation_failed.load(std::memory_order_relaxed)) continue;
                float* output = new (std::nothrow) float[ctx.work_dim];
                if (!output) {
                    allocation_failed.store(true, std::memory_order_relaxed);
                    continue;
                }
                apply_rotation(ctx, data[row], output, scratch);
                delete[] data[row];
                data[row] = output;
            }
        }
    }
    if (allocation_failed.load(std::memory_order_relaxed)) throw std::bad_alloc();
}

std::string rotation_fingerprint(const SRHTContext& ctx) {
    return hash_payload(state_payload(ctx));
}

size_t rotation_state_bytes(const SRHTContext& ctx) {
    size_t bytes = sizeof(ctx) + ctx.mode.capacity() + 1;
    bytes += ctx.round_signs.capacity() * sizeof(std::vector<float>);
    for (const auto& signs : ctx.round_signs) bytes += signs.capacity() * sizeof(float);
    return bytes + ctx.perm.capacity() * sizeof(uint32_t);
}

void save_rotation_state(const SRHTContext& ctx, const std::string& path) {
    validate_rotation(ctx);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot write rotation state: " + path);
    const std::string payload = state_payload(ctx);
    out << payload << hash_payload(payload) << '\n';
    out.close();
    if (!out) throw std::runtime_error("Failed writing rotation state: " + path);
}

SRHTContext load_rotation_state(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open rotation state: " + path);
    SRHTContext ctx;
    std::string magic;
    int stored_work_dim;
    in >> magic >> ctx.transform_version >> ctx.mode >> ctx.input_dim >> stored_work_dim
       >> ctx.seed >> ctx.permutation_seed;
    if (!in || magic != "SUCO_ROTATION" || ctx.transform_version != 1) {
        throw std::runtime_error("Invalid rotation state header: " + path);
    }
    initialize_dimensions(ctx);
    if (ctx.work_dim != stored_work_dim) throw std::runtime_error("Rotation state work_dim mismatch.");
    size_t rounds;
    in >> rounds;
    if (!in || rounds > 4) throw std::runtime_error("Invalid rotation state round count.");
    ctx.round_signs.resize(rounds);
    for (auto& signs : ctx.round_signs) {
        size_t length;
        in >> length;
        if (!in || length != size_t(ctx.d_padded)) throw std::runtime_error("Invalid saved sign length.");
        signs.resize(length);
        for (float& sign : signs) in >> sign;
    }
    size_t length;
    in >> length;
    if (!in || (length != 0 && length != size_t(ctx.work_dim))) {
        throw std::runtime_error("Invalid saved permutation length.");
    }
    ctx.perm.resize(length);
    for (uint32_t& coordinate : ctx.perm) in >> coordinate;
    std::string fingerprint, extra;
    in >> fingerprint;
    if (!in) throw std::runtime_error("Truncated rotation state.");
    if (in >> extra) throw std::runtime_error("Unexpected trailing rotation state content.");
    validate_rotation(ctx);
    if (rotation_fingerprint(ctx) != fingerprint) throw std::runtime_error("Rotation state fingerprint mismatch.");
    return ctx;
}
