#include "preprocess.h"
#include <cstdint>
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <omp.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace {
struct VectorShape {
    size_t capacity;
    uint64_t row_bytes;
};

VectorShape check_vector_shape(const char* path, long count, int dim, int row_capacity) {
    if (!path || count <= 0 || dim <= 0) throw std::invalid_argument("Invalid vector input dimensions/path");
    if (row_capacity < 0 || (row_capacity != 0 && row_capacity < dim))
        throw std::invalid_argument("Vector row capacity must be zero or at least the input dimension");
    const size_t capacity = size_t(row_capacity == 0 ? dim : row_capacity);
    const size_t max_size = std::numeric_limits<size_t>::max();
    if (capacity > (max_size - sizeof(float*)) / sizeof(float) ||
        uint64_t(count) > max_size / (capacity * sizeof(float) + sizeof(float*)) ||
        uint64_t(dim) > uint64_t(std::numeric_limits<std::streamsize>::max()) / sizeof(float))
        throw std::length_error("Vector allocation/read dimensions overflow the addressable size");
    const uint64_t row_bytes = uint64_t(dim) * sizeof(float);
    if (uint64_t(count) > std::numeric_limits<uint64_t>::max() / row_bytes)
        throw std::length_error("Vector input byte count overflows");
    return {capacity, row_bytes};
}

std::ifstream open_rows(const char* path, uint64_t count, uint64_t row_bytes,
                       const char* description) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error(std::string("Cannot open ") + description + ": " + path);
    const auto file_end = input.tellg();
    if (file_end == std::ifstream::pos_type(-1))
        throw std::runtime_error(std::string("Cannot determine ") + description + " file length: " + path);
    const uint64_t bytes = static_cast<std::streamoff>(file_end);
    if (count > std::numeric_limits<uint64_t>::max() / row_bytes)
        throw std::length_error("Input byte count overflows");
    if (bytes < count * row_bytes || bytes % row_bytes) {
        if (std::strcmp(description, "vectors") == 0)
            throw std::runtime_error(std::string("Raw FP32 file length does not match requested rows/dimension: ") + path);
        throw std::runtime_error("GT file length is incompatible with gt_width and query_count");
    }
    input.seekg(0);
    if (!input) throw std::runtime_error(std::string("Cannot seek ") + description + ": " + path);
    return input;
}

size_t aligned_block_bytes(size_t bytes, size_t alignment) {
    if (bytes > std::numeric_limits<size_t>::max() - (alignment - 1))
        throw std::length_error("Aligned vector block size overflows");
    return (bytes + alignment - 1) & ~(alignment - 1);
}

void read_vectors(float**& rows, const char* path, long count, int dim, int row_capacity) {
    const auto shape = check_vector_shape(path, count, dim, row_capacity);
    auto input = open_rows(path, uint64_t(count), shape.row_bytes, "vectors");
    std::unique_ptr<float*[]> loaded(new float*[size_t(count)]);
    long allocated = 0;
    try {
        for (long i = 0; i < count; ++i) {
            loaded[i] = new float[shape.capacity];
            ++allocated;
            if (!input.read(reinterpret_cast<char*>(loaded[i]), std::streamsize(shape.row_bytes)))
                throw std::runtime_error("Short vector read at row " + std::to_string(i));
        }
    } catch (...) {
        for (long i = 0; i < allocated; ++i) delete[] loaded[i];
        throw;
    }
    // Publish only after success; uninitialized reserved coordinates are never
    // read by apply_rotation, which supplies its own zero padding in scratch.
    rows = loaded.release();
}
}

void VectorStorage::AlignedDeleter::operator()(float* pointer) const noexcept {
    std::free(pointer);
}

const char* VectorStorage::policy() const noexcept {
    switch (policy_) {
        case Policy::Cacheline: return "cacheline";
        case Policy::Page: return "page";
        case Policy::PageTHP: return "page-thp";
    }
    return "cacheline";
}

void VectorStorage::swap(VectorStorage& other) noexcept {
    blocks_.swap(other.blocks_);
    rows_.swap(other.rows_);
    std::swap(count_, other.count_);
    std::swap(input_dim_, other.input_dim_);
    std::swap(row_capacity_, other.row_capacity_);
    std::swap(storage_bytes_, other.storage_bytes_);
    std::swap(policy_, other.policy_);
    std::swap(alignment_, other.alignment_);
    std::swap(advised_bytes_, other.advised_bytes_);
    std::swap(advice_failures_, other.advice_failures_);
    std::swap(last_errno_, other.last_errno_);
}

VectorStorage::VectorStorage(VectorStorage&& other) noexcept { swap(other); }

VectorStorage& VectorStorage::operator=(VectorStorage&& other) noexcept {
    if (this != &other) {
        VectorStorage incoming(std::move(other));
        swap(incoming);
    }
    return *this;
}

VectorStorage load_vector_storage(const char* path, long count, int input_dim,
                                  int row_capacity, size_t target_block_bytes,
                                  const std::string& memory_policy) {
    const auto shape = check_vector_shape(path, count, input_dim, row_capacity);
    if (!target_block_bytes) throw std::invalid_argument("Vector block byte target must be positive");
    VectorStorage::Policy policy;
    if (memory_policy == "cacheline") policy = VectorStorage::Policy::Cacheline;
    else if (memory_policy == "page") policy = VectorStorage::Policy::Page;
    else if (memory_policy == "page-thp") policy = VectorStorage::Policy::PageTHP;
    else throw std::invalid_argument("Vector memory policy must be cacheline, page, or page-thp");
    size_t alignment = 64;
    if (policy != VectorStorage::Policy::Cacheline) {
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (page_size <= 0 || size_t(page_size) < sizeof(void*) ||
            (size_t(page_size) & (size_t(page_size) - 1)))
            throw std::runtime_error("Cannot determine a valid system page alignment");
        alignment = size_t(page_size);
    }
    const size_t count_size = size_t(count);
    const size_t output_row_bytes = shape.capacity * sizeof(float);
    // One row is the minimum block. Cap the read length at streamsize's range.
    const size_t max_read_rows = size_t(std::numeric_limits<std::streamsize>::max()) / size_t(shape.row_bytes);
    const size_t rows_per_block = std::min({count_size, max_read_rows,
        std::max(size_t(1), target_block_bytes / output_row_bytes)});
    const size_t block_count = (count_size - 1) / rows_per_block + 1;
    const size_t complete_blocks = (count_size - 1) / rows_per_block;
    const size_t last_rows = count_size - complete_blocks * rows_per_block;
    const size_t complete_bytes = aligned_block_bytes(rows_per_block * output_row_bytes, alignment);
    const size_t last_bytes = aligned_block_bytes(last_rows * output_row_bytes, alignment);
    const size_t max_size = std::numeric_limits<size_t>::max();
    if (complete_blocks > (max_size - last_bytes) / complete_bytes)
        throw std::length_error("Vector block storage size overflows");
    const size_t storage_bytes = complete_blocks * complete_bytes + last_bytes;
    if (count_size > (max_size - storage_bytes) / sizeof(float*))
        throw std::length_error("Vector storage and pointer table size overflows");

    auto input = open_rows(path, uint64_t(count), shape.row_bytes, "vectors");
    VectorStorage result;
    result.count_ = count;
    result.input_dim_ = input_dim;
    result.row_capacity_ = int(shape.capacity);
    result.storage_bytes_ = storage_bytes;
    result.policy_ = policy;
    result.alignment_ = alignment;
    result.rows_.reset(new float*[count_size]);
    result.blocks_.reserve(block_count);
    // Expanded rows require scatter because file rows still have input_dim
    // values. This temporary buffer is bounded by one block and reused.
    std::unique_ptr<float[]> packed;
    if (shape.capacity != size_t(input_dim))
        packed.reset(new float[rows_per_block * size_t(input_dim)]);

    for (size_t first = 0; first < count_size; first += rows_per_block) {
        const size_t block_rows = std::min(rows_per_block, count_size - first);
        const size_t bytes = aligned_block_bytes(block_rows * output_row_bytes, alignment);
        VectorStorage::Block block(static_cast<float*>(std::aligned_alloc(alignment, bytes)));
        if (!block) throw std::bad_alloc();
        if (policy == VectorStorage::Policy::PageTHP) {
            // Both ends delimit pages owned entirely by this allocation. Never
            // round a cacheline-aligned pointer down over allocator metadata or
            // another object. Advise before read/scatter first touches the data.
            // The kernel may still use ordinary pages after successful advice.
            if (::madvise(block.get(), bytes, MADV_HUGEPAGE) == 0) {
                result.advised_bytes_ += bytes;
            } else {
                result.last_errno_ = errno;
                ++result.advice_failures_;
            }
        }
        const size_t read_bytes = block_rows * size_t(shape.row_bytes);
        float* destination = packed ? packed.get() : block.get();
        if (!input.read(reinterpret_cast<char*>(destination), std::streamsize(read_bytes)))
            throw std::runtime_error("Short vector read at row " + std::to_string(first));
        for (size_t row = 0; row < block_rows; ++row) {
            float* output = block.get() + row * shape.capacity;
            result.rows_[first + row] = output;
            if (packed) std::memcpy(output, packed.get() + row * size_t(input_dim), size_t(shape.row_bytes));
        }
        result.blocks_.push_back(std::move(block));
    }
    return result;
}

void load_data(float**& dataset, char* path, long n, int d, int row_capacity) {
    read_vectors(dataset, path, n, d, row_capacity);
}
void load_query(float**& query, char* path, int nq, int d, int row_capacity) {
    read_vectors(query, path, nq, d, row_capacity);
}

void load_groundtruth(long**& gt, char* path, int nq, int gt_width, int id_bytes) {
    static_assert(sizeof(long) == 8, "Groundtruth storage requires 64-bit long");
    if (!path || nq <= 0 || gt_width <= 0 || (id_bytes != 4 && id_bytes != 8))
        throw std::invalid_argument("Invalid GT dimensions or ID width (use 4 or 8 bytes)");
    const uint64_t row_bytes = uint64_t(gt_width) * id_bytes;
    const size_t max_size = std::numeric_limits<size_t>::max();
    if (uint64_t(gt_width) > (max_size - sizeof(long*)) / sizeof(long) ||
        uint64_t(nq) > max_size / (size_t(gt_width) * sizeof(long) + sizeof(long*)) ||
        row_bytes > uint64_t(std::numeric_limits<std::streamsize>::max()))
        throw std::length_error("GT allocation/read dimensions overflow");
    auto input = open_rows(path, uint64_t(nq), row_bytes, "groundtruth");
    std::unique_ptr<long*[]> loaded(new long*[nq]);
    std::vector<uint32_t> row32(id_bytes == 4 ? gt_width : 0);
    int allocated = 0;
    try {
        for (int i = 0; i < nq; ++i) {
            loaded[i] = new long[gt_width];
            ++allocated;
            if (id_bytes == 8) input.read(reinterpret_cast<char*>(loaded[i]), std::streamsize(row_bytes));
            else {
                input.read(reinterpret_cast<char*>(row32.data()), std::streamsize(row_bytes));
                for (int j = 0; j < gt_width; ++j) loaded[i][j] = row32[j];
            }
            if (!input) throw std::runtime_error("Short groundtruth read at row " + std::to_string(i));
        }
    } catch (...) {
        for (int i = 0; i < allocated; ++i) delete[] loaded[i];
        throw;
    }
    gt = loaded.release();
}

arma::mat make_half_layout(float* const* rows, long count, int work_dim,
                          int offset, int half_dim, int threads) {
    if (!rows || count <= 0 || work_dim <= 0 || offset < 0 || half_dim <= 0 ||
        half_dim > work_dim || offset > work_dim - half_dim || threads <= 0)
        throw std::invalid_argument("Invalid half-layout rows/dimensions/thread count");
    const size_t max_elements = std::min(std::numeric_limits<size_t>::max() / sizeof(double),
                                       size_t(std::numeric_limits<arma::uword>::max()));
    if (uint64_t(count) > max_elements / size_t(half_dim) ||
        uint64_t(count) > std::numeric_limits<size_t>::max() / sizeof(float*))
        throw std::length_error("Half-layout allocation size overflows");
    for (long row = 0; row < count; ++row)
        if (!rows[row]) throw std::invalid_argument("Half-layout contains a null row");
    arma::mat output(arma::uword(half_dim), arma::uword(count), arma::fill::none);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (long row = 0; row < count; ++row) {
        double* column = output.colptr(arma::uword(row));
        const float* input = rows[row] + offset;
        for (int j = 0; j < half_dim; ++j) column[j] = input[j];
    }
    return output;
}

void transfer_data(float**& dataset, vector<arma::mat>& data_list, long n, int ns, int s) {
    const int half = s / 2;
    data_list.reserve(2 * ns);
    for (int block = 0; block < ns; ++block) {
        for (int side = 0; side < 2; ++side) {
            data_list.emplace_back(half, n, arma::fill::none);
            arma::mat& output = data_list.back();
            for (long i = 0; i < n; ++i)
                for (int j = 0; j < half; ++j)
                    output(j, i) = dataset[i][block * s + side * half + j];
        }
    }
}
