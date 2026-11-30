#pragma once
#include <iostream>
#include <armadillo>
#include <getopt.h>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

using namespace std;

// Owns aligned blocks and a non-owning row-pointer view. The row stride
// is exactly row_capacity, including any requested transform expansion, so
// alignment introduces no per-row padding. Do not delete[] individual views.
class VectorStorage {
public:
    VectorStorage() = default;
    VectorStorage(VectorStorage&& other) noexcept;
    VectorStorage& operator=(VectorStorage&& other) noexcept;
    VectorStorage(const VectorStorage&) = delete;
    VectorStorage& operator=(const VectorStorage&) = delete;

    float** data() noexcept { return rows_.get(); }
    float* const* data() const noexcept { return rows_.get(); }
    long size() const noexcept { return count_; }
    int input_dim() const noexcept { return input_dim_; }
    int row_capacity() const noexcept { return row_capacity_; }
    size_t row_stride() const noexcept { return size_t(row_capacity_); }
    size_t storage_bytes() const noexcept { return storage_bytes_; }
    size_t block_count() const noexcept { return blocks_.size(); }
    const char* policy() const noexcept;
    size_t alignment() const noexcept { return alignment_; }
    // Successful MADV_HUGEPAGE advice bytes, not actual huge-page coverage.
    size_t advised_bytes() const noexcept { return advised_bytes_; }
    size_t advice_failures() const noexcept { return advice_failures_; }
    int last_errno() const noexcept { return last_errno_; }
    bool empty() const noexcept { return count_ == 0; }

private:
    enum class Policy { Cacheline, Page, PageTHP };
    struct AlignedDeleter { void operator()(float* pointer) const noexcept; };
    using Block = std::unique_ptr<float, AlignedDeleter>;
    std::vector<Block> blocks_;
    std::unique_ptr<float*[]> rows_;
    long count_ = 0;
    int input_dim_ = 0;
    int row_capacity_ = 0;
    size_t storage_bytes_ = 0;
    Policy policy_ = Policy::Cacheline;
    size_t alignment_ = 64;
    size_t advised_bytes_ = 0;
    size_t advice_failures_ = 0;
    int last_errno_ = 0;
    void swap(VectorStorage& other) noexcept;
    friend VectorStorage load_vector_storage(const char*, long, int, int, size_t,
                                             const std::string&);
};

// cacheline retains the original 64-byte block alignment. page and page-thp
// align blocks to the system page size without changing the row stride.
// page-thp additionally advises each block before loading; advice failure is
// recorded on the owner without failing IO. Advice does not guarantee that
// huge pages will be used; the kernel retains control over page allocation.
VectorStorage load_vector_storage(const char* path, long count, int input_dim,
                                  int row_capacity = 0,
                                  size_t target_block_bytes = size_t(64) * 1024 * 1024,
                                  const std::string& memory_policy = "cacheline");

// Each row owns a separate new[] allocation. Only input_dim values are read;
// row_capacity (0 means input_dim) may reserve space for an in-place transform.
void load_data(float ** &dataset, char * dataset_path, long int dataset_size, int data_dimensionality,
               int row_capacity = 0);
void load_query(float ** &querypoints, char * query_path, int query_size, int data_dimensionality,
                int row_capacity = 0);
void load_groundtruth(long int ** &gt, char * groundtruth_path, int query_size, int gt_width, int id_bytes = 8);

// Convert one half-subspace to the original FP64 column-major layout. The
// caller owns the returned matrix and may discard it after that half is used.
arma::mat make_half_layout(float* const* rows, long count, int work_dim,
                          int offset, int half_dim, int threads);

void transfer_data(float ** &dataset, vector<arma::mat> &data_list, long int dataset_size, int subspace_num, int subspace_dimensionality);
