#include "index.h"
#include "preprocess.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>

namespace {
using BuildClock = std::chrono::steady_clock;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

double seconds_since(BuildClock::time_point start) {
    return std::chrono::duration<double>(BuildClock::now() - start).count();
}

size_t checked_product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::length_error("Index dimensions overflow addressable size");
    return a * b;
}

struct IndexShape {
    size_t centroids;
    size_t assignments;
    size_t bytes;
    int work_dim;
};

IndexShape index_shape(long n, int half_dim, int ns, int centers) {
    static_assert(sizeof(float) == 4 && sizeof(int) == 4, "Index format requires 32-bit floats and IDs");
    if (n <= 0 || n > INT_MAX || half_dim <= 0 || ns <= 0 || centers <= 0 || centers > n)
        throw std::invalid_argument("Invalid index dimensions/centroid count");
    const size_t half_count = checked_product(size_t(ns), 2);
    const size_t work_dim = checked_product(half_count, size_t(half_dim));
    if (work_dim > INT_MAX) throw std::length_error("Index work dimension exceeds INT_MAX");
    const size_t nc = checked_product(work_dim, size_t(centers));
    const size_t na = checked_product(half_count, size_t(n));
    const size_t cb = checked_product(nc, sizeof(float));
    const size_t ab = checked_product(na, sizeof(int));
    if (cb > std::numeric_limits<size_t>::max() - ab)
        throw std::length_error("Index serialized length overflows addressable size");
    return {nc, na, cb + ab, int(work_dim)};
}

void validate_payload(const float* centroids, const int* assignments,
                      const IndexShape& shape, int centers) {
    if (!centroids || !assignments) throw std::invalid_argument("Null index payload");
    for (size_t i = 0; i < shape.centroids; ++i)
        if (!std::isfinite(centroids[i])) throw std::runtime_error("Non-finite centroid in index");
    for (size_t i = 0; i < shape.assignments; ++i)
        if (assignments[i] < 0 || assignments[i] >= centers)
            throw std::runtime_error("Index assignment outside centroid range");
}

// Keep IO chunks bounded for very large indexes.
void read_payload(FILE* file, void* destination, size_t bytes) {
    auto* cursor = static_cast<unsigned char*>(destination);
    while (bytes) {
        const size_t chunk = std::min(bytes, size_t(8) * 1024 * 1024);
        if (std::fread(cursor, 1, chunk, file) != chunk)
            throw std::runtime_error("Index file length/read mismatch");
        cursor += chunk;
        bytes -= chunk;
    }
}

void write_payload(FILE* file, const void* source, size_t bytes) {
    const auto* cursor = static_cast<const unsigned char*>(source);
    while (bytes) {
        const size_t chunk = std::min(bytes, size_t(8) * 1024 * 1024);
        if (std::fwrite(cursor, 1, chunk, file) != chunk)
            throw std::runtime_error("Index write failed");
        cursor += chunk;
        bytes -= chunk;
    }
}

void append_postings(SuCoIndexes& indexes, const int* assignments, long n, int block) {
    std::unordered_map<std::pair<int, int>, std::vector<int>, hash_pair> index;
    const size_t first = size_t(block) * 2 * size_t(n);
    const size_t second = first + size_t(n);
    for (int i = 0; i < n; ++i)
        index[{assignments[first + size_t(i)], assignments[second + size_t(i)]}].push_back(i);
    indexes.push_back(std::move(index));
}

// Returning from this helper also destroys the KMeans object, temporary
// size_t assignments and double centroids, all within the caller's build timer.
void cluster_half(const arma::mat& layout, long n, int half_dim, int centers,
                  int iterations, float* output_centroids, int* output_assignments) {
    arma::Row<size_t> assignments;
    arma::mat centroids;
    mlpack::kmeans::KMeans<> kmeans(iterations);
    kmeans.Cluster(layout, centers, assignments, centroids);
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) output_assignments[i] = assignments(i);
    for (int i = 0; i < centers; ++i)
        for (int j = 0; j < half_dim; ++j)
            output_centroids[size_t(i) * half_dim + j] = centroids(j, i);
}
} // namespace

void load_indexes(const char* index_path, SuCoIndexes& indexes, float* centroids_list,
    int* assignments_list, long dataset_size, int kmeans_dim, int subspace_num,
    int kmeans_num_centroid) {
    if (!index_path || !centroids_list || !assignments_list)
        throw std::invalid_argument("Null index path/payload");
    const auto shape = index_shape(dataset_size, kmeans_dim, subspace_num, kmeans_num_centroid);
    cout << ">>> Loading index from: " << index_path << endl;

    File file(std::fopen(index_path, "rb"), std::fclose);
    if (!file) throw std::runtime_error(std::string("Cannot open index file: ") + index_path);
    struct stat status{};
    if (fstat(fileno(file.get()), &status) || status.st_size < 0 ||
        uint64_t(status.st_size) != uint64_t(shape.bytes))
        throw std::runtime_error("Index file length/read mismatch");
    read_payload(file.get(), centroids_list, shape.centroids * sizeof(float));
    read_payload(file.get(), assignments_list, shape.assignments * sizeof(int));
    validate_payload(centroids_list, assignments_list, shape, kmeans_num_centroid);
    if (std::fclose(file.release())) throw std::runtime_error("Index read close failed");

    // Reject structurally invalid caches before exposing any posting lists.
    for (int i = 0; i < subspace_num; ++i)
        append_postings(indexes, assignments_list, dataset_size, i);
}


void gen_indexes(const vector<arma::mat>& data_list, vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, long int dataset_size, float * centroids_list, int * assignments_list, int kmeans_dim, int subspace_num, int kmeans_num_centroid, int kmeans_num_iters, long int &index_time) {
    struct timeval start_index, end_index;

    for (int subspace_index = 0; subspace_index < subspace_num; subspace_index++) {

        gettimeofday(&start_index, NULL);

        // IMI first half data clustering
        arma::Row<size_t> assignments_first_half;
        arma::mat centroids_first_half;

        mlpack::kmeans::KMeans<> kmeans_first_half(kmeans_num_iters);
        kmeans_first_half.Cluster(data_list[subspace_index * 2], kmeans_num_centroid, assignments_first_half, centroids_first_half);

        // IMI second half data clustering
        arma::Row<size_t> assignments_second_half;
        arma::mat centroids_second_half;

        mlpack::kmeans::KMeans<> kmeans_second_half(kmeans_num_iters);
        kmeans_second_half.Cluster(data_list[subspace_index * 2 + 1], kmeans_num_centroid, assignments_second_half, centroids_second_half);

        // offline index: copy both halves in one loop for better cache locality
        #pragma omp parallel for schedule(static)
        for (long int i = 0; i < dataset_size; i++) {
            assignments_list[subspace_index * 2 * dataset_size + i] = assignments_first_half(i);
            assignments_list[(subspace_index * 2 + 1) * dataset_size + i] = assignments_second_half(i);
        }

        for (int i = 0; i < kmeans_num_centroid; i++) {
            for (int j = 0; j < kmeans_dim; j++) {
                centroids_list[subspace_index * 2 * kmeans_num_centroid * kmeans_dim + i * kmeans_dim + j] = centroids_first_half(j, i);
            }
        }

        for (int i = 0; i < kmeans_num_centroid; i++) {
            for (int j = 0; j < kmeans_dim; j++) {
                centroids_list[(subspace_index * 2 + 1) * kmeans_num_centroid * kmeans_dim + i * kmeans_dim + j] = centroids_second_half(j, i);
            }
        }

        // Generate dictionary to hold online index (which can be generated by loading the offline index and the dataset)
        unordered_map<pair<int, int>, vector<int>, hash_pair> index;
        
        for (int i = 0; i < dataset_size; i++) {
            index[pair<int, int>(assignments_list[subspace_index * 2 * dataset_size + i], assignments_list[(subspace_index * 2 + 1) * dataset_size + i])].push_back(i);
        }

        indexes.push_back(std::move(index));

        gettimeofday(&end_index, NULL);
        index_time += (1000000 * (end_index.tv_sec - start_index.tv_sec) + end_index.tv_usec - start_index.tv_usec);

        cout << "Finish indexing the " << subspace_index << "-th subspace. " << endl;
    }
}


IndexBuildTimings gen_indexes_streamed(float* const* dataset, SuCoIndexes& indexes,
    long dataset_size, float* centroids_list, int* assignments_list, int kmeans_dim,
    int subspace_num, int kmeans_num_centroid, int kmeans_num_iters, int layout_threads) {
    const auto total_start = BuildClock::now();
    const auto shape = index_shape(dataset_size, kmeans_dim, subspace_num, kmeans_num_centroid);
    if (!dataset || !centroids_list || !assignments_list || kmeans_num_iters <= 0 || layout_threads <= 0)
        throw std::invalid_argument("Invalid streamed index input/iterations/layout threads");
    IndexBuildTimings timings;
    timings.peak_layout_payload_bytes = checked_product(
        checked_product(size_t(dataset_size), size_t(kmeans_dim)), sizeof(double));
    for (int block = 0; block < subspace_num; ++block) {
        for (int side = 0; side < 2; ++side) {
            const size_t half_index = size_t(block) * 2 + side;
            auto phase_start = BuildClock::now();
            arma::mat current = make_half_layout(dataset, dataset_size, shape.work_dim,
                int(half_index * kmeans_dim), kmeans_dim, layout_threads);
            timings.layout_conversion_s += seconds_since(phase_start);

            phase_start = BuildClock::now();
            cluster_half(current, dataset_size, kmeans_dim, kmeans_num_centroid,
                kmeans_num_iters, centroids_list + half_index * kmeans_num_centroid * kmeans_dim,
                assignments_list + half_index * dataset_size);
            timings.index_build_s += seconds_since(phase_start);

            // Free the sole FP64 half before allocating the next one, and
            // charge its actual release to layout conversion.
            phase_start = BuildClock::now();
            current.reset();
            timings.layout_conversion_s += seconds_since(phase_start);
        }
        const auto phase_start = BuildClock::now();
        append_postings(indexes, assignments_list, dataset_size, block);
        timings.index_build_s += seconds_since(phase_start);
        cout << "Finish indexing the " << block << "-th subspace. " << endl;
    }
    timings.total_streamed_s = seconds_since(total_start);
    timings.timing_residual_s = timings.total_streamed_s - timings.layout_conversion_s - timings.index_build_s;
    return timings;
}

void save_indexes(const char* index_path, const float* centroids_list,
    const int* assignments_list, long dataset_size, int kmeans_dim,
    int subspace_num, int kmeans_num_centroid) {
    if (!index_path) throw std::invalid_argument("Null index path");
    const auto shape = index_shape(dataset_size, kmeans_dim, subspace_num, kmeans_num_centroid);
    validate_payload(centroids_list, assignments_list, shape, kmeans_num_centroid);
    File file(std::fopen(index_path, "wb"), std::fclose);
    if (!file) throw std::runtime_error("Cannot create index file");
    write_payload(file.get(), centroids_list, shape.centroids * sizeof(float));
    write_payload(file.get(), assignments_list, shape.assignments * sizeof(int));
    if (std::fclose(file.release())) throw std::runtime_error("Index close failed");

    cout << "Finish saving the index to " << index_path << endl;
}
