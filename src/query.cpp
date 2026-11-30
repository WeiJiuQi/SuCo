#include "query.h"
#include <chrono>
#include <climits>
#include <limits>
#include <stdexcept>

namespace {
using QueryClock = std::chrono::steady_clock;

// Preserve Dynamic Activation's row ordering and tie handling, with reusable state.
size_t activate_cells(vector<unordered_map<pair<int, int>, vector<int>, hash_pair>>& indexes,
                    vector<pair<int, int>>& retrieved, vector<pair<float, int>>& active,
                    const vector<float>& first_distances, const vector<int>& first_order,
                    const vector<float>& second_distances, const vector<int>& second_order,
                    int budget, int centroid_count, int subspace) {
    if (budget <= 0 || centroid_count <= 0) {
        throw std::invalid_argument("Collision budget and centroid count must be positive.");
    }
    active.clear();
    active.emplace_back(first_distances[first_order[0]] + second_distances[second_order[0]], 0);
    size_t retrieved_count = 0;
    size_t visited_cells = 0;
    while (retrieved_count < static_cast<size_t>(budget)) {
        auto selected = std::min_element(active.begin(), active.end());
        if (selected == active.end() || !std::isfinite(selected->first)) {
            throw std::runtime_error("Collision budget exceeds the points available in the IMI index.");
        }
        const int row = static_cast<int>(selected - active.begin());
        const int column = selected->second;
        ++visited_cells;
        const pair<int, int> cell(first_order[row], second_order[column]);
        auto entry = indexes[subspace].find(cell);
        if (entry != indexes[subspace].end()) {
            retrieved.push_back(cell);
            retrieved_count += entry->second.size();
            if (retrieved_count >= static_cast<size_t>(budget)) {
                break;
            }
        }
        if (column == 0 && row + 1 < centroid_count) {
            active.emplace_back(first_distances[first_order[row + 1]] +
                                second_distances[second_order[0]], 0);
        }
        if (column + 1 < centroid_count) {
            active[row].second = column + 1;
            active[row].first = first_distances[first_order[row]] +
                                second_distances[second_order[column + 1]];
        } else {
            active[row].first = std::numeric_limits<float>::infinity();
        }
    }
    return visited_cells;
}

void include_zero_score_boundary(vector<int>& candidates, int budget, long n) {
    // If all positive layers fit, the boundary is score zero. Retain its entire
    // tie layer as in the dense histogram path, which means all n points.
    if (candidates.size() <= static_cast<size_t>(budget) &&
        candidates.size() < static_cast<size_t>(n)) {
        candidates.resize(n);
        std::iota(candidates.begin(), candidates.end(), 0);
    }
}
}

OnlineQueryWorkspace::OnlineQueryWorkspace(
    const SRHTContext& rotation, float** dataset, long n,
    vector<unordered_map<pair<int, int>, vector<int>, hash_pair>>& indexes,
    const float* centroids, int subspace_num, int subspace_dim, int centroid_count)
    : rotation_(rotation), dataset_(dataset), n_(n), indexes_(indexes),
      centroids_(centroids), subspace_num_(subspace_num), subspace_dim_(subspace_dim),
      centroid_count_(centroid_count), half_dim_(subspace_dim / 2) {
    if (n <= 0 || n > INT_MAX || subspace_num <= 0 || subspace_dim <= 0 ||
        subspace_dim % 2 || static_cast<long>(subspace_num) * subspace_dim != rotation.work_dim ||
        centroid_count <= 0 || indexes.size() != static_cast<size_t>(subspace_num)) {
        throw std::invalid_argument("Query workspace requires positive n <= INT_MAX, even subspace dimension, and Ns*s=work_dim.");
    }
    init_layered_bitmap(bitmap_, n, subspace_num);
    query_.resize(rotation.work_dim);
    transform_scratch_.resize(std::max(rotation.work_dim, rotation.d_padded));
    first_distances_.resize(centroid_count);
    second_distances_.resize(centroid_count);
    first_order_.resize(centroid_count);
    second_order_.resize(centroid_count);
    // Entire boundary layers can contain n points, including the implicit zero layer.
    candidate_ids_.reserve(n);
    candidate_order_.reserve(n);
    candidate_distances_.reserve(n);
    retrieved_cells_.reserve(static_cast<size_t>(centroid_count) * centroid_count);
    activated_cells_.reserve(centroid_count);
}

QueryMetrics OnlineQueryWorkspace::run(const float* raw_query, int k, int collision_num,
                                      int candidate_num, int* result_ids) {
    if (k <= 0 || k > n_ || collision_num <= 0 || collision_num > n_ ||
        candidate_num < k || candidate_num > n_) {
        throw std::invalid_argument("Query requires 1<=k<=candidate budget<=n and 1<=collision budget<=n.");
    }
    QueryMetrics metrics;
    const auto online_start = QueryClock::now();
    apply_rotation(rotation_, raw_query, query_.data(), transform_scratch_);
    for (int subspace = 0; subspace < subspace_num_; ++subspace) {
        const float* query_block = query_.data() + subspace * subspace_dim_;
        const float* first_centroids = centroids_ +
            static_cast<size_t>(subspace) * 2 * centroid_count_ * half_dim_;
        const float* second_centroids = first_centroids + centroid_count_ * half_dim_;
        for (int c = 0; c < centroid_count_; ++c) {
            first_distances_[c] = faiss::fvec_L2sqr_avx512(
                query_block, first_centroids + c * half_dim_, half_dim_);
            second_distances_[c] = faiss::fvec_L2sqr_avx512(
                query_block + half_dim_, second_centroids + c * half_dim_, half_dim_);
        }
        std::iota(first_order_.begin(), first_order_.end(), 0);
        std::iota(second_order_.begin(), second_order_.end(), 0);
        std::sort(first_order_.begin(), first_order_.end(), [this](int a, int b) {
            return first_distances_[a] < first_distances_[b];
        });
        std::sort(second_order_.begin(), second_order_.end(), [this](int a, int b) {
            return second_distances_[a] < second_distances_[b];
        });
        retrieved_cells_.clear();
        try {
            metrics.visited_cells += activate_cells(
                indexes_, retrieved_cells_, activated_cells_, first_distances_,
                first_order_, second_distances_, second_order_, collision_num,
                centroid_count_, subspace);
        } catch (...) {
            reset_layered_bitmap(bitmap_);
            throw;
        }
        clear_collision_bitmap(bitmap_);
        for (const auto& cell : retrieved_cells_) {
            const auto entry = indexes_[subspace].find(cell);
            for (int id : entry->second) {
                bitmap_.collision_bitmap[id >> 6] |= 1ULL << (id & 63);
            }
        }
        update_score_layers(bitmap_);
    }
    candidate_ids_.clear();
    extract_candidates(bitmap_, candidate_ids_, candidate_num);
    include_zero_score_boundary(candidate_ids_, candidate_num, n_);
    metrics.actual_candidates = candidate_ids_.size();
    metrics.rerank_count = candidate_ids_.size();
    if (candidate_ids_.size() < static_cast<size_t>(k)) {
        reset_layered_bitmap(bitmap_);
        throw std::runtime_error("Candidate extraction returned fewer than k points.");
    }
    candidate_distances_.resize(candidate_ids_.size());
    candidate_order_.resize(candidate_ids_.size());
    for (size_t i = 0; i < candidate_ids_.size(); ++i) {
        candidate_distances_[i] = faiss::fvec_L2sqr_avx512(
            query_.data(), dataset_[candidate_ids_[i]], rotation_.work_dim);
    }
    std::iota(candidate_order_.begin(), candidate_order_.end(), 0);
    std::partial_sort(candidate_order_.begin(), candidate_order_.begin() + k,
                      candidate_order_.end(), [this](int a, int b) {
        return candidate_distances_[a] < candidate_distances_[b];
    });
    for (int i = 0; i < k; ++i) {
        result_ids[i] = candidate_ids_[candidate_order_[i]];
    }
    reset_layered_bitmap(bitmap_);
    const auto online_end = QueryClock::now();
    metrics.online_seconds = std::chrono::duration<double>(online_end - online_start).count();
    metrics.returned_count = k;
    return metrics;
}

size_t OnlineQueryWorkspace::workspace_bytes() const {
    size_t bytes = 0;
    for (const auto& layer : bitmap_.layers) {
        bytes += layer.capacity() * sizeof(uint64_t);
    }
    bytes += bitmap_.collision_bitmap.capacity() * sizeof(uint64_t);
    bytes += (query_.capacity() + transform_scratch_.capacity() + first_distances_.capacity() +
              second_distances_.capacity() + candidate_distances_.capacity()) * sizeof(float);
    bytes += (first_order_.capacity() + second_order_.capacity() + candidate_ids_.capacity() +
              candidate_order_.capacity()) * sizeof(int);
    bytes += retrieved_cells_.capacity() * sizeof(pair<int, int>);
    bytes += activated_cells_.capacity() * sizeof(pair<float, int>);
    return bytes;
}

void ann_query(float ** &dataset, int ** &queryknn_results, long int dataset_size, int data_dimensionality, int query_size, int k_size, float ** &querypoints, vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, float * &centroids_list, int subspace_num, int subspace_dimensionality, int kmeans_num_centroid, int kmeans_dim, int collision_num, int candidate_num, int number_of_threads, long int &query_time, const SRHTContext& rotation) {
    if (dataset_size <= 0 || dataset_size > INT_MAX || k_size <= 0 || k_size > dataset_size ||
        candidate_num < k_size || candidate_num > dataset_size || collision_num <= 0 ||
        collision_num > dataset_size || number_of_threads <= 0 || query_size <= 0 ||
        (number_of_threads > 1 && subspace_num > UCHAR_MAX)) {
        throw std::invalid_argument("Invalid query counts, budgets, or thread count.");
    }
    validate_rotation(rotation);
    if (rotation.work_dim != data_dimensionality) {
        throw std::invalid_argument("Query transform working dimension differs from index dimension.");
    }
    progress_display pd_query(query_size);

    bool use_bitmap = (number_of_threads == 1);

    // --- Bitmap path state (single-threaded) ---
    LayeredBitmapSC lbsc;
    if (use_bitmap) {
        init_layered_bitmap(lbsc, dataset_size, subspace_num);
    }

    // --- Dense parallel path state (multi-threaded) ---
    vector<unsigned char> collision_count;
    int * collision_num_count = nullptr;
    int ** local_collision_num_count = nullptr;
    vector<vector<int>> local_candidate_idx;
    size_t reserve_per_thread = 0;

    if (!use_bitmap) {
        collision_count.assign(dataset_size, 0);

        collision_num_count = new int[subspace_num + 1]();
        local_collision_num_count = new int * [number_of_threads];
        for (int j = 0; j < number_of_threads; j++) {
            local_collision_num_count[j] = new int [subspace_num + 1]();
        }

        local_candidate_idx.resize(number_of_threads);
        reserve_per_thread = (size_t)(candidate_num / number_of_threads) + 32;
    }

    // Reused buffers per query to avoid repeated allocation in subspace loop
    vector<float> first_half_dists(kmeans_num_centroid);
    vector<int> first_half_idx(kmeans_num_centroid);
    vector<float> second_half_dists(kmeans_num_centroid);
    vector<int> second_half_idx(kmeans_num_centroid);
    // Allocate transform buffers once; every query still transforms its raw
    // input inside the measured interval, just like OnlineQueryWorkspace.
    vector<float> transformed_query(rotation.work_dim);
    vector<float> transform_scratch(std::max(rotation.work_dim, rotation.d_padded));

    for (int i = 0; i < query_size; i++) {
        const auto start_query = QueryClock::now();
        apply_rotation(rotation, querypoints[i], transformed_query.data(), transform_scratch);
        const float* query = transformed_query.data();

        for (int j = 0; j < subspace_num; j++) {

            // first half dist
            for (int z = 0; z < kmeans_num_centroid; z++) {
                first_half_dists[z] = faiss::fvec_L2sqr_avx512(query + j * subspace_dimensionality, &centroids_list[j * 2 * kmeans_num_centroid * kmeans_dim + z * kmeans_dim], kmeans_dim);
            }

            // first half sort
            iota(first_half_idx.begin(), first_half_idx.end(), 0);
            sort(first_half_idx.begin(), first_half_idx.end(), [&first_half_dists](int i1, int i2) {return first_half_dists[i1] < first_half_dists[i2];});

            // second half dist
            for (int z = 0; z < kmeans_num_centroid; z++) {
                second_half_dists[z] = faiss::fvec_L2sqr_avx512(query + j * subspace_dimensionality + kmeans_dim, &centroids_list[(j * 2 + 1) * kmeans_num_centroid * kmeans_dim + z * kmeans_dim], kmeans_dim);
            }

            // second half sort
            iota(second_half_idx.begin(), second_half_idx.end(), 0);
            sort(second_half_idx.begin(), second_half_idx.end(), [&second_half_dists](int i1, int i2) {return second_half_dists[i1] < second_half_dists[i2];});

            // dynamic activate algorithm
            vector<pair<int, int>> retrieved_cell;
            dynamic_activate(indexes, retrieved_cell, first_half_dists, first_half_idx, second_half_dists, second_half_idx, collision_num, kmeans_num_centroid, j);
            // scalable_dynamic_activate(indexes, retrieved_cell, first_half_dists, first_half_idx, second_half_dists, second_half_idx, collision_num, kmeans_num_centroid, j);

            if (use_bitmap) {
                // Single-threaded bitmap path
                clear_collision_bitmap(lbsc);
                for (size_t z = 0; z < retrieved_cell.size(); z++) {
                    auto it = indexes[j].find(retrieved_cell[z]);
                    if (it != indexes[j].end()) {
                        for (size_t t = 0; t < it->second.size(); t++) {
                            int pid = it->second[t];
                            lbsc.collision_bitmap[pid >> 6] |= 1ULL << (pid & 63);
                        }
                    }
                }
                update_score_layers(lbsc);
            } else {
                // Multi-threaded dense parallel path
                #pragma omp parallel for num_threads(number_of_threads)
                for (size_t z = 0; z < retrieved_cell.size(); z++) {
                    auto it = indexes[j].find(retrieved_cell[z]);
                    if (it != indexes[j].end()) {
                        for (size_t t = 0; t < it->second.size(); t++) {
                            collision_count[it->second[t]]++;
                        }
                    }
                }
            }
        }

        vector<int> candidate_idx;

        if (use_bitmap) {
            // Bitmap candidate extraction (same semantics as parallel: boundary layer, include all >= boundary)
            candidate_idx.reserve(candidate_num + 1024);
            extract_candidates(lbsc, candidate_idx, candidate_num);
            include_zero_score_boundary(candidate_idx, candidate_num, dataset_size);
        } else {
            // Dense parallel histogram + candidate collection (boundary layer, include all >= boundary)
            memset(collision_num_count, 0, (subspace_num + 1) * sizeof(int));
            for (int j = 0; j < number_of_threads; j++) {
                memset(local_collision_num_count[j], 0, (subspace_num + 1) * sizeof(int));
            }

            #pragma omp parallel for num_threads(number_of_threads) schedule(static)
            for (long int j = 0; j < dataset_size; j++) {
                int id = omp_get_thread_num();
                local_collision_num_count[id][collision_count[j]]++;
            }

            for (int j = 0; j < subspace_num + 1; j++) {
                for (int z = 0; z < number_of_threads; z++) {
                    collision_num_count[j] += local_collision_num_count[z][j];
                }
            }

            int last_collision_num = 0;
            int sum_candidate = 0;
            for (int j = subspace_num; j >= 0; j--) {
                if (collision_num_count[j] <= candidate_num - sum_candidate) {
                    sum_candidate += collision_num_count[j];
                } else {
                    last_collision_num = j;
                    break;
                }
            }

            for (int t = 0; t < number_of_threads; t++) {
                local_candidate_idx[t].clear();
                local_candidate_idx[t].reserve(reserve_per_thread);
            }

            #pragma omp parallel for num_threads(number_of_threads) schedule(static)
            for (long int j = 0; j < dataset_size; j++) {
                int id = omp_get_thread_num();
                if (collision_count[j] >= last_collision_num) {
                    local_candidate_idx[id].push_back(j);
                }
            }

            size_t total_candidates = 0;
            for (int j = 0; j < number_of_threads; j++) {
                total_candidates += local_candidate_idx[j].size();
            }
            candidate_idx.reserve(total_candidates);
            for (int j = 0; j < number_of_threads; j++) {
                candidate_idx.insert(candidate_idx.end(), local_candidate_idx[j].begin(), local_candidate_idx[j].end());
            }
        }

        if (candidate_idx.size() < static_cast<size_t>(k_size)) {
            throw std::runtime_error("Candidate extraction returned fewer than k points.");
        }
        vector<float> candidate_dists(candidate_idx.size());

        #pragma omp parallel for num_threads(number_of_threads)
        for (size_t j = 0; j < candidate_idx.size(); j++) {
            candidate_dists[j] = faiss::fvec_L2sqr_avx512(query, dataset[candidate_idx[j]], data_dimensionality);
        }

        vector<int> candidate_sort_idx(candidate_idx.size());
        iota(candidate_sort_idx.begin(), candidate_sort_idx.end(), 0);
        partial_sort(candidate_sort_idx.begin(), candidate_sort_idx.begin() + k_size, candidate_sort_idx.end(), [&candidate_dists](int i1, int i2){return candidate_dists[i1] < candidate_dists[i2];});

        for (int j = 0; j < k_size; j++) {
            queryknn_results[i][j] = candidate_idx[candidate_sort_idx[j]];
        }

        if (use_bitmap) {
            reset_layered_bitmap(lbsc);
        } else {
            fill(collision_count.begin(), collision_count.end(), 0);
        }

        const auto end_query = QueryClock::now();
        query_time += std::chrono::duration_cast<std::chrono::microseconds>(end_query - start_query).count();
        ++pd_query;
    }

    if (!use_bitmap) {
        for (int j = 0; j < number_of_threads; j++) {
            delete[] local_collision_num_count[j];
        }
        delete[] local_collision_num_count;
        delete[] collision_num_count;
    }
}


void dynamic_activate(vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, vector<pair<int, int>> &retrieved_cell, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx) {
    vector<pair<float, int>> activated_cell;
    activated_cell.reserve(kmeans_num_centroid);
    activate_cells(indexes, retrieved_cell, activated_cell, first_half_dists,
                   first_half_idx, second_half_dists, second_half_idx,
                   collision_num, kmeans_num_centroid, subspace_idx);
}


void scalable_dynamic_activate(vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, vector<pair<int, int>> &retrieved_cell, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx) {
    if (collision_num <= 0 || kmeans_num_centroid <= 0) {
        throw std::invalid_argument("Collision budget and centroid count must be positive.");
    }
    priority_queue<pair<float, int>, vector<pair<float, int>>, Compare> activated_cell;
    vector<int> activated_idx(kmeans_num_centroid, 0);
    size_t retrieved_num = 0;
    activated_cell.emplace(first_half_dists[first_half_idx[0]] + second_half_dists[second_half_idx[0]], 0);
    while (!activated_cell.empty()) {
        const auto selected_cell = activated_cell.top();
        activated_cell.pop();
        const int row = selected_cell.second;
        const int column = activated_idx[row];
        const pair<int, int> cell(first_half_idx[row], second_half_idx[column]);
        const auto entry = indexes[subspace_idx].find(cell);
        if (entry != indexes[subspace_idx].end()) {
            retrieved_cell.push_back(cell);
            retrieved_num += entry->second.size();
            if (retrieved_num >= static_cast<size_t>(collision_num)) {
                return;
            }
        }
        if (column == 0 && row + 1 < kmeans_num_centroid) {
            activated_cell.emplace(first_half_dists[first_half_idx[row + 1]] +
                                   second_half_dists[second_half_idx[0]], row + 1);
        }
        if (column + 1 < kmeans_num_centroid) {
            activated_idx[row] = column + 1;
            activated_cell.emplace(first_half_dists[first_half_idx[row]] +
                                   second_half_dists[second_half_idx[column + 1]], row);
        }
    }
    throw std::runtime_error("Collision budget exceeds the points available in the IMI index.");
}
