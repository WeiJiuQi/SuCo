#pragma once
#include <iostream>
#include <vector>
#include <mlpack/methods/kmeans/kmeans.hpp>
#include <armadillo>
#include <unordered_map>
#include <omp.h>
#include <sys/time.h>
#include <queue>
#include <cstring>

#include "dist_calculation.h"
#include "utils.h"
#include "layered_bitmap_sc.h"
#include "srht.h"

using namespace std;

struct Compare {
    bool operator()(const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first;
    }
};

struct QueryMetrics {
    double online_seconds = 0;
    size_t actual_candidates = 0;
    size_t rerank_count = 0;
    size_t visited_cells = 0;
    int returned_count = 0;
};

// One workspace is reused across queries, repetitions, and alpha/beta settings.
// The context and indexed data must outlive the workspace. run() is single-threaded.
class OnlineQueryWorkspace {
public:
    OnlineQueryWorkspace(const SRHTContext& rotation, float** dataset, long n,
                         vector<unordered_map<pair<int, int>, vector<int>, hash_pair>>& indexes,
                         const float* centroids, int subspace_num, int subspace_dim,
                         int centroid_count);
    QueryMetrics run(const float* raw_query, int k, int collision_num,
                     int candidate_num, int* result_ids);
    size_t workspace_bytes() const;
    const float* transformed_query() const { return query_.data(); }

private:
    const SRHTContext& rotation_;
    float** dataset_;
    long n_;
    vector<unordered_map<pair<int, int>, vector<int>, hash_pair>>& indexes_;
    const float* centroids_;
    int subspace_num_, subspace_dim_, centroid_count_, half_dim_;
    LayeredBitmapSC bitmap_;
    vector<float> query_, transform_scratch_, first_distances_, second_distances_;
    vector<int> first_order_, second_order_, candidate_ids_, candidate_order_;
    vector<float> candidate_distances_;
    vector<pair<int, int>> retrieved_cells_;
    vector<pair<float, int>> activated_cells_;
};

// Raw querypoints are preserved. Each query's transform, search, result writes,
// and state reset contribute to query_time (microseconds).
void ann_query(float ** &dataset, int ** &queryknn_results, long int dataset_size, int data_dimensionality, int query_size, int k_size, float ** &querypoints, vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, float * &centroids_list, int subspace_num, int subspace_dimensionality, int kmeans_num_centroid, int kmeans_dim, int collision_num, int candidate_num, int number_of_threads, long int &query_time, const SRHTContext& rotation);

void dynamic_activate(vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, vector<pair<int, int>> &retrieved_cell, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx);

void scalable_dynamic_activate(vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, vector<pair<int, int>> &retrieved_cell, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx);
