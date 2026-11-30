#pragma once
#include <iostream>
#include <vector>
#include <mlpack/methods/kmeans/kmeans.hpp>
#include <armadillo>
#include <unordered_map>
#include <omp.h>
#include <sys/time.h>
#include <cstdint>
#include <string>

#include "utils.h"

using namespace std;

using SuCoIndexes = vector<unordered_map<pair<int, int>, vector<int>, hash_pair>>;

struct IndexBuildTimings {
    double layout_conversion_s = 0;
    double index_build_s = 0;
    double total_streamed_s = 0;
    double timing_residual_s = 0;
    uint64_t peak_layout_payload_bytes = 0;
};

// Read the serialized centroid/assignment arrays and validate their shape,
// centroid finiteness and assignment ranges before constructing posting lists.
void load_indexes(const char* index_path, SuCoIndexes& indexes, float* centroids_list,
    int* assignments_list, long dataset_size, int kmeans_dim, int subspace_num,
    int kmeans_num_centroid);
void gen_indexes(const vector<arma::mat>& data_list, vector<unordered_map<pair<int, int>, vector<int>, hash_pair>> &indexes, long int dataset_size, float * centroids_list, int * assignments_list, int kmeans_dim, int subspace_num, int kmeans_num_centroid, int kmeans_num_iters, long int &index_time);
IndexBuildTimings gen_indexes_streamed(float* const* dataset, SuCoIndexes& indexes,
    long dataset_size, float* centroids_list, int* assignments_list, int kmeans_dim,
    int subspace_num, int kmeans_num_centroid, int kmeans_num_iters, int layout_threads = 1);
void save_indexes(const char* index_path, const float* centroids_list,
    const int* assignments_list, long dataset_size, int kmeans_dim,
    int subspace_num, int kmeans_num_centroid);
