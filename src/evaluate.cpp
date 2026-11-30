#include "evaluate.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

double recall_at_k(const int* result_ids, const long int* groundtruth,
                   int returned_k, int gt_width) {
    if (returned_k <= 0 || gt_width < returned_k) {
        throw std::invalid_argument("Recall evaluation requires 0 < returned k <= GT row width.");
    }
    int matches = 0;
    for (int i = 0; i < returned_k; ++i) {
        if (result_ids[i] < 0) {
            throw std::invalid_argument("Recall evaluation received an invalid result ID.");
        }
        // A duplicated returned ID must not count twice.
        if (std::find(result_ids, result_ids + i, result_ids[i]) != result_ids + i) {
            continue;
        }
        for (int j = 0; j < returned_k; ++j) {
            if (result_ids[i] == groundtruth[j]) {
                ++matches;
                break;
            }
        }
    }
    return static_cast<double>(matches) / returned_k;
}

void recall_and_ratio(float ** &dataset, float ** &querypoints, int data_dimensionality,
                      int ** &queryknn_results, long int ** &gt, int query_size,
                      int returned_k, int gt_width) {
    if (query_size <= 0 || returned_k <= 0 || gt_width < returned_k) {
        throw std::invalid_argument("Evaluation requires positive query count and 0 < returned k <= GT row width.");
    }
    std::vector<int> ks;
    for (int k : {1, 10, 20, 30, 40, 50}) {
        if (k <= returned_k) {
            ks.push_back(k);
        }
    }
    if (ks.empty() || ks.back() != returned_k) {
        ks.push_back(returned_k);
    }
    for (int k : ks) {
        double recall = 0;
        double ratio = 0;
        for (int i = 0; i < query_size; ++i) {
            recall += recall_at_k(queryknn_results[i], gt[i], k, gt_width);
            for (int j = 0; j < k; ++j) {
                const float exact_distance = euclidean_distance(
                    querypoints[i], dataset[gt[i][j]], data_dimensionality);
                const float result_distance = euclidean_distance(
                    querypoints[i], dataset[queryknn_results[i][j]], data_dimensionality);
                if (exact_distance == 0) {
                    ratio += result_distance == 0 ? 1.0 : std::numeric_limits<double>::infinity();
                } else {
                    ratio += std::sqrt(result_distance / exact_distance);
                }
            }
        }
        std::cout << "When k = " << k << ", (recall, ratio) = ("
                  << recall / query_size << ", " << ratio / (static_cast<double>(query_size) * k)
                  << ")" << std::endl;
    }
}
