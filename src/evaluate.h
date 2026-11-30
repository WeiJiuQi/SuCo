#pragma once
#include <iostream>
#include <math.h>
#include "dist_calculation.h"

double recall_at_k(const int* result_ids, const long int* groundtruth,
                   int returned_k, int gt_width);

void recall_and_ratio(float ** &dataset, float ** &querypoints, int data_dimensionality,
                      int ** &queryknn_results, long int ** &gt, int query_size,
                      int returned_k = 50, int gt_width = 50);

using namespace std;
