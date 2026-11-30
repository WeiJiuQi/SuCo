# Subspace Collision: An Efficient and Accurate Framework for High-dimensional Approximate Nearest Neighbor Search

This is the source code of the method proposed in paper: **[Subspace Collision: An Efficient and Accurate Framework for High-dimensional Approximate Nearest Neighbor Search](https://dl.acm.org/doi/10.1145/3709729) (accepted by SIGMOD 2025)**.

## Dependency

+ g++ with C++17 support (current build: 13.1.0)
+ Linux x86-64 with AVX-512F, AVX-512DQ, and AVX-512BW
+ Armadillo \>= 6.500.0
  + sudo apt-get install liblapack-dev libblas-dev libboost-dev
  + sudo apt-get install libarmadillo-dev
+ Boost
  + sudo apt-get install libboost-math-dev libboost-program-options-dev libboost-random-dev libboost-test-dev libxml2-dev
+ Mlpack
  + sudo apt-get install libmlpack-dev

## Compilation

```
make
```

## Usage

### Command and Parameters

```
./suco --dataset-path "${PATH_TO_DATASET}" --query-path "${PATH_TO_QUERY}" --groundtruth-path "${PATH_TO_GROUNDTRUTH}" --dataset-size ${n} --query-size ${QUERY_SIZE} --k-size ${k} --data-dimensionality ${DIMENSIONALITY} --subspace-dimensionality ${SUBSPACE_DIMENSIONALITY} --subspace-num ${SUBSPACE_NUMBER} --candidate-ratio ${beta} --collision-ratio ${alpha} --kmeans-num-centroid ${K} --kmeans-num-iters ${ITERATION} --index-path "${PATH_TO_INDEX}" --rotation-mode structured-permuted --rotation-seed 42
```

+ --dataset-path: the path to dataset file
+ --query-path: the path to query file
+ --groundtruth-path: the path to groundtruth file
+ --dataset-size: n, the exact number of base rows to index; the program no longer subtracts 100 internally
+ --query-size: a positive integer, the number of queries in the query file
+ --k-size: a positive integer, the number of returned points for k-ANN queries
+ --data-dimensionality: a positive integer, the dimensionality of dataset
+ --subspace-dimensionality: an even positive integer s, with s * subspace-num equal to the working dimension after rotation
+ --subspace-num: a positive integer, the number of subspaces
+ --candidate-ratio: beta, a positive number in (0,1]; beta*n is the candidate target, and retaining a complete boundary score layer may return more candidates
+ --collision-ratio: alpha, a positive number in (0,1], alpha*n points will be considered as colliding with query
+ --kmeans-num-centroid: K, a positive integer, the number of clusters for K-means clustering
+ --kmeans-num-iters: a positive integer, the number of iterations for K-means clustering
+ --index-path: the path to index file, when --load-index is set, load the index from this file, when --load-index is not set, generate index and save to this file
+ --load-index: whether generate or load index from the --index-path
+ --rotation-mode: none (default), structured-permuted (dimension-preserving rotation with coordinate permutation), or padded-hadamard (zero-pad to the next power of two and retain all transformed coordinates)
+ --rotation-seed: seed for the random rotation, default 42
+ --parallel-query: enable multi-threaded query processing

Keep the index together with its `.meta.json` and `.rotation` files. Add `--load-index` to reuse it; use fresh paths for a new index. If the same base moves to another path, pass an explicit `--base-id` matching the saved metadata.

## Dataset, Query, and Benchmark

#### Dataset

We use eight real-world datasets for ANN search: [Deep1M](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html), [Gist1M](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html), [Sift10M](http://corpus-texmex.irisa.fr/), [Microsoft SPACEV10M](https://big-ann-benchmarks.com/neurips21.html), [Yandex Deep10M](https://big-ann-benchmarks.com/neurips21.html), TinyImages80M, [Sift100M](http://corpus-texmex.irisa.fr/),  and [Yandex Deep100M](https://big-ann-benchmarks.com/neurips21.html). The key statistics of the datasets are summarized as follows.

|       Dataset       | Cardinality | Dimensions |  LID  |
| :-----------------: | :---------: | :--------: | :---: |
|       Deep1M        |  1,000,000  |    256     | 37.26 |
|       Gist1M        |  1,000,000  |    960     | 70.15 |
|       Sift10M       | 10,000,000  |    128     | 22.05 |
| Microsoft SPACEV10M | 10,000,000  |    100     | 41.72 |
|   Yandex Deep10M    | 10,000,000  |     96     | 29.10 |
|    TinyImages80M    | 79,302,017  |    384     | 61.75 |
|      Sift100M       | 100,000,000 |    128     | 23.79 |
|   Yandex Deep100M   | 100,000,000 |     96     | 29.61 |

#### Query

In the original paper, we randomly select 100 data points as queries and remove them from the original datasets. Current online query timing includes query rotation, search, result writes, and state reset; evaluation and file output are excluded.

#### Format of Dataset and Query

The dataset and query are separate, headerless binary files of row-major FP32 vectors (little-endian), without IDs or per-vector dimension headers:

```
Dataset file: {The FP32 vectors of data points, arranged in turn}
Query file:   {The FP32 vectors of query points, arranged in turn}
```

#### Groundtruth

The format of groundtruth file is:

```
{The zero-based row IDs (int64 by default) of exact nearest neighbors, arranged by rank for each query point}
```

Use `--gt-width` when the stored number of neighbors per query differs from k; `--gt-id-bytes 4` reads uint32 IDs instead of the default int64.

## Parameters used in Our Paper

### Parameters shared by different datasets

|      Parameter      |            Value            |
| :-----------------: | :-------------------------: |
|       k-size        |             50              |
|   candidate-ratio   | [0.001, 0.005] (best range) |
|   collision-ratio   |  [0.03, 0.05] (best range)  |
| kmeans-num-centroid |             50              |
|  kmeans-num-iters   |              2              |

### Unique parameters for different datasets

|       Dataset       | dataset-size | data-dimensionality | subspace-dimensionality | subspace-num |
| :-----------------: | :----------: | :-----------------: | :---------------------: | :----------: |
|       Deep1M        |  1,000,000   |         256         |           32            |      8       |
|       Gist1M        |  1,000,000   |         960         |           120           |      8       |
|       Sift10M       |  10,000,000  |         128         |           16            |      8       |
| Microsoft SPACEV10M |  10,000,000  |         100         |           10            |      10      |
|   Yandex Deep10M    |  10,000,000  |         96          |           12            |      8       |
|    TinyImages80M    |  79,302,017  |         384         |           48            |      8       |
|      Sift100M       | 100,000,000  |         128         |           16            |      8       |
|   Yandex Deep100M   | 100,000,000  |         96          |           12            |      8       |

These are the original dimension-preserving splits. For `padded-hadamard`, keep the raw `data-dimensionality` and use working-dimension splits: Gist1M (1024, Ns=8, s=128), SPACEV10M and Deep10M/Deep100M (128, Ns=8, s=16), and TinyImages80M (512, Ns=8, s=64). The power-of-two datasets keep their listed splits.

## Citation

You can obtain our paper from the [link](https://dl.acm.org/doi/10.1145/3709729).

If you want to cite our work, please use this text of bibtex format.

```
@article{wei2025subspace,
  title={Subspace Collision: An Efficient and Accurate Framework for High-dimensional Approximate Nearest Neighbor Search},
  author={Wei, Jiuqi and Lee, Xiaodong and Liao, Zhenyu and Palpanas, Themis and Peng, Botao},
  journal={Proceedings of the ACM on Management of Data},
  volume={3},
  number={1},
  pages={1--29},
  year={2025},
  publisher={ACM New York, NY, USA}
}
```
## Acknowledgement

Thanks to [Dr. Zhencan Peng](https://scholar.google.com/citations?user=CtXFOGoAAAAJ&hl=en) for his work in code review and code optimization. His contribution makes the SuCo project perform better.

