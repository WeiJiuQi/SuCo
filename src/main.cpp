#include "index.h"
#include "query.h"
#include "preprocess.h"
#include "evaluate.h"
#include "srht.h"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <algorithm>
#include <climits>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <malloc.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/sysinfo.h>
#include <sched.h>

namespace fs = std::filesystem;
using Tree = boost::property_tree::ptree;
using Clock = std::chrono::steady_clock;

namespace {
// Read configured logical CPUs at startup; this is a thread-budget heuristic,
// not a physical-core topology query. Explicit CLI thread counts take priority.
int default_build_thread_count(int configured_logical_cpus) {
    return std::max(1, configured_logical_cpus / 2);
}

struct Options {
    std::map<std::string, std::string> values;
    std::set<std::string> flags;
    bool has(const std::string& name) const { return values.count(name) || flags.count(name); }
    std::string text(const std::string& name, const std::string& fallback = "") const {
        auto it = values.find(name);
        return it == values.end() ? fallback : it->second;
    }
    long integer(const std::string& name, long fallback) const {
        if (!has(name)) return fallback;
        size_t used = 0;
        long result = std::stol(text(name), &used);
        if (used != text(name).size()) throw std::invalid_argument("Invalid integer: --" + name);
        return result;
    }
    int bounded_int(const std::string& name, int fallback, int minimum = INT_MIN,
                    int maximum = INT_MAX) const {
        const long value = integer(name, fallback);
        if (value < minimum || value > maximum)
            throw std::invalid_argument("--" + name + " is outside its supported integer range");
        return static_cast<int>(value);
    }
};

Options parse(int argc, char** argv) {
    // Retain allow-unverified-index as a no-op for existing command lines.
    const std::set<std::string> flags = {"parallel-query", "load-index", "help", "allow-unverified-index"};
    const std::set<std::string> valued = {
        "dataset-path", "query-path", "groundtruth-path", "index-path", "dataset-size",
        "query-size", "k-size", "data-dimensionality", "subspace-dimensionality", "subspace-num",
        "candidate-ratio", "collision-ratio", "kmeans-num-centroid", "kmeans-num-iters",
        "rotation-mode", "rotation-seed", "clustering-seed", "gt-width", "gt-id-bytes",
        "build-threads", "transform-threads", "layout-threads", "load-cpu", "vector-memory-policy", "query-threads", "query-cpu", "base-id", "id-map-id",
        "output-prefix", "run-id", "beta-sweep", "alpha-sweep", "warmup", "repeats",
        "source-commit", "source-diff-id", "query-manifest", "groundtruth-id", "comparison-type"
    };
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        if (argument.rfind("--", 0)) throw std::invalid_argument("Expected --option: " + argument);
        argument.erase(0, 2);
        const auto split = argument.find('=');
        const std::string name = argument.substr(0, split);
        if (options.has(name)) throw std::invalid_argument("Repeated option --" + name);
        if (flags.count(name) && split == std::string::npos) options.flags.insert(name);
        else if (valued.count(name)) {
            if (split != std::string::npos) options.values[name] = argument.substr(split + 1);
            else if (++i < argc) options.values[name] = argv[i];
            else throw std::invalid_argument("Missing value --" + name);
        } else throw std::invalid_argument("Unknown option --" + name);
    }
    return options;
}

double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
size_t peak_rss() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("Cannot read peak RSS");
    return size_t(usage.ru_maxrss) * 1024;
}
int64_t anonymous_huge_pages() {
    std::ifstream input("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("AnonHugePages:", 0) != 0) continue;
        uint64_t kib = 0;
        std::istringstream value(line.substr(14));
        if (value >> kib) return static_cast<int64_t>(kib * 1024);
    }
    return -1;
}
std::string affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set)) throw std::runtime_error("Cannot read CPU affinity");
    std::ostringstream result;
    for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &set)) {
        if (result.tellp() > 0) result << ',';
        result << i;
    }
    return result.str();
}
void pin_query(int cpu) {
    if (cpu < 0) return;
    if (cpu >= CPU_SETSIZE) throw std::invalid_argument("query-cpu exceeds CPU_SETSIZE");
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) throw std::runtime_error("Cannot read CPU affinity");
    if (!CPU_ISSET(cpu, &allowed)) throw std::invalid_argument("query-cpu outside initial CPU affinity");
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    if (sched_setaffinity(0, sizeof(one), &one)) throw std::runtime_error("Cannot set query CPU affinity");
}
class ScopedLoadAffinity {
public:
    explicit ScopedLoadAffinity(int cpu) : changed_(cpu >= 0) {
        if (!changed_) return;
        CPU_ZERO(&original_);
        if (sched_getaffinity(0, sizeof(original_), &original_))
            throw std::runtime_error("Cannot read load CPU affinity");
        pin_query(cpu);
    }
    void restore() {
        if (changed_ && sched_setaffinity(0, sizeof(original_), &original_))
            throw std::runtime_error("Cannot restore construction CPU affinity");
        changed_ = false;
    }
    ~ScopedLoadAffinity() { if (changed_) sched_setaffinity(0, sizeof(original_), &original_); }
private:
    cpu_set_t original_{};
    bool changed_;
};

void check_artifact_paths(const std::vector<std::pair<std::string, std::string>>& inputs,
                          const std::vector<std::pair<std::string, std::string>>& outputs) {
    auto same = [](const std::string& a, const std::string& b) {
        if (fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b))) return true;
        return fs::exists(a) && fs::exists(b) && fs::equivalent(a, b);
    };
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (const auto& input : inputs)
            if (same(outputs[i].second, input.second))
                throw std::invalid_argument("Artifact path collision: " + outputs[i].first + " and " + input.first);
        for (size_t j = 0; j < i; ++j)
            if (same(outputs[i].second, outputs[j].second))
                throw std::invalid_argument("Artifact path collision: " + outputs[i].first + " and " + outputs[j].first);
    }
}
std::string file_identity(const std::string& path) {
    return fs::canonical(path).string() + ":" + std::to_string(fs::file_size(path)) + ":" +
           std::to_string(fs::last_write_time(path).time_since_epoch().count());
}
void write_json(const std::string& path, const Tree& tree) {
    const std::string temporary = path + ".tmp." + std::to_string(getpid());
    try {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(temporary);
        boost::property_tree::write_json(out, tree);
        out.close();
        fs::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}
void check_metadata(const Tree& saved, const Tree& requested, const std::string& field) {
    if (saved.get<std::string>(field) != requested.get<std::string>(field))
        throw std::invalid_argument("Index metadata mismatch for " + field + ": saved=" +
            saved.get<std::string>(field) + ", requested=" + requested.get<std::string>(field));
}
std::vector<double> ratios(const std::string& text, const std::string& name) {
    if (text.empty() || text.back() == ',') throw std::invalid_argument("Empty entry in " + name);
    std::vector<double> result;
    std::stringstream input(text);
    std::string token;
    while (std::getline(input, token, ',')) {
        size_t used = 0;
        double value = std::stod(token, &used);
        if (used != token.size() || !std::isfinite(value) || value <= 0 || value > 1)
            throw std::invalid_argument(name + " must contain numbers in (0,1]");
        if (std::find(result.begin(), result.end(), value) != result.end())
            throw std::invalid_argument("Duplicate value in " + name);
        result.push_back(value);
    }
    if (result.empty()) throw std::invalid_argument("Empty " + name);
    return result;
}
double percentile(std::vector<double> values, double p) {
    std::sort(values.begin(), values.end());
    const double position = p * (values.size() - 1);
    const size_t left = static_cast<size_t>(position);
    const size_t right = std::min(left + 1, values.size() - 1);
    return values[left] + (position - left) * (values[right] - values[left]);
}
struct GroundTruthOwner {
    long** rows = nullptr;
    int count = 0;
    ~GroundTruthOwner() {
        if (rows) for (int i = 0; i < count; ++i) delete[] rows[i];
        delete[] rows;
    }
};
}

int main(int argc, char** argv) try {
    Options options = parse(argc, argv);
    const int configured_logical_cpus = get_nprocs_conf();
    const int default_build_threads = default_build_thread_count(configured_logical_cpus);
    if (options.has("help")) {
        std::cout << "SuCo --dataset-path BASE.f32 --query-path QUERY.f32 --groundtruth-path GT.i64\n"
          " --dataset-size N --query-size Q --data-dimensionality D --subspace-num NS\n"
          " --rotation-mode structured-permuted|padded-hadamard|none --rotation-seed 42\n"
          " --index-path UNIQUE.index [--load-index] --gt-width 100 --k-size 50\n"
          " --output-prefix RUN --alpha-sweep 0.05 --beta-sweep 0.001,0.003,0.005\n"
          " --warmup 100 --repeats 3 [--build-threads N] --query-threads 1\n"
          "Query timing includes the raw query transform, retrieval, result writes and state reset.\n"
          "Default build threads: max(1, configured logical CPUs / 2) = " << default_build_threads << " on this machine.\n"
          "Default transform threads: structured-permuted and padded-hadamard use max(1, build-threads / 2); "
          "none follows build-threads. Integer division rounds down.\n"
          "Supply --transform-threads to override the rotation thread count.\n"
          "Layout threads default to build-threads; override with --layout-threads.\n"
          "Loading first touches vector pages on query-cpu for single-thread queries; --load-cpu -1 disables this.\n"
          "Vector memory policy: --vector-memory-policy cacheline|page|page-thp (default page-thp).\n"
          "Indexes are checked for file length and valid values; no content checksum is computed.\n"
          "Bare unrotated caches require explicit --rotation-mode none.\n"
          "To relocate a dataset, explicitly supply the matching --base-id when loading its cache.\n"
          "dataset-size is the exact indexed prefix count. GT IDs default to raw int64.\n";
        return 0;
    }
    std::string dataset_path = options.text("dataset-path");
    std::string query_path = options.text("query-path");
    std::string gt_path = options.text("groundtruth-path");
    std::string index_path = options.text("index-path");
    if (dataset_path.empty() || query_path.empty() || gt_path.empty() || index_path.empty())
        throw std::invalid_argument("dataset-path, query-path, groundtruth-path and index-path are required");
    const bool loading = options.has("load-index");
    // Remember caller intent before restoring defaults from the cache. An
    // inherited ID must never authorize loading a different dataset source.
    const bool explicit_base_id = options.has("base-id");
    const bool explicit_rotation_mode = options.has("rotation-mode");
    Tree saved;
    std::string metadata_path = index_path + ".meta.json";
    const bool metadata_available = loading && fs::exists(metadata_path);
    int index_format_version = loading && !metadata_available ? 0 : 1;
    if (metadata_available) {
        boost::property_tree::read_json(metadata_path, saved);
        index_format_version = saved.get<int>("index_format_version");
        if (index_format_version != 1 && index_format_version != 2)
            throw std::runtime_error("Unsupported index format version");
        // Both historical metadata versions describe the same payload layout.
        // Optional content digests in old metadata are no longer used.
        for (auto names : {std::pair<const char*, const char*>("rotation-mode", "mode"),
            {"rotation-seed", "transform_seed"}, {"data-dimensionality", "input_dim"},
            {"dataset-size", "n"}, {"subspace-num", "Ns"}, {"subspace-dimensionality", "s"},
            {"clustering-seed", "clustering_seed"}, {"kmeans-num-centroid", "kmeans_centroids"},
            {"kmeans-num-iters", "kmeans_iterations"}, {"base-id", "base_id"}, {"id-map-id", "id_map_id"}})
            if (!options.has(names.first)) options.values[names.first] = saved.get<std::string>(names.second);
    }
    const std::string mode = options.text("rotation-mode", "none");
    if (mode != "none" && mode != "structured-permuted" && mode != "padded-hadamard")
        throw std::invalid_argument("Unknown rotation mode: " + mode);
    if (loading && !metadata_available &&
        (!explicit_rotation_mode || mode != "none"))
        throw std::invalid_argument("Index metadata is required unless loading an unrotated cache with explicit --rotation-mode none.");
    const long n = options.integer("dataset-size", 1000000);
    const int nq = options.bounded_int("query-size", 100), k = options.bounded_int("k-size", 50);
    const int d = options.bounded_int("data-dimensionality", 128), ns = options.bounded_int("subspace-num", 8);
    const int gt_width = options.bounded_int("gt-width", k), gt_bytes = options.bounded_int("gt-id-bytes", 8);
    const int centers = options.bounded_int("kmeans-num-centroid", 50), iterations = options.bounded_int("kmeans-num-iters", 2);
    const long seed_value = options.integer("rotation-seed", 42), clustering_seed = options.integer("clustering-seed", 12345);
    const long requested_build_threads = options.integer("build-threads", default_build_threads);
    if (requested_build_threads <= 0 || requested_build_threads > INT_MAX)
        throw std::invalid_argument("Invalid build/transform thread count: --build-threads must be within [1, INT_MAX]");
    const int build_threads = static_cast<int>(requested_build_threads);
    const bool half_build_rotation = mode == "structured-permuted" || mode == "padded-hadamard";
    const int default_transform_threads = half_build_rotation ? std::max(1, build_threads / 2) : build_threads;
    const long requested_transform_threads = options.integer("transform-threads", default_transform_threads);
    if (requested_transform_threads <= 0 || requested_transform_threads > INT_MAX)
        throw std::invalid_argument("Invalid build/transform thread count: --transform-threads must be within [1, INT_MAX]");
    const int transform_threads = static_cast<int>(requested_transform_threads);
    const int query_threads = options.bounded_int("query-threads", options.has("parallel-query") ? default_build_threads : 1);
    const int layout_threads = options.bounded_int("layout-threads", build_threads, 1);
    const int query_cpu = options.bounded_int("query-cpu", -1, -1, CPU_SETSIZE - 1);
    const int load_cpu = options.bounded_int("load-cpu", query_threads == 1 ? query_cpu : -1, -1, CPU_SETSIZE - 1);
    const auto vector_memory_policy = options.text("vector-memory-policy", "page-thp");
    if (vector_memory_policy != "cacheline" && vector_memory_policy != "page" && vector_memory_policy != "page-thp")
        throw std::invalid_argument("Invalid --vector-memory-policy (use cacheline, page or page-thp)");
    const int warmup = options.bounded_int("warmup", 100), repeats = options.bounded_int("repeats", 3);
    if (n <= 0 || n > INT_MAX || nq <= 0 || d <= 0 || ns <= 0 || k <= 0 || k > n || gt_width < k ||
        centers <= 0 || centers > n || iterations <= 0 || build_threads <= 0 || transform_threads <= 0 ||
        query_threads <= 0 || repeats <= 0 || warmup < 0 || seed_value < 0 || seed_value > UINT_MAX || clustering_seed < 0)
        throw std::invalid_argument("Invalid n/d/Ns/k/GT width/centroid budget/threads/seeds. n=" + std::to_string(n) + ", d=" + std::to_string(d));
    const auto alphas = ratios(options.text("alpha-sweep", options.text("collision-ratio", "0.1")), "alpha");
    const auto betas = ratios(options.text("beta-sweep", options.text("candidate-ratio", "0.05")), "beta");
    for (double alpha : alphas) if (static_cast<long>(alpha*n) < 1) throw std::invalid_argument("alpha*n must be >=1");
    for (double beta : betas) if (static_cast<long>(beta*n) < k) throw std::invalid_argument("beta*n must be >=k");
    const std::string prefix = options.text("output-prefix");
    const std::string run_id = options.text("run-id", "suco");
    if (run_id.empty() || run_id.find_first_of(",\n\r\"") != std::string::npos)
        throw std::invalid_argument("run-id must be a nonempty plain CSV identifier");
    if (query_threads != 1 && (!prefix.empty() || alphas.size() != 1 || betas.size() != 1))
        throw std::invalid_argument("Formal CSV sweep requires --query-threads 1; parallel-query supports the compatibility run.");
    std::vector<std::pair<std::string, std::string>> artifacts = {
        {"index", index_path}, {"index metadata", metadata_path}, {"rotation state", index_path + ".rotation"},
        {"temporary index", index_path + ".tmp." + std::to_string(getpid())},
        {"temporary metadata", metadata_path + ".tmp." + std::to_string(getpid())}};
    if (!prefix.empty()) {
        for (const std::string extension : {".construction.json", ".runs.csv", ".per_query.csv", ".ids"})
            artifacts.emplace_back("result " + extension, prefix + extension);
        artifacts.emplace_back("temporary construction result", prefix + ".construction.json.tmp." + std::to_string(getpid()));
    }
    check_artifact_paths({{"dataset", dataset_path}, {"queries", query_path}, {"groundtruth", gt_path}}, artifacts);
    if (!prefix.empty()) {
        if (!fs::path(prefix).parent_path().empty()) fs::create_directories(fs::path(prefix).parent_path());
        for (const std::string extension : {".construction.json", ".runs.csv", ".per_query.csv", ".ids"})
            if (fs::exists(prefix + extension)) throw std::runtime_error("Output already exists: " + prefix + extension);
    }
    if (!loading) {
        for (const std::string extension : {"", ".meta.json", ".rotation"})
            if (fs::exists(index_path + extension)) throw std::runtime_error("Refusing to overwrite existing index: " + index_path + extension);
        if (!fs::path(index_path).parent_path().empty()) fs::create_directories(fs::path(index_path).parent_path());
    }
    omp_set_dynamic(0);
    omp_set_num_threads(build_threads);
    auto start = Clock::now();
    SRHTContext rotation;
    if (metadata_available) rotation = load_rotation_state(index_path + ".rotation");
    else init_rotation(rotation, mode, d, static_cast<unsigned>(seed_value));
    const double init_s = elapsed(start);
    const int work_dim = rotation.work_dim;
    const int s = options.bounded_int("subspace-dimensionality", work_dim / ns);
    if (s <= 0 || s % 2 || int64_t(ns) * s != work_dim)
        throw std::invalid_argument("Invalid IMI split: input_dim=" + std::to_string(d) +
            ", work_dim=" + std::to_string(work_dim) + ", Ns=" + std::to_string(ns) + ", s=" + std::to_string(s) +
            ". Require Ns*s=work_dim and even s.");
    Tree metadata;
    metadata.put("index_format_version", index_format_version);
    metadata.put("transform_version", rotation.transform_version);
    metadata.put("mode", mode); metadata.put("input_dim", d); metadata.put("work_dim", work_dim);
    metadata.put("n", n); metadata.put("Ns", ns); metadata.put("s", s);
    metadata.put("transform_seed", seed_value); metadata.put("permutation_seed", rotation.permutation_seed);
    metadata.put("state_fingerprint", rotation_fingerprint(rotation));
    metadata.put("clustering_seed", clustering_seed); metadata.put("kmeans_centroids", centers); metadata.put("kmeans_iterations", iterations);
    const std::string dataset_source = file_identity(dataset_path);
    const std::string base_id = options.text("base-id", dataset_source + ":prefix=" + std::to_string(n));
    if (base_id.empty() || options.text("id-map-id", "identity-prefix").empty())
        throw std::invalid_argument("base-id and id-map-id must be nonempty");
    metadata.put("dataset_source", dataset_source);
    metadata.put("base_id", base_id);
    metadata.put("id_map_id", options.text("id-map-id", "identity-prefix"));
    bool source_changed = false;
    if (metadata_available) {
        for (const std::string field : {"mode", "input_dim", "work_dim", "n", "Ns", "s", "transform_seed", "permutation_seed",
            "state_fingerprint", "transform_version", "clustering_seed", "kmeans_centroids", "kmeans_iterations", "base_id", "id_map_id"})
            check_metadata(saved, metadata, field);
        source_changed = saved.get<std::string>("dataset_source") != dataset_source;
        if (source_changed && !explicit_base_id)
            throw std::invalid_argument("Index metadata mismatch for dataset_source. To relocate the same dataset, explicitly supply its matching --base-id; vector contents and ID order must be unchanged.");
        if (rotation.mode != mode || rotation.input_dim != d || rotation.seed != static_cast<unsigned>(seed_value))
            throw std::invalid_argument("Restored transform differs from requested mode/dimension/seed");
    }
    if (loading && !metadata_available)
        std::cout << "Loading explicit " << mode << " cache without source metadata.\n";
    if (source_changed)
        std::cout << "Dataset source changed; using the explicitly supplied matching base-id.\n";
    Tree report = metadata;
    report.put("dataset_identity_check", loading && !metadata_available ? "unavailable-bare-cache" :
        (source_changed ? "explicit-base-id" : "source-metadata"));
    if (metadata_available) report.put("cache_dataset_source", saved.get<std::string>("dataset_source"));
    report.put("index_integrity", "structural-checks-only");
    report.put("run_id", run_id); report.put("index_path", fs::absolute(index_path).string());
    report.put("source_commit", options.text("source-commit")); report.put("source_diff_id", options.text("source-diff-id"));
    report.put("query_manifest", options.text("query-manifest")); report.put("groundtruth_id", options.text("groundtruth-id"));
    report.put("comparison_type", options.text("comparison-type"));
    report.put("query_count", nq); report.put("gt_width", gt_width); report.put("gt_id_bytes", gt_bytes); report.put("k", k);
    report.put("build_threads", build_threads); report.put("transform_threads", transform_threads); report.put("query_threads", query_threads);
    report.put("configured_logical_cpus", configured_logical_cpus);
    report.put("build_thread_source", options.has("build-threads") ? "explicit" : "configured-logical-cpus/2");
    report.put("transform_thread_source", options.has("transform-threads") ? "explicit" :
        (half_build_rotation ? "build-threads/2" : "build-threads"));
    report.put("layout_threads", layout_threads);
    report.put("load_cpu", load_cpu);
    report.put("data_page_placement", load_cpu >= 0 ? "first-touch-on-load-cpu" : "inherited-affinity");
    report.put("build_cpu_affinity", affinity()); report.put("build_performed", !loading);
    report.put("aggregation_backend", query_threads == 1 ? "layered-bitmap" : "counter-histogram");
    report.put("transform_init_s", init_s);
    // The transform reads a complete row into worker-private scratch before
    // writing it back. Reserve expansion space once, while loading the row.
    const int row_capacity = std::max(d, work_dim);
    const int query_row_capacity = query_threads == 1 ? d : row_capacity;
    report.put("transform_memory_policy", "reserved-inplace-v1");
    report.put("transform_scratch_policy", "thread-private-gap64-v1");
    report.put("vector_row_capacity", row_capacity);
    report.put("allocated_vector_payload_bytes", uint64_t(n) * row_capacity * sizeof(float));
    ScopedLoadAffinity load_affinity(load_cpu);
    report.put("load_cpu_affinity", affinity());
    start = Clock::now();
    auto dataset_storage = load_vector_storage(dataset_path.c_str(), n, d, row_capacity,
                                               size_t(64) * 1024 * 1024, vector_memory_policy);
    float** dataset = dataset_storage.data();
    report.put("data_read_s", elapsed(start));
    report.put("data_storage_policy", "chunked-contiguous-v1");
    report.put("vector_storage_bytes", dataset_storage.storage_bytes());
    report.put("vector_storage_blocks", dataset_storage.block_count());
    report.put("vector_row_stride", dataset_storage.row_stride());
    report.put("vector_memory_policy", dataset_storage.policy());
    report.put("vector_block_alignment_bytes", dataset_storage.alignment());
    report.put("vector_hugepage_advised_bytes", dataset_storage.advised_bytes());
    report.put("vector_hugepage_advice_failures", dataset_storage.advice_failures());
    report.put("vector_hugepage_last_errno", dataset_storage.last_errno());
    GroundTruthOwner groundtruth;
    groundtruth.count = nq;
    start = Clock::now();
    auto query_storage = load_vector_storage(query_path.c_str(), nq, d, query_row_capacity,
                                             size_t(64) * 1024 * 1024, vector_memory_policy);
    float** queries = query_storage.data();
    load_groundtruth(groundtruth.rows, gt_path.data(), nq, gt_width, gt_bytes);
    long** gt = groundtruth.rows;
    for (int q = 0; q < nq; ++q) {
        std::set<long> ids;
        for (int j = 0; j < gt_width; ++j) {
            if (gt[q][j] < 0 || gt[q][j] >= n || !ids.insert(gt[q][j]).second)
                throw std::invalid_argument("Invalid/duplicate groundtruth ID at query " + std::to_string(q));
        }
    }
    report.put("query_gt_read_s", elapsed(start));
    load_affinity.restore();
    report.put("rss_before_transform_bytes", getCurrentRSS());
    start = Clock::now();
    apply_rotation_batch(rotation, dataset, n, transform_threads, row_capacity);
    report.put("data_transform_s", elapsed(start));
    report.put("rss_after_transform_bytes", getCurrentRSS());
    report.put("data_read_and_transform_s", report.get<double>("data_read_s") + report.get<double>("data_transform_s"));
    report.put("data_transform_timing_scope", "in-place batch including validation, worker scratch allocation/release and OpenMP startup; row capacity reserved in data_read_s");
    report.put("transformed_vectors_bytes", uint64_t(n) * work_dim * sizeof(float));
    report.put("raw_vectors_retained_bytes", 0);
    report.put("vector_pointer_bytes", uint64_t(n) * sizeof(float*));
    report.put("transform_state_bytes", rotation_state_bytes(rotation));
    report.put("transform_batch_scratch_bytes", uint64_t(transform_threads) * (uint64_t(rotation.d_padded) * sizeof(float) + 64));
    const int half = s / 2;
    std::vector<int> assignments(size_t(n) * ns * 2);
    std::vector<float> centroids(size_t(centers) * work_dim);
    std::vector<std::unordered_map<std::pair<int, int>, std::vector<int>, hash_pair>> indexes;
    indexes.reserve(ns);
    if (loading) {
        start = Clock::now();
        load_indexes(index_path.data(), indexes, centroids.data(), assignments.data(), n, half, ns, centers);
        report.put("index_load_s", elapsed(start));
        // Preserve the actual first-build record; a cache load has no measured build time.
        if (metadata_available) report.add_child("first_build", saved.get_child("construction"));
    } else {
        omp_set_num_threads(build_threads);
        mlpack::math::RandomSeed(clustering_seed);
        arma::arma_rng::set_seed(clustering_seed);
        const auto timings = gen_indexes_streamed(dataset, indexes, n, centroids.data(), assignments.data(),
                                                  half, ns, centers, iterations, layout_threads);
        report.put("layout_conversion_s", timings.layout_conversion_s);
        report.put("index_build_s", timings.index_build_s);
        report.put("streamed_build_s", timings.total_streamed_s);
        report.put("preparation_overhead_s", timings.timing_residual_s);
        report.put("peak_layout_payload_bytes", timings.peak_layout_payload_bytes);
        report.put("training_layout_policy", "one-fp64-half-at-a-time-v1");
        report.put("total_prepare_s", init_s + report.get<double>("data_transform_s") + timings.total_streamed_s);
        report.put("total_prepare_including_input_s", report.get<double>("total_prepare_s") +
            report.get<double>("data_read_s") + report.get<double>("query_gt_read_s"));
        start = Clock::now();
        std::string temporary = index_path + ".tmp." + std::to_string(getpid());
        save_indexes(temporary.data(), centroids.data(), assignments.data(), n, half, ns, centers);
        fs::rename(temporary, index_path);
        save_rotation_state(rotation, index_path + ".rotation");
        report.put("index_save_s", elapsed(start));
    }
    if (loading) {
        report.put("peak_load_rss_bytes", peak_rss());
        if (metadata_available)
            report.put("peak_build_rss_bytes", saved.get<uint64_t>("construction.peak_build_rss_bytes"));
    } else report.put("peak_build_rss_bytes", peak_rss());
    assignments.clear(); assignments.shrink_to_fit();
    malloc_trim(0);
    report.put("index_file_bytes", fs::file_size(index_path));
    report.put("rotation_state_file_bytes", fs::exists(index_path + ".rotation") ? fs::file_size(index_path + ".rotation") : 0);
    report.put("serving_rss_bytes", getCurrentRSS());
    if (!loading) {
        metadata.add_child("construction", report);
        write_json(metadata_path, metadata);
    }
    pin_query(query_cpu);
    omp_set_num_threads(query_threads);
    report.put("query_cpu_affinity", affinity());
    std::cout << "mode=" << mode << ", input_dim=" << d << ", work_dim=" << work_dim << ", n=" << n
              << ", Ns=" << ns << ", s=" << s << ", state=" << rotation_fingerprint(rotation) << '\n';
    if (query_threads != 1) {
        if (!prefix.empty() || alphas.size() != 1 || betas.size() != 1)
            throw std::invalid_argument("Formal CSV sweep requires --query-threads 1; parallel-query supports the compatibility run.");
        std::vector<std::vector<int>> storage(nq, std::vector<int>(k));
        std::vector<int*> result_rows(nq);
        for (int i = 0; i < nq; ++i) result_rows[i] = storage[i].data();
        int** results = result_rows.data();
        float* centroid_pointer = centroids.data();
        long online_time = 0;
        ann_query(dataset, results, n, work_dim, nq, k, queries, indexes, centroid_pointer, ns, s, centers, half,
            int(alphas[0]*n), int(betas[0]*n), query_threads, online_time, rotation);
        std::cout << "Parallel online QPS=" << nq * 1e6 / online_time << " (query transform included)\n";
        // Distance-ratio evaluation needs queries in the index's coordinate
        // system. This separate evaluation-only batch is outside query timing.
        apply_rotation_batch(rotation, queries, nq, transform_threads, query_row_capacity);
        recall_and_ratio(dataset, queries, work_dim, results, gt, nq, k, gt_width);
    } else {
        OnlineQueryWorkspace workspace(rotation, dataset, n, indexes, centroids.data(), ns, s, centers);
        report.put("query_workspace_bytes", workspace.workspace_bytes());
        report.put("timing_instrumentation", "two steady_clock stamps; query transform, result writes, reset and top-k included");
        report.put("query_timing_scope", "online-including-query-transform");
        report.put("status", "running");
        report.put("output_schema_version", 2);
        report.put("timing_repeats", repeats);
        report.put("alpha_point_count", alphas.size());
        report.put("beta_point_count", betas.size());
        if (!prefix.empty()) write_json(prefix + ".construction.json", report);
        std::ofstream per_query, runs, result_ids;
        if (!prefix.empty()) {
            per_query.exceptions(std::ios::failbit | std::ios::badbit);
            runs.exceptions(std::ios::failbit | std::ios::badbit);
            result_ids.exceptions(std::ios::failbit | std::ios::badbit);
            per_query.open(prefix + ".per_query.csv"); runs.open(prefix + ".runs.csv"); result_ids.open(prefix + ".ids", std::ios::binary);
            if (!per_query || !runs || !result_ids) throw std::runtime_error("Cannot open result outputs");
            per_query << "run_id,alpha,beta,repeat_id,query_id,recall,online_latency_ms,requested_candidates,actual_candidates,rerank_count,visited_cells,returned_count\n";
            runs << "run_id,alpha,beta,repeat_id,recall,qps_online,latency_mean_ms,latency_p50_ms,latency_p95_ms,requested_candidates,actual_candidates_mean,actual_candidates_p95,actual_candidates_max,rerank_count_mean,query_workspace_bytes,serving_rss_bytes,status\n";
            per_query << std::setprecision(12); runs << std::setprecision(12);
        }
        std::vector<int> ids(k);
        for (double alpha : alphas) for (double beta : betas) {
            const int collision_budget = int(alpha * n), candidate_budget = int(beta * n);
            for (int i = 0; i < warmup; ++i) workspace.run(queries[i % nq], k, collision_budget, candidate_budget, ids.data());
            for (int repeat = 0; repeat < repeats; ++repeat) {
                std::vector<QueryMetrics> timings(nq);
                std::vector<int> result_storage(size_t(nq) * k);
                // Each query is measured internally from raw-input transform through reset.
                // All evaluation and output I/O happen after the complete repeat.
                for (int q = 0; q < nq; ++q)
                    timings[q] = workspace.run(queries[q], k, collision_budget, candidate_budget, result_storage.data() + size_t(q)*k);
                double online = 0, recall = 0, candidates = 0, reranks = 0;
                std::vector<double> latencies, candidate_counts;
                for (int q = 0; q < nq; ++q) {
                    const auto& t = timings[q];
                    double r = recall_at_k(result_storage.data() + size_t(q)*k, gt[q], k, gt_width);
                    online += t.online_seconds;
                    recall += r; candidates += t.actual_candidates; reranks += t.rerank_count;
                    latencies.push_back(t.online_seconds*1000); candidate_counts.push_back(t.actual_candidates);
                    if (per_query.is_open()) per_query << run_id << ',' << alpha << ',' << beta << ',' << repeat << ',' << q << ',' << r << ','
                        << t.online_seconds*1000 << ','
                        << candidate_budget << ',' << t.actual_candidates << ',' << t.rerank_count << ',' << t.visited_cells << ',' << t.returned_count << '\n';
                }
                if (repeat == 0 && result_ids.is_open()) result_ids.write(reinterpret_cast<char*>(result_storage.data()), result_storage.size()*sizeof(int));
                if (runs.is_open()) runs << run_id << ',' << alpha << ',' << beta << ',' << repeat << ',' << recall/nq << ',' << nq/online << ','
                    << online*1000/nq << ',' << percentile(latencies,.5) << ',' << percentile(latencies,.95) << ','
                    << candidate_budget << ',' << candidates/nq << ',' << percentile(candidate_counts,.95) << ',' << *std::max_element(candidate_counts.begin(),candidate_counts.end()) << ','
                    << reranks/nq << ',' << workspace.workspace_bytes() << ',' << getCurrentRSS() << ",complete\n";
                if (!prefix.empty()) {
                    per_query.flush(); runs.flush(); result_ids.flush();
                }
                std::cout << "alpha=" << alpha << ", beta=" << beta << ", repeat=" << repeat << ", recall=" << recall/nq
                    << ", qps_online=" << nq/online << ", actual_candidates=" << candidates/nq << std::endl;
            }
        }
        if (!prefix.empty()) {
            per_query.close(); runs.close(); result_ids.close();
        }
        report.put("query_workspace_bytes", workspace.workspace_bytes());
        report.put("serving_rss_bytes", getCurrentRSS());
        // Page-table diagnostics run only after every timed query, so they
        // cannot warm the new loader's page tables before a comparison.
        const auto huge_pages_after_queries = anonymous_huge_pages();
        if (huge_pages_after_queries >= 0)
            report.put("process_anon_huge_pages_after_queries_bytes", huge_pages_after_queries);
        report.put("status", "complete");
        if (!prefix.empty()) write_json(prefix + ".construction.json", report);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "SuCo error: " << error.what() << '\n';
    return 1;
}
