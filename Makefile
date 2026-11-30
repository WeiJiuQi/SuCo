.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

CXX ?= g++
PYTHON ?= python3
CPPFLAGS ?=
CXXFLAGS ?= -O3
LDFLAGS ?=
LDLIBS ?= -larmadillo -lmlpack -lboost_serialization

# This release targets Linux/x86-64 with the SIMD features enabled below.
# Changing compiler/architecture options requires `make clean` first.
ARCH_FLAGS ?= -march=native -mavx512f
OPENMP_FLAGS ?= -fopenmp
COMMON_CXXFLAGS := -std=c++17 -fPIC
SANITIZE_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined

SOURCES := $(wildcard src/*.cpp)
HEADERS := $(wildcard src/*.h)
OBJECTS := $(patsubst src/%.cpp,build/obj/%.o,$(SOURCES))
DEPENDENCIES := $(OBJECTS:.o=.d)

CORE_TESTS := rotation_checks rotation_memory_checks vector_storage_checks index_streamed_checks distance_checks
TEST_BINARIES := $(addprefix build/tests/bin/,$(CORE_TESTS))
SANITIZE_TEST_BINARIES := $(addprefix build/tests/sanitize-bin/,$(CORE_TESTS))
TEST_OUTPUT_ROOT ?= build/tests/results

rotation_checks_SOURCES := tests/rotation_checks.cpp src/srht.cpp
rotation_memory_checks_SOURCES := tests/rotation_memory_checks.cpp src/preprocess.cpp src/srht.cpp
vector_storage_checks_SOURCES := tests/vector_storage_checks.cpp src/preprocess.cpp src/srht.cpp
vector_storage_checks_LDFLAGS := -Wl,--wrap=aligned_alloc -Wl,--wrap=free -Wl,--wrap=madvise
index_streamed_checks_SOURCES := tests/index_streamed_checks.cpp src/index.cpp src/preprocess.cpp
distance_checks_SOURCES := tests/distance_checks.cpp src/dist_calculation.cpp

.PHONY: all clean test test-sanitize

all: suco

suco: $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) $(OPENMP_FLAGS) $(LDFLAGS) -o $@ $(OBJECTS) $(LDLIBS)

build/obj/%.o: src/%.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(COMMON_CXXFLAGS) $(CXXFLAGS) $(ARCH_FLAGS) $(OPENMP_FLAGS) -MMD -MP -c $< -o $@

define core_test_rule
build/tests/bin/$(1): $$($(1)_SOURCES) $(HEADERS) Makefile
	@mkdir -p $$(@D)
	$(CXX) $(CPPFLAGS) -Isrc $(COMMON_CXXFLAGS) $(CXXFLAGS) $(ARCH_FLAGS) $(OPENMP_FLAGS) $(LDFLAGS) $$($(1)_SOURCES) -o $$@ $$($(1)_LDFLAGS) $(LDLIBS)

build/tests/sanitize-bin/$(1): $$($(1)_SOURCES) $(HEADERS) Makefile
	@mkdir -p $$(@D)
	$(CXX) $(CPPFLAGS) -Isrc $(COMMON_CXXFLAGS) $(CXXFLAGS) $(ARCH_FLAGS) $(OPENMP_FLAGS) $(SANITIZE_FLAGS) $(LDFLAGS) $$($(1)_SOURCES) -o $$@ $$($(1)_LDFLAGS) $(LDLIBS)
endef
$(foreach name,$(CORE_TESTS),$(eval $(call core_test_rule,$(name))))

test: suco $(TEST_BINARIES)
	$(PYTHON) tests/run_tests.py --binary ./suco --test-bin-dir build/tests/bin --output-root "$(TEST_OUTPUT_ROOT)"

# Sanitizers cover the five C++ components; the release CLI suite runs above.
# LeakSanitizer is disabled by default by the runner (see its --help output).
test-sanitize: $(SANITIZE_TEST_BINARIES)
	$(PYTHON) tests/run_tests.py --sanitize --test-bin-dir build/tests/sanitize-bin --output-root "$(TEST_OUTPUT_ROOT)"

clean:
	rm -f suco $(OBJECTS) $(DEPENDENCIES) $(TEST_BINARIES) $(SANITIZE_TEST_BINARIES)

-include $(DEPENDENCIES)
