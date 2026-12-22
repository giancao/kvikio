#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

rapids-logger "Generate C++ io_uring testing dependencies"
rapids-dependency-file-generator \
  --output conda \
  --file-key test_cpp_io_uring \
  --matrix "cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch)" \
  | tee env.yaml

rapids-mamba-retry env create --yes -f env.yaml -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

rapids-print-env

if command -v rapids-configure-sccache >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source rapids-configure-sccache
fi

# Share CPM downloads (stdexec, gtest) across the builds below so stdexec is downloaded only once.
export CPM_SOURCE_CACHE="${PWD}/cpp/.cpm-cache"

run_gpu_tests=0
if [[ "${KVIKIO_RUN_GPU_TESTS:-0}" == "1" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "ERROR: KVIKIO_RUN_GPU_TESTS=1 was requested, but no CUDA GPU is available (nvidia-smi -L failed)." >&2
    exit 1
  fi
  run_gpu_tests=1
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  run_gpu_tests=1
fi

gpu_count=0
if [[ "${run_gpu_tests}" == "1" ]]; then
  gpu_count=$(nvidia-smi -L | grep -c '^GPU ')
  rapids-logger "Check GPU usage (${gpu_count} GPU(s) detected)"
  nvidia-smi
fi

assert_no_gpu_skips() {
  local log_file="$1"
  local build_label="$2"
  if grep -Eq 'Running 0 tests|no CUDA GPU available|io_uring_setup is not allowed here|io_uring unavailable|allocation counting requires' "${log_file}"; then
    echo "ERROR: experimental_io_gpu tests (${build_label}) ran 0 tests or had forbidden skips." >&2
    exit 1
  fi
  if [[ "${gpu_count}" -ge 2 ]]; then
    if grep -Fq '[  SKIPPED ]' "${log_file}"; then
      echo "ERROR: experimental_io_gpu tests (${build_label}) had unexpected skips on ${gpu_count} GPUs." >&2
      exit 1
    fi
  else
    local unexpected_skips
    unexpected_skips=$(
      grep -F '[  SKIPPED ]' "${log_file}" \
        | grep -Ev '\[  SKIPPED \] [0-9]+ tests?, listed below:' \
        | grep -Ev '\[  SKIPPED \] IoContextGpuTest\.multi_gpu_grouping_auto_routing_and_cross_device_checks([[:space:]]|$)' \
        || true
    )
    if [[ -n "${unexpected_skips}" ]]; then
      echo "ERROR: experimental_io_gpu tests (${build_label}) had unexpected skips (only multi-GPU test may skip on <2 GPUs):" >&2
      printf '%s\n' "${unexpected_skips}" >&2
      exit 1
    fi
  fi
}

run_filtered_gpu_gtest() {
  local binary="$1"
  local filter="$2"
  local log_file="$3"
  local sub_log
  sub_log=$(mktemp)
  "${binary}" --gtest_filter="${filter}" | tee "${sub_log}"
  cat "${sub_log}" >> "${log_file}"
  if ! grep -Eq '\[==========\] Running [1-9][0-9]* tests? from [1-9][0-9]* test suite' "${sub_log}"; then
    echo "ERROR: ${binary} --gtest_filter='${filter}' executed 0 tests." >&2
    rm -f "${sub_log}"
    exit 1
  fi
  rm -f "${sub_log}"
}

rapids-logger "Build KvikIO (Release) with io_uring and remote support"
cmake -S cpp -B cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_IO_URING_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=ON \
  -DKvikIO_BUILD_EXAMPLES=ON \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

cmake --build cpp/build \
  --target generate_ctest_json kvikio_experimental_tests

if [[ -x cpp/build/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE ]]; then
  rapids-logger "Run experimental IoContext example"
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    cpp/build/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE
fi

rapids-logger "Run io_uring C++ tests (Release)"
ctest_log=$(mktemp)
gpu_ctest_log=$(mktemp)
install_prefix=$(mktemp -d)
consumer_dir=$(mktemp -d)
trap 'rm -rf "${ctest_log}" "${gpu_ctest_log}" "${install_prefix}" "${consumer_dir}"' EXIT
LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    | tee "${ctest_log}"

if grep -Fq "io_uring_setup is not allowed here" "${ctest_log}"; then
  echo "ERROR: io_uring tests were skipped because io_uring_setup is not allowed in this container." >&2
  exit 1
fi

if [[ "${run_gpu_tests}" == "1" ]]; then
  rapids-logger "Run io_uring GPU C++ tests (Release)"
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    ctest --test-dir cpp/build \
      --no-tests=error \
      --output-on-failure \
      --verbose \
      -L '^experimental_io_gpu$' \
      | tee "${gpu_ctest_log}"
  assert_no_gpu_skips "${gpu_ctest_log}" "Release"
fi

rapids-logger "Verify cmake --install and external find_package(kvikio) Debug-vs-Release consumer"
cmake --install cpp/build --prefix "${install_prefix}"
cat > "${consumer_dir}/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.26)
project(kvikio_exp_consumer LANGUAGES CXX)
find_package(kvikio REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE kvikio::kvikio)
EOF
if [[ -x cpp/build/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE ]]; then
  cat > "${consumer_dir}/main.cpp" <<'EOF'
#include <unistd.h>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <stdexec/execution.hpp>
#include <kvikio/experimental/io_context.hpp>
int main() {
  auto const path = std::filesystem::temp_directory_path() /
                    ("kvikio_exp_install_smoke_" + std::to_string(static_cast<long>(::getpid())) +
                     ".bin");
  std::string const payload = "kvikio-experimental-abi-check";
  {
    std::ofstream out(path, std::ios::binary);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }
  kvikio::experimental::IoContext ctx;
  auto obj = ctx.open(path.string());
  std::vector<char> buf(payload.size(), '\0');
  auto res = stdexec::sync_wait(ctx.read(obj, {{0, buf.size()}, buf.data()}));
  assert(res.has_value() && std::get<0>(*res) == payload.size());
  assert(std::string(buf.data(), buf.size()) == payload);
  auto done = stdexec::sync_wait(ctx.close());
  std::filesystem::remove(path);
  return done.has_value() ? 0 : 1;
}
EOF
else
  cat > "${consumer_dir}/main.cpp" <<'EOF'
#include <cassert>
#include <stdexec/execution.hpp>
#include <kvikio/version_config.hpp>
#ifndef KVIKIO_EXPERIMENTAL_IO_FOUND
#error "KVIKIO_EXPERIMENTAL_IO_FOUND must be defined"
#endif
#ifndef KVIKIO_IO_URING_FOUND
#error "KVIKIO_IO_URING_FOUND must be defined"
#endif
int main() {
  auto res = stdexec::sync_wait(stdexec::just(42));
  assert(res.has_value() && std::get<0>(*res) == 42);
  return 0;
}
EOF
fi
cmake -S "${consumer_dir}" -B "${consumer_dir}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_PREFIX_PATH="${install_prefix};${CONDA_PREFIX}"
cmake --build "${consumer_dir}/build"
LD_LIBRARY_PATH="${install_prefix}/lib:${install_prefix}/lib64:${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${consumer_dir}/build/consumer"

rapids-logger "Build and run io_uring C++ tests (Debug, logging compiled out)"
cmake -S cpp -B cpp/build-debug -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DKVIKIO_LOGGING_LEVEL=OFF \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_IO_URING_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

# IO_ALLOC_TEST and IoGpuAllocTest require an optimized build without sanitizer allocator
# interceptors; IoGpuAllocLifetimeTest does not depend on the alloc hook and runs in Debug/ASan too.
cmake --build cpp/build-debug \
  --target generate_ctest_json kvikio_experimental_asan_tests

LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-debug \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    -E '^IO_ALLOC_TEST$'

if [[ "${run_gpu_tests}" == "1" ]]; then
  rapids-logger "Run io_uring GPU C++ tests (Debug)"
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    ctest --test-dir cpp/build-debug \
      --no-tests=error \
      --output-on-failure \
      --verbose \
      -L '^experimental_io_gpu$' \
      -E '^IO_GPU_ALLOC_TEST$' \
      | tee "${gpu_ctest_log}"
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    run_filtered_gpu_gtest \
      cpp/build-debug/gtests/IO_GPU_ALLOC_TEST \
      'IoGpuAllocLifetimeTest.*' \
      "${gpu_ctest_log}"
  assert_no_gpu_skips "${gpu_ctest_log}" "Debug"
fi

# GCC emits false-positive -Wmaybe-uninitialized in libstdc++ <regex> under -O2 -fsanitize=address;
# Release, Debug, and exp-only builds already enforce -DKvikIO_WARNINGS_AS_ERRORS=ON.
rapids-logger "Build and run io_uring C++ tests under ASan + UBSan"
cmake -S cpp -B cpp/build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DKvikIO_WARNINGS_AS_ERRORS=OFF \
  -DKvikIO_IO_URING_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

cmake --build cpp/build-asan \
  --target generate_ctest_json kvikio_experimental_asan_tests

ASAN_OPTIONS=detect_leaks=0 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-asan \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    -E '^IO_ALLOC_TEST$'

if [[ "${run_gpu_tests}" == "1" ]]; then
  rapids-logger "Run io_uring GPU C++ tests under ASan + UBSan"
  # CUDA maps pages near the ASan shadow gap; restrict protect_shadow_gap=0 to GPU suites
  # so CPU ASan suites retain full shadow-gap protection.
  ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    ctest --test-dir cpp/build-asan \
      --no-tests=error \
      --output-on-failure \
      --verbose \
      -L '^experimental_io_gpu$' \
      -E '^IO_GPU_ALLOC_TEST$' \
      | tee "${gpu_ctest_log}"
  ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    run_filtered_gpu_gtest \
      cpp/build-asan/gtests/IO_GPU_ALLOC_TEST \
      'IoGpuAllocLifetimeTest.*' \
      "${gpu_ctest_log}"
  assert_no_gpu_skips "${gpu_ctest_log}" "ASan"
fi

# Keep this build last. Remove only liburing from the disposable CI environment without
# re-solving the other dependencies or relying on cached channel metadata.
rapids-logger "Remove liburing and check that the toolchain can no longer find it"
# conda remove reactivates the environment. CUDA activation hooks can read unset variables.
set +u
conda remove --yes --offline --force-remove liburing
set -u
if pkg-config --exists liburing ||
  "${CXX}" -E -x c++ -include liburing.h /dev/null &>/dev/null ||
  "${CXX}" -x c++ - -luring -o /dev/null <<< 'int main() {}' 2>/dev/null; then
  echo "ERROR: liburing is still available to the experimental-only build." >&2
  exit 1
fi

rapids-logger "Build and test experimental API without io_uring support"
cmake -S cpp -B cpp/build-exp-only -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_EXPERIMENTAL_IO=ON \
  -DKvikIO_IO_URING_SUPPORT=OFF \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=ON \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

cmake --build cpp/build-exp-only \
  --target generate_ctest_json kvikio_experimental_exp_only_tests

if [[ -x cpp/build-exp-only/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE ]]; then
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    cpp/build-exp-only/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE
fi

LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-exp-only \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$'

if command -v sccache >/dev/null 2>&1; then
  sccache --show-adv-stats || true
  sccache --stop-server >/dev/null 2>&1 || true
fi
