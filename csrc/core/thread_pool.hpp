#pragma once

#include <cstddef>
#include <functional>
#include <mutex>

namespace wxray {

// Sets current thread to Apple Silicon Performance-core interactive QoS.
void pin_current_thread_pcore_qos();

// Global hardware benchmark mutex to serialize timing-sensitive microbenchmarks.
std::mutex& hardware_benchmark_mutex();

// Runs fn(idx, worker_id) across [0, count) using num_threads P-core workers.
void parallel_for(size_t count, size_t num_threads, const std::function<void(size_t, size_t)>& fn);

size_t default_hardware_threads();

}  // namespace wxray
