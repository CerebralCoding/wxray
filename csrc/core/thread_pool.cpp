#include "core/thread_pool.hpp"

#include <atomic>
#include <exception>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

namespace wxray {

void pin_current_thread_pcore_qos() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

std::mutex& hardware_benchmark_mutex() {
    static std::mutex mu;
    return mu;
}

size_t default_hardware_threads() {
#ifdef __APPLE__
    int pcores = 0;
    size_t len = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &len, nullptr, 0) == 0 && pcores > 0) {
        return static_cast<size_t>(pcores);
    }
#endif
    unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<size_t>(hc) : 4;
}

void parallel_for(size_t count, size_t num_threads, const std::function<void(size_t, size_t)>& fn) {
    if (count == 0) return;
    if (num_threads == 0) num_threads = default_hardware_threads();
    num_threads = std::min(num_threads, count);

    if (num_threads <= 1) {
        pin_current_thread_pcore_qos();
        for (size_t i = 0; i < count; ++i) {
            fn(i, 0);
        }
        return;
    }

    std::atomic<size_t> next_idx{0};
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;

    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (size_t tid = 0; tid < num_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            pin_current_thread_pcore_qos();
            while (true) {
                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                try {
                    fn(idx, tid);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    next_idx.store(count, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }

    for (auto& t : workers) {
        t.join();
    }
    if (first_err) {
        std::rethrow_exception(first_err);
    }
}

}  // namespace wxray
