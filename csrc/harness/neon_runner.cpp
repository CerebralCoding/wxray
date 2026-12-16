#include "harness/harness.hpp"
#include "core/sha256.hpp"
#include "core/thread_pool.hpp"

#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace wxray {

namespace {

using PackFn = size_t (*)(
    const uint8_t* raw_in,
    size_t num_elems,
    uint32_t rows,
    uint32_t cols,
    const uint8_t* shared_ctx,
    size_t shared_ctx_bytes,
    uint8_t* packed_out,
    size_t packed_cap);

using UnpackFn = void (*)(
    const uint8_t* packed_in,
    size_t packed_bytes,
    const uint8_t* shared_ctx,
    uint8_t* raw_out,
    uint32_t rows,
    uint32_t cols);

// Guarded allocation where exact end of buffer abuts a PROT_NONE guard page to catch SIMD tail overruns.
struct GuardedBuffer {
    uint8_t* map_base = nullptr;
    size_t map_len = 0;
    uint8_t* user_ptr = nullptr;
    size_t user_len = 0;

    explicit GuardedBuffer(size_t len) : user_len(len) {
        size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        size_t data_pages = ((len + page - 1) / page) * page;
        if (data_pages == 0) data_pages = page;
        map_len = data_pages + page;
        void* p = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p != MAP_FAILED) {
            map_base = static_cast<uint8_t*>(p);
            ::mprotect(map_base + data_pages, page, PROT_NONE);
            // Place user buffer flush against the guard page boundary
            user_ptr = map_base + (data_pages - len);
        }
    }

    void make_readonly() {
        if (!map_base) return;
        size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        size_t data_pages = map_len - page;
        ::mprotect(map_base, data_pages, PROT_READ);
    }

    ~GuardedBuffer() {
        if (map_base && map_len > 0) {
            ::munmap(map_base, map_len);
        }
    }
};

struct ChildFailureMsg {
    int32_t failed_tensor_idx = -1;
    int64_t mismatch_idx = -1;
    uint8_t expected = 0;
    uint8_t actual = 0;
    bool is_escape = false;
    char err[256] = {0};
};

bool is_non_top4_escape(const uint8_t* raw, size_t len, const std::vector<uint8_t>& col_ctx, size_t mismatch_idx) {
    uint64_t hist[256] = {0};
    size_t csz = col_ctx.size();
    for (size_t i = 0; i < len; ++i) {
        uint8_t v = csz ? static_cast<uint8_t>(raw[i] - col_ctx[i % csz]) : raw[i];
        hist[v]++;
    }
    std::vector<std::pair<uint64_t, uint8_t>> ord;
    for (uint32_t b = 0; b < 256; ++b) {
        if (hist[b]) ord.emplace_back(hist[b], static_cast<uint8_t>(b));
    }
    std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    uint8_t target = csz ? static_cast<uint8_t>(raw[mismatch_idx] - col_ctx[mismatch_idx % csz]) : raw[mismatch_idx];
    for (size_t k = 0; k < std::min<size_t>(4, ord.size()); ++k) {
        if (ord[k].second == target) return false;
    }
    return true;
}

using CtxKey = std::tuple<int32_t, std::string, uint64_t, uint64_t>;

std::map<CtxKey, std::vector<uint8_t>> compute_layer_col_modes(const std::vector<TensorDescriptor>& tensors) {
    std::map<CtxKey, std::vector<const TensorDescriptor*>> groups;
    for (const auto& td : tensors) {
        groups[{td.layer_idx, td.role, td.rows, td.cols}].push_back(&td);
    }
    std::map<CtxKey, std::vector<uint8_t>> out;
    for (const auto& [k, grp] : groups) {
        size_t cols = std::max<size_t>(1, static_cast<size_t>(std::get<3>(k)));
        size_t blen = grp[0]->byte_length;
        cols = std::min(cols, std::max<size_t>(1, blen));
        size_t rows = blen / cols;
        std::vector<uint32_t> cnts(cols * 256, 0);
        for (const auto* tdp : grp) {
            auto v = MmapArena::instance().acquire(tdp->shard_path, tdp->byte_offset, tdp->byte_length, true);
            for (size_t r = 0; r < rows; ++r) {
                const uint8_t* rp = v.data() + r * cols;
                for (size_t c = 0; c < cols; ++c) cnts[c * 256 + rp[c]]++;
            }
        }
        std::vector<uint8_t> cm(cols, 0);
        for (size_t c = 0; c < cols; ++c) {
            uint32_t bc = cnts[c * 256];
            uint8_t bv = 0;
            for (uint32_t v = 1; v < 256; ++v) {
                if (cnts[c * 256 + v] > bc) {
                    bc = cnts[c * 256 + v];
                    bv = static_cast<uint8_t>(v);
                }
            }
            cm[c] = bv;
        }
        out[k] = std::move(cm);
    }
    return out;
}

}  // namespace

KernelEvalResult evaluate_neon_dylib(
    const std::string& dylib_path,
    const std::vector<TensorDescriptor>& tensors,
    bool use_shared_col_mode,
    bool run_benchmark,
    bool fork_isolate_parity) {
    KernelEvalResult res{};
    if (tensors.empty()) {
        res.error_message = "No tensors supplied for NEON evaluation";
        return res;
    }

    auto col_modes = use_shared_col_mode ? compute_layer_col_modes(tensors) : std::map<CtxKey, std::vector<uint8_t>>{};

    // Step 1: Optional fork-isolated guarded parity check to catch SIGSEGV / buffer overruns safely
    if (fork_isolate_parity) {
        int pipefd[2];
        if (::pipe(pipefd) == 0) {
            pid_t pid = ::fork();
            if (pid == 0) {
                ::signal(SIGSEGV, SIG_DFL);
                ::signal(SIGBUS, SIG_DFL);
                ::signal(SIGABRT, SIG_DFL);
                ::signal(SIGILL, SIG_DFL);
                ::close(pipefd[0]);
                ChildFailureMsg msg{};
                void* handle = ::dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!handle) {
                    std::snprintf(msg.err, sizeof(msg.err), "dlopen failed: %s", ::dlerror());
                    (void)::write(pipefd[1], &msg, sizeof(msg));
                    ::close(pipefd[1]);
                    _exit(2);
                }
                auto pack_fn = reinterpret_cast<PackFn>(::dlsym(handle, "wxray_pack_expert"));
                auto unpack_fn = reinterpret_cast<UnpackFn>(::dlsym(handle, "wxray_unpack_expert_neon"));
                if (!pack_fn || !unpack_fn) {
                    std::snprintf(msg.err, sizeof(msg.err),
                                  "Missing symbol wxray_pack_expert or wxray_unpack_expert_neon");
                    (void)::write(pipefd[1], &msg, sizeof(msg));
                    ::close(pipefd[1]);
                    _exit(2);
                }

                size_t check_n = std::min<size_t>(tensors.size(), 32);
                for (size_t i = 0; i < check_n; ++i) {
                    const auto& td = tensors[i];
                    auto vw = MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length, true);
                    size_t blen = vw.size();
                    uint32_t cols = static_cast<uint32_t>(std::max<uint64_t>(1, td.cols));
                    uint32_t rows = static_cast<uint32_t>(blen / cols);

                    const std::vector<uint8_t>* ctx_p = nullptr;
                    auto it = col_modes.find({td.layer_idx, td.role, td.rows, td.cols});
                    if (it != col_modes.end()) ctx_p = &it->second;

                    GuardedBuffer pack_tmp(blen * 2 + 4096);
                    size_t psz = pack_fn(
                        vw.data(), blen, rows, cols,
                        ctx_p ? ctx_p->data() : nullptr, ctx_p ? ctx_p->size() : 0,
                        pack_tmp.user_ptr, pack_tmp.user_len);
                    if (psz == 0 || psz > pack_tmp.user_len) {
                        msg.failed_tensor_idx = static_cast<int32_t>(i);
                        std::snprintf(msg.err, sizeof(msg.err), "Packer returned invalid byte size %zu", psz);
                        (void)::write(pipefd[1], &msg, sizeof(msg));
                        ::close(pipefd[1]);
                        _exit(3);
                    }

                    // Copy packed payload into an exact-sized read-only guarded buffer
                    GuardedBuffer exact_packed(psz);
                    std::memcpy(exact_packed.user_ptr, pack_tmp.user_ptr, psz);
                    exact_packed.make_readonly();

                    GuardedBuffer out_guarded(blen);
                    std::memset(out_guarded.user_ptr, 0xA5, blen);
                    unpack_fn(
                        exact_packed.user_ptr, psz,
                        ctx_p ? ctx_p->data() : nullptr,
                        out_guarded.user_ptr, rows, cols);

                    if (std::memcmp(out_guarded.user_ptr, vw.data(), blen) != 0) {
                        for (size_t k = 0; k < blen; ++k) {
                            if (out_guarded.user_ptr[k] != vw.data()[k]) {
                                msg.failed_tensor_idx = static_cast<int32_t>(i);
                                msg.mismatch_idx = static_cast<int64_t>(k);
                                msg.expected = vw.data()[k];
                                msg.actual = out_guarded.user_ptr[k];
                                std::vector<uint8_t> empty_ctx;
                                msg.is_escape = is_non_top4_escape(vw.data(), blen, ctx_p ? *ctx_p : empty_ctx, k);
                                break;
                            }
                        }
                        (void)::write(pipefd[1], &msg, sizeof(msg));
                        ::close(pipefd[1]);
                        _exit(4);
                    }
                }
                ::close(pipefd[1]);
                _exit(0);
            } else if (pid > 0) {
                ::close(pipefd[1]);
                ChildFailureMsg msg{};
                ssize_t nread = ::read(pipefd[0], &msg, sizeof(msg));
                ::close(pipefd[0]);
                int status = 0;
                ::waitpid(pid, &status, 0);

                if (WIFSIGNALED(status)) {
                    res.crashed = true;
                    res.crash_signal = WTERMSIG(status);
                    res.error_message = "Candidate kernel crashed with signal " + std::to_string(res.crash_signal) +
                                        " (likely out-of-bounds SIMD access hitting guard page)";
                    return res;
                }
                if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                    if (nread > 0) {
                        if (msg.failed_tensor_idx >= 0 &&
                            static_cast<size_t>(msg.failed_tensor_idx) < tensors.size()) {
                            const auto& ftd = tensors[msg.failed_tensor_idx];
                            res.failed_tensor = ftd.name;
                            if (msg.mismatch_idx >= 0) {
                                uint32_t cols = static_cast<uint32_t>(std::max<uint64_t>(1, ftd.cols));
                                res.mismatch_index = msg.mismatch_idx;
                                res.mismatch_row = static_cast<uint32_t>(msg.mismatch_idx / cols);
                                res.mismatch_col = static_cast<uint32_t>(msg.mismatch_idx % cols);
                                res.mismatch_lane32 = static_cast<uint32_t>(msg.mismatch_idx % 32);
                                res.expected_byte = msg.expected;
                                res.actual_byte = msg.actual;
                                res.mismatch_is_escape = msg.is_escape;
                                res.error_message = "Byte mismatch during round-trip verification";
                                return res;
                            }
                        }
                        res.error_message = msg.err[0] ? msg.err : "Subprocess parity check failed";
                    } else {
                        res.error_message = "Subprocess parity check exited non-zero";
                    }
                    return res;
                }
            }
        }
    }

    // Step 2: Full tensor sweep (SHA-256 verification + packed byte accounting) & Stage 3/4 benchmarks
    void* handle = ::dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        res.error_message = std::string("dlopen failed: ") + ::dlerror();
        return res;
    }
    auto pack_fn = reinterpret_cast<PackFn>(::dlsym(handle, "wxray_pack_expert"));
    auto unpack_fn = reinterpret_cast<UnpackFn>(::dlsym(handle, "wxray_unpack_expert_neon"));
    if (!pack_fn || !unpack_fn) {
        res.error_message = "Missing symbol wxray_pack_expert or wxray_unpack_expert_neon";
        ::dlclose(handle);
        return res;
    }

    Sha256Streamer raw_sha;
    Sha256Streamer dec_sha;
    uint64_t total_elems = 0;

    struct BenchItem {
        std::vector<uint8_t> packed;
        const std::vector<uint8_t>* ctx = nullptr;
        uint32_t rows = 1;
        uint32_t cols = 1;
        size_t raw_bytes = 0;
    };
    std::vector<BenchItem> bench_pool;
    size_t bench_pool_raw_bytes = 0;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& td = tensors[i];
        auto vw = MmapArena::instance().acquire(td.shard_path, td.byte_offset, td.byte_length, true);
        size_t blen = vw.size();
        uint32_t cols = static_cast<uint32_t>(std::max<uint64_t>(1, td.cols));
        uint32_t rows = static_cast<uint32_t>(blen / cols);

        const std::vector<uint8_t>* ctx_p = nullptr;
        auto it = col_modes.find({td.layer_idx, td.role, td.rows, td.cols});
        if (it != col_modes.end()) ctx_p = &it->second;

        std::vector<uint8_t> pbuf(blen * 2 + 4096);
        size_t psz = pack_fn(
            vw.data(), blen, rows, cols,
            ctx_p ? ctx_p->data() : nullptr, ctx_p ? ctx_p->size() : 0,
            pbuf.data(), pbuf.size());
        if (psz == 0 || psz > pbuf.size()) {
            res.failed_tensor = td.name;
            res.error_message = "Invalid packed size on tensor " + td.name;
            ::dlclose(handle);
            return res;
        }
        pbuf.resize(psz);

        std::vector<uint8_t> dbuf(blen, 0);
        unpack_fn(pbuf.data(), psz, ctx_p ? ctx_p->data() : nullptr, dbuf.data(), rows, cols);

        raw_sha.update(vw.data(), blen);
        dec_sha.update(dbuf.data(), blen);

        if (std::memcmp(dbuf.data(), vw.data(), blen) != 0) {
            res.failed_tensor = td.name;
            for (size_t k = 0; k < blen; ++k) {
                if (dbuf[k] != vw.data()[k]) {
                    res.mismatch_index = static_cast<int64_t>(k);
                    res.mismatch_row = static_cast<uint32_t>(k / cols);
                    res.mismatch_col = static_cast<uint32_t>(k % cols);
                    res.mismatch_lane32 = static_cast<uint32_t>(k % 32);
                    res.expected_byte = vw.data()[k];
                    res.actual_byte = dbuf[k];
                    std::vector<uint8_t> empty_ctx;
                    res.mismatch_is_escape = is_non_top4_escape(vw.data(), blen, ctx_p ? *ctx_p : empty_ctx, k);
                    break;
                }
            }
            res.error_message = "Byte mismatch on full tensor sweep";
            ::dlclose(handle);
            return res;
        }

        res.total_raw_bytes += blen;
        res.total_packed_bytes += psz;
        total_elems += logical_element_count(blen, td.dtype);

        if (run_benchmark && bench_pool_raw_bytes < 32ULL * 1024 * 1024) {
            bench_pool_raw_bytes += blen;
            bench_pool.push_back(BenchItem{std::move(pbuf), ctx_p, rows, cols, blen});
        }
        vw.evict_pages();
    }

    // Add amortized shared context bytes across layers
    std::map<int32_t, bool> counted_layer;
    for (const auto& [k, cm] : col_modes) {
        res.total_packed_bytes += cm.size();
    }

    res.raw_sha256 = raw_sha.finish_hex();
    res.unpacked_sha256 = dec_sha.finish_hex();
    res.sha256_verified = (res.raw_sha256 == res.unpacked_sha256);
    res.effective_bpw = total_elems ? (static_cast<double>(res.total_packed_bytes) * 8.0) / total_elems : 8.0;

    if (run_benchmark && !bench_pool.empty()) {
        std::lock_guard<std::mutex> b_lock(hardware_benchmark_mutex());
        pin_current_thread_pcore_qos();

        // 1. Warm L2/SLC microbenchmark on single item
        const auto& item0 = bench_pool[0];
        std::vector<uint8_t> warm_out(item0.raw_bytes);
        for (int w = 0; w < 8; ++w) {
            unpack_fn(item0.packed.data(), item0.packed.size(),
                      item0.ctx ? item0.ctx->data() : nullptr,
                      warm_out.data(), item0.rows, item0.cols);
        }
        size_t warm_iters = std::max<size_t>(32, (64ULL * 1024 * 1024) / std::max<size_t>(1, item0.raw_bytes));
        auto wt0 = std::chrono::steady_clock::now();
        for (size_t it = 0; it < warm_iters; ++it) {
            unpack_fn(item0.packed.data(), item0.packed.size(),
                      item0.ctx ? item0.ctx->data() : nullptr,
                      warm_out.data(), item0.rows, item0.cols);
        }
        auto wt1 = std::chrono::steady_clock::now();
        double w_sec = std::chrono::duration<double>(wt1 - wt0).count();
        res.warm_unpack_gbps = (w_sec > 0.0) ? ((static_cast<double>(item0.raw_bytes) * warm_iters) / (w_sec * 1e9)) : 0.0;
        res.avg_unpack_us = (w_sec * 1e6) / static_cast<double>(warm_iters);

        // 2. Cold DRAM ring microbenchmark (>= 256 MB ring exceeding M1 Ultra 128 MB SLC)
        constexpr size_t kColdTargetBytes = 268435456ULL;  // 256 MB
        size_t ring_slots = std::max<size_t>(1, kColdTargetBytes / std::max<size_t>(1, item0.packed.size() + item0.raw_bytes));
        ring_slots = std::min<size_t>(ring_slots, 512);
        std::vector<std::vector<uint8_t>> ring_in(ring_slots);
        std::vector<std::vector<uint8_t>> ring_out(ring_slots);
        uint64_t cold_raw_sum = 0;
        for (size_t s = 0; s < ring_slots; ++s) {
            const auto& src_it = bench_pool[s % bench_pool.size()];
            ring_in[s] = src_it.packed;
            ring_out[s].resize(src_it.raw_bytes, 0);
            cold_raw_sum += src_it.raw_bytes;
        }
        auto ct0 = std::chrono::steady_clock::now();
        for (size_t s = 0; s < ring_slots; ++s) {
            const auto& src_it = bench_pool[s % bench_pool.size()];
            unpack_fn(ring_in[s].data(), ring_in[s].size(),
                      src_it.ctx ? src_it.ctx->data() : nullptr,
                      ring_out[s].data(), src_it.rows, src_it.cols);
        }
        auto ct1 = std::chrono::steady_clock::now();
        double c_sec = std::chrono::duration<double>(ct1 - ct0).count();
        res.cold_unpack_gbps = (c_sec > 0.0) ? (static_cast<double>(cold_raw_sum) / (c_sec * 1e9)) : res.warm_unpack_gbps;
    }

    ::dlclose(handle);
    res.ok = res.sha256_verified;
    return res;
}

}  // namespace wxray
