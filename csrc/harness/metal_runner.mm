#include "harness/harness.hpp"
#include "core/sha256.hpp"
#include "core/thread_pool.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>

#include <algorithm>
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

struct MetalUnpackParams {
    uint32_t num_elems;
    uint32_t rows;
    uint32_t cols;
    uint32_t packed_bytes;
};

using CtxKey = std::tuple<int32_t, std::string, uint64_t, uint64_t>;

std::map<CtxKey, std::vector<uint8_t>> compute_col_modes_metal(const std::vector<TensorDescriptor>& tensors) {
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

KernelEvalResult evaluate_metal_kernel(
    const std::string& packer_dylib_path,
    const std::string& metal_source,
    const std::string& kernel_fn_name,
    const std::vector<TensorDescriptor>& tensors,
    bool use_shared_col_mode,
    bool run_benchmark) {
    KernelEvalResult res{};
    if (tensors.empty()) {
        res.error_message = "No tensors supplied for Metal evaluation";
        return res;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            res.metal_gpu_available = false;
            res.error_message = "MTLCreateSystemDefaultDevice returned nil (GPU inaccessible in current sandbox/session)";
            return res;
        }
        res.metal_gpu_available = true;
        res.metal_device_name = [[device name] UTF8String];

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSString* src_ns = [NSString stringWithUTF8String:metal_source.c_str()];
        id<MTLLibrary> lib = [device newLibraryWithSource:src_ns options:opts error:&err];
        if (!lib) {
            res.error_message = err ? [[err localizedDescription] UTF8String] : "Metal shader compilation failed";
            return res;
        }

        NSString* fn_ns = [NSString stringWithUTF8String:kernel_fn_name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_ns];
        if (!fn) {
            res.error_message = "Metal kernel function '" + kernel_fn_name + "' not found in compiled library";
            return res;
        }

        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            res.error_message = err ? [[err localizedDescription] UTF8String] : "Failed to create MTLComputePipelineState";
            return res;
        }

        res.metal_simd_width = static_cast<uint32_t>([pso threadExecutionWidth]);
        res.metal_max_threads_per_tg = static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
        res.metal_static_tg_mem_bytes = static_cast<uint32_t>([pso staticThreadgroupMemoryLength]);

        void* handle = ::dlopen(packer_dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            res.error_message = std::string("Packer dlopen failed: ") + ::dlerror();
            return res;
        }
        auto pack_fn = reinterpret_cast<PackFn>(::dlsym(handle, "wxray_pack_expert"));
        if (!pack_fn) {
            res.error_message = "Missing wxray_pack_expert symbol in packer dylib";
            ::dlclose(handle);
            return res;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        auto col_modes = use_shared_col_mode ? compute_col_modes_metal(tensors) : std::map<CtxKey, std::vector<uint8_t>>{};

        Sha256Streamer raw_sha;
        Sha256Streamer dec_sha;
        uint64_t total_elems = 0;

        id<MTLBuffer> bench_packed_buf = nil;
        id<MTLBuffer> bench_ctx_buf = nil;
        id<MTLBuffer> bench_out_buf = nil;
        MetalUnpackParams bench_params{};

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
                res.error_message = "Invalid packed size returned by wxray_pack_expert";
                ::dlclose(handle);
                return res;
            }

            uint8_t dummy_zero = 0;
            id<MTLBuffer> mtl_in = [device newBufferWithBytes:pbuf.data() length:psz options:MTLResourceStorageModeShared];
            id<MTLBuffer> mtl_ctx = [device newBufferWithBytes:(ctx_p && !ctx_p->empty() ? ctx_p->data() : &dummy_zero)
                                                        length:(ctx_p && !ctx_p->empty() ? ctx_p->size() : 1)
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> mtl_out = [device newBufferWithLength:blen options:MTLResourceStorageModeShared];
            std::memset([mtl_out contents], 0, blen);

            MetalUnpackParams params{static_cast<uint32_t>(blen), rows, cols, static_cast<uint32_t>(psz)};

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:mtl_in offset:0 atIndex:0];
            [enc setBuffer:mtl_ctx offset:0 atIndex:1];
            [enc setBuffer:mtl_out offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];

            // Convention: 1 thread unpacks 4 elements (1 byte of 2-bit codes) or 1 element; grid = blen threads
            NSUInteger tg_w = std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup]);
            MTLSize grid = MTLSizeMake(blen, 1, 1);
            MTLSize tg = MTLSizeMake(tg_w, 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if ([cb status] != MTLCommandBufferStatusCompleted) {
                res.crashed = true;
                res.failed_tensor = td.name;
                res.error_message = [cb error] ? [[[cb error] localizedDescription] UTF8String]
                                               : "Metal command buffer execution faulted";
                ::dlclose(handle);
                return res;
            }

            const auto* out_ptr = static_cast<const uint8_t*>([mtl_out contents]);
            raw_sha.update(vw.data(), blen);
            dec_sha.update(out_ptr, blen);

            if (std::memcmp(out_ptr, vw.data(), blen) != 0) {
                res.failed_tensor = td.name;
                for (size_t k = 0; k < blen; ++k) {
                    if (out_ptr[k] != vw.data()[k]) {
                        res.mismatch_index = static_cast<int64_t>(k);
                        res.mismatch_row = static_cast<uint32_t>(k / cols);
                        res.mismatch_col = static_cast<uint32_t>(k % cols);
                        res.mismatch_lane32 = static_cast<uint32_t>(k % 32);
                        res.expected_byte = vw.data()[k];
                        res.actual_byte = out_ptr[k];
                        break;
                    }
                }
                res.error_message = "Metal unpack output mismatch";
                ::dlclose(handle);
                return res;
            }

            if (i == 0) {
                bench_packed_buf = mtl_in;
                bench_ctx_buf = mtl_ctx;
                bench_out_buf = mtl_out;
                bench_params = params;
            }

            res.total_raw_bytes += blen;
            res.total_packed_bytes += psz;
            total_elems += logical_element_count(blen, td.dtype);
            vw.evict_pages();
        }

        for (const auto& [k, cm] : col_modes) {
            res.total_packed_bytes += cm.size();
        }

        res.raw_sha256 = raw_sha.finish_hex();
        res.unpacked_sha256 = dec_sha.finish_hex();
        res.sha256_verified = (res.raw_sha256 == res.unpacked_sha256);
        res.effective_bpw = total_elems ? (static_cast<double>(res.total_packed_bytes) * 8.0) / total_elems : 8.0;

        if (run_benchmark && bench_packed_buf != nil) {
            std::lock_guard<std::mutex> b_lock(hardware_benchmark_mutex());
            NSUInteger tg_w = std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup]);
            MTLSize grid = MTLSizeMake(bench_params.num_elems, 1, 1);
            MTLSize tg = MTLSizeMake(tg_w, 1, 1);

            // Warmup GPU clocks
            for (int w = 0; w < 4; ++w) {
                id<MTLCommandBuffer> wcb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [wcb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bench_packed_buf offset:0 atIndex:0];
                [enc setBuffer:bench_ctx_buf offset:0 atIndex:1];
                [enc setBuffer:bench_out_buf offset:0 atIndex:2];
                [enc setBytes:&bench_params length:sizeof(bench_params) atIndex:3];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [wcb commit];
                [wcb waitUntilCompleted];
            }

            constexpr int kDispatches = 64;
            id<MTLCommandBuffer> bcb = [queue commandBuffer];
            for (int d = 0; d < kDispatches; ++d) {
                id<MTLComputeCommandEncoder> enc = [bcb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bench_packed_buf offset:0 atIndex:0];
                [enc setBuffer:bench_ctx_buf offset:0 atIndex:1];
                [enc setBuffer:bench_out_buf offset:0 atIndex:2];
                [enc setBytes:&bench_params length:sizeof(bench_params) atIndex:3];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
            }
            [bcb commit];
            [bcb waitUntilCompleted];

            double gpu_sec = [bcb GPUEndTime] - [bcb GPUStartTime];
            if (gpu_sec > 0.0) {
                double total_b = static_cast<double>(bench_params.num_elems) * kDispatches;
                res.warm_unpack_gbps = total_b / (gpu_sec * 1e9);
                res.cold_unpack_gbps = res.warm_unpack_gbps;
                res.avg_unpack_us = (gpu_sec * 1e6) / kDispatches;
            }
        }

        ::dlclose(handle);
        res.ok = res.sha256_verified;
    }
    return res;
}

}  // namespace wxray
