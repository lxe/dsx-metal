#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace dsx {

#define DSX_PSO_LIST(X) \
    X(embed_lookup_expand_hc) \
    X(rmsnorm_bf16) \
    X(hc_rms_only) \
    X(hc_pre_rmsnorm) \
    X(hc_mixes_dots_multi) \
    X(hc_mixes_dots_prefill) \
    X(hc_sinkhorn_finish) \
    X(hc_post_residual) \
    X(hc_post_rms_pre_norm) \
    X(collect_hc_mean) \
    X(engram_gate_add) \
    X(rope_apply) \
    X(copy_bf16_slice) \
    X(copy_f32_slice) \
    X(gather_bf16_rows) \
    X(fp8_gemv_m1) X(fp8_gemv_m2) X(fp8_gemv_m3) X(fp8_gemv_m4) \
    X(fp8_gemv_m5) X(fp8_gemv_m6) X(fp8_gemv_m7) X(fp8_gemv_m8) \
    X(fp8_gemv_m9) X(fp8_gemv_m10) X(fp8_gemv_m11) X(fp8_gemv_m12) \
    X(wq_b_rope_m1) X(wq_b_rope_m2) X(wq_b_rope_m3) X(wq_b_rope_m4) \
    X(wq_b_rope_m5) X(wq_b_rope_m6) X(wq_b_rope_m7) X(wq_b_rope_m8) \
    X(wq_b_rope_m9) X(wq_b_rope_m10) X(wq_b_rope_m11) X(wq_b_rope_m12) \
    X(wo_a_fp8_m1) X(wo_a_fp8_m2) X(wo_a_fp8_m3) X(wo_a_fp8_m4) \
    X(wo_a_fp8_m5) X(wo_a_fp8_m6) X(wo_a_fp8_m7) X(wo_a_fp8_m8) \
    X(wo_a_fp8_m9) X(wo_a_fp8_m10) X(wo_a_fp8_m11) X(wo_a_fp8_m12) \
    X(shared_w13_m1) X(shared_w13_m2) X(shared_w13_m3) X(shared_w13_m4) \
    X(shared_w13_m5) X(shared_w13_m6) X(shared_w13_m7) X(shared_w13_m8) \
    X(shared_w13_m9) X(shared_w13_m10) X(shared_w13_m11) X(shared_w13_m12) \
    X(fp8_gemm_prefill_nax_64x128) \
    X(fp8_gemm_prefill_nax_64x64) \
    X(wo_a_fp8_prefill_nax) \
    X(shared_w13_swiglu_prefill_nax) \
    X(bf16_gemv_multi_bf16) \
    X(bf16_gemv_multi_f32) \
    X(bf16_gemm_prefill_nax_bf16) \
    X(bf16_gemm_prefill_nax_f32) \
    X(bf16_gemm_prefill_nax_moe_gate) \
    X(bf16_head_m1) X(bf16_head_m2) X(bf16_head_m3) X(bf16_head_m4) \
    X(bf16_head_m5) X(bf16_head_m6) X(bf16_head_m7) X(bf16_head_m8) \
    X(bf16_head_m9) X(bf16_head_m10) X(bf16_head_m11) X(bf16_head_m12) \
    X(bf16_head_m1_fast_argmax) \
    X(bf16_head_fast_argmax_m2) X(bf16_head_fast_argmax_m3) X(bf16_head_fast_argmax_m4) \
    X(bf16_head_fast_argmax_m5) X(bf16_head_fast_argmax_m6) X(bf16_head_fast_argmax_m7) \
    X(bf16_head_fast_argmax_m8) X(bf16_head_fast_argmax_m9) X(bf16_head_fast_argmax_m10) \
    X(bf16_head_fast_argmax_m11) X(bf16_head_fast_argmax_m12) \
    X(reduce_tg_argmax_multi) \
    X(logits_argmax) \
    X(logits_sample_gumbel_minp) \
    X(moe_gate_scores_multi) \
    X(moe_gate_select_topk) \
    X(moe_gate_select_and_dedup) \
    X(mxfp4_moe_w13_swiglu_m1) \
    X(mxfp4_moe_w2_reduce_add_shared_m1) \
    X(mxfp4_moe_w13_dedup) \
    X(mxfp4_moe_w2_dedup) \
    X(moe_reduce_hc_post_rms_pre_norm) \
    X(moe_reduce_hc_post_residual) \
    X(moe_build_buckets_and_tiles) \
    X(mxfp4_grouped_w13_swiglu_nax_32) \
    X(mxfp4_grouped_w13_swiglu_nax_16) \
    X(mxfp4_grouped_w2_nax_32) \
    X(moe_unpermute_add_shared) \
    X(copy_ring_to_linear) \
    X(window_kv_write) \
    X(kv_norm_rope_win_write) \
    X(save_r2_verify_snap) \
    X(compressor_r2_pool) \
    X(compressor_r2_pool_alt) \
    X(compressor_r2_save_tail) \
    X(indexer_clear_hist) \
    X(indexer_scores_nax_decode) \
    X(indexer_scores_nax_prefill) \
    X(indexer_topk_pass1) \
    X(indexer_topk_pass2) \
    X(indexer_select_topk_fast) \
    X(indexer_broadcast_anchor_topk) \
    X(csa2_sparse_attn_decode) \
    X(csa2_qk_64x64_nax) \
    X(csa2_softmax_64) \
    X(csa2_pv_64x64_nax) \
    X(dspark_attn) \
    X(markov_add_argmax_tg) \
    X(markov_add_gumbel_tg) \
    X(markov_add_gumbel_top3_tg) \
    X(markov_add_top3_tg) \
    X(reduce_tg_argmax_step) \
    X(reduce_tg_top3_step) \
    X(dspark_confidence_n) \
    X(quantize_fp8_to_qh4) \
    X(quantize_bf16_to_qh4) \
    X(hadamard32_bf16) \
    X(rmsnorm_bf16_h32) \
    X(hc_pre_rmsnorm_h32) \
    X(hc_post_rms_pre_norm_h32) \
    X(moe_reduce_hc_post_rms_pre_norm_h32) \
    X(qh4_gemv_m1) X(qh4_gemv_m2) X(qh4_gemv_m3) X(qh4_gemv_m4) \
    X(qh4_gemv_m5) X(qh4_gemv_m6) X(qh4_gemv_m7) X(qh4_gemv_m8) \
    X(qh4_gemv_m9) X(qh4_gemv_m10) X(qh4_gemv_m11) X(qh4_gemv_m12) \
    X(qh4_wq_b_rope_m1) X(qh4_wq_b_rope_m2) X(qh4_wq_b_rope_m3) X(qh4_wq_b_rope_m4) \
    X(qh4_wq_b_rope_m5) X(qh4_wq_b_rope_m6) X(qh4_wq_b_rope_m7) X(qh4_wq_b_rope_m8) \
    X(qh4_wq_b_rope_m9) X(qh4_wq_b_rope_m10) X(qh4_wq_b_rope_m11) X(qh4_wq_b_rope_m12) \
    X(qh4_wo_a_m1) X(qh4_wo_a_m2) X(qh4_wo_a_m3) X(qh4_wo_a_m4) \
    X(qh4_wo_a_m5) X(qh4_wo_a_m6) X(qh4_wo_a_m7) X(qh4_wo_a_m8) \
    X(qh4_wo_a_m9) X(qh4_wo_a_m10) X(qh4_wo_a_m11) X(qh4_wo_a_m12) \
    X(qh4_wo_a_h32_m1) X(qh4_wo_a_h32_m2) X(qh4_wo_a_h32_m3) X(qh4_wo_a_h32_m4) \
    X(qh4_wo_a_h32_m5) X(qh4_wo_a_h32_m6) X(qh4_wo_a_h32_m7) X(qh4_wo_a_h32_m8) \
    X(qh4_wo_a_h32_m9) X(qh4_wo_a_h32_m10) X(qh4_wo_a_h32_m11) X(qh4_wo_a_h32_m12) \
    X(qh4_shared_w13_m1) X(qh4_shared_w13_m2) X(qh4_shared_w13_m3) X(qh4_shared_w13_m4) \
    X(qh4_shared_w13_m5) X(qh4_shared_w13_m6) X(qh4_shared_w13_m7) X(qh4_shared_w13_m8) \
    X(qh4_shared_w13_m9) X(qh4_shared_w13_m10) X(qh4_shared_w13_m11) X(qh4_shared_w13_m12) \
    X(qh4_head_m1) X(qh4_head_m2) X(qh4_head_m3) X(qh4_head_m4) \
    X(qh4_head_m5) X(qh4_head_m6) X(qh4_head_m7) X(qh4_head_m8) \
    X(qh4_head_m9) X(qh4_head_m10) X(qh4_head_m11) X(qh4_head_m12) \
    X(qh4_head_m1_fast_argmax) \
    X(qh4_head_fast_argmax_m2) X(qh4_head_fast_argmax_m3) X(qh4_head_fast_argmax_m4) \
    X(qh4_head_fast_argmax_m5) X(qh4_head_fast_argmax_m6) X(qh4_head_fast_argmax_m7) \
    X(qh4_head_fast_argmax_m8) X(qh4_head_fast_argmax_m9) X(qh4_head_fast_argmax_m10) \
    X(qh4_head_fast_argmax_m11) X(qh4_head_fast_argmax_m12) \
    X(qh4_gemm_prefill_nax_64x128) \
    X(qh4_gemm_prefill_nax_64x128_f32) \
    X(qh4_gemm_prefill_nax_64x64) \
    X(qh4_wo_a_prefill_nax) \
    X(qh4_shared_w13_prefill_nax) \
    X(quantize_mxfp4_to_qh2) \
    X(quantize_mxfp4_to_qh3) \
    X(qh2_moe_w13_swiglu_m1) \
    X(qh2_moe_w13_swiglu_h32_m1) \
    X(qh2_moe_w2_reduce_add_shared_m1) \
    X(qh3_moe_w2_reduce_add_shared_m1) \
    X(qh2_moe_w13_dedup) \
    X(qh2_moe_w13_h32_dedup) \
    X(qh2_moe_w2_dedup) \
    X(qh3_moe_w2_dedup) \
    X(qh2_grouped_w13_swiglu_nax_32) \
    X(qh2_grouped_w13_swiglu_nax_16) \
    X(qh2_grouped_w2_nax_32) \
    X(qh3_grouped_w2_nax_32) \
    X(vit_rmsnorm) \
    X(vit_bias_add) \
    X(vit_rope_split) \
    X(vit_flash_attn_hd64) \
    X(vit_swiglu) \
    X(vit_unfold3) \
    X(vit_gelu_bias) \
    X(embed_override_expand_hc) \
    X(unbound_project_hc)

enum PsoId : uint32_t {
#define X(name) PSO_##name,
    DSX_PSO_LIST(X)
#undef X
    PSO_COUNT
};

static const char* kPsoNames[PSO_COUNT] = {
#define X(name) #name,
    DSX_PSO_LIST(X)
#undef X
};

class MetalCtx {
public:
    id<MTLDevice>        device = nil;
    id<MTLCommandQueue>  queue  = nil;
    id<MTLLibrary>       lib    = nil;
    id<MTLBinaryArchive> bin_archive = nil;
    id<MTLResidencySet>  res_set = nil;
    dispatch_source_t    keepalive_timer = nil;
    id<MTLBuffer>        keepalive_buf = nil;
    std::string          cache_path;

    id<MTLComputePipelineState> psos[PSO_COUNT];
    std::vector<id<MTLBuffer>>  resident_bufs;

    // Direct C IMP dispatch pointers (zero ObjC objc_msgSend overhead!)
    using SetPsoFn   = void (*)(id, SEL, id);
    using SetBufFn   = void (*)(id, SEL, id, NSUInteger, NSUInteger);
    using SetBytesFn = void (*)(id, SEL, const void*, NSUInteger, NSUInteger);
    using DispTgFn   = void (*)(id, SEL, MTLSize, MTLSize);
    using DispThFn   = void (*)(id, SEL, MTLSize, MTLSize);
    using DispIndFn  = void (*)(id, SEL, id, NSUInteger, MTLSize);
    using BarrierFn  = void (*)(id, SEL, MTLBarrierScope);

    SetPsoFn   fn_set_pso = nullptr;   SEL sel_set_pso = nullptr;
    SetBufFn   fn_set_buf = nullptr;   SEL sel_set_buf = nullptr;
    SetBytesFn fn_set_bytes = nullptr; SEL sel_set_bytes = nullptr;
    DispTgFn   fn_disp_tg = nullptr;   SEL sel_disp_tg = nullptr;
    DispThFn   fn_disp_th = nullptr;   SEL sel_disp_th = nullptr;
    DispIndFn  fn_disp_ind = nullptr;  SEL sel_disp_ind = nullptr;
    BarrierFn  fn_barrier = nullptr;   SEL sel_barrier = nullptr;

    ~MetalCtx() {
        if (keepalive_timer) dispatch_source_cancel(keepalive_timer);
        if (res_set) [res_set endResidency];
    }

    bool init(const std::string& shader_dir, const std::string& cache_dir) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { std::fprintf(stderr, "[metal] No Metal GPU found\n"); return false; }
        queue = [device newCommandQueue];
        std::fprintf(stderr, "[metal] GPU: %s | WorkingSet: %.1f GiB | MaxBuf: %.1f GiB\n",
                     [[device name] UTF8String],
                     double([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0),
                     double([device maxBufferLength]) / (1024.0 * 1024.0 * 1024.0));

        // Concatenate modular shaders 00..06 in order
        static const char* files[7] = {
            "00_common.metal", "01_dense_m5.metal", "02_moe_mxfp4.metal",
            "03_csa2_attn.metal", "04_quant_h32.metal", "05_moe_qh2.metal",
            "06_vision.metal"
        };
        std::ostringstream ss;
        for (int i = 0; i < 7; ++i) {
            std::string p = shader_dir + "/" + files[i];
            std::ifstream ifs(p);
            if (!ifs) {
                std::fprintf(stderr, "[metal] Missing shader file: %s\n", p.c_str());
                return false;
            }
            ss << "// === " << files[i] << " ===\n" << ifs.rdbuf() << "\n";
        }
        std::string src = ss.str();

        // Compile with Metal 4.1 ((4 << 16) | 1) for M5 Ultra native NAX + FP8/FP4 support!
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 1);
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
        lib = [device newLibraryWithSource:ns_src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[metal] Metal 4.1 compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        // Initialize MTLBinaryArchive cache on disk (instant warm PSO load!)
        if (!cache_dir.empty()) {
            NSString* cdir = [NSString stringWithUTF8String:cache_dir.c_str()];
            [[NSFileManager defaultManager] createDirectoryAtPath:cdir
                                      withIntermediateDirectories:YES attributes:nil error:nil];
            // Hash source string to auto-invalidate cache whenever shaders change
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : src) { h ^= c; h *= 1099511628211ULL; }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "/pso_m5_41_%016llx.metallib", (unsigned long long)h);
            cache_path = cache_dir + buf;
            MTLBinaryArchiveDescriptor* bd = [MTLBinaryArchiveDescriptor new];
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:url.path]) bd.url = url;
            bin_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        }

        // Resolve direct C IMPs from a dummy concurrent compute encoder
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            Class cls = [enc class];
            sel_set_pso   = @selector(setComputePipelineState:);
            sel_set_buf   = @selector(setBuffer:offset:atIndex:);
            sel_set_bytes = @selector(setBytes:length:atIndex:);
            sel_disp_tg   = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
            sel_disp_th   = @selector(dispatchThreads:threadsPerThreadgroup:);
            sel_disp_ind  = @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
            sel_barrier   = @selector(memoryBarrierWithScope:);
            fn_set_pso   = (SetPsoFn)class_getMethodImplementation(cls, sel_set_pso);
            fn_set_buf   = (SetBufFn)class_getMethodImplementation(cls, sel_set_buf);
            fn_set_bytes = (SetBytesFn)class_getMethodImplementation(cls, sel_set_bytes);
            fn_disp_tg   = (DispTgFn)class_getMethodImplementation(cls, sel_disp_tg);
            fn_disp_th   = (DispThFn)class_getMethodImplementation(cls, sel_disp_th);
            fn_disp_ind  = (DispIndFn)class_getMethodImplementation(cls, sel_disp_ind);
            fn_barrier   = (BarrierFn)class_getMethodImplementation(cls, sel_barrier);
            [enc endEncoding];
        }
        return true;
    }

    bool prewarm_all_psos() {
        __block bool ok = true;
        bool had_cache = !cache_path.empty() && [[NSFileManager defaultManager]
            fileExistsAtPath:[NSString stringWithUTF8String:cache_path.c_str()]];

        dispatch_apply(PSO_COUNT, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                NSString* fn_name = [NSString stringWithUTF8String:kPsoNames[i]];
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (!fn) {
                    std::fprintf(stderr, "[metal] Missing shader function: %s\n", kPsoNames[i]);
                    ok = false;
                    return;
                }
                MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                if (bin_archive) desc.binaryArchives = @[bin_archive];
                NSError* err = nil;
                psos[i] = [device newComputePipelineStateWithDescriptor:desc
                                                                options:MTLPipelineOptionNone
                                                             reflection:nil
                                                                  error:&err];
                if (!psos[i]) {
                    std::fprintf(stderr, "[metal] PSO compile failed for %s: %s\n",
                                 kPsoNames[i], err ? [[err localizedDescription] UTF8String] : "unknown");
                    ok = false;
                }
            }
        });
        if (!ok) return false;

        // Serialize newly compiled PSOs to disk binary archive for instant next startup
        if (bin_archive && !had_cache && !cache_path.empty()) {
            for (uint32_t i = 0; i < PSO_COUNT; ++i) {
                @autoreleasepool {
                    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kPsoNames[i]]];
                    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                    desc.computeFunction = fn;
                    [bin_archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
                }
            }
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
            [bin_archive serializeToURL:url error:nil];
        }
        std::fprintf(stderr, "[metal] Prewarmed %u Metal 4.1 PSOs%s\n",
                     (unsigned)PSO_COUNT, had_cache ? " (binary archive hit)" : " (cached to disk)");
        return true;
    }

    id<MTLBuffer> alloc_staging(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        return [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        resident_bufs.push_back(b);
        return b;
    }

    id<MTLBuffer> alloc_private_ro(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned
                                              options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        resident_bufs.push_back(b);
        return b;
    }

    id<MTLBuffer> alloc_private_rw(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
        resident_bufs.push_back(b);
        return b;
    }

    id<MTLBuffer> upload_private_ro(id<MTLBuffer> staging, size_t bytes) {
        id<MTLBuffer> dst = alloc_private_ro(bytes);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return dst;
    }

    void pin_allocation(id<MTLBuffer> b) {
        if (res_set && b) {
            [res_set addAllocation:b];
            [res_set commit];
        }
    }

    void commit_residency() {
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = resident_bufs.size() + 64;
        NSError* err = nil;
        res_set = [device newResidencySetWithDescriptor:rd error:&err];
        if (!res_set) {
            std::fprintf(stderr, "[metal] ResidencySet unavailable: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "none");
            return;
        }
        size_t total_bytes = 0;
        for (id<MTLBuffer> b : resident_bufs) {
            [res_set addAllocation:b];
            total_bytes += [b length];
        }
        [res_set commit];
        [res_set requestResidency];
        [queue addResidencySet:res_set];

        // 750ms AGX residency keepalive (prevents idle page demotion on 512 GB M5 Ultra!)
        keepalive_buf = [device newBufferWithLength:64 options:MTLResourceStorageModePrivate];
        keepalive_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                                 dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        dispatch_source_set_timer(keepalive_timer,
                                  dispatch_time(DISPATCH_TIME_NOW, 750 * NSEC_PER_MSEC),
                                  750 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
        id<MTLCommandQueue> q = queue;
        id<MTLBuffer> kb = keepalive_buf;
        dispatch_source_set_event_handler(keepalive_timer, ^{
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:kb range:NSMakeRange(0, 64) value:0];
                [bl endEncoding];
                [cb commit];
            }
        });
        dispatch_resume(keepalive_timer);
        std::fprintf(stderr, "[metal] Pinned %zu allocations (%.2f GiB) in MTLResidencySet + 750ms keepalive\n",
                     resident_bufs.size(), double(total_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    inline void set_pso(__unsafe_unretained id<MTLComputeCommandEncoder> enc, PsoId id) const {
        fn_set_pso(enc, sel_set_pso, psos[id]);
    }
    inline void set_buf(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                        __unsafe_unretained id<MTLBuffer> buf, NSUInteger off, NSUInteger idx) const {
        fn_set_buf(enc, sel_set_buf, buf, off, idx);
    }
    inline void set_bytes(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                          const void* data, NSUInteger len, NSUInteger idx) const {
        fn_set_bytes(enc, sel_set_bytes, data, len, idx);
    }
    inline void disp_tg(__unsafe_unretained id<MTLComputeCommandEncoder> enc, MTLSize g, MTLSize tg) const {
        fn_disp_tg(enc, sel_disp_tg, g, tg);
    }
    inline void disp_th(__unsafe_unretained id<MTLComputeCommandEncoder> enc, MTLSize g, MTLSize tg) const {
        fn_disp_th(enc, sel_disp_th, g, tg);
    }
    inline void disp_ind(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                         __unsafe_unretained id<MTLBuffer> ind, NSUInteger off, MTLSize tg) const {
        fn_disp_ind(enc, sel_disp_ind, ind, off, tg);
    }
    inline void barrier(__unsafe_unretained id<MTLComputeCommandEncoder> enc) const {
        fn_barrier(enc, sel_barrier, MTLBarrierScopeBuffers);
    }
};

} // namespace dsx
