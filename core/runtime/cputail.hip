/* cputail.hip -- the CPU tail's two kernels (see cputail.h): ct_post after the scatter, ct_merge
 * after the routed down GEMM. Both take only arguments that are the same at every play, so a
 * recorded pass records them like any other dispatch. */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "cputail.h"

namespace {

constexpr int kPostThreads = 512;
constexpr int kPostSortChunk = 4096;  /* bounds s_sorted LDS to 16 KiB (total LDS ~28.8 KiB <= 48 KiB) */

/* Exclusive prefix of `v` over the block, every thread calling; `*tot` gets the sum. */
__device__ int ct_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

__global__ __launch_bounds__(kPostThreads) void ct_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T,
    int ne, void* const* map, const uint8_t* __restrict__ d_maps, rad::CtPools pools,
    const int8_t* __restrict__ aq, const float* __restrict__ as, int rows, int n_embd, int n_as,
    int top_k, int cap, int gpu_share, int gpu_min_host, int prefill_max_exp_rows,
    rad::CtBalanceCfg bal, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax, int fmt, float relu2_limit,
    int relu2_round, int ue8m0) {
    /* Static LDS budget (with kCtMaxPostSlots=81920):
     *   s_sorted[4096] (16,384 B) + s_is_host[2560] (10,240 B) + s_key[512] (2,048 B)
     *   + s_assign[512] (512 B) + s_w[33] (132 B) + s_best_{cnt,id}[16] (128 B)
     *   + scalars (16 B) = 29,460 B (~28.8 KiB). */
    __shared__ int s_sorted[kPostSortChunk];
    __shared__ uint32_t s_is_host[rad::kCtMaxPostSlots / 32];
    __shared__ uint32_t s_key[kPostThreads];
    __shared__ uint8_t s_assign[kPostThreads];
    __shared__ int s_w[33];
    __shared__ int s_best_cnt[16];
    __shared__ int s_best_id[16];
    __shared__ int s_ok, s_skip, s_live, s_wbase;
    const int tid = threadIdx.x;
    /* Skip offloading if the tail is dead or a prior timed-out mailbox is still in flight on the
     * CPU workers; never overwrite `box` until `*done == ctl->ctr` is observed with acquire. */
    if (tid == 0) {
        ctl->layer = layer;
        const int skip = !rad::ct_ctl_try_claim_box(ctl, done);
        s_skip = skip;
        if (skip) ctl->n_list = 0;
        const int live = eoff[ne];
        s_live = live;
        /* Under expert-split: experts, live < T because dropped slots route to the peer rank. */
        s_ok = map != nullptr && live >= 0 && live <= T && live <= rad::kCtMaxPostSlots;
    }
    __syncthreads();
    if (s_skip) return;
    const int live = s_live;
    if (s_ok) {
        const int n_words = (live + 31) >> 5;
        for (int i = tid; i < n_words; i += blockDim.x) s_is_host[i] = 0u;
    }
    int c0 = 0, cnt = 0, host = 0, in_pool = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map) {
            /* Read immutable servability bitmap from VRAM `d_maps` when available to avoid
             * system-scope PCIe atomic loads from pinned host memory. */
            const uint8_t map_ok = d_maps ? d_maps[tid] : 1u;
            if (map_ok) {
                in_pool = 1;
                for (int k = 0; k < 4; ++k) {
                    void* const* ent = d_maps
                        ? (void* const*)map[(size_t)tid * 4 + k]
                        : (void* const*)__hip_atomic_load(
                              (uint64_t*)&map[(size_t)tid * 4 + k], __ATOMIC_RELAXED,
                              __HIP_MEMORY_SCOPE_SYSTEM);
                    if (!ent) { in_pool = 0; break; }
                    p[k] = (uint64_t)(uintptr_t)*ent;
                    if (!ct_in_pool(p[k], pools)) { in_pool = 0; break; }
                }
            }
        }
    }
    __syncthreads();
    if (!s_ok) in_pool = 0;
    host = in_pool;
    if (bal.balance != 0 && rows > bal.min_rows) {
        /* Dynamic CPU/GPU makespan balancer: sort host-pool candidates by ascending row count
         * in LDS, compute VRAM + forced-GPU baseline time via ct_scan, and assign the cheapest
         * prefix k* <= min(cap, kCtMaxJobs) with pre_slots(k*) <= kCtMaxSlots to CPU-TAIL. */
        const int eff_cap = cap < rad::kCtMaxJobs ? cap : rad::kCtMaxJobs;
        const int active = (s_ok && tid < ne && cnt > 0) ? 1 : 0;
        const int forced_gpu = (in_pool && prefill_max_exp_rows > 0 && cnt > prefill_max_exp_rows) ? 1 : 0;
        const int host_cand = (in_pool && !forced_gpu) ? 1 : 0;
        const int vram_act = (active && !in_pool) ? 1 : 0;
        int n_vram_exp = 0, n_vram_rows = 0, n_fg_exp = 0, n_fg_rows = 0, n_host = 0;
        ct_scan(vram_act, s_w, &n_vram_exp);
        ct_scan(vram_act ? cnt : 0, s_w, &n_vram_rows);
        if (prefill_max_exp_rows > 0) {
            ct_scan(forced_gpu, s_w, &n_fg_exp);
            ct_scan(forced_gpu ? cnt : 0, s_w, &n_fg_rows);
        }
        ct_scan(host_cand, s_w, &n_host);
        s_assign[tid] = 0u;
        s_key[tid] = (tid < ne && host_cand) ? (((uint32_t)cnt << 9) | (uint32_t)tid) : 0xFFFFFFFFu;
        __syncthreads();
        if (n_host > 0 && eff_cap > 0) {
            for (int k = 2; k <= kPostThreads; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool asc = ((tid & k) == 0);
                        const uint32_t a = s_key[tid];
                        const uint32_t b = s_key[ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_key[tid] = b;
                            s_key[ixj] = a;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                const float v_row_us = (n_vram_rows > 4096) ? bal.g_vram_row_p64_us : bal.g_vram_row_us;
                const float t_vram = bal.g_vram_exp_us * (float)n_vram_exp +
                                     v_row_us * (float)n_vram_rows +
                                     bal.g_exp_us * (float)n_fg_exp +
                                     bal.g_row_us * (float)n_fg_rows;
                s_best_id[0] = rad::ct_balance_pick_k(s_key, n_host, t_vram, eff_cap,
                                                      rad::kCtMaxSlots, bal);
            }
            __syncthreads();
            if (tid < s_best_id[0]) s_assign[s_key[tid] & 511u] = 1u;
            __syncthreads();
        }
        host = (tid < ne && s_assign[tid] != 0u) ? 1 : 0;
    } else {
        /* Legacy PM / gpu_share path (balance == 0) kept exact for clean A/B comparison. */
        if (prefill_max_exp_rows > 0 && cnt > prefill_max_exp_rows) host = 0;
        int n_host = 0;
        int hpos = ct_scan(host, s_w, &n_host);
        if (gpu_share > 0 && n_host >= gpu_min_host && n_host > 1) {
            const int g_drop = gpu_share < (n_host - 1) ? gpu_share : (n_host - 1);
            const int lane = tid % warpSize, wave = tid / warpSize;
            const int nw = (blockDim.x + warpSize - 1) / warpSize;
            for (int g = 0; g < g_drop; ++g) {
                int my_c = (tid < ne && host) ? cnt : -1;
                int my_i = (tid < ne && host) ? tid : kPostThreads;
                for (int d = warpSize >> 1; d > 0; d >>= 1) {
                    const int oc = __shfl_xor(my_c, d, warpSize);
                    const int oi = __shfl_xor(my_i, d, warpSize);
                    if (oc > my_c || (oc == my_c && oi < my_i)) { my_c = oc; my_i = oi; }
                }
                if (lane == 0) { s_best_cnt[wave] = my_c; s_best_id[wave] = my_i; }
                __syncthreads();
                if (tid == 0) {
                    int bc = -1, bi = kPostThreads;
                    for (int w = 0; w < nw; ++w) {
                        if (s_best_cnt[w] > bc || (s_best_cnt[w] == bc && s_best_id[w] < bi)) {
                            bc = s_best_cnt[w];
                            bi = s_best_id[w];
                        }
                    }
                    s_best_id[0] = bi;
                }
                __syncthreads();
                if (tid == s_best_id[0]) host = 0;
                __syncthreads();
            }
            hpos = ct_scan(host, s_w, &n_host);
        }
        if (hpos >= cap || hpos >= rad::kCtMaxJobs) host = 0;
    }
    /* Bound offloaded tail slots to kCtMaxSlots; overflow experts remain on GPU zero-copy. */
    int n_hslots = 0;
    const int slot_pre = ct_scan(host ? cnt : 0, s_w, &n_hslots);
    const int eff = host && (slot_pre + cnt <= rad::kCtMaxSlots);
    int nj = 0, nl = 0, vt = 0, lpos = 0;
    const int j = ct_scan(eff, s_w, &nj);
    const int vpre = ct_scan(eff ? 0 : cnt, s_w, &vt);
    lpos = ct_scan(eff ? cnt : 0, s_w, &nl);
    if (nj > 0 && eff) {
        /* Decouple compact tail index (`lpos` in [0, nl) for box->slot, plane, gbuf, q_q*) from
         * the `edn` destination row (`dst_row0` in [0, live), stored in ctl->list for ct_merge_k
         * and on-card fallback). */
        const int dst_row0 = check ? c0 : (vt + lpos);
        box->jobs[j] = { p[0], p[1], p[2], p[3], tid & 1, lpos, cnt, 0 };
        for (int i = 0; i < cnt; ++i) {
            const int sl = sorted[c0 + i];
            box->slot[lpos + i] = sl;
            ctl->list[lpos + i] = dst_row0 + i;
            if (!check) atomicOr(&s_is_host[(c0 + i) >> 5], 1u << ((c0 + i) & 31));
        }
    }
    __syncthreads();
    if (nj > 0 && !check) {
        /* Compact VRAM/GPU-retained slots leftwards in-place using chunked LDS passes of
         * kPostSortChunk (4096) so live up to kCtMaxPostSlots (81920) compacts with bounded LDS
         * while preserving inv[]. */
        if (tid == 0) s_wbase = 0;
        __syncthreads();
        for (int base = 0; base < live; base += kPostSortChunk) {
            const int clen = (live - base < kPostSortChunk) ? (live - base) : kPostSortChunk;
            for (int i = tid; i < clen; i += blockDim.x)
                s_sorted[i] = sorted[base + i];
            __syncthreads();
            int wbase = s_wbase;
            for (int off = 0; off < clen; off += blockDim.x) {
                const int idx = off + tid;
                const int in_b = idx < clen;
                const int gidx = base + idx;
                const int keep = in_b && !((s_is_host[gidx >> 5] >> (gidx & 31)) & 1u);
                int n_keep = 0;
                const int kpos = ct_scan(keep, s_w, &n_keep);
                if (keep) {
                    const int sl = s_sorted[idx];
                    sorted[wbase + kpos] = sl;
                    if (inv) inv[sl] = wbase + kpos;
                }
                wbase += n_keep;
            }
            __syncthreads();
            if (tid == 0) s_wbase = wbase;
            __syncthreads();
        }
        if (tid < ne) eoff[tid] = vpre;
        if (tid == 0) eoff[ne] = vt;
        if (eff)
            for (int i = 0; i < cnt; ++i) {
                const int sl = box->slot[lpos + i];
                sorted[vt + lpos + i] = sl;
                if (inv) inv[sl] = vt + lpos + i;
            }
    }
    if (tid == 0) ctl->n_list = nj > 0 ? nl : 0;
    if (nj > 0) {
        /* The pass's activation rows: n_embd int8/fp8 bytes and n_as f32 scales each. */
        const int nq = rows * n_embd / 16;
        for (int i = tid; i < nq; i += blockDim.x)
            ((uint4*)box->aq)[i] = ((const uint4*)aq)[i];
        for (int i = tid; i < rows * n_as; i += blockDim.x) box->as[i] = as[i];
        if (tid == 0) {
            box->n_jobs = nj; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
            box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
            box->fmt = fmt; box->relu2_limit = relu2_limit;
            box->relu2_round = relu2_round; box->ue8m0 = ue8m0;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && nj > 0) {
        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
        ctl->ctr = s;
        __hip_atomic_store(&ctl->in_flight, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks = 16;

__device__ __forceinline__ float ct_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t ct_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ int ct_dot16(uint4 a, uint4 w) {
    const uint32_t av[4] = { a.x, a.y, a.z, a.w }, wv[4] = { w.x, w.y, w.z, w.w };
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += (int)(int8_t)(av[i] >> (8 * k)) * (int)(int8_t)(wv[i] >> (8 * k));
    return s;
}

__device__ __forceinline__ float ct_e2m1(uint32_t c) {
    static const float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return lut[c & 15u];
}
__device__ __forceinline__ float ct_e8m0(uint8_t e) {
    if (e == 0xffu) return __int_as_float(0x7fc00000);
    return e == 0u ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)e << 23);
}
__device__ __forceinline__ float ct_fp8_e4m3(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return __int_as_float(0x7fc00000);
    float v = 0.f;
    if (e == 0u) v = ldexpf((float)m * (1.f / 8.f), -6);
    else v = ldexpf(1.f + (float)m * (1.f / 8.f), (int)e - 7);
    return s ? -v : v;
}
__device__ __forceinline__ float ct_relu2c_f32(float y, float limit, int rround) {
    const float yp = y <= 0.f ? 0.f : y;
    const float v = ct_bf(ct_f2bf(yp));
    float t = limit * tanhf(v / limit);
    if (rround) t = ct_bf(ct_f2bf(t));
    return ct_bf(ct_f2bf(t * t));
}
__device__ __forceinline__ uint8_t ct_f32_to_e4m3(float x) {
    if (isnan(x)) return 0x7fu;
    const uint32_t s = signbit(x) ? 0x80u : 0u;
    float a = fabsf(x);
    if (a > 448.f) a = 448.f;
    if (a == 0.f) return (uint8_t)s;
    int e = 0;
    float m = frexpf(a, &e); /* a = m * 2^e, m in [0.5, 1) */
    int exp_unbiased = e - 1;
    if (exp_unbiased < -6) {
        int q = __float2int_rn(a * 512.f);
        if (q > 7) q = 7;
        return (uint8_t)(s | (uint32_t)q);
    }
    int mant = __float2int_rn((m * 2.f - 1.f) * 8.f);
    int eb = exp_unbiased + 7;
    if (mant == 8) { mant = 0; ++eb; }
    if (eb > 15 || (eb == 15 && mant >= 7)) { eb = 15; mant = 6; }
    return (uint8_t)(s | ((uint32_t)eb << 3) | (uint32_t)mant);
}
__device__ __forceinline__ float ct_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t rb = __float_as_uint(raw);
    const uint32_t bits = rb < 0x7f000000u ? rb : 0x7f000000u;
    return __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
}

/* Streaming timeout fallback for ungated MXFP4 experts (no static LDS blow-up).
 * Uses `fb` scratch [gridDim.x][fc] floats per row (one row at a time). */
__device__ void ct_fallback_job_mxfp4(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                      uint16_t* edn, int n_embd, const int32_t* list) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0;
    const int top_k = box->top_k;
    const int n_as = n_embd / 32, n_gs = fc / 32;
    const uint8_t* W1 = (const uint8_t*)(uintptr_t)jb.gu;
    const uint8_t* W1S = (const uint8_t*)(uintptr_t)jb.gus;
    const uint8_t* W2 = (const uint8_t*)(uintptr_t)jb.dn;
    const uint8_t* W2S = (const uint8_t*)(uintptr_t)jb.dns;
    float* h = fb + (size_t)blockIdx.x * rad::kCtMaxFf;
    for (int r = 0; r < jb.n; ++r) {
        const int t = box->slot[jb.row0 + r] / top_k;
        const uint8_t* aq = (const uint8_t*)(box->aq + (size_t)t * n_embd);
        const float* as = box->as + (size_t)t * n_as;
        for (int o = tid; o < fc; o += nt) {
            float acc = 0.f;
            const uint8_t* wr = W1 + (size_t)o * (n_embd / 2);
            const uint8_t* ws = W1S + (size_t)o * n_as;
            for (int g = 0; g < n_as; ++g) {
                float s = 0.f;
                const uint8_t* wg = wr + g * 16;
                const uint8_t* ag = aq + g * 32;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = wg[i];
                    s += ct_fp8_e4m3(ag[2 * i]) * ct_e2m1(b & 15u);
                    s += ct_fp8_e4m3(ag[2 * i + 1]) * ct_e2m1(b >> 4);
                }
                acc += s * (as[g] * ct_e8m0(ws[g]));
            }
            h[o] = ct_relu2c_f32(acc, box->relu2_limit, box->relu2_round);
        }
        __syncthreads();
        /* Per-32 E4M3/UE8M0 quant in place (decode back to exact quantized float). */
        for (int g = tid; g < n_gs; g += nt) {
            float am = 0.f;
            for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(h[g * 32 + i]));
            const float sc = am > 0.f ? (box->ue8m0 ? ct_ue8m0_ceil(am * (1.f / 448.f)) : am * (1.f / 448.f)) : 1.f;
            const float isc = 1.f / sc;
            for (int i = 0; i < 32; ++i) h[g * 32 + i] = ct_fp8_e4m3(ct_f32_to_e4m3(h[g * 32 + i] * isc)) * sc;
        }
        __syncthreads();
        for (int o = tid; o < n_embd; o += nt) {
            float acc = 0.f;
            const uint8_t* wr = W2 + (size_t)o * (fc / 2);
            const uint8_t* ws = W2S + (size_t)o * n_gs;
            for (int g = 0; g < n_gs; ++g) {
                float s = 0.f;
                const uint8_t* wg = wr + g * 16;
                const float* hg = h + g * 32;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = wg[i];
                    s += hg[2 * i] * ct_e2m1(b & 15u);
                    s += hg[2 * i + 1] * ct_e2m1(b >> 4);
                }
                acc += s * ct_e8m0(ws[g]);
            }
            edn[(size_t)list[jb.row0 + r] * n_embd + o] = ct_f2bf(acc);
        }
        __syncthreads();
    }
}

/* The on-card fallback for one job: the CPU's arithmetic (gate_up, bf16, silu x up, bf16, FWHT128,
 * int8 per 128, down, bf16) by one block, reading the weights over the link. Only after a timeout.
 * Reads `box->aq` directly from L2, runs Phase B FWHT in-place inside `fb` (freeing static LDS),
 * and tiles rows by 4 to eliminate VGPR spills and scratch in `ct_merge_k`. */
__device__ void ct_fallback_job(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                uint16_t* edn, int n_embd, unsigned char* lds,
                                const int32_t* list) {
    constexpr int kFbNbE = rad::kCtFbEmbd / 128;
    constexpr int kFbNbF = rad::kCtFbFf / 128;
    constexpr int kRowTile = 4;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0, wmax = box->wmax;
    const int top_k = box->top_k, ag = box->a_group, n_as = n_embd / ag;
    const int ash = ag == 256 ? 1 : 0, nb = n_embd / 128, nbk = fc / 128;
    int8_t* s_q   = (int8_t*)lds;                                      /* [16][kCtFbFf] = 8192 B */
    float*  s_as  = (float*)(s_q + rad::kCtFbRows * rad::kCtFbFf);     /* [16][kFbNbE]  = 1280 B */
    float*  s_qs  = s_as + rad::kCtFbRows * kFbNbE;                    /* [16][kFbNbF]  =  256 B */
    int*    s_tok = (int*)(s_qs + rad::kCtFbRows * kFbNbF);            /* [16]          =   64 B */
    for (int rbase = 0; rbase < jb.n; rbase += rad::kCtFbRows) {
        const int nr = min(rad::kCtFbRows, jb.n - rbase);
        if (tid < nr) s_tok[tid] = box->slot[jb.row0 + rbase + tid] / top_k;
        __syncthreads();
        for (int r = 0; r < nr; ++r) {
            const int tk = s_tok[r];
            for (int i = tid; i < n_as; i += nt) s_as[r * kFbNbE + i] = box->as[tk * n_as + i];
        }
        __syncthreads();
        const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
        const uint16_t* WS = (const uint16_t*)(uintptr_t)jb.gus;
        for (int r0 = 0; r0 < nr; r0 += kRowTile) {
            const int rcnt = min(kRowTile, nr - r0);
            int tk_t[kRowTile] = { 0, 0, 0, 0 };
            for (int r = 0; r < rcnt; ++r) tk_t[r] = s_tok[r0 + r];
            for (int o = tid; o < 2 * fc; o += nt) {
                float acc[kRowTile] = { 0.f, 0.f, 0.f, 0.f };
                for (int b = 0; b < nb; ++b) {
                    int id[kRowTile] = { 0, 0, 0, 0 };
                    for (int c = 0; c < 8; ++c) {
                        const uint4 w16 = *(const uint4*)(W + (size_t)o * n_embd + b * 128 + c * 16);
#pragma unroll
                        for (int r = 0; r < kRowTile; ++r)
                            if (r < rcnt)
                                id[r] += ct_dot16(
                                    *(const uint4*)(box->aq + (size_t)tk_t[r] * n_embd + b * 128 + c * 16),
                                    w16);
                    }
                    const float ws = ct_bf(WS[(size_t)o * nb + b]);
#pragma unroll
                    for (int r = 0; r < kRowTile; ++r)
                        if (r < rcnt) acc[r] += (float)id[r] * (s_as[(r0 + r) * kFbNbE + (b >> ash)] * ws);
                }
                const int col = (o / fc) * wmax + (o % fc);
                for (int r = 0; r < rcnt; ++r)
                    fb[(size_t)(jb.row0 + rbase + r0 + r) * (2 * rad::kCtFbFf) + col] =
                        ct_bf(ct_f2bf(acc[r]));
            }
        }
        __syncthreads();
        /* silu x up, FWHT128 in-place inside `fb`, and quantiser, one thread a (row, 128-block). */
        for (int p = tid; p < nr * nbk; p += nt) {
            const int r = p / nbk, b0 = (p % nbk) * 128;
            float* g = fb + (size_t)(jb.row0 + rbase + r) * (2 * rad::kCtFbFf);
            float* v = g + b0;
            for (int i = 0; i < 128; ++i) {
                const float gt = g[b0 + i], up = g[wmax + b0 + i];
                v[i] = ct_bf(ct_f2bf(gt / (1.0f + __expf(-gt)) * up));
            }
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) {
                        const float x = v[j], y = v[j + h];
                        v[j] = x + y;
                        v[j + h] = x - y;
                    }
            float amax = 0.f;
            for (int i = 0; i < 128; ++i) amax = fmaxf(amax, fabsf(v[i]));
            const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
            for (int i = 0; i < 128; ++i) {
                const float c = fminf(fmaxf(v[i] * inv, -127.f), 127.f);
                s_q[r * rad::kCtFbFf + b0 + i] = (int8_t)__float2int_rn(c);
            }
            s_qs[r * kFbNbF + b0 / 128] = sc;
        }
        __syncthreads();
        const int8_t* D = (const int8_t*)(uintptr_t)jb.dn;
        const uint16_t* DS = (const uint16_t*)(uintptr_t)jb.dns;
        for (int r0 = 0; r0 < nr; r0 += kRowTile) {
            const int rcnt = min(kRowTile, nr - r0);
            for (int o = tid; o < n_embd; o += nt) {
                float acc[kRowTile] = { 0.f, 0.f, 0.f, 0.f };
                for (int b = 0; b < nbk; ++b) {
                    int id[kRowTile] = { 0, 0, 0, 0 };
                    for (int c = 0; c < 8; ++c) {
                        const uint4 w16 = *(const uint4*)(D + (size_t)o * fc + b * 128 + c * 16);
#pragma unroll
                        for (int r = 0; r < kRowTile; ++r)
                            if (r < rcnt)
                                id[r] += ct_dot16(
                                    *(const uint4*)(s_q + (r0 + r) * rad::kCtFbFf + b * 128 + c * 16),
                                    w16);
                    }
                    const float ws = ct_bf(DS[(size_t)o * nbk + b]);
#pragma unroll
                    for (int r = 0; r < kRowTile; ++r)
                        if (r < rcnt) acc[r] += (float)id[r] * (s_qs[(r0 + r) * kFbNbF + b] * ws);
                }
                for (int r = 0; r < rcnt; ++r)
                    edn[(size_t)list[jb.row0 + rbase + r0 + r] * n_embd + o] = ct_f2bf(acc[r]);
            }
        }
        __syncthreads();
    }
}

constexpr int kFbLds = rad::kCtFbRows * rad::kCtFbFf +
                       4 * rad::kCtFbRows * (rad::kCtFbEmbd / 128 + rad::kCtFbFf / 128 + 1);

__global__ __launch_bounds__(kMergeThreads) void ct_merge_k(rad::CtCtl* ctl, const uint32_t* done,
                                                          const uint16_t* plane, uint16_t* edn,
                                                          int n_embd, int check,
                                                          rad::CtStats* host_st,
                                                          const rad::CtBox* box, float* fb,
                                                          unsigned long long limit,
                                                          int max_timeouts) {
    const int n = ctl->n_list;
    if (n <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    __shared__ double s_d2[kMergeThreads / 32], s_r2[kMergeThreads / 32], s_mx[kMergeThreads / 32];
    __shared__ __attribute__((aligned(16))) unsigned char s_lds[kFbLds];
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            /* Block 0 waits for the CPU and tells the others, so every block takes the same path. */
            const uint64_t t0 = wall_clock64();
            uint64_t t1 = t0;
            while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                t1 = wall_clock64();
                if (t1 - t0 > limit) { ok = 0; break; }
                __builtin_amdgcn_s_sleep(8);
            }
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                /* Leave `ctl->in_flight = 1` so subsequent `ct_post_k` calls skip offloading until
                 * late CPU workers finish this mailbox and publish `*done == want`. */
                const unsigned long long t = ++ctl->st.timeouts;
                __hip_atomic_store(&host_st->err_layer, ctl->layer, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->fallback_jobs, (uint32_t)box->n_jobs, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->wait_ticks, (unsigned long long)(t1 - t0), __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->timeouts, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (t >= (unsigned long long)max_timeouts) {
                    __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    const int w64 = n_embd / 4;
    if (!s_ok) {
        /* Late CPU: in check mode the card already computed these rows; otherwise compute them. */
        if (check) return;
        const int nj = box->n_jobs;
        for (int j = blockIdx.x; j < nj; j += gridDim.x) {
            const rad::CtJob jb = box->jobs[j];
            if (box->fmt == rad::kCtFmtMxfp4)
                ct_fallback_job_mxfp4(box, jb, fb, edn, n_embd, ctl->list);
            else
                ct_fallback_job(box, jb, fb, edn, n_embd, s_lds, ctl->list);
        }
        return;
    }
    if (!check) {
        for (int r = blockIdx.x; r < n; r += gridDim.x) {
            const int dst_row = ctl->list[r];
            const uint64_t* src = (const uint64_t*)(plane + (size_t)r * n_embd);
            uint64_t* dst = (uint64_t*)(edn + (size_t)dst_row * n_embd);
            for (int w = threadIdx.x; w < w64; w += blockDim.x)
                dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    /* Check: one block (the launcher's grid), compare the CPU's rows with the card's. */
    double d2 = 0, r2 = 0, mx = 0;
    for (int r = 0; r < n; ++r) {
        const int dst_row = ctl->list[r];
        const uint16_t* src = plane + (size_t)r * n_embd;
        const uint16_t* ref = edn + (size_t)dst_row * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const uint16_t a = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float fa = __uint_as_float((uint32_t)a << 16);
            const float fb2 = __uint_as_float((uint32_t)ref[i] << 16);
            const double d = (double)fa - (double)fb2;
            d2 += d * d;
            r2 += (double)fb2 * fb2;
            if (fabs(d) > mx) mx = fabs(d);
        }
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        d2 += __shfl_down(d2, o, warpSize);
        r2 += __shfl_down(r2, o, warpSize);
        mx = fmax(mx, __shfl_down(mx, o, warpSize));
    }
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    if (lane == 0) { s_d2[wave] = d2; s_r2[wave] = r2; s_mx[wave] = mx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x / warpSize); ++w) {
            d2 += s_d2[w]; r2 += s_r2[w]; mx = fmax(mx, s_mx[w]);
        }
        rad::CtStats& st = ctl->st;
        st.sum_d2 += d2;
        st.sum_r2 += r2;
        if (mx > st.max_abs) st.max_abs = mx;
        st.checked_rows += (unsigned long long)n;
        __hip_atomic_store(&host_st->sum_d2, st.sum_d2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->sum_r2, st.sum_r2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->max_abs, st.max_abs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&host_st->checked_rows, st.checked_rows, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace

extern "C" int rad_ct_wall_clock_khz(int device) {
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) == hipSuccess &&
        khz > 0)
        return khz;
    return 100000;
}

extern "C" int rad_ct_pci_bus_id(int device, char* buf, int n) {
    buf[0] = 0;
    return hipDeviceGetPCIBusId(buf, n, device) == hipSuccess && buf[0] ? 0 : -1;
}

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T,
                                  int ne, void* const* map, const uint8_t* d_maps,
                                  rad::CtPools pools, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int gpu_share, int gpu_min_host,
                                  int prefill_max_exp_rows, rad::CtBalanceCfg bal,
                                  int check, rad::CtBox* box,
                                  const uint32_t* done, rad::CtCtl* ctl, int layer, int wq0,
                                  int wq1, int wmax, int fmt, float relu2_limit, int relu2_round,
                                  int ue8m0, void* stream) {
    if (ne > kPostThreads || T > rad::kCtMaxPostSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || n_embd % 16)
        return -1;
    hipLaunchKernelGGL(ct_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream, eoff, sorted,
                       inv, T, ne, map, d_maps, pools, aq, as, rows, n_embd, n_as, top_k, cap,
                       gpu_share, gpu_min_host, prefill_max_exp_rows, bal, check, box, done, ctl,
                       layer, wq0, wq1, wmax, fmt, relu2_limit, relu2_round, ue8m0);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream) {
    if (n_embd % 4 || n_embd > rad::kCtMaxEmbd) return -1;
    hipLaunchKernelGGL(ct_merge_k, dim3(check ? 1 : kMergeBlocks), dim3(kMergeThreads), 0,
                       (hipStream_t)stream, ctl, done, plane, edn, n_embd, check, host_st, box, fb,
                       limit, max_timeouts);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
