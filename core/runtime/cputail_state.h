/* cputail_state.h -- the CPU tail's host state, held by the Ctx (Ctx::ct_). See cputail.h. */
#pragma once
#include "cputail.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

struct RadCpuTail;   /* abi/rad_runtime.h */

namespace rad {

/* 64-byte aligned buffer matching AVX-512 cache-line width (no false sharing, aligned loads). */
template <typename T>
class CtAlignedBuf {
public:
    CtAlignedBuf() = default;
    ~CtAlignedBuf() { release(); }
    CtAlignedBuf(const CtAlignedBuf&) = delete;
    CtAlignedBuf& operator=(const CtAlignedBuf&) = delete;
    CtAlignedBuf(CtAlignedBuf&& o) noexcept
        : ptr_(o.ptr_), len_(o.len_), cap_(o.cap_), mmap_bytes_(o.mmap_bytes_) {
        o.ptr_ = nullptr; o.len_ = 0; o.cap_ = 0; o.mmap_bytes_ = 0;
    }
    CtAlignedBuf& operator=(CtAlignedBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_; len_ = o.len_; cap_ = o.cap_; mmap_bytes_ = o.mmap_bytes_;
            o.ptr_ = nullptr; o.len_ = 0; o.cap_ = 0; o.mmap_bytes_ = 0;
        }
        return *this;
    }
    void assign(size_t n, T val = T{}) {
        if (n > cap_) {
            release();
            if (n > 0) {
                const size_t bytes = (n * sizeof(T) + 63u) & ~size_t(63u);
                ptr_ = static_cast<T*>(std::aligned_alloc(64u, bytes));
                if (!ptr_) std::abort();
                cap_ = n;
            }
        }
        len_ = n;
        if (val == T{}) {
            if (len_ > 0) std::memset(ptr_, 0, len_ * sizeof(T));
        } else {
            for (size_t i = 0; i < len_; ++i) ptr_[i] = val;
        }
    }
    /* Allocate page-aligned anonymous memory bound to `numa_node` via SYS_mbind (MPOL_BIND,
     * falling back to MPOL_PREFERRED). Call zero() inside a pinned worker to first-touch. */
    void alloc_numa(size_t n, int numa_node = -1) {
        release();
        if (n == 0) return;
#ifdef __linux__
        const size_t raw_bytes = n * sizeof(T);
        const size_t page_bytes = (raw_bytes + 4095u) & ~size_t(4095u);
        void* p = ::mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) std::abort();
        ptr_ = static_cast<T*>(p);
        mmap_bytes_ = page_bytes;
        len_ = n;
        cap_ = n;
#ifdef SYS_mbind
        if (numa_node >= 0 && numa_node < 1024) {
            constexpr int kMaxNodes = 1024;
            constexpr int kBits = 8 * (int)sizeof(unsigned long);
            constexpr int kMpolPreferred = 1;
            constexpr int kMpolBind = 2;
            constexpr int kMpolStaticNodes = 1 << 15;
            unsigned long mask[kMaxNodes / kBits] = {};
            mask[numa_node / kBits] |= 1ul << (numa_node % kBits);
            if (::syscall(SYS_mbind, ptr_, (unsigned long)page_bytes,
                          kMpolBind | kMpolStaticNodes, mask,
                          (unsigned long)kMaxNodes + 1, 0u) != 0) {
                (void)::syscall(SYS_mbind, ptr_, (unsigned long)page_bytes,
                                kMpolPreferred | kMpolStaticNodes, mask,
                                (unsigned long)kMaxNodes + 1, 0u);
            }
        }
#else
        (void)numa_node;
#endif
#else
        (void)numa_node;
        const size_t bytes = (n * sizeof(T) + 63u) & ~size_t(63u);
        ptr_ = static_cast<T*>(std::aligned_alloc(64u, bytes));
        if (!ptr_) std::abort();
        len_ = n;
        cap_ = n;
#endif
    }
    void zero() noexcept {
        if (len_ > 0 && ptr_) std::memset(ptr_, 0, len_ * sizeof(T));
    }
    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return len_; }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }
private:
    void release() noexcept {
        if (ptr_) {
#ifdef __linux__
            if (mmap_bytes_ > 0) ::munmap(ptr_, mmap_bytes_);
            else std::free(ptr_);
#else
            std::free(ptr_);
#endif
        }
        ptr_ = nullptr;
        len_ = 0;
        cap_ = 0;
        mmap_bytes_ = 0;
    }
    T*     ptr_ = nullptr;
    size_t len_ = 0;
    size_t cap_ = 0;
    size_t mmap_bytes_ = 0;
};

/* A routed layer as the tail knows it: its class widths and whether its map is bound. */
struct CtLayer {
    std::vector<int32_t> slots;       /* the weight tables its four parts live in */
    int64_t wq[2] = { 0, 0 };
    int64_t wmax = 0;
    int64_t n_ok = 0;                 /* experts the bound map lets the CPU serve */
    int     fmt = kCtFmtI8;
    bool    bound = false;
    bool    seen = false;
    bool    d_maps_ok = false;        /* true once d_maps VRAM mirror slice is synced */
    int     unready = 0;              /* posts that found a GEMM table not made yet */
};

/* Posts a layer may wait for its tables before the rank says so. */
constexpr int kCtWaitWarn = 64;

/* Of the tables that list one weight, newest first (n of them), the oldest one made, or -1 when none
 * is: the weight's entry in a made table is kept current by the mover. */
inline int ct_pick_made(const bool* made, int n) {
    for (int i = n - 1; i >= 0; --i)
        if (made[i]) return i;
    return -1;
}

struct CtState {
    int      rank = 0;
    int      nthr = 0;
    std::vector<int> cpus;             /* default placement: worker id -> CPU (-1: unpinned); empty: none */
    int      cap = kCtMaxJobs;
    int      gpu_share = 0;            /* RADIANCE_CPU_TAIL_GPU_SHARE (0..4) */
    int      gpu_min_host = 5;         /* RADIANCE_CPU_TAIL_GPU_MIN_HOST */
    int      prefill_max_exp_rows = 0; /* RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS (>= 0) */
    CtBalanceCfg bal = ct_balance_defaults();
    int      dn_chunk = 32;            /* RADIANCE_CPUTAIL_DN_CHUNK (16/32/64/128) */
    bool     par_prep = false;         /* parallelize activation prep across workers when rows >= 2 */
    bool     defer_scratch_zero = false; /* first-touch CtAlignedBufs in pinned worker 0 */
    std::atomic<bool> scratch_ready{ false };
    int      check = 0;
    /* The reasons a layer or an expert stayed on the card that this rank has logged, a bit
     * each (ct_post_refusal's numbers, then Ctx::ct_post's and Ctx::ct_bind's own): each is
     * said once. */
    uint32_t told = 0;
    CtPools  pools{};
    /* Pinned host memory (same address on the card). */
    CtBox*    box = nullptr;
    uint32_t* done = nullptr;          /* its own 64-byte line */
    uint16_t* plane = nullptr;         /* [kCtMaxSlots][kCtMaxEmbd] bf16, by edn row */
    void**    maps = nullptr;          /* [kCtMaxLayers][kCtMaxNe][4]: table entry addresses */
    CtStats*  hst = nullptr;
    /* Device. */
    CtCtl*    ctl = nullptr;
    float*    fb = nullptr;            /* the merge fallback's gate_up rows */
    size_t    fb_floats = 0;           /* allocated capacity of fb in floats */
    uint8_t*  d_maps = nullptr;        /* [kCtMaxLayers][kCtMaxNe] VRAM servability bitmap (512 B/layer) */
    std::vector<uint8_t> h_dmaps;      /* host mirror copied to d_maps on layer bind */
    std::vector<CtLayer> layers;

    /* The workers. Thread 0 waits for the mailbox and lays out the work; all of them run it. */
    std::vector<std::thread> thr;
    bool     started = false;          /* workers spawned (at the first bound layer) */
    std::atomic<bool>        stop{ false };
    /* Set only by thread 0 right before bumping `go` on exit so helpers never deadlock at a
     * barrier during an in-flight layer and never sleep for the 1 s futex timeout on shutdown. */
    std::atomic<bool>        go_stop{ false };
    alignas(64) std::atomic<uint32_t> go{ 0 };
    /* Idle blocking: thread 0 polls the mailbox only while steps are being issued (Ctx::ct_kick);
     * past `idle_ns` without a step it sleeps on the `kick` futex, and the helpers past `idle_ns`
     * without work sleep on `go`'s. */
    alignas(64) std::atomic<uint32_t> kick{ 0 };
    std::atomic<int>      t0_sleeping{ 0 };
    /* Set by the step loop's idle branch (Ctx::ct_idle: nothing issued, everything collected, so no
     * mailbox can come), cleared by every step issued (Ctx::ct_kick). Thread 0 sleeps only after
     * the engine has been idle for idle_ns: a time since the last host event is no proof, because
     * the card can run queued work (a long prefill chunk) far past it. */
    std::atomic<int>      eng_idle{ 1 };
    std::atomic<uint64_t> idle_since_ns{ 0 };
    std::atomic<int>      sleepers{ 0 };
    std::atomic<uint64_t> last_go_ns{ 0 };
    uint64_t idle_ns = 50000000ull;
    /* RADIANCE_CPU_TAIL_TEST_STALL: one stall of rank 0's workers on this layer (default 2500 ms). */
    int      stall_layer = -1;
    uint64_t stall_after = 20000;
    int      stall_ms = 2500;
    bool     stalled = false;
    bool     dead_told = false;
    /* Shared per-engine dead flag across TP ranks of the same engine (keyed by Registry*), so one
     * engine's timeout switch-off disables its sibling ranks without poisoning unrelated engines. */
    const void* group_key = nullptr;
    std::shared_ptr<std::atomic<int>> group_dead;
    /* The merge's watchdog (wall-clock ticks) and device wall-clock rate in kHz (ticks per ms);
     * the events before the tail switches off and the events the host has reported. */
    unsigned long long wall_khz = 100000ull;
    unsigned long long limit = 200000000ull;
    int      max_timeouts = 3;
    unsigned long long told_timeouts = 0;
    /* Thread 0's futex sleeps, and those it left with a mailbox already waiting (a late wake). */
    uint64_t t0_sleeps = 0, t0_late = 0;
    alignas(64) std::atomic<uint64_t> bar{ 0 };
    alignas(64) std::atomic<uint64_t> items[3] = {};
    uint64_t base[3] = { 0, 0, 0 };
    int      n_items[3] = { 0, 0, 0 };

    /* The layer being worked (written by thread 0 before `go`). */
    int      n_jobs = 0, rows = 0, top_k = 0, layer = 0, n_embd = 0, a_group = 128;
    int      fmt = kCtFmtI8, relu2_round = 1, ue8m0 = 1;
    float    relu2_limit = 16.0f;
    int      prefill_max = 256;
    int      fuse_ab_mode = -1;        /* -1 auto, 0 off, 1 on */
    int      pf_dist = 2;
    int      pf_mode = 0;              /* RADIANCE_CPUTAIL_PF_MODE: 0=wr+8 T0, 1=intra-row T0, 2=wr+8 T1 */
    int      wide_r = 1;               /* RADIANCE_CPUTAIL_WIDE_R: 1=enable r8_2w/r16_1w, 0=R<=4 */
    bool     mx_legacy = false;        /* RADIANCE_CPU_TAIL_MX_LEGACY=1 keeps FP32 16B kernel */
    int64_t  wq[2] = { 0, 0 }, wmax = 0;
    CtJob    jobs[kCtMaxJobs];
    int32_t  job_ti[kCtMaxJobs + 1];      /* first tail index of each job */
    int32_t  item0[3][kCtMaxJobs + 1];    /* first item of each job, per phase */
    int32_t  ti_tok[kCtMaxSlots], ti_row[kCtMaxSlots], ti_job[kCtMaxSlots];
    int      n_tail = 0;

    /* Scratch: the pass's activation rows prepared for the kernels (signed codes + per-lane 128*sum(a)
     * bias so unsigned-biased weights (w ^ 0x80) never overflow int8_t(-128)), the gate_up output,
     * and the down input. */
    CtAlignedBuf<int8_t>   a_q;         /* [kCtMaxRows][kCtMaxEmbd] */
    CtAlignedBuf<int32_t>  a_bias;      /* [kCtMaxRows][kCtMaxEmbd / 8] (16 lanes per 128-block) */
    CtAlignedBuf<float>    a_sc;        /* [kCtMaxRows][kCtMaxEmbd / 128] */
    CtAlignedBuf<float>    gbuf;        /* [kCtMaxSlots][2 * kCtMaxFf] */
    CtAlignedBuf<int8_t>   q_q;         /* [kCtMaxSlots][kCtMaxFf] */
    CtAlignedBuf<int32_t>  q_bias;      /* [kCtMaxSlots][kCtMaxFf / 8] */
    CtAlignedBuf<float>    q_sc;        /* [kCtMaxSlots][kCtMaxFf / 128] */
    /* MXFP4 scratch (even/odd k-split FP32 for legacy fallback, int16 + scale for vpmaddwd). */
    CtAlignedBuf<float>    mx_a_even;   /* [kCtMaxRows][kCtMaxEmbd / 2] */
    CtAlignedBuf<float>    mx_a_odd;    /* [kCtMaxRows][kCtMaxEmbd / 2] */
    CtAlignedBuf<float>    mx_q_even;   /* [kCtMaxSlots][kCtMaxFf / 2] */
    CtAlignedBuf<float>    mx_q_odd;    /* [kCtMaxSlots][kCtMaxFf / 2] */
    CtAlignedBuf<int16_t>  mx_a16_even; /* [kCtMaxRows][kCtMaxEmbd / 2] */
    CtAlignedBuf<int16_t>  mx_a16_odd;  /* [kCtMaxRows][kCtMaxEmbd / 2] */
    CtAlignedBuf<float>    mx_a16_sc;   /* [kCtMaxRows][kCtMaxEmbd / 32] */
    CtAlignedBuf<int16_t>  mx_q16_even; /* [kCtMaxSlots][kCtMaxFf / 2] */
    CtAlignedBuf<int16_t>  mx_q16_odd;  /* [kCtMaxSlots][kCtMaxFf / 2] */
    CtAlignedBuf<float>    mx_q16_sc;   /* [kCtMaxSlots][kCtMaxFf / 32] */

    /* Counters, thread 0's. */
    uint64_t n_layers = 0, n_jobs_tot = 0, n_rows_tot = 0, bytes_tot = 0;
    double   busy_us = 0;
    uint64_t last_log_ns = 0;
};

/* One worker of the pool (cputail.cpp): `id` 0 waits for the mailbox and lays out the layer, all
 * of them compute it; returns once `stop` is set. Ctx::ct_post starts them; tests drive the pool
 * on a state of their own. Needs ct_isa() > 0 for non-empty layers (rows > 0 or n_jobs > 0). */
void ct_worker(CtState& x, int id);

/* Stops and joins all workers in `x`, waking sleeping threads without waiting for idle timeouts. */
void ct_stop_workers(CtState& x);

/* Why Ctx::ct_post leaves a layer on the card before binding it: 0 when `d` is within every limit
 * the post, the workers and the merge's on-card fallback hold a layer to, else the number of the
 * first one it breaks (1..kCtPostLimits, in ct_post's order), and with `why` a line naming that
 * limit and the values. The post says each number once a rank. */
constexpr int kCtPostLimits = 14;
int ct_post_refusal(const RadCpuTail& d, std::string* why);

/* Ctx::ct_post's record of what Ctx::ct_bind found: `all` false is a table not made yet, and the
 * layer stays unbound, to be bound at a later issue. Otherwise the layer is bound for good with
 * `n_ok` experts the CPU can serve: what decides that is declared, so it does not change. */
void ct_layer_bind(CtLayer& L, bool all, int64_t n_ok);
/* Whether the layer is posted. One whose map serves no expert is not: posting it would only take
 * the routed GEMM's fused form away and add the post and the merge, for nothing. */
inline bool ct_layer_posts(const CtLayer& L) { return L.bound && L.n_ok > 0; }

/* CPU core to pin worker `id` of `rank` (`nthr` workers per rank) to under RADIANCE_CPU_TAIL_CPU0
 * (`base`: rank r takes base + r * nthr on), or -1 to leave unpinned: also when `base < 0`, because
 * the default placement is ct_place_cpus. `ncpus > 0` is the host's online CPU count. */
int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus);

/* The kernels the workers run: 2 AVX-512 F/BW/VNNI, 1 AVX2 + FMA + AVX-VNNI (256-bit), 3 AVX2 + FMA
 * without VNNI (picked only when neither VNNI level exists), 0 none (the tail stays off).
 * RADIANCE_CPU_TAIL_ISA=avx512, avx2 (the AVX-VNNI level) or avx2-plain asks for one (0 if the host
 * lacks it). */
int ct_isa();

/* Test entry for kCtFmtMxfp4: single expert ungated w1 -> relu2_clamped -> E4M3/UE8M0 -> w2 -> bf16. */
void ct_mxfp4_expert_test(const uint8_t* w1, const uint8_t* w1s, const uint8_t* w2,
                          const uint8_t* w2s, int n_embd, int fc, const uint8_t* aq,
                          const float* as, int nr, float limit, int round, int ue8m0,
                          uint16_t* out_bf16);
/* Test helpers for bit-level AVX-512BW MXFP4 activation/relu2c/quant kernels. Returns false
 * if the host lacks AVX-512BW. */
bool ct_mx_avx512_prep_e4m3_test(const uint8_t* aq32, const float* as, int16_t* ev, int16_t* od,
                                 float* sc_out);
bool ct_mx_avx512_relu2c_32_test(const float* in32, float limit, int rround, float* out32);
bool ct_mx_avx512_quant_blk32_test(const float* hg32, int ue8m0, int16_t* ev, int16_t* od,
                                   float* sc_out);
bool ct_mx_avx512_quant_zmm_pair_test(const float* ev16, const float* od16, float am, float sc_in,
                                      int16_t* ev_out, int16_t* od_out, float* sc_out);
void ct_dot_test(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* a,
                 const float* const* asc, int nr, float* out);

/* "NUMA node of a card" from its PCI address ("0000:05:00.0"), -1 when sysfs has none. */
int ct_pci_numa_node(const std::string& bus);

/* "0-3,8,10-11" -> {0,1,2,3,8,10,11}; stops at the first malformed entry. */
std::vector<int> ct_parse_cpulist(const std::string& s);

/* What the default placement needs to know about the host. */
struct CtTopo {
    std::vector<int> allowed;        /* CPUs the process may run on (sched_getaffinity) */
    int              node = -1;      /* NUMA node of the rank's card, -1 when unknown */
    std::vector<int> node_cpus;      /* CPUs of that node */
    std::map<int,int> core;          /* cpu -> lowest CPU of its core (SMT siblings share it) */
};

/* The CPUs for the `nthr` workers of the rank that is number `slot` among the ranks sharing the
 * card's node (0 for the first). Only allowed CPUs, on the card's node when it has any, one thread
 * a core before any SMT sibling, the node's first core left to the engine's own threads when more
 * than `nthr` cores exist, and a disjoint slice per slot. Fewer than `nthr` entries are -1 (left
 * unpinned). `how` gets the reason: "node N", "node N has no allowed CPU (remote)" or "node unknown". */
std::vector<int> ct_place_cpus(const CtTopo& t, int slot, int nthr, std::string* how);

/* Worker `id` of `rank` on `cpus` (a hybrid host's core list), or -1 past its end. */
int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id);

/* Converts watchdog milliseconds (clamped to [1, 5000]) and device wall-clock kHz (fallback 100000
 * when <= 0) into device wall-clock ticks, returning the effective kHz via `*eff_khz` if non-null. */
unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz,
                                     unsigned long long* eff_khz = nullptr);

/* Per-engine shared dead flag lifecycle and poll reconciliation (isolated per `key`, or private
 * when `key == nullptr`). `ct_poll_dead` returns true once when a sibling rank switched off first. */
std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key);
void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp);
bool ct_poll_dead(CtState& x);

}  /* namespace rad */
