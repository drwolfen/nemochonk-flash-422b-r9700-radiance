/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "wtab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cctype>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>   /* _mm_monitorx / _mm_mwaitx: clang declares them here, not in immintrin.h */
#include <linux/futex.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <unordered_map>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_ct_wall_clock_khz(int) { return 100000; }
extern "C" int rad_ct_pci_bus_id(int, char*, int) { return -1; }
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int32_t*, int, int, void* const*,
                                  const uint8_t*, rad::CtPools, const int8_t*, const float*,
                                  int, int, int, int, int, int, int, int, rad::CtBalanceCfg,
                                  int, rad::CtBox*, const uint32_t*, rad::CtCtl*, int, int, int,
                                  int, int, float, int, int, void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint16_t*, uint16_t*, int,
                                   int, rad::CtStats*, const rad::CtBox*, float*,
                                   unsigned long long, int, void*) {
    return -1;
}
#endif

extern "C" void rad_dev_set_pinned_numa_override(int node);

namespace rad {

namespace {

int ct_online_numa_nodes() {
    static const int n_nodes = [] {
        int n = 0;
        for (int i = 0; i < 64; ++i) {
            std::ifstream nf("/sys/devices/system/node/node" + std::to_string(i) + "/cpulist");
            std::string ns;
            if (!std::getline(nf, ns) || ns.empty()) break;
            ++n;
        }
        return n > 0 ? n : 1;
    }();
    return n_nodes;
}

constexpr int kGuChunk = 32;     /* gate_up weight rows an item */
constexpr int kDnChunk = 64;     /* down weight rows an item */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4 us) */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

[[maybe_unused]] float env_float(const char* k, float dflt) {
    const char* v = std::getenv(k);
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const float f = std::strtof(v, &end);
    return (end != v && std::isfinite(f)) ? f : dflt;
}

bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

/* Intel's form of the same nap (WAITPKG: Tremont, Alder Lake and later): UMONITOR on the line,
 * UMWAIT in C0.2 until a store there or the TSC deadline. */
bool ct_have_waitpkg() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
    }();
    return have;
}
__attribute__((target("waitpkg"))) void ct_arm_u(const volatile void* line) {
    _umonitor(const_cast<void*>(line));
}
__attribute__((target("waitpkg"))) void ct_nap_u() { (void)_umwait(0, __rdtsc() + kNapCycles); }

void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* Waits until done() or *stop; spins a while, then naps with MWAITX on `line` (a store there wakes
 * it). Every ~1 ms of naps it asks idle(), which may block the thread on a futex (and must return
 * promptly once work can come); the handoff stays a spin while steps are in flight. */
template <class Done, class Idle>
bool ct_wait(const volatile void* line, Done done, Idle idle, const std::atomic<bool>& stop) {
    if (stop.load(std::memory_order_acquire)) return false;
    for (int i = 0; i < 4000; ++i) {
        if (done()) return true;
        _mm_pause();
    }
    if (stop.load(std::memory_order_acquire)) return false;
    const int nap = ct_have_mwaitx() ? 1 : ct_have_waitpkg() ? 2 : 0;
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            if (nap == 1) ct_arm(line); else ct_arm_u(line);
            if (done()) return true;
            if (stop.load(std::memory_order_acquire)) return false;
            if (nap == 1) ct_nap(); else ct_nap_u();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if (stop.load(std::memory_order_acquire)) return false;
        if ((k & 255u) == 0) {
            idle();
            if (stop.load(std::memory_order_acquire)) return false;
            if (done()) return true;
        }
    }
}

inline float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

/* Max scale-group count (K/32) allowed for AVX-512BW MXFP4 WRows=4 microkernel.
 * Flash-422B uses ng_e=48 (K=1536) and ng_f=112 (K=3584); default 128 enables WRows=4. */
inline int ct_wrows4_max_ng() {
    static const int v = [] {
        const char* ev = std::getenv("RADIANCE_CPUTAIL_WROWS4_MAX_NG");
        if (!ev || !*ev) return 128;
        const int x = std::atoi(ev);
        return x < 16 ? 16 : (x > 256 ? 256 : x);
    }();
    return v;
}

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

/* Signed activation codes and per-lane 128*sum(a) bias for each 128-element block (n % 128 == 0).
 * Biasing weights to unsigned (w ^ 0x80) and subtracting this per-lane bias avoids int8_t(-128)
 * negation overflow when a < 0 and w == -128 (clamp=full). */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void prep_row(const int8_t* q, int n,
                                                                     int8_t* dst_q,
                                                                     int32_t* bias) {
    const __m512i z = _mm512_setzero_si512();
    const __m512i c128 = _mm512_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        const __m512i a0 = _mm512_loadu_si512((const void*)(q + i));
        const __m512i a1 = _mm512_loadu_si512((const void*)(q + i + 64));
        _mm512_storeu_si512((void*)(dst_q + i), a0);
        _mm512_storeu_si512((void*)(dst_q + i + 64), a1);
        __m512i bsum = _mm512_dpbusd_epi32(z, c128, a0);
        bsum = _mm512_dpbusd_epi32(bsum, c128, a1);
        _mm512_storeu_si512((void*)(bias + (i / 128) * 16), bsum);
    }
}

/* out[r] = sum over nb 128-blocks of dot(a_r, w) * asc_r[b >> ash] * wsc[b], for R rows. The int8
 * product uses unsigned-biased weights (w ^ 0x80) against signed a_r (VNNI u8 x s8) minus the
 * precomputed per-lane 128*sum(a_r), exact across the full [-128, 127] x [-128, 127] range. */
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void dot_rows(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    const __m512i c80 = _mm512_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128)), c80);
        const __m512i w1 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(w + b * 128 + 64)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(aq[r] + b * 128));
            const __m512i a1 = _mm512_loadu_si512((const void*)(aq[r] + b * 128 + 64));
            const __m512i bs = _mm512_loadu_si512((const void*)(abias[r] + b * 16));
            __m512i acc = _mm512_dpbusd_epi32(z, w0, a0);
            acc = _mm512_dpbusd_epi32(acc, w1, a1);
            acc = _mm512_sub_epi32(acc, bs);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* dot_rows over any number of rows, four at a time. */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void dot_any(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same three on AVX-VNNI (VEX-encoded VPDPBUSD at 256 bits: Intel Alder Lake and later client
 * parts, Arrow Lake, Sierra Forest, and Zen 5 without AVX-512), for hosts without AVX-512 VNNI. A
 * 128-block is four 32-byte loads; its per-lane bias is 8 lanes, kept in the first half of the same
 * 16-lane slot so the buffers keep one layout. The arithmetic is the same exact u8 x s8 trick. */
__attribute__((target("avx2,fma,avxvnni"))) void prep_row_256(const int8_t* q, int n,
                                                              int8_t* dst_q, int32_t* bias) {
    const __m256i c128 = _mm256_set1_epi8((char)0x80);
    for (int i = 0; i < n; i += 128) {
        __m256i bsum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
            const __m256i a = _mm256_loadu_si256((const __m256i*)(q + i + 32 * k));
            _mm256_storeu_si256((__m256i*)(dst_q + i + 32 * k), a);
            bsum = _mm256_dpbusd_avx_epi32(bsum, c128, a);
        }
        _mm256_storeu_si256((__m256i*)(bias + (i / 128) * 16), bsum);
    }
}

__attribute__((target("avx2,fma"))) inline float hsum_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int R>
__attribute__((target("avx2,fma,avxvnni"))) inline void dot_rows_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    const __m256i c80 = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        __m256i wv[4];
        for (int k = 0; k < 4; ++k)
            wv[k] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32 * k)), c80);
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 4; ++k)
                acc = _mm256_dpbusd_avx_epi32(
                    acc, wv[k], _mm256_loadu_si256((const __m256i*)(aq[r] + b * 128 + 32 * k)));
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256((const __m256i*)(abias[r] + b * 16)));
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma,avxvnni"))) void dot_any_256(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
    const int32_t* const* abias, const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_256<4>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_256<3>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 2: dot_rows_256<2>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    case 1: dot_rows_256<1>(w, ws, nb, aq + r, abias + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* The same on plain AVX2 + FMA (no VNNI: Xeons before Cascade Lake, AMD Zen 1 to 3). Both operands
 * span the full int8 range, so neither the |w| x sign(a) form (wrong for -128 x -128) nor the biased
 * u8 form (int16 saturation in maddubs) is exact. Both sides are sign-extended to int16 and
 * multiplied pairwise with madd, which sums two products (at most 2 * 16384) into an exact int32.
 * The bias slots are not used. */
__attribute__((target("avx2,fma"))) void prep_row_avx2(const int8_t* q, int n, int8_t* dst_q) {
    std::memcpy(dst_q, q, (size_t)n);
}

template <int R>
__attribute__((target("avx2,fma"))) inline void dot_rows_avx2(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq, const float* const* asc,
    int ash, float* out) {
    __m256 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i wv[8];
        for (int k = 0; k < 8; ++k)
            wv[k] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w + b * 128 + 16 * k)));
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m256i acc = _mm256_setzero_si256();
            for (int k = 0; k < 8; ++k) {
                const __m256i av = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128((const __m128i*)(aq[r] + b * 128 + 16 * k)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv[k], av));
            }
            f[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum_256(f[r]);
}

__attribute__((target("avx2,fma"))) void dot_any_avx2(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq, const float* const* asc,
    int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_avx2<4>(w, ws, nb, aq + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_avx2<3>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 2: dot_rows_avx2<2>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 1: dot_rows_avx2<1>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* AVX-512 F/BW (Skylake-SP, no VNNI): exact full-range int8 dot via sign-extend to int16 +
 * _mm512_madd_epi16 (256-bit twice as wide -> 512-bit, no maddubs saturation, no bias slots). */
__attribute__((target("avx512f,avx512bw"))) void prep_row_avx512bw(const int8_t* q, int n,
                                                                   int8_t* dst_q) {
    std::memcpy(dst_q, q, (size_t)n);
}

template <int R>
__attribute__((target("avx512f,avx512bw"))) inline void dot_rows_avx512bw(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq, const float* const* asc,
    int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m512i wv[4];
        for (int k = 0; k < 4; ++k)
            wv[k] = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w + b * 128 + 32 * k)));
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                const __m512i av = _mm512_cvtepi8_epi16(
                    _mm256_loadu_si256((const __m256i*)(aq[r] + b * 128 + 32 * k)));
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(wv[k], av));
            }
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

__attribute__((target("avx512f,avx512bw"))) void dot_any_avx512bw(
    const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq, const float* const* asc,
    int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows_avx512bw<4>(w, ws, nb, aq + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows_avx512bw<3>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 2: dot_rows_avx512bw<2>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    case 1: dot_rows_avx512bw<1>(w, ws, nb, aq + r, asc + r, ash, out + r); break;
    default: break;
    }
}

/* ================================================================== OCP-MXFP4 (kCtFmtMxfp4)
 * Canonical row-major OCP-MXFP4: low nibble = even k, high nibble = odd k, E8M0 scale per 32 K.
 * Exact match to libref/ref_common.h:107 (e=0 -> 2^-127, e=0xff -> NaN, else 2^(e-127)) and
 * libr4d/r4d_moe_mxfp4.hip mx_relu2c_f32 + per-32 E4M3/UE8M0 activation quantization. */
inline float mx_e8m0_to_f32(uint8_t e) {
    if (e == 0xffu) return std::nanf("");
    const uint32_t bits = (e == 0u) ? 0x00400000u : ((uint32_t)e << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float mx_fp8_e4m3_decode(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    const float v = (e == 0u) ? std::ldexp((float)m * (1.0f / 8.0f), -6)
                              : std::ldexp(1.0f + (float)m * (1.0f / 8.0f), (int)e - 7);
    return s ? -v : v;
}

struct MxFp8Lut {
    float v[256];
    MxFp8Lut() {
        for (int i = 0; i < 256; ++i) v[i] = mx_fp8_e4m3_decode((uint8_t)i);
    }
};
const MxFp8Lut kMxFp8Lut;

struct MxE8m0Lut {
    float v[256];
    MxE8m0Lut() {
        for (int i = 0; i < 256; ++i) v[i] = mx_e8m0_to_f32((uint8_t)i);
    }
};
const MxE8m0Lut kMxE8m0Lut;

inline float mx_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    uint32_t rb;
    std::memcpy(&rb, &raw, 4);
    const uint32_t bits = rb < 0x7f000000u ? rb : 0x7f000000u;
    const uint32_t out = (bits + 0x7fffffu) & 0x7f800000u;
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline uint8_t mx_f32_to_e4m3(float x) {
    if (std::isnan(x)) return 0x7fu;
    const uint32_t s = std::signbit(x) ? 0x80u : 0u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a == 0.0f) return (uint8_t)s;
    int e = 0;
    const float m = std::frexp(a, &e);
    const int exp_unbiased = e - 1;
    if (exp_unbiased < -6) {
        int q = (int)std::nearbyint(a * 512.0f);
        if (q > 7) q = 7;
        return (uint8_t)(s | (uint32_t)q);
    }
    int mant = (int)std::nearbyint((m * 2.0f - 1.0f) * 8.0f);
    int eb = exp_unbiased + 7;
    if (mant == 8) { mant = 0; ++eb; }
    if (eb > 15 || (eb == 15 && mant >= 7)) { eb = 15; mant = 6; }
    return (uint8_t)(s | ((uint32_t)eb << 3) | (uint32_t)mant);
}

inline float mx_relu2c_f32(float y, float limit, int rround) {
    if (y <= 0.0f) return 0.0f;
    const float v = bfr(y);
    float t;
    if (v >= 6.5f * limit) {
        t = limit;
    } else {
        t = limit * std::tanh(v / limit);
    }
    if (rround) t = bfr(t);
    return bfr(t * t);
}

__attribute__((target("avx512f,avx512bw,fma"))) inline __m512 mx_bfr_avx512(__m512 f) {
    __m512i u = _mm512_castps_si512(f);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_and_si512(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb)),
                         _mm512_set1_epi32((int)0xffff0000u));
    return _mm512_castsi512_ps(u);
}

__attribute__((target("avx512f,avx512bw,fma"))) inline __m512 mx_tanh_pos_avx512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    /* Small-x odd polynomial (0 <= x < 0.25): max rel err < 2e-8. */
    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 ts = _mm512_fmadd_ps(x2, _mm512_set1_ps(-17.0f / 315.0f), _mm512_set1_ps(2.0f / 15.0f));
    ts = _mm512_fmadd_ps(x2, ts, _mm512_set1_ps(-1.0f / 3.0f));
    ts = _mm512_fmadd_ps(_mm512_mul_ps(x, x2), ts, x);
    /* Large-x exp(2x) via Cody-Waite range reduction (0.25 <= x < 6.5). */
    const __m512 t2 = _mm512_add_ps(x, x);
    const __m512 z = _mm512_mul_ps(t2, _mm512_set1_ps(1.4426950408889634f));
    const __m512 kf = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), t2);
    f = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f), f);
    __m512 ef = _mm512_fmadd_ps(f, _mm512_set1_ps(1.0f / 720.0f), _mm512_set1_ps(1.0f / 120.0f));
    ef = _mm512_fmadd_ps(f, ef, _mm512_set1_ps(1.0f / 24.0f));
    ef = _mm512_fmadd_ps(f, ef, _mm512_set1_ps(1.0f / 6.0f));
    ef = _mm512_fmadd_ps(f, ef, _mm512_set1_ps(0.5f));
    ef = _mm512_fmadd_ps(f, ef, one);
    ef = _mm512_fmadd_ps(f, ef, one);
    __m512i ki = _mm512_cvtps_epi32(kf);
    ki = _mm512_max_epi32(_mm512_set1_epi32(-120), _mm512_min_epi32(ki, _mm512_set1_epi32(120)));
    const __m512 pow2k = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    const __m512 e2x = _mm512_mul_ps(ef, pow2k);
    const __m512 tb = _mm512_div_ps(_mm512_sub_ps(e2x, one), _mm512_add_ps(e2x, one));
    const __mmask16 m_small = _mm512_cmp_ps_mask(x, _mm512_set1_ps(0.25f), _CMP_LT_OQ);
    return _mm512_mask_blend_ps(m_small, tb, ts);
}

__attribute__((target("avx512f,avx512bw,fma"))) inline __m512 mx_relu2c_vec16_avx512(
    __m512 y, float limit, int rround) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 lim_v = _mm512_set1_ps(limit);
    const __m512 inv_lim = _mm512_set1_ps(1.0f / limit);
    const __m512 sat_v = _mm512_set1_ps(6.5f * limit);
    const __mmask16 m_pos = _mm512_cmp_ps_mask(y, zero, _CMP_GT_OQ);
    const __m512 v = mx_bfr_avx512(_mm512_maskz_mov_ps(m_pos, y));
    __m512 t = _mm512_mul_ps(lim_v, mx_tanh_pos_avx512(_mm512_mul_ps(v, inv_lim)));
    const __mmask16 m_sat = _mm512_cmp_ps_mask(v, sat_v, _CMP_GE_OQ);
    t = _mm512_mask_blend_ps(m_sat, t, lim_v);
    if (rround) t = mx_bfr_avx512(t);
    return _mm512_maskz_mov_ps(m_pos, mx_bfr_avx512(_mm512_mul_ps(t, t)));
}

__attribute__((target("avx512f,avx512bw,fma"))) inline void mx_relu2c_32_avx512(
    const float* in32, float limit, int rround, float* out32) {
    _mm512_storeu_ps(out32, mx_relu2c_vec16_avx512(_mm512_loadu_ps(in32), limit, rround));
    _mm512_storeu_ps(out32 + 16, mx_relu2c_vec16_avx512(_mm512_loadu_ps(in32 + 16), limit, rround));
}

__attribute__((target("avx512f,avx512bw,fma"))) inline __m512 mx_decode_e4m3_u8_avx512(__m512i u) {
    const __m512i s = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x80)), 24);
    const __m512i em = _mm512_and_si512(u, _mm512_set1_epi32(0x7f));
    const __m512i norm = _mm512_or_si512(
        s, _mm512_slli_epi32(_mm512_add_epi32(em, _mm512_set1_epi32(120 << 3)), 20));
    const __m512i sub = _mm512_or_si512(
        s, _mm512_castps_si512(_mm512_mul_ps(_mm512_cvtepi32_ps(em),
                                            _mm512_set1_ps(1.0f / 512.0f))));
    const __mmask16 m_sub = _mm512_cmp_epi32_mask(em, _mm512_set1_epi32(8), _MM_CMPINT_LT);
    const __mmask16 m_nan = _mm512_cmp_epi32_mask(em, _mm512_set1_epi32(0x7f), _MM_CMPINT_EQ);
    __m512i res = _mm512_mask_blend_epi32(m_sub, norm, sub);
    res = _mm512_mask_blend_epi32(m_nan, res, _mm512_set1_epi32(0x7fc00000));
    return _mm512_castsi512_ps(res);
}

/* Bit-exact match to `v == 0.0f ? 0.0f : kMxFp8Lut.v[mx_f32_to_e4m3(v)]` for finite f32. */
__attribute__((target("avx512f,avx512bw,fma"))) inline __m512 mx_f32_to_e4m3_dec_avx512(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 max_v = _mm512_set1_ps(448.0f);
    const __m512i bits = _mm512_castps_si512(x);
    const __m512i sign = _mm512_and_si512(bits, _mm512_set1_epi32((int)0x80000000u));
    const __m512 a = _mm512_min_ps(
        _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff))), max_v);
    const __m512i abits = _mm512_castps_si512(a);
    const __m512i r = _mm512_add_epi32(_mm512_set1_epi32(0x7ffff),
                                         _mm512_and_si512(_mm512_srli_epi32(abits, 20),
                                                          _mm512_set1_epi32(1)));
    const __m512 norm = _mm512_min_ps(
        _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(abits, r),
                                             _mm512_set1_epi32((int)0xfff00000u))),
        max_v);
    const __m512i sub_q = _mm512_min_epi32(
        _mm512_cvtps_epi32(_mm512_mul_ps(a, _mm512_set1_ps(512.0f))), _mm512_set1_epi32(7));
    const __m512 sub = _mm512_mul_ps(_mm512_cvtepi32_ps(sub_q), _mm512_set1_ps(1.0f / 512.0f));
    const __mmask16 m_sub = _mm512_cmp_ps_mask(a, _mm512_set1_ps(0.015625f), _CMP_LT_OQ);
    const __m512 dec = _mm512_mask_blend_ps(m_sub, norm, sub);
    const __mmask16 m_zero = _mm512_cmp_ps_mask(a, zero, _CMP_EQ_OQ);
    return _mm512_mask_blend_ps(
        m_zero, _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(dec), sign)), zero);
}

__attribute__((target("avx512f,avx512bw"))) inline void quant_zmm_pair_to_i16_avx512bw(
    __m512 ev, __m512 od, float am, float sc_in,
    int16_t* dev, int16_t* dod, float* sc_out) {
    if (!(am > 1e-30f) || sc_in == 0.0f) {
        _mm256_storeu_si256((__m256i*)dev, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)dod, _mm256_setzero_si256());
        *sc_out = 0.0f;
        return;
    }
    /* Bit-exact IEEE-754 replacement for frexpf(am, &ex) + ldexpf(1, 15-ex) / ldexpf(1, ex-16).
     * Because am > 1e-30f, biased exponent `be` is strictly normal (>= 27). */
    uint32_t am_bits;
    std::memcpy(&am_bits, &am, 4);
    const uint32_t be = (am_bits >> 23) & 0xffu;
    float inv_f, sc_f;
    if (__builtin_expect(be != 0xffu, 1)) {
        const uint32_t inv_bits = (268u - be) << 23;
        const uint32_t sc_bits  = (be - 15u) << 23;
        std::memcpy(&inv_f, &inv_bits, 4);
        std::memcpy(&sc_f, &sc_bits, 4);
    } else {
        int ex = 0;
        std::frexpf(am, &ex);
        inv_f = std::ldexpf(1.0f, 15 - ex);
        sc_f = std::ldexpf(1.0f, ex - 16);
    }
    const __m512 inv = _mm512_set1_ps(inv_f);
    *sc_out = sc_f * sc_in;
    const __m512i qev = _mm512_cvtps_epi32(_mm512_mul_ps(ev, inv));
    const __m512i qod = _mm512_cvtps_epi32(_mm512_mul_ps(od, inv));
    _mm256_storeu_si256((__m256i*)dev, _mm512_cvtepi32_epi16(qev));
    _mm256_storeu_si256((__m256i*)dod, _mm512_cvtepi32_epi16(qod));
}

__attribute__((target("avx512f,avx512bw,fma"))) inline void mx_quant_zmm_blk32_i16_avx512bw(
    __m512 v0, __m512 v1, int ue8m0, int16_t* dev, int16_t* dod, float* sc_out) {
    const __m512i sign_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), sign_mask));
    const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), sign_mask));
    const float am = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    if (am == 0.0f) {
        _mm256_storeu_si256((__m256i*)dev, _mm256_setzero_si256());
        _mm256_storeu_si256((__m256i*)dod, _mm256_setzero_si256());
        *sc_out = 0.0f;
        return;
    }
    const float sc = ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f)) : am * (1.0f / 448.0f);
    const __m512 isc = _mm512_set1_ps(1.0f / sc);
    const __m512 q0 = mx_f32_to_e4m3_dec_avx512(_mm512_mul_ps(v0, isc));
    const __m512 q1 = mx_f32_to_e4m3_dec_avx512(_mm512_mul_ps(v1, isc));
    const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512 ev = _mm512_permutex2var_ps(q0, idx_ev, q1);
    const __m512 od = _mm512_permutex2var_ps(q0, idx_od, q1);
    const __m512 ae = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(ev), sign_mask));
    const __m512 ao = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(od), sign_mask));
    const float am2 = _mm512_reduce_max_ps(_mm512_max_ps(ae, ao));
    quant_zmm_pair_to_i16_avx512bw(ev, od, am2, sc, dev, dod, sc_out);
}

__attribute__((target("avx512f,avx512bw,fma"))) void mx_quant_blk32_i16_avx512bw(
    const float* hg, int ue8m0, int16_t* dev, int16_t* dod, float* sc_out) {
    mx_quant_zmm_blk32_i16_avx512bw(_mm512_loadu_ps(hg), _mm512_loadu_ps(hg + 16),
                                    ue8m0, dev, dod, sc_out);
}

__attribute__((target("avx512f,avx512bw,fma"))) void mx_relu2c_quant_blk32_i16_avx512bw(
    const float* raw32, float limit, int rround, int ue8m0,
    int16_t* dev, int16_t* dod, float* sc_out) {
    const __m512 v0 = mx_relu2c_vec16_avx512(_mm512_loadu_ps(raw32), limit, rround);
    const __m512 v1 = mx_relu2c_vec16_avx512(_mm512_loadu_ps(raw32 + 16), limit, rround);
    mx_quant_zmm_blk32_i16_avx512bw(v0, v1, ue8m0, dev, dod, sc_out);
}

__attribute__((target("avx512f,avx512bw,fma"))) void prep_row_mxfp4_i16_avx512bw(
    const uint8_t* aq, const float* as, int n,
    int16_t* a_even, int16_t* a_odd, float* a_sc) {
    const int ng = n / 32;
    const __m512i sign_mask = _mm512_set1_epi32(0x7fffffff);
    const __m256i shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int g = 0; g < ng; ++g) {
        const float sc_in = as[g];
        const __m256i raw = _mm256_loadu_si256((const __m256i*)(aq + (size_t)g * 32));
        const __m256i deint = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(raw, shuf), 0xD8);
        const __m512i u_ev = _mm512_cvtepu8_epi32(_mm256_castsi256_si128(deint));
        const __m512i u_od = _mm512_cvtepu8_epi32(_mm256_extracti128_si256(deint, 1));
        const __m512 ev = mx_decode_e4m3_u8_avx512(u_ev);
        const __m512 od = mx_decode_e4m3_u8_avx512(u_od);
        const __m512 ve = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(ev), sign_mask));
        const __m512 vo = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(od), sign_mask));
        const float am = _mm512_reduce_max_ps(_mm512_max_ps(ve, vo));
        quant_zmm_pair_to_i16_avx512bw(ev, od, am, sc_in, a_even + (size_t)g * 16,
                                       a_odd + (size_t)g * 16, a_sc + g);
    }
}

/* Low-register-pressure AVX-512BW MXFP4 i16*i16 -> i32 GEMV (Skylake-SP safe: NO vnni/bf16).
 * For R<=2, caches unpacked halves across WRows; for R>=3, unpacks one wr at a time and loads
 * ae/ao/sc inside the r loop so live ZMMs stay <= 26 (zero stack spills). */
template <int R, int WRows, bool OuterPf>
__attribute__((target("avx512f,avx512bw,fma"))) inline void dot_mx_i16_loreg_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    bool pf_ok, float* out, int out_stride) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask0f = _mm512_set1_epi8(0x0f);
    __m512 f[WRows][R];
    for (int wr = 0; wr < WRows; ++wr)
        for (int r = 0; r < R; ++r) f[wr][r] = _mm512_setzero_ps();

    if constexpr (OuterPf) {
        if (pf_ok) {
            for (int wr = 0; wr < WRows; ++wr)
                _mm_prefetch((const char*)(s0 + (int64_t)(wr + WRows) * ss), _MM_HINT_T0);
        }
    }

    int g = 0;
    if constexpr (R >= 3) {
        /* Process 32 bytes (2 blocks) per step so GCC cannot hoist two halves of activations
         * across wr and live ZMMs stay well below 32 (zero stack spills even at R=4, WRows=4). */
        const __m256i lut256 = _mm256_broadcastsi128_si256(
            _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
        const __m256i mask0f256 = _mm256_set1_epi8(0x0f);
        for (; g + 2 <= ng; g += 2) {
            for (int r = 0; r < R; ++r) {
                const __m512i ae = _mm512_loadu_si512(a_ev[r] + (size_t)g * 16);
                const __m512i ao = _mm512_loadu_si512(a_od[r] + (size_t)g * 16);
                const float as0 = a_sc[r][g], as1 = a_sc[r][g + 1];
                for (int wr = 0; wr < WRows; ++wr) {
                    if constexpr (OuterPf) {
                        if (pf_ok && r == 0 && ((g & 2) == 0))
                            _mm_prefetch((const char*)(w0 + (int64_t)(wr + WRows) * ws + (int64_t)g * 16),
                                         _MM_HINT_T0);
                    }
                    const __m256i rh = _mm256_loadu_si256(
                        (const __m256i*)(w0 + (int64_t)wr * ws + (int64_t)g * 16));
                    const __m512i we = _mm512_cvtepi8_epi16(
                        _mm256_shuffle_epi8(lut256, _mm256_and_si256(rh, mask0f256)));
                    const __m512i wo = _mm512_cvtepi8_epi16(
                        _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(rh, 4), mask0f256)));
                    const uint8_t* sg = s0 + (int64_t)wr * ss + g;
                    const __m512 sv = _mm512_mask_mov_ps(
                        _mm512_set1_ps(kMxE8m0Lut.v[sg[0]] * as0), (__mmask16)0xFF00u,
                        _mm512_set1_ps(kMxE8m0Lut.v[sg[1]] * as1));
                    const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                       _mm512_madd_epi16(wo, ao));
                    f[wr][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sv, f[wr][r]);
                }
            }
        }
    } else for (; g + 4 <= ng; g += 4) {
        {
            __m512i lo[WRows], hi[WRows];
            for (int wr = 0; wr < WRows; ++wr) {
                if constexpr (OuterPf) {
                    if (pf_ok)
                        _mm_prefetch((const char*)(w0 + (int64_t)(wr + WRows) * ws + (int64_t)g * 16), _MM_HINT_T0);
                }
                const __m512i raw = _mm512_loadu_si512(w0 + (int64_t)wr * ws + (int64_t)g * 16);
                lo[wr] = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask0f));
                hi[wr] = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
            }
            /* Half 0: blocks (g, g+1) */
            {
                __m512i ae[R], ao[R];
                __m512 sc[R];
                for (int r = 0; r < R; ++r) {
                    ae[r] = _mm512_loadu_si512(a_ev[r] + (size_t)g * 16);
                    ao[r] = _mm512_loadu_si512(a_od[r] + (size_t)g * 16);
                    if constexpr (R > 1) {
                        sc[r] = _mm512_mask_mov_ps(_mm512_set1_ps(a_sc[r][g]), (__mmask16)0xFF00u,
                                                   _mm512_set1_ps(a_sc[r][g + 1]));
                    }
                }
                for (int wr = 0; wr < WRows; ++wr) {
                    const __m512i we = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(lo[wr]));
                    const __m512i wo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(hi[wr]));
                    const uint8_t* sg = s0 + (int64_t)wr * ss + g;
                    if constexpr (R == 1) {
                        const __m512 sv = _mm512_mask_mov_ps(
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[0]] * a_sc[0][g]), (__mmask16)0xFF00u,
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[1]] * a_sc[0][g + 1]));
                        const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae[0]),
                                                           _mm512_madd_epi16(wo, ao[0]));
                        f[wr][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sv, f[wr][0]);
                    } else {
                        const __m512 wsv = _mm512_mask_mov_ps(
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[0]]), (__mmask16)0xFF00u,
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[1]]));
                        for (int r = 0; r < R; ++r) {
                            const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae[r]),
                                                               _mm512_madd_epi16(wo, ao[r]));
                            f[wr][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc[r]),
                                                       f[wr][r]);
                        }
                    }
                }
            }
            /* Half 1: blocks (g+2, g+3) */
            {
                __m512i ae[R], ao[R];
                __m512 sc[R];
                for (int r = 0; r < R; ++r) {
                    ae[r] = _mm512_loadu_si512(a_ev[r] + (size_t)(g + 2) * 16);
                    ao[r] = _mm512_loadu_si512(a_od[r] + (size_t)(g + 2) * 16);
                    if constexpr (R > 1) {
                        sc[r] = _mm512_mask_mov_ps(_mm512_set1_ps(a_sc[r][g + 2]), (__mmask16)0xFF00u,
                                                   _mm512_set1_ps(a_sc[r][g + 3]));
                    }
                }
                for (int wr = 0; wr < WRows; ++wr) {
                    const __m512i we = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(lo[wr], 1));
                    const __m512i wo = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(hi[wr], 1));
                    const uint8_t* sg = s0 + (int64_t)wr * ss + g + 2;
                    if constexpr (R == 1) {
                        const __m512 sv = _mm512_mask_mov_ps(
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[0]] * a_sc[0][g + 2]), (__mmask16)0xFF00u,
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[1]] * a_sc[0][g + 3]));
                        const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae[0]),
                                                           _mm512_madd_epi16(wo, ao[0]));
                        f[wr][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sv, f[wr][0]);
                    } else {
                        const __m512 wsv = _mm512_mask_mov_ps(
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[0]]), (__mmask16)0xFF00u,
                            _mm512_set1_ps(kMxE8m0Lut.v[sg[1]]));
                        for (int r = 0; r < R; ++r) {
                            const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae[r]),
                                                               _mm512_madd_epi16(wo, ao[r]));
                            f[wr][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc[r]),
                                                       f[wr][r]);
                        }
                    }
                }
            }
        }
    }
    /* Scalar tail if ng % 4 != 0 (never hit for K=768, 2048, 3584, 7168). */
    float tail_acc[WRows][R] = {};
    for (; g < ng; ++g) {
        static const int8_t kI8[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
        for (int wr = 0; wr < WRows; ++wr) {
            const uint8_t* wg = w0 + (int64_t)wr * ws + (int64_t)g * 16;
            const float ws_f = mx_e8m0_to_f32(s0[(int64_t)wr * ss + g]);
            for (int r = 0; r < R; ++r) {
                int32_t s = 0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = wg[i];
                    s += (int32_t)kI8[b & 15u] * a_ev[r][(size_t)g * 16 + i] +
                         (int32_t)kI8[b >> 4] * a_od[r][(size_t)g * 16 + i];
                }
                tail_acc[wr][r] += (float)s * (ws_f * a_sc[r][g]);
            }
        }
    }
    for (int wr = 0; wr < WRows; ++wr)
        for (int r = 0; r < R; ++r)
            out[wr * out_stride + r] = _mm512_reduce_add_ps(f[wr][r]) + tail_acc[wr][r];
}

template <int WRows>
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_nw_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    int nr, bool pf_ok, float* out_base, int out_stride) {
    int r = 0;
    for (; r + 4 <= nr; r += 4)
        dot_mx_i16_loreg_avx512bw<4, WRows, true>(
            w0, ws, s0, ss, ng, a_ev + r, a_od + r, a_sc + r, pf_ok && (r == 0), out_base + r, out_stride);
    switch (nr - r) {
    case 3:
        dot_mx_i16_loreg_avx512bw<3, WRows, true>(
            w0, ws, s0, ss, ng, a_ev + r, a_od + r, a_sc + r, pf_ok && (r == 0), out_base + r, out_stride);
        break;
    case 2:
        dot_mx_i16_loreg_avx512bw<2, WRows, true>(
            w0, ws, s0, ss, ng, a_ev + r, a_od + r, a_sc + r, pf_ok && (r == 0), out_base + r, out_stride);
        break;
    case 1:
        dot_mx_i16_loreg_avx512bw<1, WRows, true>(
            w0, ws, s0, ss, ng, a_ev + r, a_od + r, a_sc + r, pf_ok && (r == 0), out_base + r, out_stride);
        break;
    default: break;
    }
}

/* Static zero activation padding so nr=5..7 and nr=9..15 run through r8_2w/r16_1w in one pass. */
static_assert(kCtMaxFf >= kCtMaxEmbd, "zero activation buffer must cover both n_embd and ff");
alignas(64) const int16_t kZeroMxI16[kCtMaxFf / 2] = {};
alignas(64) const float   kZeroMxF32[kCtMaxFf / 32] = {};

/* Specialized R=2, WRows=6 AVX-512BW MXFP4 microkernel (12 f + 16 = 28 ZMM, 0 spills,
 * 1.5x activation reuse vs WRows=4). */
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_r2_6w_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    bool pf_ok, float* out, int out_stride) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i mask0f256 = _mm256_set1_epi8(0x0f);
    __m512 f[6][2];
    for (int wr = 0; wr < 6; ++wr) {
        f[wr][0] = _mm512_setzero_ps();
        f[wr][1] = _mm512_setzero_ps();
    }
    if (pf_ok) {
        for (int wr = 0; wr < 6; ++wr)
            _mm_prefetch((const char*)(s0 + (int64_t)(wr + 6) * ss), _MM_HINT_T0);
    }
    int g = 0;
    for (; g + 2 <= ng; g += 2) {
        for (int r = 0; r < 2; ++r) {
            const __m512i ae = _mm512_loadu_si512(a_ev[r] + (size_t)g * 16);
            const __m512i ao = _mm512_loadu_si512(a_od[r] + (size_t)g * 16);
            const float as0 = a_sc[r][g], as1 = a_sc[r][g + 1];
            for (int wr = 0; wr < 6; ++wr) {
                if (pf_ok && r == 0 && ((g & 2) == 0))
                    _mm_prefetch((const char*)(w0 + (int64_t)(wr + 6) * ws + (int64_t)g * 16), _MM_HINT_T0);
                const __m256i rh = _mm256_loadu_si256(
                    (const __m256i*)(w0 + (int64_t)wr * ws + (int64_t)g * 16));
                const __m512i we = _mm512_cvtepi8_epi16(
                    _mm256_shuffle_epi8(lut256, _mm256_and_si256(rh, mask0f256)));
                const __m512i wo = _mm512_cvtepi8_epi16(
                    _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(rh, 4), mask0f256)));
                const uint8_t* sg = s0 + (int64_t)wr * ss + g;
                const __m512 sv = _mm512_mask_mov_ps(
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[0]] * as0), (__mmask16)0xFF00u,
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[1]] * as1));
                const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                   _mm512_madd_epi16(wo, ao));
                f[wr][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sv, f[wr][r]);
            }
        }
    }
    float tail_acc[6][2] = {};
    for (; g < ng; ++g) {
        static const int8_t kI8[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
        for (int wr = 0; wr < 6; ++wr) {
            const uint8_t* wg = w0 + (int64_t)wr * ws + (int64_t)g * 16;
            const float ws_f = kMxE8m0Lut.v[s0[(int64_t)wr * ss + g]];
            for (int r = 0; r < 2; ++r) {
                int32_t s = 0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = wg[i];
                    s += (int32_t)kI8[b & 15u] * a_ev[r][(size_t)g * 16 + i] +
                         (int32_t)kI8[b >> 4] * a_od[r][(size_t)g * 16 + i];
                }
                tail_acc[wr][r] += (float)s * (ws_f * a_sc[r][g]);
            }
        }
    }
    for (int wr = 0; wr < 6; ++wr) {
        out[wr * out_stride]     = _mm512_reduce_add_ps(f[wr][0]) + tail_acc[wr][0];
        out[wr * out_stride + 1] = _mm512_reduce_add_ps(f[wr][1]) + tail_acc[wr][1];
    }
}

/* Unpack-once-per-K-tile AVX-512BW MXFP4 GEMV for nr in [1, 32] (used for nr=17..32 so weights
 * are read and unpacked exactly once per output column, with L1-resident unpacked tile and zero
 * ZMM spills). */
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_rn_1w_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    int nr, bool pf_ok, float* out) {
    constexpr int kTile = 32;  /* 32 blocks = 1024 weights -> 2 KiB we + 2 KiB wo in L1 */
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask0f = _mm512_set1_epi8(0x0f);
    alignas(64) int16_t we_tile[kTile * 16];
    alignas(64) int16_t wo_tile[kTile * 16];
    alignas(64) float   ws_tile[kTile];
    for (int r = 0; r < nr; ++r) out[r] = 0.0f;
    if (pf_ok)
        _mm_prefetch((const char*)(s0 + ss), _MM_HINT_T0);
    for (int g0 = 0; g0 < ng; g0 += kTile) {
        const int g1 = (g0 + kTile < ng) ? (g0 + kTile) : ng;
        const int tlen = g1 - g0;
        int t = 0;
        for (; t + 4 <= tlen; t += 4) {
            const int g = g0 + t;
            if (pf_ok)
                _mm_prefetch((const char*)(w0 + ws + (int64_t)g * 16), _MM_HINT_T0);
            const __m512i raw = _mm512_loadu_si512(w0 + (int64_t)g * 16);
            const __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask0f));
            const __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
            _mm512_store_si512(we_tile + t * 16, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(lo)));
            _mm512_store_si512(wo_tile + t * 16, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(hi)));
            _mm512_store_si512(we_tile + (t + 2) * 16, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(lo, 1)));
            _mm512_store_si512(wo_tile + (t + 2) * 16, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(hi, 1)));
            ws_tile[t]     = kMxE8m0Lut.v[s0[g]];
            ws_tile[t + 1] = kMxE8m0Lut.v[s0[g + 1]];
            ws_tile[t + 2] = kMxE8m0Lut.v[s0[g + 2]];
            ws_tile[t + 3] = kMxE8m0Lut.v[s0[g + 3]];
        }
        const int t_vec = t;
        for (int r0 = 0; r0 < nr; r0 += 16) {
            const int rcnt = (nr - r0 < 16) ? (nr - r0) : 16;
            __m512 f[16];
            for (int r = 0; r < rcnt; ++r) f[r] = _mm512_setzero_ps();
            for (int tv = 0; tv < t_vec; tv += 2) {
                const int g = g0 + tv;
                const __m512i we = _mm512_load_si512(we_tile + tv * 16);
                const __m512i wo = _mm512_load_si512(wo_tile + tv * 16);
                const __m512 wsv = _mm512_mask_mov_ps(
                    _mm512_set1_ps(ws_tile[tv]), (__mmask16)0xFF00u,
                    _mm512_set1_ps(ws_tile[tv + 1]));
                for (int r = 0; r < rcnt; ++r) {
                    const int rr = r0 + r;
                    const __m512i ae = _mm512_loadu_si512(a_ev[rr] + (size_t)g * 16);
                    const __m512i ao = _mm512_loadu_si512(a_od[rr] + (size_t)g * 16);
                    const __m512 sc = _mm512_mask_mov_ps(
                        _mm512_set1_ps(a_sc[rr][g]), (__mmask16)0xFF00u,
                        _mm512_set1_ps(a_sc[rr][g + 1]));
                    const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                       _mm512_madd_epi16(wo, ao));
                    f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc), f[r]);
                }
            }
            for (int r = 0; r < rcnt; ++r) out[r0 + r] += _mm512_reduce_add_ps(f[r]);
        }
        /* Scalar tail when tlen % 4 != 0 (only possible on the final tile when ng % 4 != 0). */
        for (; t < tlen; ++t) {
            static const int8_t kI8[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
            const int g = g0 + t;
            const uint8_t* wg = w0 + (int64_t)g * 16;
            const float ws_f = kMxE8m0Lut.v[s0[g]];
            for (int r = 0; r < nr; ++r) {
                int32_t s = 0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = wg[i];
                    s += (int32_t)kI8[b & 15u] * a_ev[r][(size_t)g * 16 + i] +
                         (int32_t)kI8[b >> 4] * a_od[r][(size_t)g * 16 + i];
                }
                out[r] += (float)s * (ws_f * a_sc[r][g]);
            }
        }
    }
}

/* Convenience entry point for nr in [17, 24] (unpack-once-per-K-tile). */
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_r24_1w_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    int nr, bool pf_ok, float* out) {
    dot_mx_i16_rn_1w_avx512bw(w0, ws, s0, ss, ng, a_ev, a_od, a_sc, nr, pf_ok, out);
}

/* Wide-R AVX-512BW MXFP4 microkernel (R=8, WRows=2): unpacks each weight row once across 8
 * activations (2x fewer weight reads/unpacks vs R=4). Live ZMM <= 26 (zero stack spills). */
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_r8_2w_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    bool pf_ok, float* out, int out_stride) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask0f = _mm512_set1_epi8(0x0f);
    __m512 f0[8], f1[8];
    for (int r = 0; r < 8; ++r) { f0[r] = _mm512_setzero_ps(); f1[r] = _mm512_setzero_ps(); }
    if (pf_ok) {
        _mm_prefetch((const char*)(s0 + (int64_t)2 * ss), _MM_HINT_T0);
        _mm_prefetch((const char*)(s0 + (int64_t)3 * ss), _MM_HINT_T0);
    }
    int g = 0;
    for (; g + 4 <= ng; g += 4) {
        for (int wr = 0; wr < 2; ++wr) {
            if (pf_ok)
                _mm_prefetch((const char*)(w0 + (int64_t)(wr + 2) * ws + (int64_t)g * 16), _MM_HINT_T0);
            const __m512i raw = _mm512_loadu_si512(w0 + (int64_t)wr * ws + (int64_t)g * 16);
            const __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask0f));
            const __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
            const uint8_t* sg = s0 + (int64_t)wr * ss + g;
            __m512* fr = (wr == 0) ? f0 : f1;
            {
                const __m512i we = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(lo));
                const __m512i wo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(hi));
                const __m512 wsv = _mm512_mask_mov_ps(
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[0]]), (__mmask16)0xFF00u,
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[1]]));
                for (int r = 0; r < 8; ++r) {
                    const __m512i ae = _mm512_loadu_si512(a_ev[r] + (size_t)g * 16);
                    const __m512i ao = _mm512_loadu_si512(a_od[r] + (size_t)g * 16);
                    const __m512 sc = _mm512_mask_mov_ps(_mm512_set1_ps(a_sc[r][g]), (__mmask16)0xFF00u,
                                                         _mm512_set1_ps(a_sc[r][g + 1]));
                    const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                       _mm512_madd_epi16(wo, ao));
                    fr[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc), fr[r]);
                }
            }
            {
                const __m512i we = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(lo, 1));
                const __m512i wo = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(hi, 1));
                const __m512 wsv = _mm512_mask_mov_ps(
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[2]]), (__mmask16)0xFF00u,
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[3]]));
                for (int r = 0; r < 8; ++r) {
                    const __m512i ae = _mm512_loadu_si512(a_ev[r] + (size_t)(g + 2) * 16);
                    const __m512i ao = _mm512_loadu_si512(a_od[r] + (size_t)(g + 2) * 16);
                    const __m512 sc = _mm512_mask_mov_ps(_mm512_set1_ps(a_sc[r][g + 2]), (__mmask16)0xFF00u,
                                                         _mm512_set1_ps(a_sc[r][g + 3]));
                    const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                       _mm512_madd_epi16(wo, ao));
                    fr[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc), fr[r]);
                }
            }
        }
    }
    float tail0[8] = {}, tail1[8] = {};
    for (; g < ng; ++g) {
        static const int8_t kI8[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
        for (int wr = 0; wr < 2; ++wr) {
            const uint8_t* wg = w0 + (int64_t)wr * ws + (int64_t)g * 16;
            const float ws_f = kMxE8m0Lut.v[s0[(int64_t)wr * ss + g]];
            float* tl = (wr == 0) ? tail0 : tail1;
            for (int r = 0; r < 8; ++r) {
                int32_t s = 0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = wg[i];
                    s += (int32_t)kI8[b & 15u] * a_ev[r][(size_t)g * 16 + i] +
                         (int32_t)kI8[b >> 4] * a_od[r][(size_t)g * 16 + i];
                }
                tl[r] += (float)s * (ws_f * a_sc[r][g]);
            }
        }
    }
    for (int r = 0; r < 8; ++r) {
        out[r] = _mm512_reduce_add_ps(f0[r]) + tail0[r];
        out[out_stride + r] = _mm512_reduce_add_ps(f1[r]) + tail1[r];
    }
}

/* Wide-R AVX-512BW MXFP4 microkernel (R=16, WRows=1): unpacks each weight row once across 16
 * activations (4x fewer weight reads/unpacks vs R=4). Live ZMM <= 26 (zero stack spills). */
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_r16_1w_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    bool pf_ok, float* out) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask0f = _mm512_set1_epi8(0x0f);
    __m512 f[16];
    for (int r = 0; r < 16; ++r) f[r] = _mm512_setzero_ps();
    if (pf_ok)
        _mm_prefetch((const char*)(s0 + ss), _MM_HINT_T0);
    int g = 0;
    for (; g + 4 <= ng; g += 4) {
        if (pf_ok)
            _mm_prefetch((const char*)(w0 + ws + (int64_t)g * 16), _MM_HINT_T0);
        const __m512i raw = _mm512_loadu_si512(w0 + (int64_t)g * 16);
        const __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask0f));
        const __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
        const uint8_t* sg = s0 + g;
        {
            const __m512i we = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(lo));
            const __m512i wo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(hi));
            const __m512 wsv = _mm512_mask_mov_ps(
                _mm512_set1_ps(kMxE8m0Lut.v[sg[0]]), (__mmask16)0xFF00u,
                _mm512_set1_ps(kMxE8m0Lut.v[sg[1]]));
            for (int r = 0; r < 16; ++r) {
                const __m512i ae = _mm512_loadu_si512(a_ev[r] + (size_t)g * 16);
                const __m512i ao = _mm512_loadu_si512(a_od[r] + (size_t)g * 16);
                const __m512 sc = _mm512_mask_mov_ps(_mm512_set1_ps(a_sc[r][g]), (__mmask16)0xFF00u,
                                                     _mm512_set1_ps(a_sc[r][g + 1]));
                const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                   _mm512_madd_epi16(wo, ao));
                f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc), f[r]);
            }
        }
        {
            const __m512i we = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(lo, 1));
            const __m512i wo = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(hi, 1));
            const __m512 wsv = _mm512_mask_mov_ps(
                _mm512_set1_ps(kMxE8m0Lut.v[sg[2]]), (__mmask16)0xFF00u,
                _mm512_set1_ps(kMxE8m0Lut.v[sg[3]]));
            for (int r = 0; r < 16; ++r) {
                const __m512i ae = _mm512_loadu_si512(a_ev[r] + (size_t)(g + 2) * 16);
                const __m512i ao = _mm512_loadu_si512(a_od[r] + (size_t)(g + 2) * 16);
                const __m512 sc = _mm512_mask_mov_ps(_mm512_set1_ps(a_sc[r][g + 2]), (__mmask16)0xFF00u,
                                                     _mm512_set1_ps(a_sc[r][g + 3]));
                const __m512i d = _mm512_add_epi32(_mm512_madd_epi16(we, ae),
                                                   _mm512_madd_epi16(wo, ao));
                f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(wsv, sc), f[r]);
            }
        }
    }
    float tail[16] = {};
    for (; g < ng; ++g) {
        static const int8_t kI8[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
        const uint8_t* wg = w0 + (int64_t)g * 16;
        const float ws_f = kMxE8m0Lut.v[s0[g]];
        for (int r = 0; r < 16; ++r) {
            int32_t s = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = wg[i];
                s += (int32_t)kI8[b & 15u] * a_ev[r][(size_t)g * 16 + i] +
                     (int32_t)kI8[b >> 4] * a_od[r][(size_t)g * 16 + i];
            }
            tail[r] += (float)s * (ws_f * a_sc[r][g]);
        }
    }
    for (int r = 0; r < 16; ++r) out[r] = _mm512_reduce_add_ps(f[r]) + tail[r];
}

/* Helper wrappers that zero-pad nr=5..7 into r8_2w and nr=9..15 into r16_1w (single weight read). */
__attribute__((target("avx512f,avx512bw,fma"))) inline void dot_mx_i16_r8_2w_pad_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    int nr, bool pf_ok, float* out, int out_stride) {
    if (nr == 8) {
        dot_mx_i16_r8_2w_avx512bw(w0, ws, s0, ss, ng, a_ev, a_od, a_sc, pf_ok, out, out_stride);
        return;
    }
    const int16_t* pe[8];
    const int16_t* po[8];
    const float*   ps[8];
    for (int r = 0; r < 8; ++r) {
        pe[r] = r < nr ? a_ev[r] : kZeroMxI16;
        po[r] = r < nr ? a_od[r] : kZeroMxI16;
        ps[r] = r < nr ? a_sc[r] : kZeroMxF32;
    }
    float tmp[16];
    dot_mx_i16_r8_2w_avx512bw(w0, ws, s0, ss, ng, pe, po, ps, pf_ok, tmp, 8);
    for (int r = 0; r < nr; ++r) {
        out[r]              = tmp[r];
        out[out_stride + r] = tmp[8 + r];
    }
}

__attribute__((target("avx512f,avx512bw,fma"))) inline void dot_mx_i16_r16_1w_pad_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* const* a_ev, const int16_t* const* a_od, const float* const* a_sc,
    int nr, bool pf_ok, float* out) {
    if (nr == 16) {
        dot_mx_i16_r16_1w_avx512bw(w0, ws, s0, ss, ng, a_ev, a_od, a_sc, pf_ok, out);
        return;
    }
    const int16_t* pe[16];
    const int16_t* po[16];
    const float*   ps[16];
    for (int r = 0; r < 16; ++r) {
        pe[r] = r < nr ? a_ev[r] : kZeroMxI16;
        po[r] = r < nr ? a_od[r] : kZeroMxI16;
        ps[r] = r < nr ? a_sc[r] : kZeroMxF32;
    }
    float tmp[16];
    dot_mx_i16_r16_1w_avx512bw(w0, ws, s0, ss, ng, pe, po, ps, pf_ok, tmp);
    for (int r = 0; r < nr; ++r) out[r] = tmp[r];
}

/* Specialized R=1, WRows=8 AVX-512BW MXFP4 microkernel for dominant single-row decode jobs.
 * Reuses loaded activation blocks across 8 weight rows while staying ~20 ZMMs peak (zero spills).
 * PfMode: 0 = next-tile wr+8 T0 (default), 1 = intra-row g+4*pf_dist T0, 2 = next-tile wr+8 T1. */
template <int PfMode>
__attribute__((target("avx512f,avx512bw,fma"))) void dot_mx_i16_r1_8w_avx512bw(
    const uint8_t* w0, int64_t ws, const uint8_t* s0, int64_t ss, int ng,
    const int16_t* a_ev, const int16_t* a_od, const float* a_sc,
    bool pf_ok, int pf_dist, float* out) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask0f = _mm512_set1_epi8(0x0f);
    __m512 f[8];
    for (int wr = 0; wr < 8; ++wr) f[wr] = _mm512_setzero_ps();
    if constexpr (PfMode == 0) {
        if (pf_ok) {
            for (int wr = 0; wr < 8; ++wr)
                _mm_prefetch((const char*)(s0 + (int64_t)(wr + 8) * ss), _MM_HINT_T0);
        }
    } else if constexpr (PfMode == 2) {
        if (pf_ok) {
            for (int wr = 0; wr < 8; ++wr)
                _mm_prefetch((const char*)(s0 + (int64_t)(wr + 8) * ss), _MM_HINT_T1);
        }
    }
    const int pf_step = pf_dist > 0 ? pf_dist * 4 : 8;
    int g = 0;
    for (; g + 4 <= ng; g += 4) {
        const __m512i ae0 = _mm512_loadu_si512(a_ev + (size_t)g * 16);
        const __m512i ao0 = _mm512_loadu_si512(a_od + (size_t)g * 16);
        const __m512i ae1 = _mm512_loadu_si512(a_ev + (size_t)(g + 2) * 16);
        const __m512i ao1 = _mm512_loadu_si512(a_od + (size_t)(g + 2) * 16);
        const float as0 = a_sc[g], as1 = a_sc[g + 1], as2 = a_sc[g + 2], as3 = a_sc[g + 3];
        for (int wr = 0; wr < 8; ++wr) {
            if constexpr (PfMode == 0) {
                if (pf_ok)
                    _mm_prefetch((const char*)(w0 + (int64_t)(wr + 8) * ws + (int64_t)g * 16), _MM_HINT_T0);
            } else if constexpr (PfMode == 1) {
                if (g + pf_step < ng)
                    _mm_prefetch((const char*)(w0 + (int64_t)wr * ws + (int64_t)(g + pf_step) * 16), _MM_HINT_T0);
            } else if constexpr (PfMode == 2) {
                if (pf_ok)
                    _mm_prefetch((const char*)(w0 + (int64_t)(wr + 8) * ws + (int64_t)g * 16), _MM_HINT_T1);
            }
            const __m512i raw = _mm512_loadu_si512(w0 + (int64_t)wr * ws + (int64_t)g * 16);
            const __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask0f));
            const __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
            const uint8_t* sg = s0 + (int64_t)wr * ss + g;
            {
                const __m512i we = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(lo));
                const __m512i wo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(hi));
                const __m512i d0 = _mm512_add_epi32(_mm512_madd_epi16(we, ae0),
                                                    _mm512_madd_epi16(wo, ao0));
                const __m512 sv0 = _mm512_mask_mov_ps(
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[0]] * as0), (__mmask16)0xFF00u,
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[1]] * as1));
                f[wr] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), sv0, f[wr]);
            }
            {
                const __m512i we = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(lo, 1));
                const __m512i wo = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(hi, 1));
                const __m512i d1 = _mm512_add_epi32(_mm512_madd_epi16(we, ae1),
                                                    _mm512_madd_epi16(wo, ao1));
                const __m512 sv1 = _mm512_mask_mov_ps(
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[2]] * as2), (__mmask16)0xFF00u,
                    _mm512_set1_ps(kMxE8m0Lut.v[sg[3]] * as3));
                f[wr] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), sv1, f[wr]);
            }
        }
    }
    float tail_acc[8] = {};
    for (; g < ng; ++g) {
        static const int8_t kI8[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
        const float as_g = a_sc[g];
        for (int wr = 0; wr < 8; ++wr) {
            const uint8_t* wg = w0 + (int64_t)wr * ws + (int64_t)g * 16;
            const float ws_f = kMxE8m0Lut.v[s0[(int64_t)wr * ss + g]];
            int32_t s = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = wg[i];
                s += (int32_t)kI8[b & 15u] * a_ev[(size_t)g * 16 + i] +
                     (int32_t)kI8[b >> 4] * a_od[(size_t)g * 16 + i];
            }
            tail_acc[wr] += (float)s * (ws_f * as_g);
        }
    }
    for (int wr = 0; wr < 8; ++wr) out[wr] = _mm512_reduce_add_ps(f[wr]) + tail_acc[wr];
}

void prep_row_mxfp4(const uint8_t* aq, const float* as, int n, float* a_even, float* a_odd) {
    const int ng = n / 32;
    for (int g = 0; g < ng; ++g) {
        const float sc = as[g];
        const uint8_t* ag = aq + (size_t)g * 32;
        float* ev = a_even + (size_t)g * 16;
        float* od = a_odd + (size_t)g * 16;
        for (int i = 0; i < 16; ++i) {
            ev[i] = kMxFp8Lut.v[ag[2 * i]] * sc;
            od[i] = kMxFp8Lut.v[ag[2 * i + 1]] * sc;
        }
    }
}

/* Single-register LUT AVX-512F kernel (Skylake-SP safe: NO avx512vnni, NO avx512bf16). */
template <int R, int WRows>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,fma"))) inline void dot_mx_rows_avx512f(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int ng,
    const float* const* a_even, const float* const* a_odd, int pf, float* out, int out_stride) {
    static const float kE2m1Arr[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_loadu_ps(kE2m1Arr);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    __m512 acc[WRows][R];
    for (int wr = 0; wr < WRows; ++wr)
        for (int r = 0; r < R; ++r) acc[wr][r] = _mm512_setzero_ps();

    for (int g = 0; g < ng; ++g) {
        if (pf > 0 && g + pf < ng) {
            for (int wr = 0; wr < WRows; ++wr) {
                _mm_prefetch((const char*)(w0 + (int64_t)wr * w_stride + (int64_t)(g + pf) * 16),
                             _MM_HINT_T0);
            }
        }
        __m512 aev[R], aod[R];
        for (int r = 0; r < R; ++r) {
            aev[r] = _mm512_loadu_ps(a_even[r] + (size_t)g * 16);
            aod[r] = _mm512_loadu_ps(a_odd[r] + (size_t)g * 16);
        }
        for (int wr = 0; wr < WRows; ++wr) {
            const __m128i raw = _mm_loadu_si128(
                (const __m128i*)(w0 + (int64_t)wr * w_stride + (int64_t)g * 16));
            const __m512i lo = _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
            const __m512i hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
            const __m512 we = _mm512_permutexvar_ps(lo, lut);
            const __m512 wo = _mm512_permutexvar_ps(hi, lut);
            const __m512 wsc = _mm512_set1_ps(mx_e8m0_to_f32(ws0[(int64_t)wr * s_stride + g]));
            for (int r = 0; r < R; ++r) {
                __m512 s = _mm512_mul_ps(we, aev[r]);
                s = _mm512_fmadd_ps(wo, aod[r], s);
                acc[wr][r] = _mm512_fmadd_ps(s, wsc, acc[wr][r]);
            }
        }
    }
    for (int wr = 0; wr < WRows; ++wr)
        for (int r = 0; r < R; ++r)
            out[wr * out_stride + r] = _mm512_reduce_add_ps(acc[wr][r]);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,fma"))) void dot_mx_4w_avx512f(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int ng,
    const float* const* a_even, const float* const* a_odd, int nr, int pf, float* out0,
    float* out1, float* out2, float* out3) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) {
        float tmp[16];
        dot_mx_rows_avx512f<4, 4>(w0, w_stride, ws0, s_stride, ng, a_even + r, a_odd + r, pf, tmp, 4);
        for (int i = 0; i < 4; ++i) {
            out0[r + i] = tmp[i];
            out1[r + i] = tmp[4 + i];
            out2[r + i] = tmp[8 + i];
            out3[r + i] = tmp[12 + i];
        }
    }
    for (; r + 2 <= nr; r += 2) {
        float tmp[8];
        dot_mx_rows_avx512f<2, 4>(w0, w_stride, ws0, s_stride, ng, a_even + r, a_odd + r, pf, tmp, 2);
        for (int i = 0; i < 2; ++i) {
            out0[r + i] = tmp[i];
            out1[r + i] = tmp[2 + i];
            out2[r + i] = tmp[4 + i];
            out3[r + i] = tmp[6 + i];
        }
    }
    if (r < nr) {
        float tmp[4];
        dot_mx_rows_avx512f<1, 4>(w0, w_stride, ws0, s_stride, ng, a_even + r, a_odd + r, pf, tmp, 1);
        out0[r] = tmp[0];
        out1[r] = tmp[1];
        out2[r] = tmp[2];
        out3[r] = tmp[3];
    }
}

__attribute__((noinline)) inline void mx_quant_blk32_i16(const float* hg, int ue8m0, bool use512,
                               int16_t* dev, int16_t* dod, float* sc_out) {
    if (use512) {
        mx_quant_blk32_i16_avx512bw(hg, ue8m0, dev, dod, sc_out);
        return;
    }
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(hg[i]));
    if (am == 0.0f) {
        std::memset(dev, 0, 16 * sizeof(int16_t));
        std::memset(dod, 0, 16 * sizeof(int16_t));
        *sc_out = 0.0f;
        return;
    }
    const float sc = ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f)) : am * (1.0f / 448.0f);
    const float isc = 1.0f / sc;
    float ev[16], od[16];
    float am2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float v0 = hg[2 * i], v1 = hg[2 * i + 1];
        const float q0 = v0 == 0.0f ? 0.0f : kMxFp8Lut.v[mx_f32_to_e4m3(v0 * isc)];
        const float q1 = v1 == 0.0f ? 0.0f : kMxFp8Lut.v[mx_f32_to_e4m3(v1 * isc)];
        ev[i] = q0;
        od[i] = q1;
        am2 = std::max(am2, std::fabs(q0));
        am2 = std::max(am2, std::fabs(q1));
    }
    if (!(am2 > 1e-30f) || sc == 0.0f) {
        std::memset(dev, 0, 16 * sizeof(int16_t));
        std::memset(dod, 0, 16 * sizeof(int16_t));
        *sc_out = 0.0f;
    } else {
        int ex = 0;
        std::frexpf(am2, &ex);
        const float inv = std::ldexpf(1.0f, 15 - ex);
        *sc_out = std::ldexpf(1.0f, ex - 16) * sc;
        for (int i = 0; i < 16; ++i) {
            dev[i] = (int16_t)std::nearbyint(ev[i] * inv);
            dod[i] = (int16_t)std::nearbyint(od[i] * inv);
        }
    }
}

inline void mx_quant_blk32(const float* hg, int ue8m0, float* ev, float* od) {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(hg[i]));
    if (am == 0.0f) {
        std::memset(ev, 0, 16 * sizeof(float));
        std::memset(od, 0, 16 * sizeof(float));
        return;
    }
    const float sc = ue8m0 ? mx_ue8m0_ceil(am * (1.0f / 448.0f)) : am * (1.0f / 448.0f);
    const float isc = 1.0f / sc;
    for (int i = 0; i < 16; ++i) {
        const float v0 = hg[2 * i], v1 = hg[2 * i + 1];
        ev[i] = v0 == 0.0f ? 0.0f : kMxFp8Lut.v[mx_f32_to_e4m3(v0 * isc)] * sc;
        od[i] = v1 == 0.0f ? 0.0f : kMxFp8Lut.v[mx_f32_to_e4m3(v1 * isc)] * sc;
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,fma"))) void dot_mx_2w_avx512f(
    const uint8_t* w0, int64_t w_stride, const uint8_t* ws0, int64_t s_stride, int ng,
    const float* const* a_even, const float* const* a_odd, int nr, int pf, float* out0,
    float* out1) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) {
        float tmp[8];
        dot_mx_rows_avx512f<4, 2>(w0, w_stride, ws0, s_stride, ng, a_even + r, a_odd + r, pf, tmp, 4);
        for (int i = 0; i < 4; ++i) { out0[r + i] = tmp[i]; out1[r + i] = tmp[4 + i]; }
    }
    for (; r + 2 <= nr; r += 2) {
        float tmp[4];
        dot_mx_rows_avx512f<2, 2>(w0, w_stride, ws0, s_stride, ng, a_even + r, a_odd + r, pf, tmp, 2);
        for (int i = 0; i < 2; ++i) { out0[r + i] = tmp[i]; out1[r + i] = tmp[2 + i]; }
    }
    if (r < nr) {
        float tmp[2];
        dot_mx_rows_avx512f<1, 2>(w0, w_stride, ws0, s_stride, ng, a_even + r, a_odd + r, pf, tmp, 1);
        out0[r] = tmp[0];
        out1[r] = tmp[1];
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,fma"))) void dot_mx_1w_avx512f(
    const uint8_t* w0, const uint8_t* ws0, int ng, const float* const* a_even,
    const float* const* a_odd, int nr, int pf, float* out0) {
    int r = 0;
    for (; r + 4 <= nr; r += 4)
        dot_mx_rows_avx512f<4, 1>(w0, 0, ws0, 0, ng, a_even + r, a_odd + r, pf, out0 + r, 1);
    for (; r + 2 <= nr; r += 2)
        dot_mx_rows_avx512f<2, 1>(w0, 0, ws0, 0, ng, a_even + r, a_odd + r, pf, out0 + r, 1);
    if (r < nr)
        dot_mx_rows_avx512f<1, 1>(w0, 0, ws0, 0, ng, a_even + r, a_odd + r, pf, out0 + r, 1);
}

void dot_mx_1w_scalar(const uint8_t* w0, const uint8_t* ws0, int ng, const float* const* a_even,
                      const float* const* a_odd, int nr, float* out0) {
    static const float kE2m1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (int r = 0; r < nr; ++r) {
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
            float s = 0.0f;
            const uint8_t* wg = w0 + (size_t)g * 16;
            const float* ev = a_even[r] + (size_t)g * 16;
            const float* od = a_odd[r] + (size_t)g * 16;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = wg[i];
                s += kE2m1[b & 15u] * ev[i] + kE2m1[b >> 4] * od[i];
            }
            acc += s * mx_e8m0_to_f32(ws0[g]);
        }
        out0[r] = acc;
    }
}

/* The kernels the host runs (ct_isa()): 2 AVX-512 VNNI, 4 AVX-512BW, 1 AVX-VNNI, 3 plain AVX2. */
inline void prep_sel(int isa, const int8_t* q, int n, int8_t* dst_q, int32_t* bias) {
    if (isa == 2) prep_row(q, n, dst_q, bias);
    else if (isa == 4) prep_row_avx512bw(q, n, dst_q);
    else if (isa == 3) prep_row_avx2(q, n, dst_q);
    else prep_row_256(q, n, dst_q, bias);
}
inline void dot_sel(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* aq,
                    const int32_t* const* abias, const float* const* asc, int ash, int nr,
                    float* out) {
    if (isa == 2) dot_any(w, ws, nb, aq, abias, asc, ash, nr, out);
    else if (isa == 4) dot_any_avx512bw(w, ws, nb, aq, asc, ash, nr, out);
    else if (isa == 3) dot_any_avx2(w, ws, nb, aq, asc, ash, nr, out);
    else dot_any_256(w, ws, nb, aq, abias, asc, ash, nr, out);
}

struct CtGroupRegistry {
    std::mutex mu;
    std::unordered_map<const void*, std::weak_ptr<std::atomic<int>>> map;
};
CtGroupRegistry& ct_groups() {
    static auto* reg = new CtGroupRegistry();
    return *reg;
}

}  // namespace

namespace {
/* Which of the int8 form's levels the host has: [2] AVX-512 VNNI, [4] AVX-512BW (non-VNNI),
 * [1] AVX-VNNI, [3] plain AVX2. */
struct CtHostLevels {
    bool has[5] = {};
    int best() const { return has[2] ? 2 : has[4] ? 4 : has[1] ? 1 : has[3] ? 3 : 0; }
};
CtHostLevels ct_host_levels() {
    CtHostLevels h;
    h.has[4] = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    h.has[2] = h.has[4] && __builtin_cpu_supports("avx512vnni");
    unsigned a0 = 0, b0 = 0, c0 = 0, d0 = 0;
    const bool has_7_1 = __get_cpuid_count(7, 0, &a0, &b0, &c0, &d0) && a0 >= 1u;
    unsigned a = 0, b = 0, c = 0, d = 0;
    h.has[3] = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    h.has[1] = h.has[3] && has_7_1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1u);
    return h;
}
const char* ct_level_name(int level) {
    return level == 2 ? "avx512" : level == 4 ? "avx512bw" : level == 1 ? "avx2" : level == 3 ? "avx2-plain" : "none";
}
}  // namespace

int ct_isa() {
    static const int isa = [] {
        const CtHostLevels h = ct_host_levels();
        const char* want = std::getenv("RADIANCE_CPU_TAIL_ISA");
        if (!want || !*want) return h.best();
        const int ask = std::strcmp(want, "avx2") == 0         ? 1
                        : std::strcmp(want, "avx2-plain") == 0 ? 3
                        : std::strcmp(want, "avx512bw") == 0   ? 4
                        : std::strcmp(want, "avx512") == 0     ? 2
                                                               : -1;
        if (ask < 0) {
            RAD_WARN("cpu tail: RADIANCE_CPU_TAIL_ISA=%s is not a level of the int8 form (avx512, "
                     "avx512bw, avx2, avx2-plain); using the host's best, %s", want,
                     ct_level_name(h.best()));
            return h.best();
        }
        if (!h.has[ask]) {
            RAD_WARN("cpu tail: RADIANCE_CPU_TAIL_ISA=%s asks for a level this host lacks; the tail "
                     "stays off", want);
            return 0;
        }
        return ask;
    }();
    return isa;
}

namespace {
/* A level the int8 kernels run: 1, 2, 3, or 4. */
int ct_int8_level(int isa) {
    if (isa >= 1 && isa <= 4) return isa;
    static std::atomic<bool> told{false};
    const int best = ct_host_levels().best();
    if (!told.exchange(true))
        RAD_WARN("cpu tail: the int8 form has no kernel at level %d; using the host's best, %s", isa,
                 ct_level_name(best));
    return best;
}
}  // namespace

bool ct_mx_avx512_prep_e4m3_test(const uint8_t* aq32, const float* as, int16_t* ev, int16_t* od,
                                 float* sc_out) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 4) return false;
    prep_row_mxfp4_i16_avx512bw(aq32, as, 32, ev, od, sc_out);
    return true;
}

bool ct_mx_avx512_relu2c_32_test(const float* in32, float limit, int rround, float* out32) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 4) return false;
    mx_relu2c_32_avx512(in32, limit, rround, out32);
    return true;
}

bool ct_mx_avx512_quant_blk32_test(const float* hg32, int ue8m0, int16_t* ev, int16_t* od,
                                   float* sc_out) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 4) return false;
    mx_quant_blk32_i16_avx512bw(hg32, ue8m0, ev, od, sc_out);
    return true;
}

__attribute__((target("avx512f,avx512bw"))) static void ct_mx_avx512_quant_zmm_pair_impl(
    const float* ev16, const float* od16, float am, float sc_in,
    int16_t* ev_out, int16_t* od_out, float* sc_out) {
    quant_zmm_pair_to_i16_avx512bw(_mm512_loadu_ps(ev16), _mm512_loadu_ps(od16),
                                   am, sc_in, ev_out, od_out, sc_out);
}

bool ct_mx_avx512_quant_zmm_pair_test(const float* ev16, const float* od16, float am, float sc_in,
                                      int16_t* ev_out, int16_t* od_out, float* sc_out) {
    const int isa = ct_isa();
    if (isa != 2 && isa != 4) return false;
    ct_mx_avx512_quant_zmm_pair_impl(ev16, od16, am, sc_in, ev_out, od_out, sc_out);
    return true;
}

void ct_mxfp4_expert_test(const uint8_t* w1, const uint8_t* w1s, const uint8_t* w2,
                          const uint8_t* w2s, int n_embd, int fc, const uint8_t* aq,
                          const float* as, int nr, float limit, int round, int ue8m0,
                          uint16_t* out_bf16) {
    const int isa = ct_isa();
    const bool use512 = (isa == 2 || isa == 4);
    const bool use_i16 = use512 && env_int("RADIANCE_CPU_TAIL_MX_LEGACY", 0) == 0;
    const int ng_e = n_embd / 32, ng_f = fc / 32;
    if (use_i16) {
        std::vector<int16_t> ae16((size_t)nr * (n_embd / 2)), ao16((size_t)nr * (n_embd / 2));
        std::vector<float> asc16((size_t)nr * ng_e);
        std::vector<const int16_t*> aep((size_t)nr), aop((size_t)nr);
        std::vector<const float*> asp((size_t)nr);
        for (int r = 0; r < nr; ++r) {
            prep_row_mxfp4_i16_avx512bw(aq + (size_t)r * n_embd, as + (size_t)r * ng_e, n_embd,
                                        ae16.data() + (size_t)r * (n_embd / 2),
                                        ao16.data() + (size_t)r * (n_embd / 2),
                                        asc16.data() + (size_t)r * ng_e);
            aep[(size_t)r] = ae16.data() + (size_t)r * (n_embd / 2);
            aop[(size_t)r] = ao16.data() + (size_t)r * (n_embd / 2);
            asp[(size_t)r] = asc16.data() + (size_t)r * ng_e;
        }
        std::vector<float> h((size_t)nr * fc);
        std::vector<float> tmp((size_t)8 * std::max(nr, 32));
        const int64_t ws1 = n_embd / 2, ss1 = ng_e;
        for (int r0 = 0; r0 < nr; r0 += 32) {
            const int rcnt = std::min(nr - r0, 32);
            for (int n = 0; n < fc;) {
                if (rcnt == 1 && ng_e <= ct_wrows4_max_ng() && n + 8 <= fc) {
                    dot_mx_i16_r1_8w_avx512bw<0>(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                                 ng_e, aep[r0], aop[r0], asp[r0], n + 16 <= fc, 2, tmp.data());
                    for (int m = 0; m < 8; ++m)
                        h[(size_t)r0 * fc + n + m] = mx_relu2c_f32(tmp[(size_t)m], limit, round);
                    n += 8;
                } else if (rcnt == 2 && ng_e <= ct_wrows4_max_ng() && n + 6 <= fc) {
                    dot_mx_i16_r2_6w_avx512bw(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                              ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0,
                                              n + 12 <= fc, tmp.data(), 2);
                    for (int m = 0; m < 6; ++m)
                        for (int r = 0; r < 2; ++r)
                            h[(size_t)(r0 + r) * fc + n + m] = mx_relu2c_f32(tmp[(size_t)m * 2 + r], limit, round);
                    n += 6;
                } else if (rcnt >= 17) {
                    if (rcnt <= 24)
                        dot_mx_i16_r24_1w_avx512bw(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                                   ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0,
                                                   rcnt, n + 2 <= fc, tmp.data());
                    else
                        dot_mx_i16_rn_1w_avx512bw(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                                  ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0,
                                                  rcnt, n + 2 <= fc, tmp.data());
                    for (int r = 0; r < rcnt; ++r)
                        h[(size_t)(r0 + r) * fc + n] = mx_relu2c_f32(tmp[(size_t)r], limit, round);
                    ++n;
                } else if (rcnt >= 9) {
                    dot_mx_i16_r16_1w_pad_avx512bw(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                                   ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0,
                                                   rcnt, n + 2 <= fc, tmp.data());
                    for (int r = 0; r < rcnt; ++r)
                        h[(size_t)(r0 + r) * fc + n] = mx_relu2c_f32(tmp[(size_t)r], limit, round);
                    ++n;
                } else if (rcnt >= 5 && n + 2 <= fc) {
                    dot_mx_i16_r8_2w_pad_avx512bw(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                                  ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0,
                                                  rcnt, n + 4 <= fc, tmp.data(), rcnt);
                    for (int m = 0; m < 2; ++m)
                        for (int r = 0; r < rcnt; ++r)
                            h[(size_t)(r0 + r) * fc + n + m] = mx_relu2c_f32(tmp[(size_t)m * rcnt + r], limit, round);
                    n += 2;
                } else if (ng_e <= ct_wrows4_max_ng() && n + 4 <= fc) {
                    dot_mx_i16_nw_avx512bw<4>(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                              ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0, rcnt,
                                              n + 8 <= fc, tmp.data(), rcnt);
                    for (int m = 0; m < 4; ++m)
                        for (int r = 0; r < rcnt; ++r)
                            h[(size_t)(r0 + r) * fc + n + m] = mx_relu2c_f32(tmp[(size_t)m * rcnt + r], limit, round);
                    n += 4;
                } else if (n + 2 <= fc) {
                    dot_mx_i16_nw_avx512bw<2>(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                              ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0, rcnt,
                                              n + 4 <= fc, tmp.data(), rcnt);
                    for (int m = 0; m < 2; ++m)
                        for (int r = 0; r < rcnt; ++r)
                            h[(size_t)(r0 + r) * fc + n + m] = mx_relu2c_f32(tmp[(size_t)m * rcnt + r], limit, round);
                    n += 2;
                } else {
                    dot_mx_i16_nw_avx512bw<1>(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1,
                                              ng_e, aep.data() + r0, aop.data() + r0, asp.data() + r0, rcnt,
                                              n + 2 <= fc, tmp.data(), rcnt);
                    for (int r = 0; r < rcnt; ++r)
                        h[(size_t)(r0 + r) * fc + n] = mx_relu2c_f32(tmp[(size_t)r], limit, round);
                    ++n;
                }
            }
        }
        std::vector<int16_t> qe16((size_t)nr * (fc / 2)), qo16((size_t)nr * (fc / 2));
        std::vector<float> qsc16((size_t)nr * ng_f);
        std::vector<const int16_t*> qep((size_t)nr), qop((size_t)nr);
        std::vector<const float*> qsp((size_t)nr);
        for (int r = 0; r < nr; ++r) {
            for (int g = 0; g < ng_f; ++g)
                mx_quant_blk32_i16(h.data() + (size_t)r * fc + (size_t)g * 32, ue8m0, true,
                                   qe16.data() + (size_t)r * (fc / 2) + (size_t)g * 16,
                                   qo16.data() + (size_t)r * (fc / 2) + (size_t)g * 16,
                                   qsc16.data() + (size_t)r * ng_f + g);
            qep[(size_t)r] = qe16.data() + (size_t)r * (fc / 2);
            qop[(size_t)r] = qo16.data() + (size_t)r * (fc / 2);
            qsp[(size_t)r] = qsc16.data() + (size_t)r * ng_f;
        }
        const int64_t ws2 = fc / 2, ss2 = ng_f;
        for (int r0 = 0; r0 < nr; r0 += 32) {
            const int rcnt = std::min(nr - r0, 32);
            for (int n = 0; n < n_embd;) {
                if (rcnt == 1 && ng_f <= ct_wrows4_max_ng() && n + 8 <= n_embd) {
                    dot_mx_i16_r1_8w_avx512bw<0>(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                                 ng_f, qep[r0], qop[r0], qsp[r0], n + 16 <= n_embd, 2, tmp.data());
                    for (int m = 0; m < 8; ++m)
                        out_bf16[(size_t)r0 * n_embd + n + m] = rad_f32_to_bf16(tmp[(size_t)m]);
                    n += 8;
                } else if (rcnt == 2 && ng_f <= ct_wrows4_max_ng() && n + 6 <= n_embd) {
                    dot_mx_i16_r2_6w_avx512bw(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                              ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0,
                                              n + 12 <= n_embd, tmp.data(), 2);
                    for (int m = 0; m < 6; ++m)
                        for (int r = 0; r < 2; ++r)
                            out_bf16[(size_t)(r0 + r) * n_embd + n + m] = rad_f32_to_bf16(tmp[(size_t)m * 2 + r]);
                    n += 6;
                } else if (rcnt >= 17) {
                    if (rcnt <= 24)
                        dot_mx_i16_r24_1w_avx512bw(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                                   ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0,
                                                   rcnt, n + 2 <= n_embd, tmp.data());
                    else
                        dot_mx_i16_rn_1w_avx512bw(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                                  ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0,
                                                  rcnt, n + 2 <= n_embd, tmp.data());
                    for (int r = 0; r < rcnt; ++r)
                        out_bf16[(size_t)(r0 + r) * n_embd + n] = rad_f32_to_bf16(tmp[(size_t)r]);
                    ++n;
                } else if (rcnt >= 9) {
                    dot_mx_i16_r16_1w_pad_avx512bw(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                                   ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0,
                                                   rcnt, n + 2 <= n_embd, tmp.data());
                    for (int r = 0; r < rcnt; ++r)
                        out_bf16[(size_t)(r0 + r) * n_embd + n] = rad_f32_to_bf16(tmp[(size_t)r]);
                    ++n;
                } else if (rcnt >= 5 && n + 2 <= n_embd) {
                    dot_mx_i16_r8_2w_pad_avx512bw(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                                  ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0,
                                                  rcnt, n + 4 <= n_embd, tmp.data(), rcnt);
                    for (int m = 0; m < 2; ++m)
                        for (int r = 0; r < rcnt; ++r)
                            out_bf16[(size_t)(r0 + r) * n_embd + n + m] = rad_f32_to_bf16(tmp[(size_t)m * rcnt + r]);
                    n += 2;
                } else if (ng_f <= ct_wrows4_max_ng() && n + 4 <= n_embd) {
                    dot_mx_i16_nw_avx512bw<4>(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                              ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0, rcnt,
                                              n + 8 <= n_embd, tmp.data(), rcnt);
                    for (int m = 0; m < 4; ++m)
                        for (int r = 0; r < rcnt; ++r)
                            out_bf16[(size_t)(r0 + r) * n_embd + n + m] = rad_f32_to_bf16(tmp[(size_t)m * rcnt + r]);
                    n += 4;
                } else if (n + 2 <= n_embd) {
                    dot_mx_i16_nw_avx512bw<2>(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                              ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0, rcnt,
                                              n + 4 <= n_embd, tmp.data(), rcnt);
                    for (int m = 0; m < 2; ++m)
                        for (int r = 0; r < rcnt; ++r)
                            out_bf16[(size_t)(r0 + r) * n_embd + n + m] = rad_f32_to_bf16(tmp[(size_t)m * rcnt + r]);
                    n += 2;
                } else {
                    dot_mx_i16_nw_avx512bw<1>(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2,
                                              ng_f, qep.data() + r0, qop.data() + r0, qsp.data() + r0, rcnt,
                                              n + 2 <= n_embd, tmp.data(), rcnt);
                    for (int r = 0; r < rcnt; ++r)
                        out_bf16[(size_t)(r0 + r) * n_embd + n] = rad_f32_to_bf16(tmp[(size_t)r]);
                    ++n;
                }
            }
        }
        return;
    }
    std::vector<float> ae((size_t)nr * (n_embd / 2)), ao((size_t)nr * (n_embd / 2));
    std::vector<const float*> aep((size_t)nr), aop((size_t)nr);
    for (int r = 0; r < nr; ++r) {
        prep_row_mxfp4(aq + (size_t)r * n_embd, as + (size_t)r * ng_e, n_embd,
                       ae.data() + (size_t)r * (n_embd / 2),
                       ao.data() + (size_t)r * (n_embd / 2));
        aep[(size_t)r] = ae.data() + (size_t)r * (n_embd / 2);
        aop[(size_t)r] = ao.data() + (size_t)r * (n_embd / 2);
    }
    std::vector<float> h((size_t)nr * fc);
    std::vector<float> qe((size_t)nr * (fc / 2)), qo((size_t)nr * (fc / 2));
    std::vector<float> out0((size_t)nr), out1((size_t)nr), out2((size_t)nr), out3((size_t)nr);
    const int64_t ws1 = n_embd / 2, ss1 = ng_e;
    for (int n = 0; n < fc;) {
        if (use512 && nr <= 4 && n + 4 <= fc) {
            dot_mx_4w_avx512f(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1, ng_e,
                              aep.data(), aop.data(), nr, 2, out0.data(), out1.data(), out2.data(),
                              out3.data());
            for (int r = 0; r < nr; ++r) {
                h[(size_t)r * fc + n] = mx_relu2c_f32(out0[(size_t)r], limit, round);
                h[(size_t)r * fc + n + 1] = mx_relu2c_f32(out1[(size_t)r], limit, round);
                h[(size_t)r * fc + n + 2] = mx_relu2c_f32(out2[(size_t)r], limit, round);
                h[(size_t)r * fc + n + 3] = mx_relu2c_f32(out3[(size_t)r], limit, round);
            }
            n += 4;
        } else if (use512 && n + 2 <= fc) {
            dot_mx_2w_avx512f(w1 + (int64_t)n * ws1, ws1, w1s + (int64_t)n * ss1, ss1, ng_e,
                              aep.data(), aop.data(), nr, 2, out0.data(), out1.data());
            for (int r = 0; r < nr; ++r) {
                h[(size_t)r * fc + n] = mx_relu2c_f32(out0[(size_t)r], limit, round);
                h[(size_t)r * fc + n + 1] = mx_relu2c_f32(out1[(size_t)r], limit, round);
            }
            n += 2;
        } else {
            if (use512)
                dot_mx_1w_avx512f(w1 + (int64_t)n * ws1, w1s + (int64_t)n * ss1, ng_e,
                                  aep.data(), aop.data(), nr, 2, out0.data());
            else
                dot_mx_1w_scalar(w1 + (int64_t)n * ws1, w1s + (int64_t)n * ss1, ng_e,
                                 aep.data(), aop.data(), nr, out0.data());
            for (int r = 0; r < nr; ++r)
                h[(size_t)r * fc + n] = mx_relu2c_f32(out0[(size_t)r], limit, round);
            ++n;
        }
    }
    std::vector<const float*> qep((size_t)nr), qop((size_t)nr);
    for (int r = 0; r < nr; ++r) {
        for (int g = 0; g < ng_f; ++g) {
            mx_quant_blk32(h.data() + (size_t)r * fc + (size_t)g * 32, ue8m0,
                           qe.data() + (size_t)r * (fc / 2) + (size_t)g * 16,
                           qo.data() + (size_t)r * (fc / 2) + (size_t)g * 16);
        }
        qep[(size_t)r] = qe.data() + (size_t)r * (fc / 2);
        qop[(size_t)r] = qo.data() + (size_t)r * (fc / 2);
    }
    const int64_t ws2 = fc / 2, ss2 = ng_f;
    for (int n = 0; n < n_embd;) {
        if (use512 && nr <= 4 && n + 4 <= n_embd) {
            dot_mx_4w_avx512f(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2, ng_f,
                              qep.data(), qop.data(), nr, 2, out0.data(), out1.data(), out2.data(),
                              out3.data());
            for (int r = 0; r < nr; ++r) {
                out_bf16[(size_t)r * n_embd + n] = rad_f32_to_bf16(out0[(size_t)r]);
                out_bf16[(size_t)r * n_embd + n + 1] = rad_f32_to_bf16(out1[(size_t)r]);
                out_bf16[(size_t)r * n_embd + n + 2] = rad_f32_to_bf16(out2[(size_t)r]);
                out_bf16[(size_t)r * n_embd + n + 3] = rad_f32_to_bf16(out3[(size_t)r]);
            }
            n += 4;
        } else if (use512 && n + 2 <= n_embd) {
            dot_mx_2w_avx512f(w2 + (int64_t)n * ws2, ws2, w2s + (int64_t)n * ss2, ss2, ng_f,
                              qep.data(), qop.data(), nr, 2, out0.data(), out1.data());
            for (int r = 0; r < nr; ++r) {
                out_bf16[(size_t)r * n_embd + n] = rad_f32_to_bf16(out0[(size_t)r]);
                out_bf16[(size_t)r * n_embd + n + 1] = rad_f32_to_bf16(out1[(size_t)r]);
            }
            n += 2;
        } else {
            if (use512)
                dot_mx_1w_avx512f(w2 + (int64_t)n * ws2, w2s + (int64_t)n * ss2, ng_f,
                                  qep.data(), qop.data(), nr, 2, out0.data());
            else
                dot_mx_1w_scalar(w2 + (int64_t)n * ws2, w2s + (int64_t)n * ss2, ng_f,
                                 qep.data(), qop.data(), nr, out0.data());
            for (int r = 0; r < nr; ++r)
                out_bf16[(size_t)r * n_embd + n] = rad_f32_to_bf16(out0[(size_t)r]);
            ++n;
        }
    }
}

void ct_dot_test(int isa, const int8_t* w, const uint16_t* ws, int nb, const int8_t* const* a,
                 const float* const* asc, int nr, float* out) {
    isa = ct_int8_level(isa);
    std::vector<int8_t> q((size_t)nr * nb * 128);
    std::vector<int32_t> bias((size_t)nr * nb * 16);
    std::vector<const int8_t*> aq((size_t)nr);
    std::vector<const int32_t*> ab((size_t)nr);
    for (int r = 0; r < nr; ++r) {
        aq[(size_t)r] = q.data() + (size_t)r * nb * 128;
        ab[(size_t)r] = bias.data() + (size_t)r * nb * 16;
        prep_sel(isa, a[r], nb * 128, q.data() + (size_t)r * nb * 128, bias.data() + (size_t)r * nb * 16);
    }
    dot_sel(isa, w, ws, nb, aq.data(), ab.data(), asc, 0, nr, out);
}

std::vector<int> ct_parse_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') break;
        long lo = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') lo = lo * 10 + (s[i++] - '0');
        long hi = lo;
        if (i < s.size() && s[i] == '-') {
            ++i;
            hi = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') hi = hi * 10 + (s[i++] - '0');
        }
        if (hi < lo || hi >= CPU_SETSIZE) break;
        for (long c = lo; c <= hi; ++c) out.push_back((int)c);
    }
    return out;
}

int ct_worker_cpu_list(const std::vector<int>& cpus, int rank, int nthr, int id) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    const int64_t k = (int64_t)rank * nthr + id;
    return k < (int64_t)cpus.size() ? cpus[(size_t)k] : -1;
}

int ct_pci_numa_node(const std::string& bus) {
    if (bus.empty()) return -1;
    std::string b = bus;
    for (char& ch : b) ch = (char)std::tolower((unsigned char)ch);
    std::ifstream f("/sys/bus/pci/devices/" + b + "/numa_node");
    int n = -1;
    if (!(f >> n) || n < 0) return -1;
    return n;
}

std::vector<int> ct_place_cpus(const CtTopo& t, int slot, int nthr, std::string* how) {
    std::vector<int> out((size_t)std::max(nthr, 0), -1);
    std::vector<int> pool;
    char buf[160];
    if (t.node >= 0) {
        for (int c : t.allowed)
            if (std::find(t.node_cpus.begin(), t.node_cpus.end(), c) != t.node_cpus.end()) pool.push_back(c);
        if (pool.empty()) {
            pool = t.allowed;
            std::snprintf(buf, sizeof buf, "node %d has no allowed CPU, so remote", t.node);
        } else {
            std::snprintf(buf, sizeof buf, "node %d of the card", t.node);
        }
    } else {
        pool = t.allowed;
        std::snprintf(buf, sizeof buf, "card node unknown, all allowed CPUs");
    }
    if (how) *how = buf;
    std::sort(pool.begin(), pool.end());
    auto core_of = [&](int c) { auto it = t.core.find(c); return it == t.core.end() ? c : it->second; };
    std::vector<int> first, rest;   /* one thread a core, then the siblings */
    std::vector<int> seen;
    for (int c : pool) {
        const int k = core_of(c);
        if (std::find(seen.begin(), seen.end(), k) == seen.end()) { seen.push_back(k); first.push_back(c); }
        else rest.push_back(c);
    }
    if (slot < 0 || nthr <= 0) return out;
    /* The first core stays with the engine's own threads, as the old scheme left CPU 8r. */
    if ((int)first.size() > nthr) first.erase(first.begin());
    std::vector<int> order = first;
    order.insert(order.end(), rest.begin(), rest.end());
    for (int i = 0; i < nthr; ++i) {
        const int64_t k = (int64_t)slot * nthr + i;
        if (k < (int64_t)order.size()) out[(size_t)i] = order[(size_t)k];
    }
    return out;
}

namespace {
/* A hybrid Intel host lists its core types under /sys/devices/cpu_core (P) and cpu_atom (E). The
 * tail's workers go on one type (RADIANCE_CPU_TAIL_CORES=e, the default, or p), the engine's own
 * host threads keep the other; empty on a host with one core type. */
std::vector<int> ct_hybrid_cpus() {
    auto rd = [](const char* p) {
        std::ifstream f(p);
        std::string s;
        std::getline(f, s);
        return ct_parse_cpulist(s);
    };
    const std::vector<int> pc = rd("/sys/devices/cpu_core/cpus");
    const std::vector<int> ec = rd("/sys/devices/cpu_atom/cpus");
    if (pc.empty() || ec.empty()) return {};
    const char* want = std::getenv("RADIANCE_CPU_TAIL_CORES");
    return want && (want[0] == 'p' || want[0] == 'P') ? pc : ec;
}
}  // namespace

int ct_worker_cpu(int rank, int nthr, int id, int base, int ncpus) {
    if (rank < 0 || nthr <= 0 || id < 0 || id >= nthr) return -1;
    if (base < 0) return -1;   /* the default placement is ct_place_cpus */
    const int64_t cpu = (int64_t)base + (int64_t)rank * nthr + id;
    if (cpu < 0 || cpu >= CPU_SETSIZE) return -1;
    if (ncpus > 0 && cpu >= ncpus) return -1;
    return (int)cpu;
}

unsigned long long ct_watchdog_ticks(int watchdog_ms, int wall_khz, unsigned long long* eff_khz) {
    const unsigned long long khz = wall_khz > 0 ? (unsigned long long)wall_khz : 100000ull;
    const unsigned long long ms = (unsigned long long)std::clamp(watchdog_ms, 1, 5000);
    if (eff_khz) *eff_khz = khz;
    return ms * khz;
}

std::shared_ptr<std::atomic<int>> ct_group_dead_acquire(const void* key) {
    if (!key) return std::make_shared<std::atomic<int>>(0);
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& wp = g.map[key];
    if (auto sp = wp.lock()) return sp;
    auto sp = std::make_shared<std::atomic<int>>(0);
    wp = sp;
    return sp;
}

void ct_group_dead_release(const void* key, std::shared_ptr<std::atomic<int>>& sp) {
    if (!key) { sp.reset(); return; }
    auto& g = ct_groups();
    std::lock_guard<std::mutex> lk(g.mu);
    sp.reset();
    auto it = g.map.find(key);
    if (it != g.map.end() && it->second.expired()) g.map.erase(it);
}

void ct_stop_workers(CtState& x) {
    x.stop.store(true, std::memory_order_seq_cst);
    x.kick.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&x.kick);
    /* Thread 0 sets `go_stop`, increments `go`, and wakes helper threads before returning so
     * helpers cannot deadlock at a barrier on an in-flight layer or stall for 1 s in futex_wait. */
    for (auto& t : x.thr)
        if (t.joinable()) t.join();
    x.thr.clear();
}

/* The pool's main loop; `id` 0 waits for the mailbox. */
void ct_worker(CtState& x, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", x.rank, id);
    pthread_setname_np(pthread_self(), nm);
    {
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const long ncpu_l = sysconf(_SC_NPROCESSORS_ONLN);
        const int ncpus = ncpu_l > 0 ? (int)std::min<long>(ncpu_l, INT_MAX) : 0;
        static const std::vector<int> hybrid = ct_hybrid_cpus();
        int cpu;
        if (base >= 0)
            cpu = ct_worker_cpu(x.rank, x.nthr, id, base, ncpus);
        else if (!hybrid.empty())
            cpu = ct_worker_cpu_list(hybrid, x.rank, x.nthr, id);
        else
            cpu = (size_t)id < x.cpus.size() ? x.cpus[(size_t)id] : -1;
        if (cpu >= 0) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            const int rc = pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            if (rc != 0)
                RAD_WARN("rank %d: cpu tail: worker %d could not be pinned to CPU %d (%s); it runs "
                         "wherever the process may", x.rank, id, cpu, std::strerror(rc));
        }
    }
    /* First-touch scratch buffers on this rank's NUMA node AFTER thread pinning (never on the
     * bring-up thread in ct_open()). Thread 0 executes before reading box->seq so helpers never
     * race with zeroing. */
    if (id == 0 && x.defer_scratch_zero) {
        x.a_q.zero();
        x.a_bias.zero();
        x.a_sc.zero();
        x.gbuf.zero();
        x.q_q.zero();
        x.q_bias.zero();
        x.q_sc.zero();
        x.mx_a_even.zero();
        x.mx_a_odd.zero();
        x.mx_q_even.zero();
        x.mx_q_odd.zero();
        x.mx_a16_even.zero();
        x.mx_a16_odd.zero();
        x.mx_a16_sc.zero();
        x.mx_q16_even.zero();
        x.mx_q16_odd.zero();
        x.mx_q16_sc.zero();
        x.defer_scratch_zero = false;
        x.scratch_ready.store(true, std::memory_order_release);
    }
    uint32_t last = 0;
    uint64_t epoch = 0;
    const int n_thr = x.nthr;
    const int isa = ct_int8_level(ct_isa());
    auto barrier = [&] {
        const uint64_t target = (++epoch) * (uint64_t)n_thr;
        x.bar.fetch_add(1, std::memory_order_acq_rel);
        while (x.bar.load(std::memory_order_acquire) < target) _mm_pause();
    };
    auto wake_helpers_stop = [&] {
        x.go_stop.store(true, std::memory_order_release);
        x.go.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&x.go);
    };
    for (;;) {
        uint32_t seq = 0;
        uint64_t t0 = 0;
        if (id == 0) {
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            CtBox* b = x.box;
            auto load_seq = [&] { return __atomic_load_n(&b->seq, __ATOMIC_ACQUIRE); };
            auto idle = [&] {
                if (!x.eng_idle.load(std::memory_order_acquire)) return;
                const uint64_t since = x.idle_since_ns.load(std::memory_order_acquire);
                const uint64_t now = rad_mono_ns();
                if (now < since || now - since < x.idle_ns) return;
                /* Asleep until a step is issued; the 1 s timeout only re-checks the mailbox. */
                x.t0_sleeping.store(1);
                bool slept = false;
                for (;;) {
                    const uint32_t k = x.kick.load();
                    if (!x.eng_idle.load() || load_seq() != last || x.stop.load()) break;
                    slept = true;
                    futex_wait(&x.kick, k, 1000);
                }
                x.t0_sleeping.store(0);
                if (slept) {
                    ++x.t0_sleeps;
                    if (load_seq() != last) ++x.t0_late;
                }
            };
            if (!ct_wait(&b->seq, [&] { return load_seq() != last; }, idle, x.stop)) {
                wake_helpers_stop();
                return;
            }
            if (x.stop.load(std::memory_order_acquire)) { wake_helpers_stop(); return; }
            t0 = rad_mono_ns();
            seq = load_seq();
            /* The layer's work. */
            x.n_jobs = std::clamp<int>((int)b->n_jobs, 0, kCtMaxJobs);
            x.rows = std::clamp<int>((int)b->rows, 0, kCtMaxRows);
            x.top_k = b->top_k; x.layer = b->layer;
            x.n_embd = std::clamp<int>((int)b->n_embd, 0, kCtMaxEmbd);
            x.fmt = b->fmt;
            x.relu2_limit = b->relu2_limit;
            x.relu2_round = b->relu2_round;
            x.ue8m0 = b->ue8m0;
            x.a_group = (b->fmt == kCtFmtMxfp4) ? 32 : (b->a_group == 256 ? 256 : 128);
            const CtLayer& L = x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)];
            x.wq[0] = L.wq[0]; x.wq[1] = L.wq[1]; x.wmax = L.wmax;
            const int w_mult = (x.fmt == kCtFmtMxfp4) ? 1 : 2;
            int ti = 0, ia = 0, ic = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                x.jobs[j] = b->jobs[j];
                const CtJob& jb = x.jobs[j];
                x.job_ti[j] = ti;
                x.item0[0][j] = ia;
                x.item0[2][j] = ic;
                ia += (int)((w_mult * x.wq[jb.cls & 1] + kGuChunk - 1) / kGuChunk);
                ic += (x.n_embd + x.dn_chunk - 1) / x.dn_chunk;
                for (int i = 0; i < jb.n && ti < kCtMaxSlots; ++i) {
                    const int row = jb.row0 + i;
                    if (row < 0 || row >= kCtMaxSlots) continue;
                    x.ti_row[ti] = row;
                    x.ti_job[ti] = j;
                    x.ti_tok[ti] = std::clamp(b->slot[row] / std::max(1, x.top_k), 0,
                                              std::max(0, x.rows - 1));
                    ++ti;
                }
            }
            x.job_ti[x.n_jobs] = ti;
            x.item0[0][x.n_jobs] = ia;
            x.item0[2][x.n_jobs] = ic;
            x.n_tail = ti;
            /* The activation rows, once (parallelized across workers when rows >= 2). */
            x.par_prep = (x.rows >= 2 && n_thr > 1);
            if (!x.par_prep) {
                const int nas = x.n_embd / x.a_group;
                if (x.fmt == kCtFmtMxfp4) {
                    const bool use_i16 = (isa == 2 || isa == 4) && !x.mx_legacy;
                    for (int r = 0; r < x.rows; ++r) {
                        if (use_i16) {
                            prep_row_mxfp4_i16_avx512bw(
                                (const uint8_t*)(b->aq + (size_t)r * x.n_embd),
                                b->as + (size_t)r * nas, x.n_embd,
                                x.mx_a16_even.data() + (size_t)r * (kCtMaxEmbd / 2),
                                x.mx_a16_odd.data() + (size_t)r * (kCtMaxEmbd / 2),
                                x.mx_a16_sc.data() + (size_t)r * (kCtMaxEmbd / 32));
                        } else {
                            prep_row_mxfp4((const uint8_t*)(b->aq + (size_t)r * x.n_embd),
                                           b->as + (size_t)r * nas, x.n_embd,
                                           x.mx_a_even.data() + (size_t)r * (kCtMaxEmbd / 2),
                                           x.mx_a_odd.data() + (size_t)r * (kCtMaxEmbd / 2));
                        }
                    }
                } else {
                    for (int r = 0; r < x.rows; ++r) {
                        prep_sel(isa, b->aq + (size_t)r * x.n_embd, x.n_embd,
                                 x.a_q.data() + (size_t)r * kCtMaxEmbd,
                                 x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                        for (int s = 0; s < nas; ++s)
                            x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = b->as[(size_t)r * nas + s];
                    }
                }
            }
            x.n_items[0] = ia; x.n_items[1] = ti; x.n_items[2] = ic;
            for (int p = 0; p < 3; ++p) x.base[p] = x.items[p].load(std::memory_order_relaxed);
            /* The test hook: one late answer, which the merge must survive. */
            if (x.stall_layer >= 0 && !x.stalled && x.rank == 0 && x.layer == x.stall_layer &&
                x.n_layers >= x.stall_after) {
                x.stalled = true;
                RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                         "sleep %d ms at layer %d, mailbox %u", x.rank, x.stall_ms, x.layer, seq);
                std::this_thread::sleep_for(std::chrono::milliseconds(x.stall_ms));
            }
            x.last_go_ns.store(rad_mono_ns(), std::memory_order_release);
            x.go.store(seq, std::memory_order_seq_cst);
            if (x.sleepers.load(std::memory_order_seq_cst) > 0) futex_wake_all(&x.go);
        } else {
            auto idle = [&] {
                const uint64_t now = rad_mono_ns();
                const uint64_t last_go = x.last_go_ns.load(std::memory_order_acquire);
                if (now < last_go || now - last_go < x.idle_ns) return;
                x.sleepers.fetch_add(1, std::memory_order_seq_cst);
                while (x.go.load(std::memory_order_seq_cst) == last)
                    futex_wait(&x.go, last, 1000);
                x.sleepers.fetch_sub(1, std::memory_order_seq_cst);
            };
            if (!ct_wait(&x.go, [&] { return x.go.load(std::memory_order_acquire) != last; }, idle,
                         x.go_stop))
                return;
            if (x.go_stop.load(std::memory_order_acquire)) return;
            seq = x.go.load(std::memory_order_acquire);
        }
        last = seq;
        const int64_t wmax = x.wmax;
        const int n_embd = x.n_embd;
        const int ash = x.a_group == 256 ? 1 : 0;
        const bool is_mx = (x.fmt == kCtFmtMxfp4);
        const bool use512 = (isa == 2 || isa == 4);
        const bool use_mx_i16 = is_mx && use512 && !x.mx_legacy;
        const int pf_dist = x.pf_dist;
        if (x.par_prep) {
            const CtBox* b = x.box;
            const int nas = n_embd / x.a_group;
            for (int r = id; r < x.rows; r += n_thr) {
                if (is_mx) {
                    if (use_mx_i16) {
                        prep_row_mxfp4_i16_avx512bw(
                            (const uint8_t*)(b->aq + (size_t)r * n_embd),
                            b->as + (size_t)r * nas, n_embd,
                            x.mx_a16_even.data() + (size_t)r * (kCtMaxEmbd / 2),
                            x.mx_a16_odd.data() + (size_t)r * (kCtMaxEmbd / 2),
                            x.mx_a16_sc.data() + (size_t)r * (kCtMaxEmbd / 32));
                    } else {
                        prep_row_mxfp4((const uint8_t*)(b->aq + (size_t)r * n_embd),
                                       b->as + (size_t)r * nas, n_embd,
                                       x.mx_a_even.data() + (size_t)r * (kCtMaxEmbd / 2),
                                       x.mx_a_odd.data() + (size_t)r * (kCtMaxEmbd / 2));
                    }
                } else {
                    prep_sel(isa, b->aq + (size_t)r * n_embd, n_embd,
                             x.a_q.data() + (size_t)r * kCtMaxEmbd,
                             x.a_bias.data() + (size_t)r * (kCtMaxEmbd / 8));
                    for (int s = 0; s < nas; ++s)
                        x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = b->as[(size_t)r * nas + s];
                }
            }
            barrier();
        }
        thread_local std::vector<float> tl_out0, tl_out1, tl_out2, tl_out3;
        thread_local std::vector<float> tl_tmp4;
        thread_local std::vector<float> tl_blk;
        thread_local std::vector<float> tl_v;
        thread_local std::vector<int8_t> tl_q;
        thread_local std::vector<const float*> tl_aep, tl_aop;
        thread_local std::vector<const int16_t*> tl_ae16p, tl_ao16p;
        thread_local std::vector<const float*> tl_as16p;
        thread_local std::vector<const int8_t*> tl_aq;
        thread_local std::vector<const int32_t*> tl_ab;
        thread_local std::vector<const float*> tl_as;
        if (tl_out0.size() < (size_t)kCtMaxSlots) {
            tl_out0.resize(kCtMaxSlots);
            tl_out1.resize(kCtMaxSlots);
            tl_out2.resize(kCtMaxSlots);
            tl_out3.resize(kCtMaxSlots);
            tl_tmp4.resize((size_t)kCtMaxSlots * 4);
            tl_blk.resize((size_t)kCtMaxSlots * 32);
            tl_aep.resize(kCtMaxSlots);
            tl_aop.resize(kCtMaxSlots);
            tl_ae16p.resize(kCtMaxSlots);
            tl_ao16p.resize(kCtMaxSlots);
            tl_as16p.resize(kCtMaxSlots);
            tl_aq.resize(kCtMaxSlots);
            tl_ab.resize(kCtMaxSlots);
            tl_as.resize(kCtMaxSlots);
        }
        if (tl_v.size() < (size_t)kCtMaxFf) {
            tl_v.resize(kCtMaxFf);
            tl_q.resize(kCtMaxFf);
        }

        /* Unfused at decode (rows <= 16) avoids per-block register pressure and matches Pass 2
         * A/B (+0.96 tok/s); fuse Phase A+B on medium prefill batches with >= 4 items/thread. */
        const bool fuse_ab_auto = (x.rows > 16) && (x.n_items[0] >= 4 * n_thr);
        const bool fuse_ab = is_mx && kGuChunk == 32 && (x.wq[0] % 32 == 0) && (x.wq[1] % 32 == 0) &&
                             (x.fuse_ab_mode > 0 || (x.fuse_ab_mode < 0 && fuse_ab_auto));

        /* Phase A: gate_up / w1, items of kGuChunk weight rows of one job. */
        if (is_mx) {
            const int ng_e = n_embd / 32;
            const int64_t ws1 = n_embd / 2, ss1 = ng_e;
            for (;;) {
                const int64_t k = (int64_t)(x.items[0].fetch_add(1, std::memory_order_relaxed) - x.base[0]);
                if (k >= x.n_items[0]) break;
                int j = 0;
                while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
                const CtJob& jb = x.jobs[j];
                const int64_t fc = x.wq[jb.cls & 1];
                const int64_t n0 = (k - x.item0[0][j]) * kGuChunk;
                const int64_t n1 = std::min<int64_t>(n0 + kGuChunk, fc);
                const int nr = x.job_ti[j + 1] - x.job_ti[j];
                for (int r = 0; r < nr; ++r) {
                    const int t = x.ti_tok[x.job_ti[j] + r];
                    if (use_mx_i16) {
                        tl_ae16p[(size_t)r] = x.mx_a16_even.data() + (size_t)t * (kCtMaxEmbd / 2);
                        tl_ao16p[(size_t)r] = x.mx_a16_odd.data() + (size_t)t * (kCtMaxEmbd / 2);
                        tl_as16p[(size_t)r] = x.mx_a16_sc.data() + (size_t)t * (kCtMaxEmbd / 32);
                    } else {
                        tl_aep[(size_t)r] = x.mx_a_even.data() + (size_t)t * (kCtMaxEmbd / 2);
                        tl_aop[(size_t)r] = x.mx_a_odd.data() + (size_t)t * (kCtMaxEmbd / 2);
                    }
                }
                const uint8_t* W = (const uint8_t*)(uintptr_t)jb.gu;
                const uint8_t* S = (const uint8_t*)(uintptr_t)jb.gus;
                if (use_mx_i16) {
                    const int pf_mode = x.pf_mode;
                    auto run_r1_8w = [&](const uint8_t* w_p, int64_t ws_p, const uint8_t* s_p,
                                         int64_t ss_p, int ng_p, const int16_t* ev_p,
                                         const int16_t* od_p, const float* sc_p, bool pfo,
                                         float* out_p) {
                        if (pf_mode == 1)
                            dot_mx_i16_r1_8w_avx512bw<1>(w_p, ws_p, s_p, ss_p, ng_p, ev_p, od_p, sc_p,
                                                         pfo, pf_dist, out_p);
                        else if (pf_mode == 2)
                            dot_mx_i16_r1_8w_avx512bw<2>(w_p, ws_p, s_p, ss_p, ng_p, ev_p, od_p, sc_p,
                                                         pfo, pf_dist, out_p);
                        else
                            dot_mx_i16_r1_8w_avx512bw<0>(w_p, ws_p, s_p, ss_p, ng_p, ev_p, od_p, sc_p,
                                                         pfo, pf_dist, out_p);
                    };
                    const bool can_vec_blk = (n1 - n0 == 32);
                    if (nr == 1) {
                        alignas(64) float raw32[32];
                        float* dst = fuse_ab
                            ? raw32
                            : (x.gbuf.data() + (size_t)x.job_ti[j] * (2 * kCtMaxFf) + n0);
                        for (int64_t n = n0; n < n1;) {
                            if (ng_e <= ct_wrows4_max_ng() && n + 8 <= n1) {
                                run_r1_8w(W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                          tl_ae16p[0], tl_ao16p[0], tl_as16p[0],
                                          n + 16 <= n1, dst + (n - n0));
                                n += 8;
                            } else if (ng_e <= ct_wrows4_max_ng() && n + 4 <= n1) {
                                dot_mx_i16_nw_avx512bw<4>(
                                    W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    1, n + 8 <= n1, dst + (n - n0), 1);
                                n += 4;
                            } else if (n + 2 <= n1) {
                                dot_mx_i16_nw_avx512bw<2>(
                                    W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    1, n + 4 <= n1, dst + (n - n0), 1);
                                n += 2;
                            } else {
                                dot_mx_i16_nw_avx512bw<1>(
                                    W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    1, n + 2 <= n1, dst + (n - n0), 1);
                                ++n;
                            }
                        }
                        if (fuse_ab) {
                            const int blk_idx = (int)(n0 / 32);
                            const int ti = x.job_ti[j];
                            mx_relu2c_quant_blk32_i16_avx512bw(
                                raw32, x.relu2_limit, x.relu2_round, x.ue8m0,
                                x.mx_q16_even.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                                x.mx_q16_odd.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                                x.mx_q16_sc.data() + (size_t)ti * (kCtMaxFf / 32) + blk_idx);
                        } else if (can_vec_blk) {
                            mx_relu2c_32_avx512(dst, x.relu2_limit, x.relu2_round, dst);
                        } else {
                            for (int64_t m = 0; m < n1 - n0; ++m)
                                dst[m] = mx_relu2c_f32(dst[m], x.relu2_limit, x.relu2_round);
                        }
                    } else if (x.wide_r && nr >= 2) {
                        constexpr int kPackGu = 32;
                        alignas(64) float pack_gu[kPackGu][32];
                        const int blk_idx = (int)(n0 / 32);
                        for (int r0 = 0; r0 < nr; r0 += kPackGu) {
                            const int rcnt = std::min(nr - r0, kPackGu);
                            if (rcnt >= 17) {
                                for (int64_t n = n0; n < n1; ++n) {
                                    const int64_t col = n - n0;
                                    if (rcnt <= 24)
                                        dot_mx_i16_r24_1w_avx512bw(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 2 <= n1, tl_tmp4.data());
                                    else
                                        dot_mx_i16_rn_1w_avx512bw(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 2 <= n1, tl_tmp4.data());
                                    for (int r = 0; r < rcnt; ++r)
                                        pack_gu[r][col] = tl_tmp4[(size_t)r];
                                }
                            } else if (rcnt >= 9) {
                                for (int64_t n = n0; n < n1; ++n) {
                                    const int64_t col = n - n0;
                                    dot_mx_i16_r16_1w_pad_avx512bw(
                                        W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                        tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                        tl_as16p.data() + r0, rcnt, n + 2 <= n1, tl_tmp4.data());
                                    for (int r = 0; r < rcnt; ++r)
                                        pack_gu[r][col] = tl_tmp4[(size_t)r];
                                }
                            } else {
                                for (int64_t n = n0; n < n1;) {
                                    const int64_t col = n - n0;
                                    if (rcnt == 2 && ng_e <= ct_wrows4_max_ng() && n + 6 <= n1) {
                                        dot_mx_i16_r2_6w_avx512bw(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, n + 12 <= n1,
                                            tl_tmp4.data(), 2);
                                        for (int m = 0; m < 6; ++m)
                                            for (int r = 0; r < 2; ++r)
                                                pack_gu[r][col + m] = tl_tmp4[(size_t)m * 2 + r];
                                        n += 6;
                                    } else if (rcnt >= 5 && n + 2 <= n1) {
                                        dot_mx_i16_r8_2w_pad_avx512bw(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 4 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r) {
                                            pack_gu[r][col]     = tl_tmp4[(size_t)0 * rcnt + r];
                                            pack_gu[r][col + 1] = tl_tmp4[(size_t)1 * rcnt + r];
                                        }
                                        n += 2;
                                    } else if (ng_e <= ct_wrows4_max_ng() && n + 4 <= n1) {
                                        dot_mx_i16_nw_avx512bw<4>(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 8 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r) {
                                            pack_gu[r][col]     = tl_tmp4[(size_t)0 * rcnt + r];
                                            pack_gu[r][col + 1] = tl_tmp4[(size_t)1 * rcnt + r];
                                            pack_gu[r][col + 2] = tl_tmp4[(size_t)2 * rcnt + r];
                                            pack_gu[r][col + 3] = tl_tmp4[(size_t)3 * rcnt + r];
                                        }
                                        n += 4;
                                    } else if (n + 2 <= n1) {
                                        dot_mx_i16_nw_avx512bw<2>(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 4 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r) {
                                            pack_gu[r][col]     = tl_tmp4[(size_t)0 * rcnt + r];
                                            pack_gu[r][col + 1] = tl_tmp4[(size_t)1 * rcnt + r];
                                        }
                                        n += 2;
                                    } else {
                                        dot_mx_i16_nw_avx512bw<1>(
                                            W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 2 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r)
                                            pack_gu[r][col] = tl_tmp4[(size_t)r];
                                        ++n;
                                    }
                                }
                            }
                            if (fuse_ab) {
                                for (int r = 0; r < rcnt; ++r) {
                                    const int ti = x.job_ti[j] + r0 + r;
                                    mx_relu2c_quant_blk32_i16_avx512bw(
                                        pack_gu[r], x.relu2_limit, x.relu2_round, x.ue8m0,
                                        x.mx_q16_even.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                                        x.mx_q16_odd.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                                        x.mx_q16_sc.data() + (size_t)ti * (kCtMaxFf / 32) + blk_idx);
                                }
                            } else if (can_vec_blk) {
                                for (int r = 0; r < rcnt; ++r)
                                    mx_relu2c_32_avx512(
                                        pack_gu[r], x.relu2_limit, x.relu2_round,
                                        x.gbuf.data() + (size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) + n0);
                            } else {
                                for (int r = 0; r < rcnt; ++r) {
                                    float* dst = x.gbuf.data() + (size_t)(x.job_ti[j] + r0 + r) * (2 * kCtMaxFf) + n0;
                                    for (int64_t m = 0; m < n1 - n0; ++m)
                                        dst[m] = mx_relu2c_f32(pack_gu[r][m], x.relu2_limit, x.relu2_round);
                                }
                            }
                        }
                    } else {
                        alignas(64) float pack_gu[8][32];
                        const int blk_idx = (int)(n0 / 32);
                        for (int64_t n = n0; n < n1;) {
                            const int64_t col = n - n0;
                            if (ng_e <= ct_wrows4_max_ng() && n + 4 <= n1) {
                                dot_mx_i16_nw_avx512bw<4>(
                                    W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    nr, n + 8 <= n1, tl_tmp4.data(), nr);
                                for (int r = 0; r < nr; ++r) {
                                    float* dst = (nr <= 8) ? pack_gu[r]
                                        : (fuse_ab ? (tl_blk.data() + (size_t)r * 32)
                                                   : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0));
                                    dst[col]     = tl_tmp4[(size_t)0 * nr + r];
                                    dst[col + 1] = tl_tmp4[(size_t)1 * nr + r];
                                    dst[col + 2] = tl_tmp4[(size_t)2 * nr + r];
                                    dst[col + 3] = tl_tmp4[(size_t)3 * nr + r];
                                }
                                n += 4;
                            } else if (n + 2 <= n1) {
                                dot_mx_i16_nw_avx512bw<2>(
                                    W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    nr, n + 4 <= n1, tl_tmp4.data(), nr);
                                for (int r = 0; r < nr; ++r) {
                                    float* dst = (nr <= 8) ? pack_gu[r]
                                        : (fuse_ab ? (tl_blk.data() + (size_t)r * 32)
                                                   : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0));
                                    dst[col]     = tl_tmp4[(size_t)0 * nr + r];
                                    dst[col + 1] = tl_tmp4[(size_t)1 * nr + r];
                                }
                                n += 2;
                            } else {
                                dot_mx_i16_nw_avx512bw<1>(
                                    W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    nr, n + 2 <= n1, tl_tmp4.data(), nr);
                                for (int r = 0; r < nr; ++r) {
                                    float* dst = (nr <= 8) ? pack_gu[r]
                                        : (fuse_ab ? (tl_blk.data() + (size_t)r * 32)
                                                   : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0));
                                    dst[col] = tl_tmp4[(size_t)r];
                                }
                                ++n;
                            }
                        }
                        if (fuse_ab) {
                            for (int r = 0; r < nr; ++r) {
                                const int ti = x.job_ti[j] + r;
                                const float* src = (nr <= 8) ? pack_gu[r] : (tl_blk.data() + (size_t)r * 32);
                                mx_relu2c_quant_blk32_i16_avx512bw(
                                    src, x.relu2_limit, x.relu2_round, x.ue8m0,
                                    x.mx_q16_even.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                                    x.mx_q16_odd.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                                    x.mx_q16_sc.data() + (size_t)ti * (kCtMaxFf / 32) + blk_idx);
                            }
                        } else if (can_vec_blk) {
                            for (int r = 0; r < nr; ++r) {
                                const float* src = (nr <= 8) ? pack_gu[r]
                                    : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0);
                                mx_relu2c_32_avx512(
                                    src, x.relu2_limit, x.relu2_round,
                                    x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0);
                            }
                        } else {
                            for (int r = 0; r < nr; ++r) {
                                const float* src = (nr <= 8) ? pack_gu[r]
                                    : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0);
                                float* dst = x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n0;
                                for (int64_t m = 0; m < n1 - n0; ++m)
                                    dst[m] = mx_relu2c_f32(src[m], x.relu2_limit, x.relu2_round);
                            }
                        }
                    }
                } else for (int64_t n = n0; n < n1;) {
                    if (use512 && nr <= 4 && n + 4 <= n1) {
                        dot_mx_4w_avx512f(W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                          tl_aep.data(), tl_aop.data(), nr, pf_dist,
                                          tl_out0.data(), tl_out1.data(), tl_out2.data(),
                                          tl_out3.data());
                        for (int r = 0; r < nr; ++r) {
                            float* dst = fuse_ab
                                ? (tl_blk.data() + (size_t)r * 32 + (size_t)(n - n0))
                                : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n);
                            dst[0] = mx_relu2c_f32(tl_out0[(size_t)r], x.relu2_limit, x.relu2_round);
                            dst[1] = mx_relu2c_f32(tl_out1[(size_t)r], x.relu2_limit, x.relu2_round);
                            dst[2] = mx_relu2c_f32(tl_out2[(size_t)r], x.relu2_limit, x.relu2_round);
                            dst[3] = mx_relu2c_f32(tl_out3[(size_t)r], x.relu2_limit, x.relu2_round);
                        }
                        n += 4;
                    } else if (use512 && n + 2 <= n1) {
                        dot_mx_2w_avx512f(W + n * ws1, ws1, S + n * ss1, ss1, ng_e,
                                          tl_aep.data(), tl_aop.data(), nr, pf_dist,
                                          tl_out0.data(), tl_out1.data());
                        for (int r = 0; r < nr; ++r) {
                            float* dst = fuse_ab
                                ? (tl_blk.data() + (size_t)r * 32 + (size_t)(n - n0))
                                : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n);
                            dst[0] = mx_relu2c_f32(tl_out0[(size_t)r], x.relu2_limit, x.relu2_round);
                            dst[1] = mx_relu2c_f32(tl_out1[(size_t)r], x.relu2_limit, x.relu2_round);
                        }
                        n += 2;
                    } else {
                        if (use512)
                            dot_mx_1w_avx512f(W + n * ws1, S + n * ss1, ng_e, tl_aep.data(),
                                              tl_aop.data(), nr, pf_dist, tl_out0.data());
                        else
                            dot_mx_1w_scalar(W + n * ws1, S + n * ss1, ng_e, tl_aep.data(),
                                             tl_aop.data(), nr, tl_out0.data());
                        for (int r = 0; r < nr; ++r) {
                            float* dst = fuse_ab
                                ? (tl_blk.data() + (size_t)r * 32 + (size_t)(n - n0))
                                : (x.gbuf.data() + (size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + n);
                            dst[0] = mx_relu2c_f32(tl_out0[(size_t)r], x.relu2_limit, x.relu2_round);
                        }
                        ++n;
                    }
                }
                if (fuse_ab && !use_mx_i16) {
                    const int blk_idx = (int)(n0 / 32);
                    for (int r = 0; r < nr; ++r) {
                        const int ti = x.job_ti[j] + r;
                        mx_quant_blk32(
                            tl_blk.data() + (size_t)r * 32, x.ue8m0,
                            x.mx_q_even.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16,
                            x.mx_q_odd.data() + (size_t)ti * (kCtMaxFf / 2) + (size_t)blk_idx * 16);
                    }
                }
            }
            barrier();

            if (!fuse_ab) {
                /* Phase B (MXFP4 unfused): per tail row, per-32 E4M3/UE8M0 quant. */
                for (;;) {
                    const int64_t ti = (int64_t)(x.items[1].fetch_add(1, std::memory_order_relaxed) - x.base[1]);
                    if (ti >= x.n_items[1]) break;
                    const int64_t fc = x.wq[x.jobs[x.ti_job[ti]].cls & 1];
                    const float* g = x.gbuf.data() + (size_t)ti * (2 * kCtMaxFf);
                    const int ng_f = (int)(fc / 32);
                    if (use_mx_i16) {
                        int16_t* ev_base = x.mx_q16_even.data() + (size_t)ti * (kCtMaxFf / 2);
                        int16_t* od_base = x.mx_q16_odd.data() + (size_t)ti * (kCtMaxFf / 2);
                        float* sc_base = x.mx_q16_sc.data() + (size_t)ti * (kCtMaxFf / 32);
                        for (int blk = 0; blk < ng_f; ++blk)
                            mx_quant_blk32_i16(g + (size_t)blk * 32, x.ue8m0, true,
                                               ev_base + (size_t)blk * 16,
                                               od_base + (size_t)blk * 16, sc_base + blk);
                    } else {
                        float* ev_base = x.mx_q_even.data() + (size_t)ti * (kCtMaxFf / 2);
                        float* od_base = x.mx_q_odd.data() + (size_t)ti * (kCtMaxFf / 2);
                        for (int blk = 0; blk < ng_f; ++blk)
                            mx_quant_blk32(g + (size_t)blk * 32, x.ue8m0,
                                           ev_base + (size_t)blk * 16, od_base + (size_t)blk * 16);
                    }
                }
                barrier();
            }

            /* Phase C (MXFP4): w2 down projection -> bf16 rows into plane. */
            for (;;) {
                const int64_t k = (int64_t)(x.items[2].fetch_add(1, std::memory_order_relaxed) - x.base[2]);
                if (k >= x.n_items[2]) break;
                int j = 0;
                while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
                const CtJob& jb = x.jobs[j];
                const int64_t fc = x.wq[jb.cls & 1];
                const int ng_f = (int)(fc / 32);
                const int64_t ws2 = fc / 2, ss2 = ng_f;
                const int64_t n0 = (k - x.item0[2][j]) * x.dn_chunk;
                const int64_t n1 = std::min<int64_t>(n0 + x.dn_chunk, n_embd);
                const int nr = x.job_ti[j + 1] - x.job_ti[j];
                for (int r = 0; r < nr; ++r) {
                    const int ti = x.job_ti[j] + r;
                    if (use_mx_i16) {
                        tl_ae16p[(size_t)r] = x.mx_q16_even.data() + (size_t)ti * (kCtMaxFf / 2);
                        tl_ao16p[(size_t)r] = x.mx_q16_odd.data() + (size_t)ti * (kCtMaxFf / 2);
                        tl_as16p[(size_t)r] = x.mx_q16_sc.data() + (size_t)ti * (kCtMaxFf / 32);
                    } else {
                        tl_aep[(size_t)r] = x.mx_q_even.data() + (size_t)ti * (kCtMaxFf / 2);
                        tl_aop[(size_t)r] = x.mx_q_odd.data() + (size_t)ti * (kCtMaxFf / 2);
                    }
                }
                const uint8_t* W = (const uint8_t*)(uintptr_t)jb.dn;
                const uint8_t* S = (const uint8_t*)(uintptr_t)jb.dns;
                if (use_mx_i16) {
                    const int pf_mode = x.pf_mode;
                    if (nr == 1) {
                        for (int64_t n = n0; n < n1;) {
                            if (ng_f <= ct_wrows4_max_ng() && n + 8 <= n1) {
                                if (pf_mode == 1)
                                    dot_mx_i16_r1_8w_avx512bw<1>(
                                        W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                        tl_ae16p[0], tl_ao16p[0], tl_as16p[0],
                                        n + 16 <= n1, pf_dist, tl_tmp4.data());
                                else if (pf_mode == 2)
                                    dot_mx_i16_r1_8w_avx512bw<2>(
                                        W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                        tl_ae16p[0], tl_ao16p[0], tl_as16p[0],
                                        n + 16 <= n1, pf_dist, tl_tmp4.data());
                                else
                                    dot_mx_i16_r1_8w_avx512bw<0>(
                                        W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                        tl_ae16p[0], tl_ao16p[0], tl_as16p[0],
                                        n + 16 <= n1, pf_dist, tl_tmp4.data());
                                const size_t row = (size_t)x.ti_row[x.job_ti[j]] * n_embd + n;
                                for (int wr = 0; wr < 8; ++wr)
                                    x.plane[row + wr] = rad_f32_to_bf16(tl_tmp4[(size_t)wr]);
                                n += 8;
                            } else if (ng_f <= ct_wrows4_max_ng() && n + 4 <= n1) {
                                dot_mx_i16_nw_avx512bw<4>(
                                    W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    1, n + 8 <= n1, tl_tmp4.data(), 1);
                                const size_t row = (size_t)x.ti_row[x.job_ti[j]] * n_embd + n;
                                for (int wr = 0; wr < 4; ++wr)
                                    x.plane[row + wr] = rad_f32_to_bf16(tl_tmp4[(size_t)wr]);
                                n += 4;
                            } else if (n + 2 <= n1) {
                                dot_mx_i16_nw_avx512bw<2>(
                                    W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    1, n + 4 <= n1, tl_tmp4.data(), 1);
                                const size_t row = (size_t)x.ti_row[x.job_ti[j]] * n_embd + n;
                                x.plane[row] = rad_f32_to_bf16(tl_tmp4[0]);
                                x.plane[row + 1] = rad_f32_to_bf16(tl_tmp4[1]);
                                n += 2;
                            } else {
                                dot_mx_i16_nw_avx512bw<1>(
                                    W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                    tl_ae16p.data(), tl_ao16p.data(), tl_as16p.data(),
                                    1, n + 2 <= n1, tl_tmp4.data(), 1);
                                x.plane[(size_t)x.ti_row[x.job_ti[j]] * n_embd + n] =
                                    rad_f32_to_bf16(tl_tmp4[0]);
                                ++n;
                            }
                        }
                    } else {
                        /* Stage BF16 outputs into an L1-resident contiguous tile before memcpy to
                         * pinned `x.plane`, avoiding 11.26 KiB-strided 2-byte stores. */
                        constexpr int kPackRows = 32;
                        alignas(64) uint16_t pack[kPackRows][128];
                        const size_t copy_bytes = (size_t)(n1 - n0) * sizeof(uint16_t);
                        for (int r0 = 0; r0 < nr; r0 += kPackRows) {
                            const int rcnt = std::min(nr - r0, kPackRows);
                            if (x.wide_r && rcnt >= 17) {
                                for (int64_t n = n0; n < n1; ++n) {
                                    const int64_t col = n - n0;
                                    if (rcnt <= 24)
                                        dot_mx_i16_r24_1w_avx512bw(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 2 <= n1, tl_tmp4.data());
                                    else
                                        dot_mx_i16_rn_1w_avx512bw(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 2 <= n1, tl_tmp4.data());
                                    for (int r = 0; r < rcnt; ++r)
                                        pack[r][col] = rad_f32_to_bf16(tl_tmp4[(size_t)r]);
                                }
                            } else if (x.wide_r && rcnt >= 9) {
                                for (int64_t n = n0; n < n1; ++n) {
                                    const int64_t col = n - n0;
                                    dot_mx_i16_r16_1w_pad_avx512bw(
                                        W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                        tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                        tl_as16p.data() + r0, rcnt, n + 2 <= n1, tl_tmp4.data());
                                    for (int r = 0; r < rcnt; ++r)
                                        pack[r][col] = rad_f32_to_bf16(tl_tmp4[(size_t)r]);
                                }
                            } else {
                                for (int64_t n = n0; n < n1;) {
                                    const int64_t col = n - n0;
                                    if (x.wide_r && rcnt == 2 && ng_f <= ct_wrows4_max_ng() && n + 6 <= n1) {
                                        dot_mx_i16_r2_6w_avx512bw(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, n + 12 <= n1,
                                            tl_tmp4.data(), 2);
                                        for (int m = 0; m < 6; ++m)
                                            for (int r = 0; r < 2; ++r)
                                                pack[r][col + m] = rad_f32_to_bf16(tl_tmp4[(size_t)m * 2 + r]);
                                        n += 6;
                                    } else if (x.wide_r && rcnt >= 5 && n + 2 <= n1) {
                                        dot_mx_i16_r8_2w_pad_avx512bw(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 4 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r) {
                                            pack[r][col]     = rad_f32_to_bf16(tl_tmp4[(size_t)0 * rcnt + r]);
                                            pack[r][col + 1] = rad_f32_to_bf16(tl_tmp4[(size_t)1 * rcnt + r]);
                                        }
                                        n += 2;
                                    } else if (ng_f <= ct_wrows4_max_ng() && n + 4 <= n1) {
                                        dot_mx_i16_nw_avx512bw<4>(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 8 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r) {
                                            pack[r][col]     = rad_f32_to_bf16(tl_tmp4[(size_t)0 * rcnt + r]);
                                            pack[r][col + 1] = rad_f32_to_bf16(tl_tmp4[(size_t)1 * rcnt + r]);
                                            pack[r][col + 2] = rad_f32_to_bf16(tl_tmp4[(size_t)2 * rcnt + r]);
                                            pack[r][col + 3] = rad_f32_to_bf16(tl_tmp4[(size_t)3 * rcnt + r]);
                                        }
                                        n += 4;
                                    } else if (n + 2 <= n1) {
                                        dot_mx_i16_nw_avx512bw<2>(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 4 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r) {
                                            pack[r][col]     = rad_f32_to_bf16(tl_tmp4[(size_t)0 * rcnt + r]);
                                            pack[r][col + 1] = rad_f32_to_bf16(tl_tmp4[(size_t)1 * rcnt + r]);
                                        }
                                        n += 2;
                                    } else {
                                        dot_mx_i16_nw_avx512bw<1>(
                                            W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                            tl_ae16p.data() + r0, tl_ao16p.data() + r0,
                                            tl_as16p.data() + r0, rcnt, n + 2 <= n1,
                                            tl_tmp4.data(), rcnt);
                                        for (int r = 0; r < rcnt; ++r)
                                            pack[r][col] = rad_f32_to_bf16(tl_tmp4[(size_t)r]);
                                        ++n;
                                    }
                                }
                            }
                            for (int r = 0; r < rcnt; ++r)
                                std::memcpy(x.plane + (size_t)x.ti_row[x.job_ti[j] + r0 + r] * n_embd + n0,
                                            pack[r], copy_bytes);
                        }
                    }
                } else for (int64_t n = n0; n < n1;) {
                    if (use512 && nr <= 4 && n + 4 <= n1) {
                        dot_mx_4w_avx512f(W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                          tl_aep.data(), tl_aop.data(), nr, pf_dist,
                                          tl_out0.data(), tl_out1.data(), tl_out2.data(),
                                          tl_out3.data());
                        for (int r = 0; r < nr; ++r) {
                            const size_t row = (size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n;
                            x.plane[row] = rad_f32_to_bf16(tl_out0[(size_t)r]);
                            x.plane[row + 1] = rad_f32_to_bf16(tl_out1[(size_t)r]);
                            x.plane[row + 2] = rad_f32_to_bf16(tl_out2[(size_t)r]);
                            x.plane[row + 3] = rad_f32_to_bf16(tl_out3[(size_t)r]);
                        }
                        n += 4;
                    } else if (use512 && n + 2 <= n1) {
                        dot_mx_2w_avx512f(W + n * ws2, ws2, S + n * ss2, ss2, ng_f,
                                          tl_aep.data(), tl_aop.data(), nr, pf_dist,
                                          tl_out0.data(), tl_out1.data());
                        for (int r = 0; r < nr; ++r) {
                            const size_t row = (size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n;
                            x.plane[row] = rad_f32_to_bf16(tl_out0[(size_t)r]);
                            x.plane[row + 1] = rad_f32_to_bf16(tl_out1[(size_t)r]);
                        }
                        n += 2;
                    } else {
                        if (use512)
                            dot_mx_1w_avx512f(W + n * ws2, S + n * ss2, ng_f, tl_aep.data(),
                                              tl_aop.data(), nr, pf_dist, tl_out0.data());
                        else
                            dot_mx_1w_scalar(W + n * ws2, S + n * ss2, ng_f, tl_aep.data(),
                                             tl_aop.data(), nr, tl_out0.data());
                        for (int r = 0; r < nr; ++r)
                            x.plane[(size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n] =
                                rad_f32_to_bf16(tl_out0[(size_t)r]);
                        ++n;
                    }
                }
            }
            barrier();
        } else {
            /* Phase A (i8): gate_up, items of kGuChunk weight rows of one job. */
            for (;;) {
                const int64_t k = (int64_t)(x.items[0].fetch_add(1, std::memory_order_relaxed) - x.base[0]);
                if (k >= x.n_items[0]) break;
                int j = 0;
                while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
                const CtJob& jb = x.jobs[j];
                const int64_t fc = x.wq[jb.cls & 1];
                const int64_t n0 = (k - x.item0[0][j]) * kGuChunk;
                const int64_t n1 = std::min<int64_t>(n0 + kGuChunk, 2 * fc);
                const int nr = x.job_ti[j + 1] - x.job_ti[j];
                for (int r = 0; r < nr; ++r) {
                    const int t = x.ti_tok[x.job_ti[j] + r];
                    tl_aq[(size_t)r] = x.a_q.data() + (size_t)t * kCtMaxEmbd;
                    tl_ab[(size_t)r] = x.a_bias.data() + (size_t)t * (kCtMaxEmbd / 8);
                    tl_as[(size_t)r] = x.a_sc.data() + (size_t)t * (kCtMaxEmbd / 128);
                }
                const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
                const uint16_t* S = (const uint16_t*)(uintptr_t)jb.gus;
                const int nb = n_embd / 128;
                for (int64_t n = n0; n < n1; ++n) {
                    dot_sel(isa, W + n * n_embd, S + n * nb, nb, tl_aq.data(), tl_ab.data(),
                            tl_as.data(), ash, nr, tl_out0.data());
                    const int64_t col = (n / fc) * wmax + (n % fc);
                    for (int r = 0; r < nr; ++r)
                        x.gbuf[(size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + col] = bfr(tl_out0[(size_t)r]);
                }
            }
            barrier();

            /* Phase B (i8): per tail row, silu(gate) * up, rotation and int8 quantiser. */
            for (;;) {
                const int64_t ti = (int64_t)(x.items[1].fetch_add(1, std::memory_order_relaxed) - x.base[1]);
                if (ti >= x.n_items[1]) break;
                const int64_t fc = x.wq[x.jobs[x.ti_job[ti]].cls & 1];
                const float* g = x.gbuf.data() + (size_t)ti * (2 * kCtMaxFf);
                float* v = tl_v.data();
                for (int64_t i = 0; i < fc; ++i) {
                    const float gt = g[i], up = g[wmax + i];
                    v[i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
                }
                int8_t* q = tl_q.data();
                for (int64_t b0 = 0; b0 < fc; b0 += 128) {
                    fwht128(v + b0);
                    float amax = 0.f;
                    for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[b0 + i]));
                    const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
                    const float inv = 1.0f / sc;
                    for (int i = 0; i < 128; ++i) {
                        float c = v[b0 + i] * inv;
                        c = c > 127.f ? 127.f : (c < -127.f ? -127.f : c);
                        q[b0 + i] = (int8_t)std::nearbyint(c);
                    }
                    x.q_sc[(size_t)ti * (kCtMaxFf / 128) + b0 / 128] = sc;
                }
                prep_sel(isa, q, (int)fc, x.q_q.data() + (size_t)ti * kCtMaxFf,
                         x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8));
            }
            barrier();

            /* Phase C (i8): down, items of kDnChunk weight rows of one job, bf16 rows into plane. */
            for (;;) {
                const int64_t k = (int64_t)(x.items[2].fetch_add(1, std::memory_order_relaxed) - x.base[2]);
                if (k >= x.n_items[2]) break;
                int j = 0;
                while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
                const CtJob& jb = x.jobs[j];
                const int64_t fc = x.wq[jb.cls & 1];
                const int nb = (int)(fc / 128);
                const int64_t n0 = (k - x.item0[2][j]) * x.dn_chunk;
                const int64_t n1 = std::min<int64_t>(n0 + x.dn_chunk, n_embd);
                const int nr = x.job_ti[j + 1] - x.job_ti[j];
                for (int r = 0; r < nr; ++r) {
                    const int ti = x.job_ti[j] + r;
                    tl_aq[(size_t)r] = x.q_q.data() + (size_t)ti * kCtMaxFf;
                    tl_ab[(size_t)r] = x.q_bias.data() + (size_t)ti * (kCtMaxFf / 8);
                    tl_as[(size_t)r] = x.q_sc.data() + (size_t)ti * (kCtMaxFf / 128);
                }
                const int8_t* W = (const int8_t*)(uintptr_t)jb.dn;
                const uint16_t* S = (const uint16_t*)(uintptr_t)jb.dns;
                for (int64_t n = n0; n < n1; ++n) {
                    dot_sel(isa, W + n * fc, S + n * nb, nb, tl_aq.data(), tl_ab.data(),
                            tl_as.data(), 0, nr, tl_out0.data());
                    for (int r = 0; r < nr; ++r)
                        x.plane[(size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n] =
                            rad_f32_to_bf16(tl_out0[(size_t)r]);
                }
            }
            barrier();
        }

        if (id == 0) {
            _mm_sfence();
            __atomic_store_n(x.done, seq, __ATOMIC_RELEASE);
            const uint64_t t1 = rad_mono_ns();
            ++x.n_layers;
            x.n_jobs_tot += (uint64_t)x.n_jobs;
            x.n_rows_tot += (uint64_t)x.n_tail;
            for (int j = 0; j < x.n_jobs; ++j) {
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                if (x.fmt == kCtFmtMxfp4)
                    x.bytes_tot += (uint64_t)(fc * n_embd + (int64_t)n_embd * fc) * 17 / 32;
                else
                    x.bytes_tot += (uint64_t)(2 * fc * n_embd + (int64_t)n_embd * fc) * 33 / 32;
            }
            x.busy_us += (double)(t1 - t0) * 1e-3;
            if (t1 - x.last_log_ns > 20000000000ull) {
                x.last_log_ns = t1;
                const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
                RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, "
                         "%.1f us a layer, %.1f GB/s; merge timeouts %llu; idle sleeps %llu, "
                         "late wakes %llu%s",
                         x.rank, (unsigned long long)x.n_layers,
                         (double)x.n_jobs_tot / (double)x.n_layers,
                         (double)x.n_rows_tot / (double)x.n_layers, x.busy_us / (double)x.n_layers,
                         x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                         (unsigned long long)x.hst->timeouts, (unsigned long long)x.t0_sleeps,
                         (unsigned long long)x.t0_late, "");
                if (x.check)
                    RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, "
                             "max abs %.3e", x.rank, (unsigned long long)x.hst->checked_rows, rel,
                             x.hst->max_abs);
            }
        }
    }
}

namespace {
/* Active tail instances that took a slice: the node they sit on and their slot among that node's. */
std::mutex g_place_mu;
std::map<const CtState*, std::pair<int, int>> g_place;

/* The default placement for `x` (its card is `device`): fills x.cpus and logs it. Nothing to do
 * when RADIANCE_CPU_TAIL_CPU0 or a hybrid host's core lists decide. */
void ct_choose_cpus(CtState& x, int device) {
    x.cpus.clear();
    if (env_int("RADIANCE_CPU_TAIL_CPU0", -1) >= 0 || !ct_hybrid_cpus().empty()) return;
    CtTopo t;
    cpu_set_t as;
    CPU_ZERO(&as);
    if (sched_getaffinity(0, sizeof as, &as) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &as)) t.allowed.push_back(c);
    char bus[64] = {0};
    const int n_nodes = [] {
        int n = 0;
        for (int i = 0; i < 64; ++i) {
            std::ifstream nf("/sys/devices/system/node/node" + std::to_string(i) + "/cpulist");
            std::string ns;
            if (!std::getline(nf, ns) || ns.empty()) break;
            ++n;
        }
        return n > 0 ? n : 1;
    }();
    const bool dual_numa = [] {
        if (const char* e = std::getenv("RADIANCE_DUAL_NUMA_POOL")) {
            if (*e == '0') return false;
            if (*e == '1') return true;
        }
        if (const char* ct = std::getenv("RADIANCE_CPU_TAIL"); ct && std::atoi(ct) > 0) return true;
        return false;
    }();
    if (dual_numa && n_nodes >= 2 && device >= 0) {
        t.node = device % n_nodes;
    } else if (rad_ct_pci_bus_id(device, bus, (int)sizeof bus) == 0) {
        t.node = ct_pci_numa_node(bus);
    }
    if (t.node >= 0) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(t.node) + "/cpulist");
        std::string s;
        std::getline(f, s);
        t.node_cpus = ct_parse_cpulist(s);
    }
    for (int c : t.allowed) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        std::string s;
        std::getline(f, s);
        const std::vector<int> sib = ct_parse_cpulist(s);
        t.core[c] = sib.empty() ? c : *std::min_element(sib.begin(), sib.end());
    }
    int slot = 0;
    {
        std::lock_guard<std::mutex> lk(g_place_mu);
        g_place.erase(&x);
        for (const auto& kv : g_place)
            if (kv.second.first == t.node) slot = std::max(slot, kv.second.second + 1);
        g_place[&x] = { t.node, slot };
    }
    std::string how;
    x.cpus = ct_place_cpus(t, slot, x.nthr, &how);
    std::string list;
    int pinned = 0;
    for (int c : x.cpus) {
        if (c < 0) continue;
        list += (list.empty() ? "" : ",") + std::to_string(c);
        ++pinned;
    }
    if (pinned < x.nthr)
        RAD_WARN("rank %d: cpu tail: only %d of %d workers have a CPU of their own (%zu allowed CPUs, "
                 "%d slot(s) before this rank); the rest run wherever the process may",
                 x.rank, pinned, x.nthr, t.allowed.size(), slot);
    RAD_INFO("rank %d: cpu tail: workers on CPUs %s (%s)", x.rank, list.empty() ? "none" : list.c_str(),
             how.c_str());
}
}  // namespace

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n) {
    if (ct_ || device_is_host()) return;
#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
    /* The post/merge kernels are HIP-only. */
    (void)lo; (void)hi; (void)n;
#else
    if (ct_isa() == 0) {
        RAD_WARN("rank %d: cpu tail off: no usable kernel level (the host has no AVX2 + FMA, or "
                 "RADIANCE_CPU_TAIL_ISA asks for one it lacks)", rank_);
        return;
    }
    RAD_INFO("rank %d: cpu tail: %s kernels", rank_,
             ct_isa() == 2   ? "AVX-512 VNNI"
             : ct_isa() == 4 ? "AVX-512BW (no VNNI)"
             : ct_isa() == 1 ? "AVX-VNNI (256-bit)"
                             : "AVX2 (no VNNI)");
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    x->nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", 23), 1, 32);
    x->prefill_max_exp_rows = std::max(0, env_int("RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS", 0));
    const int pmax_dflt = x->prefill_max_exp_rows > 0 ? kCtMaxRows : 256;
    x->prefill_max = std::clamp(env_int("RADIANCE_CPU_TAIL_PREFILL_MAX", pmax_dflt), 16, kCtMaxRows);
    x->fuse_ab_mode = env_int("RADIANCE_CPU_TAIL_FUSE_AB", -1);
    x->pf_dist = std::clamp(env_int("RADIANCE_CPU_TAIL_PF", 2), 0, 8);
    x->pf_mode = std::clamp(env_int("RADIANCE_CPUTAIL_PF_MODE", 0), 0, 2);
    x->wide_r = env_int("RADIANCE_CPUTAIL_WIDE_R", 1) != 0 ? 1 : 0;
    x->mx_legacy = env_int("RADIANCE_CPU_TAIL_MX_LEGACY", 0) != 0;
    x->cap = std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs);
    x->gpu_share = std::clamp(env_int("RADIANCE_CPU_TAIL_GPU_SHARE", 0), 0, 4);
    x->gpu_min_host = std::max(1, env_int("RADIANCE_CPU_TAIL_GPU_MIN_HOST", 5));
    x->bal = ct_balance_defaults();
    x->bal.balance = env_int("RADIANCE_CPU_TAIL_BALANCE", 1) != 0 ? 1 : 0;
    x->bal.min_rows = std::max(0, env_int("RADIANCE_CT_BAL_MIN_ROWS", x->bal.min_rows));
    x->bal.c_exp_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_C_EXP", x->bal.c_exp_us));
    x->bal.c_row_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_C_ROW", x->bal.c_row_us));
    x->bal.g_exp_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_G_EXP", x->bal.g_exp_us));
    x->bal.g_row_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_G_ROW", x->bal.g_row_us));
    x->bal.g_vram_exp_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_V_EXP", x->bal.g_vram_exp_us));
    x->bal.g_vram_row_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_V_ROW", x->bal.g_vram_row_us));
    x->bal.g_vram_row_p64_us = std::max(0.0f, env_float("RADIANCE_CT_BAL_V_ROW_P64", x->bal.g_vram_row_p64_us));
    {
        const int dc = env_int("RADIANCE_CPUTAIL_DN_CHUNK", 32);
        x->dn_chunk = (dc == 16 || dc == 32 || dc == 64 || dc == 128) ? dc : 32;
    }
    x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    x->idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    const int watchdog_ms = env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000);
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    if (n > kCtMaxPools)
        RAD_WARN("rank %d: cpu tail: %d pool extents exceed kCtMaxPools %d; truncating",
                 rank_, n, kCtMaxPools);
    uint64_t pool_tot_b = 0, pool_max_b = 0;
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        const uint64_t sz = hi[i] - lo[i];
        pool_tot_b += sz;
        if (sz > pool_max_b) pool_max_b = sz;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    RAD_INFO("rank %d: cpu tail: covering %d pool extent(s), total %.2f GiB (largest %.2f GiB)",
             rank_, x->pools.n, (double)pool_tot_b / (1024.0 * 1024.0 * 1024.0),
             (double)pool_max_b / (1024.0 * 1024.0 * 1024.0));
    if (rad_dev_set(device_) < 0) return;
    x->limit = ct_watchdog_ticks(watchdog_ms, rad_ct_wall_clock_khz(device_), &x->wall_khz);
    const int numa_nodes = ct_online_numa_nodes();
    const int numa_node = numa_nodes >= 2 ? (rank_ % numa_nodes) : -1;
    rad_dev_set_pinned_numa_override(numa_node);
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)kCtMaxSlots * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 4 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    rad_dev_set_pinned_numa_override(-1);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    /* Start fb sized for MXFP4 (16 * kCtMaxFf * 4 = 448 KiB); grow lazily to
     * kCtMaxSlots * 2 * kCtFbFf floats (32 MiB) only if an i8 layer actually binds. */
    const size_t init_fb_floats = (size_t)16 * kCtMaxFf;
    x->fb    = (float*)rad_dev_alloc((int64_t)(init_fb_floats * sizeof(float)), RAD_MEM_DEVICE);
    x->fb_floats = x->fb ? init_fb_floats : 0;
    x->d_maps = (uint8_t*)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe, RAD_MEM_DEVICE);
    const bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
                    x->d_maps &&
                    rad_dev_device_ptr(x->box) == (void*)x->box &&
                    rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) ==
                        (void*)(uintptr_t)x->pools.lo[0] &&
                    rad_memset_async(x->ctl, 0, sizeof(CtCtl), stream_) >= 0 &&
                    rad_memset_async(x->d_maps, 0, (int64_t)kCtMaxLayers * kCtMaxNe, stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    std::memset(x->done, 0, 64);
    std::memset(x->plane, 0, (size_t)kCtMaxSlots * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 4 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->h_dmaps.assign((size_t)kCtMaxLayers * kCtMaxNe, 0u);
    x->layers.resize(kCtMaxLayers);
    /* Bind scratch buffers to this rank's NUMA node via raw SYS_mbind, and defer zeroing
     * (first-touch) to ct_worker thread 0 right after pthread_setaffinity_np. */
    x->a_q.alloc_numa((size_t)kCtMaxRows * kCtMaxEmbd, numa_node);
    x->a_bias.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 8), numa_node);
    x->a_sc.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 128), numa_node);
    x->gbuf.alloc_numa((size_t)kCtMaxSlots * 2 * kCtMaxFf, numa_node);
    x->q_q.alloc_numa((size_t)kCtMaxSlots * kCtMaxFf, numa_node);
    x->q_bias.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 8), numa_node);
    x->q_sc.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 128), numa_node);
    const int isa_cur = ct_isa();
    if (x->mx_legacy || (isa_cur != 2 && isa_cur != 4)) {
        x->mx_a_even.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 2), numa_node);
        x->mx_a_odd.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 2), numa_node);
        x->mx_q_even.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 2), numa_node);
        x->mx_q_odd.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 2), numa_node);
    }
    if ((isa_cur == 2 || isa_cur == 4) && !x->mx_legacy) {
        x->mx_a16_even.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 2), numa_node);
        x->mx_a16_odd.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 2), numa_node);
        x->mx_a16_sc.alloc_numa((size_t)kCtMaxRows * (kCtMaxEmbd / 32), numa_node);
        x->mx_q16_even.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 2), numa_node);
        x->mx_q16_odd.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 2), numa_node);
        x->mx_q16_sc.alloc_numa((size_t)kCtMaxSlots * (kCtMaxFf / 32), numa_node);
    }
    x->defer_scratch_zero = true;
    x->scratch_ready.store(false, std::memory_order_relaxed);
    x->last_log_ns = rad_mono_ns();
    x->group_key = registry_;
    x->group_dead = ct_group_dead_acquire(x->group_key);
    CtState* xs = x.get();
    RAD_INFO("rank %d: cpu tail armed (int8 rotated / mxfp4 experts): %d workers once a layer binds, at "
             "most %d experts a layer%s, %d pool range(s), prefill_max_exp_rows %d, "
             "workers block after %llu ms idle, watchdog %llu ms (%llu kHz wall clock) then the "
             "card recomputes, off after %d timeouts%s",
             rank_, xs->nthr, xs->cap, xs->check ? ", CHECK mode (the card computes them too)" : "",
             xs->pools.n, xs->prefill_max_exp_rows, (unsigned long long)(xs->idle_ns / 1000000ull),
             xs->limit / xs->wall_khz, xs->wall_khz, xs->max_timeouts,
             xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                        xs->stall_layer, (unsigned long long)xs->stall_after).c_str()
                                  : "");
    ct_ = std::move(x);
#endif
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
    if (x.d_maps) rad_dev_free(x.d_maps, RAD_MEM_DEVICE);
    x.fb_floats = 0;
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    ct_stop_workers(x);
    if (x.n_layers) {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, merge "
                 "timeouts %llu; check rows %llu rel l2 %.3e max abs %.3e", x.rank,
                 (unsigned long long)x.n_layers, (double)x.n_jobs_tot / (double)x.n_layers,
                 x.busy_us / (double)x.n_layers, (unsigned long long)x.hst->timeouts,
                 (unsigned long long)x.hst->checked_rows, rel, x.hst->max_abs);
    }
    ct_group_dead_release(x.group_key, x.group_dead);
    {
        std::lock_guard<std::mutex> lk(g_place_mu);
        g_place.erase(&x);
    }
    ct_free(x);
    ct_.reset();
}

namespace {
/* The reasons past ct_post_refusal's numbers: the pass's buffers (Ctx::ct_post), then
 * Ctx::ct_bind's per expert, kCtWhyBind + 0..5. One bit each in CtState::told. */
constexpr int kCtWhyBufs = kCtPostLimits + 1;
constexpr int kCtWhyBind = kCtPostLimits + 2;
constexpr int kCtWhyWait = kCtPostLimits + 10;
static_assert(kCtWhyWait < 32 && kCtWhyBind + 5 < kCtWhyWait, "CtState::told has a bit a reason");

/* True the first time this rank meets reason `no`: a reason is said once. */
bool ct_first(CtState& x, int no) {
    const uint32_t bit = 1u << no;
    if (x.told & bit) return false;
    x.told |= bit;
    return true;
}
}  // namespace

int ct_post_refusal(const RadCpuTail& d, std::string* why) {
    const long long l = d.layer, r = d.rows, k = d.top_k, ne = d.n_reg, e = d.n_embd,
                    ag = d.a_group, w = d.wmax, q0 = d.wq[0], q1 = d.wq[1];
    /* The line is made only when asked for: a refused layer is refused at every issue. */
    auto no = [why](int n, auto&& say) {
        if (why) *why = say();
        return n;
    };
    if (l < 0 || l >= kCtMaxLayers)
        return no(1, [&] {
            return fmt("layer %lld is outside [0, kCtMaxLayers %d)", l, kCtMaxLayers);
        });
    if (r <= 0 || r > kCtMaxRows)
        return no(2, [&] { return fmt("rows %lld is outside [1, kCtMaxRows %d]", r, kCtMaxRows); });
    if (r * k > kCtMaxPostSlots)
        return no(3, [&] {
            return fmt("rows %lld x top_k %lld = %lld > kCtMaxPostSlots %d", r, k, r * k,
                       kCtMaxPostSlots);
        });
    if (ne <= 0 || ne > kCtMaxNe)
        return no(4, [&] { return fmt("n_reg %lld is outside [1, kCtMaxNe %d]", ne, kCtMaxNe); });
    if (e > kCtMaxEmbd)
        return no(5, [&] { return fmt("n_embd %lld > kCtMaxEmbd %d", e, kCtMaxEmbd); });
    if (e % 128)
        return no(6, [&] { return fmt("n_embd %lld is not a multiple of 128", e); });
    if (d.fmt == kCtFmtMxfp4) {
        if (ag != 32)
            return no(7, [&] { return fmt("mxfp4 a_group %lld is not 32", ag); });
        if (e % ag)
            return no(8, [&] { return fmt("n_embd %lld is not a multiple of a_group %lld", e, ag); });
        if (w > kCtMaxFf)
            return no(9, [&] { return fmt("wmax %lld > kCtMaxFf %d", w, kCtMaxFf); });
        if (q0 % 128 || q1 % 128)
            return no(10, [&] {
                return fmt("class widths %lld and %lld are not multiples of 128", q0, q1);
            });
        if (!d.parts)
            return no(11, [&] { return fmt("layer %lld passed no expert handles", l); });
        if (q0 > w || q1 > w)
            return no(14, [&] {
                return fmt("class widths %lld and %lld are not within wmax %lld", q0, q1, w);
            });
        return 0;
    }
    if (d.fmt != kCtFmtI8)
        return no(7, [&] { return fmt("unsupported cpu tail fmt %d", (int)d.fmt); });
    if (ag != 128 && ag != 256)
        return no(7, [&] { return fmt("a_group %lld is neither 128 nor 256", ag); });
    if (e % ag)
        return no(8, [&] { return fmt("n_embd %lld is not a multiple of a_group %lld", e, ag); });
    if (w > kCtMaxFf)
        return no(9, [&] { return fmt("wmax %lld > kCtMaxFf %d", w, kCtMaxFf); });
    if (q0 % 128 || q1 % 128)
        return no(10, [&] {
            return fmt("class widths %lld and %lld are not multiples of 128", q0, q1);
        });
    if (!d.parts)
        return no(11, [&] { return fmt("layer %lld passed no expert handles", l); });
    if (e > kCtFbEmbd)
        return no(12, [&] {
            return fmt("n_embd %lld > kCtFbEmbd %d, the widest the merge's on-card fallback serves",
                       e, kCtFbEmbd);
        });
    if (w > kCtFbFf)
        return no(13, [&] {
            return fmt("wmax %lld > kCtFbFf %d, the widest expert class on a rank the merge's "
                       "on-card fallback serves; more ranks narrow it", w, kCtFbFf);
        });
    if (q0 > w || q1 > w)
        return no(14, [&] {
            return fmt("class widths %lld and %lld are not within wmax %lld", q0, q1, w);
        });
    return 0;
}

void ct_layer_bind(CtLayer& L, bool all, int64_t n_ok) {
    if (!all) return;
    L.bound = true;
    L.n_ok = n_ok;
}

/* The layer's map from expert place to its four table entries; false until every table is bound,
 * and `n_ok` the experts it serves. Host memory only, so it may run inside a recorded pass. An
 * expert whose weights the CPU cannot read stays on the card (a null entry): once the layer binds,
 * the first such reason is said once a rank with the count, and when it is every expert, that the
 * layer is not posted (ct_layer_posts). */
bool Ctx::ct_bind(int layer, const RadCpuTail& d, int64_t* n_ok) {
    CtState& x = *ct_;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 4;
    bool all = true;
    static const char* const kPart[4] = { "gate_up codes", "gate_up scales", "down codes",
                                          "down scales" };
    int64_t n_off = 0;
    int off_no = 0;
    std::string off_why;
    auto off = [&](int no, int64_t e, int k, auto&& say) {
        ++n_off;
        if (!off_no && !((x.told >> (kCtWhyBind + no)) & 1u)) {
            off_no = kCtWhyBind + no;
            off_why = fmt("expert %lld's %s: %s", (long long)e, k >= 0 ? kPart[k] : "weights",
                          say().c_str());
        }
    };
    for (int64_t e = 0; e < d.n_reg; ++e) {
        void** ent[4] = {};
        int32_t part_slots[4] = { -1, -1, -1, -1 };
        const int64_t fc = d.wq[e & 1];
        bool usable = fc > 0 && d.n_embd > 0 && program_ != nullptr;
        if (!usable)
            off(0, e, -1, [&] {
                return fmt("class width %lld, n_embd %lld%s", (long long)fc, (long long)d.n_embd,
                           program_ ? "" : ", no program");
            });
        for (int k = 0; k < 4 && usable; ++k) {
            const rad_weight w = d.parts[e * 4 + k];
            if (!w || (size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0 ||
                (size_t)w >= program_->weights.size()) {
                usable = false;
                off(1, e, k, [&] {
                    return fmt("weight %u is not in a weight table", (unsigned)w);
                });
                break;
            }
            /* Only plain row-major int8 codes + bf16 1x128 scales (no relayout / bit-packed
             * trellis / f32 scales) are readable by ct_worker and ct_fallback_job. */
            const WeightInfo& wi = program_->weights[(size_t)w];
            const bool is_mx = (d.fmt == kCtFmtMxfp4);
            const uint32_t want_dt = is_mx
                ? ((k == 0 || k == 2) ? (uint32_t)RAD_FP4E2M1 : (uint32_t)RAD_E8M0)
                : ((k == 0 || k == 2) ? (uint32_t)RAD_I8 : (uint32_t)RAD_BF16);
            const int64_t want_b = is_mx
                ? ((k == 0) ? (fc * (d.n_embd / 2))
                   : (k == 1) ? (fc * (d.n_embd / 32))
                   : (k == 2) ? (d.n_embd * (fc / 2))
                              : (d.n_embd * (fc / 32)))
                : ((k == 0) ? (2 * fc * d.n_embd)
                   : (k == 1) ? (2 * fc * (d.n_embd / 128) * 2)
                   : (k == 2) ? (d.n_embd * fc)
                              : (d.n_embd * (fc / 128) * 2));
            const int64_t got_b = wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
            if (!wi.layout_tag.empty() || wi.decl.dtype != want_dt || got_b != want_b) {
                usable = false;
                if (!wi.layout_tag.empty())
                    off(2, e, k, [&] {
                        return fmt("laid out for its kernel ('%s'); the CPU reads plain row-major "
                                   "int8 codes and bf16 1x128 scales", wi.layout_tag.c_str());
                    });
                else if (wi.decl.dtype != want_dt)
                    off(3, e, k, [&] {
                        return fmt("%s, the CPU reads %s", rad_dtype_name(wi.decl.dtype),
                                   rad_dtype_name(want_dt));
                    });
                else
                    off(4, e, k, [&] {
                        return fmt("%lld bytes, the CPU reads %lld", (long long)got_b,
                                   (long long)want_b);
                    });
                break;
            }
            /* A weight read by two ops is in two tables (MoeQ's moe_gemm_q and the fused
             * moe_gemm_q_gated or moe_gemm_q_relu2_fp8 list one run of gate_up); the mover keeps
             * the entry current in every table that has been made. The chain holds the newest
             * member first. */
            int32_t chain[4];
            int nt = 0;
            for (int32_t mi = wmemb_head_[w]; mi >= 0; mi = wmemb_[(size_t)mi].next) {
                if (nt < 4) chain[nt] = mi;
                ++nt;
            }
            if (nt > 2) {
                usable = false;
                off(5, e, k, [&] { return std::string("in more than two weight tables"); });
                break;
            }
            /* Of the tables that list the weight, the one made first that exists now: a table is
             * made at its op's first issue, and a pass the tail posts issues the plain form while
             * a pass it leaves issues the fused one, so the plain table may never be made. */
            bool made[2] = { false, false };
            for (int i = 0; i < nt; ++i) {
                const WeightTable& ti = wtabs_[(size_t)wmemb_[(size_t)chain[i]].slot];
                made[i] = ti.dev && ti.checked;
            }
            const int pick = ct_pick_made(made, nt);
            if (pick < 0) { all = false; usable = false; break; }
            const WMemb& m = wmemb_[(size_t)chain[pick]];
            const WeightTable& t = wtabs_[(size_t)m.slot];
            ent[k] = (void**)t.dev + m.entry;
            part_slots[k] = m.slot;
        }
        if (usable) {
            ++*n_ok;
            std::vector<int32_t>& sl = x.layers[(size_t)layer].slots;
            for (int k = 0; k < 4; ++k)
                if (part_slots[k] >= 0 && std::find(sl.begin(), sl.end(), part_slots[k]) == sl.end())
                    sl.push_back(part_slots[k]);
        }
        for (int k = 0; k < 4; ++k)
            __atomic_store_n(&map[e * 4 + k], usable ? (void*)ent[k] : nullptr, __ATOMIC_RELAXED);
        if ((size_t)layer * kCtMaxNe + (size_t)e < x.h_dmaps.size())
            x.h_dmaps[(size_t)layer * kCtMaxNe + (size_t)e] = usable ? 1u : 0u;
    }
    /* A table not made yet is no reason: the layer binds at a later issue and is counted then. */
    if (all && off_no && ct_first(x, off_no)) {
        if (*n_ok == 0)
            RAD_WARN("rank %d: cpu tail: layer %d stays on the card: none of its %lld experts can "
                     "be served: %s (said once a rank and reason)", x.rank, layer,
                     (long long)d.n_reg, off_why.c_str());
        else
            RAD_WARN("rank %d: cpu tail: layer %d binds, but %lld of %lld experts stay on the "
                     "card: %s (said once a rank and reason)", x.rank, layer, (long long)n_off,
                     (long long)d.n_reg, off_why.c_str());
    }
    return all;
}

/* table_refresh's patch walk for ct_post, which runs ahead of the GEMM that owns the table: an
 * entry that has no pointer yet (a file-tier unit the stager has not staged) is written null, so
 * ct_post leaves that expert on the card, instead of failing the step; and the pending entries stay
 * pending, so the GEMM's own refresh after the stager patches them again. */
int Ctx::ct_refresh_live(WeightTable& t) {
    if (!t.checked || !t.dev) return RAD_OK;
    WtabBatch b;
    const size_t slot = (size_t)(&t - wtabs_.data());
    auto one = [&](int64_t e) -> int {
        if (e < 0 || e >= t.n) return RAD_OK;
        void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
        for (uint32_t i = 0; i < b.patch.n; ++i)
            if (b.slot[i] == slot && b.ent[i] == e) { b.patch.val[i] = p; return RAD_OK; }
        if (t.cur[(size_t)e] == p) return RAD_OK;
        const uint32_t k = b.patch.n;
        b.patch.dst[k] = static_cast<void**>(t.dev) + e;
        b.patch.val[k] = p;
        b.slot[k] = slot;
        b.ent[k] = e;
        if (++b.patch.n == (uint32_t)kWtabPatch) RAD_TRY(wtab_dispatch(b));
        return RAD_OK;
    };
    if (t.full) {
        for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
    } else {
        for (int32_t e : t.pend) RAD_TRY(one(e));
    }
    return wtab_dispatch(b);
}

/* One weight table brought up to the mover's residency ahead of the post, recorded on a tape as a
 * kTapeCtTable step (the play refreshes the same table again). */
bool Ctx::ct_layer_dirty(int layer) const {
    if (!ct_ || layer < 0 || (size_t)layer >= ct_->layers.size()) return false;
    for (int32_t s : ct_->layers[(size_t)layer].slots) {
        if (s < 0 || (size_t)s >= wtabs_.size()) continue;
        const WeightTable& t = wtabs_[(size_t)s];
        if (t.checked && t.dev && (t.full || !t.pend.empty())) return true;
    }
    return false;
}

int Ctx::ct_refresh_layer_live(int layer) {
    if (!ct_ || layer < 0 || (size_t)layer >= ct_->layers.size()) return RAD_OK;
    WtabBatch b;
    for (int32_t s : ct_->layers[(size_t)layer].slots) {
        if (s < 0 || (size_t)s >= wtabs_.size()) continue;
        WeightTable& t = wtabs_[(size_t)s];
        if (!t.checked || !t.dev || (!t.full && t.pend.empty())) continue;
        const size_t slot = (size_t)s;
        auto one = [&](int64_t e) -> int {
            if (e < 0 || e >= t.n) return RAD_OK;
            void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
            for (uint32_t i = 0; i < b.patch.n; ++i)
                if (b.slot[i] == slot && b.ent[i] == e) { b.patch.val[i] = p; return RAD_OK; }
            if (t.cur[(size_t)e] == p) return RAD_OK;
            const uint32_t k = b.patch.n;
            b.patch.dst[k] = static_cast<void**>(t.dev) + e;
            b.patch.val[k] = p;
            b.slot[k] = slot;
            b.ent[k] = e;
            if (++b.patch.n == (uint32_t)kWtabPatch) RAD_TRY(wtab_dispatch(b));
            return RAD_OK;
        };
        if (t.full) {
            for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
        } else {
            for (int32_t e : t.pend) RAD_TRY(one(e));
        }
    }
    return wtab_dispatch(b);
}

int Ctx::ct_refresh_layer(int layer, const std::vector<int32_t>& slots) {
    if (slots.empty()) return RAD_OK;
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtLayerTable;
        st.lane = (uint8_t)lane_;
        st.opd = 0;
        st.a = layer;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (ct_layer_dirty(layer)) rc = ct_refresh_layer_live(layer);
    if (rec_) tape_pause(false);
    return rc;
}

int Ctx::ct_refresh_slot(int32_t slot) {
    if (slot < 0 || (size_t)slot >= wtabs_.size()) return RAD_OK;
    WeightTable& t = wtabs_[(size_t)slot];
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtTable;
        st.lane = (uint8_t)lane_;
        st.opd = 1;
        st.a = slot;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (t.full || !t.pend.empty()) rc = ct_refresh_live(t);
    if (rec_) tape_pause(false);
    return rc;
}

int Ctx::ct_max_rows() const {
    return ct_ ? ct_->prefill_max : 0;
}

int Ctx::ct_post(const RadCpuTail* d) {
    if (!ct_ || !d || staging_) return 0;
    CtState& x = *ct_;
    /* Outside what the merge's fallback serves: the layer stays on the card, and the first layer
     * refused for a reason says it. */
    if (const int no = ct_post_refusal(*d, nullptr)) {
        std::string why;
        if (ct_first(x, no) && ct_post_refusal(*d, &why))
            RAD_WARN("rank %d: cpu tail: layer %d stays on the card: %s (said once a rank and "
                     "reason)", rank_, d->layer, why.c_str());
        return 0;
    }
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.wq[0] = d->wq[0]; L.wq[1] = d->wq[1]; L.wmax = d->wmax; L.fmt = d->fmt;
        L.seen = true;
    } else if (L.fmt != d->fmt) {
        return 0;
    }
    if (!L.bound) {
        L.slots.clear();
        int64_t n_ok = 0;
        const bool all = ct_bind(d->layer, *d, &n_ok);
        ct_layer_bind(L, all, n_ok);
        if (!L.bound) {
            /* Before the GEMMs' first issue: the pass stays on the card, and no recording of it is
             * kept (the next issue refreshes and posts; see ct_unready_). */
            ct_unready_ = true;
            if (++L.unready == kCtWaitWarn && ct_first(x, kCtWhyWait))
                RAD_WARN("rank %d: cpu tail: layer %d still waits for its GEMM tables after %d "
                         "posts: no table that lists its weights has been made (said once a rank "
                         "and reason)", rank_, d->layer, kCtWaitWarn);
            return 0;
        }
        if (ct_layer_posts(L) && !x.started) {
            x.started = true;
            CtState* xs = &x;
            ct_choose_cpus(*xs, device_);
            for (int i = 0; i < xs->nthr; ++i) xs->thr.emplace_back([xs, i] { ct_worker(*xs, i); });
            RAD_INFO("rank %d: cpu tail: %d workers started at layer %d", rank_, xs->nthr,
                     d->layer);
        }
    }
    /* No expert of this layer can be served (ct_bind said why): the layer stays on the card as if
     * the tail were off, its routed GEMM in whichever form it would take. */
    if (!ct_layer_posts(L)) return 0;
    /* Sync the 512 B/layer VRAM servability bitmap once per bound layer (off tape). */
    if (!L.d_maps_ok && x.d_maps && !x.h_dmaps.empty()) {
        if (rec_) { tape_cut(); tape_pause(true); }
        const int rc = rad_memcpy_async(x.d_maps + (size_t)d->layer * kCtMaxNe,
                                        x.h_dmaps.data() + (size_t)d->layer * kCtMaxNe,
                                        (int64_t)kCtMaxNe, cur_stream());
        if (rc == RAD_OK && rad_stream_sync(cur_stream()) == RAD_OK) L.d_maps_ok = true;
        if (rec_) tape_pause(false);
    }
    /* Grow device fb lazily only if an i8 layer actually binds (MXFP4 keeps 448 KiB). */
    if (d->fmt == kCtFmtI8) {
        const size_t need_fb = std::max((size_t)kCtMaxSlots * 2 * kCtFbFf, (size_t)16 * kCtMaxFf);
        if (x.fb_floats < need_fb) {
            if (rec_) { tape_cut(); tape_pause(true); }
            float* new_fb = (float*)rad_dev_alloc((int64_t)(need_fb * sizeof(float)), RAD_MEM_DEVICE);
            if (new_fb) {
                rad_stream_sync(cur_stream());
                if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
                x.fb = new_fb;
                x.fb_floats = need_fb;
            }
            if (rec_) tape_pause(false);
            if (x.fb_floats < need_fb) {
                if (ct_first(x, kCtWhyBufs))
                    RAD_WARN("rank %d: cpu tail: layer %d stays on the card: failed to grow i8 fb buffer",
                             rank_, d->layer);
                return 0;
            }
        }
    }
    /* The card's entries as the mover has them now, not as the last pass left them (an expert
     * promoted out of the pool since may have its old slot refilled): a table is otherwise
     * refreshed only at its GEMM's issue, after this post. A host step on a tape (kTapeCtTable).
     * A file-tier entry not staged yet reads null: that expert stays on the card. */
    RAD_TRY(ct_refresh_layer(d->layer, L.slots));
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    int32_t* inv = d->inv ? (int32_t*)buf_ptr(d->inv) : nullptr;
    const char* aq = (const char*)buf_ptr(d->aq);
    const char* as = (const char*)buf_ptr(d->as);
    if (!eoff || !sorted || !aq || !as) {
        if (ct_first(x, kCtWhyBufs))
            RAD_WARN("rank %d: cpu tail: layer %d stays on the card: the pass's %s buffer has no "
                     "address (said once a rank and reason)", rank_, d->layer,
                     !eoff ? "eoff" : !sorted ? "sorted" : !aq ? "aq" : "as");
        return 0;
    }
    static const int prefill_cap = env_int("RADIANCE_CPU_TAIL_PREFILL_CAP", 0);
    int eff_cap = x.cap;
    if (d->rows > 16 && prefill_cap > 0)
        eff_cap = std::min(eff_cap, std::min(prefill_cap, kCtMaxJobs));
    const int64_t n_as = d->n_embd / d->a_group;
    if (rad_ct_post_launch(eoff, sorted, inv, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4),
                           L.d_maps_ok ? (x.d_maps + (size_t)d->layer * kCtMaxNe) : nullptr,
                           x.pools,
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, eff_cap, x.gpu_share, x.gpu_min_host,
                           x.prefill_max_exp_rows, x.bal, x.check, x.box, x.done, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax, (int)d->fmt,
                           d->relu2_limit, (int)d->relu2_round, (int)d->ue8m0,
                           (void*)cur_stream()))
        return RAD_E_DEVICE;
    return 1;
}

int Ctx::ct_merge(rad_buf edn, int64_t n_embd) {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(edn);
    if (!y) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, (int)n_embd, x.check, x.hst, x.box, x.fb,
                            x.limit, x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    x.eng_idle.store(0);
    x.kick.fetch_add(1);
    if (x.t0_sleeping.load()) futex_wake_all(&x.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(rad_mono_ns());
        x.eng_idle.store(1);
    }
}

/* Reconciles this rank's `hst->dead` with its engine's shared `group_dead` so sibling TP ranks of
 * the same engine stay on the same path without poisoning unrelated engines in a fleet process.
 * Returns true once when a peer rank switched off first and this rank must write `ctl->dead`. */
bool ct_poll_dead(CtState& x) {
    auto* gdead = x.group_dead.get();
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_RELAXED);
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for this engine "
                "(pure GPU path, requests unaffected)", x.rank, t);
        if (gdead) gdead->store(1, std::memory_order_release);
        return false;
    }
    if (!x.dead_told && gdead && gdead->load(std::memory_order_acquire)) {
        x.dead_told = true;
        return true;
    }
    return false;
}

/* After a step's collect: one WARN per merge that ran past the watchdog (the card recomputed its
 * jobs, the output is correct), one ERR when the tail switched itself off. */
void Ctx::ct_poll() {
    if (!ct_) return;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t != x.told_timeouts) {
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (watchdog "
                 "%llu ms); the card recomputed its %u CPU experts, the step's output is unaffected "
                 "(event %llu of %d before the tail switches off%s)",
                 rank_, x.hst->err_layer, (double)x.hst->wait_ticks / (double)x.wall_khz,
                 x.limit / x.wall_khz,
                 x.hst->fallback_jobs, t, x.max_timeouts,
                 t - x.told_timeouts > 1 ? fmt("; %llu events since the last step",
                                               t - x.told_timeouts).c_str() : "");
        x.told_timeouts = t;
    }
    if (ct_poll_dead(x)) {
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too for "
                    "this engine (pure GPU path, requests unaffected)", rank_);
    }
}

}  /* namespace rad */
