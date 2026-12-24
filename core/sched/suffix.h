/* suffix.h -- SuffixDecoding's proposal for a hybrid step selector (--draft-suffix, docs/GUIDE.md).
 * Backed by crates/rad-sched/src/suffix.rs.
 */
#pragma once
#include "ngram.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace rad {

/* Optional single-digit ASCII vocabulary mapping ('0'..'9') for safe stride-1 progressions. */
struct DigitVocabTable {
    int32_t digit_ids[10] = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    bool    valid = false;

    static DigitVocabTable from_digits(const int32_t ids[10]) {
        DigitVocabTable t;
        t.valid = true;
        for (int i = 0; i < 10; ++i) {
            t.digit_ids[i] = ids[i];
            if (ids[i] < 0) t.valid = false;
        }
        return t;
    }
    int digit_value(int32_t id) const {
        if (!valid) return -1;
        for (int i = 0; i < 10; ++i)
            if (digit_ids[i] == id) return i;
        return -1;
    }
    int32_t next_digit(int32_t id) const {
        const int d = digit_value(id);
        return (d >= 0 && d < 9) ? digit_ids[d + 1] : -1;
    }
};

/* Anti-thrashing gate for SuffixDecoding preemption against GPU draft heads. */
struct SuffixGate {
    float    acc_ema = 0.90f;
    uint32_t miss_streak = 0;
    uint32_t cooldown = 0;
    uint32_t steps = 0;
    uint32_t good_steps = 0;
    bool     last_rejected = false;
    uint32_t sfx_burst_max = 12;
    bool     v2 = false;

    SuffixGate() {
        const char* ev = std::getenv("RADIANCE_SUFFIX_GATE_V2");
        if (ev && *ev) v2 = (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "true") == 0 ||
                             std::strcmp(ev, "TRUE") == 0);
        const char* bv = std::getenv("RADIANCE_DRAFT_SUFFIX_BURST_MAX");
        if (bv && *bv) {
            const long b = std::strtol(bv, nullptr, 10);
            if (b >= 1) sfx_burst_max = (uint32_t)b;
        }
    }

    void reset() {
        acc_ema = 0.90f;
        miss_streak = 0;
        cooldown = 0;
        steps = 0;
        good_steps = 0;
        last_rejected = false;
    }

    void observe_head() { last_rejected = false; }

    bool should_preempt(int prop_len, int match_len, float expect, int min_match, float min_expect,
                        bool head_active, float head_exp_acc, float head_cost_ms, float sfx_cost_ms,
                        float min_gain) {
        if (prop_len < min_match || expect < min_expect) return false;
        if (head_active) {
            int req_match = (steps == 0 && miss_streak == 0 && !last_rejected) ? min_match
                          : (steps > 0 && miss_streak == 0 && acc_ema >= 0.80f) ? (min_match + 1)
                                                                                : (min_match + 2);
            if (v2 && last_rejected) req_match = std::max(req_match, min_match + 3);
            if (match_len < req_match) {
                if (cooldown > 0) --cooldown;
                return false;
            }
        }
        const bool proven_verbatim_relock =
            v2 && good_steps >= 2 && match_len >= 12 && prop_len >= 8 && expect >= 8.0f;
        if (cooldown > 0) {
            if (proven_verbatim_relock ||
                (match_len >= min_match + 2 && prop_len >= min_match + 2 && acc_ema >= 0.65f)) {
                cooldown = 0;
            } else {
                --cooldown;
                return false;
            }
        }
        const float eff_acc = proven_verbatim_relock ? std::max(acc_ema, 0.85f) : acc_ema;
        const float eff_expect = expect * eff_acc;
        if (eff_expect < min_expect) return false;
        if (!head_active) return true;
        if (eff_expect <= head_exp_acc) return false;
        const float sfx_u = (1.0f + eff_expect) / std::max(sfx_cost_ms, 1.0f);
        const float head_u = (1.0f + std::max(head_exp_acc, 0.0f)) / std::max(head_cost_ms, 1.0f);
        return sfx_u >= head_u * min_gain;
    }

    void observe(int nd, int k) {
        if (nd <= 0 || k < 0) return;
        const float rate = (float)k / (float)nd;
        const float alpha = (v2 && good_steps >= 3 && miss_streak == 0) ? 0.25f : 0.45f;
        acc_ema = (1.0f - alpha) * acc_ema + alpha * rate;
        ++steps;
        last_rejected = (k == 0) || (k < nd && (nd - k) >= 4 && k * 2 >= nd);
        if (k >= 4 && k * 2 >= nd) ++good_steps;
        if (k < 2 || k * 2 < nd) {
            ++miss_streak;
            const uint32_t sh = miss_streak > 0 ? std::min<uint32_t>(miss_streak - 1, 3u) : 0u;
            cooldown = std::min<uint32_t>(16u, 2u << sh);
        } else {
            miss_streak = 0;
            cooldown = 0;
        }
    }
};

class SuffixIndex {
public:
    enum { kExtra = 3, kMaxK = 12 };

    struct Out {
        int   n = 0;
        int   match = 0;
        float score = 0.0f;
        float expect = 0.0f;
    };

    SuffixIndex() = default;
    ~SuffixIndex() { if (rust_) rad_rust_suffix_free(rust_); }
    SuffixIndex(const SuffixIndex&) = delete;
    SuffixIndex& operator=(const SuffixIndex&) = delete;
    SuffixIndex(SuffixIndex&& o) noexcept : rust_(o.rust_) { o.rust_ = nullptr; }
    SuffixIndex& operator=(SuffixIndex&& o) noexcept {
        if (this != &o) {
            if (rust_) rad_rust_suffix_free(rust_);
            rust_ = o.rust_;
            o.rust_ = nullptr;
        }
        return *this;
    }

    void reset(uint64_t owner = 0) {
        if (!rust_ && owner != 0) rust_ = rad_rust_suffix_new();
        if (rust_) rad_rust_suffix_reset(rust_, owner);
    }
    uint64_t owner() const { return rust_ ? rad_rust_suffix_owner(rust_) : 0; }
    void set_digits(const DigitVocabTable& d) {
        if (!rust_) rust_ = rad_rust_suffix_new();
        rad_rust_suffix_set_digits(rust_, d.valid ? d.digit_ids : nullptr);
    }

    Out propose(const TokenSeq& seq, uint64_t owner, int min_match, int max_rows, float min_score,
                int32_t* out) {
        Out r;
        if (min_match < 1 || min_match > kMaxK || max_rows < 1 || seq.size() <= min_match) return r;
        if (!rust_) rust_ = rad_rust_suffix_new();
        const RadRustSuffixOut ro = rad_rust_suffix_propose(
            rust_, seq.a, seq.na, seq.b, seq.nb, owner, min_match, max_rows, min_score, out);
        r.n = ro.n;
        r.match = ro.match_len;
        r.score = ro.score;
        r.expect = ro.expect;
        return r;
    }

    static bool sam_progression_enabled() { return rad_rust_suffix_sam_progression_enabled(); }
    static Out propose_stride1_progression(const TokenSeq& seq, const DigitVocabTable* digits,
                                           int min_match, int max_rows, int32_t* out) {
        Out r;
        const RadRustSuffixOut ro = rad_rust_suffix_propose_stride1_progression(
            seq.a, seq.na, seq.b, seq.nb,
            (digits && digits->valid) ? digits->digit_ids : nullptr,
            min_match, max_rows, out);
        r.n = ro.n;
        r.match = ro.match_len;
        r.score = ro.score;
        r.expect = ro.expect;
        return r;
    }

    int64_t indexed() const { return rust_ ? rad_rust_suffix_indexed(rust_) : 0; }
    size_t  bytes() const { return rust_ ? rad_rust_suffix_bytes(rust_) : 0; }

    bool gate_should_preempt(int prop_len, int match_len, float expect, int min_match,
                             float min_expect, bool head_active, float head_exp_acc,
                             float head_cost_ms, float sfx_cost_ms, float min_gain = 1.0f) {
        if (!rust_) rust_ = rad_rust_suffix_new();
        return rad_rust_suffix_gate_should_preempt(
            rust_, prop_len, match_len, expect, min_match, min_expect, head_active, head_exp_acc,
            head_cost_ms, sfx_cost_ms, min_gain);
    }
    void gate_observe(int drafted, int accepted) {
        if (rust_) rad_rust_suffix_gate_observe(rust_, drafted, accepted);
    }
    void gate_observe_head() {
        if (rust_) rad_rust_suffix_gate_observe_head(rust_);
    }
    bool gate_v2() const { return rust_ ? rad_rust_suffix_gate_v2(rust_) : false; }
    int burst_max() const {
        return rust_ ? rad_rust_suffix_gate_burst_max(rust_) : 12;
    }
    bool gate_cooling() const {
        return rust_ ? rad_rust_suffix_gate_cooling(rust_) : false;
    }

private:
    RadRustSuffixIndex* rust_ = nullptr;
};

}  /* namespace rad */
