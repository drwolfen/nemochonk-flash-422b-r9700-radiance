/* suffix.h -- SuffixDecoding's proposal for a hybrid step selector (--draft-suffix, docs/GUIDE.md).
 *
 * SuffixDecoding (Oliaro et al., arXiv 2411.04975) drafts from a suffix tree of earlier text: for
 * the longest suffix of the current context that occurred before, it expands the tokens that
 * followed, each node scored by the product of its followers' frequencies (D, the expected number of
 * accepted tokens along its path). Here the tree is the per-request one (prompt ++ output of this
 * request; no tree over other requests), reduced to what a chain needs:
 *
 *   - the earlier occurrence comes from the existing NgramIndex (the --spec-ngram matcher): the
 *     latest earlier occurrence of the longest recurring suffix of `min_match..min_match+3` tokens;
 *   - the frequency rule comes from two count tables over `min_match`-token contexts: how often a
 *     context was followed by anything, and by each token. A proposal token at depth j has
 *     C_j = count(context_j + token_j) / count(context_j) with context_j the last `min_match`
 *     tokens of the sequence extended by the proposal so far, and the chain is cut where its path
 *     score D_j = prod C_i falls under `min_score`.
 *
 * It is a heuristic and only that: every proposed token is verified (the sampler's own draw must
 * equal it), so a collision in the tables, a stale count or a wrong match changes how many tokens a
 * step lands, never which tokens come out. The tables key on 64-bit hashes and store 32 bits of the
 * key; a clash merges two contexts' counts.
 *
 * The index is incremental: each call indexes the tokens committed since the last one, prompt
 * included at the first, so a sequence is indexed once over its lifetime. Memory is about 8 bytes a
 * token per table and per NgramIndex pattern length (4 lengths).
 */
#pragma once
#include "ngram.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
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
    /* NgramIndex tries pattern lengths min_match .. min_match + kExtra, longest first: the proposal
     * follows the latest occurrence of the longest recurring suffix in that range. */
    enum { kExtra = 3, kMaxK = 12 };

    /* Forget the sequence; `owner` is the request id the next lookups are for. */
    void reset(uint64_t owner = 0) {
        ix_.reset(owner);
        followed_.clear();
        follow_.clear();
        filled_ = 0;
        k_ = 0;
        gate_.reset();
    }
    uint64_t owner() const { return ix_.owner(); }
    void set_digits(const DigitVocabTable& d) { digits_ = d; }
    SuffixGate& gate() { return gate_; }
    const SuffixGate& gate() const { return gate_; }
    bool gate_v2() const { return gate_.v2; }
    int burst_max() const { return (int)gate_.sfx_burst_max; }
    bool gate_cooling() const { return gate_.cooldown > 0; }
    void gate_observe(int drafted, int accepted) { gate_.observe(drafted, accepted); }
    void gate_observe_head() { gate_.observe_head(); }
    bool gate_should_preempt(int prop_len, int match_len, float expect, int min_match,
                             float min_expect, bool head_active, float head_exp_acc,
                             float head_cost_ms, float sfx_cost_ms, float min_gain) {
        return gate_.should_preempt(prop_len, match_len, expect, min_match, min_expect,
                                    head_active, head_exp_acc, head_cost_ms, sfx_cost_ms, min_gain);
    }

    struct Out {
        int   n = 0;          /* tokens proposed */
        int   match = 0;      /* how far the match behind the proposal runs back (>= min_match) */
        float score = 0.0f;   /* D of the last proposed node: the chance the whole chain is taken */
        float expect = 0.0f;  /* sum of D along the chain: expected accepted tokens */
    };

    /* The proposal for `seq`: at most `max_rows` tokens into `out` (the index is brought up to the
     * sequence first). n == 0 when the last `min_match` tokens did not occur before, or the first
     * token's own score is under `min_score`. 1 <= min_match <= kMaxK. */
    Out propose(const TokenSeq& seq, uint64_t owner, int min_match, int max_rows, float min_score,
                int32_t* out) {
        Out r;
        if (min_match < 1 || min_match > kMaxK || max_rows < 1 || seq.size() <= min_match) return r;
        if (ix_.owner() != owner || k_ != min_match) { reset(owner); k_ = min_match; }
        const int64_t L = seq.size();
        if (L < filled_) { reset(owner); k_ = min_match; }
        index_to(seq, L);
        int match = 0;
        const int n = ix_.propose(seq, min_match, min_match + kExtra, max_rows, out, &match, 64);
        if (n <= 0) {
            if (sam_progression_enabled())
                return propose_stride1_progression(seq, digits_.valid ? &digits_ : nullptr,
                                                   min_match, max_rows, out);
            return r;
        }
        /* Score the chain: the context moves forward over the proposal's own tokens. */
        int32_t win[kMaxK];
        for (int i = 0; i < k_; ++i) win[i] = seq[L - k_ + i];
        float d = 1.0f, sum = 0.0f;
        int m = 0;
        for (; m < n; ++m) {
            const uint64_t h = hash_ctx(win, k_);
            const uint32_t a = followed_.get(h);
            const uint32_t b = follow_.get(mix(h, (uint64_t)(uint32_t)out[m]));
            if (a == 0 || b == 0) break;                   /* a path the history never took */
            const float c = (float)b / (float)a;
            if (d * c < min_score) break;
            d *= c;
            sum += d;
            for (int i = 0; i + 1 < k_; ++i) win[i] = win[i + 1];
            win[k_ - 1] = out[m];
        }
        r.n = m;
        r.match = match;
        r.score = m > 0 ? d : 0.0f;
        r.expect = sum;
        if (r.n == 0 && sam_progression_enabled())
            return propose_stride1_progression(seq, digits_.valid ? &digits_ : nullptr,
                                               min_match, max_rows, out);
        return r;
    }

    static bool sam_progression_enabled() {
        static const bool on = []() {
            const char* v = std::getenv("RADIANCE_SAM_PROGRESSION");
            if (!v || !*v) return false;
            return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                    std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0);
        }();
        return on;
    }

    /* Detects a periodic stride-1 arithmetic progression across 3 consecutive blocks of period p
     * (2 <= p <= 24) differing at exactly one counter slot. */
    static Out propose_stride1_progression(const TokenSeq& seq, const DigitVocabTable* digits,
                                           int min_match, int max_rows, int32_t* out) {
        Out r;
        const int64_t L = seq.size();
        if (L < 6 || max_rows < 1 || !out) return r;
        const int max_p = (int)std::min<int64_t>(L / 3, 24);
        const bool has_digits = digits && digits->valid;
        for (int p = 2; p <= max_p; ++p) {
            const int64_t p64 = p;
            const int64_t b2 = L - p64;
            const int64_t b1 = L - 2 * p64;
            const int64_t b0 = L - 3 * p64;
            int vp = -1;
            bool ok = true;
            for (int j = 0; j < p; ++j) {
                const int32_t t0 = seq[b0 + j];
                const int32_t t1 = seq[b1 + j];
                const int32_t t2 = seq[b2 + j];
                if (t0 == t1 && t1 == t2) continue;
                bool step_ok = false;
                if (has_digits) {
                    step_ok = (digits->next_digit(t0) == t1 && digits->next_digit(t1) == t2);
                } else {
                    const int64_t d1 = (int64_t)t1 - (int64_t)t0;
                    const int64_t d2 = (int64_t)t2 - (int64_t)t1;
                    step_ok = (d1 == 1 && d2 == 1);
                }
                if (step_ok && vp < 0) vp = j;
                else { ok = false; break; }
            }
            if (!ok || vp < 0) continue;
            const int match_len = 2 * p - 1;
            if (match_len < min_match) continue;
            const int32_t cur_val = seq[b2 + vp];
            int32_t next_val = -1;
            if (has_digits) {
                next_val = digits->next_digit(cur_val);
                if (next_val < 0) continue;
            } else {
                int back_steps = 2;
                int64_t probe = b0 - p64;
                while (probe >= 0 && back_steps < 7) {
                    const int32_t prev = seq[probe + vp];
                    const int32_t curr = seq[probe + p64 + vp];
                    if ((int64_t)curr - (int64_t)prev == 1) {
                        ++back_steps;
                        probe -= p64;
                    } else {
                        break;
                    }
                }
                if (back_steps >= 7 || cur_val == std::numeric_limits<int32_t>::max()) continue;
                next_val = cur_val + 1;
            }
            const int emit = std::min(max_rows, p);
            for (int j = 0; j < emit; ++j)
                out[j] = (j == vp) ? next_val : seq[b2 + j];
            r.n = emit;
            r.match = match_len;
            r.score = 0.75f;
            r.expect = 0.75f * (float)emit;
            return r;
        }
        return r;
    }

    int64_t indexed() const { return filled_; }
    size_t  bytes() const { return ix_.bytes() + (followed_.t.capacity() + follow_.t.capacity()) * 8; }

private:
    /* Open addressing; an entry is key (the high 32 bits of a 64-bit hash, never 0) << 32 | count.
     * The probe starts from the stored key, so a rehash needs nothing else. */
    struct Table {
        std::vector<uint64_t> t;
        uint64_t mask = 0;
        int64_t  n = 0;
        void clear() { t.clear(); t.shrink_to_fit(); mask = 0; n = 0; }
        static uint32_t key_of(uint64_t h) { return (uint32_t)(h >> 32) | 1u; }
        static uint64_t start(uint32_t key) { return ((uint64_t)key * 0x9e3779b97f4a7c15ull) >> 29; }
        uint32_t get(uint64_t h) const {
            if (t.empty()) return 0;
            const uint32_t key = key_of(h);
            for (uint64_t i = start(key) & mask;; i = (i + 1) & mask) {
                const uint64_t e = t[i];
                if (e == 0) return 0;
                if ((uint32_t)(e >> 32) == key) return (uint32_t)e;
            }
        }
        void bump(uint64_t h) {
            if (t.empty() || (uint64_t)(n + 1) * 2 > mask + 1) grow();
            const uint32_t key = key_of(h);
            for (uint64_t i = start(key) & mask;; i = (i + 1) & mask) {
                uint64_t& e = t[i];
                if (e == 0) { e = (uint64_t)key << 32 | 1u; ++n; return; }
                if ((uint32_t)(e >> 32) == key) { if ((uint32_t)e != 0xffffffffu) ++e; return; }
            }
        }
        void grow() {
            std::vector<uint64_t> old;
            old.swap(t);
            const uint64_t cap = old.empty() ? 1024 : (mask + 1) * 2;
            t.assign(cap, 0);
            mask = cap - 1;
            for (uint64_t e : old) {
                if (!e) continue;
                for (uint64_t i = start((uint32_t)(e >> 32)) & mask;; i = (i + 1) & mask)
                    if (t[i] == 0) { t[i] = e; break; }
            }
        }
    };

    NgramIndex      ix_;
    Table           followed_;    /* a k-token context -> how many times anything followed it */
    Table           follow_;      /* a k-token context and a token -> how many times that token did */
    int64_t         filled_ = 0;  /* positions < filled_ are counted */
    int             k_ = 0;
    SuffixGate      gate_;
    DigitVocabTable digits_;

    static uint64_t mix(uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 32;
        return h;
    }
    static uint64_t hash_ctx(const int32_t* t, int k) {
        uint64_t h = 0x84222325cbf29ce4ull;
        for (int i = 0; i < k; ++i) h = mix(h, (uint64_t)(uint32_t)t[i]);
        return h;
    }
    /* Count, for every position e in [filled_, upto) with k tokens before it, the context
     * seq[e-k..e-1] followed by seq[e]. */
    void index_to(const TokenSeq& seq, int64_t upto) {
        int32_t win[kMaxK];
        for (int64_t e = filled_ < k_ ? k_ : filled_; e < upto; ++e) {
            for (int i = 0; i < k_; ++i) win[i] = seq[e - k_ + i];
            const uint64_t h = hash_ctx(win, k_);
            followed_.bump(h);
            follow_.bump(mix(h, (uint64_t)(uint32_t)seq[e]));
        }
        filled_ = upto;
    }
};

}  /* namespace rad */
