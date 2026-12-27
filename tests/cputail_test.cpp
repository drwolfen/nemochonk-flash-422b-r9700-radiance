/* cputail_test.cpp -- the CPU tail's worker pool (core/runtime/cputail.cpp) on the host: mailboxes
 * laid out as the post kernel writes them, answered by the real workers, every tail row against a
 * scalar reference of the arithmetic (gate_up per 128-block, bf16, silu x up, bf16, FWHT128, int8 a
 * 128-block, down, bf16). The pool sums its blocks in another order, so a bf16 rounding or an int8
 * code can differ at a tie: the rows agree to a relative L2 bound, not bit for bit. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/runtime/cputail_state.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/futex.h>
#include <memory>
#include <random>
#include <set>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
int8_t code() { return (int8_t)((int)(rnd() % 255u) - 127); }
float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

bool have_tail_isa() { return ct_isa() > 0; }

/* One expert's slice on a rank: gate_up [2 * fc, E] and down [E, fc], int8 codes with a bf16
 * scale per row and 128 of K. */
struct Expert {
    int64_t fc = 0, E = 0;
    std::vector<int8_t>   gu, dn;
    std::vector<uint16_t> gus, dns;
};
Expert make_expert(int64_t fc, int64_t E) {
    Expert x;
    x.fc = fc; x.E = E;
    x.gu.resize((size_t)(2 * fc * E));
    x.dn.resize((size_t)(E * fc));
    x.gus.resize((size_t)(2 * fc * (E / 128)));
    x.dns.resize((size_t)(E * (fc / 128)));
    for (auto& c : x.gu) c = code();
    for (auto& c : x.dn) c = code();
    for (auto& s : x.gus) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    for (auto& s : x.dns) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    return x;
}

/* The tail's arithmetic for one row of activation codes `a` (E int8, scales `as` a group of ag). */
void ref_row(const Expert& x, const int8_t* a, const float* as, int ag, float* out) {
    const int64_t E = x.E, fc = x.fc, nb = E / 128, nbk = fc / 128;
    std::vector<float> g((size_t)(2 * fc));
    for (int64_t n = 0; n < 2 * fc; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nb; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)a[b * 128 + i] * (int32_t)x.gu[(size_t)(n * E + b * 128 + i)];
            acc += (float)s * (as[b * 128 / ag] * rad_bf16_to_f32(x.gus[(size_t)(n * nb + b)]));
        }
        g[(size_t)n] = bfr(acc);
    }
    std::vector<float> v((size_t)fc);
    for (int64_t i = 0; i < fc; ++i) {
        const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
        v[(size_t)i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
    }
    std::vector<int8_t> q((size_t)fc);
    std::vector<float>  qs((size_t)nbk);
    for (int64_t b = 0; b < nbk; ++b) {
        float* p = v.data() + b * 128;
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float l = p[j], r = p[j + h];
                    p[j] = l + r;
                    p[j + h] = l - r;
                }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = std::min(127.f, std::max(-127.f, p[i] * inv));
            q[(size_t)(b * 128 + i)] = (int8_t)std::nearbyint(c);
        }
        qs[(size_t)b] = sc;
    }
    for (int64_t n = 0; n < E; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nbk; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)q[(size_t)(b * 128 + i)] * (int32_t)x.dn[(size_t)(n * fc + b * 128 + i)];
            acc += (float)s * (qs[(size_t)b] * rad_bf16_to_f32(x.dns[(size_t)(n * nbk + b)]));
        }
        out[n] = bfr(acc);
    }
}

void futex_wake(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* A CtState as Ctx::ct_open lays it out, in ordinary host memory, and its workers. */
struct Pool {
    CtState x;
    std::unique_ptr<CtBox> box{ new CtBox() };
    alignas(64) uint32_t done[16] = {};
    std::vector<uint16_t> plane;
    CtStats st{};

    explicit Pool(int nthr) {
        x.rank = 0;
        x.nthr = nthr;
        x.box = box.get();
        x.done = done;
        plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0xFFFF);
        x.plane = plane.data();
        x.hst = &st;
        x.layers.resize(kCtMaxLayers);
        x.a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
        x.a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
        x.q_q.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.q_bias.assign((size_t)kCtMaxSlots * (kCtMaxFf / 8), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
        x.last_log_ns = rad_mono_ns();
        x.eng_idle.store(0);   /* as after Ctx::ct_kick: thread 0 polls */
    }
    void start() {
        CtState* xs = &x;
        for (int i = 0; i < x.nthr; ++i) x.thr.emplace_back([xs, i] { ct_worker(*xs, i); });
    }
    void stop() {
        ct_stop_workers(x);
    }
    ~Pool() { stop(); }
    bool wait_done(uint32_t seq, int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != seq)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        return true;
    }
};

/* One pass: `rows` tokens of top_k slots, the experts in `ex` taking the listed slots, laid out the
 * way the post kernel lays them out (each job's rows consecutive from row0, `slot` by row). */
struct Pass {
    int rows = 0, top_k = 0, a_group = 128;
    std::vector<int8_t> aq;     /* [rows][E] */
    std::vector<float>  as;     /* [rows][E / a_group] */
    struct Job { int ex; int cls; std::vector<int> slots; };
    std::vector<Job> jobs;
};

/* Posts the pass into the box under `seq`, waits for the pool, and checks every tail row. */
void run_pass(Pool& p, const Pass& ps, const std::vector<Expert>& ex, int layer, uint32_t seq,
              double* rel_out) {
    const int64_t E = ex[0].E;
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps.jobs.size();
    for (size_t j = 0; j < ps.jobs.size(); ++j) {
        const Pass::Job& jb = ps.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps.rows; b->top_k = ps.top_k; b->layer = layer;
    b->n_embd = (int32_t)E; b->a_group = ps.a_group; b->check = 0;
    std::memcpy(b->aq, ps.aq.data(), ps.aq.size());
    std::memcpy(b->as, ps.as.data(), ps.as.size() * sizeof(float));
    std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
    __atomic_store_n(&b->seq, seq, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(seq, 5000));

    const int nas = (int)(E / ps.a_group);
    double d2 = 0, r2 = 0;
    std::vector<float> want((size_t)E);
    row = 0;
    for (const Pass::Job& jb : ps.jobs)
        for (int s : jb.slots) {
            const int t = s / ps.top_k;
            ref_row(ex[(size_t)jb.ex], ps.aq.data() + (size_t)t * E, ps.as.data() + (size_t)t * nas,
                    ps.a_group, want.data());
            for (int64_t n = 0; n < E; ++n) {
                const double g = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]), w = want[(size_t)n];
                d2 += (g - w) * (g - w);
                r2 += w * w;
            }
            ++row;
        }
    /* Rows past the tail's are not written. */
    for (size_t i = (size_t)(row * E); i < (size_t)((row + 1) * E); ++i)
        CHECK_EQ(p.plane[i], (uint16_t)0xFFFF);
    *rel_out = r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
}

Pass make_pass(int rows, int top_k, int64_t E, int a_group, int n_ex) {
    Pass ps;
    ps.rows = rows; ps.top_k = top_k; ps.a_group = a_group;
    ps.aq.resize((size_t)(rows * E));
    for (auto& c : ps.aq) c = code();
    ps.as.resize((size_t)(rows * (E / a_group)));
    for (auto& s : ps.as) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
    /* Slot (t, j) to expert (t * 7 + j * 3) % n_ex, every expert that gets a slot one job. */
    std::vector<std::vector<int>> by((size_t)n_ex);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < top_k; ++j) by[(size_t)((t * 7 + j * 3) % n_ex)].push_back(t * top_k + j);
    for (int e = 0; e < n_ex; ++e)
        if (!by[(size_t)e].empty()) ps.jobs.push_back({ e, e & 1, by[(size_t)e] });
    return ps;
}

}  // namespace

TEST(the_pool_answers_every_mailbox_with_the_tails_rows) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    /* Two parity classes of different widths (128 and 256 of an expert on this rank), 256 wide,
     * activation scales a group of 128 and of 256, from one token to the 16-token bound. */
    const int64_t E = 256;
    std::vector<Expert> ex;
    for (int e = 0; e < 6; ++e) ex.push_back(make_expert(e & 1 ? 256 : 128, E));
    Pool p(3);
    const int layer = 5;
    p.x.layers[(size_t)layer].wq[0] = 128;
    p.x.layers[(size_t)layer].wq[1] = 256;
    p.x.layers[(size_t)layer].wmax = 256;
    p.start();
    uint32_t seq = 0;
    struct Case { int rows, top_k, a_group; };
    for (const Case cs : { Case{ 1, 4, 128 }, Case{ 4, 4, 256 }, Case{ 16, 2, 128 },
                           Case{ 3, 6, 128 } }) {
        const Pass ps = make_pass(cs.rows, cs.top_k, E, cs.a_group, (int)ex.size());
        double rel = 1;
        run_pass(p, ps, ex, layer, ++seq, &rel);
        std::printf("  %d token(s) x top-%d, a_group %d: %zu jobs, rel l2 %.3e\n", cs.rows, cs.top_k,
                    cs.a_group, ps.jobs.size(), rel);
        CHECK(rel < 1e-2);
    }
    p.stop();   /* joined: thread 0's counters are settled */
    CHECK_EQ(p.x.n_layers, (uint64_t)seq);
}

TEST(an_idle_pool_sleeps_and_a_kick_wakes_it) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(2);
    p.x.idle_ns = 2000000ull;   /* 2 ms */
    const int layer = 0;
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.start();
    const Pass ps = make_pass(2, 2, E, 128, 2);
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    CHECK(rel < 1e-2);
    /* The step loop's idle branch (Ctx::ct_idle): thread 0 blocks on its futex. */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    const auto t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* A step is issued (Ctx::ct_kick), then its mailbox. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    const auto t1 = std::chrono::steady_clock::now();
    run_pass(p, ps, ex, layer, 2, &rel);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    p.stop();   /* joined: thread 0's counters are settled */
    std::printf("  woke and answered in %.2f ms after %llu sleep(s)\n", ms,
                (unsigned long long)p.x.t0_sleeps);
    CHECK(rel < 1e-2);
    CHECK(p.x.t0_sleeps >= 1);
    CHECK(ms < 500.0);
}

TEST(ctbox_in_flight_gate_blocks_repost_until_late_worker_finishes) {
    /* Verify the CtCtl::in_flight protocol with a live worker pool (0-job mailboxes need no VNNI,
     * so this regression test runs on every host): after a merge timeout leaves `in_flight = 1`,
     * subsequent posts must be blocked without touching CtBox until the late worker publishes
     * `*done == ctl.ctr`, after which offloading resumes cleanly. */
    CHECK_EQ(ct_ctl_next_seq(0u), 1u);
    CHECK_EQ(ct_ctl_next_seq(0xFFFFFFFFu), 1u);

    Pool p(3);
    p.x.idle_ns = 1000000ull;   /* 1 ms */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    p.start();

    /* Case A: thread 0 is asleep on `kick` when mailbox 1 is posted and times out. */
    const auto sleep_t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - sleep_t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* Give thread 0 a short margin past `t0_sleeping = 1` to enter `futex_wait`. */
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    CtCtl ctl{};
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 7;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    const uint32_t s1 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s1;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s1, __ATOMIC_RELEASE);

    /* Simulate a merge timeout before thread 0 wakes: `ctl.in_flight` stays 1. */
    CHECK(!p.wait_done(s1, 10));
    for (int attempt = 0; attempt < 10; ++attempt) {
        CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
        CHECK_EQ(ctl.in_flight, 1u);
        CHECK_EQ(ctl.ctr, s1);
        CHECK_EQ(b->layer, 7);
    }

    /* Wake thread 0: it reads the intact mailbox 1 and publishes `*done = s1`. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    REQUIRE(p.wait_done(s1, 5000));

    /* Next post observes `*done == ctl.ctr`, clears `in_flight`, and posts mailbox 2. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 8;
    const uint32_t s2 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s2;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s2, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s2, 5000));
    ctl.in_flight = 0u;   /* normal non-timeout merge clears in_flight */

    /* Case B: thread 0 is actively stalled mid-layer (stall_ms = 200) when merge times out. */
    p.x.stall_layer = 9;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.x.stalled = false;
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    b->layer = 9;
    const uint32_t s3 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s3;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s3, __ATOMIC_RELEASE);

    CHECK(!p.wait_done(s3, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 1u);
    CHECK_EQ(b->layer, 9);

    REQUIRE(p.wait_done(s3, 5000));
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 10;
    const uint32_t s4 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s4;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s4, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s4, 5000));
    ctl.in_flight = 0u;

    /* Sticky `dead` permanently blocks claims even when `in_flight == 0`. */
    ctl.dead = 1u;
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));

    p.stop();
    CHECK_EQ(p.x.n_layers, 4ull);
}

TEST(timeout_repost_preserves_box_pointers_and_accuracy) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(3);
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.x.stall_layer = 0;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.start();

    CtCtl ctl{};
    const Pass ps1 = make_pass(2, 2, E, 128, 2);
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps1.jobs.size();
    for (size_t j = 0; j < ps1.jobs.size(); ++j) {
        const Pass::Job& jb = ps1.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps1.rows; b->top_k = ps1.top_k; b->layer = 0;
    b->n_embd = (int32_t)E; b->a_group = ps1.a_group; b->check = 0;
    std::memcpy(b->aq, ps1.aq.data(), ps1.aq.size());
    std::memcpy(b->as, ps1.as.data(), ps1.as.size() * sizeof(float));
    ctl.ctr = ct_ctl_next_seq(ctl.ctr);
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, ctl.ctr, __ATOMIC_RELEASE);

    /* Timeout while worker is mid-stall: reposts are blocked, keeping weight pointers intact. */
    CHECK(!p.wait_done(ctl.ctr, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    REQUIRE(p.wait_done(ctl.ctr, 5000));

    /* Next layer claims cleanly and matches scalar reference. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    const Pass ps2 = make_pass(2, 2, E, 128, 2);
    double rel = 1.0;
    run_pass(p, ps2, ex, 0, ct_ctl_next_seq(ctl.ctr), &rel);
    CHECK(rel < 1e-2);
    p.stop();
}

TEST(dead_state_is_isolated_per_engine_group) {
    int eng_a = 0, eng_b = 0;
    CtStats st_a0{}, st_a1{}, st_b0{};
    CtState a0, a1, b0;
    a0.rank = 0; a0.hst = &st_a0; a0.group_key = &eng_a; a0.group_dead = ct_group_dead_acquire(&eng_a);
    a1.rank = 1; a1.hst = &st_a1; a1.group_key = &eng_a; a1.group_dead = ct_group_dead_acquire(&eng_a);
    b0.rank = 0; b0.hst = &st_b0; b0.group_key = &eng_b; b0.group_dead = ct_group_dead_acquire(&eng_b);

    CHECK(a0.group_dead.get() == a1.group_dead.get());
    CHECK(a0.group_dead.get() != b0.group_dead.get());

    /* Rank 0 of engine A dies: rank 1 of engine A follows, while engine B stays alive. */
    st_a0.timeouts = 3;
    st_a0.dead = 1;
    CHECK(!ct_poll_dead(a0));
    CHECK(a0.dead_told);
    CHECK_EQ(a0.group_dead->load(), 1);

    CHECK(ct_poll_dead(a1));
    CHECK(a1.dead_told);
    CHECK(!ct_poll_dead(a1));   /* fires only once */

    CHECK(!ct_poll_dead(b0));
    CHECK(!b0.dead_told);
    CHECK_EQ(b0.group_dead->load(), 0);

    /* After engine A closes all ranks, reusing the same key address starts clean (not poisoned). */
    ct_group_dead_release(a0.group_key, a0.group_dead);
    ct_group_dead_release(a1.group_key, a1.group_dead);
    auto fresh_a = ct_group_dead_acquire(&eng_a);
    CHECK_EQ(fresh_a->load(), 0);
    ct_group_dead_release(&eng_a, fresh_a);
    ct_group_dead_release(b0.group_key, b0.group_dead);

    /* Null key creates strictly private dead flags. */
    auto p0 = ct_group_dead_acquire(nullptr);
    auto p1 = ct_group_dead_acquire(nullptr);
    CHECK(p0.get() != p1.get());
    p0->store(1);
    CHECK_EQ(p1->load(), 0);
}

TEST(worker_cpu_override_base_is_checked_and_default_is_left_to_the_placement) {
    /* Without RADIANCE_CPU_TAIL_CPU0 this function does not choose (ct_place_cpus does). */
    CHECK_EQ(ct_worker_cpu(0, 7, 0, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(1, 12, 3, -1, 16), -1);

    /* Explicit base: rank r takes base + r * nthr on; past the online CPU count is unpinned. */
    CHECK_EQ(ct_worker_cpu(0, 12, 0, 4, 64), 4);
    CHECK_EQ(ct_worker_cpu(1, 12, 0, 4, 64), 16);
    CHECK_EQ(ct_worker_cpu(1, 12, 3, 4, 20), 19);
    CHECK_EQ(ct_worker_cpu(1, 12, 4, 4, 20), -1);
    CHECK_EQ(ct_worker_cpu(-1, 7, 0, 4, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 0, 0, 4, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 7, 7, 4, 32), -1);
    CHECK_EQ(ct_worker_cpu(1, 8, 0, INT_MAX, 32), -1);
}

namespace {
/* A host of `nodes` nodes of `cores` cores each, `smt` threads a core numbered like a dual-socket Xeon's
 * (thread j of core c is c + j * nodes * cores); node n holds cores n*cores .. n*cores+cores-1 and
 * their siblings. */
CtTopo make_topo(int nodes, int cores, int smt) {
    CtTopo t;
    const int per = nodes * cores;
    for (int n = 0; n < nodes; ++n)
        for (int j = 0; j < smt; ++j)
            for (int c = 0; c < cores; ++c) {
                const int cpu = n * cores + c + j * per;
                t.allowed.push_back(cpu);
                t.node_cpus.push_back(cpu);
                t.core[cpu] = n * cores + c;
            }
    std::sort(t.allowed.begin(), t.allowed.end());
    t.node_cpus.clear();
    return t;
}
void set_node(CtTopo& t, int node, int nodes, int cores, int smt) {
    t.node = node;
    t.node_cpus.clear();
    for (int j = 0; j < smt; ++j)
        for (int c = 0; c < cores; ++c) t.node_cpus.push_back(node * cores + c + j * nodes * cores);
}
void restrict_to(CtTopo& t, const std::vector<int>& keep) {
    std::vector<int> a;
    for (int c : t.allowed)
        if (std::find(keep.begin(), keep.end(), c) != keep.end()) a.push_back(c);
    t.allowed = a;
}
bool in_set(const std::vector<int>& v, const std::vector<int>& allowed) {
    for (int c : v)
        if (c >= 0 && std::find(allowed.begin(), allowed.end(), c) == allowed.end()) return false;
    return true;
}
}  // namespace

TEST(default_placement_follows_the_cards_node_and_stays_in_the_allowed_set) {
    std::string how;
    /* One node, 16 cores x 2 threads (a 9950X: two CCDs, not told apart): the first core stays
     * free, one thread a core. Rank 0 gets CPUs 1..7 as the old CCD scheme did; rank 1 gets 8..14
     * (the old scheme's 9..15), because without cache topology the cores are one run. */
    CtTopo r = make_topo(1, 16, 2);
    set_node(r, 0, 1, 16, 2);
    std::vector<int> v = ct_place_cpus(r, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 1 + i);
    CHECK(how.find("node 0") != std::string::npos);
    v = ct_place_cpus(r, 1, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 8 + i);

    /* A dual-socket Xeon: 2 x 20 cores, SMT 2 (siblings n and n + 40). The card on node 0. */
    CtTopo s = make_topo(2, 20, 2);
    set_node(s, 0, 2, 20, 2);
    v = ct_place_cpus(s, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 1 + i);
    /* ... and on node 1: CPUs 21..27, no SMT sibling (60+). */
    set_node(s, 1, 2, 20, 2);
    v = ct_place_cpus(s, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 21 + i);
    CHECK(how.find("node 1") != std::string::npos);

    /* Two ranks on node 1: disjoint slices. */
    std::vector<int> v2 = ct_place_cpus(s, 1, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v2[(size_t)i], 28 + i);
    /* A third and fourth still fit on one thread a core (19 cores after the first). */
    std::set<int> seen;
    for (int slot = 0; slot < 2; ++slot)
        for (int c : ct_place_cpus(s, slot, 7, &how)) CHECK(seen.insert(c).second);

    /* A cpuset of node 1 while the card is on node 0: stays inside it, says remote. */
    CtTopo q = make_topo(2, 20, 2);
    set_node(q, 0, 2, 20, 2);
    std::vector<int> keep;
    for (int c = 20; c < 40; ++c) { keep.push_back(c); keep.push_back(c + 40); }
    restrict_to(q, keep);
    v = ct_place_cpus(q, 0, 7, &how);
    CHECK(in_set(v, q.allowed));
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 21 + i);
    CHECK(how.find("remote") != std::string::npos);

    /* A cpuset of half of node 0 plus a bit of node 1: node-0 CPUs only. */
    CtTopo h = make_topo(2, 20, 2);
    set_node(h, 0, 2, 20, 2);
    restrict_to(h, { 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 24, 25, 26 });
    v = ct_place_cpus(h, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 5 + i);
    CHECK(how.find("remote") == std::string::npos);

    /* SMT off: one thread a core by nature. */
    CtTopo n = make_topo(2, 20, 1);
    set_node(n, 1, 2, 20, 1);
    v = ct_place_cpus(n, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 21 + i);

    /* Node unknown: all allowed CPUs, and it says so. */
    CtTopo u = make_topo(2, 20, 2);
    v = ct_place_cpus(u, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 1 + i);
    CHECK(how.find("unknown") != std::string::npos);

    /* Too few CPUs: the rest stays -1, nothing outside the allowed set, no duplicates. */
    CtTopo f = make_topo(1, 4, 2);
    set_node(f, 0, 1, 4, 2);
    v = ct_place_cpus(f, 0, 7, &how);
    CHECK(in_set(v, f.allowed));
    seen.clear();
    for (int c : v)
        if (c >= 0) CHECK(seen.insert(c).second);
    CHECK_EQ((int)seen.size(), 7);   /* 4 cores x 2 threads: 7 of the 8 CPUs */
    v = ct_place_cpus(f, 1, 7, &how);
    CHECK_EQ(v[0], 7);               /* the last CPU; nothing of its own for the rest */
    CHECK_EQ(v[1], -1);
    CHECK_EQ((int)ct_place_cpus(f, 0, 0, &how).size(), 0);
}

TEST(cpulist_parses_ranges_and_hybrid_pinning_maps_ranks_in_order) {
    const std::vector<int> e = ct_parse_cpulist("8-23\n");
    CHECK_EQ((int)e.size(), 16);
    CHECK_EQ(e.front(), 8);
    CHECK_EQ(e.back(), 23);
    const std::vector<int> m = ct_parse_cpulist("0-1,4,6-7");
    CHECK_EQ((int)m.size(), 5);
    CHECK_EQ(m[2], 4);
    CHECK_EQ(m[4], 7);
    CHECK(ct_parse_cpulist("").empty());
    CHECK(ct_parse_cpulist("x").empty());
    for (int id = 0; id < 7; ++id) {
        CHECK_EQ(ct_worker_cpu_list(e, 0, 7, id), 8 + id);
        CHECK_EQ(ct_worker_cpu_list(e, 1, 7, id), 15 + id);
    }
    CHECK_EQ(ct_worker_cpu_list(e, 2, 7, 2), -1);   /* past the list: unpinned */
    CHECK_EQ(ct_worker_cpu_list(e, 0, 7, 7), -1);   /* id out of range */
}

TEST(watchdog_ticks_scales_with_device_wall_clock_rate) {
    unsigned long long khz = 0;
    /* 100 MHz (RDNA 3/4): 2000 ms = 200,000,000 ticks. */
    CHECK_EQ(ct_watchdog_ticks(2000, 100000, &khz), 200000000ull);
    CHECK_EQ(khz, 100000ull);
    /* 25 MHz (CDNA / Vega): 2000 ms = 50,000,000 ticks (not 4x too slow). */
    CHECK_EQ(ct_watchdog_ticks(2000, 25000, &khz), 50000000ull);
    CHECK_EQ(khz, 25000ull);
    /* Invalid wall_khz falls back safely to 100000 kHz. */
    CHECK_EQ(ct_watchdog_ticks(1500, 0, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    CHECK_EQ(ct_watchdog_ticks(1500, -5, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    /* watchdog_ms clamps to [1, 5000]. */
    CHECK_EQ(ct_watchdog_ticks(0, 25000, &khz), 25000ull);
    CHECK_EQ(ct_watchdog_ticks(99999, 25000, &khz), 125000000ull);
}

TEST(shutdown_wakes_sleeping_helpers_without_one_second_stall) {
    /* Wait until thread 0 and all helper threads are blocked in futex_wait, then verify
     * ct_stop_workers() wakes every thread promptly instead of stalling for the 1 s timeout. */
    for (int iter = 0; iter < 5; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        const auto wait_t0 = std::chrono::steady_clock::now();
        while ((p.x.t0_sleeping.load() == 0 || p.x.sleepers.load() < 3) &&
               std::chrono::steady_clock::now() - wait_t0 < std::chrono::seconds(3))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(p.x.t0_sleeping.load() == 1);
        REQUIRE(p.x.sleepers.load() == 3);

        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }

    /* Rapid shutdowns right across the idle threshold to stress the futex-entry race window. */
    for (int iter = 0; iter < 10; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        if (iter & 3) std::this_thread::sleep_for(std::chrono::milliseconds(iter & 3));
        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }
}

TEST(shutdown_during_stalled_layer_does_not_deadlock) {
    /* Stop while thread 0 is stalled between reading `box->seq` and publishing `x.go`: helpers
     * must stay alive through the layer's barriers (via `go_stop`, not `stop`) and then exit
     * cleanly once thread 0 completes the layer, never deadlocking at `barrier()`. */
    Pool p(4);
    p.x.stall_layer = 3;
    p.x.stall_after = 0;
    p.x.stall_ms = 120;
    p.start();

    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 3;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);

    /* Wait until thread 0 enters the stall before calling stop(). */
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto stop_t0 = std::chrono::steady_clock::now();
    p.stop();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - stop_t0).count();
    CHECK_EQ(__atomic_load_n(p.done, __ATOMIC_ACQUIRE), 1u);
    CHECK_EQ(p.x.n_layers, 1ull);
    CHECK(ms < 2000.0);
}

/* Regression test: weights equal to int8_t(-128) (valid under libquant clamp=full) paired with
 * negative activations must not overflow 8-bit signed negation and flip the product sign. */
TEST(the_pool_handles_int8_min_weights_without_sign_flip) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    const int64_t E = 256;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    /* Populate gate_up and down weights heavily with -128 (0x80) and activations with negative codes. */
    for (Expert& e : ex) {
        for (size_t i = 0; i < e.gu.size(); ++i) e.gu[i] = (i % 3 == 0) ? (int8_t)-128 : code();
        for (size_t i = 0; i < e.dn.size(); ++i) e.dn[i] = (i % 3 == 0) ? (int8_t)-128 : code();
    }
    Pool p(2);
    const int layer = 2;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = p.x.layers[(size_t)layer].wmax = 128;
    p.start();
    Pass ps = make_pass(4, 2, E, 128, 2);
    for (size_t i = 0; i < ps.aq.size(); ++i)
        ps.aq[i] = (i % 2 == 0) ? (int8_t)-128 : (int8_t)-64;
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    p.stop();
    std::printf("  int8(-128) weights + negative activations: rel l2 %.3e\n", rel);
    CHECK(rel < 1e-2);
}

/* The integer dot of each kernel level is exact over the full int8 range: scales of 1 make the
 * float result the integer sum, which stays below 2^24 here. */
static void check_exact_dot(int isa, const char* name) {
    for (int mode = 0; mode < 5; ++mode)
        for (int nr = 1; nr <= 5; ++nr)
            for (int nb : {1, 2, 3, 8}) {
                const size_t n = (size_t)nb * 128;
                std::vector<int8_t> w(n);
                std::vector<std::vector<int8_t>> a((size_t)nr, std::vector<int8_t>(n));
                for (size_t i = 0; i < n; ++i) {
                    w[i] = mode == 0 ? (int8_t)-128 : mode == 1 ? (int8_t)((i & 1) ? -128 : 127)
                         : mode == 2 ? (int8_t)127 : (int8_t)((int)(rnd() % 256u) - 128);
                    for (int r = 0; r < nr; ++r)
                        a[(size_t)r][i] = mode == 0 ? (int8_t)-128 : mode == 1 ? (int8_t)((i & 2) ? -128 : 127)
                                        : mode == 2 ? (int8_t)-128 : (int8_t)((int)(rnd() % 256u) - 128);
                }
                std::vector<uint16_t> ws((size_t)nb, rad_f32_to_bf16(1.0f));
                std::vector<float> one((size_t)nb, 1.0f);
                std::vector<const int8_t*> ap;
                std::vector<const float*> sp;
                for (int r = 0; r < nr; ++r) { ap.push_back(a[(size_t)r].data()); sp.push_back(one.data()); }
                float out[8] = {};
                ct_dot_test(isa, w.data(), ws.data(), nb, ap.data(), sp.data(), nr, out);
                for (int r = 0; r < nr; ++r) {
                    long long ref = 0;
                    for (size_t i = 0; i < n; ++i) ref += (long long)w[i] * a[(size_t)r][i];
                    if ((long long)out[r] != ref || (float)ref != out[r]) {
                        std::printf("  %s mode %d nr %d nb %d row %d: got %.1f want %lld\n", name, mode, nr, nb, r, out[r], ref);
                        CHECK(false);
                    }
                }
            }
}

TEST(the_plain_avx2_dot_is_exact_over_the_full_int8_range) {
    if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")))
        SKIP("the host has no AVX2 + FMA");
    check_exact_dot(3, "avx2");
    if (ct_isa() > 0 && ct_isa() != 3) check_exact_dot(ct_isa(), "active level");
}

/* A level number the int8 kernels do not have (another expert format's, as RADIANCE_CPU_TAIL_ISA can
 * name it) must not run instructions the host lacks: the form runs the host's best level, and the
 * dot is still exact. */
TEST(a_level_the_int8_form_lacks_runs_the_hosts_best_level) {
    if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")))
        SKIP("the host has no AVX2 + FMA");
    check_exact_dot(4, "level 4");
    check_exact_dot(0, "level 0");
}

/* The limits ct_post holds a layer to, and the line that names the one it breaks. A 35B-A3B layer
 * (2048 x 512, 256 experts, top-8) is within the fallback at one rank and at two; Flash-Next
 * (2560 x 640, top-10) at two ranks (classes 384 and 256), not at one. */
TEST(a_layer_the_tail_cannot_serve_names_the_limit_and_the_values) {
    const rad_weight parts[4] = { 1, 2, 3, 4 };
    auto layer = [&](int64_t n_embd, int64_t wq0, int64_t wq1, int64_t wmax) {
        RadCpuTail d{};
        d.layer = 3; d.rows = 1; d.top_k = 8; d.n_reg = 256; d.a_group = 128;
        d.n_embd = n_embd; d.wq[0] = wq0; d.wq[1] = wq1; d.wmax = wmax;
        d.parts = parts;
        return d;
    };
    std::string why = "unchanged";
    CHECK(ct_post_refusal(layer(2048, 256, 256, 256), &why) == 0);
    CHECK(why == "unchanged");
    CHECK(ct_post_refusal(layer(2560, 384, 256, 384), nullptr) == 0);
    CHECK(ct_post_refusal(layer(2048, 512, 512, kCtFbFf), &why) == 0);
    CHECK(why == "unchanged");

    RadCpuTail fn1 = layer(2560, 640, 640, 640);
    fn1.top_k = 10;
    CHECK(ct_post_refusal(fn1, nullptr) == 13);
    CHECK(ct_post_refusal(fn1, &why) == 13);
    CHECK(why.find("wmax 640 > kCtFbFf 512") != std::string::npos);

    CHECK(ct_post_refusal(layer(4096, 256, 256, 256), &why) == 12);
    CHECK(why.find("n_embd 4096 > kCtFbEmbd 2560") != std::string::npos);
    RadCpuTail d = layer(2048, 256, 256, 256);
    d.a_group = 64;
    CHECK(ct_post_refusal(d, &why) == 7);
    CHECK(why.find("a_group 64") != std::string::npos);
    d = layer(2048, 256, 256, 256);
    d.rows = 4096; d.top_k = 32;
    CHECK(ct_post_refusal(d, &why) == 3);
    CHECK(why.find("4096 x top_k 32 = 131072 > kCtMaxPostSlots 81920") != std::string::npos);
    d = layer(2048, 256, 256, 256);
    d.parts = nullptr;
    CHECK(ct_post_refusal(d, nullptr) == 11);
    /* The first limit broken is the one named, in ct_post's order. */
    CHECK(ct_post_refusal(layer(4096, 640, 640, 640), &why) == 12);
}

/* A layer whose map serves no expert is bound for good but never posted, so it keeps the routed
 * GEMM it has with the tail off (2.10.1's fused gate_up op, whose table holds every expert's
 * gate_up weights a second time). A table not made yet leaves it unbound, to bind later. */
TEST(a_layer_bound_with_no_servable_expert_is_not_posted) {
    CtLayer L;
    CHECK(!ct_layer_posts(L));
    ct_layer_bind(L, false, 256);
    CHECK(!L.bound);
    CHECK(!ct_layer_posts(L));
    ct_layer_bind(L, true, 0);
    CHECK(L.bound);
    CHECK(!ct_layer_posts(L));

    CtLayer M;
    ct_layer_bind(M, true, 1);
    CHECK(M.bound);
    CHECK(ct_layer_posts(M));
}

/* A weight in two tables (the plain gate_up GEMM's, declared first, and the fused op's, declared
 * after it: the chain holds the newest first). A layer whose pass the tail does not post issues
 * the fused op, so only that table is ever made until the tail binds. The map must take the made
 * table; the plain one would leave the layer waiting for ever (stage 1, 2026-12-19). */
TEST(a_weight_in_two_tables_binds_to_the_table_that_is_made) {
    const bool fused_only[2] = { true, false };    /* [0] fused (newest), [1] plain (oldest) */
    const bool plain_only[2] = { false, true };
    const bool both[2]       = { true, true };
    const bool none[2]       = { false, false };
    CHECK(ct_pick_made(fused_only, 2) == 0);
    CHECK(ct_pick_made(plain_only, 2) == 1);
    CHECK(ct_pick_made(both, 2) == 1);     /* both made: the first made, as before */
    CHECK(ct_pick_made(none, 2) == -1);
    CHECK(ct_pick_made(none, 0) == -1);
    const bool one[1] = { true };
    CHECK(ct_pick_made(one, 1) == 0);
}

TEST(mxfp4_expert_matches_libref_semantics) {
    auto e2m1_ref = [](uint8_t c) -> float {
        static const float lut[16] = {
            0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
            -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
        };
        return lut[c & 15u];
    };
    auto e8m0_ref = [](uint8_t e) -> float {
        if (e == 0xffu) return std::nanf("");
        return std::ldexp(1.0f, (int)e - 127);
    };
    auto e4m3_dec = [](uint8_t b) -> float {
        const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
        if (e == 15u && m == 7u) return std::nanf("");
        const float v = (e == 0u) ? std::ldexp((float)m / 8.0f, -6)
                                  : std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
        return s ? -v : v;
    };
    auto ue8m0_ceil = [](float raw) -> float {
        if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
        uint32_t rb;
        std::memcpy(&rb, &raw, 4);
        const uint32_t bits = rb < 0x7f000000u ? rb : 0x7f000000u;
        const uint32_t out = (bits + 0x7fffffu) & 0x7f800000u;
        float f;
        std::memcpy(&f, &out, 4);
        return f;
    };
    auto f32_to_e4m3 = [](float x) -> uint8_t {
        if (std::isnan(x)) return 0x7fu;
        const uint32_t s = std::signbit(x) ? 0x80u : 0u;
        float a = std::fabs(x);
        if (a > 448.0f) a = 448.0f;
        if (a == 0.0f) return (uint8_t)s;
        int e = 0;
        const float m = std::frexp(a, &e);
        const int eu = e - 1;
        if (eu < -6) {
            int q = (int)std::nearbyint(a * 512.0f);
            return (uint8_t)(s | (uint32_t)std::min(q, 7));
        }
        int mant = (int)std::nearbyint((m * 2.0f - 1.0f) * 8.0f);
        int eb = eu + 7;
        if (mant == 8) { mant = 0; ++eb; }
        if (eb > 15 || (eb == 15 && mant >= 7)) { eb = 15; mant = 6; }
        return (uint8_t)(s | ((uint32_t)eb << 3) | (uint32_t)mant);
    };
    auto bfr = [](float f) -> float { return rad_bf16_to_f32(rad_f32_to_bf16(f)); };

    const int n_embd = 128, fc = 128;
    const int ng_e = n_embd / 32, ng_f = fc / 32;
    std::vector<uint8_t> w1((size_t)fc * (n_embd / 2)), w1s((size_t)fc * ng_e);
    std::vector<uint8_t> w2((size_t)n_embd * (fc / 2)), w2s((size_t)n_embd * ng_f);

    uint32_t st = 0x12345678u;
    auto rng = [&] { st = st * 1664525u + 1013904223u; return st; };
    for (auto& b : w1) b = (uint8_t)(rng() & 0xffu);
    for (auto& b : w2) b = (uint8_t)(rng() & 0xffu);
    for (size_t i = 0; i < w1s.size(); ++i)
        w1s[i] = (i % 13 == 0) ? 0u : (uint8_t)(124 + (rng() % 5));
    for (size_t i = 0; i < w2s.size(); ++i)
        w2s[i] = (i % 17 == 0) ? 0u : (uint8_t)(124 + (rng() % 5));
    for (int nr_t : { 1, 2, 3, 4, 5 }) {
        std::vector<uint8_t> aq_t((size_t)nr_t * n_embd);
        std::vector<float> as_t((size_t)nr_t * ng_e);
        for (size_t i = 0; i < aq_t.size(); ++i) {
            uint8_t b = (uint8_t)(rng() & 0xbfu);
            if ((b & 0x7fu) == 0x7fu) b = 0x7eu;
            aq_t[i] = b;
        }
        for (auto& s : as_t) s = 0.05f + 0.01f * (float)(rng() % 8);
        std::vector<uint16_t> got_t((size_t)nr_t * n_embd, 0);
        ct_mxfp4_expert_test(w1.data(), w1s.data(), w2.data(), w2s.data(), n_embd, fc,
                             aq_t.data(), as_t.data(), nr_t, 16.0f, 1, 1, got_t.data());
        double d2_t = 0.0, r2_t = 0.0;
        for (int r = 0; r < nr_t; ++r) {
            std::vector<float> h((size_t)fc, 0.0f);
            for (int n = 0; n < fc; ++n) {
                float acc = 0.0f;
                for (int g = 0; g < ng_e; ++g) {
                    float s = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t pk = w1[(size_t)n * (n_embd / 2) + (size_t)g * 16 + i];
                        s += e4m3_dec(aq_t[(size_t)r * n_embd + (size_t)g * 32 + 2 * i]) * e2m1_ref(pk & 15u);
                        s += e4m3_dec(aq_t[(size_t)r * n_embd + (size_t)g * 32 + 2 * i + 1]) * e2m1_ref(pk >> 4);
                    }
                    acc += s * (as_t[(size_t)r * ng_e + g] * e8m0_ref(w1s[(size_t)n * ng_e + g]));
                }
                const float v = bfr(std::max(0.0f, acc));
                const float t = bfr(16.0f * std::tanh(v / 16.0f));
                h[(size_t)n] = bfr(t * t);
            }
            for (int g = 0; g < ng_f; ++g) {
                float am = 0.0f;
                for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(h[(size_t)g * 32 + i]));
                const float sc = am > 0.0f ? ue8m0_ceil(am / 448.0f) : 1.0f;
                for (int i = 0; i < 32; ++i)
                    h[(size_t)g * 32 + i] = e4m3_dec(f32_to_e4m3(h[(size_t)g * 32 + i] / sc)) * sc;
            }
            for (int n = 0; n < n_embd; ++n) {
                float acc = 0.0f;
                for (int g = 0; g < ng_f; ++g) {
                    float s = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t pk = w2[(size_t)n * (fc / 2) + (size_t)g * 16 + i];
                        s += h[(size_t)g * 32 + 2 * i] * e2m1_ref(pk & 15u);
                        s += h[(size_t)g * 32 + 2 * i + 1] * e2m1_ref(pk >> 4);
                    }
                    acc += s * e8m0_ref(w2s[(size_t)n * ng_f + g]);
                }
                const float ref_v = bfr(acc);
                const float got_v = rad_bf16_to_f32(got_t[(size_t)r * n_embd + n]);
                const double d = (double)got_v - (double)ref_v;
                d2_t += d * d;
                r2_t += (double)ref_v * ref_v;
            }
        }
        const double rel_t = r2_t > 0.0 ? std::sqrt(d2_t / r2_t) : std::sqrt(d2_t);
        const char* leg = std::getenv("RADIANCE_CPU_TAIL_MX_LEGACY");
        const double max_rel = (leg && std::atoi(leg) != 0) ? 1e-4 : 5e-4;
        if (!(std::isfinite(rel_t) && rel_t < max_rel))
            std::fprintf(stderr, "mxfp4_expert_matches_libref_semantics nr=%d rel_t=%.3e (limit %.1e)\n",
                         nr_t, rel_t, max_rel);
        CHECK(std::isfinite(rel_t) && rel_t < max_rel);
    }

    /* Refusal contract check for MXFP4 layer (a_group=32, latent=1536, ff=3584 & 7168). */
    RadCpuTail md{};
    rad_weight dummy[4] = { 1, 2, 3, 4 };
    md.layer = 5; md.rows = 256; md.top_k = 10; md.n_reg = 256;
    md.n_embd = 1536; md.a_group = 32; md.wq[0] = 3584; md.wq[1] = 3584; md.wmax = 3584;
    md.parts = dummy; md.fmt = kCtFmtMxfp4; md.relu2_limit = 16.0f; md.relu2_round = 1; md.ue8m0 = 1;
    std::string mwhy;
    CHECK(ct_post_refusal(md, &mwhy) == 0);
    md.wq[0] = 7168; md.wq[1] = 7168; md.wmax = 7168;
    CHECK(ct_post_refusal(md, &mwhy) == 0);
    md.a_group = 128;
    CHECK(ct_post_refusal(md, &mwhy) == 7);
}

TEST(pass4_mxfp4_i16_vpmaddwd_accuracy_across_shapes) {
    auto e2m1_ref = [](uint8_t c) -> float {
        static const float lut[16] = {
            0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
            -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
        };
        return lut[c & 15u];
    };
    auto e8m0_ref = [](uint8_t b) -> float {
        if (b == 0) return std::ldexp(1.0f, -127);
        return std::ldexp(1.0f, (int)b - 127);
    };
    auto e4m3_dec = [](uint8_t x) -> float {
        uint32_t s = (x >> 7) & 1u, e = (x >> 3) & 15u, m = x & 7u;
        float v = (e == 0) ? std::ldexp((float)m, -9)
                : (e == 15 && m == 7) ? 0.0f
                : std::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
        return s ? -v : v;
    };
    auto f32_to_e4m3 = [](float x) -> uint8_t {
        uint8_t s = std::signbit(x) ? 0x80u : 0x00u;
        float a = std::fabs(x);
        if (a >= 448.0f) return (uint8_t)(s | 0x7eu);
        if (a == 0.0f) return s;
        int ex = 0; float m = std::frexp(a, &ex); int eu = ex - 1;
        if (eu < -6) return (uint8_t)(s | (uint32_t)std::min(7, (int)std::nearbyint(a * 512.0f)));
        int mant = (int)std::nearbyint((m * 2.0f - 1.0f) * 8.0f); int eb = eu + 7;
        if (mant == 8) { mant = 0; ++eb; }
        if (eb > 15 || (eb == 15 && mant >= 7)) { eb = 15; mant = 6; }
        return (uint8_t)(s | ((uint32_t)eb << 3) | (uint32_t)mant);
    };
    auto ue8m0_ceil = [](float x) -> float {
        if (x <= 0.0f) return std::ldexp(1.0f, -127);
        int ex = 0; float m = std::frexp(x, &ex);
        return std::ldexp(1.0f, m > 0.5f ? ex : ex - 1);
    };
    auto bfr = [](float x) -> float { return rad_bf16_to_f32(rad_f32_to_bf16(x)); };

    std::mt19937 rng(2026);
    for (auto [n_embd, fc] : { std::pair{768, 256}, std::pair{2048, 128} }) {
        const int ng_e = n_embd / 32, ng_f = fc / 32;
        std::vector<uint8_t> w1((size_t)fc * n_embd / 2), w1s((size_t)fc * ng_e);
        std::vector<uint8_t> w2((size_t)n_embd * fc / 2), w2s((size_t)n_embd * ng_f);
        for (auto& b : w1) b = (uint8_t)(rng() & 255u);
        for (auto& b : w1s) b = (uint8_t)(124 + (rng() % 5));
        for (auto& b : w2) b = (uint8_t)(rng() & 255u);
        for (auto& b : w2s) b = (uint8_t)(124 + (rng() % 5));
        const char* leg = std::getenv("RADIANCE_CPU_TAIL_MX_LEGACY");
        const bool is_leg = (leg && std::atoi(leg) != 0);
        for (int mask_mode = 0; mask_mode < 2; ++mask_mode) {
            const uint8_t amask = mask_mode == 0 ? 0xbfu : 0xffu;
            const double max_rel = is_leg ? 1e-4 : (mask_mode == 0 ? 5e-4 : 5e-3);
            for (int nr : { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20, 24, 31, 32 }) {
                std::vector<uint8_t> aq((size_t)nr * n_embd);
                std::vector<float> as((size_t)nr * ng_e);
                for (auto& b : aq) {
                    b = (uint8_t)(rng() & amask);
                    if ((b & 0x7fu) == 0x7fu) b = 0x7eu;
                }
                for (auto& s : as) s = 0.04f + 0.01f * (float)(rng() % 8);
                std::vector<uint16_t> got((size_t)nr * n_embd, 0);
                ct_mxfp4_expert_test(w1.data(), w1s.data(), w2.data(), w2s.data(), n_embd, fc,
                                     aq.data(), as.data(), nr, 16.0f, 1, 1, got.data());
                double d2 = 0.0, r2 = 0.0;
                for (int r = 0; r < nr; ++r) {
                    std::vector<float> h((size_t)fc, 0.0f);
                    for (int n = 0; n < fc; ++n) {
                        float acc = 0.0f;
                        for (int g = 0; g < ng_e; ++g) {
                            float s = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                uint8_t pk = w1[(size_t)n * (n_embd / 2) + (size_t)g * 16 + i];
                                s += e4m3_dec(aq[(size_t)r * n_embd + (size_t)g * 32 + 2 * i]) * e2m1_ref(pk & 15u);
                                s += e4m3_dec(aq[(size_t)r * n_embd + (size_t)g * 32 + 2 * i + 1]) * e2m1_ref(pk >> 4);
                            }
                            acc += s * (as[(size_t)r * ng_e + g] * e8m0_ref(w1s[(size_t)n * ng_e + g]));
                        }
                        const float v = bfr(std::max(0.0f, acc));
                        const float t = bfr(16.0f * std::tanh(v / 16.0f));
                        h[(size_t)n] = bfr(t * t);
                    }
                    for (int g = 0; g < ng_f; ++g) {
                        float am = 0.0f;
                        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(h[(size_t)g * 32 + i]));
                        const float sc = am > 0.0f ? ue8m0_ceil(am / 448.0f) : 1.0f;
                        for (int i = 0; i < 32; ++i)
                            h[(size_t)g * 32 + i] = e4m3_dec(f32_to_e4m3(h[(size_t)g * 32 + i] / sc)) * sc;
                    }
                    for (int n = 0; n < n_embd; ++n) {
                        float acc = 0.0f;
                        for (int g = 0; g < ng_f; ++g) {
                            float s = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                uint8_t pk = w2[(size_t)n * (fc / 2) + (size_t)g * 16 + i];
                                s += h[(size_t)g * 32 + 2 * i] * e2m1_ref(pk & 15u);
                                s += h[(size_t)g * 32 + 2 * i + 1] * e2m1_ref(pk >> 4);
                            }
                            acc += s * e8m0_ref(w2s[(size_t)n * ng_f + g]);
                        }
                        const double d = (double)rad_bf16_to_f32(got[(size_t)r * n_embd + n]) - (double)bfr(acc);
                        d2 += d * d;
                        r2 += (double)bfr(acc) * (double)bfr(acc);
                    }
                }
                const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
                if (!(std::isfinite(rel) && rel < max_rel))
                    std::fprintf(stderr, "pass4 shape %dx%d mask=0x%02x nr=%d rel=%.3e (limit %.1e)\n",
                                 n_embd, fc, amask, nr, rel, max_rel);
                CHECK(std::isfinite(rel) && rel < max_rel);
            }
        }
    }
}

TEST(v230_pool_handles_rows_above_2048_up_to_4096) {
    CHECK_EQ(kCtMaxRows, 8192);
    CHECK_EQ(kCtMaxSlots, 8192);
    CHECK_EQ(kCtMaxPostSlots, 81920);
    const rad_weight parts[4] = { 1, 2, 3, 4 };
    RadCpuTail d{};
    d.layer = 0; d.rows = 8192; d.top_k = 10; d.n_reg = 256; d.a_group = 32;
    d.n_embd = 1536; d.wq[0] = 3584; d.wq[1] = 3584; d.wmax = 3584;
    d.parts = parts; d.fmt = kCtFmtMxfp4;
    std::string why;
    CHECK_EQ(ct_post_refusal(d, &why), 0);
    d.rows = 8193;
    CHECK_EQ(ct_post_refusal(d, &why), 2);
    d.rows = 8192; d.top_k = 11;
    CHECK_EQ(ct_post_refusal(d, &why), 3);
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    /* Exercise a 7000-token pass (> old 4096 limit) through the real pool (i8 format). */
    const int64_t E = 256;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(2);
    const int layer = 1;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = p.x.layers[(size_t)layer].wmax = 128;
    p.start();
    Pass ps;
    ps.rows = 7000; ps.top_k = 10; ps.a_group = 128;
    ps.aq.assign((size_t)ps.rows * E, 1);
    ps.as.assign((size_t)ps.rows * (E / ps.a_group), 0.01f);
    ps.jobs.push_back({ 0, 0, { 0, 10, 6999 * 10 + 3 } });
    double rel = 1.0;
    run_pass(p, ps, ex, layer, 1, &rel);
    p.stop();
    CHECK(rel < 1e-2);
}

TEST(v240_quant_zmm_pair_bit_exact) {
    auto check_case = [&](const float ev[16], const float od[16], float am, float sc_in) {
        int16_t ge[16], go[16], re[16], ro[16];
        float gsc = 123.0f, rsc = 456.0f;
        if (!ct_mx_avx512_quant_zmm_pair_test(ev, od, am, sc_in, ge, go, &gsc)) {
            return false;
        }
        if (!(am > 1e-30f) || sc_in == 0.0f) {
            std::memset(re, 0, sizeof(re));
            std::memset(ro, 0, sizeof(ro));
            rsc = 0.0f;
        } else {
            int ex = 0;
            std::frexpf(am, &ex);
            const float inv = std::ldexpf(1.0f, 15 - ex);
            rsc = std::ldexpf(1.0f, ex - 16) * sc_in;
            for (int i = 0; i < 16; ++i) {
                re[i] = (int16_t)std::nearbyint(ev[i] * inv);
                ro[i] = (int16_t)std::nearbyint(od[i] * inv);
            }
        }
        uint32_t gb, rb;
        std::memcpy(&gb, &gsc, 4);
        std::memcpy(&rb, &rsc, 4);
        CHECK_EQ(gb, rb);
        for (int i = 0; i < 16; ++i) {
            CHECK_EQ(ge[i], re[i]);
            CHECK_EQ(go[i], ro[i]);
        }
        return true;
    };

    float z[16] = {};
    if (!check_case(z, z, 0.0f, 1.0f)) {
        SKIP("the host lacks AVX-512BW");
        return;
    }
    check_case(z, z, -0.0f, 1.0f);
    check_case(z, z, -1.0f, 1.0f);
    check_case(z, z, 1.0f, 0.0f);
    check_case(z, z, std::numeric_limits<float>::denorm_min(), 1.0f);
    check_case(z, z, 1e-42f, 2.0f);
    check_case(z, z, std::nextafter(std::numeric_limits<float>::min(), 0.0f), 2.0f);
    check_case(z, z, 1e-30f, 1.0f);

    /* Powers of 2 across wide dynamic range, negatives, and large finite floats. */
    for (int p : { -98, -90, -50, -10, -1, 0, 1, 2, 8, 9, 20, 60, 120 }) {
        const float am = std::ldexpf(1.0f, p);
        float ev[16], od[16];
        for (int i = 0; i < 16; ++i) {
            const float frac = (float)(i - 8) / 16.0f;
            ev[i] = frac * am;
            od[i] = -frac * am;
        }
        check_case(ev, od, am, 0.125f);
        check_case(ev, od, am, -0.375f);
    }
    {
        /* Boundary values near 448 and huge floats. */
        const float ams[] = {
            std::nextafter(1e-30f, 1.0f), 0.015625f, 448.0f, 1.0e20f, 1.0e37f
        };
        for (float am : ams) {
            float ev[16], od[16];
            for (int i = 0; i < 16; ++i) {
                ev[i] = ((i & 1) ? -0.5f : 0.75f) * am * (float)(i + 1) / 16.0f;
                od[i] = ((i & 2) ? 0.25f : -0.9f) * am * (float)(16 - i) / 16.0f;
            }
            check_case(ev, od, am, 0.25f);
        }
    }
    std::mt19937 rng(0xB17E5u);
    std::uniform_real_distribution<float> d_m(-1.0f, 1.0f);
    std::uniform_int_distribution<int> d_e(-95, 110);
    for (int iter = 0; iter < 500; ++iter) {
        const float scale = std::ldexpf(1.0f, d_e(rng));
        float ev[16], od[16], am = 0.0f;
        for (int i = 0; i < 16; ++i) {
            ev[i] = d_m(rng) * scale;
            od[i] = d_m(rng) * scale;
            am = std::max(am, std::max(std::fabs(ev[i]), std::fabs(od[i])));
        }
        check_case(ev, od, am, 0.05f + 0.5f * std::fabs(d_m(rng)));
    }
}

TEST(v240_dynamic_balancer_makespan_selector) {
    const CtBalanceCfg cfg = ct_balance_defaults();
    CHECK_EQ(cfg.min_rows, 16);
    CHECK(std::fabs(cfg.g_vram_row_p64_us - 0.07f) < 1e-6f);
    auto pack = [](int cnt, int tid) -> uint32_t {
        return ((uint32_t)cnt << 9) | (uint32_t)(tid & 511);
    };

    /* 1. Empty host set and all-VRAM case always pick 0. */
    uint32_t dummy[1] = { pack(1, 0) };
    CHECK_EQ(ct_balance_pick_k(dummy, 0, 0.0f, 512, kCtMaxSlots, cfg), 0);
    CHECK_EQ(ct_balance_pick_k(dummy, 0, 5000.0f, 512, kCtMaxSlots, cfg), 0);
    CHECK_EQ(ct_balance_pick_k(dummy, 1, 0.0f, 0, kCtMaxSlots, cfg), 0);
    CHECK_EQ(ct_balance_pick_k(dummy, 1, 0.0f, 512, 0, cfg), 0);

    /* 2. Low-T drops cutoff vs mid/high-T (higher VRAM time raises cutoff monotonically). */
    std::vector<uint32_t> keys;
    for (int i = 0; i < 40; ++i) keys.push_back(pack(1, i));
    const int k_low  = ct_balance_pick_k(keys.data(), (int)keys.size(), 0.0f, 512, kCtMaxSlots, cfg);
    const int k_mid  = ct_balance_pick_k(keys.data(), (int)keys.size(), 1500.0f, 512, kCtMaxSlots, cfg);
    const int k_high = ct_balance_pick_k(keys.data(), (int)keys.size(), 4000.0f, 512, kCtMaxSlots, cfg);
    CHECK(k_low > 0 && k_low < (int)keys.size());
    CHECK(k_mid > k_low);
    CHECK(k_high >= k_mid);
    CHECK_EQ(k_high, 40);

    /* 3. Respects cap strictly. */
    CHECK_EQ(ct_balance_pick_k(keys.data(), (int)keys.size(), 4000.0f, 7, kCtMaxSlots, cfg), 7);

    /* 4. Respects kCtMaxSlots strictly (10 experts of 1000 rows each -> at most 8 fit in 8192). */
    std::vector<uint32_t> big;
    for (int i = 0; i < 10; ++i) big.push_back(pack(1000, i));
    const int k_slots = ct_balance_pick_k(big.data(), (int)big.size(), 1e6f, 512, kCtMaxSlots, cfg);
    CHECK_EQ(k_slots, 8);
    CHECK(k_slots * 1000 <= kCtMaxSlots);

    /* 5. Single huge host expert stays on GPU zero-copy when CPU cost > GPU cost. */
    uint32_t huge[1] = { pack(100, 3) };
    CHECK_EQ(ct_balance_pick_k(huge, 1, 0.0f, 512, kCtMaxSlots, cfg), 0);

    /* 6. Exact tie breaks toward smaller k. */
    CtBalanceCfg tie_cfg = cfg;
    tie_cfg.c_exp_us = 100.0f; tie_cfg.c_row_us = 0.0f;
    tie_cfg.g_exp_us = 100.0f; tie_cfg.g_row_us = 0.0f;
    uint32_t two[2] = { pack(1, 0), pack(1, 1) };
    /* k=0 -> max(0,200)=200; k=1 -> max(100,100)=100; k=2 -> max(200,0)=200. */
    CHECK_EQ(ct_balance_pick_k(two, 2, 0.0f, 512, kCtMaxSlots, tie_cfg), 1);
    uint32_t one_tie[1] = { pack(1, 0) };
    /* k=0 -> max(0,100)=100; k=1 -> max(100,0)=100 -> tie picks k=0. */
    CHECK_EQ(ct_balance_pick_k(one_tie, 1, 0.0f, 512, kCtMaxSlots, tie_cfg), 0);
}

TEST(v230_avx512_mx_prep_relu2c_and_quant_match_scalar) {
    auto e4m3_dec = [](uint8_t b) -> float {
        const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
        if (e == 15u && m == 7u) return std::nanf("");
        const float v = (e == 0u) ? std::ldexp((float)m * (1.0f / 8.0f), -6)
                                  : std::ldexp(1.0f + (float)m * (1.0f / 8.0f), (int)e - 7);
        return s ? -v : v;
    };
    auto f32_to_e4m3 = [](float x) -> uint8_t {
        if (std::isnan(x)) return 0x7fu;
        const uint32_t s = std::signbit(x) ? 0x80u : 0u;
        float a = std::fabs(x);
        if (a > 448.0f) a = 448.0f;
        if (a == 0.0f) return (uint8_t)s;
        int e = 0;
        const float m = std::frexp(a, &e);
        const int eu = e - 1;
        if (eu < -6) return (uint8_t)(s | (uint32_t)std::min(7, (int)std::nearbyint(a * 512.0f)));
        int mant = (int)std::nearbyint((m * 2.0f - 1.0f) * 8.0f);
        int eb = eu + 7;
        if (mant == 8) { mant = 0; ++eb; }
        if (eb > 15 || (eb == 15 && mant >= 7)) { eb = 15; mant = 6; }
        return (uint8_t)(s | ((uint32_t)eb << 3) | (uint32_t)mant);
    };
    auto ue8m0_ceil = [](float raw) -> float {
        if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
        uint32_t rb;
        std::memcpy(&rb, &raw, 4);
        const uint32_t bits = rb < 0x7f000000u ? rb : 0x7f000000u;
        const uint32_t out = (bits + 0x7fffffu) & 0x7f800000u;
        float f;
        std::memcpy(&f, &out, 4);
        return f;
    };
    auto bfr = [](float f) -> float { return rad_bf16_to_f32(rad_f32_to_bf16(f)); };

    /* 1. All 256 FP8 E4M3FN byte values in prep_row_mxfp4_i16_avx512bw. */
    bool have512 = false;
    {
        uint8_t aq[32];
        float as = 0.25f;
        int16_t ev[16], od[16];
        float sc_out = 0.0f;
        for (int base = 0; base < 256; base += 32) {
            for (int i = 0; i < 32; ++i) aq[i] = (uint8_t)(base + i);
            if (!ct_mx_avx512_prep_e4m3_test(aq, &as, ev, od, &sc_out)) {
                SKIP("the host lacks AVX-512BW");
                return;
            }
            have512 = true;
            /* Compare finite values (skip 0x7f and 0xff NaN lanes). */
            float ref_ev[16], ref_od[16];
            float am = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b0 = aq[2 * i], b1 = aq[2 * i + 1];
                ref_ev[i] = ((b0 & 0x7fu) == 0x7fu) ? 0.0f : e4m3_dec(b0);
                ref_od[i] = ((b1 & 0x7fu) == 0x7fu) ? 0.0f : e4m3_dec(b1);
                am = std::max(am, std::max(std::fabs(ref_ev[i]), std::fabs(ref_od[i])));
            }
            /* Re-run with NaNs replaced by 0x00 to check exact bit equality across all 254 finite codes. */
            uint8_t aq_fin[32];
            for (int i = 0; i < 32; ++i) aq_fin[i] = ((aq[i] & 0x7fu) == 0x7fu) ? 0u : aq[i];
            ct_mx_avx512_prep_e4m3_test(aq_fin, &as, ev, od, &sc_out);
            int ex = 0; std::frexpf(am, &ex);
            const float inv = std::ldexpf(1.0f, 15 - ex);
            CHECK_EQ(sc_out, std::ldexpf(1.0f, ex - 16) * as);
            for (int i = 0; i < 16; ++i) {
                CHECK_EQ(ev[i], (int16_t)std::nearbyint(ref_ev[i] * inv));
                CHECK_EQ(od[i], (int16_t)std::nearbyint(ref_od[i] * inv));
            }
        }
    }
    REQUIRE(have512);

    /* 2. Exhaustive non-negative finite BF16 check for mx_relu2c_32_avx512. */
    int exact_cnt = 0, total_cnt = 0, max_ulp = 0;
    for (int rround : { 0, 1 }) {
        for (uint32_t b = 0; b < 0x7f80u; b += 32) {
            float in32[32], out32[32];
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t bb = b + i;
                in32[i] = (bb < 0x7f80u) ? rad_bf16_to_f32((uint16_t)bb) : 0.0f;
            }
            REQUIRE(ct_mx_avx512_relu2c_32_test(in32, 16.0f, rround, out32));
            for (uint32_t i = 0; i < 32; ++i) {
                if (b + i >= 0x7f80u) continue;
                const float v = bfr(std::max(0.0f, in32[i]));
                float t = (v >= 6.5f * 16.0f) ? 16.0f : (16.0f * std::tanh(v / 16.0f));
                if (rround) t = bfr(t);
                const float ref = in32[i] <= 0.0f ? 0.0f : bfr(t * t);
                const uint16_t gb = rad_f32_to_bf16(out32[i]);
                const uint16_t rb = rad_f32_to_bf16(ref);
                const int ulp = std::abs((int)gb - (int)rb);
                if (ulp == 0) ++exact_cnt;
                max_ulp = std::max(max_ulp, ulp);
                ++total_cnt;
                CHECK(ulp <= 1);
            }
        }
    }
    std::printf("  mx_relu2c_32_avx512: %d/%d bit-exact BF16, max_ulp=%d\n",
                exact_cnt, total_cnt, max_ulp);

    /* 3. Boundary + 100,000 random floats for mx_quant_blk32_i16_avx512bw (bit-exact). */
    std::mt19937 rng(0xC0FFEEu);
    auto check_quant_blk = [&](const float hg[32], int ue8m0) {
        int16_t ge[16], go[16], re[16], ro[16];
        float gsc = 0.0f, rsc = 0.0f;
        REQUIRE(ct_mx_avx512_quant_blk32_test(hg, ue8m0, ge, go, &gsc));
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(hg[i]));
        if (am == 0.0f) {
            CHECK_EQ(gsc, 0.0f);
            for (int i = 0; i < 16; ++i) { CHECK_EQ(ge[i], 0); CHECK_EQ(go[i], 0); }
            return;
        }
        const float sc = ue8m0 ? ue8m0_ceil(am * (1.0f / 448.0f)) : am * (1.0f / 448.0f);
        const float isc = 1.0f / sc;
        float ev[16], od[16], am2 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            ev[i] = hg[2 * i] == 0.0f ? 0.0f : e4m3_dec(f32_to_e4m3(hg[2 * i] * isc));
            od[i] = hg[2 * i + 1] == 0.0f ? 0.0f : e4m3_dec(f32_to_e4m3(hg[2 * i + 1] * isc));
            am2 = std::max(am2, std::max(std::fabs(ev[i]), std::fabs(od[i])));
        }
        if (!(am2 > 1e-30f) || sc == 0.0f) {
            rsc = 0.0f;
            std::memset(re, 0, sizeof(re));
            std::memset(ro, 0, sizeof(ro));
        } else {
            int ex = 0; std::frexpf(am2, &ex);
            const float inv = std::ldexpf(1.0f, 15 - ex);
            rsc = std::ldexpf(1.0f, ex - 16) * sc;
            for (int i = 0; i < 16; ++i) {
                re[i] = (int16_t)std::nearbyint(ev[i] * inv);
                ro[i] = (int16_t)std::nearbyint(od[i] * inv);
            }
        }
        CHECK_EQ(gsc, rsc);
        for (int i = 0; i < 16; ++i) {
            CHECK_EQ(ge[i], re[i]);
            CHECK_EQ(go[i], ro[i]);
        }
    };
    const float bounds[32] = {
        0.0f, -0.0f, 7.5f / 512.0f, -7.5f / 512.0f, 0.015625f, -0.015625f,
        std::nextafter(0.015625f, 0.0f), 448.0f, -448.0f, 500.0f, -500.0f,
        1.0f / 512.0f, 3.0f / 512.0f, 1.5f, -1.5f, 256.0f,
        447.9f, -447.9f, 432.0f, 416.0f, 0.001f, -0.001f, 0.0078125f, 0.013671875f,
        12.5f, -12.5f, 3.25f, -3.25f, 100.0f, -100.0f, 200.0f, -200.0f
    };
    check_quant_blk(bounds, 0);
    check_quant_blk(bounds, 1);
    std::uniform_real_distribution<float> dist(-600.0f, 600.0f);
    for (int blk = 0; blk < 3125; ++blk) {   /* 3125 * 32 = 100,000 floats */
        float hg[32];
        const float scale = (blk % 5 == 0) ? 0.02f : (blk % 5 == 1) ? 1.0f : 0.25f;
        for (int i = 0; i < 32; ++i) hg[i] = dist(rng) * scale;
        check_quant_blk(hg, blk & 1);
    }
}

RAD_TEST_MAIN()
