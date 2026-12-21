// Unit tests for the buffer-aware scheduling policy in isolation.
// Build & run:  make -C tests  (see tests/Makefile)
// The header under test is the one the server patch adds:
//   third_party/llama.cpp/tools/server/server-buffer-aware.h

#include "server-buffer-aware.h"

#include <cassert>
#include <cstdio>

static int checks = 0;
#define CHECK(cond) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } \
    checks++; \
} while (0)

static ba_config cfg_on() {
    ba_config c;
    c.enable       = true;
    c.tok_per_s    = 15.625;
    c.first_tokens = 5;
    c.high_ms      = 3000;
    c.low_ms       = 1500;
    return c;
}

static ba_view mk(int id, int32_t ctx, double buf, bool started = true, bool paused = false) {
    ba_view v;
    v.id = id; v.n_ctx_used = ctx; v.buffer_ms = buf; v.started = started; v.paused_prev = paused;
    return v;
}

int main() {
    // 1. disabled policy never pauses
    {
        ba_config c; c.enable = false;
        std::vector<ba_view> v = {mk(0, 500, 9000), mk(1, 300, 9000)};
        ba_decide(c, true, v);
        CHECK(!v[0].pause && !v[1].pause);
    }
    // 2. no newcomer -> no pauses, even with huge buffers
    {
        auto c = cfg_on();
        std::vector<ba_view> v = {mk(0, 500, 9000), mk(1, 300, 9000)};
        ba_decide(c, false, v);
        CHECK(!v[0].pause && !v[1].pause);
    }
    // 3. newcomer present -> streams above high watermark pause, others do not
    {
        auto c = cfg_on();
        std::vector<ba_view> v = {mk(0, 500, 3500), mk(1, 300, 2000), mk(2, 100, 500)};
        ba_decide(c, true, v);
        CHECK(v[0].pause);
        CHECK(!v[1].pause); // between low and high, never been paused: keep running
        CHECK(!v[2].pause);
    }
    // 4. hysteresis: a paused stream stays paused until it drains to low
    {
        auto c = cfg_on();
        std::vector<ba_view> v = {mk(0, 500, 2200, true, /*paused=*/true)};
        ba_decide(c, true, v);
        CHECK(v[0].pause); // 2200 > low(1500), stays out
        v[0] = mk(0, 500, 1400, true, true);
        ba_decide(c, true, v);
        CHECK(!v[0].pause); // drained to low, comes back
    }
    // 5. newcomer finished -> everyone resumes immediately
    {
        auto c = cfg_on();
        std::vector<ba_view> v = {mk(0, 500, 9000, true, true), mk(1, 300, 9000, true, true)};
        ba_decide(c, false, v);
        CHECK(!v[0].pause && !v[1].pause);
    }
    // 6. a stream that has not started playback is never paused
    {
        auto c = cfg_on();
        std::vector<ba_view> v = {mk(0, 500, 9000, /*started=*/false)};
        ba_decide(c, true, v);
        CHECK(!v[0].pause);
    }
    // 7. max_paused cap: longest contexts are paused first
    {
        auto c = cfg_on();
        c.max_paused = 2;
        std::vector<ba_view> v = {mk(0, 100, 5000), mk(1, 900, 5000), mk(2, 400, 5000)};
        ba_decide(c, true, v);
        CHECK(v[1].pause);           // ctx 900: first choice
        CHECK(v[2].pause);           // ctx 400: second
        CHECK(!v[0].pause);          // ctx 100: over the cap
    }
    // 8. cap counts already-paused (hysteresis) streams
    {
        auto c = cfg_on();
        c.max_paused = 1;
        std::vector<ba_view> v = {mk(0, 100, 5000, true, true), mk(1, 900, 5000)};
        ba_decide(c, true, v);
        CHECK(v[0].pause);  // stays out (above low)
        CHECK(!v[1].pause); // cap reached
    }
    // 9. buffer estimate arithmetic
    {
        auto c = cfg_on();
        // 55 tokens emitted, first chunk 2 s ago. audio = (55-4)*64ms = 3264ms,
        // played = 2000ms -> buffer = 1264ms
        double b = ba_buffer_ms(c, 55, 1'000'000, 3'000'000);
        CHECK(b > 1263.0 && b < 1265.0);
        // before the first chunk exists there is no buffer
        CHECK(ba_buffer_ms(c, 3, -1, 3'000'000) == 0.0);
    }
    // 10. admission: newcomer limit
    {
        auto c = cfg_on();
        c.admit_newcomers = 2;
        CHECK( ba_admit_defer(c, 2, 1e18, 0));      // 2 already in flight -> wait
        CHECK(!ba_admit_defer(c, 1, 1e18, 0));      // room -> start
    }
    // 11. admission: min-buffer guard and wait cap
    {
        auto c = cfg_on();
        c.admit_min_ms = 1000;
        CHECK( ba_admit_defer(c, 0, 800.0, 0));             // someone near underrun
        CHECK(!ba_admit_defer(c, 0, 1200.0, 0));            // everyone safe
        c.admit_max_ms = 500;
        CHECK(!ba_admit_defer(c, 0, 800.0, 600'000));       // waited 600ms >= cap
    }
    // 12. admission disabled when policy disabled
    {
        ba_config c; c.enable = false; c.admit_newcomers = 1;
        CHECK(!ba_admit_defer(c, 5, 0.0, 0));
    }

    printf("OK: %d checks passed\n", checks);
    return 0;
}
