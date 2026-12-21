#pragma once

// Buffer-aware pausing of TTS token streams + per-step tracing.
// Experiment support for the tts-scheduler project; applied as a patch against
// upstream llama.cpp (see patches/ in that repo).
//
// Idea: a TTS stream is consumed at a fixed rate (playback). A stream whose
// listener already holds a lot of buffered audio does not need a token this
// step. While a NEWCOMER (a stream that has not yet produced its first
// decodable audio chunk) is in flight, streams whose estimated buffer exceeds
// a high watermark are left out of the decode batch, making each step
// shorter, so the newcomer reaches first-audio sooner. A paused stream
// rejoins when its buffer drains to a low watermark (hysteresis) or when no
// newcomer remains.
//
// The server estimates each stream's buffer on its own:
//   audio_ms(t)  = max(0, n_generated - (first_tokens-1)) * 1000 / tok_per_s
//   played_ms(t) = t - t_first_chunk        (playback assumed to start at the
//                                            moment the first chunk existed)
//   buffer_ms    = audio_ms - played_ms
//
// Configured via environment variables to keep the upstream diff small:
//   LLAMA_BA_ENABLE=1            enable pausing (default off = stock)
//   LLAMA_BA_TOK_PER_S=15.625    playback rate in tokens per second
//   LLAMA_BA_FIRST_TOKENS=5      tokens needed for the first decodable chunk
//   LLAMA_BA_HIGH_MS=3000        pause when estimated buffer exceeds this
//   LLAMA_BA_LOW_MS=1500         resume when it drains back to this
//   LLAMA_BA_MAX_PAUSED=-1       cap on paused streams (-1 = no cap);
//                                longest-context streams are paused first
//   LLAMA_BA_ADMIT_NEWCOMERS=0   >0: at most this many streams may be between
//                                prefill start and first chunk; further new
//                                prompts wait (admission control)
//   LLAMA_BA_ADMIT_MIN_MS=0      >0: also defer new prompts while any playing
//                                stream's buffer is below this
//   LLAMA_BA_ADMIT_MAX_MS=-1     cap on how long one prompt can be deferred
//   LLAMA_BA_TRACE=<path>        per-step JSONL trace (independent of ENABLE):
//                                one line per server step: duration, batched
//                                stream ids, prefill vs generated tokens,
//                                paused and deferred ids

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct ba_config {
    bool   enable        = false;
    double tok_per_s     = 15.625;
    int    first_tokens  = 5;
    double high_ms       = 3000.0;
    double low_ms        = 1500.0;
    int    max_paused    = -1;
    int    admit_newcomers = 0;
    double admit_min_ms  = 0.0;
    double admit_max_ms  = -1.0;
    std::string trace_path;

    static double env_d(const char * k, double dflt) {
        const char * v = std::getenv(k);
        return v ? std::atof(v) : dflt;
    }
    static ba_config from_env() {
        ba_config c;
        c.enable          = env_d("LLAMA_BA_ENABLE", 0) != 0;
        c.tok_per_s       = env_d("LLAMA_BA_TOK_PER_S", c.tok_per_s);
        c.first_tokens    = (int) env_d("LLAMA_BA_FIRST_TOKENS", c.first_tokens);
        c.high_ms         = env_d("LLAMA_BA_HIGH_MS", c.high_ms);
        c.low_ms          = env_d("LLAMA_BA_LOW_MS", c.low_ms);
        c.max_paused      = (int) env_d("LLAMA_BA_MAX_PAUSED", c.max_paused);
        c.admit_newcomers = (int) env_d("LLAMA_BA_ADMIT_NEWCOMERS", c.admit_newcomers);
        c.admit_min_ms    = env_d("LLAMA_BA_ADMIT_MIN_MS", c.admit_min_ms);
        c.admit_max_ms    = env_d("LLAMA_BA_ADMIT_MAX_MS", c.admit_max_ms);
        const char * t = std::getenv("LLAMA_BA_TRACE");
        if (t) c.trace_path = t;
        return c;
    }
};

// per-slot scheduling state, owned by server_slot, reset per task
struct ba_slot_state {
    int64_t t_first_chunk_us = -1; // when the first decodable chunk existed
    int64_t t_admit_wait_us  = -1; // when this prompt first got deferred
    bool    paused           = false;
};

// what the pure policy sees of one generating stream
struct ba_view {
    int     id          = -1;
    int32_t n_ctx_used  = 0;     // tokens in the slot's context (cost per step)
    double  buffer_ms   = 0.0;
    bool    started     = false; // first chunk exists (playback assumed running)
    bool    paused_prev = false;
    bool    pause       = false; // OUT: decision
};

// estimated listener buffer; n_gen = generated tokens so far
inline double ba_buffer_ms(const ba_config & cfg, uint64_t n_gen,
                           int64_t t_first_chunk_us, int64_t t_now_us) {
    if (t_first_chunk_us < 0) return 0.0;
    const double audio_ms  = std::max<double>(0.0, (double) n_gen - (cfg.first_tokens - 1))
                             * 1000.0 / cfg.tok_per_s;
    const double played_ms = (t_now_us - t_first_chunk_us) / 1000.0;
    return audio_ms - played_ms;
}

// The pause decision. Pure: unit-tested in isolation (tests/test_policy.cpp).
// newcomer_present: at least one stream is actively working toward its first
// chunk (prefilling or generating pre-first-chunk). Deferred-but-not-started
// prompts do NOT count, so pausing can never leave the batch empty.
inline void ba_decide(const ba_config & cfg, bool newcomer_present,
                      std::vector<ba_view> & views) {
    if (!cfg.enable || !newcomer_present) {
        for (auto & v : views) v.pause = false;
        return;
    }
    int n_paused = 0;
    std::vector<ba_view *> candidates;
    for (auto & v : views) {
        if (!v.started) { v.pause = false; continue; }
        if (v.paused_prev) {
            // hysteresis: stay out until drained to the low watermark
            v.pause = v.buffer_ms > cfg.low_ms;
            n_paused += v.pause;
        } else if (v.buffer_ms > cfg.high_ms) {
            candidates.push_back(&v);
        }
    }
    // longest context first: those cost the most per step
    std::sort(candidates.begin(), candidates.end(),
              [](const ba_view * a, const ba_view * b) { return a->n_ctx_used > b->n_ctx_used; });
    for (auto * v : candidates) {
        if (cfg.max_paused >= 0 && n_paused >= cfg.max_paused) break;
        v->pause = true;
        n_paused++;
    }
}

// Admission decision for one not-yet-started prompt. Pure.
//   n_newcomers:   streams currently between prefill start and first chunk
//   min_buffer_ms: smallest buffer among started streams (+inf if none)
//   waited_us:     how long this prompt has been deferred already (0 if new)
inline bool ba_admit_defer(const ba_config & cfg, int n_newcomers,
                           double min_buffer_ms, int64_t waited_us) {
    if (!cfg.enable) return false;
    if (cfg.admit_max_ms >= 0 && waited_us / 1000.0 >= cfg.admit_max_ms) return false;
    if (cfg.admit_newcomers > 0 && n_newcomers >= cfg.admit_newcomers) return true;
    if (cfg.admit_min_ms > 0 && min_buffer_ms < cfg.admit_min_ms) return true;
    return false;
}

// ---- per-step trace ----------------------------------------------------

struct ba_step_trace {
    // collected during pre_decode
    std::vector<std::pair<int,int32_t>> gen;     // slot id, n_ctx_used
    std::vector<std::pair<int,int32_t>> prefill; // slot id, prompt tokens this step
    std::vector<int> paused;
    std::vector<int> deferred;
    std::vector<std::pair<int,double>> buffers;  // slot id, estimated buffer ms

    void clear() {
        gen.clear(); prefill.clear(); paused.clear(); deferred.clear(); buffers.clear();
    }
};

struct ba_runtime {
    ba_config cfg = ba_config::from_env();
    ba_step_trace step;
    FILE * trace_f = nullptr;
    bool trace_tried = false;

    void trace_write(int64_t t_start_us, double decode_ms, int32_t n_batch_tokens) {
        if (!trace_tried) {
            trace_tried = true;
            if (!cfg.trace_path.empty()) trace_f = std::fopen(cfg.trace_path.c_str(), "a");
        }
        if (!trace_f) return;
        if (n_batch_tokens == 0 && step.paused.empty() && step.deferred.empty()) return;
        auto list = [&](const std::vector<int> & v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); i++) { s += std::to_string(v[i]); if (i + 1 < v.size()) s += ","; }
            return s + "]";
        };
        auto pairs = [&](const std::vector<std::pair<int,int32_t>> & v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); i++) {
                s += "[" + std::to_string(v[i].first) + "," + std::to_string(v[i].second) + "]";
                if (i + 1 < v.size()) s += ",";
            }
            return s + "]";
        };
        std::string bufs = "[";
        for (size_t i = 0; i < step.buffers.size(); i++) {
            char tmp[64];
            snprintf(tmp, sizeof(tmp), "[%d,%.0f]", step.buffers[i].first, step.buffers[i].second);
            bufs += tmp;
            if (i + 1 < step.buffers.size()) bufs += ",";
        }
        bufs += "]";
        fprintf(trace_f,
                "{\"t_us\":%lld,\"decode_ms\":%.3f,\"n_tokens\":%d,"
                "\"gen\":%s,\"prefill\":%s,\"paused\":%s,\"deferred\":%s,\"buf_ms\":%s}\n",
                (long long) t_start_us, decode_ms, n_batch_tokens,
                pairs(step.gen).c_str(), pairs(step.prefill).c_str(),
                list(step.paused).c_str(), list(step.deferred).c_str(), bufs.c_str());
        fflush(trace_f);
    }
};
