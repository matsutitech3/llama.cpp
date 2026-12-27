#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

// Adaptive drafting for one sequence (a64fx fork; the switch follows the one of the Snapdragon port):
//  - drafts stop as soon as they have cost the time of LOSS_OFF plain tokens
//  - while they are off, a silent guess (one drafter pass, shown to nobody) is made now and then and compared with what the target writes
//  - they start again when those guesses and the measured times say that they pay
//  - while they are on, each draft is cut where another token costs more to verify than it is worth (needs the drafter's confidence)
// All times are measured on the running text, so depth, clock and model are taken care of. Which tokens are generated does not depend on it
// beyond the rounding of batched passes.
struct common_speculative_adapt {
    static constexpr int    N_PLAIN    = 3;     // plain rounds timed at first (the first round of all is not counted)
    static constexpr double LOSS_OFF   = 3.0;   // plain tokens lost before drafts stop
    static constexpr double CREDIT     = 3.0;   // plain tokens of earlier gains that are kept against later losses
    static constexpr int    GUESS_WAIT = 24;    // tokens between silent guesses, doubled up to GUESS_MAX while they fail
    static constexpr int    GUESS_MAX  = 96;
    static constexpr int    N_GUESS    = 2;     // guesses in a row, so that one unlucky block does not decide
    static constexpr int    RETIME     = 256;   // tokens with drafts before one plain round is timed again

    enum action { PLAIN, DRAFT, GUESS };

    // costs, kept over requests
    double plain_us = 0.0, draft_us = 0.0;
    double e_us = 0.0, e_tok = 0.0;                   // time and tokens of the last rounds with a draft, decayed sums
    double w = 0, sn = 0, snn = 0, sv = 0, snv = 0;   // verify time against draft length, decayed sums

    // confidence against outcome, kept over requests
    double c_acc = 2.0, c_pred = 2.0;

    // the running text
    bool    on = true;
    double  loss = 0.0;
    int     n_plain = 0, since = 0, wait = GUESS_WAIT, n_guess = 0;
    double  g_acc = 0.0;
    std::vector<int32_t> guess;   // tokens still to be compared
    int     g_hit = 0;

    // the last round
    int64_t t_last = 0, dt_draft = 0;
    int     n_draft = 0, n_acc = 0;
    double  pred = 0.0;
    action  last = PLAIN;

    // totals of the request, for the log
    int r_plain = 0, r_draft = 0, r_guess = 0, t_draft = 0, n_off = 0, n_on = 0;

    void begin() {
        on = true; loss = 0.0; n_plain = plain_us > 0.0 ? N_PLAIN : 0; since = 0; wait = GUESS_WAIT; n_guess = 0; g_acc = 0.0; guess.clear(); g_hit = 0;
        t_last = 0; dt_draft = 0; n_draft = n_acc = 0; pred = 0.0; last = PLAIN;
        r_plain = r_draft = r_guess = t_draft = n_off = n_on = 0;
    }

    double slope() const {
        const double d = w * snn - sn * sn;
        return d > 1e-9 ? std::max(0.0, (w * snv - sn * sv) / d) : 0.0;
    }
    double verify_us(double n) const { return w > 0 ? std::max(plain_us, (sv - slope() * sn) / w + slope() * n) : plain_us * (1.0 + 0.25 * n); }

    void add_time(int n, double us) {
        const double k = 0.97; w = k * w + 1; sn = k * sn + n; snn = k * snn + (double) n * n; sv = k * sv + us; snv = k * snv + us * n;
    }

    // a round starts: tok is the token sampled last. Returns what to do in it
    action round(int64_t now, int32_t tok, int n_max) {
        if (t_last > 0) {
            const double us = (double) (now - t_last), v = us - (double) dt_draft;
            if (last == DRAFT && n_draft > 0) {
                add_time(n_draft, v);
                if (plain_us > 0.0) loss = std::max(-CREDIT, loss + us / plain_us - (1.0 + n_acc));
                c_acc = 0.95 * c_acc + n_acc; c_pred = 0.95 * c_pred + pred;
                e_us = 0.9 * e_us + us; e_tok = 0.9 * e_tok + 1.0 + n_acc;
                since += 1 + n_acc;
            } else {
                // a draft that was cut to nothing is a plain round plus the drafter's time
                if (n_plain > 0 || plain_us > 0.0) {
                    plain_us = plain_us > 0.0 ? 0.9 * plain_us + 0.1 * std::min(v, 3.0 * plain_us) : v;
                    add_time(0, std::min(v, 3.0 * plain_us));
                }
                if (last == DRAFT && plain_us > 0.0) loss += dt_draft / plain_us;
                n_plain++; since++;
            }
        }
        // the guess against the token that came
        if (!on && !guess.empty()) {
            const bool hit = guess.front() == tok;
            if (hit) { g_hit++; guess.erase(guess.begin()); }
            if (!hit || guess.empty()) { guess.clear(); g_acc += g_hit; n_guess++; g_hit = 0; if (n_guess >= N_GUESS) judge(n_max); }
        }
        if (on && loss > LOSS_OFF) { on = false; n_off++; since = 0; loss = 0.0; n_guess = 0; g_acc = 0.0; }

        action a = PLAIN;
        if (on) {
            if (n_plain > N_PLAIN - 1 && since < RETIME) a = DRAFT;
            else if (since >= RETIME) since = 0;
        } else if (guess.empty() && (n_guess > 0 || since >= wait)) {
            a = GUESS;
        }
        t_last = now; dt_draft = 0; n_draft = n_acc = 0; pred = 0.0; last = a;
        (a == PLAIN ? r_plain : a == DRAFT ? r_draft : r_guess)++;
        return a;
    }

    void judge(int n_max) {
        const double a = g_acc / n_guess;
        // the time of a round with a full draft against the tokens that it would have brought
        const bool pays = draft_us + verify_us(n_max) < plain_us * (1.0 + a);
        n_guess = 0; g_acc = 0.0; since = 0;
        if (pays) { on = true; n_on++; loss = 0.0; wait = GUESS_WAIT; } else wait = std::min(2 * wait, (int) GUESS_MAX);
    }

    // the drafter took us; how many of its n tokens to verify. conf: probability of each, empty if the drafter has none
    int drafted(int64_t us, int n, const std::vector<float> & conf, bool cut) {
        dt_draft = us; draft_us = draft_us > 0.0 ? 0.9 * draft_us + 0.1 * us : us;
        int k = n; pred = 0.0;
        if ((int) conf.size() >= n && n > 0) {
            const double c = std::min(1.5, std::max(0.2, c_acc / c_pred));
            // one more token costs slope() and brings s tokens, each worth what a token takes at the moment
            const double worth = e_tok > 0.0 ? std::min(plain_us, e_us / e_tok) : plain_us;
            const double need = cut && worth > 0.0 ? slope() / worth : 0.0;
            double s = 1.0; k = 0;
            for (; k < n; k++) { s *= conf[k]; if (std::min(1.0, c * s) < need) break; pred += s; }
        }
        n_draft = k; t_draft += k;
        return k;
    }
    void guessed(int64_t us, const std::vector<int32_t> & g) {
        dt_draft = us; draft_us = draft_us > 0.0 ? 0.9 * draft_us + 0.1 * us : us; guess = g; g_hit = 0;
        if (guess.empty()) { n_guess = 0; since = 0; }
    }
};
