#pragma once

// Candidates for a top-k sampler without building (and partially sorting) the whole vocabulary: a superset of the k largest logits.
// The k-th largest of the block maxima is a lower bound of the k-th largest logit, so only blocks reaching it are looked at.
// On A64FX the usual path costs 0.75 ms per token for a 248k vocabulary (p023), 7% of a one-user decode step

#include <algorithm>
#include <cstddef>
#include <functional>
#include <vector>

// appends the ids of a superset of the k largest logits to ids, ascending; false (ids unchanged) if k is too large for this to pay
static inline bool topk_prefilter(const float * x, int n, int k, std::vector<int> & ids, std::vector<float> & tmp) {
    const int B = 128;
    const int nb = n / B;
    if (k <= 0 || nb == 0 || k > nb / 4) {
        return false;
    }
    tmp.resize(2 * (size_t) nb);
    float * mx = tmp.data();
    for (int b = 0; b < nb; b++) {
        const float * p = x + (size_t) b * B;
        float m[16];
        for (int l = 0; l < 16; l++) { m[l] = p[l]; }
        for (int i = 16; i < B; i += 16) {
            for (int l = 0; l < 16; l++) { m[l] = p[i + l] > m[l] ? p[i + l] : m[l]; }
        }
        float r = m[0];
        for (int l = 1; l < 16; l++) { r = m[l] > r ? m[l] : r; }
        mx[b] = r;
    }
    float * s = mx + nb;
    std::copy(mx, mx + nb, s);
    std::nth_element(s, s + k - 1, s + nb, std::greater<float>());
    const float t = s[k - 1];
    for (int b = 0; b < nb; b++) {
        if (mx[b] >= t) {
            for (int i = b * B; i < (b + 1) * B; i++) { if (x[i] >= t) { ids.push_back(i); } }
        }
    }
    for (int i = nb * B; i < n; i++) { if (x[i] >= t) { ids.push_back(i); } }
    return true;
}
