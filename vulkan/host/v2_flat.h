// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Where the image holds nothing but noise (2026-12-30). The noise removal (v2_shrink.h) cannot tell a black sky from a bush by the few
// pixels it looks at, so it always leaves a share of the grain, and the texture add-back puts more on top. Two things tell them apart:
//   area    the mean power of a detail size over ~70 px is known to a few percent, so texture far below the noise still shows
//   shape   the merge's noise has the same spectrum everywhere, most of it in the finest size. A lens blurs the finest size most, so a scene
//           always adds more to the coarser ones. Compared with the finest size, not with the noise fit: that is up to 20 % off in the dark
// A place counts as flat only if every size there has the noise's share and no more, in the area, close by, and in each single spot (stars,
// thin lines), and the cell means show no soft shading. Everywhere else nothing changes, bit for bit.
// The GPU runs the same steps, with the same numbers: v2q_post.comp, STEP 21 .. 25.
//   cells of 8 s px;  q_l = mean over the cell of (power / expected noise power),  top_l = its largest 2 x 2 px spot
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#include "v2_topcut.h"

namespace lkrv2 {
struct FlatCfg {
  float strength = 1.0f;                       // 0 = off
  float level = 2.5f;                          // finest size over the area: at most this x the noise fit
  float wide[2] = {0.95f, 0.93f};              // second, third size over the area, / the finest
  float near[3] = {1.40f, 1.45f, 1.80f};       // close by, / the finest over the area
  float top[3] = {5.0f, 2.5f, 3.0f};           // one spot, / the same: from here on it keeps its strength, 5 x 5 places of 2 x 2 px; from 20 x this its cell is not flat.
                                               // Low on purpose: stars of 0.35 of one frame's noise keep their height within 1 %; a noise peak kept as well costs little
  float shade = 1.5f;                          // cell means against their neighbours, / the noise they must have
  float keep[3] = {0.20f, 0.35f, 0.70f};       // share of the noise that stays in the flat
  float visible = 0.01f;                       // relative noise of the merge below which nothing is done (day shots), full at twice that
  // 2x: enlarging moves the noise to the coarser sizes, and its second size is the finest of 1x
  static FlatCfg At(int s) {
    FlatCfg c;
    if (s == 2) { c.wide[0] = 1.13f; c.wide[1] = 1.25f; c.near[2] = 2.0f; c.top[0] = 16.0f; c.top[1] = 16.0f; c.top[2] = 3.0f; c.keep[1] = 0.20f; c.keep[2] = 0.40f; }
    return c;
  }
};
// 1 up to the limit, 0 from (1 + soft) x the limit
inline float FlatRamp(float x, float hi, float soft = 0.1f) { return std::clamp(((1.0f + soft) * hi - x) / (soft * hi), 0.0f, 1.0f); }
// luma: H x W. nv: noise power of one merged pixel, hh x hw (2 x 2 px). n: share per size (v2_shrink.h). flat: ch x cw cells of 8 s px, 0 .. 1; finest: noise there / the fit
inline void FlatMap(const float* luma, const float* nv, int H, int W, int s, const float* n, const FlatCfg& c, std::vector<float>* flat, std::vector<float>* finest, int* ch_, int* cw_) {
  const size_t P = size_t(H) * W;
  const int B = 8 * s, ch = H / B, cw = W / B, hw = (W + 1) / 2;
  *ch_ = ch; *cw_ = cw;
  const size_t C = size_t(ch) * cw;
  if (std::min(ch, cw) < 16) { flat->assign(std::max(C, size_t(1)), 0.0f); finest->assign(flat->size(), 1.0f); *ch_ = std::max(ch, 1); *cw_ = std::max(cw, 1); return; }   // too small for the area means
  static const float k5[3] = {6.0f / 16, 4.0f / 16, 1.0f / 16}, k3[2] = {0.5f, 0.25f};
  std::vector<float> a(luma, luma + P), b(P), t(size_t(33) * W), w(C), mean(C, 0.0f), var(C, 0.0f), tc(size_t(ch) * cw), m(C, 1.0f), area[3], q[3], near[3], top[3];
  for (int y = 0; y < ch * B; ++y) for (int x = 0; x < cw * B; ++x) mean[size_t(y / B) * cw + x / B] += luma[size_t(y) * W + x] / float(B * B);
  for (int y = 0; y < ch * B / 2; ++y) for (int x = 0; x < cw * B / 2; ++x) var[size_t(2 * y / B) * cw + 2 * x / B] += nv[size_t(y) * hw + x] * 4.0f / float(B * B);
  for (int l = 0; l < 3; ++l) {
    q[l].assign(C, 0.0f); top[l].assign(C, 0.0f); near[l].resize(C); area[l].resize(C);
    TopCutSep(a.data(), b.data(), t.data(), H, W, k5, 2, 1 << l);
    for (int y = 0; y < ch * B; y += 2) for (int x = 0; x < cw * B; x += 2) {
      float e = 0;
      for (int k = 0; k < 4; ++k) { const size_t i = size_t(y + (k >> 1)) * W + x + (k & 1); e += 0.25f * (a[i] - b[i]) * (a[i] - b[i]); }
      e /= n[l] * n[l] * std::max(nv[size_t(y / 2) * hw + x / 2], 1e-20f);
      const size_t i = size_t(y / B) * cw + x / B;
      q[l][i] += e * 4.0f / float(B * B); top[l][i] = std::max(top[l][i], e);
    }
    TopCutSep(q[l].data(), near[l].data(), tc.data(), ch, cw, k3, 1, 1);
    for (size_t i = 0; i < C; ++i) m[i] = std::min({m[i], FlatRamp(near[l][i], c.level * c.near[l], 0.4f), FlatRamp(top[l][i], c.level * 20.0f * c.top[l])});   // may this cell be flat at all
    a.swap(b);
  }
  // means over the area, of the cells that may be flat: an edge does not spoil the wall beside it
  auto wide = [&](std::vector<float>& v) { for (int e = 1; e <= 4; e *= 2) TopCutSep(v.data(), v.data(), tc.data(), ch, cw, k5, 2, e); };
  w = m; wide(w);
  for (int l = 0; l < 3; ++l) {
    for (size_t i = 0; i < C; ++i) area[l][i] = m[i] * q[l][i];
    wide(area[l]);
    for (size_t i = 0; i < C; ++i) area[l][i] /= std::max(w[i], 1e-6f);
  }
  std::vector<float> f(C), s1(C), s2(C);
  finest->resize(C);
  TopCutSep(mean.data(), s1.data(), tc.data(), ch, cw, k3, 1, 1);
  TopCutSep(s1.data(), s2.data(), tc.data(), ch, cw, k5, 2, 1);
  for (size_t i = 0; i < C; ++i) {
    const float r = std::max(area[0][i], 0.25f), d = s1[i] - s2[i], v = r * var[i] / float(B * B), rel = std::sqrt(var[i]) / std::max(mean[i], 1e-6f);
    float o = std::min({m[i], FlatRamp(area[0][i], c.level), FlatRamp(area[1][i] / r, c.wide[0], 0.2f), FlatRamp(area[2][i] / r, c.wide[1], 0.25f), FlatRamp(d * d / std::max(v, 1e-20f), c.shade),
                        std::clamp(w[i] / 0.15f - 1.0f, 0.0f, 1.0f)});
    for (int l = 0; l < 3; ++l) o = std::min({o, FlatRamp(near[l][i] / r, c.near[l], 0.4f), FlatRamp(top[l][i] / r, 20.0f * c.top[l])});
    (*finest)[i] = r;
    f[i] = o * std::clamp(rel / c.visible - 1.0f, 0.0f, 1.0f) * c.strength;
  }
  // a cell counts only as much as its worst neighbour: the edge of texture stays whole
  flat->resize(C);
  for (int y = 0; y < ch; ++y) for (int x = 0; x < cw; ++x) {
    float o = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) o = std::min(o, f[size_t(std::clamp(y + dy, 0, ch - 1)) * cw + std::clamp(x + dx, 0, cw - 1)]);
    (*flat)[size_t(y) * cw + x] = o;
  }
}
// Single spots (stars, ends of thin lines) keep their strength: the map (hh x hw places of 2 x 2 px) goes to 0 within 2 places of one
inline void FlatSpots(const float* luma, const float* nv, int H, int W, int s, const float* n, const FlatCfg& c, const std::vector<float>& finest, int ch, int cw, std::vector<float>* map) {
  const size_t P = size_t(H) * W;
  const int hh = H / 2, hw = W / 2, sw = (W + 1) / 2;
  static const float k5[3] = {6.0f / 16, 4.0f / 16, 1.0f / 16};
  std::vector<float> a(luma, luma + P), b(P), t(size_t(33) * W), keep(size_t(hh) * hw, 1.0f);
  for (int l = 0; l < 3; ++l) {
    TopCutSep(a.data(), b.data(), t.data(), H, W, k5, 2, 1 << l);
    for (int y = 0; y < hh; ++y) for (int x = 0; x < hw; ++x) {
      float e = 0;
      for (int k = 0; k < 4; ++k) { const size_t i = size_t(2 * y + (k >> 1)) * W + 2 * x + (k & 1); e += 0.25f * (a[i] - b[i]) * (a[i] - b[i]); }
      const float r = finest[size_t(std::min(y / (4 * s), ch - 1)) * cw + std::min(x / (4 * s), cw - 1)];
      float& o = keep[size_t(y) * hw + x];
      o = std::min(o, FlatRamp(e / (n[l] * n[l] * std::max(nv[size_t(y) * sw + x], 1e-20f) * r), c.top[l], 0.5f));
    }
    a.swap(b);
  }
  for (int y = 0; y < hh; ++y) for (int x = 0; x < hw; ++x) {
    float& m = (*map)[size_t(y) * sw + x];
    if (!(m > 0)) continue;
    float o = 1.0f;
    for (int d = 0; d < 25; ++d) o = std::min(o, keep[size_t(std::clamp(y + d / 5 - 2, 0, hh - 1)) * hw + std::clamp(x + d % 5 - 2, 0, hw - 1)]);
    m *= o;
  }
}
// the map at a place of a plane where a cell is B wide, bilinear between cell centres
inline float FlatAt(const std::vector<float>& f, int ch, int cw, int B, int y, int x) {
  const float fy = std::clamp((y + 0.5f) / B - 0.5f, 0.0f, float(ch - 1)), fx = std::clamp((x + 0.5f) / B - 0.5f, 0.0f, float(cw - 1));
  const int y0 = int(fy), x0 = int(fx), y1 = std::min(y0 + 1, ch - 1), x1 = std::min(x0 + 1, cw - 1);
  const float ty = fy - y0, tx = fx - x0;
  return (1 - ty) * ((1 - tx) * f[size_t(y0) * cw + x0] + tx * f[size_t(y0) * cw + x1]) + ty * ((1 - tx) * f[size_t(y1) * cw + x0] + tx * f[size_t(y1) * cw + x1]);
}
}  // namespace lkrv2
