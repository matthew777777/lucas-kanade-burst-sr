// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lkrv2 {
namespace fin {
namespace {
// Lost-frame colour cleanup for the learned path (2026-12-08). Where motion rejection left few frames
// (walkers' hair and faces in 33TJ), the noise is up to sqrt(K) x the merge's and the UNet, told one noise
// level per tile, removes the fine colour noise but leaves 8-12 px red / blue blotches. The DCT path had a
// lost-frame chroma pass; the UNet path had none. Here: chroma (R - Y, B - Y) refitted on luma by a guided
// filter (box radius 8 s, double sums), blended in by w = 1 - 1 / ns^2 (ns = the solve's per-pixel noise
// scale = sqrt(0.8 / kept fraction), >= 1): the share of the noise variance that the lost frames added.
// Fully merged areas (ns 1) are unchanged; luma is never changed. LKRL_LOSTC=0 off.
// Streaming (2 r + 1)^2 box mean of Q interleaved planes with clamped edges: push rows top to bottom, pull each output row as
// soon as its last input row is in. Holds 2 r + 2 rows instead of whole planes.
template <int Q>
struct RowBox {
  int H, W, r, in = 0, out = 0;
  double inv;
  std::vector<double> ring, acc;
  RowBox(int h, int w, int rad) : H(h), W(w), r(rad), inv(1.0 / (2 * rad + 1)), ring(size_t(2 * rad + 2) * w * Q), acc(size_t(w) * Q, 0.0) {}
  const double* row(int y) const { return &ring[size_t(y % (2 * r + 2)) * W * Q]; }
  void push(const double* v) {
    double* t = &ring[size_t(in % (2 * r + 2)) * W * Q];
    double a[Q] = {};
    for (int k = -r; k <= r; ++k) for (int q = 0; q < Q; ++q) a[q] += v[std::clamp(k, 0, W - 1) * Q + q];
    for (int x = 0; x < W; ++x) {
      const double* hi = v + std::min(x + r + 1, W - 1) * Q;
      const double* lo = v + std::max(x - r, 0) * Q;
      for (int q = 0; q < Q; ++q) { t[x * Q + q] = a[q] * inv; a[q] += hi[q] - lo[q]; }
    }
    ++in;
  }
  bool ready() const { return out < H && in > std::min(out + r, H - 1); }
  void pull(double* o) {
    const int n = W * Q;
    if (out == 0) {
      for (int k = -r; k <= r; ++k) { const double* t = row(std::clamp(k, 0, H - 1)); for (int x = 0; x < n; ++x) acc[size_t(x)] += t[x]; }
    } else {
      const double* t = row(std::min(out + r, H - 1));
      const double* b = row(std::max(out - 1 - r, 0));
      for (int x = 0; x < n; ++x) acc[size_t(x)] += t[x] - b[x];
    }
    for (int x = 0; x < n; ++x) o[x] = acc[size_t(x)] * inv;
    ++out;
  }
};

// 2026-12-16: one streaming pass over rows (was ~25 whole planes of doubles, 80 MB and ~245 ms per 640 px tile on lapis).
// Same arithmetic in the same order, bit-identical output.
void LostFrameChroma(std::vector<float>& z, const std::vector<float>& ns, int H, int W, int s, float na, float nb, int K) {
  const size_t n = size_t(H) * W;
  if (z.size() != 3 * n || ns.size() != n) return;
  if (std::getenv("LKRL_LOSTC_LOG")) {
    std::vector<float> v(ns); std::sort(v.begin(), v.end());
    std::fprintf(stderr, "lostc ns p50 %.2f p90 %.2f p99 %.2f max %.2f\n", v[n / 2], v[n * 9 / 10], v[n * 99 / 100], v.back());
  }
  static const double kc = std::getenv("LKRL_LOSTC_K") ? std::atof(std::getenv("LKRL_LOSTC_K")) : 1.0;
  static const double kg = std::getenv("LKRL_LOSTC_G") ? std::atof(std::getenv("LKRL_LOSTC_G")) : 1.0;
  const int r = 8 * std::max(s, 1);
  float* R = z.data(); float* G = R + n; float* B = G + n;
  auto yuv = [&](size_t i, double& Y, double& U, double& V) { Y = 0.25 * R[i] + 0.5 * G[i] + 0.25 * B[i]; U = R[i] - Y; V = B[i] - Y; };
  RowBox<6> b1(H, W, r);   // Y U V YY UY VY
  RowBox<4> b2(H, W, r);   // aU bU aV bV: local linear model colour = a Y + b
  RowBox<2> b3(H, W, r);   // squared residuals of that model
  const int hold = 2 * r + 2;   // rows between a stage-1 / stage-2 output and its last use (stage 2 + 3 delay = 2 r)
  std::vector<double> v6(size_t(W) * 6), m6(size_t(W) * 6), v4(size_t(W) * 4), v2(size_t(W) * 2), e2(size_t(W) * 2);
  std::vector<double> mean(size_t(hold) * W * 2), fit(size_t(hold) * W * 4);
  for (int yi = 0; yi < H; ++yi) {
    for (int x = 0; x < W; ++x) {
      double Y, U, V; yuv(size_t(yi) * W + x, Y, U, V);
      double* o = &v6[size_t(x) * 6];
      o[0] = Y; o[1] = U; o[2] = V; o[3] = Y * Y; o[4] = U * Y; o[5] = V * Y;
    }
    b1.push(v6.data());
    while (b1.ready()) {
      double* mk = &mean[size_t(b1.out % hold) * W * 2];
      b1.pull(m6.data());
      for (int x = 0; x < W; ++x) {
        const double* m = &m6[size_t(x) * 6];
        const double vy = std::max(m[3] - m[0] * m[0], 0.0);
        const double eps = std::max(double(na) * std::max(m[0], 0.0) + double(nb), 1e-12);   // single-frame luma noise
        double* o = &v4[size_t(x) * 4];
        o[0] = (m[4] - m[0] * m[1]) / (vy + eps); o[1] = m[1] - o[0] * m[0];
        o[2] = (m[5] - m[0] * m[2]) / (vy + eps); o[3] = m[2] - o[2] * m[0];
        mk[x * 2] = m[0]; mk[x * 2 + 1] = m[3];
      }
      b2.push(v4.data());
      while (b2.ready()) {
        const size_t y2 = size_t(b2.out);
        double* f = &fit[(y2 % hold) * W * 4];
        b2.pull(f);
        // Wiener on the part the refit removes (d = C - fit): signal energy = local d^2 minus the expected merged
        // noise there, (a Y + b) ns^2 / (0.8 K) (ns^2 = 0.8 / kept fraction). Colour variation at noise level goes,
        // real colour texture well above it stays. Dark / lost areas get the most; clean merged daylight ~nothing.
        for (int x = 0; x < W; ++x) {
          double Y, U, V; yuv(y2 * W + x, Y, U, V);
          const double* a = f + x * 4;
          const double du = U - (a[0] * Y + a[1]), dv = V - (a[2] * Y + a[3]);
          v2[size_t(x) * 2] = du * du; v2[size_t(x) * 2 + 1] = dv * dv;
        }
        b3.push(v2.data());
        while (b3.ready()) {
          const size_t y3 = size_t(b3.out);
          b3.pull(e2.data());
          const double* mk3 = &mean[(y3 % hold) * W * 2];
          const double* f3 = &fit[(y3 % hold) * W * 4];
          for (int x = 0; x < W; ++x) {
            const size_t i = y3 * W + x;
            double Y, U, V; yuv(i, Y, U, V);
            const double mY = mk3[x * 2], mYY = mk3[x * 2 + 1];
            const double* a = f3 + x * 4;
            const double q = std::max(double(ns[i]), 1.0);
            const double nv = kc * std::max(double(na) * std::max(mY, 0.0) + double(nb), 0.0) * q * q / (0.8 * std::max(K, 1));
            const double su = std::max(e2[size_t(x) * 2] - nv, 0.0), sv = std::max(e2[size_t(x) * 2 + 1] - nv, 0.0);
            // Edge guard: next to real luma structure (plate letters, grille: local luma variance far above one
            // frame's noise) the local linear colour model breaks (3 colours in a window -> invented cyan / green
            // fringes); keep the original colour there. Blotchy dark hair / skin is flat in luma and is not guarded.
            const double vy = std::max(mYY - mY * mY, 0.0);
            const double e1 = std::max(double(na) * std::max(mY, 0.0) + double(nb), 1e-12);
            const double ke = vy / (vy + kg * e1);
            const double ku = std::max(su / (su + nv + 1e-20), ke), kv = std::max(sv / (sv + nv + 1e-20), ke);   // kept share of d
            const double fu = a[0] * Y + a[1], fv = a[2] * Y + a[3];
            const double u = fu + ku * (U - fu), v = fv + kv * (V - fv);
            const double r2 = Y + u, b2v = Y + v, g2 = 2.0 * (Y - 0.25 * r2 - 0.25 * b2v);
            R[i] = float(r2); G[i] = float(g2); B[i] = float(b2v);
          }
        }
      }
    }
  }
}
}  // namespace

void LostChroma(FinishState& f) {
  static const bool lostc = !(std::getenv("LKRL_LOSTC") && std::getenv("LKRL_LOSTC")[0] == '0');
  const SolveParams& prm = *f.a.prm;
  if (lostc && !f.noise.empty())
    LostFrameChroma(*f.z, f.noise, f.H, f.W, prm.s, prm.noise_a, prm.noise_b, f.a.K);
}
}  // namespace fin
}  // namespace lkrv2
