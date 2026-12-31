// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "lkrl_bracket.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>

#include "lkrl_host.h"
#include "lkrl_mhc.h"
#include "lkrl_pack.h"

namespace lkrl {
namespace {
double Now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
float Smooth(float lo, float hi, float v) { const float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f); return t * t * (3 - 2 * t); }
float Env(const char* n, float d) { const char* v = std::getenv(n); return v ? float(std::atof(v)) : d; }

template <class F>
void Jobs(int n, int threads, F fn) {
  std::atomic<int> next{0};
  auto run = [&] { for (int i; (i = next.fetch_add(1)) < n;) fn(i); };
  std::vector<std::thread> t;
  for (int i = 1; i < std::min(threads, n); ++i) t.emplace_back(run);
  run();
  for (auto& x : t) x.join();
}

// The sensor on its RGGB grid: (0, 0) = the first red sample
struct Sensor {
  const HighlightFill& f;
  int ox = 0, oy = 0, w = 0, h = 0;
  explicit Sensor(const HighlightFill& q) : f(q) {
    for (int k = 0; k < 4; ++k) if (q.cfa[k] == 0) { ox = k & 1; oy = k >> 1; }
    w = (q.W - ox) & ~1; h = (q.H - oy) & ~1;
  }
  // n samples from (x, y), black 0 and clip 1; outside: mirrored on the same colour
  void Row(const RawFrame& r, int x, int y, int n, float* out, std::vector<uint16_t>& tmp) const {
    if (y < 0) y = -y; if (y >= h) y = 2 * (h - 1) - y;
    const int sy = y + oy, a = std::clamp(x, 0, w - 1), b = std::clamp(x + n - 1, 0, w - 1), m = b - a + 1;
    const uint16_t* s;
    if (r.packed_bits > 0) {
      tmp.resize(size_t(m));
      UnpackRow(reinterpret_cast<const uint8_t*>(r.data) + size_t(sy) * PackedRowBytes(r.row_stride_px, r.packed_bits), a + ox, m, r.packed_bits, tmp.data());
      s = tmp.data();
    } else s = r.data + size_t(sy) * r.row_stride_px + a + ox;
    float bl[2], g[2];
    for (int i = 0; i < 2; ++i) { bl[i] = f.black[((sy & 1) << 1) | ((a + ox + i) & 1)]; g[i] = 1.0f / ((f.white - bl[i]) * f.clip); }
    float* o = out + (a - x);
    for (int i = 0; i < m; ++i) o[i] = (float(s[i]) - bl[i & 1]) * g[i & 1];
    for (int i = x; i < a; ++i) out[i - x] = out[std::min(-i, n - 1 + x) - x];
    for (int i = b + 1; i < x + n; ++i) out[i - x] = out[std::max(2 * (w - 1) - i, x) - x];
  }
};

// 2 x 2 cells of a frame: mean green, and the brightest of the four samples
struct Cells {
  int w = 0, h = 0;
  std::vector<float> g;
  std::vector<uint16_t> top;   // 20000 = clip
  std::vector<uint16_t> r, b;  // Half(): 0.2 up, so noise below black stays
  static uint16_t Pack(float v) { return uint16_t(std::clamp((v + 0.2f) * 16000.0f + 0.5f, 0.0f, 65535.0f)); }
  static float Half(uint16_t v) { return v / 16000.0f - 0.2f; }
  Cells(const Sensor& s, const RawFrame& frame, int threads) : w(s.w / 2), h(s.h / 2), g(size_t(w) * h), top(size_t(w) * h), r(g.size()), b(g.size()) {
    const int band = 64;
    Jobs((h + band - 1) / band, threads, [&](int j) {
      std::vector<float> a(size_t(s.w)), c(size_t(s.w));
      std::vector<uint16_t> t;
      for (int y = j * band; y < std::min(h, (j + 1) * band); ++y) {
        s.Row(frame, 0, 2 * y, s.w, a.data(), t); s.Row(frame, 0, 2 * y + 1, s.w, c.data(), t);
        float* o = &g[size_t(y) * w]; uint16_t* m = &top[size_t(y) * w];
        for (int x = 0; x < w; ++x) {
          o[x] = 0.5f * (std::min(a[2 * x + 1], 1.0f) + std::min(c[2 * x], 1.0f));
          r[size_t(y) * w + x] = Pack(a[2 * x]); b[size_t(y) * w + x] = Pack(c[2 * x + 1]);
          m[x] = uint16_t(std::clamp(std::max(std::max(a[2 * x], a[2 * x + 1]), std::max(c[2 * x], c[2 * x + 1])) * 20000.0f, 0.0f, 65535.0f));
        }
      }
    });
  }
};

float At(const std::vector<float>& v, int w, int h, float x, float y) {   // bilinear, clamped
  x = std::clamp(x, 0.0f, float(w - 1)); y = std::clamp(y, 0.0f, float(h - 1));
  const int i = std::min(int(x), w - 2), j = std::min(int(y), h - 2);
  const float a = x - i, b = y - j, *p = &v[size_t(j) * w + i];
  return (p[0] * (1 - a) + p[1] * a) * (1 - b) + (p[w] * (1 - a) + p[w + 1] * a) * b;
}

// Position in the shorter frame of a position in the longer one, RGGB grid px
struct Motion {
  static constexpr int kBlock = 64;
  float m[6] = {1, 0, 0, 0, 1, 0};
  int nx = 0, ny = 0;
  std::vector<float> d;   // px, per block of the reference
  void operator()(float x, float y, float* u, float* v) const {
    *u = m[0] * x + m[1] * y + m[2]; *v = m[3] * x + m[4] * y + m[5];
    if (d.empty()) return;
    const float fx = std::clamp((x + 0.5f) / kBlock - 0.5f, 0.0f, float(nx - 1)), fy = std::clamp((y + 0.5f) / kBlock - 0.5f, 0.0f, float(ny - 1));
    const int i = int(fx), j = int(fy), i1 = std::min(i + 1, nx - 1), j1 = std::min(j + 1, ny - 1);
    const float a = fx - i, b = fy - j;
    for (int q = 0; q < 2; ++q) {
      auto e = [&](int X, int Y) { return d[2 * (size_t(Y) * nx + X) + q]; };
      (q ? *v : *u) += (e(i, j) * (1 - a) + e(i1, j) * a) * (1 - b) + (e(i, j1) * (1 - a) + e(i1, j1) * a) * b;
    }
  }
};

// Both frames cut at the longer one's clip: a lamp then has the same outline in both, however bright it is.
constexpr float kCut = 0.9f;

// A frame 6 EV down at night is noise with a few lamps in it, and a fit over the whole frame follows the noise. The lamps alone are
// looked for within 96 px, and the fit starts again from there; what fits the lamps best stays. a, b: both frames, one value per 4 x 4 px.
template <class F>
void AlignLamps(F fit_from, const std::vector<float>& a, const std::vector<float>& b, int w, int h, float ratio, float na, float nb, int threads, Motion* out) {
  constexpr int R = 24;
  std::vector<uint8_t> lit(a.size(), 0);
  for (int y = R + 4; y < h - R - 4; ++y) for (int x = R + 4; x < w - R - 4; ++x) {
    const float v = a[size_t(y) * w + x];
    if (v < 0.1f || v < 5 * std::sqrt((na * v * ratio + nb * ratio * ratio) / 8)) continue;
    for (int e = -3; e <= 3; ++e) for (int g = -3; g <= 3; ++g) lit[size_t(y + e) * w + x + g] = 1;
  }
  std::vector<int> at;
  for (size_t i = 0; i < lit.size(); ++i) if (lit[i]) at.push_back(int(i));
  if (at.size() < 40) return;
  const size_t step = at.size() / 12000 + 1;
  auto cost = [&](auto to) {   // to: 4 px grid -> 4 px grid
    double c = 0;
    for (size_t i = 0; i < at.size(); i += step) { float u, v; to(float(at[i] % w), float(at[i] / w), &u, &v); c += std::fabs(a[size_t(at[i])] - At(b, w, h, u, v)); }
    return c;
  };
  auto shifted = [&](float dx, float dy) { return cost([&](float x, float y, float* u, float* v) { *u = x + dx; *v = y + dy; }); };
  std::vector<double> all(size_t(2 * R + 1) * (2 * R + 1), 0.0);
  Jobs(int(all.size()), threads, [&](int j) {
    const int d = (j / (2 * R + 1) - R) * w + j % (2 * R + 1) - R;
    for (size_t i = 0; i < at.size(); i += step) all[size_t(j)] += std::fabs(a[size_t(at[i])] - b[size_t(at[i] + d)]);
  });
  const int j = int(std::min_element(all.begin(), all.end()) - all.begin());
  float dx = float(j % (2 * R + 1) - R), dy = float(j / (2 * R + 1) - R);
  double best = all[size_t(j)];
  for (float s = 0.5f; s > 0.1f; s /= 2)
    for (int k = 0; k < 4; ++k) {
      const float x = dx + (k == 0 ? s : k == 1 ? -s : 0), y = dy + (k == 2 ? s : k == 3 ? -s : 0);
      const double c = shifted(x, y);
      if (c < best) { best = c; dx = x; dy = y; }
    }
  auto lamps = [&](const Motion& m) { return cost([&](float x, float y, float* u, float* v) { m(4 * x + 1.5f, 4 * y + 1.5f, u, v); *u = (*u - 1.5f) / 4; *v = (*v - 1.5f) / 4; }); };
  const double before = lamps(*out);
  Motion moved = *out, again = *out;
  const float m[6] = {1, 0, 4 * dx, 0, 1, 4 * dy};
  std::copy(m, m + 6, moved.m);
  const bool ok = fit_from(int(std::lround(dx)), int(std::lround(dy)), &again);
  const double after = ok ? lamps(again) : 1e30;
  static const bool say = Env("LKRL_BR_SAY", 0) != 0;
  if (say) std::fprintf(stderr, "lamps: %zu cells, fit %.1f, shift %.1f %.1f px %.1f, fit from there %.1f\n", at.size(), before, 4 * dx, 4 * dy, best, after);
  if (after < 0.97 * before && after <= best) *out = again;
  else if (best < 0.9 * before) *out = moved;   // no rotation in it, so it has to be clearly better
}

void AlignWhole(const Cells& longer, const Cells& shorter, float ratio, float na, float nb, int threads, Motion* out) {
  const int w = longer.w / 2, h = longer.h / 2;
  std::vector<float> a(size_t(w) * h), b(a.size());
  Jobs((h + 63) / 64, threads, [&](int j) {
    for (int y = j * 64; y < std::min(h, (j + 1) * 64); ++y)
      for (int x = 0; x < w; ++x) {
        float p = 0, q = 0;
        for (int k = 0; k < 4; ++k) {
          const size_t i = size_t(2 * y + (k >> 1)) * longer.w + 2 * x + (k & 1);
          p += std::min(longer.g[i], kCut); q += std::min(shorter.g[i] * ratio, kCut);
        }
        a[size_t(y) * w + x] = 0.25f * p; b[size_t(y) * w + x] = 0.25f * q;
      }
  });
  const auto prepared = LkPrepare(a.data(), h, w, 5);
  std::vector<float> c(b.size());
  auto fit_from = [&](int dx, int dy, Motion* to) {   // dx, dy: 4 px steps the shorter frame is moved by first
    const float* q = b.data();
    if (dx || dy) {
      for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) c[size_t(y) * w + x] = b[size_t(std::clamp(y + dy, 0, h - 1)) * w + std::clamp(x + dx, 0, w - 1)];
      q = c.data();
    }
    const std::array<double, 6> p = LkAffine(prepared, q, 16);   // long = P short
    const double det = p[0] * p[4] - p[1] * p[3];
    if (!(std::fabs(det - 1) < 0.1)) return false;
    const double i0 = p[4] / det, i1 = -p[1] / det, i3 = -p[3] / det, i4 = p[0] / det;
    const double tx = -(i0 * p[2] + i1 * p[5]), ty = -(i3 * p[2] + i4 * p[5]), half = 0.5;   // LK position = (px + 0.5) / 4
    const double v[6] = {i0, i1, 4 * (tx + dx) + (i0 + i1 - 1) * half, i3, i4, 4 * (ty + dy) + (i3 + i4 - 1) * half};
    if (!std::all_of(v, v + 6, [](double k) { return std::isfinite(k); })) return false;
    for (int k = 0; k < 6; ++k) to->m[k] = float(v[k]);
    return true;
  };
  fit_from(0, 0, out);
  AlignLamps(fit_from, a, b, w, h, ratio, na, nb, threads, out);
}

// Someone who walks while the burst runs moves near things more than far ones, and no single movement fits. Parts of about 380 px look for
// themselves within 96 px, brightness matched at each place (LED light changes it in bands). Only where sure parts are clearly off the
// common movement do the blocks start from there; else nothing changes. Returns the shift per block, px.
std::vector<float> MeasureParts(const Cells& longer, const Motion* to, const Cells& shorter, const Motion& mo, float ratio, float na, float nb, const std::vector<uint8_t>& need, int threads) {
  constexpr int R = 12, HALF = 24, STEP = 24;   // 8 px units
  const int W = longer.w / 4, H = longer.h / 4;
  auto shrink = [&](const Cells& c, std::vector<float>& o) {
    o.resize(size_t(W) * H);
    Jobs((H + 31) / 32, threads, [&](int j) {
      for (int y = j * 32; y < std::min(H, (j + 1) * 32); ++y) for (int x = 0; x < W; ++x) {
        float v = 0;
        for (int e = 0; e < 4; ++e) for (int g = 0; g < 4; ++g) v += c.g[size_t(4 * y + e) * c.w + 4 * x + g];
        o[size_t(y) * W + x] = v / 16;
      }
    });
  };
  std::vector<float> a, b;
  shrink(longer, a); shrink(shorter, b);
  // Square roots: dark parts have a say, noise is even
  const float floor_ = 3 * std::sqrt(nb * ratio * ratio / 32);
  auto root = [&](float v) { return std::sqrt(std::max(v, 0.0f) + floor_ + 1e-4f); };
  const int nx = std::max(1, (W - 2 * HALF) / STEP + 1), ny = std::max(1, (H - 2 * HALF) / STEP + 1);
  struct Hit { float dx = 0, dy = 0, n = 0; };
  std::vector<Hit> hit(size_t(nx) * ny);
  Jobs(nx * ny, threads, [&](int j) {
    const int cx = HALF + j % nx * STEP, cy = HALF + j / nx * STEP;
    bool wanted = false;   // only around something bright
    for (int y = (cy - HALF) / 8 - 2; y <= (cy + HALF) / 8 + 2; ++y) for (int x = (cx - HALF) / 8 - 2; x <= (cx + HALF) / 8 + 2; ++x)
      wanted |= x >= 0 && y >= 0 && x < mo.nx && y < mo.ny && need[size_t(y) * mo.nx + x];
    if (!wanted) return;
    // cx, cy: on the reference; both frames are read where the common movement puts them
    float u0 = cx * 8.0f, v0 = cy * 8.0f, u1, v1;
    if (to) (*to)(u0, v0, &u0, &v0);
    mo(cx * 8.0f, cy * 8.0f, &u1, &v1);
    const int ax = int(std::lround(u0 / 8)), ay = int(std::lround(v0 / 8)), bx = int(std::lround(u1 / 8)), by = int(std::lround(v1 / 8));
    if (ax < HALF || ay < HALF || ax > W - HALF || ay > H - HALF) return;
    std::vector<float> p; std::vector<int> at;
    double sum = 0;
    for (int y = -HALF; y < HALF; ++y) for (int x = -HALF + (y & 1); x < HALF; x += 2) {
      const float v = a[size_t(ay + y) * W + ax + x];
      if (v > 0.7f) continue;   // blown in the longer one: nothing to compare
      p.push_back(root(v)); at.push_back(y * 4096 + x); sum += std::max(v, 0.0f);
    }
    if (p.size() < 300) return;
    if (sum / p.size() < 4 * std::sqrt((na * sum / p.size() * ratio + nb * ratio * ratio) / 32)) return;   // only noise in the shorter one
    std::vector<float> e(size_t(2 * R + 1) * (2 * R + 1), -1.0f);
    std::vector<float> all;
    for (int k = 0; k < int(e.size()); ++k) {
      const int X = bx + k % (2 * R + 1) - R, Y = by + k / (2 * R + 1) - R;
      if (X < HALF || Y < HALF || X > W - HALF || Y > H - HALF) continue;
      double sb = 1e-6;
      auto q = [&](size_t i) { const int y = (at[i] + 2048) >> 12, x = at[i] - y * 4096; return b[size_t(Y + y) * W + X + x] * ratio; };
      for (size_t i = 0; i < p.size(); ++i) sb += std::max(q(i), 0.0f);
      const float g = float(std::clamp(sum / sb, 0.3, 3.0));
      double c = 0;
      for (size_t i = 0; i < p.size(); ++i) c += std::fabs(p[i] - root(g * q(i)));
      e[size_t(k)] = float(c); all.push_back(float(c));
    }
    if (all.size() < 100) return;
    int k = -1;
    for (int i = 0; i < int(e.size()); ++i) if (e[size_t(i)] >= 0 && (k < 0 || e[size_t(i)] < e[size_t(k)])) k = i;
    const int kx = k % (2 * R + 1), ky = k / (2 * R + 1);
    if (kx == 0 || ky == 0 || kx == 2 * R || ky == 2 * R) return;
    std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
    const float m = e[size_t(k)], mid = all[all.size() / 2], l = e[size_t(k - 1)], n = e[size_t(k + 1)], t = e[size_t(k - 2 * R - 1)], d = e[size_t(k + 2 * R + 1)];
    if (l < 0 || n < 0 || t < 0 || d < 0) return;
    // Sure = clearly better than elsewhere, and in both directions: along a tube every place fits
    const float sure = Smooth(0.25f, 0.5f, 1 - m / std::max(mid, 1e-6f)) * Smooth(0.02f, 0.08f, std::min(std::min(l, n), std::min(t, d)) / std::max(m, 1e-6f) - 1);
    auto top = [m](float p_, float q_) { const float z = p_ + q_ - 2 * m; return z > 0 ? std::clamp(0.5f * (p_ - q_) / z, -0.5f, 0.5f) : 0.0f; };
    hit[size_t(j)] = {8 * (kx - R + top(l, n)) + 8 * bx - u1 - (8 * ax - u0), 8 * (ky - R + top(t, d)) + 8 * by - v1 - (8 * ay - v0), sure};
  });
  static const bool say = Env("LKRL_BR_SAY", 0) != 0;
  if (say) for (int j = 0; j < ny; ++j) { for (int i = 0; i < nx; ++i) { const Hit& t = hit[size_t(j) * nx + i]; std::fprintf(stderr, "%4.0f,%4.0f(%.1f)", t.dx, t.dy, t.n); } std::fprintf(stderr, "\n"); }
  // A part that none of its neighbours agrees with is a mistake
  std::vector<Hit> good = hit;
  float off = 0;
  for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
    Hit& t = good[size_t(y) * nx + x];
    float agree = 0;
    for (int e = -1; e <= 1; ++e) for (int g = -1; g <= 1; ++g) {
      if ((!e && !g) || y + e < 0 || x + g < 0 || y + e >= ny || x + g >= nx) continue;
      const Hit& o = hit[size_t(y + e) * nx + x + g];
      agree += o.n * (std::hypot(o.dx - t.dx, o.dy - t.dy) < 14 ? 1.0f : 0.0f);
    }
    t.n *= Smooth(0.8f, 1.8f, agree);
    if (t.n > 0.5f && std::hypot(t.dx, t.dy) > 8) off += 1;
  }
  // All sure parts together: the whole frame may be a few px off
  float all_x = 0, all_y = 0;
  {
    std::vector<std::pair<float, float>> xs, ys;
    float n = 0;
    for (const Hit& t : good) if (t.n > 0.3f) { xs.push_back({t.dx, t.n}); ys.push_back({t.dy, t.n}); n += t.n; }
    auto middle = [n](std::vector<std::pair<float, float>>& v) { std::sort(v.begin(), v.end()); float c = 0; for (const auto& q : v) if ((c += q.second) >= n / 2) return q.first; return 0.0f; };
    if (n >= 6) { all_x = middle(xs); all_y = middle(ys); }
    if (std::hypot(all_x, all_y) < 1.5f) all_x = all_y = 0;
    if (say) std::fprintf(stderr, "parts: %.0f sure, middle %.1f %.1f, %.0f off\n", n, all_x, all_y, off);
  }
  std::vector<float> d;
  if (off < 3 && all_x == 0 && all_y == 0) return d;
  d.assign(size_t(mo.nx) * mo.ny * 2, 0.0f);
  if (off < 3) { for (size_t i = 0; i < d.size(); i += 2) { d[i] = all_x; d[i + 1] = all_y; } return d; }
  for (int y = 0; y < mo.ny; ++y) for (int x = 0; x < mo.nx; ++x) {
    const float X = ((x + 0.5f) * 8 - HALF) / STEP, Y = ((y + 0.5f) * 8 - HALF) / STEP;
    float n = 0.02f, sx = n * all_x, sy = n * all_y;   // 0.02: with nothing near, the common movement
    for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
      const Hit& t = good[size_t(j) * nx + i];
      if (t.n <= 0) continue;
      const float r2 = (i - X) * (i - X) + (j - Y) * (j - Y), k = t.n * std::exp(-r2 / 0.9f) + 0.02f * t.n * std::exp(-r2 / 8);
      sx += k * t.dx; sy += k * t.dy; n += k;
    }
    d[2 * (size_t(y) * mo.nx + x)] = sx / n; d[2 * (size_t(y) * mo.nx + x) + 1] = sy / n;
  }
  return d;
}

// to: reference -> longer frame (null = the longer frame is the reference)
void AlignBlocks(const Cells& longer, const Motion* to, const Cells& shorter, float ratio, const std::vector<uint8_t>& need, int threads, Motion* mo) {
  const int nx = mo->nx, ny = mo->ny, R = 24, S = 2 * R;
  std::vector<float> d(size_t(nx) * ny * 2, 0.0f);
  const Motion base = *mo;   // may already hold a shift per block
  Jobs(nx * ny, threads, [&](int j) {
    if (!need[size_t(j)]) return;
    const float cx = (j % nx + 0.5f) * 64 - 0.5f, cy = (j / nx + 0.5f) * 64 - 0.5f;
    std::vector<float> a(size_t(S + 2) * (S + 2)), pu(a.size()), pv(a.size());
    for (int y = 0; y < S + 2; ++y)
      for (int x = 0; x < S + 2; ++x) {
        const size_t i = size_t(y) * (S + 2) + x;
        const float X = cx + (x - R - 0.5f) * 2, Y = cy + (y - R - 0.5f) * 2;   // reference px
        float u = X, v = Y;
        if (to) (*to)(X, Y, &u, &v);
        a[i] = std::min(At(longer.g, longer.w, longer.h, (u - 0.5f) / 2, (v - 0.5f) / 2), kCut);
        base(X, Y, &pu[i], &pv[i]);
      }
    float dx = 0, dy = 0, best = 1e30f, bx = 0, by = 0;
    for (int it = 0; it < 10; ++it) {
      double hxx = 0, hxy = 0, hyy = 0, gx = 0, gy = 0, e2 = 0;
      for (int y = 1; y <= S; ++y)
        for (int x = 1; x <= S; ++x) {
          const size_t i = size_t(y) * (S + 2) + x;
          const float b = std::min(At(shorter.g, shorter.w, shorter.h, (pu[i] + dx - 0.5f) / 2, (pv[i] + dy - 0.5f) / 2) * ratio, kCut);
          const float X = 0.25f * (a[i + 1] - a[i - 1]), Y = 0.25f * (a[i + S + 2] - a[i - S - 2]), e = a[i] - b;   // per px
          hxx += X * X; hxy += X * Y; hyy += Y * Y; gx += X * e; gy += Y * e; e2 += e * e;
        }
      const float cost = float(e2);
      if (cost < best) { best = cost; bx = dx; by = dy; } else if (it > 3) break;
      // the camera's own movement is the first guess: 1 px of doubt about it, against what the area's residual allows
      const double l = e2 / (S * S);
      hxx += l; hyy += l; gx -= l * dx; gy -= l * dy;
      const double det = hxx * hyy - hxy * hxy;
      if (!(det > 1e-12)) break;
      const float sx = float((hyy * gx - hxy * gy) / det), sy = float((hxx * gy - hxy * gx) / det);
      dx = std::clamp(dx + sx, -12.0f, 12.0f); dy = std::clamp(dy + sy, -12.0f, 12.0f);
      if (sx * sx + sy * sy < 1e-4f) { bx = dx; by = dy; break; }
    }
    d[2 * size_t(j)] = bx + (base.d.empty() ? 0.0f : base.d[2 * size_t(j)]); d[2 * size_t(j) + 1] = by + (base.d.empty() ? 0.0f : base.d[2 * size_t(j) + 1]);
  });
  mo->d.swap(d);
}

// A lamp on mains flickers: two frames of it differ by more than their exposures. Where both see the same place well their ratio is
// measured (16 px), and it runs on smoothly into the part where the longer one is blown. Without this the hand-over is a ring.
struct Gain {
  static constexpr int kStep = 16;
  int w = 0, h = 0;
  std::vector<float> v;   // log2, on top of the exposure ratio
  float at(float x, float y) const { return At(v, w, h, (x + 0.5f) / kStep - 0.5f, (y + 0.5f) / kStep - 0.5f); }
  float operator()(float x, float y) const { return v.empty() ? 1.0f : std::exp2(At(v, w, h, (x + 0.5f) / kStep - 0.5f, (y + 0.5f) / kStep - 0.5f)); }
};
Gain MeasureGain(const Cells& longer, const Motion* to, const Cells& shorter, const Motion& mo, float ratio, const std::vector<uint8_t>& need, int threads, Gain* red, Gain* blue) {
  Gain g;
  g.w = mo.nx * 4; g.h = mo.ny * 4;
  *red = *blue = g;
  struct Level { int w, h; std::vector<float> v, n; };
  const Level none{g.w, g.h, std::vector<float>(size_t(g.w) * g.h, 0.0f), std::vector<float>(size_t(g.w) * g.h, 0.0f)};
  Level first[3] = {none, none, none};   // green, then red and blue against green: the sky beside a flickering lamp does not flicker
  Jobs(g.h, threads, [&](int j) {
    for (int i = 0; i < g.w; ++i) {
      if (!need[size_t(j / 4) * mo.nx + i / 4]) continue;
      double a = 0, b = 0, ar = 0, br = 0, ab = 0, bb = 0;
      int n = 0;
      for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
        const float X = i * 16 + 2 * x + 0.5f, Y = j * 16 + 2 * y + 0.5f;
        float u = X, v = Y, q, t;
        if (to) (*to)(X, Y, &u, &v);
        const int cx = int(std::lround((u - 0.5f) / 2)), cy = int(std::lround((v - 0.5f) / 2));
        if (cx < 0 || cy < 0 || cx >= longer.w || cy >= longer.h) continue;
        const size_t c = size_t(cy) * longer.w + cx;
        if (longer.top[c] > 17500 || longer.g[c] < 0.2f) continue;
        mo(X, Y, &q, &t);
        a += longer.g[c]; b += At(shorter.g, shorter.w, shorter.h, (q - 0.5f) / 2, (t - 0.5f) / 2) * ratio; ++n;
        const size_t e = size_t(std::clamp(int(std::lround((t - 0.5f) / 2)), 0, shorter.h - 1)) * shorter.w + std::clamp(int(std::lround((q - 0.5f) / 2)), 0, shorter.w - 1);
        ar += Cells::Half(longer.r[c]); br += Cells::Half(shorter.r[e]) * ratio; ab += Cells::Half(longer.b[c]); bb += Cells::Half(shorter.b[e]) * ratio;
      }
      if (n < 4 || !(b > 0.05 * a)) continue;
      const size_t k = size_t(j) * g.w + i;
      const float green = float(std::log2(a / b));
      first[0].v[k] = std::clamp(green, -3.0f, 3.0f); first[0].n[k] = float(n);
      if (n >= 16 && br > 0.02 * n && bb > 0.02 * n && ar > 0 && ab > 0) {
        first[1].v[k] = std::clamp(float(std::log2(ar / br)) - green, -0.5f, 0.5f); first[2].v[k] = std::clamp(float(std::log2(ab / bb)) - green, -0.5f, 0.5f);
        first[1].n[k] = first[2].n[k] = float(n);
      }
    }
  });
  auto spread = [](Level& l0) {
  std::vector<Level> p;
  p.push_back(std::move(l0));
  while (std::max(p.back().w, p.back().h) > 2) {
    const Level& f = p.back();
    Level c{(f.w + 1) / 2, (f.h + 1) / 2, {}, {}};
    c.v.assign(size_t(c.w) * c.h, 0.0f); c.n = c.v;
    for (int y = 0; y < f.h; ++y) for (int x = 0; x < f.w; ++x) {
      const size_t i = size_t(y) * f.w + x, o = size_t(y / 2) * c.w + x / 2;
      c.v[o] += f.v[i] * f.n[i]; c.n[o] += f.n[i];
    }
    for (size_t i = 0; i < c.v.size(); ++i) if (c.n[i] > 0) c.v[i] /= c.n[i];
    p.push_back(std::move(c));
  }
  for (size_t l = p.size() - 1; l-- > 0;) {   // from coarse to fine: few or no cells here -> the wider neighbourhood
    Level &f = p[l], &c = p[l + 1];
    if (c.w < 2 || c.h < 2) continue;
    for (int y = 0; y < f.h; ++y) for (int x = 0; x < f.w; ++x) {
      const size_t i = size_t(y) * f.w + x;
      const float up = At(c.v, c.w, c.h, (x + 0.5f) / 2 - 0.5f, (y + 0.5f) / 2 - 0.5f), n = f.n[i];
      f.v[i] = (f.v[i] * n + up * 32) / (n + 32);
    }
  }
  return std::move(p[0].v);
  };
  g.v = spread(first[0]); red->v = spread(first[1]); blue->v = spread(first[2]);
  return g;
}

// Colour of the bright things around each place, from cells of the shortest frame that lost nothing: log2 of red and blue against green, on
// that frame's own grid. A channel lost there comes back in the colour of its surroundings: a neutral guess is yellow-green on a warm lamp.
struct Tint {
  Gain r, b;
  // p: three sensor values, lost: how far each is lost. t: the value each would have; never more than neutral light would give.
  void operator()(const float* p, const float* lost, const std::array<float, 3>& wb, float x, float y, float* t) const {
    const float d[3] = {std::exp2(r.at(x, y)), 1, std::exp2(b.at(x, y))};
    const float white = std::max({p[0] * wb[0], p[1] * wb[1], p[2] * wb[2]}), level = std::max({p[0] / d[0], p[1], p[2] / d[2]});
    const float all = std::min({lost[0], lost[1], lost[2]});   // nothing left to go by: white
    for (int c = 0; c < 3; ++c) { const float n = white / wb[size_t(c)], v = std::min(level * d[c], n); t[c] = std::max(v + all * (n - v), p[c]); }
  }
};
Tint MeasureTint(const Sensor& sensor, const RawFrame& frame, int threads) {
  Tint t;
  const int w = (sensor.w + 15) / 16, h = (sensor.h + 15) / 16;
  t.r.w = t.b.w = w; t.r.h = t.b.h = h;
  struct Level { int w, h; std::vector<float> r, b, n; };
  auto level = [](int W, int H) { const size_t N = size_t(W) * H; return Level{W, H, std::vector<float>(N, 0.0f), std::vector<float>(N, 0.0f), std::vector<float>(N, 0.0f)}; };
  std::vector<Level> p;
  p.push_back(level(w, h));
  Jobs(h, threads, [&](int j) {
    std::vector<uint16_t> tmp;
    std::vector<float> a(static_cast<size_t>(sensor.w)), b(a.size());
    std::vector<float> sum(size_t(w) * 3, 0.0f);
    for (int y = j * 16; y + 1 < std::min(j * 16 + 16, sensor.h); y += 2) {
      sensor.Row(frame, 0, y, sensor.w, a.data(), tmp);
      sensor.Row(frame, 0, y + 1, sensor.w, b.data(), tmp);
      for (int x = 0; x + 1 < sensor.w; x += 2) {
        const float R = a[size_t(x)], G = 0.5f * (a[size_t(x) + 1] + b[size_t(x)]), B = b[size_t(x) + 1], m = std::max({R, a[size_t(x) + 1], b[size_t(x)], B});
        if (m > 0.9f || m < 0.08f) continue;
        float* o = &sum[size_t(x / 16) * 3];
        o[0] += R * m; o[1] += G * m; o[2] += B * m;   // the brighter, the closer to what was lost
      }
    }
    for (int i = 0; i < w; ++i) {
      const float* o = &sum[size_t(i) * 3];
      if (!(o[1] > 0.02f)) continue;
      const size_t k = size_t(j) * w + i;
      p[0].r[k] = std::clamp(std::log2(std::max(o[0], 1e-4f) / o[1]), -3.0f, 3.0f); p[0].b[k] = std::clamp(std::log2(std::max(o[2], 1e-4f) / o[1]), -3.0f, 3.0f);
      p[0].n[k] = o[1];
    }
  });
  while (std::max(p.back().w, p.back().h) > 2) {
    Level c = level((p.back().w + 1) / 2, (p.back().h + 1) / 2);
    const Level& f = p.back();
    for (int y = 0; y < f.h; ++y) for (int x = 0; x < f.w; ++x) {
      const size_t i = size_t(y) * f.w + x, o = size_t(y / 2) * c.w + x / 2;
      c.r[o] += f.r[i] * f.n[i]; c.b[o] += f.b[i] * f.n[i]; c.n[o] += f.n[i];
    }
    for (size_t i = 0; i < c.n.size(); ++i) if (c.n[i] > 0) { c.r[i] /= c.n[i]; c.b[i] /= c.n[i]; }
    p.push_back(std::move(c));
  }
  for (size_t l = p.size() - 1; l-- > 0;) {
    Level &f = p[l], &c = p[l + 1];
    for (int y = 0; y < f.h; ++y) for (int x = 0; x < f.w; ++x) {
      const size_t i = size_t(y) * f.w + x;
      const float X = (x + 0.5f) / 2 - 0.5f, Y = (y + 0.5f) / 2 - 0.5f, n = f.n[i], k = n / (n + 1);
      const float r = c.w > 1 && c.h > 1 ? At(c.r, c.w, c.h, X, Y) : c.r[0], b = c.w > 1 && c.h > 1 ? At(c.b, c.w, c.h, X, Y) : c.b[0];
      f.r[i] = r + k * (f.r[i] - r); f.b[i] = b + k * (f.b[i] - b);
    }
  }
  t.r.v.swap(p[0].r); t.b.v.swap(p[0].b);
  return t;
}

// short / long level, from cells well exposed in the longer frame; 0 = too few
float MeasureRatio(const Cells& longer, const Motion* to, const Cells& shorter, const Motion& mo, float expect) {
  std::vector<float> r;
  const int step = 2;
  for (int y = 2; y + 2 < longer.h; y += step)
    for (int x = 2; x + 2 < longer.w; x += step) {
      const size_t i = size_t(y) * longer.w + x;
      const float a = longer.g[i];
      if (a < 0.2f || a > 0.8f || longer.top[i] > 18000) continue;
      if (std::fabs(longer.g[i + 1] - longer.g[i - 1]) + std::fabs(longer.g[i + longer.w] - longer.g[i - longer.w]) > 0.2f * a) continue;
      float X = 2 * x + 0.5f, Y = 2 * y + 0.5f, u, v;
      if (to) {   // the other way round through `to`: it is close to a shift, one correction is enough
        float p, q; (*to)(X, Y, &p, &q); float X1 = X - (p - X), Y1 = Y - (q - Y);
        (*to)(X1, Y1, &p, &q); X = X1 - (p - (2 * x + 0.5f)); Y = Y1 - (q - (2 * y + 0.5f));
      }
      mo(X, Y, &u, &v);
      if (u < 2 || v < 2 || u > 2 * shorter.w - 3 || v > 2 * shorter.h - 3) continue;
      r.push_back(At(shorter.g, shorter.w, shorter.h, (u - 0.5f) / 2, (v - 0.5f) / 2) / a);
    }
  if (r.size() < 300) return 0;
  std::nth_element(r.begin(), r.begin() + r.size() / 2, r.end());
  const float got = r[r.size() / 2];
  return got > 0.5f * expect && got < 2 * expect ? got : 0;
}

// Share of witnesses against a block from which it is doubted. 0.08 and 0.15 both keep a driving van single and a lamp's wires whole.
const float kDoubt = Env("LKRL_BR_DOUBT", 0.12f);
// Something moved between two frames: 0 = the shorter one shows the same as the longer one here, 1 = something else. Every cell is a
// witness: a valid one has a value to compare, a blown one must at least be bright in the shorter frame too. One 16 px block with
// witnesses against it takes its neighbours along: of a white van, only the number plate gives the movement away.
Gain MeasureDoubt(const Cells& longer, const Motion* to, const Cells& shorter, const Motion& mo, float ratio, const Gain* before, const Gain& now, float na, float nb,
                  const std::vector<uint8_t>& need, int threads) {
  Gain g;
  g.w = mo.nx * 4; g.h = mo.ny * 4;
  g.v.assign(size_t(g.w) * g.h, 0.0f);
  Jobs(g.h, threads, [&](int j) {
    for (int i = 0; i < g.w; ++i) {
      if (!need[size_t(j / 4) * mo.nx + i / 4]) continue;
      const float r = ratio * now(i * 16 + 7.5f, j * 16 + 7.5f) / (before ? (*before)(i * 16 + 7.5f, j * 16 + 7.5f) : 1.0f);
      float all = 0, bad = 0;
      for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
        const float X = i * 16 + 2 * x + 0.5f, Y = j * 16 + 2 * y + 0.5f;
        float u = X, v = Y, q, t;
        if (to) (*to)(X, Y, &u, &v);
        mo(X, Y, &q, &t);
        const int cx = int(std::lround((u - 0.5f) / 2)), cy = int(std::lround((v - 0.5f) / 2)), sx = int(std::lround((q - 0.5f) / 2)), sy = int(std::lround((t - 0.5f) / 2));
        if (cx < 0 || cy < 0 || cx >= longer.w || cy >= longer.h || sx < 2 || sy < 2 || sx >= shorter.w - 2 || sy >= shorter.h - 2) continue;
        float lo = 1e30f, hi = -1e30f;   // an edge two cells off is no movement
        for (int e = -2; e <= 2; ++e) for (int f = -2; f <= 2; ++f) { const float c = shorter.g[size_t(sy + e) * shorter.w + sx + f] * r; lo = std::min(lo, c); hi = std::max(hi, c); }
        const size_t c = size_t(cy) * longer.w + cx;
        const float a = longer.g[c];
        if (longer.top[c] >= 19000) { const bool no = hi < 0.75f; all += no ? 1.0f : 0.25f; bad += no; continue; }
        const float p = std::max(a, 0.0f), sd = std::sqrt(0.5f * (na * p * (1 + r) + nb * (1 + r * r)));
        all += 1; bad += std::max(a - hi, lo - a) > 3 * sd + 0.08f * p + 0.01f;
      }
      if (all >= 4) g.v[size_t(j) * g.w + i] = Smooth(kDoubt, 3 * kDoubt, bad / all);
    }
  });
  std::vector<float> t(g.v.size());
  auto pass = [&](int R, bool top) {
    for (int dir = 0; dir < 2; ++dir) {
      for (int y = 0; y < g.h; ++y) for (int x = 0; x < g.w; ++x) {
        float m = 0;
        for (int e = -R; e <= R; ++e) {
          const float c = g.v[size_t(std::clamp(dir ? y + e : y, 0, g.h - 1)) * g.w + std::clamp(dir ? x : x + e, 0, g.w - 1)];
          m = top ? std::max(m, c) : m + c / (2 * R + 1);
        }
        t[size_t(y) * g.w + x] = m;
      }
      g.v.swap(t);
    }
  };
  pass(2, true); pass(1, false);
  return g;
}

struct Patch {   // planar R, G, B
  int n = 0;
  std::vector<float> v;
  void Size(int s) { n = s; v.resize(size_t(3) * s * s); }
  float* p(int c) { return &v[size_t(c) * n * n]; }
  const float* p(int c) const { return &v[size_t(c) * n * n]; }
};

void Blur3(const float* in, float* out, float* t, int n, int d) {   // B3 spline, holes of d px
  constexpr float k0 = 6 / 16.0f, k1 = 4 / 16.0f, k2 = 1 / 16.0f;
  auto c = [n](int i) { return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i; };
  for (int y = 0; y < n; ++y) {
    const float *a = in + size_t(y) * n, *b = in + size_t(c(y - d)) * n, *e = in + size_t(c(y + d)) * n, *f = in + size_t(c(y - 2 * d)) * n, *g = in + size_t(c(y + 2 * d)) * n;
    float* o = t + size_t(y) * n;
    for (int x = 0; x < n; ++x) o[x] = k0 * a[x] + k1 * (b[x] + e[x]) + k2 * (f[x] + g[x]);
  }
  for (int y = 0; y < n; ++y) {
    const float* a = t + size_t(y) * n; float* o = out + size_t(y) * n;
    for (int x = 0; x < 2 * d; ++x) o[x] = k0 * a[x] + k1 * (a[c(x - d)] + a[c(x + d)]) + k2 * (a[c(x - 2 * d)] + a[c(x + 2 * d)]);
    for (int x = 2 * d; x < n - 2 * d; ++x) o[x] = k0 * a[x] + k1 * (a[x - d] + a[x + d]) + k2 * (a[x - 2 * d] + a[x + 2 * d]);
    for (int x = n - 2 * d; x < n; ++x) o[x] = k0 * a[x] + k1 * (a[c(x - d)] + a[c(x + d)]) + k2 * (a[c(x - 2 * d)] + a[c(x + 2 * d)]);
  }
}

// One frame instead of ten: its noise shows beside the merged part. Shrinks detail below the measured noise, colour more than brightness.
void Clean(Patch& s, float na, float nb, const std::array<float, 3>& wb, float ky, float kc) {
  if (!(na > 0)) return;
  const size_t N = size_t(s.n) * s.n;
  const float o = nb / na, sr = std::sqrt(wb[0]), sb = std::sqrt(wb[2]), sg = std::sqrt(na) / 2;   // sqrt(x + b / a): the same noise at every level
  std::vector<float> y(N), u(N), v(N), a(N), t(N);
  float *R = s.p(0), *G = s.p(1), *B = s.p(2);
  auto f = [o](float x) { return std::sqrt(std::max(x + o, 0.0f)); };
  for (size_t i = 0; i < N; ++i) { const float r = f(R[i]) * sr, g = f(G[i]), b = f(B[i]) * sb; y[i] = 0.25f * (r + b) + 0.5f * g; u[i] = r - g; v[i] = b - g; }
  // Demosaicing brings the noise of the strong colours into the weak one: blue beside an orange lamp has far more than its own.
  std::vector<float> my(N), mu(N), mv(N);
  {
    static const float leak = Env("LKRL_BR_LEAK", 1.2f);
    std::vector<float> lr(N), lg(N), lb(N);
    Blur3(R, lr.data(), t.data(), s.n, 2); Blur3(G, lg.data(), t.data(), s.n, 2); Blur3(B, lb.data(), t.data(), s.n, 2);
    for (size_t i = 0; i < N; ++i) {
      const float r = std::max(lr[i], 0.0f) + o, g = std::max(lg[i], 0.0f) + o, b = std::max(lb[i], 0.0f) + o;
      mu[i] = 1 + leak * std::max(g, b) / r; mv[i] = 1 + leak * std::max(g, r) / b;   // times the variance
      my[i] = (wb[0] * mu[i] + wb[2] * mv[i] + 2) / (wb[0] + wb[2] + 2);
    }
  }
  const float level[4] = {0.8f, 0.35f, 0.17f, 0.08f};   // noise left per scale, demosaiced samples (neighbours share noise)
  const float sy = sg * std::sqrt(wb[0] / 16 + wb[2] / 16 + 0.125f), su = sg * std::sqrt(wb[0] + 0.5f), sv = sg * std::sqrt(wb[2] + 0.5f);
  for (int c = 0; c < 3; ++c) {
    std::vector<float>& p = c == 0 ? y : c == 1 ? u : v;
    const float sig = c == 0 ? sy * ky : c == 1 ? su * kc : sv * kc;
    std::vector<float> sum(N, 0.0f);
    for (int l = 0; l < 4; ++l) {
      Blur3(p.data(), a.data(), t.data(), s.n, 1 << l);
      const float q = sig * level[l], q2 = q * q;
      const float* m = c == 0 ? my.data() : c == 1 ? mu.data() : mv.data();
      for (size_t i = 0; i < N; ++i) { const float d = p[i] - a[i], d2 = d * d; sum[i] += d * d2 / (d2 + q2 * m[i] + 1e-20f); }
      p.swap(a);
    }
    for (size_t i = 0; i < N; ++i) p[i] += sum[i];
  }
  // Fine brightness goes to the colours in proportion: the same step for all would leave the weak one, blue beside an orange lamp, full of specks
  Blur3(y.data(), a.data(), t.data(), s.n, 2);
  for (size_t i = 0; i < N; ++i) {
    const float k = std::clamp(y[i] / std::max(a[i], 1e-4f), 0.0f, 4.0f), m = a[i] - 0.25f * (u[i] + v[i]);
    const float g = k * m, r = k * (m + u[i]) / sr, b = k * (m + v[i]) / sb;
    auto e = [o](float x) { return x > 0 ? x * x - o : -o; };
    R[i] = e(r); G[i] = e(g); B[i] = e(b);
  }
}

float Cubic(const float* p, int n, float x, float y) {   // Catmull-Rom, kept within the four nearest
  const int i = std::clamp(int(std::floor(x)), 1, n - 3), j = std::clamp(int(std::floor(y)), 1, n - 3);
  const float a = std::clamp(x - i, 0.0f, 1.0f), b = std::clamp(y - j, 0.0f, 1.0f);
  auto w = [](float t, float* k) { const float t2 = t * t, t3 = t2 * t; k[0] = -0.5f * t + t2 - 0.5f * t3; k[1] = 1 - 2.5f * t2 + 1.5f * t3; k[2] = 0.5f * t + 2 * t2 - 1.5f * t3; k[3] = -0.5f * t2 + 0.5f * t3; };
  float kx[4], ky[4]; w(a, kx); w(b, ky);
  float s = 0, lo = 1e30f, hi = -1e30f;
  for (int q = 0; q < 4; ++q) {
    const float* r = p + size_t(j + q - 1) * n + i - 1;
    s += ky[q] * (kx[0] * r[0] + kx[1] * r[1] + kx[2] * r[2] + kx[3] * r[3]);
    if (q == 1 || q == 2) { lo = std::min({lo, r[1], r[2]}); hi = std::max({hi, r[1], r[2]}); }
  }
  return std::clamp(s, lo, hi);
}

// One frame, one sample per colour: sharp edges of a lamp keep single px of false colour. Where a px above `from` differs clearly from the
// middle colour of its neighbours it takes that colour; its brightness stays.
void Fringes(float* rgb, int w, int h, float from, const std::array<float, 3>& wb, int threads) {
  struct Fix { size_t i; float v[3]; };
  const int band = 64;
  std::vector<std::vector<Fix>> all(size_t((h + band - 1) / band));
  Jobs(int(all.size()), threads, [&](int j) {
    for (int y = std::max(1, j * band); y < std::min(h - 1, (j + 1) * band); ++y)
      for (int x = 1; x < w - 1; ++x) {
        const float* o = rgb + 3 * (size_t(y) * w + x);
        if (std::max({o[0], o[1], o[2]}) <= from) continue;
        float a[9], b[9];
        int n = 0;
        for (int e = -1; e <= 1; ++e) for (int g = -1; g <= 1; ++g) {
          const float *p = o + 3 * (e * w + g), l = 1e-3f + p[1];
          a[n] = (p[0] * wb[0] + 1e-3f) / l; b[n++] = (p[2] * wb[2] + 1e-3f) / l;
        }
        const float ra = a[4], rb = b[4];
        std::nth_element(a, a + 4, a + 9); std::nth_element(b, b + 4, b + 9);
        const float d = std::max(std::fabs(std::log2(std::max(ra, 1e-3f) / std::max(a[4], 1e-3f))), std::fabs(std::log2(std::max(rb, 1e-3f) / std::max(b[4], 1e-3f))));
        const float t = Smooth(0.15f, 0.35f, d);
        if (t <= 0) continue;
        const float Y = 0.25f * o[0] * wb[0] + 0.5f * o[1] + 0.25f * o[2] * wb[2], g = Y / (0.25f * a[4] + 0.5f + 0.25f * b[4]);
        const float v[3] = {g * a[4] / wb[0], g, g * b[4] / wb[2]};
        all[size_t(j)].push_back({size_t(o - rgb), {o[0] + t * (v[0] - o[0]), o[1] + t * (v[1] - o[1]), o[2] + t * (v[2] - o[2])}});
      }
  });
  for (const auto& l : all) for (const Fix& f : l) for (int c = 0; c < 3; ++c) rgb[f.i + size_t(c)] = std::max(f.v[c], 0.0f);
}

// The lens throws red and blue a little further out than green, so a lamp far over the clip gets a purple rim: green is lifted to the
// lower of the two there. Only right beside something several times brighter that is not purple itself: a purple sign stays purple.
void Rims(float* rgb, int w, int h, float from, const std::array<float, 3>& wb, int threads) {
  constexpr int R = 4;
  const int band = 64;
  std::vector<std::vector<std::pair<size_t, float>>> all(size_t((h + band - 1) / band));
  Jobs(int(all.size()), threads, [&](int j) {
    for (int y = std::max(R, j * band); y < std::min(h - R, (j + 1) * band); ++y)
      for (int x = R; x < w - R; ++x) {
        const float* o = rgb + 3 * (size_t(y) * w + x);
        const float least = std::min(o[0] * wb[0], o[2] * wb[2]);
        if (least <= from || least <= 1.05f * o[1]) continue;
        float top = 0;
        for (int e = -R; e <= R; ++e) for (int g = -R; g <= R; ++g) {
          const float* p = o + 3 * (ptrdiff_t(e) * w + g);
          if (p[1] > top && p[1] >= 0.85f * std::min(p[0] * wb[0], p[2] * wb[2])) top = p[1];
        }
        const float t = Smooth(1.5f, 3.0f, top / std::max(o[1], 1e-3f)) * Smooth(1.05f, 1.2f, least / std::max(o[1], 1e-3f));
        if (t > 0) all[size_t(j)].push_back({size_t(o - rgb) + 1, o[1] + t * (least - o[1])});
      }
  });
  for (const auto& l : all) for (const auto& q : l) rgb[q.first] = q.second;
}

constexpr int kTile = 128, kEdge = 12;   // reference px; the edge holds the neighbourhoods read below
// Hand-over, share of the longer exposure's clip (brightest sample within 3 x 3 cells). As late as possible: below it all frames of the
// merge are valid, and one short frame has neither their detail nor their low noise.
const float kLow = Env("LKRL_BR_LOW", 0.78f), kHigh = Env("LKRL_BR_HIGH", 0.95f);
}  // namespace

bool FillHighlights(const RawFrame& reference, std::vector<ShortFrame> shorts, const HighlightFill& f, float* rgb, int ow, int oh, HighlightFillStats* st) {
  const double t0 = Now();
  const Sensor sensor(f);
  std::sort(shorts.begin(), shorts.end(), [](const ShortFrame& a, const ShortFrame& b) { return a.exposure > b.exposure; });
  const int K = int(shorts.size());
  const Cells ref(sensor, reference, f.threads);
  // Tiles that hold something bright
  const int nx = (sensor.w + kTile - 1) / kTile, ny = (sensor.h + kTile - 1) / kTile;
  std::vector<uint8_t> bright(size_t(nx) * ny, 0);
  Jobs(nx * ny, f.threads, [&](int j) {
    const int x0 = std::max(j % nx * (kTile / 2) - 3, 0), y0 = std::max(j / nx * (kTile / 2) - 3, 0);
    const int x1 = std::min((j % nx + 1) * (kTile / 2) + 3, ref.w), y1 = std::min((j / nx + 1) * (kTile / 2) + 3, ref.h);
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) if (ref.top[size_t(y) * ref.w + x] > uint16_t(kLow * 20000)) { bright[size_t(j)] = 1; return; }
  });
  std::vector<int> list;
  for (int j = 0; j < nx * ny; ++j) if (bright[size_t(j)]) list.push_back(j);
  st->all = nx * ny; st->tiles = int(list.size());
  if (list.empty() || !K) { st->ms = Now() - t0; return false; }

  // Alignment, each frame on the next longer one
  std::vector<Motion> mo(static_cast<size_t>(K));
  std::vector<Gain> doubt(static_cast<size_t>(K));
  std::vector<Gain> hue(static_cast<size_t>(2 * K));   // red and blue on top of that, for what is just over the longer frame's clip
  std::vector<Gain> flicker(static_cast<size_t>(K));   // to the reference, all steps together
  std::vector<std::unique_ptr<Cells>> cells;
  Motion size;
  size.nx = (sensor.w + 64 - 1) / 64; size.ny = (sensor.h + 64 - 1) / 64;
  std::vector<uint8_t> need(size_t(size.nx) * size.ny, 0);
  for (int j : list)
    for (int y = j / nx * 2 - 1; y <= j / nx * 2 + 2; ++y) for (int x = j % nx * 2 - 1; x <= j % nx * 2 + 2; ++x)
      if (x >= 0 && y >= 0 && x < size.nx && y < size.ny) need[size_t(y) * size.nx + x] = 1;
  char line[300];
  float meta_before = 1;
  for (int k = 0; k < K; ++k) {
    cells.emplace_back(new Cells(sensor, shorts[size_t(k)].frame, f.threads));
    const Cells& longer = k ? *cells[size_t(k - 1)] : ref;
    const Motion* to = k ? &mo[size_t(k - 1)] : nullptr;
    const float before = k ? shorts[size_t(k - 1)].exposure : 1.0f;
    const float meta = shorts[size_t(k)].exposure, expect = meta / meta_before;
    Motion m = size;
    AlignWhole(longer, *cells.back(), 1 / expect, f.noise_a / f.clip, f.noise_b / (f.clip * f.clip), f.threads, &m);
    if (to) {   // (longer -> shorter) after (reference -> longer)
      Motion c = size;
      const float *a = m.m, *b = to->m;
      c.m[0] = a[0] * b[0] + a[1] * b[3]; c.m[1] = a[0] * b[1] + a[1] * b[4]; c.m[2] = a[0] * b[2] + a[1] * b[5] + a[2];
      c.m[3] = a[3] * b[0] + a[4] * b[3]; c.m[4] = a[3] * b[1] + a[4] * b[4]; c.m[5] = a[3] * b[2] + a[4] * b[5] + a[5];
      m = c;
    }
    if (to) m.d = to->d;   // what moved by itself before goes on from there
    if (std::vector<float> parts = MeasureParts(longer, to, *cells.back(), m, 1 / expect, f.noise_a / f.clip, f.noise_b / (f.clip * f.clip), need, f.threads); !parts.empty()) {
      if (m.d.empty()) m.d.swap(parts); else for (size_t i = 0; i < parts.size(); ++i) m.d[i] += parts[i];
    }
    float got = MeasureRatio(longer, to, *cells.back(), m, expect);
    AlignBlocks(longer, to, *cells.back(), 1 / (got > 0 ? got : expect), need, f.threads, &m);
    const float again = MeasureRatio(longer, to, *cells.back(), m, expect);
    if (again > 0) got = again;
    shorts[size_t(k)].exposure = before * (got > 0 ? got : expect);
    meta_before = meta;
    static const bool steady = Env("LKRL_BR_FLICKER", 1) != 0;
    if (steady) {
      Gain& g = flicker[size_t(k)] = MeasureGain(longer, to, *cells.back(), m, before / shorts[size_t(k)].exposure, need, f.threads, &hue[size_t(2 * k)], &hue[size_t(2 * k + 1)]);
      if (k) for (size_t i = 0; i < g.v.size(); ++i) g.v[i] = std::clamp(g.v[i] + flicker[size_t(k - 1)].v[i], -3.0f, 3.0f);
    }
    doubt[size_t(k)] = MeasureDoubt(longer, to, *cells.back(), m, before / shorts[size_t(k)].exposure, k ? &flicker[size_t(k - 1)] : nullptr, flicker[size_t(k)],
                                    f.noise_a / f.clip, f.noise_b / (f.clip * f.clip), need, f.threads);
    std::snprintf(line, sizeof line, "short %d: %.5f of the reference (file %.5f%s), shift %.1f %.1f px; ", k + 1, shorts[size_t(k)].exposure, meta, got > 0 ? "" : ", not measured",
                  m.m[2] + (m.m[0] - 1) * sensor.w / 2 + m.m[1] * sensor.h / 2, m.m[5] + m.m[3] * sensor.w / 2 + (m.m[4] - 1) * sensor.h / 2);
    st->log += line;
    mo[size_t(k)] = std::move(m);
  }
  const Tint tint = MeasureTint(sensor, shorts.back().frame, f.threads);
  std::vector<Tint> glow;   // of every short frame but the last: the colour around what it lost
  for (int k = 0; k + 1 < K; ++k) glow.push_back(MeasureTint(sensor, shorts[size_t(k)].frame, f.threads));
  auto colour_at = [&](const float* p, const float* lost, float x, float y, float* t) {   // x, y on the reference
    float u, v;
    mo.back()(x, y, &u, &v);
    tint(p, lost, f.wb, u, v, t);
  };
  // Where do the short frames say much less than the clip the reference proves?
  std::atomic<int> conflicts{0}, blown{0};
  Jobs(int(list.size()), f.threads, [&](int q) {
    const int x0 = list[size_t(q)] % nx * (kTile / 2), y0 = list[size_t(q)] / nx * (kTile / 2);
    int n = 0;
    for (int y = y0; y < std::min(y0 + kTile / 2, ref.h); ++y)
      for (int x = x0; x < std::min(x0 + kTile / 2, ref.w); ++x) {
        if (ref.top[size_t(y) * ref.w + x] < 19600) continue;
        float best = 0;
        for (int k = 0; k < K; ++k) {
          float u, v;
          mo[size_t(k)](2 * x + 0.5f, 2 * y + 0.5f, &u, &v);
          const int i = int(std::lround((u - 0.5f) / 2)), j = int(std::lround((v - 0.5f) / 2));
          const Cells& c = *cells[size_t(k)];
          int t = 0;
          for (int e = -1; e <= 1; ++e) for (int g = -1; g <= 1; ++g) t = std::max<int>(t, c.top[size_t(std::clamp(j + e, 0, c.h - 1)) * c.w + std::clamp(i + g, 0, c.w - 1)]);
          best = std::max(best, t / 20000.0f / shorts[size_t(k)].exposure * flicker[size_t(k)](2 * x + 0.5f, 2 * y + 0.5f));
        }
        n += best < 0.7f || At(doubt[0].v, doubt[0].w, doubt[0].h, (2 * x + 1.0f) / 16 - 0.5f, (2 * y + 1.0f) / 16 - 0.5f) > 0.5f;
      }
    conflicts += n;
  });
  st->conflicts = conflicts;
  const double tr = Now();
  const bool rebuilt = conflicts > 0 && f.rebuild && f.rebuild(rgb, ow, oh, f.clip);
  const double t1 = Now();

  const float ky = Env("LKRL_BR_LUMA", 2.0f), kc = Env("LKRL_BR_CHROMA", 4.0f);
  const float sx = f.rw / float(ow), sy = f.rh / float(oh);   // sensor px per output px
  std::mutex mu;
  float top = 1;
  Jobs(int(list.size()), f.threads, [&](int q) {
    const int tx = list[size_t(q)] % nx * kTile, ty = list[size_t(q)] / nx * kTile, n = kTile + 2 * kEdge;
    // output px whose centre lies in this tile
    auto first = [](float p) { return int(std::ceil(p - 1e-4f)); };
    const float gx = f.x0 - sensor.ox, gy = f.y0 - sensor.oy;   // output (X + .5) * sx - .5 + gx = grid px
    auto lo = [&](int t, float g, float s, int len, bool start, bool end) { return start ? 0 : end ? len : std::clamp(first((t - 0.5f - g + 0.5f) / s - 0.5f), 0, len); };
    const int X0 = lo(tx, gx, sx, ow, tx == 0, false), X1 = lo(tx + kTile, gx, sx, ow, false, tx / kTile == nx - 1);
    const int Y0 = lo(ty, gy, sy, oh, ty == 0, false), Y1 = lo(ty + kTile, gy, sy, oh, false, ty / kTile == ny - 1);
    if (X0 >= X1 || Y0 >= Y1) return;
    const size_t N = size_t(n) * n;
    std::vector<uint16_t> tmp;
    // Share of the clip around each px, 3 x 3 cells, from the frame's own samples
    auto level = [&](const Cells& c, const Motion* m, std::vector<float>& out) {
      out.resize(N);
      const int cn = n / 2;
      std::vector<float> a(size_t(cn) * cn);
      for (int y = 0; y < cn; ++y)
        for (int x = 0; x < cn; ++x) {
          float u = tx - kEdge + 2 * x + 0.5f, v = ty - kEdge + 2 * y + 0.5f;
          if (m) (*m)(u, v, &u, &v);
          const int i = int(std::lround((u - 0.5f) / 2)), j = int(std::lround((v - 0.5f) / 2));
          int t = 0, all = 0;
          for (int e = -1; e <= 1; ++e) for (int g = -1; g <= 1; ++g) { const int v_ = c.top[size_t(std::clamp(j + e, 0, c.h - 1)) * c.w + std::clamp(i + g, 0, c.w - 1)]; t = std::max(t, v_); all += v_; }
          // The brightest sample, unless it stands out no more than noise does: at high ISO the short frame came in far too early, as a ring of specks
          const float mean = all / 180000.0f, d = t / 20000.0f - mean, sd = std::sqrt(std::max(f.noise_a / f.clip * mean + f.noise_b / (f.clip * f.clip), 1e-12f));
          a[size_t(y) * cn + x] = mean + d * Smooth(2.5f, 4.0f, d / sd);
        }
      for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) out[size_t(y) * n + x] = At(a, cn, cn, (x - 0.5f) / 2, (y - 0.5f) / 2);
    };
    std::vector<float> l0, lk;
    level(ref, nullptr, l0);
    Patch s, cur, raw;
    s.Size(n); cur.Size(n);
    std::vector<float> w(N), over(N, 0.0f);   // over: share of the last frame's clip
    for (int k = 0; k < K; ++k) {
      std::vector<float>* lp = &l0;
      if (k) {
        level(*cells[size_t(k - 1)], &mo[size_t(k - 1)], lk);
        lp = &lk;
        if (*std::max_element(lk.begin(), lk.end()) <= kLow) { std::fill(over.begin(), over.end(), 0.0f); break; }
      }
      // the shorter frame's own piece, demosaiced where it was measured
      float cx, cy;
      mo[size_t(k)](tx + kTile / 2.0f, ty + kTile / 2.0f, &cx, &cy);
      const int pn = n + 40, px = (int(cx) - pn / 2) & ~1, py = (int(cy) - pn / 2) & ~1;
      std::vector<float> mosaic(size_t(pn) * pn);
      for (int y = 0; y < pn; ++y) sensor.Row(shorts[size_t(k)].frame, px, std::clamp(py + y, -(sensor.h - 1), 2 * (sensor.h - 1)), pn, &mosaic[size_t(y) * pn], tmp);
      for (float& v : mosaic) v = std::clamp(v, -0.05f, 1.0f / f.clip);
      raw.Size(pn);
      MhcCoherentRggb(mosaic.data(), pn, pn, raw.v.data());
      Clean(raw, f.noise_a / f.clip, f.noise_b / (f.clip * f.clip), f.wb, ky, kc);
      {   // a channel interpolated from blown samples is at least at the clip, not a little under it
        auto colour = [](int x, int y) { return (x & 1) + (y & 1); };   // RGGB: 0, 1, 1, 2
        std::vector<uint8_t> hit(mosaic.size());
        bool any = false;
        for (size_t i = 0; i < hit.size(); ++i) any |= (hit[i] = mosaic[i] >= 0.985f) != 0;
        if (any) for (int y = 1; y < pn - 1; ++y) for (int x = 1; x < pn - 1; ++x) {
          float num[3] = {}, den[3] = {};
          for (int e = -1; e <= 1; ++e) for (int g = -1; g <= 1; ++g) {
            const int c = colour(x + g, y + e);
            const float k9 = (e ? 0.5f : 1.0f) * (g ? 0.5f : 1.0f);
            num[c] += k9 * hit[size_t(y + e) * pn + x + g]; den[c] += k9;
          }
          for (int c = 0; c < 3; ++c) if (num[c] > 0) {
            float& v = raw.p(c)[size_t(y) * pn + x];
            v += Smooth(0.1f, 0.4f, num[c] / den[c]) * Smooth(0.6f, 0.8f, v) * std::max(1.02f - v, 0.0f);
          }
        }
      }
      const float gain = 1 / shorts[size_t(k)].exposure;
      std::vector<float> now;
      level(*cells[size_t(k)], &mo[size_t(k)], now);
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          const size_t i = size_t(y) * n + x;
          float u, v;
          mo[size_t(k)](float(tx - kEdge + x), float(ty - kEdge + y), &u, &v);
          u -= px; v -= py;
          float c[3], hi = 0;
          const float more = gain * flicker[size_t(k)](float(tx - kEdge + x), float(ty - kEdge + y));
          for (int ch = 0; ch < 3; ++ch) c[ch] = std::max(Cubic(raw.p(ch), pn, u, v), 0.0f) * more;
          if (!hue[size_t(2 * k)].v.empty()) {   // further up the lamp is all the light there is, and it changes in all colours alike
            const float near = 1 - Smooth(1.0f, 3.0f, std::max({c[0], c[1], c[2]}) * (k ? shorts[size_t(k - 1)].exposure : 1.0f));
            if (near > 0) for (int q_ = 0; q_ < 2; ++q_) c[2 * q_] *= std::exp2(near * hue[size_t(2 * k + q_)].at(float(tx - kEdge + x), float(ty - kEdge + y)));
          }
          float b = 1;
          if (k) {
            const float e = shorts[size_t(k - 1)].exposure;
            // A lamp's light gets whiter towards its core, never more coloured. Low in the darkest frame the weak colours are mostly noise:
            // there they are at least what the longer frame measured in the glow.
            const float weak = 1 - Smooth(0.2f, 0.5f, std::max({c[0], c[1], c[2]}) / more);
            if (weak > 0) {
              float gu, gv;
              mo[size_t(k - 1)](float(tx - kEdge + x), float(ty - kEdge + y), &gu, &gv);
              const float d[3] = {std::exp2(glow[size_t(k - 1)].r.at(gu, gv)), 1, std::exp2(glow[size_t(k - 1)].b.at(gu, gv))};
              const float top_ = weak * std::max({c[0] / d[0], c[1], c[2] / d[2]});
              for (int ch = 0; ch < 3; ++ch) c[ch] = std::max(c[ch], top_ * d[ch]);
            }
            for (int ch = 0; ch < 3; ++ch) hi = std::max({hi, c[ch] * e, s.p(ch)[i] * e});
            {   // Blown in the longer frame, so at least its clip. A lamp can be five times weaker when the shorter one is taken: what that puts
                // under the clip would be a dark ring around the core. The longer frame stays there, its lost channels in the colour around it.
              const float end = flicker[size_t(k - 1)](float(tx - kEdge + x), float(ty - kEdge + y)) / e;
              const float p[3] = {s.p(0)[i], s.p(1)[i], s.p(2)[i]};
              float lost[3], t[3];
              for (int ch = 0; ch < 3; ++ch) lost[ch] = Smooth(0.9f, 0.98f, p[ch] / end);
              const float any = std::max({lost[0], lost[1], lost[2]}), says = std::max({c[0] * lost[0], c[1] * lost[1], c[2] * lost[2]}) / end;
              // Up to a little above the clip the longer frame knows more: what it did not lose is measured there with 8 times the light, and
              // the rest is at least its clip. Only the lost channels follow the shorter frame. Else its weak blue and green make a deep
              // orange ring of dots around a warm lamp once the photo is developed.
              if (any > 0 && says < 1) { const float up = 1 + any * (1 / std::max(says, 0.4f) - 1); for (int ch = 0; ch < 3; ++ch) c[ch] *= up; }
              const float m = any * (1 - Smooth(1.0f, 1.8f, says));
              if (m > 0) {
                for (int ch = 0; ch < 3; ++ch) t[ch] = p[ch] + lost[ch] * (std::max(c[ch], end) - p[ch]);
                t[1] = std::max(t[1], lost[1] * std::min(t[0] * f.wb[0], t[2] * f.wb[2]));   // never purple
                for (int ch = 0; ch < 3; ++ch) c[ch] += m * (t[ch] - c[ch]);
              }
            }
            const float no = doubt[size_t(k)].at(float(tx - kEdge + x), float(ty - kEdge + y));
            if (no > 0) {   // the shortest frame shows something else: what the one before it lost comes back in the colour around it
              const float top_ = 0.93f / e * flicker[size_t(k - 1)](float(tx - kEdge + x), float(ty - kEdge + y));
              const float p[3] = {s.p(0)[i], s.p(1)[i], s.p(2)[i]};
              float lost[3], t[3];
              for (int ch = 0; ch < 3; ++ch) lost[ch] = Smooth(1.0f, 1.05f, p[ch] / top_);
              if (std::max({lost[0], lost[1], lost[2]}) > 0) {
                colour_at(p, lost, float(tx - kEdge + x), float(ty - kEdge + y), t);
                for (int ch = 0; ch < 3; ++ch) s.p(ch)[i] += Smooth(0.0f, 0.05f, no) * lost[ch] * (t[ch] - p[ch]);
              }
            }
            b = Smooth(kLow, kHigh, (*lp)[i]) * Smooth(0.25f, 0.6f, hi) * (1 - no);
          }
          // Blown even here. The network finds that by its level, unless the two frames are mixed: then the colour comes back first, a mix
          // of white and an unbalanced clip is pink.
          const float z = Smooth(0.9f, 1.0f, now[i]) * (f.rebuild ? Smooth(0.0f, 0.02f, 1 - b) * Smooth(0.0f, 0.02f, b) : 1.0f);
          if (z > 0) {
            float lost[3], t[3];
            for (int ch = 0; ch < 3; ++ch) lost[ch] = Smooth(0.85f, 0.98f, c[ch] / more);
            colour_at(c, lost, float(tx - kEdge + x), float(ty - kEdge + y), t);
            for (int ch = 0; ch < 3; ++ch) c[ch] += z * lost[ch] * (t[ch] - c[ch]);
          }
          for (int ch = 0; ch < 3; ++ch) { float& o = s.p(ch)[i]; o += b * (c[ch] - o); }
          over[i] = k ? over[i] + b * (now[i] - over[i]) : now[i];
        }
    }
    // The reference blew out here, so the scene is at least its clip. A shorter frame that says less met the lamp in another part of
    // its flicker, or something moved: a little less is scaled up, much less is not believed and the merged picture stays.
    std::vector<float> lift(N, 1.0f);
    {
      const int cn = n / 2;
      std::vector<float> a(size_t(cn) * cn, 1.0f), b(a.size());
      std::vector<float> r0(static_cast<size_t>(n)), r1(static_cast<size_t>(n));
      for (int y = 0; y < cn; ++y) {
        sensor.Row(reference, tx - kEdge, std::clamp(ty - kEdge + 2 * y, -(sensor.h - 1), 2 * (sensor.h - 1)), n, r0.data(), tmp);
        sensor.Row(reference, tx - kEdge, std::clamp(ty - kEdge + 2 * y + 1, -(sensor.h - 1), 2 * (sensor.h - 1)), n, r1.data(), tmp);
        for (int x = 0; x < cn; ++x) {
          const float c[3] = {r0[size_t(2 * x)], std::min(r0[size_t(2 * x + 1)], r1[size_t(2 * x)]), r1[size_t(2 * x + 1)]};
          float need_ = 0;
          for (int ch = 0; ch < 3; ++ch) {
            const float on = Smooth(0.95f, 0.99f, c[ch]);
            if (on <= 0) continue;
            float m = 1e-3f;
            for (int e = -3; e <= 4; ++e) for (int g = -3; g <= 4; ++g) m = std::max(m, s.p(ch)[size_t(std::clamp(2 * y + e, 0, n - 1)) * n + std::clamp(2 * x + g, 0, n - 1)]);
            need_ = std::max(need_, on * std::log2(std::max(1 / m, 1.0f)));
          }
          a[size_t(y) * cn + x] = need_;
        }
      }
      for (int pass = 0; pass < 2; ++pass) {   // soft: 5 x 5 cells, twice
        for (int y = 0; y < cn; ++y) for (int x = 0; x < cn; ++x) {
          float v = 0; int m = 0;
          for (int e = -1; e <= 1; ++e) for (int g = -1; g <= 1; ++g) { const int i = x + g, j = y + e; if (i >= 0 && j >= 0 && i < cn && j < cn) { v += a[size_t(j) * cn + i]; ++m; } }
          b[size_t(y) * cn + x] = v / m;
        }
        a.swap(b);
      }
      for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) lift[size_t(y) * n + x] = At(a, cn, cn, (x - 0.5f) / 2, (y - 0.5f) / 2);
    }
    for (size_t i = 0; i < N; ++i) {
      const float up = std::exp2(std::min(lift[i], 2.0f));
      const float px_ = float(tx - kEdge + int(i % size_t(n))), py_ = float(ty - kEdge + int(i / size_t(n)));
      w[i] = Smooth(kLow, kHigh, l0[i]) * (1 - Smooth(1.0f, 2.0f, lift[i])) * (1 - doubt[0].at(px_, py_));
      // blown in the shortest frame and only partly used: coloured before it is mixed, the network would not recognise it any more
      // Same where the flicker puts this frame's clip below the level at which the network looks for it.
      const float z = Smooth(0.9f, 0.97f, over[i]) * std::max(Smooth(0.0f, 0.02f, 1 - w[i]), 1 - Smooth(0.95f, 1.0f, up * flicker.back()(px_, py_)));
      if (z > 0) {
        const float p[3] = {s.p(0)[i], s.p(1)[i], s.p(2)[i]}, end = 1 / shorts.back().exposure * flicker.back()(px_, py_);
        float lost[3], t[3];
        for (int ch = 0; ch < 3; ++ch) lost[ch] = Smooth(0.85f, 0.97f, p[ch] / end);
        colour_at(p, lost, px_, py_, t);
        for (int ch = 0; ch < 3; ++ch) s.p(ch)[i] += z * lost[ch] * (t[ch] - p[ch]);
      }
      for (int ch = 0; ch < 3; ++ch) s.p(ch)[i] *= up;
    }
    float high = 1;
    const bool same = std::fabs(sx - 1) < 1e-6f && std::fabs(sy - 1) < 1e-6f && gx == std::floor(gx) && gy == std::floor(gy);
    for (int Y = Y0; Y < Y1; ++Y)
      for (int X = X0; X < X1; ++X) {
        const float x = (X + 0.5f) * sx - 0.5f + gx - tx + kEdge, y = (Y + 0.5f) * sy - 0.5f + gy - ty + kEdge;
        const int xi = std::clamp(int(x + 0.5f), 0, n - 1), yi = std::clamp(int(y + 0.5f), 0, n - 1);
        const float a = same ? w[size_t(yi) * n + xi] : At(w, n, n, x, y);
        float* o = rgb + 3 * (size_t(Y) * ow + X);
        // the merged picture shows through where the short frames do not fit: neutral there, unless the network was at it
        if (a < 1 && !rebuilt && std::max({o[0], o[1], o[2]}) > 0.93f * f.clip) {
          const float m = std::max({o[0] * f.wb[0], o[1] * f.wb[1], o[2] * f.wb[2]});
          for (int ch = 0; ch < 3; ++ch) o[ch] += Smooth(0.93f, 0.985f, o[ch] / f.clip) * (m / f.wb[ch] - o[ch]);
          high = std::max({high, o[0], o[1], o[2]});
        }
        // ... and the network at most lifts what it finds: green lost, red and blue just under the clip is purple, which no lamp's rim is
        if (a < 1) {
          const float r = o[0] * f.wb[0], b = o[2] * f.wb[2], least = std::min(r, b), on = Smooth(0.8f, 0.92f, o[1] / f.clip);
          if (on > 0 && o[1] < least) { o[1] += on * (least - o[1]); high = std::max(high, o[1]); }
        }
        if (a <= 0) continue;
        float c[3], hi = 0;
        for (int ch = 0; ch < 3; ++ch) {
          c[ch] = f.clip * (same ? s.p(ch)[size_t(yi) * n + xi] : Cubic(s.p(ch), n, x, y));
          hi = std::max({hi, c[ch], o[ch]});
        }
        // Never darker than the merge: what that shows bright is bright. A little less in the short frame is scaled up, much less is out of place
        // there, however it came about, and would be a black tooth in the lamp's edge.
        const float seen = std::max({c[0], c[1], c[2]}), sure = std::min(std::max({o[0], o[1], o[2]}), f.clip), less = sure / std::max(seen, 1e-3f * f.clip);
        if (less > 1) { const float t = Smooth(1.4f, 2.8f, less); for (int ch = 0; ch < 3; ++ch) c[ch] = c[ch] * less + t * (o[ch] - c[ch] * less); }
        const float b = a * Smooth(0.25f, 0.6f, hi);   // the dark side of a lamp's outline keeps the merge
        for (int ch = 0; ch < 3; ++ch) { o[ch] += b * (c[ch] - o[ch]); high = std::max(high, o[ch]); }
      }
    int lost = 0;
    for (int y = kEdge; y < n - kEdge; ++y) for (int x = kEdge; x < n - kEdge; ++x) lost += over[size_t(y) * n + x] >= 0.97f && w[size_t(y) * n + x] > 0.5f;
    blown += lost;
    std::lock_guard<std::mutex> l(mu);
    top = std::max(top, high);
  });
  const double t2 = Now();
  st->blown = blown;
  if (blown > 0 && f.rebuild) {
    f.rebuild(rgb, ow, oh, f.clip / shorts.back().exposure);   // false = nothing it recognises, the colours still need the step below
    // The network knows how a lamp goes on, its colour is a guess: pastel patches on a white lamp. Where the shortest frame still has a
    // channel, a lost one rises to what neutral light would give, so an orange lamp goes over yellow to white, and a white one stays white.
    Jobs((oh + 63) / 64, f.threads, [&](int j) {
      for (int Y = j * 64; Y < std::min(oh, (j + 1) * 64); ++Y) for (int X = 0; X < ow; ++X) {
        float* o = rgb + 3 * (size_t(Y) * ow + X);
        if (std::max({o[0], o[1], o[2]}) < 0.25f * f.clip / shorts.back().exposure) continue;
        const float x = (X + 0.5f) * sx - 0.5f + f.x0 - sensor.ox, y = (Y + 0.5f) * sy - 0.5f + f.y0 - sensor.oy;
        const float end = f.clip / shorts.back().exposure * std::clamp(flicker.back()(x, y), 0.3f, 3.0f);   // where the flicker puts its clip
        float lost[3];
        for (int c = 0; c < 3; ++c) lost[c] = Smooth(0.9f, 1.0f, o[c] / end);
        const float any = std::max({lost[0], lost[1], lost[2]}), all = std::min({lost[0], lost[1], lost[2]});
        if (any <= 0) continue;
        float neutral = 0;   // the light if it were white: the brightest channel, a lost one as high as it was seen
        for (int c = 0; c < 3; ++c) neutral = std::max(neutral, (o[c] + lost[c] * (std::min(o[c], end) - o[c])) * f.wb[c]);
        const float white = std::max(0.25f * (o[0] * f.wb[0] + o[2] * f.wb[2]) + 0.5f * o[1], neutral);
        for (int c = 0; c < 3; ++c) {
          const float t = std::max(neutral / f.wb[c], 0.95f * end);
          o[c] += lost[c] * (t + all * (white / f.wb[c] - t) - o[c]);
        }
        // Two channels lost: both now stand at neutral, and the third left low would make a yellow-green or purple edge. The core is white.
        const float two = std::max(std::min(lost[0], lost[1]), std::min(std::max(lost[0], lost[1]), lost[2]));
        for (int c = 0; c < 3; ++c) o[c] += two * (1 - lost[c]) * std::max(neutral / f.wb[c] - o[c], 0.0f);
      }
    });
    // The new white: the 16th highest sample. A few guessed pixels in a lamp must not darken the whole file; they are cut there.
    const int band = 64;
    const float from = top;
    std::vector<float> over;
    auto rows = [&](int j) { return std::make_pair(rgb + size_t(j) * band * ow * 3, rgb + size_t(std::min(oh, (j + 1) * band)) * ow * 3); };
    Jobs((oh + band - 1) / band, f.threads, [&](int j) {
      std::vector<float> v;
      for (auto [p, e] = rows(j); p < e; ++p) if (*p > from) v.push_back(*p);
      std::lock_guard<std::mutex> l(mu);
      over.insert(over.end(), v.begin(), v.end());
    });
    if (over.size() >= 16) {
      std::nth_element(over.begin(), over.begin() + 15, over.end(), std::greater<float>());
      top = std::max(top, over[15]);
    }
    if (!over.empty()) Jobs((oh + band - 1) / band, f.threads, [&](int j) { for (auto [p, e] = rows(j); p < e; ++p) *p = std::min(*p, top); });
  }
  Rims(rgb, ow, oh, f.clip, f.wb, f.threads);
  Fringes(rgb, ow, oh, f.clip, f.wb, f.threads);
  st->white = top;
  st->ms = Now() - t0;
  std::snprintf(line, sizeof line, "%d of %d areas filled, white %.1f, %d cells do not fit, %d px blown everywhere; align %.0f, fill %.0f, network %.0f + %.0f ms",
                st->tiles, st->all, st->white, st->conflicts, st->blown, tr - t0, t2 - t1, t1 - tr, Now() - t2);
  st->log += line;
  return true;
}

bool IsBracket(std::vector<float> e) {
  if (e.size() < 2 || std::any_of(e.begin(), e.end(), [](float v) { return !(v > 0.0f); })) return false;
  std::sort(e.begin(), e.end());
  for (size_t i = 1; i < e.size(); ++i) if (e[i] > 1.4f * e[i - 1]) return true;
  return false;
}

bool MergeFull(Gpu* gpu, const std::vector<RawFrame>& frames, int W, int H, const int cfa[4], const float black[4], float white,
               const std::array<float, 3>& wb, const FullParams& prm, const PriorFactory& make_prior, std::vector<float>* rgb_out, int* out_w, int* out_h,
               FullStats* st, std::string* err) {
  // A normal burst: the merge as it always was, bit for bit.
  if (prm.exposure.empty()) return MergeFrames(gpu, frames, W, H, cfa, black, white, wb, prm, make_prior, rgb_out, out_w, out_h, st, err);
  constexpr float kShort = 0.71f;   // half a stop under the reference
  static const bool split = !(std::getenv("LKRL_HDR_SPLIT") && std::getenv("LKRL_HDR_SPLIT")[0] == '0');
  const std::vector<float>& e = prm.exposure;
  std::vector<int> keep;
  std::vector<ShortFrame> shorts;
  if (split && e.size() == frames.size() && !e.empty() && e[0] > 0 && prm.holdout < 0 && !prm.paper_parity)
    for (size_t k = 0; k < e.size(); ++k) {
      if (e[k] > 0 && e[k] < kShort * e[0]) shorts.push_back({frames[k], e[k] / e[0]}); else keep.push_back(int(k));
    }
  if (shorts.empty() || keep.size() < 2) {   // no short frame, or no burst left without them: everything in one solve
    float* d = nullptr;
    FullParams q = prm;
    if (prm.out_alloc) q.out_alloc = [&](int w, int h) { return d = prm.out_alloc(w, h); };
    FullStats t;
    if (!MergeFrames(gpu, frames, W, H, cfa, black, white, wb, q, make_prior, rgb_out, out_w, out_h, &t, err)) return false;
    if (!shorts.empty() && prm.rebuild_highlights) prm.rebuild_highlights(d ? d : rgb_out->data(), *out_w, *out_h, prm.solve.clip * t.hdr_white);
    if (st) *st = t;
    return true;
  }
  FullParams p = prm;
  std::vector<RawFrame> fr;
  p.exposure.clear();
  for (int k : keep) { fr.push_back(frames[size_t(k)]); p.exposure.push_back(e[size_t(k)]); }
  if (!IsBracket(p.exposure)) p.exposure.clear();   // equal or drifting: the fast path, gains measured
  p.sharpest_ref = false;
  // Where the short frames are not believed the merged picture stays, so it gets the finish of an ordinary photo.
  // With the app's network the caller has switched both off: FillHighlights calls it.
  if (!prm.rebuild_highlights) p.solve.highlight_desat = p.solve.highlight_recovery = true;
  float* direct = nullptr;
  if (prm.out_alloc) p.out_alloc = [&](int w, int h) { return direct = prm.out_alloc(w, h); };
  FullStats S;
  if (!MergeFrames(gpu, fr, W, H, cfa, black, white, wb, p, make_prior, rgb_out, out_w, out_h, &S, err)) return false;
  HighlightFill f;
  f.W = W; f.H = H; f.cfa = cfa; f.black = black; f.white = white; f.clip = prm.solve.clip; f.wb = wb; f.noise_a = S.a; f.noise_b = S.b;
  f.rw = float(W); f.rh = float(H);
  if (prm.crop_w > 0 && prm.crop_h > 0) {
    f.rw = float(std::min(prm.crop_w, W)); f.rh = float(std::min(prm.crop_h, H));
    f.x0 = float(std::clamp(prm.crop_x < 0 ? (W - int(f.rw)) / 2 : prm.crop_x, 0, W - int(f.rw)));
    f.y0 = float(std::clamp(prm.crop_y < 0 ? (H - int(f.rh)) / 2 : prm.crop_y, 0, H - int(f.rh)));
  }
  f.threads = prm.battery_saver ? 1 : std::max(1, int(std::thread::hardware_concurrency()) - 1);
  f.rebuild = prm.rebuild_highlights;
  HighlightFillStats hs;
  FillHighlights(frames[size_t(keep[0])], shorts, f, direct ? direct : rgb_out->data(), *out_w, *out_h, &hs);
  S.hdr_white = std::max(S.hdr_white, hs.white);
  S.ms_total += hs.ms;
  S.ms_highlights = hs.ms;
  S.highlights = hs.log;
  std::fprintf(stderr, "highlights from %zu short frames: %s (%.0f ms)\n", shorts.size(), hs.log.empty() ? "nothing bright" : hs.log.c_str(), hs.ms);
  if (st) *st = S;
  return true;
}
}  // namespace lkrl
