// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>

namespace lkrv2 {
// Raw R, G, B of a grey whose luma (R + 2 G + B) / 4 is 1. Raw values are not white balanced: a grey has about half as much red as green. Steps
// that smooth colour or change luma alone must keep to this direction (2026-12-30). With R - G = 0 as "no colour" they turned the dark details of
// grey things green and the bright ones magenta in weak light: red had up to 1.4 x green's contrast.
template <class Wb>
std::array<float, 3> GreyOf(const Wb& wb) {
  std::array<float, 3> g;
  for (size_t c = 0; c < 3; ++c) g[c] = 1.0f / std::clamp(float(wb[c]), 0.05f, 20.0f);
  const float y = 0.25f * g[0] + 0.5f * g[1] + 0.25f * g[2];
  for (float& v : g) v /= y;
  return g;
}
}  // namespace lkrv2
