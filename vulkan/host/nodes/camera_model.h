// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The camera model U (warp, 2 x 2 box, CFA) and its transpose on the GPU, with the motion they read. No node: the nodes call it.
#pragma once
#include <memory>

#include "../v2_state.h"

namespace lkrv2 {
// Motion of every frame: affine per tile + the front end's 16 px block field + own motion of single 8 px cells. The shaders only see the
// cell table (TileState::cells); Build() writes it, with no recorded work pending that still needs the old motion.
class MotionField {
 public:
  explicit MotionField(TileState& t);
  void SetField(const float* f);           // K x nby x nbx offsets in sensor px on top of the affine, bilinear between block centres; null = none
  void SetFine(const float* f);            // K x h/8 x w/8 vec2, offset to the affine; >= 1e8 = none, the cell follows the block field; null = none
  void Build();
  size_t FieldBytes() const { return size_t(t_.K) * nbx * nby * 8; }
  const int nbx, nby;                      // 16 px blocks
  GpuBuffer affine;                        // K x 6: r = A u + t, sensor px of the tile
  GpuBuffer field;
  bool has_field = false;
  std::vector<float> fine;
  GpuBuffer landing;                       // 2x: which cells' samples reach an output block (v2q_gatherv.comp)
  size_t torn_blocks = 0, shift_blocks = 0;
  int version = 0;                         // counts Build(): what was made from the old motion is stale

 private:
  void BuildLanding();
  TileState& t_;
  std::vector<uint8_t> torn_, tornd_, shift_, hit_;
  std::vector<std::pair<uint32_t, uint32_t>> pairs_;
  std::vector<uint32_t> cnt_;
};

class CameraModel {
 public:
  CameraModel(TileState& t, MotionField& motion);
  void Residual(lkrl::Buffer& img, lkrl::Buffer& wt);                     // weighted_residual = g W (U img - raw)
  void Transpose(lkrl::Buffer& in, lkrl::Buffer& out);                    // out = U^T in
  void Transpose(lkrl::Buffer& in, lkrl::Buffer& out, lkrl::Buffer& in2, lkrl::Buffer& out2);   // both from one walk over the samples
  void Coverage();                                                        // coverage = U^T g^2 W; with the spread step also gathered
  lkrl::Buffer& FullCoverage();                                           // coverage if every sample counted 1
  GpuBuffer& Gathered();                                                  // U^T R, for the spread step
  // v2q_data / v2q_datav: workgroup y = frame, z = band of rows, so the image is read from memory once per band, not once per frame
  template <class P> void PerSample(const Pass& p, std::initializer_list<const lkrl::Buffer*> b, const P& q) const {
    p(b, q, Groups(t_.w, 16), t_.K, Groups(t_.h, 16));
  }
  template <class P> void PerSampleBlock(const Pass& p, std::initializer_list<const lkrl::Buffer*> b, const P& q) const {
    p(b, q, (t_.w / 4 + 7) / 8, t_.K, (t_.h / 2 + 7) / 8);
  }
  bool BlockForm() const { return t_.s == 1 && t_.w % 4 == 0 && t_.h % 2 == 0; }   // v2q_datav.comp: half the loads; at 2x slower than the plain form on Mali

  bool residual_ready = false;             // weighted_residual fits the current image, motion and weights (the weight passes write it)
  bool gathered_ready = false;             // so does Gathered()

 private:
  bool Bayer2x() const { return t_.s == 2 && t_.w % 2 == 0 && t_.h % 2 == 0 && t_.gpu.cfaShift() == 0; }
  bool Bayer1x() const { return t_.s == 1 && t_.w % 4 == 0 && t_.h % 2 == 0 && t_.gpu.cfaShift() == 0; }
  lkrl::Buffer& Positions();               // per sample (or quad) of every frame: where it lands
  TileState& t_;
  MotionField& motion_;
  Pass data0_, datav0_, gather_, gather2_, gatherv_, gatherv2_, gatherw_, gatherw2_, pos_, posq_;
  std::unique_ptr<Pass> gather1_, gather1d_;   // 1x: 4 x 2 pixels per thread, Bayer only
  GpuBuffer positions_, full_coverage_, ones_, gathered_;
  int positions_version_ = -1, full_version_ = -1;
};
}  // namespace lkrv2
