// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// One step of the image: z <- z - eta (gradient) / (coverage + ...). Production form: the step is spread over the neighbours that look alike
// (v2q_cdv.comp), with red / blue partly following green. After the last weight round (frame consistency) it also pulls towards the
// reference's demosaic where frames were rejected, and the first such step starts again from it where the solve is really off the
// reference (2x: after v2q_unalias.comp took the raw-Nyquist part from the reference). Paper mode / LKRV2_CD=off: the plain step.
#pragma once
#include "camera_model.h"
#include "frame_check.h"
#include "reference_check.h"
#include "seed_average.h"

namespace lkrv2 {
class ImageStep : public Node {
 public:
  ImageStep(TileState& t, CameraModel& camera, ReferenceCheck& reference, FrameCheck& check, SeedAverage& seed);
  bool Run(TileState& t) override;
  float mu = 0, eta = 1;   // set before Run(): pull to the last smoothed image, step size

 private:
  CameraModel& camera_;
  ReferenceCheck& reference_;
  FrameCheck& check_;
  SeedAverage& seed_;
  Pass plain_, spread_, unalias_;
  GpuBuffer scratch_;
};
}  // namespace lkrv2
