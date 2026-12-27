/*
 * One smoothing step of the surface density, shared by surfpack.wgsl and surfstore.wgsl. Needs `params` and
 * `densityIn`.
 */

/// Smoothed value of one voxel: 60 % of the way towards the mean of its six neighbours. `index` is its place in
/// memory.
fn smooth_at(voxel: vec3u, index: u32) -> f32 {
  let strideY = params.surfaceSize.x;
  let strideZ = params.surfaceSize.x * params.surfaceSize.y;
  let own = densityIn[index];

  // At the border of the grid some neighbours are missing, so nothing is changed.
  if (any(voxel == vec3u(0)) || any(voxel == params.surfaceSize - 1u)) {
    return own;
  }

  return
    mix(
      own,
      (densityIn[index - 1u]
        + densityIn[index + 1u]
        + densityIn[index - strideY]
        + densityIn[index + strideY]
        + densityIn[index - strideZ]
        + densityIn[index + strideZ]) / 6.0,
      0.6,
    );
}
