/*
 * Second smoothing pass, like surfpack.wgsl, for graphics cards that can write textures with one half float per texel.
 *
 * When:   once per drawn frame, on listed blocks, after surfblur.wgsl.
 * Input:  densityIn. Output: densityOut in full precision for later kernels, and the texture the renderer reads.
 * Only blocks near water are written. The other way copies the whole volume, over 100 MB at the highest level of
 * detail, in every frame.
 */

/// Simulation parameters (common.wgsl).
@group(0) @binding(0) var<uniform> params: Params;
/// Density after the first pass, one value per voxel, x fastest.
@group(0) @binding(1) var<storage, read> densityIn: array<f32>;
/// The finished density.
@group(0) @binding(2) var<storage, read_write> densityOut: array<f32>;
/// The same for the renderer.
@group(0) @binding(3) var surfaceOutput: texture_storage_3d<r16float, write>;

@compute @workgroup_size(8, 8, 4)
fn main(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let voxel = block_origin(workgroup) + local;
  if (any(voxel >= params.surfaceSize)) {
    return;
  }
  let index = (voxel.z * params.surfaceSize.y + voxel.y) * params.surfaceSize.x + voxel.x;
  let density = smooth_at(voxel, index);
  densityOut[index] = density;
  textureStore(surfaceOutput, voxel, vec4f(density, 0.0, 0.0, 1.0));
}
