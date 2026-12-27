/*
 * Walks over the blocks of 4 x 4 x 8 cells near water instead of the whole grid. Joined in front of grid kernels with
 * that workgroup size; one workgroup then handles one block of the list from waterblocks.wgsl.
 */

/// Lengths of the red and the black row list, number of listed blocks, unused; then the blocks, packed as x, y, z with
/// 10 bits each.
@group(1) @binding(0) var<storage, read> rowCounts: array<u32>;

/// Cell of an invocation. Outside the grid for workgroups past the end of the list, which every kernel skips.
fn listed_cell(workgroup: vec3u, local: vec3u) -> vec3u {
  if (workgroup.x >= rowCounts[2]) {
    return vec3u(0xffffu);
  }
  let block = rowCounts[4u + workgroup.x];
  return vec3u(block & 1023u, (block >> 10u) & 1023u, block >> 20u) * vec3u(4, 4, 8) + local;
}
