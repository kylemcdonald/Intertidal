/*
 * How full each cell is, from the number of particles in it. Runs after p2g.wgsl.
 *
 * The pressure solve takes the water surface to be where this level crosses 0.5, and whitewater uses it to tell air
 * from water. A raw particle count jumps around, so it is smoothed.
 */

@group(0) @binding(0) var<uniform> params: Params;
/// Liquid particles in each cell.
@group(0) @binding(1) var<storage, read> cellCounts: array<u32>;
/// Open fractions of the cells; only w, the open volume, is used here.
@group(0) @binding(2) var<storage, read> openFractions: array<vec4f>;
/// Output: smoothed fill level. 0 is air, 1 is a full cell.
@group(0) @binding(3) var<storage, read_write> fillLevels: array<f32>;

/// Fill level of one cell before smoothing. Cells outside the grid take the value at its edge. A cell that is mostly
/// rock can hold few particles, so next to a wall the average would drop and the wall would read as a free surface.
/// Half of the buried volume therefore counts as liquid.
fn raw_fill(cell: vec3i) -> f32 {
  let inside = vec3u(clamp(cell, vec3i(0), vec3i(params.gridSize) - 1));
  let index = (inside.y * params.gridSize.x + inside.x) * params.gridSize.z + inside.z;
  if ((cellCounts[index] & DEEP) != 0u) {
    return min(count_of(cellCounts[index]) / PARTICLES_PER_CELL, 2.0);
  }
  let open = openFractions[index].w;
  return min(f32(cellCounts[index]) / PARTICLES_PER_CELL, 2.0) + select(0.0, 0.5 * (1.0 - open), open < 0.5);
}

/// Average over the 3 x 3 x 3 neighbours with weights 1-2-1 along each axis, which add up to 64.
@compute @workgroup_size(4, 4, 8)
fn main(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = listed_cell(workgroup, local);
  if (any(cell >= params.gridSize)) {
    return;
  }

  var sum = 0.0;
  for (var i = 0; i < 27; i++) {
    let offset = vec3i(i % 3, i / 3 % 3, i / 9) - 1;
    let weight = 2 - abs(offset);
    sum += raw_fill(vec3i(cell) + offset) * f32(weight.x * weight.y * weight.z);
  }
  fillLevels[(cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z] = sum / 64.0;
}
