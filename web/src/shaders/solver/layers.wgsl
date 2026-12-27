/*
 * Decides which water is deep. Runs after fill.wgsl.
 *
 * Every water cell gets a number: 1 next to air, 2 behind that, and so on. It is found from the neighbours' numbers of
 * the last step, so news travels one cell per step, which is faster than the surface moves. Cells far enough down are
 * deep and need no particles (deep.wgsl).
 */

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(2) var<storage, read> fillLevels: array<f32>;
@group(0) @binding(3) var<storage, read> openFractions: array<vec4f>;
/// Lowest 8 bits: the number. DEEP: the cell is deep. WAS_DEEP: it was in the last step.
@group(0) @binding(4) var<storage, read_write> layers: array<u32>;

@compute @workgroup_size(4, 4, 8)
fn main(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = listed_cell(workgroup, local);
  if (any(cell >= params.gridSize)) {
    return;
  }
  let strides = array(params.gridSize.z, params.gridSize.x * params.gridSize.z, 1u);
  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;
  let wasDeep = (cellCounts[index] & DEEP) != 0u;
  let open = openFractions[index].w;

  // Air, by the same rule as in matrix.wgsl. Rock has no number; its neighbours do not look at it.
  if (open == 0.0 || (cellCounts[index] == 0u && fillLevels[index] <= 0.85)) {
    layers[index] = 0u;
    return;
  }

  var nearest = 30u;
  for (var axis = 0u; axis < 3u; axis++) {
    if (cell[axis] > 0u && openFractions[index - strides[axis]].w > 0.0) {
      nearest = min(nearest, layers[index - strides[axis]] & 255u);
    }
    if (cell[axis] < params.gridSize[axis] - 1u && openFractions[index + strides[axis]].w > 0.0) {
      nearest = min(nearest, layers[index + strides[axis]] & 255u);
    }
  }
  let layer = nearest + 1u;

  // A cell becomes deep one layer further down than it stops being deep, so that it does not flip all the time. It
  // must be full: a sparse one would gain water. Next to rock the fill level says little.
  var deep = params.bandDepth > 0u && layer > params.bandDepth;
  if (!wasDeep) {
    deep = deep && layer > params.bandDepth + 1u && (open < 0.99 || fillLevels[index] > 0.9);
  }
  layers[index] = layer | select(0u, DEEP, deep) | select(0u, WAS_DEEP, wasDeep);
}
