/*
 * Deep water without particles.
 *
 * In a PIC or APIC step a particle takes its velocity and gradient anew from the grid, so all it remembers is where it
 * is. Far below the surface not even that matters: cells are full, and the particles are just random sample points with
 * which the grid's velocity is carried along. For evenly spread particles the mean result can be written down. Along
 * one axis, going to an APIC particle, moving, and back to the grid equals Catmull-Rom interpolation of the old
 * velocity at the place the water came from. So one look-up per face replaces eight particles per cell.
 *
 * A band of cells below the surface keeps its particles. How the two meet:
 *   layers.wgsl   decides which cells are deep
 *   refill.wgsl   creates the particles that deep water sends into the band
 *   g2p.wgsl      removes particles that enter deep cells
 *
 * begin    first kernel of a step: resets the particle counts of the last one; deep cells count as full
 * advect   after p2g.wgsl: adds the mass and momentum of deep water to the grid. gridVelocity is still the old one
 * exchange after project.wgsl: moves water between deep cells, so that each knows how much it holds
 *
 * The derivation ignores that particles also average a little across diagonals. tools/ compares both on real states;
 * the best match is between linear and Catmull-Rom interpolation, see deepSharpness.
 */

@group(0) @binding(0) var<uniform> params: Params;
/// Final velocities of the previous step. Read through gather.wgsl.
@group(0) @binding(1) var<storage, read> gridVelocity: array<vec4f>;
@group(0) @binding(2) var<storage, read> solidDistance: array<f32>;
/// Sums from p2g.wgsl: 3 masses, then 3 momenta per cell.
@group(0) @binding(3) var<storage, read_write> gridSums: array<i32>;
@group(0) @binding(4) var<storage, read_write> cellCounts: array<u32>;
@group(0) @binding(5) var<storage, read_write> layers: array<atomic<u32>>;
/// xyz: open fraction of the lower faces.
@group(0) @binding(6) var<storage, read> openFractions: array<vec4f>;

@compute @workgroup_size(4, 4, 8)
fn begin(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = listed_cell(workgroup, local);
  if (any(cell >= params.gridSize)) {
    return;
  }
  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;
  let state = atomicLoad(&layers[index]);
  cellCounts[index] = select(0u, DEEP | u32(clamp(2048 + excess_of(state), 1, 65535)), (state & DEEP) != 0u);
}

/// One velocity component at a position in cells relative to its own faces, Catmull-Rom without the products of
/// different axes: linear interpolation, minus a share of the curvature along each axis.
fn sample_sharp(position: vec3f, axis: u32) -> f32 {
  let smooth_value = sample_face_velocity(position, axis).w;
  if (smooth_value > 1e8) {
    return smooth_value;
  }
  var shift = vec3f(0.5);
  shift[axis] = 0.0;
  let gridPosition = position * params.invDx - shift;
  if (any(gridPosition < vec3f(1)) || any(gridPosition >= vec3f(params.gridSize) - 3.0)) {
    return smooth_value;
  }
  let base = vec3u(gridPosition);
  let f = gridPosition - vec3f(base);
  let strides = vec3u(params.gridSize.z, params.gridSize.x * params.gridSize.z, 1u);
  let index = (base.y * params.gridSize.x + base.x) * params.gridSize.z + base.z;
  let final_bit = 8u << axis;

  var correction = 0.0;
  for (var a = 0u; a < 3u; a++) {
    let b = (a + 1u) % 3u;
    let c = (a + 2u) % 3u;
    let t = f[a];
    // Curvature at the two nodes along this axis counts by these weights.
    let near = 0.5 * t * (1.0 - t) * (1.0 - t);
    let far = 0.5 * t * t * (1.0 - t);
    var sum = 0.0;
    var usable = true;
    // The four grid lines around the point that run along this axis.
    for (var n = 0u; n < 4u; n++) {
      let line = index + (n & 1u) * strides[b] + (n >> 1u) * strides[c];
      let weight = select(1.0 - f[b], f[b], (n & 1u) != 0u) * select(1.0 - f[c], f[c], (n >> 1u) != 0u);
      let v0 = gridVelocity[line - strides[a]];
      let v1 = gridVelocity[line];
      let v2 = gridVelocity[line + strides[a]];
      let v3 = gridVelocity[line + 2u * strides[a]];
      usable = usable && (u32(v0.w) & u32(v1.w) & u32(v2.w) & u32(v3.w) & final_bit) != 0u;
      sum += weight * (near * (v0[axis] - 2.0 * v1[axis] + v2[axis]) + far * (v1[axis] - 2.0 * v2[axis] + v3[axis]));
    }
    // Next to rock, where not all of them are known, the linear value has to do.
    correction += select(0.0, sum, usable);
  }
  return smooth_value - params.deepSharpness * correction;
}

@compute @workgroup_size(4, 4, 8)
fn advect(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = listed_cell(workgroup, local);
  if (any(cell >= params.gridSize) || any(cell < vec3u(1))) {
    return;
  }
  let strides = vec3u(params.gridSize.z, params.gridSize.x * params.gridSize.z, 1u);
  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;
  let here = cellCounts[index];

  for (var axis = 0u; axis < 3u; axis++) {
    // Faces of deep cells
    if (((here | cellCounts[index - strides[axis]]) & DEEP) == 0u) {
      continue;
    }
    // Eight particles per cell give each face a mass of 8. Whatever particles have not brought is deep water.
    let missing = 8 * 65536 - gridSums[index * 6u + axis];
    if (missing <= 0) {
      continue;
    }

    var center = vec3f(0.5);
    center[axis] = 0.0;
    let position = (vec3f(cell) + center) * params.dx;
    var velocity = wave_velocity(position)[axis] * wave_band(position.xy); // for the very first step

    // Where was this water one step ago? Midpoint rule, as in g2p.wgsl.
    let v = sample_velocity(position, vec3f(1e9));
    if (v.x < 1e8) {
      let halfway = sample_velocity(position - 0.5 * params.dt * v, v);
      let sharp = sample_sharp(position - params.dt * halfway, axis);
      velocity = select(v[axis], sharp, sharp < 1e8);
    }
    gridSums[index * 6u + axis] += missing;
    gridSums[index * 6u + 3u + axis] += i32(f32(missing) * velocity);
  }
}

/// Water that crosses a face in this step, in 1/256 of a particle, positive towards larger coordinates. `lower` and
/// `upper` are the cells on its two sides. Zero unless both were and stay deep: elsewhere particles do it.
fn crossing(lower: u32, upper: u32, axis: u32) -> i32 {
  let both = DEEP | WAS_DEEP;
  if ((atomicLoad(&layers[lower]) & atomicLoad(&layers[upper]) & both) != both) {
    return 0;
  }
  let share = gridVelocity[upper][axis] * params.dt * params.invDx * openFractions[upper][axis];
  // Water that just fills cells, plus the excess of the side the flow comes from. Only the excess needs a limit for
  // stability; limiting all of it would put the accounts out of balance with the flow.
  let source = select(cellCounts[upper], cellCounts[lower], share > 0.0);
  let excess = f32(source & 0xffffu) - 2048.0;
  return i32(round(share * 2048.0 + clamp(share, -0.3, 0.3) * excess));
}

@compute @workgroup_size(4, 4, 8)
fn exchange(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = listed_cell(workgroup, local);
  if (any(cell >= params.gridSize - 1u) || any(cell < vec3u(1))) {
    return;
  }
  let strides = vec3u(params.gridSize.z, params.gridSize.x * params.gridSize.z, 1u);
  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;
  var gain = 0;
  for (var axis = 0u; axis < 3u; axis++) {
    gain += crossing(index - strides[axis], index, axis) - crossing(index, index + strides[axis], axis);
  }
  if (gain != 0) {
    // Two's complement makes this right for negative numbers too; the excess is far from both ends of its range.
    atomicAdd(&layers[index], bitcast<u32>(gain * 256));
  }
}
