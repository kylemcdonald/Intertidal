/*
 * Builds the pressure equations. Runs after gridupdate.wgsl, before the sweeps in sor.wgsl.
 *
 * Water does not compress, so as much must flow out of a cell as flows in. The velocities from gridupdate.wgsl do not
 * respect that yet. We look for a pressure in every water cell whose differences push the flow into balance:
 *
 *     sum over the 6 faces of  open * (p - p_neighbour)  =  -divergence
 *
 * `open` is the open fraction of the face, so rock blocks both flow and pressure. The pressure is scaled by
 * dt / (density * dx), which leaves it in m/s: project.wgsl can subtract differences from velocities directly.
 *
 * Neighbours come in three kinds. Water adds its own pressure as an unknown. Rock adds nothing: no flow crosses it.
 * Air has pressure zero, but not at the centre of the neighbour: at the water surface, which lies somewhere in
 * between. This is the ghost fluid method (Enright et al. 2003, Gibou et al. 2002), and it keeps the surface from
 * showing cell steps.
 *
 * Cells are coloured like a chessboard. A cell only depends on neighbours of the other colour, so sor.wgsl can update
 * all cells of a colour at the same time. Each active cell becomes one row in the red or the black list that holds
 * everything the solver needs, so solving reads memory in order.
 */

/// Equation of one cell.
struct Row {
  /// Index of the cell.
  cell: u32,
  /// Right-hand side: how much the pressure has to correct, m/s.
  rhs: f32,
  /// 1 / diagonal.
  inverseDiagonal: f32,
  /// Couplings to the neighbours at -x, -y, -z, +x, +y, +z. 0 for air and rock.
  weights: array<f32, 6>,
}

@group(0) @binding(0) var<uniform> params: Params;
/// Velocity on the lower faces of each cell, m/s.
@group(0) @binding(1) var<storage, read> gridVelocity: array<vec4f>;
/// xyz: open fraction of the lower faces; w: open volume.
@group(0) @binding(2) var<storage, read> openFractions: array<vec4f>;
/// Smoothed fill level, 0 air to 1 full.
@group(0) @binding(3) var<storage, read> fillLevels: array<f32>;
/// Particles in each cell.
@group(0) @binding(4) var<storage, read> cellCounts: array<u32>;
/// Output: 1 where pressure is solved for, 0 elsewhere.
@group(0) @binding(5) var<storage, read_write> activeCells: array<u32>;
/// Pressure. Values of the last step stay as the first guess, others are set to zero.
@group(0) @binding(6) var<storage, read_write> pressure: array<f32>;
/// Output: the red list in the first half, the black list in the second.
@group(0) @binding(7) var<storage, read_write> matrixRows: array<Row>;
/// Output: length of the red and of the black list. Zeroed before. Behind them the blocks to visit, see
/// waterblock.wgsl. This is the same buffer, bound for writing.
@group(0) @binding(8) var<storage, read_write> rowCounts: array<atomic<u32>>;

/// Sum of the open fractions of all six faces. The upper faces are the lower faces of the next cells. 0 means that
/// the cell is closed off by rock.
fn open_face_sum(index: u32, strides: vec3u) -> f32 {
  return
    dot(openFractions[index].xyz, vec3f(1))
      + openFractions[index + strides.x].x
      + openFractions[index + strides.y].y
      + openFractions[index + strides.z].z;
}

/// False for the outermost layer of cells, which acts as a wall.
fn is_inner_cell(cell: vec3u) -> bool {
  return all(cell >= vec3u(1)) && all(cell < params.gridSize - 1u);
}

/// What a cell is made of: 0 air, 1 water, 2 rock or wall.
/// A cell without particles still counts as water when its surroundings are nearly full. Such a gap is chance, and
/// calling it air would let the water collapse into it.
fn cell_kind(cell: vec3u, index: u32, strides: vec3u) -> u32 {
  if (!is_inner_cell(cell)) {
    return 2u;
  }
  if (open_face_sum(index, strides) == 0.0) {
    return 2u;
  }
  return select(0u, 1u, cellCounts[index] > 0u || fillLevels[index] > 0.85);
}

/// The row built by this invocation.
var<private> row: Row;

/// Fills `row` and returns true for a cell that takes part in the solve.
fn build_row(cell: vec3u) -> bool {
  if (any(cell >= params.gridSize)) {
    return false;
  }

  let strides = vec3u(params.gridSize.z, params.gridSize.x * params.gridSize.z, 1u);
  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;

  // Assume the cell is inactive, but remember its last pressure.
  activeCells[index] = 0u;
  let lastPressure = pressure[index];
  pressure[index] = 0.0;

  // Most cells are plain air. The first test repeats part of cell_kind(), to be done with them quickly.
  if ((cellCounts[index] == 0u && fillLevels[index] <= 0.85) || cell_kind(cell, index, strides) != 1u) {
    return false;
  }

  var lowerWeights = vec3f(0);
  var upperWeights = vec3f(0);
  var diagonal = 0.0;
  var divergence = 0.0;
  // Stays true if no neighbour is air.
  var inside = true;

  // A water cell at the surface may be less than half full. For the distance to the surface it counts as just above
  // it.
  let fill = max(fillLevels[index], 0.52);

  for (var axis = 0u; axis < 3u; axis++) {
    var unit = vec3u(0);
    unit[axis] = 1u;
    let stride = strides[axis];

    // Flow out through the upper face minus flow in through the lower one, each limited to the open part of its face.
    let lowerOpen = openFractions[index][axis];
    let upperOpen = openFractions[index + stride][axis];
    divergence += upperOpen * gridVelocity[index + stride][axis] - lowerOpen * gridVelocity[index][axis];

    let lowerKind = cell_kind(cell - unit, index - stride, strides);
    let upperKind = cell_kind(cell + unit, index + stride, strides);

    // Next to air the surface is where the fill level, taken to change linearly between the two centres, crosses 0.5.
    // Pressure drops to zero over that shorter distance, so the face counts for more: open / distance. The lower
    // limit of 0.15 cells keeps the system solvable. project.wgsl must use exactly the same distance.
    if (lowerKind == 1u) {
      diagonal += lowerOpen;
      lowerWeights[axis] = lowerOpen;
    } else if (lowerKind == 0u) {
      inside = false;
      diagonal += lowerOpen / clamp((fill - 0.5) / (fill - min(fillLevels[index - stride], 0.48)), 0.15, 1.0);
    }

    if (upperKind == 1u) {
      diagonal += upperOpen;
      upperWeights[axis] = upperOpen;
    } else if (upperKind == 0u) {
      inside = false;
      diagonal += upperOpen / clamp((fill - 0.5) / (fill - min(fillLevels[index + stride], 0.48)), 0.15, 1.0);
    }
  }

  // Practically no open face: nothing to solve.
  if (diagonal < 1e-4) {
    return false;
  }

  var rhs = -divergence;

  // Drift correction. Particles do not follow the flow exactly, so over time some cells get crowded and others empty.
  // A crowded cell asks for a little outflow and an empty one for inflow, which holds the volume. Done only away from
  // the surface, where a cell that is not full is perfectly normal.
  if (inside) {
    let open = openFractions[index].w;

    // Next to rock the smoothed level is not reliable, so there only clear crowding counts: more than 1.35 times the
    // particles that the open part of the cell should hold.
    // Deep cells count as if they were not partly rock, so for them the same rule reads differently.
    let deep = (cellCounts[index] & DEEP) != 0u;
    let held = count_of(cellCounts[index]) - select(0.0, PARTICLES_PER_CELL * (1.0 - open), deep);
    let excess =
      select(max(held / (PARTICLES_PER_CELL * max(open, 0.3)) - 1.35, 0.0), fillLevels[index] - 1.0, open > 0.99);
    // Correct 35 % per step, within limits. dx / dt turns the share of a cell into a velocity.
    rhs += clamp(0.35 * excess, -0.03, 0.20) * params.dx / params.dt;
  }

  activeCells[index] = 1u;
  // The flow changes little from step to step, so the last pressure is a good start and saves many sweeps.
  pressure[index] = lastPressure;
  row =
    Row(
      index,
      rhs,
      1.0 / diagonal,
      array(lowerWeights.x, lowerWeights.y, lowerWeights.z, upperWeights.x, upperWeights.y, upperWeights.z),
    );
  return true;
}

/// Number of red and black rows this workgroup has built.
var<workgroup> found: array<atomic<u32>, 2>;
/// First the number of blocks and the block of this workgroup, later where its rows start in the two lists.
var<workgroup> first: vec2u;

/// Rows of one workgroup go into the lists together: cells that are close in space stay close in memory.
@compute @workgroup_size(4, 4, 8)
fn main(
  @builtin(workgroup_id) workgroup: vec3u,
  @builtin(local_invocation_id) local: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
) {
  if (localIndex == 0u) {
    first = vec2u(atomicLoad(&rowCounts[2]), atomicLoad(&rowCounts[4u + workgroup.x]));
  }
  let listed = workgroupUniformLoad(&first);
  if (workgroup.x >= listed.x) {
    return;
  }
  let cell = vec3u(listed.y & 1023u, (listed.y >> 10u) & 1023u, listed.y >> 20u) * vec3u(4, 4, 8) + local;
  let isActive = build_row(cell);
  let color = (cell.x + cell.y + cell.z) & 1u;

  // Number the rows within the workgroup.
  var slot = 0u;
  if (isActive) {
    slot = atomicAdd(&found[color], 1u);
  }
  workgroupBarrier();

  // One invocation reserves space in the lists for all of them.
  if (localIndex == 0u) {
    first = vec2u(atomicAdd(&rowCounts[0], atomicLoad(&found[0])), atomicAdd(&rowCounts[1], atomicLoad(&found[1])));
  }

  let base = workgroupUniformLoad(&first);
  let listLength = arrayLength(&matrixRows) / 2u;
  let i = base[color] + slot;
  if (isActive && i < listLength) {
    matrixRows[color * listLength + i] = row;
  }
}
