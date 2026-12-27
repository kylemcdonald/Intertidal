/*
 * Solves the pressure equations from matrix.wgsl: one half sweep of red-black successive over-relaxation (SOR).
 *
 * sim.ts runs this many times per step, for red and black cells in turn. Each pass sets the pressure of every cell of
 * one colour to what its equation asks for, given the present pressure of its neighbours, and then overshoots a
 * little. Neighbours always have the other colour, so all cells of a pass can be updated at once and in place.
 *
 * The number of sweeps is fixed. A small error remains; the drift correction in matrix.wgsl keeps it from adding up.
 */

/// Equation of one cell, see matrix.wgsl.
struct Row {
  /// Index of the cell.
  cell: u32,
  /// Right-hand side, m/s.
  rhs: f32,
  /// 1 / diagonal.
  inverseDiagonal: f32,
  /// Couplings to the neighbours at -x, -y, -z, +x, +y, +z.
  weights: array<f32, 6>,
}

/// What this pass does.
struct Sweep {
  /// Over-relaxation factor: 1 is plain Gauss-Seidel, values towards 2 carry corrections across the grid faster.
  omega: f32,
  /// 0 updates the red cells, 1 the black ones.
  color: u32,
  pad0: f32,
  pad1: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
/// Red rows in the first half, black rows in the second.
@group(0) @binding(1) var<storage, read> matrixRows: array<Row>;
/// Pressure of every cell, scaled to m/s. Improved in place.
@group(0) @binding(2) var<storage, read_write> pressure: array<f32>;
/// Length of the two lists.
@group(0) @binding(3) var<storage, read> rowCounts: array<u32>;
@group(0) @binding(4) var<uniform> sweep: Sweep;

/// Update one cell. Dispatched indirectly for as many rows as there are (args.wgsl).
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= rowCounts[sweep.color]) {
    return;
  }

  let row = matrixRows[sweep.color * (arrayLength(&matrixRows) / 2u) + id.x];
  let index = row.cell;
  let strideX = params.gridSize.z;
  let strideY = params.gridSize.x * params.gridSize.z;

  let old = pressure[index];
  // Air and rock have weight 0, so it does not matter what is stored there.
  let neighbours =
    row.weights[0] * pressure[index - strideX]
      + row.weights[1] * pressure[index - strideY]
      + row.weights[2] * pressure[index - 1u]
      + row.weights[3] * pressure[index + strideX]
      + row.weights[4] * pressure[index + strideY]
      + row.weights[5] * pressure[index + 1u];

  // (rhs + neighbours) / diagonal solves this one equation. Go omega times as far from the old value.
  pressure[index] = old + sweep.omega * ((row.rhs + neighbours) * row.inverseDiagonal - old);
}
