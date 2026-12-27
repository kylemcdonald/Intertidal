/*
 * Lists the blocks of 4 x 4 x 8 solver cells that hold water or touch it. Runs right after p2g.wgsl; the grid kernels
 * of the step then visit only those (waterblock.wgsl). Most of the grid is air or rock.
 *
 * Every kernel reaches at most one cell beyond a cell with water, so a block is listed when it or the layer of cells
 * around it holds any. Blocks that have just run dry are listed once more, which brings them back to rest.
 */

@group(0) @binding(0) var<uniform> params: Params;
/// Liquid particles in each cell; not zero in deep cells either.
@group(0) @binding(1) var<storage, read> cellCounts: array<u32>;
/// Per block: which of its cells hold water, as seen from the 27 directions of its neighbours. Bit 13 is the block.
@group(0) @binding(2) var<storage, read_write> waterSides: array<u32>;
/// 1 for blocks that were listed because of water last time.
@group(0) @binding(3) var<storage, read_write> waterBefore: array<u32>;
/// See waterblock.wgsl. The count is zeroed before.
@group(0) @binding(4) var<storage, read_write> rowCounts: array<atomic<u32>>;

const BLOCK = vec3u(4, 4, 8);

fn block_grid() -> vec3u {
  return (params.gridSize + BLOCK - 1u) / BLOCK;
}

fn block_index(block: vec3u) -> u32 {
  return (block.y * block_grid().x + block.x) * block_grid().z + block.z;
}

/// For each block, note towards which neighbours it has water in its outermost layer of cells.
@compute @workgroup_size(4, 4, 4)
fn mark(@builtin(global_invocation_id) block: vec3u) {
  if (any(block >= block_grid())) {
    return;
  }
  let low = block * BLOCK;
  let high = min(low + BLOCK, params.gridSize);
  var sides = 0u;
  for (var y = low.y; y < high.y; y++) {
    for (var x = low.x; x < high.x; x++) {
      for (var z = low.z; z < high.z; z++) {
        if (cellCounts[(y * params.gridSize.x + x) * params.gridSize.z + z] == 0u) {
          continue;
        }
        // Along each axis: always the middle, and one of the ends if the cell lies there.
        let local = vec3u(x, y, z) - low;
        let along =
          vec3u(2u) | select(vec3u(0), vec3u(1), local == vec3u(0)) | select(vec3u(0), vec3u(4), local == BLOCK - 1u);
        for (var n = 0u; n < 27u; n++) {
          let bits = vec3u(1u << (n % 3u), 1u << ((n / 3u) % 3u), 1u << (n / 9u));
          sides |= select(0u, 1u << n, all((along & bits) != vec3u(0)));
        }
      }
    }
  }
  waterSides[block_index(block)] = sides;
}

@compute @workgroup_size(4, 4, 4)
fn list(@builtin(global_invocation_id) block: vec3u) {
  if (any(block >= block_grid())) {
    return;
  }
  // A neighbour in direction n must have water on the side that faces back, which is direction 26 - n.
  var wet = false;
  for (var n = 0u; n < 27u; n++) {
    let other = vec3i(block) + vec3i(vec3u(n % 3u, (n / 3u) % 3u, n / 9u)) - 1;
    if (all(other >= vec3i(0)) && all(other < vec3i(block_grid()))) {
      wet = wet || (waterSides[block_index(vec3u(other))] & (1u << (26u - n))) != 0u;
    }
  }

  // The first step visits every block once, because values next to rock are not zero even without water.
  let index = block_index(block);
  if (wet || waterBefore[index] != 0u || params.stepIndex == 0u) {
    let slot = atomicAdd(&rowCounts[2], 1u);
    atomicStore(&rowCounts[4u + slot], block.x | (block.y << 10u) | (block.z << 20u));
  }
  waterBefore[index] = u32(wet);
}
