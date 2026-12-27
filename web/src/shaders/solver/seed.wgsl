/*
 * Creates liquid particles. Runs in three ways:
 *   reset          marks all slots as unused (on every restart)
 *   main, INIT on  fills the inlet with calm water (on every restart, after reset)
 *   main           tops up the wave band in every step, after g2p.wgsl
 */

/// Where a liquid particle is. Kept apart from Motion because most kernels need only one of the two.
struct Particle {
  /// Metres. x <= 0 marks an unused slot.
  position: vec3f,
  /// Random number that stays with the particle for life.
  id: u32,
}

/// Velocity of a particle and how it changes around the particle (the APIC matrix). The gradient has one row per
/// velocity component; vxDyz, for example, holds d(vx)/dy and d(vx)/dz. The odd split fits the 16-byte alignment of
/// vec3f, so that nothing is wasted on padding.
struct Motion {
  /// m/s
  velocity: vec3f,
  /// All gradients in 1/s.
  vxDx: f32,
  vxDyz: vec2f,
  vyDxy: vec2f,
  vyDz: f32,
  vzDx: f32,
  vzDyz: vec2f,
}

/// Stack of unused particle slots.
struct FreeSlots {
  /// How many there are.
  count: atomic<i32>,
  /// Their indices. The next one to use is slots[count - 1].
  slots: array<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
/// New particles are written here.
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
/// Signed distance to the rock, metres.
@group(0) @binding(2) var<storage, read> solidDistance: array<f32>;
/// w: open fraction of a cell's volume.
@group(0) @binding(3) var<storage, read> openFractions: array<vec4f>;
/// Particles in each cell, as counted at the start of the step.
@group(0) @binding(4) var<storage, read_write> cellCounts: array<u32>;
/// Slots for new particles are taken from here.
@group(0) @binding(5) var<storage, read_write> freeSlots: FreeSlots;
@group(0) @binding(6) var<storage, read_write> motions: array<Motion>;
/// Which cells are deep, see layers.wgsl. Set here at the start only.
@group(0) @binding(7) var<storage, read_write> layers: array<u32>;

/// True for the pipeline that fills the inlet at the start.
override INIT: bool = false;

/// Put `count` particles into a cell, moving with `waveShare` times the velocity of the incoming waves.
fn spawn(cell: vec3u, cellIndex: u32, count: u32, waveShare: f32) {
  for (var n = 0u; n < count; n++) {
    // Three random numbers from one hash, 10 bits each.
    let hash = hash3(i32(cellIndex), i32(n), i32(params.stepIndex));
    let random = vec3f(vec3u(hash & 1023u, (hash >> 10u) & 1023u, hash >> 22u)) / 1024.0;

    // Jittered sampling: one particle at a random place in each eighth of the cell. That spreads them far more evenly
    // than eight random points would, yet leaves no pattern.
    let position = (vec3f(cell) + (vec3f(vec3u(n & 1u, (n >> 1u) & 1u, n >> 2u)) + random) * 0.5) * params.dx;

    // Not in rock. The nearest grid point is accurate enough for this.
    let corner = vec3u(position * params.invDx + 0.5);
    if (solidDistance[(corner.y * params.gridSize.x + corner.x) * params.gridSize.z + corner.z] < 0.1 * params.dx) {
      continue;
    }

    // Take a slot from the stack. If it is empty, undo that and stop.
    let top = atomicSub(&freeSlots.count, 1) - 1;
    if (top < 0) {
      atomicAdd(&freeSlots.count, 1);
      return;
    }

    let slot = freeSlots.slots[top];
    particles[slot] = Particle(position, hash);
    motions[slot] = Motion(wave_velocity(position) * waveShare, 0.0, vec2f(0), vec2f(0), 0.0, 0.0, vec2f(0));
  }
}

/// Decide for one cell whether it needs water.
@compute @workgroup_size(4, 4, 8)
fn main(
  @builtin(workgroup_id) workgroup: vec3u,
  @builtin(local_invocation_id) local: vec3u,
  @builtin(global_invocation_id) id: vec3u,
) {
  // The start visits all cells, later steps only those near water.
  var cell = id;
  if (!INIT) {
    cell = listed_cell(workgroup, local);
  }
  // Leave out the outermost layer, which acts as a wall.
  if (any(cell >= params.gridSize - 1u) || any(cell < vec3u(1))) {
    return;
  }

  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;
  let center = (vec2f(cell.xy) + 0.5) * params.dx;
  let band = wave_band(center);
  let top = f32(cell.z + 1u) * params.dx;

  // Start: flat water at sea level in the inlet, changing over to the shape of the waves in the band.
  if (INIT) {
    let depth = mix(SEA_LEVEL, wave_height(center), band) - top;
    if (openFractions[index].w > 0.0 && depth > 0.0) {
      if (params.bandDepth > 0u && depth > f32(params.bandDepth + 2u) * params.dx) {
        // The first step has no list of blocks yet that would set the count (`begin` in deep.wgsl).
        cellCounts[index] = DEEP | 2048u;
        layers[index] = DEEP | WAS_DEEP | pack_excess(0) | min(u32(depth * params.invDx) + 1u, 30u);
      } else {
        layers[index] = u32(depth * params.invDx) + 1u;
        spawn(cell, index, 8u, band);
      }
    }
    return;
  }

  // Later: only the outer part of the band, near or below the surface, and not in rock.
  if ((layers[index] & DEEP) != 0u || band < 0.55 || top > SEA_LEVEL + 0.25 || openFractions[index].w < 0.5) {
    return;
  }

  // Top up cells below the wave surface that have become sparse. Waiting until several are missing avoids adding one
  // particle here and there all the time. On a calm sea it reacts sooner.
  let count = cellCounts[index];
  if (f32(count) >= 5.0 + params.calm || top > wave_height(center)) {
    return;
  }
  spawn(cell, index, 8u - count, 1.0);
}

/// Mark every slot as unused and put all of them on the stack.
@compute @workgroup_size(256)
fn reset(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65536u;
  if (i >= params.maxParticles) {
    return;
  }
  particles[i].position = vec3f(-1);
  freeSlots.slots[i] = i;
  if (i == 0u) {
    atomicStore(&freeSlots.count, i32(params.maxParticles));
  }
}
