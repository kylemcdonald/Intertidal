/*
 * Turns deep water (deep.wgsl) into particles where it enters the band below the surface. Runs before g2p.wgsl, which
 * then moves the new particles like all others.
 *
 * A cell that stops being deep gets its eight particles back. Deep cells close to the band also draw eight sample
 * points each, and those that will leave deep water during this step become particles.
 */

struct Particle {
  /// Metres. x <= 0 marks an unused slot.
  position: vec3f,
  id: u32,
}

/// See g2p.wgsl.
struct Motion {
  velocity: vec3f,
  vxDx: f32,
  vxDyz: vec2f,
  vyDxy: vec2f,
  vyDz: f32,
  vzDx: f32,
  vzDyz: vec2f,
}

/// Stack of unused particle slots.
struct FreeSlots {
  count: atomic<i32>,
  slots: array<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> gridVelocity: array<vec4f>;
@group(0) @binding(3) var<storage, read> solidDistance: array<f32>;
@group(0) @binding(4) var<storage, read_write> layers: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> freeSlots: FreeSlots;
@group(0) @binding(6) var<storage, read_write> motions: array<Motion>;

@compute @workgroup_size(4, 4, 8)
fn main(@builtin(workgroup_id) workgroup: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = listed_cell(workgroup, local);
  if (any(cell >= params.gridSize - 1u) || any(cell < vec3u(1))) {
    return;
  }
  let index = (cell.y * params.gridSize.x + cell.x) * params.gridSize.z + cell.z;
  let state = atomicLoad(&layers[index]);
  // Cells that have just become deep still have their particles.
  if ((state & WAS_DEEP) == 0u) {
    return;
  }
  let deep = (state & DEEP) != 0u;
  if (deep && (state & 255u) > params.bandDepth + 3u) {
    return;
  }

  // As many as the cell holds: one or more in each eighth.
  let held = f32(8 * 256 + excess_of(state)) / 256.0;
  let count = u32(clamp(held + hash1(index ^ (params.stepIndex * 7919u)), 0.0, 128.0));
  for (var n = 0u; n < count; n++) {
    // One point at a random place in each eighth of the cell, as in seed.wgsl.
    let hash = hash3(i32(index), i32(n) + 8, i32(params.stepIndex));
    let random = vec3f(vec3u(hash & 1023u, (hash >> 10u) & 1023u, hash >> 22u)) / 1024.0;
    let position = (vec3f(cell) + (vec3f(vec3u(n & 1u, (n >> 1u) & 1u, (n >> 2u) & 1u)) + random) * 0.5) * params.dx;
    if (sample_solid(position) < 0.1 * params.dx) {
      continue;
    }
    let velocity = sample_velocity(position, vec3f(0));
    if (deep) {
      let target_cell =
        vec3u(clamp((position + velocity * params.dt) * params.invDx, vec3f(1), vec3f(params.gridSize) - 2.0));
      let there = (target_cell.y * params.gridSize.x + target_cell.x) * params.gridSize.z + target_cell.z;
      // Between two cells that were and stay deep, `exchange` in deep.wgsl moves the water.
      if ((atomicLoad(&layers[there]) & (DEEP | WAS_DEEP)) == (DEEP | WAS_DEEP)) {
        continue;
      }
    }

    let top = atomicSub(&freeSlots.count, 1) - 1;
    if (top < 0) {
      atomicAdd(&freeSlots.count, 1);
      return;
    }
    if (deep) {
      atomicSub(&layers[index], EXCESS_PARTICLE);
    }
    let slot = freeSlots.slots[top];
    particles[slot] = Particle(position, hash);
    motions[slot] = Motion(velocity, 0.0, vec2f(0), vec2f(0), 0.0, 0.0, vec2f(0));
  }
}
