/*
 * The simulation: every GPU buffer it needs, and the order in which the compute shaders run on them.
 *
 * One call of `step()` advances the water by one time step `dt`:
 *
 *   1. sort        every few steps, particles that are close in space are moved close together in memory
 *   2. to grid     particles add their mass and momentum to the cells around them
 *   3. forces      gravity, incoming waves and the pointer change the grid velocity
 *   4. pressure    a linear system is built and solved, so that water neither piles up nor thins out
 *   5. to particles   the corrected grid velocity is handed back, and the particles move
 *   6. top up      new particles replace water that left through the open sides
 *   7. whitewater  spray, foam and bubbles are born, pushed around and removed
 *
 * `surface()` runs once per picture instead of once per step. It turns the particles into the smooth surface and the
 * lists of droplets, foam specks and bubbles that the renderer draws.
 *
 * The README explains the method; the shaders in `shaders/solver`, `shaders/whitewater` and `shaders/surface` hold it.
 */

import { Gpu, linear, type Kernel, type Resources } from '../core/gpu';
import { motionBlock, settings } from '../settings';
import { BLACK, BLOCKS, RED, Tally } from './tally';
import { START_TIME, writeWaves } from './waves';

type Vec3 = [number, number, number];

/** All compute shaders of the simulation, by name. */
export type Kernels = Record<string, Kernel>;

/** Size of the simulated box in metres: across, along the inlet, up. Same value as in shared/common.wgsl. */
export const DOMAIN = [2.076, 1.74, 0.876] as const;

/** What a level of detail costs and gives. */
export interface Quality {
  /** Edge of a grid cell in metres. */
  dx: number;
  /** Time step in seconds. Chosen so that a 60 Hz display at the film's half speed gets a whole number of steps. */
  dt: number;
  /** Room for this many liquid particles, if all of the water has them. */
  particles: number;
  /** Cells below the surface that keep their particles. Deeper water has none. 0: all water has particles. */
  band: number;
  /** Whitewater moves once in this many steps, by as many times dt. */
  whitewaterEvery: number;
  /** Steps between two sorts of the particles. New ones from deep water are out of order until then. */
  sortEvery: number;
  /** How sharply deep water carries its velocity along, fitted to what particles do (deep.wgsl). */
  sharpness: number;
  /** Room for liquid particles as a share of `particles`. Less is needed when deep water has none. */
  room: number;
  /** Room for this many spray, foam and bubble particles. */
  whitewater: number;
  /** Sweeps of the pressure solver per step. One sweep updates all red cells, then all black ones. */
  sweeps: number;
  /** Edge of a voxel of the rock volume in metres. */
  rockVoxel: number;
}

export const QUALITY = {
  low: {
    dx: 0.016,
    dt: 1 / 120,
    particles: 0.8e6,
    band: 4,
    whitewaterEvery: 1,
    sortEvery: 4,
    sharpness: 0.6,
    room: 0.8,
    whitewater: 0.7e6,
    sweeps: 16,
    rockVoxel: 0.0075,
  },
  medium: {
    dx: 0.012,
    dt: 1 / 120,
    particles: 1.9e6,
    band: 4,
    whitewaterEvery: 1,
    sortEvery: 4,
    sharpness: 0.6,
    room: 0.55,
    whitewater: 1.4e6,
    sweeps: 16,
    rockVoxel: 0.005,
  },
  high: {
    dx: 0.0095,
    dt: 1 / 240,
    particles: 3.7e6,
    band: 4,
    whitewaterEvery: 2,
    sortEvery: 4,
    sharpness: 0.6,
    room: 0.45,
    whitewater: 2.0e6,
    sweeps: 16,
    rockVoxel: 0.005,
  },
  ultra: {
    dx: 0.008,
    dt: 1 / 240,
    particles: 6.0e6,
    band: 4,
    whitewaterEvery: 2,
    sortEvery: 4,
    sharpness: 0.6,
    room: 0.4,
    whitewater: 2.6e6,
    sweeps: 16,
    rockVoxel: 0.005,
  },
} satisfies Record<string, Quality>;
export type QualityName = keyof typeof QUALITY;

/** The real-time grid is coarser than the film's and damps waves more. Slightly larger waves make up for it. */
const WAVE_GAIN = 1.25;

/** Factor of over-relaxation in the pressure solver: 1 is plain Gauss-Seidel, 2 is the limit of stability. */
const OVER_RELAXATION = 1.8;

/** Edge in metres of a cell of the flat map on which foam is counted. */
const FOAM_MAP_CELL = 0.006;

/** Radius in metres of the patch of water that the pointer stirs. */
const STIR_RADIUS = 0.07;

/** Kernels that walk over particles are dispatched in rows of this many, so capacities are rounded up to it. */
const PARTICLE_ROW = 65536;

// Bytes per element. These must match the structs in the shaders.
const PARAMS_BYTES = 704;
const PARTICLE_BYTES = 16; // position, id
const MOTION_BYTES = 48; // velocity, velocity gradient
const MATRIX_ROW_BYTES = 36; // cell, right-hand side, inverse diagonal, six couplings
const WHITEWATER_BYTES = 32; // position, life, velocity, kind and id
const MIST_BYTES = 32; // position, life, velocity, id

/** Slots for droplets of fine spray, the same at every level of detail. */
export const MAX_MIST = 2 * PARTICLE_ROW;
const DROP_BYTES = 32; // position, radius, velocity, id

// Longest lists the renderer is given.
const MAX_DROPS = 400_000;
const MAX_DOMES = 300_000;

// Where things sit in the parameter block, counted in 32-bit words. The order is that of `Params` in common.wgsl.
const PARAM_STEP_INDEX = 11;
const PARAM_FOAM_MAP_CELL = 14;
const PARAM_DT = 16;
const PARAM_TIME = 19;
const PARAM_POINTER = 24;
const PARAM_SETTINGS = 160;
const PARAM_NOMINAL_PARTICLES = 173;
const PARAM_BAND_DEPTH = 174;
const PARAM_DEEP_SHARPNESS = 175;

/** Number of cells in a grid. */
const cellCount = (size: readonly number[]) => size.reduce((product, n) => product * n, 1);

/** APIC liquid with cut-cell rock and a free-surface pressure solve, plus foam, spray and bubbles. */
export class Sim {
  /** Cells of the solver grid. */
  readonly gridSize: Vec3;
  /** Voxels of the drawn water surface, twice as fine as the solver grid. The first number is padded, see below. */
  readonly surfaceSize: Vec3;
  /** Cells of the coarse volume that holds bubble density and wetness, half as fine as the solver grid. */
  readonly volumeSize: Vec3;
  /** Cells of the flat map on which foam is counted. */
  readonly foamMapSize: [number, number];
  /** Edge of a surface voxel in metres. */
  readonly voxel: number;
  readonly maxParticles: number;
  readonly maxWhitewater: number;

  /** All buffers by the name they have in the shaders. `Gpu` binds them by that name. */
  readonly resources: Resources = {};
  /** Density of water for drawing: the surface is where it crosses a fixed value. */
  readonly surfaceTexture: GPUTexture;
  /** Highest and lowest density per block of 8³ voxels, so that rays can skip empty space. */
  readonly occupancyTexture: GPUTexture;
  /** Bubbles per volume, and how wet each place is. */
  readonly volumeTexture: GPUTexture;

  /** Simulated time in seconds. It starts below zero, before the first surge arrives. */
  time = START_TIME;
  /** Steps since the last restart. */
  steps = 0;
  /** What the pointer does to the water: where it is, how fast it moves, and how strongly it pulls the water along. */
  stir = { position: [0, 0, 0], velocity: [0, 0, 0], strength: 0 };

  /** Blocks of 4 x 4 x 8 cells, the unit in which a step visits the grid. */
  private readonly blockGrid: Vec3;
  private readonly blockCount: number;
  /** Bins of the particle sort: one per block of 4³ cells, and a last one for unused particles. */
  private readonly binCount: number;
  /** Recent numbers of pressure rows and blocks. */
  readonly tally: Tally;
  /** One small uniform per half sweep of the pressure solver. It holds the relaxation factor and the colour. */
  private readonly halfSweeps: GPUBuffer[];

  /** The parameter block as it is sent to the GPU, seen as floats and as whole numbers. */
  private readonly paramBytes = new ArrayBuffer(PARAMS_BYTES);
  private readonly paramFloats = new Float32Array(this.paramBytes);
  private readonly paramInts = new Uint32Array(this.paramBytes);

  /** The same block for the whitewater kernels, which take longer steps and count them on their own. */
  private whitewaterParams!: GPUBuffer;

  /** Everything that must be freed with this simulation. */
  private readonly owned: (GPUBuffer | GPUTexture)[] = [];
  private readonly textureViews = new WeakMap<GPUTexture, GPUTextureView>();

  private constructor(
    private readonly gpu: Gpu,
    private readonly kernels: Kernels,
    readonly quality: Quality,
  ) {
    const { dx, dt } = quality;

    // Grid sizes. The small constant keeps rounding noise from adding a cell where the box is an exact multiple of dx.
    this.gridSize = DOMAIN.map((length) => Math.ceil(length / dx - 1e-3)) as Vec3;
    this.blockGrid = this.gridSize.map((n, axis) => Math.ceil(n / [4, 4, 8][axis]!)) as Vec3;
    this.blockCount = cellCount(this.blockGrid);
    this.voxel = dx / 2;
    this.surfaceSize = this.gridSize.map((n) => n * 2) as Vec3;
    // Copying a buffer into a texture needs rows of a multiple of 256 bytes, which is 128 half floats.
    this.surfaceSize[0] = Math.ceil(this.surfaceSize[0] / 128) * 128;
    this.volumeSize = this.gridSize.map((n) => Math.ceil(n / 2)) as Vec3;
    this.foamMapSize = [Math.ceil(DOMAIN[0] / FOAM_MAP_CELL), Math.ceil(DOMAIN[1] / FOAM_MAP_CELL)];
    this.maxParticles = Math.ceil((quality.particles * quality.room) / PARTICLE_ROW) * PARTICLE_ROW;
    this.maxWhitewater = Math.ceil(quality.whitewater / PARTICLE_ROW) * PARTICLE_ROW;

    // The part of the parameter block that never changes. The zero is the step index, which `upload` fills in.
    this.paramInts.set([
      ...this.gridSize,
      this.maxParticles,
      ...this.surfaceSize,
      this.maxWhitewater,
      ...this.volumeSize,
      0,
      ...this.foamMapSize,
    ]);
    this.paramFloats.set([FOAM_MAP_CELL, dx, dt, 1 / dx, this.voxel, 0], PARAM_FOAM_MAP_CELL);
    this.paramFloats[PARAM_NOMINAL_PARTICLES] = Math.ceil(quality.particles / PARTICLE_ROW) * PARTICLE_ROW;
    this.paramInts[PARAM_BAND_DEPTH] = quality.band;
    this.paramFloats[PARAM_DEEP_SHARPNESS] = quality.sharpness;
    this.tally = new Tally(gpu);

    this.createParticleBuffers();
    this.binCount = cellCount(this.gridSize.map((n) => Math.ceil(n / 4))) + 1;
    this.createSortBuffers();
    this.createGridBuffers();
    this.createWhitewaterBuffers();
    this.createSurfaceBuffers();
    this.halfSweeps = this.createHalfSweeps();

    this.surfaceTexture = this.createVolume(
      'surface',
      this.surfaceSize,
      'r16float',
      gpu.storesHalf ? GPUTextureUsage.STORAGE_BINDING : GPUTextureUsage.COPY_DST,
    );
    this.occupancyTexture = this.createVolume(
      'occupancy',
      this.surfaceSize.map((n) => Math.ceil(n / 8)) as Vec3,
      'rgba16float',
      GPUTextureUsage.STORAGE_BINDING,
    );
    this.volumeTexture = this.createVolume('volume', this.volumeSize, 'rgba16float', GPUTextureUsage.STORAGE_BINDING);
  }

  /** Create a storage buffer and register it under the name the shaders use. */
  private createBuffer(name: string, bytes: number, usage = 0): void {
    const buffer = this.gpu.buffer(name, bytes, usage);
    this.owned.push(buffer);
    this.resources[name] = buffer;
  }

  private createParticleBuffers(): void {
    const params = this.gpu.uniform('params', PARAMS_BYTES);
    this.owned.push(params);
    this.resources.params = params;
    this.whitewaterParams = this.gpu.uniform('whitewater params', PARAMS_BYTES);
    this.owned.push(this.whitewaterParams);

    this.createBuffer('particles', this.maxParticles * PARTICLE_BYTES);
    // Velocity is kept apart from position: many kernels only need the position, and then read a quarter of the memory.
    this.createBuffer('motions', this.maxParticles * MOTION_BYTES);
    // A stack of unused particle slots: first how many there are, then their numbers.
    this.createBuffer('freeSlots', (this.maxParticles + 4) * 4);
  }

  private createSortBuffers(): void {
    // Sorting copies from one pair of buffers to the other, and then they swap roles.
    this.createBuffer('sortedParticles', this.maxParticles * PARTICLE_BYTES);
    this.createBuffer('sortedMotions', this.maxParticles * MOTION_BYTES);

    // Bins are summed up in groups of 256. Both buffers are rounded up to whole workgroups.
    const groups = Math.ceil(this.binCount / 256);
    this.createBuffer('binCounts', Math.ceil(groups / 4) * 4096);
    this.createBuffer('binSums', Math.ceil(groups / 4) * 16);
  }

  private createGridBuffers(): void {
    const cells = cellCount(this.gridSize);

    this.createBuffer('gridSums', cells * 24); // mass and momentum on the three lower faces, as whole numbers
    this.createBuffer('cellCounts', cells * 4); // liquid particles per cell
    this.createBuffer('fillLevels', cells * 4); // smoothed share of the cell that is water
    this.createBuffer('solidDistance', cells * 4); // distance to rock at the lower corner, negative inside
    this.createBuffer('openFractions', cells * 16); // share of each lower face, and of the cell, that is not rock
    this.createBuffer('gridVelocity', cells * 16); // velocity on the lower faces, and which of them can be trusted
    this.createBuffer('activeCells', cells * 4); // 1 where pressure is solved
    this.createBuffer('pressure', cells * 4); // kept between steps: the last solution is a good first guess

    // Red cells fill the first half and black cells the second. Each half has room for a quarter of all cells.
    this.createBuffer('matrixRows', Math.ceil(cells / 4) * 2 * MATRIX_ROW_BYTES);
    // Blocks of 4 x 4 x 8 cells near water are the only ones that a step visits.
    const blocks = Math.ceil(this.gridSize[0] / 4) * Math.ceil(this.gridSize[1] / 4) * Math.ceil(this.gridSize[2] / 8);
    this.createBuffer('rowCounts', 16 + blocks * 4); // red rows, black rows, blocks; then the list of blocks
    this.createBuffer('waterSides', blocks * 4);
    this.createBuffer('waterBefore', blocks * 4);
    this.createBuffer('layers', cells * 4); // cells from the surface, and whether the cell is deep
    this.createBuffer('sweepArgs', 48, GPUBufferUsage.INDIRECT);
    this.createBuffer('waterLevel', 16);
  }

  private createWhitewaterBuffers(): void {
    const mapCells = cellCount(this.foamMapSize);
    const volumeCells = cellCount(this.volumeSize);

    this.createBuffer('whitewater', this.maxWhitewater * WHITEWATER_BYTES);
    this.createBuffer('whitewaterHead', 16); // next slot to hand out; the oldest particle is replaced
    this.createBuffer('mist', MAX_MIST * MIST_BYTES); // fine spray
    this.createBuffer('mistHead', 16); // next slot to hand out, and the number of droplets in the air
    this.createBuffer('whitewaterCounts', (mapCells + volumeCells) * 4); // foam per area, then bubbles per volume
    this.createBuffer('foamLayers', mapCells * 4); // foam per area, 1 is one closed layer
    this.createBuffer('foamLayersBlurred', mapCells * 4);
    this.createBuffer('foamPotential', mapCells * 4); // foam slides down its slope
    this.createBuffer('bubbleSpots', mapCells * 16); // one visible bubble per cell: position, radius
    this.createBuffer('wetness', volumeCells * 4);
  }

  private createSurfaceBuffers(): void {
    const voxels = cellCount(this.surfaceSize);
    const blocks = cellCount(this.surfaceSize.map((n) => Math.ceil(n / 8)));

    this.createBuffer('densitySums', voxels * 4);
    this.createBuffer('surfaceDensity', voxels * 4);
    this.createBuffer('surfaceScratch', voxels * 4);
    if (!this.gpu.storesHalf) {
      this.createBuffer('packedSurface', voxels * 2); // two half floats per word, to be copied into the texture
    }

    // Only blocks near water are worked on. `blocksBefore` finds those that have just run dry and must be cleared.
    this.createBuffer('blocksNow', blocks * 4);
    this.createBuffer('blocksBefore', blocks * 4);
    this.createBuffer('blockList', blocks * 4);
    this.createBuffer('blockArgs', 16, GPUBufferUsage.INDIRECT);

    // What the renderer draws, and how much of it.
    this.createBuffer('dropList', MAX_DROPS * DROP_BYTES);
    this.createBuffer('foamList', this.maxWhitewater * 4);
    this.createBuffer('domeList', MAX_DOMES * 4);
    this.createBuffer('drawArgs', 64, GPUBufferUsage.INDIRECT);
  }

  private createVolume(label: string, size: Vec3, format: GPUTextureFormat, usage: number): GPUTexture {
    const texture = this.gpu.device.createTexture({
      label,
      size,
      dimension: '3d',
      format,
      usage: usage | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.owned.push(texture);
    return texture;
  }

  /** The solver alternates between red and black cells. Each half sweep gets its own uniform, written only once. */
  private createHalfSweeps(): GPUBuffer[] {
    return Array.from({ length: this.quality.sweeps * 2 }, (_, i) => {
      const buffer = this.gpu.uniform('sweep', 16);
      const data = new DataView(new ArrayBuffer(16));
      data.setFloat32(0, OVER_RELAXATION, true);
      data.setUint32(4, i % 2, true);
      this.gpu.device.queue.writeBuffer(buffer, 0, data.buffer);
      this.owned.push(buffer);
      return buffer;
    });
  }

  /** Create the buffers, read the rock into the grid and fill the inlet with calm water. */
  static create(
    gpu: Gpu,
    kernels: Kernels,
    quality: Quality,
    rockTexture: GPUTextureView,
    linearSampler: GPUSampler,
  ): Sim {
    // The largest buffer decides whether this level of detail fits on the graphics card.
    const largest = Math.ceil((quality.particles * quality.room) / PARTICLE_ROW) * PARTICLE_ROW * MOTION_BYTES;
    if (largest > gpu.device.limits.maxStorageBufferBindingSize) {
      throw new Error(
        'This graphics card does not allow buffers large enough for this quality level. Choose a lower one.',
      );
    }

    const sim = new Sim(gpu, kernels, quality);
    sim.upload();
    sim.readRock(rockTexture, linearSampler);
    sim.reset();
    return sim;
  }

  /**
   * Compile every kernel. A kernel is a list of shader files joined together, and the name of the function to start.
   * They do not depend on the level of detail, so once is enough.
   */
  static async compile(gpu: Gpu): Promise<Kernels> {
    const compile = (shaders: string[], entry?: string, constants?: Record<string, number>) =>
      gpu.compute(['common', ...shaders], entry, constants);

    const pending = {
      // Rock, once at the start
      sampleRock: compile(['rockbox', 'solidgrid'], 'sample_field'),
      smoothRock: compile(['solidblur'], 'blur'),
      openFaces: compile(['solidface'], 'faces'),

      // Filling the inlet, and topping it up
      clearParticles: compile(['waterblock', 'waves', 'seed'], 'reset'),
      fillBasin: compile(['waterblock', 'waves', 'seed'], 'main', { INIT: 1 }),
      topUp: compile(['waterblock', 'waves', 'seed']),

      // Sorting particles
      sortTally: compile(['sort'], 'tally'),
      sortGroupSums: compile(['sort'], 'block_sum'),
      sortScan: compile(['sort'], 'scan'),
      sortSpread: compile(['sort'], 'spread'),
      sortFreeCount: compile(['sort'], 'free_count'),
      sortPlace: compile(['sort'], 'place'),

      // Liquid
      particlesToGrid: compile(['p2g']),
      markWater: compile(['waterblocks'], 'mark'),
      listWater: compile(['waterblocks'], 'list'),
      beginStep: compile(['waterblock', 'waves', 'gather', 'deep'], 'begin'),
      advectDeep: compile(['waterblock', 'waves', 'gather', 'deep'], 'advect'),
      exchangeDeep: compile(['waterblock', 'waves', 'gather', 'deep'], 'exchange'),
      layers: compile(['waterblock', 'waves', 'layers']),
      refill: compile(['waterblock', 'gather', 'refill']),
      fillLevels: compile(['waterblock', 'fill']),
      waterLevel: compile(['waves', 'level']),
      gridForces: compile(['waterblock', 'waves', 'gridupdate']),
      pressureRows: compile(['matrix']),
      sweepArgs: compile(['args']),
      pressureSweep: compile(['sor']),
      applyPressure: compile(['waterblock', 'project']),
      gridToParticles: compile(['waves', 'gather', 'g2p']),

      // Whitewater
      emit: compile(['waves', 'droplet', 'emit']),
      moveMist: compile(['waves', 'gather', 'droplet', 'drift']),
      countWhitewater: compile(['domesize', 'scatter']),
      foamLayers: compile(['raft']),
      foamBlur: compile(['cohere'], 'across'),
      foamPotential: compile(['cohere']),
      moveWhitewater: compile(['gather', 'domesize', 'diffuse']),
      volume: compile(['volume']),

      // Surface for drawing
      splat: compile(['splat']),
      markBlocks: compile(['blocks'], 'mark'),
      listBlocks: compile(['blocks'], 'list'),
      resolve: compile(['block', 'resolve']),
      smoothSurface: compile(['block', 'surfblur']),
      // Straight into the texture where that is possible, or else into a buffer that is copied
      packSurface: compile(['block', 'surfsmooth', gpu.storesHalf ? 'surfstore' : 'surfpack']),
      occupancy: compile(['occupancy']),
      listDrops: compile(['waves', 'domesize', 'compact'], 'liquid'),
      listWhitewater: compile(['waves', 'domesize', 'compact'], 'white'),
    };

    const compiled = await Promise.all(Object.entries(pending).map(async ([name, kernel]) => [name, await kernel]));
    return Object.fromEntries(compiled) as Kernels;
  }

  /** Sample the rock volume onto the solver grid, smooth it, and work out how much of every cell face is open. */
  private readRock(rockTexture: GPUTextureView, linearSampler: GPUSampler): void {
    const { gpu, kernels, resources, gridSize } = this;
    const { solidDistance, fillLevels } = resources;
    const encoder = gpu.device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    gpu.run(pass, kernels.sampleRock!, { ...resources, solidIn: solidDistance!, rockTexture, linearSampler }, gridSize);

    // Two smoothing passes remove rock details that are too small for the solver. They go there and back again, and
    // `fillLevels` serves as scratch space because nothing else uses it yet.
    gpu.run(pass, kernels.smoothRock!, { ...resources, solidIn: solidDistance!, solidOut: fillLevels! }, gridSize);
    gpu.run(pass, kernels.smoothRock!, { ...resources, solidIn: fillLevels!, solidOut: solidDistance! }, gridSize);

    gpu.run(pass, kernels.openFaces!, { ...resources, solidIn: solidDistance! }, gridSize);
    pass.end();
    gpu.device.queue.submit([encoder.finish()]);
  }

  /** Send the parameter block: waves at the current time, panel settings, step index and pointer. */
  private upload(): void {
    const { position, velocity, strength } = this.stir;
    writeWaves(this.paramFloats, this.time, settings.motion.waves * WAVE_GAIN, settings.emission.amount);
    this.paramFloats.set(motionBlock(settings), PARAM_SETTINGS);
    this.paramInts[PARAM_STEP_INDEX] = this.steps;
    this.paramFloats[PARAM_TIME] = this.time;
    this.paramFloats.set([...position, STIR_RADIUS, ...velocity, strength], PARAM_POINTER);
    const { queue } = this.gpu.device;
    queue.writeBuffer(this.resources.params as GPUBuffer, 0, this.paramBytes);

    const { dt, whitewaterEvery } = this.quality;
    this.paramInts[PARAM_STEP_INDEX] = Math.floor(this.steps / whitewaterEvery);
    this.paramFloats[PARAM_DT] = dt * whitewaterEvery;
    queue.writeBuffer(this.whitewaterParams, 0, this.paramBytes);
    this.paramFloats[PARAM_DT] = dt;
  }

  /** Back to calm water, just before the first surge. */
  reset(): void {
    this.time = START_TIME;
    this.steps = 0;
    this.tally.reset();
    this.upload();

    const encoder = this.gpu.device.createCommandEncoder();
    // Everything that would otherwise be carried over from the old run.
    for (const name of [
      'whitewater',
      'pressure',
      'waterLevel',
      'foamLayers',
      'wetness',
      'whitewaterHead',
      'mist',
      'mistHead',
      'cellCounts',
      'gridSums',
      'gridVelocity',
      'layers',
      'rowCounts',
      'waterBefore',
    ]) {
      encoder.clearBuffer(this.resources[name] as GPUBuffer);
    }

    const pass = encoder.beginComputePass();
    this.gpu.run(pass, this.kernels.clearParticles!, this.resources, linear(this.maxParticles));
    this.gpu.run(pass, this.kernels.fillBasin!, this.resources, this.gridSize);
    pass.end();
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  /**
   * Reorder particles in memory by position (a counting sort). Kernels that follow then read and write memory that is
   * close together, which is several times faster than jumping around.
   */
  private sort(encoder: GPUCommandEncoder): void {
    const { gpu, kernels, resources } = this;
    const allParticles = linear(this.maxParticles);
    const allGroups = [Math.ceil(this.binCount / 1024) * 4];

    encoder.clearBuffer(resources.binCounts as GPUBuffer);
    const pass = encoder.beginComputePass();
    // How many particles fall into each bin?
    gpu.run(pass, kernels.sortTally!, resources, allParticles);
    // Turn the counts into the place where each bin starts: sums of groups first, then inside each group.
    gpu.run(pass, kernels.sortGroupSums!, resources, allGroups);
    gpu.run(pass, kernels.sortScan!, resources, [1]);
    gpu.run(pass, kernels.sortSpread!, resources, allGroups);
    gpu.run(pass, kernels.sortFreeCount!, resources, [1]);
    // Copy every particle to the next free place of its bin.
    gpu.run(pass, kernels.sortPlace!, resources, allParticles);
    pass.end();

    // The sorted copies are the current particles from now on.
    [resources.particles, resources.sortedParticles] = [resources.sortedParticles!, resources.particles!];
    [resources.motions, resources.sortedMotions] = [resources.sortedMotions!, resources.motions!];
  }

  /** Advance the simulation by one time step. */
  step(timestampWrites?: GPUComputePassTimestampWrites): void {
    const { gpu, kernels, resources, foamMapSize } = this;
    const allParticles = linear(this.maxParticles);
    const allWhitewater = linear(this.maxWhitewater);

    this.upload();
    const encoder = gpu.device.createCommandEncoder();
    if (this.steps % this.quality.sortEvery === 0) {
      this.sort(encoder);
    }

    // Sizes for this step. Without a recent count the GPU decides, by indirect dispatch.
    const { tally } = this;
    const expected = [RED, BLACK, BLOCKS].map((which) => tally.expect(this.steps, which));
    const run = (name: string, items: readonly number[]) => gpu.run(pass, kernels[name]!, resources, items);
    const dispatch = (count: number | undefined, itemsPerGroup: number, argsOffset: number) => {
      if (count === undefined) {
        pass.dispatchWorkgroupsIndirect(resources.sweepArgs as GPUBuffer, argsOffset);
      } else {
        pass.dispatchWorkgroups(Math.min(Math.ceil(count / itemsPerGroup), 65535));
      }
    };
    /** Run a kernel on all blocks near water. */
    const runNearWater = (name: string) => {
      const kernel = kernels[name]!;
      pass.setPipeline(kernel.pipeline);
      gpu.bind(pass, kernel, resources);
      dispatch(expected[BLOCKS] === undefined ? undefined : Math.min(expected[BLOCKS], this.blockCount), 1, 32);
    };

    // Forget the particle counts of the last step. Its list of blocks is still there and covers them.
    let pass = encoder.beginComputePass({
      timestampWrites: timestampWrites && {
        querySet: timestampWrites.querySet,
        beginningOfPassWriteIndex: timestampWrites.beginningOfPassWriteIndex,
      },
    });
    run('sweepArgs', [1]);
    runNearWater('beginStep');
    pass.end();

    // These are added up from zero in every step.
    encoder.clearBuffer(resources.rowCounts as GPUBuffer, 0, 16);
    const moveWhitewater = this.steps % this.quality.whitewaterEvery === this.quality.whitewaterEvery - 1;
    if (moveWhitewater) {
      for (const name of ['whitewaterCounts', 'bubbleSpots']) {
        encoder.clearBuffer(resources[name] as GPUBuffer);
      }
      encoder.clearBuffer(resources.mistHead as GPUBuffer, 4, 4); // only the count, not the next slot
    }

    pass = encoder.beginComputePass({
      timestampWrites: timestampWrites && {
        querySet: timestampWrites.querySet,
        endOfPassWriteIndex: timestampWrites.endOfPassWriteIndex,
      },
    });

    // Particles and deep water to grid, and the forces on the grid
    run('particlesToGrid', allParticles);
    run('markWater', this.blockGrid);
    run('listWater', this.blockGrid);
    if (expected[BLOCKS] === undefined) {
      run('sweepArgs', [1]);
    }
    runNearWater('advectDeep');
    runNearWater('fillLevels');
    run('waterLevel', [60]); // 60 sample columns
    runNearWater('layers');
    runNearWater('gridForces');

    // Pressure
    runNearWater('pressureRows');
    if (expected[RED] === undefined) {
      run('sweepArgs', [1]);
    }
    const sweepKernel = kernels.pressureSweep!;
    pass.setPipeline(sweepKernel.pipeline);
    this.halfSweeps.forEach((sweep, i) => {
      gpu.bind(pass, sweepKernel, { ...resources, sweep });
      dispatch(expected[i % 2], sweepKernel.size[0], (i % 2) * 16);
    });
    runNearWater('applyPressure');

    // Deep water to particles where it comes up, grid to particles, and new water at the open sides
    runNearWater('exchangeDeep');
    runNearWater('refill');
    run('gridToParticles', allParticles);
    runNearWater('topUp');

    // Whitewater
    if (moveWhitewater) {
      const whitewaterResources = { ...resources, params: this.whitewaterParams };
      const runWhitewater = (name: string, items: readonly number[]) =>
        gpu.run(pass, kernels[name]!, whitewaterResources, items);
      // The foam map must be complete before foam can react to it.
      runWhitewater('emit', allParticles);
      runWhitewater('moveMist', linear(MAX_MIST));
      runWhitewater('countWhitewater', allWhitewater);
      runWhitewater('foamLayers', foamMapSize);
      runWhitewater('foamBlur', foamMapSize);
      runWhitewater('foamPotential', foamMapSize);
      runWhitewater('moveWhitewater', allWhitewater);

      gpu.run(
        pass,
        kernels.volume!,
        { ...whitewaterResources, outputTexture: this.view(this.volumeTexture) },
        this.volumeSize,
      );
    }
    pass.end();
    const readCounts = tally.take(encoder, resources.rowCounts as GPUBuffer, this.steps, expected);
    gpu.device.queue.submit([encoder.finish()]);
    readCounts?.();

    this.steps++;
    this.time += this.quality.dt;
  }

  /** Build the surface to draw, and the lists of droplets, foam and bubbles, from the current state. */
  surface(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void {
    const { gpu, kernels, resources, gridSize, surfaceSize } = this;
    const { queue } = gpu.device;
    const allParticles = linear(this.maxParticles);
    const { width, height, depthOrArrayLayers } = this.occupancyTexture;
    const allBlocks = [width, height, depthOrArrayLayers];

    this.upload();
    encoder.clearBuffer(resources.densitySums as GPUBuffer);

    // Four draw calls: droplets, foam, a plain count of spray, visible bubbles. Each is vertices, instances and two
    // offsets. A sprite has four vertices; the kernels below count the instances.
    const drawArgs = new Uint32Array([4, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0]);
    queue.writeBuffer(resources.drawArgs as GPUBuffer, 0, drawArgs);
    // One dispatch per listed block: x is counted on the GPU, y is 2 because a block takes two workgroups.
    queue.writeBuffer(resources.blockArgs as GPUBuffer, 0, new Uint32Array([0, 2, 1, 0]));

    const pass = encoder.beginComputePass({ timestampWrites });
    const runOnListedBlocks = (kernel: Kernel, bindings: Resources) => {
      pass.setPipeline(kernel.pipeline);
      gpu.bind(pass, kernel, bindings);
      pass.dispatchWorkgroupsIndirect(resources.blockArgs as GPUBuffer, 0);
    };

    // Particles to density, then two smoothing passes. The second also packs the result for the texture.
    gpu.run(pass, kernels.splat!, resources, allParticles);
    gpu.run(pass, kernels.markBlocks!, resources, allBlocks);
    gpu.run(pass, kernels.listBlocks!, resources, allBlocks);
    const { surfaceDensity, surfaceScratch } = resources;
    runOnListedBlocks(kernels.resolve!, resources);
    runOnListedBlocks(kernels.smoothSurface!, {
      ...resources,
      densityIn: surfaceDensity!,
      densityOut: surfaceScratch!,
    });
    runOnListedBlocks(kernels.packSurface!, {
      ...resources,
      densityIn: surfaceScratch!,
      densityOut: surfaceDensity!,
      surfaceOutput: this.view(this.surfaceTexture),
    });
    gpu.run(
      pass,
      kernels.occupancy!,
      { ...resources, densityIn: surfaceDensity!, outputTexture: this.view(this.occupancyTexture) },
      allBlocks,
    );

    // What is drawn as sprites
    gpu.run(pass, kernels.listDrops!, resources, allParticles);
    gpu.run(pass, kernels.listWhitewater!, resources, linear(this.maxWhitewater));
    pass.end();

    if (gpu.storesHalf) {
      return;
    }
    // Rows are padded to 128 voxels. Copy only the part that holds water, rounded up a little.
    encoder.copyBufferToTexture(
      {
        buffer: resources.packedSurface as GPUBuffer,
        bytesPerRow: surfaceSize[0] * 2,
        rowsPerImage: surfaceSize[1],
      },
      { texture: this.surfaceTexture },
      [Math.min(gridSize[0] * 2 + 8, surfaceSize[0]), surfaceSize[1], surfaceSize[2]],
    );
  }

  /** The view of a texture. Always the same object, so that bind groups can be reused. */
  view(texture: GPUTexture): GPUTextureView {
    let view = this.textureViews.get(texture);
    if (!view) {
      view = texture.createView();
      this.textureViews.set(texture, view);
    }
    return view;
  }

  /** Free all GPU memory. The object must not be used afterwards. */
  destroy(): void {
    this.tally.destroy();
    this.owned.forEach((resource) => resource.destroy());
    this.gpu.forgetBindGroups();
  }
}
