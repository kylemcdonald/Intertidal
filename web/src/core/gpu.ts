/// <reference types="@webgpu/types" />
/*
 * A thin layer over WebGPU.
 *
 * WebGPU wants every buffer and texture listed three times: in the shader, in a layout and in a bind group. Here the
 * shader is the only place. `Gpu` reads the declarations out of the WGSL source, creates the layouts from them, and
 * binds resources by the name of the variable. A kernel that declares `var<storage, read> particles` is given
 * `resources.particles`.
 *
 * The price is a convention: a declaration must look the way Prettier formats it, and two shaders that mean the same
 * buffer must use the same name.
 */

/** Shader files by name. The folders under shaders/ only organise them, so names must be unique. */
const shaderFiles: Record<string, string> = {};
for (const [path, code] of Object.entries(
  import.meta.glob<string>('../shaders/**/*.wgsl', { query: '?raw', import: 'default', eager: true }),
)) {
  const name = path.split('/').at(-1)!.replace('.wgsl', '');
  if (name in shaderFiles) {
    throw new Error(`Two shaders are called ${name}.wgsl`);
  }
  shaderFiles[name] = code;
}

/** WGSL has no `import`, so a shader is a list of files joined in order. */
const joinShaders = (names: string[]) =>
  names
    .map((name) => {
      const code = shaderFiles[name];
      if (code === undefined) {
        throw new Error(`Missing shader ${name}.wgsl`);
      }
      return code;
    })
    .join('\n');

/** Textures of the format r32float cannot be filtered. These shader names always hold one. */
const UNFILTERABLE = new Set(['previousDepth', 'rockDepthTexture', 'depthTexture']);

/** Finds binding declarations: group, binding, address space, name and type. Line breaks may be anywhere. */
const BINDING_PATTERN = /@group\((\d)\)\s+@binding\((\d+)\)\s+var(?:<([^>]+)>)?\s+(\w+):\s+([^;]+);/g;

/** Things a shader can use, by the name of its variable. More than a shader needs is fine. */
export type Resources = Record<string, GPUBuffer | GPUTextureView | GPUSampler>;

/** One declared binding of a shader. */
interface Slot {
  group: number;
  binding: number;
  name: string;
}

/** What is needed to bind resources to a pipeline. */
export interface Program {
  /** Bindings by group. */
  slots: Slot[][];
  layouts: GPUBindGroupLayout[];
}

/** A compiled compute shader. */
export interface Kernel extends Program {
  pipeline: GPUComputePipeline;
  /** Invocations per workgroup along x, y and z. */
  size: [number, number, number];
}

/** A compiled pair of vertex and fragment shader. */
export interface Draw extends Program {
  pipeline: GPURenderPipeline;
}

/** Options of a render pipeline. */
interface RenderOptions {
  /** Vertex entry point. Without one, a triangle that covers the whole picture is drawn. */
  vs?: string;
  /** Fragment entry point, `main` by default. */
  fs?: string;
  /** Values for `override` constants. */
  constants?: Record<string, number>;
  /** Draw triangle strips: four vertices make a sprite. */
  strip?: boolean;
  /** Use and write a depth buffer. */
  depth?: boolean;
}

/** Optional feature: more texture formats, among them r16float, can be written by kernels. */
const HALF_STORAGE = 'texture-formats-tier1' as GPUFeatureName;

/** A healthy graphics driver compiles a small shader within this time, in milliseconds. Usually it takes 20 to 80. */
const HEALTHY_COMPILE_MS = 200;
/** How many shaders may compile at the same time on a healthy driver. */
const PARALLEL_COMPILES = 8;

export class Gpu {
  readonly device: GPUDevice;
  /** Whether the GPU can measure time. */
  readonly timestamps: boolean;
  /** Whether kernels can write textures with one half float per texel. */
  readonly storesHalf: boolean;

  /** A number for every resource, to tell bind groups apart. */
  private readonly resourceIds = new WeakMap<object, number>();
  private nextId = 1;
  /** Bind groups that were made before. Creating one is slow compared to using it. */
  private bindGroups = new WeakMap<Program, Map<string, GPUBindGroup>>();
  /** Compiled modules by source code, because several kernels share one source. */
  private readonly modules = new Map<string, GPUShaderModule>();

  /** Shaders asked for and finished, for the loading screen. */
  readonly compileProgress = { requested: 0, done: 0 };
  /** Called after every finished shader. */
  onCompiled?: () => void;
  /** Shaders that wait for their turn, and how many are being compiled right now. */
  private readonly compileQueue: (() => void)[] = [];
  private compiling = 0;
  /** The shortest time a shader has taken, in milliseconds. It tells how healthy the driver is. */
  private fastestCompile = Infinity;

  private constructor(device: GPUDevice) {
    this.device = device;
    this.timestamps = device.features.has('timestamp-query');
    this.storesHalf = device.features.has(HALF_STORAGE);
  }

  /** Ask the browser for a graphics card. Throws an error that can be shown to the user when there is none. */
  static async create(): Promise<Gpu> {
    if (!navigator.gpu) {
      throw new Error('This browser does not support WebGPU. Try a current version of Chrome, Edge or Safari.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error(
        'WebGPU is available, but no graphics adapter was found. Check that hardware acceleration is switched on.',
      );
    }

    // By default a device only promises small buffers. Ask for as much as the card can do.
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
    return new Gpu(
      await adapter.requestDevice({
        requiredFeatures: (['timestamp-query', HALF_STORAGE] as const).filter((name) => adapter.features.has(name)),
        requiredLimits: { maxBufferSize, maxStorageBufferBindingSize },
      }),
    );
  }

  /** A buffer that shaders can read and write. Its size is rounded up to 16 bytes, the alignment of a vec4. */
  buffer(label: string, bytes: number, usage = 0): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: Math.ceil(bytes / 16) * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usage,
    });
  }

  /** A small buffer of parameters that is the same for all invocations. */
  uniform(label: string, bytes: number): GPUBuffer {
    return this.device.createBuffer({ label, size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /**
   * Compile a shader when it is its turn. The browser draws all its tabs and its own window in the process that talks to
   * the graphics driver. With all shaders at once, a driver that has none of them in its cache keeps that process busy,
   * and the whole browser can freeze.
   *
   * On most computers a handful at a time is fine. But some drivers need half a second even for the smallest shader, for
   * instance when their cache on disk is full. There they compile one by one, and the browser gets its turn in between.
   * The first shader always runs alone, to find out.
   */
  private async enqueue<T>(compile: () => Promise<T>): Promise<T> {
    this.compileProgress.requested++;
    await new Promise<void>((start) => {
      this.compileQueue.push(start);
      this.startCompiling();
    });

    const startTime = performance.now();
    try {
      return await compile();
    } finally {
      this.compiling--;
      this.fastestCompile = Math.min(this.fastestCompile, performance.now() - startTime);
      this.compileProgress.done++;
      this.onCompiled?.();
      this.startCompiling();
    }
  }

  /** Start as many waiting shaders as may run now. */
  private startCompiling(): void {
    const limit = this.fastestCompile < HEALTHY_COMPILE_MS ? PARALLEL_COMPILES : 1;
    while (this.compiling < limit && this.compileQueue.length > 0) {
      this.compiling++;
      this.compileQueue.shift()!();
    }
  }

  /** Compile the source and derive the layouts from the declarations in it. */
  private program(shaders: string[], stage: number) {
    const label = shaders.at(-1)!;
    const code = joinShaders(shaders);
    let module = this.modules.get(code);
    if (!module) {
      module = this.device.createShaderModule({ label, code });
      this.modules.set(code, module);
    }

    const slots: Slot[][] = [];
    const entries: GPUBindGroupLayoutEntry[][] = [];
    for (const [, groupText, bindingText, space, name, type] of code.matchAll(BINDING_PATTERN)) {
      const group = Number(groupText);
      const binding = Number(bindingText);
      const entry: GPUBindGroupLayoutEntry = { binding, visibility: stage };

      if (space === 'uniform') {
        entry.buffer = { type: 'uniform' };
      } else if (space?.startsWith('storage')) {
        entry.buffer = { type: space.includes('read_write') ? 'storage' : 'read-only-storage' };
      } else if (type === 'sampler') {
        entry.sampler = {};
      } else if (type!.startsWith('texture_storage_3d')) {
        entry.storageTexture = {
          format: type!.includes('r16float') ? 'r16float' : 'rgba16float',
          viewDimension: '3d',
        };
      } else {
        entry.texture = {
          sampleType: UNFILTERABLE.has(name!) ? 'unfilterable-float' : 'float',
          viewDimension: type!.startsWith('texture_3d') ? '3d' : '2d',
        };
      }

      (slots[group] ??= []).push({ group, binding, name: name! });
      (entries[group] ??= []).push(entry);
    }

    // `Array.from` also visits groups that were skipped, which get an empty layout.
    const layouts = Array.from(entries, (groupEntries, group) =>
      this.device.createBindGroupLayout({ label: `${label}:${group}`, entries: groupEntries ?? [] }),
    );
    return { module, slots, layouts, layout: this.device.createPipelineLayout({ bindGroupLayouts: layouts }), code };
  }

  /** Compile a compute shader. */
  compute(shaders: string[], entryPoint = 'main', constants?: Record<string, number>): Promise<Kernel> {
    return this.enqueue(() => this.compileKernel(shaders, entryPoint, constants));
  }

  private async compileKernel(
    shaders: string[],
    entryPoint: string,
    constants?: Record<string, number>,
  ): Promise<Kernel> {
    const program = this.program(shaders, GPUShaderStage.COMPUTE);
    // The workgroup size stands right before the function it belongs to.
    const sizePattern = new RegExp(`@workgroup_size\\(([^)]+)\\)\\s+fn ${entryPoint}\\b`);
    const size = sizePattern.exec(program.code)![1]!.split(',').map(Number);

    const pipeline = await this.device.createComputePipelineAsync({
      label: `${shaders.at(-1)}.${entryPoint}`,
      layout: program.layout,
      compute: { module: program.module, entryPoint, constants },
    });
    return {
      pipeline,
      slots: program.slots,
      layouts: program.layouts,
      size: [size[0]!, size[1] ?? 1, size[2] ?? 1],
    };
  }

  /** Compile a vertex and a fragment shader that draw into `targets`. */
  render(shaders: string[], targets: GPUColorTargetState[], options: RenderOptions = {}): Promise<Draw> {
    return this.enqueue(() => this.compileDraw(shaders, targets, options));
  }

  private async compileDraw(shaders: string[], targets: GPUColorTargetState[], options: RenderOptions): Promise<Draw> {
    const { vs, fs, constants, strip, depth } = options;
    const program = this.program(
      vs ? shaders : ['fullscreen', ...shaders],
      GPUShaderStage.FRAGMENT | (vs ? GPUShaderStage.VERTEX : 0),
    );

    const pipeline = await this.device.createRenderPipelineAsync({
      label: shaders.at(-1)!,
      layout: program.layout,
      vertex: { module: program.module, entryPoint: vs ?? 'vs' },
      fragment: { module: program.module, entryPoint: fs ?? 'main', constants, targets },
      primitive: { topology: strip ? 'triangle-strip' : 'triangle-list' },
      depthStencil: depth ? { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' } : undefined,
    });
    return { pipeline, slots: program.slots, layouts: program.layouts };
  }

  private idOf(resource: object): number {
    let id = this.resourceIds.get(resource);
    if (!id) {
      id = this.nextId++;
      this.resourceIds.set(resource, id);
    }
    return id;
  }

  /** Bind what the program declares, looked up by name. */
  bind(pass: GPUComputePassEncoder | GPURenderPassEncoder, program: Program, resources: Resources): void {
    let cache = this.bindGroups.get(program);
    if (!cache) {
      cache = new Map();
      this.bindGroups.set(program, cache);
    }

    program.slots.forEach((slots, group) => {
      const used = slots.map(({ name }) => {
        const resource = resources[name];
        if (!resource) {
          throw new Error(`No resource bound for "${name}"`);
        }
        return resource;
      });

      // The same resources in the same places can use the bind group from last time.
      const key = `${group}:${used.map((resource) => this.idOf(resource)).join()}`;
      let bindGroup = cache.get(key);
      if (!bindGroup) {
        bindGroup = this.device.createBindGroup({
          layout: program.layouts[group]!,
          entries: slots.map(({ binding }, i) => ({
            binding,
            resource: used[i] instanceof GPUBuffer ? { buffer: used[i] } : (used[i] as GPUTextureView),
          })),
        });
        cache.set(key, bindGroup);
      }
      pass.setBindGroup(group, bindGroup);
    });
  }

  /** Drop the kept bind groups. Call after destroying resources, or their bind groups would pile up. */
  forgetBindGroups(): void {
    this.bindGroups = new WeakMap();
  }

  /** Run a kernel with enough workgroups to cover `items` invocations along x, y and z. */
  run(pass: GPUComputePassEncoder, kernel: Kernel, resources: Resources, items: readonly number[]): void {
    pass.setPipeline(kernel.pipeline);
    this.bind(pass, kernel, resources);
    pass.dispatchWorkgroups(
      Math.ceil(items[0]! / kernel.size[0]),
      Math.ceil((items[1] ?? 1) / kernel.size[1]),
      Math.ceil((items[2] ?? 1) / kernel.size[2]),
    );
  }
}

/**
 * Items for kernels that walk over a flat list. One dimension allows at most 65535 workgroups, which is too few for
 * millions of particles, so the list is folded into rows: index = x + y * 65536.
 */
export const linear = (count: number): [number, number] => [Math.min(count, 65536), Math.ceil(count / 65536)];
