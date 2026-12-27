/*
 * The app: it starts everything, runs the frame loop, and connects mouse, keyboard and panel to the simulation.
 *
 * On a first visit, compiling the shaders takes longest; later they come from a cache. They compile a few at a time,
 * so that the browser stays responsive (see Gpu.enqueue). Meanwhile the app bakes the rock volume, and then it runs the
 * first 1.6 simulated seconds, so that the first surge is already on its way.
 *
 * After that, every frame of the browser does this:
 *   1. work out how many simulation steps the elapsed time is worth, and run them
 *   2. build the water surface from the particles
 *   3. draw the picture
 */

import { Camera } from './render/camera';
import { Census, type Counts } from './sim/census';
import { Gpu } from './core/gpu';
import { MODES, Renderer } from './render/renderer';
import { QUALITY, Sim, type QualityName } from './sim/sim';
import { Timer } from './core/timer';
import { dayOf, settings, sunAt } from './settings';
import { createPanel } from './ui/panel';

// ---------------------------------------------------------------------------------------------------------------------
// Constants

/** Simulated seconds run before the picture appears, so the first surge is already on its way in. */
const WARMUP = 1.6;
/** Steps sent to the GPU at once while filling. The progress shown moves after each batch. */
const WARMUP_BATCH = 12;
/** Share of the loading ring that stands for compiling the shaders, when they are not ready yet. */
const COMPILE_SHARE = 0.7;
/** Height in metres of the plane on which the pointer moves when it stirs the water. */
const SEA_HEIGHT = 0.34;
/** The inlet is only a few metres wide, so waves at their physical rate look rushed. Normal speed is half of it. */
const FILM_SPEED = 0.5;
/** Seconds from sunrise to sunset when the sun moves by itself. */
const DAY_LENGTH = 60;
/** Most simulation steps in one frame. A computer that needs more shows slow motion instead of falling behind. */
const MAX_STEPS = 4;
/** Pixels drawn per pixel of the screen, in each direction. */
const RESOLUTIONS = [0.5, 0.75, 1];

// ---------------------------------------------------------------------------------------------------------------------
// Page elements and loading screen

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('view');
const statusScreen = $('status');
const loadingRing = $('bar');

/** Show the loading screen. `share` is how much of all the loading is done, from 0 to 1. */
const showLoading = (text: string, share: number) => {
  document.body.classList.add('loading');
  statusScreen.classList.remove('error');
  // Only write a new text, or screen readers would read the same one again and again.
  if ($('message').textContent !== text) {
    $('message').textContent = text;
  }
  // The ring is a dashed line. Moving the dash shows more of it, and a little is always visible.
  loadingRing.style.strokeDashoffset = String(1 - Math.max(share, 0.06));
};

/** Show an error in place of the simulation. */
const showError = (error: unknown) => {
  document.body.classList.add('loading');
  statusScreen.classList.add('error');
  $('message').textContent = error instanceof Error ? error.message : String(error);
  console.error(error);
};

const nextFrame = () => new Promise<number>(requestAnimationFrame);

async function main(): Promise<void> {
  // -------------------------------------------------------------------------------------------------------------------
  // Graphics card and canvas

  showLoading('Starting WebGPU', 0);
  const gpu = await Gpu.create();
  let deviceLost = false;
  void gpu.device.lost.then((info) => {
    deviceLost = true;
    showError(
      new Error(`The graphics device stopped responding. Reload the page to restart. (${info.message || info.reason})`),
    );
  });
  gpu.device.addEventListener('uncapturederror', (event) => console.error(event.error.message));

  const context = canvas.getContext('webgpu')!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device: gpu.device, format, alphaMode: 'opaque' });

  // -------------------------------------------------------------------------------------------------------------------
  // Shareable state in the address: ?view=mesh&detail=high&resolution=100. Unknown values are ignored and defaults are
  // left out.

  const query = new URLSearchParams(location.search);
  const requestedDetail = (query.get('detail') ?? query.get('quality') ?? '').toLowerCase(); // `quality` is the old name
  let quality: QualityName = Object.hasOwn(QUALITY, requestedDetail) ? (requestedDetail as QualityName) : 'medium';

  const rememberInAddress = (key: string, value: string, defaultValue: string) => {
    const url = new URL(location.href);
    if (key === 'detail') {
      url.searchParams.delete('quality');
    }
    if (value === defaultValue) {
      url.searchParams.delete(key);
    } else {
      url.searchParams.set(key, value);
    }
    history.replaceState(null, '', url);
  };

  // For measurements: ?tune=band:0,sweeps:20 changes numbers of the level of detail. Not part of the published app.
  if (import.meta.env.MODE !== 'production') {
    for (const [name, value] of (query.get('tune') ?? '').split(',').map((pair) => pair.split(':'))) {
      if (name && value) {
        Object.assign(QUALITY[quality], { [name]: Number(value) });
      }
    }
  }

  // -------------------------------------------------------------------------------------------------------------------
  // The parts of the app, and its state

  const camera = new Camera();
  const timer = new Timer(gpu, 3); // simulation step, surface, picture
  const census = new Census(gpu);
  // Both queue their shaders here and are waited for only where they are needed.
  const renderer = new Renderer(gpu, format);
  const compilingSim = Sim.compile(gpu);

  // The ring follows the shaders until all are ready. When that takes a while, a line of text explains the wait.
  const { compileProgress } = gpu;
  const showCompiling = () =>
    showLoading(
      'Preparing the shaders for your graphics card. Only the first visit takes this long.',
      (COMPILE_SHARE * compileProgress.done) / compileProgress.requested,
    );
  gpu.onCompiled = showCompiling;
  showCompiling();
  const explainWait = setTimeout(() => statusScreen.classList.add('slow'), 2500);
  void Promise.allSettled([renderer.compiled, compilingSim]).then(() => {
    gpu.onCompiled = undefined;
    clearTimeout(explainWait);
    statusScreen.classList.remove('slow');
  });
  let sim!: Sim;

  /** The simulation is filled and can be shown. */
  let ready = false;
  let paused = false;
  /** Simulated seconds per real second. */
  let speed = FILM_SPEED;
  let resolution = RESOLUTIONS.find((scale) => String(scale * 100) === query.get('resolution')) ?? 0.75;
  /** Simulated time that is due but does not make a whole step yet. */
  let pendingTime = 0;
  /** The surface was built for the current state at least once. */
  let surfaceBuilt = false;
  /** Goes up with every load or restart. Work that was started under an older number gives up. */
  let loadId = 0;
  /** Time of day from 0 to 1, for the moving sun. */
  let timeOfDay = 0;

  // -------------------------------------------------------------------------------------------------------------------
  // Loading

  /** Run the simulation up to the first surge, then show it. `progressFrom` is what the ring already shows. */
  const fillInlet = async (id: number, progressFrom = 0) => {
    const totalSteps = Math.round(WARMUP / sim.quality.dt);
    while (sim.steps < totalSteps && id === loadId) {
      for (let i = 0; i < WARMUP_BATCH; i++) {
        sim.step();
      }
      showLoading('Filling the inlet', progressFrom + ((1 - progressFrom) * sim.steps) / totalSteps);
      await gpu.device.queue.onSubmittedWorkDone();
      await nextFrame();
    }
    if (id === loadId) {
      document.body.classList.remove('loading');
      ready = true;
      wake();
      setTimeout(dropHint, 9000);
    }
  };

  /** Set everything up for a level of detail. */
  const load = async (name: QualityName) => {
    const id = ++loadId;
    ready = false;
    // On the first load, the shaders are still compiling while the rock is baked, and the ring shows those.
    const compiling = compileProgress.done < compileProgress.requested;
    const showBaking = (share: number) => {
      if (compileProgress.done === compileProgress.requested) {
        showLoading('Carving the rock', compiling ? COMPILE_SHARE : 0.5 * share);
      }
    };
    showBaking(0);
    quality = name;
    await gpu.device.queue.onSubmittedWorkDone();
    await renderer.rock.bake(QUALITY[name].rockVoxel, showBaking);
    const kernels = await compilingSim;
    await renderer.compiled;
    if (id !== loadId) {
      return;
    }

    // Free the old simulation first: there may not be room for two.
    sim?.destroy();
    sim = Sim.create(gpu, kernels, QUALITY[name], renderer.rock.view, renderer.linearSampler);
    await fillInlet(id, compiling ? COMPILE_SHARE : 0.5);
  };

  const restart = () => {
    if (!sim) {
      return;
    }
    const id = ++loadId;
    ready = false;
    sim.reset();
    fillInlet(id).catch(showError);
  };

  // -------------------------------------------------------------------------------------------------------------------
  // Panel

  const panel = createPanel({
    views: MODES,
    detail: quality,
    resolution,
    setView: (index) => setMode(index),
    togglePause: () => setPaused(!paused),
    restart,
    resetCamera: () => camera.home(),
    setSpeed: (factor) => {
      speed = factor * FILM_SPEED;
    },
    setCycle: (on) => {
      renderer.drifting = on;
      if (on) {
        timeOfDay = dayOf(settings.light.direction);
      }
    },
    setDetail: (name) => {
      rememberInAddress('detail', name, 'medium');
      load(name as QualityName).catch(showError);
    },
    setResolution: (scale) => {
      resolution = scale;
      rememberInAddress('resolution', String(scale * 100), '75');
    },
  });

  /** Choose a view. Anything but Beauty is shown next to it, with a divider in between. */
  const setMode = (index: number) => {
    const name = MODES[index]!;
    renderer.mode = index;
    panel.showView(index);
    divider.hidden = index === 0;
    $('split-name').textContent = name;
    rememberInAddress('view', name.toLowerCase(), 'beauty');
  };
  const setPaused = (value: boolean) => {
    paused = value;
    panel.showPaused(value);
  };

  // -------------------------------------------------------------------------------------------------------------------
  // Divider: Beauty on the left, the chosen view on the right.

  const divider = $('split');

  /** Put the divider at a fraction of the width. The shader draws the line, so its lean must match the element's. */
  const setSplit = (fraction: number) => {
    renderer.split = Math.min(Math.max(fraction, 0), 1);
    divider.style.left = `${renderer.split * 100}%`;
    divider.style.setProperty('--lean', `${Math.atan(renderer.slope(innerWidth / innerHeight))}rad`);
    divider.setAttribute('aria-valuenow', String(Math.round(renderer.split * 100)));
  };

  /** Distance in pixels from the divider to where it was grabbed, or null while nobody holds it. */
  let grabOffset: number | null = null;
  divider.onpointerdown = (event) => {
    if (event.button !== 0) {
      return;
    }
    divider.setPointerCapture(event.pointerId);
    grabOffset = event.clientX - renderer.split * innerWidth;
    divider.classList.add('dragging');
  };
  divider.onpointermove = (event) => {
    if (grabOffset !== null) {
      setSplit((event.clientX - grabOffset) / innerWidth);
    }
  };
  divider.onpointerup = divider.onpointercancel = () => {
    grabOffset = null;
    divider.classList.remove('dragging');
  };
  divider.ondblclick = () => setSplit(0.5);
  divider.onkeydown = (event) => {
    const targets: Record<string, number> = {
      ArrowLeft: renderer.split - 0.02,
      ArrowRight: renderer.split + 0.02,
      Home: 0,
      End: 1,
    };
    const fraction = targets[event.key];
    if (fraction !== undefined) {
      event.preventDefault();
      setSplit(fraction);
    }
  };
  addEventListener('resize', () => setSplit(renderer.split)); // the lean depends on the shape of the window
  setSplit(renderer.split);

  const requestedView = MODES.findIndex((name) => name.toLowerCase() === query.get('view')?.toLowerCase());
  if (requestedView > 0) {
    setMode(requestedView);
  }

  // -------------------------------------------------------------------------------------------------------------------
  // Hide the pointer while nobody is touching anything, and drop the hint after the first drag.

  let idleTimer = 0;
  const wake = () => {
    document.body.classList.remove('idle');
    clearTimeout(idleTimer);
    idleTimer = window.setTimeout(() => document.body.classList.add('idle'), 3500);
  };
  for (const type of ['pointermove', 'pointerdown', 'keydown', 'wheel']) {
    addEventListener(type, wake, { passive: true });
  }
  wake();

  const dropHint = () => $('hint').classList.add('gone');
  canvas.addEventListener('pointerdown', dropHint);

  // -------------------------------------------------------------------------------------------------------------------
  // Keyboard

  addEventListener('keydown', (event) => {
    // Leave shortcuts of the browser alone, and let Space press a button that has the focus.
    const onControl = event.target instanceof HTMLElement && /^(SELECT|INPUT|BUTTON|A)$/.test(event.target.tagName);
    if (event.ctrlKey || event.metaKey || event.altKey || (onControl && event.key === ' ')) {
      return;
    }

    if (event.key === ' ') {
      event.preventDefault();
      setPaused(!paused);
    } else if (event.key >= '1' && event.key <= '5') {
      setMode(Number(event.key) - 1);
    } else if (event.key === 'r') {
      restart();
    } else if (event.key === 'c') {
      camera.home();
    } else if (event.key === 's') {
      panel.toggle();
    } else if (event.key === 'Escape') {
      panel.toggle(false);
    } else if (event.key === 'h') {
      document.body.classList.toggle('bare');
    }
  });

  // -------------------------------------------------------------------------------------------------------------------
  // Mouse and touch: a drag orbits, two fingers zoom, a right-drag or Shift-drag stirs the water.

  /** Latest event of every finger or button that is down. */
  const pointers = new Map<number, PointerEvent>();
  let stirring = false;
  /** Where the pointer last touched the water, and when, in seconds. */
  let lastStir: { point: number[]; time: number } | null = null;

  /** The point of the sea under the pointer. */
  const pointOnSea = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    return camera.hit(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      1 - ((event.clientY - rect.top) / rect.height) * 2,
      rect.width / rect.height,
      SEA_HEIGHT,
    );
  };

  /** Push the water along with the pointer. */
  const stirWater = (event: PointerEvent) => {
    const point = pointOnSea(event);
    if (!point || !sim) {
      return;
    }
    const time = event.timeStamp / 1000;
    if (lastStir && time > lastStir.time) {
      // Speed of the pointer in simulated time: in slow motion the same drag is a faster push.
      const perSecond = 1 / (time - lastStir.time) / Math.max(speed, 0.25);
      const velocityX = (point[0] - lastStir.point[0]!) * perSecond;
      const velocityY = (point[1] - lastStir.point[1]!) * perSecond;
      const velocity = Math.hypot(velocityX, velocityY);
      const limit = Math.min(1, 1.5 / Math.max(velocity, 1e-6)); // at most 1.5 m/s
      sim.stir = {
        position: [point[0], point[1], SEA_HEIGHT - 0.01],
        velocity: [velocityX * limit, velocityY * limit, 0.2 * Math.min(velocity, 1.5)],
        strength: 0.5,
      };
    }
    lastStir = { point, time };
  };

  canvas.oncontextmenu = (event) => event.preventDefault();
  canvas.onpointerdown = (event) => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, event);
    stirring = event.button === 2 || event.shiftKey;
    lastStir = null;
  };
  canvas.onpointermove = (event) => {
    const previous = pointers.get(event.pointerId);
    if (!previous) {
      return;
    }
    if (pointers.size === 2) {
      const other = [...pointers.values()].find((pointer) => pointer.pointerId !== event.pointerId)!;
      const gap = (pointer: PointerEvent) =>
        Math.hypot(pointer.clientX - other.clientX, pointer.clientY - other.clientY);
      camera.zoom(gap(previous) / Math.max(gap(event), 1));
    } else if (stirring) {
      stirWater(event);
    } else {
      camera.orbit(event.clientX - previous.clientX, event.clientY - previous.clientY);
    }
    pointers.set(event.pointerId, event);
  };
  canvas.onpointerup = canvas.onpointercancel = (event) => {
    pointers.delete(event.pointerId);
    stirring = false;
    if (sim) {
      sim.stir.strength = 0;
    }
  };
  canvas.addEventListener(
    'wheel',
    (event) => {
      event.preventDefault();
      camera.zoom(Math.exp(event.deltaY * 0.001));
    },
    { passive: false }, // needed for preventDefault
  );

  // -------------------------------------------------------------------------------------------------------------------
  // Particle counts in the corner

  const fullNumber = new Intl.NumberFormat('en-US');
  const shortNumber = new Intl.NumberFormat('en-US', { notation: 'compact', maximumSignificantDigits: 3 });
  /** When particles were last counted. */
  let countedAt = 0;
  const showCounts = ({ water, foam, spray }: Counts) => {
    $('total').textContent = fullNumber.format(water + foam + spray);
    $('n-water').textContent = shortNumber.format(water);
    $('n-foam').textContent = shortNumber.format(foam);
    $('n-spray').textContent = shortNumber.format(spray);
  };

  // -------------------------------------------------------------------------------------------------------------------
  // Frame loop

  /** Run some simulation steps and draw a picture. */
  const draw = (steps: number, cameraMoved: boolean) => {
    // Fit the canvas to its place on the page, in physical pixels.
    const canvasWidth = Math.round(Math.max(canvas.clientWidth, 1) * devicePixelRatio);
    const canvasHeight = Math.round(Math.max(canvas.clientHeight, 1) * devicePixelRatio);
    if (canvas.width !== canvasWidth || canvas.height !== canvasHeight) {
      canvas.width = canvasWidth;
      canvas.height = canvasHeight;
    }
    renderer.resize(
      Math.max(Math.round(canvasWidth * resolution), 16),
      Math.max(Math.round(canvasHeight * resolution), 16),
    );

    // Each step is submitted on its own. The first one is measured.
    for (let i = 0; i < steps; i++) {
      sim.step(i === 0 ? timer.writes(0) : undefined);
    }
    // The push fades while the pointer rests.
    if (stirring) {
      sim.stir.strength *= 0.85;
    }

    const encoder = gpu.device.createCommandEncoder();
    if (steps || !surfaceBuilt) {
      sim.surface(encoder, timer.writes(1));
    }
    surfaceBuilt = true;
    const timestamps = gpu.timestamps
      ? {
          first: timer.writes(2, 'begin') as GPURenderPassTimestampWrites,
          last: timer.writes(2, 'end') as GPURenderPassTimestampWrites,
        }
      : undefined;
    renderer.frame(
      encoder,
      sim,
      camera,
      cameraMoved,
      context.getCurrentTexture().createView(),
      [canvasWidth, canvasHeight],
      timestamps,
    );

    const now = performance.now();
    const readCounts = now - countedAt > 150 ? census.take(encoder, sim, showCounts) : undefined;
    if (readCounts) {
      countedAt = now;
    }
    timer.resolve(encoder);
    gpu.device.queue.submit([encoder.finish()]);

    // Results can only be asked for after submitting.
    timer.collect();
    readCounts?.();
  };

  let lastFrame = performance.now();
  let fps = 60;
  /** When the numbers in the panel were last changed. */
  let statsShownAt = 0;

  const showStats = () => {
    const [step, surface, picture] = timer.ms as [number, number, number];
    const size = `${renderer.width}×${renderer.height}`;
    const gpuTotal = gpu.timestamps ? `, GPU ${(step + surface + picture).toFixed(1)} ms` : '';
    panel.showStats(`${Math.round(fps)} fps`, size + gpuTotal);
    panel.showGpu(
      gpu.timestamps ? `Step ${step.toFixed(1)}, surface ${surface.toFixed(1)}, render ${picture.toFixed(1)} ms` : '',
    );
  };

  const loop = (now: number) => {
    if (deviceLost) {
      return;
    }
    requestAnimationFrame(loop);

    // After a pause, for example in a hidden tab, do not try to catch up.
    const elapsed = Math.min((now - lastFrame) / 1000, 0.1);
    lastFrame = now;
    if (!ready) {
      surfaceBuilt = false;
      pendingTime = 0;
      return;
    }
    fps += (1 / Math.max(elapsed, 1e-3) - fps) * 0.05; // running average

    // How many steps is the elapsed time worth? The rest is kept for the next frame. The small constant keeps rounding
    // noise from turning a steady one step per frame into none and then two.
    let steps = 0;
    if (!paused) {
      const { dt } = sim.quality;
      pendingTime += elapsed * speed;
      steps = Math.min(Math.floor(pendingTime / dt + 0.02), MAX_STEPS);
      pendingTime = steps === MAX_STEPS ? 0 : pendingTime - steps * dt;
    }

    if (renderer.drifting && !paused) {
      timeOfDay = (timeOfDay + elapsed / DAY_LENGTH) % 1;
      Object.assign(settings.light, sunAt(timeOfDay));
    }

    draw(steps, camera.update(elapsed));

    if (now - statsShownAt > 400) {
      statsShownAt = now;
      if (renderer.drifting) {
        panel.showSun();
      }
      showStats();
    }
  };
  requestAnimationFrame(loop);

  // -------------------------------------------------------------------------------------------------------------------
  // For the console and for test/check.mjs. Not part of the published app.

  if (import.meta.env.MODE !== 'production') {
    Object.assign(window, {
      app: {
        settings,
        gpu,
        camera,
        renderer,
        timer,
        setPaused,
        setMode,
        get sim() {
          return sim;
        },
        get ready() {
          return ready;
        },
        /** Run the simulation ahead without drawing. */
        advance: (seconds: number) => {
          for (let i = 0; i < Math.round(seconds / sim.quality.dt); i++) {
            sim.step();
          }
          surfaceBuilt = false;
        },
      },
    });
  }

  await load(quality);
}

main().catch(showError);
