/*
 * Wall-clock time of whole frames: node tools/fps.mjs <dist> <query> [width] [height]
 *
 * Unlike profile.mjs this changes nothing about how passes are recorded, so overhead of the browser counts too.
 */
import { open } from './harness.mjs';

const [dist, query, width = '1920', height = '1080'] = process.argv.slice(2);
const { page, close } = await open(dist, query, { width: Number(width), height: Number(height) });
try {
  const result = await page.evaluate(async () => {
    const { sim, renderer, camera, gpu } = app;
    const size = [innerWidth, innerHeight];
    const format = navigator.gpu.getPreferredCanvasFormat();
    const view = gpu.device.createTexture({ size, format, usage: GPUTextureUsage.RENDER_ATTACHMENT }).createView();
    const stepsPerFrame = Math.max(1, Math.round(1 / 120 / sim.quality.dt));
    const measure = async (frames, moving, steps = stepsPerFrame, draw = true) => {
      await idle();
      const start = performance.now();
      for (let i = 0; i < frames; i++) {
        for (let k = 0; k < steps; k++) {
          sim.step();
        }
        const encoder = gpu.device.createCommandEncoder();
        if (steps) {
          sim.surface(encoder);
        }
        if (draw) {
          renderer.frame(encoder, sim, camera, moving, view, size);
        }
        gpu.device.queue.submit([encoder.finish()]);
        if (i % 3 === 2) {
          await idle();
        }
      }
      await idle();
      return (performance.now() - start) / frames;
    };
    await advanceTo(3);
    await measure(200, false, 0); // settle the picture of the rock
    const times = { resting: [], moving: [], simulation: [] };
    for (let i = 0; i < 3; i++) {
      times.resting.push(await measure(60, false));
      times.simulation.push(await measure(60, false, stepsPerFrame, false));
    }
    for (let i = 0; i < 3; i++) {
      times.moving.push(await measure(60, true));
    }
    return times;
  });
  const median = (list) => list.toSorted((a, b) => a - b)[1];
  console.log(
    query.padEnd(28),
    Object.entries(result)
      .map(([name, list]) => `${name} ${median(list).toFixed(2)} ms (${Math.round(1000 / median(list))}/s)`)
      .join('  '),
  );
} finally {
  await close();
}
