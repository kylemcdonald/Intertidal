/* GPU time per kernel: node tools/profile.mjs <dist> <detail> [time] [width] [height] */
import { open } from './harness.mjs';
// `detail` can carry more of the address: 'ultra&tune=band:6'
const [dist, detail = 'ultra', time = '5.5', width = '1920', height = '1080'] = process.argv.slice(2);
const { page, close } = await open(dist, `detail=${detail}&resolution=100`, { width: +width, height: +height });
try {
  const result = await page.evaluate(async (time) => {
    const { sim, renderer, camera, gpu } = app;
    await advanceTo(time);
    for (let i = 0; i < 4; i++) {await raf();}
    const info = gpu.device.adapterInfo;
    const step = await profile(() => sim.step(), 24);
    const output = gpu.device
      .createTexture({
        size: [innerWidth, innerHeight],
        format: navigator.gpu.getPreferredCanvasFormat(),
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      })
      .createView();
    const frame = await profile(() => {
      const encoder = gpu.device.createCommandEncoder();
      sim.surface(encoder);
      renderer.frame(encoder, sim, camera, true, output, [innerWidth, innerHeight]);
      gpu.device.queue.submit([encoder.finish()]);
    }, 16);
    // Wall clock of whole frames, without the per-kernel passes: 2 steps, surface, picture.
    const frames = 60;
    const perFrame = Math.max(1, Math.round(1 / 120 / sim.quality.dt));
    await idle();
    const start = performance.now();
    for (let i = 0; i < frames; i++) {
      for (let k = 0; k < perFrame; k++) {sim.step();}
      const encoder = gpu.device.createCommandEncoder();
      sim.surface(encoder);
      renderer.frame(encoder, sim, camera, true, output, [innerWidth, innerHeight]);
      gpu.device.queue.submit([encoder.finish()]);
      if (i % 4 === 3) {await idle();}
    }
    await idle();
    const wall = (performance.now() - start) / frames;
    const free = new Uint32Array(await readBuffer(sim.resources.freeSlots, 16))[0];
    const args = new Uint32Array(await readBuffer(sim.resources.drawArgs));
    return {
      info: `${info.vendor} ${info.architecture} ${info.description}`,
      step,
      frame,
      wall,
      perFrame,
      water: sim.maxParticles - free,
      drops: args[1],
      foam: args[5],
      spray: args[9],
      domes: args[13],
    };
  }, +time);
  const show = (title, times) => {
    const sum = Object.entries(times).reduce((a, [name, ms]) => a + (name === 'SPAN' ? 0 : ms), 0);
    console.log(`\n${title}: ${sum.toFixed(3)} ms`);
    delete times.SPAN;
    for (const [name, ms] of Object.entries(times).sort((a, b) => b[1] - a[1]))
      {if (ms > 0.004) console.log(`  ${ms.toFixed(3)}  ${name}`);}
    return sum;
  };
  const { step, frame, ...rest } = result;
  console.log(rest);
  const s = show('one step', step);
  const compute = Object.fromEntries(Object.entries(frame).filter(([n]) => !n.startsWith('draw:')));
  const draw = Object.fromEntries(Object.entries(frame).filter(([n]) => n.startsWith('draw:')));
  const c = show('surface (compute, per frame)', compute);
  const d = show('drawing (per frame)', draw);
  console.log(
    `\nframe = ${rest.perFrame} steps ${(s * rest.perFrame).toFixed(2)} + surface ${c.toFixed(2)} + drawing ${d.toFixed(2)} = ${(s * rest.perFrame + c + d).toFixed(2)} ms GPU; wall ${rest.wall.toFixed(2)} ms`,
  );
} finally {
  await close();
}
