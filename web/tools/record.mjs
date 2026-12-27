/*
 * Records what a build produces, for compare.py: node tools/record.mjs <dist> <query> <output folder> [last second]
 *
 * Once per simulated second it stores the finished picture, a height map of the water and the foam map, and ten times
 * per second a few totals. The camera rests, so every run sees the same rock.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { open } from './harness.mjs';

const [dist, query, folder, last = '8'] = process.argv.slice(2);
mkdirSync(folder, { recursive: true });
const { page, close } = await open(dist, `resolution=100&${query}`, { width: 1600, height: 900 });
const save = (name, base64) => writeFileSync(`${folder}/${name}`, Buffer.from(base64, 'base64'));
const series = [];
try {
  const meta = await page.evaluate(async () => {
    const { sim, gpu, renderer, camera } = app;
    const { device } = gpu;
    const size = [innerWidth, innerHeight];
    const picture = device.createTexture({
      size,
      format: navigator.gpu.getPreferredCanvasFormat(),
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const view = picture.createView();
    window.base64 = (buffer) => {
      const bytes = new Uint8Array(buffer);
      let text = '';
      for (let i = 0; i < bytes.length; i += 32768) {text += String.fromCharCode(...bytes.subarray(i, i + 32768));}
      return btoa(text);
    };
    window.totals = async () => {
      const f = new Float32Array(await readBuffer(sim.resources.fillLevels));
      const v = new Float32Array(await readBuffer(sim.resources.gridVelocity));
      const open = new Float32Array(await readBuffer(sim.resources.openFractions));
      const cell = sim.quality.dx ** 3;
      let volume = 0;
      let energy = 0;
      let surfaceEnergy = 0;
      for (let i = 0; i < f.length; i++) {
        if (open[4 * i + 3] < 0.5 || f[i] < 0.05) {continue;}
        const share = Math.min(f[i], 1);
        const speed2 = v[4 * i] ** 2 + v[4 * i + 1] ** 2 + v[4 * i + 2] ** 2;
        volume += share * cell;
        energy += 500 * share * cell * speed2;
        if (f[i] < 0.93) {surfaceEnergy += 500 * share * cell * speed2;}
      }
      const ww = new Float32Array(await readBuffer(sim.resources.whitewater));
      const bits = new Uint32Array(ww.buffer);
      const kinds = [0, 0, 0];
      let depth = 0;
      for (let i = 0; i < bits.length; i += 8) {
        if (ww[i + 3] <= 0) {continue;}
        kinds[bits[i + 7] & 3] += (window.childrenPerParticle ?? [1, 1, 1])[bits[i + 7] & 3];
        if ((bits[i + 7] & 3) === 2) {depth += ww[i + 2];}
      }
      const mist = new Float32Array(await readBuffer(sim.resources.mist));
      let live = 0;
      for (let i = 3; i < mist.length; i += 8) {live += mist[i] > 0;}
      return {
        time: sim.time,
        volume,
        energy,
        surfaceEnergy,
        spray: kinds[0],
        foam: kinds[1],
        bubbles: kinds[2],
        bubbleHeight: depth / Math.max(kinds[2], 1),
        mist: live,
      };
    };
    window.shoot = async () => {
      for (let i = 0; i < 200; i++) {
        const encoder = device.createCommandEncoder();
        if (i === 0) {sim.surface(encoder);}
        renderer.frame(encoder, sim, camera, false, view, size);
        device.queue.submit([encoder.finish()]);
        if (i % 20 === 19) {await idle();}
        if (renderer.restingFrames > 190 && i > 0) {break;}
      }
      const row = Math.ceil((size[0] * 4) / 256) * 256;
      const buffer = device.createBuffer({
        size: row * size[1],
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer({ texture: picture }, { buffer, bytesPerRow: row }, size);
      device.queue.submit([encoder.finish()]);
      const pixels = base64(await readBuffer(buffer));
      buffer.destroy();
      // Height of the drawn surface over each solver column
      const d = new Float32Array(await readBuffer(sim.resources.surfaceDensity));
      const [sx, sy, sz] = sim.surfaceSize;
      const [nx, ny] = sim.gridSize;
      const heights = new Float32Array(nx * ny);
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          for (let z = sz - 1; z > 0; z--) {
            if (d[(z * sy + 2 * y) * sx + 2 * x] > 0.36) {
              heights[y * nx + x] = (z + 1) * sim.voxel;
              break;
            }
          }
        }
      }
      const drawArgs = new Uint32Array(await readBuffer(sim.resources.drawArgs));
      return {
        pixels,
        heights: base64(heights.buffer),
        foam: base64(await readBuffer(sim.resources.foamLayers)),
        drops: drawArgs[1],
        domes: drawArgs[13],
      };
    };
    return {
      size,
      row: Math.ceil((size[0] * 4) / 256) * 256,
      grid: sim.gridSize,
      foamMap: sim.foamMapSize,
      format: picture.format,
    };
  });
  for (let tenth = 0; tenth <= +last * 10; tenth += 2) {
    const entry = await page.evaluate(async (t) => {
      await advanceTo(t);
      return totals();
    }, tenth / 10);
    if (tenth % 10 === 0 && tenth > 0) {
      const shot = await page.evaluate(() => shoot());
      const name = String(tenth / 10);
      save(`${name}.bgra`, shot.pixels);
      save(`${name}.height`, shot.heights);
      save(`${name}.foam`, shot.foam);
      Object.assign(entry, { drops: shot.drops, domes: shot.domes });
    }
    series.push(entry);
  }
  writeFileSync(`${folder}/run.json`, JSON.stringify({ meta, series }));
} finally {
  await close();
}
