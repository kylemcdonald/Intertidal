/*
 * Shared by the measuring scripts in this folder: serves a build, opens it in headless Chrome and adds helpers to the
 * page. `profile` times every kernel and render pass on its own, without any change to the app.
 */
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import puppeteer from 'puppeteer-core';
import { preview } from 'vite';

const findChrome = () => {
  if (process.env.CHROME) {return process.env.CHROME;}
  const cache = `${homedir()}/.cache/ms-playwright`;
  const found = existsSync(cache)
    ? readdirSync(cache)
        .filter((name) => /^chromium-\d+$/.test(name))
        .sort()
        .map((name) => `${cache}/${name}/chrome-linux64/chrome`)
        .filter(existsSync)
    : [];
  return found.at(-1) ?? '/usr/bin/google-chrome';
};

export async function open(dist, query, { width = 1920, height = 1080 } = {}) {
  const server = await preview({
    root: new URL('..', import.meta.url).pathname,
    logLevel: 'error',
    build: { outDir: dist },
    preview: { port: 0, host: '127.0.0.1' },
  });
  const browser = await puppeteer.launch({
    executablePath: findChrome(),
    headless: true,
    protocolTimeout: 600000,
    args: [
      '--no-sandbox',
      '--enable-unsafe-webgpu',
      '--ignore-gpu-blocklist',
      '--enable-features=Vulkan',
      '--use-angle=vulkan',
      '--disable-vulkan-surface',
      '--enable-webgpu-developer-features',
      '--disable-dawn-features=timestamp_quantization',
    ],
  });
  const page = await browser.newPage();
  // The first request for an adapter fails while the GPU process is still starting, so wait for it here.
  await page.goto('chrome://gpu');
  await page.waitForFunction(() => navigator.gpu.requestAdapter().then(Boolean), { timeout: 15000, polling: 300 });
  await page.setViewport({ width, height });
  page.on(
    'console',
    (m) => ['error', 'warn', 'warning'].includes(m.type()) && console.error('page:', m.text().slice(0, 600)),
  );
  page.on('pageerror', (e) => console.error('page:', String(e)));
  await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/?${query}`);
  // Stop at once when the app shows an error, instead of waiting for the timeout.
  const started = await page
    .waitForFunction(() => window.app?.ready || document.querySelector('#status.error')?.textContent, {
      timeout: 25000,
    })
    .then((handle) => handle.jsonValue())
    .catch((error) => String(error));
  if (started !== true) {
    const state = await page.evaluate(() => document.getElementById('message')?.textContent).catch(String);
    await browser.close();
    await server.close();
    throw new Error(`Loading stopped at "${state}". The app did not start: ${String(started).trim()}`);
  }
  await page.evaluate(installHelpers);
  return {
    page,
    close: async () => {
      await browser.close();
      await server.close();
    },
  };
}

/** Runs in the page. */
function installHelpers() {
  app.setPaused(true);
  const { device } = app.gpu;
  const idle = () => device.queue.onSubmittedWorkDone();
  // The app's own frame loop would mix its passes and its load into the measurements. It asks for the next frame by the
  // global name, so replacing that ends it.
  const nativeRaf = requestAnimationFrame.bind(window);
  window.requestAnimationFrame = () => 0;
  const raf = () => new Promise(nativeRaf);

  window.readBuffer = async (buffer, size = buffer.size) => {
    const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0);
    readback.destroy();
    return copy;
  };

  /** Advance to a simulated time in seconds, in batches, so that the driver never sees one huge submission. */
  window.advanceTo = async (time) => {
    while (app.sim.time < time - 1e-6) {
      const left = Math.round((time - app.sim.time) / app.sim.quality.dt);
      for (let i = 0; i < Math.min(left, 24); i++) {app.sim.step();}
      await idle();
    }
  };

  /** Mean GPU milliseconds per kernel and render pass, per call of `work`. */
  window.profile = async (work, repeats) => {
    const CAPACITY = 4096;
    const querySet = device.createQuerySet({ type: 'timestamp', count: CAPACITY });
    const names = [];
    const nextPair = (name) => {
      const first = names.length * 2;
      names.push(name);
      return { querySet, beginningOfPassWriteIndex: first, endOfPassWriteIndex: first + 1 };
    };
    const original = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (descriptor) => {
      const encoder = original(descriptor);
      const beginCompute = encoder.beginComputePass.bind(encoder);
      const beginRender = encoder.beginRenderPass.bind(encoder);
      encoder.beginComputePass = () => {
        let pass;
        let current;
        return {
          setPipeline(pipeline) {
            if (pipeline !== current) {
              pass?.end();
              pass = beginCompute({ timestampWrites: nextPair(pipeline.label) });
              current = pipeline;
            }
            pass.setPipeline(pipeline);
          },
          setBindGroup: (...a) => pass.setBindGroup(...a),
          dispatchWorkgroups: (...a) => pass.dispatchWorkgroups(...a),
          dispatchWorkgroupsIndirect: (...a) => pass.dispatchWorkgroupsIndirect(...a),
          end: () => pass?.end(),
        };
      };
      encoder.beginRenderPass = (descriptor) => {
        let pass;
        return {
          setPipeline(pipeline) {
            pass = beginRender({ ...descriptor, timestampWrites: nextPair(`draw:${pipeline.label}`) });
            pass.setPipeline(pipeline);
          },
          setBindGroup: (...a) => pass.setBindGroup(...a),
          draw: (...a) => pass.draw(...a),
          drawIndirect: (...a) => pass.drawIndirect(...a),
          end: () => pass.end(),
        };
      };
      // Resolve in the same command buffer: across submissions Chrome returns zeros for render passes.
      const firstName = names.length;
      const finish = encoder.finish.bind(encoder);
      encoder.finish = () => {
        const count = names.length - firstName;
        if (count) {
          const size = count * 16;
          const buffer = device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
          encoder.resolveQuerySet(querySet, firstName * 2, count * 2, buffer, 0);
          parts.push(buffer);
        }
        return finish();
      };
      return encoder;
    };
    const parts = [];
    const totals = {};
    let span = 0;
    try {
      for (let r = 0; r < repeats; r++) {
        names.length = 0;
        work(r);
        const times = [];
        for (const part of parts.splice(0)) {
          times.push(...new BigUint64Array(await readBuffer(part)));
          part.destroy();
        }
        span += Number(times.at(-1) - times[0]) / 1e6 / repeats;
        window.lastTimeline = names.map((name, i) => [
          name,
          ...[0, 1].map((k) => Number(times[2 * i + k] - times[0]) / 1e6),
        ]);
        names.forEach((name, i) => {
          totals[name] = (totals[name] ?? 0) + Number(times[2 * i + 1] - times[2 * i]) / 1e6 / repeats;
        });
      }
    } finally {
      device.createCommandEncoder = original;
      querySet.destroy();
    }
    // From the first pass to the last, including clears, copies and waits in between.
    totals.SPAN = span;
    return totals;
  };
  window.idle = idle;
  window.raf = raf;
}
