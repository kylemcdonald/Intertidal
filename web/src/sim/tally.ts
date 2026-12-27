/*
 * Tells how much work the next steps have, so that kernels can be dispatched directly.
 *
 * Only the GPU knows how many pressure rows there are. The usual answer is an indirect dispatch, which takes its size
 * from a buffer. But a browser must check every such size before use, and with around 90 dispatches per step that took
 * longer than all of the simulation. The numbers change by a percent or two from one step to the next, so a slightly
 * old number plus a margin does as well. Kernels skip the surplus by themselves.
 */

import type { Gpu } from '../core/gpu';

/** What is counted, in the order of the words in the readback buffer. */
export const RED = 0;
export const BLACK = 1;
export const BLOCKS = 2;

const WORDS = 4;
/** A count may be this many steps old. Up to there the margin covers what can have been added. */
const MAX_AGE = 12;
/** Readbacks on their way at the same time. */
const SLOTS = 6;

export class Tally {
  private readonly free: GPUBuffer[] = [];
  private readonly all: GPUBuffer[] = [];
  private counts: number[] | null = null;
  /** Step after which `counts` was taken. */
  private countedAt = 0;
  /** Goes up with every restart, so that late answers from before are dropped. */
  private run = 0;
  /** Share added on top of a count. Grows if it ever was not enough. */
  private margin = 0.12;
  /** Times that a dispatch turned out too small. For tests. */
  missed = 0;

  constructor(gpu: Gpu) {
    for (let i = 0; i < SLOTS; i++) {
      this.all.push(
        gpu.device.createBuffer({
          label: 'tally',
          size: WORDS * 4,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
      );
    }
    this.free.push(...this.all);
  }

  reset(): void {
    this.run++;
    this.counts = null;
  }

  /** How many to be ready for in `step`, or undefined if there is no recent count. */
  expect(step: number, which: number): number | undefined {
    if (!this.counts || step - this.countedAt > MAX_AGE) {
      return undefined;
    }
    // Older counts need more room, and so do blocks: a crest can enter many at once, and spare ones cost little.
    const age = step - this.countedAt;
    const share = this.margin * (1 + age / 6) * (which === BLOCKS ? 2 : 1);
    return Math.ceil(this.counts[which]! * (1 + share)) + 256;
  }

  /**
   * Record a copy of the counts. Call the returned function after submitting. `used` are the numbers this step was
   * dispatched for; when one was too small, the margin grows.
   */
  take(encoder: GPUCommandEncoder, source: GPUBuffer, step: number, used: (number | undefined)[]) {
    const buffer = this.free.pop();
    if (!buffer) {
      return undefined;
    }
    encoder.copyBufferToBuffer(source, 0, buffer, 0, WORDS * 4);
    const { run } = this;
    return () => {
      buffer.mapAsync(GPUMapMode.READ).then(
        () => {
          const counts = [...new Uint32Array(buffer.getMappedRange())];
          buffer.unmap();
          this.free.push(buffer);
          if (run !== this.run || (this.counts && step < this.countedAt)) {
            return;
          }
          this.counts = counts;
          this.countedAt = step;
          if (used.some((number, i) => number !== undefined && counts[i]! > number)) {
            this.missed++;
            this.margin = Math.min(this.margin * 1.5, 1);
          }
        },
        () => undefined, // the simulation was destroyed
      );
    };
  }

  destroy(): void {
    this.all.forEach((buffer) => buffer.destroy());
  }
}
