/*
 * Everything the panel can tune, and how it reaches the shaders.
 *
 * `settings` is one plain object that the panel writes and the rest of the app reads. At the default values the picture
 * is the reference one, and most values are plain multipliers with 1 as the default.
 *
 * The `...Block` functions turn settings into lists of numbers, in the order in which the shaders declare them. Work
 * that is the same for every pixel, such as the colour of the sun at a given height, is done here once per frame.
 */

export const DEFAULTS = {
  water: { color: '#1a8d9a', clarity: 1, ripples: 1, reflections: 1 },
  light: { direction: -25.8, height: 51.3, sun: 1, sky: 1 },
  motion: { waves: 1, apic: 1 },
  emission: { amount: 1, openSea: 1, shear: 1, speed: 1 },
  foam: { color: '#e2e9ee', coverage: 1, size: 1, bubbles: 1, cohesion: 1, lifetime: 1, spread: 1 },
  bubbles: { brightness: 1, rise: 1, lifetime: 1 },
  spray: { amount: 1, size: 1, drag: 1 },
};
export type Settings = typeof DEFAULTS;
export const settings: Settings = structuredClone(DEFAULTS);

const DEGREE = Math.PI / 180;

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** Smooth ramp from 0 at `low` to 1 at `high`. */
const smoothstep = (low: number, high: number, value: number) => {
  const t = clamp((value - low) / (high - low), 0, 1);
  return t * t * (3 - 2 * t);
};

// ---------------------------------------------------------------------------------------------------------------------
// Colour of water and foam

/** Red, green and blue of a colour such as #1a8d9a, in linear light. Screens store colours with the sRGB curve. */
const toLinear = (hex: string) =>
  [1, 3, 5].map((start) => {
    const value = parseInt(hex.slice(start, start + 2), 16) / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });

/** Linear ratio of a picked colour to the default one: exactly 1 for the default. */
const colorRatio = (hex: string, defaultHex: string) => {
  const usual = toLinear(defaultHex);
  return toLinear(hex).map((value, i) => value / usual[i]!);
};

/** Optical properties of the default water, for red, green and blue. Red is absorbed most, so deep water is teal. */
const SCATTER = [0.03, 0.31, 0.335];
/** Per metre. */
const ABSORB = [17.0, 7.0, 6.2];

/** Look of water and foam, laid out like the part of `View` in view.wgsl that starts at `scatter`. */
export function lookBlock({ water, foam, bubbles }: Settings): number[] {
  // Deep water shows scattered light over absorption, so the picked colour scales that quotient. Absorption also shifts
  // a little, away from the picked colour, so rock seen through the water takes on the same tint.
  const picked = colorRatio(water.color, DEFAULTS.water.color);
  const mean = Math.max((picked[0]! + picked[1]! + picked[2]!) / 3, 1e-3);
  const absorb = ABSORB.map((usual, i) => {
    const shift = clamp(Math.max(picked[i]! / mean, 1e-3) ** -0.5, 0.4, 2.5);
    return (usual * shift) / water.clarity;
  });
  const scatter = SCATTER.map((usual, i) => usual * picked[i]! * (absorb[i]! / ABSORB[i]!));

  // How far that moves the colour of deep water, enlarged to suit pale things such as foam. It is added, not multiplied:
  // the default has so little red that a red pick is many times it, which would make patches of thin water glow. Zero at
  // the default colour.
  const paleTint = picked.map((ratio, i) => clamp(((5 * SCATTER[i]! * 0.75) / ABSORB[i]!) * (ratio - 1), -0.3, 0.35));

  return [
    ...scatter,
    water.ripples,
    ...absorb,
    water.reflections,
    ...colorRatio(foam.color, DEFAULTS.foam.color),
    foam.coverage,
    ...paleTint,
    bubbles.brightness,
  ];
}

// ---------------------------------------------------------------------------------------------------------------------
// Sun and sky

/** Colour and strength of the sun at its default height. */
const SUN_COLOR = [4.95, 4.75, 4.4];
/** How much light one thickness of air takes out of red, green and blue. Blue goes first, which reddens a low sun. */
const AIR_ABSORPTION = [0.045, 0.105, 0.21];
/** Colour of the sky at night, relative to the day. */
const NIGHT_SKY = [0.3, 0.34, 0.46];
/** How a low sun warms the light of the sky. */
const DUSK_SHIFT = [0.1, -0.04, -0.12];
/** The glow around a low sun. */
const DUSK_GLOW = [1.5, 0.62, 0.22];

/** Air the sunlight crosses, relative to the sun overhead (Kasten and Young 1989). `height` in degrees. */
const airMass = (height: number) => 1 / (Math.sin(height * DEGREE) + 0.50572 * (height + 6.07995) ** -1.6364);

/** Rough brightness of the scene for a height of the sun, from the sky and from the sun itself. */
const sceneBrightness = (height: number) =>
  0.45 * smoothstep(-6, 32, height) +
  0.55 * smoothstep(0, 5, height) * Math.exp(-0.105 * airMass(height)) * Math.sin(Math.max(height, 0) * DEGREE);

/**
 * Sun and sky, laid out like the end of `View` in view.wgsl. A low sun shines through more air, which takes out blue
 * first.
 */
export function lightBlock({ light }: Settings): number[] {
  const { height } = light;
  const usualHeight = DEFAULTS.light.height;
  const azimuth = light.direction * DEGREE;
  const level = Math.cos(height * DEGREE); // length of the direction seen from above

  // Direct sun, as a share of the default: how much is left after crossing more or less air, fading out at the horizon.
  const risen = smoothstep(0, 5, height);
  const extraAir = airMass(height) - airMass(usualHeight);
  const sunShare = AIR_ABSORPTION.map((loss) => Math.exp(-loss * extraAir) * risen * light.sun);

  // Light of the sky: between night and day, warmer while the sun is low.
  const day = smoothstep(-6, 32, height) / smoothstep(-6, 32, usualHeight);
  const lowSun = 1 - smoothstep(4, 30, height);
  const skyShare = NIGHT_SKY.map(
    (night, i) => (night + (1 - night) * day) * (1 + lowSun * day * DUSK_SHIFT[i]!) * light.sky,
  );

  // Sun that falls in at a slant spreads over more water, so less of it gets below the surface.
  const slant = 0.35 + (0.65 * Math.sin(height * DEGREE)) / Math.sin(usualHeight * DEGREE);

  // Like a camera or an eye, open up part of the way when the light is weak because of the hour, but not because of the
  // strength sliders.
  const exposure = Math.min((sceneBrightness(usualHeight) / Math.max(sceneBrightness(height), 1e-3)) ** 0.45, 2.2);
  const sun = sunShare.map((value) => value * exposure);
  const sky = skyShare.map((value) => value * exposure);

  // Zeros fill up each vector to four numbers, as WGSL lays them out.
  return [
    Math.sin(azimuth) * level,
    Math.cos(azimuth) * level,
    Math.sin(height * DEGREE),
    0,
    ...sun.map((value, i) => value * SUN_COLOR[i]!),
    0,
    ...sky,
    0,
    ...sun.map((value) => value * slant),
    0,
    ...DUSK_GLOW.map((value) => value * lowSun * smoothstep(-1, 6, height) * light.sun),
    0,
  ];
}

// The path of the sun when it moves by itself: from one side to the other, 55 degrees high at noon.
const SUNRISE = -110;
const SUNSET = 110;
const NOON_HEIGHT = 55;

/** Sun through one day; `time` runs from sunrise at 0 to sunset at 1. */
export const sunAt = (time: number) => ({
  direction: SUNRISE + (SUNSET - SUNRISE) * time,
  height: NOON_HEIGHT * Math.sin(Math.PI * time),
});

/** The time of day that fits a direction, so that the cycle starts where the sun stands. Keeps clear of the night. */
export const dayOf = (direction: number) => clamp((direction - SUNRISE) / (SUNSET - SUNRISE), 0.02, 0.98);

// ---------------------------------------------------------------------------------------------------------------------
// Behaviour of whitewater and particles

/** Laid out like the end of `Params` in common.wgsl, which starts at `seaFoam`. */
export function motionBlock({ motion, emission, foam, bubbles, spray }: Settings): number[] {
  const calm = 1 - Math.min(motion.waves, 1); // 0 at normal waves, 1 on a flat sea
  return [
    emission.openSea,
    spray.amount,
    emission.shear,
    emission.speed,
    foam.lifetime,
    foam.spread,
    bubbles.lifetime,
    bubbles.rise,
    spray.drag,
    motion.apic,
    foam.cohesion,
    calm,
    foam.bubbles,
    // Three more numbers follow in the block. They are constant, and Sim writes them.
  ];
}
