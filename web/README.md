# Intertidal: real-time WebGPU version

The same inlet, waves and look as the offline film in [`../rust`](../rust), simulated and rendered live in the browser. The only runtime dependency is [lil-gui](https://lil-gui.georgealways.com) for the control panel.

```sh
npm install
npm run dev      # development server
npm run build    # type-check and build to dist/
npm run preview  # serve the build
npm run check    # regression check in headless Chrome, about a minute
npm run format   # lay out all code with Prettier
npm run lint     # look for mistakes with oxlint; lint:fix repairs what it can
```

Every push to `main` that changes this folder is built and published to [GitHub Pages](https://jeantimex.github.io/Intertidal/) by [`deploy.yml`](../.github/workflows/deploy.yml).

Needs a browser with WebGPU and a reasonably capable graphics card. If it runs slowly, lower **Detail** or **Resolution** in the settings (the gear at the top left). Both, and the view, are kept in the address: `?view=mesh&detail=high&resolution=100`.

| Input | Action |
|---|---|
| Drag / scroll or pinch | Orbit / zoom |
| Right-drag or Shift-drag | Stir the water |
| `1` to `5` | Beauty, Clay, Particles, Wetness, Mesh |
| Drag the divider | In any view but Beauty: compare Beauty (left) with that view (right); double-click to centre |
| Space, `R`, `C`, `S`, `H` | Pause, restart, reset camera, open or close the settings, hide everything |

The panel also tunes the water (color, clarity, PIC to APIC), the sun (direction, height, strength, or a day cycle), and how whitewater forms and looks. **Wave size** 0 is a calm sea with drifting foam. Double-click a row to put its default back; changed values are tinted.

## How it works

The [main README](../README.md) explains the simulation in depth, with formulas and pictures. This is the short version.

Everything below runs in compute and fragment shaders; TypeScript only schedules it.

| Folder | Holds |
|---|---|
| `src/core/` | WebGPU helper, GPU timing |
| `src/sim/` | Solver schedule, wave schedule, particle count |
| `src/ui/`, `src/settings.ts` | Control panel; every tunable value and its default |
| `src/render/` | Frame passes, rock volume, camera |
| `src/shaders/rock/` | Rock shape, baking, rock pass |
| `src/shaders/solver/`, `whitewater/`, `surface/` | Liquid, foam and spray, the drawn water surface |
| `src/shaders/views/` | One file per view; `shade.wgsl` only picks between them |
| `src/shaders/shared/`, `post/` | Camera, light and noise; bloom and tone mapping |
| `vite.config.mjs` | Leaves shader comments out of the published build |
| `test/` | `npm run check`: floating rock, rock distances, water level, every view, shader errors |

After an intended change to the rock, store its new reference picture with `npm run check -- --update`.

1. **Liquid** (`sim/sim.ts`): particles carry velocity and its gradient (APIC) to a staggered grid and back. Pressure is solved with red-black over-relaxation, starting from the previous step, with partly open cells at the rock and a sub-cell free surface. A periodic counting sort keeps particles near each other in memory, so each workgroup can add up its own small window of the grid in local memory before writing it. Pressure rows are packed in the same order.
2. **Whitewater**: air is trapped where streams run into each other or a crest tumbles, more so the faster the water moves (after [Ihmsen et al. 2012](https://cg.informatik.uni-freiburg.de/publications/2012_CGI_sprayFoamBubbles.pdf)). It goes down as bubbles, rises (big ones fast, fine ones slowly) and becomes foam at the surface. Only foam at the surface ages: a hard crash leaves foam that lasts longer, thick foam drains slowly, and a thin film tears into holes. The larger bubbles push each other apart and are drawn as real spheres seated in the water (`domes.wgsl`), so only their caps show.
3. **Surface**: particles are splatted into a density grid at twice the simulation resolution, smoothed and ray-marched. Only 8³ blocks near water are built or searched.
4. **Rock** (`terrain.wgsl`): a signed distance field baked to a 3D texture at start-up, with fine detail added where rays land. Baking removes anything without support and then measures true distances (`clearance.wgsl`), so rays cannot step through walls. The solver reads the same texture. While the camera rests, 24 jittered samples accumulate and are then reused. While it moves, each frame shades one tile in eight and carries the others over from the previous picture.
5. **Shading** (`views/`): refraction, coloured absorption, scattering from bubbles, reflections, wet and dry rock, then foam, droplets, bloom and tone mapping. There are no stored triangles: the Mesh view works out the ones the surfaces would have on the solver's grid.

**Speed** 1× is half the physical rate: the inlet is only a few metres wide, and waves that small look rushed at full rate.

Only water near the surface has particles (see *Deep water without particles* in the main README).

| Simulation setting | Cell size | Liquid particles (limit) | Foam and spray (limit) |
|---|---|---|---|
| Low | 16 mm | 0.7 M | 0.7 M |
| Medium | 12 mm | 1.0 M | 1.4 M |
| High | 9.5 mm | 1.7 M | 2.0 M |
| Ultra | 8 mm | 2.4 M | 2.6 M |

The film uses 6 mm cells and about 11 M particles. The wave schedule is the film's, repeated with small variations. There is no sound.
