# Intertidal

Waves breaking into a basalt inlet, simulated and rendered live in the browser with WebGPU. Every drop, bubble and patch of foam in the picture is a particle that is being simulated while you watch; only the deep water, which nobody sees, does without. Nothing is played back.

**[Live demo](https://jeantimex.github.io/Intertidal/)** (needs a browser with WebGPU, such as a current Chrome, Edge or Safari)

https://github.com/user-attachments/assets/57ce30dd-eba8-4852-a167-de49933edca9

*One minute of the real-time version, filmed frame by frame on High: the finished picture, then the clay, particles, wetness and mesh views compared with it.*

This document explains how it works, as a tutorial. It starts from the equations, goes through the liquid solver step by step, and then spends most of its time on the part that is hardest to find written down: how **spray, foam and bubbles** are born, move, hold together and die. Formulas and constants are the ones in the shaders, and each section names the file to read.

| Folder | What it is |
|---|---|
| [`web/`](web/) | The real-time version described here: TypeScript and WebGPU. Its [README](web/README.md) covers running it and the controls |
| [`rust/`](rust/) | An offline version of the same scene on the CPU, which renders a 4K film |
| [`docs/`](docs/) | The pictures of this page, and [the script](docs/figures.py) that draws the diagrams |

## Contents

1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [What each view shows](#2-what-each-view-shows)
3. [The equations](#3-the-equations)
4. [Liquid solver: PIC and APIC](#4-liquid-solver-pic-and-apic)
5. [Making waves](#5-making-waves)
6. [Whitewater: spray, foam and bubbles](#6-whitewater-spray-foam-and-bubbles)
7. [From particles to a surface](#7-from-particles-to-a-surface)
8. [Drawing the whitewater](#8-drawing-the-whitewater)
9. [Room for another solver: SPH](#9-room-for-another-solver-sph)
10. [Numbers](#10-numbers)
11. [What is simplified](#11-what-is-simplified)
12. [Where to find it in the code](#12-where-to-find-it-in-the-code)
13. [References](#13-references)
14. [Credit and license](#14-credit-and-license)

**Notation.** $`h`$ is the cell size, $`\Delta t`$ the time step, $`\mathbf{x}_p, \mathbf{v}_p`$ the position and velocity of particle $`p`$, $`\varphi`$ the fill fraction of a cell (0 is air, 1 is water), and $`\xi`$ a fresh random number, uniform in $`[0,1)`$. $`S(a,b;x)`$ is the smoothstep ramp from 0 at $`a`$ to 1 at $`b`$:

```math
S(a,b;x) = t^2(3-2t), \qquad t = \min\!\left(\max\!\left(\frac{x-a}{b-a},\,0\right),1\right)
```

Units are metres, seconds and radians unless stated otherwise.

---

## 1. The idea in one minute

There are two simulations, one feeding the other.

* **The liquid.** About three million particles carry the water. In each step they hand their velocity to a grid, the grid makes the flow incompressible, and the particles take the corrected velocity back and move.
* **The whitewater.** Up to two million much smaller particles stand for trapped air. They are born where the liquid tumbles or collides, and are then carried by it. They do not push back on the liquid.

Then the picture: the liquid particles are turned into a smooth surface, and the whitewater is drawn on, in and above it.

![One time step, and one frame](docs/images/pipeline.svg)

The box in the middle matters. Whitewater and rendering never look inside the liquid solver. They only read that shared state, so [another solver can take its place](#9-room-for-another-solver-sph).

## 2. What each view shows

All five pictures show the same instant. The app can switch between them at any time, or compare two with a divider.

### Beauty

![Beauty view](docs/images/view-beauty.jpg)

The finished picture. Look for:

* **White, grey and clear foam.** Only piled-up foam is white. A thin film takes the colour of the water below it.
* **Milky teal water** next to the breaking wave. Those are bubbles still under the surface, scattering light.
* **Dark, sharp-edged gaps** in the foam, where the flow has torn it open.

### Clay

![Clay view](docs/images/view-clay.jpg)

One grey material, no colour, no transparency. This is the view for judging **shape**. The water is the smooth part. The brighter, granular part is foam, which has a small height of its own so that light catches its edges. Bumps in the smooth part would be flaws in the surface reconstruction of [section 7](#7-from-particles-to-a-surface).

### Particles

![Particles view](docs/images/view-particles.jpg)

The whitewater with nothing hidden by shading. The colour is the particle's current kind:

| Colour | Kind | Where to look |
|---|---|---|
| Mint to white | **Foam** at the surface. Brighter where many overlap | Along the crests and in the curved streaks they leave behind |
| Blue | **Bubbles** below the surface | Under the breaking wave, drawn into thin threads by small eddies |
| Orange to yellow | **Droplets** in the air. Yellow is faster | In front of the rock faces that were just hit |
| Dark blue area | The liquid surface | The liquid particles below it are not drawn, or they would hide everything else |

Streaks show the flow: foam collects where surface currents meet and leaves the places where water wells up.

### Mesh

![Mesh view, close up](docs/images/mesh-close.jpg)

The water and the rock as triangles, **one solver cell per square**, each split by a diagonal. This shows the resolution honestly. Anything smaller than a couple of squares, such as fine ripples and single foam bubbles, cannot come from the liquid solver and is added by other means. The renderer has no triangles: this view works out, per pixel, the ones a marching-tetrahedra mesh would have.

### Wetness

![Wetness view](docs/images/view-wetness.jpg)

Orange is rock that water has touched recently, dark is dry rock. Water runs from pale green where it is a thin sheet to dark blue where it is deep. A cell of rock dries with a time constant of 9 s.

---

## 3. The equations

Water at this scale is, very nearly, an incompressible fluid without viscosity. It obeys the Euler equations:

```math
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\,\mathbf{u} = -\frac{1}{\rho}\nabla p + \mathbf{g}, \qquad \nabla\cdot\mathbf{u} = 0
```

with two boundary conditions: the pressure is zero at the open surface, and water does not flow into rock, $`\mathbf{u}\cdot\mathbf{n} = 0`$.

They are solved by **splitting**, one term at a time:

1. **Advection**, the $`(\mathbf{u}\cdot\nabla)\mathbf{u}`$ term. Particles do this by simply moving. On a grid this step blurs the flow; on particles it does not.
2. **Forces**, $`\mathbf{u} \leftarrow \mathbf{u} + \Delta t\,\mathbf{g}`$.
3. **Projection.** Find the pressure that removes all divergence, then subtract its gradient.

Particles are good at the first, grids are good at the third. That is the whole reason for a hybrid method.

## 4. Liquid solver: PIC and APIC

> **Solver module 1 of 1.** Everything in this section is specific to PIC/APIC. Sections 5 to 8 apply to any particle solver.

### 4.1 The grid

![Where velocities live, and the weights of one particle](docs/images/staggered-grid.svg)

The grid is **staggered** (a MAC grid, Harlow and Welch 1965). Pressure sits in the middle of a cell. Each velocity component sits on the faces it flows through. With this layout the divergence of a cell is just what leaves minus what enters, with no averaging, and checkerboard pressure patterns cannot hide.

A particle talks to the 8 nearest faces of each component with trilinear weights. For a face at $`\mathbf{x}_i`$:

```math
w_{ip} = \prod_{a \in \{x,y,z\}} \left(1 - \frac{|x_{i,a} - x_{p,a}|}{h}\right)
```

Water starts with **8 particles per cell**. Every liquid particle has the same mass.

### 4.2 PIC or APIC: what a particle remembers

![PIC and APIC compared](docs/images/pic-apic.svg)

In the **particle-in-cell** method (PIC, Harlow) a particle stores one velocity. Each step it receives an average from the grid and gives an average back. Averaging twice per step wipes out everything smaller than a cell or two, above all rotation. PIC water is stable, but behaves like syrup.

The **affine particle-in-cell** method (APIC, Jiang et al. 2015) also stores how velocity *changes* around the particle: a 3 × 3 matrix $`\mathbf{C}_p`$, one row per velocity component. On the way to the grid, each face receives the velocity the flow has *at that face*:

```math
m_i = \sum_p w_{ip}, \qquad
u_i = \frac{1}{m_i}\sum_p w_{ip}\,\Big(v_{p,a} + \alpha\,\mathbf{c}_{p,a}\cdot(\mathbf{x}_i - \mathbf{x}_p)\Big)
```

Here $`a`$ is the component that lives on face $`i`$ and $`\mathbf{c}_{p,a}`$ is row $`a`$ of $`\mathbf{C}_p`$. After the pressure solve, the way back is:

```math
v_{p,a} = \sum_i w_{ip}\,u_i, \qquad \mathbf{c}_{p,a} = \sum_i \nabla w_{ip}\,u_i
```

With trilinear weights, $`\mathbf{c}_{p,a}`$ is exactly the gradient of the interpolated velocity. This is why it is also useful later: **whitewater reads this gradient to find turbulence, at no extra cost.**

The factor $`\alpha`$ is the *PIC to APIC* slider. 0 is pure PIC, 1 is pure APIC and the default. It is applied in every step, so its effect builds up fast: at 240 steps per simulated second, 0.95 is already visibly calmer than 1.

> **This is not the PIC/FLIP blend.** FLIP (Brackbill and Ruppel 1986; Zhu and Bridson 2005) adds the *change* of the grid velocity to the particle. It loses little energy but is noisy, so it is usually mixed with a few percent of PIC; that is where the well-known 0.95 comes from. APIC does not need that. There is no FLIP in this project.

The same moment, with nothing changed but $`\alpha`$:

| PIC, $`\alpha = 0`$ | APIC, $`\alpha = 1`$ |
|---|---|
| ![PIC](docs/images/solver-pic.jpg) | ![APIC](docs/images/view-beauty.jpg) |

After 5.5 simulated seconds the PIC run holds about a quarter of the kinetic energy per particle (0.021 against 0.076 m²/s²) and a tenth of the whitewater (63 000 against 726 000 particles). It also packs liquid particles more tightly (3.7 against 2.9 million), so the pictures, taken 8 s after a restart, compare behaviour and not equal volumes.

### 4.3 Particles to grid on a GPU

*[`p2g.wgsl`](web/src/shaders/solver/p2g.wgsl), [`sort.wgsl`](web/src/shaders/solver/sort.wgsl)*

Three million particles each add to 24 faces, and many write to the same face at once. Two ideas make this fast and repeatable.

**Integers.** Weights and momenta are multiplied by 65 536 and added with integer atomics. Integer sums do not depend on order, so the result is the same however the GPU schedules its work.

**A window in fast memory.** Every 12 steps a counting sort puts particles in memory by 4 × 4 × 4 cell block. The 256 particles of a workgroup are then neighbours in space too. They add into a private 8³ window in workgroup memory, which is written to the grid once at the end:

![Local window](docs/images/local-window.svg)

```text
for each workgroup of 256 particles, in parallel:
    window ← the 8×8×8 cells around the block of its middle particle
    for each particle p, component a, and each of the 8 faces i:
        w ← trilinear weight
        u ← v[p][a] + α · dot(C[p][a], x[i] − x[p])
        target ← window if i lies inside it, else the global grid
        atomicAdd(target.mass[i],     int(65536 · w))
        atomicAdd(target.momentum[i], int(65536 · w · u))
    add the window to the global grid
```

The few particles that have drifted out of the window still count: they write to the global grid directly.

### 4.4 Fill fraction

*[`fill.wgsl`](web/src/shaders/solver/fill.wgsl)*

Almost everything that follows needs to know *how full* a cell is. The particle count is noisy, so it is smoothed with a [1 2 1] filter along each axis:

```math
\varphi = G_{121} * \left[\min\!\left(\frac{n}{8},\,2\right) + \begin{cases}\tfrac12(1-o) & o < \tfrac12\\ 0 & \text{else}\end{cases}\right]
```

$`n`$ is the number of particles in the cell and $`o`$ the share of its volume that is not rock. The second term counts half of any buried volume as water, or the wall itself would look like an open surface. The water surface is where $`\varphi = 0.5`$.

### 4.5 Forces

*[`gridupdate.wgsl`](web/src/shaders/solver/gridupdate.wgsl)*

Momentum is divided by mass, and gravity (9.81 m/s²) is added to the vertical faces. Incoming waves are imposed near two sides of the box ([section 5](#5-making-waves)). Stirring with the mouse pulls velocities towards the pointer's.

### 4.6 Pressure

*[`matrix.wgsl`](web/src/shaders/solver/matrix.wgsl), [`sor.wgsl`](web/src/shaders/solver/sor.wgsl), [`project.wgsl`](web/src/shaders/solver/project.wgsl)*

The pressure must cancel the divergence of the velocity. To keep constants out of the way, the solver works with $`q = p\,\Delta t/(\rho h)`$, which has the unit of a velocity. For a liquid cell $`c`$ with neighbours $`n`$ across faces $`f`$:

```math
\sum_{f} A_f\,\frac{q_c - q_n}{\theta_f} \;=\; -\sum_{f} A_f\, u_f\,s_f \;+\; b_c
```

$`s_f`$ is $`+1`$ on the upper and $`-1`$ on the lower faces. The three extra ingredients are what separate good water from boxy water.

![Partly open rock faces and the free surface](docs/images/boundaries.svg)

**Rock: $`A_f`$, the open fraction of a face.** The rock is a signed distance field, sampled at cell corners. Along an edge with corner distances $`a`$ and $`b`$ of opposite sign, the open part is $`\max(a,b)/|a-b|`$, and a face takes the mean of its four edges. Openings below 6 % are closed. This is the area-weighted form of Batty et al. (2007) and Ng et al. (2009): water slides along slopes instead of climbing stairs.

**Air: $`\theta_f`$, the distance to the surface.** Setting the pressure to zero in the middle of the next air cell would also give a staircase. The *ghost fluid* idea (Gibou et al. 2002) puts the zero where the surface really is:

```math
\theta_f = \mathrm{clamp}\!\left(\frac{\varphi_c - 0.5}{\varphi_c - \varphi_n},\; 0.15,\; 1\right), \qquad q_n = 0
```

with $`\varphi_c`$ kept at 0.52 or more and $`\varphi_n`$ at 0.48 or less. Between two liquid cells, $`\theta_f = 1`$. The lower limit keeps the system well conditioned.

**Volume: $`b_c`$, drift correction.** Particles slowly bunch up and spread out, and nothing in the equations above notices. So cells with no air next to them get a small divergence on purpose:

```math
b_c = \mathrm{clamp}(0.35\,e_c,\,-0.03,\,0.20)\,\frac{h}{\Delta t}, \qquad
e_c = \begin{cases}\varphi_c - 1 & \text{away from rock}\\[2pt] \max\!\left(\dfrac{n_c}{8\max(o_c,\,0.3)} - 1.35,\;0\right) & \text{next to rock}\end{cases}
```

A cell that is 10 % too full expands by 3.5 % of its volume in one step.

**Solving it.** Red-black successive over-relaxation, $`\omega = 1.8`$, starting from the pressure of the previous step:

```math
q_c \leftarrow q_c + \omega\left(\frac{r_c + \sum_n A_f\,q_n}{D_c} - q_c\right), \qquad D_c = \sum_f \frac{A_f}{\theta_f}
```

where $`r_c`$ is the right-hand side above, the sum runs over liquid neighbours, and $`D_c`$ over faces to liquid and air.

![Red-black ordering](docs/images/red-black.svg)

Active cells are first packed into two lists, red and black, each entry holding all its coefficients. Of 3.7 million cells at High, about 320 000 take part, and the solver visits only those. The number of sweeps is fixed at 16. Volume and energy of the sea are the same as with 44; the warm start and the drift correction keep that from building up.

**Projection.** Finally the gradient is subtracted, on every face with liquid on at least one side:

```math
u_f \leftarrow u_f - \frac{q_{\text{upper}} - q_{\text{lower}}}{\theta_f}
```

*Upper* and *lower* are the cells on either side of the face along its axis. Faces that are closed by rock are set to zero. On the sides of the box the velocity is kept as it was imposed.

### 4.7 Grid to particles, and moving

*[`g2p.wgsl`](web/src/shaders/solver/g2p.wgsl), [`gather.wgsl`](web/src/shaders/solver/gather.wgsl)*

Near the surface some of the 8 faces around a particle hold no usable velocity. Each face therefore carries a mark: *untouched*, *touched by particles*, or *solved*. The sampler uses the best class present and replaces the others by its mean. This takes the place of a separate extrapolation pass. A particle with no usable vertical face just falls.

Then each particle moves with the midpoint rule:

```math
\mathbf{x}_{\text{mid}} = \mathbf{x}_p + \tfrac12\Delta t\,\mathbf{v}_p, \qquad \mathbf{x}_p \leftarrow \mathbf{x}_p + \Delta t\,\mathbf{u}(\mathbf{x}_{\text{mid}})
```

If it ends closer to the rock than $`0.12\,h`$, it is pushed out along the normal and loses the part of its velocity that points into the rock. It keeps the rest, so water slides freely. In crowded cells next to rock, some particles are nudged outwards. Speed is limited to 6 m/s.

### 4.8 One step in full

```text
every 12th step: sort particles by block
P2G              particles → face weights and momenta, cell counts
fill             smoothed fill fraction φ
grid update      velocity = momentum / weight; gravity; incoming waves
matrix           openings, surface distances, drift correction → red and black lists
SOR              16 sweeps
project          subtract the pressure gradient
G2P              velocity and gradient back to particles; move; collide
seed             top up the open-sea side
whitewater       emit → count → cohesion → move                         (section 6)
```

---

## 5. Making waves

*[`waves.wgsl`](web/src/shaders/shared/waves.wgsl), [`waves.ts`](web/src/sim/waves.ts)*

![Shape of a surge, and where it is imposed](docs/images/waves.svg)

The solver box is about 2 × 1.7 m, far too small to grow its own swell. Waves enter through a band along two sides. In it, grid velocities are pulled towards those of an analytic sea, and particles are added or removed to match its height. Everywhere else the water is free: how a wave steepens, breaks and runs up the rock is up to the solver.

**Long waves** travel along a fixed direction $`\mathbf{d}`$ at the shallow-water speed $`c = \sqrt{g H_0}`$, with depth $`H_0 = 0.28`$ m. A surge of amplitude $`a`$ and duration $`w`$ is a steep crest with a trough before and after it. With $`t`$ the time since the crest passed:

```math
\eta = a\left[\mathrm{sech}^2\frac{t}{w} - 0.30\,\mathrm{sech}^2\frac{t + 2.6w}{1.5w} - 0.15\,\mathrm{sech}^2\frac{t - 3w}{1.6w}\right]
```

The $`\mathrm{sech}^2`$ is the profile of a solitary wave. The trough in front makes the water draw back before each wave, as on a real shore. Conservation of mass for a wave travelling at speed $`c`$ gives the matching flow:

```math
u = c\,\frac{\eta}{H_0 + \eta}
```

**Short waves** are 12 sine waves with lengths of about 0.1 to 0.6 m, in random directions within 66° of the main one. Their frequency follows the dispersion relation of gravity waves in water 0.3 m deep, $`\omega^2 = g k \tanh(0.3\,k)`$, and their motion fades with depth as $`e^{kz}`$. Two small, longer sine swells are added on top.

Seven surges with different heights repeat every 9.4 s, with small variations. A very weak current, steered by the mean water level in the inlet, makes up for lost or gained water.

---

## 6. Whitewater: spray, foam and bubbles

The liquid solver knows nothing about air. Yet what people recognise as "real water" is mostly air: droplets thrown up, a white sheet left behind by a breaking wave, a milky cloud below it. These are three states of the same thing, and are simulated as one kind of particle.

![Close-up of foam](docs/images/foam-close.jpg)

The starting point is Ihmsen et al. (2012), *Unified Spray, Foam and Air Bubbles for Particle-Based Fluids*. The main differences:

| | Ihmsen et al. 2012 | Here |
|---|---|---|
| Trapped air is found by | comparing velocities of neighbouring particles | the velocity gradient APIC already has |
| Wave crests | a separate curvature term | covered by the spin part of the gradient |
| Kind is decided by | number of fluid neighbours | fill fraction $`\varphi`$ |
| Foam | carried by the fluid | also swirls, crowds, clings, tears and drains |
| Lifetime | set by how much is generated at once | set by how hard the crash was, used up at a rate that depends on the foam around it |

### 6.1 Life of a particle

![Life of a whitewater particle](docs/images/whitewater-lifecycle.svg)

A particle has a position, a velocity, a random identity, a **kind** and an amount of **life** left. The kind is not fixed. It is worked out again at each update, from the fill fraction where the particle is:

```text
buried ← φ(x) ≥ 0.80,  or φ(x) > 0.55 and φ(two cells above) > 0.6
air    ← φ(x) < 0.10,  and, if it was not spray already:
                       φ(x) < 0.05 and φ(1.4 cells below) < 0.05
kind   ← spray if air,  else bubble if buried,  else foam
```

The extra condition for *air* is hysteresis. Foam rides just at the edge of the water, where $`\varphi`$ is small, and without it would flicker between foam and spray.

### 6.2 Birth: where is air trapped?

*[`emit.wgsl`](web/src/shaders/whitewater/emit.wgsl)*

Each liquid particle asks in each step whether it should release whitewater. It only may if it is **near open air**:

* its cell is neither empty nor full, $`0.06 \le \varphi \le 0.93`$, and
* at least one of the cells two steps up or two steps to the side has $`\varphi \le 0.4`$.

Then two questions decide how much.

![How the birth rate is found](docs/images/emission.svg)

**Is the water turbulent?** Take the velocity gradient $`\mathbf{C}`$ of the particle apart into three motions:

```math
\begin{aligned}
\text{squeeze:}\quad & \mathbf{s} = \min\!\big((C_{xx},\,C_{yy},\,C_{zz}),\,0\big)\\
\text{shear:}\quad & \mathbf{e} = \tfrac12\,\big(C_{xy}+C_{yx},\;C_{xz}+C_{zx},\;C_{yz}+C_{zy}\big)\\
\text{spin:}\quad & \mathbf{r} = \tfrac12\,\big(C_{xy}-C_{yx},\;C_{xz}-C_{zx},\;C_{yz}-C_{zy}\big)
\end{aligned}
```

and combine them into one velocity difference:

```math
D = 0.42\,h\,\sqrt{\frac{0.012}{h}}\;\sqrt{2.6\,|\mathbf{s}|^2 + 0.8\,|\mathbf{e}|^2 + 0.5\,|\mathbf{r}|^2}
```

* **Squeeze** counts most. Streams that run into each other fold air in. Only negative values count: water pulled apart traps nothing.
* **Shear** counts less, or water that merely slides along a wall would foam.
* **Spin** catches the tumbling crest.
* $`\sqrt{0.012/h}`$ roughly cancels the effect of the cell size. Finer grids resolve steeper gradients, and foam should not depend on the quality setting.

**Is it fast?** Slow water does not break up, however much it swirls.

The number of new particles per liquid particle per second is

```math
R = 115\,k\;S(0.06,\,0.40;\,D)\;S(0.15,\,1.2;\,|\mathbf{v}|)
```

where $`k`$ holds the *Amount* slider and a factor that keeps foam per area the same at every quality level. In a step a particle releases $`\lfloor R\,\Delta t + \xi \rfloor`$ of them, which is right on average even when $`R\,\Delta t`$ is far below 1.

**How hard is the crash?** The same two quantities with higher limits give a strength between 0 and 1:

```math
F = S(0.10,\,0.60;\,D)\;S(0.3,\,2.0;\,|\mathbf{v}|)
```

It sets how deep the air is carried and how long its foam will last. A ripple leaves foam that is gone in a second. A breaking wave leaves a sheet that drifts for many.

**The newborn.** Its start is chosen like this:

```text
if φ < 0.36 and |v| > 0.9 m/s and ξ < 0.46:            # thin, fast water: a splash
    spray, a large drop
    v    ← (1 … 1.25) · v + random(−1 … 1) · 0.22 · |v| # a little faster than the water, and scattered
    life ← 3
else:
    foam (it becomes a bubble at once if it is under water)
    x    ← x − (0, 0, 0.09 m · F · ξ²)                  # beaten under, most of them not far
    v    ← v
    life ← (1.4 + 5 F) · (−ln(1 − 0.95 ξ)) + 0.25
```

The logarithm turns a uniform random number into an exponential distribution, cut off at three times its scale. Exponential decay is what makes a patch thin out evenly. With one fixed lifetime it would vanish all at once.

**Foam from the open sea.** Inside the wave band of [section 5](#5-making-waves) the rule above is switched off. There a second, much simpler source lets foam drift in from outside the box, in a lacy pattern made from noise. On a calm sea it also lays down a few round patches.

**Storage.** New particles go into a ring buffer and replace the oldest. There is no list of free slots to manage.

### 6.3 Spray

*[`diffuse.wgsl`](web/src/shaders/whitewater/diffuse.wgsl), [`emit.wgsl`](web/src/shaders/whitewater/emit.wgsl), [`drift.wgsl`](web/src/shaders/whitewater/drift.wgsl), [`droplet.wgsl`](web/src/shaders/whitewater/droplet.wgsl)*

![Spray in front of the rock](docs/images/spray-particles.jpg)

Droplets in the air have three sources: large drops, fine spray, and loose bits of the liquid itself.

**Large drops** are the *spray* of section 6.2. They fly on their own and only feel gravity and air:

```math
\mathbf{v} \leftarrow (1 - \gamma\,\Delta t)\,\mathbf{v} + \Delta t\,\mathbf{g}, \qquad \mathbf{x} \leftarrow \mathbf{x} + \Delta t\,\mathbf{v}, \qquad \gamma = \frac{0.54}{0.35 + \xi_p}\ \text{s}^{-1}
```

$`\xi_p`$ belongs to the droplet and stays the same, so $`\gamma`$ lies between 0.4 and 1.5 per second. Some droplets carry far and some fall short, and a splash opens into a fan instead of staying a clump. (Real drag on such drops grows with the square of the speed. The linear form is cheaper and looks the same over these short flights.)

A droplet that hits rock is gone. One that lands on water becomes foam, with at most 0.35 of life left: a brief white fleck.

**Fine spray** makes a splash look wet instead of coarse. It has a pool of its own with 131 072 slots, so it never takes a slot from foam. The *Amount* slider for spray adds fine droplets and leaves the foam as it is. They are born where thin water ($`\varphi < 0.36`$) is fast and torn. Per liquid particle and second there are

```math
R_\text{fine} = 900\,k'\;S(0.10,\,0.50;\,D)\;S(0.8,\,2.4;\,|\mathbf{v}|)
```

of them, where $`k'`$ holds the slider and a factor for the number of liquid particles. Each droplet has a diameter $`d`$ between 0.28 and 1.1 mm, mostly small, and everything else follows from it. In still air it ends up falling at $`w`$, and it gets there within a time of about $`\tau`$:

```math
w = \frac{4.2\,d^2}{d + 0.06}\ \text{m/s}\quad (d\ \text{in mm}), \qquad \tau = \frac{w}{g}
```

$`w`$ is an approximation: quadratic for tiny droplets, where drag is viscous, and close to linear for larger ones. It gives 1 m/s at 0.28 mm and 4 m/s at 1 mm. With the speed of the air $`\mathbf{a}`$, a light breeze with small eddies, one step is

```math
\mathbf{v} \leftarrow \mathbf{v}_\infty + (\mathbf{v} - \mathbf{v}_\infty)\,e^{-\Delta t/\tau}, \qquad \mathbf{v}_\infty = \mathbf{a} - w\,\hat{\mathbf{z}}
```

This is the exact solution of linear drag, so it is stable for any droplet and step. Because $`\tau = w/g`$, a droplet at rest starts out in free fall. It is gone when it touches rock or water.

Much finer mist is left out on purpose. Droplets of 0.05 mm hang in the air, and drawn as a haze over a scene two metres wide they looked like smoke or a hot spring.

**Loose liquid.** Liquid particles that have left the body of the water cannot form a surface on their own, so they are drawn as droplets too. They are still part of the liquid and keep their mass.

### 6.4 Bubbles

Air that was beaten under is carried by the water and rises through it:

```math
\mathbf{v} = \mathbf{u}(\mathbf{x}) + (0.06 + 0.32\,\xi_p^2)\,\hat{\mathbf{z}}\ \ \text{m/s}
```

There is no buoyancy force here, but a rise *speed*. A small bubble reaches its final speed within a few hundredths of a second, so its acceleration can be left out. The square makes slow bubbles common and fast ones rare. After a crash the big ones are up in no time, while the fine ones hang in the water as a milky cloud. That order is one of the strongest signs of real whitewater.

Under water, life runs at only 0.12 per second, so most bubbles make it to the surface. There they turn into foam and *then* start to age. This is why foam keeps welling up for a while behind a wave that has already passed.

Two details keep bubbles from collecting in one place. Without them, thousands ended up within a few millimetres, pressed into hollows of the rock, and showed as glowing squares in the water.

* **At rock they slide.** Within one cell of a wall, the part of $`\mathbf{v}`$ that points into the rock is removed.
* **In a crowd they scatter.** Each bubble takes a random walk whose diffusion grows with the number of bubbles around it, from zero below 3 per cm³ to 20 cm²/s at 40 per cm³. (These are simulated bubbles, on the scale of the milky water.)

### 6.5 Foam

Foam does the most, and is the hardest to get right. Carrying it with the water alone gives a cloud of dots that spreads until it looks like dust. Five things are added to the velocity $`\mathbf{u}`$ of the water:

```math
\mathbf{v}_{\text{foam}} = \mathbf{u} + \underbrace{\mathbf{v}_{\text{surface}}}_{\text{stay on top}} + \underbrace{\mathbf{v}_{\text{swirl}}}_{\text{lace}} \underbrace{-\,\nabla U}_{\text{cohesion}} + \underbrace{\mathbf{v}_{\text{jitter}}}_{\text{diffusion}} + \underbrace{\mathbf{v}_{\text{elbow}}}_{\text{no overlap}}
```

**Staying on the surface.** Foam floats, so it is steered along $`\nabla\varphi`$ to the level $`\varphi = 0.45`$:

```math
\mathbf{v}_{\text{surface}} = 12\,\text{s}^{-1}\;\frac{\nabla\varphi}{|\nabla\varphi|}\;\mathrm{clamp}\!\left(\frac{0.45 - \varphi}{|\nabla\varphi|},\,-0.6h,\,0.6h\right)
```

The fraction is one Newton step to the surface. The factor closes the gap with a time constant of 1/12 s, softly enough not to jitter.

**Swirl.** Eddies smaller than a cell are missing from the solver, but they are what draws foam into lace. They are replaced by *curl noise* (Bridson et al. 2007), the rotated gradient of a noise field $`N`$:

```math
\mathbf{v}_{\text{swirl}} \propto \big(0.040 + 0.065\,\min(|\mathbf{u}|,2)\big)\left(\frac{\partial N}{\partial y},\,-\frac{\partial N}{\partial x}\right)
```

Such a field has no divergence, so it stirs the foam without making it pile up or thin out by itself. Two sizes are used, with cells of about 4 cm and 1.6 cm, and both change over time. Faster water is stirred more.

**Cohesion.** *[`raft.wgsl`](web/src/shaders/whitewater/raft.wgsl), [`cohere.wgsl`](web/src/shaders/whitewater/cohere.wgsl)*
Real foam is held together by surface tension, and bubbles that are squeezed push back. Doing this between two million particles would need a neighbour search. Instead foam is counted on a flat grid of 6 mm cells, seen from above, and blurred a little. That gives the **cover** $`r`$, where 1 is one closed layer. Foam then slides down the slope of a potential:

```math
U = 0.88\cdot 7.5\times10^{-4}\,\max(r - 0.35,\,0) \;+\; 0.12\cdot 1.3\times10^{-3}\,\min(r^2,\,9) \;-\; 4\times10^{-4}\;G_\sigma * \min(r,\,1.6)
```

$`G_\sigma`$ is a Gaussian blur with $`\sigma = 18`$ mm, and $`U`$ is in m²/s.

![Foam cohesion](docs/images/foam-cohesion.svg)

The first two terms push crowded foam apart. The last one, being blurred, pulls towards foam *a little further away*. In a wide, even area the balance tips at $`r = 0.35`$: this term gathers thinner foam and spreads thicker foam. The blur matters. Without it the attraction would act most strongly on the smallest scales and collapse foam into single points; with it, only structures several centimetres wide are drawn together. The effect is gentle on purpose. Swirl and jitter work against it, so very thin foam still disperses, and pulling harder turns sheets into ropes (try the *Cohesion* slider). The speed from this term is limited to 0.32 m/s.

**Jitter.** A small random walk. Its steps shrink with $`\sqrt{\Delta t}`$, so it spreads foam equally at any time step. In loose foam its diffusion coefficient is about $`6\times10^{-5}`$ m²/s.

**Elbow room.** A few foam particles are bubbles large enough to see ([section 8](#8-drawing-the-whitewater)). Solid-looking spheres must not overlap, so these look at the surrounding 5 × 5 cells, one large bubble per cell, and move away from any they touch.

**Rafts are calmer.** Where foam is dense it acts like a skin. With $`H = S(0.10,\,0.9;\,r)`$, swirl is reduced by up to 60 % and jitter by up to 75 %.

### 6.6 How foam disappears

![How long foam lasts](docs/images/foam-lifetime.svg)

Life is a stock that is used up at a rate that depends on the state:

| State | Life used per second | What it stands for |
|---|---|---|
| Bubble under water | 0.12 | Air cannot escape there |
| Large drop in the air | 0.3 | |
| Foam in a dense raft | 0.65 | Water drains out slowly |
| Loose fine foam | 1.5 | A thin film tears |
| A large bubble on its own | 9 | It pops within moments |

Between raft and loose, the rate is blended with $`H`$. This creates a useful feedback. Where a sheet gets thin, $`r`$ falls, foam there dies faster, and the hole grows. Sheets therefore **tear into holes and threads** and do not simply fade, which is how real foam ends.

A large bubble also shrinks as its life runs out, so it never blinks away at full size.

### 6.7 The whole step

```text
emit        each liquid particle near air: work out D, F, R → release large drops, foam and fine spray
drift       each fine droplet: fall, or end at rock or water
scatter     count foam per 6 mm cell, bubbles per 2h cell; note one large bubble per foam cell
raft        blur the foam count → cover r
cohere      blur widely → potential U
move        for each whitewater particle:
                kind ← spray, foam or bubble, from φ
                move as in 6.3, 6.4 or 6.5
                life ← life − rate · Δt
                push out of rock; drop it if it left the box
volume      bubble count → 3D texture, for milky water
```

Foam and bubbles change slowly, so half of them get the full update in one step and the other half in the next. In between they drift with their last velocity.

---

## 7. From particles to a surface

*[`splat.wgsl`](web/src/shaders/surface/splat.wgsl), [`resolve.wgsl`](web/src/shaders/surface/resolve.wgsl), [`water.wgsl`](web/src/shaders/surface/water.wgsl)*

![From particles to a surface](docs/images/surface.svg)

Once per frame, liquid particles are added into a density grid **twice as fine** as the solver's. With $`d`$ the distance to the particle in units of a fine cell, each adds

```math
W(d) = \frac{1}{9.97}\left(1 - \frac{d^2}{2.5^2}\right)^3 \quad\text{for } d < 2.5
```

This is the *poly6* kernel familiar from SPH. The constant is its integral, $`4\pi\cdot 2.5^3\cdot\tfrac{16}{315}`$. At rest there is one particle per fine cell, so the density inside water is 1.

* **Next to rock** half of the kernel is missing. The density is divided by the share that is not, but by no less than 0.45.
* **Deep inside**, where $`\varphi`$ is above about 0.9, the density is set towards 1, so random gaps do not turn into holes.
* **Two smoothing passes** mix each value with 60 % of the mean of its six neighbours.

The water surface is where the result equals **0.36**. It is found per pixel by marching a ray through the grid and refining the crossing. Only blocks of 8³ cells near water are ever processed, and a coarse grid of their highest and lowest densities lets rays leap through empty space.

**Ripples** of a few millimetres to a few centimetres are too small for the grid. They are added to the surface normal only: many short wave packets with random headings, each moving at the speed of real gravity-capillary waves, $`\omega^2 = gk + (\sigma/\rho)\,k^3`$. They change reflections, not the shape.

## 8. Drawing the whitewater

Physics decides where foam is. Whether it *looks* like foam is decided here.

**Fine foam** *([`foam.wgsl`](web/src/shaders/whitewater/foam.wgsl))*. Each particle adds a soft, wide and faint spot to an image of foam thickness, so neighbours melt into sheets with round edges. A second channel keeps a tiny sharp dome per particle and gives the sheet its grain. Colour follows thickness: a thin film shows the water below, and only a pile turns white. The same is true for real foam, which has no white in it, only many clear surfaces that scatter light.

**Visible bubbles** *([`domes.wgsl`](web/src/shaders/whitewater/domes.wgsl), [`domesize.wgsl`](web/src/shaders/whitewater/domesize.wgsl))*. A small share of foam particles, 3 % in most places and up to 30 % in coarse patches, are drawn as real spheres with a radius of 0.5 to 3.7 mm at full size. Small ones are far more common.

![A bubble resting in the water](docs/images/bubble-dome.svg)

Drawing whole spheres on top of the water is a common mistake: it looks like scattered pearls. A bubble at the surface is mostly under it.

**Bubbles under water** are not drawn one by one. Their number per volume goes into a 3D texture. The ray through the water collects light scattered by them on top of the absorption of the water, and the result is the milky teal below a breaking wave.

**Droplets** *([`drops.wgsl`](web/src/shaders/whitewater/drops.wgsl))* are stretched along their motion as in a short camera exposure. A drop thinner than a pixel is drawn one pixel wide and fainter, so it does not flicker. Fine spray *([`mist.wgsl`](web/src/shaders/whitewater/mist.wgsl))* is drawn as faint streaks about a pixel wide, brighter when the droplets are between the camera and the sun.

| Close-up: finished picture | The same place as particles |
|---|---|
| ![Foam](docs/images/foam-close.jpg) | ![Particles](docs/images/foam-close-particles.jpg) |

On the left, thick white rafts, thin foam breaking into specks, and single bubbles in clear water. On the right, mint foam gathers in the same bands, while blue bubbles below it follow eddies you cannot see from above.

And as a check that whitewater really comes from the motion and is not painted on: with *Wave size* at 0, little more than a thin line along the rock is left after 10 s.

![A calm sea](docs/images/calm-sea.jpg)

---

## 9. Room for another solver: SPH

> **Status: planned, not built.** This section describes the interface that exists today and how a *smoothed particle hydrodynamics* solver is meant to fit in. The choices for SPH are a proposal.

![Room for another solver](docs/images/solver-interface.svg)

PIC/APIC and SPH both carry the liquid on particles. They differ in where pressure is solved: on a grid, or directly between neighbouring particles. Everything after the solver needs only these buffers:

| Buffer | Meaning | PIC / APIC today | How SPH could provide it |
|---|---|---|---|
| `particles` | position, identity | moved in G2P | moved by the SPH integrator |
| `motions` | velocity $`\mathbf{v}`$ and gradient $`\mathbf{C}`$ | from the grid, in G2P | $`\mathbf{v}`$ directly; the gradient as a sum over neighbours, below |
| `cellCounts` | particles per cell | counted in P2G | the same count |
| `fillLevels` | fill fraction $`\varphi`$ | smoothed count | the same shader, unchanged |
| `gridVelocity` | face velocities with validity marks | after projection | one particle-to-grid splat, without a pressure solve |
| `solidDistance`, `openFractions` | rock distance and openings | made once at start | unchanged |

The one real addition is the gradient. The usual SPH estimate is

```math
\mathbf{C}_i = \nabla\mathbf{v}_i \approx \sum_j \frac{m_j}{\rho_j}\,(\mathbf{v}_j - \mathbf{v}_i)\otimes\nabla_i W_{ij}
```

With it, the emission rule of [section 6.2](#62-birth-where-is-air-trapped) works as it is, although its thresholds would need another look: SPH and grid gradients are smoothed over different distances.

**What stays the same:** waves, whitewater, surface, all views and all controls except *PIC to APIC*.

**What to decide:**

* **Spacing.** At $`h/2`$ there are 8 particles per cell, as now. Fill fraction and surface density then need no new constants.
* **Pressure.** Candidates are implicit incompressible SPH (Ihmsen et al. 2014), divergence-free SPH (Bender and Koschier 2015) and position-based fluids (Macklin and Müller 2013).
* **Neighbours.** The counting sort by 4³ blocks already exists. A neighbour search needs finer bins.
* **Rock.** The signed distance field is available at any point, which suits boundary handling with density maps (Koschier and Bender 2017) and needs no boundary particles.
* **Inflow.** The analytic wave velocity can be imposed on particles inside the band.

**Where it goes:** a solver is the set of kernels in [`shaders/solver/`](web/src/shaders/solver/) and their order in `Sim.step()`. SPH would get a folder of its own next to it, and `Sim` would choose between the two. In this document it becomes *solver module 2*, a section beside section 4.

---

## 10. Numbers

| Quality | Cell size | Grid | Time step | Liquid particles, at most | If deep water had them too | Whitewater, at most |
|---|---|---|---|---|---|---|
| Low | 16 mm | 130 × 109 × 55 | 1/120 s | 0.7 M | 0.8 M | 0.7 M |
| Medium | 12 mm | 173 × 145 × 73 | 1/120 s | 1.0 M | 1.9 M | 1.4 M |
| High | 9.5 mm | 219 × 184 × 93 | 1/240 s | 1.7 M | 3.7 M | 2.0 M |
| Ultra | 8 mm | 260 × 218 × 110 | 1/240 s | 2.4 M | 6.0 M | 2.6 M |

The box measures 2.076 × 1.74 × 0.876 m. Playback at speed 1× runs at half the physical rate, because waves this small look hurried at full speed. All times in this document are simulated time.

### Deep water without particles

In PIC and APIC a particle takes its velocity and gradient anew from the grid in every step. All it remembers is where it is, and deep down, where all cells are full, not even that matters. So only the four layers of cells below the surface (and spray) keep particles, about a third of all at Ultra. Below them:

* **Velocity** is looked up on the grid at the place the water came from ([`deep.wgsl`](web/src/shaders/solver/deep.wgsl)). For evenly spread APIC particles the mean result along one axis is exactly Catmull-Rom interpolation. Real particles smooth a little more; compared with them on states of the full simulation, a mix with linear interpolation fits best.
* **Volume** is kept as an account per cell. Folding waves press water together, and the drift correction lets it expand again further down, so nothing may be dropped where particles enter ([`layers.wgsl`](web/src/shaders/solver/layers.wgsl)) or leave ([`refill.wgsl`](web/src/shaders/solver/refill.wgsl)).
* **The level control** aims 13 mm higher. Particles jammed in corners push water apart and used to hold the level up. This number is fitted.

Two runs of the same program drift apart, because waves break chaotically. Measured against one Ultra run in which all water has particles, over 8 s:

| | Another such run | Without deep particles |
|---|---|---|
| Volume of water | 1.000 | 1.008 |
| Kinetic energy | 0.99 | 1.03 |
| Kinetic energy at the surface | 1.00 | 0.88 |
| Foam, bubbles, large drops | 1.00, 1.05, 1.03 | 0.99, 1.13, 0.98 |
| Fine spray | 1.06 | 1.29 |

The scripts are in [`web/tools/`](web/tools/): `record.mjs` and `compare.py` for pictures and totals, `profile.mjs` and `fps.mjs` for time.

### An example

Measured at High with default settings, at three moments after a restart, when all water still had particles and the solver did 36 sweeps:

| | 3 s | 5.5 s | 8.5 s |
|---|---|---|---|
| Liquid particles | 2.75 M | 2.94 M | 3.07 M |
| Cells in the pressure solve | 310 000 | 328 000 | 327 000 |
| Pressure residual (RMS, share of right-hand side) | 3.9 % | 3.8 % | 4.5 % |
| Large drops of spray, without fine spray and liquid droplets | 6 300 | 5 600 | 400 |
| Foam | 185 000 | 280 000 | 257 000 |
| Bubbles | 133 000 | 269 000 | 122 000 |

After 12.6 s, full cells in the inlet held 8 particles in the median, and 90 % of them between 4 and 15.

## 11. What is simplified

This is a simulation made to look right in real time, not an engineering tool. Known shortcuts:

* **Water ignores whitewater.** Foam and bubbles do not slow the water, make it lighter or displace it.
* **No surface tension and no viscosity** in the liquid. Thin sheets break up at the scale of the grid and not where physics would break them. The remaining damping is numerical.
* **No air.** It has no pressure and no wind. A pocket enclosed by water collapses instead of cushioning.
* **The pressure solve stops early**, after a fixed number of sweeps, and the drift correction adds small divergence on purpose. Volume is held in balance, not conserved exactly. Particles are also added and removed in the wave band.
* **Large steps.** At the 6 m/s limit a particle crosses about 2.6 cells per step at High. Most water moves far slower.
* **Trapped particles.** Some liquid particles collect in crevices of the rock and in corners. After 12.6 s, about 12 % of all particles sat in some 640 cells that held more than 100 each. It does not show, but it wastes memory.
* **Whitewater constants are tuned by eye** against footage of real waves. The structure of the model has physical reasons. Its numbers are not measurements.
* **Foam lives on a height map** for cohesion. Under an overhanging crest, foam above and below is counted together.
* **Fine ripples** are a shading effect.

## 12. Where to find it in the code

| Step | File |
|---|---|
| Order of all passes | [`sim/sim.ts`](web/src/sim/sim.ts) |
| Shared parameters, noise | [`shared/common.wgsl`](web/src/shaders/shared/common.wgsl) |
| Particles to grid | [`solver/p2g.wgsl`](web/src/shaders/solver/p2g.wgsl) |
| Pressure system, solve, projection | [`solver/matrix.wgsl`](web/src/shaders/solver/matrix.wgsl), [`solver/sor.wgsl`](web/src/shaders/solver/sor.wgsl), [`solver/project.wgsl`](web/src/shaders/solver/project.wgsl) |
| Grid to particles | [`solver/g2p.wgsl`](web/src/shaders/solver/g2p.wgsl), [`solver/gather.wgsl`](web/src/shaders/solver/gather.wgsl) |
| Rock openings | [`solver/solidface.wgsl`](web/src/shaders/solver/solidface.wgsl) |
| Waves | [`shared/waves.wgsl`](web/src/shaders/shared/waves.wgsl), [`sim/waves.ts`](web/src/sim/waves.ts) |
| Whitewater: birth | [`whitewater/emit.wgsl`](web/src/shaders/whitewater/emit.wgsl) |
| Whitewater: motion and death | [`whitewater/diffuse.wgsl`](web/src/shaders/whitewater/diffuse.wgsl) |
| Whitewater: rafts and cohesion | [`whitewater/scatter.wgsl`](web/src/shaders/whitewater/scatter.wgsl), [`whitewater/raft.wgsl`](web/src/shaders/whitewater/raft.wgsl), [`whitewater/cohere.wgsl`](web/src/shaders/whitewater/cohere.wgsl) |
| Surface | [`surface/`](web/src/shaders/surface/) |
| Views | [`views/`](web/src/shaders/views/) |
| Every default value | [`settings.ts`](web/src/settings.ts) |

## 13. References

**Hybrid particle and grid methods**
* F. H. Harlow, J. E. Welch (1965). [Numerical Calculation of Time-Dependent Viscous Incompressible Flow of Fluid with Free Surface](https://doi.org/10.1063/1.1761178). *Physics of Fluids*.
* J. U. Brackbill, H. M. Ruppel (1986). [FLIP: A method for adaptively zoned, particle-in-cell calculations of fluid flows in two dimensions](https://doi.org/10.1016/0021-9991%2886%2990211-1). *Journal of Computational Physics*.
* Y. Zhu, R. Bridson (2005). [Animating Sand as a Fluid](https://doi.org/10.1145/1073204.1073298). *ACM Transactions on Graphics*.
* C. Jiang, C. Schroeder, A. Selle, J. Teran, A. Stomakhin (2015). [The Affine Particle-In-Cell Method](https://doi.org/10.1145/2766996). *ACM Transactions on Graphics*.

**Boundaries**
* F. Gibou, R. Fedkiw, L.-T. Cheng, M. Kang (2002). [A Second-Order-Accurate Symmetric Discretization of the Poisson Equation on Irregular Domains](https://doi.org/10.1006/jcph.2001.6977). *Journal of Computational Physics*.
* C. Batty, F. Bertails, R. Bridson (2007). [A Fast Variational Framework for Accurate Solid-Fluid Coupling](https://doi.org/10.1145/1276377.1276502). *ACM Transactions on Graphics*.
* Y. T. Ng, C. Min, F. Gibou (2009). [An efficient fluid–solid coupling algorithm for single-phase flows](https://doi.org/10.1016/j.jcp.2009.08.032). *Journal of Computational Physics*.

**Whitewater and noise**
* M. Ihmsen, N. Akinci, G. Akinci, M. Teschner (2012). [Unified Spray, Foam and Air Bubbles for Particle-Based Fluids](https://doi.org/10.1007/s00371-012-0697-9). *The Visual Computer*.
* R. Bridson, J. Houriham, M. Nordenstam (2007). [Curl-Noise for Procedural Fluid Flow](https://doi.org/10.1145/1276377.1276435). *ACM Transactions on Graphics*.
* K. Perlin (2002). [Improving Noise](https://doi.org/10.1145/566654.566636). *ACM Transactions on Graphics*.

**SPH, for the planned solver**
* M. Ihmsen, J. Cornelis, B. Solenthaler, C. Horvath, M. Teschner (2014). [Implicit Incompressible SPH](https://doi.org/10.1109/TVCG.2013.105). *IEEE Transactions on Visualization and Computer Graphics*.
* J. Bender, D. Koschier (2015). [Divergence-Free Smoothed Particle Hydrodynamics](https://doi.org/10.1145/2786784.2786796). *Symposium on Computer Animation*.
* M. Macklin, M. Müller (2013). [Position Based Fluids](https://doi.org/10.1145/2461912.2461984). *ACM Transactions on Graphics*.
* D. Koschier, J. Bender (2017). [Density Maps for Improved SPH Boundary Handling](https://doi.org/10.1145/3099564.3099565). *Symposium on Computer Animation*.
* D. Koschier, J. Bender, B. Solenthaler, M. Teschner (2019). [Smoothed Particle Hydrodynamics Techniques for the Physics Based Simulation of Fluids and Solids](https://doi.org/10.2312/egt.20191035). *Eurographics Tutorials*.

## 14. Credit and license

Intertidal is made by **Yong Su** ([jeantimex](https://github.com/jeantimex)) and released under the [MIT license](LICENSE). You may use, change and share it, also commercially, as long as the copyright notice stays with it.

If it helps your own work, a link back or a citation is very welcome. GitHub shows a ready-made one under *Cite this repository*, from [`CITATION.cff`](CITATION.cff).

**Inspiration.** The idea for this project came from a water simulation by [@tuzuminami](https://x.com/tuzuminami), shared in [this post](https://x.com/tuzuminami/status/2136673791803543788). Thank you!
