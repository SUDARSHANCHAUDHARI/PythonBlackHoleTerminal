# PythonBlackHoleTerminal

**Web version:** https://blackhole-three.sudarshantechlabs.com

![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Python 3](https://img.shields.io/badge/python-3-blue) ![Terminal](https://img.shields.io/badge/platform-terminal-lightgrey)

> A non-spinning black hole bending the Milky Way behind it, with a glowing disk of hot gas, ray traced on the CPU and drawn in the terminal with 24-bit colour upper half blocks (two square pixels per cell).

PythonBlackHoleTerminal is the terminal version of the ThreeJS BlackHole. Every light ray is traced backwards from the camera through curved space with the page's own law, `x'' = -1.5 h² x / r⁵` in units of the Schwarzschild radius, so the shadow, the photon ring and the lensed far side of the disk come out of the physics rather than being painted on. The gas disk runs from 3 to 14 rs, glows at the Planck colour of its temperature and is brighter on the side that moves toward you (Doppler beaming and gravitational redshift). Drag or use the arrows to orbit, `+` and `-` to zoom. It is a single Python file with no dependencies, for anyone who wants to look at a black hole in a terminal window.

## Overview

`blackhole.py` runs the same scene code as the three.js page, ported line for line from its twin, [ThreeJSBlackHole](https://github.com/SUDARSHANCHAUDHARI/ThreeJSBlackHole). From the fragment shader (lines 180-372): `hash13`, `vnoise`, `fbm`, `planckRGB`, `cubeDir`, `diskSample`, `accel`, `trace`, `rayFor` and `main`. From the script: `resize` (lines 440-459), `updateCamera` (lines 465-476), the input section with `touched`, `setDist`, `orbit`, the pointer, pinch, wheel and key handlers (lines 478-540), the panel (lines 542-577) and `frame` (lines 581-593). The three.js r170 math they use keeps the same operation order: `Vector3.set`, `multiplyScalar`, `negate`, `normalize`, `crossVectors`, `MathUtils.clamp` and `degToRad`, and the output's ACES filmic tone mapping and sRGB transfer. The page draws no random numbers, so every run is the same.

Each terminal cell is an upper half block `▀` with its own top and bottom colour, so every cell holds two square pixels and the frame reads as a small picture rather than letters. The sky is the page's own "MilkyWay" cube map, six 1024 px faces, baked into the file as a 512 x 256 equirectangular map: brightness at full size and colour at 128 x 64.

## Features

- Black hole: Schwarzschild radius 1, the shadow edge at b = 3√3/2 = 2.598 rs. Light bending `accel` = -1.5 h² p / r⁵ (lines 248-251), leapfrog steps of `uStepK` x r, kept in 0.01..4 (lines 257-280).
- Capture below r = 1, escape past max(1.2 x distance, 40) rs while moving outward (lines 265-266 and 474-475).
- Gas disk: inner edge 3 rs (the innermost stable orbit), outer edge 14 rs, hottest ring 14000 K (lines 189-191). The gas turns at 0.7071 r^-1.5 rad per unit of time (line 231) and its clock wraps after 216 turns of the inner edge, about 2.8 hours (lines 436-437).
- Doppler beaming and gravitational redshift on the disk light, switchable (lines 238-243, panel lines 125-126).
- Sky: the "MilkyWay" cube map (lines 390-395), gain 2.0 (line 199).
- Camera: 50 degree vertical field of view, widened when the window is narrower than 1.1:1 (line 450). Starts at azimuth 0.6, elevation 0.12 rad, distance 22 rs (line 427). Distance 6..60 rs, elevation within ±1.45 rad (line 428).
- Orbit: 0.08 rad per arrow key (line 529), 0.005 rad per dragged pixel (line 513). Zoom: x 1.1 per `+` or `-` (lines 533-534).
- After 4 s without input the camera drifts round at 0.04 rad/s (line 587). Frame step capped at 0.1 s (line 582).
- Quality (lines 409-426): Fast (pixel ratio 0.5, step 0.12 r, 220 steps), Balanced (1, 0.08 r, 360 steps), Sharp (1.5, 0.06 r, 500 steps, plus two probe rays per pixel for the sky's level of detail).
- Panel sliders (lines 137-140): Distance 6..60 in steps of 0.5, Gas speed 0..4 in steps of 0.1, Glow 0..2 in steps of 0.05, Exposure 0.3..3 in steps of 0.05.
- Post-processing: bloom with strength 0.8, radius 0.6 and threshold 0.6 (line 404), then ACES filmic tone mapping at exposure 1.1 (lines 169-170).
- Status lines: gas disk, Doppler, quality, distance, gas speed, glow and exposure; then the time, the frame rate and the keys.
- Follows the terminal size and rebuilds its tables on resize, down to a 40 × 16 minimum. The frame loop is capped at 30 fps; below 12 fps it traces at half width and goes back above 22 fps.
- A snapshot mode (`--at`) that prints one plain-text frame and exits, with the size settable through `COLUMNS` and `LINES`.

## Usage

```sh
git clone https://github.com/SUDARSHANCHAUDHARI/PythonBlackHoleTerminal.git
cd PythonBlackHoleTerminal
python3 blackhole.py
```

The picture fills the terminal and follows it when you resize the window. Quit with `Q`, `Esc` or `Ctrl-C`; the terminal is restored on the way out. Tip: shrink the terminal font (`Cmd -`) for more detail.

## Keys

- drag with the mouse: orbit (a cell counts as 8 x 16 pixels of the page)
- `Left` / `Right` / `Up` / `Down`: orbit by 0.08 rad
- `+` or `=`: zoom in by 1.1, `-` or `_`: zoom out by 1.1
- `D`: Gas disk on / off
- `B`: Doppler beaming on / off
- `1` / `2` / `3`: Quality Fast / Balanced / Sharp
- `]` / `[`: Distance one slider step (0.5 rs) further / closer
- `S` / `s`: Gas speed +/- 0.1
- `G` / `g`: Glow +/- 0.05
- `E` / `e`: Exposure +/- 0.05
- `M`: show / hide the settings panel
- `Space`: pause / resume
- `Q` or `Esc`: quit

The mouse wheel is ignored; use `+` and `-` to zoom.

## Options

- `--quality fast|balanced|sharp` (default balanced), `--distance RS` (6..60, default 22), `--speed X` (0..4, default 1), `--glow X` (0..2, default 0.8), `--exposure X` (0.3..3, default 1.1), `--no-disk`, `--no-doppler`: the panel.
- `--reduced-motion`: as the browser's reduced-motion setting, the gas and the drift stand still.
- `--seed N`: accepted, but the page draws no random numbers, so every run is the same anyway.
- `--at T` steps the page at 1/60 s from 0 to T seconds and prints one plain-text frame: 2 status lines plus the picture as an ASCII ramp, no escape codes. Repeatable.
  ```sh
  python3 blackhole.py --at 3
  ```
- The frame size follows the terminal. Set `COLUMNS` and `LINES` to pick a size, for example `COLUMNS=120 LINES=40 python3 blackhole.py --at 3`. The smallest size is 40 × 16.
- `--selftest`, `--selftest-control`, `--dump N` (JSON lines for the twin).
- Hidden: `--bench N`, and `--bake BMP_FOLDER` (regenerates the embedded sky from the page's six faces converted to BMP).

## Requirements

- Python 3, standard library only. Nothing to install.
- A terminal with truecolor (24-bit) support, such as iTerm2, Kitty, WezTerm, Ghostty or Windows Terminal.
- The keys and mouse need a POSIX terminal (macOS or Linux). Elsewhere the scene runs without them.

## How It Works

- **Scene code.** The page's shader functions and its script are ported line for line. `checks/js-twin.mjs` compiles the page's own GLSL to JavaScript, runs it and the page's script for 240 frames of scripted input (keys, drags, a pinch, the wheel, every panel control, two resizes), and compares 36,999 values with this program: they match to 3e-11.
- **Rays.** The hole is round, so every ray stays in its own plane and its path depends only on the angle between it and the line to the hole. The program traces 1024 such paths once, then places each pixel's ray on its plane and finds where it crosses the disk. Orbiting sideways around the hole's axis only turns the disk and the sky, so the drift and the left and right keys cost no new tracing; changing the height places the pixels on their planes again, and changing the distance traces the 1024 paths again.
- **Edge.** The page smooths the shadow edge and the photon ring with four extra rays per pixel on Balanced and Sharp. That code is ported and checked by the twin, but the terminal picture does not use it: it traces one ray per terminal pixel.
- **Gas.** The disk's noise is looked up in a 128 x 640 table of the page's `fbm` in radius and angle. Against the page's own `trace()` for every pixel, the disk colour is within 3% (median) and 10% (90% of pixels).
- **Sky and glow.** The sky reads the baked map at the level of detail the page's quad derivatives or probe rays would pick. The glow follows three.js `UnrealBloomPass`: five Gaussian blurs on halved grids, sized as on a 1920 pixel wide window. ACES and the sRGB curve are three.js r170's, checked by the twin.
- **Speed.** At 120 × 40 on an M4 Pro, uncapped: about 39 fps on Balanced, 41 fps on Fast and 26 fps on Sharp. The live program is capped at 30 fps.

## Checks

```sh
python3 -B blackhole.py --selftest            # exit 0, 13 PASS lines, about 2 s
python3 -B blackhole.py --selftest-control    # exit 1
node checks/js-twin.mjs                       # exit 0, about 1 s
node checks/js-twin.mjs --control             # exit 1
```

`checks/js-twin.mjs` needs the twin checked out at `../../ThreeJS/ThreeJSBlackHole`, three.js r170 in its `checks/vendor/`, and Node 18 or newer.

## Tech Stack

- **Language**: Python 3, standard library only — no `pip install`, no `requirements.txt`
- **Rendering**: 24-bit ANSI escape codes, one upper half block `▀` per cell with separate top and bottom colours
- **Input**: `termios` and `tty` for cbreak-mode keys and SGR mouse reports, both optional — without them (Windows) the scene runs without keys
- **Maths**: Schwarzschild null geodesics by leapfrog integration, value-noise fbm, Planck colours, Doppler and gravitational shifts, Gaussian bloom, ACES tone mapping, ported or matched to the three.js twin
- **Build**: none

## License

MIT © 2026 Sudarshan Kishor Chaudhari (SudarshanTechLabs) — see [LICENSE](LICENSE).

---

## About

I'm Sudarshan Kishor Chaudhari, a Senior Quality Engineer, Test Automation specialist, and AI systems builder based in Bangkok, Thailand.

I have 13+ years of experience in software quality engineering, working across SaaS, fintech, gaming, web, mobile, cloud, and digital signage platforms. My background combines hands-on test automation with QA leadership, test strategy, CI/CD, release quality, production investigation, and cross-platform validation.

Alongside my professional QA career, I run [SudarshanTechLabs](https://sudarshantechlabs.com/), my independent engineering and product lab where I design, build, test, and ship software across Android, web, AI, cybersecurity, developer tooling, and cross-platform applications.

### What I work on

- ⚙️ **Quality Engineering & Test Automation** — Playwright, Selenium, Cypress, Appium, API testing, automation frameworks, end-to-end testing, CI/CD, release gates, GitHub Actions, risk-based testing, and production validation
- 🤖 **AI Systems & Automation** — AI agents, multi-agent orchestration, MCP servers, AI-assisted QA, prompt tooling, developer workflows, automation systems, and Claude Code plugins
- 📱 **Mobile & Cross-Platform Applications** — Android applications built with Kotlin and Jetpack Compose, Google Play releases, automated build and publishing pipelines, and cross-platform development spanning iOS, web, Windows, and macOS
- 🌐 **Web Applications & Platforms** — Full-stack applications using Next.js, TypeScript, Firebase, Cloudflare, REST APIs, and modern web infrastructure
- 🛠️ **Developer Tooling & CLI Engineering** — Rust, Python, TypeScript, CLI utilities, multi-repository tooling, build automation, release tooling, and engineering productivity systems
- 🛡️ **Cybersecurity & Observability** — Threat detection, log analysis, security auditing, vulnerability assessment, monitoring, and security-focused developer tools
- 📺 **Digital Signage & Device Platforms** — Content validation, playback testing, device compatibility, production investigation, monitoring, and QA across diverse hardware and operating-system environments

My work sits at the intersection of quality engineering, automation, AI, and software development. I approach products with a QA mindset from the beginning: understanding failure modes, designing for testability, automating repetitive work, and building release confidence into the engineering process.

Through SudarshanTechLabs, I also build products and tools from idea to production, covering architecture, development, testing, CI/CD, automation, monitoring, and ongoing maintenance.

🌐 [sudarshantechlabs.com](https://sudarshantechlabs.com/) · 💼 [LinkedIn](https://linkedin.com/in/sudarshan-chaudhari) · 🐙 [GitHub](https://github.com/SUDARSHANCHAUDHARI) · ✉️ [sunny.sudarshan@gmail.com](mailto:sunny.sudarshan@gmail.com)
