# PythonBlackHoleTerminal Repository Instructions

## Scope

PythonBlackHoleTerminal is a single Python 3 script, `blackhole.py`, that ray traces a non-spinning black hole with a glowing gas disk in front of the Milky Way. It draws with 24-bit colour upper half blocks in the terminal. It uses the standard library only and has no build step. `checks/js-twin.mjs` is a Node script that compares it with its three.js twin. Do not add third-party packages (numpy included), a `requirements.txt`, a framework, a curses dependency, a backend or analytics unless the project owner explicitly asks.

## Behavior contracts

- Standard library only. `termios` and `tty` are optional: without them (non-POSIX) the scene plays without keyboard or mouse controls.
- The scene code (the `PAGE` section, down to `END PAGE`) is a line-for-line port of `ThreeJSBlackHole/index.html`: the fragment shader's `hash13`, `vnoise`, `fbm`, `planckRGB`, `cubeDir`, `diskSample`, `accel`, `trace`, `rayFor` and `main`, and the script's `resize`, `updateCamera`, input handlers, panel and `frame`, plus the three.js r170 vector methods they call. Same constants with their index.html line numbers, same function order and names in snake_case, and the same floating-point operation order. Keep the two in step, and never change the page to make the port pass.
- Do not use `sum()` on floats inside the port: since Python 3.12 it uses compensated summation and stops matching the page's plain `+=` loops.
- The GLSL built-ins in the port (`fract`, `mix`, `clamp`, `smoothstep`, `normalize`, `dot`, `cross`, `inversesqrt`) are defined exactly as `checks/js-twin.mjs` defines them when it runs the page's shader. Change both or neither.
- Each terminal cell is an upper half block `▀`: foreground = top pixel, background = bottom pixel. The picture is the page's shader on the CPU (planar ray paths, a gas table, the baked sky), then the page's bloom, ACES tone mapping and sRGB output. `--selftest` holds the fast renderer to the ported `trace()`.
- The sky is the page's "MilkyWay" cube map, baked into `SKY_DATA` by the hidden `--bake` option. Do not hand-edit `SKY_DATA`.
- Keys: arrows orbit and `+ = - _` zoom through the page's own key handler; `D` disk, `B` Doppler, `1 2 3` quality, `[ ]` distance, `S/s` gas speed, `G/g` glow, `E/e` exposure, `M` panel, Space pause, `Q` or `Esc` quit. A mouse drag orbits through the page's pointer handlers; the wheel is ignored.
- Everything that depends only on the terminal size, the camera height or the distance is cached in `Renderer`. The live loop is capped at 30 fps and traces at half width below 12 fps, going back above 22 fps. Balanced runs at about 39 fps uncapped at 120 × 40, so keep it above 30.
- Two status lines sit at the top: `black hole · gas disk on · Doppler on · balanced · 22 rs · gas speed 1.0× · glow 0.80 · exposure 1.10`, then the time, frame rate and keys.
- `--at T` runs the page from 0 to T seconds in 1/60 s steps and prints one plain-text frame (no escape codes, one letter per cell from ` .,:-~=+*vxo%#&W@`) with the two status lines on top, sized to the terminal (`COLUMNS` and `LINES` win), and exits 0. It never touches terminal modes.
- The live view needs at least 40 × 16; below that it shows "Make the terminal at least 40x16." instead of drawing. A resize rebuilds the size tables and keeps the scene running.
- On every exit (`Q`, `Esc`, Ctrl+C or an error) the terminal is restored: input mode, mouse reporting off, cursor shown, alternate screen left.
- Change the look only when the project owner asks, one part at a time.

## Verification

Byte-compile the script, run the self-checks and the twin check, and print snapshots before committing:

```sh
PYTHONPYCACHEPREFIX="$TMPDIR/pycache" python3 -m py_compile blackhole.py         # no __pycache__ in the repo
python3 -B blackhole.py --selftest                                              # exit 0, 13 PASS lines
python3 -B blackhole.py --selftest-control                                      # exit 1: the light-bending acceleration loses a third
node checks/js-twin.mjs                                                         # exit 0: --dump 240 matches the page to 1e-9
node checks/js-twin.mjs --control                                               # exit 1: the page's gas speed is nudged by 1e-6
COLUMNS=120 LINES=40 python3 -B blackhole.py --at 3                             # exit 0: 2 status lines, then 38 picture rows
COLUMNS=30 LINES=10 python3 -B blackhole.py --at 1                              # exit 0: "Make the terminal at least 40x16."
COLUMNS=120 LINES=40 python3 -B blackhole.py --bench 90                         # frame rate: balanced, half width, fast, sharp
```

`checks/js-twin.mjs` cuts the page's functions and sections out of `../../ThreeJS/ThreeJSBlackHole/index.html` (relative to this repository) by name and section marker, and reads three.js r170 from that repository's `checks/vendor/`. It stops with exit 2 if the page, a function or three.js is missing. If the page's code changes, port the change here and run the twin check again.

The live view, colours, keys and mouse only show in a real terminal, so ask the owner to run `python3 blackhole.py` and confirm. Do not use screenshots or recordings unless the project owner explicitly authorizes that exact action in the current request.

## Repository safety

- Use `SUDARSHANCHAUDHARI <sunny.sudarshan@gmail.com>` for Git operations.
- Stage files explicitly; do not use `git add .`.
- Never commit `.env*`, credentials, private keys, host-local state, or generated caches.
- Visibility is not decided yet. Treat everything committed here as if it will be world-readable.
- Do not add GitHub Actions workflows.
