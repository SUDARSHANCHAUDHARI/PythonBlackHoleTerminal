#!/usr/bin/env python3
"""A ray-traced black hole bending the starlight behind it, with a glowing disk of hot gas, for the terminal
(truecolor half blocks, Python standard library only).

Run:       python3 blackhole.py [--quality fast|balanced|sharp] [--distance 6-60] [--speed 0-4] [--glow 0-2] ...
Snapshot:  python3 blackhole.py --at 3      (one plain-text frame)
Checks:    python3 blackhole.py --selftest | --dump 240

The PAGE section below is a line-for-line port of the three.js page (ThreeJS/ThreeJSBlackHole/index.html): its
fragment shader (hash13, vnoise, fbm, planckRGB, cubeDir, diskSample, accel, trace, rayFor, main) and its script
(resize, updateCamera, touched, setDist, orbit, the pointer, wheel and key handlers, the panel and frame).
checks/js-twin.mjs runs the page's own code (the GLSL compiled to JavaScript) and compares it with --dump.
"""
import argparse
import base64
import bisect
import json
import math
import os
import re
import select
import shutil
import signal
import struct
import sys
import time
import zlib
from decimal import Decimal, ROUND_HALF_UP

try:
    import termios
    import tty
except ImportError:  # non-POSIX: run without keyboard or mouse controls
    termios = tty = None

SEED = 20261220      # the twin check's seed for Math.random; the page itself draws no random numbers


# ================================ JS semantics the port needs ================================
def js_round(x):
    """Math.round."""
    return math.floor(x + 0.5)


def js_hypot(a, b):
    """V8's Math.hypot for two arguments: normalise by the larger, Kahan-sum the squares."""
    a, b = abs(a), abs(b)
    if a != a or b != b:
        return math.inf if math.inf in (a, b) else math.nan
    mx = a if a > b else b
    if mx == math.inf:
        return math.inf
    if mx == 0:
        return 0.0
    s = comp = 0.0
    for v in (a, b):
        n = v / mx
        summand = n * n - comp
        pre = s + summand
        comp = (pre - s) - summand
        s = pre
    return math.sqrt(s) * mx


def js_or_one(x):
    """`x || 1` for a number: 0 and NaN are falsy in JavaScript."""
    return 1 if x == 0 or x != x else x


def js_string(x):
    """String(number) for finite numbers below 1e21 (plain notation down to 1e-6, as JavaScript writes them)."""
    if x == math.floor(x) and abs(x) < 1e21:
        return "%d" % x
    s = repr(float(x))
    if "e" in s:
        e = int(s.split("e")[1])
        s = format(Decimal(s), "f") if e >= -6 else s.replace("e-0", "e-")
    return s


def js_to_fixed(x, digits):
    """Number.prototype.toFixed: the exact binary value, ties away from zero."""
    return format(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP), "f")


def js_number(s):
    """Number(string) for the decimal strings a range input holds."""
    return float(s)


# ================================ PAGE (port of index.html) ================================
# Constants keep the page's values; each comment gives its index.html line.
DEG2RAD = math.pi / 180                      # three.js MathUtils.DEG2RAD
TONE_MAPPING_EXPOSURE = 1.1                  # l.170  renderer.toneMappingExposure (ACES filmic, l.169)
R_IN = 3.0                                   # l.189  innermost stable circular orbit
R_OUT = 14.0                                 # l.190
T_PEAK = 14000.0                             # l.191  hottest ring of the disk, in kelvin
SKY_GAIN = 2.0                               # l.199
BLOOM_ARGS = (256, 256, 0.8, 0.6, 0.6)       # l.404  UnrealBloomPass(Vector2(256, 256), strength, radius, threshold)
QUALITY = {                                  # l.409-426  pixel ratio, step size (fraction of r), step cap, probe rays, edge rays
    "fast": {"pr": lambda window: 0.5, "k": 0.12, "steps": 220, "probe": 0, "edgeAA": 0},
    "balanced": {"pr": lambda window: 1, "k": 0.08, "steps": 360, "probe": 0, "edgeAA": 1},
    "sharp": {"pr": lambda window: min(max(window["devicePixelRatio"] or 1, 1.5), 2), "k": 0.06, "steps": 500, "probe": 1, "edgeAA": 1},
}
STATE = {"az": 0.6, "el": 0.12, "dist": 22, "speed": 1, "quality": "balanced", "gasTime": 0, "lastInput": -1e9}   # l.427
DIST_MIN, DIST_MAX, EL_MAX = 6, 60, 1.45     # l.428
GAS_K_IN = 0.7071 * math.pow(3, -1.5)        # l.436
GAS_WRAP = (216 * 2 * math.pi) / GAS_K_IN    # l.437  a whole number of inner-edge turns, about 2.8 hours
# The panel's markup (l.113-142): the buttons' aria-pressed, the range inputs' value and the outputs' text.
PRESSED = {"disk-on": "true", "disk-off": "false", "dop-on": "true", "dop-off": "false",
           "q-fast": "false", "q-bal": "true", "q-sharp": "false"}
SEGMENTS = {"disk": (("disk-on", "1"), ("disk-off", "0")), "dop": (("dop-on", "1"), ("dop-off", "0")),
            "q": (("q-fast", "fast"), ("q-bal", "balanced"), ("q-sharp", "sharp"))}
SLIDERS = {"dist": (6, 60, 0.5, "22"), "speed": (0, 4, 0.1, "1"), "glow": (0, 2, 0.05, "0.8"), "expo": (0.3, 3, 0.05, "1.1")}
OUTPUTS = {"dist-v": "22 rs", "speed-v": "1.0\u00d7", "glow-v": "0.80", "expo-v": "1.10"}
CONTROL_ACCEL = False         # --selftest-control sets it: the light-bending acceleration loses a third, the checks must fail


def deg_to_rad(degrees):
    """MathUtils.degToRad."""
    return degrees * DEG2RAD


def clamp(value, lo, hi):
    """MathUtils.clamp."""
    return max(lo, min(hi, value))


class Vec3:
    """The part of three.js r170's Vector3 the page uses, with its operation order."""
    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def set(self, x, y, z):
        self.x, self.y, self.z = x, y, z
        return self

    def copy(self, v):
        self.x, self.y, self.z = v.x, v.y, v.z
        return self

    def multiply_scalar(self, s):
        self.x *= s
        self.y *= s
        self.z *= s
        return self

    def divide_scalar(self, s):
        return self.multiply_scalar(1 / s)

    def negate(self):
        self.x, self.y, self.z = -self.x, -self.y, -self.z
        return self

    def length(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalize(self):
        return self.divide_scalar(js_or_one(self.length()))

    def cross_vectors(self, a, b):
        ax, ay, az = a.x, a.y, a.z
        bx, by, bz = b.x, b.y, b.z
        self.x = ay * bz - az * by
        self.y = az * bx - ax * bz
        self.z = ax * by - ay * bx
        return self

    def tolist(self):
        return [self.x, self.y, self.z]


# ---- GLSL built-ins, defined exactly as checks/js-twin.mjs defines them when it runs the page's shader ----
def fract(x):
    return x - math.floor(x)


def g_clamp(x, lo, hi):
    return min(max(x, lo), hi)


def mix(x, y, a):
    return x * (1.0 - a) + y * a


def smoothstep(e0, e1, x):
    t = g_clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---- the fragment shader (l.180-372), one function per GLSL function, vectors as separate components ----
def hash13(px, py, pz):                                              # l.201
    px = fract(px * 0.1031)
    py = fract(py * 0.1031)
    pz = fract(pz * 0.1031)
    d = px * (pz + 31.32) + py * (py + 31.32) + pz * (px + 31.32)   # dot(p, p.zyx + 31.32)
    px += d
    py += d
    pz += d
    return fract((px + py) * pz)


def vnoise(px, py, pz):                                              # l.202-207
    ix, iy, iz = float(math.floor(px)), float(math.floor(py)), float(math.floor(pz))
    fx, fy, fz = fract(px), fract(py), fract(pz)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fz = fz * fz * (3.0 - 2.0 * fz)
    return mix(mix(mix(hash13(ix, iy, iz), hash13(ix + 1, iy + 0, iz + 0), fx),
                   mix(hash13(ix + 0, iy + 1, iz + 0), hash13(ix + 1, iy + 1, iz + 0), fx), fy),
               mix(mix(hash13(ix + 0, iy + 0, iz + 1), hash13(ix + 1, iy + 0, iz + 1), fx),
                   mix(hash13(ix + 0, iy + 1, iz + 1), hash13(ix + 1, iy + 1, iz + 1), fx), fy), fz)


def fbm(px, py, pz):                                                 # l.208-212
    a, s = 0.5, 0.0
    for _ in range(5):
        s += a * vnoise(px, py, pz)
        px, py, pz = px * 2.03 + 17.1, py * 2.03 + 17.1, pz * 2.03 + 17.1
        a *= 0.5
    return s


def planck_rgb(T):                                                   # l.215-220
    out = []
    for lam in (610.0, 550.0, 465.0):
        x = min(1.4388e7 / (lam * T), 80.0)
        out.append(1.0 / (math.pow(lam / 550.0, 5.0) * (math.exp(x) - 1.0)))
    m = max(max(out[0], out[1]), out[2])
    return out[0] / m, out[1] / m, out[2] / m


def cube_dir(dx, dy, dz):                                            # l.224
    return -dx, dy, dz


def disk_sample(pcx, pcy, pcz, vx, vy, vz, u):                      # l.227-246
    r = math.sqrt(pcx * pcx + pcz * pcz)
    if r < R_IN or r > R_OUT:
        return 0.0, 0.0, 0.0, 0.0
    phi = math.atan2(pcz, pcx)
    ps = phi - 0.7071 * math.pow(r, -1.5) * u["uTime"]
    gas = fbm(r * 1.6, math.cos(ps) * 4.0, math.sin(ps) * 4.0)
    dens = smoothstep(0.30, 0.85, gas) * 0.85 + 0.15
    edge = smoothstep(R_IN, R_IN + 0.5, r) * (1.0 - smoothstep(R_OUT - 5.0, R_OUT, r))
    a = g_clamp(dens * edge, 0.0, 1.0) * 0.92
    T = T_PEAK * 2.05 * math.pow(r / R_IN, -0.75) * math.pow(max(1.0 - math.sqrt(R_IN / r), 0.0), 0.25)
    beta = math.sqrt(0.5 / (r - 1.0))
    velx, vely, velz = -pcz / r, 0.0 / r, pcx / r
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    cos_t = velx * -(vx / n) + vely * -(vy / n) + velz * -(vz / n)
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    g = math.sqrt(1.0 - 1.0 / r) * mix(1.0, 1.0 / (gamma * (1.0 - beta * cos_t)), u["uDoppler"])
    lum = math.pow(T / T_PEAK, 4.0) * math.pow(g, 4.0) * 2.2
    cr, cg, cb = planck_rgb(T * g)
    k = 0.35 + 0.65 * dens
    return cr * lum * k, cg * lum * k, cb * lum * k, a


def accel(px, py, pz, h2):                                           # l.248-251
    if CONTROL_ACCEL:
        h2 = h2 * 2.0 / 3.0
    r2 = px * px + py * py + pz * pz
    k = -1.5 * h2
    d = r2 * r2 * math.sqrt(r2)
    return k * px / d, k * py / d, k * pz / d


def trace(u, vx, vy, vz, want_disk, col, A):                         # l.257-280
    """One ray. Returns (captured, vOut, col, A) -- GLSL's out and inout parameters as return values."""
    px, py, pz = u["uCamPos"]
    hx = py * vz - vy * pz                                           # cross(p, v)
    hy = pz * vx - vz * px
    hz = px * vy - vx * py
    h2 = hx * hx + hy * hy + hz * hz
    cr, cg, cb = col
    max_steps, esc2, step_k, disk = u["uMaxSteps"], u["uEscape2"], u["uStepK"], u["uDisk"]
    for i in range(600):
        if i >= max_steps:
            break
        r2 = px * px + py * py + pz * pz
        r = math.sqrt(r2)
        if r < 1.0:
            return True, (vx, vy, vz), (cr, cg, cb), A
        if r2 > esc2 and px * vx + py * vy + pz * vz > 0.0:
            break
        dt = g_clamp(step_k * r, 0.01, 4.0)
        p0x, p0y, p0z = px, py, pz
        hd = 0.5 * dt
        ax, ay, az = accel(px, py, pz, h2)                           # leapfrog: kick, drift, kick
        vx, vy, vz = vx + ax * hd, vy + ay * hd, vz + az * hd
        px, py, pz = px + vx * dt, py + vy * dt, pz + vz * dt
        ax, ay, az = accel(px, py, pz, h2)
        vx, vy, vz = vx + ax * hd, vy + ay * hd, vz + az * hd
        if want_disk and disk > 0.5 and p0y * py < 0.0 and A < 0.99:
            t = p0y / (p0y - py)
            s = disk_sample(mix(p0x, px, t), mix(p0y, py, t), mix(p0z, pz, t), vx, vy, vz, u)
            f = (1.0 - A) * s[3]
            cr, cg, cb = cr + f * s[0], cg + f * s[1], cb + f * s[2]
            A += (1.0 - A) * s[3]
    return False, (vx, vy, vz), (cr, cg, cb), A


def ray_for(u, ndcx, ndcy):                                          # l.282-284
    s1 = ndcx * u["uAspect"] * u["uTanHalf"]
    s2 = ndcy * u["uTanHalf"]
    (fx, fy, fz), (rx, ry, rz), (ux, uy, uz) = u["uFwd"], u["uRight"], u["uUp"]
    x, y, z = fx + rx * s1 + ux * s2, fy + ry * s1 + uy * s2, fz + rz * s1 + uz * s2
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


def normalize3(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


def frag_main(u, vuvx, vuvy, sky):                                   # l.286-371
    """gl_FragColor.rgb for one pixel and whether its ray fell in. sky(dir, dx, dy) stands in for the cube-map read;
    dx and dy are None for textureCube and the measured gradients for textureCubeGradEXT."""
    ndcx, ndcy = vuvx * 2.0 - 1.0, vuvy * 2.0 - 1.0
    captured, v_esc, col, A = trace(u, *ray_for(u, ndcx, ndcy), True, (0.0, 0.0, 0.0), 0.0)
    d = cube_dir(*normalize3(*v_esc))
    if u["uProbe"] > 0.5:
        dx, dy = (2.0, 2.0, 2.0), (2.0, 2.0, 2.0)
        if not captured:
            pxx, pxy = 2.0 / u["uRes"][0], 2.0 / u["uRes"][1]
            junk_col, junk_a = (0.0, 0.0, 0.0), 0.0
            cap, vx, junk_col, junk_a = trace(u, *ray_for(u, ndcx + pxx, ndcy + 0.0), False, junk_col, junk_a)
            if not cap:
                c = cube_dir(*normalize3(*vx))
                dx = (c[0] - d[0], c[1] - d[1], c[2] - d[2])
            cap, vy, junk_col, junk_a = trace(u, *ray_for(u, ndcx + 0.0, ndcy + pxy), False, junk_col, junk_a)
            if not cap:
                c = cube_dir(*normalize3(*vy))
                dy = (c[0] - d[0], c[1] - d[1], c[2] - d[2])
        s = sky(d, dx, dy)
    else:
        s = sky(d, None, None)
    if not captured:
        col = (col[0] + (1.0 - A) * s[0] * SKY_GAIN, col[1] + (1.0 - A) * s[1] * SKY_GAIN, col[2] + (1.0 - A) * s[2] * SKY_GAIN)
    if u["uEdgeAA"] > 0.5:                                           # l.339-369  four sub-pixel rays along the edge and the ring
        rdx, rdy, rdz = ray_for(u, ndcx, ndcy)
        cx, cy, cz = u["uCamPos"]
        d = math.sqrt(cx * cx + cy * cy + cz * cz)
        px_b = d * 2.0 * u["uTanHalf"] / u["uRes"][1]                # one device pixel, in units of impact parameter
        hx, hy, hz = cy * rdz - rdy * cz, cz * rdx - rdz * cx, cx * rdy - rdx * cy
        off = math.sqrt(hx * hx + hy * hy + hz * hz) - 1 / math.sqrt(4.0 / 27.0 + 1.0 / (d * d * d))
        if cx * rdx + cy * rdy + cz * rdz < 0.0 and off > -1.5 * px_b and off < 6.0 * px_b:
            pxx, pxy = 2.0 / u["uRes"][0], 2.0 / u["uRes"][1]
            s_dir, s_col, s_in = [], [], []
            for i in range(4):
                ox, oy = 0.25 if i == 1 or i == 3 else -0.25, 0.25 if i > 1 else -0.25
                fell, v, c, a = trace(u, *ray_for(u, ndcx + ox * pxx, ndcy + oy * pxy), True, (0.0, 0.0, 0.0), 0.0)
                s_in.append(fell)
                s_dir.append(cube_dir(*normalize3(*v)))
                s_col.append((c[0], c[1], c[2], a))
            col = (0.0, 0.0, 0.0)
            for i in range(4):
                s = s_col[i][:3]
                if not s_in[i]:
                    h = 1 if i == 0 else 0 if i == 1 else 3 if i == 2 else 2     # neighbour across
                    w = i + 2 if i < 2 else i - 2                                # neighbour above or below
                    di, dh, dw = s_dir[i], s_dir[h], s_dir[w]
                    gx = (2.0, 2.0, 2.0) if s_in[h] else (dh[0] - di[0], dh[1] - di[1], dh[2] - di[2])
                    gy = (2.0, 2.0, 2.0) if s_in[w] else (dw[0] - di[0], dw[1] - di[1], dw[2] - di[2])
                    t, k = sky(di, gx, gy), 1.0 - s_col[i][3]
                    s = (s[0] + k * t[0] * SKY_GAIN, s[1] + k * t[1] * SKY_GAIN, s[2] + k * t[2] * SKY_GAIN)
                col = (col[0] + s[0] * 0.25, col[1] + s[1] * 0.25, col[2] + s[2] * 0.25)
    return col, captured


class Page:
    """The page's script state and functions (l.161-594), in its order. `now` stands in for performance.now()."""

    def __init__(self, width, height, device_pixel_ratio=1, reduce_motion=False, now=0.0):
        self.window = {"innerWidth": width, "innerHeight": height, "devicePixelRatio": device_pixel_ratio}
        self.renderer = {"toneMappingExposure": TONE_MAPPING_EXPOSURE, "pixelRatio": None, "size": None}   # l.164-170
        self.reduce_motion = reduce_motion                                                                 # l.171
        self.uniforms = {                                                                                  # l.375-389
            "uCamPos": Vec3(), "uRight": Vec3(), "uUp": Vec3(), "uFwd": Vec3(),
            "uTanHalf": 1, "uAspect": 1, "uTime": 0, "uDisk": 1, "uDoppler": 1,
            "uStepK": 0.08, "uEscape2": 1600, "uMaxSteps": 360, "uProbe": 0, "uRes": [1, 1], "uEdgeAA": 1,
        }
        self.composer = {"pixelRatio": None, "size": None}                                                 # l.402
        self.bloom = {"strength": BLOOM_ARGS[2], "radius": BLOOM_ARGS[3], "threshold": BLOOM_ARGS[4]}     # l.404
        self.state = dict(STATE)                                                                           # l.427
        self.tan_half = math.tan(deg_to_rad(25))                                                           # l.438
        self.resize()                                                                                      # l.461
        self.fwd, self.right, self.up = Vec3(), Vec3(), Vec3()                                             # l.463
        self.world_up = Vec3(0, 1, 0)                                                                      # l.464
        self.hint_gone = False                                                                             # l.479-481
        self.values = {k: v[3] for k, v in SLIDERS.items()}
        self.outputs = dict(OUTPUTS)
        self.pointers = {}                                                                                 # l.496
        self.pinch_start, self.pinch_dist0 = 0, 0                                                          # l.497
        self.panel_hidden, self.menu_expanded = True, "false"                                              # l.109, l.113
        self.pressed = dict(PRESSED)
        self.last = now                                                                                    # l.580

    def resize(self):                                                                                      # l.440-459
        w, h = self.window["innerWidth"], self.window["innerHeight"]
        q = QUALITY[self.state["quality"]]
        pr = q["pr"](self.window)
        self.renderer["pixelRatio"] = pr
        self.renderer["size"] = [w, h]
        self.composer["pixelRatio"] = pr
        self.composer["size"] = [w, h]
        aspect = w / h
        self.tan_half = math.tan(deg_to_rad(25)) * max(1, 1.1 / aspect)
        u = self.uniforms
        u["uAspect"] = aspect
        u["uTanHalf"] = self.tan_half
        u["uStepK"] = q["k"]
        u["uMaxSteps"] = q["steps"]
        u["uProbe"] = q["probe"]
        u["uEdgeAA"] = q["edgeAA"]
        u["uRes"] = [max(1, js_round(w * pr)), max(1, js_round(h * pr))]

    def update_camera(self):                                                                               # l.465-476
        st, u = self.state, self.uniforms
        az, el, dist = st["az"], st["el"], st["dist"]
        p = u["uCamPos"].set(math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)).multiply_scalar(dist)
        self.fwd.copy(p).negate().normalize()
        self.right.cross_vectors(self.fwd, self.world_up).normalize()
        self.up.cross_vectors(self.right, self.fwd)
        u["uFwd"].copy(self.fwd)
        u["uRight"].copy(self.right)
        u["uUp"].copy(self.up)
        esc = max(dist * 1.2, 40)
        u["uEscape2"] = esc * esc

    # ---------- input: drag / arrows to orbit, wheel / pinch / plus-minus to zoom (l.478-540) ----------
    def touched(self, now):
        self.state["lastInput"] = now
        self.hint_gone = True

    def set_dist(self, d):
        self.state["dist"] = clamp(d, DIST_MIN, DIST_MAX)
        self.values["dist"] = js_string(self.state["dist"])
        self.outputs["dist-v"] = "%d rs" % js_round(self.state["dist"])

    def orbit(self, dx, dy):
        self.state["az"] -= dx
        self.state["el"] = clamp(self.state["el"] + dy, -EL_MAX, EL_MAX)

    def pinch_span(self):
        a, b = list(self.pointers.values())[:2]
        return js_or_one(js_hypot(a[0] - b[0], a[1] - b[1]))

    def pointerdown(self, pid, x, y, now):
        self.pointers[pid] = (x, y)
        if len(self.pointers) == 2:
            self.pinch_start = self.pinch_span()
            self.pinch_dist0 = self.state["dist"]
        self.touched(now)

    def pointermove(self, pid, x, y, now):
        prev = self.pointers.get(pid)
        if not prev:
            return
        dx, dy = x - prev[0], y - prev[1]
        self.pointers[pid] = (x, y)
        if len(self.pointers) == 1:
            self.orbit(dx * 0.005, dy * 0.005)
        elif len(self.pointers) == 2:
            self.set_dist(self.pinch_dist0 * self.pinch_start / self.pinch_span())
        self.touched(now)

    def release(self, pid):
        self.pointers.pop(pid, None)
        if len(self.pointers) == 2:
            self.pinch_start = self.pinch_span()
            self.pinch_dist0 = self.state["dist"]

    def wheel(self, delta_y, now):
        self.set_dist(self.state["dist"] * math.exp(delta_y * 0.001))
        self.touched(now)

    def keydown(self, key, now):
        """The canvas keydown handler; True when the page handles the key."""
        step = 0.08
        keys = {
            "ArrowLeft": lambda: self.orbit(-step, 0), "ArrowRight": lambda: self.orbit(step, 0),
            "ArrowUp": lambda: self.orbit(0, step), "ArrowDown": lambda: self.orbit(0, -step),
            "+": lambda: self.set_dist(self.state["dist"] / 1.1), "=": lambda: self.set_dist(self.state["dist"] / 1.1),
            "-": lambda: self.set_dist(self.state["dist"] * 1.1), "_": lambda: self.set_dist(self.state["dist"] * 1.1),
        }
        if key not in keys:
            return False
        keys[key]()
        self.touched(now)
        return True

    # ---------- panel (l.542-577) ----------
    def menu_click(self):
        opened = self.panel_hidden
        self.panel_hidden = not opened
        self.menu_expanded = "true" if opened else "false"

    def seg_click(self, attr, button):
        """A click on one button of a segGroup."""
        for b, _v in SEGMENTS[attr]:
            self.pressed[b] = "true" if b == button else "false"
        v = dict(SEGMENTS[attr])[button]
        if attr == "disk":
            self.uniforms["uDisk"] = js_number(v)
        elif attr == "dop":
            self.uniforms["uDoppler"] = js_number(v)
        else:
            self.state["quality"] = v
            self.resize()

    def slider_input(self, name, value):
        """An input event on a range input whose value is now `value` (a string, as input.value is)."""
        self.values[name] = value
        if name == "dist":
            self.set_dist(js_number(value))
            return
        v = js_number(value)
        if name == "speed":
            self.outputs["speed-v"] = "%s\u00d7" % js_to_fixed(v, 1)
            self.state["speed"] = v
        elif name == "glow":
            self.outputs["glow-v"] = js_to_fixed(v, 2)
            self.bloom["strength"] = v
        elif name == "expo":
            self.outputs["expo-v"] = js_to_fixed(v, 2)
            self.renderer["toneMappingExposure"] = v

    # ---------- loop (l.579-594) ----------
    def frame(self, now):
        st = self.state
        dt = min((now - self.last) / 1000, 0.1)
        self.last = now
        if not self.reduce_motion:
            st["gasTime"] = math.fmod(st["gasTime"] + dt * st["speed"], GAS_WRAP)
            # Drift slowly around the hole once the viewer has left it alone for a few seconds.
            if now - st["lastInput"] > 4000:
                st["az"] += dt * 0.04
        self.uniforms["uTime"] = st["gasTime"]
        self.update_camera()
        # composer.render(): the RENDER section below draws the frame.

    def shader_uniforms(self):
        """The uniforms as the shader sees them (vectors as tuples)."""
        u = dict(self.uniforms)
        for k in ("uCamPos", "uRight", "uUp", "uFwd"):
            v = self.uniforms[k]
            u[k] = (v.x, v.y, v.z)
        return u
# ================================ END PAGE ================================


# ================================ SKY (the page's cube map, baked) ================================
# The page's sky is the three.js "MilkyWay" cube map: six 1024 px JPG faces (l.392-395), read in the direction
# cubeDir() gives. Python cannot decode JPEG, so --bake reads the faces as BMPs (`sips -s format bmp`) once and
# writes SKY_DATA at the end of this file: an equirectangular map of the cube-map direction (longitude atan2(x, z),
# latitude asin(y)), 512 x 256 texels of 0.7 degrees. Every cube texel is averaged into its texel in linear light
# (the texture is sRGB, l.395, so the GPU filters it in linear light too), weighted by its solid angle. Brightness
# is kept at full resolution and colour at a quarter (stars are nearly white; the Milky Way's tint is broad), which
# keeps the file under 300 KB.
SKY_W, SKY_H = 512, 256
CHROMA = 4
FACES = ("px", "nx", "py", "ny", "pz", "nz")            # l.392, three.js order


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c):
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def face_dir(face, s, t):
    """The direction of a cube-map texel: face in three.js order, s and t in -1..1 (t = -1 is the JPG's top row,
    as three.js uploads cube faces with flipY false). The inverse of the WebGL face table (GLES 3.0, table 3.21)."""
    if face == 0:
        return 1.0, -t, -s
    if face == 1:
        return -1.0, -t, s
    if face == 2:
        return s, 1.0, t
    if face == 3:
        return s, -1.0, -t
    if face == 4:
        return s, -t, 1.0
    return -s, -t, -1.0


def cube_lookup(x, y, z):
    """The WebGL cube-map face table: face (three.js order) and s, t in 0..1 for a direction."""
    ax, ay, az = abs(x), abs(y), abs(z)
    if ax >= ay and ax >= az:
        ma, face, sc, tc = ax, 0 if x > 0 else 1, -z if x > 0 else z, -y
    elif ay >= az:
        ma, face, sc, tc = ay, 2 if y > 0 else 3, x, z if y > 0 else -z
    else:
        ma, face, sc, tc = az, 4 if z > 0 else 5, x if z > 0 else -x, -y
    return face, (sc / ma + 1) / 2, (tc / ma + 1) / 2


def bake(folder):
    """SKY_DATA from the six faces converted to BMP in `folder` (dark-s_px.bmp ...)."""
    lin = [srgb_to_linear(i / 255) for i in range(256)]
    n = SKY_W * SKY_H
    acc_r, acc_g, acc_b, wsum = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    for face, name in enumerate(FACES):
        with open(os.path.join(folder, "dark-s_%s.bmp" % name), "rb") as f:
            bmp = f.read()
        if bmp[:2] != b"BM" or struct.unpack("<H", bmp[28:30])[0] != 24:
            raise SystemExit("%s: expected a 24-bit BMP (sips -s format bmp)" % name)
        off, = struct.unpack("<I", bmp[10:14])
        W, H = struct.unpack("<ii", bmp[18:26])
        top_down, H = H < 0, abs(H)
        stride = (W * 3 + 3) & ~3
        for y in range(H):
            t = (y + 0.5) / H * 2 - 1
            row = off + (y if top_down else H - 1 - y) * stride
            for x in range(W):
                s = (x + 0.5) / W * 2 - 1
                dx, dy, dz = face_dir(face, s, t)
                n2 = dx * dx + dy * dy + dz * dz
                w = 1 / (n2 * math.sqrt(n2))                     # a texel's solid angle on the unit cube
                i = int((math.atan2(dx, dz) + math.pi) / (2 * math.pi) * SKY_W) % SKY_W
                j = min(SKY_H - 1, int((math.pi / 2 - math.asin(dy / math.sqrt(n2))) / math.pi * SKY_H))
                k, o = j * SKY_W + i, row + x * 3
                acc_r[k] += lin[bmp[o + 2]] * w
                acc_g[k] += lin[bmp[o + 1]] * w
                acc_b[k] += lin[bmp[o]] * w
                wsum[k] += w
    for j in range(SKY_H):                                         # texels no cube texel fell in (at the poles)
        filled = [k for k in range(j * SKY_W, (j + 1) * SKY_W) if wsum[k] > 0]
        for k in range(j * SKY_W, (j + 1) * SKY_W):
            if wsum[k] == 0:
                src = min(filled, key=lambda g: abs(g - k))
                acc_r[k], acc_g[k], acc_b[k], wsum[k] = acc_r[src], acc_g[src], acc_b[src], wsum[src]
    luma = bytearray()
    for j in range(SKY_H):
        prev = 0
        for i in range(SKY_W):
            k = j * SKY_W + i
            m = (acc_r[k] + acc_g[k] + acc_b[k]) / (3 * wsum[k])
            v = max(0, min(255, int(linear_to_srgb(m) * 255 + 0.5)))
            luma.append((v - prev) & 255)
            prev = v
    chroma = bytearray()
    CW, CH = SKY_W // CHROMA, SKY_H // CHROMA
    for j in range(CH):
        prev = (0, 0)
        for i in range(CW):
            r = g = b = 0.0
            for dj in range(CHROMA):
                for di in range(CHROMA):
                    k = (j * CHROMA + dj) * SKY_W + i * CHROMA + di
                    r, g, b = r + acc_r[k] / wsum[k], g + acc_g[k] / wsum[k], b + acc_b[k] / wsum[k]
            tot = r + g + b
            fr, fb = (r / tot, b / tot) if tot > 0 else (1 / 3, 1 / 3)
            v = (max(0, min(255, int(fr * 255 + 0.5))), max(0, min(255, int(fb * 255 + 0.5))))
            chroma += bytes(((v[0] - prev[0]) & 255, (v[1] - prev[1]) & 255))
            prev = v
    text = base64.b64encode(zlib.compress(b"BHSK1" + bytes(luma) + bytes(chroma), 9)).decode()
    return "\n".join(text[i:i + 116] for i in range(0, len(text), 116))


class Sky:
    """The baked sky, decoded once: a mip pyramid of the equirectangular map, linear light times SKY_GAIN.
    Each level is stored row by row with column 0 repeated at the end of the row, so a lookup can read i + 1."""

    def __init__(self):
        blob = zlib.decompress(base64.b64decode("".join(SKY_DATA.split())))
        if blob[:5] != b"BHSK1":
            raise SystemExit("SKY_DATA is damaged; rebuild it with --bake")
        lin = [srgb_to_linear(i / 255) for i in range(256)]
        CW, CH = SKY_W // CHROMA, SKY_H // CHROMA
        p = 5
        m = [0.0] * (SKY_W * SKY_H)
        for j in range(SKY_H):
            v = 0
            for i in range(SKY_W):
                v = (v + blob[p]) & 255
                p += 1
                m[j * SKY_W + i] = lin[v]
        fr, fb = [0.0] * (CW * CH), [0.0] * (CW * CH)
        for j in range(CH):
            a = b = 0
            for i in range(CW):
                a, b = (a + blob[p]) & 255, (b + blob[p + 1]) & 255
                p += 2
                fr[j * CW + i], fb[j * CW + i] = a / 255, b / 255
        R, G, B = [0.0] * (SKY_W * SKY_H), [0.0] * (SKY_W * SKY_H), [0.0] * (SKY_W * SKY_H)
        for j in range(SKY_H):                       # colour: bilinear in the quarter-resolution chroma
            cy = (j + 0.5) / CHROMA - 0.5
            j0 = min(CH - 1, max(0, math.floor(cy)))
            j1, wy = min(CH - 1, j0 + 1), min(1.0, max(0.0, cy - j0))
            for i in range(SKY_W):
                cx = (i + 0.5) / CHROMA - 0.5
                i0 = math.floor(cx)
                wx = cx - i0
                i0, i1 = i0 % CW, (i0 + 1) % CW
                a = (fr[j0 * CW + i0] * (1 - wx) + fr[j0 * CW + i1] * wx) * (1 - wy) + (fr[j1 * CW + i0] * (1 - wx) + fr[j1 * CW + i1] * wx) * wy
                c = (fb[j0 * CW + i0] * (1 - wx) + fb[j0 * CW + i1] * wx) * (1 - wy) + (fb[j1 * CW + i0] * (1 - wx) + fb[j1 * CW + i1] * wx) * wy
                k = j * SKY_W + i
                t = 3 * m[k] * SKY_GAIN
                R[k], G[k], B[k] = t * a, t * max(0.0, 1 - a - c), t * c
        self.levels = []                             # (width, height, offset into R/G/B)
        self.R, self.G, self.B = [], [], []
        w, h = SKY_W, SKY_H
        while True:
            off = len(self.R)
            for j in range(h):
                row = slice(j * w, (j + 1) * w)
                for ch, dst in ((R, self.R), (G, self.G), (B, self.B)):
                    dst.extend(ch[row])
                    dst.append(ch[j * w])
            self.levels.append((w, h, off))
            if h == 1:
                break
            nw, nh = w // 2, h // 2                  # 2 x 2 box, the GPU's mipmap rule
            R, G, B = [[(c[(2 * j) * w + 2 * i] + c[(2 * j) * w + 2 * i + 1] + c[(2 * j + 1) * w + 2 * i] + c[(2 * j + 1) * w + 2 * i + 1]) * 0.25
                        for j in range(nh) for i in range(nw)] for c in (R, G, B)]
            w, h = nw, nh

    def sample(self, x, y, z, level=0):
        """The sky (times SKY_GAIN) in cube-map direction (x, y, z) at a mip level: bilinear along the row."""
        w, h, off = self.levels[level]
        n = math.sqrt(x * x + y * y + z * z)
        c = (math.atan2(x, z) + math.pi) / (2 * math.pi) * w - 0.5
        row = min(h - 1, int((math.pi / 2 - math.asin(max(-1.0, min(1.0, y / n)))) / math.pi * h))
        c %= w
        i = int(c)
        f = c - i
        k = off + row * (w + 1) + i
        return (self.R[k] + (self.R[k + 1] - self.R[k]) * f, self.G[k] + (self.G[k + 1] - self.G[k]) * f,
                self.B[k] + (self.B[k + 1] - self.B[k]) * f)


# ================================ RENDER ================================
# What the page's composer draws (l.396-406): the shader on a full-screen quad, UnrealBloomPass, OutputPass (ACES
# filmic at renderer.toneMappingExposure, then sRGB). One terminal cell is an upper half block: two square pixels.
#
# The light bending is the page's integrator, made fast without changing what it computes. Space around a
# non-spinning hole is spherically symmetric, so a ray stays in the plane through the hole, the camera and its
# first direction, and its path in that plane depends only on the camera distance and the angle theta between the
# ray and the line to the hole. Tracks integrates that path with the page's leapfrog (same acceleration, step rule,
# capture and escape tests) once for TRACK_N angles. Every pixel then reads its track, turned into its own plane:
# the disk crossings are where the path crosses y = 0, found between the same leapfrog points and interpolated as
# the shader does; the sky is the direction the path leaves with. Orbiting sideways (and the page's slow drift) is
# a turn about the y axis, which turns the disk and the sky and nothing else, so it costs no tracing at all.
# Only zoom, quality and the terminal size rebuild the tracks; tilting rebuilds the per-pixel planes.
#
# The gas texture fbm() is tabled once (GAS_NR radii x GAS_NP angles, through the page's own fbm) and read with
# the page's Keplerian turn applied, so the inner gas laps the outer as on the page.
TRACK_N = 1024
GAS_NR, GAS_NP = 128, 640
LUM709 = (0.2126, 0.7152, 0.0722)            # three.js r170 luminance() (LUMINANCE_COEFFICIENTS), used by the bloom
BLOOM_KERNELS = (6, 10, 14, 18, 22)          # UnrealBloomPass: kernel size per mip, Gaussian sigma = size / 3
BLOOM_FACTORS = (1.0, 0.8, 0.6, 0.4, 0.2)    # UnrealBloomPass: bloomFactors, mirrored by bloomRadius
VIRTUAL_W = 1920                             # browser window width in CSS px the glow is scaled from (the page's screenshots are 1920 wide)


def make_fbm_fast():
    """The page's fbm() with each lattice hash computed once (the same values, bit for bit; --selftest checks)."""
    cache = {}

    def h(ix, iy, iz):
        key = (ix, iy, iz)
        v = cache.get(key)
        if v is None:
            v = cache[key] = hash13(ix, iy, iz)
        return v

    def fbm_fast(px, py, pz):
        a, s = 0.5, 0.0
        for _ in range(5):
            ix, iy, iz = float(math.floor(px)), float(math.floor(py)), float(math.floor(pz))
            fx, fy, fz = fract(px), fract(py), fract(pz)
            fx = fx * fx * (3.0 - 2.0 * fx)
            fy = fy * fy * (3.0 - 2.0 * fy)
            fz = fz * fz * (3.0 - 2.0 * fz)
            n = mix(mix(mix(h(ix, iy, iz), h(ix + 1, iy + 0, iz + 0), fx), mix(h(ix + 0, iy + 1, iz + 0), h(ix + 1, iy + 1, iz + 0), fx), fy),
                    mix(mix(h(ix + 0, iy + 0, iz + 1), h(ix + 1, iy + 0, iz + 1), fx), mix(h(ix + 0, iy + 1, iz + 1), h(ix + 1, iy + 1, iz + 1), fx), fy), fz)
            s += a * n
            px, py, pz = px * 2.03 + 17.1, py * 2.03 + 17.1, pz * 2.03 + 17.1
            a *= 0.5
        return s
    return fbm_fast


class Gas:
    """dens = smoothstep(0.30, 0.85, fbm(r * 1.6, cos(ps) * 4, sin(ps) * 4)) * 0.85 + 0.15 (diskSample, l.232-233)
    on GAS_NR radii from R_IN to R_OUT and GAS_NP gas angles ps; each row repeats its first column at the end."""

    def __init__(self):
        fbm_fast = make_fbm_fast()
        self.dr = (R_OUT - R_IN) / (GAS_NR - 1)
        self.rows = []
        for j in range(GAS_NR):
            r = R_IN + j * self.dr
            row = []
            for i in range(GAS_NP):
                ps = i * 2 * math.pi / GAS_NP
                row.append(smoothstep(0.30, 0.85, fbm_fast(r * 1.6, math.cos(ps) * 4.0, math.sin(ps) * 4.0)) * 0.85 + 0.15)
            row.append(row[0])
            self.rows.append(row)


class Tracks:
    """The page's leapfrog (trace(), l.257-280) in the plane of the ray, for TRACK_N angles theta from 0 to theta_max
    between the ray and the line from the camera to the hole. Per track: captured, the final velocity, and every
    point the integrator visits (x along the camera's direction from the hole, z across), with the polar angle."""

    def __init__(self, dist, step_k, max_steps, esc2, theta_max):
        self.theta_max = theta_max
        self.cap, self.vend, self.phi, self.pts = [], [], [], []
        lim = min(600, max_steps)
        for j in range(TRACK_N):
            th = theta_max * j / (TRACK_N - 1)
            x, z, vx, vz = float(dist), 0.0, -math.cos(th), math.sin(th)
            hh = x * vz - z * vx
            h2 = hh * hh
            phis, pts = [0.0], [x, z, vx, vz]
            ang, last = 0.0, 0.0
            captured = False
            for _ in range(lim):
                r2 = x * x + z * z
                r = math.sqrt(r2)
                if r < 1.0:
                    captured = True
                    break
                if r2 > esc2 and x * vx + z * vz > 0.0:
                    break
                dt = min(max(step_k * r, 0.01), 4.0)
                hd = 0.5 * dt
                k = -1.5 * h2 / (r2 * r2 * r)
                vx, vz = vx + k * x * hd, vz + k * z * hd
                x, z = x + vx * dt, z + vz * dt
                r2 = x * x + z * z
                k = -1.5 * h2 / (r2 * r2 * math.sqrt(r2))
                vx, vz = vx + k * x * hd, vz + k * z * hd
                a = math.atan2(z, x)
                da = a - last
                if da > math.pi:
                    da -= 2 * math.pi
                elif da < -math.pi:
                    da += 2 * math.pi
                ang += da
                last = a
                phis.append(ang)
                pts.extend((x, z, vx, vz))
            if CONTROL_ACCEL:
                captured = not captured      # the control breaks the tracks too, so the renderer check notices
            self.cap.append(captured)
            self.vend.append((vx, vz))
            self.phi.append(phis)
            self.pts.append(pts)


class Cache:
    """Everything about each pixel that does not change while the camera turns about the y axis and the gas moves:
    built for one camera tilt, distance, quality and picture size."""

    def __init__(self, tracks, sky, gas, u, az0, IW, IH):
        self.az0, self.IW, self.IH = az0, IW, IH
        cx, cy, cz = u["uCamPos"]
        dist = math.sqrt(cx * cx + cy * cy + cz * cz)
        cx, cy, cz = cx / dist, cy / dist, cz / dist                 # unit vector from the hole to the camera
        rx, ry, rz = u["uRight"]
        tm, nt = tracks.theta_max, TRACK_N - 1
        # Rays on a grid one wider and one taller than the picture: the extra column and row (above the top) are
        # the "one pixel right" and "one pixel up" rays the sharp preset's probes and the GPU's quad derivatives use.
        GW, GH = IW + 1, IH + 1
        cap, dirs, plane = [False] * (GW * GH), [None] * (GW * GH), [None] * (GW * GH)
        for gy in range(GH):
            ndcy = (1.0 - (gy - 1 + 0.5) / IH) * 2.0 - 1.0
            for gx in range(GW):
                ndcx = (gx + 0.5) / IW * 2.0 - 1.0
                dx, dy, dz = ray_for(u, ndcx, ndcy)
                ct = -(dx * cx + dy * cy + dz * cz)
                th = math.acos(max(-1.0, min(1.0, ct)))
                wx, wy, wz = dx + ct * cx, dy + ct * cy, dz + ct * cz
                wl = math.sqrt(wx * wx + wy * wy + wz * wz)
                if wl < 1e-12:
                    wx, wy, wz, wl = rx, ry, rz, 1.0
                ux, uy, uz = wx / wl, wy / wl, wz / wl
                j = min(nt, int(th / tm * nt + 0.5))
                k = gy * GW + gx
                cap[k] = tracks.cap[j]
                vx, vz = tracks.vend[j]
                ex, ey, ez = vx * cx + vz * ux, vx * cy + vz * uy, vx * cz + vz * uz
                el = math.sqrt(ex * ex + ey * ey + ez * ez)
                dirs[k] = (-ex / el, ey / el, ez / el)                # cubeDir(normalize(vEsc))
                plane[k] = (j, ux, uy, uz)
        probe = u["uProbe"] > 0.5
        texel0 = 2 * math.pi / SKY_W
        nlev = len(sky.levels)
        n = IW * IH
        self.cap = [False] * n
        self.sky = [None] * n           # (row base, column at az0, columns per radian, row width)
        self.cross = [None] * n         # disk crossings: (gas rows, row weight, column at az0, columns a second, edge, rgb on, rgb off)
        self.dirs = [None] * n          # sky direction at az0 (for --selftest)
        cpr = GAS_NP / (2 * math.pi)
        for py in range(IH):
            for px in range(IW):
                k = (py + 1) * GW + px
                p = py * IW + px
                self.cap[p] = cap[k]
                self.dirs[p] = dirs[k]
                j, ux, uy, uz = plane[k]
                if not cap[k]:
                    d = dirs[k]
                    if probe:
                        kx, ky = k + 1, k - GW
                        gx_ = 2.0 if cap[kx] else math.dist(dirs[kx], d)
                        gy_ = 2.0 if cap[ky] else math.dist(dirs[ky], d)
                    else:                                          # textureCube: derivatives across the 2 x 2 quad
                        qx, qy = px - (px & 1), py - (py & 1)
                        k0 = (qy + 1) * GW + qx
                        gx_ = math.dist(dirs[k0 + 1], dirs[k0])
                        gy_ = math.dist(dirs[k0 + GW], dirs[k0])
                    foot = max(gx_, gy_)
                    lev = 0 if foot <= texel0 else min(nlev - 1, int(math.log2(foot / texel0) + 0.5))
                    w, h, off = sky.levels[lev]
                    lon = math.atan2(d[0], d[2])
                    row = min(h - 1, int((math.pi / 2 - math.asin(max(-1.0, min(1.0, d[1])))) / math.pi * h))
                    self.sky[p] = (off + row * (w + 1), (lon + math.pi) / (2 * math.pi) * w - 0.5, w / (2 * math.pi), w)
                crossings = self._crossings(tracks, gas, j, cx, cy, cz, ux, uy, uz, cpr)
                if crossings:
                    self.cross[p] = crossings

    @staticmethod
    def _crossings(tracks, gas, j, cx, cy, cz, ux, uy, uz, cpr):
        """Where track j, turned into the plane (c, u), crosses the disk plane y = 0 between two leapfrog points."""
        a, b = cy, uy                                   # y of the planar point (x, z) is x * a + z * b
        if a == 0 and b == 0:
            return None
        phis, pts = tracks.phi[j], tracks.pts[j]
        first = math.fmod(math.atan2(-a, b), math.pi)
        if first < 0:
            first += math.pi
        out = []
        kk = 0
        while True:
            target = first + kk * math.pi
            kk += 1
            if target > phis[-1]:
                break
            i = bisect.bisect_left(phis, target)
            if i == 0:
                continue
            o0, o1 = 4 * (i - 1), 4 * i
            x0, z0, x1, z1 = pts[o0], pts[o0 + 1], pts[o1], pts[o1 + 1]
            y0, y1 = x0 * a + z0 * b, x1 * a + z1 * b
            if not y0 * y1 < 0.0:
                continue
            t = y0 / (y0 - y1)
            qx, qz = x0 * (1.0 - t) + x1 * t, z0 * (1.0 - t) + z1 * t
            X, Z = qx * cx + qz * ux, qx * cz + qz * uz
            r = math.sqrt(X * X + Z * Z)
            if r < R_IN or r > R_OUT:
                continue
            vx, vz = pts[o1 + 2], pts[o1 + 3]
            Vx, Vy, Vz = vx * cx + vz * ux, vx * cy + vz * uy, vx * cz + vz * uz
            n = math.sqrt(Vx * Vx + Vy * Vy + Vz * Vz)
            cos_t = (-Z / r) * -(Vx / n) + (X / r) * -(Vz / n)
            # diskSample (l.234-245) for everything but the gas density
            edge = smoothstep(R_IN, R_IN + 0.5, r) * (1.0 - smoothstep(R_OUT - 5.0, R_OUT, r))
            T = T_PEAK * 2.05 * math.pow(r / R_IN, -0.75) * math.pow(max(1.0 - math.sqrt(R_IN / r), 0.0), 0.25)
            beta = math.sqrt(0.5 / (r - 1.0))
            gamma = 1.0 / math.sqrt(1.0 - beta * beta)
            rgb = []
            for dop in (1.0, 0.0):
                g = math.sqrt(1.0 - 1.0 / r) * mix(1.0, 1.0 / (gamma * (1.0 - beta * cos_t)), dop)
                lum = math.pow(T / T_PEAK, 4.0) * math.pow(g, 4.0) * 2.2
                c = planck_rgb(T * g)
                rgb.extend((c[0] * lum, c[1] * lum, c[2] * lum))
            fr = min(GAS_NR - 1.000001, (r - R_IN) / gas.dr)
            j0 = int(fr)
            out.append((gas.rows[j0], gas.rows[j0 + 1], fr - j0, math.atan2(Z, X) * cpr, 0.7071 * math.pow(r, -1.5) * cpr, edge)
                       + tuple(rgb))
        return out


def shade(cache, sky, u, az, disk_on=None, with_sky=True):
    """The shader's colour for every pixel of the cache's picture (linear light): disk crossings front to back,
    then the sky behind them. Turning the camera by az - az0 about y turns the disk and the sky the other way."""
    dphi = az - cache.az0
    t = u["uTime"]
    disk = (u["uDisk"] > 0.5) if disk_on is None else disk_on
    dop = u["uDoppler"] > 0.5
    gshift = dphi * GAS_NP / (2 * math.pi)
    SR, SG, SB = sky.R, sky.G, sky.B
    n = cache.IW * cache.IH
    R, G, B = [0.0] * n, [0.0] * n, [0.0] * n
    cap, skyc, cross = cache.cap, cache.sky, cache.cross
    for p in range(n):
        r = g = b = A = 0.0
        cr = cross[p]
        if cr is not None and disk:
            for row, row1, wr, c0, kc, edge, r1, g1, b1, r0, g0, b0 in cr:
                if A >= 0.99:
                    break
                c = (c0 - gshift - kc * t) % GAS_NP
                i = int(c)
                f = c - i
                d0 = row[i] + (row[i + 1] - row[i]) * f
                dens = d0 + (row1[i] + (row1[i + 1] - row1[i]) * f - d0) * wr
                a = dens * edge
                a = (1.0 if a > 1.0 else a) * 0.92
                f = (1.0 - A) * a
                m = f * (0.35 + 0.65 * dens)
                if dop:
                    r, g, b = r + m * r1, g + m * g1, b + m * b1
                else:
                    r, g, b = r + m * r0, g + m * g0, b + m * b0
                A += f
        if with_sky and not cap[p]:
            base, c0, tpr, w = skyc[p]
            c = (c0 - dphi * tpr) % w
            i = int(c)
            f = c - i
            k = base + i
            s = 1.0 - A
            r += s * (SR[k] + (SR[k + 1] - SR[k]) * f)
            g += s * (SG[k] + (SG[k + 1] - SG[k]) * f)
            b += s * (SB[k] + (SB[k + 1] - SB[k]) * f)
        R[p], G[p], B[p] = r, g, b
    return R, G, B


def resample_table(src, dst):
    """Box-filter weights from src samples to dst samples (area overlap), for up- and down-scaling."""
    out = []
    for x in range(dst):
        a, b = x * src / dst, (x + 1) * src / dst
        ws = []
        i = int(a)
        while i < b and i < src:
            w = min(b, i + 1) - max(a, i)
            if w > 1e-12:
                ws.append((i, w))
            i += 1
        tot = 0.0
        for _, w in ws:
            tot += w
        out.append([(i, w / tot) for i, w in ws])
    return out


def resample(chs, IW, IH, PW, PH):
    """Scale the shaded picture (IW x IH) to the terminal picture (PW x PH): the page's pixel ratio and the
    half-width fallback both render fewer or more rays than cells."""
    if (IW, IH) == (PW, PH):
        return chs
    tx, ty = resample_table(IW, PW), resample_table(IH, PH)
    single = all(len(w) == 1 for w in tx)
    out = []
    for ch in chs:
        rows = []
        for y in range(IH):
            base = y * IW
            if single:
                rows.append([ch[base + wts[0][0]] for wts in tx])
            else:
                rows.append([sum_w(ch, base, wts) for wts in tx])
        res = []
        for wts in ty:
            if len(wts) == 1:
                res.extend(rows[wts[0][0]])
            else:
                acc = [0.0] * PW
                for yy, w in wts:
                    r = rows[yy]
                    acc = [a + v * w for a, v in zip(acc, r)]
                res.extend(acc)
        out.append(res)
    return out


def sum_w(ch, base, wts):
    s = 0.0
    for i, w in wts:
        s += ch[base + i] * w
    return s


def bloom_levels(PW, pr, radius):
    """UnrealBloomPass's five mips as Gaussians in terminal pixels: (sigma, weight) per mip. The page blurs each mip
    of a chain of half-resolution buffers with a Gaussian of `size / 3` texels and adds them with
    3 * strength * mix(f, 1.2 - f, radius); the spread on screen depends on the window, so it is scaled from a
    VIRTUAL_W wide window at the preset's pixel ratio."""
    dev_w = VIRTUAL_W * pr
    var, gain, out = 0.0, 1.0, []
    for i, size in enumerate(BLOOM_KERNELS):
        sigma = size / 3
        coeff = [0.39894 * math.exp(-0.5 * j * j / (sigma * sigma)) / sigma for j in range(size)]
        wsum, mom = coeff[0], 0.0
        for j in range(1, size):
            wsum += 2 * coeff[j]
            mom += 2 * coeff[j] * j * j
        scale = 2 ** (i + 1)                       # one texel of mip i in device pixels
        var += (mom / wsum + 0.25) * scale * scale  # its blur, plus the 2 x 2 average of the downsample into it
        gain *= wsum
        f = BLOOM_FACTORS[i]
        out.append((math.sqrt(var) * PW / dev_w, 3.0 * mix(f, 1.2 - f, radius) * gain))
    return out


def blur(ch, W, H, sigma):
    """Separable Gaussian, truncated at 2.5 sigma, edges clamped."""
    rad = max(1, int(math.ceil(2.5 * sigma)))
    ker = [math.exp(-0.5 * i * i / (sigma * sigma)) for i in range(-rad, rad + 1)]
    tot = 0.0
    for v in ker:
        tot += v
    ker = [v / tot for v in ker]
    tmp = [0.0] * (W * H)
    for y in range(H):
        row = ch[y * W:(y + 1) * W]
        padded = [row[0]] * rad + row + [row[-1]] * rad
        for x in range(W):
            s = 0.0
            for i, w in enumerate(ker):
                s += padded[x + i] * w
            tmp[y * W + x] = s
    out = [0.0] * (W * H)
    for x in range(W):
        col = tmp[x::W]
        padded = [col[0]] * rad + col + [col[-1]] * rad
        for y in range(H):
            s = 0.0
            for i, w in enumerate(ker):
                s += padded[y + i] * w
            out[y * W + x] = s
    return out


def down2(ch, W, H):
    """2 x 2 box to half size (odd edges repeat)."""
    nw, nh = (W + 1) // 2, (H + 1) // 2
    out = []
    for y in range(nh):
        r0, r1 = 2 * y * W, min(H - 1, 2 * y + 1) * W
        for x in range(nw):
            x1 = min(W - 1, 2 * x + 1)
            out.append((ch[r0 + 2 * x] + ch[r0 + x1] + ch[r1 + 2 * x] + ch[r1 + x1]) * 0.25)
    return out, nw, nh


def up2(ch, W, H, NW, NH):
    """Bilinear from W x H to NW x NH (NW about 2 W)."""
    tx = []
    for x in range(NW):
        f = (x + 0.5) * W / NW - 0.5
        i = min(W - 1, max(0, math.floor(f)))
        tx.append((i, min(W - 1, i + 1), min(1.0, max(0.0, f - i))))
    rows = []
    for y in range(H):
        b = y * W
        rows.append([ch[b + i] + (ch[b + j] - ch[b + i]) * w for i, j, w in tx])
    out = []
    for y in range(NH):
        f = (y + 0.5) * H / NH - 0.5
        i = min(H - 1, max(0, math.floor(f)))
        j, w = min(H - 1, i + 1), min(1.0, max(0.0, f - i))
        ri, rj = rows[i], rows[j]
        out.extend([a + (c - a) * w for a, c in zip(ri, rj)])
    return out


def bloom(chs, PW, PH, pr, page):
    """UnrealBloomPass (approximated): the luminosity high pass, five widening blurs, added onto the picture."""
    strength, radius, thr = page.bloom["strength"], page.bloom["radius"], page.bloom["threshold"]
    if strength <= 0:
        return chs
    R, G, B = chs
    bright = [[0.0] * (PW * PH) for _ in range(3)]
    any_bright = False
    for p in range(PW * PH):
        r, g, b = R[p], G[p], B[p]
        a = smoothstep(thr, thr + 0.01, LUM709[0] * r + LUM709[1] * g + LUM709[2] * b)
        if a > 0.0:
            any_bright = True
            bright[0][p], bright[1][p], bright[2][p] = r * a, g * a, b * a
    if not any_bright:
        return chs
    levels = bloom_levels(PW, pr, radius)
    # Narrow mips (under a terminal pixel) add the bright pass itself; wider ones are blurred on coarser grids
    # (factor 2, 4 or 8) and brought back up level by level.
    near = 0.0
    grids = {}
    for sigma, weight in levels:
        if sigma < 0.6:
            near += weight
            continue
        f = 2 if sigma < 2.4 else 4 if sigma < 6 else 8
        grids.setdefault(f, []).append((sigma / f, weight))
    pyr = {1: (bright, PW, PH)}
    for f in (2, 4, 8):
        prev, W, H = pyr[f // 2]
        chans = []
        for ch in prev:
            d, nw, nh = down2(ch, W, H)
            chans.append(d)
        pyr[f] = (chans, nw, nh)
    acc = None
    for f in (8, 4, 2):
        chans, W, H = pyr[f]
        cur = [[0.0] * (W * H) for _ in range(3)]
        for sg, weight in grids.get(f, ()):
            for c in range(3):
                bl = blur(chans[c], W, H, sg)
                cur[c] = [a + v * weight for a, v in zip(cur[c], bl)]
        if acc is not None:
            pw_, ph_ = acc[1], acc[2]
            for c in range(3):
                up = up2(acc[0][c], pw_, ph_, W, H)
                cur[c] = [a + v for a, v in zip(cur[c], up)]
        acc = (cur, W, H)
    out = []
    for c in range(3):
        up = up2(acc[0][c], acc[1], acc[2], PW, PH)
        bc = bright[c]
        out.append([v + strength * (u + near * w) for v, u, w in zip(chs[c], up, bc)])
    return out


def aces_reference(r, g, b, exposure):
    """three.js r170 ACESFilmicToneMapping (tonemapping_pars_fragment), operation for operation."""
    k = exposure / 0.6
    r, g, b = r * k, g * k, b * k
    r, g, b = (0.59719 * r + 0.35458 * g + 0.04823 * b, 0.07600 * r + 0.90834 * g + 0.01566 * b,
               0.02840 * r + 0.13383 * g + 0.83777 * b)
    out = []
    for v in (r, g, b):
        a = v * (v + 0.0245786) - 0.000090537
        bb = v * (0.983729 * v + 0.4329510) + 0.238081
        out.append(a / bb)
    r, g, b = out
    r, g, b = (1.60475 * r + -0.53108 * g + -0.07367 * b, -0.10208 * r + 1.10813 * g + -0.00605 * b,
               -0.00327 * r + -0.07276 * g + 1.07602 * b)
    return min(max(r, 0.0), 1.0), min(max(g, 0.0), 1.0), min(max(b, 0.0), 1.0)


def srgb_oetf(v):
    """three.js r170 sRGBTransferOETF on one channel."""
    return v * 12.92 if v <= 0.0031308 else math.pow(v, 0.41666) * 1.055 - 0.055


SRGB_N = 8192
SRGB_LUT = [max(0, min(255, int(srgb_oetf(i / SRGB_N) * 255 + 0.5))) for i in range(SRGB_N + 1)]


def tone_bytes(chs, exposure):
    """OutputPass: ACES filmic at the exposure, then sRGB, to 8 bits (the same maths as aces_reference)."""
    R, G, B = chs
    k = exposure / 0.6
    N = SRGB_N
    lut = SRGB_LUT
    r8, g8, b8 = bytearray(len(R)), bytearray(len(R)), bytearray(len(R))
    for p in range(len(R)):
        r, g, b = R[p] * k, G[p] * k, B[p] * k
        x = 0.59719 * r + 0.35458 * g + 0.04823 * b
        y = 0.07600 * r + 0.90834 * g + 0.01566 * b
        z = 0.02840 * r + 0.13383 * g + 0.83777 * b
        x = (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081)
        y = (y * (y + 0.0245786) - 0.000090537) / (y * (0.983729 * y + 0.4329510) + 0.238081)
        z = (z * (z + 0.0245786) - 0.000090537) / (z * (0.983729 * z + 0.4329510) + 0.238081)
        r = 1.60475 * x - 0.53108 * y - 0.07367 * z
        g = -0.10208 * x + 1.10813 * y - 0.00605 * z
        b = -0.00327 * x - 0.07276 * y + 1.07602 * z
        r8[p] = lut[int((0.0 if r < 0.0 else 1.0 if r > 1.0 else r) * N + 0.5)]
        g8[p] = lut[int((0.0 if g < 0.0 else 1.0 if g > 1.0 else g) * N + 0.5)]
        b8[p] = lut[int((0.0 if b < 0.0 else 1.0 if b > 1.0 else b) * N + 0.5)]
    return r8, g8, b8


class Renderer:
    """Draws the page's composer output for a Page at a terminal picture size, rebuilding only what changed."""

    def __init__(self, sky, gas):
        self.sky, self.gas = sky, gas
        self.tracks = self.tracks_key = self.cache = self.cache_key = None
        self.timing = {}

    def picture(self, pg, PW, PH, stride=1):
        """Linear RGB of the shader for the terminal picture, before bloom: (channels, internal size, pixel ratio)."""
        u = pg.shader_uniforms()
        st = pg.state
        pr = QUALITY[st["quality"]]["pr"](pg.window)
        IW = max(1, js_round(math.ceil(PW / stride) * pr))
        IH = max(1, js_round(PH * pr))
        t0 = time.perf_counter()
        theta_key = (IW, IH, u["uAspect"], u["uTanHalf"])
        tkey = theta_key + (st["dist"], u["uStepK"], u["uMaxSteps"], u["uEscape2"])
        if tkey != self.tracks_key:
            tm = 0.0
            for gx, gy in ((0, -1), (IW, -1), (0, IH - 1), (IW, IH - 1)):
                dx, dy, dz = ray_for(u, (gx + 0.5) / IW * 2.0 - 1.0, (1.0 - (gy + 0.5) / IH) * 2.0 - 1.0)
                fx, fy, fz = u["uFwd"]
                tm = max(tm, math.acos(max(-1.0, min(1.0, dx * fx + dy * fy + dz * fz))))
            self.tracks = Tracks(st["dist"], u["uStepK"], u["uMaxSteps"], u["uEscape2"], tm * 1.0001 + 1e-9)
            self.tracks_key, self.cache_key = tkey, None
        t1 = time.perf_counter()
        ckey = tkey + (st["el"], u["uProbe"])
        if ckey != self.cache_key:
            self.cache = Cache(self.tracks, self.sky, self.gas, u, st["az"], IW, IH)
            self.cache_key = ckey
        t2 = time.perf_counter()
        chs = shade(self.cache, self.sky, u, st["az"])
        t3 = time.perf_counter()
        chs = resample(chs, IW, IH, PW, PH)
        t4 = time.perf_counter()
        self.timing = {"tracks": t1 - t0, "cache": t2 - t1, "shade": t3 - t2, "resample": t4 - t3}
        return chs, pr

    def frame(self, pg, PW, PH, stride=1):
        """8-bit sRGB of the finished frame (bloom, ACES, sRGB) for PW x PH pixels."""
        chs, pr = self.picture(pg, PW, PH, stride)
        t0 = time.perf_counter()
        chs = bloom(chs, PW, PH, pr, pg)
        t1 = time.perf_counter()
        out = tone_bytes(chs, pg.renderer["toneMappingExposure"])
        t2 = time.perf_counter()
        self.timing.update({"bloom": t1 - t0, "tone": t2 - t1})
        return out


# ================================ checks: the twin dump ================================
DUMP_W, DUMP_H = 960, 600          # the twin's window, CSS px (checks/js-twin.mjs uses the same)
DUMP_SAMPLES = 10                  # shader pixels traced per frame, at positions that move every frame
EDGE_SAMPLES = 3                   # and pixels on the shadow edge and photon ring, where main() casts its sub-pixel rays
EDGE_TURNS = [(1.0, 0.0), (0.6, 0.8), (-0.8, 0.6), (0.0, -1.0), (0.8, -0.6), (-0.6, -0.8), (-1.0, 0.0)]   # directions round the hole
EDGE_OFFSETS = [-1.2, 0.3, 1.0, 2.5, 5.5]   # pixels outside the shadow edge
# The scripted events of the twin run, by frame (the same list is in checks/js-twin.mjs).
EVENTS = {
    3: [("key", "ArrowLeft")], 5: [("key", "ArrowUp")], 6: [("key", "ArrowUp")], 8: [("key", "+")], 9: [("key", "=")],
    11: [("key", "_")], 12: [("key", "x")], 14: [("key", "-")],
    16: [("down", 1, 400, 300)], 17: [("move", 1, 430, 280)], 18: [("move", 1, 380, 340)], 19: [("up", 1)],
    20: [("down", 1, 500, 400)], 21: [("down", 2, 700, 400)], 22: [("move", 2, 800, 420)], 23: [("move", 1, 450, 380)],
    24: [("up", 2)], 25: [("move", 1, 460, 390)], 26: [("up", 1)], 27: [("move", 3, 10, 10)],
    28: [("wheel", 240)], 29: [("wheel", -500)],
    31: [("menu",)], 33: [("seg", "disk", "disk-off")], 36: [("seg", "dop", "dop-off")], 40: [("seg", "q", "q-fast")],
    44: [("input", "dist", "35.5")], 46: [("input", "speed", "2.5")], 48: [("input", "glow", "1.35")],
    50: [("input", "expo", "0.65")], 52: [("seg", "q", "q-sharp")], 56: [("seg", "disk", "disk-on")],
    60: [("seg", "dop", "dop-on")], 64: [("resize", 900, 1400)], 70: [("input", "speed", "0")],
    74: [("input", "speed", "4")], 80: [("still", True)], 90: [("still", False)], 96: [("seg", "q", "q-bal")],
    100: [("resize", 1280, 720)], 104: [("key", "ArrowDown"), ("key", "ArrowDown")], 110: [("input", "dist", "6")],
    112: [("key", "-")], 120: [("input", "dist", "60")], 122: [("key", "+")], 126: [("down", 5, 100, 100)],
    127: [("cancel", 5)], 130: [("menu",)],
}
# Inputs for the pure shader functions (line 0 of the dump).
H_POINTS = [(0.3, -1.7, 2.2), (12.5, 3.25, -7.75), (-40.1, 0.0, 19.9), (101.37, -55.2, 3.3), (1.0, 2.0, 3.0), (-0.001, 0.0, 0.001)]
H_TEMPS = [1500.0, 3000.0, 5800.0, 14000.0, 30000.0, 90000.0]
H_ACCEL = [(5.0, 0.3, -2.0, 7.5), (1.2, -0.4, 0.9, 2.0), (30.0, 1.0, -20.0, 400.0)]
H_DISK = [((5.0, 0.0, 2.0), (0.3, -1.0, 0.2), 12.5, 1.0), ((-9.5, 0.0, 6.1), (-0.5, 0.8, 0.1), 3.0, 0.0),
          ((3.2, 0.0, -0.4), (0.0, 1.0, 0.0), 1000.25, 1.0), ((13.9, 0.0, 0.5), (1.0, -0.2, 0.3), 77.0, 1.0),
          ((2.0, 0.0, 1.0), (0.0, 1.0, 0.0), 0.0, 1.0)]
H_COLOURS = [(0.0, 0.0, 0.0), (0.01, 0.02, 0.03), (0.5, 0.4, 0.3), (1.0, 1.0, 1.0), (3.5, 1.2, 0.4), (20.0, 30.0, 50.0)]
H_EXPOSURES = [1.1, 0.65]
H_OETF = [0.0, 0.001, 0.0031308, 0.0031309, 0.18, 0.5, 1.0]


def dump_now(n):
    """The twin run's clock: 30 frames a second, with a 200 ms stall every 37th frame (dt is capped at 0.1 s)."""
    return n * (1000 / 30) + 200 * (n // 37)


def sample_uv(n, s):
    return (math.fmod(n * 0.6180339887498949 + s * 0.3819660112501051, 1.0),
            math.fmod(n * 0.7548776662466927 + s * 0.5698402909980532, 1.0))


def edge_uv(u, n, s):
    """A pixel on the hole's edge for this frame's camera. Only + - * / and sqrt, so both languages get the same bits."""
    cx, cy, cz = u["uCamPos"]
    d = math.sqrt(cx * cx + cy * cy + cz * cz)
    k = n * EDGE_SAMPLES + s
    b = 1 / math.sqrt(4 / 27 + 1 / (d * d * d)) + EDGE_OFFSETS[k % len(EDGE_OFFSETS)] * d * 2 * u["uTanHalf"] / u["uRes"][1]
    r = b / math.sqrt(d * d - b * b) / u["uTanHalf"]
    tx, ty = EDGE_TURNS[k % len(EDGE_TURNS)]
    return 0.5 + 0.5 * r * tx / u["uAspect"], 0.5 + 0.5 * r * ty


def dump_header():
    disk = []
    for pc, v, t, dop in H_DISK:
        disk.append(list(disk_sample(*pc, *v, {"uTime": t, "uDoppler": dop})))
    return {
        "GAS_K_IN": GAS_K_IN, "GAS_WRAP": GAS_WRAP, "random": 0,
        "hash13": [hash13(*p) for p in H_POINTS], "vnoise": [vnoise(*p) for p in H_POINTS], "fbm": [fbm(*p) for p in H_POINTS],
        "planck": [list(planck_rgb(T)) for T in H_TEMPS], "cubeDir": [list(cube_dir(*p)) for p in H_POINTS],
        "accel": [list(accel(*a)) for a in H_ACCEL], "disk": disk,
        "aces": [list(aces_reference(*c, e)) for e in H_EXPOSURES for c in H_COLOURS],
        "oetf": [srgb_oetf(v) for v in H_OETF],
    }


def apply_event(pg, ev, now):
    kind = ev[0]
    if kind == "key":
        pg.keydown(ev[1], now)
    elif kind == "down":
        pg.pointerdown(ev[1], ev[2], ev[3], now)
    elif kind == "move":
        pg.pointermove(ev[1], ev[2], ev[3], now)
    elif kind in ("up", "cancel"):
        pg.release(ev[1])
    elif kind == "wheel":
        pg.wheel(ev[1], now)
    elif kind == "menu":
        pg.menu_click()
    elif kind == "seg":
        pg.seg_click(ev[1], ev[2])
    elif kind == "input":
        pg.slider_input(ev[1], ev[2])
    elif kind == "resize":
        pg.window["innerWidth"], pg.window["innerHeight"] = ev[1], ev[2]
        pg.resize()
    elif kind == "still":
        pg.reduce_motion = ev[1]


def dump(frames):
    """JSON lines: the pure shader functions, then every frame of the scripted run (checks/js-twin.mjs runs the
    page's own code over the same frames and events and compares every value)."""
    out = [json.dumps(dump_header())]
    pg = Page(DUMP_W, DUMP_H, now=0.0)
    for n in range(1, frames + 1):
        now = dump_now(n)
        for ev in EVENTS.get(n, ()):
            apply_event(pg, ev, now - 4)
        pg.frame(now)
        u = pg.shader_uniforms()
        px = []
        for s in range(DUMP_SAMPLES + EDGE_SAMPLES):
            uvx, uvy = sample_uv(n, s) if s < DUMP_SAMPLES else edge_uv(u, n, s - DUMP_SAMPLES)
            log = []

            def sky(d, dx, dy):
                log.append(list(d) + ([] if dx is None else list(dx) + list(dy)))
                return d
            col, _cap = frag_main(u, uvx, uvy, sky)
            px.append([uvx, uvy, col[0], col[1], col[2], log])
        st, un = pg.state, pg.uniforms
        out.append(json.dumps({
            "n": n, "now": now,
            "state": [st["az"], st["el"], st["dist"], st["speed"], st["quality"], st["gasTime"], st["lastInput"]],
            "u": {k: (v.tolist() if isinstance(v, Vec3) else v) for k, v in un.items()},
            "tanHalf": pg.tan_half, "bloom": [pg.bloom["strength"], pg.bloom["radius"], pg.bloom["threshold"]],
            "exposure": pg.renderer["toneMappingExposure"],
            "renderer": [pg.renderer["pixelRatio"]] + pg.renderer["size"], "composer": [pg.composer["pixelRatio"]] + pg.composer["size"],
            "hint": pg.hint_gone, "values": pg.values, "outputs": pg.outputs, "panelHidden": pg.panel_hidden,
            "menuExpanded": pg.menu_expanded, "pressed": pg.pressed,
            "pointers": [[k, v[0], v[1]] for k, v in pg.pointers.items()], "pinch": [pg.pinch_start, pg.pinch_dist0],
            "px": px,
        }, ensure_ascii=True))
    return out


# ================================ checks: the self-test ================================
def selftest():
    ok = True

    def report(name, passed, detail):
        nonlocal ok
        ok = ok and passed
        print("%s  %s: %s" % ("PASS" if passed else "FAIL", name, detail))

    # 1. The shadow edge, through the page's own trace(): a ray with impact parameter b below 3 sqrt(3) / 2 falls in,
    #    one above it escapes, at each quality preset's step size and step cap (camera at the far end of the slider).
    bc = 3 * math.sqrt(3) / 2
    bad = []
    for q in ("fast", "balanced", "sharp"):
        Q = QUALITY[q]
        for b, want in ((bc - 0.05, True), (bc + 0.05, False)):
            u = {"uCamPos": (0.0, 0.0, 60.0), "uEscape2": 72.0 * 72.0, "uStepK": Q["k"], "uMaxSteps": Q["steps"],
                 "uDisk": 0, "uDoppler": 1, "uTime": 0}
            a = math.asin(b / 60)
            if trace(u, math.sin(a), 0.0, -math.cos(a), False, (0.0, 0.0, 0.0), 0.0)[0] != want:
                bad.append("%s b=%.3f" % (q, b))
    report("shadow edge at b = 3 sqrt(3)/2 = %.4f" % bc, not bad, "wrong: " + ", ".join(bad) if bad else
           "b - 0.05 falls in and b + 0.05 escapes at k 0.12, 0.08 and 0.06")

    # 2. Weak-field bending: deflection at b = 30 is 2/b + 15 pi / (16 b^2) (Schwarzschild, M = 0.5), with the page's
    #    accel() and step rule from x = -4000 (as the page's physics-check.mjs, which has no 600-step cap).
    worst = 0.0
    for q in ("fast", "balanced", "sharp"):
        k = QUALITY[q]["k"]
        px, py, pz, vx, vy, vz = -4000.0, 30.0, 0.0, 1.0, 0.0, 0.0
        h2 = (px * vy - py * vx) ** 2
        for _ in range(100000):
            r2 = px * px + py * py
            r = math.sqrt(r2)
            if r2 > 4000.0 * 4000.0 and px * vx + py * vy > 0:
                break
            dt = g_clamp(k * r, 0.01, 4.0)
            ax, ay, _az = accel(px, py, pz, h2)
            vx, vy = vx + ax * (0.5 * dt), vy + ay * (0.5 * dt)
            px, py = px + vx * dt, py + vy * dt
            ax, ay, _az = accel(px, py, pz, h2)
            vx, vy = vx + ax * (0.5 * dt), vy + ay * (0.5 * dt)
        want = 2 / 30 + 15 * math.pi / (16 * 900)
        worst = max(worst, abs(-math.atan2(vy, vx) - want) / want)
    report("deflection at b = 30", worst < 0.02, "within %.2f%% of %.5f rad at all three step sizes" % (worst * 100, want))

    # 3. Doppler beaming: gas at r = 4 coming straight at the camera is brighter than with beaming off by
    #    ((1 + beta) / (1 - beta))^2, beta = sqrt(0.5 / (r - 1)) the orbital speed (0.5c at the ISCO, r = 3).
    on = disk_sample(4.0, 0.0, 0.0, 0.0, 0.0, -1.0, {"uTime": 0.0, "uDoppler": 1.0})
    off = disk_sample(4.0, 0.0, 0.0, 0.0, 0.0, -1.0, {"uTime": 0.0, "uDoppler": 0.0})
    beta = math.sqrt(0.5 / 3)
    want = ((1 + beta) / (1 - beta)) ** 2
    got = max(on[:3]) / max(off[:3])
    report("Doppler beaming at r = 4", abs(got / want - 1) < 1e-12 and math.sqrt(0.5 / (3 - 1)) == 0.5,
           "max channel ratio %.12f, ((1+b)/(1-b))^2 = %.12f; ISCO speed 0.5c" % (got, want))

    # 4. The gas wrap is a whole number of turns at the inner edge (216), so the brightest gas never jumps.
    turns = 0.7071 * math.pow(R_IN, -1.5) * GAS_WRAP / (2 * math.pi)       # the shader's turn rate at r = R_IN
    report("gas wrap", abs(turns - 216) < 1e-9, "%.12f inner-edge turns in %.2f h" % (turns, GAS_WRAP / 3600))

    # 5. planckRGB is Planck's law: B(lambda) proportional to lambda^-5 / (exp(hc / lambda k T) - 1), with the page's
    #    second radiation constant 1.4388e7 nm K (CODATA hc/k = 1.438777e7 nm K), scaled to a brightest channel of 1.
    hc_k = 6.62607015e-34 * 299792458.0 / 1.380649e-23 * 1e9
    worst = 0.0
    for T in (3000.0, 5800.0, 14000.0, 30000.0):
        law = [lam ** -5 / (math.exp(hc_k / (lam * T)) - 1) for lam in (610.0, 550.0, 465.0)]
        law = [v / max(law) for v in law]
        worst = max(worst, max(abs(a - b) for a, b in zip(law, planck_rgb(T))))
    warm, hot = planck_rgb(3000.0), planck_rgb(30000.0)
    report("planckRGB", worst < 2e-4 and warm[0] > warm[2] and hot[2] > hot[0],
           "max %.1e from Planck's law (constant %.6e vs %.6e); 3000 K red, 30000 K blue" % (worst, 1.4388e7, hc_k))

    # 6. updateCamera: an orthonormal basis looking straight at the hole, right vector level, escape radius 1.2 dist.
    worst = 0.0
    pg = Page(120, 76)
    for i in range(40):
        pg.state["az"], pg.state["el"], pg.state["dist"] = i * 0.37 - 3, (i % 9) * 0.3 - 1.2, 6 + i * 1.3
        pg.update_camera()
        u = pg.shader_uniforms()
        f, r, up, p = u["uFwd"], u["uRight"], u["uUp"], u["uCamPos"]
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        pl = math.sqrt(dot(p, p))
        worst = max(worst, abs(dot(f, f) - 1), abs(dot(r, r) - 1), abs(dot(up, up) - 1), abs(dot(f, r)), abs(dot(f, up)),
                    abs(dot(r, up)), abs(r[1]), abs(dot(f, p) / pl + 1), abs(pl - pg.state["dist"]),
                    abs(u["uEscape2"] - max(pg.state["dist"] * 1.2, 40) ** 2) / u["uEscape2"])
    report("camera basis", worst < 1e-12, "40 views, worst error %.1e" % worst)

    # 7. The sky is not mirrored: cubeDir then the WebGL face table puts each world axis at the centre of the face
    #    three.js's own background shader shows for it (it flips x for image cube maps), and the bake inverts the table.
    want = {(1, 0, 0): 1, (-1, 0, 0): 0, (0, 1, 0): 2, (0, -1, 0): 3, (0, 0, 1): 4, (0, 0, -1): 5}
    bad = 0
    for axis, face in want.items():
        f, s, t = cube_lookup(*cube_dir(*axis))
        bad += f != face or abs(s - 0.5) > 1e-12 or abs(t - 0.5) > 1e-12
    worst = 0.0
    for face in range(6):
        for s, t in ((-0.7, 0.2), (0.5, -0.9), (0.1, 0.3)):
            f, s2, t2 = cube_lookup(*face_dir(face, s, t))
            worst = max(worst, abs(s2 * 2 - 1 - s), abs(t2 * 2 - 1 - t), float(f != face))
    report("cube-map faces", bad == 0 and worst < 1e-12, "%d axes on the wrong face; bake inverse error %.1e" % (bad, worst))

    # 8. The renderer's fast fbm is the page's fbm, bit for bit.
    fast = make_fbm_fast()
    pts = [(3 + (i * 0.731) % 11 * 1.6, math.cos(i * 0.37) * 4, math.sin(i * 0.37) * 4) for i in range(2000)]
    diff = sum(1 for p in pts if fast(*p) != fbm(*p))
    report("fbm table", diff == 0, "%d of %d points differ from the page's fbm()" % (diff, len(pts)))

    # 9. The renderer against the page's trace(), pixel by pixel on a 48 x 30 picture: the same rays fall in, leave in
    #    the same direction and cross the same gas; then again after the camera turned 0.4 rad and 7 s of gas passed.
    sky, gas = Sky(), Gas()
    pg = Page(48, 30)
    pg.state["el"], pg.state["dist"] = 0.31, 17.0
    pg.frame(16.0)
    rend = Renderer(sky, gas)
    for turn in range(2):
        if turn:
            pg.state["az"] += 0.4
            pg.state["gasTime"] += 7.0
            pg.frame(32.0)
        rend.picture(pg, 48, 30)
        cache = rend.cache
        u = pg.shader_uniforms()
        R, G, B = shade(cache, sky, u, pg.state["az"], disk_on=True, with_sky=False)
        SR, SG, SB = shade(cache, sky, u, pg.state["az"], disk_on=False)
        dphi = pg.state["az"] - cache.az0
        cd, sd = math.cos(dphi), math.sin(dphi)
        capbad, angs, cols, skies = 0, [], [], []
        for py in range(30):
            for px in range(48):
                p = py * 48 + px
                ndcx, ndcy = (px + 0.5) / 48 * 2 - 1, (1 - (py + 0.5) / 30) * 2 - 1
                cap, v, col, _A = trace(u, *ray_for(u, ndcx, ndcy), True, (0.0, 0.0, 0.0), 0.0)
                if cap != cache.cap[p]:
                    capbad += 1
                    continue
                if not cap:
                    e = cube_dir(*normalize3(*v))
                    x, y, z = cache.dirs[p]
                    x, z = x * cd - z * sd, z * cd + x * sd
                    angs.append(math.acos(max(-1.0, min(1.0, e[0] * x + e[1] * y + e[2] * z))))
                    want = sky.sample(*e, level=round(math.log2(SKY_W / cache.sky[p][3])))
                    m = max(want)
                    if m > 1e-4:
                        skies.append(max(abs(want[0] - SR[p]), abs(want[1] - SG[p]), abs(want[2] - SB[p])) / m)
                m = max(col[0], col[1], col[2])
                if m > 1e-3:
                    cols.append(max(abs(col[0] - R[p]), abs(col[1] - G[p]), abs(col[2] - B[p])) / m)
        angs.sort()
        cols.sort()
        skies.sort()
        a95, c90 = angs[int(len(angs) * 0.95)], cols[int(len(cols) * 0.9)] if cols else 0.0
        cmed = cols[len(cols) // 2] if cols else 0.0
        s75 = skies[int(len(skies) * 0.75)] if skies else 1.0
        report("renderer vs trace()%s" % (" after turning" if turn else ""),
               capbad <= 15 and a95 < 0.01 and cmed < 0.04 and c90 < 0.15 and len(cols) > 50 and s75 < 0.05,
               "%d of 1440 differ in capture; sky direction 95%% within %.4f rad, sky colour 75%% within %.1f%%; "
               "disk colour (%d px) median %.1f%%, 90%% within %.1f%%" % (capbad, a95, s75 * 100, len(cols), cmed * 100, c90 * 100))

    # 10. The page's controls: setDist clamps to 6..60 and labels in whole rs, the wheel zooms by exp(deltaY / 1000),
    #     a two-finger pinch scales the distance by the finger spread, the arrows step 0.08 rad, el stops at 1.45.
    pg = Page(1000, 800)
    pg.set_dist(100)
    a = (pg.state["dist"], pg.outputs["dist-v"], pg.values["dist"])
    pg.set_dist(22)
    pg.wheel(1000, 5.0)
    b = pg.state["dist"]
    pg.set_dist(30)
    pg.pointerdown(1, 100, 100, 6.0)
    pg.pointerdown(2, 200, 100, 7.0)
    pg.pointermove(2, 300, 100, 8.0)
    c = pg.state["dist"]
    pg.release(2)
    pg.release(1)
    az0 = pg.state["az"]
    pg.keydown("ArrowRight", 9.0)
    for _ in range(40):
        pg.keydown("ArrowUp", 9.0)
    handled = pg.keydown("Home", 9.0)
    good = (a == (60, "60 rs", "60") and abs(b - 22 * math.e) < 1e-12 and abs(c - 15) < 1e-12
            and abs(pg.state["az"] - (az0 - 0.08)) < 1e-15 and pg.state["el"] == EL_MAX and not handled
            and pg.state["lastInput"] == 9.0 and pg.hint_gone)
    report("page controls", good, "setDist(100) -> %s; wheel +1000 from 22 -> %.6f; pinch 100 -> 200 px from 30 -> %.6f; "
           "el after 40 ArrowUp %.2f" % (a, b, c, pg.state["el"]))

    # 11. Drift: once the viewer leaves it for 4 s the view turns 0.04 rad/s; dt is capped at 0.1 s; gas time wraps.
    pg = Page(1000, 800, now=0.0)
    pg.touched(0.0)
    pg.frame(3000.0)
    a = pg.state["az"]
    pg.frame(4100.0)
    pg.frame(4150.0)
    b = pg.state["az"]
    pg.state["gasTime"] = GAS_WRAP - 0.01
    pg.frame(4200.0)
    report("frame()", a == 0.6 and abs(b - (0.6 + 0.1 * 0.04 + 0.05 * 0.04)) < 1e-15 and abs(pg.state["gasTime"] - 0.04) < 1e-6,
           "az %.4f before 4 s, %.4f after (dt capped at 0.1 s); gasTime %.4f after the wrap" % (a, b, pg.state["gasTime"]))

    # 12. Tone mapping: r170's ACES maps grey to grey (its matrices' rows sum to 1); RRTAndODTFit(1) = 1.0244881 /
    #     1.654761; the fast per-pixel path gives the reference's bytes.
    g = aces_reference(1.0, 1.0, 1.0, 0.6)
    want = (1.0 + 0.0245786 - 0.000090537) / (0.983729 + 0.4329510 + 0.238081)
    worst = 0
    for i in range(500):
        c = (math.fmod(i * 0.618, 1.0) ** 3 * 8, math.fmod(i * 0.414, 1.0) ** 3 * 8, math.fmod(i * 0.732, 1.0) ** 3 * 8)
        ref = [int(srgb_oetf(v) * 255 + 0.5) for v in aces_reference(*c, 1.1)]
        fast = tone_bytes(([c[0]], [c[1]], [c[2]]), 1.1)
        worst = max(worst, max(abs(ref[k] - fast[k][0]) for k in range(3)))
    report("tone mapping", max(abs(v - want) for v in g) < 2e-5 and worst <= 1,
           "grey 1 at exposure 0.6 -> %.6f (want %.6f); fast path within %d/255 of the reference" % (g[0], want, worst))
    return 0 if ok else 1


# ================================ terminal ================================
RAMP = " .,:-~=+*vxo%#&W@"
HUD_BG, HUD_FG = (0, 0, 0), (244, 239, 232)          # the page's --void and --ink
CARD_BG, ACCENT = (18, 14, 12), (255, 179, 107)      # the panel's --card (opaque here) and --accent
STATUS_ROWS = 2
MIN_W, MIN_H = 40, 16
FPS_CAP = 30
CELL_PX = (8, 16)                                    # a terminal cell taken as 8 x 16 CSS px for the drag
MOUSE_ON = "\x1b[?1000h\x1b[?1002h\x1b[?1006h"      # SGR reports for presses, drags and releases
MOUSE_OFF = "\x1b[?1002l\x1b[?1000l\x1b[?1006l"
MOUSE_RE = re.compile(r"\x1b\[<(\d+);(\d+);(\d+)([Mm])")
ESC_PREFIX_RE = re.compile(r"\x1b(\[[0-?]*[ -/]*|O)")      # a sequence cut off mid-way
CSI_RE = re.compile(r"\x1b(\[[0-?]*[ -/]*[@-~]|O.)")          # any complete CSI or SS3 key sequence
ARROW_RE = re.compile(r"\x1b(?:\[(?:1;\d+)?|O)([ABCD])")       # arrows, plain or with Shift/Ctrl/Alt (still e.key ArrowUp)
ARROWS = {"A": "ArrowUp", "B": "ArrowDown", "C": "ArrowRight", "D": "ArrowLeft"}
KEY_SLIDERS = {"s": "speed", "g": "glow", "e": "expo"}


def panel_lines(pg):
    """The page's settings card (l.113-142) as text lines, shown with M."""
    def seg(attr):
        parts = []
        for b, _v in SEGMENTS[attr]:
            label = {"disk-on": "On", "disk-off": "Off", "dop-on": "On", "dop-off": "Off", "q-fast": "Fast",
                     "q-bal": "Balanced", "q-sharp": "Sharp"}[b]
            parts.append("[%s]" % label if pg.pressed[b] == "true" else " %s " % label)
        return "".join(parts)
    return [" BLACK HOLE",
            " GAS DISK         %s  (D)" % seg("disk"),
            " DOPPLER BEAMING  %s  (B)" % seg("dop"),
            " QUALITY          %s  (1 2 3)" % seg("q"),
            " DISTANCE         %-8s  ([ ])" % pg.outputs["dist-v"],
            " GAS SPEED        %-8s  (S s)" % pg.outputs["speed-v"],
            " GLOW             %-8s  (G g)" % pg.outputs["glow-v"],
            " EXPOSURE         %-8s  (E e)" % pg.outputs["expo-v"],
            " rs = Schwarzschild radius. The disk runs from 3 rs",
            " (innermost stable orbit, gas at 0.5c) to 14 rs."]


def overlay(pg, W, rows):
    """{cell row: (column, text)} for the panel, bottom-left, when it is open."""
    if pg.panel_hidden:
        return {}
    lines = panel_lines(pg)
    width = min(W - 2, max(len(s) for s in lines) + 1)
    top = max(0, rows - len(lines) - 1)
    return {top + i: (1, s[:width].ljust(width)) for i, s in enumerate(lines) if top + i < rows}


def to_ansi(r8, g8, b8, PW, rows, lines, over):
    out = ["\x1b[H\x1b[48;2;%d;%d;%dm\x1b[38;2;%d;%d;%dm" % (HUD_BG + HUD_FG)]
    for s in lines:
        out.append(s + "\r\n")
    for k in range(rows):
        a, b = 2 * k * PW, (2 * k + 1) * PW
        ov = over.get(k)
        last = None
        x = 0
        while x < PW:
            if ov and x == ov[0]:
                out.append("\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm" % (ACCENT + CARD_BG) + ov[1][:PW - x])
                x += len(ov[1][:PW - x])
                last = None
                continue
            cell = (r8[a + x], g8[a + x], b8[a + x], r8[b + x], g8[b + x], b8[b + x])
            if cell == last:
                out.append("\u2580")
            else:
                out.append("\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm\u2580" % cell)
                last = cell
            x += 1
        if k < rows - 1:
            out.append("\r\n")
    return "".join(out)


def to_text(r8, g8, b8, PW, rows, over):
    n = len(RAMP) - 1
    out = []
    for k in range(rows):
        a, b = 2 * k * PW, (2 * k + 1) * PW
        s = []
        for x in range(PW):
            m = (max(r8[a + x], g8[a + x], b8[a + x]) + max(r8[b + x], g8[b + x], b8[b + x])) / 510
            s.append(RAMP[min(n, int(m * n + 0.5))])
        line = "".join(s)
        if k in over:
            c, t = over[k]
            line = line[:c] + t + line[c + len(t):]
        out.append(line[:PW].rstrip())
    return out


def status_lines(pg, t, W, paused, fps, stride):
    u, st = pg.uniforms, pg.state
    first = "black hole \u00b7 gas disk %s \u00b7 Doppler %s \u00b7 %s \u00b7 %s \u00b7 gas speed %s \u00b7 glow %s \u00b7 exposure %s" % (
        "on" if u["uDisk"] > 0.5 else "off", "on" if u["uDoppler"] > 0.5 else "off", st["quality"],
        pg.outputs["dist-v"], pg.outputs["speed-v"], pg.outputs["glow-v"], pg.outputs["expo-v"])
    second = "t %.1fs%s%s%s \u00b7 %s \u00b7 D disk \u00b7 B Doppler \u00b7 1 2 3 quality \u00b7 [ ] distance \u00b7 S/s speed " \
             "\u00b7 G/g glow \u00b7 E/e exposure \u00b7 M panel \u00b7 Space \u00b7 Q" % (
                 t, " \u00b7 %.0f fps" % fps if fps else "", " \u00b7 half width" if stride == 2 else "",
                 " \u00b7 paused" if paused else "",
                 "drag or arrows to orbit \u00b7 + - to zoom" if not pg.hint_gone else "arrows orbit \u00b7 + - zoom")
    return [(" " + x)[:W].ljust(W) for x in (first, second)]


def slider_step(pg, name, sign):
    """One step of a range input from its current value, as the browser moves it: snapped to the step, clamped."""
    lo, hi, step, _v = SLIDERS[name]
    cur = Decimal(js_string(pg.state["dist"])) if name == "dist" else Decimal(pg.values[name])
    lo_d, step_d = Decimal(str(lo)), Decimal(str(step))
    k = ((cur - lo_d) / step_d).to_integral_value(rounding=ROUND_HALF_UP) + sign
    v = min(Decimal(str(hi)), max(lo_d, lo_d + k * step_d))
    pg.slider_input(name, js_string(float(v)))


_pending, _pending_at = "", 0.0   # unfinished escape sequence carried over to later reads, and when it began
ESC_WAIT = 0.25                    # how long a cut-off sequence may wait for its end before it is dropped


def read_keys(fd):
    """Keys pressed since the last frame (case kept; arrows as the page's e.key), plus ("mouse", b, x, y, down)."""
    global _pending, _pending_at
    fresh = ""
    while select.select([fd], [], [], 0)[0]:
        chunk = os.read(fd, 64)
        if not chunk:
            break
        fresh += chunk.decode(errors="ignore")
    now = time.monotonic()
    carried = _pending
    data, _pending = carried + fresh, ""
    keys, i = [], 0
    while i < len(data):
        if data[i] == "\x1b":
            m = ARROW_RE.match(data, i)
            if m:
                keys.append(ARROWS[m[1]])
                i = m.end()
                continue
            m = MOUSE_RE.match(data, i)
            if m:
                keys.append(("mouse", int(m[1]), int(m[2]), int(m[3]), m[4] == "M"))
                i = m.end()
                continue
            if ESC_PREFIX_RE.fullmatch(data, i):   # cut off mid-sequence: wait for the rest over the next reads,
                since = _pending_at if carried and i == 0 else now
                if now - since < ESC_WAIT:          # and drop it if it never comes: never read it as Esc
                    _pending, _pending_at = data[i:], since
                break
            if data.startswith("\x1b[<", i):   # malformed mouse report: skip it, never treat it as Esc
                i += 3
                continue
            m = CSI_RE.match(data, i)          # Home, End, PageUp, F-keys...: ignore, don't quit
            if m:
                i = m.end()
                continue
            keys.append("esc")
        else:
            keys.append(data[i])
        i += 1
    return keys


def handle_key(pg, k, now):
    """Apply one key to the page; True if it quits."""
    if k in ("q", "Q", "esc", "\x03"):
        return True
    if pg.keydown(k, now):                      # arrows and + = - _ : the page's own key handler
        return False
    lk = k.lower()
    if lk == "d":
        pg.seg_click("disk", "disk-off" if pg.uniforms["uDisk"] > 0.5 else "disk-on")
    elif lk == "b":
        pg.seg_click("dop", "dop-off" if pg.uniforms["uDoppler"] > 0.5 else "dop-on")
    elif k in "123" and len(k) == 1:
        pg.seg_click("q", ("q-fast", "q-bal", "q-sharp")[int(k) - 1])
    elif k in ("[", "]"):
        slider_step(pg, "dist", 1 if k == "]" else -1)
    elif lk in KEY_SLIDERS and len(k) == 1:
        slider_step(pg, KEY_SLIDERS[lk], 1 if k.isupper() else -1)
    elif lk == "m":
        pg.menu_click()
    return False


# ================================ main ================================
def parse_args(argv):
    ap = argparse.ArgumentParser(description="A ray-traced black hole with a glowing gas disk, in the terminal.")
    ap.add_argument("--at", type=float, metavar="T", help="print one plain-text frame at T seconds and exit")
    ap.add_argument("--quality", choices=list(QUALITY), default="balanced", help="the page's Quality (default balanced)")
    ap.add_argument("--distance", type=float, default=22, metavar="RS", help="camera distance, 6 to 60 rs (default 22)")
    ap.add_argument("--speed", type=float, default=1, metavar="X", help="gas speed, 0 to 4 (default 1)")
    ap.add_argument("--glow", type=float, default=0.8, metavar="X", help="bloom strength, 0 to 2 (default 0.8)")
    ap.add_argument("--exposure", type=float, default=1.1, metavar="X", help="tone-mapping exposure, 0.3 to 3 (default 1.1)")
    ap.add_argument("--no-disk", action="store_true", help="Gas disk: Off")
    ap.add_argument("--no-doppler", action="store_true", help="Doppler beaming: Off")
    ap.add_argument("--reduced-motion", action="store_true", help="as prefers-reduced-motion: the gas and the drift stop")
    ap.add_argument("--seed", type=int, help="accepted for the twin family; the page draws no random numbers, so "
                                             "every run is the same (the twin check seeds Math.random with %d)" % SEED)
    ap.add_argument("--dump", type=int, metavar="FRAMES", help="print the page logic as JSON lines for FRAMES frames")
    ap.add_argument("--selftest", action="store_true", help="run the self-checks (exit 0 pass, 1 fail)")
    ap.add_argument("--selftest-control", action="store_true", help="self-checks with the light bending weakened: must exit 1")
    ap.add_argument("--bench", type=int, metavar="FRAMES", help=argparse.SUPPRESS)
    ap.add_argument("--bake", metavar="BMP_FOLDER", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    for name, lo, hi in (("distance", 6, 60), ("speed", 0, 4), ("glow", 0, 2), ("exposure", 0.3, 3)):
        if not lo <= getattr(args, name) <= hi:
            ap.error("--%s must be %g to %g" % (name, lo, hi))
    return args


def make_page(args, PW, PH, now=0.0):
    pg = Page(PW, PH, reduce_motion=args.reduced_motion, now=now)
    if args.quality != "balanced":
        pg.seg_click("q", {"fast": "q-fast", "sharp": "q-sharp"}[args.quality])
    if args.no_disk:
        pg.seg_click("disk", "disk-off")
    if args.no_doppler:
        pg.seg_click("dop", "dop-off")
    if args.distance != 22:
        pg.slider_input("dist", js_string(args.distance))
    for name, v, d in (("speed", args.speed, 1), ("glow", args.glow, 0.8), ("expo", args.exposure, 1.1)):
        if v != d:
            pg.slider_input(name, js_string(v))
    return pg


def scene_size(live=False):
    """Columns and picture rows: COLUMNS and LINES win for --at and --bench; the live view follows the terminal."""
    if live:
        try:
            W, H = os.get_terminal_size(sys.stdout.fileno())
            return W, H - STATUS_ROWS
        except OSError:
            pass
    W, H = shutil.get_terminal_size((100, 40))
    return W, H - STATUS_ROWS


def write_safely(text):
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())


def bench(frames, args):
    W, rows = scene_size()
    PW, PH = W, rows * 2
    t0 = time.perf_counter()
    sky, gas = Sky(), Gas()
    print("sky and gas tables: %.0f ms" % ((time.perf_counter() - t0) * 1000))
    for quality, stride in (("balanced", 1), ("balanced", 2), ("fast", 1), ("sharp", 1)):
        args.quality = quality
        pg = make_page(args, PW, PH)
        rend = Renderer(sky, gas)
        now = 0.0
        for _ in range(int(5 / (1 / 30))):           # 5 s in: the view is drifting, as it does when left alone
            now += 1000 / 30
            pg.frame(now)
        t0 = time.perf_counter()
        pg.frame(now + 1000 / 30)
        rend.frame(pg, PW, PH, stride)
        build = time.perf_counter() - t0
        tim = {}
        t0 = time.perf_counter()
        for _ in range(frames):
            now += 1000 / 30
            pg.frame(now)
            r8, g8, b8 = rend.frame(pg, PW, PH, stride)
            e0 = time.perf_counter()
            to_ansi(r8, g8, b8, PW, rows, status_lines(pg, now / 1000, W, False, 0, stride), {})
            rend.timing["encode"] = time.perf_counter() - e0
            for k, v in rend.timing.items():
                tim[k] = tim.get(k, 0.0) + v
        total = time.perf_counter() - t0
        print("%dx%d %s stride %d: %.1f fps (%s ms per frame; first frame with tables %.0f ms)" % (
            W, rows + STATUS_ROWS, quality, stride, frames / total,
            ", ".join("%s %.1f" % (k, v / frames * 1000) for k, v in tim.items() if v / frames >= 5e-5), build * 1000))


def snapshot(args):
    W, rows = scene_size()
    if W < MIN_W or rows < MIN_H - STATUS_ROWS:
        print("Make the terminal at least %dx%d." % (MIN_W, MIN_H))
        return
    PW, PH = W, rows * 2
    pg = make_page(args, PW, PH)
    n = int(round(args.at * 60))
    for k in range(1, n + 1):
        pg.frame(k * 1000 / 60)
    rend = Renderer(Sky(), Gas())
    r8, g8, b8 = rend.frame(pg, PW, PH, 1)
    text = [s.rstrip() for s in status_lines(pg, n / 60, W, False, 0, 1)] + to_text(r8, g8, b8, PW, rows, overlay(pg, W, rows))
    write_safely("\n".join(text) + "\n")


def main():
    args = parse_args(sys.argv[1:])
    global CONTROL_ACCEL
    if args.selftest or args.selftest_control:
        if args.selftest_control:
            CONTROL_ACCEL = True
            print("control run: the light-bending acceleration loses a third, the checks must fail")
        sys.exit(selftest())
    if args.bake:
        write_safely(bake(args.bake) + "\n")
        return
    if args.dump is not None:
        write_safely("\n".join(dump(args.dump)) + "\n")
        return
    if args.bench:
        bench(args.bench, args)
        return
    if args.at is not None:
        snapshot(args)
        return
    run(args)


def run(args):
    # Everything is built before the terminal changes, so nothing here can strand it.
    sky, gas = Sky(), Gas()
    rend = Renderer(sky, gas)
    W0, rows0 = scene_size(True)
    pg = make_page(args, max(1, W0), max(1, rows0 * 2), now=0.0)
    out = sys.stdout
    fd = sys.stdin.fileno()
    old = None
    if termios and sys.stdin.isatty():
        old = termios.tcgetattr(fd)

    def enter():
        if old:
            tty.setcbreak(fd)
        out.write("\x1b[?1049h\x1b[?25l\x1b[48;2;%d;%d;%dm\x1b[2J" % HUD_BG + (MOUSE_ON if old else ""))
        out.flush()

    def leave():
        if old:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write((MOUSE_OFF if old else "") + "\x1b[0m\x1b[2J\x1b[?25h\x1b[?1049l")
        out.flush()

    redraw, suspend = [False], [False]

    def on_suspend(signum, frame):            # Ctrl+Z: only note it; the loop suspends between frames
        suspend[0] = True

    def do_suspend():                         # give the shell a clean terminal, take it back on fg
        suspend[0] = False
        leave()
        signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTSTP)  # stops here until the shell resumes us
        signal.signal(signal.SIGTSTP, on_suspend)
        enter()
        redraw[0] = True

    if old and hasattr(signal, "SIGTSTP"):
        signal.signal(signal.SIGTSTP, on_suspend)
    enter()
    size, paused, stride = None, False, 1
    fps, slow, quick, frames, acc = 0.0, 0, 0, 0, 0.0
    page_ms = 0.0                              # the page's performance.now(): it stops while paused
    last = time.monotonic()
    try:
        while True:
            if suspend[0]:
                do_suspend()
            now = time.monotonic()
            dt, last = now - last, now
            if not paused:
                page_ms += dt * 1000
            W, rows = scene_size(True)
            if (W, rows) != size or redraw[0]:
                size, redraw[0] = (W, rows), False
                out.write("\x1b[0m\x1b[48;2;%d;%d;%dm\x1b[2J" % HUD_BG)
                if W >= MIN_W and rows >= MIN_H - STATUS_ROWS:
                    pg.window["innerWidth"], pg.window["innerHeight"] = W, rows * 2
                    pg.resize()                        # the page's window resize handler
            for k in read_keys(fd) if old else []:
                if isinstance(k, tuple):
                    _, b, x, y, down = k
                    if b & 64:                         # the wheel: ignored (+ and - zoom)
                        continue
                    cx, cy = (x - 0.5) * CELL_PX[0], (y - 0.5) * CELL_PX[1]
                    if not down:
                        pg.release(1)
                    elif b & 32:
                        pg.pointermove(1, cx, cy, page_ms)
                    elif (b & 3) == 0:
                        pg.release(1)
                        pg.pointerdown(1, cx, cy, page_ms)
                    continue
                if k == " ":
                    paused = not paused
                elif handle_key(pg, k, page_ms):
                    return
            if not (W >= MIN_W and rows >= MIN_H - STATUS_ROWS):
                out.write("\x1b[H\x1b[38;2;255;255;255mMake the terminal at least %dx%d." % (MIN_W, MIN_H))
                out.flush()
                time.sleep(0.3)
                last = time.monotonic()
                continue
            if not paused:
                pg.frame(page_ms)
            else:
                pg.update_camera()                     # keys still turn the view while the gas is paused
            r8, g8, b8 = rend.frame(pg, W, rows * 2, stride)
            out.write(to_ansi(r8, g8, b8, W, rows, status_lines(pg, page_ms / 1000, W, paused, fps, stride),
                              overlay(pg, W, rows)))
            out.flush()
            spent = time.monotonic() - now
            frames += 1
            acc += max(spent, 1 / FPS_CAP)
            if acc >= 0.5:
                fps, frames, acc = frames / acc, 0, 0.0
                # Below 12 fps the picture is traced at half width; above 22 it goes back.
                slow = slow + 1 if fps < 12 else 0
                quick = quick + 1 if fps > 22 else 0
                if stride == 1 and slow >= 2:
                    stride, slow = 2, 0
                elif stride == 2 and quick >= 4:
                    stride, quick = 1, 0
            time.sleep(max(0.0, 1 / FPS_CAP - spent))
    except KeyboardInterrupt:
        pass
    finally:
        if old and hasattr(signal, "SIGTSTP"):
            signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        leave()


SKY_DATA = """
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
"""

if __name__ == "__main__":
    main()
