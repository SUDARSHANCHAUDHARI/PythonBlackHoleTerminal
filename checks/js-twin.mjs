#!/usr/bin/env node
// Twin check: runs the three.js page's own code, cut out of ThreeJSBlackHole/index.html by name and section marker,
// next to blackhole.py --dump, and compares them value by value.
//  - The page's script: uniforms, QUALITY, state, resize(), updateCamera(), the whole input section (pointer, pinch,
//    wheel and key handlers), the whole panel section and the loop's frame(), with stub DOM elements built from the
//    page's own markup. A scripted run of FRAMES frames fires the same events as blackhole.py's EVENTS.
//  - The page's fragment shader: its GLSL is compiled to JavaScript below (a small compiler for the subset the
//    shader uses) and main() is run for DUMP_SAMPLES pixels every frame with that frame's uniforms, plus
//    EDGE_SAMPLES pixels on the shadow edge, where main() casts its four sub-pixel rays. The sky read is
//    a stub that returns the lookup direction and logs it (and the probe gradients), so everything up to the
//    texture fetch is compared.
//  - three.js r170's own ACESFilmicToneMapping and sRGBTransferOETF, cut from checks/vendor/three.module.js and
//    compiled the same way, against blackhole.py's tone mapping.
// Usage: node checks/js-twin.mjs [FRAMES] [--control]
// Exit 0 match, 1 differ, 2 cannot run. --control nudges the page's gas speed by 1e-6 first, so it must exit 1.
import { existsSync, readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
process.on('uncaughtException', (e) => { console.error(e); process.exit(2); });   // a crash is 'cannot run' (2), not 'differs' (1)

const TOL = 1e-9;
const CONTROL = process.argv.includes('--control');
const FRAMES = Number(process.argv.slice(2).find((a) => !a.startsWith('--')) || 240);
const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const twin = resolve(repo, '../../ThreeJS/ThreeJSBlackHole');
const page = resolve(twin, 'index.html');
const vendor = resolve(twin, 'checks/vendor/three.module.js');

function fail2(msg) {
  console.error(msg);
  process.exit(2);
}
if (!existsSync(page)) fail2(`Twin page not found: ${page}\nCheck out ThreeJSBlackHole at ../../ThreeJS/ThreeJSBlackHole, relative to this repository.`);
if (!existsSync(vendor)) fail2(`three.js r170 not found: ${vendor}\nFetch it as ThreeJSBlackHole/AGENTS.md says (checks/vendor/ is not committed there).`);
const THREE = await import(vendor);
const three = readFileSync(vendor, 'utf8');
const html = readFileSync(page, 'utf8');

// ---------------------------------------------------------------- cutting the page
function braceEnd(text, open) {
  let depth = 0, j = open;
  for (; j < text.length; j++) { if (text[j] === '{') depth++; else if (text[j] === '}' && --depth === 0) return j; }
  fail2('unbalanced braces in the page');
}
// A whole function by name.
function grab(name, text = html) {
  const i = text.indexOf(`function ${name}(`);
  if (i < 0) fail2(`function ${name}() is not in the page`);
  return text.slice(i, braceEnd(text, text.indexOf('{', i)) + 1);
}
// One whole line that starts with `start` (after indentation); it must be there exactly once.
function line(start) {
  const lines = html.split('\n').filter((l) => l.trimStart().startsWith(start));
  if (lines.length !== 1) fail2(`expected one line starting "${start}" in the page, found ${lines.length}`);
  return lines[0].trim();
}
// An object literal statement `const NAME = { ... };`.
function objectBlock(start) {
  const i = html.indexOf(start);
  if (i < 0) fail2(`"${start}" is not in the page`);
  return html.slice(i, braceEnd(html, html.indexOf('{', i)) + 2);
}
// The text from one section marker up to the next.
function section(from, to) {
  const i = html.indexOf(from), j = html.indexOf(to, i + 1);
  if (i < 0 || j < 0) fail2(`section "${from}" .. "${to}" is not in the page`);
  return html.slice(i, j);
}
// A GLSL function by return type and name.
function glslFunction(src, decl) {
  const i = src.indexOf(decl);
  if (i < 0) fail2(`GLSL "${decl}" not found`);
  return src.slice(i, braceEnd(src, src.indexOf('{', i)) + 1);
}

// ---------------------------------------------------------------- GLSL -> JavaScript
// Vectors are arrays and never mutated; every operator broadcasts scalars. The built-ins are defined exactly as
// blackhole.py defines them (fract = x - floor(x), mix = x * (1 - a) + y * a, normalize = v / length(v), dot left to
// right), so both sides do the same floating-point operations in the same order.
const isV = Array.isArray;
const isM = (a) => a && a.mat;
const zip2 = (f) => (a, b) => (isV(a) || isV(b)
  ? (isV(a) ? a : b).map((_, i) => f(isV(a) ? a[i] : a, isV(b) ? b[i] : b)) : f(a, b));
const zip3 = (f) => (a, b, c) => {
  const v = [a, b, c].find(isV);
  if (!v) return f(a, b, c);
  return v.map((_, i) => f(isV(a) ? a[i] : a, isV(b) ? b[i] : b, isV(c) ? c[i] : c));
};
const each = (f) => (a) => (isV(a) ? a.map(f) : f(a));
const dot = (a, b) => { if (!isV(a)) return a * b; let s = a[0] * b[0]; for (let i = 1; i < a.length; i++) s = s + a[i] * b[i]; return s; };
const len = (a) => (isV(a) ? Math.sqrt(dot(a, a)) : Math.abs(a));
const R = {
  add: zip2((x, y) => x + y), sub: zip2((x, y) => x - y), div: zip2((x, y) => x / y),
  mul: (a, b) => {
    if (isM(a)) { const m = a.mat; return [0, 1, 2].map((i) => m[0][i] * b[0] + m[1][i] * b[1] + m[2][i] * b[2]); }
    return zip2((x, y) => x * y)(a, b);
  },
  neg: each((x) => -x),
  sw: (a, s) => {
    const idx = [...s].map((c) => 'xyzwrgbastpq'.indexOf(c) % 4);
    return idx.length === 1 ? a[idx[0]] : idx.map((i) => a[i]);
  },
  ctor: (type, args) => {
    if (type === 'mat3') return { mat: args };
    const flat = [];
    for (const a of args) for (const v of (isV(a) ? a : [a])) flat.push(typeof v === 'boolean' ? (v ? 1 : 0) : v);
    if (type === 'float') return flat[0];
    if (type === 'int') return Math.trunc(flat[0]);
    if (type === 'bool') return !!flat[0];
    const n = Number(type[3]);
    return flat.length === 1 ? Array(n).fill(flat[0]) : flat.slice(0, n);
  },
};
const BUILTINS = {
  floor: each(Math.floor), fract: each((x) => x - Math.floor(x)), abs: each(Math.abs), sqrt: each(Math.sqrt),
  inversesqrt: each((x) => 1 / Math.sqrt(x)), exp: each(Math.exp), log: each(Math.log), sin: each(Math.sin),
  cos: each(Math.cos), pow: zip2(Math.pow), min: zip2(Math.min), max: zip2(Math.max),
  atan: (y, x) => (x === undefined ? each(Math.atan)(y) : zip2(Math.atan2)(y, x)),
  clamp: zip3((x, lo, hi) => Math.min(Math.max(x, lo), hi)),
  mix: zip3((x, y, a) => x * (1 - a) + y * a),
  smoothstep: zip3((e0, e1, x) => { const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1); return t * t * (3 - 2 * t); }),
  saturate: each((x) => Math.min(Math.max(x, 0), 1)),
  lessThanEqual: zip2((x, y) => x <= y),
  dot, length: len,
  normalize: (a) => { const l = len(a); return a.map((x) => x / l); },
  cross: (a, b) => [a[1] * b[2] - b[1] * a[2], a[2] * b[0] - b[2] * a[0], a[0] * b[1] - b[0] * a[1]],
};
const TYPES = new Set(['void', 'float', 'int', 'bool', 'vec2', 'vec3', 'vec4', 'mat3', 'samplerCube', 'sampler2D']);
const QUALIFIERS = new Set(['in', 'out', 'inout', 'const', 'highp', 'mediump', 'lowp']);

function tokenize(src) {
  src = src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/[^\n]*/g, ' ')
    .split('\n').filter((l) => !l.trim().startsWith('#')).join('\n');
  const re = /\s*(?:(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\+\+|--|\+=|-=|\*=|\/=|&&|\|\||==|!=|<=|>=|[-+*/<>=!?:;,.(){}[\]]))/y;
  const out = [];
  let m;
  re.lastIndex = 0;
  while (re.lastIndex < src.length) {
    const at = re.lastIndex;
    m = re.exec(src);
    if (!m) { if (/^\s*$/.test(src.slice(at))) break; fail2(`GLSL: cannot read "${src.slice(at, at + 30)}"`); }
    if (m[1] !== undefined) out.push({ t: 'num', v: m[1] });
    else if (m[2] !== undefined) out.push({ t: 'id', v: m[2] });
    else out.push({ t: 'op', v: m[3] });
  }
  return out;
}

// Compiles GLSL function and global declarations to JavaScript source. Uniforms and varyings read U.name;
// out and inout parameters are { v } cells; a call with them runs in an arrow function that writes them back.
function compileGLSL(src, extraGlobals = []) {
  const tk = tokenize(src);
  let p = 0;
  const peek = (o = 0) => tk[p + o] || { t: 'eof', v: '' };
  const next = () => tk[p++];
  const is = (v) => peek().v === v;
  const expect = (v) => { if (!is(v)) fail2(`GLSL: expected "${v}" at "${tk.slice(p, p + 6).map((t) => t.v).join(' ')}"`); return next(); };
  const globals = new Set(['gl_FragColor', ...extraGlobals]);
  const sigs = {};
  let outs = new Set();
  const code = [];

  const ident = (name) => {
    if (outs.has(name)) return `${name}.v`;
    if (globals.has(name)) return `U.${name}`;
    return name;
  };
  function primary() {
    const t = next();
    if (t.t === 'num') return { c: t.v };
    if (t.v === '(') { const e = expr(); expect(')'); return { c: `(${e.c})` }; }
    if (t.v === 'true' || t.v === 'false') return { c: t.v };
    if (t.t === 'id') {
      if (is('(')) return call(t.v);
      return { c: ident(t.v), lv: true };
    }
    fail2(`GLSL: unexpected "${t.v}"`);
  }
  function call(name) {
    expect('(');
    const args = [];
    while (!is(')')) { args.push(assign()); if (is(',')) next(); }
    expect(')');
    if (TYPES.has(name)) return { c: `R.ctor('${name}', [${args.map((a) => a.c).join(', ')}])` };
    const sig = sigs[name];
    if (!sig) return { c: `B.${name}(${args.map((a) => a.c).join(', ')})` };
    if (!sig.some((q) => q)) return { c: `${name}(${args.map((a) => a.c).join(', ')})` };
    // out / inout arguments: pass cells, copy them back after the call.
    const pre = [], post = [], pass = [];
    args.forEach((a, i) => {
      if (sig[i]) {
        if (!a.lv) fail2(`GLSL: argument ${i} of ${name}() must be a variable`);
        pre.push(`const __c${i} = { v: ${sig[i] === 'out' ? 'undefined' : a.c} };`);
        post.push(`${a.c} = __c${i}.v;`);
        pass.push(`__c${i}`);
      } else pass.push(a.c);
    });
    return { c: `(() => { ${pre.join(' ')} const __r = ${name}(${pass.join(', ')}); ${post.join(' ')} return __r; })()` };
  }
  function postfix() {
    let e = primary();
    for (;;) {
      if (is('.')) { next(); e = { c: `R.sw(${e.c}, '${next().v}')` }; }
      else if (is('[')) { next(); const i = expr(); expect(']'); e = { c: `${e.c}[${i.c}]`, lv: e.lv }; }
      else if (is('++') || is('--')) { e = { c: `(${e.c}${next().v})` }; }
      else return e;
    }
  }
  function unary() {
    if (is('-')) { next(); return { c: `R.neg(${unary().c})` }; }
    if (is('+')) { next(); return unary(); }
    if (is('!')) { next(); return { c: `(!${unary().c})` }; }
    if (is('++') || is('--')) { const op = next().v; return { c: `(${op}${unary().c})` }; }
    return postfix();
  }
  const ARITH = { '+': 'add', '-': 'sub', '*': 'mul', '/': 'div' };
  function binary(level) {
    const LEVELS = [['||'], ['&&'], ['==', '!='], ['<', '>', '<=', '>='], ['+', '-'], ['*', '/']];
    if (level === LEVELS.length) return unary();
    let a = binary(level + 1);
    while (LEVELS[level].includes(peek().v)) {
      const op = next().v;
      const b = binary(level + 1);
      a = ARITH[op] ? { c: `R.${ARITH[op]}(${a.c}, ${b.c})` } : { c: `(${a.c} ${op === '==' ? '===' : op === '!=' ? '!==' : op} ${b.c})` };
    }
    return a;
  }
  function ternary() {
    const c = binary(0);
    if (!is('?')) return c;
    next();
    const a = assign();
    expect(':');
    const b = assign();
    return { c: `(${c.c} ? ${a.c} : ${b.c})` };
  }
  function assign() {
    const lhs = ternary();
    const op = peek().v;
    if (['=', '+=', '-=', '*=', '/='].includes(op)) {
      if (!lhs.lv) fail2('GLSL: assignment to something that is not a variable');
      next();
      const rhs = assign();
      return { c: op === '=' ? `(${lhs.c} = ${rhs.c})` : `(${lhs.c} = R.${ARITH[op[0]]}(${lhs.c}, ${rhs.c}))` };
    }
    return lhs;
  }
  const expr = assign;
  function skipQualifiers() { while (QUALIFIERS.has(peek().v)) next(); }
  function declaration() {
    skipQualifiers();
    next();                                         // the type
    const parts = [];
    for (;;) {
      const name = next().v;
      if (is('=')) { next(); parts.push(`${name} = ${assign().c}`); }
      else if (is('[')) { next(); parts.push(`${name} = Array(${expr().c})`); expect(']'); }
      else parts.push(name);
      if (is(',')) { next(); continue; }
      break;
    }
    return `let ${parts.join(', ')}`;
  }
  const startsDecl = () => {
    let o = 0;
    while (QUALIFIERS.has(peek(o).v)) o++;
    return TYPES.has(peek(o).v) && peek(o + 1).t === 'id';
  };
  function statement() {
    if (is('{')) return block();
    if (is('if')) {
      next(); expect('(');
      const c = expr(); expect(')');
      const a = statement();
      if (is('else')) { next(); return `if (${c.c}) ${a} else ${statement()}`; }
      return `if (${c.c}) ${a}`;
    }
    if (is('for')) {
      next(); expect('(');
      const init = startsDecl() ? declaration() : expr().c;
      expect(';');
      const cond = expr().c; expect(';');
      const step = expr().c; expect(')');
      return `for (${init}; ${cond}; ${step}) ${statement()}`;
    }
    if (is('return')) { next(); if (is(';')) { next(); return 'return;'; } const e = expr(); expect(';'); return `return ${e.c};`; }
    if (is('break') || is('continue')) { const k = next().v; expect(';'); return `${k};`; }
    if (startsDecl()) { const d = declaration(); expect(';'); return `${d};`; }
    const e = expr(); expect(';');
    return `${e.c};`;
  }
  function block() {
    expect('{');
    const body = [];
    while (!is('}')) body.push(statement());
    expect('}');
    return `{\n${body.join('\n')}\n}`;
  }
  while (peek().t !== 'eof') {
    if (is('precision')) { while (!is(';')) next(); next(); continue; }
    if (is('uniform') || is('varying')) {
      next(); skipQualifiers(); next();
      for (;;) { globals.add(next().v); if (is(',')) { next(); continue; } break; }
      expect(';');
      continue;
    }
    if (is('const')) { const d = declaration(); expect(';'); code.push(`${d.replace(/^let /, 'const ')};`); continue; }
    skipQualifiers();
    next();                                         // return type
    const name = next().v;
    expect('(');
    const params = [], quals = [];
    while (!is(')')) {
      let q = null;
      while (QUALIFIERS.has(peek().v)) { const v = next().v; if (v === 'out' || v === 'inout') q = v; }
      next();                                       // the type
      params.push(next().v);
      quals.push(q);
      if (is(',')) next();
    }
    expect(')');
    sigs[name] = quals;
    outs = new Set(params.filter((_, i) => quals[i]));
    code.push(`function ${name}(${params.join(', ')}) ${block()}`);
    outs = new Set();
  }
  return { js: code.join('\n'), names: Object.keys(sigs) };
}

function loadGLSL(src, extraGlobals, builtins) {
  const { js, names } = compileGLSL(src, extraGlobals);
  return new Function('U', 'R', 'B', `${js}\nreturn { ${names.join(', ')} };`)(builtins.U, R, { ...BUILTINS, ...builtins.B });
}

// ---------------------------------------------------------------- the page's shader
const fragM = html.match(/const frag = `([^`]*)`;/);
if (!fragM) fail2('the page no longer declares `const frag = `...`;`');
const U = {};
let skyLog = [];
const shader = loadGLSL(fragM[1], [], {
  U,
  B: {
    textureCube: (s, d) => { skyLog.push([...d]); return [...d, 1]; },
    textureCubeGradEXT: (s, d, dx, dy) => { skyLog.push([...d, ...dx, ...dy]); return [...d, 1]; },
  },
});
for (const f of ['hash13', 'vnoise', 'fbm', 'planckRGB', 'cubeDir', 'diskSample', 'accel', 'trace', 'rayFor', 'main']) {
  if (!shader[f]) fail2(`the shader has no ${f}()`);
}

// three.js r170's tone mapping and output transfer, from the vendored library's shader chunks.
function chunk(name) {
  const m = three.match(new RegExp(`var ${name} = ("(?:[^"\\\\]|\\\\.)*");`));
  if (!m) fail2(`three.js chunk ${name} not found in the vendored three.module.js`);
  return JSON.parse(m[1]);
}
const tone = chunk('tonemapping_pars_fragment');
const space = chunk('colorspace_pars_fragment');
const toneU = {};
const toneFns = loadGLSL([
  'uniform float toneMappingExposure;',
  glslFunction(tone, 'vec3 RRTAndODTFit('),
  glslFunction(tone, 'vec3 ACESFilmicToneMapping('),
  glslFunction(space, 'vec4 sRGBTransferOETF('),
].join('\n'), [], { U: toneU, B: {} });
if (!three.includes("const REVISION = '170';")) fail2('checks/vendor/three.module.js is not three.js r170');

// ---------------------------------------------------------------- the page's script
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
const SEED = 20261220;             // blackhole.py SEED
let randomCalls = 0;

// Stub elements, from the page's own markup.
function makeElements() {
  const els = {};
  const el = (id, init = {}) => {
    const e = {
      id, value: '', textContent: '', hidden: false, dataset: {}, attrs: {}, listeners: {}, classes: new Set(), ...init,
      addEventListener(t, f) { (this.listeners[t] ||= []).push(f); },
      setAttribute(k, v) { this.attrs[k] = String(v); },
      setPointerCapture() {},
      fire(t, ev = {}) { for (const f of this.listeners[t] || []) f(ev); },
    };
    e.classList = { add: (c) => e.classes.add(c) };
    els[id] = e;
    return e;
  };
  for (const id of ['c', 'hint', 'visits', 'nogl']) el(id);
  const menu = html.match(/<button class="menu-btn" id="menu"[^>]*aria-expanded="(\w+)"/);
  if (!menu) fail2('the menu button is not in the page markup');
  el('menu', { attrs: { 'aria-expanded': menu[1] } });
  const panel = html.match(/<form class="panel" id="panel"[^>]*>/);
  if (!panel) fail2('the panel form is not in the page markup');
  el('panel', { hidden: / hidden>$/.test(panel[0]) });
  const buttons = [...html.matchAll(/<button type="button" id="([\w-]+)" data-(\w+)="([\w.]+)" aria-pressed="(\w+)">/g)];
  if (buttons.length !== 7) fail2(`expected 7 panel buttons in the markup, found ${buttons.length}`);
  for (const [, id, attr, v, pressed] of buttons) el(id, { dataset: { [attr]: v }, attrs: { 'aria-pressed': pressed } });
  els.panel.querySelectorAll = (sel) => {
    const attr = sel.match(/^\[data-(\w+)\]$/)[1];
    return buttons.filter((b) => b[2] === attr).map((b) => els[b[1]]);
  };
  for (const [, id, v] of html.matchAll(/<input id="(\w+)" type="range"[^>]* value="([\d.]+)">/g)) el(id, { value: v });
  for (const [, id, t] of html.matchAll(/<output for="\w+" id="([\w-]+)">([^<]*)<\/output>/g)) el(id, { textContent: t });
  for (const id of ['dist', 'speed', 'glow', 'expo', 'dist-v', 'speed-v', 'glow-v', 'expo-v']) if (!els[id]) fail2(`#${id} is not in the page markup`);
  return els;
}

function buildPage() {
  const els = makeElements();
  const clock = { now: 0 };
  const media = { matches: false };
  const win = { innerWidth: DUMP_W, innerHeight: DUMP_H, devicePixelRatio: 1, matchMedia: () => media, addEventListener() {} };
  const renderer = {
    toneMapping: 0, toneMappingExposure: 1, pr: null, size: null,
    setPixelRatio(pr) { this.pr = pr; }, setSize(w, h) { this.size = [w, h]; },
  };
  const composer = { pr: null, size: null, renders: 0, setPixelRatio(pr) { this.pr = pr; }, setSize(w, h) { this.size = [w, h]; }, render() { this.renders++; } };
  class UnrealBloomPass { constructor(res, strength, radius, threshold) { Object.assign(this, { res, strength, radius, threshold }); } }
  const M = Object.create(Math);
  const rng = mulberry32(SEED);
  M.random = () => { randomCalls++; return rng(); };
  const body = `
    ${line('renderer.toneMapping = THREE.ACESFilmicToneMapping;')}
    ${line('renderer.toneMappingExposure = ')}
    ${line('const reduceMotion = ')}
    ${objectBlock('const uniforms = {')}
    ${line('const bloom = new UnrealBloomPass(')}
    ${objectBlock('const QUALITY = {')}
    ${line('const state = ')}
    ${line('const DIST_MIN = ')}
    ${line('const GAS_K_IN = ')}
    ${line('const GAS_WRAP = ')}
    ${line('let tanHalf = ')}
    ${grab('resize')}
    ${line("window.addEventListener('resize', resize);")}
    ${line('resize();')}
    ${line('const fwd = new THREE.Vector3()')}
    ${line('const WORLD_UP = ')}
    ${grab('updateCamera')}
    ${section('/* ---------- input:', '/* ---------- panel')}
    ${section('/* ---------- panel', '/* ---------- loop')}
    ${section('/* ---------- loop', '// visit counter')}
    return {
      frame, resize, uniforms, state, bloom, GAS_K_IN, GAS_WRAP, pointers,
      get tanHalf() { return tanHalf; }, get pinch() { return [pinchStart, pinchDist0]; },
    };`;
  const env = {
    THREE, Math: M, window: win, document: { getElementById: (id) => els[id] || fail2(`#${id} is not stubbed`) },
    canvas: els.c, renderer, composer, UnrealBloomPass, performance: { now: () => clock.now },
    requestAnimationFrame: () => {},
  };
  const names = Object.keys(env);
  const pg = new Function(...names, body)(...names.map((n) => env[n]));
  return Object.defineProperties(pg, Object.getOwnPropertyDescriptors({ els, clock, media, win, renderer, composer }));   // keeps the getters live
}

// ---------------------------------------------------------------- the scripted run (blackhole.py EVENTS)
const DUMP_W = 960, DUMP_H = 600;  // blackhole.py DUMP_W, DUMP_H
const DUMP_SAMPLES = 10;           // blackhole.py DUMP_SAMPLES
const EDGE_SAMPLES = 3;            // blackhole.py EDGE_SAMPLES, EDGE_TURNS, EDGE_OFFSETS
const EDGE_TURNS = [[1, 0], [0.6, 0.8], [-0.8, 0.6], [0, -1], [0.8, -0.6], [-0.6, -0.8], [-1, 0]];
const EDGE_OFFSETS = [-1.2, 0.3, 1, 2.5, 5.5];
const EVENTS = {
  3: [['key', 'ArrowLeft']], 5: [['key', 'ArrowUp']], 6: [['key', 'ArrowUp']], 8: [['key', '+']], 9: [['key', '=']],
  11: [['key', '_']], 12: [['key', 'x']], 14: [['key', '-']],
  16: [['down', 1, 400, 300]], 17: [['move', 1, 430, 280]], 18: [['move', 1, 380, 340]], 19: [['up', 1]],
  20: [['down', 1, 500, 400]], 21: [['down', 2, 700, 400]], 22: [['move', 2, 800, 420]], 23: [['move', 1, 450, 380]],
  24: [['up', 2]], 25: [['move', 1, 460, 390]], 26: [['up', 1]], 27: [['move', 3, 10, 10]],
  28: [['wheel', 240]], 29: [['wheel', -500]],
  31: [['menu']], 33: [['seg', 'disk', 'disk-off']], 36: [['seg', 'dop', 'dop-off']], 40: [['seg', 'q', 'q-fast']],
  44: [['input', 'dist', '35.5']], 46: [['input', 'speed', '2.5']], 48: [['input', 'glow', '1.35']],
  50: [['input', 'expo', '0.65']], 52: [['seg', 'q', 'q-sharp']], 56: [['seg', 'disk', 'disk-on']],
  60: [['seg', 'dop', 'dop-on']], 64: [['resize', 900, 1400]], 70: [['input', 'speed', '0']],
  74: [['input', 'speed', '4']], 80: [['still', true]], 90: [['still', false]], 96: [['seg', 'q', 'q-bal']],
  100: [['resize', 1280, 720]], 104: [['key', 'ArrowDown'], ['key', 'ArrowDown']], 110: [['input', 'dist', '6']],
  112: [['key', '-']], 120: [['input', 'dist', '60']], 122: [['key', '+']], 126: [['down', 5, 100, 100]],
  127: [['cancel', 5]], 130: [['menu']],
};
const dumpNow = (n) => n * (1000 / 30) + 200 * Math.floor(n / 37);
const sampleUv = (n, s) => [(n * 0.6180339887498949 + s * 0.3819660112501051) % 1, (n * 0.7548776662466927 + s * 0.5698402909980532) % 1];
// blackhole.py edge_uv: a pixel on the hole's edge for this frame's camera.
function edgeUv(n, s) {
  const [cx, cy, cz] = U.uCamPos;
  const d = Math.sqrt(cx * cx + cy * cy + cz * cz);
  const k = n * EDGE_SAMPLES + s;
  const b = 1 / Math.sqrt(4 / 27 + 1 / (d * d * d)) + EDGE_OFFSETS[k % EDGE_OFFSETS.length] * d * 2 * U.uTanHalf / U.uRes[1];
  const r = b / Math.sqrt(d * d - b * b) / U.uTanHalf;
  const [tx, ty] = EDGE_TURNS[k % EDGE_TURNS.length];
  return [0.5 + 0.5 * r * tx / U.uAspect, 0.5 + 0.5 * r * ty];
}

function fire(pg, ev) {
  const [kind, a, b, c] = ev;
  const canvas = pg.els.c;
  if (kind === 'key') canvas.fire('keydown', { key: a, preventDefault() {} });
  else if (kind === 'down') canvas.fire('pointerdown', { pointerId: a, clientX: b, clientY: c });
  else if (kind === 'move') canvas.fire('pointermove', { pointerId: a, clientX: b, clientY: c });
  else if (kind === 'up') canvas.fire('pointerup', { pointerId: a });
  else if (kind === 'cancel') canvas.fire('pointercancel', { pointerId: a });
  else if (kind === 'wheel') canvas.fire('wheel', { deltaY: a, preventDefault() {} });
  else if (kind === 'menu') pg.els.menu.fire('click');
  else if (kind === 'seg') pg.els[b].fire('click');
  else if (kind === 'input') { pg.els[a].value = b; pg.els[a].fire('input'); }
  else if (kind === 'resize') { pg.win.innerWidth = a; pg.win.innerHeight = b; pg.resize(); }
  else if (kind === 'still') pg.media.matches = a;
  else fail2(`unknown event ${kind}`);
}

const vec = (v) => [v.x, v.y, v.z];
function header() {
  const pg = buildPage();
  const H = (k) => HEADER_INPUTS[k];
  const disk = H('disk').map(([pc, v, t, dop]) => { U.uTime = t; U.uDoppler = dop; return shader.diskSample(pc, v); });
  const aces = [];
  for (const e of H('exposures')) for (const c of H('colours')) { toneU.toneMappingExposure = e; aces.push(toneFns.ACESFilmicToneMapping(c)); }
  return {
    GAS_K_IN: pg.GAS_K_IN, GAS_WRAP: pg.GAS_WRAP, random: randomCalls,
    hash13: H('points').map((p) => shader.hash13(p)), vnoise: H('points').map((p) => shader.vnoise(p)),
    fbm: H('points').map((p) => shader.fbm(p)), planck: H('temps').map((t) => shader.planckRGB(t)),
    cubeDir: H('points').map((p) => shader.cubeDir(p)), accel: H('accel').map(([x, y, z, h2]) => shader.accel([x, y, z], h2)),
    disk, aces, oetf: H('oetf').map((v) => toneFns.sRGBTransferOETF([v, v, v, 1])[0]),
  };
}
// blackhole.py H_POINTS, H_TEMPS, H_ACCEL, H_DISK, H_COLOURS, H_EXPOSURES, H_OETF
const HEADER_INPUTS = {
  points: [[0.3, -1.7, 2.2], [12.5, 3.25, -7.75], [-40.1, 0.0, 19.9], [101.37, -55.2, 3.3], [1.0, 2.0, 3.0], [-0.001, 0.0, 0.001]],
  temps: [1500.0, 3000.0, 5800.0, 14000.0, 30000.0, 90000.0],
  accel: [[5.0, 0.3, -2.0, 7.5], [1.2, -0.4, 0.9, 2.0], [30.0, 1.0, -20.0, 400.0]],
  disk: [[[5.0, 0.0, 2.0], [0.3, -1.0, 0.2], 12.5, 1.0], [[-9.5, 0.0, 6.1], [-0.5, 0.8, 0.1], 3.0, 0.0],
    [[3.2, 0.0, -0.4], [0.0, 1.0, 0.0], 1000.25, 1.0], [[13.9, 0.0, 0.5], [1.0, -0.2, 0.3], 77.0, 1.0],
    [[2.0, 0.0, 1.0], [0.0, 1.0, 0.0], 0.0, 1.0]],
  colours: [[0.0, 0.0, 0.0], [0.01, 0.02, 0.03], [0.5, 0.4, 0.3], [1.0, 1.0, 1.0], [3.5, 1.2, 0.4], [20.0, 30.0, 50.0]],
  exposures: [1.1, 0.65],
  oetf: [0.0, 0.001, 0.0031308, 0.0031309, 0.18, 0.5, 1.0],
};

function run(frames) {
  const pg = buildPage();
  const out = [];
  for (let n = 1; n <= frames; n++) {
    const now = dumpNow(n);
    pg.clock.now = now - 4;
    for (const ev of EVENTS[n] || []) fire(pg, ev);
    if (CONTROL && n === 1) pg.state.speed += 1e-6;
    pg.clock.now = now;
    pg.frame(now);
    const u = pg.uniforms;
    for (const k of Object.keys(u)) U[k] = u[k].value && u[k].value.isVector3 ? vec(u[k].value)
      : u[k].value && u[k].value.isVector2 ? [u[k].value.x, u[k].value.y] : u[k].value;
    const px = [];
    for (let s = 0; s < DUMP_SAMPLES + EDGE_SAMPLES; s++) {
      const [x, y] = s < DUMP_SAMPLES ? sampleUv(n, s) : edgeUv(n, s - DUMP_SAMPLES);
      U.vUv = [x, y];
      skyLog = [];
      shader.main();
      px.push([x, y, U.gl_FragColor[0], U.gl_FragColor[1], U.gl_FragColor[2], skyLog]);
    }
    const st = pg.state, els = pg.els;
    const uo = {};
    for (const k of Object.keys(u)) if (k !== 'uSky') uo[k] = U[k];
    out.push({
      n, now,
      state: [st.az, st.el, st.dist, st.speed, st.quality, st.gasTime, st.lastInput],
      u: uo, tanHalf: pg.tanHalf, bloom: [pg.bloom.strength, pg.bloom.radius, pg.bloom.threshold],
      exposure: pg.renderer.toneMappingExposure,
      renderer: [pg.renderer.pr, ...pg.renderer.size], composer: [pg.composer.pr, ...pg.composer.size],
      hint: els.hint.classes.has('gone'),
      values: { dist: els.dist.value, speed: els.speed.value, glow: els.glow.value, expo: els.expo.value },
      outputs: { 'dist-v': els['dist-v'].textContent, 'speed-v': els['speed-v'].textContent, 'glow-v': els['glow-v'].textContent, 'expo-v': els['expo-v'].textContent },
      panelHidden: els.panel.hidden, menuExpanded: els.menu.attrs['aria-expanded'],
      pressed: Object.fromEntries(['disk-on', 'disk-off', 'dop-on', 'dop-off', 'q-fast', 'q-bal', 'q-sharp'].map((id) => [id, els[id].attrs['aria-pressed']])),
      pointers: [...pg.pointers.entries()].map(([k, v]) => [k, v.x, v.y]), pinch: pg.pinch,
      px,
    });
    if (pg.composer.renders !== n) fail2(`frame ${n}: the page's frame() did not call composer.render() once`);
  }
  return out;
}

// ---------------------------------------------------------------- compare
function python(args) {
  let text;
  try {
    text = execFileSync('python3', ['-B', resolve(repo, 'blackhole.py'), ...args], { encoding: 'utf8', maxBuffer: 1 << 28 });
  } catch (err) {
    fail2(`blackhole.py ${args.join(' ')} failed: ${err.message}`);
  }
  return text.trim().split('\n').map((l) => JSON.parse(l));
}

function compare(name, js, py) {
  const s = { values: 0, bad: 0, maxAbs: 0, maxRel: 0, worst: '', first: '' };
  const walk = (x, y, path) => {
    if (typeof x === 'number' && typeof y === 'number') {
      s.values++;
      const d = Math.abs(x - y);
      const rel = d === 0 ? 0 : d / Math.max(Math.abs(x), Math.abs(y));
      if (d > s.maxAbs) { s.maxAbs = d; s.worst = path; }
      if (rel > s.maxRel) s.maxRel = rel;
      // NaN on one side only must count: NaN > TOL is false, so test for 'not within' instead.
      const within = (Number.isNaN(x) && Number.isNaN(y)) || d <= TOL || rel <= TOL;
      if (!within && !s.bad++) s.first = `${path}: js ${x} python ${y}`;
    } else if (Array.isArray(x) && Array.isArray(y) && x.length === y.length) {
      x.forEach((v, i) => walk(v, y[i], `${path}[${i}]`));
    } else if (x && y && typeof x === 'object' && typeof y === 'object' && !Array.isArray(x) && !Array.isArray(y)) {
      const keys = new Set([...Object.keys(x), ...Object.keys(y)]);
      for (const k of keys) walk(x[k], y[k], `${path}.${k}`);
    } else {
      s.values++;
      if (x !== y && !s.bad++) s.first = `${path}: js ${JSON.stringify(x)} python ${JSON.stringify(y)}`;
    }
  };
  if (js.length !== py.length) {
    s.bad++;
    s.first = `line count: js ${js.length} python ${py.length}`;
  } else {
    js.forEach((row, i) => walk(row, py[i], `line ${i + 1}`));
  }
  console.log(`${s.bad ? 'FAIL' : 'PASS'}  ${name}: ${js.length} lines, ${s.values} values, ${s.bad} beyond ${TOL}, ` +
    `max abs diff ${s.maxAbs.toExponential(3)}${s.worst ? ` (${s.worst})` : ''}, max rel diff ${s.maxRel.toExponential(3)}`);
  if (s.bad) console.log(`      first difference: ${s.first}`);
  return s.bad === 0;
}

console.log(`page: ${page}`);
if (CONTROL) console.log("control run: the page's gas speed is nudged by 1e-6 at frame 1, the comparison must fail");
const py = python(['--dump', String(FRAMES)]);
const ok1 = compare('shader functions (hash13, vnoise, fbm, planckRGB, cubeDir, accel, diskSample) and r170 ACES + sRGB', [header()], [py[0]]);
const js = run(FRAMES);
const ok2 = compare(`--dump ${FRAMES}: resize, updateCamera, input, panel, frame() and the shader's main() on ${DUMP_SAMPLES + EDGE_SAMPLES} pixels a frame`, js, py.slice(1));
const traced = js.reduce((a, f) => a + f.px.length, 0);
// main() reads the sky once itself; more reads come from the sub-pixel rays that got away.
const edge = js.reduce((a, f) => a + f.px.filter((p) => p[5].length > 1).length, 0);
if (!edge) fail2('no sampled pixel reached the shadow edge antialiasing in main()');
console.log(`      ${FRAMES} frames, ${traced} pixels traced through main(), ${edge} of them antialiased on the shadow edge, ${randomCalls} Math.random calls by the page`);
process.exit(ok1 && ok2 ? 0 : 1);
