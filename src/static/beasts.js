// How a creature looks: a dinosaur from its genes (the owner, 2026-11-30: "mostly actually dinosaurs has the best kind of
// general shape ... sea dinosaurs, land dinosaurs, predator herbivores, and dinosaurs with armor"; "make each gene control
// what would make this specific dinosaur"; docs/superpowers/specs/2026-11-30-dinosaur-bodies-design.md). One smooth skin
// over a skeleton the genes shape, with horns, teeth, plates and a shell; the meat gut makes a two-legged hunter, the
// grass gut a long-necked grazer, the gills a sea reptile, and every other gene its own dinosaur's mark, smoothly.
// A body is one geometry with its colours on its corners (and one see-through part: wings of skin), about 2 long,
// standing on y = 0; bodies of the same rounded genes share it.
import * as THREE from "three";
import { mergeGeometries } from "/static/BufferGeometryUtils.js";

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const share = (v, low, high) => clamp01((v - low) / (high - low));
const CELLS = 260000;  // the skin's fineness: cells in its box (a body builds in well under a second)
const PLANET_CELLS = 50000;  // the planet's bodies, one per species, many drawn at once: a coarser skin
// the genes a species' typical body averages over its living members
const TYPICAL = ["lungs", "meat_gut", "grass_gut", "gills", "armour", "kin", "fear_of_death", "strike", "calls", "hearing", "learns_from_others",
  "speed", "stamina", "reserve", "learning_speed", "stealth", "vision_width", "vision_reach", "eye_pixels", "love_of_babies", "mutations",
  "mutation_size", "healing"];
function typical(members) {  // a species' typical member: the mean of each gene; its brain as total neurons and layers
  const mean = (f) => members.reduce((a, c) => a + (f(c) ?? 0), 0) / members.length;
  const t = Object.fromEntries(TYPICAL.map((k) => [k, mean((c) => c[k])]));
  t.neurons = mean((c) => (c.brain ? c.brain.reduce((a, b) => a + b, 0) : c.neurons));
  t.layers = mean((c) => (c.brain ? c.brain.length : c.layers ?? 1));
  return t;
}

function genesOf(c) {  // the world's genes (or a species' typical member's) as the body's 0..1 shares, in tenths
  const step = (v) => Math.round(clamp01(v) * 10) / 10;
  const neurons = c.brain ? c.brain.reduce((a, b) => a + b, 0) : (c.neurons ?? 32);
  return {
    size: 1,  // the body is scaled by its size where it is placed
    lungs: step(c.lungs ?? 0.5), meat: step(c.meat_gut ?? 0), grass: step(c.grass_gut ?? 1), gills: step(c.gills ?? 0),
    armour: step(c.armour ?? 0), kin: step(c.kin ?? 0), fear: step(share(c.fear_of_death ?? 0.1, 0.1, 30)), strike: step(c.strike ?? 0),
    layers: step(((c.layers ?? (c.brain ? c.brain.length : 1)) - 1) / 2), calls: step((c.calls ?? 0) / 10), hearing: step((c.hearing ?? 1) / 4),
    neurons: step(share(neurons, 8, 192)), learns: step(c.learns_from_others ?? 0), speed: step(c.speed ?? 0), stamina: step(c.stamina ?? 0),
    reserve: step(c.reserve ?? 0), learning: step(c.learning_speed ? (Math.log10(c.learning_speed) + 5) / 3 : 0), stealth: step(c.stealth ?? 0),
    width: step(share(c.vision_width ?? 75, 30, 120)), reach: step(share(c.vision_reach ?? 5, 1, 30)), pixels: step(share(c.eye_pixels ?? 4, 1, 16)),
    love: step(share(c.love_of_babies ?? 9, 0.1, 30)), mutations: step(share(c.mutations ?? 1, 1, 13)), msize: step(share(c.mutation_size ?? 0.02, 0.01, 0.2)),
    healing: step(c.healing ?? 0),
  };
}
const keyOf = (g) => Object.values(g).join(",");

const mix = (a, b, t) => a + (b - a) * t;
const v3 = (x, y, z) => new THREE.Vector3(x, y, z);
const UP = v3(0, 1, 0);

// ---------- smooth flesh: tapered capsules joined smoothly, meshed and softened
function smin(a, b, k) { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; }
function flesh(caps, cells) {
  const lo = v3(Infinity, Infinity, Infinity), hi = v3(-Infinity, -Infinity, -Infinity);
  for (const c of caps) { const r = Math.max(c.r1, c.r2) + 0.3; lo.min(c.a.clone().subScalar(r)).min(c.b.clone().subScalar(r)); hi.max(c.a.clone().addScalar(r)).max(c.b.clone().addScalar(r)); }
  const step = Math.max(0.035, Math.cbrt((hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z) / cells));
  const C = caps.map((c) => ({ ax: c.a.x, ay: c.a.y, az: c.a.z, bx: c.b.x - c.a.x, by: c.b.y - c.a.y, bz: c.b.z - c.a.z, l2: c.a.distanceToSquared(c.b) || 1e-6,
    r1: c.r1, r2: c.r2, k: c.k, cx: (c.a.x + c.b.x) / 2, cy: (c.a.y + c.b.y) / 2, cz: (c.a.z + c.b.z) / 2, reach: c.a.distanceTo(c.b) / 2 + Math.max(c.r1, c.r2) + c.k + step * 2 }));
  const nx = Math.ceil((hi.x - lo.x) / step) + 1, ny = Math.ceil((hi.y - lo.y) / step) + 1, nz = Math.ceil((hi.z - lo.z) / step) + 1;
  const F = new Float32Array(nx * ny * nz), id = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = lo.x + i * step, y = lo.y + j * step, z = lo.z + k * step;
    let d = 1e9;
    for (const c of C) {
      const dx = x - c.cx, dy = y - c.cy, dz = z - c.cz;
      if (dx * dx + dy * dy + dz * dz > c.reach * c.reach) continue;
      const px = x - c.ax, py = y - c.ay, pz = z - c.az, u = Math.max(0, Math.min(1, (px * c.bx + py * c.by + pz * c.bz) / c.l2));
      d = smin(d, Math.hypot(px - c.bx * u, py - c.by * u, pz - c.bz * u) - mix(c.r1, c.r2, u), c.k);
    }
    F[id(i, j, k)] = d;
  }
  const vert = new Int32Array(nx * ny * nz).fill(-1), pos = [];
  const CO = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
  const ED = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const v = CO.map(([a, b, c]) => F[id(i + a, j + b, k + c)]);
    if (v.every((x) => x > 0) || v.every((x) => x <= 0)) continue;
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (const [a, b] of ED) { if ((v[a] > 0) === (v[b] > 0)) continue; const t = v[a] / (v[a] - v[b]); sx += CO[a][0] + t * (CO[b][0] - CO[a][0]); sy += CO[a][1] + t * (CO[b][1] - CO[a][1]); sz += CO[a][2] + t * (CO[b][2] - CO[a][2]); n++; }
    vert[id(i, j, k)] = pos.length / 3; pos.push(lo.x + (i + sx / n) * step, lo.y + (j + sy / n) * step, lo.z + (k + sz / n) * step);
  }
  const index = [], quad = (a, b, c, d, f) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; if (f) index.push(a, c, b, a, d, c); else index.push(a, b, c, a, c, d); };
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const s = F[id(i, j, k)] > 0;
    if (s !== (F[id(i + 1, j, k)] > 0)) quad(vert[id(i, j - 1, k - 1)], vert[id(i, j, k - 1)], vert[id(i, j, k)], vert[id(i, j - 1, k)], s);
    if (s !== (F[id(i, j + 1, k)] > 0)) quad(vert[id(i - 1, j, k - 1)], vert[id(i - 1, j, k)], vert[id(i, j, k)], vert[id(i, j, k - 1)], s);
    if (s !== (F[id(i, j, k + 1)] > 0)) quad(vert[id(i - 1, j - 1, k)], vert[id(i, j - 1, k)], vert[id(i, j, k)], vert[id(i - 1, j, k)], s);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); geo.setIndex(index);
  const P = geo.attributes.position, near = Array.from({ length: P.count }, () => []);  // softened: each corner toward its neighbours, twice
  for (let i = 0; i < index.length; i += 3) { const [a, b, c] = [index[i], index[i + 1], index[i + 2]]; near[a].push(b, c); near[b].push(a, c); near[c].push(a, b); }
  for (let r = 0; r < 2; r++) {
    const next = new Float32Array(P.array);
    for (let i = 0; i < P.count; i++) { const m = near[i].length; if (!m) continue; let x = 0, y = 0, z = 0; for (const j of near[i]) { x += P.getX(j); y += P.getY(j); z += P.getZ(j); } next[i * 3] = mix(P.getX(i), x / m, 0.5); next[i * 3 + 1] = mix(P.getY(i), y / m, 0.5); next[i * 3 + 2] = mix(P.getZ(i), z / m, 0.5); }
    P.array.set(next);
  }
  geo.computeVertexNormals();
  return geo;
}

function grow(g, cells) {
  const root = new THREE.Group(), group = new THREE.Group(); root.add(group);
  const caps = [];
  const cap = (a, b, r1, r2, k = 0.3) => { if (Math.max(r1, r2) > 0.015) caps.push({ a, b, r1, r2, k }); };
  const chain = (pts, rs, k = 0.25) => { for (let i = 0; i < pts.length - 1; i++) cap(pts[i], pts[i + 1], rs[i], rs[i + 1], k); };
  const lop = (z) => (z > 0 ? 1 + 1.0 * g.msize : 1 - 0.4 * g.msize);
  const sea = g.gills, biped = Math.min(1, g.lungs + 0.85 * g.meat * (1 - g.grass)) * (1 - sea);  // a hunter rises onto two legs, as theropods
  const dec = (v) => Math.max(0, (v - 0.1) / 0.9);  // a decoration starts above 0.1: small values leave the back smooth

  // colours: grazers olive and moss, hunters ochre and rust, sea reptiles slate blue; a pale belly; stripes by stealth
  // and hunting; Avatar's glowing markings by love
  const hue = mix(mix(0.22, 0.06, g.meat), 0.56, sea);
  const skinC = new THREE.Color().setHSL(hue, mix(0.45, 0.3, g.stealth), mix(0.4, 0.3, g.stealth));
  const glowC = new THREE.Color().setHSL(0.52 + 0.3 * g.love, 1, 0.6);
  const mat = (color, extra = {}) => new THREE.MeshPhysicalMaterial({ color, roughness: 0.55, clearcoat: 0.25, ...extra });
  const hornM = mat(0xd8cba8, { roughness: 0.4, clearcoat: 0.5 }), plateM = mat(skinC.clone().lerp(new THREE.Color(0xb0602a), 0.4).multiplyScalar(0.8), { clearcoat: 0.5 });
  const shellM = mat(skinC.clone().multiplyScalar(0.55), { roughness: 0.35, clearcoat: 0.8 }), toothM = mat(0xf3eedc, { roughness: 0.3 });
  const glowM = new THREE.MeshStandardMaterial({ color: glowC, emissive: glowC, emissiveIntensity: 1.3 });
  const featherM = mat(new THREE.Color().setHSL((hue + 0.55) % 1, 0.6, 0.5), { side: THREE.DoubleSide });
  const skinM = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.6, clearcoat: 0.2 });
  const add = (geo, m, at, q = null, s = null) => { const o = new THREE.Mesh(geo, m); o.position.copy(at); if (q) o.quaternion.copy(q); if (s) o.scale.copy(s); group.add(o); return o; };
  const spike = (from, dir, len, r, m = hornM, bend = 0.25) => {  // a horn, a spike, a tooth, a claw: curved and tapering
    if (len < 0.03) return;
    const d = dir.clone().normalize(), side = Math.abs(d.y) > 0.95 ? v3(0, 0, 1) : d.clone().cross(UP).normalize(), bendTo = d.clone().cross(side).normalize();
    const pts = [0, 0.33, 0.66, 1].map((t) => from.clone().addScaledVector(d, len * t).addScaledVector(bendTo, -bend * len * t * t));
    const curve = new THREE.CatmullRomCurve3(pts), geo = new THREE.TubeGeometry(curve, 8, 1, 6), p = geo.attributes.position;
    for (let i = 0; i <= 8; i++) { const c = curve.getPoint(i / 8), s = r * (1 - (i / 8) * 0.96); for (let j = 0; j <= 6; j++) { const n = i * 7 + j; p.setXYZ(n, c.x + (p.getX(n) - c.x) * s, c.y + (p.getY(n) - c.y) * s, c.z + (p.getZ(n) - c.z) * s); } }
    geo.computeVertexNormals(); add(geo, m, v3(0, 0, 0));
  };
  const plate = (at, h, w, m) => { if (h > 0.04) add(new THREE.SphereGeometry(1, 10, 8), m, at.clone().add(v3(0, h * 0.45, 0)), null, v3(w, h * 0.55, 0.07)); };

  // ---- the skeleton: hips, back, shoulders. Bulk (reserve), length (stamina), standing on two (lungs), floating (gills)
  const bulk = (0.45 + 0.9 * g.reserve) * (1 - 0.2 * g.speed) * (1 - 0.25 * g.meat * (1 - g.reserve));
  const torso = (1.4 + 2.0 * g.stamina) * (1 + 0.3 * g.reserve) * (1 + 0.7 * sea);
  const hindLen = Math.min((1.1 + 2.1 * g.speed + 0.8 * g.meat) * (1 + 0.35 * biped), 1.0 + 3.4 * bulk) * (1 - sea) * (1 - 0.35 * g.stealth);  // legs in proportion to the body
  const frontLen = hindLen * mix(1, 0.4, biped) * (1 + 0.35 * g.grass * (1 - biped));  // a sauropod's front legs tall; a biped's short arms
  const hipY = mix(hindLen * 0.92 + bulk * 0.25, 2.4, sea) + 0.05;
  const shoulderY = mix(mix(frontLen * 0.92 + bulk * 0.3, hipY - 0.05, biped), hipY, sea);
  const hip = v3(0, hipY, 0), shoulder = v3(torso, shoulderY + 0.15 * biped, 0), mid = hip.clone().lerp(shoulder, 0.5).add(v3(0, 0.15 * bulk, 0));
  const belly = mix(1.15, 0.9, g.meat) * mix(1, 0.85, sea);
  chain([hip.clone().add(v3(-0.25, 0, 0)), hip, mid, shoulder], [bulk * 0.75, bulk * 0.95, bulk * 1.05 * belly, bulk * 0.9], 0.5);
  if (sea > 0.02) cap(mid.clone().add(v3(0, -bulk * 0.15, 0)), mid.clone().add(v3(0, -bulk * 0.15, 0)), bulk * 1.05 * sea, 0, 0.5);  // a rounded sea body

  // ---- the neck (grass: long like a sauropod's), the head (meat: a beaked grazer's → a huge toothed hunter's)
  const neckLen = (0.5 + 4.6 * g.grass) * (1 - 0.35 * g.meat);
  const neckUp = mix(mix(0.35, 1.0, g.grass), mix(0.25, 0.75, g.grass), sea) * (1 - 0.4 * g.meat * (1 - g.grass));
  const neckDir = v3(Math.cos(neckUp), Math.sin(neckUp), 0);
  const n1 = shoulder.clone().addScaledVector(neckDir, neckLen * 0.5).add(v3(0, 0.1 * neckLen * g.grass, 0)), n2 = shoulder.clone().addScaledVector(neckDir, neckLen);
  chain([shoulder, n1, n2], [bulk * 0.62, bulk * mix(0.38, 0.5, g.meat), bulk * mix(0.25, 0.48, g.meat)], 0.35);
  const skull = (0.6 + 0.95 * bulk) * (0.45 + 1.25 * g.meat) / 1.1 * (0.8 + 0.3 * g.reserve) * (1 - 0.3 * g.grass) * (1 + 0.5 * dec(g.layers) + 0.4 * dec(g.calls)) * (1 + 0.6 * sea);
  const headH = skull * mix(0.42, 0.55, g.meat) * (1 - 0.35 * sea) * (0.55 + 0.9 * bulk);
  const headDown = mix(0.35, -0.1, g.meat) * (1 - 0.6 * g.grass);
  const hd = v3(Math.cos(-headDown), Math.sin(-headDown), 0);
  const cranium = n2.clone().add(v3(0.1, 0.05, 0)), snoutTip = cranium.clone().addScaledVector(hd, skull);
  cap(cranium, snoutTip, headH, headH * mix(0.55, 0.45, g.meat), 0.15);
  const open = 0.08 + 0.35 * g.meat, jawLen = skull * 0.92;
  const hinge = cranium.clone().add(v3(-headH * 0.15, -headH * 0.55, 0)), chin = hinge.clone().add(v3(Math.cos(-headDown - open) * jawLen, Math.sin(-headDown - open) * jawLen, 0));
  cap(hinge, chin, headH * 0.55, headH * 0.3, 0.06);  // the lower jaw
  if (g.meat > 0.05) {  // teeth along both jaws, a dark mouth
    add(new THREE.SphereGeometry(1, 10, 6), mat(0x4a1014), hinge.clone().lerp(snoutTip, 0.5).add(v3(0, -headH * 0.2 - 0.12 * open, 0)), null, v3(skull * 0.42, headH * 0.25 + 0.1 * open, headH * 0.55));
    const nT = Math.round(5 + 9 * g.meat), tl = (0.06 + 0.26 * g.meat) * skull * (1 - 0.3 * sea);
    for (let k = 0; k < nT; k++) for (const s of [-1, 1]) {
      const t = 0.15 + (0.8 * (k + 0.5)) / nT, z = s * headH * mix(0.75, 0.45, t);
      spike(cranium.clone().lerp(snoutTip, t).add(v3(0, -headH * 0.62, z)), v3(-0.15, -1, 0), tl * (k % 3 === 1 ? 1.35 : 1), tl * 0.2, toothM, -0.3);  // curved back, like a theropod's
      spike(hinge.clone().lerp(chin, t).add(v3(0, headH * 0.22, z)), v3(-0.15, 1, 0).applyAxisAngle(v3(0, 0, 1), -open), tl * 0.85, tl * 0.2, toothM, 0.3);
    }
  }
  if (g.meat < 0.95) add(new THREE.SphereGeometry(1, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2), hornM, snoutTip.clone().add(v3(-headH * 0.1, -headH * 0.15, 0)),  // a grazer's beak
    new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, -Math.PI / 2 - headDown)), v3(headH * 0.7, headH * 0.65, headH * 0.65).multiplyScalar(1 - g.meat));
  // eyes: on the sides (a grazer, watching all round) → facing forward (a hunter); their size (reach)
  const eyeR = headH * (0.18 + 0.35 * g.reach);
  for (const s of [-1, 1]) {
    const e = cranium.clone().addScaledVector(hd, skull * 0.18).add(v3(0, headH * 0.4, s * headH * mix(0.85, 0.55, g.width)));
    add(new THREE.SphereGeometry(eyeR, 14, 10), mat(0x111111, { roughness: 0.05, clearcoat: 1 }), e);
    add(new THREE.SphereGeometry(eyeR * 0.45, 10, 8), glowM, e.clone().add(v3(eyeR * 0.6 * (0.4 + g.width), eyeR * 0.15, s * eyeR * 0.6 * (1 - g.width))));
  }
  // a dome (neurons), a crest (hearing), horns (layers), a frill (calls)
  if (g.neurons > 0.02) cap(cranium.clone().add(v3(-headH * 0.1, headH * 0.55, 0)), cranium.clone().add(v3(-headH * 0.1, headH * 0.55, 0)), headH * (0.25 + 1.1 * g.neurons), 0, 0.2);
  if (g.hearing > 0.02) { const L = 3.2 * g.hearing * skull; chain([cranium.clone().add(v3(0, headH * 0.6, 0)), cranium.clone().add(v3(-L * 0.5, headH * 0.6 + L * 0.35, 0)), cranium.clone().add(v3(-L, headH * 0.6 + L * 0.45, 0))], [headH * 0.3, headH * 0.28, headH * 0.15], 0.15); }
  if (g.layers > 0.02) {
    for (const s of [-1, 1]) spike(cranium.clone().add(v3(headH * 0.1, headH * 0.75, s * headH * 0.4)), v3(0.8, 0.9, s * 0.25), 2.4 * g.layers * headH, headH * 0.2, hornM, 0.35);
    spike(snoutTip.clone().add(v3(-skull * 0.25, headH * 0.4, 0)), v3(0.5, 1, 0), 1.2 * g.layers * headH, headH * 0.18, hornM, 0.2);
  }
  if (g.calls > 0.02) {
    const R = headH * (0.5 + 2.0 * g.calls), at = cranium.clone().add(v3(-headH * 0.95, headH * 0.55, 0));
    add(new THREE.CircleGeometry(R, 24, -Math.PI * 0.55, Math.PI * 1.1), mat(skinC.clone().lerp(new THREE.Color(0xc8603a), 0.5), { side: THREE.DoubleSide }), at,
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, Math.PI / 2, 1.0)));
    for (let k = 0; k < 9; k++) { const a = -Math.PI * 0.5 + (k * Math.PI) / 8; spike(at.clone().add(v3(-Math.sin(0.5) * R * Math.cos(a) * 0.5, Math.cos(a) * R * 0.95, Math.sin(a) * R)), v3(-0.3, Math.cos(a), Math.sin(a)), R * 0.25 * (0.3 + g.fear), R * 0.06, hornM, 0.1); }
  }

  // ---- the tail (learning: long), a fluke at sea, a club (strike), spikes (fear)
  const tailLen = (1.4 + 5.5 * g.learning) * (1 + 0.3 * biped) * (1 + 0.3 * g.meat);
  const tailUp = 0.15 * biped - 0.15 * (1 - biped) * (1 - sea);
  const t1 = hip.clone().add(v3(-tailLen * 0.35, tailUp * tailLen * 0.3, 0)), t2 = hip.clone().add(v3(-tailLen * 0.7, tailUp * tailLen * 0.5 - 0.1, 0)), t3 = hip.clone().add(v3(-tailLen, tailUp * tailLen * 0.55 - 0.2 * (1 - biped), 0));
  chain([hip.clone().add(v3(-0.25, 0, 0)), t1, t2, t3], [bulk * 0.75, bulk * 0.45, bulk * 0.22, 0.04 + 0.05 * g.reserve], 0.3);
  if (sea > 0.02) for (const s of [-1, 1]) {  // a vertical fluke, like an ichthyosaur's
    const f = new THREE.Shape(); f.moveTo(0, 0); f.quadraticCurveTo(-0.5, s * 0.9, -1.2, s * 1.4); f.quadraticCurveTo(-0.6, s * 0.4, 0, 0);
    add(new THREE.ShapeGeometry(f), mat(skinC.clone().multiplyScalar(0.8), { side: THREE.DoubleSide }), t3, null, v3(1.6 * sea * bulk, 1.6 * sea * bulk, 1));
  }
  if (g.strike > 0.02) { const r = bulk * (0.15 + 0.6 * g.strike); cap(t3.clone().add(v3(-r * 0.4, 0, 0)), t3.clone().add(v3(-r * 0.4, 0, 0)), r, 0, 0.12);
    for (const s of [-1, 1]) cap(t3.clone().add(v3(-r * 0.4, 0, s * r * 0.6)), t3.clone().add(v3(-r * 0.4, 0, s * r * 0.6)), r * 0.7, 0, 0.12); }
  if (g.fear > 0.02) for (let k = 0; k < 4; k++) { const at = t2.clone().lerp(t3, 0.4 + 0.15 * k); for (const s of [-1, 1]) spike(at.clone().add(v3(0, bulk * 0.12, s * bulk * 0.1)), v3(-0.5, 0.8, s * 0.8), (0.4 + 1.6 * g.fear) * bulk, 0.06 + 0.1 * g.fear * bulk, hornM, 0.2); }

  // ---- legs: hind (heavy pillars → long running legs, speed), front (legs → short arms, lungs), flippers at sea,
  // claws (strike, meat), wings of skin (learns)
  const leg = (root0, L, s, front) => {
    if (L < 0.05) return;
    const run = g.speed, thick = Math.max(0.1, bulk * (0.32 + 0.1 * g.reserve) * (front ? mix(1, 0.55, biped) : 1));
    const hipJ = root0.clone().add(v3(0, -bulk * 0.25, s * bulk * 0.6));
    if (front && biped > 0.5) {  // arms: small, reaching forward
      const el = hipJ.clone().add(v3(L * 0.35, -L * 0.45, s * L * 0.1)), hand = el.clone().add(v3(L * 0.45, -L * 0.1, 0));
      chain([hipJ, el, hand], [thick, thick * 0.7, thick * 0.5], 0.15);
      for (const c of [-1, 1]) spike(hand, v3(0.6, -0.6, c * 0.3), (0.15 + 0.5 * g.strike) * L * 0.4, 0.03 + 0.03 * g.strike, hornM, 0.5);
      return;
    }
    const knee = hipJ.clone().add(v3(front ? -L * 0.05 : L * mix(0.05, 0.25, run), -L * 0.45, s * L * 0.08));
    const ankle = v3(knee.x - L * mix(0.02, 0.22, run) * (front ? -0.3 : 1), L * mix(0.1, 0.3, run), knee.z);
    const foot = v3(ankle.x + L * 0.15, 0.04, ankle.z);
    chain([hipJ, knee, ankle, foot], [thick, Math.max(0.08, thick * mix(0.85, 0.6, run)), Math.max(0.07, thick * mix(0.8, 0.4, run)), Math.max(0.06, thick * mix(0.8, 0.35, run))], 0.18);
    const claw = (0.08 + 0.35 * g.meat + 0.3 * g.strike) * L * 0.4;
    for (const c of [-1, 0, 1]) spike(foot.clone().add(v3(thick * 0.3, 0.03, c * thick * 0.35)), v3(1, -0.5, c * 0.4), claw, 0.04 + 0.04 * g.reserve, hornM, 0.45);
    if (!front) spike(ankle.clone().lerp(foot, 0.6).add(v3(0, 0.05, -s * thick * 0.4)), v3(0.4, 1, 0), 0.7 * g.meat * g.speed * L * 0.45, 0.06, hornM, 0.7);  // a raptor's sickle claw
    if (front && g.learns > 0.02) {  // a wing of skin from the long arm to the body
      const wing = new THREE.BufferGeometry().setFromPoints([hipJ, knee.clone().add(v3(0, L * 2.2 * g.learns, s * L * 2.5 * g.learns)), hip.clone().add(v3(0, 0.2, s * bulk * 0.6)),
        knee.clone().add(v3(0, L * 2.2 * g.learns, s * L * 2.5 * g.learns)), mid.clone().add(v3(0, 0.1, s * bulk * 0.7)), hip.clone().add(v3(0, 0.2, s * bulk * 0.6))]);
      wing.computeVertexNormals(); add(wing, mat(skinC.clone().lerp(glowC, 0.25), { side: THREE.DoubleSide, transparent: true, opacity: 0.85 }), v3(0, 0, 0));
      chain([knee, knee.clone().add(v3(0, L * 2.2 * g.learns, s * L * 2.5 * g.learns))], [thick * 0.5, thick * 0.25], 0.1);
    }
  };
  for (const s of [-1, 1]) {
    leg(hip, hindLen * lop(s), s, false);
    leg(shoulder, frontLen * lop(s) * (1 + 1.2 * g.learns * (1 - biped)), s, true);
    if (sea > 0.02) for (const at of [hip, shoulder]) {  // flippers, growing as the legs go
      const L = (0.6 + 1.6 * sea) * (at === shoulder ? 1.25 : 1) * (0.7 + bulk * 0.6), base = at.clone().add(v3(0, -bulk * 0.35, s * bulk * 0.7));
      chain([base, base.clone().add(v3(-L * 0.15, -L * 0.2, s * L * 0.55)), base.clone().add(v3(-L * 0.45, -L * 0.3, s * L * 0.95))],
        [bulk * 0.3 * sea, bulk * 0.22 * sea, 0.03], 0.15);  // a paddle-like flipper, swept back
    }
  }

  // ---- the back: plates → a sail (kin), armour → a shell (armour), feathers (pixels), knobs (mutations)
  if (dec(g.kin) > 0.02) {
    const n = 10;
    for (let k = 0; k < n; k++) {
      const t = k / (n - 1), at = t1.clone().lerp(n1, t), h = (0.3 + 2.6 * dec(g.kin)) * bulk * Math.sin(Math.PI * (0.15 + 0.7 * t));
      plate(at.clone().add(v3(0, bulk * mix(0.75, 0.85, t), 0)), h, mix(0.28, 0.42, g.kin) * bulk + g.kin * g.kin * 0.25, plateM);
    }
  }
  const shellGrown = Math.max(0, (g.armour - 0.65) / 0.35);  // a turtle's full shell only near the top
  if (shellGrown > 0.02) {
    const sh = new THREE.SphereGeometry(1, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2);
    const o = add(sh, shellM, mid.clone().add(v3(-0.15, -bulk * 0.25, 0)), null, v3(torso * 0.55 + 0.4, bulk * (0.55 + 0.75 * g.armour), bulk * (0.9 + 0.35 * g.armour)).multiplyScalar(0.75 + 0.35 * g.armour));
    o.scale.multiplyScalar(shellGrown);
  }
  if (dec(g.armour) > 0.02) {
    for (let row = 0; row < 3; row++) for (let k = 0; k < 10; k++) for (const s of row ? [-1, 1] : [0]) {  // bony studs in rows down the back (osteoderms)
      const t = (k + 0.5) / 10, at = hip.clone().lerp(shoulder, t), a = row * 0.45;
      spike(at.clone().add(v3(0, bulk * Math.cos(a) * 0.95, s * bulk * Math.sin(a) * 0.95)), v3(0, Math.cos(a), s * Math.sin(a)), 0.35 * dec(g.armour) * bulk, 0.08 + 0.12 * dec(g.armour) * bulk, hornM, 0);
    }
    for (let k = 0; k < 14; k++) for (const s of [-1, 1]) {  // side spikes
      const t = k / 13, at = hip.clone().lerp(shoulder, t);
      spike(at.clone().add(v3(0, bulk * 0.2, s * bulk * (0.95 + 0.3 * g.armour))), v3(0, 0.25, s), (0.1 + 0.6 * dec(g.armour)) * bulk * (0.5 + 0.5 * Math.sin(Math.PI * t)), 0.06 + 0.06 * g.armour, hornM, 0.1);
    }
  }
  if (g.pixels > 0.15) for (let k = 0; k < 18; k++) {
    const t = k / 17, at = t3.clone().lerp(n2, t), up = v3(-0.6, 1, 0).normalize();
    const f = add(new THREE.ConeGeometry(0.12, (1.4 * (g.pixels - 0.15)) * bulk, 3), featherM, at.clone().add(v3(0, bulk * 0.6 * Math.sin(Math.PI * t) + 0.05, 0)));
    f.quaternion.setFromUnitVectors(UP, up); f.scale.z = 0.25;
  }
  for (let k = 0; k < 6; k++) for (const s of [-1, 1]) { const at = hip.clone().lerp(shoulder, (k + 0.5) / 6).add(v3(0, bulk * 0.65, s * bulk * 0.55)); cap(at, at, 0.35 * g.mutations * bulk, 0, 0.2); }

  // ---- the flesh, coloured: counter-shaded, stripes (stealth, hunting), Avatar's glowing markings (love), veins (healing)
  const geo = flesh(caps, cells), pos = geo.attributes.position, nor = geo.attributes.normal, col = new Float32Array(pos.count * 3);
  const bellyC = skinC.clone().lerp(new THREE.Color(0xeee0c0), 0.55), backC = skinC.clone().multiplyScalar(0.75);
  const stripes = Math.max(g.stealth, 0.7 * g.meat);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i), up = nor.getY(i);
    const c = backC.clone().lerp(bellyC, Math.max(0, -up) * 0.9 + 0.05);
    if (stripes > 0.02 && up > -0.3 && Math.sin(x * 4.5 + Math.abs(z) * 1.5) > 0.4) c.multiplyScalar(1 - 0.55 * stripes);
    if (g.love > 0.02 && up > -0.2 && Math.sin(x * 9) * Math.sin(Math.abs(z) * 9 + y * 4) > 0.75) c.lerp(glowC, g.love);
    if (g.healing > 0.02 && Math.abs(Math.sin(x * 3 + Math.sin(y * 5) + Math.abs(z) * 2)) < 0.06) c.lerp(glowC, g.healing);
    col.set([c.r, c.g, c.b], i * 3);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  add(geo, skinM, v3(0, 0, 0));

  root.updateMatrixWorld(true);
  return root;
}

// ---------- one body: the grown parts merged, colours on the corners, about 2 long, on the ground
const bodyMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, side: THREE.DoubleSide });
const glassMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.5, side: THREE.DoubleSide, transparent: true, opacity: 0.8 });
export function beastModel(g, cells = CELLS) {
  const grown = grow(g, cells), opaque = [], clear = [];
  grown.traverse((o) => {
    if (!o.isMesh) return;
    const geo = (o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone()).applyMatrix4(o.matrixWorld);
    for (const name of Object.keys(geo.attributes)) if (name !== "position" && name !== "normal" && name !== "color") geo.deleteAttribute(name);
    if (!geo.attributes.normal) geo.computeVertexNormals();
    if (!geo.attributes.color) {
      const c = o.material.emissive && o.material.emissiveIntensity > 0.5 ? o.material.color.clone().multiplyScalar(1.3) : o.material.color;
      const rgb = new Float32Array(geo.attributes.position.count * 3);
      for (let i = 0; i < rgb.length; i += 3) rgb.set([c.r, c.g, c.b], i);
      geo.setAttribute("color", new THREE.BufferAttribute(rgb, 3));
    }
    (o.material.transparent ? clear : opaque).push(geo);
  });
  const all = mergeGeometries(opaque);
  all.computeBoundingBox();
  const box = all.boundingBox, size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
  const scale = 2 / Math.max(size.x, size.z), place = (geo) => geo.translate(-centre.x, -box.min.y, -centre.z).scale(scale, scale, scale);
  const group = new THREE.Group();
  group.add(new THREE.Mesh(place(all), bodyMaterial));
  if (clear.length) group.add(new THREE.Mesh(place(mergeGeometries(clear)), glassMaterial));
  group.userData.plan = g.gills >= 0.5 ? "sea" : g.meat > g.grass ? "predator" : "herbivore";
  return group;
}

// ---------- what the planet uses: each creature's full body at every distance (the owner, 2026-11-30: "they should
// always look the same no matter the distance"), its parts shared by alike genes and drawn in one batch each; every
// hunger ring in one batch
const models = new Map();
const ringColours = [...Array(11).keys()].map((k) => new THREE.Color().setHSL(0.033 * k, 0.85, 0.5));
function ringColour(energy) { return ringColours[Math.round(clamp01(energy) * 10)]; }  // green full, yellow half, red hungry
// A small picture of one body as the planet draws it (genes 0..1, as `genesOf` gives them), for the legend: drawn once each.
let pictureRenderer = null;
const pictures = new Map();
export function bodyPicture(genes, size = 120, close = false) {  // close: the body fills the picture (a species' picture)
  const key = JSON.stringify([genes, size, close]);  // kept by its size too: a big picture is never a small one stretched
  if (pictures.has(key)) return pictures.get(key);
  if (!pictureRenderer) {
    pictureRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    pictureRenderer.setPixelRatio(1);
  }
  pictureRenderer.setSize(size, size, false);
  pictureRenderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xe6f0ff, 0x40301c, 1.1));
  const sun = new THREE.DirectionalLight(0xfff0d0, 2.0); sun.position.set(5, 10, 7); scene.add(sun);
  const g = { ...genesOf({}), ...genes }, body = beastModel(g);
  body.scale.setScalar(Math.min(g.size, 1.4)); body.rotation.y = -0.75; scene.add(body);
  // the camera at its usual distance, or further when the body would not fit, aimed at the body's middle: no part cut
  const box = new THREE.Box3().setFromObject(body), middle = box.getCenter(new THREE.Vector3());
  const fits = (box.getSize(new THREE.Vector3()).length() / 2) / Math.sin(THREE.MathUtils.degToRad(14));
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  camera.position.copy(middle).addScaledVector(new THREE.Vector3(0, 1.65, 6.4).normalize(), close ? fits : Math.max(6.6, fits));
  camera.lookAt(middle);
  pictureRenderer.render(scene, camera);
  const c = document.createElement("canvas"); c.width = c.height = size;
  c.getContext("2d").drawImage(pictureRenderer.domElement, 0, 0);
  pictures.set(key, c);
  return c;
}

// A species' typical member (its `now` or `start` in species.json: each gene its members' mean), drawn as the planet
// draws a creature with those genes; the species' names for the feelings are the creature's own.
export function speciesPicture(t, size = 120) {
  return genesPicture({ ...t, fear_of_death: t.fear, love_of_babies: t.love, learns_from_others: t.learns }, size, true);
}

// A creature's genes by the world's own names (`brain`: each layer's neurons, or a species' `neurons` and `layers`), drawn as the planet draws that creature: the
// species card's and the Make page's bodies.
export function bodyOf(c) {  // a creature's whole body from its genes, about 2 long (Make's live view scales it by its size)
  return beastModel(genesOf(c));
}

export function genesPicture(c, size = 120, close = false) {
  return bodyPicture({ ...genesOf(c), size: c.size ?? 1 }, size, close);
}

export const BEASTS = {
  // each species' body on the planet: its typical member's (the owner, 2026-11-30: dinosaur bodies, fast enough for the
  // planet), rebuilt when its typical genes move a tenth; a body is about 2 long, drawn at each creature's own radius
  speciesKey(species, members) { const t = typical(members); return { key: `${species}|${keyOf(genesOf(t))}`, typical: t }; },
  speciesParts(key, typicalGenes) {  // [{geometry, material}], or null when it is not built and no typical genes are given
    if (!models.has(key)) {
      if (!typicalGenes) return null;
      if (models.size > 300) models.delete(models.keys().next().value);  // the oldest bodies go
      models.set(key, beastModel(genesOf(typicalGenes), PLANET_CELLS).children.map((mesh) => ({ geometry: mesh.geometry, material: mesh.material })));
    }
    return models.get(key);
  },
  ringGeometry: new THREE.RingGeometry(0.78, 0.92, 24).rotateX(-Math.PI / 2).scale(1.2, 1.2, 1.2).translate(0, 0.02, 0),
  ringMaterial: new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthWrite: false }),
  ring: (c) => ringColour(c.energy),
};
