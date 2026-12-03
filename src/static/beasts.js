// How a creature looks: a dinosaur from its genes (the owner, 2026-11-30: "mostly actually dinosaurs has the best kind of
// general shape ... sea dinosaurs, land dinosaurs, predator herbivores, and dinosaurs with armor"; "make each gene control
// what would make this specific dinosaur"; docs/superpowers/specs/2026-11-30-dinosaur-bodies-design.md). One smooth skin
// over a skeleton the genes shape, with horns, teeth, plates and a shell; the meat gut makes a two-legged hunter, the
// grass gut a long-necked grazer, the gills a sea reptile, and every other gene its own dinosaur's mark, smoothly.
// A body is one geometry with its colours on its corners (and one see-through part: wings of skin), about 2 long,
// standing on y = 0; bodies of the same rounded genes share it.
import * as THREE from "three";
import { mergeGeometries } from "/static/BufferGeometryUtils.js";
import { shapeOf, weights } from "/static/animal_types.js";

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const share = (v, low, high) => clamp01((v - low) / (high - low));
const CELLS = 260000;  // the skin's fineness: cells in its box (a body builds in well under a second)
const PLANET_CELLS = 50000;  // the planet's bodies, one per species, many drawn at once: a coarser skin
const PICTURE_CELLS = 20000;  // a species' small picture in the tree and list: a flat image, a coarser skin (the owner, 2026-12-03: "3 seconds!")
// the genes a species' typical body averages over its living members
const TYPICAL = ["size", "lungs", "meat_gut", "grass_gut", "gills", "armour", "kin", "fear_of_death", "strike", "calls", "hearing", "learns_from_others",
  "speed", "stamina", "reserve", "learning_speed", "stealth", "vision_width", "vision_reach", "eye_pixels", "love_of_babies", "mutations",
  "mutation_size", "healing"];
function typical(members) {  // a species' typical member: the mean of each gene; its brain as total neurons and layers
  const mean = (f) => members.reduce((a, c) => a + (f(c) ?? 0), 0) / members.length;
  const t = Object.fromEntries(TYPICAL.map((k) => [k, mean((c) => c[k])]));
  t.neurons = mean((c) => (c.brain ? c.brain.reduce((a, b) => a + b, 0) : c.neurons));
  t.layers = mean((c) => (c.brain ? c.brain.length : c.layers ?? 1));
  return t;
}

export function genesOf(c) {  // the world's genes (or a species' typical member's) as the body's 0..1 shares, in tenths
  const step = (v) => Math.round(clamp01(v) * 10) / 10;
  const neurons = c.brain ? c.brain.reduce((a, b) => a + b, 0) : (c.neurons ?? 32);
  return {
    size: 1,  // the body is scaled by its size where it is placed
    big: step(share(Math.log(c.size ?? 2), Math.log(0.5), Math.log(20))),  // and shaped by it: a giant's thick legs, long neck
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
function fieldAt(caps, p) {  // how far p is outside the skin (below 0: inside it), as `flesh` meshes it
  let d = 1e9;
  for (const c of caps) {
    const b = c.b.clone().sub(c.a), u = clamp01(p.clone().sub(c.a).dot(b) / (b.lengthSq() || 1e-6));
    d = smin(d, p.distanceTo(c.a.clone().addScaledVector(b, u)) - mix(c.r1, c.r2, u), c.k);
  }
  return d;
}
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

function grow(g, cells) {  // the body from its shape numbers (src/static/animal_types.js: the nearest types' mix, nudged by every gene)
  const s = shapeOf(g), root = new THREE.Group(), group = new THREE.Group(); root.add(group);
  const caps = [];
  const cap = (a, b, r1, r2, k = 0.3) => { if (Math.max(r1, r2) > 0.015) caps.push({ a, b, r1, r2, k }); };
  const chain = (pts, rs, k = 0.25) => { for (let i = 0; i < pts.length - 1; i++) cap(pts[i], pts[i + 1], rs[i], rs[i + 1], k); };
  const lop = (side) => (side > 0 ? 1 + 0.25 * s.lopsided : 1 - 0.15 * s.lopsided);  // lopsided: one side longer
  const biped = s.twoLegs, sea = s.noLegs;

  // colours: the type's hue (blue … green … olive … brown … rust), greyed; a pale belly
  const skinC = new THREE.Color().setHSL(0.6 - 0.55 * s.hue, mix(0.5, 0.06, s.grey), mix(0.36, 0.45, s.grey));
  const glowC = new THREE.Color().setHSL(0.52 + 0.3 * s.glow, 1, 0.6);
  const mat = (color, extra = {}) => new THREE.MeshPhysicalMaterial({ color, roughness: 0.55, clearcoat: 0.25, ...extra });
  const hornM = mat(0xd8cba8, { roughness: 0.4, clearcoat: 0.5 }), plateM = mat(skinC.clone().lerp(new THREE.Color(0xb0602a), 0.4).multiplyScalar(0.8), { clearcoat: 0.5 });
  const shellM = mat(skinC.clone().lerp(new THREE.Color(0x6b5530), 0.6).multiplyScalar(0.8), { roughness: 0.35, clearcoat: 0.8 }), toothM = mat(0xf3eedc, { roughness: 0.3 });
  const finM = mat(skinC.clone().multiplyScalar(0.8), { side: THREE.DoubleSide }), earM = mat(skinC.clone().multiplyScalar(0.9), { side: THREE.DoubleSide });
  const glowM = new THREE.MeshStandardMaterial({ color: glowC, emissive: glowC, emissiveIntensity: 0.4 + 1.2 * s.eyeShine });
  const skinM = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.6, clearcoat: 0.2 });
  const add = (geo, m, at, q = null, sc = null) => { const o = new THREE.Mesh(geo, m); o.position.copy(at); if (q) o.quaternion.copy(q); if (sc) o.scale.copy(sc); group.add(o); return o; };
  const spike = (from, dir, len, r, m = hornM, bend = 0.25) => {  // a horn, a spike, a tooth, a claw: curved and tapering
    if (len < 0.03) return;
    const d = dir.clone().normalize(), side = Math.abs(d.y) > 0.95 ? v3(0, 0, 1) : d.clone().cross(UP).normalize(), bendTo = d.clone().cross(side).normalize();
    const pts = [0, 0.33, 0.66, 1].map((t) => from.clone().addScaledVector(d, len * t).addScaledVector(bendTo, -bend * len * t * t));
    const curve = new THREE.CatmullRomCurve3(pts), geo = new THREE.TubeGeometry(curve, 8, 1, 6), p = geo.attributes.position;
    for (let i = 0; i <= 8; i++) { const c = curve.getPoint(i / 8), w = r * (1 - (i / 8) * 0.96); for (let j = 0; j <= 6; j++) { const n = i * 7 + j; p.setXYZ(n, c.x + (p.getX(n) - c.x) * w, c.y + (p.getY(n) - c.y) * w, c.z + (p.getZ(n) - c.z) * w); } }
    geo.computeVertexNormals(); add(geo, m, v3(0, 0, 0));
  };
  const plate = (at, h, w, m) => { if (h > 0.04) add(new THREE.SphereGeometry(1, 10, 8), m, at.clone().add(v3(0, h * 0.45, 0)), null, v3(w, h * 0.55, 0.07)); };
  const fin = (at, size, upright, m = finM) => {  // a crescent tail fin, upright (a fish's) or flat (a whale's)
    if (size < 0.05) return;
    const f = new THREE.Shape(); f.moveTo(0, 0); f.quadraticCurveTo(-0.3, 0.6, -0.9, 1.1); f.quadraticCurveTo(-0.55, 0.2, -0.75, 0); f.quadraticCurveTo(-0.55, -0.2, -0.9, -1.1); f.quadraticCurveTo(-0.3, -0.6, 0, 0);
    add(new THREE.ShapeGeometry(f), m, at, upright ? null : new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.PI / 2, 0, 0)), v3(size, size, size));
  };

  // ---- the body: girth, length; standing on its legs, or low in the water
  const R = 0.3 + 0.5 * s.girth, L = 1.1 + 2.4 * s.bodyLen;
  const legL = (0.35 + 2.3 * s.legLen) * (1 - 0.55 * s.sprawl) * (1 - sea) * (0.7 + 0.6 * R);
  const frontL = legL * (0.65 + 0.6 * s.neckLift);  // a stegosaur's front legs short, a brachiosaur's tall
  const finSize = R * (0.5 + 2.2 * s.finUpright) * s.finUpright, flipperMost = (0.4 + 1.6 * s.flippers) * 1.25 * (0.6 + 0.6 * R) * (s.flippers > 0.05);
  const afloat = Math.max(R * 1.25, 1.15 * finSize + 0.05, R * 0.35 + 0.2 * flipperMost + 0.05);  // a swimmer's fins clear the ground
  const hipY = Math.max(mix(legL * 0.95 + R * 0.55, afloat, sea), R * 1.15) + 0.04;  // its belly never on the ground
  const shoulderY = Math.max(mix(mix(frontL * 0.95 + R * 0.6, hipY + 0.1 * L, biped), hipY, sea), R * 0.95 + 0.04);
  const hip = v3(0, hipY, 0), shoulder = v3(L, shoulderY, 0), mid = hip.clone().lerp(shoulder, 0.5).add(v3(0, 0.1 * R, 0));
  chain([hip.clone().add(v3(-0.25 * R, 0, 0)), hip, mid, shoulder], [R * 0.8, R, R * 1.05, R * mix(0.9, 0.7, biped)], 0.5);

  // ---- the neck: its length and lift (a sauropod's tall, a plesiosaur's long and low)
  const neckLen = 0.1 + 4.2 * s.neckLen * (0.7 + 0.5 * R);
  const lift = 0.15 + 1.1 * s.neckLift, nd = v3(Math.cos(lift), Math.sin(lift), 0);
  const n1 = shoulder.clone().addScaledVector(nd, neckLen * 0.5), n2 = shoulder.clone().addScaledVector(nd, neckLen);
  const skull = (0.35 + 1.0 * s.headLen) * (0.55 + 0.7 * R), hd = skull * (0.22 + 0.4 * s.headDepth);
  chain([shoulder, n1, n2], [R * 0.75, mix(R * 0.4, hd * 0.9, 0.5), hd * 0.85], 0.35);

  // ---- the head: cranium and snout (short … long and narrow), jaw, teeth, beak, eyes; horns, frill, crest, dome; ears,
  // trunk, tusks; a throat pouch (calls)
  const down = 0.2 + 0.35 * s.beak * (1 - s.neckLen) - 0.15 * s.noLegs, hdir = v3(Math.cos(-down), Math.sin(-down), 0);
  const cranium = n2.clone().addScaledVector(hdir, hd * 0.4), snoutLen = skull * (0.35 + 1.1 * s.snout), snoutR = hd * mix(0.75, 0.3, s.snout);
  const browAt = cranium.clone().addScaledVector(hdir, skull * 0.25), tip = browAt.clone().addScaledVector(hdir, snoutLen);
  cranium.y = Math.max(cranium.y, hd + 0.03); browAt.y = Math.max(browAt.y, hd * 0.85 + 0.03); tip.y = Math.max(tip.y, snoutR + 0.03);  // the head off the ground
  cap(cranium, browAt, hd, hd * 0.9, 0.15);
  cap(browAt, tip, hd * 0.85, snoutR, 0.12);
  const open = 0.04 + 0.32 * s.teeth * s.teeth, jawLen = skull * 0.25 + snoutLen * 0.95;
  const hinge = cranium.clone().add(v3(0, -hd * 0.55, 0)), chin = hinge.clone().add(v3(Math.cos(-down - open) * jawLen, Math.sin(-down - open) * jawLen, 0));
  chin.y = Math.max(chin.y, snoutR * 0.6 + 0.03);
  cap(hinge, chin, hd * 0.5, snoutR * 0.6, 0.06);
  if (s.teeth > 0.05) {
    const nT = Math.round(2 + 12 * s.teeth * s.teeth), tl = (0.05 + 0.25 * s.teeth) * hd * 1.4;
    for (let k = 0; k < nT; k++) for (const side of [-1, 1]) {
      const t = 0.1 + (0.85 * (k + 0.5)) / nT, z = side * mix(hd * 0.7, snoutR * 0.8, t);
      spike(browAt.clone().lerp(tip, t).add(v3(0, -mix(hd, snoutR, t) * 0.7, z)), v3(-0.15, -1, 0), tl * (k % 3 === 1 ? 1.3 : 1), tl * 0.22, toothM, -0.3);
      spike(hinge.clone().lerp(chin, t).add(v3(0, snoutR * 0.3, z * 0.9)), v3(-0.15, 1, 0).applyAxisAngle(v3(0, 0, 1), -open), tl * 0.8, tl * 0.2, toothM, 0.3);
    }
  }
  if (s.beak > 0.05) add(new THREE.ConeGeometry(snoutR * 1.05, snoutR * 1.6, 12), hornM, tip.clone().addScaledVector(hdir, snoutR * 0.4),
    new THREE.Quaternion().setFromUnitVectors(UP, hdir.clone().add(v3(0, -0.4, 0)).normalize()), v3(1, 1, 1).multiplyScalar(0.3 + 0.7 * s.beak));
  for (const side of [-1, 1]) {
    if (s.ears > 0.05) {  // ears: a wolf's upright, an elephant's great flaps
      const E = hd * (0.25 + 0.5 * s.ears + 2.6 * s.ears ** 3), hang = s.ears * s.ears;
      add(new THREE.SphereGeometry(1, 14, 10), earM, cranium.clone().add(v3(-hd * 0.35 - E * 0.35 * hang, mix(hd * 0.75 + E * 0.6, hd * 0.6 - E * 0.6, hang), side * hd * mix(0.5, 1.05, hang))),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(side * mix(0.25, 0.1, hang), 0, 0)), v3(E * mix(0.45, 0.8, hang), E, E * 0.1));
    }
    if (s.browHorns > 0.05) spike(cranium.clone().add(v3(hd * 0.2, hd * 0.75, side * hd * 0.45)), v3(0.9 - 0.8 * s.ears, 1, side * 0.3), skull * 1.1 * s.browHorns, hd * 0.2, hornM, 0.3);
    if (s.tusks > 0.05) spike(tip.clone().add(v3(-snoutLen * 0.35, -snoutR * 0.6, side * snoutR * 0.7)), v3(1, -0.6, side * 0.15), skull * 1.1 * s.tusks, snoutR * 0.3, toothM, -0.6);
  }
  if (s.noseHorn > 0.05) spike(tip.clone().addScaledVector(hdir, -snoutLen * 0.25).add(v3(0, snoutR * 0.8, 0)), v3(0.35, 1, 0), skull * 1.0 * s.noseHorn, snoutR * 0.5, hornM, 0.25);
  if (s.frill > 0.05) {
    const Rf = hd * (0.5 + 2.2 * s.frill), at = cranium.clone().add(v3(-hd * 0.6, hd * 0.5, 0));
    add(new THREE.CircleGeometry(Rf, 24, -Math.PI * 0.55, Math.PI * 1.1), mat(skinC.clone().lerp(new THREE.Color(0xc8603a), 0.4), { side: THREE.DoubleSide }), at,
      new THREE.Quaternion().setFromEuler(new THREE.Euler(0, Math.PI / 2, 0.8)));
  }
  if (s.crest > 0.05) { const C = skull * 2.2 * s.crest; chain([browAt.clone().add(v3(0, hd * 0.7, 0)), cranium.clone().add(v3(-C * 0.5, hd * 0.8 + C * 0.2, 0)), cranium.clone().add(v3(-C, hd * 0.9 + C * 0.3, 0))], [hd * 0.45, hd * 0.42, hd * 0.32], 0.12); }  // a tube from the snout back over the head
  if (s.dome > 0.05) cap(cranium.clone().add(v3(0, hd * 0.55, 0)), cranium.clone().add(v3(0, hd * 0.55, 0)), hd * (0.25 + 0.95 * s.dome), 0, 0.25);
  const trunkLen = Math.min((legL + R) * 0.95 * s.trunk, tip.y - snoutR * 0.35 - 0.05);  // to near the ground, never into it
  if (s.trunk > 0.05 && trunkLen > 0.05) { const T = trunkLen; chain([tip, tip.clone().add(v3(T * 0.15, -T * 0.45, 0)), tip.clone().add(v3(T * 0.2, -T * 0.9, 0)), tip.clone().add(v3(T * 0.35, -T, 0))], [snoutR * 0.9, snoutR * 0.65, snoutR * 0.45, snoutR * 0.35], 0.15); }
  if (s.pouch > 0.05) add(new THREE.SphereGeometry(1, 12, 8), mat(new THREE.Color(0xc8402a).lerp(skinC, 0.3)), hinge.clone().lerp(chin, 0.35).add(v3(0, -hd * 0.45 * s.pouch, 0)), null, v3(1, 0.8, 0.8).multiplyScalar(hd * 0.55 * s.pouch));

  // ---- the tail: its length, carried up (a biped's), hanging (a mammal's) or straight (a fish's); club, spikes, fins
  const tailLen = (0.15 + 3.6 * s.tailLen) * (0.7 + 0.5 * R);
  const sag = 0.12 * biped - 0.35 * (1 - biped) * (1 - sea) * s.heelUp;
  const t1 = hip.clone().add(v3(-tailLen * 0.35, sag * tailLen * 0.3, 0)), t2 = hip.clone().add(v3(-tailLen * 0.7, sag * tailLen * 0.6, 0)), t3 = hip.clone().add(v3(-tailLen, sag * tailLen * 0.8, 0));
  const clubR = s.tailClub > 0.05 ? R * (0.15 + 0.55 * s.tailClub) : 0;
  [[t1, R * 0.45], [t2, R * 0.22], [t3, Math.max(0.03 + 0.05 * R, clubR, 1.15 * finSize)]].forEach(([t, r]) => { t.y = Math.max(t.y, r + 0.03); });  // a tail on the ground, never under it
  chain([hip.clone().add(v3(-0.25 * R, 0, 0)), t1, t2, t3], [R * 0.75, R * 0.45, R * 0.22, 0.03 + 0.05 * R], 0.3);
  if (s.tailClub > 0.05) { const r = clubR; for (const z of [-0.6, 0, 0.6]) cap(t3.clone().add(v3(-r * 0.3, 0, z * r)), t3.clone().add(v3(-r * 0.3, 0, z * r)), r * (z ? 0.7 : 1), 0, 0.12); }
  if (s.tailSpikes > 0.05) for (let k = 0; k < 2; k++) for (const side of [-1, 1]) spike(t2.clone().lerp(t3, 0.55 + 0.3 * k).add(v3(0, R * 0.1, 0)), v3(-0.4, 0.9, side * 0.9), (0.3 + 1.3 * s.tailSpikes) * R, 0.04 + 0.08 * R, hornM, 0.15);
  fin(t3, R * (0.5 + 2.2 * s.finUpright) * s.finUpright, true);
  fin(t3, R * (0.5 + 2.2 * s.flukeFlat) * s.flukeFlat, false);

  // ---- legs by posture: pillars (heel down), a mammal's or a bird's (heel up), sprawling (an alligator's); a biped's
  // front legs become short arms; claws by teeth
  const feet = [];  // each standing foot's lowest point
  const leg = (rootAt, Lg, side, front) => {
    if (Lg < 0.05) return;
    const heel = s.heelUp, out = s.sprawl, thick = Math.max(0.06, R * (0.22 + 0.33 * s.legThick) * (front ? mix(1, 0.5, biped) : 1));
    const top = rootAt.clone().add(v3(0, -R * 0.3, side * R * 0.6));
    const knee = top.clone().add(v3((front ? -0.1 : 0.2) * heel * Lg, -0.45 * Lg * (1 - 0.8 * out), side * Lg * 0.55 * out));
    const rKnee = thick * mix(0.9, 0.65, heel), rAnkle = thick * mix(0.85, 0.45, heel), rFoot = thick * mix(0.9, 0.4, heel);
    knee.y = Math.max(knee.y, rKnee + 0.03);
    const ankle = v3(knee.x + (front ? 0.05 : -0.3 * heel) * Lg, Math.max(Lg * (0.06 + 0.26 * heel) * (1 - 0.5 * out), rAnkle + 0.02), knee.z + side * Lg * 0.1 * out);
    const foot = v3(ankle.x + Lg * (0.1 + 0.08 * heel), rFoot, ankle.z);  // standing on the ground
    if (front && biped > 0.02) {  // a biped's arm: the leg's pose drawn up toward its chest, as much as it stands on two
      const arm = (p, k) => p.clone().lerp(top.clone().add(v3(Lg * 0.2 * k, -Lg * 0.18 * k, 0)), biped);
      const [k2, a2, f2] = [arm(knee, 1), arm(ankle, 1.6), arm(foot, 2)];
      chain([top, k2, a2, f2], [thick, thick * 0.75, thick * 0.6, thick * 0.5], 0.15);
      for (const c of [-1, 1]) spike(f2, v3(0.6, -0.6, c * 0.3), (0.06 + 0.12 * s.teeth) * Lg, 0.025 + 0.02 * thick, hornM, 0.5);
      return;
    }
    chain([top, knee, ankle, foot], [thick, rKnee, rAnkle, rFoot], 0.18);
    feet.push(foot.y - rFoot);
    const claw = (0.04 + 0.22 * s.teeth) * Lg * 0.4;
    for (const c of [-1, 0, 1]) spike(foot.clone().add(v3(rFoot * 0.7, 0.02, c * rFoot * 0.7)), v3(1, -0.12, c * 0.4), claw, 0.03 + 0.03 * thick, hornM, 0.45);
  };
  for (const side of [-1, 1]) {
    leg(hip, legL * lop(side), side, false);
    leg(shoulder, frontL * lop(side), side, true);
    if (s.flippers > 0.05) for (const at of [hip, shoulder]) {  // paddles, swept back
      const F = (0.4 + 1.6 * s.flippers) * (at === shoulder ? 1.25 : 0.9) * (0.6 + 0.6 * R), base = at.clone().add(v3(0, -R * 0.35, side * R * 0.75));
      const fl = [base, base.clone().add(v3(-F * 0.15, -F * 0.12, side * F * 0.55)), base.clone().add(v3(-F * 0.45, -F * 0.18, side * F * 0.95))], fr = [R * 0.28 * s.flippers, R * 0.2 * s.flippers, 0.03];
      fl.forEach((q, i) => { q.y = Math.max(q.y, fr[i] + 0.03); });
      chain(fl, fr, 0.15);
    }
  }

  // ---- the back: plates or a sail, a shell, studs (osteoderms), a back fin, knobs (mutations)
  const back = (t) => (t < 0.5 ? t1.clone().lerp(hip, t * 2) : hip.clone().lerp(shoulder, (t - 0.5) * 2));
  if (s.plates > 0.05) for (let k = 0; k < 10; k++) {
    const t = k / 9, h = (0.3 + 1.8 * s.plates) * R * Math.sin(Math.PI * (0.1 + 0.8 * t));
    plate(back(t).add(v3(0, R * 0.85, 0)), h, (0.3 + 0.15 * s.plates) * R, plateM);
  }
  if (s.sail > 0.05) for (let k = 0; k < 16; k++) {
    const t = 0.25 + 0.7 * k / 15, h = (0.5 + 3.2 * s.sail) * R * Math.sin(Math.PI * (t - 0.25) / 0.7);
    plate(back(t).add(v3(0, R * 0.8, 0)), h, 0.12 * L, plateM);
  }
  if (s.shell > 0.25) add(new THREE.SphereGeometry(1, 22, 10, 0, Math.PI * 2, 0, Math.PI / 2), shellM, mid.clone().add(v3(0, -R * 0.25, 0)), null,
    v3(L * 0.6 + R * 0.5, R * 1.55, R * 1.6).multiplyScalar(0.75 + 0.25 * s.shell));  // over the body: never smaller than it; only a real shell (a little armour is studs)
  if (s.studs > 0.05) for (let row = 0; row < 3; row++) for (let k = 0; k < 10; k++) for (const side of row ? [-1, 1] : [0]) {
    const at = hip.clone().lerp(shoulder, (k + 0.5) / 10), a = row * 0.5;
    spike(at.clone().add(v3(0, R * Math.cos(a) * 0.95, side * R * Math.sin(a) * 0.95)), v3(0, Math.cos(a), side * Math.sin(a)), 0.4 * s.studs * R, 0.05 + 0.1 * s.studs * R, hornM, 0);
  }
  if (s.backFin > 0.05) {
    const f = new THREE.Shape(); f.moveTo(0.6, 0); f.quadraticCurveTo(0.1, 0.4, -0.35, 1); f.quadraticCurveTo(-0.3, 0.4, -0.6, 0); f.lineTo(0.6, 0);
    add(new THREE.ShapeGeometry(f), finM, mid.clone().add(v3(0, R * 0.9, 0)), null, v3(R * 1.2, R * (0.6 + 1.6 * s.backFin), 1));
  }
  for (let k = 0; k < 6; k++) for (const side of [-1, 1]) { const at = hip.clone().lerp(shoulder, (k + 0.5) / 6).add(v3(0, R * 0.65, side * R * 0.55)); cap(at, at, 0.3 * s.knobs * R, 0, 0.2); }

  const eyeR = hd * (0.12 + 0.22 * s.eyeSize), sunk = [];
  for (const side of [-1, 1]) {
    const base = cranium.clone().addScaledVector(hdir, skull * 0.2).add(v3(0, hd * 0.45, 0)), dir = v3(0.8 * (1 - s.eyeSide), 0.15, side).normalize();
    let lo = 0, hi = hd * 3;  // where the skin is along the way out: the eye sits a third in it
    if (fieldAt(caps, base) < 0) for (let k = 0; k < 24; k++) { const m = (lo + hi) / 2; if (fieldAt(caps, base.clone().addScaledVector(dir, m)) < 0) lo = m; else hi = m; }
    else hi = 0;
    const e = base.clone().addScaledVector(dir, Math.max(0, hi - eyeR * 0.35));
    add(new THREE.SphereGeometry(eyeR, 14, 10), mat(0x111111, { roughness: 0.05, clearcoat: 1 }), e);
    add(new THREE.SphereGeometry(eyeR * 0.45, 10, 8), glowM, e.clone().addScaledVector(dir, eyeR * 0.65));
    sunk.push(Math.max(0, -fieldAt(caps, e)) / eyeR);
  }
  root.userData.checks = { eyes: Math.max(...sunk), feet: feet.length ? Math.max(...feet) : 0,
    head: Math.min(cranium.y - hd, browAt.y - hd * 0.85, tip.y - snoutR, chin.y - snoutR * 0.6) };

  // ---- the skin, coloured: counter-shaded; stripes or spots (pattern); a band at the shoulders (kin); face markings
  // (learning from others); glowing markings (love); veins (healing)
  const geo = flesh(caps, cells), pos = geo.attributes.position, nor = geo.attributes.normal, col = new Float32Array(pos.count * 3);
  const bellyC = skinC.clone().lerp(new THREE.Color(0xeee0c0), 0.55), backC = skinC.clone().multiplyScalar(0.75), paleC = new THREE.Color(0xf0e6d0);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i), up = nor.getY(i);
    const c = backC.clone().lerp(bellyC, Math.max(0, -up) * 0.9 + 0.05);
    if (s.pattern > 0.05 && up > -0.3 && Math.sin(x * 4.5 + Math.abs(z) * 1.5) * (s.hue > 0.7 ? Math.sin(y * 5) : 1) > 0.4) c.multiplyScalar(1 - 0.55 * s.pattern);
    if (s.band > 0.05 && Math.abs(x - shoulder.x) < R * 0.35) c.lerp(paleC, 0.3 * s.band);
    if (s.faceMarks > 0.05 && x > browAt.x - hd && Math.sin(y * 18) > 0.6) c.lerp(paleC, 0.7 * s.faceMarks);
    if (s.glow > 0.05 && up > -0.2 && Math.sin(x * 9) * Math.sin(Math.abs(z) * 9 + y * 4) > 0.85) c.lerp(glowC, 0.45 * s.glow);
    if (s.veins > 0.05 && Math.abs(Math.sin(x * 3 + Math.sin(y * 5) + Math.abs(z) * 2)) < 0.06) c.lerp(glowC, s.veins);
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
      const c = o.material.emissive && o.material.emissive.getHex() !== 0 && o.material.emissiveIntensity > 0.5 ? o.material.color.clone().multiplyScalar(1.3) : o.material.color;  // brighter only for a glowing part (not every material's black emissive)
      const rgb = new Float32Array(geo.attributes.position.count * 3);
      for (let i = 0; i < rgb.length; i += 3) rgb.set([c.r, c.g, c.b], i);
      geo.setAttribute("color", new THREE.BufferAttribute(rgb, 3));
    }
    (o.material.transparent ? clear : opaque).push(geo);
  });
  const all = mergeGeometries(opaque);
  all.computeBoundingBox();
  const box = all.boundingBox, size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
  const lowest = box.min.y;  // before the body is set on y = 0 (placing it moves this box)
  const scale = 2 / Math.max(size.x, size.z), place = (geo) => geo.translate(-centre.x, -box.min.y, -centre.z).scale(scale, scale, scale);
  const group = new THREE.Group();
  group.add(new THREE.Mesh(place(all), bodyMaterial));
  if (clear.length) group.add(new THREE.Mesh(place(mergeGeometries(clear)), glassMaterial));
  group.userData.type = weights(g).reduce((a, b) => (b.w > a.w ? b : a)).name;  // the animal it looks most like
  group.userData.checks = { ...grown.userData.checks, lowest };  // is it sound: eyes showing, nothing in the ground, feet on it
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
export function bodyPicture(genes, size = 120, close = false, cells = CELLS) {  // close: the body fills the picture (a species' picture)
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
  const g = { ...genesOf({}), ...genes }, body = beastModel(g, cells);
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

// A species' typical member (its `now` or `start` in the tree of species: each gene its members' mean), drawn as the planet
// draws a creature with those genes; the species' names for the feelings are the creature's own.
export function speciesPicture(t, size = 120) {
  return genesPicture({ ...t, fear_of_death: t.fear, love_of_babies: t.love, learns_from_others: t.learns }, size, true, PICTURE_CELLS);
}

// A creature's genes by the world's own names (`brain`: each layer's neurons, or a species' `neurons` and `layers`), drawn as the planet draws that creature: the
// species card's and the Make page's bodies.
export function bodyOf(c) {  // a creature's whole body from its genes, about 2 long (Make's live view scales it by its size)
  return beastModel(genesOf(c));
}

export function genesPicture(c, size = 120, close = false, cells = CELLS) {
  return bodyPicture({ ...genesOf(c), size: c.size ?? 1 }, size, close, cells);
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
