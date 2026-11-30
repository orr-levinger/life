// How a creature looks, from its regular genes (the owner, 2026-11-30: "more craziness more alien like, think the
// distance between octopus, fish and dog they look totally different; use more genes to control more variety of look";
// docs/superpowers/specs/2026-11-30-alien-look-design.md): in water an octopus, a jellyfish, a pufferfish, an eel, a ray
// or a fish; on land a body of segments with legs or tentacles, a shell, spikes, horns, claws, a head by its brain,
// antennae and a frill; everywhere its eyes, its coat and its markings by the genes.
// Low-poly and flat-shaded. A body is one geometry with its colours on its corners (and one see-through part when it is
// stealthy), about 2 long, standing on y = 0; bodies with the same rounded genes share it.
import * as THREE from "three";
import { mergeGeometries } from "/static/BufferGeometryUtils.js";

export const NEAR = 15;  // closer than this to the camera: the full body
export const DOT = 40;  // farther than this: the simplest body, its trunk and head (a few pixels on the screen)
const bodyMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.7 });  // every body
const farMaterial = bodyMaterial;
const glassMaterials = new Map();  // a stealthy body's see-through part, by how see-through it is
const mix = (a, b, t) => a + (b - a) * t;
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const share = (v, low, high) => clamp01((v - low) / (high - low));

function genesOf(c) {  // every gene the body shows, 0..1 within its range in tenths (layers and calls as they are)
  const step = (v) => Math.round(clamp01(v) * 10) / 10;
  const lr = c.learning_speed ? clamp01((Math.log10(c.learning_speed) + 5) / 3) : 0;  // 1e-5 .. 1e-2
  const layers = Math.max(1, Math.round(c.layers || 1));
  // each layer's neurons over 64 (a layer's most at the start): a creature's own layers (`brain` in the view), or a
  // species' typical neurons shared evenly over its layers
  const each = c.brain || Array(layers).fill(c.neurons / layers || 0);
  return {
    size: 1,  // the body is scaled by its size when it is placed (dress)
    meat: step(c.meat_gut ?? 0), swim: step(c.gills ?? 0), lungs: step(c.lungs ?? 0.5), grass: step(c.grass_gut ?? 1),
    love: step(share(c.love_of_babies ?? 9, 0.1, 30)), fear: step(share(c.fear_of_death ?? 0.1, 0.1, 30)),  // their usual range
    layers, brain: each.slice(0, layers).map((n) => step(n / 64)),
    learns: step(c.learns_from_others ?? 0), learning: step(lr),
    width: step(share(c.vision_width ?? 75, 30, 120)), reach: step(share(c.vision_reach ?? 5, 1, 30)),
    pixels: step(share(c.eye_pixels ?? 4, 1, 16)), hearing: step((c.hearing ?? 1) / 4),
    armour: step(c.armour ?? 0), stealth: step(c.stealth ?? 0),
    calls: Math.round(c.calls || 0), kin: step(c.kin ?? 0),
    speed: step(c.speed ?? 0), stamina: step(c.stamina ?? 0), reserve: step(c.reserve ?? 0), strike: step(c.strike ?? 0),
  };
}
const keyOf = (g) => Object.values(g).join(",");

function coatOf(g) {  // the coat: its hue by diet and water (green-gold grazer, red hunter, blue swimmer); bright by
  // fear of death (warning colours), dull by stealth (camouflage), dark by armour
  const hue = mix(mix(0.3, 0.0, g.meat), 0.6, 0.9 * g.swim);
  const sat = (0.55 + 0.45 * g.fear) * (1 - 0.8 * g.stealth), light = 0.5 - 0.25 * g.armour;
  return new THREE.Color().setHSL(hue, sat, light);
}
function markOf(g) {  // the markings (frill, spots, antenna tips, saddle): pink by love of babies, gold by care for kin,
  // violet by learning from others; pale when all three are low
  const parts = [[0.93, g.love], [0.13, g.kin], [0.76, g.learns]];
  let x = 0, y = 0, sum = 0;
  for (const [h, a] of parts) { x += a * Math.cos(h * 2 * Math.PI); y += a * Math.sin(h * 2 * Math.PI); sum += a; }
  const hue = ((Math.atan2(y, x) / (2 * Math.PI)) + 1) % 1;
  return new THREE.Color().setHSL(hue, Math.min(0.95, 0.2 + sum * 0.7), 0.62);
}

// ---------- parts: each a geometry placed, with its colour; "coat" parts carry the coat and its bands
function maker(g) {
  const parts = [], coat = coatOf(g), hsl = coat.getHSL({});
  const colours = {
    coat, dark: coat.clone().multiplyScalar(0.45), mark: markOf(g), white: new THREE.Color(0xf4f1e6),
    black: new THREE.Color(0x15110c), horn: new THREE.Color(0xd8ccb0),
    warn: new THREE.Color().setHSL((hsl.h + 0.08) % 1, 0.95, 0.55), belly: coat.clone().lerp(new THREE.Color(0xf1ead2), 0.6),
    glow: markOf(g).lerp(new THREE.Color(1, 1, 1), 0.35),
  };
  const put = (geo, colour, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => {
    geo.applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz)),
                                                 new THREE.Vector3(sx, sy, sz)));
    parts.push({ geo, colour });
    return geo;
  };
  const ball = (r, d = 1) => new THREE.IcosahedronGeometry(r, d);
  const cone = (r, h, s = 5) => new THREE.ConeGeometry(r, h, s);
  const tube = (points, radius, colour, taper = true) => {  // a limb along points, thinner toward its tip
    const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
    const geo = new THREE.TubeGeometry(curve, 10, radius, 5, false);
    if (taper) {
      const pos = geo.attributes.position;
      for (let i = 0; i <= 10; i++) {
        const c = curve.getPoint(i / 10), k = 1 - 0.75 * (i / 10);
        for (let j = 0; j <= 5; j++) {
          const v = i * 6 + j;
          pos.setXYZ(v, c.x + (pos.getX(v) - c.x) * k, c.y + (pos.getY(v) - c.y) * k, c.z + (pos.getZ(v) - c.z) * k);
        }
      }
    }
    parts.push({ geo, colour });
  };
  return { parts, colours, put, ball, cone, tube };
}

function eyes(m, g, x, y, z, r, facing = 1) {  // 1-6 eyes by vision width, their size by its reach, on stalks by sharpness
  const n = 1 + Math.round(g.width * 5), size = 0.06 + 0.11 * g.reach, stalk = g.pixels > 0.6;
  for (let k = 0; k < n; k++) {
    const a = n > 1 ? -1 + (2 * k) / (n - 1) : 0;
    const bx = x + facing * r * 0.7 * Math.cos(a * 0.6), by = y + r * 0.45, bz = z + r * 0.8 * Math.sin(a);
    const ty = stalk ? by + 0.3 + 0.12 * (k % 2) : by;
    if (stalk) m.tube([[bx, by - 0.05, bz], [bx + facing * 0.05, (by + ty) / 2, bz], [bx + facing * 0.08, ty, bz]], 0.03, m.colours.dark, false);
    m.put(m.ball(size, 1), m.colours.white, bx + (stalk ? facing * 0.08 : 0), ty, bz);
    m.put(m.ball(size * 0.5, 0), m.colours.black, bx + (stalk ? facing * 0.08 : 0) + facing * size * 0.65, ty, bz);
  }
}

function spots(m, g, centres) {  // calls: glowing spots in its markings' colour
  if (g.calls <= 5) return;
  for (const [x, y, z] of centres) m.put(m.ball(0.05, 0), m.colours.glow, x, y, z);
}

// ---------- water animals: the genes pick among very different swimmers
function swimmer(m, g) {
  const { colours: c } = m, brain = g.brain.reduce((a, b) => a + b, 0) / 3;  // its whole brain, 0..1
  const y = 1.0;
  if (brain > 0.5 && g.speed < 0.25) {  // jellyfish: a see-through bell and trailing threads
    const r = 0.7 + 0.5 * g.reserve;
    m.put(new THREE.SphereGeometry(r, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2), c.coat, 0, y + 1.3, 0);
    const n = 6 + Math.round(10 * g.stamina);
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2, x = Math.cos(a) * r * 0.7, z = Math.sin(a) * r * 0.7;
      m.tube([[x, y + 1.3, z], [x * 1.1, y + 0.6, z * 1.1 + 0.1], [x * 0.9, y - 0.2, z * 0.9 - 0.1], [x, 0.1, z]], 0.03, c.mark);
    }
    spots(m, g, [...Array(8).keys()].map((k) => [Math.cos(k) * r * 0.8, y + 1.4 + 0.25 * Math.sin(k * 2), Math.sin(k) * r * 0.8]));
    eyes(m, g, r * 0.6, y + 1.1, 0, 0.4);
    return "jellyfish";
  }
  if (brain > 0.5) {  // octopus: a mantle over a ring of arms
    const r = 0.7 + 0.35 * g.reserve, n = Math.max(6, Math.round(((g.speed + g.stamina) / 2) * 4) * 2);
    m.put(m.ball(r, 2), c.coat, -0.2, y + r * 0.9, 0, 0, 0, 0.35, 1, 1.35, 1);
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2, len = 1.2 + 1.3 * g.speed, sx = Math.cos(a), sz = Math.sin(a);
      m.tube([[sx * 0.35, y, sz * 0.35], [sx * 0.9, y * 0.5, sz * 0.9], [sx * len, 0.12, sz * len], [sx * (len + 0.5), 0.35, sz * (len + 0.4) + 0.2]], 0.16, c.coat);
    }
    m.put(m.ball(0.55), c.coat, 0.25, y + 0.1, 0);
    spots(m, g, [...Array(8).keys()].map((k) => [-0.2 + Math.cos(k) * r * 0.9, y + r * (0.6 + 0.5 * Math.sin(k * 1.7)), Math.sin(k) * r * 0.9]));
    eyes(m, g, 0.25, y + 0.1, 0, 0.55);
    return "octopus";
  }
  if (g.reserve > 0.7) {  // pufferfish: a round ball, spiky by fear
    const r = 0.75 + 0.4 * g.reserve;
    m.put(m.ball(r, 2), c.coat, 0, y, 0);
    const n = Math.round(10 + 40 * g.fear), up = new THREE.Vector3(0, 1, 0);
    for (let k = 0; k < n; k++) {
      const v = new THREE.Vector3(Math.cos(k * 2.4) * Math.sin(k * 1.3), Math.cos(k * 1.3), Math.sin(k * 2.4) * Math.sin(k * 1.3)).normalize();
      const s = m.cone(0.06, 0.2 + 0.4 * g.fear, 4), q = new THREE.Quaternion().setFromUnitVectors(up, v);
      s.applyQuaternion(q); m.put(s, c.warn, v.x * r, y + v.y * r, v.z * r);
    }
    m.put(m.cone(0.4, 0.6, 3), c.dark, -r - 0.3, y, 0, 0, 0, Math.PI / 2, 0.25, 1, 1);
    eyes(m, g, 0.6, y, 0, 0.6);
    return "pufferfish";
  }
  if (g.stamina > 0.6) {  // eel: a long wavy body
    const n = 6 + Math.round(10 * g.stamina), pts = [];
    for (let i = 0; i < n; i++) pts.push([-2.4 + (4.8 * i) / (n - 1), y - 0.3 + 0.15 * Math.sin(i * 0.9), 0.6 * Math.sin(i * 0.7)]);
    m.tube(pts, 0.28 + 0.15 * g.reserve, c.coat, false);
    m.put(m.cone(0.2, 0.4, 3), c.dark, 0, y + 0.05, 0, 0, 0, 0, 3, 1, 0.2);
    const [hx, hy, hz] = pts[n - 1], hr = 0.35 + 0.25 * brain;
    m.put(m.ball(hr), c.coat, hx, hy, hz);
    if (g.meat > 0.5) m.put(m.cone(0.2, 0.5, 4), c.white, hx + 0.4, hy - 0.1, hz, 0, 0, -Math.PI / 2);
    eyes(m, g, hx, hy, hz, hr);
    return "eel";
  }
  if (g.stealth > 0.5) {  // ray: flat and wide, gliding, a whip tail
    m.put(m.ball(1), c.coat, 0, y * 0.5, 0, 0, 0, 0, 1.1, 0.18, 1.6 + 0.6 * g.speed);
    m.tube([[-1, y * 0.5, 0], [-2, y * 0.6, 0.2], [-3, y * 0.5, -0.1]], 0.06, c.dark);
    eyes(m, g, 0.6, y * 0.5 + 0.05, 0, 0.3);
    return "ray";
  }
  // fish: a long body by speed, deep by reserve, a forked tail, fins; plates by armour, a sword by strike
  const len = 1.2 + 0.6 * g.speed, deep = 0.45 + 0.4 * g.reserve;
  m.put(m.ball(1, 2), c.coat, 0, y, 0, 0, 0, 0, len, deep, 0.35 + 0.2 * g.reserve);
  if (g.grass > 0.1) m.put(m.ball(1), c.belly, 0.1, y - deep * 0.35, 0, 0, 0, 0, len * 0.7, deep * 0.55, 0.3 + 0.2 * g.reserve);
  for (const f of [1, -1]) m.put(m.cone(0.5, 0.8 + 0.4 * g.speed, 3), c.coat, -len - 0.35, y + f * 0.3, 0, 0, 0, Math.PI / 2 + f * 0.6, 0.2, 1, 1);
  m.put(m.cone(0.3, 0.5 + 0.5 * g.fear, 3), g.fear > 0.3 ? c.warn : c.dark, 0, y + deep + 0.2, 0, 0, 0, 0, 2, 1, 0.15);
  for (const s of [1, -1]) m.put(m.cone(0.18, 0.6, 3), c.dark, len * 0.3, y - deep * 0.4, s * 0.4, s * 1.3, 0, 0.8, 0.3, 1, 1);
  for (let k = 0; k < Math.round(g.armour * 6); k++) m.put(m.ball(0.25, 0), c.horn, -len * 0.6 + k * len * 0.25, y + deep * 0.5, 0.3, 0, 0, 0, 1, 1.3, 0.4);
  if (g.strike > 0.5) m.put(m.cone(0.07, 1 + g.strike, 4), c.horn, len + 0.6 + 0.5 * g.strike, y, 0, 0, 0, -Math.PI / 2);
  if (g.kin + g.love > 0.3) m.put(m.ball(1, 0), c.mark, -len * 0.2, y + deep * 0.75, 0, 0, 0, 0, len * 0.4, deep * 0.2, 0.2);
  if (g.hearing > 0.2) for (const s of [1, -1]) m.tube([[len * 0.75, y + deep * 0.3, s * 0.15], [len + 0.2, y + deep * 0.3 - 0.3 * g.hearing, s * 0.3]], 0.025, c.dark);
  spots(m, g, [...Array(6).keys()].map((k) => [-len * 0.6 + k * len * 0.25, y, 0.36]));
  eyes(m, g, len * 0.6, y, 0, deep * 0.8);
  return "fish";
}

// ---------- land animals: segments, limbs, a back, a head
function walker(m, g) {
  const { colours: c } = m, brain = g.brain.reduce((a, b) => a + b, 0) / 3;
  const limbs = Math.round(((g.speed + g.stamina) / 2) * 4) * 2;  // 0..8
  const kind = g.learns > 0.6 ? "tentacle" : g.lungs < 0.4 ? "fin" : "leg";
  const segs = 1 + Math.round(g.stamina * 4), fat = 0.55 + 0.6 * g.reserve, slim = 1 - 0.35 * g.speed;
  const seg = 0.55 * fat, length = segs * seg * 1.5, legLen = kind === "leg" ? 0.35 + 1.4 * g.speed : 0.25;
  const y = legLen + seg * 0.5 * slim;
  const xs = [...Array(segs).keys()].map((i) => -length / 2 + seg * 0.75 + i * seg * 1.5);
  xs.forEach((x, i) => m.put(m.ball(seg * (1 - 0.08 * Math.abs(i - (segs - 1) / 2)), 1), c.coat, x, y, 0, 0, 0, 0, 1.25, slim, 1));
  if (g.grass > 0.1) m.put(m.ball(1), c.belly, (xs[0] + xs[segs - 1]) / 2, y - seg * 0.35 * slim, 0, 0, 0, 0, length * 0.45, seg * 0.45 * (0.5 + g.grass), seg * 0.8);  // grass gut: a pale belly
  if ((g.love + g.kin + g.learns) / 3 > 0.1) m.put(m.ball(1, 0), c.mark, (xs[0] + xs[segs - 1]) / 2, y + seg * slim * 0.75, 0, 0, 0, 0, length * 0.4, seg * 0.2, seg * 0.5);  // markings: a saddle
  for (let p = 0; p < limbs / 2; p++) {
    const x = xs[0] - seg * 0.5 + ((xs[segs - 1] - xs[0] + seg) * (p + 0.5)) / (limbs / 2);
    for (const side of [-1, 1]) {
      if (kind === "leg") m.tube([[x, y - 0.1, side * seg * 0.5], [x + 0.1, y * 0.55 + 0.25, side * (seg * 0.9 + 0.35)], [x - 0.1, 0.02, side * (seg * 0.9 + 0.2)]], 0.09 + 0.05 * (1 - g.speed), c.dark);
      else if (kind === "tentacle") m.tube([[x, y - 0.2, side * seg * 0.5], [x + 0.3, y * 0.4, side * (seg + 0.3)], [x - 0.2, 0.08, side * (seg + 0.8)], [x + 0.2, 0.25, side * (seg + 1.1)]], 0.12, c.coat);
      else m.put(m.cone(0.22, 0.8, 3), c.dark, x, y - 0.15, side * seg * 0.9, side * 1.2, 0, 0.6, 0.3, 1, 1);
    }
  }
  if (g.stamina < 0.7) m.tube([[xs[0] - seg, y, 0], [xs[0] - seg - 0.5, y + 0.3 + 0.4 * g.speed, 0], [xs[0] - seg - 1.0 - 0.4 * g.speed, y + 0.6, 0]], 0.1, c.coat);  // a tail
  if (g.armour > 0.3) m.put(new THREE.SphereGeometry(1, 10, 5, 0, Math.PI * 2, 0, Math.PI / 2), c.dark, (xs[0] + xs[segs - 1]) / 2, y, 0, 0, 0, 0,
                            length * 0.55 + 0.2, seg * (0.6 + 1.2 * g.armour), seg * 1.15);  // a shell
  if (g.fear > 0.1) {  // spikes along the back, in warning colours
    const n = Math.round(2 + 9 * g.fear), top = y + seg * slim * 0.9 + (g.armour > 0.3 ? seg * 0.5 * g.armour : 0);
    for (let k = 0; k < n; k++) m.put(m.cone(0.09, 0.2 + 0.5 * g.fear, 4), c.warn, xs[0] - seg * 0.6 + (k * (length - 0.3)) / n, top, 0);
  }
  const hr = 0.28 + 0.5 * brain, hx = xs[segs - 1] + seg + hr * 0.6, hy = y + seg * 0.3;  // the head: its brain
  m.put(m.ball(hr, 1), c.coat, hx, hy, 0);
  for (let k = 1; k < g.layers; k++) m.put(m.cone(hr * 0.25, hr * (0.4 + 0.5 * (g.brain[k] ?? 0.5)), 3), c.mark, hx - k * hr * 0.35, hy + hr * 0.85, 0, 0, 0, 0.3, 1, 1, 0.3);  // a crest per layer
  if (g.meat > 0.5) m.put(m.cone(hr * 0.45, hr * 0.9, 4), c.white, hx + hr * 0.9, hy - hr * 0.35, 0, 0, 0, -Math.PI / 2);  // a jaw
  if (g.strike > 0.4) for (const side of [-1, 1]) m.put(m.cone(0.08, 0.25 + 0.6 * g.strike, 4), c.horn, hx - hr * 0.1, hy + hr * 0.9, side * hr * 0.4, side * 0.4, 0, -0.5);  // horns
  if (g.strike > 0.6 && kind !== "fin") for (const side of [-1, 1]) {  // claws
    const hand = [hx + 0.5 + 0.4 * g.strike, y - 0.2, side * (seg * 0.6 + 0.3)];
    m.tube([[hx - 0.1, y - 0.1, side * seg * 0.6], [hx + 0.2, y + 0.1, side * (seg * 0.6 + 0.4)], hand], 0.08, c.dark, false);
    for (const jaw of [-1, 1]) m.put(m.cone(0.12, 0.45 + 0.3 * g.strike, 4), c.dark, hand[0] + 0.25, hand[1] + jaw * 0.08, hand[2], 0, 0, -Math.PI / 2 + jaw * 0.35);
  }
  if (g.hearing > 0.1) for (const side of [-1, 1]) {  // antennae, their tips in its markings' colour
    const tip = [hx + 0.2, hy + hr + 0.4 + 0.8 * g.hearing, side * (0.25 + 0.4 * g.hearing)];
    m.tube([[hx, hy + hr * 0.8, side * hr * 0.3], [hx + 0.1, hy + hr + 0.3, side * 0.2], tip], 0.025, c.dark, false);
    m.put(m.ball(0.07, 0), c.mark, ...tip);
  }
  if (g.calls > 2) {  // a frill round the head, in its markings' colour
    const n = Math.round(2 + g.calls);
    for (let k = 0; k < n; k++) {
      const a = -Math.PI * 0.45 + (k * Math.PI * 0.9) / (n - 1);
      m.put(m.cone(0.07, 0.3 + 0.04 * g.calls, 3), c.mark, hx - hr * 0.5, hy + Math.cos(a) * hr, Math.sin(a) * hr, a, 0, 0.3);
    }
  }
  spots(m, g, xs.flatMap((x) => [[x, y + 0.1, seg * 0.95], [x, y + 0.1, -seg * 0.95]]));
  eyes(m, g, hx, hy, 0, hr);
  return "land";
}

// ---------- one body: its parts merged, colours on the corners, about 2 long, on the ground
function colourOf(part, g, bands) {  // learning speed: dark bands across the coat
  return (x) => (part.colour === bands.coat && bands.n > 0 && Math.floor((x - bands.from) / bands.width) % 2 === 1
    ? part.colour.clone().multiplyScalar(0.55) : part.colour);
}
export function beastModel(g, coat = null) {
  const m = maker(g);
  if (coat) { m.colours.coat.copy(coat); m.colours.dark.copy(coat).multiplyScalar(0.45); }
  const plan = g.swim > 0.6 && g.lungs < 0.4 ? swimmer(m, g) : walker(m, g);
  const box = new THREE.Box3();
  for (const p of m.parts) { p.geo.computeBoundingBox(); box.union(p.geo.boundingBox); }
  const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
  const scale = 2 / Math.max(size.x, size.z), bands = { coat: m.colours.coat, n: Math.round(g.learning * 4), from: box.min.x,
    width: size.x / (2 * Math.round(g.learning * 4) + 1) };
  const glass = g.stealth > 0.4, opaque = [], clear = [];
  for (const part of m.parts) {
    const geo = part.geo.index ? part.geo.toNonIndexed() : part.geo;
    geo.deleteAttribute("uv");
    const pos = geo.attributes.position, rgb = new Float32Array(pos.count * 3), paint = colourOf(part, g, bands);
    for (let i = 0; i < pos.count; i++) { const col = paint(pos.getX(i)); rgb.set([col.r, col.g, col.b], i * 3); }
    geo.setAttribute("color", new THREE.BufferAttribute(rgb, 3));
    geo.translate(-centre.x, -box.min.y, -centre.z).scale(scale, scale, scale);
    (glass && (part.colour === m.colours.coat) ? clear : opaque).push(geo);
  }
  const group = new THREE.Group();
  group.add(new THREE.Mesh(mergeGeometries(opaque), bodyMaterial));
  if (clear.length) {
    const see = Math.round((1 - 0.6 * g.stealth) * 10) / 10;
    if (!glassMaterials.has(see)) glassMaterials.set(see, new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.4, transparent: true, opacity: see }));
    group.add(new THREE.Mesh(mergeGeometries(clear), glassMaterials.get(see)));
  }
  group.userData.plan = plan;
  return group;
}

// ---------- what the planet uses: near, a full body for each creature (shared by alike genes); far, a simple body of
// its plan (meat gut and gills in quarters) drawn in one batch per plan, coloured by its coat; every hunger ring in one batch
const models = new Map(), farModels = new Map();
const ringColours = [...Array(11).keys()].map((k) => new THREE.Color().setHSL(0.033 * k, 0.85, 0.5));
function ringColour(energy) { return ringColours[Math.round(clamp01(energy) * 10)]; }  // green full, yellow half, red hungry
function farGeometry(key) {  // a far body of its plan, its coat white so each batch paints its own
  if (!farModels.has(key)) {
    const [meat, swim] = key.split(",");
    farModels.set(key, beastModel({ ...genesOf({}), meat: Number(meat), swim: Number(swim), lungs: 1 - Number(swim) }, new THREE.Color(1, 1, 1)).children[0].geometry);
  }
  return farModels.get(key);
}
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
  key: (c) => keyOf(genesOf(c)),
  make(c) {  // a full body, for a creature near the camera
    const g = genesOf(c), key = keyOf(g);
    if (!models.has(key)) models.set(key, beastModel(g));
    return models.get(key).clone();
  },
  dress(body, c) { body.scale.setScalar(c.radius); },  // a model is about 2 long: drawn at its body's true size
  farKey(c, detail) { const g = genesOf(c); return `${g.meat},${g.swim},${detail}`; },  // detail: far or dot
  farGeometry,
  farMaterial,
  coat: (c) => coatOf(genesOf(c)),
  ringGeometry: new THREE.RingGeometry(0.78, 0.92, 24).rotateX(-Math.PI / 2).scale(1.2, 1.2, 1.2).translate(0, 0.02, 0),
  ringMaterial: new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthWrite: false }),
  ring: (c) => ringColour(c.energy),
};
