// The small animals' look (the owner, 2026-11-28): a critter is a small brown ball with a snout, two ears and four
// tiny legs, like a mouse; a plankton a tiny pale ball with a short tail ("Very basic geometry"). Both face +x. They are
// drawn half as long as the smallest creature ("they should look very small like half the size of the smallest
// animal we have").
import * as THREE from "three";
import { mergeGeometries } from "/static/BufferGeometryUtils.js";

const part = (geo, colour, x, y, z, sx = 1, sy = 1, sz = 1) => {
  const g = geo.toNonIndexed().scale(sx, sy, sz).translate(x, y, z), c = new THREE.Color(colour);
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(g.attributes.position.count * 3).map((_, i) => [c.r, c.g, c.b][i % 3]), 3));
  g.deleteAttribute("uv");
  return g;
};

const critter = (() => {
  const parts = [part(new THREE.IcosahedronGeometry(0.5, 1), 0x8a5a36, 0, 0.55, 0, 1.25, 0.85, 0.9),
                 part(new THREE.ConeGeometry(0.16, 0.35, 6).rotateZ(-Math.PI / 2), 0x6e4426, 0.72, 0.55, 0),
                 part(new THREE.SphereGeometry(0.12, 6, 4), 0xd9a38a, 0.1, 1.0, 0.22),
                 part(new THREE.SphereGeometry(0.12, 6, 4), 0xd9a38a, 0.1, 1.0, -0.22)];
  for (const [x, z] of [[0.3, 0.25], [0.3, -0.25], [-0.3, 0.25], [-0.3, -0.25]])
    parts.push(part(new THREE.CylinderGeometry(0.05, 0.05, 0.3, 5), 0x4a2e1a, x, 0.15, z));
  return mergeGeometries(parts);
})();

const plankton = mergeGeometries([
  part(new THREE.IcosahedronGeometry(0.5, 1), 0xcfe8f0, 0, 0.5, 0),
  part(new THREE.ConeGeometry(0.18, 0.6, 6).rotateZ(Math.PI / 2), 0x9cc9d8, -0.7, 0.5, 0),
]);

export const SMALL_ANIMALS = { critter, plankton };

const LENGTH = Object.fromEntries(Object.entries(SMALL_ANIMALS).map(([kind, geometry]) => {
  geometry.computeBoundingBox();  // each model's own length, nose to tail (+x)
  return [kind, geometry.boundingBox.max.x - geometry.boundingBox.min.x];
}));

// How much to scale a small animal's model so it is as long as the smallest creature's radius (`smallest`, from the
// world's rules): half that creature's length, a creature being drawn 2 radii long.
export function smallAnimalScale(kind, smallest) { return smallest / LENGTH[kind]; }

// Where each food of `now` was in the picture `before` (a small animal, found by its own key), or null (a new one,
// or any other food): the page glides a small animal from there, as it glides a creature (the owner, 2026-11-29).
export function earlierPoints(before, now) {
  const was = new Map((before ? before.foods : []).filter((f) => f.critter && f.key != null).map((f) => [f.key, f.p]));
  return now.foods.map((f) => (f.critter && f.key != null && was.has(f.key) ? was.get(f.key) : null));
}
