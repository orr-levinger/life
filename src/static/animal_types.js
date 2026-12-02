// The animals a creature's genes can look like (the owner, 2026-12-02: "whoever have the genes of T-Rex should look like
// a T-Rex"; "It doesn't have to all be dinosaurs. We can have some mammals. We can have some fish"; "Every gene should
// have an effect on the look. Some big, some bit more small"; docs/superpowers/specs/2026-12-02-animal-types-design.md).
// Each type: its point on the body genes, the brain and family genes it is known by, and its body as shape numbers
// (0..1). A creature's body is the mix of the types nearest its genes, then nudged by every gene. Numbers only: the
// body is built from them in src/static/beasts.js.

const clamp01 = (v) => Math.max(0, Math.min(1, v));

// the genes that place a creature among the types, as genesOf (src/static/beasts.js) gives them: 0..1 shares
export const BODY_GENES = ["big", "speed", "stamina", "reserve", "armour", "strike", "stealth", "gills", "lungs", "meat", "grass"];
const NAMED_WEIGHT = 0.5;  // a brain or family gene a type is known by counts half a body gene
const SPREAD = 0.4;  // how far a type reaches: nearer types weigh most, and the body slides smoothly between them

// a body's shape numbers, each 0..1, and their values where a type says nothing
const BASE = {
  twoLegs: 0, noLegs: 0, sprawl: 0, legLen: 0.5, legThick: 0.4, heelUp: 0.5,  // posture and legs
  bodyLen: 0.5, girth: 0.5, neckLen: 0.2, neckLift: 0.3,  // body and neck
  headLen: 0.5, headDepth: 0.5, snout: 0.3, teeth: 0, beak: 0, ears: 0, noseHorn: 0, browHorns: 0, frill: 0, crest: 0,
  dome: 0, trunk: 0, tusks: 0,  // the head
  plates: 0, sail: 0, shell: 0, studs: 0, backFin: 0,  // the back
  tailLen: 0.5, tailClub: 0, tailSpikes: 0, finUpright: 0, flukeFlat: 0, flippers: 0,  // the tail and fins
  hue: 0.5, grey: 0, pattern: 0,  // the skin: blue (0) … green … olive … brown … rust (1), how grey, stripes or spots
  pouch: 0, eyeSide: 0.5, eyeSize: 0.5, eyeShine: 0, band: 0, glow: 0, faceMarks: 0, knobs: 0, lopsided: 0, veins: 0,  // the small marks
};

const type = (name, point, named, shape) => ({ name, point, named, shape: { ...BASE, ...shape } });
// point: big, speed, stamina, reserve, armour, strike, stealth, gills, lungs, meat, grass
const at = (...v) => Object.fromEntries(BODY_GENES.map((g, i) => [g, v[i]]));

export const TYPES = [
  // ---- dinosaurs
  type("T. rex", at(0.85, 0.35, 0.4, 0.5, 0.1, 0.9, 0.1, 0, 0.7, 1, 0), {},
    { twoLegs: 1, legLen: 0.6, legThick: 0.6, heelUp: 0.8, bodyLen: 0.55, girth: 0.6, neckLen: 0.15, neckLift: 0.4, headLen: 1, headDepth: 0.9, snout: 0.35, teeth: 1, tailLen: 0.75, hue: 0.75, pattern: 0.3 }),
  type("Raptor", at(0.15, 0.95, 0.5, 0.15, 0, 0.5, 0.8, 0, 0.8, 0.9, 0), {},
    { twoLegs: 1, legLen: 0.75, legThick: 0.25, heelUp: 0.9, bodyLen: 0.45, girth: 0.3, neckLen: 0.3, neckLift: 0.5, headLen: 0.6, headDepth: 0.45, snout: 0.6, teeth: 0.7, tailLen: 0.9, hue: 0.8, pattern: 0.7 }),
  type("Spinosaurus", at(0.8, 0.4, 0.5, 0.4, 0.1, 0.6, 0.3, 0.45, 0.6, 0.9, 0), {},
    { twoLegs: 0.8, legLen: 0.45, legThick: 0.45, heelUp: 0.7, bodyLen: 0.8, girth: 0.5, neckLen: 0.3, neckLift: 0.35, headLen: 0.85, headDepth: 0.4, snout: 1, teeth: 0.8, sail: 1, tailLen: 0.8, finUpright: 0.3, hue: 0.65, pattern: 0.3 }),
  type("Sauropod", at(1, 0.15, 0.7, 0.9, 0.1, 0.2, 0, 0, 0.7, 0, 1), {},
    { legLen: 0.8, legThick: 1, heelUp: 0.1, bodyLen: 0.7, girth: 0.85, neckLen: 1, neckLift: 0.7, headLen: 0.2, headDepth: 0.4, snout: 0.3, beak: 0.3, tailLen: 1, hue: 0.35, pattern: 0.2 }),
  type("Ankylosaurus", at(0.55, 0.1, 0.4, 0.6, 1, 0.9, 0.1, 0, 0.6, 0, 0.9), {},
    { legLen: 0.3, legThick: 0.7, heelUp: 0.1, bodyLen: 0.6, girth: 0.9, neckLen: 0.1, neckLift: 0.2, headLen: 0.45, headDepth: 0.35, snout: 0.2, beak: 0.6, browHorns: 0.4, shell: 0.6, studs: 1, tailLen: 0.5, tailClub: 1, hue: 0.55 }),
  type("Stegosaurus", at(0.6, 0.2, 0.4, 0.5, 0.6, 0.5, 0.1, 0, 0.6, 0, 0.9), { fear: 0.9 },
    { legLen: 0.55, legThick: 0.6, heelUp: 0.1, bodyLen: 0.6, girth: 0.7, neckLen: 0.2, neckLift: 0, headLen: 0.25, headDepth: 0.35, snout: 0.35, beak: 0.7, plates: 1, tailLen: 0.6, tailSpikes: 1, hue: 0.4, pattern: 0.3 }),
  type("Triceratops", at(0.65, 0.35, 0.5, 0.6, 0.45, 1, 0.1, 0, 0.6, 0, 0.9), {},
    { legLen: 0.45, legThick: 0.8, heelUp: 0.2, bodyLen: 0.55, girth: 0.85, neckLen: 0.05, neckLift: 0.25, headLen: 0.75, headDepth: 0.6, snout: 0.3, beak: 1, noseHorn: 0.5, browHorns: 1, frill: 1, tailLen: 0.4, hue: 0.55 }),
  type("Parasaurolophus", at(0.55, 0.65, 0.6, 0.4, 0.1, 0.1, 0.2, 0, 0.7, 0, 0.9), { calls: 0.9 },
    { twoLegs: 0.75, legLen: 0.65, legThick: 0.5, heelUp: 0.5, bodyLen: 0.55, girth: 0.6, neckLen: 0.4, neckLift: 0.35, headLen: 0.55, headDepth: 0.4, snout: 0.55, beak: 0.8, crest: 1, tailLen: 0.85, hue: 0.3, pattern: 0.5 }),
  type("Pachycephalosaurus", at(0.3, 0.55, 0.5, 0.3, 0.3, 0.6, 0.2, 0, 0.7, 0.1, 0.8), { neurons: 0.9 },
    { twoLegs: 1, legLen: 0.6, legThick: 0.4, heelUp: 0.7, bodyLen: 0.4, girth: 0.5, neckLen: 0.3, neckLift: 0.5, headLen: 0.45, headDepth: 0.7, snout: 0.2, beak: 0.4, dome: 1, studs: 0.2, tailLen: 0.7, hue: 0.6 }),
  // ---- the sea
  type("Mosasaur", at(0.8, 0.6, 0.6, 0.4, 0.1, 0.7, 0.3, 1, 0.2, 1, 0), {},
    { noLegs: 1, bodyLen: 1, girth: 0.45, neckLen: 0.1, neckLift: 0.05, headLen: 0.7, headDepth: 0.4, snout: 0.7, teeth: 0.8, tailLen: 0.9, finUpright: 0.8, flippers: 0.8, hue: 0.05, pattern: 0.1 }),
  type("Plesiosaur", at(0.6, 0.5, 0.6, 0.4, 0.1, 0.4, 0.3, 0.9, 0.3, 0.9, 0), { reach: 0.9 },
    { noLegs: 1, bodyLen: 0.4, girth: 0.7, neckLen: 0.95, neckLift: 0.3, headLen: 0.3, headDepth: 0.35, snout: 0.5, teeth: 0.6, tailLen: 0.3, flippers: 1, hue: 0.1 }),
  type("Shark", at(0.5, 0.9, 0.7, 0.3, 0, 0.7, 0.5, 1, 0, 1, 0), {},
    { noLegs: 1, bodyLen: 0.75, girth: 0.45, neckLen: 0, headLen: 0.5, headDepth: 0.5, snout: 0.5, teeth: 0.9, backFin: 1, tailLen: 0.6, finUpright: 1, flippers: 0.5, hue: 0, grey: 0.6 }),
  type("Grazing fish", at(0.1, 0.5, 0.4, 0.2, 0, 0, 0.4, 1, 0, 0, 0.9), {},
    { noLegs: 1, bodyLen: 0.3, girth: 0.6, neckLen: 0, headLen: 0.35, headDepth: 0.7, snout: 0.15, beak: 0.3, backFin: 0.6, tailLen: 0.4, finUpright: 0.8, flippers: 0.3, hue: 0.45, pattern: 0.8 }),
  type("Sea turtle", at(0.45, 0.25, 0.7, 0.5, 0.9, 0.1, 0.2, 0.8, 0.4, 0.1, 0.8), {},
    { noLegs: 0.7, legLen: 0.2, bodyLen: 0.4, girth: 0.6, neckLen: 0.3, neckLift: 0.1, headLen: 0.3, headDepth: 0.45, snout: 0.2, beak: 1, shell: 1, tailLen: 0.1, flippers: 1, hue: 0.3, pattern: 0.3 }),
  // ---- the shore
  type("Alligator", at(0.5, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.5, 0.6, 0.9, 0), {},
    { sprawl: 1, legLen: 0.2, legThick: 0.4, heelUp: 0.1, bodyLen: 0.8, girth: 0.45, neckLen: 0.1, neckLift: 0, headLen: 0.8, headDepth: 0.25, snout: 1, teeth: 0.7, studs: 0.8, tailLen: 1, finUpright: 0.2, hue: 0.3, grey: 0.3, pattern: 0.4 }),
  type("Hippo", at(0.75, 0.25, 0.4, 0.9, 0.2, 0.5, 0.1, 0.45, 0.7, 0.1, 0.9), {},
    { legLen: 0.2, legThick: 0.8, heelUp: 0.1, bodyLen: 0.55, girth: 1, neckLen: 0.05, neckLift: 0.45, headLen: 0.65, headDepth: 0.8, snout: 0.2, ears: 0.25, tusks: 0.15, tailLen: 0.1, hue: 0.9, grey: 0.7 }),
  // ---- mammals
  type("Wolf", at(0.3, 0.7, 0.9, 0.3, 0, 0.4, 0.4, 0, 0.7, 0.9, 0.1), { kin: 0.9 },
    { legLen: 0.6, legThick: 0.3, heelUp: 0.9, bodyLen: 0.5, girth: 0.35, neckLen: 0.3, neckLift: 0.45, headLen: 0.45, headDepth: 0.45, snout: 0.55, teeth: 0.25, ears: 0.45, tailLen: 0.5, hue: 0.7, grey: 0.7, pattern: 0.1 }),
  type("Big cat", at(0.4, 0.85, 0.3, 0.3, 0, 0.7, 0.9, 0, 0.6, 1, 0), {},
    { legLen: 0.55, legThick: 0.35, heelUp: 0.9, bodyLen: 0.6, girth: 0.35, neckLen: 0.2, neckLift: 0.4, headLen: 0.4, headDepth: 0.7, snout: 0.15, teeth: 0.3, ears: 0.4, tailLen: 0.75, hue: 0.8, pattern: 0.8 }),
  type("Elephant", at(0.95, 0.2, 0.6, 0.8, 0.2, 0.5, 0, 0, 0.7, 0, 1), { hearing: 0.9, love: 0.9 },
    { legLen: 0.75, legThick: 1, heelUp: 0, bodyLen: 0.5, girth: 0.95, neckLen: 0.05, neckLift: 0.55, headLen: 0.55, headDepth: 0.85, snout: 0.1, ears: 1, trunk: 1, tusks: 0.8, tailLen: 0.2, hue: 0.9, grey: 0.9 }),
  type("Rhino", at(0.7, 0.4, 0.4, 0.6, 0.8, 0.9, 0, 0, 0.6, 0, 0.9), {},
    { legLen: 0.35, legThick: 0.85, heelUp: 0.2, bodyLen: 0.55, girth: 0.85, neckLen: 0.1, neckLift: 0.45, headLen: 0.6, headDepth: 0.55, snout: 0.35, ears: 0.35, noseHorn: 1, studs: 0.3, tailLen: 0.15, hue: 0.9, grey: 0.8 }),
  type("Deer", at(0.3, 0.9, 0.6, 0.2, 0, 0.2, 0.4, 0, 0.7, 0, 0.9), { fear: 0.8, hearing: 0.7 },
    { legLen: 0.8, legThick: 0.15, heelUp: 1, bodyLen: 0.45, girth: 0.35, neckLen: 0.5, neckLift: 0.7, headLen: 0.35, headDepth: 0.4, snout: 0.45, ears: 0.6, browHorns: 0.8, tailLen: 0.1, hue: 0.78, pattern: 0.3 }),
  type("Bear", at(0.7, 0.4, 0.5, 0.8, 0.1, 0.7, 0.2, 0, 0.7, 0.6, 0.5), {},
    { legLen: 0.5, legThick: 0.7, heelUp: 0, bodyLen: 0.5, girth: 0.75, neckLen: 0.15, neckLift: 0.45, headLen: 0.6, headDepth: 0.65, snout: 0.4, teeth: 0.05, ears: 0.35, tailLen: 0.05, hue: 0.95, grey: 0.2 }),
];

const value = (g, k) => (g[k] ?? 0.5);

export function weights(g) {  // each type's weight for genes g: the nearer its point (and its named genes), the heavier; they add to 1
  const raw = TYPES.map((t) => {
    let d = 0;
    for (const k of BODY_GENES) d += (value(g, k) - t.point[k]) ** 2;
    for (const [k, v] of Object.entries(t.named)) d += NAMED_WEIGHT * (value(g, k) - v) ** 2;
    return { name: t.name, d };
  });
  const nearest = Math.min(...raw.map((r) => r.d));  // measured from the nearest: never all weights rounding to 0
  const w = raw.map((r) => Math.exp(-(r.d - nearest) / (SPREAD * SPREAD)));
  const total = w.reduce((a, b) => a + b, 0);
  return raw.map((r, i) => ({ name: r.name, w: w[i] / total }));
}

export function shapeOf(g) {  // the body's shape numbers: the types' mix, then each gene's nudge (big for the body genes, small for the rest)
  const w = weights(g), s = Object.fromEntries(Object.keys(BASE).map((k) => [k, 0]));
  TYPES.forEach((t, i) => { for (const k in s) s[k] += w[i].w * t.shape[k]; });
  const v = (k) => value(g, k), c = (k) => v(k) - 0.5;  // a gene, and how far it is from the middle
  // the body genes: big
  s.legThick += 0.3 * c("big"); s.girth += 0.15 * c("big"); s.headLen -= 0.1 * c("big"); s.neckLen += 0.1 * c("big") * v("grass");
  s.legLen += 0.2 * c("speed"); s.heelUp += 0.2 * c("speed"); s.girth -= 0.1 * c("speed");
  s.bodyLen += 0.2 * c("stamina"); s.tailLen += 0.1 * c("stamina");
  s.girth += 0.25 * c("reserve");
  s.studs += 0.3 * c("armour"); s.shell += 0.1 * c("armour");
  s.teeth += 0.2 * c("strike") * v("meat"); s.noseHorn += 0.15 * c("strike") * v("grass"); s.tailClub += 0.1 * c("strike");
  s.pattern += 0.4 * c("stealth"); s.legLen -= 0.1 * c("stealth");
  s.flippers += 0.3 * c("gills"); s.finUpright += 0.2 * c("gills");
  s.twoLegs += 0.15 * c("lungs") * (1 - s.noLegs);
  s.teeth += 0.2 * c("meat"); s.beak -= 0.2 * c("meat"); s.hue += 0.1 * c("meat");
  s.beak += 0.2 * c("grass"); s.neckLen += 0.1 * c("grass");
  // the brain and family genes: small marks
  s.dome += 0.3 * v("neurons"); s.browHorns += 0.2 * v("layers"); s.ears += 0.3 * c("hearing"); s.pouch += v("calls");
  s.eyeSide += c("width"); s.eyeSize += c("reach"); s.eyeShine += v("pixels"); s.band += v("kin"); s.tailSpikes += 0.2 * v("fear");
  s.glow += v("love"); s.faceMarks += v("learns"); s.tailLen += 0.15 * c("learning"); s.knobs += v("mutations");
  s.lopsided += v("msize"); s.veins += v("healing");
  for (const k in s) s[k] = clamp01(s[k]);
  return s;
}
