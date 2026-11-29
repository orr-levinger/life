// Make's body, live (the owner, 2026-11-29: "chaging size here doesnt do anything !", "i want to be able to orbit
// around the creature"): the body at its size (a model is about 2 long × its size, as the world draws it) on a ring as
// wide as the biggest body the world allows, so a small one looks small; drag orbits, the wheel zooms.
import * as THREE from "three";
import { OrbitControls } from "/static/OrbitControls.js";
import { bodyOf } from "/static/beasts.js";

export function makeBodyView(container, height = 560) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.domElement.style.width = "100%"; renderer.domElement.style.height = `${height}px`;
  renderer.domElement.style.display = "block"; renderer.domElement.style.cursor = "grab";
  container.replaceChildren(renderer.domElement);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xe6f0ff, 0x40301c, 1.1));
  const sun = new THREE.DirectionalLight(0xfff0d0, 2.0); sun.position.set(5, 10, 7); scene.add(sun);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 500);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.enablePan = false;
  const ringMaterial = new THREE.MeshBasicMaterial({ color: 0x3a4a5a, side: THREE.DoubleSide });
  let body = null, ring = null, biggest = null;

  const fit = () => {
    const w = renderer.domElement.clientWidth || height;
    renderer.setSize(w, height, false);
    camera.aspect = w / height; camera.updateProjectionMatrix();
  };
  let open = true;
  const close = () => {  // gives the browser its 3D drawing surface back: it keeps about 16 and takes the oldest (the
    // planet's) when more are asked for (the white screen, 2026-11-29); dispose() alone frees the models, not the surface
    if (!open) return;
    open = false;
    controls.dispose(); renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove();
  };
  const frame = () => {
    if (!open) return;
    if (!renderer.domElement.isConnected) return close();  // its place was emptied: nothing left to draw
    fit(); controls.update(); renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);

  return {
    close() { close(); },
    show(c, most) {  // c: the creature's genes (its size among them); most: the biggest size the world allows
      if (body) scene.remove(body);
      body = bodyOf(c); body.scale.setScalar(c.size ?? 1); body.rotation.y = -0.75; scene.add(body);
      if (most !== biggest) {  // the ring and the camera set once for the world's biggest body: kept as the owner turns it
        biggest = most;
        if (ring) scene.remove(ring);
        ring = new THREE.Mesh(new THREE.RingGeometry(most * 1.2, most * 1.28, 96).rotateX(-Math.PI / 2), ringMaterial);
        scene.add(ring);
        camera.position.set(0, most * 2.2, most * 5.6);  // the biggest body and its ring in full
        controls.target.set(0, most * 0.5, 0);
        controls.minDistance = 1; controls.maxDistance = most * 8;
      }
    },
  };
}
