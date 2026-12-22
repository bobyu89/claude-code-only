// Ember and spark layer. Every particle is a closed-form function of time, so any frame can be
// rendered on its own, and each one is drawn as the streak it leaves while the shutter is open.
import * as THREE from 'three';

const hash = (n) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };

export function createEmbers(shot, canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.setSize(shot.w, shot.h, false);
  renderer.setClearColor(0x000000, 1);
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const N = 9000, SPARKS = 2100, total = N + SPARKS;
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  const a = new Float32Array(total * 3), b = new Float32Array(total * 3), c = new Float32Array(total * 2);
  geo.setAttribute('p0', new THREE.InstancedBufferAttribute(a, 3));
  geo.setAttribute('p1', new THREE.InstancedBufferAttribute(b, 3));
  geo.setAttribute('info', new THREE.InstancedBufferAttribute(c, 2));   // size in metres, heat
  geo.instanceCount = total;
  const mat = new THREE.ShaderMaterial({
    depthTest: false, depthWrite: false, transparent: true, blending: THREE.AdditiveBlending,
    uniforms: { V0: { value: new THREE.Matrix4() }, V1: { value: new THREE.Matrix4() }, P: { value: new THREE.Matrix4() }, res: { value: new THREE.Vector2(shot.w, shot.h) } },
    vertexShader: `
      attribute vec3 p0, p1; attribute vec2 info; uniform mat4 V0, V1, P; uniform vec2 res;
      varying vec2 uv_; varying float len_, heat_, gain_;
      void main() {
        vec4 a = P * V0 * vec4(p0, 1.), b = P * V1 * vec4(p1, 1.);
        if (info.y <= 0. || a.w < 1. || b.w < 1.) { gl_Position = vec4(2., 2., 2., 1.); return; }
        vec2 A = a.xy / a.w * res * .5, B = b.xy / b.w * res * .5, d = B - A; float L = length(d);
        vec2 u = L > .01 ? d / L : vec2(1., 0.), v = vec2(-u.y, u.x);
        float px = info.x / min(a.w, b.w) * P[1][1] * res.y * .5, r = clamp(px, .75, 9.);
        gain_ = min(1., px / .75) * (2. * r) / (2. * r + L * .55);
        vec2 q = (A + B) * .5 + u * position.x * (L * .5 + r) + v * position.y * r;
        uv_ = vec2(position.x * (L * .5 + r) / r, position.y); len_ = L * .5 / r; heat_ = info.y;
        gl_Position = vec4(q / res * 2., 0., 1.);
      }`,
    fragmentShader: `
      varying vec2 uv_; varying float len_, heat_, gain_;
      void main() {
        float x = max(0., abs(uv_.x) - len_), d = x * x + uv_.y * uv_.y; float g = exp(-d * 3.2) * (1. - smoothstep(.7, 1., d));
        gl_FragColor = vec4(mix(vec3(1., .16, .02), vec3(1., .62, .22), heat_) * g * gain_ * (.25 + heat_), 1.);
      }`,
  });
  const scene = new THREE.Scene(); const m = new THREE.Mesh(geo, mat); m.frustumCulled = false; scene.add(m);
  const cam = new THREE.PerspectiveCamera(shot.vfov, shot.w / shot.h, .5, 5000); cam.updateProjectionMatrix();

  const fires = shot.fires, cum = []; let tot = 0;
  for (const f of fires) { tot += f.size * f.k * (f.horse ? 2.2 : 1); cum.push(tot); }
  const P = Array.from({ length: N }, (_, i) => {
    const r = hash(i + .1) * tot; let j = cum.findIndex((x) => x > r); const f = fires[j], s = f.size;
    const life = 2.6 + 4.5 * hash(i + .7);
    return { f, life, t0: hash(i + .3) * life, x: f.x + (hash(i + .5) - .5) * s * .36, y: f.y + (hash(i + .9) - .5) * s * .3, z: f.z + s * .1 * hash(i + .2),
      up: 7 + 13 * hash(i + .4), wy: 5 + 9 * hash(i + .6), a: 6.28 * hash(i + .8), w: 1.2 + 2.6 * hash(i + .15), amp: .6 + 2.6 * hash(i + .25), size: .05 + .11 * hash(i + .35) ** 3, seed: i };
  });
  const at = (p, t, o) => {
    const e = ((t + p.t0) % p.life + p.life) % p.life, k = e * (1 - .045 * e);
    o[0] = p.x + p.amp * Math.sin(p.w * e + p.a) * Math.min(1, e) + 1.6 * Math.sin(.8 * e + p.a * 2);
    o[1] = p.y + p.wy * k + p.amp * Math.cos(p.w * .83 * e + p.a) * Math.min(1, e);
    o[2] = p.z + p.up * k + .7 * Math.sin(p.w * 1.7 * e);
    return e / p.life;
  };
  const [hx, hy, hz] = [shot.horse[0], shot.horse[1] + 11, shot.horse[2] + 1], T = shot.horse_t1;
  const spark = (i, t, o) => {
    const e = t - T - .03 * hash(i + .91); if (e < 0) return -1;
    const an = 6.283 * hash(i + .11), sp = 9 + 46 * hash(i + .21) ** 1.5, el = .25 + 1.15 * hash(i + .31), life = .5 + 2.0 * hash(i + .41) ** 1.6;
    const dr = (1 - Math.exp(-1.5 * e)) / 1.5;
    o[0] = hx + (hash(i + .51) - .5) * 20 + Math.cos(an) * Math.cos(el) * sp * dr;
    o[1] = hy + (hash(i + .61) - .5) * 14 + Math.sin(an) * Math.cos(el) * sp * dr + 2.5 * e * e * .5;
    o[2] = Math.max(hz, hz + 1 + Math.sin(el) * sp * dr * 1.15 - 2.2 * e * e);
    return e / life;
  };
  const view = (f) => {
    const i = Math.max(0, Math.min(shot.nf - 2, Math.floor(f))), k = f - i, A = shot.cam[i], B = shot.cam[i + 1], pos = A.p.map((v, n) => v + (B.p[n] - v) * k), M = A.m.map((v, n) => v + (B.m[n] - v) * k);
    const w = new THREE.Matrix4().set(M[0], M[3], M[6], pos[0], M[1], M[4], M[7], pos[1], M[2], M[5], M[8], pos[2], 0, 0, 0, 1);
    return w.invert();
  };
  return function render(frame) {
    const sh = .21, t0 = (frame - sh) / shot.fps, t1 = (frame + sh) / shot.fps, o = [0, 0, 0];
    for (let i = 0; i < total; i++) {
      const p = i < N ? P[i] : null; let u = p ? at(p, t0, o) : spark(i, t0, o); const u1u = u; a.set(o, i * 3);
      u = p ? at(p, t1, o) : spark(i, t1, o); b.set(o, i * 3);
      let h = 0; if (u >= 0 && u < 1 && u >= u1u && u1u >= 0) h = Math.min(1, u * 12) * (1 - u) ** .8 * (.65 + .35 * Math.sin(frame * .9 + i));
      c[i * 2] = p ? p.size : .06 + .08 * hash(i + .71); c[i * 2 + 1] = h;
    }
    for (const k of ['p0', 'p1', 'info']) geo.attributes[k].needsUpdate = true;
    mat.uniforms.V0.value.copy(view(frame - sh)); mat.uniforms.V1.value.copy(view(frame + sh)); mat.uniforms.P.value.copy(cam.projectionMatrix);
    renderer.render(scene, cam);
  };
}
