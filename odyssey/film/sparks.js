// Particle layer of a segment: embers, sparks, spray, rain. Every particle is a closed-form function of time and is drawn as the streak
// it leaves while the shutter is open; things in front hide it. Emitters come from the segment's sparks(); see TOOLKIT.md.
import * as THREE from 'three';
const hash = (n) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };
const KIND = {      // life s, speed m/s, up 0..1 share of the speed, gravity, drag, wind, wobble m, size m, colours (cool, hot), gain, loop
  ember: { life: [2.6, 7], speed: 13, up: .95, grav: 0, drag: .05, wind: [0, 9], wob: 1.6, size: [.05, .16], cold: [1, .16, .02], hot: [1, .62, .22], gain: 1, loop: 1 },
  spark: { life: [.5, 2.5], speed: 40, up: .5, grav: 4.4, drag: 1.5, wind: [0, 2.5], wob: 0, size: [.06, .14], cold: [1, .16, .02], hot: [1, .62, .22], gain: 1, loop: 0 },
  spray: { life: [1.2, 3.4], speed: 16, up: .8, grav: 9.8, drag: .25, wind: [0, 0], wob: .15, size: [.05, .22], cold: [.30, .36, .42], hot: [.5, .56, .62], gain: .16, loop: 0 },
  mote: { life: [4, 9], speed: .8, up: .4, grav: 0, drag: 0, wind: [.4, .4], wob: 2.2, size: [.10, .22], cold: [.25, .55, .8], hot: [.7, .9, 1], gain: .7, loop: 1 },
  rain: { life: [1.2, 1.2], speed: 0, up: 0, grav: 0, drag: 0, wind: [5, 3], wob: 0, size: [.05, .09], cold: [.35, .42, .5], hot: [.45, .52, .6], gain: 1.1, loop: 1, fall: 55 } };

export function createSparks(shot, canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true }); renderer.setSize(shot.w, shot.h, false); renderer.setClearColor(0, 1); renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const Q = []; shot.emitters.forEach((e0, k) => { const e = { ...KIND[e0.kind], ...e0 }; for (let i = 0; i < (e.n ?? 500); i++) Q.push([e, k * 7919 + i]); });
  const total = Math.max(1, Q.length), geo = new THREE.InstancedBufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3)); geo.setIndex([0, 1, 2, 0, 2, 3]);
  const buf = (n) => { const a = new THREE.InstancedBufferAttribute(new Float32Array(total * n), n); return a; }, A = { p0: buf(3), p1: buf(3), info: buf(2), col: buf(3) }; for (const k in A) geo.setAttribute(k, A[k]); geo.instanceCount = total;
  const DW = shot.w / 4, DH = shot.h / 4, depth = new THREE.DataTexture(new Float32Array(DW * DH).fill(1e6), DW, DH, THREE.RedFormat, THREE.FloatType); depth.needsUpdate = true;
  const mat = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, transparent: true, blending: THREE.AdditiveBlending,
    uniforms: { V0: { value: new THREE.Matrix4() }, V1: { value: new THREE.Matrix4() }, P: { value: new THREE.Matrix4() }, res: { value: new THREE.Vector2(shot.w, shot.h) }, D: { value: depth } },
    vertexShader: `
      attribute vec3 p0, p1, col; attribute vec2 info; uniform mat4 V0, V1, P; uniform vec2 res; uniform sampler2D D; varying vec2 uv_; varying float len_; varying vec3 c_;
      void main() {
        vec4 a = P * V0 * vec4(p0, 1.), b = P * V1 * vec4(p1, 1.); vec2 m = (a.xy / a.w + b.xy / b.w) * .25 + .5;
        if (info.y <= 0. || a.w < 1. || b.w < 1. || a.w > texture2D(D, vec2(m.x, 1. - m.y)).r + .6) { gl_Position = vec4(2., 2., 2., 1.); return; }
        vec2 A = a.xy / a.w * res * .5, B = b.xy / b.w * res * .5, d = B - A; float L = length(d); vec2 u = L > .01 ? d / L : vec2(1., 0.), v = vec2(-u.y, u.x);
        float px = info.x / min(a.w, b.w) * P[1][1] * res.y * .5, r = clamp(px, .75, 9.); vec2 q = (A + B) * .5 + u * position.x * (L * .5 + r) + v * position.y * r;
        c_ = col * info.y * min(1., px / .75) * (2. * r) / (2. * r + L * .55); uv_ = vec2(position.x * (L * .5 + r) / r, position.y); len_ = L * .5 / r; gl_Position = vec4(q / res * 2., 0., 1.);
      }`,
    fragmentShader: `varying vec2 uv_; varying float len_; varying vec3 c_; void main() { float x = max(0., abs(uv_.x) - len_), d = x * x + uv_.y * uv_.y; gl_FragColor = vec4(c_ * exp(-d * 3.2) * (1. - smoothstep(.7, 1., d)), 1.); }` });
  const scene = new THREE.Scene(), m = new THREE.Mesh(geo, mat); m.frustumCulled = false; scene.add(m);
  const at = (e, i, t, o) => {      // position at time t; returns age 0..1 or -1
    const h = (k) => hash(i + k), life = e.life[0] + (e.life[1] - e.life[0]) * h(.7) ** 1.4, t0 = e.t0 ?? -1e3; let u = t - t0 - (e.over ?? .12) * (e.loop ? life / (e.over ?? .12) : 1) * h(.3); if (u < 0 || t > (e.t1 ?? 1e9) + life) return -1; if (e.loop) u %= life; if (u > life) return -1;
    const a = 6.2832 * h(.11), s = e.spread ?? 3, r = Math.sqrt(h(.5)) * s, b = 6.2832 * h(.9), v = e.speed * (.35 + .65 * h(.21)), el = Math.asin(Math.min(1, e.up * (.55 + .45 * h(.31)) + (e.up > .9 ? .25 : 0))), dr = e.drag > 0 ? (1 - Math.exp(-e.drag * u)) / e.drag : u, w = e.wob * Math.min(1, u), f = 1.2 + 2.6 * h(.15);
    o[0] = e.at[0] + r * Math.cos(b) + Math.cos(a) * Math.cos(el) * v * dr + e.wind[0] * u + w * Math.sin(f * u + a); o[1] = e.at[1] + r * Math.sin(b) + Math.sin(a) * Math.cos(el) * v * dr + e.wind[1] * u + w * Math.cos(f * .83 * u + a);
    o[2] = e.at[2] + (e.fall ? (e.height ?? 60) * h(.61) - e.fall * (u - life / 2) : Math.sin(el) * v * dr - .5 * e.grav * u * u + .4 * w * Math.sin(f * 1.7 * u)); return u / life; };
  return function render(k) {
    const c = shot.pictures[k], sh = .21, t = c.t, o = [0, 0, 0];
    Q.forEach(([e, i], n) => { const a = at(e, i, t - sh / shot.fps, o); A.p0.array.set(o, n * 3); const b = at(e, i, t + sh / shot.fps, o); A.p1.array.set(o, n * 3); const ok = (e.shot ?? c.shot) === c.shot && a >= 0 && b > a && !(e.grav && o[2] < e.at[2] - .5);
      const hot = hash(i + .77); A.info.array[n * 2] = e.size[0] + (e.size[1] - e.size[0]) * hash(i + .35) ** 3; A.info.array[n * 2 + 1] = ok ? Math.min(1, b * 12) * (1 - b) ** .8 * (.65 + .35 * Math.sin(t * 21 + i)) * e.gain * (.25 + hot) : 0; for (let q = 0; q < 3; q++) A.col.array[n * 3 + q] = e.cold[q] + (e.hot[q] - e.cold[q]) * hot; });
    for (const q in A) A[q].needsUpdate = true; if (c.depth) { depth.image.data.set(c.depth); depth.needsUpdate = true; }
    const view = (M) => new THREE.Matrix4().set(M[0], M[3], M[6], M[9], M[1], M[4], M[7], M[10], M[2], M[5], M[8], M[11], 0, 0, 0, 1).invert(), U = mat.uniforms; U.V0.value.copy(view(c.m0)); U.V1.value.copy(view(c.m1));
    const pc = new THREE.PerspectiveCamera(c.vfov, shot.w / shot.h, .5, 5000); pc.updateProjectionMatrix(); U.P.value.copy(pc.projectionMatrix); renderer.render(scene, pc); };
}
