// Volumetric pass: ray-marches the simulated fires, a drifting smoke canopy, impact dust and
// ground haze against the depth buffer rendered by Blender. Output: premultiplied RGB + transmittance.
#include "fft.hpp"
#include "shot.hpp"
#include <algorithm>
#include <array>
#include <fcntl.h>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
const int NX = 96, NY = 160, NZ = 128, SRCY = 30;
struct V3 { float x, y, z; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 mul(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
// ---- tileable fractal noise volume
const int M = 128; std::vector<float> noiseV;
static void buildNoise() {
  noiseV.assign((size_t)M * M * M, 0); float amp = 1, tot = 0;
  for (int o = 0, c = 4; o < 5; o++, c *= 2, amp *= .55f) {
    std::mt19937 g(100 + o); std::normal_distribution<float> n; std::vector<V3> gr((size_t)c * c * c); for (auto& v : gr) { v = {n(g), n(g), n(g)}; float l = 1 / std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z + 1e-6f); v = v * l; }
    tot += amp; parfor(M, [&, c, amp](int k) { for (int j = 0; j < M; j++) for (int i = 0; i < M; i++) { float x = (float)i * c / M, y = (float)j * c / M, z = (float)k * c / M; int a = x, b = y, d = z; x -= a; y -= b; z -= d; auto f = [](float t) { return t * t * t * (t * (t * 6 - 15) + 10); };
      float s = 0; for (int q = 0; q < 8; q++) { int A = q & 1, B = q >> 1 & 1, D = q >> 2; const V3& e = gr[((size_t)((d + D) % c) * c + (b + B) % c) * c + (a + A) % c]; s += (A ? f(x) : 1 - f(x)) * (B ? f(y) : 1 - f(y)) * (D ? f(z) : 1 - f(z)) * (e.x * (x - A) + e.y * (y - B) + e.z * (z - D)); }
      noiseV[((size_t)k * M + j) * M + i] += amp * s * 1.6f; } });
  }
}
inline float noise(float x, float y, float z) {   // period 1
  x = (x - floorf(x)) * M; y = (y - floorf(y)) * M; z = (z - floorf(z)) * M; int i = x, j = y, k = z; x -= i; y -= j; z -= k; i &= M - 1; j &= M - 1; k &= M - 1; int I = (i + 1) & (M - 1), J = (j + 1) & (M - 1), K = (k + 1) & (M - 1);
  auto q = [&](int a, int b, int c) { return noiseV[((size_t)c * M + b) * M + a]; };
  return ((q(i, j, k) * (1 - x) + q(I, j, k) * x) * (1 - y) + (q(i, J, k) * (1 - x) + q(I, J, k) * x) * y) * (1 - z) + ((q(i, j, K) * (1 - x) + q(I, j, K) * x) * (1 - y) + (q(i, J, K) * (1 - x) + q(I, J, K) * x) * y) * z;
}
struct Vol { const uint8_t* d = nullptr; };
inline void vsamp(const uint8_t* d, float x, float y, float z, float* o) {
  int i = x, j = y, k = z; x -= i; y -= j; z -= k; const uint8_t* q = d + (((size_t)k * NY + j) * NX + i) * 4; const size_t Y = NX * 4, Z = (size_t)NX * NY * 4;
  for (int c = 0; c < 4; c++, q++) o[c] = (((q[0] * (1 - x) + q[4] * x) * (1 - y) + (q[Y] * (1 - x) + q[Y + 4] * x) * y) * (1 - z) + ((q[Z] * (1 - x) + q[Z + 4] * x) * (1 - y) + (q[Z + Y] * (1 - x) + q[Z + Y + 4] * x) * y) * z) * (1 / 255.f);
}
inline V3 flame(float T) {   // soot black-body ramp, linear RGB
  float a = std::max(0.f, T - .10f) / .9f, i = a * a * (3 - 2 * std::min(a, 1.f)); return {i * 13.f, i * (1.6f + 4.2f * a), i * (.10f + 1.5f * a * a)};
}
int main(int argc, char** argv) {
  std::string dir = argv[1]; int f0 = atoi(argv[2]), f1 = atoi(argv[3]), st = argc > 4 ? atoi(argv[4]) : 1; int ds = argc > 5 ? atoi(argv[5]) : 1; Shot S(dir); buildNoise();
  std::vector<const uint8_t*> vol; for (int i = 0;; i++) { char n[32]; snprintf(n, 32, "/fire/%04d.vol", i); int fd = open((dir + n).c_str(), O_RDONLY); if (fd < 0) break; struct stat s; fstat(fd, &s); vol.push_back((const uint8_t*)mmap(0, s.st_size, PROT_READ, MAP_SHARED, fd, 0)); close(fd); }
  if (vol.empty()) { std::cerr << "no fire volumes\n"; return 1; }
  std::vector<float> heat; { std::ifstream h(dir + "/fire/heat.txt"); float v; while (h >> v) heat.push_back(v); double m = 0; for (float x : heat) m += x; m /= heat.size(); for (float& x : heat) x /= m; }
  // fire glow field used to light canopy and haze from below
  const int GX = 96, GY = 128, GZ = 20; const float gx0 = -300, gy0 = -260, gdx = 6.4f, gdz = 14; std::vector<float> glow((size_t)GX * GY * GZ);
  parfor(GZ, [&](int k) { for (int j = 0; j < GY; j++) for (int i = 0; i < GX; i++) { float s = 0; for (auto& q : S.fire) { float x = gx0 + i * gdx - q.x, y = gy0 + j * gdx - q.y - q.size * .1f, z = k * gdz - q.z - q.size * .15f; s += q.k * q.size * q.size / (x * x + y * y + z * z + q.size * q.size * .35f); } glow[((size_t)k * GY + j) * GX + i] = s; } });
  auto G = [&](V3 p) { float x = (p.x - gx0) / gdx, y = (p.y - gy0) / gdx, z = p.z / gdz; x = std::min(std::max(x, 0.f), GX - 1.01f); y = std::min(std::max(y, 0.f), GY - 1.01f); z = std::min(std::max(z, 0.f), GZ - 1.01f); int i = x, j = y, k = z; x -= i; y -= j; z -= k; const float* q = &glow[((size_t)k * GY + j) * GX + i]; const int Y = GX, Z = GX * GY;
    return ((q[0] * (1 - x) + q[1] * x) * (1 - y) + (q[Y] * (1 - x) + q[Y + 1] * x) * y) * (1 - z) + ((q[Z] * (1 - x) + q[Z + 1] * x) * (1 - y) + (q[Z + Y] * (1 - x) + q[Z + Y + 1] * x) * y) * z; };
  const V3 MOON{.040f, .052f, .072f}, FIRE{1.0f, .36f, .085f}, SKY{.010f, .013f, .019f}; int W = S.w / ds, H = S.h / ds;
  for (int fr = f0; fr < f1; fr += st) {
    float t = (float)fr / S.fps; const Cam& C = S.cam[fr]; std::vector<float> dep((size_t)W * H, 1e6f); char n[40];
    { snprintf(n, 40, "/depth/%04d.f32", fr); FILE* f = fopen((dir + n).c_str(), "rb"); if (f) { if (fread(dep.data(), 4, dep.size(), f) != dep.size()) std::cerr << "short depth\n"; fclose(f); } }
    auto canopy = [&](V3 p) {
      float z = p.z, m = sstep(108, 160, z) * (1 - sstep(190, 268, z)); if (m <= 0) return 0.f; float dy = p.y - 34 - (z - 100) * .75f, dx = p.x; float r = dx * dx / (150.f * 150.f) + dy * dy / (175.f * 175.f); m *= 1 - sstep(.35f, 1.25f, r); if (m <= 0) return 0.f;
      float s = 1 / 260.f, a = p.x * s, b = (p.y - 13.f * t) * s, c = (z - 5.f * t) * s; float w = noise(a * .5f + .3f, b * .5f, c * .5f + .02f * t); float d = noise(a + .22f * w, b + .3f * w, c - .2f * w) + .42f * noise(a * 3.1f + .2f, b * 3.1f - .05f * t, c * 3.1f) ; return m * sstep(.10f, .66f, d) * .034f; };
    float tau = t - 2.0f;
    auto dust = [&](V3 p) { if (tau < 0 || tau > 6) return 0.f; float x = p.x - S.fire.back().x, y = p.y - S.fire.back().y - tau * 2.5f, z = p.z - S.fire.back().z; float R = 9 + 27 * (1 - expf(-2.4f * tau)), h = 2.5f + 8 * (1 - expf(-1.1f * tau)); float r = std::hypot(x, y * .85f) / R; if (r > 1.35f || z > h * 2.2f) return 0.f;
      float ns = noise(p.x * .021f, p.y * .021f, p.z * .03f - t * .05f) + .6f * noise(p.x * .06f, p.y * .06f, p.z * .06f - t * .1f); float e = expf(-powf((r - .76f) / .25f, 2)) * expf(-z * z / (h * h)); return std::max(0.f, e * (.85f + 2.1f * ns)) * .075f * expf(-tau * .95f) * sstep(0, .12f, tau); };
    struct Inst { const uint8_t* d; V3 o; float cell, co, si, k; int mir; float gain, soot; }; std::vector<Inst> I;
    // the horse carries small flames on its charred patches; they ride the topple but always burn upwards
    { const Fire& q = S.fire.back(); float hx = q.x + 1, hy = q.y - 11, a = 0; const float T0 = .55f, T1 = 2.f;
      if (t > T0) a = t < T1 ? 90 * powf((t - T0) / (T1 - T0), 2.6f) : 90 - 5.5f * expf(-(t - T1) * 6) * fabsf(sinf((t - T1) * 11)); a *= M_PI / 180;
      const float P[6][5] = {{-5.6f, -1.3f, 14.0f, 8.0f, 11}, {-1.2f, -1.8f, 13.8f, 5.5f, 47}, {5.6f, -1.6f, 15.6f, 6.5f, 90}, {-7.6f, -2.2f, 10.2f, 5.0f, 140}, {2.9f, -2.6f, 9.6f, 4.6f, 200}, {10.6f, -.7f, 18.2f, 3.6f, 250}};
      for (auto& e : P) { float y = e[1] - 4.1f; int f = (fr + (int)e[4]) % vol.size(); I.push_back({vol[f], {hx + e[0], hy + 4.1f + y * cosf(a) + e[2] * sinf(a), S.ground(hx, hy + 8) + .25f - y * sinf(a) + e[2] * cosf(a) - .5f}, e[3] / NX, 1, 0, .62f, (int)e[4] & 1, heat[f], .5f}); } }
    for (auto& q : S.fire) { if (q.horse) continue; float a = q.rot * M_PI / 180; float k = q.k; I.push_back({vol[(fr + q.off) % vol.size()], {q.x, q.y, q.z}, q.size / NX, cosf(a), sinf(a), k, q.mir, heat[(fr + q.off) % heat.size()], 1.f}); }
    float asp = (float)W / H, tx = S.sensor / 2 / S.lens, ty = tx / asp; std::vector<float> out((size_t)W * H * 4);
    parfor(H * 4, [&](int jq) { int j = jq / 4; std::mt19937 rg(fr * 7919 + jq); std::uniform_real_distribution<float> U; for (int i = W * (jq % 4) / 4; i < W * (jq % 4 + 1) / 4; i++) {
      float cx = ((i + .5f) / W * 2 - 1) * tx, cy = (1 - (j + .5f) / H * 2) * ty; V3 d{C.r[0] * cx + C.u[0] * cy - C.b[0], C.r[1] * cx + C.u[1] * cy - C.b[1], C.r[2] * cx + C.u[2] * cy - C.b[2]}; float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z); d = d * (1 / len);
      V3 o{C.p[0], C.p[1], C.p[2]}; float tm = std::min(dep[(size_t)j * W + i] * len, 6000.f); if (d.z < 0) tm = std::min(tm, -(o.z + 3) / d.z);
      struct Seg { const Inst* q; V3 lo, ld; float a, b; }; std::array<Seg, 24> sg; int ns = 0;
      for (auto& q : I) { V3 r{o.x - q.o.x, o.y - q.o.y, o.z - q.o.z}; float ic = 1 / q.cell; V3 lo{(r.x * q.co + r.y * q.si) * ic, (-r.x * q.si + r.y * q.co) * ic, r.z * ic}, ld{(d.x * q.co + d.y * q.si) * ic, (-d.x * q.si + d.y * q.co) * ic, d.z * ic}; if (q.mir) { lo.x = -lo.x; ld.x = -ld.x; } lo.x += NX / 2; lo.y += SRCY;
        float a = 0, b = tm; for (int c = 0; c < 3; c++) { float O = (&lo.x)[c], D = (&ld.x)[c], hi = (c == 0 ? NX : c == 1 ? NY : NZ) - 1.02f; float iv = 1 / (fabsf(D) < 1e-7f ? 1e-7f : D), p0 = (0.f - O) * iv, p1 = (hi - O) * iv; if (p0 > p1) std::swap(p0, p1); a = std::max(a, p0); b = std::min(b, p1); }
        if (a < b && ns < 24) sg[ns++] = {&q, lo, ld, a, b}; }
      float tr = 1; V3 L{0, 0, 0}; float jit = U(rg), s = jit * 1.4f;
      while (s < tm && tr > .015f) {
        V3 p = o + d * s; bool in = false; float nxt = tm, fine = 1.25f; for (int c = 0; c < ns; c++) { if (s >= sg[c].a && s < sg[c].b) { in = true; fine = std::min(fine, std::max(.22f, 4.5f * sg[c].q->cell)); } else if (s < sg[c].a) nxt = std::min(nxt, sg[c].a); }
        float step = in ? fine : p.z > 105 && p.z < 270 && p.y < 460 ? 4.5f : p.z < 60 && p.y < 340 ? 6 : std::max(6.f, .06f * s); if (!in) step = std::min(step, std::max(.4f, nxt - s + .02f)); if (tau > 0 && tau < 6 && p.z < S.fire.back().z + 26 && std::hypot(p.x - S.fire.back().x, p.y - S.fire.back().y) < 60) step = std::min(step, 1.25f); step = std::min(step, std::max(.05f, tm - s));
        float sig = 0; V3 em{0, 0, 0}; V3 sc{0, 0, 0};
        if (in) { float wx = noise(p.x * .045f, p.y * .045f - .22f * t, p.z * .045f - .35f * t), wy = noise(p.x * .045f + .5f, p.y * .045f - .22f * t, p.z * .045f - .35f * t + .37f);
          for (int c = 0; c < ns; c++) { auto& g = sg[c]; if (s < g.a || s >= g.b) continue; V3 l = g.lo + g.ld * s; float am = std::min(2.6f, l.z * .10f); l.x = std::min(std::max(l.x + wx * am, 0.f), NX - 1.02f); l.y = std::min(std::max(l.y + wy * am, 0.f), NY - 1.02f); l.z = std::min(std::max(l.z + (wx - wy) * am, 0.f), NZ - 1.02f);
            float v[4]; vsamp(g.q->d, l.x, l.y, l.z, v); float den = v[0] * v[0] * 2, eg = std::min({l.x, NX - 1.f - l.x, NY - 1.f - l.y, (NZ - 1.f - l.z) * .4f}) / 9.f; eg = std::min(1.f, std::max(0.f, eg)); float sg_ = den * .30f / std::sqrt(g.q->cell / .4f) * eg * std::min(1.f, g.q->k + .1f) * g.q->soot;
            sig += sg_; V3 li = MOON * (v[3] * .9f) + SKY + FIRE * (v[2] * v[2] * 3.0f * g.q->gain); sc = sc + li * sg_; em = em + flame(v[1] * 1.2f) * (g.q->k * .62f * eg / std::sqrt(g.q->cell / .4f)); } }
        float cn = canopy(p); if (cn > 0) { float sh = canopy(p + V3{0, 16, 20}) * 26 + canopy(p + V3{0, 34, 42}) * 34; V3 li = MOON * (.55f * expf(-sh * 1.3f)) + SKY * .5f + mul(FIRE, V3{1.f, .82f, .6f}) * (.055f * G(p) * expf(-std::max(0.f, p.z - 118) / 42)); sc = sc + li * cn; sig += cn; }
        float du = dust(p); if (du > 0) { sc = sc + (FIRE * (.15f * G(p)) + SKY * 2 + V3{.02f, .016f, .012f}) * du; sig += du; }
        { float hz = (p.y < 420 ? .0010f * (1 - sstep(170, 420, p.y)) : 0) * expf(-std::max(0.f, p.z - 25) / 34) + .00007f * expf(-std::max(0.f, p.z) / 60); sc = sc + (FIRE * (.16f * G(p)) + SKY * 1.1f + MOON * .32f) * hz; sig += hz; }
        float at = expf(-sig * step), w = sig > 1e-6f ? (1 - at) / sig : step; L = L + (sc + em) * (tr * w); tr *= at; s += step;
      }
      float* q = &out[((size_t)j * W + i) * 4]; q[0] = L.x; q[1] = L.y; q[2] = L.z; q[3] = tr;
    } });
    snprintf(n, 40, "/vol/%04d.f32", fr); dump(dir + n, out.data(), out.size() * 4); if (fr % 24 == 0) std::cerr << "volume frame " << fr << std::endl;
  }
}
