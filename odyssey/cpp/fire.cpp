// 3D fire and smoke solver: buoyant combustion plume in a sheared cross-wind on a MAC-free
// collocated grid, MacCormack advection, vorticity confinement and red-black SOR projection.
// Writes per-frame RGBA8 volumes: soot density, flame temperature, fire glow, sky visibility.
#include "fft.hpp"
#include "shot.hpp"
#include <cstring>
#include <random>
const int NX = 96, NY = 160, NZ = 128; const size_t N = (size_t)NX * NY * NZ;
using Vf = std::vector<float>;
inline size_t ID(int i, int j, int k) { return ((size_t)k * NY + j) * NX + i; }
inline float samp(const Vf& v, float x, float y, float z) {
  x = std::min(std::max(x, 0.f), NX - 1.001f); y = std::min(std::max(y, 0.f), NY - 1.001f); z = std::min(std::max(z, 0.f), NZ - 1.001f);
  int i = x, j = y, k = z; x -= i; y -= j; z -= k; const float* q = &v[ID(i, j, k)]; const size_t Y = NX, Z = (size_t)NX * NY;
  float a = (q[0] * (1 - x) + q[1] * x) * (1 - y) + (q[Y] * (1 - x) + q[Y + 1] * x) * y, b = (q[Z] * (1 - x) + q[Z + 1] * x) * (1 - y) + (q[Z + Y] * (1 - x) + q[Z + Y + 1] * x) * y;
  return a * (1 - z) + b * z;
}
template <class F> void cells(F f) { parfor(NZ, [&](int k) { for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) f(i, j, k, ID(i, j, k)); }); }
Vf u(N), v(N), w(N), T(N), D(N), p(N), dv(N), t1(N), t2(N), nu(N), nv(N), nw(N), cx(N), cy(N), cz(N), cm(N);
float wind(int k) { return 5.5f + 7.5f * powf((k + .5f) / NZ, .6f); }   // cells per second scale below
void adv(const Vf& q, Vf& o, float dt, bool mac) {
  cells([&](int i, int j, int k, size_t c) { t1[c] = samp(q, i - dt * u[c], j - dt * v[c], k - dt * w[c]); });
  if (!mac) { o.swap(t1); return; }
  cells([&](int i, int j, int k, size_t c) {
    float x = i - dt * u[c], y = j - dt * v[c], z = k - dt * w[c], back = samp(t1, i + dt * u[c], j + dt * v[c], k + dt * w[c]), r = t1[c] + .5f * (q[c] - back);
    int a = std::min(std::max((int)x, 0), NX - 2), b = std::min(std::max((int)y, 0), NY - 2), d = std::min(std::max((int)z, 0), NZ - 2); float lo = 1e9, hi = -1e9;
    for (int n = 0; n < 8; n++) { float e = q[ID(a + (n & 1), b + (n >> 1 & 1), d + (n >> 2))]; lo = std::min(lo, e); hi = std::max(hi, e); }
    t2[c] = std::min(hi, std::max(lo, r)); });
  o.swap(t2);
}
int main(int argc, char** argv) {
  std::string out = std::string(argv[1]) + "/fire"; int frames = argc > 2 ? atoi(argv[2]) : 336, warm = argc > 3 ? atoi(argv[3]) : 130;
  std::mt19937 g(4); std::uniform_real_distribution<float> U; const float dt = 1.f / 24; FILE* heat = fopen((out + "/heat.txt").c_str(), "w");
  struct S { float x, y, r, ph, f; }; std::vector<S> src; for (int i = 0; i < 9; i++) src.push_back({NX * .5f + (U(g) - .5f) * 26, 30 + (U(g) - .5f) * 22, 3.2f + 4.5f * U(g), 6.28f * U(g), .5f + 1.3f * U(g)});
  cells([&](int, int, int k, size_t c) { v[c] = wind(k); });
  for (int fr = -warm; fr < frames; fr++) {
    float t = fr * dt;
    // combustion source
    for (int k = 0; k < 5; k++) for (int j = 0; j < NY; j++) for (int i = 0; i < NX; i++) { float a = 0; for (auto& s : src) { float X = i - s.x - 1.6f * sinf(t * s.f * 2 + s.ph), Y = j - s.y - 1.6f * cosf(t * s.f * 1.7f + s.ph), q = 1 - (X * X + Y * Y) / (s.r * s.r); if (q > 0) a = std::max(a, sqrtf(q) * (.72f + .28f * sinf(t * 7 * s.f + s.ph * 3))); }
      if (a > 0) { size_t c = ID(i, j, k); a *= .75f + .5f * U(g); T[c] = std::max(T[c], a * 1.15f); D[c] = std::max(D[c], .35f * a); w[c] += a * 9 * dt * 10; } }
    // vorticity confinement
    cells([&](int i, int j, int k, size_t c) { if (i < 1 || j < 1 || k < 1 || i > NX - 2 || j > NY - 2 || k > NZ - 2) { cx[c] = cy[c] = cz[c] = cm[c] = 0; return; } const size_t Y = NX, Z = (size_t)NX * NY;
      cx[c] = .5f * (w[c + Y] - w[c - Y] - v[c + Z] + v[c - Z]); cy[c] = .5f * (u[c + Z] - u[c - Z] - w[c + 1] + w[c - 1]); cz[c] = .5f * (v[c + 1] - v[c - 1] - u[c + Y] + u[c - Y]); cm[c] = sqrtf(cx[c] * cx[c] + cy[c] * cy[c] + cz[c] * cz[c]); });
    cells([&](int i, int j, int k, size_t c) { if (i < 2 || j < 2 || k < 1 || i > NX - 3 || j > NY - 3 || k > NZ - 3) return; const size_t Y = NX, Z = (size_t)NX * NY;
      float X = cm[c + 1] - cm[c - 1], Yy = cm[c + Y] - cm[c - Y], Zz = k > 1 ? cm[c + Z] - cm[c - Z] : 0, l = 1 / (sqrtf(X * X + Yy * Yy + Zz * Zz) + 1e-3f); X *= l; Yy *= l; Zz *= l; float e = 5.5f * dt * std::min(1.f, D[c] * 3 + T[c]);
      u[c] += e * (Yy * cz[c] - Zz * cy[c]); v[c] += e * (Zz * cx[c] - X * cz[c]); w[c] += e * (X * cy[c] - Yy * cx[c]) + dt * (58 * T[c] + 2.6f * D[c]);
      float rel = 1 - expf(-dt * .22f); v[c] += (wind(k) - v[c]) * rel; });
    adv(u, nu, dt, false); adv(v, nv, dt, false); adv(w, nw, dt, false); u.swap(nu); v.swap(nv); w.swap(nw);
    cells([&](int i, int j, int k, size_t c) { if (k == 0) w[c] = 0; if (j < 2) { u[c] = 0; w[c] = 0; v[c] = wind(k); } if (i == 0 || i == NX - 1) u[c] *= .5f; });
    cells([&](int i, int j, int k, size_t c) { if (i < 1 || j < 1 || k < 1 || i > NX - 2 || j > NY - 2 || k > NZ - 2) { dv[c] = 0; return; } const size_t Y = NX, Z = (size_t)NX * NY; dv[c] = .5f * (u[c + 1] - u[c - 1] + v[c + Y] - v[c - Y] + w[c + Z] - w[c - Z]); });
    for (int it = 0; it < 26; it++) for (int col = 0; col < 2; col++) parfor(NZ, [&](int k) { if (k < 1 || k > NZ - 2) return; const size_t Y = NX, Z = (size_t)NX * NY; for (int j = 1; j < NY - 1; j++) for (int i = 1 + ((j + k + col) & 1); i < NX - 1; i += 2) { size_t c = ID(i, j, k); float dn = k == 1 ? p[c] : p[c - Z]; float r = (p[c - 1] + p[c + 1] + p[c - Y] + p[c + Y] + dn + p[c + Z] - dv[c]) / 6; p[c] += 1.72f * (r - p[c]); } });
    cells([&](int i, int j, int k, size_t c) { if (i < 1 || j < 1 || k < 1 || i > NX - 2 || j > NY - 2 || k > NZ - 2) return; const size_t Y = NX, Z = (size_t)NX * NY; u[c] -= .5f * (p[c + 1] - p[c - 1]); v[c] -= .5f * (p[c + Y] - p[c - Y]); w[c] -= .5f * (p[c + Z] - (k == 1 ? p[c] : p[c - Z])); });
    adv(T, T, dt, true); adv(D, D, dt, true);
    double ht = 0; for (size_t c = 0; c < N; c++) ht += T[c];
    cells([&](int i, int j, int k, size_t c) { float x = T[c], burn = dt * (.55f + 1.9f * x * x); T[c] = std::max(0.f, x - burn * std::min(1.f, x * 4)); D[c] += std::min(x, burn) * (x > .03f ? .55f : 0); D[c] *= 1 - dt * .10f; float edge = std::min(std::min(i, NX - 1 - i), std::min(NY - 1 - j, NZ - 1 - k)) / 6.f; if (edge < 1) { D[c] *= .8f + .2f * std::max(0.f, edge); } });
    if (fr < 0) continue;
    // glow: separable wide blur of emission; sky: transmittance towards a high moon ahead of the plume
    Vf &gl = t1, &sk = t2; cells([&](int, int, int, size_t c) { gl[c] = std::max(0.f, T[c] - .12f); });
    auto blur = [&](int ax, float a) { size_t st = ax == 0 ? 1 : ax == 1 ? NX : (size_t)NX * NY; int len = ax == 0 ? NX : ax == 1 ? NY : NZ, A = ax == 0 ? NY : NX, B = ax == 2 ? NY : NZ;
      parfor(B, [&](int b) { for (int q = 0; q < A; q++) { size_t o = ax == 0 ? ID(0, q, b) : ax == 1 ? ID(q, 0, b) : ID(q, b, 0); float s = 0; for (int i = 0; i < len; i++) { float& r = gl[o + i * st]; s = s * a + r * (1 - a); r = s; } s = 0; for (int i = len - 1; i >= 0; i--) { float& r = gl[o + i * st]; s = s * a + r * (1 - a); r = s; } } }); };
    for (int n = 0; n < 2; n++) for (int ax = 0; ax < 3; ax++) blur(ax, .86f);
    for (int k = NZ - 1; k >= 0; k--) parfor(NY, [&](int j) { for (int i = 0; i < NX; i++) { float od = k == NZ - 1 ? 0 : samp(sk, i + .25f, j + .55f, k + 1); sk[ID(i, j, k)] = od + D[ID(i, j, k)]; } });
    std::vector<uint8_t> o(N * 4); cells([&](int, int, int, size_t c) { auto q = [](float x) { return (uint8_t)(255 * std::min(1.f, std::max(0.f, x))); }; o[c * 4] = q(sqrtf(std::max(0.f, D[c]) / 2)); o[c * 4 + 1] = q(T[c] / 1.2f); o[c * 4 + 2] = q(sqrtf(gl[c] * 6)); o[c * 4 + 3] = q(expf(-sk[c] * .22f)); });
    char n[32]; snprintf(n, 32, "/%04d.vol", fr); dump(out + n, o.data(), o.size()); fprintf(heat, "%f\n", ht);
    if (fr % 48 == 0) std::cerr << "fire frame " << fr << " heat " << ht << std::endl;
  }
  fclose(heat);
}
