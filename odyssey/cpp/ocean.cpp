// Ocean for the fleet shot: FFT wind sea + dispersive ship wakes (Kelvin pattern emerges from
// the deep-water dispersion relation) + advected foam from hulls, oars, whitecaps and surf.
#include "fft.hpp"
#include "shot.hpp"
#include <algorithm>
#include <cstring>
#include <random>
const float G = 9.81f;
struct Cascade {
  int N; float L; FFT1 f; std::vector<cf> h0; std::vector<float> kx, om; std::vector<cf> a, b;
  std::vector<float> h, dx, dy, J;
  Cascade(int N_, float L_, float V, float wdir, float kmin, float kmax, unsigned seed) : N(N_), L(L_), f(N_), h0(N_ * N_), a(N_ * N_), b(N_ * N_), h(N_ * N_), dx(N_ * N_), dy(N_ * N_), J(N_ * N_) {
    std::mt19937 g(seed); std::normal_distribution<float> n;
    float Lw = V * V / G;
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
      float x = K(i), y = K(j), k = std::hypot(x, y); cf r(n(g), n(g)); if (k < 1e-5f || k < kmin || k >= kmax) continue;
      float c = (x * cosf(wdir) + y * sinf(wdir)) / k, dir = c > 0 ? c * c : .12f * c * c;
      float P = expf(-1 / (k * k * Lw * Lw)) / (k * k * k * k) * dir * expf(-k * k * .0009f);
      h0[j * N + i] = r * sqrtf(P) / L;   // relative units, scaled by the caller
    }
  }
  float K(int i) const { return 2 * M_PI / L * (i < N / 2 ? i : i - N); }
  void scale(float s) { for (auto& v : h0) v *= s; }
  void eval(float t, float chop) {
    parfor(N, [&](int j) { for (int i = 0; i < N; i++) {
      float x = K(i), y = K(j), k = std::hypot(x, y); int q = j * N + i, m = ((N - j) % N) * N + (N - i) % N;
      cf e = std::polar(1.f, sqrtf(G * k) * t), H = h0[q] * std::conj(e) + std::conj(h0[m]) * e;
      cf ik = k > 0 ? cf(0, -1) / k : cf(0);
      a[q] = H; b[q] = ik * x * H + cf(0, 1) * (ik * y * H);
    } });
    fft2(a, N, N, f, f, true); fft2(b, N, N, f, f, true);
    parfor(N * N, [&](int q) { h[q] = a[q].real(); dx[q] = -chop * b[q].real(); dy[q] = -chop * b[q].imag(); });
    float d = N / L / 2;
    parfor(N, [&](int j) { for (int i = 0; i < N; i++) {
      auto X = [&](std::vector<float>& v, int ii, int jj) { return v[((jj + N) % N) * N + (ii + N) % N]; };
      float xx = 1 + (X(dx, i + 1, j) - X(dx, i - 1, j)) * d, yy = 1 + (X(dy, i, j + 1) - X(dy, i, j - 1)) * d, xy = (X(dx, i, j + 1) - X(dx, i, j - 1)) * d;
      J[j * N + i] = xx * yy - xy * xy;
    } });
  }
  float at(const std::vector<float>& v, float x, float y) const {
    float i = x / L * N, j = y / L * N; int a0 = floorf(i), b0 = floorf(j); i -= a0; j -= b0;
    int a = ((a0 % N) + N) % N, b = ((b0 % N) + N) % N, a1 = (a + 1) % N, b1 = (b + 1) % N;
    return (v[b * N + a] * (1 - i) + v[b * N + a1] * i) * (1 - j) + (v[b1 * N + a] * (1 - i) + v[b1 * N + a1] * i) * j;
  }
};
static void tiff8(const std::string& p, const std::vector<uint8_t>& d, int w, int h) {
  std::vector<uint8_t> o(8 + d.size() + 2 + 12 * 9 + 4); o[0] = o[1] = 'I'; o[2] = 42; uint32_t off = 8 + d.size(); memcpy(&o[4], &off, 4);
  for (int j = 0; j < h; j++) memcpy(&o[8 + (size_t)j * w], &d[(size_t)(h - 1 - j) * w], w);   // top row = largest y
  uint8_t* q = &o[off]; *(uint16_t*)q = 9; q += 2;
  auto e = [&](uint16_t tag, uint16_t ty, uint32_t v) { *(uint16_t*)q = tag; *(uint16_t*)(q + 2) = ty; *(uint32_t*)(q + 4) = 1; *(uint32_t*)(q + 8) = v; q += 12; };
  e(256, 4, w); e(257, 4, h); e(258, 3, 8); e(259, 3, 1); e(262, 3, 1); e(273, 4, 8); e(277, 3, 1); e(278, 4, h); e(279, 4, d.size());
  dump(p, o.data(), o.size());
}
// tileable cellular lace: 0 on filaments, 1 in cell centres
static std::vector<float> lace(int n, float dx) {
  auto cells = [&](int c, unsigned seed) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> u; std::vector<float> px(c * c), py(c * c), o(n * n);
    for (int i = 0; i < c * c; i++) { px[i] = u(g); py[i] = u(g); }
    parfor(n, [&](int j) { for (int i = 0; i < n; i++) {
      float X = (float)i / n, Y = (float)j / n, T = 6.2831853f;
      float wx = X + .010f * sinf(T * (3 * Y + 2 * X)) + .006f * sinf(T * (9 * Y - 5 * X)) + .0025f * sinf(T * (31 * Y + 17 * X)) + .0012f * sinf(T * (71 * Y - 53 * X));
      float wy = Y + .010f * sinf(T * (2 * X - 3 * Y) + 1) + .006f * sinf(T * (11 * X + 4 * Y) + 2) + .0025f * sinf(T * (37 * X - 13 * Y)) + .0012f * sinf(T * (67 * X + 59 * Y));
      float x = wx * c + c, y = wy * c + c; int a = floorf(x), b = floorf(y); float f1 = 9, f2 = 9;
      for (int v = -1; v < 2; v++) for (int w = -1; w < 2; w++) { int q = ((b + v) % c) * c + (a + w) % c; float d = std::hypot(a + w + px[q] - x, b + v + py[q] - y); if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) f2 = d; }
      o[j * n + i] = std::min(1.f, (f2 - f1) * 1.7f);
    } });
    return o;
  };
  auto a = cells(int(n * dx / 2.6f), 5), b = cells(int(n * dx / 1.05f), 6), c = cells(int(n * dx / 7.f), 8);
  for (size_t i = 0; i < a.size(); i++) a[i] = .5f * a[i] + .3f * b[i] + .2f * c[i];
  return a;
}
int main(int argc, char** argv) {
  std::string dir = argv[1]; int only = argc > 2 ? atoi(argv[2]) : -1; Shot S(dir); std::string out = dir + "/ocean";
  Cascade A(512, 420, 10.5f, 1.95f, 0, 2 * M_PI / 3.6f, 11), B(512, 47, 10.5f, 1.75f, 2 * M_PI / 3.6f, 1e9, 12);
  A.eval(0, 0); double s2 = 0; for (float v : A.h) s2 += v * v; float k = .46f / sqrt(s2 / A.h.size()); A.scale(k); B.scale(k * 1.5f);
  // waves break where the surface folds hardest: keep the sharpest 2 % of crests
  A.eval(40, 1.15f); auto js = A.J; std::nth_element(js.begin(), js.begin() + js.size() / 50, js.end()); const float brk = js[js.size() / 50]; std::cerr << "breaking threshold " << brk << std::endl;
  // wake grid
  const int WX = 1024, WY = 2048; const float DW = .3f, X0 = -153.6f, Y0 = 170.f; FFT1 fx(WX), fy(WY);
  std::vector<cf> eta((size_t)WX * WY), phi(eta.size()), src(eta.size()), tmp(eta.size()); std::vector<float> wake(eta.size());
  const int FX = 2048, FY = 4096; const float DF = .15f; std::vector<float> F((size_t)FX * FY), F2(F.size()); std::vector<uint8_t> img(F.size());
  const int LN = 1024; auto lc = lace(LN, DF);
  auto kk = [](int i, int n, float d) { return float(2 * M_PI / (n * d) * (i < n / 2 ? i : i - n)); };
  // graded mesh
  std::vector<float> xs, ys;
  for (float x = -190; x <= 190; x += .55f) xs.push_back(x);
  { float d = .55f, x = xs.back(); std::vector<float> e; while (x < 9000) { d *= 1.075f; x += d; e.push_back(x); } std::vector<float> l; for (auto i = e.rbegin(); i != e.rend(); ++i) l.push_back(-*i); xs.insert(xs.begin(), l.begin(), l.end()); xs.insert(xs.end(), e.begin(), e.end()); }
  for (float y = 172; y <= 775; y += .55f) ys.push_back(y);
  { float d = .55f, y = ys.back(); while (y < 14000) { d *= 1.075f; y += d; ys.push_back(y); } }
  int NX = xs.size(), NY = ys.size(); { std::vector<float> g{(float)NX, (float)NY}; g.insert(g.end(), xs.begin(), xs.end()); g.insert(g.end(), ys.begin(), ys.end()); dump(out + "/grid.f32", g.data(), g.size() * 4); }
  std::vector<float> V((size_t)NX * NY * 3);
  FILE* bob = fopen((out + "/ships.txt").c_str(), "w");
  auto shipAt = [&](const Ship& s, float t, float& x, float& y, float& c, float& sn) { float a = s.yaw * M_PI / 180, d = (t - 10) * s.speed; sn = sinf(a); c = cosf(a); x = s.x - sn * d; y = s.y1 + c * d; };
  const int WARM = 14 * S.fps; const float STROKE = 1.55f; float dt = 1.f / S.fps;
  std::vector<int> stroke(S.ship.size(), -1); std::mt19937 rg(3); std::uniform_real_distribution<float> U;
  for (int fr = -WARM; fr < S.nf; fr++) {
    float t = fr * dt; float ramp = sstep(-WARM * dt, -WARM * dt + 4, t);
    std::fill(src.begin(), src.end(), cf(0));
    for (int sub = 0; sub < 2; sub++) for (auto& s : S.ship) {
      float x, y, c, sn; shipAt(s, t + sub * dt / 2, x, y, c, sn); float R = 24 * s.s; int i0 = (x - R - X0) / DW, i1 = (x + R - X0) / DW, j0 = (y - R - Y0) / DW, j1 = (y + R - Y0) / DW;
      for (int j = std::max(0, j0); j < std::min(WY, j1); j++) for (int i = std::max(0, i0); i < std::min(WX, i1); i++) {
        float px = X0 + i * DW - x, py = Y0 + j * DW - y, l = (-px * sn + py * c) / s.s, w = (px * c + py * sn) / s.s;
        float P = .62f * expf(-l * l / (2 * 49.f) - w * w / (2 * 2.2f)) + .75f * expf(-(l - 12.5f) * (l - 12.5f) / 3.f - w * w / 1.6f);
        cf& q = src[(size_t)j * WX + i]; if (sub) q.imag(q.imag() + P * ramp); else q.real(q.real() + P * ramp);
      }
    }
    fft2(src, WX, WY, fx, fy, false);
    float hd = dt / 2;
    parfor(WY, [&](int j) { for (int i = 0; i < WX; i++) {
      size_t q = (size_t)j * WX + i, m = (size_t)((WY - j) % WY) * WX + (WX - i) % WX; float kx = kk(i, WX, DW), ky = kk(j, WY, DW), k = std::hypot(kx, ky);
      cf z = src[q], zc = std::conj(src[m]), s0 = (z + zc) * .5f, s1 = (z - zc) * cf(0, -.5f); if (k < 1e-6f) { eta[q] = phi[q] = 0; continue; }
      float w = sqrtf(G * k), co = cosf(w * hd), si = sinf(w * hd), dmp = expf(-hd * (.035f + .02f * k * k)), lp = expf(-k * k * .05f) * k * k / (k * k + .0064f);   // no basin-scale slosh in the periodic box
      cf e = eta[q], p = phi[q];
      for (cf s : {s0, s1}) { p -= G * s * hd * lp; cf e2 = e * co + p * (k / w * si), p2 = p * co - e * (G / w * si); e = e2 * dmp; p = p2 * dmp; }
      eta[q] = e; phi[q] = p; tmp[q] = e;
    } });
    fft2(tmp, WX, WY, fx, fy, true); parfor(WY, [&](int j) { for (int i = 0; i < WX; i++) wake[(size_t)j * WX + i] = tmp[(size_t)j * WX + i].real(); });
    A.eval(t + 40, 1.15f);
    // ---- foam transport
    float dec = expf(-dt / 10.f);
    parfor(FY, [&](int j) { int jm = std::max(0, j - 1), jp = std::min(FY - 1, j + 1); const float *c = &F[(size_t)j * FX], *d = &F[(size_t)jm * FX], *u = &F[(size_t)jp * FX]; float* o = &F2[(size_t)j * FX];
      float y = Y0 + j * DF;
      for (int i = 0; i < FX; i++) { int im = std::max(0, i - 1), ip = std::min(FX - 1, i + 1); float v = (c[i] * .72f + (c[im] + c[ip] + d[i] + u[i]) * .07f) * dec;
        { float x = X0 + i * DF, jac = A.at(A.J, x, y); if (jac < brk) v += (brk - jac) * dt * 7; float wk = wake[(size_t)std::min(WY - 1, j / 2) * WX + std::min(WX - 1, i / 2)]; if (wk > .34f) v += std::min(.5f, wk - .34f) * dt * 1.5f; }
        o[i] = v > 1.f ? 1.f + (v - 1) * .8f : v; } });
    F.swap(F2);
    for (size_t n = 0; n < S.ship.size(); n++) {
      auto& s = S.ship[n]; float x, y, c, sn; shipAt(s, t, x, y, c, sn); float R = 22 * s.s;
      int i0 = std::max(0, int((x - R - X0) / DF)), i1 = std::min(FX, int((x + R - X0) / DF)), j0 = std::max(0, int((y - R - Y0) / DF)), j1 = std::min(FY, int((y + R - Y0) / DF));
      parfor(std::max(0, j1 - j0), [&](int jj) { int j = j0 + jj; for (int i = i0; i < i1; i++) {
        float px = X0 + i * DF - x, py = Y0 + j * DF - y, l = (-px * sn + py * c) / s.s, w = fabsf(px * c + py * sn) / s.s, u = l / 14.2f; float a = 0;
        if (fabsf(u) < 1) { float hw = 2.05f * powf(1 - powf(fabsf(u), 2.6f), .8f); float e = w - hw; if (e > -.4f && e < .75f) a += (.12f + .75f * sstep(5, 13, l)) * (1 - e / .75f); }
        if (l < -12 && l > -17.5f) a += 1.15f * expf(-w * w / 1.7f);
        float arm = w - (13.6f - l) * .34f; if (l < 13.8f && l > 3) a += .95f * expf(-arm * arm / .16f) * sstep(3, 11, l);
        F[(size_t)j * FX + i] = std::min(1.5f, F[(size_t)j * FX + i] + a * ramp * dt * 7);
      } });
      int st = floorf(t / STROKE + s.phase); if (st != stroke[n] && ramp > 0) { stroke[n] = st; for (int side = -1; side <= 1; side += 2) for (int o = 0; o < 22; o++) {
        float l = (-9.6f + o * .93f + (U(rg) - .5f) * .3f) * s.s, w = side * (5.1f + (U(rg) - .5f) * .5f) * s.s, cx = x - l * sn + w * c, cy = y + l * c + w * sn, r = .5f * s.s;
        for (int j = (cy - 1.3f - Y0) / DF; j < (cy + 1.3f - Y0) / DF; j++) for (int i = (cx - 1.3f - X0) / DF; i < (cx + 1.3f - X0) / DF; i++) if (i >= 0 && j >= 0 && i < FX && j < FY) {
          float d2 = powf(X0 + i * DF - cx, 2) + powf(Y0 + j * DF - cy, 2); float& q = F[(size_t)j * FX + i]; q = std::min(1.5f, q + 1.15f * ramp * expf(-d2 / (r * r))); } } }
    }
    if (fr < 0) continue;
    for (auto& s : S.ship) { float x, y, c, sn; shipAt(s, t, x, y, c, sn); auto H = [&](float l, float w) { return A.at(A.h, x - l * sn + w * c, y + l * c + w * sn); };
      float b = H(9, 0), st = H(-9, 0), m = H(0, 0), p = H(0, -3.5f), q = H(0, 3.5f); fprintf(bob, "%f %f %f ", (b + st + m * 2 + p + q) / 6, atan2f(b - st, 18) * .8f, atan2f(p - q, 7) * .55f); }
    fprintf(bob, "\n");
    if (only >= 0 && fr != only) continue;
    parfor(FY, [&](int j) { float y = Y0 + j * DF; for (int i = 0; i < FX; i++) { float x = X0 + i * DF, v = F[(size_t)j * FX + i], n = lc[(size_t)(j % LN) * LN + i % LN];
      float g = S.ground(x, y); if (g > -7) { float s = std::max(0.f, -g / .16f), wv = s + 1.7f * t + 5 * sinf(x * .045f + .3f * t) + 2.2f * sinf(x * .13f - .2f * t) + 7 * n; float u = wv / 15; u -= floorf(u);
        v += (powf(1 - u, 3.f) * 1.25f + .28f) * (1 - sstep(12, 40, s)) + 1.1f * (1 - sstep(0, 2.5f, s)); }
      v *= sstep(0, 12, std::min(i, FX - 1 - i) * DF) * (1 - sstep(FY * DF - 40, FY * DF - 2, j * DF));
      float lacey = sstep(n * .95f - .04f, n * .95f + .5f, v) * std::min(1.f, .4f + .55f * v); img[(size_t)j * FX + i] = 255 * std::max(lacey, .16f * sstep(.02f, .5f, v)); } });
    parfor(NY, [&](int j) { float y = ys[j], sy = j + 1 < NY ? ys[j + 1] - y : 999; for (int i = 0; i < NX; i++) { float x = xs[i], sx = i + 1 < NX ? xs[i + 1] - x : 999, fd = 1 - sstep(1.6f, 6, std::max(sx, sy));
      float h = 0, dx = 0, dy = 0; if (fd > 0) { float sh = sstep(.3f, 5, -S.ground(x, y)) * .85f + .15f; if (y > 890) sh = 1; h = A.at(A.h, x, y) * fd * sh; dx = A.at(A.dx, x, y) * fd * sh; dy = A.at(A.dy, x, y) * fd * sh;
        float a = (x - X0) / DW, b = (y - Y0) / DW; int ia = a, ib = b; if (a >= 0 && b >= 0 && ia < WX - 1 && ib < WY - 1) { a -= ia; b -= ib; const float* q = &wake[(size_t)ib * WX + ia]; h += 1.15f * ((q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[WX] * (1 - a) + q[WX + 1] * a) * b); } }
      float* o = &V[((size_t)j * NX + i) * 3]; o[0] = x + dx; o[1] = y + dy; o[2] = h; } });
    B.eval(t + 40, 0); char n[32]; snprintf(n, 32, "/%04d", fr);
    dump(out + n + "_v.f32", V.data(), V.size() * 4); dump(out + n + "_b.f32", B.h.data(), B.h.size() * 4); tiff8(out + n + "_foam.tif", img, FX, FY);
    if (fr % 24 == 0 || only >= 0) { float mx = 0; for (float v : wake) mx = std::max(mx, fabsf(v)); double sb = 0; for (float v : B.h) sb += v * v; std::cerr << "frame " << fr << " wake max " << mx << " ripple rms " << sqrt(sb / B.h.size()) << " mesh " << NX << "x" << NY << std::endl; }
  }
  fclose(bob);
}
