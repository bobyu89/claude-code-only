// Small radix-2 complex FFT with threaded 2D transforms (row-major, ny rows of nx).
#pragma once
#include <cmath>
#include <complex>
#include <thread>
#include <vector>
using cf = std::complex<float>;
inline int NT() { static int n = std::max(1u, std::thread::hardware_concurrency()); return n; }
template <class F> void parfor(int n, F f) {
  int nt = NT(); std::vector<std::thread> th;
  for (int k = 0; k < nt; k++) th.emplace_back([=] { for (int i = (long)n * k / nt; i < (long)n * (k + 1) / nt; i++) f(i); });
  for (auto& t : th) t.join();
}
struct FFT1 {
  int n; std::vector<int> rev; std::vector<cf> tw;
  FFT1(int n_) : n(n_), rev(n_), tw(n_ / 2) {
    int lg = 0; while ((1 << lg) < n) lg++;
    for (int i = 0; i < n; i++) { int r = 0; for (int b = 0; b < lg; b++) if (i >> b & 1) r |= 1 << (lg - 1 - b); rev[i] = r; }
    for (int i = 0; i < n / 2; i++) tw[i] = std::polar(1.f, float(-2 * M_PI * i / n));
  }
  void run(cf* a, bool inv) const {
    for (int i = 0; i < n; i++) if (i < rev[i]) std::swap(a[i], a[rev[i]]);
    for (int len = 2; len <= n; len <<= 1) {
      int h = len / 2, st = n / len;
      for (int i = 0; i < n; i += len) for (int j = 0; j < h; j++) {
        cf w = tw[j * st]; if (inv) w = std::conj(w);
        cf u = a[i + j], v(a[i + j + h].real() * w.real() - a[i + j + h].imag() * w.imag(), a[i + j + h].real() * w.imag() + a[i + j + h].imag() * w.real());
        a[i + j] = u + v; a[i + j + h] = u - v;
      }
    }
  }
};
// inverse here is unnormalised, forward divides by nx*ny, so forward(inverse(x)) == x
inline void fft2(std::vector<cf>& a, int nx, int ny, const FFT1& fx, const FFT1& fy, bool inv) {
  parfor(ny, [&](int j) { fx.run(&a[(size_t)j * nx], inv); });
  const int B = 8;
  parfor(nx / B, [&](int b) {
    std::vector<cf> t(B * ny);
    for (int j = 0; j < ny; j++) for (int k = 0; k < B; k++) t[k * ny + j] = a[(size_t)j * nx + b * B + k];
    for (int k = 0; k < B; k++) fy.run(&t[k * ny], inv);
    for (int j = 0; j < ny; j++) for (int k = 0; k < B; k++) a[(size_t)j * nx + b * B + k] = t[k * ny + j];
  });
  if (!inv) { float s = 1.f / ((float)nx * ny); parfor(ny, [&](int j) { for (int i = 0; i < nx; i++) a[(size_t)j * nx + i] *= s; }); }
}
