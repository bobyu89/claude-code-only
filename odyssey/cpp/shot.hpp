// Reads the shot.txt / terrain.f32 written by layout.py.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
struct Cam { float p[3], r[3], u[3], b[3]; };
struct Ship { float x, y1, s, yaw, phase, speed; };
struct Fire { float x, y, z, size; int off, mir; float k, rot; int horse; };
struct Shot {
  int nf, fps, w, h; float lens, sensor, tx0, ty0; int tnx, tny;
  std::vector<Cam> cam; std::vector<Ship> ship; std::vector<Fire> fire; std::vector<float> ter;
  explicit Shot(const std::string& d) {
    std::ifstream f(d + "/shot.txt"); if (!f) { std::cerr << "no shot.txt\n"; std::exit(1); }
    f >> nf >> fps >> w >> h >> lens >> sensor >> tx0 >> ty0 >> tnx >> tny;
    cam.resize(nf); for (auto& c : cam) { for (float* q : {c.p, c.r, c.u, c.b}) f >> q[0] >> q[1] >> q[2]; }
    int n; f >> n; ship.resize(n); for (auto& s : ship) f >> s.x >> s.y1 >> s.s >> s.yaw >> s.phase >> s.speed;
    f >> n; fire.resize(n); for (auto& q : fire) f >> q.x >> q.y >> q.z >> q.size >> q.off >> q.mir >> q.k >> q.rot >> q.horse;
    ter.resize((size_t)tnx * tny); FILE* t = fopen((d + "/terrain.f32").c_str(), "rb");
    if (!t || fread(ter.data(), 4, ter.size(), t) != ter.size()) { std::cerr << "bad terrain\n"; std::exit(1); } fclose(t);
  }
  float ground(float x, float y) const {
    float i = std::min(std::max(x - tx0, 0.f), tnx - 1.01f), j = std::min(std::max(y - ty0, 0.f), tny - 1.01f);
    int a = i, b = j; i -= a; j -= b; const float* q = &ter[(size_t)b * tnx + a];
    return (q[0] * (1 - i) + q[1] * i) * (1 - j) + (q[tnx] * (1 - i) + q[tnx + 1] * i) * j;
  }
};
inline float sstep(float a, float b, float x) { float t = std::min(1.f, std::max(0.f, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
inline void dump(const std::string& p, const void* d, size_t n) { FILE* f = fopen(p.c_str(), "wb"); if (!f || fwrite(d, 1, n, f) != n) { std::cerr << "write failed " << p << "\n"; std::exit(1); } fclose(f); }
