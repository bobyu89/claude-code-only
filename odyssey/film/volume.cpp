// Volumetric pass driven by data: fires, smoke, cloud, mist, rings of dust, spray, with coloured lights and a sun, marched against
// Blender's depth. Noise, volume sampling and the flame ramp come from ../cpp/volume.cpp. Output: premultiplied RGB + transmittance.
//   volume FIRE_DIR WORK SHRINK id id ...      reads WORK/vol/<id>.txt (written by pack.py) and WORK/depth/<id>.f32
#define main troy_main
#include "../cpp/volume.cpp"
#undef main
#include <sstream>
enum { BALL, SLAB, MIST, RING, CROWN, COLUMN, STORM };
struct Puff { int shape; V3 c, r; float co, si, dens, s, lo, hi; V3 off, alb, em; float spin, twist, soft, shade, step, zlo, zhi, ext; };
struct Light { V3 p, c; float r2; };
struct Flame { const uint8_t* d; V3 o; float cell, co, si, k; int mir; float gain, soot; };
static float mask(const Puff& u, V3 q, float r) {   // q in units of the radii
  switch (u.shape) {
    case BALL: { float d = r * r + q.z * q.z; return d < 1 ? 1 - sstep(.15f, 1.f, d) : 0; }
    case SLAB: return r < 1 ? (1 - sstep(.62f, 1.f, r)) * sstep(-1.f, -.55f, q.z) * (1 - sstep(.1f, 1.f, q.z)) : 0;
    case MIST: return r < 1 ? (1 - sstep(.6f, 1.f, r)) * expf(-std::max(0.f, q.z)) : 0;
    case RING: { float d = (r - 1) / u.soft; return expf(-d * d - q.z * q.z); }
    case CROWN: { if (q.z < 0) return 0; float w = (r - (.38f + .55f * sqrtf(q.z))) / (u.soft * (.55f + .6f * q.z)); return expf(-w * w) * (1 - sstep(.45f, 1.1f, q.z)) + .8f * expf(-r * r * 5 - q.z * 5); }
    case STORM: return sstep(1 - u.soft * .35f, 1 + u.soft, r) * (1 - sstep(.80f, 1.f, r / u.ext)) * sstep(-1.f, -.6f, q.z);      // cloud deck with a clear eye of radius 1; dens() shapes its top
    default: { float w = r / (.55f + .45f * q.z * q.z); return w < 1 ? (1 - sstep(.3f, 1.f, w)) * sstep(-1.f, -.9f, q.z) * (1 - sstep(.8f, 1.f, q.z)) : 0; }
  }
}
static float dens(const Puff& u, V3 p, bool fine) {
  float x = p.x - u.c.x, y = p.y - u.c.y, z = p.z - u.c.z; V3 q{(x * u.co + y * u.si) / u.r.x, (-x * u.si + y * u.co) / u.r.y, z / u.r.z}; float r = std::sqrt(q.x * q.x + q.y * q.y), m = mask(u, q, r); if (m < .004f) return 0;
  if (u.spin != 0 || u.twist != 0) { float a = u.spin + u.twist * logf(r + .12f), c = cosf(a), s = sinf(a), X = x * c - y * s; y = x * s + y * c; x = X; }
  if (u.shape == STORM) { float k = .5f + .5f * cosf(2 * atan2f(y, x)), t = .40f + .60f * std::max(k * k, sstep(1.45f, 1.02f, r)); m *= (1 - sstep(t * .55f, t, .5f * (q.z + 1))) * (.70f + .30f * k); if (m < .004f) return 0; }      // two arms wound by twist, highest at the wall of the eye
  if (u.shape == CROWN) { float a = atan2f(y, x); x = a * u.r.x * .8f; y = r * u.r.x * .35f; z *= .35f; }          // fingers of water
  float a = (x - u.off.x) * u.s, b = (y - u.off.y) * u.s, c = (z - u.off.z) * u.s, w = noise(a * .5f + .3f, b * .5f, c * .5f);
  float d = noise(a + .22f * w, b + .3f * w, c - .2f * w) + .42f * noise(a * 3.1f + .2f, b * 3.1f, c * 3.1f); if (fine) d += .2f * noise(a * 9.3f, b * 9.3f + .4f, c * 9.3f);
  if (u.shape == BALL || u.shape == SLAB || u.shape == STORM) d -= (1 - m) * .35f;                                                          // billows eat into the outline
  return std::min(1.f, m * 1.6f) * sstep(u.lo, u.hi, d) * u.dens;
}
int main(int argc, char** argv) {
  std::string fd = argv[1], dir = argv[2]; int ds = atoi(argv[3]); buildNoise(); std::vector<const uint8_t*> vol;
  for (int i = 0;; i++) { char n[32]; snprintf(n, 32, "/%04d.vol", i); int f = open((fd + n).c_str(), O_RDONLY); if (f < 0) break; struct stat s; fstat(f, &s); vol.push_back((const uint8_t*)mmap(0, s.st_size, PROT_READ, MAP_SHARED, f, 0)); close(f); }
  for (int ai = 4; ai < argc; ai++) {
    std::string id = argv[ai]; std::ifstream in(dir + "/vol/" + id + ".txt"); if (!in) { std::cerr << "no data for " << id << "\n"; return 1; }
    V3 o{}, R{}, UU{}, B{}, sky{}, sd{0, 0, 1}, sc_{}, hc{}; float lens = 26, sensor = 36, hz0 = 0, hzh = 30; int W = 1280, H = 720; std::vector<Puff> P; std::vector<Light> Ls; std::vector<Flame> I; std::string ln, k;
    auto v3 = [](std::istream& s) { V3 v; s >> v.x >> v.y >> v.z; return v; };
    while (std::getline(in, ln)) { std::istringstream s(ln); if (!(s >> k)) continue;
      if (k == "cam") { o = v3(s); R = v3(s); UU = v3(s); B = v3(s); s >> lens >> sensor >> W >> H; } else if (k == "sky") sky = v3(s); else if (k == "sun") { sd = v3(s); sc_ = v3(s); } else if (k == "haze") { s >> hz0 >> hzh; hc = v3(s); }
      else if (k == "light") { Light l; l.p = v3(s); l.c = v3(s); s >> l.r2; l.r2 *= l.r2; Ls.push_back(l); }
      else if (k == "fire") { int f; Flame q; float size; s >> f; q.o = v3(s); s >> size >> q.mir >> q.k >> q.co >> q.si >> q.gain >> q.soot; if (vol.empty()) { std::cerr << "no fire volumes in " << fd << "\n"; return 1; } q.d = vol[f % vol.size()]; q.cell = size / NX; I.push_back(q); }
      else if (k == "puff") { Puff u; float yaw; s >> u.shape; u.c = v3(s); u.r = v3(s); s >> yaw >> u.dens >> u.s >> u.lo >> u.hi; u.off = v3(s); u.alb = v3(s); u.em = v3(s); s >> u.spin >> u.twist >> u.soft >> u.shade; u.co = cosf(yaw); u.si = sinf(yaw); u.s = 1 / (4 * u.s);
        float m = std::min({u.r.x, u.r.y, u.r.z}); u.step = std::min(12.f, std::max(.3f, (u.shape == RING || u.shape == CROWN ? .5f * u.soft : .10f) * m)); if (u.shape == MIST) u.step = std::max(1.f, .3f * u.r.z); if (u.shape == STORM) u.step = std::max(1.f, .13f * u.r.z); if (u.shape == COLUMN) u.step = std::min(1.f, std::max(.05f, .11f * m));
        u.zlo = u.shape == MIST ? -.3f : u.shape == CROWN ? 0 : u.shape == RING ? -2 : -1; u.zhi = u.shape == MIST ? 3.5f : u.shape == CROWN ? 1.1f : u.shape == RING ? 2 : 1; u.ext = u.shape == STORM ? 6 : u.shape == RING ? 1 + 2.2f * u.soft : u.shape == CROWN ? 1.35f : 1; P.push_back(u); } }
    W /= ds; H /= ds; std::vector<float> dep((size_t)W * H * ds * ds, 1e6f); { FILE* f = fopen((dir + "/depth/" + id + ".f32").c_str(), "rb"); if (!f || fread(dep.data(), 4, dep.size(), f) != dep.size()) std::cerr << "no depth for " << id << "\n"; if (f) fclose(f); }
    const V3 MOON{.040f, .052f, .072f}, FIRE{1.0f, .36f, .085f}; const float tx = sensor / 2 / lens, ty = tx * H / W; const int seed = atoi(id.c_str()); std::vector<float> out((size_t)W * H * 4);
    auto lit = [&](V3 p) { V3 s{0, 0, 0}; for (auto& l : Ls) { float x = p.x - l.p.x, y = p.y - l.p.y, z = p.z - l.p.z; s = s + l.c * (l.r2 / (x * x + y * y + z * z + .35f * l.r2)); } return s; };
    parfor(H * 4, [&](int jq) { int j = jq / 4; std::mt19937 rg(seed * 7919 + jq); std::uniform_real_distribution<float> U; for (int i = W * (jq % 4) / 4; i < W * (jq % 4 + 1) / 4; i++) {
      float cx = ((i + .5f) / W * 2 - 1) * tx, cy = (1 - (j + .5f) / H * 2) * ty; V3 d{R.x * cx + UU.x * cy - B.x, R.y * cx + UU.y * cy - B.y, R.z * cx + UU.z * cy - B.z}; float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z); d = d * (1 / len);
      float tm = std::min(dep[(size_t)(j * ds + ds / 2) * W * ds + i * ds + ds / 2] * len, 6000.f);
      struct Seg { int kind, n; V3 lo, ld; float a, b, st; }; std::array<Seg, 40> sg; int ns = 0;
      auto clip = [&](float O, float D, float p, float q, float& a, float& b) { float iv = 1 / (fabsf(D) < 1e-7f ? 1e-7f : D), p0 = (p - O) * iv, p1 = (q - O) * iv; if (p0 > p1) std::swap(p0, p1); a = std::max(a, p0); b = std::min(b, p1); };
      for (int n = 0; n < (int)I.size(); n++) { auto& q = I[n]; V3 r{o.x - q.o.x, o.y - q.o.y, o.z - q.o.z}; float ic = 1 / q.cell; V3 lo{(r.x * q.co + r.y * q.si) * ic, (-r.x * q.si + r.y * q.co) * ic, r.z * ic}, ld{(d.x * q.co + d.y * q.si) * ic, (-d.x * q.si + d.y * q.co) * ic, d.z * ic}; if (q.mir) { lo.x = -lo.x; ld.x = -ld.x; } lo.x += NX / 2; lo.y += SRCY;
        float a = 0, b = tm; clip(lo.x, ld.x, 0, NX - 1.02f, a, b); clip(lo.y, ld.y, 0, NY - 1.02f, a, b); clip(lo.z, ld.z, 0, NZ - 1.02f, a, b); if (a < b && ns < 40) sg[ns++] = {0, n, lo, ld, a, b, std::max(.22f, std::min(1.25f, 4.5f * q.cell))}; }
      for (int n = 0; n < (int)P.size(); n++) { auto& u = P[n]; V3 r{o.x - u.c.x, o.y - u.c.y, o.z - u.c.z}; V3 lo{(r.x * u.co + r.y * u.si) / u.r.x, (-r.x * u.si + r.y * u.co) / u.r.y, r.z / u.r.z}, ld{(d.x * u.co + d.y * u.si) / u.r.x, (-d.x * u.si + d.y * u.co) / u.r.y, d.z / u.r.z};
        float a = 0, b = tm; clip(lo.x, ld.x, -u.ext, u.ext, a, b); clip(lo.y, ld.y, -u.ext, u.ext, a, b); clip(lo.z, ld.z, u.zlo, u.zhi, a, b); if (a < b && ns < 40) sg[ns++] = {1, n, lo, ld, a, b, std::max(u.step, (b - a) / 90)}; }
      float jit = 1.4f; for (int c = 0; c < ns; c++) if (sg[c].kind && P[sg[c].n].shape == COLUMN) jit = std::min(jit, 2 * sg[c].st);       // jets that pass close to the lens: no grain
      float tr = 1, s = U(rg) * jit; V3 L{0, 0, 0}; if (!ns && hz0 <= 0) { float* q = &out[((size_t)j * W + i) * 4]; q[0] = q[1] = q[2] = 0; q[3] = 1; continue; }
      while (s < tm && tr > .012f) {
        bool in = false; float nxt = tm, st = 12; for (int c = 0; c < ns; c++) { if (s >= sg[c].a && s < sg[c].b) { in = true; st = std::min(st, sg[c].st); } else if (s < sg[c].a) nxt = std::min(nxt, sg[c].a); }
        if (!in) { if (hz0 <= 0) { if (nxt >= tm) break; s = nxt + U(rg) * std::min(.8f, jit); continue; } st = std::min(std::max(6.f, .06f * s), std::max(.4f, nxt - s + .02f)); } st = std::min(st * (.85f + .3f * U(rg)), std::max(.05f, tm - s)); V3 p = o + d * s;
        float sig = 0; V3 em{0, 0, 0}, sc{0, 0, 0}, G{0, 0, 0}; bool gl = false; auto glow = [&]() { if (!gl) { G = lit(p); gl = true; } return G; };
        float wx = 0, wy = 0; bool warp = false;
        for (int c = 0; c < ns; c++) { auto& g = sg[c]; if (s < g.a || s >= g.b) continue;
          if (g.kind == 0) { auto& q = I[g.n]; if (!warp) { float t = seed % 1000 / 24.f; wx = noise(p.x * .045f, p.y * .045f - .22f * t, p.z * .045f - .35f * t); wy = noise(p.x * .045f + .5f, p.y * .045f - .22f * t, p.z * .045f - .35f * t + .37f); warp = true; }
            V3 l = g.lo + g.ld * s; float am = std::min(2.6f, l.z * .10f); l.x = std::min(std::max(l.x + wx * am, 0.f), NX - 1.02f); l.y = std::min(std::max(l.y + wy * am, 0.f), NY - 1.02f); l.z = std::min(std::max(l.z + (wx - wy) * am, 0.f), NZ - 1.02f);
            float v[4]; vsamp(q.d, l.x, l.y, l.z, v); float eg = std::min({l.x, NX - 1.f - l.x, NY - 1.f - l.y, (NZ - 1.f - l.z) * .4f}) / 9.f; eg = std::min(1.f, std::max(0.f, eg)); float ck = 1 / std::sqrt(q.cell / .4f), a = v[0] * v[0] * .6f * ck * eg * std::min(1.f, q.k + .1f) * q.soot;
            sig += a; sc = sc + (sc_ * (v[3] * .9f) + sky + FIRE * (v[2] * v[2] * 3.0f * q.gain)) * a; em = em + flame(v[1] * 1.2f) * (q.k * .62f * eg * ck); }
          else { auto& u = P[g.n]; float a = dens(u, p, true); if (a <= 0) continue; float m = std::min({u.r.x, u.r.y, u.r.z}), sh = 1; if (u.shade > 0 && u.dens * m > .15f) sh = expf(-u.shade * m * (.45f * dens(u, p + sd * (.3f * m), false) + .8f * dens(u, p + sd * (.85f * m), false)));
            sig += a; sc = sc + mul(u.alb, sc_ * sh + sky + glow() * .16f) * a; em = em + u.em * a; } }
        if (hz0 > 0) { float a = hz0 * expf(-std::max(0.f, p.z) / hzh); sig += a; sc = sc + mul(hc, sc_ * .32f + sky * 1.1f + glow() * .16f) * a; }
        float at = expf(-sig * st), w = sig > 1e-6f ? (1 - at) / sig : st; L = L + (sc + em) * (tr * w); tr *= at; s += st;
      }
      float* q = &out[((size_t)j * W + i) * 4]; q[0] = L.x; q[1] = L.y; q[2] = L.z; q[3] = tr;
    } });
    dump(dir + "/vol/" + id + ".f32", out.data(), out.size() * 4); std::cerr << "VOLUME " << id << std::endl;
  }
}
