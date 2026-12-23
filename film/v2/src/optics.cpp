// Limes • Optical bench. CPU-only, deterministic studio lighting, analytic
// glass transmission, shadow/caustic plates, vector ink and defocus.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <dispatch/dispatch.h>
#include "rays.hpp"
using namespace std;
using v = float __attribute__((ext_vector_type(3)));
using v4 = float __attribute__((ext_vector_type(4)));
using flag3 = int __attribute__((ext_vector_type(3)));
using cast4 = ui __attribute__((ext_vector_type(4)));
inline v4 pack(v x, float a) { return v4{x.x, x.y, x.z, a}; }
constexpr float pi = M_PI;
float sat(float x) { return min(1.f, max(x, 0.f)); }
float sq(float x) { return x * x; }
float dot(v a, v b) {
  v t = a * b;
  return t.x + t.y + t.z;
}
float power(v x) { return max(x.x, max(x.y, x.z)); }
float mag(v a) { return sqrtf(dot(a, a)); }
v unit(v a) { return a * (1.f / sqrtf(max(1.e-24f, dot(a, a)))); }
v pow2(v a) { return a * a; }
v expo(v x) { return v{expf(x.x), expf(x.y), expf(x.z)}; }
v root(v a) { return v{sqrtf(max(0.f, a.x)), sqrtf(max(0.f, a.y)), sqrtf(max(0.f, a.z))}; }
template <class T> T mix(T a, T b, float x) { return a + (b - a) * x; }
float hermite(float a, float b, float x) {
  float u = sat((x - a) / (b - a));
  return u * u * (3.f - 2.f * u);
}
float window(float x, float a, float b, float w) {
  return hermite(a - w, a + w, x) * hermite(b + w, b - w, x);
}
float frac(float x) { return x - floorf(x); }
float distline(float x) { return abs(x - nearbyintf(x)); }
template <class F> void parallel(int n, F fn) {
  dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn,
                   [](void *p, size_t i) { (*static_cast<F *>(p))(int(i)); });
}
#include "plate.hpp"
struct Vertex {
  v4 p, n, c;
};
struct Object {
  v4 base, attr;
};
struct Surface {
  v n, col;
  float a, t;
  int obj;
};
struct Bench {
  inline static void *device = nullptr;
  int w, h, nn, ss, pts, nf;
  Vertex *vert;
  cast4 *faces;
  Object *mats;
  const v4 *cfg;
  void *scene;
  float wd, dist, grid, gain, dark, floorZ, t, ink, aperture, disp, shadow, flare;
  v eye, right, up, front, light, top, base;
  Mat color, geom, shad;
  float ox, oy, scale;
  int sw;
  Bench(int W, int H, int samples, const v4 *data, int np, Vertex *vp, int nf_, cast4 *f, Object *mt)
      : w(W), h(H), ss(samples), pts(np), nf(nf_), vert(vp), faces(f), mats(mt), cfg(data) {
    if (!device) {
      device = rtcNewDevice("threads=8");
      if (!device)
        abort();
    }
    eye = cfg[0].xyz;
    dist = cfg[0].w;
    right = cfg[1].xyz;
    wd = cfg[1].w;
    up = cfg[2].xyz;
    grid = cfg[2].w;
    front = cfg[3].xyz;
    t = cfg[3].w;
    top = cfg[4].xyz;
    gain = cfg[4].w;
    base = cfg[5].xyz;
    dark = cfg[5].w;
    light = unit(cfg[6].xyz);
    aperture = cfg[6].w * W / 1920;
    floorZ = cfg[7].z;
    shadow = cfg[7].w;
    ink = cfg[8].x;
    disp = cfg[8].y;
    flare = cfg[8].z;
    scene = rtcNewScene(device);
    rtcSetSceneBuildQuality(scene, 0);
    if (nf) {
      void *g = rtcNewGeometry(device, 0);
      rtcSetSharedGeometryBuffer(g, vertex, 0, float3_format, vert, 0, sizeof(Vertex), pts);
      rtcSetSharedGeometryBuffer(g, index_buffer, 0, uint3_format, faces, 0, sizeof(cast4), nf);
      rtcCommitGeometry(g);
      rtcAttachGeometry(scene, g);
      rtcReleaseGeometry(g);
    }
    rtcCommitScene(scene);
    color.create(h, w);
    geom.create(h, w);
  }
  ~Bench() { rtcReleaseScene(scene); }
  inline bool hit(v x, v d, Surface &s, float eps = .000012f) const {
    if (!nf)
      return false;
    Query q;
    q.ray = {x.x, x.y, x.z, eps, d.x, d.y, d.z, 0, 1.e6f, ~0u, 0, 0};
    q.hit.geom = ~0u;
    rtcIntersect1(scene, &q, nullptr);
    if (q.hit.geom == ~0u)
      return false;
    auto f = faces[q.hit.tri];
    const Vertex &a = vert[f.x], &b = vert[f.y], &c = vert[f.z];
    float l = q.hit.u, r = q.hit.v, k = 1.f - l - r;
    v nn = unit(a.n.xyz * k + b.n.xyz * l + c.n.xyz * r);
    if (dot(nn, nn) < .85f)
      nn = unit(v{q.hit.nx, q.hit.ny, q.hit.nz});
    v4 col = a.c * k + b.c * l + c.c * r;
    s = {nn, col.xyz, col.w, q.ray.far, int(f.w)};
    return true;
  }
  // Long softboxes, black flags and luminous strips around the optical table.
  inline v studio(v d, v pt, float rough, float black) const {
    float r = .014f + rough * .42f, cs = cfg[9].x, sn = cfg[9].y;
    float x = d.x * cs - d.y * sn, y = d.x * sn + d.y * cs;
    float z = d.z + .01f * pt.z;
    float sky = hermite(-.36f, .8f, z), dim = 1.f - .86f * black;
    v c = mix(v{.76f, .83f, .99f}, v{.43f, .64f, .96f}, sky) * (dim * (.32f + .60f * sky));
    c *= 1.f - .91f * window(z, -.26f, .105f, r + .08f);
    float h0 = x + .19f * z, h1 = y - .35f * z;
    c *= 1.f - .98f * window(h0, .47f, .83f, r + .02f) * hermite(-.4f, 0.f, z);
    c *= 1.f - .93f * window(h0, -.96f, -.69f, r);
    c *= 1.f - .93f * window(h1, .26f, .67f, r) * hermite(-.6f, .4f, x);
    float key = window(x + .14f * z, -.61f, .03f, r) * window(z, .48f, .955f, r) * hermite(-.29f, .25f, y);
    float rim = window(h0, .077f, .14f, r) * window(z, -.06f, .78f, r) * hermite(-.4f, .01f, y);
    float a = window(h1, -.795f, -.185f, r) * window(z, .18f, .32f, r);
    float b = window(h1, .711f, .766f, r) * window(z, -.3f, .9f, r);
    float line = window(z + .22f * x, -.506f, -.468f, r);
    float strip = window(h0, -.36f, -.21f, r) * window(z, -.46f, .93f, r) * hermite(-.5f, -.85f, y);
    c += (v{1, .986f, .94f} * (key * 5 + rim * 13) + v{.62f, .81f, 1} * (b * 6.f + a * 3.6f + line * 4.f) +
          v{1, .84f, .72f} * (strip * 5.2f)) *
         (1 - .41f * black);
    return c;
  }
  // Photon projection onto a horizontal receiver, blurred on two scales.
  void plate() {
    if (!nf || shadow < .0001f)
      return;
    sw = w < 1000 ? 374 : 681;
    float side = cfg[9].z;
    if (side <= .01f)
      return;
    ox = cfg[7].x - side * .5f;
    oy = cfg[7].y - side * .5f;
    scale = (sw - 1) / side;
    Mat stamp(sw, sw), fog = stamp.clone(), spark = stamp.clone();
    vector<Mat> ca(8);
    for (auto &a : ca)
      a = spark.clone();
    parallel(8, [&](int k) {
      for (int j = k; j < sw; j += 8)
        for (int i = 0; i < sw; i++) {
          v end = {ox + i / scale, oy + j / scale, floorZ};
          v src = end + light * max(16.f, 2 * side);
          Surface s;
          if (!hit(src, -light, s))
            continue;
          auto m = mats[s.obj];
          int kind = int(m.base.w);
          if (m.attr.w <= .0001f || kind == 3 || kind == 4)
            continue;
          v x = src - light * s.t;
          float u = 1.f - min(.98f, (x.z - floorZ) / side * 1.18f);
          float amount = m.attr.w;
          if (kind == 0) {
            v tint = m.base.xyz / max(.001f, power(m.base.xyz));
            v col = v(1.f) - tint * .92f;
            stamp[j][i] = pack(col * .105f * amount, .19f * amount);
            v ray = -light;
            for (int it = 0; it < 5; it++) {
              float nu = dot(ray, s.n);
              v n = nu > 0 ? -s.n : s.n;
              float eta = it % 2 == 0 ? 1.f / m.attr.x : m.attr.x, q = 1.f - eta * eta * (1.f - nu * nu);
              if (q <= 0)
                break;
              ray = unit(eta * ray + (eta * abs(nu) - sqrtf(q)) * n);
              if (it % 2 == 1 && ray.z < -.03f) {
                v p = x + ray * ((floorZ - x.z) / ray.z);
                int a = int((p.x - ox) * scale + .5f), b = int((p.y - oy) * scale + .5f);
                if (a > 0 && a < sw - 1 && b > 0 && b < sw - 1)
                  ca[k][b][a] += pack((.066f * amount) * (col + .21f), 0);
                break;
              }
              if (!hit(x, ray, s, .00014f))
                break;
              x += ray * s.t;
            }
          } else
            stamp[j][i] = pack(v(0.f), .48f * amount);
          v4 z = stamp[j][i];
          stamp[j][i] = z * (.34f * u * u);
          fog[j][i] = z * (.87f - .34f * u * u);
        }
    });
    for (auto &a : ca)
      spark += a;
    shad = blur(stamp, sw * .0038f * cfg[9].w) + blur(fog, sw * .021f * cfg[9].w) + blur(spark, sw * .0026f);
  }
  inline v paper(v x, v d, float ypos, float spread, bool bounce) const {
    float u = sat((ypos - .5f) * .94f + .5f);
    v ret = mix(top, base, u);
    float f = (floorZ - x.z) / min(-1.e-7f, d.z);
    if (d.z <= 0 && f > 0) {
      v p = x + f * d;
      float cov = hermite(.009f, .26f, -d.z);
      if (grid > .0001f && gain > .0001f && cov > .001f) {
        float df = max(.00005f, spread * f / grid), s = 1.f / grid;
        float tx = distline(p.x * s) / df;
        float ty = distline(p.y * s) * max(.08f, abs(d.z)) / df;
        float dx = distline(p.x * s * 5.f) / (df * 5),
              dy = distline(p.y * s * 5.f) * max(.08f, abs(d.z)) / (df * 5);
        float out = (hermite(1.f, 0.f, tx) + hermite(1.f, 0.f, ty)) * .076f;
        out += (hermite(.81f, 0.f, dx) + hermite(.81f, 0.f, dy)) * .031f * hermite(.033f, .011f, df);
        out += .31f * hermite(2.6f, 1.1f, max(tx, ty) * 1920.f / w);
        ret += mix(v{-.68f, -.78f, -.44f}, v{.39f, .55f, .85f}, dark) *
               (out * gain * cov * hermite(.08f, .022f, df) * (bounce ? .76f : 1.f));
      }
      if (!shad.empty()) {
        float u = (p.x - ox) * scale, b = (p.y - oy) * scale;
        if (u > 0 && b > 0 && u < sw - 1 && b < sw - 1) {
          v4 k = sample(shad, u, b) * shadow *
                 (hermite(0, sw * .04f, min(min(u, b), min(sw - 1 - u, sw - 1 - b))));
          ret = ret * (1.f - v{1.19f, 1.1f, .81f} * k.w) + .77f * k.xyz;
        }
      }
    }
    return pow2(ret);
  }
  // Main path is refracted through the complete geometry. One secondary
  // reflection can see adjacent parts, then resolves against the light rig.
  inline v reflection(v x, v d, float rough) const {
    v sky = studio(d, x, rough, dark);
    Surface s;
    if (!hit(x, d, s, .000043f))
      return sky;
    auto m = mats[s.obj];
    int kind = int(m.base.w);
    if (kind == 0) {
      v tint = expo(m.base.xyz * (-.42f * m.attr.z));
      v r = d - 2 * dot(d, s.n) * s.n;
      return mix(sky * tint, studio(r, x, rough + .1f, dark), .23f);
    }
    if (kind == 3)
      return s.col * m.base.xyz;
    if (kind == 4)
      return sky;
    return mix(sky, (.16f + .74f * abs(dot(s.n, light))) * m.base.xyz * s.col, .83f);
  }
  inline v radiance(v x, v d, Surface s, float y, float spread, float etaShift) const {
    v ans = 0.f, energy = 1.f, ext = 0.f;
    for (int iter = 0; iter < 15; iter++) {
      x += s.t * d;
      auto m = mats[s.obj];
      int kind = int(m.base.w);
      v N = s.n;
      float a = dot(d, N);
      v n = a > 0 ? -N : N;
      v R = d - 2.f * a * N;
      float ct = min(1.f, abs(a)), g = 1 - ct;
      float edge = g * g * g * g * g;
      if (power(ext) > .00001f)
        energy *= expo(ext * (-s.t));
      if (power(energy) < .0008f)
        break;
      if (kind == 0) {
        float ior = m.attr.x + etaShift, eta = (a < 0 ? 1.f / ior : ior);
        float disc = 1 - eta * eta * (1 - ct * ct);
        float q = sq((ior - 1) / (ior + 1));
        float fr = q + (1 - q) * edge;
        if (disc <= 0.f) {
          d = R;
          energy *= .994f;
        } else {
          float cr = sqrtf(disc);
          if (eta > 1)
            fr = q + (1 - q) * powf(1 - cr, 5.f);
          v env = (iter == 0) ? reflection(x, R, m.attr.y) : studio(R, x, m.attr.y, dark) * .80f;
          ans += energy * (fr * env);
          energy *= 1 - fr;
          d = unit(eta * d + (eta * ct - cr) * n);
          ext = (a < 0) ? m.base.xyz * s.col : v(0);
        }
      } else if (kind == 4) {
        float alpha = sat(s.a * (m.attr.x + m.attr.y * powf(g, m.attr.z)));
        ans += energy * s.col * m.base.xyz * alpha;
        energy *= 1.f - alpha;
      } else {
        v color = m.base.xyz * s.col;
        if (kind == 3) {
          ans += energy * color * (m.attr.x + m.attr.y * (1 - edge));
          break;
        }
        float L = dot(n, light);
        float sky = sat(.57f + .47f * n.z);
        float shade = .63f * max(.0f, L) + .22f * sky + .085f + .23f * hermite(-1.f, .62f, L);
        if (kind == 6) {
          ans += energy * color * mix(1.f, shade, m.attr.x);
          break;
        }
        v refl = studio(R, x, m.attr.x, dark);
        float fres = .045f + .72f * edge;
        if (kind == 2) {
          v mirror = mix(v{.44f, .52f, .63f}, refl, m.attr.y);
          ans += energy * (color * mirror + refl * (.014f + .48f * edge));
          break;
        }
        v amb = mix(v{.52f, .5f, .71f}, v{1, .997f, 1.f}, sky) * shade;
        amb += m.attr.z;
        if (dark > 0.f)
          amb = mix(amb, amb * v{.48f, .62f, .88f} + .105f + v{.72f, .78f, 1} * (.65f * g * g), dark);
        v glossy = color * amb + fres * refl * m.attr.y;
        glossy += v{1, .95f, .83f} * powf(sat(dot(R, light)), 67.f) * m.attr.y * .51f;
        if (ink > .0001f)
          glossy = mix(glossy, color * (.37f + .7f * shade) + .038f * refl, ink);
        ans += energy * glossy;
        break;
      }
      if (!hit(x, d, s, .000032f)) {
        v behind = paper(x, d, y, spread, kind != 4);
        if (d.z > -.3f)
          behind = mix(behind, studio(d, x, .07f, dark), hermite(-.32f, .11f, d.z));
        ans += energy * behind;
        break;
      }
      if (iter == 14)
        ans += energy * studio(d, x, .17f, dark) * .22f;
    }
    return ans;
  }
  void expose();
  void strokes(int n, const v4 *p);
  void finish(unsigned char *dst);
};

static inline float shoulder(float v) {
  if (v < .87f)
    return v;
  return .87f + .13f * (1.f - 1.f / (1.f + (v - .87f) * 8.f));
}
void Bench::expose() {
  plate();
  float spread = wd / (w * dist), a = wd / (float)w;
  parallel((h + 5) / 6, [&](int job) {
    for (int j = job * 6; j < min(h, job * 6 + 6); ++j) {
      v4 *c = color[j], *z = geom[j];
      for (int i = 0; i < w; i++) {
        v ray = front * dist + right * ((i + .5f - .5f * w) * a) + up * ((.5f * h - j - .5f) * a);
        float y = (j + .5f) / h;
        v d = unit(ray);
        auto paper0 = paper(eye, d, y, spread, false);
        v k = 0.f;
        v normal = 0.f;
        float first = 1.e5f;
        int count = 0;
        float cover = 0;
        int samples = nf ? ss : 0;
        for (int sm = 0; sm < samples; sm++) {
          float xx = ((.5f + sm) / ss - .5f);
          float yy = ss == 1   ? 0.f
                     : ss == 2 ? xx
                     : ss == 3 ? ((sm * 2 + 2) % 3 - 1.f) / 3.f
                     : ss == 4 ? ((sm * 3 + 1) % 4 - 1.5f) / 4.f
                     : ss == 8 ? ((sm * 3 + 2) % 8 - 3.5f) / 8.f
                               : frac(.5f + (.618034f * (sm - (ss - 1) * .5f))) - .5f;
          v dd = ss == 1 ? d : unit(ray + right * (xx * a) + up * (yy * a));
          Surface s;
          if (hit(eye, dd, s)) {
            float a1 =
                mats[s.obj].base.w == 4.f ? sat(s.a * (mats[s.obj].attr.x + mats[s.obj].attr.y)) : 1.f;
            cover += a1;
            if (a1 > .03f && s.t < first) {
              first = s.t;
              normal = s.n;
            }
            if (disp > .00001f && mats[s.obj].base.w == 0.f) {
              v green = radiance(eye, dd, s, y, spread, 0.f), red = radiance(eye, dd, s, y, spread, -disp),
                blue = radiance(eye, dd, s, y, spread, disp);
              k += mix(green, v{red.x, green.y, blue.z}, .67f);
            } else
              k += radiance(eye, dd, s, y, spread, 0.f);
            count++;
          }
        }
        v out = count ? (k + paper0 * float(ss - count)) * (1.f / ss) : paper0;
        float spark = sat((power(out) - .95f) * .33f);
        out = root(out);
        if (count)
          out = mix(v{shoulder(out.x), shoulder(out.y), shoulder(out.z)}, out, (ss - cover) / ss);
        c[i] = pack(out, spark);
        z[i] = pack(normal, first * dot(d, front));
      }
    }
  });
  if (ink > 0) {
    parallel(h, [&](int j) {
      v4 *c = color[j], *z = geom[j];
      int jump = max(1, int(w / 1550.f + .45f));
      for (int i = jump; i < w - jump; i++) {
        float edge = 0;
        auto g = z[i];
        for (int y = -jump; y <= jump; y += jump)
          for (int x = -jump; x <= jump; x += jump) {
            if (abs(x) + abs(y) != jump)
              continue;
            v4 q = geom[max(0, min(j + y, h - 1))][i + x];
            if (q.w > 1.e4f && g.w > 1.e4f)
              continue;
            edge += max(hermite(a * 2, a * 18, abs(q.w - g.w)),
                        hermite(.22f, .64f, 1.f - abs(dot(q.xyz, g.xyz))));
          }
        c[i].xyz = mix(c[i].xyz, v{.165f, .089f, .35f}, .95f * sqrtf(min(1.f, .49f * edge)) * ink);
      }
    });
  }
}
void Bench::strokes(int n, const v4 *p) {
  // Four float4s per segment. xy is in screen pixels, z in optical depth
  // (negative for print overlays), w is full stroke width. Gradient RGBA.
  if (!n)
    return;
  const int size = 32, nb = (h + size - 1) / size;
  vector<vector<int>> bins(nb);
  for (int i = 0; i < n; i++) {
    auto a = p[4 * i], b = p[4 * i + 1];
    float r = max(a.w, b.w) * .5f + 1;
    if (max(a.x, b.x) < -r || min(a.x, b.x) > w + r || min(a.y, b.y) > h + r || max(a.y, b.y) < -r)
      continue;
    int lo = max(0, int((min(a.y, b.y) - r) / size)), hi = min(nb - 1, int((max(a.y, b.y) + r) / size));
    for (int y = lo; y <= hi; y++)
      bins[y].push_back(i);
  }
  parallel(nb, [&](int box) {
    for (int id : bins[box]) {
      v4 a = p[4 * id], b = p[4 * id + 1], ac = p[4 * id + 2], bc = p[4 * id + 3], d = b - a;
      if (a.z >= 0 && min(a.z, b.z) < 1.e-6f)
        continue;
      float norm = 1.f / max(1.e-12f, sq(d.x) + sq(d.y));
      float rr = .5f * max(a.w, b.w) + .70f;
      int start = max(box * size, int(min(a.y, b.y) - rr)),
          stop = min(min(h - 1, (box + 1) * size - 1), int(max(a.y, b.y) + rr));
      int i0 = max(0, int(min(a.x, b.x) - rr)), i1 = min(w - 1, int(max(a.x, b.x) + rr));
      for (int j = start; j <= stop; j++) {
        v4 *c = color[j];
        v4 *z = geom[j];
        float y = j + .5f - a.y;
        int lo = i0, hi = i1;
        if (abs(d.y) > 2) {
          float u = a.x + y * d.x / d.y, half = rr * (1.f + abs(d.x / d.y));
          lo = max(lo, int(u - half));
          hi = min(hi, int(u + half));
        }
        for (int i = lo; i <= hi; i++) {
          float x = i + .5f - a.x, u = sat((x * d.x + y * d.y) * norm);
          float dd = sq(x - u * d.x) + sq(y - u * d.y);
          if (dd > rr * rr)
            continue;
          float rad = .5f * (a.w + u * d.w), ds = sqrtf(dd);
          float value = sat(rad + .56f - ds) - sat(.56f - rad - ds);
          float depth = a.z + d.z * u;
          if (depth > 0 && z[i].w < depth - 2.2f * wd / w * depth / dist)
            continue;
          v4 rgb = mix(ac, bc, u);
          float alpha = sat(value * rgb.w);
          v col = rgb.xyz;
          if (power(col) > 1)
            c[i].w = max(c[i].w, alpha * min(2.f, power(col) - 1.f));
          c[i].xyz = mix(c[i].xyz, col, alpha);
          if (depth > 0 && value > .4f && rgb.w > .45f)
            z[i].w = depth;
        }
      }
    }
  });
}
unsigned scramble(unsigned u) {
  u ^= u >> 16;
  u *= 0x7feb352d;
  u ^= u >> 15;
  u *= 0x846ca68b;
  u ^= u >> 16;
  return u;
}
void Bench::finish(unsigned char *dst) {
  if (aperture > 0.f) {
    vector<Mat> layer{color};
    float maximum = min(42.f, aperture * 1.5f);
    for (float x = 1.25f; x <= maximum + 1.25f; x *= 2)
      layer.emplace_back(blur(color, x));
    Mat res = color.clone();
    int last = int(layer.size()) - 1;
    parallel(h, [&](int j) {
      v4 *z = geom[j], *c = res[j];
      for (int i = 0; i < w; i++) {
        float depth = z[i].w;
        if (depth < .0001f)
          continue;
        float cof = depth > 1.e4f ? cfg[10].x : abs(1.f - dist * cfg[10].y / depth);
        float width = cof * aperture;
        if (width < .14f)
          continue;
        int a = 0;
        float x = 1.25f;
        while (a < last - 1 && width > x) {
          a++;
          x *= 2;
        }
        if (last)
          c[i] = mix(layer[a][j][i], layer[a + 1][j][i], sat(width / x * (a ? 2 : 1) - (a ? 1 : 0)));
      }
    });
    color = res;
  }
  Mat glow;
  if (flare > .0001f) {
    Mat tmp;
    tmp = reduce(color, 3);
    parallel(tmp.rows, [&](int j) {
      auto p = tmp[j];
      for (int i = 0; i < tmp.cols; i++) {
        float a = p[i].w + dark * hermite(.52f, 1.12f, power(p[i].xyz));
        p[i] *= a;
      }
    });
    tmp = blur(tmp, .0022f * w) * .41f + blur(tmp, .012f * w) * .37f + blur(tmp, .034f * w) * .46f;
    glow = expand(tmp, 3, w, h);
  }
  parallel(h, [&](int j) {
    v4 *c = color[j];
    auto q = dst + (size_t)j * w * 3;
    for (int i = 0; i < w; i++) {
      float v2 = sq(float(i) / w - .5f) + sq(float(j) / w - .5f * h / w);
      v rgb = c[i].xyz;
      if (!glow.empty())
        rgb += glow[j][i].xyz * flare * (1 - .53f * rgb);
      rgb *= 1.f - .064f * v2;
      float noise =
          cfg[10].z * ((int(scramble((i + j * w) ^ uint32_t(t * 30) * 4471) & 65535) / 65535.f) - .5f);
      for (int k = 0; k < 3; k++)
        q[i * 3 + k] = (unsigned char)min(255.f, max(0.f, 255 * rgb[k] + .5f + noise));
    }
  });
}
extern "C" void frame(int w, int h, int ss, const v4 *opt, int nv, Vertex *pts, int nf, cast4 *tri,
                      Object *m, int nl, const v4 *l, unsigned char *pixels) {
  Bench b(w, h, ss, opt, nv, pts, nf, tri, m);
  b.expose();
  b.strokes(nl, l);
  b.finish(pixels);
}
