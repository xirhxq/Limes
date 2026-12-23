#pragma once
// Four-channel linear image buffers. Filter widths are given in output pixels.
#include <memory>
namespace plate {
struct Mat {
  int rows = 0, cols = 0;
  std::shared_ptr<v4[]> data;
  Mat(int h = 0, int w = 0) : rows(h), cols(w) {
    if (h * w > 0)
      data.reset(new v4[h * w]());
  }
  bool empty() const { return !data; }
  void create(int h, int w) { *this = Mat(h, w); }
  v4 *operator[](int j) const { return &data[j * (size_t)cols]; }
  Mat clone() const {
    Mat out(rows, cols);
    std::copy_n(data.get(), rows * cols, out.data.get());
    return out;
  }
  Mat &operator+=(const Mat &src) {
    for (int j = 0; j < rows * cols; j++)
      data[j] += src.data[j];
    return *this;
  }
  Mat operator+(const Mat &src) const {
    Mat ret = clone();
    ret += src;
    return ret;
  }
  Mat operator*(float s) const {
    Mat ret(rows, cols);
    for (int j = 0; j < rows * cols; j++)
      ret.data[j] = data[j] * s;
    return ret;
  }
};
} // namespace plate
using plate::Mat;
inline v4 sample(const Mat &m, float x, float y) {
  int i = min(m.cols - 2, max(0, int(x))), j = min(m.rows - 2, max(0, int(y)));
  auto p = m[j] + i, q = m[j + 1] + i;
  return mix(mix(p[0], p[1], sat(x - i)), mix(q[0], q[1], sat(x - i)), sat(y - j));
}
Mat reduce(const Mat &m, int n) {
  if (n == 1)
    return m;
  Mat out((m.rows + n - 1) / n, (m.cols + n - 1) / n);
  parallel(out.rows, [&](int j) {
    v4 *p = out[j];
    int b = min(m.rows, (j + 1) * n), a = j * n;
    for (int i = 0; i < out.cols; i++) {
      int c = i * n, d = min(c + n, m.cols);
      v4 s = 0.f;
      for (int y = a; y < b; y++)
        for (int x = c; x < d; x++)
          s += m[y][x];
      p[i] = s * (1.f / ((b - a) * (d - c)));
    }
  });
  return out;
}
Mat expand(const Mat &m, int n, int w, int h) {
  if (n == 1)
    return m;
  Mat out(h, w);
  float inv = 1.f / n;
  parallel(h, [&](int j) {
    v4 *p = out[j];
    for (int i = 0; i < w; i++)
      p[i] = sample(m, (i + .5f) * inv - .5f, (j + .5f) * inv - .5f);
  });
  return out;
}
Mat blur(const Mat &m, float rad) {
  int n = max(1, int(rad * .46f));
  Mat src = reduce(m, n);
  int h = src.rows, w = src.cols;
  Mat tmp(h, w), dst(h, w);
  float sigma = max(.35f, rad / n);
  int span = ceil(2.75f * sigma);
  vector<float> g;
  float total = 0;
  for (int k = -span; k <= span; k++) {
    g.push_back(expf(-.5f * sq(k / sigma)));
    total += g.back();
  }
  for (auto &c : g)
    c /= total;
  parallel(h, [&](int j) {
    auto p = &tmp[j][0];
    for (int i = 0; i < w; i++) {
      v4 x = 0;
      for (int k = -span; k <= span; k++)
        x += src[j][max(0, min(i + k, w - 1))] * g[k + span];
      p[i] = x;
    }
  });
  parallel(h, [&](int j) {
    auto p = &dst[j][0];
    for (int k = -span; k <= span; k++) {
      auto b = &tmp[max(0, min(j + k, h - 1))][0];
      float s = g[k + span];
      for (int i = 0; i < w; i++)
        p[i] += b[i] * s;
    }
  });
  return expand(dst, n, m.cols, m.rows);
}
