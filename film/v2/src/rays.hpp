#pragma once
// Minimal Embree 4 C ABI for the triangle intersector shipped with Blender 4.
// All geometry, cameras, integrator and materials are generated locally.
#include <cstdint>
using ui = unsigned int;
constexpr unsigned vertex = 1, index_buffer = 0, float3_format = 0x9003, uint3_format = 0x5003;
struct alignas(16) Ray {
  float x, y, z, near;
  float dx, dy, dz, time;
  float far;
  ui mask, id, flags;
};
struct alignas(16) Hit {
  float nx, ny, nz, u, v;
  ui tri, geom, instances[16];
};
struct alignas(16) Query {
  Ray ray;
  Hit hit;
};
extern "C" {
void *rtcNewDevice(const char *);
void rtcReleaseDevice(void *);
int rtcGetDeviceError(void *);
void rtcSetDeviceErrorFunction(void *, void (*)(void *, int, const char *), void *);
void *rtcNewScene(void *);
void rtcSetSceneBuildQuality(void *, int);
void rtcCommitScene(void *);
void rtcReleaseScene(void *);
void *rtcNewGeometry(void *, int);
void rtcCommitGeometry(void *);
void rtcReleaseGeometry(void *);
void rtcSetSharedGeometryBuffer(void *, ui, ui, ui, const void *, size_t, size_t, size_t);
ui rtcAttachGeometry(void *, void *);
void rtcIntersect1(void *, Query *, void *);
void rtcOccluded1(void *, Ray *, void *);
}
