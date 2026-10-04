#include "usc_macro.h"
#include "usc_math.h"
#include "usc_type.h"

// Returns distance t, or -1.0 if miss
float intersect_sphere(vec3 ro, vec3 rd, vec3 center, float radius) {
  vec3 oc = sub(ro, center);
  float b = dot(oc, rd);
  float c = dot(oc, oc) - radius * radius;
  float h = b * b - c;

  if (h < 0.0f) return -1.0f;

  float sqrt_h = fsqrt(h);
  float t = -b - sqrt_h;
  if (t < 0.0f) t = -b + sqrt_h;

  return t;
}

// AABB Box intersection (Slab method)
float intersect_box(vec3 ro, vec3 rd, vec3 box_min, vec3 box_max,
                    vec3 *out_normal) {
  float tmin = -100000.0f;
  float tmax = 100000.0f;

  // Check X slab
  if (fabs(rd.x) > 0.0001f) {
    float tx1 = (box_min.x - ro.x) / rd.x;
    float tx2 = (box_max.x - ro.x) / rd.x;
    tmin = fmax(tmin, fmin(tx1, tx2));
    tmax = fmin(tmax, fmax(tx1, tx2));
  } else if (ro.x < box_min.x || ro.x > box_max.x) {
    return -1.0f;
  }

  // Check Y slab
  if (fabs(rd.y) > 0.0001f) {
    float ty1 = (box_min.y - ro.y) / rd.y;
    float ty2 = (box_max.y - ro.y) / rd.y;
    tmin = fmax(tmin, fmin(ty1, ty2));
    tmax = fmin(tmax, fmax(ty1, ty2));
  } else if (ro.y < box_min.y || ro.y > box_max.y) {
    return -1.0f;
  }

  // Check Z slab
  if (fabs(rd.z) > 0.0001f) {
    float tz1 = (box_min.z - ro.z) / rd.z;
    float tz2 = (box_max.z - ro.z) / rd.z;
    tmin = fmax(tmin, fmin(tz1, tz2));
    tmax = fmin(tmax, fmax(tz1, tz2));
  } else if (ro.z < box_min.z || ro.z > box_max.z) {
    return -1.0f;
  }

  if (tmax < tmin || tmax < 0.0f) return -1.0f;

  // Calculate crude normal based on hit position
  vec3 hit = add(ro, scale(rd, tmin));
  float eps = 0.001f;

  if (fabs(hit.x - box_min.x) < eps)
    *out_normal = make_vec3(-1, 0, 0);
  else if (fabs(hit.x - box_max.x) < eps)
    *out_normal = make_vec3(1, 0, 0);
  else if (fabs(hit.y - box_min.y) < eps)
    *out_normal = make_vec3(0, -1, 0);
  else if (fabs(hit.y - box_max.y) < eps)
    *out_normal = make_vec3(0, 1, 0);
  else if (fabs(hit.z - box_min.z) < eps)
    *out_normal = make_vec3(0, 0, -1);
  else
    *out_normal = make_vec3(0, 0, 1);

  return tmin;
}

void raytracer(uint8_t *img, const int width, const int height) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  // Map coords to [-1, 1]
  float u = (x / (float)width) * 2.0f - 1.0f;
  float v = (y / (float)height) * 2.0f - 1.0f;
  u *= (float)width / (float)height;  // Aspect ratio correction

  // Camera setup
  vec3 ro = make_vec3(0.0f, -1.0f, -3.0f);
  vec3 rd = normalize(make_vec3(u, v, 1.5f));
  vec3 light_dir = normalize(make_vec3(0.5f, -1.0f, -0.5f));

  // Objects
  vec3 sph_center = make_vec3(-1.1f, 0.0f, 1.0f);

  float sph_rad = 1.0f;
  vec3 box_min = make_vec3(0.5f, -0.5f, 0.2f);
  vec3 box_max = make_vec3(1.5f, 0.5f, 1.2f);

  float t_final = 10000.0f;
  vec3 color = make_vec3(0.1f, 0.1f, 0.1f);  // Background

  // Trace Sphere
  float t_sph = intersect_sphere(ro, rd, sph_center, sph_rad);
  if (t_sph > 0.0f && t_sph < t_final) {
    t_final = t_sph;
    vec3 hit = add(ro, scale(rd, t_sph));
    vec3 norm = normalize(sub(hit, sph_center));
    float diff = fmax(dot(norm, light_dir), 0.0f);
    // Red Sphere
    color = scale(make_vec3(1.0f, 0.2f, 0.2f), diff + 0.1f);
  }

  // Trace Cube
  vec3 box_norm;
  float t_box = intersect_box(ro, rd, box_min, box_max, &box_norm);
  if (t_box > 0.0f && t_box < t_final) {
    t_final = t_box;
    float diff = fmax(dot(box_norm, light_dir), 0.0f);
    // Green Cube
    color = scale(make_vec3(0.2f, 0.8f, 0.2f), diff + 0.1f);
  }

  // Write Output (RGB)
  int idx = (y * width + x) * 3;
  img[idx + 0] = (uint8_t)(clamp(color.x, 0.0f, 1.0f) * 255.0f);
  img[idx + 1] = (uint8_t)(clamp(color.y, 0.0f, 1.0f) * 255.0f);
  img[idx + 2] = (uint8_t)(clamp(color.z, 0.0f, 1.0f) * 255.0f);
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  raytracer((uint8_t *)argv[0], (int)argv[1], (int)argv[2]);
}
