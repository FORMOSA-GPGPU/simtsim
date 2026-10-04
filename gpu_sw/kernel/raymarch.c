#include "usc_macro.h"
#include "usc_math.h"
#include "usc_type.h"

static inline float mix(float x, float y, float a) {
  return x * (1.0f - a) + y * a;
}

/* SDF Primitives */

// Signed distance to a sphere
static inline float sd_sphere(vec3 p, float r) { return length(p) - r; }

// Polynomial smooth min (k = 0.1 for typical blending)
// This creates the "metaball" organic blend effect
static inline float smin(float a, float b, float k) {
  float h = clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return mix(b, a, h) - k * h * (1.0f - h);
}

// The Scene Description
static inline float map_scene(vec3 p) {
  // Sphere 1 (Center)
  float d1 = sd_sphere(sub(p, make_vec3(0.0f, 0.0f, 0.0f)), 1.0f);

  // Sphere 2 (Offset Right)
  float d2 = sd_sphere(sub(p, make_vec3(1.2f, 0.4f, 0.0f)), 0.7f);

  // Sphere 3 (Offset Left/Top)
  float d3 = sd_sphere(sub(p, make_vec3(-0.8f, 0.9f, 0.2f)), 0.6f);
  float d4 = sd_sphere(sub(p, make_vec3(1.2f, -0.4f, 0.0f)), 0.6f);

  // Smooth blend them all together
  float smooth_k = 0.4f;  // strength of the "gooeyness"
  float scene = smin(d1, d2, smooth_k);
  scene = smin(scene, d3, smooth_k);
  scene = smin(scene, d4, smooth_k);

  return scene;
}

// Calculate Normal using Finite Difference
static inline vec3 calc_normal(vec3 p) {
  float eps = 0.001f;
  float center = map_scene(p);
  vec3 n = make_vec3(map_scene(make_vec3(p.x + eps, p.y, p.z)) - center,
                     map_scene(make_vec3(p.x, p.y + eps, p.z)) - center,
                     map_scene(make_vec3(p.x, p.y, p.z + eps)) - center);
  return normalize(n);
}

// Raymarching Loop
static inline float raymarch(vec3 ro, vec3 rd) {
  float t = 0.0f;
  for (int i = 0; i < 64; i++) {
    vec3 p = add(ro, scale(rd, t));
    float d = map_scene(p);

    // Hit surface
    if (d < 0.001f) return t;

    // Miss (too far)
    if (t > 20.0f) break;

    t += d;
  }
  return -1.0f;
}

void metaballs(uint8_t *img, const int width, const int height) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  // Map coords to [-1, 1]
  float u = (x / (float)width) * 2.0f - 1.0f;
  float v = (y / (float)height) * 2.0f - 1.0f;
  u *= (float)width / (float)height;

  // Camera setup
  vec3 ro = make_vec3(0.0f, 0.5f, -3.5f);
  vec3 rd = normalize(make_vec3(u, v, 1.5f));

  // Lighting setup
  vec3 light_dir = normalize(make_vec3(0.5f, -1.0f, -0.5f));

  // March
  float t = raymarch(ro, rd);

  vec3 color = make_vec3(0.05f, 0.05f, 0.1f);  // Dark blueish background

  if (t > 0.0f) {
    vec3 p = add(ro, scale(rd, t));
    vec3 norm = calc_normal(p);

    // Diffuse lighting
    float diff = fmax(dot(norm, light_dir), 0.0f);

    // Specular highlight (Blinn-Phong approx)
    vec3 view_dir = scale(rd, -1.0f);
    vec3 half_dir = normalize(add(light_dir, view_dir));
    float spec_angle = fmax(dot(norm, half_dir), 0.0f);
    float spec = spec_angle;
    // Manual pow(spec, 16) approx
    spec = spec * spec;
    spec = spec * spec;
    spec = spec * spec;
    spec = spec * spec;

    // Base color (Liquid Gold/Orange)
    vec3 obj_col = make_vec3(0.9f, 0.6f, 0.2f);

    vec3 diffuse_part = scale(obj_col, diff);
    vec3 spec_part = scale(make_vec3(1.0f, 1.0f, 1.0f), spec * 0.8f);

    // Ambient
    vec3 ambient = scale(obj_col, 0.1f);

    color = add(add(diffuse_part, spec_part), ambient);
  }

  // Write Output (RGB)
  int idx = (y * width + x) * 3;
  img[idx + 0] = (uint8_t)(clamp(color.x, 0.0f, 1.0f) * 255.0f);
  img[idx + 1] = (uint8_t)(clamp(color.y, 0.0f, 1.0f) * 255.0f);
  img[idx + 2] = (uint8_t)(clamp(color.z, 0.0f, 1.0f) * 255.0f);
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  metaballs((uint8_t *)argv[0], (int)argv[1], (int)argv[2]);
}
