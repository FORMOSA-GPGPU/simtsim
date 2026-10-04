#ifndef USC_MATH_H
#define USC_MATH_H

static inline float fabs(float x) { return (x < 0.0f) ? -x : x; }

static inline float fmin(float a, float b) { return (a < b) ? a : b; }

static inline float fmax(float a, float b) { return (a > b) ? a : b; }

static inline float clamp(float x, float min_val, float max_val) {
  return fmax(min_val, fmin(x, max_val));
}

static inline float fsqrt(float n) {
  float result;
  __asm__("fsqrt.s %0, %1" : "=r"(result) : "r"(n));
  return result;
}

/* Vec3 */
typedef struct {
  float x, y, z;
} vec3;

static inline vec3 make_vec3(float x, float y, float z) {
  vec3 v = {x, y, z};
  return v;
}

static inline vec3 add(vec3 a, vec3 b) {
  return make_vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static inline vec3 sub(vec3 a, vec3 b) {
  return make_vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static inline vec3 scale(vec3 v, float s) {
  return make_vec3(v.x * s, v.y * s, v.z * s);
}

static inline float dot(vec3 a, vec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float length(vec3 v) { return fsqrt(dot(v, v)); }

static inline vec3 normalize(vec3 v) {
  float len_sq = dot(v, v);
  if (len_sq <= 0.0f) return v;
  float len = fsqrt(len_sq);
  return scale(v, 1.0f / len);
}

#endif
