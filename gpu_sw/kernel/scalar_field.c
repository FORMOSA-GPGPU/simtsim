#include "usc_macro.h"
#include "usc_math.h"
#include "usc_type.h"

// Simple point structure for our "Metaballs"
typedef struct {
  float x, y;
  float radius;
} PointCharge;

/* Kernel: Scalar Field Visualizer (Metaballs)
   Calculates an energy field: E = Sum( Radius / Distance )
*/
void scalar_field(uint8_t *img, const int width, const int height) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  float u = (x / (float)width) * 2.0f - 1.0f;
  float v = (y / (float)height) * 2.0f - 1.0f;
  u *= (float)width / (float)height;

  // Define 5 static "Charges" (blobs)
  PointCharge charges[5];
  charges[0] = (PointCharge){0.0f, 0.0f, 0.4f};    // Center big blob
  charges[1] = (PointCharge){0.6f, 0.4f, 0.3f};    // Top right
  charges[2] = (PointCharge){-0.6f, -0.4f, 0.3f};  // Bottom left
  charges[3] = (PointCharge){-0.5f, 0.5f, 0.2f};   // Top left small
  charges[4] = (PointCharge){0.4f, -0.6f, 0.2f};   // Bottom right small

  // Accumulate Field Strength
  // potential += radius / distance
  float potential = 0.0f;

  for (int i = 0; i < 5; i++) {
    float dx = u - charges[i].x;
    float dy = v - charges[i].y;

    // Standard distance calculation (sqrt(x^2 + y^2))
    float dist_sq = dx * dx + dy * dy;
    float dist = fsqrt(dist_sq);

    // Avoid division by zero
    dist = fmax(dist, 0.001f);

    // Inverse Linear falloff creates the "Metaball" merging effect
    potential += charges[i].radius / dist;
  }

  // Color Mapping (Heatmap style)
  // Map potential scalar to RGB colors manually
  vec3 color = make_vec3(0.0f, 0.0f, 0.0f);

  if (potential > 2.5f) {
    // Core: White hot
    color = make_vec3(1.0f, 1.0f, 1.0f);
  } else if (potential > 1.0f) {
    // Body: Interpolate Yellow -> Red
    // Normalize t from 0.0 to 1.0 within this band
    float t = (potential - 1.0f) / 1.5f;
    color = make_vec3(1.0f, t, 0.0f);
  } else if (potential > 0.5f) {
    // Outer Glow: Interpolate Red -> Blue
    float t = (potential - 0.5f) / 0.5f;
    color = make_vec3(t, 0.0f, 1.0f - t);
  } else {
    // Background: Fade out Blue to Black
    float t = potential / 0.5f;
    color = make_vec3(0.0f, 0.0f, t * 0.5f);
  }

  // Add Contour Lines (Iso-lines)
  // Create black bands at integer steps to visualize the field strength
  // topology We use casting to int to create a "stepped" effect
  float rings = potential * 10.0f;
  int ring_id = (int)rings;
  // If the fractional part is very small, darken the pixel
  float frac = rings - (float)ring_id;
  if (frac < 0.1f) {
    color = make_vec3(0.0f, 0.0f, 0.0f);
  }

  // Write Output
  int idx = (y * width + x) * 3;
  img[idx + 0] = (uint8_t)(clamp(color.x, 0.0f, 1.0f) * 255.0f);
  img[idx + 1] = (uint8_t)(clamp(color.y, 0.0f, 1.0f) * 255.0f);
  img[idx + 2] = (uint8_t)(clamp(color.z, 0.0f, 1.0f) * 255.0f);
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  scalar_field((uint8_t *)argv[0], (int)argv[1], (int)argv[2]);
}
