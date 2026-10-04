#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>

#include "gfx/render_output_tester.h"

static uint32_t float_bits(float value) {
  uint32_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

static uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  return static_cast<uint32_t>(r) | static_cast<uint32_t>(g) << 8 |
         static_cast<uint32_t>(b) << 16 | static_cast<uint32_t>(a) << 24;
}

TEST_CASE("disabled depth test preserves draw order") {
  RenderOutputTester tester(4096);
  constexpr uint64_t fb_base = 0;
  uint64_t initial =
      static_cast<uint64_t>(float_bits(1.0f)) << 32 | pack_rgba(0, 0, 0, 255);
  tester.sd(fb_base, initial);
  tester.render_output_sim_->setup(fb_base, false, false);

  tester.render_output_sim_->submit(0, float_bits(0.0f),
                                    pack_rgba(255, 0, 0, 255));
  tester.render_output_sim_->submit(0, float_bits(0.0f),
                                    pack_rgba(0, 255, 0, 255));

  REQUIRE(static_cast<uint32_t>(tester.ld(fb_base)) ==
          pack_rgba(0, 255, 0, 255));
  REQUIRE(static_cast<uint32_t>(tester.ld(fb_base) >> 32) == float_bits(1.0f));
}

TEST_CASE("source alpha blending combines source and destination") {
  RenderOutputTester tester(4096);
  constexpr uint64_t fb_base = 0;
  uint64_t initial = static_cast<uint64_t>(float_bits(1.0f)) << 32 |
                     pack_rgba(20, 51, 71, 255);
  tester.sd(fb_base, initial);
  tester.render_output_sim_->setup(fb_base, false, true);

  tester.render_output_sim_->submit(0, float_bits(0.0f),
                                    pack_rgba(0, 0, 0, 102));

  REQUIRE(static_cast<uint32_t>(tester.ld(fb_base)) ==
          pack_rgba(12, 31, 43, 255));
}
