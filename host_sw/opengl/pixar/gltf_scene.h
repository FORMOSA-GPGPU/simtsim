#pragma once

#include <glad/gles2.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <string>
#include <vector>

struct cgltf_animation_sampler;

/* Loads a glTF/glb file and plays its node-hierarchy animations.
 *
 * The model is de-indexed at load time into flat non-indexed vertex arrays so
 * that every draw is glDrawArrays(GL_TRIANGLES, 0, count), which is the only
 * draw form the GPU simulator supports. Animation is rigid per-node TRS
 * (translation/rotation/scale keyframes); there is no skinning. */
class GltfScene {
 public:
  struct Primitive {
    GLuint vao;
    GLuint vbo;
    GLsizei count;
    int node;
    glm::vec4 base_color;
    glm::vec3 local_min;
    glm::vec3 local_max;
  };

  GltfScene() = delete;
  explicit GltfScene(const std::string &path);
  ~GltfScene();

  /* Sample all animation channels at time t and recompute world matrices. */
  void evaluate(float t);

  float duration() const;
  const std::vector<Primitive> &primitives() const;
  glm::mat4 node_world(int node) const;

 private:
  enum class Interp { kLinear, kStep };

  struct Sampler {
    std::vector<float> times;
    std::vector<glm::vec4> values;
    Interp interp = Interp::kLinear;
    bool active() const { return !times.empty(); }
  };

  struct Node {
    glm::vec3 translation = glm::vec3(0.0f);
    glm::quat rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    bool has_matrix = false;
    glm::mat4 matrix = glm::mat4(1.0f);
    int parent = -1;
    std::vector<int> children;
    Sampler anim_t;
    Sampler anim_r;
    Sampler anim_s;
    glm::mat4 world = glm::mat4(1.0f);
  };

  static Sampler build_sampler(const cgltf_animation_sampler *s, int comps);
  static glm::vec3 sample_vec3(const Sampler &s, float t);
  static glm::quat sample_quat(const Sampler &s, float t);
  glm::mat4 local_matrix(const Node &n, float t) const;
  void update_world(int node, const glm::mat4 &parent_world, float t);

  std::vector<Node> nodes_;
  std::vector<int> roots_;
  std::vector<Primitive> prims_;
  float duration_ = 0.0f;
};
