#pragma once
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

class Camera {
 public:
  Camera() = default;
  Camera(const glm::vec3 &cam_pos, const glm::vec3 &target_pos,
         const glm::vec3 &up_vec);

  void set_position(const glm::vec3 &new_pos);
  void set_target(const glm::vec3 &new_target);
  void set_up_vector(const glm::vec3 &new_up);

  /* Allows easy conversion to mat4 */
  operator glm::mat4() const;

 private:
  glm::vec3 cam_pos;
  glm::vec3 target_pos;
  glm::vec3 up_vec;
  glm::mat4 view_matrix;
  glm::mat4 get_mat() const;

  void update_view_matrix();
};
