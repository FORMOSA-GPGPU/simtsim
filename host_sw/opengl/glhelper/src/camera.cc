#include "camera.h"

Camera::Camera(const glm::vec3 &cam_pos, const glm::vec3 &target_pos,
               const glm::vec3 &up_vec)
    : cam_pos(cam_pos), target_pos(target_pos), up_vec(up_vec) {
  update_view_matrix();
}

void Camera::set_position(const glm::vec3 &new_pos) {
  cam_pos = new_pos;
  update_view_matrix();
}

void Camera::set_target(const glm::vec3 &new_target) {
  target_pos = new_target;
  update_view_matrix();
}

void Camera::set_up_vector(const glm::vec3 &new_up) {
  up_vec = new_up;
  update_view_matrix();
}

glm::mat4 Camera::get_mat() const { return view_matrix; }

void Camera::update_view_matrix() {
  view_matrix = glm::lookAt(cam_pos, target_pos, up_vec);
}

Camera::operator glm::mat4() const { return get_mat(); }
