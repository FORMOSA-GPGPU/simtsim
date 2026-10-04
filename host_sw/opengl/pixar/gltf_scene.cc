#include "gltf_scene.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

namespace {

/* One de-indexed vertex: position, normal, uv. Matches the attribute layout
 * used by the other gl_* examples. */
struct Vertex {
  float position[3];
  float normal[3];
  float texcoord[2];
};

}  // namespace

/* Read one scalar/vec keyframe stream into our own storage. */
GltfScene::Sampler GltfScene::build_sampler(const cgltf_animation_sampler *s,
                                            int comps) {
  Sampler out;
  out.interp = (s->interpolation == cgltf_interpolation_type_step)
                   ? Interp::kStep
                   : Interp::kLinear;
  cgltf_size n = s->input->count;
  out.times.resize(n);
  out.values.resize(n);
  for (cgltf_size k = 0; k < n; ++k) {
    cgltf_accessor_read_float(s->input, k, &out.times[k], 1);
    float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cgltf_accessor_read_float(s->output, k, tmp, comps);
    out.values[k] = glm::vec4(tmp[0], tmp[1], tmp[2], tmp[3]);
  }
  return out;
}

/* Pull all node, mesh and animation data out of the glb up front, de-index the
 * geometry into GPU buffers, then release cgltf's parsed structures. */
GltfScene::GltfScene(const std::string &path) {
  cgltf_options options = {};
  cgltf_data *data = nullptr;

  if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) {
    fprintf(stderr, "cgltf: failed to parse %s\n", path.c_str());
    exit(1);
  }
  if (cgltf_load_buffers(&options, data, path.c_str()) !=
      cgltf_result_success) {
    fprintf(stderr, "cgltf: failed to load buffers for %s\n", path.c_str());
    cgltf_free(data);
    exit(1);
  }

  /* Build the node table (base local transforms + hierarchy links). */
  nodes_.resize(data->nodes_count);
  for (cgltf_size i = 0; i < data->nodes_count; ++i) {
    const cgltf_node &src = data->nodes[i];
    Node &dst = nodes_[i];

    if (src.has_matrix) {
      dst.has_matrix = true;
      dst.matrix = glm::make_mat4(src.matrix);
    }
    if (src.has_translation) {
      dst.translation =
          glm::vec3(src.translation[0], src.translation[1], src.translation[2]);
    }
    if (src.has_rotation) {
      /* glTF stores quaternions as (x, y, z, w); glm::quat takes (w,x,y,z). */
      dst.rotation = glm::quat(src.rotation[3], src.rotation[0],
                               src.rotation[1], src.rotation[2]);
    }
    if (src.has_scale) {
      dst.scale = glm::vec3(src.scale[0], src.scale[1], src.scale[2]);
    }

    dst.parent = src.parent ? static_cast<int>(src.parent - data->nodes) : -1;
    for (cgltf_size c = 0; c < src.children_count; ++c) {
      dst.children.push_back(static_cast<int>(src.children[c] - data->nodes));
    }
  }

  /* Scene roots drive both world-transform traversal and mesh collection. */
  const cgltf_scene *scene = data->scene ? data->scene : data->scenes;
  for (cgltf_size i = 0; i < scene->nodes_count; ++i) {
    roots_.push_back(static_cast<int>(scene->nodes[i] - data->nodes));
  }

  /* Copy animation channels onto their target nodes. */
  for (cgltf_size a = 0; a < data->animations_count; ++a) {
    const cgltf_animation &anim = data->animations[a];
    for (cgltf_size c = 0; c < anim.channels_count; ++c) {
      const cgltf_animation_channel &ch = anim.channels[c];
      if (!ch.target_node) {
        continue;
      }
      int node = static_cast<int>(ch.target_node - data->nodes);
      switch (ch.target_path) {
        case cgltf_animation_path_type_translation:
          nodes_[node].anim_t = build_sampler(ch.sampler, 3);
          break;
        case cgltf_animation_path_type_rotation:
          nodes_[node].anim_r = build_sampler(ch.sampler, 4);
          break;
        case cgltf_animation_path_type_scale:
          nodes_[node].anim_s = build_sampler(ch.sampler, 3);
          break;
        default:
          break;
      }
    }
  }

  /* Track total play length from the last keyframe of every sampler. */
  for (const Node &n : nodes_) {
    for (const Sampler *s : {&n.anim_t, &n.anim_r, &n.anim_s}) {
      if (s->active()) {
        duration_ = std::max(duration_, s->times.back());
      }
    }
  }

  /* Mark nodes reachable from the scene roots; orphan nodes are skipped so we
   * never draw geometry the scene graph does not actually place. */
  std::vector<char> reachable(nodes_.size(), 0);
  for (int root : roots_) {
    std::vector<int> stack = {root};
    while (!stack.empty()) {
      int cur = stack.back();
      stack.pop_back();
      if (reachable[cur]) {
        continue;
      }
      reachable[cur] = 1;
      for (int child : nodes_[cur].children) {
        stack.push_back(child);
      }
    }
  }

  /* De-index every primitive reachable through a node with a mesh. */
  for (cgltf_size i = 0; i < data->nodes_count; ++i) {
    const cgltf_node &src = data->nodes[i];
    if (!src.mesh || !reachable[i]) {
      continue;
    }
    const cgltf_mesh &mesh = *src.mesh;
    for (cgltf_size p = 0; p < mesh.primitives_count; ++p) {
      const cgltf_primitive &prim = mesh.primitives[p];
      if (prim.type != cgltf_primitive_type_triangles) {
        continue;
      }

      const cgltf_accessor *pos = nullptr;
      const cgltf_accessor *nrm = nullptr;
      const cgltf_accessor *uv = nullptr;
      for (cgltf_size at = 0; at < prim.attributes_count; ++at) {
        const cgltf_attribute &attr = prim.attributes[at];
        if (attr.type == cgltf_attribute_type_position && attr.index == 0) {
          pos = attr.data;
        } else if (attr.type == cgltf_attribute_type_normal &&
                   attr.index == 0) {
          nrm = attr.data;
        } else if (attr.type == cgltf_attribute_type_texcoord &&
                   attr.index == 0) {
          uv = attr.data;
        }
      }
      if (!pos) {
        continue;
      }

      const cgltf_accessor *indices = prim.indices;
      cgltf_size count = indices ? indices->count : pos->count;

      std::vector<Vertex> verts(count);
      for (cgltf_size v = 0; v < count; ++v) {
        cgltf_size idx = indices ? cgltf_accessor_read_index(indices, v) : v;
        Vertex &out = verts[v];
        cgltf_accessor_read_float(pos, idx, out.position, 3);
        if (nrm) {
          cgltf_accessor_read_float(nrm, idx, out.normal, 3);
        } else {
          out.normal[0] = out.normal[1] = 0.0f;
          out.normal[2] = 1.0f;
        }
        if (uv) {
          cgltf_accessor_read_float(uv, idx, out.texcoord, 2);
        } else {
          out.texcoord[0] = out.texcoord[1] = 0.0f;
        }
      }

      Primitive gp;
      gp.count = static_cast<GLsizei>(count);
      gp.node = static_cast<int>(i);
      gp.base_color = glm::vec4(1.0f);
      if (prim.material && prim.material->has_pbr_metallic_roughness) {
        const cgltf_float *bc =
            prim.material->pbr_metallic_roughness.base_color_factor;
        gp.base_color = glm::vec4(bc[0], bc[1], bc[2], bc[3]);
      }

      /* Local-space bounds for camera framing (from the POSITION accessor). */
      if (pos->has_min && pos->has_max) {
        gp.local_min = glm::vec3(pos->min[0], pos->min[1], pos->min[2]);
        gp.local_max = glm::vec3(pos->max[0], pos->max[1], pos->max[2]);
      } else {
        gp.local_min = glm::vec3(0.0f);
        gp.local_max = glm::vec3(0.0f);
      }

      glGenVertexArrays(1, &gp.vao);
      glBindVertexArray(gp.vao);
      glGenBuffers(1, &gp.vbo);
      glBindBuffer(GL_ARRAY_BUFFER, gp.vbo);
      glBufferData(GL_ARRAY_BUFFER, count * sizeof(Vertex), verts.data(),
                   GL_STATIC_DRAW);

      const GLsizei stride = sizeof(Vertex);
      glVertexAttribPointer(
          0, 3, GL_FLOAT, GL_FALSE, stride,
          reinterpret_cast<void *>(offsetof(Vertex, position)));
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                            reinterpret_cast<void *>(offsetof(Vertex, normal)));
      glEnableVertexAttribArray(1);
      glVertexAttribPointer(
          2, 2, GL_FLOAT, GL_FALSE, stride,
          reinterpret_cast<void *>(offsetof(Vertex, texcoord)));
      glEnableVertexAttribArray(2);
      glBindVertexArray(0);

      prims_.push_back(gp);
    }
  }

  cgltf_free(data);
}

GltfScene::~GltfScene() {
  for (const Primitive &p : prims_) {
    glDeleteBuffers(1, &p.vbo);
    glDeleteVertexArrays(1, &p.vao);
  }
}

/* Locate the keyframe segment around t and return its interpolation factor. */
static void find_segment(const std::vector<float> &times, float t, int &i0,
                         int &i1, float &f) {
  int n = static_cast<int>(times.size());
  if (t <= times.front()) {
    i0 = i1 = 0;
    f = 0.0f;
    return;
  }
  if (t >= times.back()) {
    i0 = i1 = n - 1;
    f = 0.0f;
    return;
  }
  int i = 0;
  while (i + 1 < n && times[i + 1] <= t) {
    ++i;
  }
  i0 = i;
  i1 = i + 1;
  float t0 = times[i0];
  float t1 = times[i1];
  f = (t1 > t0) ? (t - t0) / (t1 - t0) : 0.0f;
}

glm::vec3 GltfScene::sample_vec3(const Sampler &s, float t) {
  int i0, i1;
  float f;
  find_segment(s.times, t, i0, i1, f);
  glm::vec3 v0(s.values[i0]);
  if (s.interp == Interp::kStep || i0 == i1) {
    return v0;
  }
  return glm::mix(v0, glm::vec3(s.values[i1]), f);
}

glm::quat GltfScene::sample_quat(const Sampler &s, float t) {
  int i0, i1;
  float f;
  find_segment(s.times, t, i0, i1, f);
  glm::quat q0(s.values[i0].w, s.values[i0].x, s.values[i0].y, s.values[i0].z);
  if (s.interp == Interp::kStep || i0 == i1) {
    return q0;
  }
  glm::quat q1(s.values[i1].w, s.values[i1].x, s.values[i1].y, s.values[i1].z);
  return glm::normalize(glm::slerp(q0, q1, f));
}

glm::mat4 GltfScene::local_matrix(const Node &n, float t) const {
  if (n.has_matrix) {
    return n.matrix;
  }
  glm::vec3 trans =
      n.anim_t.active() ? sample_vec3(n.anim_t, t) : n.translation;
  glm::quat rot = n.anim_r.active() ? sample_quat(n.anim_r, t) : n.rotation;
  glm::vec3 scl = n.anim_s.active() ? sample_vec3(n.anim_s, t) : n.scale;

  glm::mat4 m = glm::translate(glm::mat4(1.0f), trans);
  m *= glm::mat4_cast(rot);
  m = glm::scale(m, scl);
  return m;
}

void GltfScene::update_world(int node, const glm::mat4 &parent_world, float t) {
  Node &n = nodes_[node];
  n.world = parent_world * local_matrix(n, t);
  for (int child : n.children) {
    update_world(child, n.world, t);
  }
}

void GltfScene::evaluate(float t) {
  for (int root : roots_) {
    update_world(root, glm::mat4(1.0f), t);
  }
}

float GltfScene::duration() const { return duration_; }

const std::vector<GltfScene::Primitive> &GltfScene::primitives() const {
  return prims_;
}

glm::mat4 GltfScene::node_world(int node) const { return nodes_[node].world; }
