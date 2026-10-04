__kernel void argmax_sampling(__global const float *logits,
                              __global int *next_token_id, const int vocab_size,
                              __local float *local_max_val,
                              __local int *local_max_idx) {
  int tid = get_local_id(0);
  int local_size = get_local_size(0);

  float max_val = -INFINITY;
  int max_idx = 0;

  /* Each thread finds its local max */
  for (int i = tid; i < vocab_size; i += local_size) {
    float val = logits[i];
    if (val > max_val) {
      max_val = val;
      max_idx = i;
    }
  }

  local_max_val[tid] = max_val;
  local_max_idx[tid] = max_idx;

  barrier(CLK_LOCAL_MEM_FENCE);

  /* reduction */
  for (int stride = local_size / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      if (local_max_val[tid + stride] > local_max_val[tid]) {
        local_max_val[tid] = local_max_val[tid + stride];
        local_max_idx[tid] = local_max_idx[tid + stride];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (tid == 0) {
    next_token_id[0] = local_max_idx[0];
  }
}
