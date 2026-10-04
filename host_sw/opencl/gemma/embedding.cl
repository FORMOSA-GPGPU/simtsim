__kernel void embedding_lookup(__global const float *embed_table,
                               __global float *hidden_state, const int token_id,
                               const int hidden_dim) {
  int i = get_global_id(0);

  if (i < hidden_dim) {
    /* Gemma3TextScaledWordEmbedding multiplies by sqrt(hidden_dim) */
    hidden_state[i] =
        embed_table[(token_id * hidden_dim) + i] * sqrt((float)hidden_dim);
  }
}
