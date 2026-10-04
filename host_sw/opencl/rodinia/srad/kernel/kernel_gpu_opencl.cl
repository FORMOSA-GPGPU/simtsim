#include "./main.h"

__kernel void extract_kernel(long d_ne, __global fp *d_i) {
  int bx = get_group_id(0);
  int tx = get_local_id(0);
  int ei = bx * NUMBER_THREADS + tx;

  if (ei < d_ne) {
    d_i[ei] = exp(d_i[ei] / 255);
  }
}

__kernel void prepare_kernel(long d_ne, __global fp *d_i, __global fp *d_sums,
                             __global fp *d_sums2) {
  int bx = get_group_id(0);
  int tx = get_local_id(0);
  int ei = bx * NUMBER_THREADS + tx;

  if (ei < d_ne) {
    d_sums[ei] = d_i[ei];
    d_sums2[ei] = d_i[ei] * d_i[ei];
  }
}

__kernel void reduce_kernel(long d_ne, long d_no, int d_mul,
                            __global fp *d_sums, __global fp *d_sums2,
                            int grid_dim) {
  int bx = get_group_id(0);
  int tx = get_local_id(0);
  int base = bx * NUMBER_THREADS;
  int out_index = base * d_mul;
  int count = NUMBER_THREADS;
  fp sum = 0;
  fp sum2 = 0;
  int i;

  if (tx != 0 || base >= d_no) {
    return;
  }

  if (bx == grid_dim - 1 && d_no - base < NUMBER_THREADS) {
    count = (int)(d_no - base);
  }

  for (i = 0; i < count; i++) {
    int src_index = (base + i) * d_mul;
    if (src_index < d_ne) {
      sum += d_sums[src_index];
      sum2 += d_sums2[src_index];
    }
  }

  d_sums[out_index] = sum;
  d_sums2[out_index] = sum2;
}

__kernel void srad_kernel(fp d_lambda, int d_nr, int d_nc, long d_ne,
                          __global int *d_i_n, __global int *d_i_s,
                          __global int *d_j_e, __global int *d_j_w,
                          __global fp *d_d_n, __global fp *d_d_s,
                          __global fp *d_d_e, __global fp *d_d_w, fp d_q0sqr,
                          __global fp *d_c, __global fp *d_i) {
  int bx = get_group_id(0);
  int tx = get_local_id(0);
  int ei = bx * NUMBER_THREADS + tx;
  int row = (ei + 1) % d_nr - 1;
  int col = (ei + 1) / d_nr;
  fp d_jc;
  fp d_d_n_loc;
  fp d_d_s_loc;
  fp d_d_w_loc;
  fp d_d_e_loc;
  fp d_c_loc;
  fp d_g2;
  fp d_l;
  fp d_num;
  fp d_den;
  fp d_qsqr;

  if ((ei + 1) % d_nr == 0) {
    row = d_nr - 1;
    col = col - 1;
  }

  if (ei < d_ne) {
    d_jc = d_i[ei];
    d_d_n_loc = d_i[d_i_n[row] + d_nr * col] - d_jc;
    d_d_s_loc = d_i[d_i_s[row] + d_nr * col] - d_jc;
    d_d_w_loc = d_i[row + d_nr * d_j_w[col]] - d_jc;
    d_d_e_loc = d_i[row + d_nr * d_j_e[col]] - d_jc;

    d_g2 = (d_d_n_loc * d_d_n_loc + d_d_s_loc * d_d_s_loc +
            d_d_w_loc * d_d_w_loc + d_d_e_loc * d_d_e_loc) /
           (d_jc * d_jc);
    d_l = (d_d_n_loc + d_d_s_loc + d_d_w_loc + d_d_e_loc) / d_jc;
    d_num = (0.5f * d_g2) - ((1.0f / 16.0f) * (d_l * d_l));
    d_den = 1 + (0.25f * d_l);
    d_qsqr = d_num / (d_den * d_den);
    d_den = (d_qsqr - d_q0sqr) / (d_q0sqr * (1 + d_q0sqr));
    d_c_loc = 1.0f / (1.0f + d_den);

    if (d_c_loc < 0) {
      d_c_loc = 0;
    } else if (d_c_loc > 1) {
      d_c_loc = 1;
    }

    d_d_n[ei] = d_d_n_loc;
    d_d_s[ei] = d_d_s_loc;
    d_d_w[ei] = d_d_w_loc;
    d_d_e[ei] = d_d_e_loc;
    d_c[ei] = d_c_loc;
  }
}

__kernel void srad2_kernel(fp d_lambda, int d_nr, int d_nc, long d_ne,
                           __global int *d_i_n, __global int *d_i_s,
                           __global int *d_j_e, __global int *d_j_w,
                           __global fp *d_d_n, __global fp *d_d_s,
                           __global fp *d_d_e, __global fp *d_d_w,
                           __global fp *d_c, __global fp *d_i) {
  int bx = get_group_id(0);
  int tx = get_local_id(0);
  int ei = bx * NUMBER_THREADS + tx;
  int row = (ei + 1) % d_nr - 1;
  int col = (ei + 1) / d_nr;
  fp d_c_n;
  fp d_c_s;
  fp d_c_w;
  fp d_c_e;
  fp d_d;

  if ((ei + 1) % d_nr == 0) {
    row = d_nr - 1;
    col = col - 1;
  }

  if (ei < d_ne) {
    d_c_n = d_c[ei];
    d_c_s = d_c[d_i_s[row] + d_nr * col];
    d_c_w = d_c[ei];
    d_c_e = d_c[row + d_nr * d_j_e[col]];
    d_d = d_c_n * d_d_n[ei] + d_c_s * d_d_s[ei] + d_c_w * d_d_w[ei] +
          d_c_e * d_d_e[ei];
    d_i[ei] = d_i[ei] + 0.25f * d_lambda * d_d;
  }
}

__kernel void compress_kernel(long d_ne, __global fp *d_i) {
  int bx = get_group_id(0);
  int tx = get_local_id(0);
  int ei = bx * NUMBER_THREADS + tx;

  if (ei < d_ne) {
    d_i[ei] = log(d_i[ei]) * 255;
  }
}
