/* CUDA port of host_sw/opencl/rodinia/hotspot3D for the GPUOcelot baseline.
   Same kernel, same 64x4 work group, same input decks, same CPU reference and
   accuracy metric. */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/bench.h"

#define STR_SIZE (256)
#define MAX_PD (3.0e6)
#define PRECISION 0.001
#define SPEC_HEAT_SI 1.75e6
#define K_SI 100
#define FACTOR_CHIP 0.5

#define WG_SIZE_X (64)
#define WG_SIZE_Y (4)

static float t_chip = 0.0005;
static float chip_height = 0.016;
static float chip_width = 0.016;
static float amb_temp = 80.0;

__global__ void hotspotOpt1(float *p, float *tIn, float *tOut, float sdc,
                            int nx, int ny, int nz, float ce, float cw,
                            float cn, float cs, float ct, float cb, float cc) {
  float amb_temp = 80.0;

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int c = i + j * nx;
  int xy = nx * ny;

  int W = (i == 0) ? c : c - 1;
  int E = (i == nx - 1) ? c : c + 1;
  int N = (j == 0) ? c : c - nx;
  int S = (j == ny - 1) ? c : c + nx;

  float temp1, temp2, temp3;
  temp1 = temp2 = tIn[c];
  temp3 = tIn[c + xy];
  tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S] +
            cn * tIn[N] + cb * temp1 + ct * temp3 + sdc * p[c] +
            ct * amb_temp;
  c += xy;
  W += xy;
  E += xy;
  N += xy;
  S += xy;

  for (int k = 1; k < nz - 1; ++k) {
    temp1 = temp2;
    temp2 = temp3;
    temp3 = tIn[c + xy];
    tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S] +
              cn * tIn[N] + cb * temp1 + ct * temp3 + sdc * p[c] +
              ct * amb_temp;
    c += xy;
    W += xy;
    E += xy;
    N += xy;
    S += xy;
  }
  temp1 = temp2;
  temp2 = temp3;
  tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S] +
            cn * tIn[N] + cb * temp1 + ct * temp3 + sdc * p[c] +
            ct * amb_temp;
}

static void fatal(const char *s) {
  fprintf(stderr, "Error: %s\n", s);
  exit(1);
}

static void readinput(float *vect, int grid_rows, int grid_cols, int layers,
                      char *file) {
  FILE *fp;
  char str[STR_SIZE];
  float val;

  if ((fp = fopen(file, "r")) == 0) fatal("The file was not opened");

  for (int i = 0; i <= grid_rows - 1; i++) {
    for (int j = 0; j <= grid_cols - 1; j++) {
      for (int k = 0; k <= layers - 1; k++) {
        if (fgets(str, STR_SIZE, fp) == NULL) fatal("Error reading file\n");
        if (feof(fp)) fatal("not enough lines in file");
        if ((sscanf(str, "%f", &val) != 1)) fatal("invalid file format");
        vect[i * grid_cols + j + k * grid_rows * grid_cols] = val;
      }
    }
  }

  fclose(fp);
}

static void writeoutput(float *vect, int grid_rows, int grid_cols, int layers,
                        char *file) {
  int index = 0;
  FILE *fp;
  char str[STR_SIZE];

  if ((fp = fopen(file, "w")) == 0) printf("The file was not opened\n");

  for (int i = 0; i < grid_rows; i++) {
    for (int j = 0; j < grid_cols; j++) {
      for (int k = 0; k < layers; k++) {
        sprintf(str, "%d\t%g\n", index,
                vect[i * grid_cols + j + k * grid_rows * grid_cols]);
        fputs(str, fp);
        index++;
      }
    }
  }

  fclose(fp);
}

static void computeTempCPU(float *pIn, float *tIn, float *tOut, int nx, int ny,
                           int nz, float Cap, float Rx, float Ry, float Rz,
                           float dt, float amb_temp, int numiter) {
  float ce, cw, cn, cs, ct, cb, cc;
  float *finalOut = tOut;
  float stepDivCap = dt / Cap;
  ce = cw = stepDivCap / Rx;
  cn = cs = stepDivCap / Ry;
  ct = cb = stepDivCap / Rz;

  cc = 1.0 - (2.0 * ce + 2.0 * cn + 3.0 * ct);

  int i = 0;
  do {
    for (int z = 0; z < nz; z++) {
      for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
          int c = x + y * nx + z * nx * ny;

          int w = (x == 0) ? c : c - 1;
          int e = (x == nx - 1) ? c : c + 1;
          int n = (y == 0) ? c : c - nx;
          int s = (y == ny - 1) ? c : c + nx;
          int b = (z == 0) ? c : c - nx * ny;
          int t = (z == nz - 1) ? c : c + nx * ny;

          tOut[c] = tIn[c] * cc + tIn[n] * cn + tIn[s] * cs + tIn[e] * ce +
                    tIn[w] * cw + tIn[t] * ct + tIn[b] * cb +
                    (dt / Cap) * pIn[c] + ct * amb_temp;
        }
      }
    }
    float *temp = tIn;
    tIn = tOut;
    tOut = temp;
    i++;
  } while (i < numiter);

  if (tIn != finalOut) memcpy(finalOut, tIn, nx * ny * nz * sizeof(float));
}

static float accuracy(float *arr1, float *arr2, int len) {
  float err = 0.0;
  for (int i = 0; i < len; i++) {
    err += (arr1[i] - arr2[i]) * (arr1[i] - arr2[i]);
  }
  return (float)sqrt(err / len);
}

static void usage(char **argv) {
  fprintf(stderr,
          "Usage: %s <rows/cols> <layers> <iterations> <powerFile> <tempFile> "
          "<outputFile>\n",
          argv[0]);
  exit(1);
}

int main(int argc, char **argv) {
  ocelot_bench::init();

  if (argc != 7) {
    usage(argv);
  }

  int iterations = atoi(argv[3]);
  char *pfile = argv[4];
  char *tfile = argv[5];
  char *ofile = argv[6];
  int numCols = atoi(argv[1]);
  int numRows = atoi(argv[1]);
  int layers = atoi(argv[2]);

  float dx = chip_height / numRows;
  float dy = chip_width / numCols;
  float dz = t_chip / layers;

  float Cap = FACTOR_CHIP * SPEC_HEAT_SI * t_chip * dx * dy;
  float Rx = dy / (2.0 * K_SI * t_chip * dx);
  float Ry = dx / (2.0 * K_SI * t_chip * dy);
  float Rz = dz / (K_SI * dx * dy);

  float max_slope = MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI);
  float dt = PRECISION / max_slope;

  float ce, cw, cn, cs, ct, cb, cc;
  float stepDivCap = dt / Cap;
  ce = cw = stepDivCap / Rx;
  cn = cs = stepDivCap / Ry;
  ct = cb = stepDivCap / Rz;

  cc = 1.0 - (2.0 * ce + 2.0 * cn + 3.0 * ct);

  int size = numCols * numRows * layers;
  float *tIn = (float *)calloc(size, sizeof(float));
  float *pIn = (float *)calloc(size, sizeof(float));
  float *tempCopy = (float *)malloc(size * sizeof(float));
  float *tempOut = (float *)calloc(size, sizeof(float));
  int count = size;

  readinput(tIn, numRows, numCols, layers, tfile);
  readinput(pIn, numRows, numCols, layers, pfile);
  memcpy(tempCopy, tIn, size * sizeof(float));

  float *d_a, *d_b, *d_c;
  cudaMalloc((void **)&d_a, sizeof(float) * count);
  cudaMalloc((void **)&d_b, sizeof(float) * count);
  cudaMalloc((void **)&d_c, sizeof(float) * count);

  cudaMemcpy(d_a, tIn, sizeof(float) * count, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, pIn, sizeof(float) * count, cudaMemcpyHostToDevice);
  cudaMemcpy(d_c, tempOut, sizeof(float) * count, cudaMemcpyHostToDevice);

  dim3 block(WG_SIZE_X, WG_SIZE_Y);
  dim3 grid(numCols / WG_SIZE_X, numRows / WG_SIZE_Y);

  for (int j = 0; j < iterations; j++) {
    ocelot_bench::begin();
    hotspotOpt1<<<grid, block>>>(d_b, d_a, d_c, stepDivCap, numCols, numRows,
                                 layers, ce, cw, cn, cs, ct, cb, cc);
    ocelot_bench::end();

    float *temp = d_a;
    d_a = d_c;
    d_c = temp;
  }

  cudaMemcpy(tempOut, d_a, sizeof(float) * count, cudaMemcpyDeviceToHost);

  float *answer = (float *)calloc(size, sizeof(float));
  computeTempCPU(pIn, tempCopy, answer, numCols, numRows, layers, Cap, Rx, Ry,
                 Rz, dt, amb_temp, iterations);

  float acc = accuracy(tempOut, answer, numRows * numCols * layers);
  printf("Accuracy: %e\n", acc);

  writeoutput(tempOut, numRows, numCols, layers, ofile);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  /* The OpenCL host only prints this residual. Both run the same number of
     iterations from the same deck, so anything past rounding is a failure. */
  if (!(acc < 1.0e-3f)) {
    printf("Failed! RMS error %e\n", acc);
    return 1;
  }

  ocelot_bench::report();
  printf("Passed!\n");
  return 0;
}
