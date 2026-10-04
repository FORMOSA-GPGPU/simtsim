/* CUDA port of host_sw/opencl/rodinia/bfs for the GPUOcelot baseline. Same two
   kernels, same 256-thread work group, same graph file, same CPU reference
   check. */

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "common/bench.h"

#define MAX_THREADS_PER_BLOCK 256

struct Node {
  int starting;
  int no_of_edges;
};

__global__ void BFS_1(const Node *g_graph_nodes, const int *g_graph_edges,
                      char *g_graph_mask, char *g_updating_graph_mask,
                      char *g_graph_visited, int *g_cost,
                      const int no_of_nodes) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < no_of_nodes && g_graph_mask[tid]) {
    g_graph_mask[tid] = false;
    for (int i = g_graph_nodes[tid].starting;
         i < (g_graph_nodes[tid].no_of_edges + g_graph_nodes[tid].starting);
         i++) {
      int id = g_graph_edges[i];
      if (!g_graph_visited[id]) {
        g_cost[id] = g_cost[tid] + 1;
        g_updating_graph_mask[id] = true;
      }
    }
  }
}

__global__ void BFS_2(char *g_graph_mask, char *g_updating_graph_mask,
                      char *g_graph_visited, char *g_over,
                      const int no_of_nodes) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < no_of_nodes && g_updating_graph_mask[tid]) {
    g_graph_mask[tid] = true;
    g_graph_visited[tid] = true;
    *g_over = true;
    g_updating_graph_mask[tid] = false;
  }
}

/* Reference traversal, identical to the OpenCL host's run_bfs_cpu(). */
static void run_bfs_cpu(int no_of_nodes, Node *h_graph_nodes,
                        int edge_list_size, int *h_graph_edges,
                        char *h_graph_mask, char *h_updating_graph_mask,
                        char *h_graph_visited, int *h_cost_ref) {
  char stop;
  do {
    stop = false;
    for (int tid = 0; tid < no_of_nodes; tid++) {
      if (h_graph_mask[tid] == true) {
        h_graph_mask[tid] = false;
        for (int i = h_graph_nodes[tid].starting;
             i < (h_graph_nodes[tid].no_of_edges + h_graph_nodes[tid].starting);
             i++) {
          int id = h_graph_edges[i];
          if (!h_graph_visited[id]) {
            h_cost_ref[id] = h_cost_ref[tid] + 1;
            h_updating_graph_mask[id] = true;
          }
        }
      }
    }

    for (int tid = 0; tid < no_of_nodes; tid++) {
      if (h_updating_graph_mask[tid] == true) {
        h_graph_mask[tid] = true;
        h_graph_visited[tid] = true;
        stop = true;
        h_updating_graph_mask[tid] = false;
      }
    }
  } while (stop);
}

static void run_bfs_gpu(int no_of_nodes, int work_group_size,
                        Node *h_graph_nodes, int edge_list_size,
                        int *h_graph_edges, char *h_graph_mask,
                        char *h_updating_graph_mask, char *h_graph_visited,
                        int *h_cost) {
  char h_over;

  Node *d_graph_nodes;
  int *d_graph_edges;
  char *d_graph_mask, *d_updating_graph_mask, *d_graph_visited;
  int *d_cost;
  char *d_over;

  cudaMalloc((void **)&d_graph_nodes, no_of_nodes * sizeof(Node));
  cudaMalloc((void **)&d_graph_edges, edge_list_size * sizeof(int));
  cudaMalloc((void **)&d_graph_mask, no_of_nodes * sizeof(char));
  cudaMalloc((void **)&d_updating_graph_mask, no_of_nodes * sizeof(char));
  cudaMalloc((void **)&d_graph_visited, no_of_nodes * sizeof(char));
  cudaMalloc((void **)&d_cost, no_of_nodes * sizeof(int));
  cudaMalloc((void **)&d_over, sizeof(char));

  cudaMemcpy(d_graph_nodes, h_graph_nodes, no_of_nodes * sizeof(Node),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_graph_edges, h_graph_edges, edge_list_size * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_graph_mask, h_graph_mask, no_of_nodes * sizeof(char),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_updating_graph_mask, h_updating_graph_mask,
             no_of_nodes * sizeof(char), cudaMemcpyHostToDevice);
  cudaMemcpy(d_graph_visited, h_graph_visited, no_of_nodes * sizeof(char),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_cost, h_cost, no_of_nodes * sizeof(int),
             cudaMemcpyHostToDevice);

  /* The OpenCL helper pads the global size up to a multiple of the work group
     size, so the grid here covers the same NDRange. */
  int blocks = (no_of_nodes + work_group_size - 1) / work_group_size;

  do {
    h_over = false;
    cudaMemcpy(d_over, &h_over, sizeof(char), cudaMemcpyHostToDevice);

    ocelot_bench::begin();
    BFS_1<<<blocks, work_group_size>>>(d_graph_nodes, d_graph_edges,
                                       d_graph_mask, d_updating_graph_mask,
                                       d_graph_visited, d_cost, no_of_nodes);
    BFS_2<<<blocks, work_group_size>>>(d_graph_mask, d_updating_graph_mask,
                                       d_graph_visited, d_over, no_of_nodes);
    ocelot_bench::end();

    cudaMemcpy(&h_over, d_over, sizeof(char), cudaMemcpyDeviceToHost);
  } while (h_over);

  cudaMemcpy(h_cost, d_cost, no_of_nodes * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaFree(d_graph_nodes);
  cudaFree(d_graph_edges);
  cudaFree(d_graph_mask);
  cudaFree(d_updating_graph_mask);
  cudaFree(d_graph_visited);
  cudaFree(d_cost);
  cudaFree(d_over);
}

int main(int argc, char *argv[]) {
  ocelot_bench::init();

  if (argc < 2) {
    printf("graph file missing!\n");
    return 1;
  }

  FILE *fp = fopen(argv[1], "r");
  if (!fp) {
    printf("Error Reading graph file\n");
    return 1;
  }

  int no_of_nodes = 0;
  if (fscanf(fp, "%d", &no_of_nodes) != 1) {
    printf("Error Reading graph file\n");
    return 1;
  }

  int work_group_size = no_of_nodes;
  if (no_of_nodes > MAX_THREADS_PER_BLOCK) {
    work_group_size = MAX_THREADS_PER_BLOCK;
  }

  Node *h_graph_nodes = (Node *)malloc(sizeof(Node) * no_of_nodes);
  char *h_graph_mask = (char *)malloc(sizeof(char) * no_of_nodes);
  char *h_updating_graph_mask = (char *)malloc(sizeof(char) * no_of_nodes);
  char *h_graph_visited = (char *)malloc(sizeof(char) * no_of_nodes);

  for (int i = 0; i < no_of_nodes; i++) {
    int start, edgeno;
    if (fscanf(fp, "%d %d", &start, &edgeno) != 2) {
      printf("Error Reading graph file\n");
      return 1;
    }
    h_graph_nodes[i].starting = start;
    h_graph_nodes[i].no_of_edges = edgeno;
    h_graph_mask[i] = false;
    h_updating_graph_mask[i] = false;
    h_graph_visited[i] = false;
  }

  int source = 0;
  if (fscanf(fp, "%d", &source) != 1) {
    printf("Error Reading graph file\n");
    return 1;
  }
  source = 0;
  h_graph_mask[source] = true;
  h_graph_visited[source] = true;

  int edge_list_size = 0;
  if (fscanf(fp, "%d", &edge_list_size) != 1) {
    printf("Error Reading graph file\n");
    return 1;
  }

  int *h_graph_edges = (int *)malloc(sizeof(int) * edge_list_size);
  for (int i = 0; i < edge_list_size; i++) {
    int id, cost;
    if (fscanf(fp, "%d", &id) != 1 || fscanf(fp, "%d", &cost) != 1) {
      printf("Error Reading graph file\n");
      return 1;
    }
    h_graph_edges[i] = id;
  }
  fclose(fp);

  int *h_cost = (int *)malloc(sizeof(int) * no_of_nodes);
  int *h_cost_ref = (int *)malloc(sizeof(int) * no_of_nodes);
  for (int i = 0; i < no_of_nodes; i++) {
    h_cost[i] = -1;
    h_cost_ref[i] = -1;
  }
  h_cost[source] = 0;
  h_cost_ref[source] = 0;

  run_bfs_gpu(no_of_nodes, work_group_size, h_graph_nodes, edge_list_size,
              h_graph_edges, h_graph_mask, h_updating_graph_mask,
              h_graph_visited, h_cost);

  for (int i = 0; i < no_of_nodes; i++) {
    h_graph_mask[i] = false;
    h_updating_graph_mask[i] = false;
    h_graph_visited[i] = false;
  }
  h_graph_mask[source] = true;
  h_graph_visited[source] = true;
  run_bfs_cpu(no_of_nodes, h_graph_nodes, edge_list_size, h_graph_edges,
              h_graph_mask, h_updating_graph_mask, h_graph_visited,
              h_cost_ref);

  int errors = 0;
  for (int i = 0; i < no_of_nodes; i++) {
    if (h_cost_ref[i] != h_cost[i]) {
      errors++;
    }
  }

  free(h_graph_nodes);
  free(h_graph_mask);
  free(h_updating_graph_mask);
  free(h_graph_visited);
  free(h_graph_edges);
  free(h_cost);
  free(h_cost_ref);

  /* Return a constant rather than the error count. An exit status is truncated
     to its low 8 bits, so a count that is a multiple of 256 would report as
     success. */
  if (errors != 0) {
    printf("Failed! %d mismatches\n", errors);
    return 1;
  }

  ocelot_bench::report();
  printf("Passed!\n");
  return 0;
}
