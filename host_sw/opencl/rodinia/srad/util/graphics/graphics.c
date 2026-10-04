#include "./graphics.h"

#include <stdio.h>

void write_graphics(const char *filename, fp *input, int data_rows,
                    int data_cols, int major, int data_range) {
  FILE *fid;
  int i;
  int j;

  fid = fopen(filename, "w");
  if (fid == NULL) {
    printf("The file was not created/opened for writing\n");
    return;
  }

  fprintf(fid, "P2\n");
  fprintf(fid, "%d %d\n", data_cols, data_rows);
  fprintf(fid, "%d\n", data_range);

  if (major == 0) {
    for (i = 0; i < data_rows; i++) {
      for (j = 0; j < data_cols; j++) {
        fprintf(fid, "%d ", (int)input[i * data_cols + j]);
      }
      fprintf(fid, "\n");
    }
  } else {
    for (i = 0; i < data_rows; i++) {
      for (j = 0; j < data_cols; j++) {
        fprintf(fid, "%d ", (int)input[j * data_rows + i]);
      }
      fprintf(fid, "\n");
    }
  }

  fclose(fid);
}

void read_graphics(const char *filename, fp *input, int data_rows,
                   int data_cols, int major) {
  FILE *fid;
  int i;
  int j;
  char c;
  int temp;

  fid = fopen(filename, "r");
  if (fid == NULL) {
    printf("The file was not opened for reading\n");
    return;
  }

  i = 0;
  while (i < 3) {
    c = (char)fgetc(fid);
    if (c == '\n') {
      i = i + 1;
    }
  }

  if (major == 0) {
    for (i = 0; i < data_rows; i++) {
      for (j = 0; j < data_cols; j++) {
        if (fscanf(fid, "%d", &temp) != 1) {
          printf("The file did not contain enough image data\n");
          fclose(fid);
          return;
        }
        input[i * data_cols + j] = (fp)temp;
      }
    }
  } else {
    for (i = 0; i < data_rows; i++) {
      for (j = 0; j < data_cols; j++) {
        if (fscanf(fid, "%d", &temp) != 1) {
          printf("The file did not contain enough image data\n");
          fclose(fid);
          return;
        }
        input[j * data_rows + i] = (fp)temp;
      }
    }
  }

  fclose(fid);
}
