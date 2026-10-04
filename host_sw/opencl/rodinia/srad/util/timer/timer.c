#include "./timer.h"

#include <sys/time.h>

long long get_time() {
  struct timeval tv;
  gettimeofday(&tv, 0);
  return (long long)tv.tv_sec * 1000000 + tv.tv_usec;
}
