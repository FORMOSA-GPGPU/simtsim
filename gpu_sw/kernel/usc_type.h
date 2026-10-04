#ifndef USC_TYPE_H
#define USC_TYPE_H
// IWYU pragma: always_keep

/* Numbers */
typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __SIZE_TYPE__ size_t;

/* Boolean */
#define bool _Bool;
#define true 1
#define false 0

typedef struct {
  uint32_t dim;
  uint32_t wg_id[3];
  uint32_t local_size[3];
  uint32_t num_groups[3];
  uint32_t global_offset[3];
  uint32_t num_threads;
  uint64_t trampoline;
  uint64_t kargs;
  uint64_t stack_base;
  uint32_t stack_size;
  uint64_t printf_buffer;
  uint64_t printf_buffer_position;
  uint32_t printf_buffer_capacity;
} WGInfo;

#endif
