#define WGINFO_DIM 0x0
#define WGINFO_OFFSET_WGID 0x4
#define WGINFO_OFFSET_LOCAL_SIZE 0x10
#define WGINFO_OFFSET_NUM_GROUPS 0x1C
#define WGINFO_OFFSET_GLOBAL_OFFSET 0x28
#define WGINFO_OFFSET_NUM_THREADS 0x34
#define WGINFO_OFFSET_TRAMPOLINE 0x38
#define WGINFO_OFFSET_KARG 0x40
#define WGINFO_OFFSET_STACK_BASE 0x48
#define WGINFO_OFFSET_STACK_SIZE 0x50

  .section        .text.start
  .globl          _start

_start:
  li              x1, 0
  li              x2, 0
  li              x3, 0
  li              x4, 0
  li              x5, 0
  li              x6, 0
  li              x7, 0
  li              x8, 0
  li              x9, 0
  li              x10, 0
  li              x11, 0
  li              x12, 0
  li              x13, 0
  li              x14, 0
  li              x15, 0
  li              x16, 0
  li              x17, 0
  li              x18, 0
  li              x19, 0
  li              x20, 0
  li              x21, 0
  li              x22, 0
  li              x23, 0
  li              x24, 0
  li              x25, 0
  li              x26, 0
  li              x27, 0
  li              x28, 0
  li              x29, 0
  li              x30, 0
  li              x31, 0

  csrr            t0, mhartid
  csrr            t1, mscratch
# Init stack
  ld              t1, WGINFO_OFFSET_STACK_BASE(t1) # stack base
  slli            sp, t0, 8                        # stack size = 0x100 = shift 8
  sub             sp, t1, sp
  fsa.pri.raise.n 1
  bnez            t0, 2f
# Init bss
  la              t0, _bss_start
  la              t1, _bss_end
  bge             t0, t1, 2f
1:
  sd              zero, 0(t0)
  addi            t0, t0, 8
  blt             t0, t1, 1b
2:
  fsa.pri.lower.n 1

# Obtain trampoline and arg address
  csrr            t0, mscratch
  ld              a0, WGINFO_OFFSET_KARG(t0)       # args address offset in WGInfo
  ld              t0, WGINFO_OFFSET_TRAMPOLINE(t0) # trampoline address offset in WGInfo
  jalr            ra, t0

# End
  ecall
1:
  j               1b
