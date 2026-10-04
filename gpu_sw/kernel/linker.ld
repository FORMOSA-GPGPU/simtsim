OUTPUT_ARCH(riscv)

MEMORY
{
  global_mem (rwx): ORIGIN = 0x00000000, LENGTH = 256M  /* 256 MB */
}

ENTRY(_start)

SECTIONS {

.text : {
  . = ALIGN(8);
  _start = .;
  KEEP(*(.text.start))
  *(.text)
  *(.text.*)
  . = ALIGN(8);
} > global_mem

.rodata : {
  . = ALIGN(8);
  /* Small RO data before large RO data */
  *(.srodata)
  *(.srodata.*)
  *(.rodata)
  *(.rodata.*)
  . = ALIGN(8);
} > global_mem

.data : {
  . = ALIGN(8);
  /* Small data before large data */
  *(.sdata)
  *(.sdata.*)
  *(.data);
  *(.data.*)
  . = ALIGN(8);
} > global_mem

.bss : {
  . = ALIGN(8);
  _bss_start = .;
  /* Small BSS before large BSS */
  *(.sbss)
  *(.sbss.*)
  *(.bss)
  *(.bss.*)
  *(COMMON)
  _bss_end = .;
  . = ALIGN(8);
} > global_mem

.stack 0x8000000 - (0x100 * 1024 * 48) (NOLOAD) : {
  _stack_end = .;
  /* threads_per_core * num_core */
  . += 0x0100 * 1024 * 48;
  _stack_start = .;
} > global_mem

}
