#include "instr.h"

void decode(RVInstr *instr, uint32_t word);

bool valid_compute_encoding(const RVInstr &inst, uint32_t word);
