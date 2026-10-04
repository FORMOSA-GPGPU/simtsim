#pragma once
#include "instr.h"

class Warp;
struct ExecResult {
  enum class State {
    NORMAL = 0,
    BARRED,
    EXCEPTIONED,
    DIVERGED,
    UNIMPL,
  } res;
};

typedef ExecResult (*ExecOp)(Warp &, const RVInstr &);

extern const ExecOp exec_table[];
