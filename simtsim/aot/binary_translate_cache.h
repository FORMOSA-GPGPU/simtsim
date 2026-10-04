#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "execute.h"
#include "instr.h"

using AOTFunc = ExecResult (*)(void *);
using AOTCache = std::unordered_map<uint64_t, AOTFunc>;

struct CTBlock {
  uint64_t addr;
  std::vector<RVInstr> inst;
  std::vector<ExecOp> func;

  void print() const;
};

using CTCache = std::unordered_map<uint64_t, CTBlock>;
