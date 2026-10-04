#pragma once

namespace llvm::orc {
class LLJIT;
}

void register_aot_helpers(llvm::orc::LLJIT &jit);
