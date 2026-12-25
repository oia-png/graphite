// include/basalt/kernels/mxfp4_units_rows.hpp - MXFP4 down matrices kept by hidden unit (kernels/cpu/mxfp4_units.hpp) back to
// rows on the card, so that an expert goes there as it lies in RAM and no processor thread turns it on the way.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

/// One down matrix, both ends on the card and apart from each other: `from` as the RAM place has it, its tiles in `units`
/// (bit t: tile t) by hidden unit and the others in rows, `to` all in rows.
struct UnitsTurn {
    const uint8_t* from = nullptr;
    uint8_t* to = nullptr;
    uint32_t units = 0;
};

/// `n` matrices of `n_out` rows of `n_ff` values (cpu::mxfp4_units_fits), queued on `stream`: the bytes of
/// cpu::mxfp4_units_to_rows.
cudaError_t mxfp4_units_to_rows(const UnitsTurn* turns, int n, int n_ff, int n_out, cudaStream_t stream);

}  // namespace basalt::kernels
