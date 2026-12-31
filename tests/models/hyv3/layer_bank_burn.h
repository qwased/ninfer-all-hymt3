#pragma once

#include <cstddef>
#include <cuda_runtime.h>

// Read-only 256 MiB L2 flush for the temporary HYV3 layer-bank probe. The kernel exercises the
// SMs while filling L2, so the measured graph does not start at an idle-clock state.
void ninfer_layer_bank_burn(const void* data, std::size_t bytes, void* sink, cudaStream_t stream);
