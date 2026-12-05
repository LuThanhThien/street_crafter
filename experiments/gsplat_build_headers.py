"""Keep PyTorch's Python bindings out of NVCC's device compilation on low-RAM WSL."""
import sys
from pathlib import Path

CUDA_HEADERS = """#ifdef __CUDACC__
#ifndef AT_PER_OPERATOR_HEADERS
#define AT_PER_OPERATOR_HEADERS
#endif
#include <ATen/core/Tensor.h>
#include <ATen/ops/cumsum.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <ATen/TensorOperators.h>
#include <c10/cuda/CUDAStream.h>
namespace torch {
using namespace at;
constexpr auto kFloat32 = at::kFloat;
constexpr auto kInt32 = at::kInt;
constexpr auto kInt64 = at::kLong;
}
#else
#include <torch/extension.h>
#endif"""


def main():
    header = Path(sys.argv[1]) / "gsplat/cuda/include/bindings.h"
    text = header.read_text()
    if CUDA_HEADERS in text:
        return
    if text.count("#include <torch/extension.h>") != 1:
        raise ValueError("Expected gsplat 1.4.0 bindings.h")
    header.write_text(text.replace("#include <torch/extension.h>", CUDA_HEADERS))


if __name__ == "__main__":
    main()
