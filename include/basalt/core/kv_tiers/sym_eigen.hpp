// include/basalt/core/kv_tiers/sym_eigen.hpp - the eigen decomposition of a real symmetric matrix in fp64, on the CPU
// (the KVTC fit's PCA): Householder tridiagonalization, the reflectors accumulated, then the implicit QL iteration with
// Wilkinson shifts (the EISPACK tred2/tql2 algorithms). The passes over the matrix and its rotations run on threads.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core::kv_tiers {

/// A [n][n] (row-major, both triangles) -> values [n], descending, and vectors [n][n]: row i is the unit eigenvector of
/// values[i]. A is the work space (its contents are lost). threads <= 0: the hardware's.
void sym_eigen(std::vector<double>& A, int64_t n, std::vector<double>& values, std::vector<double>& vectors,
               int threads);

}  // namespace basalt::core::kv_tiers
