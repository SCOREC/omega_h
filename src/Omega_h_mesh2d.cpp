//
// Created by Matthew McCall on 1/29/24.
//

#include "Omega_h_mesh2d.hpp"

namespace Omega_h {

void Mesh2D::set_dim(Int dim_in) {
  if (dim_in != 1 && dim_in != 2)
    Omega_h_fail("Mesh2D::set_dim: require dimension 1 or 2, got %d\n", dim_in);
  Mesh::set_dim(dim_in);
}

void Mesh2D::set_dim(Int topo_dim_in, Int space_dim_in) {
  if (space_dim_in > 2)
    Omega_h_fail("Mesh2D::set_dim: require spatial dimension at most 2, got %d\n",
        space_dim_in);
  Mesh::set_dim(topo_dim_in, space_dim_in);
}

} // Omega_h
