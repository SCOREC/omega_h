#ifndef OMEGA_H_2DMESH_HPP
#define OMEGA_H_2DMESH_HPP

#include <Omega_h_mesh.hpp>

namespace Omega_h {

class Mesh2D final : public Mesh {
public:
  Mesh2D() = default;
  explicit Mesh2D(Library* library) : Mesh(library) {}

  void set_dim(Int dim_in) override;
  void set_dim(Int topo_dim_in, Int space_dim_in) override;
};

} // Omega_h

#endif //OMEGA_H_2DMESH_HPP
