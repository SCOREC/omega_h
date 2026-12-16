#include "coords_test.hpp"
#include "Omega_h_bbox.hpp"
#include "Omega_h_scatterplot.hpp"
#include <sstream>
#include <string>
#include <iostream>

#include "Omega_h_array_ops.hpp"
#include "Omega_h_build.hpp"
#include "Omega_h_compare.hpp"
#include "Omega_h_file.hpp"
#include "Omega_h_mdspan.hpp"
#include "Omega_h_for.hpp"
#include "Omega_h_vtk.hpp"

using namespace Omega_h;
#include "embedded_gates_test.hpp"
#include "embedded_fixture_test.hpp"
#include "Omega_h_base64.hpp"
#include <vector>

static void require_impl(bool condition, int line) {
  if (!condition) Omega_h_fail("embedded mesh test failed at line %d\n", line);
}
#define require(condition) require_impl(condition, __LINE__)

#ifdef OMEGA_H_THROW
template <class F> static void rejects(F f) {
  bool caught = false;
  try { f(); } catch (Omega_h::exception const&) { caught = true; }
  require(caught);
}
#endif

OMEGA_H_ALLOW_DEPRECATED_BEGIN
static void check_deprecated(Mesh& ordinary, Mesh& embedded) {
  require(ordinary.coords() == ordinary.retain_coords_storage());
#ifdef OMEGA_H_THROW
  rejects([&] { (void)embedded.coords(); });
#else
  (void)embedded;
#endif
}
OMEGA_H_ALLOW_DEPRECATED_END

static void check_coordinate_algorithms(Mesh& mesh) {
  auto coords = mesh.coords_view<3>();
  auto centers_storage = average_coords(&mesh, FACE, coords);
  auto centers = make_coords_view<3>(centers_storage);
  auto host_centers_host_storage = copy_coords_to_host(centers);
  auto host_centers = make_coords_view<3>(host_centers_host_storage);
  for (LO e = 0; e < mesh.nelems(); ++e) {
    require(are_close(host_centers(e, 0), 0.3 + 1.0 / 3.0));
    if (are_close(host_centers(e, 2), 2.5))
      require(are_close(host_centers(e, 1), -1.2 + 1.0 / 3.0));
    else {
      require(are_close(host_centers(e, 1), -1.2));
      require(are_close(host_centers(e, 2), 2.5 + 1.0 / 3.0));
    }
  }
  auto subset_storage = average_coords(&mesh, FACE, LOs({1, 0}), coords);
  HostRead<Real> subset_host(subset_storage);
  auto subset = make_coords_view<3>(subset_host);
  for (Int d = 0; d < 3; ++d) {
    require(subset(0, d) == host_centers(1, d));
    require(subset(1, d) == host_centers(0, d));
  }
  auto vertices_storage = average_coords(&mesh, VERT, LOs({3, 0}), coords);
  HostRead<Real> vertices_host(vertices_storage);
  auto vertices = make_coords_view<3>(vertices_host);
  auto original_host_storage = copy_coords_to_host(coords);
  auto original = make_coords_view<3>(original_host_storage);
  for (Int d = 0; d < 3; ++d) {
    require(vertices(0, d) == original(3, d));
    require(vertices(1, d) == original(0, d));
  }
  HostRead<Real> projected(get_linear_scatter_coords<3>(
      centers, vector_3(0, 0, 1), vector_3(0, 0, 0)));
  for (LO e = 0; e < mesh.nelems(); ++e)
    require(projected[e] == host_centers(e, 2));
  auto before = get_bounding_box<3>(&mesh);
  auto minimum = vector_3(0.3, -1.2, 2.5);
  auto maximum = vector_3(1.3, -0.2, 3.5);
  for (Int d = 0; d < 3; ++d) {
    require(are_close(before.min[d], minimum[d]));
    require(are_close(before.max[d], maximum[d]));
  }
  reorder_by_hilbert(&mesh);
  require(mesh.topo_dim() == 2 && mesh.dim() == 3 && mesh.nverts() == 4);
  require(are_close(get_sum(mesh.ask_sizes()), 1.0));
  auto after = get_bounding_box<3>(&mesh);
  for (Int d = 0; d < 3; ++d) {
    require(before.min[d] == after.min[d]);
    require(before.max[d] == after.max[d]);
  }
}

static void check_storage_lifetime(Mesh& mesh) {
  // Ensure the mesh is the only initial owner of this fresh allocation.
  mesh.set_coords<3>(deep_copy(mesh.retain_coords_storage()));
  auto keep_alive = mesh.retain_coords_storage();
  auto previous = mesh.coords_view<3>();
  auto old_area = get_sum(mesh.ask_sizes());
  require(previous.data_handle() == keep_alive.data());
  // The mesh must retain this temporary owning buffer after the call returns.
  mesh.set_coords<3>(Reals(Write<Real>(mesh.nverts() * 3, 42.0)));
  require(get_sum(mesh.ask_sizes()) == 0.0);
  auto current_storage = copy_coords_to_host(mesh.coords_view<3>());
  auto current = make_coords_view<3>(current_storage);
  for (LO v = 0; v < current.extent(0); ++v)
    for (Int d = 0; d < 3; ++d) require(current(v, d) == 42.0);
  require(test::coords_equal(previous, make_coords_view<3>(keep_alive)));
  mesh.set_coords<3>(keep_alive);
  require(are_close(get_sum(mesh.ask_sizes()), old_area));
}

struct OtherMemorySpace {};
static_assert(std::is_same<typename CoordsView<3>::accessor_type::memory_space,
    CoordsMemorySpace>::value, "coordinate spans retain the allocation space");
static_assert(std::is_constructible<CoordsView<3>, CoordsWriteView<3>>::value,
    "mutable spans convert to const spans");
static_assert(!std::is_constructible<CoordsWriteView<3>, CoordsView<3>>::value,
    "const coordinates cannot become writable");
static_assert(!std::is_constructible<CoordsView<3>,
    CoordsView<3, OtherMemorySpace>>::value, "memory tags cannot be changed implicitly");
template <class T, class = void> struct CanSetCoords : std::false_type {};
template <class T> struct CanSetCoords<T, std::void_t<decltype(
    std::declval<Mesh&>().set_coords(std::declval<T>()))>> : std::true_type {};
static_assert(CanSetCoords<Reals>::value && CanSetCoords<Write<Real>>::value,
    "set_coords accepts owning storage");
static_assert(!CanSetCoords<CoordsView<3>>::value && !CanSetCoords<CoordsWriteView<3>>::value,
    "set_coords rejects borrowed storage");

static void check_view_after_mesh_destruction(Library& lib) {
  auto retained = [&] {
    auto mesh = build_box(lib.self(), OMEGA_H_SIMPLEX, 1, 1, 1, 1, 1, 1);
    auto storage = mesh.retain_coords_storage();
    return std::make_pair(storage, mesh.coords_view<3>());
  }();
  require(retained.second.data_handle() == retained.first.data());
  auto host_storage = copy_coords_to_host(retained.second);
  auto host = make_coords_view<3>(host_storage);
  require(host.extent(0) == 8);
  Real sum = 0;
  for (LO v = 0; v < host.extent(0); ++v)
    for (Int d = 0; d < 3; ++d) sum += host(v, d);
  require(sum == 12.0);
}

static void check_geometry(Library& lib) {
  for (Int tdim = 1; tdim <= 2; ++tdim) {
    auto base = build_box(lib.self(), OMEGA_H_SIMPLEX, 1, 1, 0, 4, tdim == 2 ? 4 : 0, 0);
    for (Int sdim = tdim + 1; sdim <= 3; ++sdim) {
      Mesh embedded(&lib);
      build_embedded_from_elems_and_coords(&embedded, OMEGA_H_SIMPLEX, tdim, sdim,
          base.ask_verts_of(tdim), embedded_test::embed(base.coords_view(), sdim));
      embedded_test::classify(embedded);
      require(are_close(embedded.ask_sizes(), base.ask_sizes(), 1e-12));
      auto lengths = measure_edges_real(&embedded);
      auto original_host_storage = copy_coords_to_host(base.coords_view());
      auto original = make_coords_view<>(original_host_storage, base.coords_view().extent(1));
      HostRead<Real> actual(lengths);
      HostRead<LO> edges(embedded.ask_verts_of(EDGE));
      for (LO e = 0; e < embedded.nedges(); ++e) {
        Real squared = 0;
        for (Int d = 0; d < tdim; ++d) {
          auto delta = original(edges[e * 2], d) - original(edges[e * 2 + 1], d);
          squared += delta * delta;
        }
        require(std::abs(actual[e] - std::sqrt(squared)) < 1e-12);
      }
      require(are_close(embedded.ask_lengths(), lengths, 1e-12));
      require(std::abs(get_sum(embedded.ask_sizes()) - 1.0) < 1e-12);
    }
  }
  // Two unit right triangles folded along their shared edge: total area is 1.
  Mesh folded(&lib);
  build_embedded_from_elems_and_coords(&folded, OMEGA_H_SIMPLEX, 2, 3,
      LOs({0, 1, 2, 1, 0, 3}),
      Reals({0.3, -1.2, 2.5, 1.3, -1.2, 2.5, 0.3, -0.2, 2.5, 0.3, -1.2, 3.5}));
  require(std::abs(get_sum(folded.ask_sizes()) - 1.0) < 1e-12);
  folded.add_tag(FACE, "surface_tensor", 3, Reals({1, 2, 3, 4, 5, 6}),
      false, ArrayType::SymmetricSquareMatrix);
  TagSet tags;
  tags[FACE].insert("surface_tensor");
  std::ostringstream out;
  vtk::write_vtu(out, &folded, -1, tags, false);
  auto text = out.str();
  std::istringstream vtk_input(text);
  Mesh vtk_mesh(&lib);
  vtk::read_vtu(vtk_input, lib.self(), &vtk_mesh);
  require(vtk_mesh.topo_dim() == 2 && vtk_mesh.dim() == 3);
  require(test::coords_equal(vtk_mesh.coords_view<3>(), folded.coords_view<3>()));
  require(vtk_mesh.get_array<Real>(FACE, "surface_tensor") ==
      folded.get_array<Real>(FACE, "surface_tensor"));
  auto unlabelled = text;
  std::string const space_dim_attribute = " Omega_hSpatialDimension=\"3\"";
  auto attribute_pos = unlabelled.find(space_dim_attribute);
  require(attribute_pos != std::string::npos);
  unlabelled.erase(attribute_pos, space_dim_attribute.size());
  std::istringstream unlabelled_input(unlabelled);
  Mesh inferred(&lib);
  vtk::read_vtu(unlabelled_input, lib.self(), &inferred);
  require(inferred.topo_dim() == 2 && inferred.dim() == 3);
  require(test::coords_equal(inferred.coords_view<3>(), folded.coords_view<3>()));
  auto decode_array = [&](std::size_t pos, std::size_t count) {
    require(pos != std::string::npos);
    auto array_end = text.find('>', pos);
    require(array_end != std::string::npos);
    auto begin = array_end + 1;
    auto end = text.find("</DataArray>", begin);
    require(end != std::string::npos);
    std::istringstream encoded_stream(text.substr(begin, end - begin));
    encoded_stream >> std::ws;
    auto encoded = base64::read_encoded(encoded_stream);
    auto header_size = base64::encoded_size(sizeof(std::uint64_t));
    require(encoded.size() >= header_size);
    std::uint64_t bytes = 0;
    base64::decode(encoded.substr(0, header_size), &bytes, sizeof(bytes));
    if (!is_little_endian_cpu()) binary::swap_bytes(bytes);
    require(bytes == count * sizeof(Real));
    require(encoded.size() == header_size + base64::encoded_size(bytes));
    std::vector<Real> decoded(count);
    base64::decode(encoded.substr(header_size), decoded.data(), bytes);
    if (!is_little_endian_cpu())
      for (auto& value : decoded) binary::swap_bytes(value);
    return decoded;
  };
  auto points = text.find("<DataArray", text.find("<Points>"));
  auto decoded = decode_array(points, folded.nverts() * 3);
  auto tensor = text.find("Name=\"surface_tensor\"");
  require(decode_array(tensor, folded.nelems() * 6) ==
      std::vector<Real>({1, 2, 0, 3, 0, 0, 4, 5, 0, 6, 0, 0}));
  auto expected_host_storage = copy_coords_to_host(folded.coords_view<3>());
  auto expected = make_coords_view<3>(expected_host_storage);
  for (LO v = 0; v < expected.extent(0); ++v)
    for (Int d = 0; d < 3; ++d) require(decoded[v * 3 + d] == expected(v, d));
  check_coordinate_algorithms(folded);
}

static void check_embedded_io(Library& lib) {
  std::istringstream input(
      "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
      "$Nodes\n3\n1 0 0 2\n2 1 0 2\n3 0 1 2\n$EndNodes\n"
      "$Elements\n1\n1 2 2 1 1 1 2 3\n$EndElements\n");
  auto mesh = gmsh::read(input, lib.self());
  require(mesh.topo_dim() == 2 && mesh.dim() == 3);
  auto elevated_coords = Reals({0, 0, 2, 1, 0, 2, 0, 1, 2});
  require(test::coords_equal(mesh.coords_view<3>(), make_coords_view<3>(elevated_coords)));

  // Zero z coordinates require metadata to distinguish the embedding from padding.
  auto planar_coords = Reals({0, 0, 0, 1, 0, 0, 0, 1, 0});
  mesh.set_coords<3>(planar_coords);
  std::stringstream gmsh_stream;
  gmsh::write(gmsh_stream, &mesh);
  auto gmsh_mesh = gmsh::read(gmsh_stream, lib.self());
  require(gmsh_mesh.topo_dim() == 2 && gmsh_mesh.dim() == 3);
  require(test::coords_equal(gmsh_mesh.coords_view<3>(), mesh.coords_view<3>()));
  require(gmsh_mesh.get_array<ClassId>(FACE, "class_id") ==
      mesh.get_array<ClassId>(FACE, "class_id"));

  std::stringstream vtk_stream;
  vtk::write_vtu(vtk_stream, &mesh, FACE, TagSet{}, false);
  Mesh vtk_mesh(&lib);
  vtk::read_vtu(vtk_stream, lib.self(), &vtk_mesh);
  require(vtk_mesh.topo_dim() == 2 && vtk_mesh.dim() == 3);
  require(test::coords_equal(vtk_mesh.coords_view<3>(), mesh.coords_view<3>()));
}

int main(int argc, char** argv) {
  Library lib(&argc, &argv);
  if (argc > 2 && std::string(argv[2]) == "bad_static") {
    auto storage = Reals({1, 2, 3});
    (void)make_coords_view<2>(storage, 3);
    return 0;
  }
  auto mode = argc > 2 ? std::string(argv[2]) : std::string();
  if (mode == "bad_dimension") {
    Mesh invalid(&lib);
    build_embedded_from_elems_and_coords(&invalid, OMEGA_H_SIMPLEX, 2, 0,
        LOs({0, 1, 2}), Reals({1, 2, 3}));
    return 0;
  }
  if (mode == "bad_length") {
    auto storage = Reals({1,2,3,4});
    (void)make_coords_view<3>(storage); return 0;
  }
  if (mode == "bad_space_dim") {
    Mesh invalid(&lib);
    invalid.set_dim(2, 1);
    return 0;
  }
  if (mode == "bad_set_extent" || mode == "reset_dim") {
    auto invalid = build_box(lib.self(), OMEGA_H_SIMPLEX, 1, 1, 0, 2, 2, 0);
    if (mode == "reset_dim") invalid.set_dim(2, 3);
    else invalid.set_coords(Reals({1,2}));
    return 0;
  }
  if (mode == "geometry") {
    check_geometry(lib);
    check_embedded_io(lib);
    std::cout << "embedded geometry checks passed\n";
    return 0;
  }
  auto owned_storage = [] { return Reals(Write<Real>(6, 7.0)); }();
  auto owned = make_coords_view<3>(owned_storage);
  auto owned_host_storage = copy_coords_to_host(owned);
  auto owned_host = make_coords_view<3>(owned_host_storage);
  Real sum = 0;
  for (LO v = 0; v < owned_host.extent(0); ++v)
    for (Int d = 0; d < owned_host.extent(1); ++d) sum += owned_host(v, d);
  require(sum == 42.0);
  Real storage[6] = {};
  mdspan<Real, extents<LO, 2, 3>> span(storage);
  span(1, 2) = 7;
  require(storage[5] == 7);
  for (Int dim = 1; dim <= 3; ++dim) {
    auto ordinary = build_box(lib.self(), OMEGA_H_SIMPLEX, 1, 1, 1,
        2, dim >= 2 ? 2 : 0, dim == 3 ? 2 : 0);
    require(ordinary.topo_dim() == dim && ordinary.dim() == dim);
  }
  check_view_after_mesh_destruction(lib);
  Mesh embedded(&lib);
  auto coords = Reals({0.3, -1.2, 2.5, 1.3, -1.2, 2.5, 0.3, -0.2, 3.5});
  build_embedded_from_elems_and_coords(&embedded, OMEGA_H_SIMPLEX, 2, 3,
      LOs({0, 1, 2}), coords);
  require(embedded.topo_dim() == 2 && embedded.dim() == 3);
  auto ordinary = build_box(lib.self(), OMEGA_H_SIMPLEX, 1, 1, 0, 2, 2, 0);
  check_deprecated(ordinary, embedded);
#ifdef OMEGA_H_THROW
  check_embedded_gates(embedded, ordinary);
  embedded.add_tag(VERT, "metric", 1, Reals(embedded.nverts(), 1.0));
  expect_embedded_gate([&] { embedded.ask_lengths(); }, "ask_lengths with a metric");
  embedded.remove_tag(VERT, "metric");
#endif
  auto fixed = embedded.coords_view<3>();
  CoordsView<> dynamic = fixed;
  auto roundtrip = as_coords<3>(dynamic);
  require(dynamic.extent(0) == 3 && dynamic.extent(1) == 3);
  Write<Real> output(coords.size()), dynamic_output(coords.size()), span_output(coords.size());
  auto borrowed = roundtrip;
  auto z = Kokkos::submdspan(fixed, Kokkos::full_extent, 2);
  static_assert(std::is_same<typename decltype(z)::accessor_type::memory_space,
      CoordsMemorySpace>::value, "submdspan preserves the memory-space tag");
  auto check_indexing = OMEGA_H_LAMBDA(LO v) {
    auto gathered = gather_vectors<1>(fixed, Few<LO, 1>{v});
    for (Int d = 0; d < 3; ++d) {
      output[v * 3 + d] = gathered[0][d];
      dynamic_output[v * 3 + d] = dynamic(v, d);
      span_output[v * 3 + d] = d == 2 ? z(v) : borrowed(v, d);
    }
  };
  parallel_for(embedded.nverts(), check_indexing);
  require(Reals(output) == coords);
  require(Reals(dynamic_output) == coords && Reals(span_output) == coords);
  Write<Real> writable_data(coords.size(), 0.0);
  auto writable = make_coords_view<3>(writable_data, 3);
  auto write_coords = OMEGA_H_LAMBDA(LO v) {
    for (Int d = 0; d < 3; ++d) writable(v, d) = fixed(v, d);
  };
  parallel_for(embedded.nverts(), write_coords);
  embedded.set_coords<3>(writable_data);
  require(embedded.coords_view<3>().data_handle() == writable_data.data());
  require(test::coords_equal(embedded.coords_view<3>(), make_coords_view<3>(coords)));

  check_storage_lifetime(embedded);

  auto copied = embedded.copy_meta();
  require(copied.topo_dim() == 2 && copied.dim() == 3);
  require(compare_meshes(&embedded, &ordinary, MeshCompareOpts(), false, false) == OMEGA_H_DIFF);
  std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
  binary::write(stream, &embedded);
  Mesh loaded(&lib);
  loaded.set_comm(lib.self());
  binary::read(stream, &loaded, binary::latest_version);
  require(loaded.topo_dim() == 2 && loaded.dim() == 3);
  require(test::coords_equal(loaded.coords_view<3>(), make_coords_view<3>(coords)));
  auto old = binary::read(argv[1], lib.self());
  require(old.dim() == old.topo_dim());
#ifdef OMEGA_H_THROW
  rejects([&] { embedded.coords_view<2>(); });
  rejects([&] { as_coords<2>(dynamic); });
  rejects([&] { auto storage = Reals({1, 2, 3, 4}); (void)make_coords_view<3>(storage); });
  rejects([&] { embedded.set_coords<3>(Reals({1, 2, 3})); });
  rejects([&] { embedded.set_coords<2>(Reals({1, 2, 3, 4, 5, 6})); });
  rejects([&] { embedded.set_dim(2); });
  rejects([&] { embedded.set_dim(2, 3); });
  Mesh dimensions(&lib);
  rejects([&] { dimensions.set_dim(2, 1); });
  dimensions.set_dim(2, 3);
  require(dimensions.topo_dim() == 2 && dimensions.dim() == 3);
  rejects([&] {
    Mesh bad(&lib);
    build_embedded_from_elems_and_coords(&bad, OMEGA_H_SIMPLEX, 2, 2,
        LOs({0, 1, 2}), coords);
  });
  rejects([&] {
    Mesh bad(&lib);
    build_embedded_from_elems_and_coords(&bad, OMEGA_H_SIMPLEX, 2, 3,
        LOs({0, 1, 2}), Reals({1, 2, 3, 4}));
  });
#endif
  std::cout << "embedded unit checks passed\n";
}
