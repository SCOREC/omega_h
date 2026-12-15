#include "Omega_h_file.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <cctype>
#include <sstream>
#include <unordered_map>

#include "Omega_h_build.hpp"
#include "Omega_h_class.hpp"
#include "Omega_h_element.hpp"
#include "Omega_h_map.hpp"
#include "Omega_h_vector.hpp"

#ifdef OMEGA_H_USE_MPAS
#include <netcdf.h>
#endif  // OMEGA_H_USE_MPAS

namespace Omega_h {

namespace mpas {

FieldMap readMpasFieldList(Omega_h::filesystem::path const& filename) {
  //TODO read from file
  return {
    {"observedSurfaceVelocityX", real},
    {"observedSurfaceVelocityY", real},
    {"observedSurfaceVelocityUncertainty", real},
    {"sfcMassBal", real},
    {"surfaceAirTemperature", real},
    {"basalHeatFlux", real},
    {"observedThicknessTendency", real},
    {"floatingBasalMassBal", real},
    {"geomModelIdCell", integer},
    {"geomModelDimCell", integer},
    {"geomModelIdVertex", integer},
    {"geomModelDimVertex", integer}
  };
}

#ifndef OMEGA_H_USE_MPAS

Mesh read(filesystem::path const&, const FieldMap&, CommPtr comm) {
  Omega_h_fail("recompile with Omega_h_USE_MPAS enabled!\n");
  return Mesh(comm->library()); //silence warning
}

Mesh read(filesystem::path const&, filesystem::path const&, CommPtr comm) {
  Omega_h_fail("recompile with Omega_h_USE_MPAS enabled!\n");
  return Mesh(comm->library()); //silence warning
}

Mesh read(filesystem::path const&, CommPtr comm) {
  Omega_h_fail("recompile with Omega_h_USE_MPAS enabled!\n");
  return Mesh(comm->library()); //silence warning
}

#else

inline void checkErr(int err) {
  if(err != NC_NOERR) {
    printf("Error: %d %s\n", err, nc_strerror(err));
  }
  OMEGA_H_CHECK(err==NC_NOERR);
}

size_t readDimension(int ncid, const std::string name) {
  int dimId;
  int err = nc_inq_dimid(ncid, name.c_str(), &dimId);
  checkErr(err);
  size_t dim;
  err = nc_inq_dimlen(ncid, dimId, &dim);
  checkErr(err);
  return dim;
}

//return the names of the dimensions of the variable
std::vector<std::string> readVarDimNames(int ncid, const std::string name) {
  int arrId;
  int err = nc_inq_varid(ncid, name.c_str(), &arrId);
  checkErr(err);
  int ndims;
  err = nc_inq_varndims(ncid, arrId, &ndims);
  checkErr(err);
  std::vector<int> dimIds(ndims);
  err = nc_inq_vardimid(ncid, arrId, dimIds.data());
  checkErr(err);
  std::vector<std::string> dimNames;
  for(auto dimId : dimIds) {
    char dimName[NC_MAX_NAME+1];
    err = nc_inq_dimname(ncid, dimId, dimName);
    checkErr(err);
    dimNames.push_back(dimName);
  }
  return dimNames;
}

template<class T>
HostWrite<T> readArray(int ncid, const std::string name, const size_t len) {
  int arrId;
  int err = nc_inq_varid(ncid, name.c_str(), &arrId);
  checkErr(err);
  //the variable must fit exactly in the buffer; nc_get_var reads all of it
  int ndims;
  err = nc_inq_varndims(ncid, arrId, &ndims);
  checkErr(err);
  std::vector<int> dimIds(ndims);
  err = nc_inq_vardimid(ncid, arrId, dimIds.data());
  checkErr(err);
  size_t varLen = 1;
  for(auto dimId : dimIds) {
    size_t dimLen;
    err = nc_inq_dimlen(ncid, dimId, &dimLen);
    checkErr(err);
    varLen *= dimLen;
  }
  if(varLen != len) {
    Omega_h_fail("variable %s has %zu entries, expected %zu\n",
        name.c_str(), varLen, len);
  }
  auto arr = HostWrite<T>(len);
  err = nc_get_var(ncid, arrId, arr.data());
  checkErr(err);
  return arr;
}

HostWrite<Real> createCoordinates(int ncid, bool useCartesianCoords,
    const size_t dim, const size_t nCells) {
  OMEGA_H_CHECK(dim==2); //TODO support 3d
  auto x = useCartesianCoords ? readArray<Real>(ncid, "xCell", nCells) :
                                      readArray<Real>(ncid, "latCell", nCells);
  auto y = useCartesianCoords ? readArray<Real>(ncid, "yCell", nCells) :
                                      readArray<Real>(ncid, "lonCell", nCells);
  HostWrite<Real> coords(nCells*dim);
  for(size_t i=0; i<nCells; i++) {
    coords[i*2]   = x[i];
    coords[i*2+1] = y[i];
  }
  return coords;
}

template <class T>
bool anyZeros(T& arr, const size_t start, const size_t end) {
  for(size_t i=start; i<end; i++) {
    if(arr[i] <= 0) return true;
  }
  return false;
}

template <class T>
void copySubArray(T& src, T& dest,
    const size_t srcStart, const size_t destStart, const size_t len) {
  for(size_t i=0; i<len; i++) {
    dest[destStart+i] = src[srcStart+i];
  }
}

//return the indices of the primal vertices that form valid dual triangles
std::vector<size_t> getValidPrimalVertices(HostWrite<LO>& mpasConn, const size_t nPrimalVtx) {
  OMEGA_H_CHECK(nPrimalVtx*3 == mpasConn.size());
  std::vector<size_t> valid;
  for(size_t i=0; i<nPrimalVtx; i++) {
    if( ! anyZeros(mpasConn, i*3, (i+1)*3) )
      valid.push_back(i);
  }
  return valid;
}

//keep the field values of the primal vertices that form dual triangles
template <class T>
HostWrite<T> filterToElems(HostWrite<T>& primalVtxVals,
    const std::vector<size_t>& validPrimalVtx) {
  HostWrite<T> elmVals(validPrimalVtx.size());
  for(size_t i=0; i<validPrimalVtx.size(); i++)
    elmVals[i] = primalVtxVals[validPrimalVtx[i]];
  return elmVals;
}

HostWrite<LO> createElemConnectivity(HostWrite<LO>& mpasConn, const size_t nPrimalVtx) {
  OMEGA_H_CHECK(nPrimalVtx*3 == mpasConn.size());
  //Primal vertices that don't bound three primal cells
  // don't form valid dual triangles.
  //This handles boundaries of the mesh.
  //See figure 5.3 of MPAS v1.0 spec
  int nTri=0;
  for(int i=0; i<nPrimalVtx; i++) {
    if( ! anyZeros(mpasConn, i*3, (i+1)*3) )
      nTri++;
  }
  printf("nTri %d\n", nTri);
  //create omegah connectivity array
  int triIdx=0;
  HostWrite<LO> elm2vtx(nTri*3);
  for(int i=0; i<nPrimalVtx; i++) {
    if( ! anyZeros(mpasConn, i*3, (i+1)*3) ) {
      copySubArray(mpasConn, elm2vtx, i*3, triIdx*3, 3);
      triIdx++;
    }
  }
  //decrement the indices - mpas uses 1-based indexing
  for(int i=0; i<nTri*3; i++) {
    --elm2vtx[i];
    if(elm2vtx[i] < 0) printf("foo %d %d\n", i, elm2vtx[i]);
    OMEGA_H_CHECK(elm2vtx[i]>=0);
  }
  return elm2vtx;
}

void read_internal(int ncid, bool useCartesianCoords,
    const FieldMap& fieldNames, Mesh* mesh) {
  const size_t dim = 2;
  const size_t nCells = readDimension(ncid, "nCells");
  const size_t nVertices = readDimension(ncid, "nVertices");
  auto coords = createCoordinates(ncid, useCartesianCoords, dim, nCells);
  printf("primal cells verts: %u %u\n", nCells, nVertices);
  auto cellsOnVertices = readArray<LO>(ncid, "cellsOnVertex", nVertices*3);
  //primal (polygonal) cell = dual (triangle) vertex
  //primal vertex = dual triangle
  std::map<std::string, HostWrite<Real> > vtxFieldValsReal, elmFieldValsReal;
  std::map<std::string, HostWrite<LO> > vtxFieldValsInt, elmFieldValsInt;
  for(auto& [name,type] : fieldNames) {
    const auto dimNames = readVarDimNames(ncid, name);
    const auto entDim = dimNames.empty() ? std::string() : dimNames.back();
    bool isVtx;
    size_t len;
    if(entDim == "nCells") {
      isVtx = true;
      len = nCells;
    } else if(entDim == "nVertices") {
      isVtx = false;
      len = nVertices;
    } else {
      Omega_h_fail("field %s must be defined on nCells or nVertices\n", name.c_str());
    }
    if(type == real) {
      auto& vals = isVtx ? vtxFieldValsReal : elmFieldValsReal;
      vals[name] = readArray<Real>(ncid, name, len);
    } else if(type == integer) {
      auto& vals = isVtx ? vtxFieldValsInt : elmFieldValsInt;
      vals[name] = readArray<LO>(ncid, name, len);
    } else {
      Omega_h_fail("Unrecognized field type!\n");
    }
  }
  const auto validPrimalVtx = getValidPrimalVertices(cellsOnVertices, nVertices);
  auto elm2vtx = createElemConnectivity(cellsOnVertices, nVertices);
  Read<LO> elm2vtx_d(elm2vtx.write());
  Read<Real> coords_d(coords.write());
  build_from_elems_and_coords(mesh, OMEGA_H_SIMPLEX, dim, elm2vtx_d, coords_d);
  OMEGA_H_CHECK(static_cast<size_t>(mesh->nelems()) == validPrimalVtx.size());
  for(auto& [name,vals] : vtxFieldValsReal)
    mesh->add_tag<Real>(OMEGA_H_VERT, name, 1, vals.write());
  for(auto& [name,vals] : vtxFieldValsInt)
    mesh->add_tag<LO>(OMEGA_H_VERT, name, 1, vals.write());
  for(auto& [name,vals] : elmFieldValsReal)
    mesh->add_tag<Real>(mesh->dim(), name, 1, filterToElems(vals, validPrimalVtx).write());
  for(auto& [name,vals] : elmFieldValsInt)
    mesh->add_tag<LO>(mesh->dim(), name, 1, filterToElems(vals, validPrimalVtx).write());
}

Mesh read(int ncid, const FieldMap& mpasFieldList, CommPtr comm) {
  auto mesh = Mesh(comm->library());
  bool useCartesianCoords = true;
  if (comm->rank() == 0) {
    read_internal(ncid, useCartesianCoords, mpasFieldList, &mesh);
  }
  fprintf(stderr, "done read\n");
  mesh.set_comm(comm);
  mesh.balance();
  return mesh;
}

Mesh read(filesystem::path const& filename, const FieldMap& mpasFieldList, CommPtr comm) {
  int retval;
  int ncid;
  retval = nc_open(filename.c_str(), NC_NOWRITE, &ncid);
  checkErr(retval);
  auto mesh = mpas::read(ncid, mpasFieldList, comm);
  retval = nc_close(ncid);
  checkErr(retval);
  return mesh;
}

Mesh read(filesystem::path const& filename, filesystem::path const& mpasFieldListFile, CommPtr comm) {
  const auto mpasFieldList = readMpasFieldList(mpasFieldListFile);
  return mpas::read(filename, mpasFieldList, comm);
}

Mesh read(filesystem::path const& filename, CommPtr comm) {
  const FieldMap mpasFieldList;
  return mpas::read(filename, mpasFieldList, comm);
}

#endif  // OMEGA_H_USE_MPAS

}  // namespace mpas

}  // end namespace Omega_h
