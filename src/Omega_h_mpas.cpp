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

Mesh read(filesystem::path const&, const FieldMap&, CommPtr comm, const ReadOptions&) {
  Omega_h_fail("recompile with Omega_h_USE_MPAS enabled!\n");
  return Mesh(comm->library()); //silence warning
}

Mesh read(filesystem::path const&, filesystem::path const&, CommPtr comm, const ReadOptions&) {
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

template <class T>
Read<T> convertTag(Mesh* mesh, Int entDim, const std::string& name) {
  HostRead<LO> vals(mesh->get_array<LO>(entDim, name));
  HostWrite<T> out(vals.size());
  for(LO i=0; i<vals.size(); i++)
    out[i] = static_cast<T>(vals[i]);
  return Read<T>(out.write());
}

//return the names of the classification fields that are not mesh tags
std::vector<std::string> getMissingClassificationFields(Mesh* mesh) {
  const std::vector<std::pair<Int, std::string>> fields = {
    {VERT, "geomModelDimCell"},
    {VERT, "geomModelIdCell"},
    {FACE, "geomModelDimVertex"},
    {FACE, "geomModelIdVertex"}
  };
  std::vector<std::string> missing;
  for(auto& [dim,name] : fields) {
    if(!mesh->has_tag(dim, name))
      missing.push_back(name);
  }
  return missing;
}

//Set the class_dim and class_id tags of vertices and elements from the
// geomModel[Id|Dim][Cell|Vertex] fields and derive the edge classification.
//An edge is classified on a model edge if it is on the mesh boundary or it
// separates elements with different classification; its id comes from a
// bounding vertex classified on a model edge.
//All other edges are classified on the model entity of their adjacent elements.
//If both bounding vertices of an edge on a model edge are classified on model
// vertices the model edge id is unknown; fail unless createMissingModelEdges is
// set, in which case each such edge is assigned to a new model edge.
void setClassification(Mesh* mesh, const ReadOptions& opts) {
  OMEGA_H_CHECK(mesh->dim() == 2);
  //primal cell = dual vertex, primal vertex = dual triangle
  mesh->add_tag<I8>(VERT, "class_dim", 1, convertTag<I8>(mesh, VERT, "geomModelDimCell"));
  mesh->add_tag<ClassId>(VERT, "class_id", 1, convertTag<ClassId>(mesh, VERT, "geomModelIdCell"));
  mesh->add_tag<I8>(FACE, "class_dim", 1, convertTag<I8>(mesh, FACE, "geomModelDimVertex"));
  mesh->add_tag<ClassId>(FACE, "class_id", 1, convertTag<ClassId>(mesh, FACE, "geomModelIdVertex"));

  HostRead<I8> vtxDim(mesh->get_array<I8>(VERT, "class_dim"));
  HostRead<ClassId> vtxId(mesh->get_array<ClassId>(VERT, "class_id"));
  HostRead<I8> faceDim(mesh->get_array<I8>(FACE, "class_dim"));
  HostRead<ClassId> faceId(mesh->get_array<ClassId>(FACE, "class_id"));
  HostRead<Real> coords(mesh->coords());
  HostRead<LO> edge2vtx(mesh->ask_verts_of(EDGE));
  const auto edge2face = mesh->ask_up(EDGE, FACE);
  HostRead<LO> edge2edgeFace(edge2face.a2ab);
  HostRead<LO> edgeFace2face(edge2face.ab2b);

  const auto nEdges = mesh->nedges();
  HostWrite<I8> edgeDim(nEdges);
  HostWrite<ClassId> edgeId(nEdges);
  ClassId maxModelEdgeId = -1;
  std::vector<LO> unknownEdges; //edges on a model edge with an unknown id
  for(LO e=0; e<nEdges; e++) {
    const auto first = edge2edgeFace[e];
    const auto nAdjFaces = edge2edgeFace[e+1] - first;
    if(nAdjFaces == 2) {
      const auto f0 = edgeFace2face[first];
      const auto f1 = edgeFace2face[first+1];
      if(faceDim[f0] == faceDim[f1] && faceId[f0] == faceId[f1]) {
        edgeDim[e] = faceDim[f0];
        edgeId[e] = faceId[f0];
        continue;
      }
    }
    //the edge is on a model edge
    edgeDim[e] = 1;
    edgeId[e] = -1;
    for(Int i=0; i<2; i++) {
      const auto v = edge2vtx[e*2+i];
      if(vtxDim[v] > 1) {
        Omega_h_fail("edge %d is on a model edge but its vertex %d (%f, %f) is "
            "classified on model dim %d id %d\n", e, v, coords[v*2], coords[v*2+1],
            vtxDim[v], vtxId[v]);
      }
      if(vtxDim[v] != 1) continue;
      if(edgeId[e] != -1 && edgeId[e] != vtxId[v]) {
        Omega_h_fail("edge %d bounding vertices are classified on "
            "different model edges %d and %d\n", e, edgeId[e], vtxId[v]);
      }
      edgeId[e] = vtxId[v];
    }
    if(edgeId[e] == -1)
      unknownEdges.push_back(e);
    else
      maxModelEdgeId = std::max(maxModelEdgeId, edgeId[e]);
  }
  //always report the edges when failing
  if(opts.verbose || !opts.createMissingModelEdges) {
    for(auto e : unknownEdges) {
      const auto v0 = edge2vtx[e*2];
      const auto v1 = edge2vtx[e*2+1];
      printf("edge %d is on a model edge but both bounding vertices are classified "
          "on model vertices: vertex %d (%f, %f) model vertex %d, "
          "vertex %d (%f, %f) model vertex %d\n",
          e, v0, coords[v0*2], coords[v0*2+1], vtxId[v0],
          v1, coords[v1*2], coords[v1*2+1], vtxId[v1]);
    }
  }
  if(!unknownEdges.empty() && !opts.createMissingModelEdges) {
    Omega_h_fail("%zu edges on model edges have an unknown model edge id; "
        "rerun with the option to create missing model edges to assign them "
        "to new model edges\n", unknownEdges.size());
  }
  for(auto e : unknownEdges) {
    edgeId[e] = ++maxModelEdgeId;
    if(opts.verbose)
      printf("edge %d assigned to new model edge %d\n", e, edgeId[e]);
  }
  mesh->add_tag<I8>(EDGE, "class_dim", 1, Read<I8>(edgeDim.write()));
  mesh->add_tag<ClassId>(EDGE, "class_id", 1, Read<ClassId>(edgeId.write()));
}

void read_internal(int ncid, bool useCartesianCoords,
    const FieldMap& fieldNames, const ReadOptions& opts, Mesh* mesh) {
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
  const auto missing = getMissingClassificationFields(mesh);
  if(missing.empty()) {
    setClassification(mesh, opts);
  } else if(opts.requireClassification) {
    for(auto& name : missing)
      printf("missing classification field %s\n", name.c_str());
    Omega_h_fail("classification is required but %zu classification fields "
        "are missing; add them to the field list\n", missing.size());
  }
}

Mesh read(int ncid, const FieldMap& mpasFieldList, CommPtr comm,
    const ReadOptions& opts) {
  auto mesh = Mesh(comm->library());
  bool useCartesianCoords = true;
  if (comm->rank() == 0) {
    read_internal(ncid, useCartesianCoords, mpasFieldList, opts, &mesh);
  }
  fprintf(stderr, "done read\n");
  mesh.set_comm(comm);
  mesh.balance();
  return mesh;
}

Mesh read(filesystem::path const& filename, const FieldMap& mpasFieldList, CommPtr comm,
    const ReadOptions& opts) {
  int retval;
  int ncid;
  retval = nc_open(filename.c_str(), NC_NOWRITE, &ncid);
  checkErr(retval);
  auto mesh = mpas::read(ncid, mpasFieldList, comm, opts);
  retval = nc_close(ncid);
  checkErr(retval);
  return mesh;
}

Mesh read(filesystem::path const& filename, filesystem::path const& mpasFieldListFile, CommPtr comm,
    const ReadOptions& opts) {
  const auto mpasFieldList = readMpasFieldList(mpasFieldListFile);
  return mpas::read(filename, mpasFieldList, comm, opts);
}

Mesh read(filesystem::path const& filename, CommPtr comm) {
  const FieldMap mpasFieldList;
  return mpas::read(filename, mpasFieldList, comm);
}

#endif  // OMEGA_H_USE_MPAS

}  // namespace mpas

}  // end namespace Omega_h
