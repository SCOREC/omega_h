#include <Omega_h_file.hpp>
#include <Omega_h_cmdline.hpp>

int main(int argc, char** argv) {
  auto lib = Omega_h::Library(&argc, &argv);
  auto world = lib.world();
  Omega_h::CmdLine cmdline;
  cmdline.add_arg<std::string>("input.nc");
  cmdline.add_arg<std::string>("mpasFieldList.txt");
  cmdline.add_arg<std::string>("output.osh");
  cmdline.add_flag("--create-missing-model-edges",
      "assign mesh edges on a model edge whose bounding vertices are both "
      "classified on model vertices to new model edges instead of failing");
  cmdline.add_flag("--require-classification",
      "fail if the geomModel[Id|Dim][Cell|Vertex] classification fields "
      "are not all in the field list");
  cmdline.add_flag("-v", "verbose");
  if (!cmdline.parse_final(world, &argc, argv)) return -1;
  auto inpath = cmdline.get<std::string>("input.nc");
  auto inMpasFieldList = cmdline.get<std::string>("mpasFieldList.txt");
  auto outpath = cmdline.get<std::string>("output.osh");
  Omega_h::mpas::ReadOptions opts;
  opts.createMissingModelEdges = cmdline.parsed("--create-missing-model-edges");
  opts.requireClassification = cmdline.parsed("--require-classification");
  opts.verbose = cmdline.parsed("-v");
  auto mesh = Omega_h::mpas::read(inpath, inMpasFieldList, world, opts);
  Omega_h::binary::write(outpath, &mesh);
}
