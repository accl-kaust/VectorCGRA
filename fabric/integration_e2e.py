"""Reproduce Vector fabric -> Grail mapping -> native Adder simulation."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_vector_package():
  """Give a worktree-independent name to VectorCGRA's package root."""
  if "VectorCGRA" in sys.modules:
    return
  spec = importlib.util.spec_from_file_location(
    "VectorCGRA", ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)],
  )
  package = importlib.util.module_from_spec(spec)
  sys.modules["VectorCGRA"] = package
  spec.loader.exec_module(package)


def _map_with_grail(julia, grail_dir, fabric_path, mapping_path):
  script = r'''
using Grail

cgra = load_fabric(ARGS[1])
builder = DFGBuilder("vector-real-add")
add_node!(builder, :a, :INPUT; outputs=[:out])
add_node!(builder, :b, :INPUT; outputs=[:out])
add_node!(builder, :sum, :ADD; inputs=[:lhs, :rhs], outputs=[:out])
add_node!(builder, :result, :OUTPUT; inputs=[:in])
add_edge!(builder, :a, :out, :sum, :lhs)
add_edge!(builder, :b, :out, :sum, :rhs)
add_edge!(builder, :sum, :out, :result, :in)
result = map_cgra(
    Mapper(:anneal; name="vector-real-add"), cgra, build(builder), 1; ii_range=1:4
)
result.status === :success || error("Grail mapping failed: $(result.status)")
package = emit_mapping(result.mapping)
isempty(package.decisions) && error("Grail emitted an empty mapping")
write_mapping(package, ARGS[2])
println("grail status=success ii=$(package.ii) decisions=$(length(package.decisions)) io=$(length(package.io))")
'''
  subprocess.run(
    [
      julia, "--startup-file=no", f"--project={grail_dir}", "-e", script,
      str(fabric_path), str(mapping_path),
    ],
    cwd=grail_dir,
    check=True,
  )


def _map_sideband_with_grail(julia, grail_dir, fabric_path, mapping_path):
  script = r'''
using Grail

cgra = load_fabric(ARGS[1])
builder = DFGBuilder("vector-real-gep2d")
add_node!(builder, :base, :INPUT; outputs=[:out])
add_node!(builder, :row, :INPUT; outputs=[:out])
add_node!(builder, :column, :INPUT; outputs=[:out])
add_node!(builder, :stride, :CONST; outputs=[:out], literal=Grail.IntegerLiteral("6"))
add_node!(builder, :address, :GEP_2D; inputs=[:base, :row, :column, :stride], outputs=[:out])
add_node!(builder, :result, :OUTPUT; inputs=[:in])
add_edge!(builder, :base, :out, :address, :base)
add_edge!(builder, :row, :out, :address, :row)
add_edge!(builder, :column, :out, :address, :column)
add_edge!(builder, :stride, :out, :address, :stride)
add_edge!(builder, :address, :out, :result, :in)
result = map_cgra(
    Mapper(:anneal; name="vector-real-gep2d"), cgra, build(builder), 1; ii_range=1:4
)
result.status === :success || error("Grail sideband mapping failed: $(result.status)")
package = emit_mapping(result.mapping)
isempty(package.decisions) && error("Grail emitted an empty sideband mapping")
write_mapping(package, ARGS[2])
println("grail-sideband status=success ii=$(package.ii) decisions=$(length(package.decisions)) io=$(length(package.io))")
'''
  subprocess.run(
    [
      julia, "--startup-file=no", f"--project={grail_dir}", "-e", script,
      str(fabric_path), str(mapping_path),
    ],
    cwd=grail_dir,
    check=True,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--grail-dir", type=Path, required=True)
  parser.add_argument("--julia", default="julia")
  parser.add_argument("--skip-native-sim", action="store_true")
  parser.add_argument(
    "--output-dir", type=Path, default=ROOT / "build" / "fabric-mapping-e2e",
  )
  args = parser.parse_args()
  grail_dir = args.grail_dir.resolve()
  output_dir = args.output_dir.resolve()
  output_dir.mkdir(parents=True, exist_ok=True)
  fabric_path = output_dir / "vector.fabric.json"
  mapping_path = output_dir / "vector.mapping.json"

  _load_vector_package()
  from VectorCGRA.fabric import MappingPackage, VectorCgraDesign

  component = "fu.single.AdderRTL.AdderRTL"
  design = VectorCgraDesign(
    rows=1, columns=1, contexts=4, data_width=16, topology="Mesh",
    num_fu_inputs=2, num_fu_outputs=2, fu_components=(component,),
  )
  design.write_fabric(fabric_path)
  _map_with_grail(args.julia, grail_dir, fabric_path, mapping_path)

  wire = json.loads(mapping_path.read_text(encoding="utf-8"))
  if not wire["decisions"] or len(wire["io"]) != 3:
    raise RuntimeError("expected a non-empty INPUT/ADD/OUTPUT mapping")
  package = MappingPackage.read(mapping_path)
  program = design.lower_mapping(package)
  add = next(decision for decision in package.decisions if decision.template == "ADD")
  tile = design._instances[add.instance].tile
  control = program.controls[tile][add.time % package.ii]

  sideband_fabric_path = output_dir / "vector-gep2d.fabric.json"
  sideband_mapping_path = output_dir / "vector-gep2d.mapping.json"
  sideband_design = VectorCgraDesign(
    rows=1, columns=1, contexts=4, data_width=16, topology="Mesh",
    num_fu_inputs=3, num_fu_outputs=2,
    fu_components=("fu.single.GepRTL.GepRTL",),
  )
  sideband_design.write_fabric(sideband_fabric_path)
  _map_sideband_with_grail(
    args.julia, grail_dir, sideband_fabric_path, sideband_mapping_path,
  )
  sideband_package = MappingPackage.read(sideband_mapping_path)
  sideband_program = sideband_design.lower_mapping(sideband_package)
  gep = next(
    decision for decision in sideband_package.decisions
    if decision.template == "GEP_2D"
  )
  if gep.binds != {"stride": 6} or len(sideband_program.sidebands) != 1:
    raise RuntimeError("expected Grail's GEP_2D immediate bind to lower natively")
  print(
    f"native-sideband command={sideband_program.sidebands[0].command} "
    f"stride={sideband_program.sidebands[0].semantic_value} "
    f"decisions={len(sideband_package.decisions)} io={len(sideband_package.io)}"
  )
  if args.skip_native_sim:
    print(
      f"native lowering opcode={control.operation} ii={program.ii} "
      f"decisions={len(package.decisions)} io={len(package.io)}"
    )
    return

  from pymtl3 import clog2, mk_bits
  from VectorCGRA.fu.single.AdderRTL import AdderRTL
  from VectorCGRA.fu.single.test.AdderRTL_test import TestHarness, run_sim
  from VectorCGRA.lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt

  DataType = mk_data(16, 1, prefix="MappingE2EData")
  CtrlType = mk_ctrl(2, 2, 4, 4, 8, prefix="MappingE2ECtrl")
  PayloadType = mk_cgra_payload(
    DataType, mk_bits(clog2(8)), CtrlType, mk_bits(clog2(4)),
    prefix="MappingE2EPayload",
  )
  PacketType = mk_intra_cgra_pkt(1, 1, 1, PayloadType)
  harness = TestHarness(
    AdderRTL, PacketType, DataType, CtrlType, 2, 2, 8,
    [DataType(7, 1)], [DataType(5, 1)], [DataType(0, 1)],
    [control.to_ctrl(CtrlType)], [DataType(12, 1)],
  )
  run_sim(harness)
  print(
    f"native result=12 opcode={control.operation} ii={program.ii} "
    f"decisions={len(package.decisions)} io={len(package.io)}"
  )


if __name__ == "__main__":
  main()
