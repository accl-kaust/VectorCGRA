"""Import native EIR, map with Grail, lower, and compare native RTL behavior."""

import argparse
import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NATIVE_FIR_II = 4
NATIVE_REGISTERS_PER_BANK = 16
FIR_ITERATIONS = 8
FIR_EXPECTED = 2215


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


def _map_with_grail(julia, grail_dir, fabric_path, dfg_path, mapping_path, ii_max):
  script = r'''
using Grail

cgra = load_fabric(ARGS[1])
dfg = import_dfg(ARGS[2])
ii_max = parse(Int, ARGS[4])
result = map_cgra(
    Mapper(:anneal; name="vector-eir-search"),
    cgra,
    dfg,
    1;
    ii_range=1:ii_max,
)
result.status === :success || error("Grail mapping failed: $(result.status)")
package = emit_mapping(result.mapping)
write_mapping(package, ARGS[3])
println(
    "grail search=1:$ii_max status=$(result.status) ii=$(package.ii) " *
    "attempts=$(result.attempts)"
)
'''
  subprocess.run(
    [
      julia, "--startup-file=no", f"--project={grail_dir}", "-e", script,
      str(fabric_path), str(dfg_path), str(mapping_path), str(ii_max),
    ],
    cwd=grail_dir,
    check=True,
  )


def _preload_packets(native):
  return tuple(packet for activation in native.preload_data for packet in activation)


def _run_fir(native, packets, ii, total_controls):
  from pymtl3.passes.backends.verilog import VerilogVerilatorImportPass
  from pymtl3.stdlib.test_utils import run_sim

  expected = [native.IntraCgraPktType(
    src=1,
    dst=16,
    payload=native.CgraPayloadType(
      native.CMD_COMPLETE, native.DataType(FIR_EXPECTED, 1, 0, 0),
    ),
  )]
  harness = native.TestHarness(
    native.DUT,
    native.FunctionUnit,
    native.FuList,
    native.IntraCgraPktType,
    native.cgra_id,
    native.x_tiles,
    native.y_tiles,
    native.ctrl_mem_size,
    native.data_mem_size_global,
    native.data_mem_size_per_bank,
    native.num_banks_per_cgra,
    native.num_registers_per_reg_bank,
    list(_preload_packets(native) + tuple(packets)),
    ii,
    total_controls,
    True,
    native.controller2addr_map,
    native.idTo2d_map,
    expected,
    native.num_cgra_rows,
    native.num_cgra_columns,
    [],
  )
  harness.elaborate()
  harness.dut.set_metadata(
    VerilogVerilatorImportPass.vl_Wno_list,
    ["UNSIGNED", "UNOPTFLAT", "WIDTH", "WIDTHCONCAT", "ALWCOMBORDER"],
  )
  run_sim(
    harness,
    {
      "dump_textwave": False,
      "dump_vcd": False,
      "test_verilog": False,
      "test_yosys_verilog": False,
      "max_cycles": 500,
      "dump_vtb": "",
    },
    print_line_trace=False,
  )
  return harness.sim_cycle_count()


def _run_grail(program):
  native = importlib.import_module(
    "VectorCGRA.cgra.test.CgraRTL_fir_test"
  )
  grail_packets = program.execution_packets(
    native.IntraCgraPktType,
    native.CgraPayloadType,
    native.CtrlType,
    iterations=FIR_ITERATIONS,
    drain=True,
  )
  grail_steps = program.execution_control_count(FIR_ITERATIONS, drain=True)
  grail_cycles = _run_fir(native, grail_packets, program.ii, grail_steps)
  print(f"grail-rtl status=pass ii={program.ii} cycles={grail_cycles}")
  return grail_cycles


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--grail-dir", type=Path, required=True)
  parser.add_argument("--julia", default="julia")
  parser.add_argument("--skip-native-sim", action="store_true")
  parser.add_argument(
    "--output-dir", type=Path, default=ROOT / "build" / "fabric-mapping-e2e",
  )
  args = parser.parse_args()
  output_dir = args.output_dir.resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  _load_vector_package()
  from VectorCGRA.fabric import (
    FabricError, MappingPackage, VectorCgraDesign, import_eir_dfg,
  )
  from VectorCGRA.fabric.components import DEFAULT_FU_COMPONENTS

  design = VectorCgraDesign(
    rows=4,
    columns=4,
    contexts=6,
    data_width=32,
    topology="Mesh",
    num_fu_inputs=4,
    num_fu_outputs=2,
    registers_per_bank=NATIVE_REGISTERS_PER_BANK,
    fu_components=DEFAULT_FU_COMPONENTS,
  )
  fabric_path = design.write_fabric(output_dir / "fir.fabric.json")
  dfg = import_eir_dfg(
    ROOT / "validation" / "test" / "fir_acceptance_test.yaml",
    native_ii=NATIVE_FIR_II,
  )
  dfg_path = dfg.write(output_dir / "fir.dfg.json")
  mapping_path = output_dir / "fir.mapping.json"
  _map_with_grail(
    args.julia,
    args.grail_dir.resolve(),
    fabric_path,
    dfg_path,
    mapping_path,
    design.contexts,
  )
  print(
    f"eir-import nodes={len(dfg.nodes)} edges={len(dfg.edges)} "
    f"recurrences={sum(edge.distance > 0 for edge in dfg.edges)}"
  )
  package = MappingPackage.read(mapping_path)
  try:
    program = design.lower_mapping(package)
  except FabricError as error:
    raise RuntimeError(f"Grail mapping failed native packing: {error}") from error
  if args.skip_native_sim:
    print(
      f"native-vs-grail kernel=fir native_ii={NATIVE_FIR_II} "
      f"grail_ii={program.ii} delta={program.ii - NATIVE_FIR_II} "
      "simulation=skipped"
    )
    return
  grail_cycles = _run_grail(program)
  print(
    f"native-vs-grail kernel=fir native_ii={NATIVE_FIR_II} "
    f"grail_ii={program.ii} delta={program.ii - NATIVE_FIR_II} "
    f"output={FIR_EXPECTED} grail_cycles={grail_cycles}"
  )


if __name__ == "__main__":
  main()
