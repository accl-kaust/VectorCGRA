"""Reproduce Vector fabric -> Grail mapping -> native CGRA differential."""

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


def _map_ii_comparison_with_grail(julia, grail_dir, fabric_path, mapping_path):
  script = r'''
using Grail

cgra = load_fabric(ARGS[1])
builder = DFGBuilder("vector-native-ii2-two-adds")
for node in (:a, :b, :c, :d)
    add_node!(builder, node, :INPUT; outputs=[:out])
end
add_node!(builder, :first, :ADD; inputs=[:lhs, :rhs], outputs=[:out])
add_node!(builder, :second, :ADD; inputs=[:lhs, :rhs], outputs=[:out])
add_node!(builder, :out1, :OUTPUT; inputs=[:in])
add_node!(builder, :out2, :OUTPUT; inputs=[:in])
add_edge!(builder, :a, :out, :first, :lhs)
add_edge!(builder, :b, :out, :first, :rhs)
add_edge!(builder, :first, :out, :out1, :in)
add_edge!(builder, :c, :out, :second, :lhs)
add_edge!(builder, :d, :out, :second, :rhs)
add_edge!(builder, :second, :out, :out2, :in)
result = map_cgra(
    Mapper(:heterogeneous_anneal; name="vector-native-ii2-two-adds"),
    cgra,
    build(builder),
    1;
    ii_range=2:2,
)
result.status === :success || error("Grail II comparison mapping failed: $(result.status)")
package = emit_mapping(result.mapping)
package.ii == 2 || error("expected Grail II 2, got $(package.ii)")
write_mapping(package, ARGS[2])
println("grail-ii status=success ii=$(package.ii) decisions=$(length(package.decisions)) io=$(length(package.io))")
'''
  subprocess.run(
    [
      julia, "--startup-file=no", f"--project={grail_dir}", "-e", script,
      str(fabric_path), str(mapping_path),
    ],
    cwd=grail_dir,
    check=True,
  )


def _io_events(design, package, values, total_controls):
  transport = design.fabric_document()["transport"]["io_ports"]
  events = []
  for item in package.io:
    events.extend(
      (time, item) for time in range(item.time, total_controls, package.ii)
    )
  inputs = {}
  outputs = {}
  for _, item in sorted(events, key=lambda event: (event[0], event[1].node)):
    port, index = transport[item.instance]
    if index != 0:
      raise RuntimeError("the 1x1 native differential expects boundary port index zero")
    side = port.rsplit("_", 1)[1]
    target = inputs if item.direction == "input" else outputs
    target.setdefault(side, []).append(values[item.node])
  return inputs, outputs


def _run_native_differential(design, package, program):
  from pymtl3 import Component, clog2, mk_bits
  from pymtl3.stdlib.test_utils import run_sim
  from VectorCGRA.fabric.components import OPCODES
  from VectorCGRA.lib.basic.val_rdy.SinkRTL import SinkRTL as TestSinkRTL
  from VectorCGRA.lib.basic.val_rdy.SourceRTL import SourceRTL as TestSrcRTL
  from VectorCGRA.lib.cmd_type import (
    CMD_COMPLETE, CMD_CONFIG, CMD_CONFIG_COUNT_PER_ITER,
    CMD_CONFIG_TOTAL_CTRL_COUNT, CMD_LAUNCH,
  )
  from VectorCGRA.lib.messages import (
    mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt,
  )

  DataType = mk_data(16, 1, prefix="MappingDifferentialData")
  CtrlType = mk_ctrl(2, 2, 4, 4, 8, prefix="MappingDifferentialCtrl")
  PayloadType = mk_cgra_payload(
    DataType, mk_bits(clog2(16)), CtrlType, mk_bits(clog2(design.contexts)),
    prefix="MappingDifferentialPayload",
  )
  PacketType = mk_intra_cgra_pkt(1, 1, 1, PayloadType)

  blank = CtrlType()

  def native_control(first_source, second_source):
    routing = [field.__class__(0) for field in blank.routing_xbar_outport]
    routing[4] = routing[4].__class__(first_source)
    routing[5] = routing[5].__class__(second_source)
    fu_routing = [field.__class__(0) for field in blank.fu_xbar_outport]
    fu_routing[3] = fu_routing[3].__class__(1)
    return CtrlType(
      operation=blank.operation.__class__(OPCODES["ADD"]),
      fu_in=[blank.fu_in[0].__class__(1), blank.fu_in[1].__class__(2)],
      routing_xbar_outport=routing,
      fu_xbar_outport=fu_routing,
    )

  native_ii = 2
  native_controls = (
    native_control(2, 3),  # south + west -> east
    native_control(1, 3),  # north + west -> east
  )
  native_packets = (
    PacketType(
      dst=0,
      payload=PayloadType(
        CMD_CONFIG_COUNT_PER_ITER, data=DataType(native_ii, 1),
      ),
    ),
    PacketType(
      dst=0,
      payload=PayloadType(
        CMD_CONFIG_TOTAL_CTRL_COUNT, data=DataType(native_ii, 1),
      ),
    ),
    PacketType(
      dst=0,
      payload=PayloadType(CMD_CONFIG, ctrl_addr=0, ctrl=native_controls[0]),
    ),
    PacketType(
      dst=0,
      payload=PayloadType(CMD_CONFIG, ctrl_addr=1, ctrl=native_controls[1]),
    ),
    PacketType(dst=0, payload=PayloadType(CMD_LAUNCH)),
  )
  generated_packets = program.execution_packets(
    PacketType, PayloadType, CtrlType, iterations=1,
  )

  def configured_ii(packets):
    values = [
      int(packet.payload.data.payload) for packet in packets
      if int(packet.payload.cmd) == CMD_CONFIG_COUNT_PER_ITER
    ]
    if len(values) != 1:
      raise RuntimeError("expected exactly one native II packet")
    return values[0]

  generated_ii = configured_ii(generated_packets)
  if not native_ii == generated_ii == package.ii == program.ii:
    raise RuntimeError(
      f"II mismatch: native={native_ii}, packet={generated_ii}, Grail={package.ii}"
    )
  native_ops = tuple(int(control.operation) for control in native_controls)
  generated_ops = tuple(control.operation for control in program.controls[0])
  if native_ops != generated_ops:
    raise RuntimeError(
      f"native/Grail operation sequence differs: {native_ops} != {generated_ops}"
    )

  class Harness(Component):
    def construct(s, packets, input_events, output_events):
      s.control_source = TestSrcRTL(PacketType, list(packets))
      s.complete_sink = TestSinkRTL(
        PacketType,
        [PacketType(payload=PayloadType(CMD_COMPLETE))],
        cmp_fn=lambda actual, expected: int(actual.payload.cmd) == CMD_COMPLETE,
      )
      s.dut = design.rtl(
        PayloadType,
        multi_cgra_rows=1,
        multi_cgra_columns=1,
        data_mem_size_global=16,
        data_mem_size_per_bank=8,
        num_banks_per_cgra=2,
        num_ctrl=design.contexts,
        total_steps=16,
        mem_access_is_combinational=False,
        controller2addr_map={0: [0, 15]},
        idTo2d_map={0: [0, 0]},
        is_multi_cgra=False,
        has_ctrl_ring=True,
      )
      s.control_source.send //= s.dut.recv_from_cpu_pkt
      s.complete_sink.recv //= s.dut.send_to_cpu_pkt
      s.dut.cgra_id //= 0
      s.dut.address_lower //= 0
      s.dut.address_upper //= 15
      sides = ("north", "south", "west", "east")
      s.data_sources = [
        TestSrcRTL(
          DataType,
          [DataType(value, 1) for value in input_events.get(side, ())],
        )
        for side in sides
      ]
      sink_sides = [side for side in sides if output_events.get(side)]
      s.data_sinks = [
        TestSinkRTL(
          DataType,
          [DataType(value, 1) for value in output_events[side]],
        )
        for side in sink_sides
      ]
      for index, side in enumerate(sides):
        receiver = getattr(s.dut, f"recv_data_on_boundary_{side}")[0]
        sender = getattr(s.dut, f"send_data_on_boundary_{side}")[0]
        s.data_sources[index].send //= receiver
        if side in sink_sides:
          s.data_sinks[sink_sides.index(side)].recv //= sender
        else:
          sender.rdy //= 1

    def done(s):
      return (
        s.control_source.done()
        and s.complete_sink.done()
        and all(source.done() for source in s.data_sources)
        and all(sink.done() for sink in s.data_sinks)
      )

    def line_trace(s):
      return s.dut.line_trace()

  values = {"a": 7, "b": 5, "c": 11, "d": 13, "out1": 12, "out2": 24}
  generated_controls = program.execution_control_count()
  generated_inputs, generated_outputs = _io_events(
    design, package, values, generated_controls,
  )
  native_inputs = {"south": [11], "west": [13, 5], "north": [7]}
  native_outputs = {"east": [24, 12]}
  sim_options = {
    "dump_textwave": False,
    "dump_vcd": False,
    "test_verilog": False,
    "test_yosys_verilog": False,
    "max_cycles": 1000,
    "dump_vtb": "",
  }
  run_sim(
    Harness(native_packets, native_inputs, native_outputs),
    sim_options,
    print_line_trace=False,
  )
  run_sim(
    Harness(generated_packets, generated_inputs, generated_outputs),
    sim_options,
    print_line_trace=False,
  )
  print(
    f"native-vs-grail native_ii={native_ii} grail_ii={package.ii} delta=0 "
    f"native_schedule_steps={native_ii} grail_schedule_steps={generated_controls} "
    "outputs=out1:12,out2:24"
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

  ii_fabric_path = output_dir / "vector-ii2.fabric.json"
  ii_mapping_path = output_dir / "vector-ii2.mapping.json"
  ii_design = VectorCgraDesign(
    rows=1, columns=1, contexts=2, data_width=16, topology="Mesh",
    num_fu_inputs=2, num_fu_outputs=2,
    fu_components=(component, "fu.single.MemUnitRTL.MemUnitRTL"),
  )
  ii_design.write_fabric(ii_fabric_path)
  _map_ii_comparison_with_grail(
    args.julia, grail_dir, ii_fabric_path, ii_mapping_path,
  )
  ii_package = MappingPackage.read(ii_mapping_path)
  ii_program = ii_design.lower_mapping(ii_package)
  if args.skip_native_sim:
    print(
      f"native lowering opcode={control.operation} ii={program.ii} "
      f"decisions={len(package.decisions)} io={len(package.io)}"
    )
    print(
      f"native-vs-grail native_ii=2 grail_ii={ii_program.ii} "
      f"delta={ii_program.ii - 2} native_schedule_steps=2 "
      f"grail_schedule_steps={ii_program.execution_control_count()} "
      "simulation=skipped"
    )
    return
  _run_native_differential(ii_design, ii_package, ii_program)


if __name__ == "__main__":
  main()
