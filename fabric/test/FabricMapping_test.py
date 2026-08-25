import hashlib
import json
import re
from pathlib import Path

import pytest

from ..components import (
  COMMANDS, COMPONENT_OPERATIONS, INTERNAL_COMPONENT_OWNERS, NATIVE_OPERATION, OPCODES,
  assert_component_conformance, compute_contract, compute_spec, RtlFactory,
)
from ..compare_neura import (
  CGRABENCH_REVISION, LLVM_REVISION, NEURA_REVISION, _load_neura_iis,
  _validate_corpus,
)
from ..mapping import MappingDecision
from ..design import VectorCgraDesign
from ..mapping import MappingPackage
from ..model import DirectBind, FabricError, Template


def mapping_for(design, decisions=(), io=(), ii=2, **changes):
  document = {
    "schema": "cgra-mapping/1",
    "fabric": design.fingerprint,
    "ii": ii,
    "contexts": design.contexts,
    "decisions": list(decisions),
    "io": list(io),
    "provenance": {"generator": "Grail.emit_mapping/1", "dfg": "test"},
  }
  document.update(changes)
  return document


def test_neura_mapper_ii_baseline_is_pinned_and_complete(tmp_path):
  baseline = Path(__file__).parents[1] / "neura_mapper_ii.tsv"
  values = _load_neura_iis(baseline)
  assert values == {
    "axpy": 5, "bicg": 12, "bicg_int": 10, "fft": 20, "fir": 5,
    "fir_vec": 5, "gemm": 17, "gemv": 11, "histogram": 6,
    "relu": 5, "spmv": 15,
  }
  mismatched = tmp_path / "neura.tsv"
  mismatched.write_text(
    baseline.read_text().replace(NEURA_REVISION, "0" * 40), encoding="utf-8",
  )
  with pytest.raises(ValueError, match="pinned revision"):
    _load_neura_iis(mismatched)


def test_neura_corpus_requires_same_pinned_sources(tmp_path):
  dot = tmp_path / "fir.dot"
  dot.write_text("digraph G {}\n", encoding="utf-8")
  digest = hashlib.sha256(dot.read_bytes()).hexdigest()
  manifest = """\
[upstream]
llvm_project = "{}"
neura = "{}"
cgra_bench = "{}"

[files."fir.dot"]
sha256 = "{}"
""".format(LLVM_REVISION, NEURA_REVISION, CGRABENCH_REVISION, digest)
  (tmp_path / "manifest.toml").write_text(manifest, encoding="utf-8")
  _validate_corpus(tmp_path, {"fir"})
  (tmp_path / "manifest.toml").write_text(
    manifest.replace(LLVM_REVISION, "0" * 40), encoding="utf-8",
  )
  with pytest.raises(ValueError, match="corpus revisions"):
    _validate_corpus(tmp_path, {"fir"})


def test_mapping_reader_preserves_absolute_time_and_signed_semantic_binds():
  design = VectorCgraDesign(rows=1, columns=1)
  package = MappingPackage.from_dict(mapping_for(design, (
    {
      "node": "literal",
      "instance": "tile_0_0.fu",
      "template": "ADD_CONST",
      "time": 9,
      "binds": {"constValue": "-1"},
    },
  ), io=(
    {"node": "result", "instance": "io_north_0_0_out", "time": 11, "direction": "output"},
  )))
  assert package.decisions[0].node == "literal"
  assert package.decisions[0].time == 9
  assert package.decisions[0].binds == {"constValue": -1}
  assert package.io[0].time == 11


def test_mapping_reader_accepts_arbitrary_precision_binds():
  design = VectorCgraDesign(rows=1, columns=1)
  digits = "9" * 5000
  package = MappingPackage.from_dict(mapping_for(design, ({
    "node": "literal", "instance": "tile_0_0.fu",
    "template": "ADD_CONST", "time": 0,
    "binds": {"constValue": "-" + digits},
  },)))
  value = package.decisions[0].binds["constValue"]
  assert value < 0
  assert (-value) % (10 ** 20) == (10 ** 20) - 1


@pytest.mark.parametrize("change, message", (
  ({"schema": "cgra-kernel/1"}, "unsupported mapping schema"),
  ({"ii": 5}, "exceeds declared context capacity"),
  ({"decisions": [{"instance": "x", "template": "y", "time": 0}]},
   "unsupported or missing fields"),
  ({"decisions": [{
    "node": "x", "instance": "x", "template": "y", "time": 0,
    "binds": {"v": 2},
  }]}, "decimal string"),
))
def test_mapping_reader_rejects_non_generic_or_lossy_input(change, message):
  design = VectorCgraDesign(rows=1, columns=1)
  with pytest.raises(FabricError, match=message):
    MappingPackage.from_dict(mapping_for(design, **change))


def test_mapping_reader_includes_node_in_decision_identity():
  design = VectorCgraDesign(rows=1, columns=1)
  package = MappingPackage.from_dict(mapping_for(design, (
    {
      "node": "left",
      "instance": "tile_0_0.fu",
      "template": "ADD",
      "time": 0,
    },
    {
      "node": "right",
      "instance": "tile_0_0.fu",
      "template": "ADD",
      "time": 0,
    },
  )))
  assert [decision.node for decision in package.decisions] == ["left", "right"]


def test_fabric_emits_explicit_direct_bind_sources():
  literal = compute_spec(
    ("fu.single.ConstRTL.ConstRTL",), 32, 4, 2,
  ).templates[0].to_wire()
  assert literal["binds"] == [
    {"name": "constValue", "source": "node_literal"},
  ]

  loop = compute_spec(
    ("fu.single.LoopCounterRTL.LoopCounterRTL",), 32, 4, 2,
  ).templates[0].to_wire()
  assert loop["binds"] == [
    {
      "name": "loopLower",
      "source": "node_parameter",
      "parameter": "loopLower",
    },
    {
      "name": "loopUpper",
      "source": "node_parameter",
      "parameter": "loopUpper",
    },
    {
      "name": "loopStep",
      "source": "node_parameter",
      "parameter": "loopStep",
    },
  ]
  assert "immediates" not in loop

  stream = compute_spec(
    ("fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL",), 32, 4, 2,
  ).templates[0].to_wire()
  assert stream["binds"] == [
    {
      "name": "streamStart",
      "source": "node_parameter",
      "parameter": "streamStart",
    },
    {
      "name": "streamStride",
      "source": "node_parameter",
      "parameter": "streamStride",
    },
    {
      "name": "streamEnd",
      "source": "node_parameter",
      "parameter": "streamEnd",
    },
  ]
  assert "immediates" not in stream


def test_fabric_rejects_legacy_and_ambiguous_direct_bind_declarations():
  with pytest.raises(FabricError, match="explicit DirectBind"):
    Template("CONST", "exec", "CONST", binds=("constValue",))
  with pytest.raises(FabricError, match="prohibited for node_literal"):
    DirectBind("constValue", "node_literal", parameter="constValue")
  with pytest.raises(FabricError, match="requires parameter"):
    DirectBind("stride", "node_parameter")
  with pytest.raises(FabricError, match="unsupported source"):
    DirectBind("constValue", "literal")


def test_fabric_is_deterministic_and_structural_changes_change_identity(tmp_path):
  first = VectorCgraDesign(rows=1, columns=2, topology="Mesh")
  twin = VectorCgraDesign(rows=1, columns=2, topology="Mesh")
  diagonal = VectorCgraDesign(rows=1, columns=2, topology="KingMesh")
  assert first.fingerprint == twin.fingerprint
  assert first.fabric_document() == twin.fabric_document()
  assert first.fingerprint != diagonal.fingerprint
  assert first.fabric_document()["meta"]["context_count"] == 4
  path = first.write_fabric(tmp_path / "vectorcgra.fabric.json")
  assert json.loads(path.read_text())["meta"]["fingerprint"] == first.fingerprint


def test_fabric_composes_only_data_plane_and_resolves_every_net_endpoint():
  document = VectorCgraDesign(rows=2, columns=2).fabric_document()
  instances = {item["id"]: document["types"][item["type"]] for item in document["instances"]}
  assert all("controller" not in instance for instance in instances)
  for net in document["nets"]:
    for reference in net["pins"]:
      instance, pin = reference.rsplit(".", 1)
      assert instance in instances
      resources = {item["id"] for item in instances[instance]["resources"]}
      assert pin in resources
  channel = instances["tile_0_0.channel_north"]
  wire = channel["templates"][0]
  assert wire["id"] == "wire"
  assert wire["ins"] == [["in", 0]]
  assert wire["outs"] == [["out", 0]]
  waits = {item["id"]: item for item in channel["templates"][1:]}
  assert set(waits) == {"wait1", "wait2", "wait3", "wait4"}
  assert waits["wait2"]["outs"] == [["out", 2]]


def test_fabric_exposes_only_native_io_and_memory_reachability():
  design = VectorCgraDesign(rows=2, columns=2, topology="KingMesh")
  document = design.fabric_document()
  instances = {item["id"]: document["types"][item["type"]] for item in document["instances"]}
  assert not any("northwest" in name and name.startswith("io_") for name in instances)
  edge_templates = {item["id"] for item in instances["tile_0_1.fu"]["templates"]}
  interior_templates = {item["id"] for item in instances["tile_1_1.fu"]["templates"]}
  assert {"LD", "STR"} <= edge_templates
  assert not ({"LD", "STR"} & interior_templates)
  with pytest.raises(FabricError, match="has no template LD"):
    design.lower_mapping(mapping_for(design, (
      {"node": "load", "instance": "tile_1_1.fu", "template": "LD", "time": 0},
    )))


def test_rtl_factory_receives_design_owned_architecture_facts(monkeypatch):
  captured = {}

  def resolve(factory):
    if factory.path == "cgra.CgraRTL.CgraRTL":
      def construct(*args, **kwargs):
        captured.update(kwargs)
        return args
      return construct
    return factory.path

  monkeypatch.setattr(RtlFactory, "resolve", resolve)
  monkeypatch.setattr(VectorCgraDesign, "_validate_payload_type", lambda self, payload: None)
  design = VectorCgraDesign(
    rows=1, columns=2, contexts=3,
    fu_components=("fu.single.AdderRTL.AdderRTL",),
  )
  design.rtl("payload")
  assert captured["width"] == 2
  assert captured["height"] == 1
  assert captured["ctrl_mem_size"] == 3
  assert "num_fu_inports" not in captured
  assert "num_fu_outports" not in captured
  assert captured["FuList"] == ["fu.single.AdderRTL.AdderRTL"]
  with pytest.raises(FabricError, match="conflicts"):
    design.rtl("payload", width=9)

  incompatible = VectorCgraDesign(
    num_fu_inputs=2, fu_components=("fu.single.AdderRTL.AdderRTL",),
  )
  with pytest.raises(FabricError, match="fixes the tile FU interface"):
    incompatible.rtl("payload")


@pytest.mark.parametrize(
  "name", ("contexts", "num_fu_inputs", "num_fu_outputs", "registers_per_bank"),
)
def test_design_rejects_native_zero_width_dimensions(name):
  with pytest.raises(FabricError, match=f"{name} must be at least 2"):
    VectorCgraDesign(**{name: 1})


def test_streaming_component_selects_matching_rtl_and_fabric(monkeypatch):
  captured = {}

  def resolve(factory):
    if factory.path == "cgra.CgraWithStreamingLoadRTL.CgraWithStreamingLoadRTL":
      def construct(*args, **kwargs):
        captured.update(kwargs)
        return args
      return construct
    return factory.path

  monkeypatch.setattr(RtlFactory, "resolve", resolve)
  monkeypatch.setattr(VectorCgraDesign, "_validate_payload_type", lambda self, payload: None)
  streaming = "fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL"
  design = VectorCgraDesign(rows=1, columns=1, fu_components=(streaming,))
  design.rtl("payload")
  assert captured["FuList"] == [streaming]
  document = design.fabric_document()
  routing_id = next(
    instance["type"] for instance in document["instances"]
    if instance["id"] == "tile_0_0.routing"
  )
  routing_type = document["types"][routing_id]
  routing_inputs = [
    resource for resource in routing_type["resources"]
    if resource["id"].startswith("in")
  ]
  assert len(routing_inputs) == 4
  with pytest.raises(FabricError, match="cannot mix"):
    VectorCgraDesign(fu_components=(
      streaming, "fu.single.MemUnitRTL.MemUnitRTL",
    ))
  with pytest.raises(FabricError, match="must not contain duplicates"):
    VectorCgraDesign(fu_components=(streaming, streaming))
  with pytest.raises(FabricError, match="cannot load LoopCounterRTL"):
    VectorCgraDesign(fu_components=(
      streaming, "fu.single.LoopCounterRTL.LoopCounterRTL",
    ))


def test_design_rejects_fixed_width_float_components_at_other_widths():
  for component in (
    "fu.float.FpAddRTL.FpAddRTL", "fu.float.FpMulRTL.FpMulRTL",
  ):
    with pytest.raises(FabricError, match="requires data_width=32"):
      VectorCgraDesign(data_width=16, fu_components=(component,))
  with pytest.raises(FabricError, match="requires data_width=32"):
    VectorCgraDesign(data_width=16)


def test_rtl_payload_must_match_design_native_control_shape():
  pytest.importorskip("pymtl3")
  try:
    from ...lib.messages import mk_cgra_payload, mk_ctrl, mk_data
  except (ImportError, ValueError):
    from lib.messages import mk_cgra_payload, mk_ctrl, mk_data
  from pymtl3 import clog2, mk_bits

  design = VectorCgraDesign(
    rows=1, columns=1, contexts=4, data_width=16,
    num_fu_inputs=2, num_fu_outputs=2, registers_per_bank=8,
    fu_components=("fu.single.AdderRTL.AdderRTL",),
  )
  ctrl = mk_ctrl(2, 2, 4, 4, 8, prefix="MappingCtrl")
  matching = mk_cgra_payload(
    mk_data(16, prefix="MappingData"), mk_bits(3), ctrl, mk_bits(clog2(4)),
    prefix="MatchingMappingPayload",
  )
  design._validate_payload_type(matching)
  wrong_data = mk_cgra_payload(
    mk_data(32, prefix="WrongMappingData"), mk_bits(3), ctrl, mk_bits(clog2(4)),
    prefix="WrongDataMappingPayload",
  )
  with pytest.raises(FabricError, match="data width 32 conflicts"):
    design._validate_payload_type(wrong_data)
  wrong_ctrl = mk_cgra_payload(
    mk_data(16, prefix="OtherMappingData"), mk_bits(3),
    mk_ctrl(4, 2, 4, 4, 8, prefix="WrongMappingCtrl"),
    mk_bits(clog2(4)), prefix="WrongCtrlMappingPayload",
  )
  with pytest.raises(FabricError, match="fu_in length 4 conflicts"):
    design._validate_payload_type(wrong_ctrl)


def test_lowering_folds_absolute_decisions_without_replication():
  design = VectorCgraDesign(rows=1, columns=1, contexts=4)
  package = mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 5},
    {"node": "sum", "instance": "tile_0_0.routing", "template": "in0_to_out4", "time": 5},
    {"node": "sum", "instance": "tile_0_0.fu_routing", "template": "in0_to_out0", "time": 5},
  ))
  program = design.lower_mapping(package)
  assert len(program.controls[0]) == 2
  assert program.context_capacity == 4
  assert program.controls[0][1].operation == OPCODES["ADD"]
  assert program.controls[0][1].fu_in[:2] == (1, 2)
  assert program.controls[0][1].routing_xbar_outport[4] == 1
  assert program.controls[0][0].fu_xbar_outport[0] == 1
  assert {
    (item.target, item.input_index, item.count) for item in program.prologues
  } == {("fu", None, 2), ("routing", 0, 2), ("fu_routing", 0, 2)}


def test_lowering_omits_tiles_without_committed_decisions():
  design = VectorCgraDesign(rows=1, columns=2)
  program = design.lower_mapping(mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 0},
  )))
  assert set(program.controls) == {0}


def test_component_encoder_masks_bind_to_native_width_only_at_lowering():
  design = VectorCgraDesign(
    rows=1, columns=1, data_width=16,
    fu_components=("fu.single.AdderRTL.AdderRTL",),
  )
  program = design.lower_mapping(mapping_for(design, (
    {
      "node": "literal",
      "instance": "tile_0_0.fu", "template": "ADD_CONST", "time": 0,
      "binds": {"constValue": "-1"},
    },
  )))
  assert program.constants[0].semantic_value == -1
  assert program.constants[0].encoded_value == 0xFFFF


@pytest.mark.parametrize(("component", "template", "binds", "expected"), (
  (
    "fu.single.LoopCounterRTL.LoopCounterRTL", "LOOP_COUNT",
    {"loopLower": "2", "loopUpper": "9", "loopStep": "3"},
    (
      (1, COMMANDS["LOOP_LOWER"], 2, 2),
      (1, COMMANDS["LOOP_UPPER"], 9, 9),
      (1, COMMANDS["LOOP_STEP"], 3, 3),
    ),
  ),
  (
    "fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL", "STREAM_LD",
    {"streamStart": "4", "streamStride": "8", "streamEnd": "36"},
    (
      (None, COMMANDS["STREAM_START"], 4, 4),
      (None, COMMANDS["STREAM_STRIDE"], 8, 8),
      (None, COMMANDS["STREAM_END"], 36, 36),
    ),
  ),
))
def test_component_owned_sideband_bind_lowering(component, template, binds, expected):
  design = VectorCgraDesign(
    rows=1, columns=1, data_width=16, fu_components=(component,),
  )
  program = design.lower_mapping(mapping_for(design, (
    {
      "node": "loop",
      "instance": "tile_0_0.fu", "template": template, "time": 3,
      "binds": binds,
    },
  )))
  assert tuple(
    (item.slot, item.command, item.semantic_value, item.encoded_value)
    for item in program.sidebands
  ) == expected


def test_unloadable_gep_and_unimplemented_phi_templates_are_not_declared():
  design = VectorCgraDesign(rows=1, columns=1, contexts=4)
  for template in ("GEP_2D", "GEP_2D_CONST", "GEP_3", "PHI_3"):
    with pytest.raises(FabricError, match=f"has no template {template}"):
      design.lower_mapping(mapping_for(design, ({
        "node": "unsupported",
        "instance": "tile_0_0.fu", "template": template, "time": 0,
      },)))


def test_constants_follow_execution_order_per_tile():
  design = VectorCgraDesign(rows=1, columns=2)
  program = design.lower_mapping(mapping_for(design, (
    {"node": "const31", "instance": "tile_0_0.fu",
     "template": "ADD_CONST", "time": 5, "binds": {"constValue": "31"}},
    {"node": "const40", "instance": "tile_1_0.fu",
     "template": "ADD_CONST", "time": 4, "binds": {"constValue": "40"}},
    {"node": "const30", "instance": "tile_0_0.fu",
     "template": "ADD_CONST", "time": 4, "binds": {"constValue": "30"}},
  )))
  assert [(item.tile, item.time) for item in program.constants] == [(0, 4), (0, 5), (1, 4)]


def test_staggered_constant_prologues_are_rejected():
  design = VectorCgraDesign(rows=1, columns=1)
  with pytest.raises(FabricError, match="staggered constant prologues"):
    design.lower_mapping(mapping_for(design, (
      {"node": "const31", "instance": "tile_0_0.fu",
       "template": "ADD_CONST", "time": 3, "binds": {"constValue": "31"}},
      {"node": "const40", "instance": "tile_0_0.fu",
       "template": "ADD_CONST", "time": 4, "binds": {"constValue": "40"}},
    )))


def test_register_component_allocates_and_encodes_hold_locally():
  design = VectorCgraDesign(rows=1, columns=1, contexts=4, registers_per_bank=2)
  program = design.lower_mapping(mapping_for(design, (
    {
      "node": "value",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold0",
      "time": 1,
    },
  ), ii=4))
  write = program.controls[0][0]
  read = program.controls[0][1]
  assert write.write_reg_from[0] == 2
  assert read.read_reg_towards[0] == 2
  assert write.write_reg_idx[0] == read.read_reg_idx[0]
  consecutive = design.lower_mapping(mapping_for(design, (
    {
      "node": "value0",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold0",
      "time": 1,
    },
    {
      "node": "value1",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold0",
      "time": 2,
    },
  ), ii=4))
  assert consecutive.controls[0][0].write_reg_from[0] == 2
  assert consecutive.controls[0][1].read_reg_idx[0] != consecutive.controls[0][1].write_reg_idx[0]
  with pytest.raises(FabricError, match="delay 2 reaches II 2"):
    design.lower_mapping(mapping_for(design, ({
      "node": "value",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold2",
      "time": 1,
    },), ii=2))


def test_fu_result_pipeline_captures_in_producer_control_step():
  design = VectorCgraDesign(rows=1, columns=1, contexts=4)
  program = design.lower_mapping(mapping_for(design, (
    {
      "node": "value",
      "instance": "tile_0_0.fu_routing",
      "template": "in0_to_out4",
      "time": 1,
    },
    {
      "node": "value",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold0",
      "time": 1,
    },
  ), ii=4))
  producer = program.controls[0][0]
  consumer = program.controls[0][1]
  assert producer.fu_xbar_outport[4] == 1
  assert producer.write_reg_from[0] == 2
  assert consumer.read_reg_towards[0] == 2
  assert producer.write_reg_idx[0] == consumer.read_reg_idx[0]

  consecutive = design.lower_mapping(mapping_for(design, (
    {
      "node": "value0",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold0",
      "time": 1,
    },
    {
      "node": "value1",
      "instance": "tile_0_0.registers",
      "template": "fu_to_routing_bank0_hold0",
      "time": 2,
    },
  ), ii=4))
  read_write = consecutive.controls[0][1]
  assert read_write.read_reg_idx[0] != read_write.write_reg_idx[0]


def test_native_field_conflict_is_rejected():
  design = VectorCgraDesign(rows=1, columns=1)
  with pytest.raises(FabricError, match="conflicting writes"):
    design.lower_mapping(mapping_for(design, (
      {"node": "left", "instance": "tile_0_0.routing",
       "template": "in0_to_out4", "time": 0},
      {"node": "right", "instance": "tile_0_0.routing",
       "template": "in1_to_out4", "time": 0},
    )))
  with pytest.raises(FabricError, match="multiple execution decisions"):
    design.lower_mapping(mapping_for(design, (
      {"node": "left", "instance": "tile_0_0.fu", "template": "ADD", "time": 0},
      {"node": "right", "instance": "tile_0_0.fu", "template": "ADD", "time": 2},
    )))


def test_routing_input_storage_is_not_declared_without_nah_coupling():
  design = VectorCgraDesign(rows=1, columns=1)
  register_type = next(
    item["type"] for item in design.fabric_document()["instances"]
    if item["id"] == "tile_0_0.registers"
  )
  templates = {
    item["id"] for item in design.fabric_document()["types"][register_type]["templates"]
  }
  assert "routing_to_fu_bank0_bypass" in templates
  assert not any(name.startswith("routing_to_fu_bank0_hold") for name in templates)


def test_fingerprint_and_identifier_validation_precedes_native_encoding():
  design = VectorCgraDesign(rows=1, columns=1)
  with pytest.raises(FabricError, match="does not match"):
    design.lower_mapping(mapping_for(design, fabric="sha256:" + "0" * 64))
  with pytest.raises(FabricError, match="unknown instance"):
    design.lower_mapping(mapping_for(design, (
      {"node": "sum", "instance": "tile_9_9.fu", "template": "ADD", "time": 0},
    )))


def test_io_binding_uses_pad_ids_and_preserves_absolute_time():
  design = VectorCgraDesign(rows=1, columns=1)
  io = ({"node": "a", "instance": "io_north_0_0_in", "time": 7, "direction": "input"},)
  program = design.lower_mapping(mapping_for(design, io=io))
  assert program.io[0].instance == "io_north_0_0_in"
  assert program.io[0].time == 7
  with pytest.raises(FabricError, match="non-input pad"):
    design.lower_mapping(mapping_for(design, io=(
      {"node": "a", "instance": "tile_0_0.fu", "time": 7, "direction": "input"},
    )))


def test_all_fu_components_have_declared_operations_and_native_encodings():
  assert assert_component_conformance()
  assert COMPONENT_OPERATIONS
  assert all(
    NATIVE_OPERATION.get(operation, operation) in OPCODES
    for operations in COMPONENT_OPERATIONS.values() for operation in operations
  )
  root = Path(__file__).parents[2]
  for path, operations in COMPONENT_OPERATIONS.items():
    source = root.joinpath(*path.split(".")[:-1]).with_suffix(".py")
    assert source.is_file(), path
    declared = set(re.findall(r"OPT_([A-Z0-9_]+)", source.read_text()))
    assert {NATIVE_OPERATION.get(operation, operation) for operation in operations} <= declared
    if not operations:
      continue
    operation = operations[0]
    contract = compute_contract(path)
    template = next(item for item in contract.spec.templates if item.id == operation)
    bind_names = {bind.name for bind in template.binds} | {
      bind for _, bind in template.immediates
    }
    encoded = contract.encode((
      MappingDecision("test_node", "fu", operation, 5, {
        name: 0 for name in bind_names
      }),
    ), 2, 4)
    assert encoded.fragments[0][0] == 1
    assert encoded.fragments[0][1]["operation"] == OPCODES[
      NATIVE_OPERATION.get(operation, operation)
    ]


def test_component_declarations_match_composite_rtl_external_interfaces():
  assert len(compute_contract("fu.double.PrlMulAdderRTL.PrlMulAdderRTL").spec.templates[0].inputs) == 4
  assert len(compute_contract("fu.double.PrlMulAdderRTL.PrlMulAdderRTL").spec.templates[0].outputs) == 2
  assert len(compute_contract("fu.single.LoopControlRTL.LoopControlRTL").spec.templates[0].inputs) == 4
  assert len(compute_contract("fu.single.LoopControlRTL.LoopControlRTL").spec.templates[0].outputs) == 2
  four = compute_contract("fu.quadra.FourIncCmpNotGrantRTL.FourIncCmpNotGrantRTL")
  assert len([
    pin for pin, _ in four.spec.templates[0].inputs if pin.startswith("in")
  ]) == 4
  assert len(four.spec.templates[0].outputs) == 2
  assert INTERNAL_COMPONENT_OWNERS == {
    "fu.vector.VectorAdderRTL.VectorAdderRTL":
      "fu.vector.VectorAdderComboRTL.VectorAdderComboRTL",
    "fu.vector.VectorMulRTL.VectorMulRTL":
      "fu.vector.VectorMulComboRTL.VectorMulComboRTL",
  }
  root = Path(__file__).parents[2]
  for component, owner in INTERNAL_COMPONENT_OWNERS.items():
    component_name = component.rsplit(".", 1)[1]
    owner_source = root.joinpath(*owner.split(".")[:-1]).with_suffix(".py")
    assert f"{component_name}(" in owner_source.read_text()
  with pytest.raises(FabricError, match="ambiguous MUL_ADD"):
    compute_spec((
      "fu.double.PrlMulAdderRTL.PrlMulAdderRTL",
      "fu.double.SeqMulAdderRTL.SeqMulAdderRTL",
    ), 32, 4, 2)
  with pytest.raises(FabricError, match="ambiguous DIV"):
    compute_spec((
      "fu.single.DivRTL.DivRTL",
      "fu.single.ExclusiveDivRTL.ExclusiveDivRTL",
    ), 32, 4, 2)
  gep = compute_contract("fu.single.GepRTL.GepRTL")
  assert {item.id for item in gep.spec.templates} == {"GEP", "GEP_CONST"}
  phi = compute_contract("fu.single.PhiRTL.PhiRTL")
  assert {item.id for item in phi.spec.templates} == {
    "PHI", "PHI_CONST", "PHI_START",
  }
  memset = compute_contract("fu.single.MemUnitRTL.MemUnitRTL")
  assert "MEMSET" not in {item.id for item in memset.spec.templates}
  assert {item.id for item in compute_contract(
    "fu.single.LoopCounterRTL.LoopCounterRTL"
  ).spec.templates} == {"LOOP_COUNT", "LOOP_DELIVERY"}
  assert {item.id for item in compute_contract(
    "fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL"
  ).spec.templates} == {"STREAM_LD"}
  mul_add = compute_contract("fu.double.SeqMulAdderRTL.SeqMulAdderRTL")
  assert tuple(pin for pin, _ in next(
    item for item in mul_add.spec.templates if item.id == "MUL_CONST_ADD"
  ).inputs) == ("in0", "in2", "imm_constValue")
  comp = compute_contract("fu.single.CompRTL.CompRTL")
  for operation in ("EQ_CONST", "NE_CONST"):
    assert tuple(pin for pin, _ in next(
      item for item in comp.spec.templates if item.id == operation
    ).inputs) == ("in0", "imm_constValue")
  semantic = {item.id: item.operation for item in comp.spec.templates}
  assert semantic["GT_CONST"] == "GT"
  assert semantic["GTE_CONST"] == "GTE"
  assert semantic["LT_CONST"] == "LT"
  for component in COMPONENT_OPERATIONS:
    for template in compute_contract(component).spec.templates:
      assert all(delay == 1 for _, delay in template.outputs)


def test_fu_results_can_take_native_direct_or_registered_routes():
  design = VectorCgraDesign(rows=2, columns=2)
  pins = {
    pin for net in design.fabric_document()["nets"] for pin in net["pins"]
  }
  for row in range(2):
    for column in range(2):
      prefix = f"tile_{column}_{row}.fu_routing"
      assert all(f"{prefix}.out{direction}" in pins for direction in range(4))
      assert all(f"{prefix}.out{4 + bank}" in pins for bank in range(4))


def test_native_opcode_contract_matches_existing_rtl_constants():
  pytest.importorskip("pymtl3")
  try:
    from ...lib import opt_type
  except (ImportError, ValueError):
    from lib import opt_type
  for operation, value in OPCODES.items():
    assert int(getattr(opt_type, "OPT_" + operation)) == value
  try:
    from ...lib import cmd_type
  except (ImportError, ValueError):
    from lib import cmd_type
  command_symbols = {
    "STREAM_START": "CMD_CONFIG_STREAMING_LD_START_ADDR",
    "STREAM_STRIDE": "CMD_CONFIG_STREAMING_LD_STRIDE",
    "STREAM_END": "CMD_CONFIG_STREAMING_LD_END_ADDR",
    "LOOP_LOWER": "CMD_CONFIG_LOOP_LOWER",
    "LOOP_UPPER": "CMD_CONFIG_LOOP_UPPER",
    "LOOP_STEP": "CMD_CONFIG_LOOP_STEP",
  }
  for command, symbol in command_symbols.items():
    assert int(getattr(cmd_type, symbol)) == COMMANDS[command]


def test_native_control_word_uses_existing_ctrl_bitstream_type():
  pytest.importorskip("pymtl3")
  try:
    from ...lib.messages import mk_ctrl
  except (ImportError, ValueError):
    from lib.messages import mk_ctrl

  design = VectorCgraDesign(rows=1, columns=1)
  program = design.lower_mapping(mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 0},
  )))
  CtrlType = mk_ctrl(4, 2, 4, 4, 8)
  words = program.packed_controls(CtrlType)
  from pymtl3 import mk_bits
  decoded = CtrlType.from_bits(mk_bits(CtrlType.nbits)(words[0][0]))
  assert int(decoded.operation) == OPCODES["ADD"]


def test_semantic_compare_immediate_uses_native_template_and_width():
  design = VectorCgraDesign(
    rows=1, columns=1, data_width=16,
    fu_components=("fu.single.CompRTL.CompRTL",),
  )
  document = design.fabric_document()
  type_id = next(
    item["type"] for item in document["instances"]
    if item["id"] == "tile_0_0.fu"
  )
  templates = {item["id"]: item for item in document["types"][type_id]["templates"]}
  assert templates["GT_CONST"]["op"] == "GT"
  program = design.lower_mapping(mapping_for(design, ({
    "node": "literal",
    "instance": "tile_0_0.fu", "template": "GT_CONST", "time": 0,
    "binds": {"constValue": "-2"},
  },)))
  assert program.controls[0][0].operation == OPCODES["GT_CONST"]
  assert program.constants[0].semantic_value == -2
  assert program.constants[0].encoded_value == 0xFFFE


def test_configuration_packets_include_native_prologues():
  pytest.importorskip("pymtl3")
  try:
    from ...lib.cmd_type import (
      CMD_CONFIG_PROLOGUE_FU, CMD_CONFIG_PROLOGUE_FU_CROSSBAR,
      CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR,
    )
    from ...lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt
  except (ImportError, ValueError):
    from lib.cmd_type import (
      CMD_CONFIG_PROLOGUE_FU, CMD_CONFIG_PROLOGUE_FU_CROSSBAR,
      CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR,
    )
    from lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt
  from pymtl3 import clog2, mk_bits

  design = VectorCgraDesign(rows=1, columns=1)
  program = design.lower_mapping(mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 3},
    {"node": "sum", "instance": "tile_0_0.routing", "template": "in2_to_out0", "time": 3},
    {"node": "sum", "instance": "tile_0_0.fu_routing", "template": "in1_to_out1", "time": 3},
  ), ii=2))
  DataType = mk_data(32, 1)
  CtrlType = mk_ctrl(4, 2, 4, 4, 8)
  CgraPayloadType = mk_cgra_payload(
    DataType, mk_bits(clog2(8)), CtrlType, mk_bits(clog2(design.contexts))
  )
  IntraCgraPktType = mk_intra_cgra_pkt(1, 1, 1, CgraPayloadType)
  packets = program.configuration_packets(IntraCgraPktType, CgraPayloadType, CtrlType)
  prologues = [
    packet.payload for packet in packets if int(packet.payload.cmd) in (
      CMD_CONFIG_PROLOGUE_FU,
      CMD_CONFIG_PROLOGUE_FU_CROSSBAR,
      CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR,
    )
  ]
  assert len(prologues) == 3
  assert {int(payload.data.payload) for payload in prologues} == {1}
  routing = next(
    payload for payload in prologues
    if int(payload.cmd) == CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR
  )
  fu_routing = next(
    payload for payload in prologues
    if int(payload.cmd) == CMD_CONFIG_PROLOGUE_FU_CROSSBAR
  )
  assert int(routing.ctrl.routing_xbar_outport[0]) == 3
  assert int(fu_routing.ctrl.fu_xbar_outport[0]) == 1


def test_execution_packets_add_native_total_count_and_launch():
  pytest.importorskip("pymtl3")
  try:
    from ...lib.cmd_type import CMD_CONFIG_TOTAL_CTRL_COUNT, CMD_LAUNCH
    from ...lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt
  except (ImportError, ValueError):
    from lib.cmd_type import CMD_CONFIG_TOTAL_CTRL_COUNT, CMD_LAUNCH
    from lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt
  from pymtl3 import clog2, mk_bits

  design = VectorCgraDesign(rows=1, columns=1)
  program = design.lower_mapping(mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 1},
  ), ii=2))
  DataType = mk_data(32, 1)
  CtrlType = mk_ctrl(4, 2, 4, 4, 8)
  CgraPayloadType = mk_cgra_payload(
    DataType, mk_bits(clog2(8)), CtrlType, mk_bits(clog2(design.contexts))
  )
  IntraCgraPktType = mk_intra_cgra_pkt(1, 1, 1, CgraPayloadType)
  packets = program.execution_packets(
    IntraCgraPktType, CgraPayloadType, CtrlType, iterations=3,
  )
  total = next(
    packet.payload for packet in packets
    if int(packet.payload.cmd) == CMD_CONFIG_TOTAL_CTRL_COUNT
  )
  assert int(total.data.payload) == 6
  assert int(packets[-1].payload.cmd) == CMD_LAUNCH
  with pytest.raises(ValueError, match="positive integer"):
    program.execution_packets(IntraCgraPktType, CgraPayloadType, CtrlType, 0)


def test_execution_count_includes_absolute_schedule_prologues():
  design = VectorCgraDesign(rows=1, columns=1)
  program = design.lower_mapping(mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 5},
  ), io=(
    {"node": "result", "instance": "io_north_0_0_out", "time": 7,
     "direction": "output"},
  ), ii=2))
  assert program.execution_control_count() == 8
  assert program.execution_control_count(iterations=3) == 12
  assert program.execution_control_count(iterations=3, drain=True) == 20


def test_generic_mapping_drives_existing_adder_rtl_simulation():
  pytest.importorskip("pymtl3")
  try:
    from ...fu.single.AdderRTL import AdderRTL
    from ...fu.single.test.AdderRTL_test import TestHarness, run_sim
    from ...lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt
  except (ImportError, ValueError):
    from fu.single.AdderRTL import AdderRTL
    from fu.single.test.AdderRTL_test import TestHarness, run_sim
    from lib.messages import mk_cgra_payload, mk_ctrl, mk_data, mk_intra_cgra_pkt
  from pymtl3 import clog2, mk_bits

  design = VectorCgraDesign(
    rows=1,
    columns=1,
    data_width=16,
    num_fu_inputs=2,
    num_fu_outputs=2,
    fu_components=("fu.single.AdderRTL.AdderRTL",),
  )
  program = design.lower_mapping(mapping_for(design, (
    {"node": "sum", "instance": "tile_0_0.fu", "template": "ADD", "time": 0},
  ), ii=1))
  DataType = mk_data(16, 1)
  CtrlType = mk_ctrl(2, 2, 4, 4, 8)
  DataAddrType = mk_bits(clog2(8))
  CtrlAddrType = mk_bits(clog2(design.contexts))
  CgraPayloadType = mk_cgra_payload(DataType, DataAddrType, CtrlType, CtrlAddrType)
  IntraCgraPktType = mk_intra_cgra_pkt(1, 1, 1, CgraPayloadType)
  harness = TestHarness(
    AdderRTL,
    IntraCgraPktType,
    DataType,
    CtrlType,
    2,
    2,
    8,
    [DataType(7, 1)],
    [DataType(5, 1)],
    [DataType(0, 1)],
    [program.controls[0][0].to_ctrl(CtrlType)],
    [DataType(12, 1)],
  )
  run_sim(harness)
