import json
from collections import Counter
from pathlib import Path

import pytest

from ..eir import import_eir_dfg
from ..model import FabricError


ROOT = Path(__file__).resolve().parents[2]


def test_imports_native_fir_schedule_as_canonical_dfg(tmp_path):
  dfg = import_eir_dfg(
    ROOT / "validation" / "test" / "fir_acceptance_test.yaml", native_ii=4,
  )
  assert dfg.native_ii == 4
  assert len(dfg.nodes) == 20
  assert len(dfg.edges) == 24
  assert Counter(node.operation for node in dfg.nodes) == {
    "ADD": 1, "ADD_CONST": 3, "CONST": 6, "GRT_PRED": 2, "LD": 2,
    "MUL": 1, "NE_CONST": 1, "NOT": 1, "PHI_CONST": 2, "RET": 1,
  }
  assert {
    (edge.source, edge.destination, edge.distance)
    for edge in dfg.edges if edge.distance
  } == {
    ("tile_0_0_t4_op0", "tile_0_0_t1_op0", 1),
    ("tile_2_1_t3_op0", "tile_2_0_t0_op0", 1),
  }
  path = dfg.write(tmp_path / "fir.dfg.json")
  wire = json.loads(path.read_text(encoding="utf-8"))
  assert wire["schema"] == "cgra-dfg/1"
  assert "native_ii" not in wire
  assert wire["nodes"][0]["opcode"] == "ADD"
  assert wire["edges"][0]["source_port"] == "out"


def test_rejects_unproduced_internal_port(tmp_path):
  path = tmp_path / "broken.yaml"
  path.write_text("""
array_config:
  columns: 2
  rows: 1
  cores:
    - column: 0
      row: 0
      entries:
        - entry_id: entry0
          instructions:
            - timestep: 0
              operations:
                - opcode: RETURN
                  src_operands: [{operand: EAST}]
""", encoding="utf-8")
  with pytest.raises(FabricError, match="internal port EAST has no producer"):
    import_eir_dfg(path, native_ii=1)


def test_imports_constant_as_symbolic_literal(tmp_path):
  path = tmp_path / "constant.yaml"
  path.write_text("""
array_config:
  columns: 1
  rows: 1
  cores:
    - column: 0
      row: 0
      entries:
        - entry_id: entry0
          instructions:
            - timestep: 0
              operations:
                - opcode: CONSTANT
                  src_operands: [{operand: '0x2a'}]
                  dst_operands: [{operand: EAST}]
""", encoding="utf-8")
  dfg = import_eir_dfg(path, native_ii=1)
  assert [(node.operation, node.literal) for node in dfg.nodes] == [
    ("CONST", "42"), ("OUTPUT", None),
  ]
  assert dfg.edges[0].source == dfg.nodes[0].id


@pytest.mark.parametrize("native_ii", (0, -1, True, 1.5))
def test_rejects_invalid_native_ii(native_ii):
  with pytest.raises(FabricError, match="native_ii"):
    import_eir_dfg(
      ROOT / "validation" / "test" / "fir_acceptance_test.yaml", native_ii,
    )
