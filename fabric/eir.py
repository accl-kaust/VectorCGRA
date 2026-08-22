"""Import VectorCGRA EIR schedules as logical DFGs for remapping."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .components import _native_bindings
from .model import FabricError


_DIRECTIONS = {
  "NORTH": (0, 1), "SOUTH": (0, -1), "WEST": (-1, 0), "EAST": (1, 0),
  "NORTHWEST": (-1, 1), "NORTHEAST": (1, 1),
  "SOUTHWEST": (-1, -1), "SOUTHEAST": (1, -1),
}
_OPPOSITE = {
  "NORTH": "SOUTH", "SOUTH": "NORTH", "WEST": "EAST", "EAST": "WEST",
  "NORTHWEST": "SOUTHEAST", "NORTHEAST": "SOUTHWEST",
  "SOUTHWEST": "NORTHEAST", "SOUTHEAST": "NORTHWEST",
}
_ALIASES = {
  "CONSTANT": "CONST", "DATA_MOV": "PAS", "GRANT_ALWAYS": "GRT_ALWAYS",
  "GRANT_ONCE": "GRT_ONCE", "GRANT_PREDICATE": "GRT_PRED", "LDD": "LD",
  "RETURN": "RET", "SEXT": "PAS", "SHL": "LLS",
}
_CONST_VARIANTS = {
  "ADD": "ADD_CONST", "AND": "AND_CONST", "DIV": "DIV_CONST",
  "EQ": "EQ_CONST", "GRT_ONCE": "GRT_ONCE_CONST", "GT": "GT_CONST",
  "GTE": "GTE_CONST", "LD": "LD_CONST", "LLS": "LLS_CONST",
  "LT": "LT_CONST", "MUL": "MUL_CONST", "MUL_ADD": "MUL_CONST_ADD",
  "NE": "NE_CONST", "OR": "OR_CONST", "REM": "REM_CONST",
  "STR": "STR_CONST", "SUB": "SUB_CONST",
}
_NO_OUTPUT = {"RET", "RET_VOID", "STR", "STR_CONST"}


@dataclass(frozen=True)
class EirDfgNode:
  id: str
  operation: str
  inputs: tuple
  outputs: tuple
  literal: str = None


@dataclass(frozen=True)
class EirDfgEdge:
  source: str
  source_port: str
  destination: str
  destination_port: str
  distance: int


@dataclass(frozen=True)
class EirDfg:
  name: str
  native_ii: int
  nodes: tuple
  edges: tuple

  def to_dict(self):
    return {
      "schema": "cgra-dfg/1",
      "name": self.name,
      "nodes": [{
        "id": node.id,
        "opcode": node.operation,
        "inputs": node.inputs,
        "outputs": node.outputs,
        "literal": node.literal,
      } for node in self.nodes],
      "edges": [asdict(edge) for edge in self.edges],
    }

  def write(self, path):
    path = Path(path)
    with path.open("w", encoding="utf-8") as stream:
      json.dump(self.to_dict(), stream, indent=2, sort_keys=True)
      stream.write("\n")
    return path


@dataclass(frozen=True)
class _Operation:
  id: str
  column: int
  row: int
  time: int
  index: int
  operation: str
  sources: tuple
  destinations: tuple
  literal: str = None


def _operand(item):
  if not isinstance(item, dict) or not isinstance(item.get("operand"), str):
    raise FabricError("EIR operand must contain a string operand")
  return item["operand"], str(item.get("color", ""))


def _operand_kind(value):
  if value.startswith("$") and value[1:].isdigit():
    return "register"
  if value.upper() in _DIRECTIONS:
    return "port"
  try:
    int(value, 0)
  except ValueError as error:
    raise FabricError(f"unsupported EIR operand {value!r}") from error
  return "immediate"


def _select_producer(candidates, consumer, strict, ii, description):
  eligible = [
    item for item in candidates
    if item.time < consumer.time or (not strict and item.time == consumer.time)
  ]
  if eligible:
    latest = max(item.time for item in eligible)
    selected = [item for item in eligible if item.time == latest]
    distance = 0
  else:
    latest = max(item.time for item in candidates)
    selected = [item for item in candidates if item.time == latest]
    distance = max(1, math.ceil((latest - consumer.time) / ii))
  if len(selected) != 1:
    raise FabricError(
      f"{consumer.id}: ambiguous {description} producer at time {latest}"
    )
  return selected[0], distance


def import_eir_dfg(path, native_ii, entry_id="entry0"):
  """Import one scheduled VectorCGRA EIR entry into an unscheduled logical DFG."""
  if isinstance(native_ii, bool) or not isinstance(native_ii, int) or native_ii < 1:
    raise FabricError("native_ii must be a positive integer")
  path = Path(path)
  with path.open(encoding="utf-8") as stream:
    document = yaml.safe_load(stream)
  try:
    array = document["array_config"]
    columns, rows = int(array["columns"]), int(array["rows"])
    cores = array["cores"]
  except (KeyError, TypeError, ValueError) as error:
    raise FabricError(
      "EIR must contain array_config columns, rows, and cores"
    ) from error
  if columns < 1 or rows < 1:
    raise FabricError("EIR array dimensions must be positive")
  if not isinstance(cores, list) or not cores:
    raise FabricError("EIR array_config.cores must be a non-empty list")

  operations = []
  coordinates = set()
  for core in cores:
    try:
      column, row = int(core["column"]), int(core["row"])
      entries = core["entries"]
    except (KeyError, TypeError, ValueError) as error:
      raise FabricError("EIR core requires integer column/row and entries") from error
    if column < 0 or row < 0:
      raise FabricError("EIR coordinates must be non-negative")
    if column >= columns or row >= rows:
      raise FabricError(f"EIR core ({column},{row}) is outside the array")
    if (column, row) in coordinates:
      raise FabricError(f"duplicate EIR core ({column},{row})")
    coordinates.add((column, row))
    matching = [entry for entry in entries if entry.get("entry_id") == entry_id]
    if len(matching) != 1:
      raise FabricError(
        f"EIR core ({column},{row}) requires exactly one {entry_id!r} entry"
      )
    for instruction in matching[0].get("instructions", ()):
      try:
        time = int(instruction["timestep"])
        instruction_operations = instruction["operations"]
      except (KeyError, TypeError, ValueError) as error:
        raise FabricError("EIR instruction requires timestep and operations") from error
      if time < 0 or not isinstance(instruction_operations, list):
        raise FabricError("EIR timestep must be non-negative and operations a list")
      for index, operation in enumerate(instruction_operations):
        raw_name = str(operation.get("opcode", "")).upper()
        name = _ALIASES.get(raw_name, raw_name)
        sources = tuple(_operand(item) for item in operation.get("src_operands", ()))
        destinations = tuple(
          _operand(item) for item in operation.get("dst_operands", ())
        )
        literal = None
        if name == "CONST":
          if len(sources) != 1 or _operand_kind(sources[0][0]) != "immediate":
            raise FabricError("EIR CONSTANT requires exactly one immediate operand")
          literal = str(int(sources[0][0], 0))
          sources = ()
        elif any(_operand_kind(value) == "immediate" for value, _ in sources):
          name = _CONST_VARIANTS.get(name, name)
        if not name:
          raise FabricError("EIR operation requires an opcode")
        if any(_operand_kind(value) == "immediate" for value, _ in destinations):
          raise FabricError(f"EIR operation {name} has an immediate destination")
        operations.append(_Operation(
          f"tile_{row}_{column}_t{time}_op{index}", column, row, time, index,
          name, sources, destinations, literal,
        ))

  register_writes = {}
  port_writes = {}
  for operation in operations:
    for value, color in operation.destinations:
      kind = _operand_kind(value)
      if kind == "register":
        register_writes.setdefault(
          ((operation.column, operation.row), value, color), []
        ).append(operation)
      elif kind == "port":
        port_writes.setdefault(
          ((operation.column, operation.row), value.upper(), color), []
        ).append(operation)

  nodes = []
  edges = []
  consumed_ports = set()
  input_serial = 0
  constant_serial = 0
  for operation in operations:
    ordered_sources = sorted(
      enumerate(operation.sources),
      key=lambda item: (_operand_kind(item[1][0]) == "immediate", item[0]),
    )
    runtime_count = sum(
      _operand_kind(item[1][0]) != "immediate" for item in ordered_sources
    )
    immediate_count = len(ordered_sources) - runtime_count
    _, native_immediates = _native_bindings(operation.operation)
    immediate_ports = tuple(bind for _, bind in native_immediates)
    if len(immediate_ports) != immediate_count:
      raise FabricError(
        f"{operation.id}: {operation.operation} declares {len(immediate_ports)} "
        f"immediates but EIR supplies {immediate_count}"
      )
    input_ports = tuple(f"in{index}" for index in range(runtime_count))
    input_ports += immediate_ports
    nodes.append(EirDfgNode(
      operation.id, operation.operation, input_ports,
      () if operation.operation in _NO_OUTPUT else ("out",), operation.literal,
    ))
    for input_port, (_, (value, color)) in zip(input_ports, ordered_sources):
      kind = _operand_kind(value)
      if kind == "immediate":
        node_id = f"constant_{constant_serial}"
        constant_serial += 1
        nodes.append(EirDfgNode(node_id, "CONST", (), ("out",), str(int(value, 0))))
        edges.append(EirDfgEdge(node_id, "out", operation.id, input_port, 0))
        continue
      if kind == "register":
        key = ((operation.column, operation.row), value, color)
        candidates = register_writes.get(key, ())
        if not candidates:
          raise FabricError(f"{operation.id}: register {value} has no producer")
        producer, distance = _select_producer(
          candidates, operation, True, native_ii, f"register {value}"
        )
      else:
        direction = value.upper()
        dx, dy = _DIRECTIONS[direction]
        source_coordinate = (operation.column + dx, operation.row + dy)
        key = (source_coordinate, _OPPOSITE[direction], color)
        candidates = port_writes.get(key, ())
        if not candidates:
          if 0 <= source_coordinate[0] < columns and 0 <= source_coordinate[1] < rows:
            raise FabricError(
              f"{operation.id}: internal port {direction} has no producer"
            )
          node_id = f"input_{input_serial}"
          input_serial += 1
          nodes.append(EirDfgNode(node_id, "INPUT", (), ("out",)))
          edges.append(EirDfgEdge(node_id, "out", operation.id, input_port, 0))
          continue
        producer, distance = _select_producer(
          candidates, operation, False, native_ii, f"port {direction}"
        )
        consumed_ports.add((producer.id, _OPPOSITE[direction], color))
      edges.append(EirDfgEdge(producer.id, "out", operation.id, input_port, distance))

  output_serial = 0
  for operation in operations:
    if operation.operation in _NO_OUTPUT:
      continue
    for value, color in operation.destinations:
      if _operand_kind(value) != "port":
        continue
      direction = value.upper()
      dx, dy = _DIRECTIONS[direction]
      destination = (operation.column + dx, operation.row + dy)
      if (operation.id, direction, color) in consumed_ports:
        continue
      if 0 <= destination[0] < columns and 0 <= destination[1] < rows:
        continue
      node_id = f"output_{output_serial}"
      output_serial += 1
      nodes.append(EirDfgNode(node_id, "OUTPUT", ("in",), ()))
      edges.append(EirDfgEdge(operation.id, "out", node_id, "in", 0))

  return EirDfg(path.stem, native_ii, tuple(nodes), tuple(edges))
