"""VectorCGRA-native control image produced from generic mapping decisions."""

from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional, Tuple

from .model import FabricError


@dataclass(frozen=True)
class ControlWord:
  operation: int = 1
  fu_in: Tuple[int, ...] = (0, 0, 0, 0)
  routing_xbar_outport: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
  fu_xbar_outport: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
  vector_factor_power: int = 0
  is_last_ctrl: int = 0
  write_reg_from: Tuple[int, ...] = (0, 0, 0, 0)
  write_reg_idx: Tuple[int, ...] = (0, 0, 0, 0)
  read_reg_towards: Tuple[int, ...] = (0, 0, 0, 0)
  read_reg_idx: Tuple[int, ...] = (0, 0, 0, 0)

  def merge(self, fields: Mapping[str, object], source: str):
    result = self
    for name, value in fields.items():
      if not hasattr(result, name):
        raise FabricError(f"{source}: unknown native control field {name}")
      current = getattr(result, name)
      if isinstance(current, tuple) and isinstance(value, dict):
        merged = list(current)
        for index, selected in value.items():
          if not isinstance(index, int) or index < 0 or index >= len(merged):
            raise FabricError(f"{source}: {name}[{index}] is out of range")
          if merged[index] not in (0, selected):
            raise FabricError(f"{source}: conflicting writes to native field {name}[{index}]")
          merged[index] = selected
        value = tuple(merged)
      else:
        default = 1 if name == "operation" else 0
        if current != default and current != value:
          raise FabricError(f"{source}: conflicting writes to native field {name}")
      result = replace(result, **{name: value})
    return result

  def to_ctrl(self, CtrlType):
    native = CtrlType()
    scalar = lambda field, value: getattr(native, field).__class__(value)

    def vector(field, values):
      fields = getattr(native, field)
      if len(fields) != len(values):
        raise FabricError(
          f"native CtrlType {field} has length {len(fields)}, expected {len(values)}"
        )
      return [item.__class__(value) for item, value in zip(fields, values)]
    return CtrlType(
      operation=scalar("operation", self.operation),
      fu_in=vector("fu_in", self.fu_in),
      routing_xbar_outport=vector("routing_xbar_outport", self.routing_xbar_outport),
      fu_xbar_outport=vector("fu_xbar_outport", self.fu_xbar_outport),
      vector_factor_power=scalar("vector_factor_power", self.vector_factor_power),
      is_last_ctrl=scalar("is_last_ctrl", self.is_last_ctrl),
      write_reg_from=vector("write_reg_from", self.write_reg_from),
      write_reg_idx=vector("write_reg_idx", self.write_reg_idx),
      read_reg_towards=vector("read_reg_towards", self.read_reg_towards),
      read_reg_idx=vector("read_reg_idx", self.read_reg_idx),
    )


@dataclass(frozen=True)
class ConstantRecord:
  tile: int
  time: int
  semantic_value: int
  encoded_value: int


@dataclass(frozen=True)
class PrologueRecord:
  tile: int
  slot: int
  target: str
  input_index: Optional[int]
  count: int


@dataclass(frozen=True)
class SidebandRecord:
  tile: int
  slot: Optional[int]
  command: int
  semantic_value: int
  encoded_value: int


@dataclass(frozen=True)
class NativeProgram:
  fabric: str
  ii: int
  context_capacity: int
  controls: Mapping[int, Tuple[ControlWord, ...]]
  constants: Tuple[ConstantRecord, ...] = ()
  io: Tuple[object, ...] = ()
  prologues: Tuple[PrologueRecord, ...] = ()
  sidebands: Tuple[SidebandRecord, ...] = ()

  def packed_controls(self, CtrlType):
    return {
      tile: tuple(int(word.to_ctrl(CtrlType).to_bits()) for word in words)
      for tile, words in self.controls.items()
    }

  def execution_control_count(self, iterations=1, drain=False):
    """Native control steps for startup, steady state, and optional drain."""
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
      raise ValueError("iterations must be a positive integer")
    schedule_steps = self.ii
    schedule_steps = max(
      schedule_steps,
      max((io.time + 1 for io in self.io), default=schedule_steps),
    )
    schedule_steps = max(
      schedule_steps,
      max(
        (record.slot + record.count * self.ii + 1 for record in self.prologues),
        default=schedule_steps,
      ),
    )
    total = schedule_steps + self.ii * (iterations - 1)
    return total + schedule_steps if drain else total

  def configuration_packets(self, IntraCgraPktType, CgraPayloadType, CtrlType):
    try:
      from ..lib.cmd_type import (
        CMD_CONFIG, CMD_CONFIG_COUNT_PER_ITER, CMD_CONFIG_PROLOGUE_FU,
        CMD_CONFIG_PROLOGUE_FU_CROSSBAR, CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR,
        CMD_CONST,
      )
      from ..lib.util.data_struct_attr import kAttrData
    except (ImportError, ValueError):
      from lib.cmd_type import (
        CMD_CONFIG, CMD_CONFIG_COUNT_PER_ITER, CMD_CONFIG_PROLOGUE_FU,
        CMD_CONFIG_PROLOGUE_FU_CROSSBAR, CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR,
        CMD_CONST,
      )
      from lib.util.data_struct_attr import kAttrData

    packets = []
    DataType = CgraPayloadType.get_field_type(kAttrData)
    for record in self.sidebands:
      fields = {"data": DataType(record.encoded_value, 1)}
      if record.slot is not None:
        fields["ctrl_addr"] = record.slot
      packets.append(IntraCgraPktType(
        dst=record.tile,
        payload=CgraPayloadType(record.command, **fields),
      ))
    for constant in self.constants:
      packets.append(IntraCgraPktType(
        dst=constant.tile,
        payload=CgraPayloadType(
          CMD_CONST,
          data=DataType(constant.encoded_value, 1),
        ),
      ))
    for tile in sorted(self.controls):
      packets.append(IntraCgraPktType(
        dst=tile,
        payload=CgraPayloadType(
          CMD_CONFIG_COUNT_PER_ITER,
          data=DataType(self.ii, 1),
        ),
      ))
      for address, word in enumerate(self.controls[tile]):
        packets.append(IntraCgraPktType(
          dst=tile,
          payload=CgraPayloadType(
            CMD_CONFIG,
            ctrl_addr=address,
            ctrl=word.to_ctrl(CtrlType),
          ),
        ))
    for record in self.prologues:
      fields = {}
      command = CMD_CONFIG_PROLOGUE_FU
      if record.target == "routing":
        command = CMD_CONFIG_PROLOGUE_ROUTING_CROSSBAR
        fields["routing_xbar_outport"] = {0: record.input_index + 1}
      elif record.target == "fu_routing":
        command = CMD_CONFIG_PROLOGUE_FU_CROSSBAR
        fields["fu_xbar_outport"] = {0: record.input_index}
      elif record.target != "fu":
        raise FabricError(f"unknown native prologue target {record.target}")
      existing = self.controls[record.tile][record.slot]
      control = ControlWord(
        fu_in=(0,) * len(existing.fu_in),
        routing_xbar_outport=(0,) * len(existing.routing_xbar_outport),
        fu_xbar_outport=(0,) * len(existing.fu_xbar_outport),
        write_reg_from=(0,) * len(existing.write_reg_from),
        write_reg_idx=(0,) * len(existing.write_reg_idx),
        read_reg_towards=(0,) * len(existing.read_reg_towards),
        read_reg_idx=(0,) * len(existing.read_reg_idx),
      ).merge(fields, "prologue")
      packets.append(IntraCgraPktType(
        dst=record.tile,
        payload=CgraPayloadType(
          command,
          ctrl_addr=record.slot,
          ctrl=control.to_ctrl(CtrlType),
          data=DataType(record.count, 1),
        ),
      ))
    return tuple(packets)

  def execution_packets(
    self, IntraCgraPktType, CgraPayloadType, CtrlType, iterations=1, drain=False,
  ):
    """Return the complete native loader stream for a finite execution."""
    try:
      from ..lib.cmd_type import CMD_CONFIG_TOTAL_CTRL_COUNT, CMD_LAUNCH
      from ..lib.util.data_struct_attr import kAttrData
    except (ImportError, ValueError):
      from lib.cmd_type import CMD_CONFIG_TOTAL_CTRL_COUNT, CMD_LAUNCH
      from lib.util.data_struct_attr import kAttrData

    packets = list(self.configuration_packets(
      IntraCgraPktType, CgraPayloadType, CtrlType,
    ))
    DataType = CgraPayloadType.get_field_type(kAttrData)
    total_controls = self.execution_control_count(iterations, drain=drain)
    for tile in sorted(self.controls):
      packets.append(IntraCgraPktType(
        dst=tile,
        payload=CgraPayloadType(
          CMD_CONFIG_TOTAL_CTRL_COUNT,
          data=DataType(total_controls, 1),
        ),
      ))
    for tile in sorted(self.controls):
      packets.append(IntraCgraPktType(
        dst=tile,
        payload=CgraPayloadType(CMD_LAUNCH),
      ))
    return tuple(packets)
