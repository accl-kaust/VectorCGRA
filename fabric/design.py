"""One VectorCGRA design owns RTL construction, fabric ABI, and native packing."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Union

from .components import (
  DEFAULT_FU_COMPONENTS, RtlFactory, channel_spec, compute_encoder, compute_spec,
  crossbar_spec, pad_spec, register_spec,
)
from .mapping import MappingPackage
from .model import ComponentSpec, FabricError
from .program import (
  ConstantRecord, ControlWord, NativeProgram, PrologueRecord, SidebandRecord,
)


FABRIC_SCHEMA = "cgra-fabric/1"
_DIRECTIONS = (
  ("north", 0, 1, "south"), ("south", 0, -1, "north"),
  ("west", -1, 0, "east"), ("east", 1, 0, "west"),
  ("northwest", -1, 1, "southeast"), ("northeast", 1, 1, "southwest"),
  ("southeast", 1, -1, "northwest"), ("southwest", -1, -1, "northeast"),
)
_HOLD = re.compile(r"^(routing|fu)_to_(fu|routing)_bank([0-9]+)_hold([0-9]+)$")
_MEMORY_COMPONENTS = {
  "fu.single.MemUnitRTL.MemUnitRTL",
  "fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL",
}
_STREAMING_COMPONENT = "fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL"
_SCALAR_MEMORY_COMPONENT = "fu.single.MemUnitRTL.MemUnitRTL"
_LOOP_COUNTER_COMPONENT = "fu.single.LoopCounterRTL.LoopCounterRTL"
_FIXED_DATA_WIDTHS = {
  "fu.float.FpAddRTL.FpAddRTL": 32,
  "fu.float.FpMulRTL.FpMulRTL": 32,
}
_NATIVE_PROLOGUE_MAX = 7


@dataclass(frozen=True)
class _Instance:
  type_id: str
  spec: ComponentSpec
  tile: Optional[int]
  factory: Optional[RtlFactory]
  encoder: Callable
  io_direction: Optional[str] = None


class VectorCgraDesign:
  """Single authority for an elaborated VectorCGRA architecture.

  The same parameters construct the real ``CgraRTL``, emit its generic fabric,
  and lower a verified Grail mapping into the control stream consumed by the
  existing controller/control-memory path.
  """

  def __init__(
    self,
    rows=2,
    columns=2,
    contexts=4,
    data_width=32,
    topology="Mesh",
    num_fu_inputs=4,
    num_fu_outputs=2,
    registers_per_bank=8,
    fu_components=DEFAULT_FU_COMPONENTS,
  ):
    for name, value in (
      ("rows", rows), ("columns", columns), ("contexts", contexts),
      ("data_width", data_width), ("num_fu_inputs", num_fu_inputs),
      ("num_fu_outputs", num_fu_outputs), ("registers_per_bank", registers_per_bank),
    ):
      if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FabricError(f"{name} must be a positive integer")
    for name, value in (
      ("contexts", contexts), ("num_fu_inputs", num_fu_inputs),
      ("num_fu_outputs", num_fu_outputs), ("registers_per_bank", registers_per_bank),
    ):
      if value < 2:
        raise FabricError(f"{name} must be at least 2 for the native RTL")
    if topology not in ("Mesh", "KingMesh"):
      raise FabricError("topology must be Mesh or KingMesh")
    self.rows = rows
    self.columns = columns
    self.contexts = contexts
    self.data_width = data_width
    self.topology = topology
    self.num_fu_inputs = num_fu_inputs
    self.num_fu_outputs = num_fu_outputs
    self.registers_per_bank = registers_per_bank
    self.fu_components = tuple(fu_components)
    if len(set(self.fu_components)) != len(self.fu_components):
      raise FabricError("fu_components must not contain duplicates")
    if _STREAMING_COMPONENT in self.fu_components and _SCALAR_MEMORY_COMPONENT in self.fu_components:
      raise FabricError("one design cannot mix scalar and streaming memory tile variants")
    if _STREAMING_COMPONENT in self.fu_components and _LOOP_COUNTER_COMPONENT in self.fu_components:
      raise FabricError(
        "streaming tiles cannot load LoopCounterRTL sideband configuration"
      )
    for component in self.fu_components:
      required_width = _FIXED_DATA_WIDTHS.get(component)
      if required_width is not None and data_width != required_width:
        raise FabricError(
          f"{component} requires data_width={required_width}, got {data_width}"
        )
    self.streaming_load = _STREAMING_COMPONENT in self.fu_components
    self.num_directions = 4 if topology == "Mesh" else 8
    self._document, self._instances = self._compose()
    self.fingerprint = self._fingerprint(self._document)
    self._document["meta"]["fingerprint"] = self.fingerprint

  def rtl(self, *args, **kwargs):
    """Construct the existing top-level RTL with this design's structural facts."""
    if self.num_fu_inputs != 4 or self.num_fu_outputs != 2:
      raise FabricError(
        "native CgraRTL fixes the tile FU interface at 4 inputs and 2 outputs"
      )
    payload_type = args[0] if args else kwargs.get("CgraPayloadType")
    if payload_type is None:
      raise FabricError("rtl requires CgraPayloadType")
    self._validate_payload_type(payload_type)
    factory_path = (
      "cgra.CgraWithStreamingLoadRTL.CgraWithStreamingLoadRTL"
      if self.streaming_load else "cgra.CgraRTL.CgraRTL"
    )
    factory = RtlFactory(factory_path).resolve()
    expected = {
      "width": self.columns,
      "height": self.rows,
      "ctrl_mem_size": self.contexts,
      "num_registers_per_reg_bank": self.registers_per_bank,
      "cgra_topology": self.topology,
      "FuList": [RtlFactory(path).resolve() for path in self.fu_components],
      "FunctionUnit": RtlFactory("fu.flexible.FlexibleFuRTL.FlexibleFuRTL").resolve(),
    }
    for name, value in expected.items():
      if name in kwargs and kwargs[name] != value:
        raise FabricError(f"rtl {name} conflicts with this VectorCgraDesign")
      kwargs[name] = value
    return factory(*args, **kwargs)

  def _validate_payload_type(self, payload_type):
    """Reject a native message ABI that cannot represent this design."""
    try:
      try:
        from ..lib.util.data_struct_attr import (
          kAttrCtrl, kAttrCtrlAddr, kAttrData, kAttrFuIn,
          kAttrFuXbarOutport, kAttrPayload, kAttrRoutingXbarOutport,
          kAttrWriteRegIdx,
        )
      except (ImportError, ValueError):
        from lib.util.data_struct_attr import (
          kAttrCtrl, kAttrCtrlAddr, kAttrData, kAttrFuIn,
          kAttrFuXbarOutport, kAttrPayload, kAttrRoutingXbarOutport,
          kAttrWriteRegIdx,
        )
      data_type = payload_type.get_field_type(kAttrData)
      ctrl_type = payload_type.get_field_type(kAttrCtrl)
      ctrl_addr_type = payload_type.get_field_type(kAttrCtrlAddr)
      data_width = data_type.get_field_type(kAttrPayload).nbits
      native = ctrl_type()
      fu_inputs = getattr(native, kAttrFuIn)
      routing_outputs = getattr(native, kAttrRoutingXbarOutport)
      fu_outputs = getattr(native, kAttrFuXbarOutport)
      register_indices = getattr(native, kAttrWriteRegIdx)
    except (AttributeError, ImportError, TypeError, ValueError) as error:
      raise FabricError("rtl CgraPayloadType does not provide the VectorCGRA control ABI") from error
    expected_outputs = self.num_directions + self.num_fu_inputs
    if data_width != self.data_width:
      raise FabricError(
        f"rtl CgraPayloadType data width {data_width} conflicts with design {self.data_width}"
      )
    for name, actual, expected in (
      ("fu_in", len(fu_inputs), self.num_fu_inputs),
      ("routing_xbar_outport", len(routing_outputs), expected_outputs),
      ("fu_xbar_outport", len(fu_outputs), expected_outputs),
      ("write_reg_idx", len(register_indices), self.num_fu_inputs),
    ):
      if actual != expected:
        raise FabricError(
          f"rtl CgraPayloadType {name} length {actual} conflicts with design {expected}"
        )
    if (1 << ctrl_addr_type.nbits) < self.contexts:
      raise FabricError("rtl CgraPayloadType control address is too narrow for design contexts")
    if register_indices and (1 << register_indices[0].nbits) < self.registers_per_bank:
      raise FabricError("rtl CgraPayloadType register index is too narrow for design register banks")

  @staticmethod
  def _type_id(spec):
    wire = json.dumps(spec.to_wire(), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(wire.encode()).hexdigest()[:12]
    name = re.sub(r"[^A-Za-z0-9_.]", "_", spec.name).lower()
    return f"{name}_{digest}"

  @staticmethod
  def _fingerprint(document):
    structural = {key: value for key, value in document.items() if key not in ("meta", "tech")}
    canonical = json.dumps(structural, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

  def _compose(self):
    fu = compute_spec(self.fu_components, self.data_width, self.num_fu_inputs, self.num_fu_outputs)
    interior_components = tuple(
      component for component in self.fu_components if component not in _MEMORY_COMPONENTS
    )
    interior_fu = compute_spec(
      interior_components, self.data_width, self.num_fu_inputs, self.num_fu_outputs
    ) if interior_components != self.fu_components else fu
    routing_input_count = (
      self.num_directions
      if self.streaming_load else self.num_directions + self.num_fu_inputs
    )
    routing = crossbar_spec(
      "RoutingCrossbarRTL", routing_input_count,
      self.num_directions + self.num_fu_inputs, self.data_width,
    )
    fu_routing = crossbar_spec(
      "FuCrossbarRTL", self.num_fu_outputs,
      self.num_directions + self.num_fu_inputs, self.data_width,
    )
    registers = register_spec(
      self.num_fu_inputs, self.registers_per_bank, self.contexts, self.data_width,
    )
    channel = channel_spec(self.data_width, self.contexts)
    input_pad = pad_spec("input", self.data_width)
    output_pad = pad_spec("output", self.data_width)
    specs = (fu, interior_fu, routing, fu_routing, registers, channel, input_pad, output_pad)
    types = {self._type_id(spec): spec.to_wire() for spec in specs}
    instances = []
    runtime = {}
    nets = []
    io_ports = {}

    def no_config(decisions, ii):
      return (), (), (), ()

    def prologue(decision, target, ii, input_index=None):
      count = decision.time // ii
      if count > _NATIVE_PROLOGUE_MAX:
        raise FabricError(
          f"{decision.instance}.{decision.template} needs prologue {count}; "
          f"native maximum is {_NATIVE_PROLOGUE_MAX}"
        )
      return () if count == 0 else ((decision.time % ii, target, input_index, count),)

    def encode_fu(spec):
      native_encoder = compute_encoder(spec, self.data_width)

      def encode(decisions, ii):
        encoded = native_encoder(decisions, ii, self.contexts)
        prologues = []
        for decision in decisions:
          prologues.extend(prologue(decision, "fu", ii))
        return (
          encoded.fragments, encoded.constants, tuple(prologues), encoded.sidebands,
        )

      return encode

    def encode_crossbar(field):
      def encode(decisions, ii):
        fragments = []
        prologues = []
        for decision in decisions:
          source, destination = decision.template.split("_to_")
          source_index = int(source[2:])
          destination_index = int(destination[3:])
          control_time = decision.time
          if field == "fu_xbar_outport":
            control_time -= 1
          if control_time < 0:
            raise FabricError(
              f"{decision.instance}.{decision.template} precedes native control time zero"
            )
          fragments.append((control_time % ii, {
            field: {destination_index: source_index + 1},
          }))
          target = "routing" if field == "routing_xbar_outport" else "fu_routing"
          count = control_time // ii
          if count > _NATIVE_PROLOGUE_MAX:
            raise FabricError(
              f"{decision.instance}.{decision.template} needs prologue {count}; "
              f"native maximum is {_NATIVE_PROLOGUE_MAX}"
            )
          if count:
            prologues.append((control_time % ii, target, source_index, count))
        return tuple(fragments), (), tuple(prologues), ()
      return encode

    def encode_registers(decisions, ii):
      return tuple(self._register_fragments(tuple(decisions), ii)), (), (), ()

    def add(
      instance_id,
      spec,
      tile=None,
      attrs=None,
      factory=None,
      encoder=no_config,
      io_direction=None,
    ):
      type_id = self._type_id(spec)
      entry = {"id": instance_id, "type": type_id, "attrs": attrs or {}}
      instances.append(entry)
      runtime[instance_id] = _Instance(
        type_id, spec, tile, factory, encoder, io_direction
      )

    directions = _DIRECTIONS[:self.num_directions]
    direction_index = {name: index for index, (name, _, _, _) in enumerate(directions)}
    for y in range(self.rows):
      for x in range(self.columns):
        tile = y * self.columns + x
        prefix = f"tile_{x}_{y}"
        attrs = {"x": x, "y": y, "tile": tile}
        tile_fu = fu if x == 0 or y == 0 else interior_fu
        add(
          prefix + ".fu", tile_fu, tile, attrs,
          RtlFactory("fu.flexible.FlexibleFuRTL.FlexibleFuRTL"), encode_fu(tile_fu),
        )
        add(prefix + ".routing", routing, tile, attrs, RtlFactory("noc.CrossbarRTL.CrossbarRTL"), encode_crossbar("routing_xbar_outport"))
        add(prefix + ".fu_routing", fu_routing, tile, attrs, RtlFactory("noc.CrossbarRTL.CrossbarRTL"), encode_crossbar("fu_xbar_outport"))
        add(prefix + ".registers", registers, tile, attrs, RtlFactory("mem.register_cluster.RegisterClusterRTL.RegisterClusterRTL"), encode_registers)
        for direction, _, _, _ in directions:
          # CgraRTL wires neighboring tile interfaces directly. This opaque
          # zero-delay declaration represents that wire; there is no native
          # ChannelRTL instance to construct or configure.
          add(f"{prefix}.channel_{direction}", channel, tile, attrs)
        for bank in range(self.num_fu_inputs):
          nets.extend((
            {"w": self.data_width, "pins": [f"{prefix}.routing.out{self.num_directions + bank}", f"{prefix}.registers.routing_in{bank}"]},
            {"w": self.data_width, "pins": [f"{prefix}.registers.fu_out{bank}", f"{prefix}.fu.in{bank}"]},
            {"w": self.data_width, "pins": [f"{prefix}.fu_routing.out{self.num_directions + bank}", f"{prefix}.registers.fu_in{bank}"]},
          ))
          if not self.streaming_load:
            nets.append({
              "w": self.data_width,
              "pins": [
                f"{prefix}.registers.routing_out{bank}",
                f"{prefix}.routing.in{self.num_directions + bank}",
              ],
            })
        for output in range(self.num_fu_outputs):
          nets.append({"w": self.data_width, "pins": [f"{prefix}.fu.out{output}", f"{prefix}.fu_routing.in{output}"]})
        for direction, dx, dy, opposite in directions:
          index = direction_index[direction]
          nets.append({"w": self.data_width, "pins": [f"{prefix}.channel_{direction}.out", f"{prefix}.routing.in{index}"]})
          nx, ny = x + dx, y + dy
          drivers = [f"{prefix}.routing.out{index}", f"{prefix}.fu_routing.out{index}"]
          if 0 <= nx < self.columns and 0 <= ny < self.rows:
            drivers.append(f"tile_{nx}_{ny}.channel_{opposite}.in")
          elif direction in ("north", "south", "west", "east"):
            pad_base = f"io_{direction}_{x}_{y}"
            input_id, output_id = pad_base + "_in", pad_base + "_out"
            add(input_id, input_pad, attrs={"side": direction, "x": x, "y": y}, io_direction="input")
            add(output_id, output_pad, attrs={"side": direction, "x": x, "y": y}, io_direction="output")
            nets.append({"w": self.data_width, "pins": [f"{input_id}.out", f"{prefix}.channel_{direction}.in"]})
            drivers.append(f"{output_id}.in")
            port_index = x if direction in ("north", "south") else y
            io_ports[input_id] = [f"recv_data_on_boundary_{direction}", port_index]
            io_ports[output_id] = [f"send_data_on_boundary_{direction}", port_index]
          if len(drivers) > 2:
            nets.append({"w": self.data_width, "pins": drivers})

    document = {
      "schema": FABRIC_SCHEMA,
      "meta": {
        "generator": "VectorCGRA",
        "name": "vectorcgra",
        "context_count": self.contexts,
        "data_width": self.data_width,
      },
      "types": dict(sorted(types.items())),
      "instances": sorted(instances, key=lambda item: item["id"]),
      "nets": sorted(nets, key=lambda item: tuple(item["pins"])),
      "attrs": {
        "context_count": self.contexts,
        "data_width": self.data_width,
        "registers_per_bank": self.registers_per_bank,
      },
      "transport": {"io_ports": dict(sorted(io_ports.items()))},
      "grid": {"rows": self.rows, "cols": self.columns, "topology": self.topology},
    }
    return document, runtime

  def fabric_document(self):
    return json.loads(json.dumps(self._document))

  def write_fabric(self, path: Union[str, Path]):
    path = Path(path)
    with path.open("w", encoding="utf-8") as stream:
      json.dump(self._document, stream, indent=2, sort_keys=True)
      stream.write("\n")
    return path

  def _blank_control(self):
    routing_outputs = self.num_directions + self.num_fu_inputs
    return ControlWord(
      fu_in=(0,) * self.num_fu_inputs,
      routing_xbar_outport=(0,) * routing_outputs,
      fu_xbar_outport=(0,) * routing_outputs,
      write_reg_from=(0,) * self.num_fu_inputs,
      write_reg_idx=(0,) * self.num_fu_inputs,
      read_reg_towards=(0,) * self.num_fu_inputs,
      read_reg_idx=(0,) * self.num_fu_inputs,
    )

  def _register_fragments(self, decisions, ii):
    fragments = []
    occupied = {bank: [set() for _ in range(self.registers_per_bank)] for bank in range(self.num_fu_inputs)}
    groups = {}
    for decision in sorted(decisions, key=lambda item: (item.time, item.template)):
      if decision.template.endswith("_bypass"):
        continue
      match = _HOLD.match(decision.template)
      if match is None:
        raise FabricError(f"unknown register template {decision.template}")
      source, destination, bank_text, delay_text = match.groups()
      bank, delay = int(bank_text), int(delay_text)
      if delay >= ii:
        raise FabricError(
          f"{decision.template} delay {delay} reaches II {ii}; native static register "
          "selection cannot preserve multiple in-flight values"
        )
      groups.setdefault(
        (decision.time, bank, source, destination), set()
      ).add(delay)
    # The fabric net law guarantees that decisions sharing this register input
    # and absolute write time carry one value. One native write can therefore
    # feed every requested read delay from the same allocated word.
    for (time, bank, source, destination), delays in sorted(groups.items()):
      physical_lead = 1 if source == "fu" else 0
      write_time = time - physical_lead
      if write_time < 0:
        raise FabricError("native FU result storage precedes control time zero")
      live_slots = {
        (write_time + offset) % ii
        for offset in range(max(delays) + physical_lead + 1)
      }
      register = next((index for index, used in enumerate(occupied[bank]) if used.isdisjoint(live_slots)), None)
      if register is None:
        raise FabricError(f"cannot allocate bank {bank} for a hold at time {time}")
      occupied[bank][register].update(live_slots)
      write_from = 1 if source == "routing" else 2
      read_towards = 1 if destination == "fu" else 2
      fragments.append((write_time % ii, {
        "write_reg_from": {bank: write_from}, "write_reg_idx": {bank: register},
      }))
      for delay in sorted(delays):
        fragments.append(((time + delay) % ii, {
          "read_reg_towards": {bank: read_towards}, "read_reg_idx": {bank: register},
        }))
    return fragments

  def lower_mapping(self, mapping: Union[MappingPackage, str, Path, Mapping]):
    if isinstance(mapping, (str, Path)):
      mapping = MappingPackage.read(mapping)
    elif isinstance(mapping, Mapping):
      mapping = MappingPackage.from_dict(dict(mapping))
    if not isinstance(mapping, MappingPackage):
      raise TypeError("mapping must be MappingPackage, dict, or JSON path")
    if mapping.fabric != self.fingerprint:
      raise FabricError(
        f"mapping fabric {mapping.fabric} does not match VectorCGRA design {self.fingerprint}"
      )
    if mapping.contexts != self.contexts:
      raise FabricError(
        f"mapping declares {mapping.contexts} contexts; design has {self.contexts}"
      )
    controls = {
      tile: [self._blank_control() for _ in range(mapping.ii)]
      for tile in range(self.rows * self.columns)
    }
    claims = {
      tile: [dict() for _ in range(mapping.ii)]
      for tile in range(self.rows * self.columns)
    }
    grouped = {}
    constants = []
    prologues = {}
    sidebands = {}
    for decision in mapping.decisions:
      instance = self._instances.get(decision.instance)
      if instance is None:
        raise FabricError(f"mapping decision names unknown instance {decision.instance}")
      template = next((item for item in instance.spec.templates if item.id == decision.template), None)
      if template is None:
        raise FabricError(
          f"instance {decision.instance} has no template {decision.template}"
        )
      expected_binds = {bind.name for bind in template.binds} | {
        bind for _, bind in template.immediates
      }
      if set(decision.binds) != expected_binds:
        raise FabricError(
          f"{decision.instance}.{decision.template} requires binds {sorted(expected_binds)}, got {sorted(decision.binds)}"
        )
      grouped.setdefault(decision.instance, []).append(decision)

    for instance_id, decisions in sorted(grouped.items()):
      instance = self._instances[instance_id]
      fragments, encoded_constants, encoded_prologues, encoded_sidebands = instance.encoder(
        tuple(decisions), mapping.ii
      )
      constants.extend(
        ConstantRecord(instance.tile, time, semantic, encoded)
        for time, semantic, encoded in encoded_constants
      )
      for slot, target, input_index, count in encoded_prologues:
        key = (instance.tile, slot, target, input_index)
        previous = prologues.get(key, count)
        if previous != count:
          raise FabricError(
            f"{instance_id} slot {slot}: conflicting {target} prologue counts"
          )
        prologues[key] = count
      for time, command, semantic, encoded, contextual in encoded_sidebands:
        slot = time % mapping.ii if contextual else None
        key = (instance.tile, slot, command)
        previous = sidebands.get(key)
        value = (semantic, encoded)
        if previous is not None and previous != value:
          scope = f"slot {slot}" if contextual else "tile-global state"
          raise FabricError(
            f"{instance_id} {scope}: conflicting native sideband command {command}"
          )
        sidebands[key] = value
      for slot, fields in fragments:
        for field, value in fields.items():
          entries = value.items() if isinstance(value, dict) else ((None, value),)
          for index, selected in entries:
            key = (field, index)
            previous = claims[instance.tile][slot].get(key, selected)
            if previous != selected:
              suffix = "" if index is None else f"[{index}]"
              raise FabricError(
                f"{instance_id} slot {slot}: conflicting writes to native field {field}{suffix}"
              )
            claims[instance.tile][slot][key] = selected
    for io in mapping.io:
      instance = self._instances.get(io.instance)
      if instance is None or instance.io_direction != io.direction:
        raise FabricError(f"I/O node {io.node} targets non-{io.direction} pad {io.instance}")
    for tile, slots in claims.items():
      for slot, assigned in enumerate(slots):
        fields = {}
        for (field, index), value in assigned.items():
          if index is None:
            fields[field] = value
          else:
            fields.setdefault(field, {})[index] = value
        controls[tile][slot] = controls[tile][slot].merge(fields, f"tile {tile} slot {slot}")
    active_tiles = {
      self._instances[instance_id].tile for instance_id in grouped
      if self._instances[instance_id].tile is not None
    }
    frozen_controls = {
      tile: tuple(words) for tile, words in controls.items()
      if tile in active_tiles
    }
    constant_prologues = {}
    for record in constants:
      constant_prologues.setdefault(record.tile, set()).add(record.time // mapping.ii)
    staggered = [
      tile for tile, counts in constant_prologues.items() if len(counts) > 1
    ]
    if staggered:
      raise FabricError(
        "native constant queues cannot encode staggered constant prologues on "
        f"tiles {staggered}"
      )
    return NativeProgram(
      self.fingerprint, mapping.ii, self.contexts, frozen_controls,
      tuple(sorted(
        constants,
        key=lambda item: (item.tile, item.time, item.encoded_value),
      )),
      mapping.io,
      tuple(
        PrologueRecord(tile, slot, target, input_index, count)
        for (tile, slot, target, input_index), count in sorted(
          prologues.items(), key=lambda item: item[0]
        )
      ),
      tuple(
        SidebandRecord(tile, slot, command, semantic, encoded)
        for (tile, slot, command), (semantic, encoded) in sorted(
          sidebands.items(), key=lambda item: (
            item[0][0], -1 if item[0][1] is None else item[0][1], item[0][2]
          )
        )
      ),
    )
