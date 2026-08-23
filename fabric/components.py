"""Component-local RM/AM declarations and VectorCGRA native encoders."""

import importlib
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Tuple

from .mapping import MappingDecision
from .model import Allocation, ComponentSpec, FabricError, Resource, Template, pins


# The values are VectorCGRA's native ``lib.opt_type`` ABI. Keeping names and
# native encodings together makes this the only software-side opcode owner.
OPCODES = {
  "NAH": 1, "PAS": 31, "CONST": 80, "ADD": 2, "ADD_CONST": 25, "INC": 3,
  "SUB": 4, "SUB_CONST": 36, "LLS": 5, "LRS": 6, "MUL": 7, "DIV": 26,
  "DIV_CONST": 65, "REM": 44, "OR": 8, "XOR": 9, "AND": 10, "BIT_NOT": 43,
  "NOT": 11, "LD": 12, "STR": 13, "EQ": 14, "EQ_CONST": 33, "NE": 45,
  "NE_CONST": 46, "RET": 35, "RET_VOID": 64, "GRT_PRED": 16,
  "GRT_ALWAYS": 34, "GRT_ONCE": 47, "PHI": 17, "PHI_START": 84,
  "PHI_CONST": 32, "SEL": 27, "LD_CONST": 28, "STR_CONST": 58,
  "MUL_ADD": 18, "MUL_CONST": 29, "MUL_CONST_ADD": 30, "MUL_SUB": 19,
  "MUL_LLS": 20, "MUL_LRS": 21, "MUL_ADD_LLS": 22, "MUL_SUB_LLS": 23,
  "MUL_SUB_LRS": 24, "ADD_CONST_LD": 81, "INC_NE_CONST_NOT_GRT": 82,
  "FADD": 37, "FSUB": 38, "FADD_CONST": 39, "FINC": 40, "FMUL": 41,
  "FMUL_CONST": 42, "VEC_INC": 50, "VEC_ADD": 51, "VEC_ADD_CONST": 52,
  "VEC_SUB": 53, "VEC_SUB_CONST": 54, "VEC_MUL": 55,
  "VEC_INC_COMBINED": 70, "VEC_ADD_COMBINED": 71,
  "VEC_ADD_CONST_COMBINED": 72, "VEC_SUB_COMBINED": 73,
  "VEC_SUB_CONST_COMBINED": 74, "VEC_MUL_COMBINED": 75,
  "VEC_REDUCE_ADD": 56, "VEC_REDUCE_MUL": 57, "VEC_REDUCE_ADD_BASE": 68,
  "VEC_REDUCE_MUL_BASE": 69, "VEC_REDUCE_ADD_GLOBAL": 76,
  "VEC_REDUCE_MUL_GLOBAL": 77, "VEC_REDUCE_ADD_BASE_GLOBAL": 78,
  "VEC_REDUCE_MUL_BASE_GLOBAL": 79, "LT": 60, "GTE": 61, "GT": 62,
  "LTE": 63, "DIV_INCLUSIVE_START": 48, "DIV_INCLUSIVE_END": 49,
  "REM_INCLUSIVE_START": 59, "REM_INCLUSIVE_END": 15, "LOOP_CONTROL": 83,
  "STREAM_LD": 88, "LOOP_COUNT": 85, "LOOP_DELIVERY": 86,
  "EXTRACT_PREDICATE": 87, "GEP": 88, "GEP_CONST": 89, "GEP_2D": 90,
  "GEP_2D_CONST": 91, "GRT_ONCE_CONST": 92, "GTE_CONST": 93,
  "LT_CONST": 94, "GT_CONST": 95, "REM_CONST": 96, "AND_CONST": 97,
  "OR_CONST": 98, "LLS_CONST": 99,
}

# Native controller command ABI used by component-owned sideband encoders.
COMMANDS = {
  "STREAM_START": 23,
  "STREAM_STRIDE": 24,
  "STREAM_END": 25,
  "LOOP_LOWER": 28,
  "LOOP_UPPER": 29,
  "LOOP_STEP": 30,
  "GEP_STRIDE": 43,
}


COMPONENT_OPERATIONS = {
  "fu.double.PrlMulAdderRTL.PrlMulAdderRTL": ("MUL_ADD", "MUL_SUB"),
  "fu.double.SeqMulAdderRTL.SeqMulAdderRTL": ("MUL_ADD", "MUL_CONST", "MUL_CONST_ADD", "MUL_SUB"),
  "fu.double.SeqMulShifterRTL.SeqMulShifterRTL": ("MUL_LLS", "MUL_LRS"),
  "fu.float.FpAddRTL.FpAddRTL": ("FADD", "FADD_CONST", "FINC", "FSUB"),
  "fu.float.FpMulRTL.FpMulRTL": ("FMUL", "FMUL_CONST"),
  "fu.fused_alu_fixedp.AluGenMacRTL.AluGenMacRTL": ("ADD", "GT", "GTE", "LT", "LTE", "MUL", "MUL_ADD", "SUB"),
  "fu.quadra.FourIncCmpNotGrantRTL.FourIncCmpNotGrantRTL": ("INC_NE_CONST_NOT_GRT",),
  "fu.single.AdderRTL.AdderRTL": ("ADD", "ADD_CONST", "INC", "PAS", "SUB", "SUB_CONST"),
  "fu.single.CompRTL.CompRTL": ("EQ", "EQ_CONST", "GTE_CONST", "GT_CONST", "LT", "LT_CONST", "NE", "NE_CONST"),
  "fu.single.ConstRTL.ConstRTL": ("CONST",),
  "fu.single.DivRTL.DivRTL": ("DIV", "DIV_CONST"),
  "fu.single.ExclusiveDivRTL.ExclusiveDivRTL": ("DIV", "REM"),
  "fu.single.ExtractPredicateRTL.ExtractPredicateRTL": ("EXTRACT_PREDICATE",),
  "fu.single.GepRTL.GepRTL": ("GEP", "GEP_2D", "GEP_2D_CONST", "GEP_3", "GEP_CONST"),
  "fu.single.GrantRTL.GrantRTL": ("GRT_ALWAYS", "GRT_ONCE", "GRT_PRED"),
  "fu.single.InclusiveDivRTL.InclusiveDivRTL": ("DIV_INCLUSIVE_END", "DIV_INCLUSIVE_START", "REM_INCLUSIVE_END", "REM_INCLUSIVE_START"),
  "fu.single.LogicRTL.LogicRTL": ("AND", "BIT_NOT", "NOT", "OR", "XOR"),
  "fu.single.LoopControlRTL.LoopControlRTL": ("LOOP_CONTROL",),
  "fu.single.LoopCounterRTL.LoopCounterRTL": ("LOOP_COUNT", "LOOP_DELIVERY"),
  "fu.single.MemUnitRTL.MemUnitRTL": ("ADD_CONST_LD", "LD", "LD_CONST", "STR", "STR_CONST"),
  "fu.single.MulRTL.MulRTL": ("MUL", "MUL_CONST"),
  "fu.single.NahRTL.NahRTL": ("NAH",),
  "fu.single.PhiRTL.PhiRTL": ("PHI", "PHI_3", "PHI_CONST", "PHI_START"),
  "fu.single.RetRTL.RetRTL": ("RET", "RET_VOID"),
  "fu.single.SelRTL.SelRTL": ("SEL",),
  "fu.single.ShifterRTL.ShifterRTL": ("LLS", "LRS"),
  "fu.single.StreamingMemUnitRTL.StreamingMemUnitRTL": ("STREAM_LD",),
  "fu.triple.ThreeMulAdderShifterRTL.ThreeMulAdderShifterRTL": ("MUL_ADD_LLS", "MUL_SUB_LLS", "MUL_SUB_LRS"),
  "fu.vector.VectorAdderComboRTL.VectorAdderComboRTL": ("VEC_ADD", "VEC_ADD_COMBINED", "VEC_ADD_CONST", "VEC_ADD_CONST_COMBINED", "VEC_SUB", "VEC_SUB_COMBINED", "VEC_SUB_CONST", "VEC_SUB_CONST_COMBINED"),
  "fu.vector.VectorAllReduceRTL.VectorAllReduceRTL": ("VEC_REDUCE_ADD", "VEC_REDUCE_ADD_BASE", "VEC_REDUCE_ADD_BASE_GLOBAL", "VEC_REDUCE_ADD_GLOBAL", "VEC_REDUCE_MUL", "VEC_REDUCE_MUL_BASE", "VEC_REDUCE_MUL_BASE_GLOBAL", "VEC_REDUCE_MUL_GLOBAL"),
  "fu.vector.VectorMulComboRTL.VectorMulComboRTL": ("VEC_MUL", "VEC_MUL_COMBINED"),
}


DEFAULT_FU_COMPONENTS = (
  "fu.single.AdderRTL.AdderRTL",
  "fu.single.CompRTL.CompRTL",
  "fu.single.ConstRTL.ConstRTL",
  "fu.single.ExclusiveDivRTL.ExclusiveDivRTL",
  "fu.float.FpAddRTL.FpAddRTL",
  "fu.float.FpMulRTL.FpMulRTL",
  "fu.single.GepRTL.GepRTL",
  "fu.single.GrantRTL.GrantRTL",
  "fu.single.LogicRTL.LogicRTL",
  "fu.single.LoopControlRTL.LoopControlRTL",
  "fu.single.MemUnitRTL.MemUnitRTL",
  "fu.single.MulRTL.MulRTL",
  "fu.single.PhiRTL.PhiRTL",
  "fu.single.RetRTL.RetRTL",
  "fu.single.SelRTL.SelRTL",
  "fu.single.ShifterRTL.ShifterRTL",
)


# These raw-bit lane primitives are not valid ``FlexibleFuRTL.FuList`` entries:
# their first constructor argument is a lane bit width, and their carry/combine
# ports are wired only by the owning configurable composite.
INTERNAL_COMPONENT_OWNERS = {
  "fu.vector.VectorAdderRTL.VectorAdderRTL":
    "fu.vector.VectorAdderComboRTL.VectorAdderComboRTL",
  "fu.vector.VectorMulRTL.VectorMulRTL":
    "fu.vector.VectorMulComboRTL.VectorMulComboRTL",
}


ZERO_INPUT = {"CONST", "LD_CONST", "LOOP_COUNT", "LOOP_DELIVERY", "NAH", "STREAM_LD"}
ONE_INPUT = {
  "ADD_CONST", "ADD_CONST_LD", "AND_CONST", "BIT_NOT", "DIV_CONST",
  "EQ_CONST", "EXTRACT_PREDICATE", "FADD_CONST", "FINC", "FMUL_CONST", "GEP_CONST",
  "GRT_ALWAYS", "GRT_ONCE", "GTE_CONST", "GT_CONST",
  "INC", "LD", "LLS_CONST", "LT_CONST", "MUL_CONST", "NE_CONST", "NOT", "OR_CONST", "PAS",
  "PHI_CONST", "REM_CONST", "RET", "RET_VOID", "STR_CONST", "SUB_CONST",
  "VEC_ADD_CONST", "VEC_ADD_CONST_COMBINED", "VEC_INC", "VEC_INC_COMBINED",
  "VEC_SUB_CONST", "VEC_SUB_CONST_COMBINED",
}
THREE_INPUT = {"GEP_2D", "GEP_3", "MUL_ADD", "MUL_SUB", "PHI_3", "SEL"}
FOUR_INPUT = {"LOOP_CONTROL", "MUL_ADD_LLS", "MUL_SUB_LLS", "MUL_SUB_LRS"}
NO_OUTPUT = {"NAH", "RET", "RET_VOID", "STR", "STR_CONST"}
COMMUTATIVE = {"ADD", "AND", "EQ", "MUL", "NE", "OR", "XOR", "FADD", "FMUL"}

ZERO_INPUT.add("GRT_ONCE_CONST")


# Native immediate opcodes implement the same source operation with one literal
# operand. Grail sees the semantic name and explicit CONST; the declared
# immediate capability lets it bind that literal without naming the native
# opcode family.
SEMANTIC_OPERATION = {
  "ADD_CONST": "ADD",
  "AND_CONST": "AND",
  "DIV_CONST": "DIV",
  "EQ_CONST": "EQ",
  "FADD_CONST": "FADD",
  "FMUL_CONST": "FMUL",
  "GEP_CONST": "GEP",
  "GEP_3": "GEP",
  "GRT_ONCE_CONST": "GRT_ONCE",
  "GTE_CONST": "GTE",
  "GT_CONST": "GT",
  "LD_CONST": "LD",
  "LLS_CONST": "LLS",
  "LT_CONST": "LT",
  "MUL_CONST": "MUL",
  "NE_CONST": "NE",
  "OR_CONST": "OR",
  "PHI_CONST": "PHI",
  "PHI_3": "PHI",
  "REM_CONST": "REM",
  "STR_CONST": "STR",
  "SUB_CONST": "SUB",
}


# Template variants may reuse an existing native operation while exposing a
# different semantic arity to Grail. Only this component boundary names the
# reused VectorCGRA opcode.
NATIVE_OPERATION = {
  "GEP_3": "GEP_2D",
  "PHI_3": "PHI",
}


# Composite RTL can assign a different external interface to a native opcode.
# These overrides are architecture declarations, not mapper-side inference.
COMPONENT_SIGNATURES = {
  "fu.double.PrlMulAdderRTL.PrlMulAdderRTL": {
    "MUL_ADD": (4, 2), "MUL_SUB": (4, 2),
  },
  "fu.double.SeqMulAdderRTL.SeqMulAdderRTL": {
    "MUL_ADD": (3, 1), "MUL_CONST": (1, 1),
    "MUL_CONST_ADD": (2, 1), "MUL_SUB": (3, 1),
  },
  "fu.double.SeqMulShifterRTL.SeqMulShifterRTL": {
    "MUL_LLS": (3, 1), "MUL_LRS": (3, 1),
  },
  "fu.fused_alu_fixedp.AluGenMacRTL.AluGenMacRTL": {
    operation: (3, 1)
    for operation in COMPONENT_OPERATIONS["fu.fused_alu_fixedp.AluGenMacRTL.AluGenMacRTL"]
  },
  "fu.quadra.FourIncCmpNotGrantRTL.FourIncCmpNotGrantRTL": {
    "INC_NE_CONST_NOT_GRT": (4, 2),
  },
  "fu.single.LoopControlRTL.LoopControlRTL": {"LOOP_CONTROL": (4, 2)},
  "fu.triple.ThreeMulAdderShifterRTL.ThreeMulAdderShifterRTL": {
    "MUL_ADD_LLS": (4, 1), "MUL_SUB_LLS": (4, 1), "MUL_SUB_LRS": (4, 1),
  },
  "fu.vector.VectorAllReduceRTL.VectorAllReduceRTL": {
    "VEC_REDUCE_ADD": (1, 1), "VEC_REDUCE_MUL": (1, 1),
    "VEC_REDUCE_ADD_BASE": (2, 1), "VEC_REDUCE_MUL_BASE": (2, 1),
    "VEC_REDUCE_ADD_GLOBAL": (1, 1), "VEC_REDUCE_MUL_GLOBAL": (1, 1),
    "VEC_REDUCE_ADD_BASE_GLOBAL": (2, 1),
    "VEC_REDUCE_MUL_BASE_GLOBAL": (2, 1),
  },
}


COMPONENT_PIN_INDICES = {
  "fu.double.SeqMulAdderRTL.SeqMulAdderRTL": {
    "MUL_CONST_ADD": (0, 2),
  },
}


@dataclass(frozen=True)
class RtlFactory:
  path: str

  def resolve(self):
    module, name = self.path.rsplit(".", 1)
    try:
      imported = importlib.import_module(f"..{module}", __package__)
    except (ImportError, TypeError, ValueError):
      imported = importlib.import_module(module)
    return getattr(imported, name)


@dataclass(frozen=True)
class ComponentContract:
  rtl_factory: RtlFactory
  spec: ComponentSpec
  encode: Callable[[Tuple[MappingDecision, ...], int, int], "ComponentEncoding"]


@dataclass(frozen=True)
class ComponentEncoding:
  fragments: Tuple[Tuple[int, Mapping[str, object]], ...]
  constants: Tuple[Tuple[int, int, int], ...] = ()
  sidebands: Tuple[Tuple[int, int, int, int, bool], ...] = ()


def _native_bindings(operation):
  if operation == "CONST":
    return ("constValue",), ()
  if operation == "GEP_3":
    return (), (("imm_stride", "stride"),)
  if operation == "GEP_2D":
    return (), (("imm_stride", "stride"),)
  if operation == "GEP_2D_CONST":
    return (), (
      ("imm_constValue", "constValue"),
      ("imm_stride", "stride"),
    )
  if operation == "LOOP_COUNT":
    names = ("loopLower", "loopUpper", "loopStep")
  elif operation == "STREAM_LD":
    names = ("streamStart", "streamStride", "streamEnd")
  elif "CONST" in operation:
    names = ("constValue",)
  else:
    names = ()
  return (), tuple((f"imm_{name}", name) for name in names)


def _operation_template(operation, data_width, signature=None, input_indices=None, latency=1):
  if signature is None:
    input_count = (
      0 if operation in ZERO_INPUT else
      1 if operation in ONE_INPUT else
      3 if operation in THREE_INPUT else
      4 if operation in FOUR_INPUT else 2
    )
    output_count = 0 if operation in NO_OUTPUT else 1
  else:
    input_count, output_count = signature
  if input_indices is None:
    input_indices = tuple(range(input_count))
  if len(input_indices) != input_count:
    raise FabricError(f"{operation}: input pin declaration does not match its signature")
  binds, immediates = _native_bindings(operation)
  inputs = tuple((f"in{index}", 0) for index in input_indices)
  inputs += tuple((pin, 0) for pin, _ in immediates)
  outputs = tuple((f"out{index}", latency) for index in range(output_count))
  allocations = [Allocation("issue", at=0)]
  allocations += [Allocation(pin, at=dt) for pin, dt in inputs + outputs]
  symmetric = (("in0", "in1"),) if operation in COMMUTATIVE else ()
  return Template(
    operation, "exec", SEMANTIC_OPERATION.get(operation, operation),
    inputs, outputs, tuple(allocations), symmetric,
    binds, immediates,
  )


def compute_spec(components: Iterable[str], data_width: int, num_inputs: int, num_outputs: int):
  templates = {}
  native_operations = {}
  for component in components:
    if component not in COMPONENT_OPERATIONS:
      raise FabricError(f"no VectorCGRA component contract for {component}")
    overrides = COMPONENT_SIGNATURES.get(component, {})
    pin_indices = COMPONENT_PIN_INDICES.get(component, {})
    for operation in COMPONENT_OPERATIONS[component]:
      native_operation = NATIVE_OPERATION.get(operation, operation)
      encoded = OPCODES[native_operation]
      previous_operation = native_operations.get(encoded)
      if previous_operation is not None and previous_operation != native_operation:
        raise FabricError(
          f"native opcode {encoded} collides for {previous_operation} and {native_operation}"
        )
      native_operations[encoded] = native_operation
      template = _operation_template(
        operation, data_width, overrides.get(operation), pin_indices.get(operation)
      )
      previous = templates.get(operation)
      if previous is not None:
        raise FabricError(f"ambiguous {operation} declaration across FU components")
      templates[operation] = template
  resources = pins("in", num_inputs, data_width) + pins("out", num_outputs, data_width)
  immediate_pins = sorted({
    pin for template in templates.values() for pin, _ in template.immediates
  })
  resources += tuple(Resource(pin, "pin", width=data_width) for pin in immediate_pins)
  resources += (Resource("issue", "internal", capacity=1),)
  for template in templates.values():
    runtime_inputs = [pin for pin, _ in template.inputs if pin.startswith("in")]
    if len(runtime_inputs) > num_inputs or len(template.outputs) > num_outputs:
      raise FabricError(
        f"{template.id} needs {len(runtime_inputs)} inputs/{len(template.outputs)} outputs, "
        f"but the FU exposes {num_inputs}/{num_outputs}"
      )
  return ComponentSpec(
    "FlexibleFuRTL", resources, tuple(templates[key] for key in sorted(templates)),
    {"rtl_components": list(components)},
  )


_SIDEBAND_BINDS = {
  "GEP_3": (("stride", "GEP_STRIDE", False),),
  "GEP_2D": (("stride", "GEP_STRIDE", False),),
  "GEP_2D_CONST": (("stride", "GEP_STRIDE", False),),
  "LOOP_COUNT": (
    ("loopLower", "LOOP_LOWER", True),
    ("loopUpper", "LOOP_UPPER", True),
    ("loopStep", "LOOP_STEP", True),
  ),
  "STREAM_LD": (
    ("streamStart", "STREAM_START", False),
    ("streamStride", "STREAM_STRIDE", False),
    ("streamEnd", "STREAM_END", False),
  ),
}


def compute_encoder(spec: ComponentSpec, data_width: int):
  """Build the native encoder paired with a concrete FU declaration."""
  templates = {template.id: template for template in spec.templates}
  native_mask = (1 << data_width) - 1

  def encode(decisions, ii, contexts):
    fragments = []
    constants = []
    sidebands = []
    used_slots = set()
    for decision in decisions:
      template = templates.get(decision.template)
      if template is None:
        raise FabricError(f"{spec.name} has no template {decision.template}")
      expected_binds = set(template.binds) | {bind for _, bind in template.immediates}
      if set(decision.binds) != expected_binds:
        raise FabricError(
          f"{spec.name}.{decision.template} requires binds {sorted(expected_binds)}"
        )
      slot = decision.time % ii
      if slot in used_slots:
        raise FabricError(f"{spec.name} has multiple execution decisions in slot {slot}")
      used_slots.add(slot)
      immediate_pins = {pin for pin, _ in template.immediates}
      runtime_pins = [pin for pin, _ in template.inputs if pin not in immediate_pins]
      fragments.append((slot, {
        "operation": OPCODES[NATIVE_OPERATION.get(decision.template, decision.template)],
        "fu_in": {
          operand: int(pin[2:]) + 1
          for operand, pin in enumerate(runtime_pins)
        },
      }))
      if "constValue" in decision.binds:
        semantic = decision.binds["constValue"]
        constants.append((decision.time, semantic, semantic & native_mask))
      for bind, command, contextual in _SIDEBAND_BINDS.get(decision.template, ()):
        semantic = decision.binds[bind]
        sidebands.append((
          decision.time, COMMANDS[command], semantic, semantic & native_mask, contextual,
        ))
    return ComponentEncoding(tuple(fragments), tuple(constants), tuple(sidebands))

  return encode


def compute_contract(component: str, data_width=32, num_inputs=4, num_outputs=2):
  """One RTL class, its declaration, and its native encoder as one contract."""
  spec = compute_spec((component,), data_width, num_inputs, num_outputs)

  return ComponentContract(RtlFactory(component), spec, compute_encoder(spec, data_width))


def crossbar_spec(name, num_inputs, num_outputs, data_width):
  resources = pins("in", num_inputs, data_width) + pins("out", num_outputs, data_width)
  resources += tuple(Resource(f"select{output}", "internal", capacity=1) for output in range(num_outputs))
  templates = []
  for source in range(num_inputs):
    for destination in range(num_outputs):
      templates.append(Template(
        f"in{source}_to_out{destination}", "route", "ROUTE",
        ((f"in{source}", 0),), ((f"out{destination}", 0),),
        (
          Allocation(f"in{source}", at=0), Allocation(f"out{destination}", at=0),
          Allocation(f"select{destination}", at=0),
        ), hop_weight=1,
      ))
  return ComponentSpec(name, resources, tuple(templates))


def channel_spec(data_width, contexts):
  resources = (
    Resource("in", "pin", width=data_width),
    Resource("out", "pin", width=data_width),
    Resource("slot", "internal", capacity=1),
  )
  templates = [Template(
    "wire", "route", "ROUTE", (("in", 0),), (("out", 0),),
    (Allocation("in", at=0), Allocation("slot", at=0), Allocation("out", at=0)),
    hop_weight=0,
  )]
  for delay in range(1, contexts + 1):
    templates.append(Template(
      f"wait{delay}", "route", "ROUTE", (("in", 0),), (("out", delay),),
      (
        Allocation("in", at=0),
        Allocation("slot", span=(0, delay - 1)),
        Allocation("out", at=delay),
      ),
      hop_weight=0,
    ))
  return ComponentSpec(
    "ChannelRTL", resources, tuple(templates),
  )


def register_spec(num_banks, num_registers, contexts, data_width):
  resources = ()
  templates = []
  for bank in range(num_banks):
    resources += (
      Resource(f"routing_in{bank}", "pin", width=data_width),
      Resource(f"fu_in{bank}", "pin", width=data_width),
      Resource(f"fu_out{bank}", "pin", width=data_width),
      Resource(f"routing_out{bank}", "pin", width=data_width),
      Resource(f"bank{bank}_words", "internal", capacity=num_registers),
      Resource(f"bank{bank}_write", "internal", capacity=1),
      Resource(f"bank{bank}_read", "internal", capacity=1),
    )
    templates.append(Template(
      f"routing_to_fu_bank{bank}_bypass", "route", "ROUTE",
      ((f"routing_in{bank}", 0),), ((f"fu_out{bank}", 0),),
      (Allocation(f"routing_in{bank}", at=0), Allocation(f"fu_out{bank}", at=0)),
      hop_weight=1,
    ))
    templates.append(Template(
      f"fu_to_routing_bank{bank}_hold0", "route", "ROUTE",
      ((f"fu_in{bank}", 0),), ((f"routing_out{bank}", 0),),
      (
        Allocation(f"fu_in{bank}", at=0),
        Allocation(f"bank{bank}_words", at=0),
        Allocation(f"bank{bank}_write", at=0),
        Allocation(f"bank{bank}_read", at=0),
        Allocation(f"routing_out{bank}", at=0),
      ), hop_weight=1,
    ))
    # A stored routing-crossbar input is accepted only while the tile runs
    # NAH, a cross-component restriction the generic fabric cannot express.
    # Keep that path as a combinational bypass; all declared storage captures
    # FU results, which is independently schedulable in any producer control.
    for delay in range(1, contexts):
      templates.append(Template(
        f"fu_to_routing_bank{bank}_hold{delay}", "route", "ROUTE",
        ((f"fu_in{bank}", 0),), ((f"routing_out{bank}", delay),),
        (
          Allocation(f"fu_in{bank}", at=0),
          Allocation(f"bank{bank}_words", span=(0, delay - 1)),
          Allocation(f"bank{bank}_write", at=0),
          Allocation(f"bank{bank}_read", at=delay),
          Allocation(f"routing_out{bank}", at=delay),
        ), hop_weight=1,
      ))
  return ComponentSpec("RegisterClusterRTL", resources, tuple(templates), {"registers_per_bank": num_registers})


def pad_spec(direction, data_width):
  if direction == "input":
    return ComponentSpec("InputPad", (Resource("out", "pin", width=data_width),), (Template("input", "exec", "INPUT", outputs=(("out", 0),), allocations=(Allocation("out", at=0),)),))
  return ComponentSpec("OutputPad", (Resource("in", "pin", width=data_width),), (Template("output", "exec", "OUTPUT", inputs=(("in", 0),), allocations=(Allocation("in", at=0),)),))


def assert_component_conformance():
  missing_opcodes = sorted({
    NATIVE_OPERATION.get(operation, operation)
    for operations in COMPONENT_OPERATIONS.values() for operation in operations
    if NATIVE_OPERATION.get(operation, operation) not in OPCODES
  })
  if missing_opcodes:
    raise FabricError(f"component operations lack native encodings: {missing_opcodes}")
  for path, operations in COMPONENT_OPERATIONS.items():
    contract = compute_contract(path)
    spec = contract.spec
    if {template.id for template in spec.templates} != set(operations):
      raise FabricError(f"component contract drift for {path}")
  for component, owner in INTERNAL_COMPONENT_OWNERS.items():
    if owner not in COMPONENT_OPERATIONS:
      raise FabricError(f"internal component {component} lacks configurable owner {owner}")
  return True
