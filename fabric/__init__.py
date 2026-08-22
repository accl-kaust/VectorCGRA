"""VectorCGRA hardware/mapping boundary."""

from .design import VectorCgraDesign
from .eir import EirDfg, EirDfgEdge, EirDfgNode, import_eir_dfg
from .mapping import MAPPING_SCHEMA, MappingDecision, MappingIO, MappingPackage
from .model import Allocation, ComponentSpec, FabricError, Resource, Template
from .program import (
  ConstantRecord, ControlWord, NativeProgram, PrologueRecord, SidebandRecord,
)

__all__ = (
  "Allocation", "ComponentSpec", "ConstantRecord", "ControlWord", "EirDfg",
  "EirDfgEdge", "EirDfgNode", "FabricError", "MAPPING_SCHEMA", "MappingDecision",
  "MappingIO", "MappingPackage", "NativeProgram", "PrologueRecord", "Resource",
  "SidebandRecord", "Template", "VectorCgraDesign", "import_eir_dfg",
)
