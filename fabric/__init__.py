"""VectorCGRA hardware/mapping boundary."""

from .design import VectorCgraDesign
from .mapping import MAPPING_SCHEMA, MappingDecision, MappingIO, MappingPackage
from .model import Allocation, ComponentSpec, DirectBind, FabricError, Resource, Template
from .program import (
  ConstantRecord, ControlWord, NativeProgram, PrologueRecord, SidebandRecord,
)

__all__ = (
  "Allocation", "ComponentSpec", "ConstantRecord", "ControlWord", "DirectBind",
  "FabricError", "MAPPING_SCHEMA", "MappingDecision", "MappingIO", "MappingPackage",
  "NativeProgram", "PrologueRecord", "Resource", "SidebandRecord", "Template",
  "VectorCgraDesign",
)
