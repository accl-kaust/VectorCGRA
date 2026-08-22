# Grail mapping boundary

`VectorCgraDesign` is the sole owner of VectorCGRA architecture facts used by
RTL construction, generic mapping, and native configuration. It emits
`cgra-fabric/1`, accepts Grail's `cgra-mapping/1`, verifies the structural
fingerprint and identifiers, and lowers component decisions through the
existing `CtrlType`/configuration-packet ABI.

Grail's package remains symbolic. Decision and I/O `time` values are absolute,
zero-based logical cycles; binds are unmasked decimal strings. VectorCGRA
requires `ii <= contexts`, folds decisions with `time % ii`, allocates register
entries, masks semantic binds to its data width, and detects native field
conflicts. It does not require context divisibility and does not replicate an
II across unused physical contexts. Absolute start times become native FU and
crossbar prologue counts. Register holds longer than one II are rejected because
the static register selection cannot preserve multiple in-flight values.

```python
from VectorCGRA.fabric import MappingPackage, VectorCgraDesign

design = VectorCgraDesign(rows=2, columns=2, contexts=4)
design.write_fabric("build/vectorcgra.fabric.json")

mapping = MappingPackage.read("build/vectorcgra.mapping.json")
program = design.lower_mapping(mapping)
packed_words = program.packed_controls(CtrlType)
packets = program.configuration_packets(IntraCgraPktType, CgraPayloadType, CtrlType)
execution = program.execution_packets(
    IntraCgraPktType, CgraPayloadType, CtrlType, iterations=1
)
```

Native RTL requires at least two contexts, FU inputs, FU outputs, and registers
per bank because those dimensions directly define selector/address bit widths.

The cross-repository gate maps real `ADD` and `GEP_2D` workloads, lowers the
exact emitted JSON, and loads a two-`ADD`, II=2 mapping into the complete native
`CgraRTL`. It compares that run with a hand-authored native II=2 control image;
both produce 12 and 24, and their steady-state II delta is zero. The compact
native image takes two control steps. Grail's absolute schedule spans eleven
steps because it includes routing/register pipeline warm-up before the same
II=2 steady state.

```bash
python3 fabric/integration_e2e.py --grail-dir ../Grail.jl
```

The fabric includes only the schedulable data plane: functional units,
crossbars, register storage, channels, and boundary pads. Controllers, control
memories, the control ring, packet transport, and launch policy remain native
backend mechanisms. Every tile-configurable FU operation is declared. Literal
DFG operands provide opaque immediate binds for constants, 2-D GEP stride,
streaming-load bounds/stride, and loop-counter bounds/step; the owning component
alone converts those semantic integers into native constants or sideband command
packets. Grail neither names nor interprets those commands.

`VectorAdderRTL` and `VectorMulRTL` are raw-bit lane primitives, not independent
tile FUs: their constructors require a lane width before `CtrlPktType`, and their
carry/combine interfaces are wired only inside `VectorAdderComboRTL` and
`VectorMulComboRTL`. The configurable composites own their fabric declarations,
RTL factories, and encoders. Conformance tests enforce that ownership boundary,
compare every configurable declaration to its native opcode, and exercise a
generic mapping through the existing Adder RTL simulator.
