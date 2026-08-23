# Grail mapping boundary

`VectorCgraDesign` is the sole owner of VectorCGRA architecture facts used by
RTL construction, generic mapping, and native configuration. It emits
`cgra-fabric/1`, accepts Grail's `cgra-mapping/1`, verifies the structural
fingerprint and identifiers, and lowers component decisions through the
existing `CtrlType`/configuration-packet ABI.

FU execution and crossbars handshake within a control step. Logical FU results
become available at the next control decision. Directional channels declare
symbolic waits because ready/valid backpressure can hold a produced token until
a later consumer control; these waits need no native configuration. Routes may
also use declared FU-result register holds, matching the native token protocol.
Routing inputs remain combinational bypasses: native stored routing-input writes
require the whole tile to execute `NAH`, a coupling not advertised as an
independent route.

Grail's package remains symbolic. Decision and I/O `time` values are absolute,
zero-based logical cycles; binds are unmasked decimal strings. VectorCGRA
requires `ii <= contexts`, folds decisions with `time % ii`, allocates register
entries, masks semantic binds to its data width, and detects native field
conflicts. It does not require context divisibility and does not replicate an
II across unused physical contexts. Absolute start times become native FU and
crossbar prologue counts. The packer rejects a selected hold at least as long
as the mapped II: that would require iteration-varying register selection that
the native static control word cannot encode.

```python
from VectorCGRA.fabric import MappingPackage, VectorCgraDesign, import_eir_dfg

design = VectorCgraDesign(rows=2, columns=2, contexts=4)
design.write_fabric("build/vectorcgra.fabric.json")

dfg = import_eir_dfg("validation/test/fir_acceptance_test.yaml", native_ii=4)
dfg.write("build/fir.dfg.json")

mapping = MappingPackage.read("build/vectorcgra.mapping.json")
program = design.lower_mapping(mapping)
packed_words = program.packed_controls(CtrlType)
packets = program.configuration_packets(IntraCgraPktType, CgraPayloadType, CtrlType)
execution = program.execution_packets(
    IntraCgraPktType, CgraPayloadType, CtrlType,
    iterations=8, drain=True,
)
```

`iterations` derives the finite execution length from the mapped absolute
schedule and II; it does not change the configuration image. `drain=True`
adds one schedule span for predicate-terminated pipelines, while the default
executes exactly the requested unguarded iterations.

Native RTL requires at least two contexts, FU inputs, FU outputs, and registers
per bank because those dimensions directly define selector/address bit widths.

`import_eir_dfg` recovers the logical graph from VectorCGRA's scheduled EIR:
register and directional-port dependencies, immediate operands, native opcode
aliases, and loop-carried distances. It writes producer-neutral `cgra-dfg/1`;
the native II used to identify wrapped dependencies is not serialized into the
logical graph.

The cross-repository gate imports the repository's 4x4 FIR EIR, lets Grail
search II=1 through the declared context capacity, lowers the exact emitted
mapping, and runs the resulting packets in the complete native `CgraRTL`. The
repository's existing hand-authored FIR II=4 RTL test is the native baseline.
Both must return 2215. The gate reports II, finite control horizon, loader
packet count, whole-harness cycles, and cycles between the first accepted
`CMD_LAUNCH` and accepted `CMD_COMPLETE` separately. Whole-harness cycles are
not a kernel-latency comparison because they include preload and configuration
traffic, and the two placements may configure different numbers of tiles.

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
