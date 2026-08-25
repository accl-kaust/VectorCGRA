# Grail mapping boundary

`VectorCgraDesign` owns every VectorCGRA architecture fact used by RTL
construction, generic fabric declaration, and native configuration. It emits
`cgra-fabric/1`, accepts Grail's `cgra-mapping/1`, checks the structural
fingerprint and IDs, then lowers component decisions through the existing
`CtrlType` and loader-packet ABI.

Grail's package stays symbolic. Decision and I/O times are absolute; binds are
unmasked decimal strings. VectorCGRA verifies `ii <= contexts`, folds times with
its II, allocates registers, masks values to component widths, and detects
native field conflicts. It neither replicates decisions across unused contexts
nor requires II to divide context capacity.

Every decision also requires a stable `node` DFG ID. Execution decisions name
the mapped node; route and storage decisions name the logical source/value
owner being transported or retained. I/O records keep their existing `node`
field. The strict reader rejects the old decision shape without `node`; native
lowering preserves the identity boundary but does not encode it into controls.

```python
from VectorCGRA.fabric import MappingPackage, VectorCgraDesign

design = VectorCgraDesign(rows=2, columns=2, contexts=4)
design.write_fabric("build/vectorcgra.fabric.json")

mapping = MappingPackage.read("build/vectorcgra.mapping.json")
program = design.lower_mapping(mapping)
packed_words = program.packed_controls(CtrlType)
packets = program.configuration_packets(
  IntraCgraPktType, CgraPayloadType, CtrlType,
)
```

The fabric contains only the schedulable data plane: functional units,
crossbars, register storage, channels, and boundary pads. Controllers, control
memories, packet transport, the control ring, and launch policy remain native
backend mechanisms.

Each configurable component owns its RTL factory, RM/AM templates, and native
encoder. Native immediate variants keep native template IDs while declaring
the semantic operation they implement. Thus Grail can select `GT_CONST` for a
semantic `GT` with an explicit literal, while only VectorCGRA names the opcode,
masks the bind, and loads its constant queue.

Direct binds never leave their semantic source implicit. Literal-producing
templates declare `{"name": "constValue", "source": "node_literal"}`.
Configuration carried by a semantic node parameter declares `{"name":
"loopLower", "source": "node_parameter", "parameter": "loopLower"}`; loop and
streaming configuration use the same bind name and parameter key. Grail rejects
legacy string binds, unknown fields or sources, missing `node_parameter` keys,
and parameters attached to `node_literal`.
This declaration metadata does not change `cgra-mapping/1`: decision `binds`
remain name-to-unmasked-decimal-string objects.

FU execution and crossbars handshake within a control step. Logical FU results
appear at the next control decision. Directional channels declare symbolic
waits because ready/valid backpressure may hold a token. FU-result register
holds match the native token protocol. A selected hold at least as long as II
is rejected by the native packer because static control cannot alternate its
register choice across overlapping iterations.

DFGs come from the compiler's semantic boundary, never from a scheduled native
configuration. Grail's Julia `import_neura_dfg` reads Neura `ViewOpGraph` output
captured before data-movement insertion and native mapping. VectorCGRA consumes
only Grail's generic mapping.

The comparison driver searches the declared II range from 1. If the first
generic mapping cannot be represented by native static controls, it continues
upward until `lower_mapping` accepts one. It reports Grail and native-packable
IIs beside pinned same-source Neura mapper results. The Neura II is never
supplied to Grail.

```bash
python3 fabric/compare_neura.py --grail-dir ../Grail.jl
```

The checked-in Neura baseline is mapping-only. It is regenerated from the same
pinned source and Neura revisions with the real `--map-to-accelerator` pass:

```bash
fabric/measure_neura_mapper_ii.sh /path/to/neura-toolchain \
  fabric/neura_mapper_ii.tsv
```

Do not read that baseline as a VectorCGRA hardware II. Neura currently places
`MEMSET` through its default `IAdd` fallback, but VectorCGRA has no `MEMSET`
packet encoding. Its YAML translator lowers 1-D `GEP` to `ADD`; the current RTL
loader cannot deliver the stride required by the native 2-D `GEP` operations.
The current `PhiRTL` consumes only two inputs even when the mapper routes a
third. Consequently the fabric exposes only loadable `GEP`/`GEP_CONST` and
two-input `PHI` templates. The packer never invents an opcode, stride, or
three-input behavior.

Literal operands use explicit immediate inputs; source-node configuration uses
the direct-bind declarations above. Component encoders alone turn either kind
of semantic bind into native constant or sideband packets. Grail never names or
interprets those commands. `iterations` and `drain` on `NativeProgram` affect
only finite execution length; they do not change the configuration image.

`VectorAdderRTL` and `VectorMulRTL` are internal lane primitives, not tile FUs.
Their configurable combo components own their declarations and encoders.
Conformance tests compare every exposed component contract with its native
opcode and exercise a generic mapping through existing RTL simulation.
