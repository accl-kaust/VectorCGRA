"""Emit a VectorCGRA fabric or lower a Grail mapping."""

import argparse
import json

from .design import VectorCgraDesign


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--rows", type=int, default=2)
  parser.add_argument("--columns", type=int, default=2)
  parser.add_argument("--contexts", type=int, default=4)
  parser.add_argument("--data-width", type=int, default=32)
  parser.add_argument("--registers-per-bank", type=int, default=8)
  parser.add_argument("--topology", choices=("Mesh", "KingMesh"), default="Mesh")
  parser.add_argument("--fabric", required=True, help="output cgra-fabric/1 JSON")
  parser.add_argument("--mapping", help="optional cgra-mapping/1 input to verify/lower")
  args = parser.parse_args()
  design = VectorCgraDesign(
    rows=args.rows,
    columns=args.columns,
    contexts=args.contexts,
    data_width=args.data_width,
    topology=args.topology,
    registers_per_bank=args.registers_per_bank,
  )
  design.write_fabric(args.fabric)
  if args.mapping:
    program = design.lower_mapping(args.mapping)
    print(json.dumps({
      "fabric": program.fabric,
      "ii": program.ii,
      "active_contexts": len(next(iter(program.controls.values()), ())),
      "context_capacity": program.context_capacity,
      "constant_records": len(program.constants),
    }, sort_keys=True))


if __name__ == "__main__":
  main()
