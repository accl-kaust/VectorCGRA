"""Map source Neura DFGs and compare Grail with Neura's mapper II."""

import argparse
import hashlib
import importlib.util
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LLVM_REVISION = "6146a88f60492b520a36f8f8f3231e15f3cc6082"
NEURA_REVISION = "079506556fd15e055342e7cd7f6e179867cfa62b"
CGRABENCH_REVISION = "6729aaf225d0320e4e0d3b419e20483069a5a69b"


def _load_neura_iis(path):
  metadata = {}
  values = {}
  header_seen = False
  for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    line = raw.strip()
    if not line:
      continue
    if line.startswith("# "):
      key, separator, value = line[2:].partition("=")
      if not separator or key in metadata:
        raise ValueError(f"{path}:{number}: invalid baseline metadata")
      metadata[key] = value
      continue
    if not header_seen:
      if line != "kernel\tneura_mapper_ii":
        raise ValueError(f"{path}:{number}: invalid baseline header")
      header_seen = True
      continue
    fields = line.split("\t")
    if len(fields) != 2 or fields[0] in values:
      raise ValueError(f"{path}:{number}: invalid baseline record")
    try:
      ii = int(fields[1], 10)
    except ValueError as error:
      raise ValueError(f"{path}:{number}: Neura mapper II must be an integer") from error
    if ii < 1:
      raise ValueError(f"{path}:{number}: Neura mapper II must be positive")
    values[fields[0]] = ii
  if metadata != {
    "schema": "vectorcgra-neura-mapper-ii/1",
    "llvm_project": LLVM_REVISION,
    "neura": NEURA_REVISION,
    "cgra_bench": CGRABENCH_REVISION,
  }:
    raise ValueError("Neura mapper baseline does not match the pinned revisions")
  if not header_seen or not values:
    raise ValueError("Neura mapper baseline contains no results")
  return values


def _validate_corpus(dfg_dir, selected):
  manifest = dfg_dir / "manifest.toml"
  if not manifest.is_file():
    raise ValueError("missing Neura corpus manifest: " + str(manifest))
  text = manifest.read_text(encoding="utf-8")
  upstream = re.search(r'^\[upstream\]\s*$(.*?)(?=^\[|\Z)', text,
                       re.MULTILINE | re.DOTALL)
  revisions = {} if upstream is None else dict(re.findall(
    r'^(llvm_project|neura|cgra_bench)\s*=\s*"([0-9a-f]{40})"\s*$',
    upstream.group(1), re.MULTILINE,
  ))
  if revisions != {
    "llvm_project": LLVM_REVISION,
    "neura": NEURA_REVISION,
    "cgra_bench": CGRABENCH_REVISION,
  }:
    raise ValueError("Neura corpus revisions do not match the mapper baseline")
  for name in selected:
    filename = name + ".dot"
    section = re.search(
      r'^\[files\."' + re.escape(filename) + r'"\]\s*$(.*?)(?=^\[|\Z)',
      text,
      re.MULTILINE | re.DOTALL,
    )
    digest = None if section is None else re.search(
      r'^sha256\s*=\s*"([0-9a-f]{64})"\s*$', section.group(1), re.MULTILINE,
    )
    path = dfg_dir / filename
    if digest is None or not path.is_file():
      raise ValueError("Neura corpus manifest has no " + filename)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest.group(1):
      raise ValueError(filename + " SHA-256 does not match the corpus manifest")


@dataclass(frozen=True)
class GrailResult:
  status: str
  mapping: Path = None
  message: str = ""


def _load_vector_package():
  """Give a worktree-independent name to VectorCGRA's package root."""
  if "VectorCGRA" in sys.modules:
    return
  spec = importlib.util.spec_from_file_location(
    "VectorCGRA", ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)],
  )
  package = importlib.util.module_from_spec(spec)
  sys.modules["VectorCGRA"] = package
  spec.loader.exec_module(package)


def _map_with_grail(
  julia, grail_dir, fabric_path, dfg_path, mapping_path, ii_first, ii_last,
  timeout,
):
  script = r'''
using Grail

try
    cgra = load_fabric(ARGS[1])
    dfg = import_neura_dfg(ARGS[2])
    first_ii = parse(Int, ARGS[4])
    last_ii = parse(Int, ARGS[5])
    timeout = parse(Float64, ARGS[6])
    result = map_cgra(
        Mapper(:anneal; name="vector-neura"), cgra, dfg, 1;
        ii_range=first_ii:last_ii,
        context=Grail.MappingRunContext(timeout),
    )
    if result.status === :success
        package = emit_mapping(result.mapping)
        write_mapping(package, ARGS[3])
        println("__VECTOR_GRAIL__ status=success ii=$(package.ii)")
    else
        println("__VECTOR_GRAIL__ status=$(result.status)")
    end
catch error
    message = replace(sprint(showerror, error), Char(10) => Char(32))
    println("__VECTOR_GRAIL__ status=error message=$message")
end
'''
  completed = subprocess.run(
    [
      julia, "--startup-file=no", "--project=" + str(grail_dir), "-e", script,
      str(fabric_path), str(dfg_path), str(mapping_path), str(ii_first),
      str(ii_last), str(timeout),
    ],
    cwd=str(grail_dir),
    check=False,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    universal_newlines=True,
  )
  marker = next(
    (line for line in reversed(completed.stdout.splitlines())
     if line.startswith("__VECTOR_GRAIL__ ")),
    None,
  )
  if marker is None:
    detail = completed.stderr.strip() or completed.stdout.strip()
    return GrailResult("driver-error", message=detail)
  fields = marker[len("__VECTOR_GRAIL__ "):].split(" ", 1)
  status = fields[0][len("status="):]
  detail = fields[1] if len(fields) == 2 else ""
  if status == "success":
    return GrailResult(status, mapping_path)
  prefix = "message="
  return GrailResult(
    status,
    message=detail[len(prefix):] if detail.startswith(prefix) else detail,
  )


def _compare_kernel(args, design, fabric_path, dfg_path, output_dir, neura_iis):
  from VectorCGRA.fabric import FabricError, MappingPackage

  name = dfg_path.stem
  neura_ii = neura_iis.get(name)
  mapping_path = output_dir / (name + ".mapping.json")
  result = _map_with_grail(
    args.julia, args.grail_dir, fabric_path, dfg_path, mapping_path,
    1, design.contexts, args.timeout,
  )
  if result.status != "success":
    return (name, neura_ii, None, None, result.status, result.message)

  package = MappingPackage.read(result.mapping)
  generic_ii = package.ii
  pack_failures = []
  for ii in range(generic_ii, design.contexts + 1):
    if ii != generic_ii:
      candidate = output_dir / (name + ".ii" + str(ii) + ".mapping.json")
      result = _map_with_grail(
        args.julia, args.grail_dir, fabric_path, dfg_path, candidate,
        ii, ii, args.timeout,
      )
      if result.status in ("ii_range_exhausted", "failure"):
        continue
      if result.status != "success":
        return (name, neura_ii, generic_ii, None, result.status, result.message)
      package = MappingPackage.read(result.mapping)
    try:
      program = design.lower_mapping(package)
      delta = None if neura_ii is None else program.ii - neura_ii
      return (name, neura_ii, generic_ii, program.ii, "success", str(delta))
    except FabricError as error:
      message = str(error)
      if " requires binds " in message:
        return (
          name, neura_ii, generic_ii, None, "packing-incompatible", message,
        )
      pack_failures.append("II {}: {}".format(package.ii, message))
  return (
    name, neura_ii, generic_ii, None, "packing-exhausted",
    "; ".join(pack_failures),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--grail-dir", type=Path, required=True)
  parser.add_argument("--dfg-dir", type=Path)
  parser.add_argument("--julia", default="julia")
  parser.add_argument("--kernel", action="append", dest="kernels")
  parser.add_argument(
    "--neura-baseline", type=Path,
    default=ROOT / "fabric" / "neura_mapper_ii.tsv",
  )
  parser.add_argument("--timeout", type=float, default=180.0)
  parser.add_argument(
    "--output-dir", type=Path, default=ROOT / "build" / "neura-comparison",
  )
  args = parser.parse_args()
  args.grail_dir = args.grail_dir.resolve()
  dfg_dir = (
    args.dfg_dir.resolve() if args.dfg_dir else
    args.grail_dir / "benchmarks" / "dfgs" / "neura"
  )
  output_dir = args.output_dir.resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  _load_vector_package()
  from VectorCGRA.fabric import VectorCgraDesign

  design = VectorCgraDesign(
    rows=4, columns=4, contexts=20, data_width=32, topology="Mesh",
    registers_per_bank=32,
  )
  fabric_path = design.write_fabric(output_dir / "vectorcgra.fabric.json")
  try:
    neura_iis = _load_neura_iis(args.neura_baseline.resolve())
  except (OSError, ValueError) as error:
    parser.error(str(error))
  selected = set(args.kernels or neura_iis)
  unknown = selected - set(neura_iis)
  if unknown:
    parser.error("unknown kernels: " + ", ".join(sorted(unknown)))
  try:
    _validate_corpus(dfg_dir, selected)
  except ValueError as error:
    parser.error(str(error))

  print("mapper_source=Neura@" + NEURA_REVISION, flush=True)
  print(
    "kernel\tneura_mapper_ii\tgrail_ii\tpacked_ii\tdelta\tstatus\tdetail",
    flush=True,
  )
  for name in sorted(selected):
    path = dfg_dir / (name + ".dot")
    if not path.is_file():
      parser.error("missing source DFG: " + str(path))
    result = _compare_kernel(
      args, design, fabric_path, path, output_dir, neura_iis
    )
    name, neura, generic, packed, status, detail = result
    delta = detail if status == "success" else "-"
    reason = "-" if status == "success" else detail
    print(
      "{}\t{}\t{}\t{}\t{}\t{}\t{}".format(
        name, neura or "-", generic or "-", packed or "-", delta,
        status, reason,
      ),
      flush=True,
    )


if __name__ == "__main__":
  main()
