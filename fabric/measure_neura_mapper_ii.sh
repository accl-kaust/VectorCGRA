#!/usr/bin/env bash
# Rebuild the Neura mapper-II baseline from pinned compiler/source revisions.
set -euo pipefail

LLVM_REV=6146a88f60492b520a36f8f8f3231e15f3cc6082
NEURA_REV=079506556fd15e055342e7cd7f6e179867cfa62b
CGRABENCH_REV=6729aaf225d0320e4e0d3b419e20483069a5a69b

if [[ $# -ne 2 ]]; then
    echo "usage: $0 TOOLCHAIN_WORKDIR OUTPUT_TSV" >&2
    exit 2
fi

TOOLCHAIN_ROOT="$(realpath "$1")"
OUTPUT="$(realpath -m "$2")"
LLVM_ROOT="$TOOLCHAIN_ROOT/llvm-project"
NEURA_ROOT="$TOOLCHAIN_ROOT/neura"
BIN_ROOT="$LLVM_ROOT/build/bin"
NEURA_OPT="$NEURA_ROOT/build/tools/mlir-neura-opt/mlir-neura-opt"
BENCH_ROOT="$NEURA_ROOT/test/benchmark/CGRA-Bench/kernels"
ARCH="$NEURA_ROOT/test/arch_spec/architecture.yaml"

check_revision() {
    local path="$1"
    local expected="$2"
    local actual
    actual="$(git -C "$path" rev-parse HEAD)"
    [[ "$actual" == "$expected" ]] || {
        echo "$path is at $actual, expected $expected" >&2
        exit 1
    }
}

check_revision "$LLVM_ROOT" "$LLVM_REV"
check_revision "$NEURA_ROOT" "$NEURA_REV"
check_revision "$NEURA_ROOT/test/benchmark/CGRA-Bench" "$CGRABENCH_REV"
for tool in clang clang++ llvm-extract mlir-translate; do
    [[ -x "$BIN_ROOT/$tool" ]] || { echo "missing $BIN_ROOT/$tool" >&2; exit 1; }
done
[[ -x "$NEURA_OPT" ]] || { echo "missing $NEURA_OPT" >&2; exit 1; }
[[ -f "$ARCH" ]] || { echo "missing $ARCH" >&2; exit 1; }

STAGE="$(mktemp -d)"
RESULT="$STAGE/neura_mapper_ii.tsv"
trap 'rm -rf "$STAGE"' EXIT
{
    printf '# schema=vectorcgra-neura-mapper-ii/1\n'
    printf '# neura=%s\n' "$NEURA_REV"
    printf 'kernel\tneura_mapper_ii\n'
} > "$RESULT"

measure() {
    local name="$1"
    local compiler="$2"
    local source="$3"
    local map_options="$4"
    shift 4
    local work="$STAGE/$name"
    mkdir -p "$work"

    "$BIN_ROOT/$compiler" -S -emit-llvm -O3 -fno-vectorize \
        -fno-unroll-loops "$@" -o "$work/kernel-full.ll" "$BENCH_ROOT/$source"
    "$BIN_ROOT/llvm-extract" --rfunc='.*kernel.*' \
        "$work/kernel-full.ll" -o "$work/kernel-only.ll"
    "$BIN_ROOT/mlir-translate" --import-llvm "$work/kernel-only.ll" \
        -o "$work/kernel.mlir"
    "$NEURA_OPT" "$work/kernel.mlir" \
        --assign-accelerator \
        --lower-llvm-to-neura \
        --promote-input-arg-to-const \
        --fold-constant \
        --canonicalize-return \
        --canonicalize-live-in \
        --leverage-predicated-value \
        --transform-ctrl-to-data-flow \
        --fold-constant \
        --insert-data-mov \
        --map-to-accelerator="$map_options" \
        --architecture-spec="$ARCH" \
        -o "$work/mapping.mlir"
    local ii
    ii="$(sed -n 's/.*compiled_ii = \([0-9][0-9]*\) : i32.*/\1/p' \
        "$work/mapping.mlir" | head -1)"
    [[ -n "$ii" ]] || { echo "$name: no compiled_ii" >&2; exit 1; }
    printf '%s\t%s\n' "$name" "$ii" | tee -a "$RESULT"
}

measure bicg clang bicg/bicg.c 'mapping-strategy=heuristic' \
    -std=c11 -I "$BENCH_ROOT/bicg" -DSMALL_DATASET
measure bicg_int clang bicg/bicg_int.c 'mapping-strategy=heuristic' \
    -std=c11 -I "$BENCH_ROOT/bicg" -DSMALL_DATASET
measure fft clang fft/fft_int.c 'mapping-strategy=heuristic' -std=c11
measure fir clang++ fir/fir_int.cpp 'mapping-strategy=heuristic'
measure gemm clang gemm/gemm_int.c 'mapping-strategy=heuristic' -std=c11
measure histogram clang++ histogram/histogram_int.cpp \
    'mapping-strategy=heuristic backtrack-config=customized'
measure relu clang++ relu/relu_int.cpp 'mapping-strategy=heuristic' -std=c++17
measure spmv clang spmv/spmv.c 'mapping-strategy=heuristic' -std=c11

mkdir -p "$(dirname "$OUTPUT")"
cp "$RESULT" "$OUTPUT"
