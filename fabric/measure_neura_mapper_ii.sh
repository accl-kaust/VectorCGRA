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
BENCH_ROOT="$NEURA_ROOT/test/benchmark"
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
    printf '# llvm_project=%s\n' "$LLVM_REV"
    printf '# neura=%s\n' "$NEURA_REV"
    printf '# cgra_bench=%s\n' "$CGRABENCH_REV"
    printf 'kernel\tneura_mapper_ii\n'
} > "$RESULT"

measure_impl() {
    local name="$1"
    local compiler="$2"
    local source="$3"
    local map_options="$4"
    shift 4
    local work="$STAGE/$name"
    mkdir -p "$work"

    "$BIN_ROOT/$compiler" -S -emit-llvm -O3 -fno-unroll-loops \
        "$@" -o "$work/kernel-full.ll" "$BENCH_ROOT/$source"
    "$BIN_ROOT/llvm-extract" --rfunc='.*kernel.*' \
        "$work/kernel-full.ll" -o "$work/kernel-only.ll"
    "$BIN_ROOT/mlir-translate" --import-llvm "$work/kernel-only.ll" \
        -o "$work/kernel.mlir"
    if ! "$NEURA_OPT" "$work/kernel.mlir" \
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
        -o "$work/mapping.mlir" > "$work/mapper.log" 2>&1; then
        cat "$work/mapper.log" >&2
        return 1
    fi
    local ii
    ii="$(sed -n 's/.*compiled_ii = \([0-9][0-9]*\) : i32.*/\1/p' \
        "$work/mapping.mlir" | head -1)"
    [[ -n "$ii" ]] || { echo "$name: no compiled_ii" >&2; exit 1; }
    printf '%s\t%s\n' "$name" "$ii" | tee -a "$RESULT"
}

measure_scalar() {
    local name="$1"
    local compiler="$2"
    local source="$3"
    local map_options="$4"
    shift 4
    measure_impl "$name" "$compiler" "$source" "$map_options" -fno-vectorize "$@"
}

measure_scalar axpy clang++ axpy/axpy_int.cpp 'mapping-strategy=heuristic' -std=c++17
measure_scalar bicg clang CGRA-Bench/kernels/bicg/bicg.c 'mapping-strategy=heuristic' \
    -std=c11 -I "$BENCH_ROOT/CGRA-Bench/kernels/bicg" -DSMALL_DATASET
measure_scalar bicg_int clang CGRA-Bench/kernels/bicg/bicg_int.c \
    'mapping-strategy=heuristic' -std=c11 \
    -I "$BENCH_ROOT/CGRA-Bench/kernels/bicg" -DSMALL_DATASET
measure_scalar fft clang CGRA-Bench/kernels/fft/fft_int.c \
    'mapping-strategy=heuristic' -std=c11
measure_scalar fir clang++ CGRA-Bench/kernels/fir/fir_int.cpp \
    'mapping-strategy=heuristic'
measure_impl fir_vec clang++ CGRA-Bench/kernels/fir/fir_int.cpp \
    'mapping-strategy=heuristic'
measure_scalar gemm clang CGRA-Bench/kernels/gemm/gemm_int.c \
    'mapping-strategy=heuristic' -std=c11
measure_scalar gemv clang++ gemv/gemv_int.cpp 'mapping-strategy=heuristic' -std=c++17
measure_scalar histogram clang++ CGRA-Bench/kernels/histogram/histogram_int.cpp \
    'mapping-strategy=heuristic backtrack-config=customized'
measure_scalar relu clang++ CGRA-Bench/kernels/relu/relu_int.cpp \
    'mapping-strategy=heuristic' -std=c++17
measure_scalar spmv clang CGRA-Bench/kernels/spmv/spmv.c \
    'mapping-strategy=heuristic' -std=c11

mkdir -p "$(dirname "$OUTPUT")"
cp "$RESULT" "$OUTPUT"
