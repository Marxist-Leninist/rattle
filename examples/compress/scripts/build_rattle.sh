#!/usr/bin/env bash
# Build rattle-compress (rattle_lzma + rattle_ppm + CLI) directly with the Rattle compiler.
#
# Environment variables:
#   RATTLE_ROOT     Path to the Rattle monorepo root (default: two levels up from examples/compress)
#   RATTLE_COMPILER Path to the Rattle compiler binary (default: $RATTLE_ROOT/build/rattle)
#   RATTLE_STD_DIR  Optional prebuilt stdlib cache containing core.rti..std.rti
#   OUT_BIN         Output executable path (default: examples/compress/build/rattle-compress)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
RATTLE_ROOT="${RATTLE_ROOT:-$(cd "$HERE/../.." && pwd)}"
RATTLE_COMPILER="${RATTLE_COMPILER:-$RATTLE_ROOT/build/rattle}"
OUT_BIN="${OUT_BIN:-$HERE/build/rattle-compress}"
STD_DIR="${RATTLE_STD_DIR:-$HERE/build/std}"

[ -x "$RATTLE_COMPILER" ] || { echo "Missing Rattle compiler at $RATTLE_COMPILER" >&2; exit 1; }
mkdir -p "$(dirname "$OUT_BIN")" "$STD_DIR"

LIBRARIES="core,os,access,heap,global,alloc,std"
CRATES=(
  "core=library/core/src/lib.rt"
  "os=library/os/src/lib.rt,core"
  "access=library/access/src/lib.rt,core,os"
  "global=library/global/src/lib.rt,core"
  "alloc=library/alloc/src/lib.rt,core,global"
  "heap=library/heap/src/lib.rt,core,access,os"
  "std=library/std/src/lib.rt,core,access,alloc,global,heap,os"
)

if [ ! -f "$STD_DIR/std.rti" ]; then
  echo "[rattle-compress] Building Rattle stdlib cache into $STD_DIR ..." >&2
  BELOW=()
  EXPORTS=()
  for spec in "${CRATES[@]}"; do
    name="${spec%%=*}"
    rest="${spec#*=}"
    source="${rest%%,*}"
    (cd "$RATTLE_ROOT" && nice -n "${RATTLE_NICE:-15}" "$RATTLE_COMPILER" interface \
      --crate-name "$name" --library-crates "$LIBRARIES" "${BELOW[@]}" \
      --output "$STD_DIR/$name.rti" --codegen-output "$STD_DIR/$name.rtc" "$source")
    (cd "$RATTLE_ROOT" && nice -n "${RATTLE_NICE:-15}" "$RATTLE_COMPILER" bodies \
      --crate-name "$name" --library-crates "$LIBRARIES" "${BELOW[@]}" \
      --output "$STD_DIR/$name.rtb" --export-output "$STD_DIR/$name.rtg" "$source")
    (cd "$RATTLE_ROOT" && nice -n "${RATTLE_NICE:-15}" "$RATTLE_COMPILER" object \
      "$STD_DIR/$name.rtb" "${EXPORTS[@]}" --crate-name "$name" \
      --library-crates "$LIBRARIES" --output "$STD_DIR/$name.rts")
    BELOW+=(--interface "$STD_DIR/$name.rti" --codegen-interface "$STD_DIR/$name.rtc")
    EXPORTS+=("$STD_DIR/$name.rtg")
  done
fi

echo "[rattle-compress] Building rattle-compress (unproved -O3 --whole-program) -> $OUT_BIN ..." >&2
(cd "$RATTLE_ROOT" && nice -n "${RATTLE_NICE:-15}" "$RATTLE_COMPILER" build \
  --unproved -O3 --whole-program \
  --crate-name rattle_compress \
  --library-crates "$LIBRARIES" \
  --output "$OUT_BIN" \
  "core=$STD_DIR/core.rti" \
  "os=$STD_DIR/os.rti,core" \
  "access=$STD_DIR/access.rti,core,os" \
  "global=$STD_DIR/global.rti,core" \
  "alloc=$STD_DIR/alloc.rti,core,global" \
  "heap=$STD_DIR/heap.rti,core,access,os" \
  "std=$STD_DIR/std.rti,core,access,alloc,global,heap,os" \
  "rattle_lzma=$HERE/lzma/src/lib.rt,core,std" \
  "rattle_ppm=$HERE/ppm/src/lib.rt,core,std" \
  "rattle_compress=$HERE/cli/src/main.rt,core,std,rattle_lzma,rattle_ppm")

chmod +x "$OUT_BIN"
echo "[rattle-compress] Built $OUT_BIN" >&2
