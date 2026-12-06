#!/bin/bash
# Re-vectorize the partial SVGs of a code-complement test set with the same pipeline that built the
# training data (vtracer -> svgo -> process_zhuan3 scaling to 200x200), so the S_d condition has the
# training-time path style. png/ json/ gt200/ test_meta.csv are copied unchanged (GT does not depend on svg/).
#
#   bash scripts/revectorize_complete_set.sh eval/real31_2 eval/real31_2_vt
set -euo pipefail
SRC="$(realpath "$1")"
DST="$(realpath -m "$2")"
SYNTH="${SYNTH_ROOT:-/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3}"
PY="${DATA_PYTHON:-/data/phd23_weiguang_zhang/conda/CONDA35/envs/data/bin/python}"
export SVGO_BIN="${SVGO_BIN:-/data/phd23_weiguang_zhang/works/svg_generation/tools/svgo/node_modules/.bin/svgo}"

rm -rf "$DST" && mkdir -p "$DST"
for item in png json gt200 test_meta.csv; do
  [ -e "$SRC/$item" ] && cp -r "$SRC/$item" "$DST/"
done
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$SYNTH"
"$PY" - "$DST" "$TMP" <<'EOF'
import sys
from pathlib import Path
import png_to_svg as p2s
import process_zhuan3 as pz
import svg_minify as sm

dst, tmp = Path(sys.argv[1]), Path(sys.argv[2])
# vtracer parameters recorded in noisy_stage_real_run.log for the RealSVG training data
vt = {"colormode": "binary", "hierarchical": "stacked", "mode": "spline", "filter_speckle": 3,
      "color_precision": 6, "layer_difference": 15, "corner_threshold": 54, "length_threshold": 3.35,
      "max_iterations": 10, "splice_threshold": 41, "path_precision": 3}
p2s.convert_directory(str(dst / "png"), str(tmp / "raw"), recursive=True, **vt)
exe = sm.resolve_svgo_path(None)
if not exe or sm._is_snap_installation(exe):
    raise SystemExit("need a non-snap svgo (set SVGO_BIN)")
res = sm.batch_minify_svg(input_dir=tmp / "raw", output_dir=tmp / "min", suffix="", recursive=True,
                          max_workers=8, dry_run=False, config_path=sm.DEFAULT_CONFIG,
                          show_progress=False, svgo_executable=exe)
if res.get("failed"):
    raise SystemExit(f"svgo failed on {res['failed']} files")
(dst / "svg").mkdir()
n = 0
for f in sorted((tmp / "min").glob("*.svg")):
    out = pz.process_svg_content(f.read_text())
    if out:
        (dst / "svg" / f.name).write_text(out)
        n += 1
print(f"re-vectorized {n} partial SVGs -> {dst / 'svg'}")
EOF
