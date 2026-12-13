#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${1:-configs/default_scan.json}"
PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python3

G4SH="$(dirname "$(command -v geant4-config)")/geant4.sh"
[ -f "$G4SH" ] && . "$G4SH" || {
  G4SH="$HOME/geant4-v11.5.0-install/bin/geant4.sh"; . "$G4SH"; }

cmake -S "$ROOT/SIM" -B "$ROOT/SIM/build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$ROOT/SIM/build" -j 8 2>&1 | grep -E "error" && exit 1 || true
echo "[1/5] binary: SIM/build/xena"

MAC="scan_$(basename "${CONFIG%.json}").mac"
"$PY" "$ROOT/tools/make_macro.py" "$ROOT/$CONFIG" -o "$ROOT/$MAC"
( cd "$ROOT" && ./SIM/build/xena "$MAC" )
echo "[2/5] scan done"

"$PY" "$ROOT/tools/pack_dataset.py" "$ROOT/$CONFIG"

"$PY" "$ROOT/tools/ground_truth.py" "$ROOT/$CONFIG"

"$PY" "$ROOT/tools/simulate_detector.py" "$ROOT/$CONFIG"
"$PY" "$ROOT/tools/view.py" "$ROOT/$CONFIG"
echo "[5/5] all outputs in <out_dir> (see $CONFIG: out_dir)"
