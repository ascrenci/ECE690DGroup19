#!/usr/bin/env bash
# Runs the NotesKit tests and fails unless its sources have 100% line, region and branch coverage
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../NotesKit"
swift test --enable-code-coverage
python3 - "$(swift test --show-codecov-path)" <<'PY'
import json, sys
files = [f for f in json.load(open(sys.argv[1]))["data"][0]["files"] if "/Sources/" in f["filename"]]
bad = False
for f in files:
    for kind in ("lines", "regions", "branches"):
        s = f["summary"][kind]
        if s["covered"] < s["count"]:
            bad = True
            print(f"{f['filename']}: {kind} {s['covered']}/{s['count']}")
if bad or not files:
    sys.exit("ERROR: NotesKit coverage is below 100%")
print(f"NotesKit coverage: 100% ({len(files)} files)")
PY
