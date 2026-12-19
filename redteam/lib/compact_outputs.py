#!/usr/bin/env python3
"""Save {method: {key: [precision, recall, f1]}} for every logs/*_coarse_outputs.jsonl."""
import json
import sys
from pathlib import Path

logs, out = Path(sys.argv[1]), Path(sys.argv[2])
result = {}
for path in sorted(logs.glob("*_coarse_outputs.jsonl")):
    name = path.name[: -len("_coarse_outputs.jsonl")]
    rows = {}
    for line in path.open():
        if line.strip():
            it = json.loads(line)
            rows[it.get("key", f"{len(rows)}")] = [it["precision"], it["recall"], it["f1"]]
    result[name] = rows
out.write_text(json.dumps(result, sort_keys=True))
print(f"saved {len(result)} methods to {out}")
