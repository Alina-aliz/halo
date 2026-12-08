#!/usr/bin/env bash
# Run from the private checkout root inside the Halo GPU image.
set -euo pipefail
lab=competition/labmate
out=${1:?Pass a new directory for the experiment artifacts}
mkdir "$out"
out=$(cd "$out" && pwd)
python "$lab/practice.py" > "$out/train.jsonl"
python - "$lab/sft.yaml" "$out" <<'PY'
from pathlib import Path
import sys
import yaml

template, output = map(Path, sys.argv[1:])
config = yaml.safe_load(template.read_text())
config["dataset"] = [str(output / "train.jsonl")]
config["output_dir"] = str(output / "adapter")
(output / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
python scripts/training/sft.py "$out/sft.yaml" \
    2>&1 | tee "$out/train.log"
shopt -s nullglob
checkpoints=("$out"/adapter/checkpoint-*/adapter_config.json)
if [[ -f "$out/adapter/adapter_config.json" ]]; then
    adapter="$out/adapter"
elif [[ ${#checkpoints[@]} -eq 1 ]]; then
    adapter=$(dirname "${checkpoints[0]}")
else
    echo "Expected a saved LoRA adapter in $out/adapter" >&2
    exit 1
fi
for seed in 101 202 303; do
    python "$lab/baseline.py" --seed "$seed" > "$out/base-$seed.jsonl"
    python "$lab/baseline.py" --seed "$seed" --adapter "$adapter" > "$out/trained-$seed.jsonl"
    tail -n 1 "$out/base-$seed.jsonl" "$out/trained-$seed.jsonl"
done
