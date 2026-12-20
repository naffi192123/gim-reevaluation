#!/usr/bin/env bash
# Download and unpack the Colombian GIM cohort patches (Harvard Dataverse doi:10.7910/DVN/NVUCW8, CC BY-NC 4.0)
# into data/external/<cohort>/<archive>/. Resumable (curl -C -). About 5.9 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/external/zips
# file id, cohort, archive name (smallest / IM archives first)
while read -r id cohort name; do
  z="data/external/zips/$name"
  echo "downloading $cohort/$name"
  until curl -sS -L -C - --retry 5 -o "$z" "https://dataverse.harvard.edu/api/access/datafile/$id"; do sleep 5; done
  d="data/external/$cohort/${name%.zip}"
  if [ ! -d "$d" ]; then mkdir -p "$d" && unzip -q "$z" -d "$d"; fi
  echo "done $cohort/$name"
done <<'EOF'
11802821 HUN HUN_metaplasia.zip
11802836 URK URK_metaplasia.zip
11803310 HUN HUN_control_part_a.zip
11802915 URK URK_control_part_a.zip
11803311 HUN HUN_control_part_b.zip
11802953 URK URK_control_part_b.zip
EOF
