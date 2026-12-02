#!/usr/bin/env bash
# Copy each run folder in SOURCE into DEST without ever touching an existing one.
# mkdir fails if the name is taken; that folder is then not copied and the exit code is 1.
# Usage: copy_back.sh SOURCE DEST
set -euo pipefail
source_dir=$1
dest=$2
status=0
for folder in "$source_dir"/*/; do
  [ -d "$folder" ] || continue
  name=$(basename "$folder")
  if mkdir "$dest/$name" 2>/dev/null; then
    cp -R "$folder." "$dest/$name/"
    echo "Run record copied to $dest/$name/"
  else
    echo "$dest/$name already exists; not copied, nothing overwritten" >&2
    status=1
  fi
done
exit $status
