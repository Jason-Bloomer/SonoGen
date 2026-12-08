#!/bin/sh
# Render every example (remix.sono needs song.wav, so song runs first). Output goes to ./out
set -e
here=$(cd "$(dirname "$0")" && pwd); bin=${SONO:-$here/../target/release/sono}
mkdir -p "$here/out" && cd "$here/out"
for f in laser_battle drums song robot_voice ambience; do echo "== $f"; "$bin" "$here/$f.sono"; done
cp song.wav "$here/song.wav"; echo "== remix"; "$bin" "$here/remix.sono"; rm -f "$here/song.wav"
