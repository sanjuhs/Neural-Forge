#!/bin/bash
set -euo pipefail
dest=${1:?Specify a build directory}
mkdir -p "$dest"
flags=(-std=c++20 -O3 -march=native -Wall -Wextra)
g++ "${flags[@]}" lab/experts.cpp -o "$dest/experts"
g++ "${flags[@]}" -ffp-contract=off lab/phrase_train.cpp -o "$dest/phrase_train"
g++ "${flags[@]}" lab/bank.cpp -o "$dest/bank"
for bits in 8 6 4; do
  options=(-DNF_CODEC_FSM -DNF_CODEC_FASTSTATE)
  if [ "$bits" != 8 ]; then options+=("-DNF_KV$bits"); fi
  for tool in codec probe sample; do
    g++ "${flags[@]}" "${options[@]}" "lab/$tool.cpp" -o "$dest/$tool$bits"
  done
done
