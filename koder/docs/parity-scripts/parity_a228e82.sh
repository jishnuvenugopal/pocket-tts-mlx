#!/bin/zsh
# Plan 003 parity: upstream a228e82 (torch, via PYTHONPATH) vs the MLX port at HEAD, temperature 0.
# Usage: scripts/parity_a228e82.sh OUTDIR  (run from ../parity, sandbox off)
set -u
cd "${0:A:h}/.."
OUT=${1:-/tmp/parity003}; mkdir -p $OUT
R=../Untitled
T="PYTHONPATH=$PWD/upstream-a228e82-src upstream-41cbc84-venv/bin/python"
cases=(
  "english|alba|The quick brown fox jumps over the lazy dog. It was 3.14 meters away."
  "english|alba|It’s Dr. Miller’s idea: visit www.kyutai.org — then call me at 4 p.m."
  "english_2026-09_2|alba|The quick brown fox jumps over the lazy dog."
  "english_2026-10_wer_rl|alba|The meeting moved to 2027, and nobody minded."
  "english_2026-09|alba|The quick brown fox jumps over the lazy dog."
  "french|estelle|Bonjour, je m’appelle Estelle et j’habite à Paris."
  "german|juergen|Guten Morgen – wie geht es Ihnen heute?"
)
i=0
for c in $cases; do
  i=$((i+1)); IFS='|' read lang voice text <<< "$c"
  eval "$T scripts/gen.py torch $lang $voice 0 $OUT/${i}_t.wav \"$text\"" >/dev/null 2>$OUT/${i}_t.err || { echo "$i $lang torch FAILED"; tail -3 $OUT/${i}_t.err; continue; }
  $R/.venv/bin/python scripts/gen.py mlx $lang $voice 0 $OUT/${i}_m.wav "$text" >/dev/null 2>$OUT/${i}_m.err || { echo "$i $lang mlx FAILED"; tail -3 $OUT/${i}_m.err; continue; }
  echo "$i $lang/$voice: $($R/.venv/bin/python scripts/compare.py $OUT/${i}_t.wav $OUT/${i}_m.wav)"
done
