#!/usr/bin/env bash
# Build Alex Selby's exact Wordle solver (MIT licence) plus a patched copy with
# a batch "query mode" (-Q) that answers many game-state queries in one process.
#
# Query mode reads one query per line from stdin. Each query uses the solver's
# own -w syntax:
#   salet.BBYBG          -> best next guess from this state
#   salet.BBYBG.courd    -> value of playing "courd" next, then optimal play
# and prints one line per query:
#   RESULT<TAB>query<TAB>score<TAB>best_word<TAB>n_hidden
# where score = total number of guesses still needed, summed over the n_hidden
# answers still possible (counting the next guess). Divide by n_hidden for the
# expected number of remaining guesses.
#
# Usage: bash scripts/build_solver.sh   (run from the repository root)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SELBY="$ROOT/third_party/selby"

if [ ! -d "$SELBY" ]; then
  git clone --depth 1 https://github.com/alex1770/wordle.git "$SELBY"
fi
cd "$SELBY"

python3 "$ROOT/scripts/patch_selby.py" wordle.cpp wordle_query.cpp

CXX="${CXX:-g++}"
$CXX -o wordle       wordle.cpp       -std=c++17 -O3 -DCOMMITDESC='"local"'
$CXX -o wordle_query wordle_query.cpp -std=c++17 -O3 -DCOMMITDESC='"local"'
echo "Built $SELBY/wordle and $SELBY/wordle_query"
