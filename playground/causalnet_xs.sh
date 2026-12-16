#!/usr/bin/env bash
# CausalNET on the xs cells not yet run (about 80 minutes each on CPU).
here="$(cd "$(dirname "$0")" && pwd)"
for cell in "0 session" "1 request" "2 request" "3 request" "4 request" "1 session" "2 session" "3 session" "4 session"; do
  set -- $cell; bash "$here/run_external.sh" causalnet xs "$1" "$2" || echo "causalnet xs s$1 $2 failed"
done
