#!/usr/bin/env bash
# Redirect: use standalone CrystalFlow clone scripts.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CF="$ROOT/baselines/crystalflow"
echo "NOTE: CrystalFlow paper reproduction is self-contained in:"
echo "  $CF"
echo "Run:"
echo "  cd $CF && bash pragya/setup_once.sh"
echo "  cd $CF && bash pragya/submit_paper_tables.sh"
echo "See $CF/REPRODUCE.md"
exit 0
