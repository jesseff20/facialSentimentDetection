#!/usr/bin/env bash
set -e
source .venv/bin/activate
python -m src.app image --input "$1"