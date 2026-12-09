#!/bin/sh
# Create the synthetic database on first start, then serve the API.
set -e
if [ ! -f data/bank.db ]; then
  python -m app.seed > /dev/null
  echo "Synthetic database created."
fi
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
