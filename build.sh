#!/bin/sh
# Docker runs this once while internet is available. Runtime only opens this cache.
set -eu
mkdir -p /opt/models/fastembed
python - <<'PY'
from fastembed import TextEmbedding

model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir="/opt/models/fastembed")
next(model.embed(["cache validation sentence"]))
PY
touch /opt/models/fastembed-ready
