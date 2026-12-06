#!/bin/bash
# Build the D-FINE overlay environment on the Eden login node with a standalone uv binary. Nothing is installed system-wide.
set -euo pipefail
root=/home2/faculty/hjaczynski/wgisd-study-20261110/dfine
base="/home2/faculty/hjaczynski/thesis-int8.XvHDaz/.venv/lib/python3.12/site-packages"
test -d "$base/torch" && test ! -e "$root/env/.venv"
mkdir -p "$root/env/bin"; cd "$root/env"
curl -fsSL -o uv.tar.gz https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
tar -xzf uv.tar.gz --strip-components=1 -C bin; rm uv.tar.gz
bin/uv --version
export UV_NO_CACHE=1
bin/uv venv --python /usr/bin/python3 .venv
bin/uv pip install --python .venv/bin/python faster-coco-eval loguru tensorboard
sp=$(ls -d "$root"/env/.venv/lib/python3.*/site-packages)
# Packages that the base environment already provides must not be shadowed by newer copies in the overlay.
dup=$(/usr/bin/python3 - "$sp" "$base" <<'EOF'
import sys, importlib.metadata as m
norm = lambda n: n.lower().replace('_', '-').replace('.', '-')
names = lambda p: {norm(d.metadata['Name']) for d in m.distributions(path=[p]) if d.metadata['Name']}
print(' '.join(sorted(names(sys.argv[1]) & names(sys.argv[2]))))
EOF
)
echo "removed from overlay (base version is used): $dup"
if [ -n "$dup" ]; then bin/uv pip uninstall --python .venv/bin/python $dup; fi
echo "$base" > "$sp/zz_dfine_base.pth"
test ! -e "$sp/numpy"
bin/uv pip freeze --python .venv/bin/python > freeze.txt
echo "--- overlay packages"; cat freeze.txt
echo "--- files: $(find .venv -type f | wc -l)"
