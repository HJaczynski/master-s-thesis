#!/usr/bin/env bash
# Torch-Pruning 1.6.1 as a `pip install --target` overlay for the locked thesis-int8 venv (design 4.1, decision Q11).
# LOGIN NODE ONLY. Never imports torch/numpy; the locked venv is only read (the --target directory is outside it).
#
#   bash install_torch_pruning.sh            # creates $O = /home2/faculty/hjaczynski/thesis-pruning-20261023
#
# Result:
#   $O/wheel/torch_pruning-1.6.1-py3-none-any.whl   downloaded wheel (no dependencies)
#   $O/site/                                        unpacked package (torch_pruning/ + dist-info), no .pyc
#   $O/wheel-sha256.txt  $O/site-sha256.txt  $O/overlay-receipt.json   hashed by the prune-smoke case identity
# Jobs use it only through PYTHONPATH (p2_train.py adds it for the prune-smoke case):
#   export PYTHONPATH=$O/site${PYTHONPATH:+:$PYTHONPATH}
set -euo pipefail

O=${O:-/home2/faculty/hjaczynski/thesis-pruning-20261023}
PY=${PY:-/home2/faculty/hjaczynski/thesis-int8.XvHDaz/.venv/bin/python}
VERSION=1.6.1
WHEEL=torch_pruning-${VERSION}-py3-none-any.whl

if [ -e "$O" ]; then
  echo "Refusing to overwrite existing overlay $O (frozen); use a new directory" >&2
  exit 1
fi
mkdir -p "$O/wheel"
export PIP_NO_INPUT=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

method=""
if "$PY" -m pip --version >/dev/null 2>&1; then
  # 1) pip inside the locked venv (download, then install from the local wheel only)
  "$PY" -m pip download "torch-pruning==${VERSION}" --no-deps --only-binary=:all: -d "$O/wheel"
  "$PY" -m pip install --no-deps --no-compile --no-index --target "$O/site" "$O/wheel/$WHEEL"
  method="pip --target"
elif command -v uv >/dev/null 2>&1; then
  # 2) uv venvs ship without pip: uv's pip interface with the same flags
  "$PY" - "$O/wheel" "$VERSION" <<'EOF'
import hashlib, json, sys, urllib.request
dest, version = sys.argv[1], sys.argv[2]
meta = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/torch-pruning/{version}/json', timeout=60))
item = next(u for u in meta['urls'] if u['packagetype'] == 'bdist_wheel' and u['filename'].endswith('py3-none-any.whl'))
data = urllib.request.urlopen(item['url'], timeout=120).read()
if hashlib.sha256(data).hexdigest() != item['digests']['sha256']:
    raise SystemExit('Wheel sha256 differs from the PyPI digest')
open(f"{dest}/{item['filename']}", 'wb').write(data)
EOF
  uv pip install --python "$PY" --no-deps --no-compile --no-index --target "$O/site" "$O/wheel/$WHEEL"
  method="uv pip --target"
else
  # 3) stdlib fallback: verified wheel download + unzip (a pure-Python wheel install is an unzip)
  "$PY" - "$O" "$VERSION" <<'EOF'
import hashlib, json, sys, urllib.request, zipfile
root, version = sys.argv[1], sys.argv[2]
meta = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/torch-pruning/{version}/json', timeout=60))
item = next(u for u in meta['urls'] if u['packagetype'] == 'bdist_wheel' and u['filename'].endswith('py3-none-any.whl'))
data = urllib.request.urlopen(item['url'], timeout=120).read()
if hashlib.sha256(data).hexdigest() != item['digests']['sha256']:
    raise SystemExit('Wheel sha256 differs from the PyPI digest')
path = f"{root}/wheel/{item['filename']}"
open(path, 'wb').write(data)
with zipfile.ZipFile(path) as z:
    for name in z.namelist():
        if name.startswith('/') or '..' in name.split('/'):
            raise SystemExit(f'Unsafe wheel member {name}')
    z.extractall(f'{root}/site')
EOF
  method="stdlib unzip (no pip/uv on the login node)"
fi

test -f "$O/wheel/$WHEEL"
test -d "$O/site/torch_pruning"
find "$O/site" -name '__pycache__' -prune -exec rm -rf {} +   # only inside the new overlay
(cd "$O/wheel" && sha256sum ./*.whl) > "$O/wheel-sha256.txt"
(cd "$O/site" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$O/site-sha256.txt"

# Receipt (stdlib; version read from dist-info metadata, torch is NOT imported)
"$PY" - "$O" "$VERSION" "$method" <<'EOF'
import hashlib, json, pathlib, platform, sys
root, version, method = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
meta = next((root / 'site').glob('torch_pruning-*.dist-info/METADATA')).read_text()
fields = {k: v for k, v in (line.split(': ', 1) for line in meta.splitlines() if ': ' in line)}
if fields.get('Version') != version:
    raise SystemExit(f"Installed version {fields.get('Version')} != {version}")
files = sorted(p for p in (root / 'site').rglob('*') if p.is_file())
receipt = {'package': 'torch-pruning', 'version': version, 'method': method, 'requires': [l.split(': ', 1)[1] for l in meta.splitlines() if l.startswith('Requires-Dist: ')],
           'wheel': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / 'wheel').glob('*.whl')},
           'site_files': len(files), 'site_sha256_list_sha256': hashlib.sha256((root / 'site-sha256.txt').read_bytes()).hexdigest(),
           'installer_python': sys.executable, 'python': platform.python_version(),
           'no_deps': True, 'locked_venv_modified': False,
           'usage': f'export PYTHONPATH={root}/site${{PYTHONPATH:+:$PYTHONPATH}}'}
(root / 'overlay-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
EOF
chmod -R a-w "$O/site" "$O/wheel"
echo "Overlay ready. Files: $(find "$O" -type f | wc -l). Use: export PYTHONPATH=$O/site\${PYTHONPATH:+:\$PYTHONPATH}"
