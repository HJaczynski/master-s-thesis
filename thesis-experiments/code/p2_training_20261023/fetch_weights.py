"""Download one official Ultralytics checkpoint once, with a source receipt (decision Q3: YOLO11s teacher).

Standard library only; LOGIN NODE. Never overwrites: an existing checkpoint or receipt is an error.
  python fetch_weights.py --settings settings.json --name yolo11s \
      --url https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt [--expected-sha256 HEX]
Writes settings['weights'][name] and settings['weight_receipts'][name] (url, final url, bytes, sha256, UTC time).
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--url', required=True)
    parser.add_argument('--expected-sha256')
    args = parser.parse_args()
    cfg = json.loads(args.settings.read_text(encoding='utf-8'))
    target, receipt = Path(cfg['weights'][args.name]), Path(cfg['weight_receipts'][args.name])
    if target.exists() or receipt.exists():
        raise SystemExit(f'Refusing to overwrite {target} / {receipt} (frozen input)')
    if not args.url.startswith('https://github.com/ultralytics/assets/releases/download/') or not args.url.endswith(f'/{args.name}.pt'):
        raise SystemExit('Only official ultralytics/assets release checkpoints are accepted')
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix('.pt.part')
    with urllib.request.urlopen(args.url, timeout=300) as response, part.open('wb') as out:
        final_url = response.geturl()
        shutil.copyfileobj(response, out)
    raw = part.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not raw.startswith(b'PK'):
        part.unlink()
        raise SystemExit('Downloaded file is not a torch zip checkpoint')
    if args.expected_sha256 and digest != args.expected_sha256.lower():
        part.unlink()
        raise SystemExit(f'sha256 {digest} != expected {args.expected_sha256}')
    part.replace(target)
    value = {'name': args.name, 'url': args.url, 'final_url': final_url, 'bytes': len(raw), 'sha256': digest,
             'path': str(target), 'downloaded_utc': datetime.now(timezone.utc).isoformat(),
             'expected_sha256': args.expected_sha256, 'tool': 'fetch_weights.py (stdlib urllib)'}
    receipt.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
