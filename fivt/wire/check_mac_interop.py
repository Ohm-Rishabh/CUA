"""Offline Mac ACT streams on Linux. Run from fivt: python -m wire.check_mac_interop."""
import hashlib
import io
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from .audit import process
from .codec import CLICK, LENGTH, Result, require

ROOT = Path(__file__).resolve().parent / 'results' / 'mac-interop'
RECEIVER = ROOT / 'receiver.pyz'
RECEIVER_SHA256 = '9f5e5c91b6f5133ce47c7e2342e33fdceb4243ee9ef0d3bdb4f56ae8627c92f8'


def check(stem, count):
    rows = json.loads((ROOT / (stem + '.json')).read_text())
    data = (ROOT / (stem + '.bin')).read_bytes()
    require(len(rows) == count, f'{stem}: wrong row count')
    hashes = process(io.BytesIO(data))['sha256']
    require(hashes == [row['sha256'] for row in rows], f'{stem}: input hashes differ')
    output = subprocess.run([sys.executable, '-I', '-u', str(RECEIVER)], input=data,
                            stdout=subprocess.PIPE, check=True, timeout=120)
    replies = io.BytesIO(output.stdout)
    clicks = 0
    for i, row in enumerate(rows):
        name = row['name']
        size, = LENGTH.unpack(replies.read(LENGTH.size))
        actual = Result.parse(replies.read(size))
        expected = Result.parse(bytes.fromhex(row['reply']))
        normalized = replace(actual, decode_us=expected.decode_us, model_us=expected.model_us)
        require(normalized == expected, f'{stem}: reply mismatch for {name}')
        if stem == 'buttons12':
            require((actual.code, actual.x, actual.y) == (CLICK, 90 + 8*i, 85),
                    f'{stem}: wrong synthetic click for {name}')
        clicks += actual.code == CLICK
    require(not replies.read(1), f'{stem}: unexpected trailing response')
    print(f'{stem}: {len(data)} bytes, {count} input hashes and non-timing replies matched, '
          f'{clicks} CLICK replies')


if __name__ == '__main__':
    require(hashlib.sha256(RECEIVER.read_bytes()).hexdigest() == RECEIVER_SHA256,
            'unexpected receiver package')
    check('mac47', 47)
    check('buttons12', 12)
