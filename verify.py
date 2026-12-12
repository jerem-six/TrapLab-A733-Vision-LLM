#!/usr/bin/env python3
"""Check the release tree and archived results without running workloads."""

import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))

from analyze import aggregate


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    require(__debug__, 'Run without Python optimization to enable evidence assertions.')
    manifest = ROOT / 'SHA256SUMS'
    for line in manifest.read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT), f'Invalid path: {name}')
        require(path.is_file() and file_hash(path) == expected, f'Hash mismatch: {name}')

    evidence = ROOT / 'coexist-20261212'
    hashes = json.loads((evidence / 'hashes.json').read_text())
    recorded_source = {Path(path).name: digest for path, digest in hashes.items()}
    for name in ('run.py', 'vision.cpp', 'direct-runner.cpp', 'prompts.json'):
        require(file_hash(ROOT / 'source' / name) == recorded_source[name], f'Original source mismatch: {name}')
    require(len(hashes['vision_fixtures']) == 88, 'Expected 88 fixture hashes.')

    summary = aggregate(evidence)
    recorded = json.loads((evidence / 'verified-summary.json').read_text())
    require(summary == recorded, 'Recomputed aggregate differs from the archived summary.')
    require(len(summary['modes']) == 7, 'Expected seven screening conditions.')
    for mode in ('both-free', 'both-30', 'both-15'):
        require(summary['modes'][mode]['llm']['identical_token_sequences'] == 3,
                f'Token comparison mismatch: {mode}')

    end = summary['endurance']
    vision = end['vision']
    llm = end['llm']
    require(vision['delivered'] == 19194 and vision['offered'] == 19194 and vision['missed'] == 332,
            'Endurance frame counts differ from the reported result.')
    require(f"{vision['delivered'] / end['window_s']:.2f}" == '30.00', 'FPS claim mismatch.')
    require(f"{vision['missed'] / vision['offered']:.2%}" == '1.73%', 'Deadline miss claim mismatch.')
    require(f"{end['window_s']:.2f}" == '639.81', 'Endurance duration claim mismatch.')
    require(f"{llm['decode_tok_s']:.3f}" == '2.235', 'Decode claim mismatch.')
    require(llm['generated_tokens'] == 1280 and llm['matching_64_token_prefixes'] == 10,
            'Endurance token comparison mismatch.')
    require(f"{llm['generated_tokens'] / end['window_s']:.3f}" == '2.001',
            'Window-wide generation claim mismatch.')
    print('PASS: 21 screening trials, endurance, checksums, output checks and headline claims.')


if __name__ == '__main__':
    main()
