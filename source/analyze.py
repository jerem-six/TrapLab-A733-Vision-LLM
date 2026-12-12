#!/usr/bin/env python3
"""Verify and aggregate archived coexistence results."""

import argparse
import hashlib
import json
import statistics
from itertools import groupby
from pathlib import Path


def median(items, key):
    return statistics.median(r[key] for r in items)


def tokens(path):
    events = (json.loads(line)['data'] for line in path.read_text().splitlines())
    return [token for event in events for token in event.get('tokens', [])]


def aggregate(path):
    rows = json.loads((path/'screening.json').read_text())
    assert len(rows) == 21
    reference = (path/'r1-vision-free/references.txt').read_bytes()
    assert len(reference.splitlines()) == 88
    vision_modes = [r for r in rows if 'vision' in r]
    for row in vision_modes:
        label = f'r{row["repeat"]}-{row["condition"]}'
        assert (path/label/'references.txt').read_bytes() == reference

    modes = {}
    for name, group in groupby(sorted(rows,key=lambda row:row['condition']),key=lambda row:row['condition']):
        trials = list(group)
        assert {r['repeat'] for r in trials} == {1,2,3}
        result = {'trials':3}
        if 'vision' in trials[0]:
            v = [r['vision'] for r in trials]
            result['vision'] = {'fps':median(v,'fps'),'p99_age_ms':median(v,'p99_age_ms'),
                                'individual_fps':[x['fps'] for x in v]}
            if 'missed' in v[0]:
                missed = sum(x['missed'] for x in v)
                offered = sum(x['offered'] for x in v)
                result['vision'].update(missed=missed, offered=offered, missed_pct=100*missed/offered)
        if 'llm' in trials[0]:
            result['llm'] = {k:median([r['llm'] for r in trials],k)
                             for k in ('ttft_s','prefill_tok_s','decode_tok_s')}
            same = 0
            phases = {'prefill':[],'decode':[]}
            for row in trials:
                base = path/f'r{row["repeat"]}-llm'
                current = path/f'r{row["repeat"]}-{name}'
                control = json.loads((base/'requests.json').read_text())[0]
                request = json.loads((current/'requests.json').read_text())[0]
                assert control['request'] == request['request']
                assert control['timings']['cache_n'] == request['timings']['cache_n'] == 0
                assert control['timings']['prompt_n'] == request['timings']['prompt_n']
                expected = tokens(base/'request-00.sse.jsonl')
                output = tokens(current/'request-00.sse.jsonl')
                assert len(expected) == len(output) == 64
                same += expected == output
                if 'vision' in row:
                    for phase in phases:
                        phases[phase].append(request[f'vision_{phase}'])
            result['llm']['identical_token_sequences'] = same
            if phases['prefill']:
                result['phases'] = {phase:{
                    'vision_fps':median(values,'fps'),
                    'vision_p99_age_ms':median(values,'p99_age_ms'),
                } for phase,values in phases.items()}
        modes[name] = result

    end = json.loads((path/'endurance.json').read_text())
    assert end['window_s'] >= 600
    assert (path/'endurance-30/references.txt').read_bytes() == reference
    endurance_requests = json.loads((path/'endurance-30/requests.json').read_text())
    assert len(endurance_requests) == end['llm']['requests']
    matching_prefixes = 0
    for index, request in enumerate(endurance_requests):
        control_path = path/f'r{index%3+1}-llm'
        control = json.loads((control_path/'requests.json').read_text())[0]
        assert request['request'] == (control['request'] | {'n_predict':128})
        assert request['timings']['cache_n'] == 0
        output = tokens(path/f'endurance-30/request-{index:02d}.sse.jsonl')
        assert len(output) == 128
        matching_prefixes += output[:64] == tokens(control_path/'request-00.sse.jsonl')
    end['llm'].update(generated_tokens=128*len(endurance_requests),
                      matching_64_token_prefixes=matching_prefixes)
    end['peak_c'] = max(max(json.loads(line)['temps_mC'].values())
                        for line in (path/'endurance-30/telemetry.jsonl').read_text().splitlines())/1000
    for trial in (*path.glob('r[123]-*'),path/'endurance-30'):
        tele = [json.loads(line) for line in (trial/'telemetry.jsonl').read_text().splitlines()]
        assert tele and max(max(row['temps_mC'].values()) for row in tele) < 88000
        if (trial/'frames.csv').exists():
            assert all(row['npu_hz'] == 1008000000 for row in tele)
    return {'modes':modes,'endurance':end,'detection_references_sha256':hashlib.sha256(reference).hexdigest()}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    summary=aggregate(args.path)
    (args.path/'verified-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
