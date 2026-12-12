#!/usr/bin/env python3
"""Record local llama.cpp SSE generation with fixed prompts and budgets."""

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path


def complete(base, request, path):
    payload = json.dumps(request).encode()
    output = []
    timings = None
    first = None
    started = time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(
            base + '/completion', payload, {'Content-Type': 'application/json'}), timeout=240) as response:
        with path.open('w', encoding='utf-8') as rows:
            for line in response:
                arrival = time.monotonic()-started
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                message = json.loads(data)
                if message.get('error'):
                    raise RuntimeError(message['error'])
                rows.write(json.dumps({'elapsed_s':arrival,'data':message},ensure_ascii=False)+'\n')
                if content := message.get('content'):
                    if first is None:
                        first = arrival
                    output.append(content)
                if message.get('timings'):
                    timings = message['timings']
    if first is None or not timings:
        raise RuntimeError('completion did not return visible output and timing fields')
    if request['ignore_eos'] and timings['predicted_n'] != request['n_predict']:
        raise RuntimeError(f'decode budget mismatch: {timings}')
    return {'ttft_s':first,'wall_s':time.monotonic()-started,'timings':timings,'text':''.join(output)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('port',type=int)
    p.add_argument('prompts',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--tokens',type=int,default=128)
    p.add_argument('--natural-stop',action='store_true')
    a=p.parse_args()
    base=f'http://127.0.0.1:{a.port}'
    a.directory.mkdir()
    prompts=json.loads(a.prompts.read_text(encoding='utf-8'))
    ready=time.monotonic()+90
    while True:
        try:
            with urllib.request.urlopen(base+'/health',timeout=2) as response:
                if json.load(response).get('status')=='ok':
                    break
        except OSError:
            pass
        if time.monotonic()>ready:
            raise RuntimeError('local server did not become ready')
        time.sleep(0.5)
    results=[]
    measured=time.monotonic()
    for i in range(10000):
        request={'prompt':prompts[i%len(prompts)],'n_predict':a.tokens,'temperature':0.0,'seed':1234,
                 'cache_prompt':False,'stream':True,'ignore_eos':not a.natural_stop}
        r=complete(base,request,a.directory/f'{i:03d}.sse.jsonl')
        results.append({'request':request,**r})
        (a.directory/'requests.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
        print(f"{i+1}: PP={r['timings']['prompt_per_second']:.3f} | TG={r['timings']['predicted_per_second']:.3f} | TTFT={r['ttft_s']:.3f}s",flush=True)
        if len(results)>=a.repeats and time.monotonic()-measured>=a.seconds:
            break
    samples=[x['timings'] for x in results]
    summary={'requests':len(samples),'wall_s':time.monotonic()-measured,
             'ttft_median_s':statistics.median(x['ttft_s'] for x in results),
             'prefill_tok_s':1000*sum(x['prompt_n'] for x in samples)/sum(x['prompt_ms'] for x in samples),
             'decode_tok_s':1000*sum(x['predicted_n'] for x in samples)/sum(x['predicted_ms'] for x in samples),
             'end_to_end_generated_tok_s':sum(x['predicted_n'] for x in samples)/sum(x['wall_s'] for x in results),
             'generated_tokens':sum(x['predicted_n'] for x in samples)}
    (a.directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
