#!/usr/bin/env python3
"""Measure YOLOv5s and Qwen3 coexistence on one Zero 3W."""

import argparse
import csv
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRIX = ROOT.parent.parent
sys.path.insert(0, str(TRIX/'llm-a733'))
from probe import complete

NPU = Path('/sys/class/devfreq/3600000.npu')
THERMAL = Path('/sys/class/thermal')
MODEL_V = TRIX/'v35/yolov5s-quantized-outputs.nb'
FIXTURES = TRIX/'v34/stream-fixtures'
MODEL_L = TRIX/'ollama/models/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f'
SERVER = TRIX/'ollama/lib/ollama/llama-server'
PROMPTS = TRIX/'llm-a733/prompts.json'
BASE = 'http://127.0.0.1:18245'
NANO = 10**9
CASES = ('vision-free', 'vision-30', 'vision-15', 'llm', 'both-free', 'both-30', 'both-15')


def digest(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def temperatures():
    return {(p/'type').read_text().strip(): int((p/'temp').read_text())
            for p in THERMAL.glob('thermal_zone*')}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def kill(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def cooled():
    until = time.monotonic() + 125
    while max(temperatures().values()) > 65000:
        if time.monotonic() >= until:
            raise RuntimeError('board did not cool to the trial start limit')
        time.sleep(3)


def ready(server):
    try:
        with urllib.request.urlopen(BASE+'/health', timeout=1) as response:
            return json.load(response)['status'] == 'ok' and server.poll() is None
    except OSError:
        return False


def launch(name, command, path, jobs):
    dump(path/name.with_suffix('.argv.json'), command)
    with (path/name.with_suffix('.stdout')).open('w') as out, (path/name.with_suffix('.stderr')).open('w') as err:
        env = os.environ | {'LD_LIBRARY_PATH': '/opt/yolov5/lib'} if name.stem == 'vision' else None
        proc = subprocess.Popen(command, cwd=path, env=env, stdout=out, stderr=err)
    jobs.append(proc)
    return proc


def watch(path, jobs, done, failure, vision_active):
    with (path/'telemetry.jsonl').open('w') as log:
        while not done.is_set():
            try:
                temps = temperatures()
                hz = int((NPU/'cur_freq').read_text())
                row = {'ns':time.monotonic_ns(), 'temps_mC':temps, 'npu_hz':hz,
                       'cpu_khz':{p.parent.name:int(p.read_text()) for p in
                                  Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq')}}
                log.write(json.dumps(row)+'\n')
                log.flush()
                if max(temps.values()) >= 88000 or (vision_active and hz != 1008000000):
                    raise RuntimeError(f'thermal or clock guard tripped at {row}')
            except (OSError, RuntimeError, ValueError) as exc:
                failure.append(str(exc))
                for proc in list(jobs):
                    kill(proc)
                return
            done.wait(1)


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, (len(ordered)*fraction+99)//100-1)] if ordered else None


def vision_metrics(rows, base, rate, start, end):
    span = (end-start)/NANO
    if not span > 0:
        return None
    window = [r for r in rows if start <= r['offered_ns'] < end]
    complete = [r for r in window if r['end_ns'] <= end]
    ages = [(r['end_ns']-r['offered_ns'])/1e6 for r in complete]
    result = {'wall_s':span, 'delivered':len(complete), 'fps':len(complete)/span,
              'p50_age_ms':percentile(ages,50), 'p99_age_ms':percentile(ages,99)}
    if rate:
        first = max(0, ((start-base)*rate+NANO-1)//NANO)
        due = max(0, ((end-base)*rate+NANO-1)//NANO)
        count = max(0, due-first-1)
        on_time = sum(1 for r in window if first <= r['index'] < due-1 and
                      r['end_ns']-r['offered_ns'] <= NANO/rate)
        result.update(offered=count, missed=count-on_time, missed_pct=100*(count-on_time)/count if count else None)
    return result


def trial(path, name, first_prompt, prompts, vision_binary, hold):
    cooled()
    path.mkdir()
    vision = not name=='llm'
    language = name=='llm' or name.startswith('both-')
    rate = int(name.split('-')[-1]) if name.endswith(('-15','-30')) else 0
    jobs, failure, requests = [], [], []
    done = threading.Event()
    monitor = threading.Thread(target=watch,args=(path,jobs,done,failure,vision),daemon=True)
    monitor.start()
    try:
        if language:
            occupied = subprocess.check_output(['ss','-H','-ltn','sport = :18245'],text=True)
            if occupied.strip():
                raise RuntimeError('benchmark port occupied')
            llm = launch(Path('llm'), ['taskset','-c','6',str(SERVER),'--host','127.0.0.1','--port','18245',
                '-m',str(MODEL_L),'--parallel','1','-c','2048','-b','128','-ub','128','-fa','off',
                '-t','1','-tb','1','-dev','none','-ngl','0','--no-op-offload','--no-kv-offload'],path,jobs)
        if vision:
            detector = launch(Path('vision'), ['taskset','-c','7',str(vision_binary),str(MODEL_V),
                              str(FIXTURES),str(path),str(rate)],path,jobs)
        deadline = time.monotonic()+110
        while not ((not language or ready(llm)) and (not vision or (path/'ready').exists())):
            if failure or time.monotonic() >= deadline or any(j.poll() is not None for j in jobs):
                raise RuntimeError(f'workload failed readiness check {failure}')
            time.sleep(.3)
        if vision:
            (path/'go').touch()
            time.sleep(2)
        start = time.monotonic_ns()
        if language:
            i = 0
            while True:
                prompt = prompts[(first_prompt+i)%len(prompts)]
                payload = {'prompt':prompt,'n_predict':64 if not hold else 128,'temperature':0.0,
                           'seed':1234,'cache_prompt':False,'stream':True,'ignore_eos':True}
                began = time.monotonic_ns()
                result = complete(BASE, payload, path/f'request-{i:02d}.sse.jsonl')
                requests.append({'start_ns':began, 'end_ns':time.monotonic_ns(), 'request':payload, **result})
                dump(path/'requests.json',requests)
                i += 1
                if failure or any(j.poll() is not None for j in jobs):
                    raise RuntimeError(f'workload exited during the measurement {failure}')
                if not hold or time.monotonic_ns()-start >= hold*NANO:
                    break
                print(f'{path.name} request {i} complete',flush=True)
        else:
            time.sleep(25)
        end = time.monotonic_ns()
        if vision:
            (path/'stop').touch()
            if detector.wait(timeout=12):
                raise RuntimeError('vision returned a failure')
        if failure:
            raise RuntimeError(failure[0])
    finally:
        done.set()
        if vision and (path/'go').exists():
            (path/'stop').touch()
        for proc in jobs:
            kill(proc)
        monitor.join()

    result = {'condition':name,'vision_core':7 if vision else None,'llm_core':6 if language else None,
              'window_s':(end-start)/NANO}
    if vision:
        with (path/'frames.csv').open(newline='') as data:
            frames = [{k:int(v) for k,v in row.items()} for row in csv.DictReader(data)]
        base = int((path/'vision.stdout').read_text().split('schedule_start_ns=')[-1].split()[0])
        result['vision'] = vision_metrics(frames,base,rate,start,end)
        for request in requests:
            split = request['start_ns'] + int(request['ttft_s']*NANO)
            request['vision_prefill'] = vision_metrics(frames,base,rate,request['start_ns'],split)
            request['vision_decode'] = vision_metrics(frames,base,rate,split,request['end_ns'])
        if requests:
            dump(path/'requests.json',requests)
    if requests:
        result['llm'] = {'requests':len(requests),'ttft_s':statistics.median(x['ttft_s'] for x in requests),
                         'prefill_tok_s':sum(x['timings']['prompt_n'] for x in requests)*1000/
                                         sum(x['timings']['prompt_ms'] for x in requests),
                         'decode_tok_s':sum(x['timings']['predicted_per_second']*x['timings']['predicted_ms'] for x in requests)/
                                         sum(x['timings']['predicted_ms'] for x in requests)}
    dump(path/'result.json',result)
    print(f'{path.name} {json.dumps(result)}',flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    out = args.directory.resolve()
    out.mkdir()
    binary = out/'vision'
    subprocess.run(['g++','-O3','-std=c++17','-I',str(TRIX/'v35'),str(ROOT/'vision.cpp'),
                    '-lNBGlinker','-o',str(binary)],check=True)
    files=[MODEL_V,MODEL_L,SERVER,PROMPTS,TRIX/'v35/direct-runner.cpp',ROOT/'vision.cpp',Path(__file__),binary]
    hashes = {str(path):digest(path) for path in files}
    if hashes[str(MODEL_V)] != 'a29d8519a668a4bfee859ecf8dae45418ee4403a2ae326a97c187e84fbac9720' or \
            hashes[str(MODEL_L)] != MODEL_L.name.removeprefix('sha256-'):
        raise RuntimeError('model hash mismatch')
    dump(out/'hashes.json',hashes | {'vision_fixtures': {f.name:digest(f) for f in sorted(FIXTURES.glob('*.bin'))}})
    prompts = json.loads(PROMPTS.read_text())
    rows = []
    if args.smoke:
        trial(out/'smoke-30','both-30',0,prompts,binary,0)
        return
    for repeat in range(3):
        offset = repeat * 2
        for name in CASES[offset:]+CASES[:offset]:
            row = trial(out/f'r{repeat+1}-{name}',name,repeat,prompts,binary,0)
            rows.append(row | {'repeat':repeat+1})
            dump(out/'screening.json',rows)
    final = trial(out/'endurance-30','both-30',0,prompts,binary,600)
    dump(out/'endurance.json',final)


if __name__ == '__main__':
    def interrupt(_signal, _frame):
        raise KeyboardInterrupt('coexistibility benchmark interrupted')

    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    main()
