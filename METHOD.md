# Zero 3W vision and Qwen3 coexistence

The benchmark asks whether an Orange Pi Zero 3W can process a **30 FPS stream of prepared frames** while responding with Qwen3 4B. It reports both average delivery rate and missed frame deadlines. A frame counts as late if its detection finishes more than one frame period after its scheduled arrival.

## Workloads

- Vision uses the previously measured V35 YOLOv5s NBG and the same 88 prepared 640 × 640 RGB fixtures. The separate pacing harness reuses V35 input packing, VIP dispatch, output decoding, NMS and expected detection checks. It submits one frame at a time using a single slot. The earlier V35 publication used a pipelined runner.
- The LLM uses the exact Qwen3 4B Thinking 2507 Q4_K_M GGUF, Ollama's bundled llama.cpp server, the original three prompts, greedy sampling, a 2,048-token context and prompt cache disabled. Screening uses a fixed 64-token output budget. The endurance run uses 128 tokens per request and rotates through the same prompts until the measurement window exceeds ten minutes.
- Vision stays pinned to A76 core 7 and the LLM to A76 core 6 in every condition where the respective workload is present. Vision uses the existing 1008 MHz operating point. Runs start at or below 65°C and stop if any monitored thermal zone reaches 88°C.

## Measurement

The seven screening conditions are vision alone at each of the three offered rates, Qwen3 alone, and both together at each offered rate. The rates are uncapped, 30 FPS, and 15 FPS. Each condition has three repeats. Vision-only cases are measured for 25 seconds. Concurrent screening covers the fixed-length LLM request. Model setup, loading, detection reference preparation and the initial two seconds of vision are outside the measurement window.

The capped scheduler releases frames at a fixed cadence. If more than one released frame is pending, it advances to the newest frame so a backlog does not hide stale results. A skipped frame counts as missing its deadline. Report detection completion time relative to the scheduled frame arrival and mark the last partial-period frame as censored for deadline accounting. Vision timing excludes live capture, decoding and letterboxing, display and network transport.

The LLM client records time to first visible token, server prompt and decode rates, and raw streaming events. For the concurrent case, the client-side interval up to the first visible token is the prefill window used to contextualize vision results. That interval includes request and first-token overhead. It differs from the server's internal prompt-only timer.

Endurance decode throughput is generated tokens divided by the sum of the server's decode intervals. Overall generation throughput uses the same generated-token count divided by the full wall-clock measurement window, which includes prompt processing and request overhead.

The benchmark keeps each model and its artifacts fixed. It can measure workload interference on this setup. It does not isolate a particular DDR, cache or kernel scheduling mechanism or establish detection accuracy equivalence between the stock and V35 models.

## Reproduction

The board tree is rooted at `~/trix`. The harness expects `scripts/coexist/{run.py,vision.cpp}`, `v35/{direct-runner.cpp,yolov5s-quantized-outputs.nb}`, `v34/stream-fixtures/`, `llm-a733/{probe.py,prompts.json}` and the exact server and model paths in `run.py`. Match the model, runner and fixture hashes in the archived `hashes.json`. Obtain third-party assets and the VIP runtime through authorized channels. See the [V35 release and redistribution notes](https://github.com/jerem-six/TrapLab-A733/releases/tag/v35.0.1).

Run on the board as an ordinary user with the NPU already at the measured 1008 MHz operating point, Python 3.11+, the C++ compiler and `libNBGlinker` installed, cores 6 and 7 available, and the loopback benchmark port 18245 free. Use a fresh evidence directory for each run.

```sh
cd ~/trix
python3 -u scripts/coexist/run.py evidence/coexist-reproduction
```

To aggregate the raw logs offline, run `python source/analyze.py coexist-20261212` from the extracted evidence package. The `*.argv.json` files capture every launched workload command. The per-trial frame CSVs and SSE JSONL contain delivery timestamps and generated token IDs. The telemetry logs record clocks and temperatures approximately once per second.
