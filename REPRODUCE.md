# Reproduction

Run the offline reviewer first. It requires Python 3.11 or newer and works from the extracted release directory.

```sh
python3 verify.py
```

## Board and external artifacts

The recorded configuration used Orange Pi 1.0.2 Trixie (Debian 13.6), kernel `6.6.98-sun60iw2`, VIPLite `2.0.3.2-AW-2024-08-30`, GCC 14.2.0 and Python 3.13.5. Vision used the NPU at 1008 MHz and CPU core 7. Qwen3 used CPU core 6 with one inference thread and one prompt-processing thread. See [BOARD.txt](BOARD.txt) and the [artifact and input hashes](coexist-20261212/hashes.json).

Use an A733 board with the matching VIPLite development headers and runtime libraries installed. The build links `libNBGlinker` and the run uses libraries under `/opt/yolov5/lib`. The selected cores and loopback port 18245 must be available. Use the existing 1008 MHz operating point and keep the board's thermal protections enabled. The harness requires 65°C or cooler at trial start and stops the run if a monitored zone reaches 88°C or a vision trial's sampled NPU clock leaves 1008 MHz.

From the extracted release directory on the board, place the code in a fresh or separately prepared `~/trix` tree. The code expects the following relative paths.

| Packaged file or external asset | Path under `~/trix` |
| --- | --- |
| `source/run.py`, `source/vision.cpp` | `scripts/coexist/` |
| `source/probe.py`, `source/prompts.json` | `llm-a733/` |
| `source/direct-runner.cpp` | `v35/direct-runner.cpp` |
| V35 NBG | `v35/yolov5s-quantized-outputs.nb` |
| 88 prepared 640 × 640 RGB inputs | `v34/stream-fixtures/000.bin` through `087.bin` |
| Ollama's bundled llama.cpp server | `ollama/lib/ollama/llama-server` |
| Exact Qwen3 4B Thinking 2507 Q4_K_M GGUF | `ollama/models/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f` |

For V35 model export and fixture preparation, use the authorized vendor assets and the linked v35.0.1 instructions. Match every artifact and fixture hash before comparison. A build or regenerated asset with a different hash is a distinct configuration. [V35 reproduction instructions](https://github.com/jerem-six/TrapLab-A733/blob/v35.0.1/REPRODUCE.md) · [Redistribution scope](REDISTRIBUTION.md)

## Replay

On the board as an ordinary user, run the original harness against a new evidence directory.

```sh
cd ~/trix
python3 -u scripts/coexist/run.py evidence/coexist-reproduction
```

The harness compiles the paced runner with `g++ -O3 -std=c++17` and launches the seven modes in rotated order for three repeats, followed by the 30 FPS concurrent endurance trial. The LLM uses a 2,048-token context, 128-token batch and microbatch, greedy sampling with seed 1234, prompt cache disabled and CPU execution. See `*.argv.json` and `requests.json` in the evidence for the full runtime and request configurations. Screening requests generate 64 tokens. Endurance requests generate 128 tokens and rotate through the same three prompts. Prompt processing, time to first visible token and generated-token throughput are reported separately.

To summarize a replay after it completes, run `python3 source/analyze.py /path/to/coexist-reproduction` from the extracted release directory. Use a separate replay tree so the original evidence remains byte-for-byte intact.
