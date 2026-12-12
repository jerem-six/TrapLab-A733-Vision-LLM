# TrapLab A733 Vision and Qwen3 Coexistence Benchmark

**30.00 delivered FPS alongside Qwen3 4B at 2.235 generated tokens/sec during decode** on an Orange Pi Zero 3W (Allwinner A733). The endurance window lasted **639.81 seconds**, with **2.001 generated tokens/sec across the full window**. Vision missed **332 of 19,194 frame deadlines (1.73%)**. The p99 time from scheduled frame arrival to detection completion was 34.15 ms against a 33.33 ms deadline.

The NPU ran TrapLab V35 YOLOv5s on prepared 640 × 640 RGB frames. The CPU ran Qwen3 4B Thinking 2507 Q4_K_M. The study measures how much decode throughput a vision cap recovers and how often detections miss their deadlines under shared load.

## Screening results

Three matched trials per condition, 21 total. Rates, p99 completion age and time to first token are medians of trial results. Deadline misses are pooled counts. Uncapped vision has no scheduled frame deadline.

| Mode | Delivered FPS | p99 age | Missed deadlines | Prefill tok/s | Decode tok/s | First token |
|---|---:|---:|---:|---:|---:|---:|
| Vision alone, uncapped | 51.60 | 20.34 ms | — | — | — | — |
| Vision alone, 30 FPS cap | 30.00 | 20.65 ms | 0 / 2,247 | — | — | — |
| Vision alone, 15 FPS cap | 15.00 | 20.55 ms | 0 / 1,122 | — | — | — |
| Qwen3 alone | — | — | — | 5.76 | 2.517 | 5.73 s |
| Both, vision uncapped | 46.43 | 31.89 ms | — | 5.36 | 2.057 | 6.16 s |
| Both, 30 FPS cap | 29.99 | 31.93 ms | 10 / 3,207 | 5.51 | 2.227 | 6.00 s |
| Both, 15 FPS cap | 15.00 | 27.37 ms | 0 / 1,512 | 5.59 | 2.384 | 5.92 s |

The 30 FPS cap improved decode throughput by **8.2%** over the uncapped concurrent condition. The 15 FPS cap delivered the highest concurrent decode rate and met all 1,512 observed 66.67 ms deadlines during screening. Endurance testing covered the 30 FPS cap only.

## Endurance and output checks

The 30 FPS endurance run delivered 19,194 frames and generated 1,280 tokens across ten requests. The 2.235 tok/s decode rate uses the sum of the server's timed decode intervals. Dividing 1,280 generated tokens by the full 639.81-second wall-clock window yields approximately 2.001 tok/s, including prompt processing and request overhead. Median time to first visible token was 5.99 s. Prefill averaged 5.59 prompt tokens/sec. The sampled NPU clock held at 1008 MHz, peak monitored temperature was 76.82°C, and the run completed without crashes or a thermal or clock guard trip.

The runner checked each processed frame's decoded detection hash against its fixture reference. All 88 V35 reference hashes agreed across conditions. All nine concurrent screening responses matched their paired standalone 64-token sequences. All ten endurance responses matched the first 64 tokens of the corresponding standalone response.

## Scope and limitations

The 1.73% miss rate rules out a hard real-time guarantee from this evidence. Vision timing begins with prepared frames and covers a single in-flight inference, including input packing, inference, output decoding and postprocessing. Live capture, video decode, resizing and display are outside the measurement. The [original V35 benchmark](https://github.com/jerem-six/TrapLab-A733/releases/tag/v35.0.1) used a pipelined runner. The language model ran on the CPU throughout. These results establish performance and output agreement for the measured configuration, 88 fixtures and three prompts. General model accuracy equivalence, live camera performance and the underlying cause of resource contention remain unverified.

## Review and reproduce

- [METHOD.md](METHOD.md) documents the workloads and timing protocol. [REPRODUCE.md](REPRODUCE.md) gives the board setup and replay commands. [BOARD.txt](BOARD.txt) captures system and runtime details.
- [Screening matrix](coexist-20261212/screening.json), [endurance result](coexist-20261212/endurance.json), [artifact hashes](coexist-20261212/hashes.json), and [verified summary](coexist-20261212/verified-summary.json) link to the recorded results. Per-trial directories retain frame CSVs, token SSE JSONL, telemetry, workload arguments and process logs.
- Run `python verify.py` from the extracted ZIP with Python 3.11 or newer. It checks the file manifest, packaged-source hashes and recorded results offline without board or model access.
- The [MIT License](LICENSE) covers original TrapLab-owned code and documentation. [REDISTRIBUTION.md](REDISTRIBUTION.md) defines the third-party exclusions and provides upstream references.
