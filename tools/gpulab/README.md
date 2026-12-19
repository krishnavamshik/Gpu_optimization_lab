# gpulab

Write CUDA / C / C++ / Python on the laptop, press a button, it runs on devkit-five
(Jetson Orin, CUDA 12.6, sm_87) and the output comes back.

## Start it

- App menu → **gpulab**, or `tools/gpulab/gpulab.py ui` → opens http://127.0.0.1:8765
- Pick or create a program on the left, press **▶ Run on devkit-five** (Ctrl+Enter). Ctrl+S saves.
- From VS Code: open this folder, open a program, **Ctrl+Shift+B**.
- From a terminal: `tools/gpulab/gpulab.py run programs/03_matmul_tiled.cu --nsys -- 2048`

## What a run does

1. **Compiles on the laptop** in the `gpulab-cross:cuda12.6` container (`toolchain/Dockerfile`:
   Ubuntu 22.04 + CUDA 12.6 cross-compiler for aarch64, the same OS as the device).
   `.cu` → `nvcc -arch=sm_87`, `.cpp` → `g++ -std=c++17`, `.c` → `gcc`. Nothing is compiled on the devkit.
   Python is not compiled; it runs with the device's `python3` (3.10 + numpy 1.26).
2. Copies the result to `~/gpulab/runs/<run-id>/` on the device and runs it there, streaming output live.
3. Copies back every file the program wrote, then deletes the remote folder.

Everything lands in `results/<run-id>/`: `log.txt`, `run.json` (exit code, timings, GPU %),
`tegrastats.log`, and `files/` (whatever the program wrote, e.g. `report.nsys-rep`).

## Programs

A program is **one file** in `programs/` or **one folder** in `programs/` (every `.cu/.cpp/.c` in the folder
becomes one binary; data files in the folder are copied next to it). Settings go in the source:

```c
// gpulab: args 4096 16        default arguments (the args box overrides)
// gpulab: flags -lcublas      extra compiler/linker flags (-lcurand, -lcufft, -lcusparse, ...)
// gpulab: timeout 300         seconds before it is killed (default 120)
#  gpulab: main train.py       Python folders: which file to run (default main.py)
```

Examples, in learning order: `01_device_query` → `02_vector_add` → `03_matmul_tiled` → `04_cublas_sgemm`
→ `05_multi_file` (folder project + unified memory + output file).

## Options

- **nsys**: profiles with Nsight Systems. The kernel / memcpy summary is printed in the log, and
  `files/report.nsys-rep` opens in Nsight Systems on the laptop.
- **GPU %**: samples `tegrastats` every 250 ms and logs GPU busy % before and during the run.
  Other programs on the device can share this GPU. If "before" isn't ~0%, your timings include contention.

## Config

`config.json`: hosts to try (Tailscale first, then LAN), CUDA arch, timeout, port.
`login.json` (not in git): `{"user": "...", "password": "..."}` for the device.
