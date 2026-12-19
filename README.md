# GPU optimization lab

My CUDA and GPU optimization practice code, kept in sync between two laptops.

```
programs/        all CUDA / C / C++ / Python code, shared by both machines
tools/windows/   run.bat for the Windows laptop with the NVIDIA GPU
tools/gpulab/    gpulab, for the Linux laptop with no GPU: cross-compiles and runs on the Jetson (see its README)
```

## Windows laptop (local GPU)

    .\run                        # builds and runs programs\main.cu
    .\run programs\other.cu      # builds and runs another file

Needs the CUDA Toolkit and Visual Studio C++ Build Tools. In VS Code, Ctrl+Shift+B runs the open file.

## Linux laptop (gpulab -> Jetson)

See `tools/gpulab/README.md`. Create `tools/gpulab/login.json` (`{"user": "...", "password": "..."}`; it is gitignored).
In VS Code, Ctrl+Shift+B runs the open file on the Jetson.

## Keeping the two in sync

    git pull --rebase     # before starting
    git add -A && git commit -m "..." && git push    # when done

Only `programs/` is shared code. `results/`, `login.json`, `out/` and build artifacts are gitignored.
Put benchmark numbers worth keeping in the commit message or the program's header comment.
