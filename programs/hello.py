# Python runs as-is on the device (python3 3.10, numpy 1.26 — no CuPy/PyTorch there yet).
# Files it writes in its working folder are copied back to results/<run>/files/.
import platform
import time

import numpy as np

print("hello from", platform.node(), platform.machine(), "python", platform.python_version())
a = np.random.rand(1024, 1024).astype(np.float32)
t = time.perf_counter()
for _ in range(5):
    a @ a
ms = (time.perf_counter() - t) / 5 * 1e3
print(f"numpy 1024x1024 matmul on the CPU: {ms:.1f} ms  ({2 * 1024**3 / ms / 1e6:.1f} GFLOP/s)")
np.savetxt("numpy_out.txt", a[:4, :4], fmt="%.3f")
print("wrote numpy_out.txt")
