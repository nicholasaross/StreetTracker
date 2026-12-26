"""Off-device post-processing of closed sessions: plate reads, DVSA labels,
the make / colour / body-type classifiers, and the per-vehicle and
per-person views.

Each command reads a session's folder and writes files of its own beside the
device's. Only ``dvsa-apply`` writes onto the records themselves.
"""

# Plain `sys`, not an alias: mypy only recognises the platform guard below
# (and skips the Windows-only `os.add_dll_directory`) in this exact spelling.
import sys

if sys.platform == "win32":
    # PyTorch's Windows cu126 wheels bundle the CUDA 12.6 runtime + cuDNN 9
    # DLLs under `torch/lib/`. ONNX Runtime's CUDAExecutionProvider needs
    # those DLLs on Windows' loader search path, but it only inspects PATH
    # plus directories registered via `os.add_dll_directory`. Register
    # torch's lib dir before any analysis module triggers an ORT session
    # so the CUDA EP loads instead of falling back to CPU.
    import os as _os

    try:
        import torch as _torch

        _torch_lib = _os.path.join(_os.path.dirname(_torch.__file__), "lib")
        if _os.path.isdir(_torch_lib):
            _os.add_dll_directory(_torch_lib)
    except ImportError:
        pass
