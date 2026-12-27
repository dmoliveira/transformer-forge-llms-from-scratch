# Source from the repository root after activating the Python environment.
export LIBTORCH_USE_PYTORCH=1
forge_torch_lib="$(python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "lib")')"
export DYLD_LIBRARY_PATH="$forge_torch_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="$forge_torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
