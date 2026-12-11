# cufc — CUDA Form Compiler

**cufc** is a Python form compiler that translates [UFL](https://github.com/FEniCS/ufl) variational forms into register-aware, GPU-optimized CUDA kernels for matrix-free, GPU-resident finite element solves with **PETSc `MatShell` (`VECCUDA`)**.

## Quickstart (`uv`)

Choose the CUDA extra matching your NVIDIA driver / CUDA major version (`cu12` or `cu13`):

```bash
# CUDA 12
uv sync --extra cu12

# CUDA 13
uv sync --extra cu13
```

To also link against a local CUDA-enabled PETSc installation (Step 5+):

```bash
PETSC_DIR=/path/to/petsc PETSC_ARCH=arch-linux-c-opt uv pip install --no-build-isolation petsc4py
```

Run tests and linters:

```bash
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## Documentation

- [Architecture & Roadmap](docs/architecture.md)
- [FFCx vs. cufc](docs/ffcx.md)
- [UFL Symbolic Pipeline](docs/ufl.md)
- [CUDA Matrix-Free Strategies](docs/cuda.md)
- [PETSc MatShell Integration](docs/petsc_matshell.md)
- [Testing, Telemetry & Auto-Tuning](docs/testing_and_profiling.md)
- [CUDA & PETSc CLI Profiling Guide](docs/profiling.md)
