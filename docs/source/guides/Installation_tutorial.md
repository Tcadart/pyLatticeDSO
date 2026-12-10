# 📘 Installation Guide

## Overview
Use Conda for the full toolkit, including FEniCSx. The [locked uv environment](#locked-design-environment-with-uv)
supports lattice design and relative-density surrogate tests.

---

## 1. Prerequisites
- Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/).  
- Linux is recommended for full compatibility with FEniCSx and Gmsh.  
- ⚠️ **The simulation module (`pyLatticeSim`) requires Linux (e.g. Ubuntu) or macOS.** Windows users must go through WSL2, see [Windows users](#412-windows-users-wsl2).  

---

## 2. Create a Conda Environment
We recommend Python **3.12** for compatibility with FEniCSx and PyEmbree.  

```bash
conda create -n pyLatticeDSO python=3.12
conda activate pyLatticeDSO
```

---

## 3. Install Core Dependencies
Install the core package and its main dependencies using `pip`
```bash
pip install -e .
```
This will install the core dependencies:
- `numpy`
- `matplotlib`
- `colorama`
- `joblib`
- `pytest`
- `gmsh`
- `sympy`

---

## 4. Install Optional Dependencies
### 4.1. Simulation (FEniCSx-based)
The simulation backend relies on [FEniCSx](https://fenicsproject.org/).
Use conda-forge for the matching DOLFINx and `dolfinx_mpc` builds:
```bash
conda install -c conda-forge fenics-dolfinx=0.9.0 dolfinx_mpc
```
This will install:
- `dolfinx`
- `ufl`
- `basix`
- `petsc4py`
- `dolfinx_mpc`

The pinned environment provides a consistent build of DOLFINx, PETSc and MPI.

#### 4.1.1. Linux / Ubuntu only
`dolfinx_mpc` depends on PETSc, which is not available for Windows on conda-forge. The simulation part of the code must therefore be run on **Linux (e.g. Ubuntu)** or macOS. The design and mesh parts (`pyLatticeDesign`) work on Windows.

#### 4.1.2. Windows users (WSL2)
On Windows, install Ubuntu through WSL2 (Windows Subsystem for Linux) and run the simulation inside it:

1. Install WSL2 with Ubuntu. Open **PowerShell as administrator**, run the command below, then restart the computer:
   ```powershell
   wsl --install -d Ubuntu
   ```
   On first launch, Ubuntu asks you to create a Linux username and password.

2. In the Ubuntu terminal, install Miniforge (a conda distribution that uses conda-forge by default):
   ```bash
   wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3-Linux-x86_64.sh
   source ~/.bashrc
   ```

3. Get the code. You can either clone the repository inside the Linux file system (faster), or reach your Windows files through `/mnt/c/...`:
   ```bash
   git clone <repository-url> ~/pyLatticeDSO
   cd ~/pyLatticeDSO
   # or: cd "/mnt/c/Users/<user>/path/to/pyLatticeDSO"
   ```

4. Create the environment and install everything:
   ```bash
   conda create -n pyLatticeDSO -c conda-forge python=3.12 fenics-dolfinx=0.9.0 dolfinx_mpc=0.9 mpich
   conda activate pyLatticeDSO
   pip install -e .
   ```

5. (Optional) To edit and run the code from VS Code, install the **WSL** extension, then run `code .` from the Ubuntu terminal.

Alternatively, a ready-to-use Docker image with FEniCSx and `dolfinx_mpc` is available:
```bash
docker run -it -v "$(pwd):/root/shared" ghcr.io/jorgensd/dolfinx_mpc:v0.9.0
```

### 4.2. Mesh Operation Dependencies
For **mesh trimming and ray intersection operations**, additional geometry libraries are required.
It is recommended to install them via conda-forge for proper native support:
```bash
conda install -c conda-forge trimesh rtree pyembree libspatialindex
```
This will install:
- `trimesh` - geometry and ray operations
- `rtree` - spatial indexing (requires `libspatialindex`)
- `pyembree` - high-performance ray tracing backend

---

## 5. Optional: Verify Installation
After installation, test your setup:
```bash
python -c "import pyLatticeDesign, pyLatticeSim, pyLatticeOpti; print('pyLattice installed successfully')"
```

To check optional modules:
```bash
# Simulation check
python -c "import dolfinx; print('FEniCSx OK')"

# Mesh operation check
python -c "import trimesh, rtree; print('Trimesh & Rtree OK')"
```

Then run the test suite (the simulation tests are skipped when FEniCSx is not installed):
```bash
pytest -v
```
The exact tested versions are pinned in `environment.yml` (`conda env create -f environment.yml`), see
[Reproducibility](Reproducibility.md).

---

## 6. Example Usage
Run the design example from the repository root:
```bash
python examples/design/simple_BCC_plot.py
```

## Locked design environment with uv

[uv](https://docs.astral.sh/uv/) resolves Python dependencies and synchronizes a virtual environment from a lockfile.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root.
The uv workflow was validated on Ubuntu 24.04 (x86-64) with Python 3.10, 3.11 and 3.12. The Gmsh wheel requires native
graphics libraries even when running headless.

```bash
sudo apt-get update && sudo apt-get install -y libglu1-mesa libxcursor1 libxinerama1 libxft2
uv sync --project tools/uv --locked
uv run --project tools/uv --locked python examples/design/simple_BCC_plot.py
uv run --project tools/uv --locked pytest -v -rs
```

| Workflow | Locked uv environment | Conda `environment.yml` |
|---|---|---|
| `pyLatticeDesign` lattice generation, plots and Gmsh meshing | Validated | Validated |
| `pyLatticeSim` numerical helpers used by the tests | Validated | Validated |
| `pyLatticeSim` FEniCSx solvers and homogenization | Use Conda | Validated |
| `pyLatticeOpti` relative-density surrogate evaluation | Validated, with model version warnings | Validated, with model version warnings |
| `pyLatticeOpti` simulation-driven optimization | Use Conda | Validated |
| Mesh trimming with Trimesh, Rtree and Embree | Outside this environment | Trimesh 5.1.1 also requires `embreex` for ray intersections |

The `surrogate` dependency group is included by default. Pass `--no-default-groups` to both `uv sync` and `uv run`
for a smaller core environment. Run the suite without a marker filter to include surrogate tests. Tests guarded by
FEniCSx imports skip automatically. The committed scikit-learn models were serialized with different scikit-learn
versions. A passing test suite verifies the bundled test cases only. For new results, use models trained in your
active environment.

The uv project installs the library from the checkout in editable mode. It resolves the core dependencies and the
`optimization` extra from the root `pyproject.toml`. Keeping the uv project in `tools/uv/` avoids resolving the
library's FEniCSx and PyEmbree extras from PyPI. The virtual environment lives under `tools/uv/.venv` by default.

Edit the root `pyproject.toml` when changing library dependencies. Edit `tools/uv/pyproject.toml` for dependencies
used exclusively by the uv environment. After changing either file, run `uv lock --project tools/uv` and review
the lockfile diff. Use these commands for an intentional dependency upgrade.

```bash
uv lock --project tools/uv --upgrade
uv sync --project tools/uv --locked
```

See [Reproducibility](Reproducibility.md#5-design-environment-benchmark) for the benchmark procedure.

