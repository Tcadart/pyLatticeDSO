"""Benchmark the locked design environment with uv and Conda plus pip."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
VERSION = ".".join(map(str, sys.version_info[:3]))
CONDA = os.environ.get("CONDA_EXE", "conda")
UV_PROJECT = ["--project", str(ROOT / "tools" / "uv")]


def _run(command, env=None):
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"Command failed: {command!r}\n{result.stdout}{result.stderr}")
    return result.stdout


def _time(*operations):
    start = perf_counter()
    for command, env in operations:
        _run(command, env)
    return perf_counter() - start


def _size(path):
    return int(_run(["du", "-sb", str(path)]).split()[0]) / 1024**2


def _versions(python):
    script = (
        "import importlib.metadata as m, json; "
        "print(json.dumps({d.metadata['Name'].lower(): d.version for d in m.distributions()}))"
    )
    return json.loads(_run([str(python), "-c", script]))


def _benchmark_uv(trial):
    cache = trial / "uv-cache"
    env = {**os.environ, "UV_CACHE_DIR": str(cache)}
    sync = ["uv", "sync", *UV_PROJECT, "--locked", "--no-default-groups", "--python", sys.executable]
    metrics = {
        "Cold resolution (s)": _time((["uv", "lock", *UV_PROJECT, "--dry-run", "--upgrade"], env)),
    }
    for label, site in [("Cold install (s)", "uv-cold"), ("Warm install (s)", "uv-warm")]:
        if label == "Cold install (s)":
            # Keep the installation cache independent of the resolution measurement.
            cache = trial / "uv-install-cache"
            env["UV_CACHE_DIR"] = str(cache)
        prefix = trial / site
        env["UV_PROJECT_ENVIRONMENT"] = str(prefix)
        metrics[label] = _time((sync, env))

    metrics["Existing environment (s)"] = _time((sync, env))
    metrics["Environment (MiB)"] = _size(prefix)
    metrics["Install cache (MiB)"] = _size(cache)
    return metrics, _versions(prefix / "bin" / "python")


def _benchmark_conda(trial, requirements):
    cache = trial / "conda-cache"
    pip_cache = trial / "pip-cache"
    env = {
        **os.environ,
        "CONDA_PKGS_DIRS": str(cache),
        "MAMBA_ROOT_PREFIX": str(trial / "mamba"),
        "XDG_CACHE_HOME": str(trial / "xdg"),
        "PIP_CACHE_DIR": str(pip_cache),
    }
    create = [
        CONDA, "create", "--yes", "--override-channels", "-c", "conda-forge",
        f"python={VERSION}", "pip", "--prefix",
    ]
    resolve_env = {
        **env,
        "CONDA_PKGS_DIRS": str(trial / "conda-resolve-cache"),
        "MAMBA_ROOT_PREFIX": str(trial / "resolve-mamba"),
    }
    metrics = {
        "Cold resolution (s)": _time((create + [str(trial / "resolve"), "--dry-run"], resolve_env)),
    }
    for label, site in [("Cold install (s)", "conda-cold"), ("Warm install (s)", "conda-warm")]:
        prefix = trial / site
        python = prefix / "bin" / "python"
        install = [str(python), "-m", "pip", "install", "-r", str(requirements)]
        editable = [str(python), "-m", "pip", "install", "--no-deps", "-e", str(ROOT)]
        metrics[label] = _time((create + [str(prefix)], env), (install, env), (editable, env))

    metrics["Existing environment (s)"] = _time((install, env), (editable, env))
    metrics["Environment (MiB)"] = _size(prefix)
    metrics["Install cache (MiB)"] = _size(cache) + _size(pip_cache)
    return metrics, _versions(python)


def _summary(samples, metric):
    values = [sample[metric] for sample in samples]
    return f"{statistics.mean(values):.2f} / {statistics.median(values):.2f} / {statistics.stdev(values):.2f}"


def main():
    """Run the benchmark and print a Markdown table of timing and storage samples.

    Run with the Python version to be benchmarked. Pass a trial count as the
    first argument and set CONDA_EXE to select Conda or micromamba.
    """
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if repeats < 2:
        raise SystemExit("Use at least two trials to report a sample standard deviation.")

    uv_samples, conda_samples = [], []
    with TemporaryDirectory(prefix="pylattice-benchmark-") as directory:
        work = Path(directory)
        requirements = work / "requirements.txt"
        requirements.write_text(_run([
            "uv", "export", *UV_PROJECT, "--locked", "--no-default-groups",
            "--format", "requirements-txt", "--no-emit-package", "pylattice",
        ]), encoding="utf-8")

        for index in range(repeats):
            trial = work / str(index)
            trial.mkdir()
            # Alternate the order to reduce bias from network and filesystem conditions.
            if index % 2:
                conda, conda_versions = _benchmark_conda(trial, requirements)
                uv, uv_versions = _benchmark_uv(trial)
            else:
                uv, uv_versions = _benchmark_uv(trial)
                conda, conda_versions = _benchmark_conda(trial, requirements)
            differences = {
                name: (version, conda_versions.get(name))
                for name, version in uv_versions.items() if conda_versions.get(name) != version
            }
            if differences:
                raise SystemExit(f"Python package versions differ (uv, Conda): {differences}")
            uv_samples.append(uv)
            conda_samples.append(conda)
            print(f"Trial {index + 1}/{repeats} complete", file=sys.stderr, flush=True)
            print(json.dumps({"trial": index + 1, "conda": conda, "uv": uv}), file=sys.stderr)

    print(f"\nPython {VERSION}, {repeats} trials. Cells show mean / median / sample SD.\n")
    print("| Metric | Conda + pip | uv |")
    print("|---|---:|---:|")
    for metric in uv_samples[0]:
        print(f"| {metric} | {_summary(conda_samples, metric)} | {_summary(uv_samples, metric)} |")


if __name__ == "__main__":
    main()
