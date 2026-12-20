"""Archives of the V5 idle-model fit.

Every archive is one .npz file that holds its arrays together with one
metadata string in JSON (key ``metadata_json``).  Files are created
exclusively and never overwritten.  Convention copied from V4 ``io_v4.py``.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

VERSION = "V5-idle-fit-2"
CODE_DIR = Path(__file__).resolve().parent
DEFAULT_SETTINGS = CODE_DIR/"settings_P006640_w0_r1.json"


def digest(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def plain(x):
    """Convert numpy containers to JSON types; nonfinite floats become null."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, complex):
        return [plain(x.real), plain(x.imag)]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path, value):
    """Write a new JSON file; fail if it exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(plain(value), f, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def save(path, arrays, metadata):
    """Write a new archive of arrays plus metadata; fail if it exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    if "metadata_json" in payload:
        raise ValueError("metadata_json is reserved for the metadata string")
    payload["metadata_json"] = np.array(json.dumps(plain(metadata), allow_nan=False))
    with path.open("xb") as f:
        np.savez_compressed(f, **payload)
    return digest(path)


def load(path, expect_sha256=None):
    """Read an archive.  With ``expect_sha256`` the file hash is verified first."""
    path = Path(path)
    if expect_sha256 is not None:
        found = digest(path)
        if found != expect_sha256:
            raise ValueError(f"{path} has SHA-256 {found}, expected {expect_sha256}")
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files if k != "metadata_json"}
        meta = json.loads(str(f["metadata_json"])) if "metadata_json" in f.files else {}
    return arrays, meta


def load_settings(path=None):
    """Return the settings dictionary and the record of where it came from."""
    path = Path(path) if path else DEFAULT_SETTINGS
    settings = read_json(path)
    return settings, dict(settings_file=str(path.resolve()), settings_sha256=digest(path))


def derived(settings):
    """Quantities that follow from the settings and are used everywhere."""
    dt = settings["time_step_ms"]/1000.
    K = int(round(settings["tau_abs_ms"]/settings["time_step_ms"]))
    if K < 1 or abs(K*settings["time_step_ms"]-settings["tau_abs_ms"]) > 1e-9:
        raise ValueError("tau_abs_ms must be a positive whole number of bins")
    return dict(dt=dt, K=K, alpha=float(np.exp(-dt/(settings["history_ms"]/1000.))),
                log_dt_lambda=float(np.log(dt*settings["lambda_ref_hz"])))


def steps(seconds, settings):
    """Convert a time or a (start, end) pair in seconds to whole bins."""
    dt = settings["time_step_ms"]/1000.
    value = np.rint(np.asarray(seconds, dtype=float)/dt).astype(np.int64)
    return value.tolist() if value.ndim else int(value)


def git_state():
    """Commit of the repository that holds the code, and whether the code differs from it."""
    def run(*args):
        return subprocess.run(("git", "-C", str(CODE_DIR))+args, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, universal_newlines=True, timeout=30)
    try:
        commit = run("rev-parse", "HEAD")
        status = run("status", "--porcelain", "--", ".")
        if commit.returncode != 0:
            return dict(commit=None, code_matches_commit=None)
        return dict(commit=commit.stdout.strip(), code_matches_commit=status.stdout.strip() == "")
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, code_matches_commit=None)


def code_hashes():
    return {p.name: digest(p) for p in sorted(CODE_DIR.iterdir())
            if p.suffix in (".py", ".json", ".sh", ".slr")}


def provenance(settings, settings_record, inputs=None):
    """Metadata common to every archive."""
    return dict(version=VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
                code_dir=str(CODE_DIR), code_sha256=code_hashes(), git=git_state(),
                settings=settings, **settings_record,
                input_sha256={str(k): v for k, v in (inputs or {}).items()},
                slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(),
                python=sys.version.split()[0], numpy=np.__version__,
                command=list(sys.argv))


def results_layout(results, settings):
    """File names under one results directory (fit document, Table 10)."""
    results = Path(results)
    cohort, window = settings["cohort"], settings["window_label"]
    tau = settings["tau_abs_ms"]
    tag = f"{cohort}_abs{tau:g}ms"
    def fit_dir(d, seed):
        return results/"fits"/f"{cohort}_{window}_d{d}_s{seed}"
    return dict(root=results, selection=results/"cleaned"/f"{tag}.selection.npz",
                preprocessing_receipt=results/"cleaned"/f"{tag}.preprocessing_complete.json",
                fit_dir=fit_dir, summary_dir=results/"summary",
                summary=results/"summary"/f"{cohort}_{window}_d{settings['latent_dim']}.initV5.npz",
                diagnostics=results/"summary"/f"{cohort}_{window}_d{settings['latent_dim']}.diagnostics.npz",
                evaluation=results/"summary"/f"{cohort}_{window}_d{settings['latent_dim']}.evaluation.npz")
