from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Iterable


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def expected_virtual_env() -> Path:
    return project_root() / ".venv"


def runtime_snapshot() -> dict[str, Any]:
    expected = expected_virtual_env().resolve()
    executable = Path(sys.executable).resolve()
    prefix = Path(sys.prefix).resolve()
    virtual_env = os.getenv("VIRTUAL_ENV", "").strip()
    virtual_env_path = Path(virtual_env).resolve() if virtual_env else None
    return {
        "python_executable": str(executable),
        "sys_prefix": str(prefix),
        "virtual_env": str(virtual_env_path) if virtual_env_path else "",
        "project_root": str(project_root().resolve()),
        "expected_virtual_env": str(expected),
        "using_project_virtual_env": _is_relative_to(executable, expected)
        or _is_relative_to(prefix, expected)
        or (virtual_env_path is not None and _same_path(virtual_env_path, expected)),
    }


def ensure_project_virtual_env() -> None:
    """Fail fast when the HTTP backend is started outside the project uv env."""

    if _env_flag("XIHEVIDEO_ALLOW_EXTERNAL_PYTHON"):
        return
    expected = expected_virtual_env().resolve()
    if not expected.exists():
        return
    snapshot = runtime_snapshot()
    if snapshot["using_project_virtual_env"]:
        return
    raise RuntimeError(
        "XiheVideo backend must be started from the project uv environment. "
        f"Run: cd {project_root().resolve()}; "
        "uv run python -m xihevideo_causal_qa.app serve. "
        f"Current python={snapshot['python_executable']}; expected virtualenv={snapshot['expected_virtual_env']}."
    )


def dependency_diagnostics(import_names: Iterable[str]) -> dict[str, Any]:
    failures: dict[str, str] = {}
    versions: dict[str, str] = {}
    for import_name in import_names:
        try:
            module = importlib.import_module(import_name)
        except Exception as exc:
            failures[import_name] = f"{exc.__class__.__name__}: {exc}"
            continue
        version = getattr(module, "__version__", "")
        if version:
            versions[import_name] = str(version)
    snapshot = runtime_snapshot()
    return {
        **snapshot,
        "dependencies_ok": not failures,
        "dependency_versions": versions,
        "dependency_failures": failures,
    }


def format_dependency_failure(component: str, exc: BaseException, import_names: Iterable[str]) -> str:
    diagnostics = dependency_diagnostics(import_names)
    failures = diagnostics.get("dependency_failures") or {}
    details = "; ".join(f"{name}: {error}" for name, error in failures.items())
    if not details:
        details = f"{exc.__class__.__name__}: {exc}"
    return (
        f"{component} dependencies failed to import under python={diagnostics['python_executable']}. "
        f"Expected project virtualenv={diagnostics['expected_virtual_env']}. "
        f"Import errors: {details}"
    )


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.samefile(right)
    except OSError:
        return str(left).casefold() == str(right).casefold()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False
