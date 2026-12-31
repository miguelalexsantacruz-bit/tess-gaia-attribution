"""Exporta un espejo de solo lectura del repositorio local hacia Google Drive.

Genera `_puente_codigo/SNAPSHOT_LOCAL.md` con:
1. Metadatos de entorno y estado Git.
2. Arbol real de archivos (excluyendo .git, .venv, caches y datos pesados).
3. Salida real y completa de `pytest -q`.
4. Contenido integro de `pyproject.toml`, `AGENTS.md`, `tools/export_snapshot.py`,
   `src/**/*.py` y `tests/**/*.py`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_CONFIG_PATH = REPO_ROOT / ".bridge_config.json"

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "datos_pesados",
    "dist",
    "build",
}
MAX_FILE_BYTES = 300_000


def resolve_python_executable() -> str:
    """Usa el Python del .venv local si existe; de lo contrario el interprete actual."""
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def resolve_bridge_dir(cli_bridge: str | None) -> Path:
    if cli_bridge:
        return Path(cli_bridge).expanduser().resolve()
    env_dir = os.environ.get("TESS_GAIA_BRIDGE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if BRIDGE_CONFIG_PATH.exists():
        cfg = json.loads(BRIDGE_CONFIG_PATH.read_text(encoding="utf-8"))
        bridge = cfg.get("bridge_dir")
        if bridge:
            return Path(bridge).expanduser().resolve()
    raise FileNotFoundError(
        "No se encontro la carpeta puente de Google Drive. "
        "Pasa --bridge <ruta> o configura .bridge_config.json."
    )


def run_command(cmd: list[str], cwd: Path) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=360,
        )
        output = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode, output.strip()
    except FileNotFoundError:
        return -1, f"Comando no encontrado: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return -2, f"Timeout ejecutando: {' '.join(cmd)}"


def build_tree(root: Path) -> list[str]:
    lines: list[str] = []

    def _walk(current: Path, prefix: str = "") -> None:
        entries = sorted(
            [
                e
                for e in current.iterdir()
                if e.name not in EXCLUDED_DIRS and not (current == root and e.name == "data") and not e.name.endswith(".egg-info")
            ],
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        for idx, entry in enumerate(entries):
            is_last = idx == len(entries) - 1
            connector = "`-- " if is_last else "|-- "
            label = f"{entry.name}/" if entry.is_dir() else entry.name
            lines.append(f"{prefix}{connector}{label}")
            if entry.is_dir():
                extension = "    " if is_last else "|   "
                _walk(entry, prefix + extension)

    lines.append(f"{root.name}/")
    _walk(root)
    return lines


def collect_source_files(root: Path) -> list[Path]:
    ordered: list[Path] = []
    for fixed in [
        "pyproject.toml",
        "AGENTS.md",
        "tools/export_snapshot.py",
        "tools/verify_partition.py",
        "tools/build_scal_split_manifest.py",
    ]:
        path = root / fixed
        if path.exists():
            ordered.append(path)

    for folder in ["src", "tests"]:
        base = root / folder
        if base.exists():
            for file_path in sorted(base.rglob("*.py")):
                if any(part in EXCLUDED_DIRS for part in file_path.parts):
                    continue
                ordered.append(file_path)
    return ordered


def lang_for(path: Path) -> str:
    return {
        ".py": "python",
        ".toml": "toml",
        ".md": "markdown",
        ".json": "json",
    }.get(path.suffix.lower(), "text")


def main() -> int:
    parser = argparse.ArgumentParser(description="Genera SNAPSHOT_LOCAL.md en Google Drive.")
    parser.add_argument("--bridge", type=str, default=None, help="Ruta a _puente_codigo en Drive.")
    parser.add_argument("--skip-pytest", action="store_true", help="Omitir ejecucion de pytest.")
    args = parser.parse_args()

    bridge_dir = resolve_bridge_dir(args.bridge)
    bridge_dir.mkdir(parents=True, exist_ok=True)
    out_file = bridge_dir / "SNAPSHOT_LOCAL.md"

    py_exec = resolve_python_executable()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    git_branch_rc, git_branch = run_command(["git", "rev-parse", "--abbrev-ref", "HEAD"], REPO_ROOT)
    git_commit_rc, git_commit = run_command(["git", "log", "-1", "--oneline"], REPO_ROOT)
    git_status_rc, git_status = run_command(["git", "status", "--short"], REPO_ROOT)

    if args.skip_pytest:
        pytest_rc, pytest_out = 0, "[pytest omitido por --skip-pytest]"
    else:
        pytest_rc, pytest_out = run_command([py_exec, "-m", "pytest", "-q"], REPO_ROOT)

    sections: list[str] = [
        "# SNAPSHOT_LOCAL — tess-gaia-attribution",
        "",
        f"- **Generado:** {now_utc}",
        f"- **Repo local:** `{REPO_ROOT}`",
        f"- **Python ejecutado:** `{py_exec}`",
        f"- **Git rama:** `{git_branch if git_branch_rc == 0 else 'sin inicializar'}`",
        f"- **Ultimo commit:** `{git_commit if git_commit_rc == 0 else 'ninguno'}`",
        f"- **Estado pytest (exit code):** `{pytest_rc}`",
        "",
        "## 1. Estado Git (`git status --short`)",
        "",
        "```text",
        git_status if (git_status_rc == 0 and git_status) else "(limpio o git no inicializado)",
        "```",
        "",
        "## 2. Arbol real del repositorio",
        "",
        "```text",
        *build_tree(REPO_ROOT),
        "```",
        "",
        "## 3. Salida exacta de `pytest -q`",
        "",
        "```text",
        pytest_out or "(sin salida)",
        "```",
        "",
        "## 4. Codigo y configuracion vigentes",
        "",
    ]

    for file_path in collect_source_files(REPO_ROOT):
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        size = file_path.stat().st_size
        sections.append(f"### `{rel}` ({size} bytes)")
        sections.append("")
        if size > MAX_FILE_BYTES:
            sections.append(f"*(Omitido por superar {MAX_FILE_BYTES} bytes)*")
            sections.append("")
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        sections.append(f"```{lang_for(file_path)}")
        sections.append(text.rstrip("\n"))
        sections.append("```")
        sections.append("")

    out_file.write_text("\n".join(sections), encoding="utf-8")
    print(f"[OK] Snapshot actualizado en: {out_file}")
    print(f"[INFO] pytest exit code: {pytest_rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
