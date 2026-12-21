#!/usr/bin/env python3
"""Fast local static checks (no PyTorch required) for matryoshka-memory-ssl.

Deterministic checks enforced on every commit via .git/hooks/pre-commit:
1. CLI flag parity: every --flag passed to a repo .py entrypoint in scripts/*.sh
   must actually be declared via add_argument(...) in that Python file.
2. Cluster training invariants (ADR-0006):
   - Every scripts/sbatch_vit*.sh requests 4 GPUs (--gres=gpu:...:4).
   - Every scripts/train_vit*.sh yields global_bs == 1024.
3. Offline & PyTorch 2.6 mechanical safety:
   - No deprecated torch.cuda.amp usage.
   - Every torch.load(...) passes weights_only= explicitly.
   - Every dist.barrier(...) passes device_ids= explicitly.
   - No urlopen / cv2 imports in eval_*.py (compute nodes are offline).
"""

import ast
import glob
import os
import re
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def extract_declared_flags(py_path: Path) -> set[str]:
    """Parse all --long CLI flags declared via *.add_argument(...) in a Python file."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        attr = func.attr if isinstance(func, ast.Attribute) else None
        if attr != "add_argument":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                flags.add(arg.value)
    return flags


def unwrap_shell_commands(sh_text: str) -> list[str]:
    """Join backslash-continued lines in a shell script into logical lines."""
    logical = []
    buf = ""
    for raw_line in sh_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            if buf:
                logical.append(buf)
                buf = ""
            continue
        if stripped.endswith("\\"):
            buf += " " + stripped[:-1].strip()
        else:
            buf += " " + stripped
            logical.append(buf.strip())
            buf = ""
    if buf:
        logical.append(buf.strip())
    return logical


def check_script_cli_flags() -> list[str]:
    errors = []
    py_flags_cache: dict[str, set[str]] = {}
    for py_file in sorted(REPO_ROOT.glob("*.py")):
        py_flags_cache[py_file.name] = extract_declared_flags(py_file)

    # Map wrapper scripts (train_*.sh / eval_knn.sh) to the Python script they delegate to
    wrapper_to_py = {
        "train_vits_100ep.sh": "main_matryoshka.py",
        "train_vits_100ep_multicrop.sh": "main_matryoshka.py",
        "train_vits_100ep_multicrop_routed.sh": "main_matryoshka.py",
        "train_vits_100ep_multicrop_active.sh": "main_matryoshka.py",
        "train_vitb_100ep_multicrop.sh": "main_matryoshka.py",
        "eval_knn.sh": "eval_knn.py",
    }

    for sh_path in sorted((REPO_ROOT / "scripts").glob("*.sh")):
        text = sh_path.read_text(encoding="utf-8")
        for line in unwrap_shell_commands(text):
            try:
                tokens = shlex.split(line, comments=True)
            except ValueError:
                continue
            target_py = None
            start_idx = 0
            for idx, tok in enumerate(tokens):
                base = os.path.basename(tok.strip("\"'"))
                if base in py_flags_cache:
                    target_py = base
                    start_idx = idx + 1
                    break
                if base in wrapper_to_py:
                    target_py = wrapper_to_py[base]
                    start_idx = idx + 1
                    break
            if not target_py:
                continue

            declared = py_flags_cache[target_py]
            for tok in tokens[start_idx:]:
                if tok in ("|", "&&", "||", ";"):
                    break
                if tok.startswith("--") and "=" not in tok and "$" not in tok:
                    if tok not in declared:
                        errors.append(
                            f"{sh_path.relative_to(REPO_ROOT)}: passes undeclared flag `{tok}` to `{target_py}`"
                        )
    return errors


def check_cluster_invariants() -> list[str]:
    errors = []
    # 1. Every sbatch_vit*.sh training launcher must request 4 GPUs
    for sh_path in sorted((REPO_ROOT / "scripts").glob("sbatch_vit*.sh")):
        text = sh_path.read_text(encoding="utf-8")
        m = re.search(r"#SBATCH\s+--gres=gpu:[^:\s]+:(\d+)", text)
        if not m or int(m.group(1)) != 4:
            errors.append(
                f"{sh_path.relative_to(REPO_ROOT)}: large training script must allocate 4 GPUs (--gres=gpu:<type>:4)"
            )

    # 2. Base train_vit*_100ep*.sh scripts that invoke main_matryoshka.py directly must have global_bs == 1024
    for sh_path in sorted((REPO_ROOT / "scripts").glob("train_vit*.sh")):
        text = sh_path.read_text(encoding="utf-8")
        if "main_matryoshka.py" not in text:
            continue
        m_nproc = re.search(r'NPROC="\$\{NPROC:-(\d+)\}"', text)
        m_bs = re.search(r"--batch_size_per_gpu\s+(\d+)", text)
        m_acc = re.search(r"--gradient_accumulation\s+(\d+)", text)
        nproc = int(m_nproc.group(1)) if m_nproc else 4
        bs = int(m_bs.group(1)) if m_bs else 256
        acc = int(m_acc.group(1)) if m_acc else 1
        if nproc * bs * acc != 1024:
            errors.append(
                f"{sh_path.relative_to(REPO_ROOT)}: effective global_bs={nproc}*{bs}*{acc}={nproc*bs*acc}, expected 1024"
            )
    return errors


def check_mechanical_python_rules() -> list[str]:
    errors = []
    py_files = [
        p for p in sorted(REPO_ROOT.rglob("*.py"))
        if ".git" not in p.parts and "articles" not in p.parts and p.name != "check_repo.py"
    ]
    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT)
        text = py_path.read_text(encoding="utf-8")

        if "torch.cuda.amp" in text:
            errors.append(f"{rel}: uses deprecated `torch.cuda.amp`; use `torch.amp`")

        tree = ast.parse(text, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if node.func.attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    if "weights_only" not in kw_names:
                        errors.append(f"{rel}:{node.lineno}: `torch.load(...)` must pass `weights_only=` explicitly")
                if node.func.attr == "barrier" and isinstance(node.func.value, ast.Name) and node.func.value.id == "dist":
                    if "device_ids" not in kw_names:
                        errors.append(f"{rel}:{node.lineno}: `dist.barrier(...)` must pass `device_ids=` explicitly")

        if py_path.name.startswith("eval_"):
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in ("cv2", "urllib", "urllib.request"):
                            errors.append(f"{rel}:{node.lineno}: avoid `{alias.name}` in offline eval script")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("urllib") or node.module == "cv2":
                        errors.append(f"{rel}:{node.lineno}: avoid `{node.module}` in offline eval script")
    return errors


def main() -> int:
    all_errors = []
    all_errors.extend(check_script_cli_flags())
    all_errors.extend(check_cluster_invariants())
    all_errors.extend(check_mechanical_python_rules())

    if all_errors:
        print("Repo static checks FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Repo static checks PASSED (CLI flags, cluster invariants, PyTorch 2.6 / offline rules).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
