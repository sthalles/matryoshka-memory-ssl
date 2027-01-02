#!/usr/bin/env python3
"""Fast local static checks (no PyTorch required) for matryoshka-memory-ssl.

Deterministic checks enforced on every commit via .git/hooks/pre-commit:
1. CLI flag parity: every --flag passed to a repo .py entrypoint in scripts/*.sh
   must actually be declared via add_argument(...) in that Python file.
2. Cluster training & eval invariants (ADR-0006):
   - Every scripts/sbatch_vit*.sh requests 4 GPUs (--gres=gpu:...:4).
   - Every scripts/train_vit*.sh yields global_bs == 1024.
   - Every scripts/sbatch_olivia_vit*.sh sets GLOBAL_BS=1024.
   - Lightweight Fox eval scripts (scripts/sbatch_eval_*.sh) do not pin gpu:a100.
3. DINOv3 Matryoshka YAML config invariants (ADR-0007, when dinov3_mrl/ is present):
   - Per-Scale memory/block/routed_topk lengths match matryoshka.scales and arch embed dim.
   - Non-zero dino.koleo_loss_weight requires dino.koleo_per_scale != false.
4. Offline & PyTorch 2.6 mechanical safety:
   - No deprecated torch.cuda.amp usage.
   - Every torch.load(...) passes weights_only= explicitly.
   - Every dist/torch_dist/torch.distributed.barrier(...) passes device_ids= explicitly.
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
    main_py = REPO_ROOT / "main_matryoshka.py"
    has_patch_lifespan_flag = (
        main_py.is_file() and "--patch_memory_lifespan" in extract_declared_flags(main_py)
    )

    # 1. Every sbatch_vit*.sh training launcher must request 4 GPUs
    for sh_path in sorted((REPO_ROOT / "scripts").glob("sbatch_vit*.sh")):
        text = sh_path.read_text(encoding="utf-8")
        m = re.search(r"#SBATCH\s+--gres=gpu:[^:\s]+:(\d+)", text)
        if not m or int(m.group(1)) != 4:
            errors.append(
                f"{sh_path.relative_to(REPO_ROOT)}: large training script must allocate 4 GPUs (--gres=gpu:<type>:4)"
            )
        # Pin patch turnover explicitly whenever Within-Only Patch Memory sizes are specified
        if (
            has_patch_lifespan_flag
            and "--patch_memory_sizes" in text
            and "--patch_cross_memory_mode none" in text
            and "--patch_enqueue_sizes" not in text
            and "--patch_memory_lifespan" not in text
        ):
            errors.append(
                f"{sh_path.relative_to(REPO_ROOT)}: Within-Only patch script must explicitly set "
                f"`--patch_enqueue_sizes` or `--patch_memory_lifespan` to prevent silent default drift"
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

    # 3. Lightweight Fox eval scripts must not pin congested a100 GPUs
    for sh_path in sorted((REPO_ROOT / "scripts").glob("sbatch_eval_*.sh")):
        text = sh_path.read_text(encoding="utf-8")
        if re.search(r"#SBATCH\s+--gres=gpu:a100:", text):
            errors.append(
                f"{sh_path.relative_to(REPO_ROOT)}: lightweight eval script should use generic --gres=gpu:<N> (not gpu:a100)"
            )

    # 4. Olivia DINOv3 training launchers must enforce GLOBAL_BS=1024
    for sh_path in sorted((REPO_ROOT / "scripts").glob("sbatch_olivia_vit*.sh")):
        text = sh_path.read_text(encoding="utf-8")
        m_gbs = re.search(r"GLOBAL_BS=(\d+)", text)
        if not m_gbs or int(m_gbs.group(1)) != 1024:
            errors.append(
                f"{sh_path.relative_to(REPO_ROOT)}: Olivia training script must set GLOBAL_BS=1024"
            )
    return errors


def _parse_simple_yaml(yaml_path: Path) -> dict[str, dict[str, object]]:
    """Minimal stdlib parser for 2-level dinov3_mrl train YAML configs (no PyYAML required)."""
    sections: dict[str, dict[str, object]] = {}
    cur_sec: str | None = None
    for raw in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            cur_sec = line[:-1].strip()
            sections.setdefault(cur_sec, {})
            continue
        if cur_sec is not None and line.startswith("  ") and ":" in line:
            k, v = line.strip().split(":", 1)
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                inner = v[1:-1].strip()
                items = []
                if inner:
                    for part in inner.split(","):
                        p = part.strip()
                        try:
                            items.append(int(p))
                        except ValueError:
                            try:
                                items.append(float(p))
                            except ValueError:
                                items.append(p.strip("\"'"))
                sections[cur_sec][k.strip()] = items
            elif v.lower() in ("true", "false"):
                sections[cur_sec][k.strip()] = v.lower() == "true"
            else:
                try:
                    sections[cur_sec][k.strip()] = int(v)
                except ValueError:
                    try:
                        sections[cur_sec][k.strip()] = float(v)
                    except ValueError:
                        sections[cur_sec][k.strip()] = v.strip("\"'")
    return sections


def check_dinov3_train_configs() -> list[str]:
    """Validate dinov3_mrl/configs/train/*.yaml invariants (ADR-0007 + Matryoshka shapes)."""
    cfg_dir = REPO_ROOT / "dinov3_mrl" / "configs" / "train"
    if not cfg_dir.is_dir():
        return []
    errors = []
    arch_dims = {"vit_small": 384, "vit_base": 768, "vit_large": 1024}
    for yaml_path in sorted(cfg_dir.glob("*.yaml")):
        rel = yaml_path.relative_to(REPO_ROOT)
        cfg = _parse_simple_yaml(yaml_path)
        mrl = cfg.get("matryoshka", {})
        pmem = cfg.get("patch_memory", {})
        dino = cfg.get("dino", {})
        student = cfg.get("student", {})

        scales = mrl.get("scales")
        if isinstance(scales, list) and scales:
            n_scales = len(scales)
            for key in ("memory_sizes", "block_sizes"):
                vals = mrl.get(key)
                if isinstance(vals, list) and len(vals) != n_scales:
                    errors.append(f"{rel}: matryoshka.{key} length ({len(vals)}) != len(scales) ({n_scales})")
            if mrl.get("cross_memory_mode", "none") != "none":
                rtopk = mrl.get("routed_topk")
                if isinstance(rtopk, list) and len(rtopk) != n_scales - 1:
                    errors.append(f"{rel}: matryoshka.routed_topk length ({len(rtopk)}) != len(scales)-1 ({n_scales - 1})")
            arch = student.get("arch")
            if isinstance(arch, str) and arch in arch_dims and max(scales) != arch_dims[arch]:
                errors.append(f"{rel}: max(matryoshka.scales)={max(scales)} != {arch} embed_dim={arch_dims[arch]}")
            if isinstance(pmem.get("loss_weight"), (int, float)) and float(pmem["loss_weight"]) > 0.0:
                for key in ("memory_sizes", "block_sizes"):
                    vals = pmem.get(key)
                    if isinstance(vals, list) and len(vals) != n_scales:
                        errors.append(f"{rel}: patch_memory.{key} length ({len(vals)}) != len(scales) ({n_scales})")

        koleo_w = dino.get("koleo_loss_weight", 0.0)
        if isinstance(koleo_w, (int, float)) and float(koleo_w) > 0.0:
            if dino.get("koleo_per_scale") is False:
                errors.append(
                    f"{rel}: ADR-0007 violation — dino.koleo_loss_weight={koleo_w} > 0 requires koleo_per_scale: true"
                )
    return errors


def _is_barrier_call(node: ast.Call) -> bool:
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "barrier":
        return False
    val = node.func.value
    if isinstance(val, ast.Name) and val.id in ("dist", "torch_dist"):
        return True
    if (
        isinstance(val, ast.Attribute)
        and val.attr == "distributed"
        and isinstance(val.value, ast.Name)
        and val.value.id == "torch"
    ):
        return True
    return False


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
                if _is_barrier_call(node):
                    if "device_ids" not in kw_names:
                        errors.append(f"{rel}:{node.lineno}: `barrier(...)` must pass `device_ids=` explicitly")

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
    all_errors.extend(check_dinov3_train_configs())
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
