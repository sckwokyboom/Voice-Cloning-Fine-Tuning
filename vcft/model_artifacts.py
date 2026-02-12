from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHECKPOINT_PRIORITY: tuple[tuple[str, str], ...] = (
    ("model.pth", "model.pth"),
    ("best_model.pth", "best_model.pth"),
    ("best_model*.pth", "best_model*.pth"),
    ("checkpoint*.pth", "checkpoint*.pth"),
)


@dataclass(frozen=True)
class ArtifactDiscovery:
    model_dir: Path
    config_dirs: tuple[Path, ...]
    config_path: Path | None
    checkpoint_dir: Path | None
    checkpoint_path: Path | None
    considered: tuple[dict[str, Any], ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "config_dirs": [str(path) for path in self.config_dirs],
            "config_path": str(self.config_path) if self.config_path else None,
            "checkpoint_dir": str(self.checkpoint_dir) if self.checkpoint_dir else None,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "considered": [dict(item) for item in self.considered],
            "notes": list(self.notes),
        }


def _sorted_paths(paths: list[Path]) -> list[Path]:
    deduped = {path.resolve() for path in paths}
    return sorted(deduped, key=lambda p: str(p))


def _find_config_dirs(model_dir: Path) -> list[Path]:
    direct_cfg = model_dir / "config.json"
    configs = []
    if direct_cfg.is_file():
        configs.append(model_dir)
    configs.extend(path.parent for path in model_dir.rglob("config.json"))
    return _sorted_paths(configs)


def _candidate_key(candidate: tuple[int, Path]) -> tuple[int, float, str, str]:
    priority, path = candidate
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = -1.0
    # Lower priority index is better, newer mtime is better.
    return (priority, -mtime, str(path.parent), str(path))


def discover_xtts_artifacts(model_dir: Path) -> ArtifactDiscovery:
    root = model_dir.expanduser().resolve()
    config_dirs = _find_config_dirs(root) if root.exists() else []

    considered: list[dict[str, Any]] = []
    notes: list[str] = []
    best: tuple[int, Path] | None = None
    best_cfg: Path | None = None

    if not root.exists():
        notes.append("model_dir does not exist.")

    for cfg_dir in config_dirs:
        group_info: dict[str, list[str]] = {}
        for priority, (label, pattern) in enumerate(CHECKPOINT_PRIORITY):
            matches = sorted(
                (path.resolve() for path in cfg_dir.glob(pattern) if path.is_file()),
                key=lambda p: (-p.stat().st_mtime, str(p)),
            )
            group_info[label] = [str(path) for path in matches]
            if matches:
                candidate = (priority, matches[0])
                if best is None or _candidate_key(candidate) < _candidate_key(best):
                    best = candidate
                    best_cfg = cfg_dir
        considered.append(
            {
                "config_dir": str(cfg_dir),
                "checkpoint_groups": group_info,
            }
        )

    config_path = None
    checkpoint_path = None
    checkpoint_dir = None
    if best is not None and best_cfg is not None:
        checkpoint_path = best[1]
        checkpoint_dir = best_cfg
        config_path = best_cfg / "config.json"

    if not config_dirs:
        notes.append("config.json was not found.")
    if config_dirs and checkpoint_path is None:
        notes.append("Checkpoint file was not found next to discovered config.json files.")
    if len(config_dirs) > 1:
        notes.append("Multiple config directories detected; selected by checkpoint priority and mtime.")

    return ArtifactDiscovery(
        model_dir=root,
        config_dirs=tuple(config_dirs),
        config_path=config_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_path=checkpoint_path,
        considered=tuple(considered),
        notes=tuple(notes),
    )


def describe_artifact_search(discovery: ArtifactDiscovery, *, max_items: int = 6) -> str:
    lines = [f"model_dir={discovery.model_dir}"]
    if discovery.config_dirs:
        shown = [str(path) for path in discovery.config_dirs[:max_items]]
        if len(discovery.config_dirs) > max_items:
            shown.append(f"... ({len(discovery.config_dirs) - max_items} more)")
        lines.append("config_dirs=" + ", ".join(shown))
    else:
        lines.append("config_dirs=<none>")

    if discovery.checkpoint_path:
        lines.append(f"checkpoint_path={discovery.checkpoint_path}")
    else:
        lines.append("checkpoint_path=<none>")

    if discovery.notes:
        lines.append("notes=" + "; ".join(discovery.notes))
    return " | ".join(lines)


def build_missing_checkpoint_error(
    *,
    model_dir: Path,
    discovery: ArtifactDiscovery,
    include_hint: bool = True,
) -> str:
    details = describe_artifact_search(discovery)
    message = (
        "No XTTS checkpoint weights were found for synthesis. "
        "Expected one of: model.pth, best_model.pth, best_model*.pth, checkpoint*.pth "
        f"next to config.json. Search details: {details}"
    )
    if include_hint:
        message += " For smoke-runs use --save-step 1 --max-steps 5 so a checkpoint is emitted."
    return message
