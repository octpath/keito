"""UI-independent yarn library service (presets + user-saved yarns CRUD & cache checks)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from keito.models.yarn import (
    LabelPhysicsEstimate,
    LabelSpecConfig,
    NormalizedGauge,
    YarnConfig,
    compute_label_physics,
)
from keito.parsers import YarnConfigError, load_yarn_file

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _default_repo_root() -> Path:
    # src/keito/services/yarn_service.py -> repo root is 4 levels up.
    return Path(__file__).resolve().parents[3]


def _slugify(raw: str, *, default: str = "my_yarn") -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", raw.strip().lower()).strip("_-")
    if not slug:
        return default
    if not re.search(r"[a-z]", slug):
        return f"{default}_{slug}"[:56]
    return slug[:56]


class YarnRecord(BaseModel):
    """Hydrated yarn entry returned by `YarnLibraryService`."""

    model_config = ConfigDict(frozen=True)

    id: str
    source: Literal["preset", "user"]
    path: str
    physics_cache_key: str
    config: YarnConfig
    normalized_gauge: NormalizedGauge
    yaml_text: str


class CacheCompatibility(BaseModel):
    """Result of checking whether a draft yarn can reuse an existing relaxed physics cache."""

    model_config = ConfigDict(frozen=True)

    current_key: str
    reference_key: str | None = None
    can_reuse_physics: bool
    reason: str


def export_yarn_yaml(yarn: YarnConfig) -> str:
    """Serialize a `YarnConfig` into clean, human-readable YAML."""
    data = yarn.model_dump(mode="json", exclude_none=True)
    # Present diameter_mm for user ergonomics alongside clean YAML ordering.
    thickness = dict(data.get("thickness", {}))
    if "radius_mm" in thickness:
        radius = float(thickness.pop("radius_mm"))
        thickness = {"diameter_mm": round(radius * 2.0, 4), **thickness}
        data["thickness"] = thickness
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


class YarnLibraryService:
    """Pure-Python repository for built-in yarn presets and user-created yarns."""

    def __init__(
        self,
        *,
        presets_dir: str | Path | None = None,
        user_dir: str | Path | None = None,
    ) -> None:
        root = _default_repo_root()
        self.presets_dir = (
            Path(presets_dir) if presets_dir is not None else root / "examples" / "yarns"
        )
        self.user_dir = Path(user_dir) if user_dir is not None else root / "library" / "yarns"

    def _read_dir(self, directory: Path, source: Literal["preset", "user"]) -> list[YarnRecord]:
        if not directory.is_dir():
            return []
        records: list[YarnRecord] = []
        for file_path in sorted(directory.iterdir()):
            if not file_path.is_file() or file_path.suffix.lower() not in (
                ".yaml",
                ".yml",
                ".json",
            ):
                continue
            yarn = load_yarn_file(file_path)
            yarn_id = yarn.id or file_path.stem
            records.append(
                YarnRecord(
                    id=yarn_id,
                    source=source,
                    path=str(file_path),
                    physics_cache_key=yarn.physics_cache_key(),
                    config=yarn,
                    normalized_gauge=yarn.normalized_gauge,
                    yaml_text=export_yarn_yaml(yarn),
                )
            )
        return records

    def list_yarns(self) -> list[YarnRecord]:
        """List all user-saved yarns followed by built-in presets (thickest to thinnest)."""
        user_yarns = self._read_dir(self.user_dir, "user")
        presets = self._read_dir(self.presets_dir, "preset")
        presets.sort(key=lambda r: (-r.config.thickness.diameter_mm, r.id))
        return [*user_yarns, *presets]

    def get_yarn(
        self,
        yarn_id: str,
        *,
        source: Literal["preset", "user"] | None = None,
    ) -> YarnRecord:
        """Fetch a yarn record by id (prefers user library if `source` is omitted)."""
        for rec in self.list_yarns():
            if rec.id == yarn_id and (source is None or rec.source == source):
                return rec
        raise KeyError(f"Yarn '{yarn_id}' not found.")

    def validate_yarn_dict(self, data: dict[str, Any]) -> tuple[YarnConfig, NormalizedGauge, str]:
        """Validate raw yarn payload and return `(YarnConfig, NormalizedGauge, yaml_text)`."""
        try:
            yarn = YarnConfig.model_validate(data)
        except ValidationError as exc:
            raise YarnConfigError(f"Yarn validation failed:\n{exc}") from exc
        return yarn, yarn.normalized_gauge, export_yarn_yaml(yarn)

    def estimate_label_physics(
        self,
        label_data: dict[str, Any],
        *,
        stitches_per_10cm: float | None = None,
        rows_per_10cm: float | None = None,
        diameter_mm: float | None = None,
    ) -> LabelPhysicsEstimate:
        """Validate a commercial yarn label spec and return inverted physics & surface priors."""
        try:
            label = LabelSpecConfig.model_validate(label_data)
        except ValidationError as exc:
            raise YarnConfigError(f"Label specification validation failed:\n{exc}") from exc
        return compute_label_physics(
            label,
            stitches_per_10cm=stitches_per_10cm,
            rows_per_10cm=rows_per_10cm,
            diameter_mm=diameter_mm,
        )

    def _existing_ids(self) -> tuple[set[str], set[str]]:
        user_ids = {rec.id for rec in self._read_dir(self.user_dir, "user")}
        preset_ids = {rec.id for rec in self._read_dir(self.presets_dir, "preset")}
        return user_ids, preset_ids

    def generate_unique_user_id(
        self,
        hint: str | None = None,
        *,
        fallback_prefix: str = "my_yarn",
    ) -> str:
        """Generate a unique, filesystem-safe user yarn ID that won't collide with presets/users."""
        user_ids, preset_ids = self._existing_ids()
        taken = user_ids | preset_ids
        base = _slugify(hint or "", default=fallback_prefix)
        if base in preset_ids:
            base = f"{base}_custom"
        if base not in taken:
            return base
        idx = 2
        while f"{base}_{idx}" in taken:
            idx += 1
        return f"{base}_{idx}"

    def save_user_yarn(
        self,
        data: dict[str, Any] | YarnConfig,
        *,
        yarn_id: str | None = None,
        overwrite: bool = True,
    ) -> YarnRecord:
        """Validate and persist a yarn YAML into `user_dir`."""
        if isinstance(data, YarnConfig):
            yarn = data
        else:
            yarn, _, _ = self.validate_yarn_dict(data)

        explicit_id = yarn_id.strip() if isinstance(yarn_id, str) else ""
        if explicit_id:
            slug = _slugify(explicit_id)
            if not _SLUG_RE.match(slug):
                raise YarnConfigError(f"Invalid yarn id '{explicit_id}'.")
        else:
            # Auto-generate a non-colliding ID from yarn.id / name (handles Japanese names too).
            slug = self.generate_unique_user_id(yarn.id or yarn.name)

        yarn_with_id = yarn.model_copy(update={"id": slug})
        self.user_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.user_dir / f"{slug}.yaml"
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"User yarn '{slug}' already exists at {out_path}.")

        yaml_text = export_yarn_yaml(yarn_with_id)
        out_path.write_text(yaml_text, encoding="utf-8")

        return YarnRecord(
            id=slug,
            source="user",
            path=str(out_path),
            physics_cache_key=yarn_with_id.physics_cache_key(),
            config=yarn_with_id,
            normalized_gauge=yarn_with_id.normalized_gauge,
            yaml_text=yaml_text,
        )

    def delete_user_yarn(self, yarn_id: str) -> None:
        """Delete a user-saved yarn from `user_dir` (built-in presets are read-only)."""
        slug = _slugify(yarn_id)
        for ext in (".yaml", ".yml", ".json"):
            candidate = self.user_dir / f"{slug}{ext}"
            if candidate.is_file():
                candidate.unlink()
                return
        # Check if user tried to delete a read-only preset.
        for rec in self._read_dir(self.presets_dir, "preset"):
            if rec.id == yarn_id:
                raise PermissionError(f"Built-in preset '{yarn_id}' is read-only.")
        raise KeyError(f"User yarn '{yarn_id}' not found.")

    @staticmethod
    def check_cache_compatibility(
        yarn: YarnConfig,
        *,
        reference_key: str | None = None,
        available_keys: set[str] | None = None,
    ) -> CacheCompatibility:
        """Determine whether `yarn` can reuse a relaxed physics cache via `reskin_with_yarn()`."""
        cur_key = yarn.physics_cache_key()
        if available_keys and cur_key in available_keys:
            return CacheCompatibility(
                current_key=cur_key,
                reference_key=cur_key,
                can_reuse_physics=True,
                reason="太さ・ゲージ・物理スラブが既存キャッシュと一致（色・質感の即時着せ替え可）",
            )
        if reference_key is not None and cur_key == reference_key:
            return CacheCompatibility(
                current_key=cur_key,
                reference_key=reference_key,
                can_reuse_physics=True,
                reason="前回シミュレーションと同一の物理キー（即時着せ替え可）",
            )
        return CacheCompatibility(
            current_key=cur_key,
            reference_key=reference_key,
            can_reuse_physics=False,
            reason="太さ・ゲージまたは物理スラブが未キャッシュ（初回のみ物理緩和を実行）",
        )
