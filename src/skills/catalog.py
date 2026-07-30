"""Markdown-backed skill catalog."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class SkillSpec:
    """A discovered skill summary."""

    name: str
    description: str
    path: Path
    tags: tuple[str, ...] = field(default_factory=tuple)


class SkillCatalog:
    """Discovers lightweight skill summaries and loads full skill docs on demand."""

    def __init__(self, skill_dirs: Iterable[str | Path]):
        self.skill_dirs = [Path(path) for path in skill_dirs]
        self._skills: dict[str, SkillSpec] = {}

    def discover(self) -> List[SkillSpec]:
        self._skills = {}
        for skill_dir in self.skill_dirs:
            if not skill_dir.exists():
                continue
            for path in sorted(skill_dir.rglob("*.md")):
                spec = self._spec_from_file(path)
                self._skills[spec.name] = spec
        return list(self._skills.values())

    def list_specs(self) -> List[SkillSpec]:
        if not self._skills:
            return self.discover()
        return list(self._skills.values())

    def render_catalog(self) -> str:
        lines = []
        for spec in self.list_specs():
            tags = f" [{', '.join(spec.tags)}]" if spec.tags else ""
            lines.append(f"- {spec.name}{tags}: {spec.description}")
        return "\n".join(lines)

    def load(self, name: str) -> Optional[str]:
        if not self._skills:
            self.discover()
        spec = self._skills.get(name)
        if spec is None:
            return None
        return spec.path.read_text(encoding="utf-8")

    def select(self, query: str, top_k: int = 3) -> List[SkillSpec]:
        query_tokens = self._tokens(query)
        scored = []
        for spec in self.list_specs():
            haystack = f"{spec.name} {spec.description} {' '.join(spec.tags)}"
            score = len(query_tokens & self._tokens(haystack))
            if score:
                scored.append((score, spec))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [spec for _, spec in scored[:top_k]]

    def _spec_from_file(self, path: Path) -> SkillSpec:
        content = path.read_text(encoding="utf-8")
        front_matter = self._front_matter(content)
        name = front_matter.get("name") or self._first_heading(content) or path.stem
        description = front_matter.get("description") or self._first_paragraph(content) or ""
        tags = tuple(
            item.strip()
            for item in front_matter.get("tags", "").split(",")
            if item.strip()
        )
        return SkillSpec(name=name.strip(), description=description.strip(), path=path, tags=tags)

    def _front_matter(self, content: str) -> dict[str, str]:
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
        if not match:
            return {}
        fields: dict[str, str] = {}
        for line in match.group(1).splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
        return fields

    def _first_heading(self, content: str) -> Optional[str]:
        for line in content.splitlines():
            if line.startswith("# "):
                return line.lstrip("#").strip()
        return None

    def _first_paragraph(self, content: str) -> Optional[str]:
        for paragraph in re.split(r"\n\s*\n", content):
            cleaned = paragraph.strip()
            if not cleaned or cleaned.startswith("---") or cleaned.startswith("#"):
                continue
            return re.sub(r"\s+", " ", cleaned)
        return None

    def _tokens(self, text: str) -> set[str]:
        normalized = text.lower()
        words = set(re.findall(r"[a-z0-9_]+", normalized))
        split_words = {
            part
            for word in words
            for part in re.split(r"[_-]+", word)
            if part
        }
        chinese_chars = {
            char for char in normalized
            if "\u4e00" <= char <= "\u9fff"
        }
        return words | split_words | chinese_chars
