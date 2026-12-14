"""Agent Skills (folders with a ``SKILL.md``) as a source of experience.

Skills that people write from their own practice are experience grounded in human
trajectories. A skill can enter whole, as one authored procedure: it goes through admission,
not formation, usually carries no recorded execution evidence, and its stated description
becomes the applicability condition. Or it can be read like any other document
(``skill_document``), so that formation distills the lessons and procedures inside it, each
citing the passages it rests on.

Skills are loaded from a local folder, an uploaded ``SKILL.md`` or zip, or a URL (a GitHub
repository, folder, or file; a zip; a raw ``SKILL.md``). Only Markdown files are read:
nothing in a skill is executed, and archives are read in memory, never unpacked to disk.
"""

from __future__ import annotations

import re
import zipfile
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from agentexp.io.documents import Document, DocumentError, decode, fetch_bytes
from agentexp.model import Conditions, ExperienceUnit, Procedure, Reliability

SKILL_FILE = "SKILL.md"
MAX_SKILLS = 200
MAX_MD_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
_IGNORED = {".git", "node_modules", "__MACOSX"}

_STEP = re.compile(r"^(?:\d+[.)]|[-*])\s+(.*\S)\s*$")


@dataclass
class SkillBundle:
    """One skill as text: its ``SKILL.md`` and the other Markdown files of its folder, keyed
    by path relative to the folder."""

    files: dict[str, str]
    location: str
    """Where it came from: a folder, a URL, or an uploaded file name."""
    folder: str
    """The folder's name, which names a skill whose front matter does not."""

    @property
    def meta(self) -> dict[str, object]:
        return _split_front_matter(self.files[SKILL_FILE])[0]

    @property
    def body(self) -> str:
        return _split_front_matter(self.files[SKILL_FILE])[1].strip()

    @property
    def name(self) -> str:
        return str(self.meta.get("name") or self.folder)

    @property
    def description(self) -> str:
        return str(self.meta.get("description") or "").strip()

    @property
    def references(self) -> list[str]:
        return sorted(p for p in self.files if p != SKILL_FILE)


def skill_unit(bundle: SkillBundle) -> ExperienceUnit:
    """The whole skill as one authored procedure."""
    description, body = bundle.description, bundle.body
    steps = [m.group(1) for line in body.splitlines() if (m := _STEP.match(line))]
    return ExperienceUnit(
        guidance=Procedure(name=bundle.name, description=description, steps=steps, body=body),
        conditions=Conditions(when=description or f"Tasks that call for the {bundle.name} skill"),
        origin="human_authored",
        formed_by="import:agent-skill",
        tags=["skill", f"source:{bundle.location}"],
        source=f"skills:{bundle.location}",
        reliability=Reliability(notes="Authored skill; no recorded source trajectories."),
    )


def skill_document(bundle: SkillBundle, *, references: bool = True) -> Document:
    """The skill as a document to learn from: its description and body, followed (with
    ``references``) by its other Markdown files, each under a heading of its path."""
    parts = [f"# {bundle.name}"]
    if bundle.description:
        parts.append(f"When to use this skill: {bundle.description}")
    parts.append(bundle.body)
    if references:
        for path in bundle.references:
            parts.append(f"# {path}\n\n{_split_front_matter(bundle.files[path])[1].strip()}")
    text = "\n\n".join(p for p in parts if p).replace("\r\n", "\n")
    if not (bundle.body or bundle.description):
        raise DocumentError(f"the skill {bundle.name} is empty")
    return Document(title=bundle.name, text=text, source=bundle.location, kind="skill")


# --- loading ------------------------------------------------------------------------------


def load_skill(path: str | Path) -> ExperienceUnit:
    """Load one skill from its folder or from its ``SKILL.md`` file."""
    path = Path(path)
    skill_md = path / SKILL_FILE if path.is_dir() else path
    folder = skill_md.parent
    text = skill_md.read_text(encoding="utf-8")
    return skill_unit(SkillBundle({SKILL_FILE: text}, folder.as_posix(), folder.name))


def import_skills(root: str | Path) -> list[ExperienceUnit]:
    """Load every ``SKILL.md`` under ``root``."""
    return [load_skill(p) for p in sorted(Path(root).rglob(SKILL_FILE))]


def skills_from_path(path: str | Path) -> list[SkillBundle]:
    """The skills at a local path: every ``SKILL.md`` under a folder (with the folder's other
    Markdown files), one skill folder given by its ``SKILL.md``, a single Markdown file, or a
    zip archive."""
    try:
        path = Path(path).expanduser().resolve()
        if path.is_file():
            if path.suffix.lower() == ".zip":
                _check_size(path.stat().st_size, MAX_ARCHIVE_BYTES, path.name)
                return skills_from_zip(path.read_bytes(), path.as_posix(), name=path.stem)
            if path.name != SKILL_FILE:
                if path.suffix.lower() not in (".md", ".markdown"):
                    raise DocumentError("a skill is a folder, a SKILL.md, or a zip")
                _check_size(path.stat().st_size, MAX_MD_BYTES, path.name)
                return [SkillBundle({SKILL_FILE: decode(path.read_bytes())},
                                    path.as_posix(), path.stem)]
            path = path.parent
        if not path.is_dir():
            raise DocumentError(f"no such file or folder: {path}")
        found: dict[str, Path] = {}
        for file in path.rglob("*"):
            relative = file.relative_to(path)
            if file.suffix.lower() != ".md" or _IGNORED & set(relative.parts):
                continue
            # A link must not pull in a file from outside the folder.
            if file.is_file() and file.resolve().is_relative_to(path):
                found[relative.as_posix()] = file

        def read(name: str) -> bytes:
            _check_size(found[name].stat().st_size, MAX_MD_BYTES, name)
            return found[name].read_bytes()

        return _group(list(found), read, lambda d: (path / d).as_posix(), path.name)
    except OSError as exc:
        raise DocumentError(f"could not read {path}: {exc}") from exc


def skills_from_bytes(data: bytes, filename: str) -> list[SkillBundle]:
    """The skills in an uploaded file: a zip of skill folders, or one ``SKILL.md``."""
    if data[:4] == b"PK\x03\x04" or filename.lower().endswith((".zip", ".skill")):
        return skills_from_zip(data, filename, name=Path(filename).stem)
    if not filename.lower().endswith((".md", ".markdown")):
        raise DocumentError("upload a SKILL.md or a zip of skill folders")
    _check_size(len(data), MAX_MD_BYTES, filename)
    return [SkillBundle({SKILL_FILE: decode(data)}, filename, Path(filename).stem)]


def skills_from_zip(
    data: bytes,
    source: str,
    *,
    name: str = "skill",
    subpath: str = "",
    strip_root: bool = False,
) -> list[SkillBundle]:
    """The skills in a zip archive, optionally only those under ``subpath``. ``strip_root``
    drops the single top folder that repository archives wrap their content in."""
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            found: dict[str, zipfile.ZipInfo] = {}
            for info in archive.infolist():
                parts = PurePosixPath(info.filename).parts[1 if strip_root else 0 :]
                if info.is_dir() or not parts or ".." in parts or _IGNORED & set(parts):
                    continue
                relative = "/".join(parts)
                if subpath:
                    if not relative.startswith(f"{subpath}/"):
                        continue
                    relative = relative[len(subpath) + 1 :]
                if relative.lower().endswith(".md"):
                    found[relative] = info

            def read(path: str) -> bytes:
                _check_size(found[path].file_size, MAX_MD_BYTES, path)
                return archive.read(found[path])

            return _group(
                list(found), read, lambda d: f"{source}/{d}" if d else source, name
            )
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError) as exc:
        raise DocumentError(f"could not read the zip: {exc}") from exc


def fetch_skills(url: str, *, timeout: float = 60.0) -> list[SkillBundle]:
    """The skills behind a URL. A GitHub repository, folder (``/tree/<ref>/<path>``), or file
    (``/blob/<ref>/<path>``) is fetched as the repository's archive, so a skill comes with its
    reference files; a ref containing ``/`` is not supported. Any other URL must give a zip or
    the text of a ``SKILL.md``."""
    url = url.strip()
    parsed = urlparse(url)
    parts = [unquote(p) for p in parsed.path.split("/") if p]
    github = parsed.netloc.lower() in ("github.com", "www.github.com")
    if github and len(parts) >= 2 and (len(parts) == 2 or parts[2] in ("tree", "blob")):
        owner, repo = parts[0], parts[1].removesuffix(".git")
        ref = parts[3] if len(parts) > 3 else "HEAD"
        sub = parts[4:]
        if len(parts) > 2 and parts[2] == "blob":
            if not sub or not sub[-1].lower().endswith(".md"):
                raise DocumentError("link to a SKILL.md, a folder, or a repository")
            if sub[-1] != SKILL_FILE:
                return fetch_skills(
                    f"https://raw.githubusercontent.com/{owner}/{repo}/{'/'.join(parts[3:])}"
                )
            sub = sub[:-1]
        data, _ = fetch_bytes(
            f"https://codeload.github.com/{owner}/{repo}/zip/{ref}",
            timeout=timeout,
            max_bytes=MAX_ARCHIVE_BYTES,
        )
        return skills_from_zip(
            data, url.rstrip("/"), name=sub[-1] if sub else repo,
            subpath="/".join(sub), strip_root=True,
        )
    data, content_type = fetch_bytes(url, timeout=timeout, max_bytes=MAX_ARCHIVE_BYTES)
    name = parts[-1] if parts else parsed.netloc
    if data[:4] == b"PK\x03\x04":
        return skills_from_zip(data, url, name=Path(name).stem)
    if "html" in content_type or b"<html" in data[:2048].lower():
        raise DocumentError("this is a web page, not a skill; link to a SKILL.md, zip, or repo")
    _check_size(len(data), MAX_MD_BYTES, name)
    stem = Path(name).stem
    if name == SKILL_FILE and len(parts) > 1:
        stem = parts[-2]
    return [SkillBundle({SKILL_FILE: decode(data)}, url, stem)]


def _group(paths, read, location, root_name: str) -> list[SkillBundle]:
    """Group Markdown paths into skills: each ``SKILL.md`` owns the files under its folder,
    except those under a nested skill. Only those files are read."""
    folders = sorted(
        {p.rpartition("/")[0] for p in paths if p.rpartition("/")[2] == SKILL_FILE}
    )
    if not folders:
        raise DocumentError("no SKILL.md found")
    if len(folders) > MAX_SKILLS:
        raise DocumentError(f"more than {MAX_SKILLS} skills; point at a narrower folder")
    owned: dict[str, dict[str, str]] = {d: {} for d in folders}
    total = 0
    for path in sorted(paths):
        parent = path.rpartition("/")[0]
        while parent not in owned and parent:
            parent = parent.rpartition("/")[0]
        if parent not in owned:
            continue
        data = read(path)
        total += len(data)
        _check_size(total, MAX_TOTAL_BYTES, "the skills together")
        owned[parent][path[len(parent) + 1 :] if parent else path] = decode(data)
    return [
        SkillBundle(files, location(d), d.rpartition("/")[2] or root_name)
        for d, files in owned.items()
    ]


def _check_size(size: int, limit: int, what: str) -> None:
    if size > limit:
        raise DocumentError(f"{what} is larger than {limit // (1024 * 1024)} MB")


def _split_front_matter(text: str) -> tuple[dict[str, object], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return {}, text
    header, body = "\n".join(lines[1:end]), "\n".join(lines[end + 1 :])
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return _parse_simple_yaml(header), body
    try:
        meta = yaml.safe_load(header) or {}
    except yaml.YAMLError:  # hand-written front matter is often not strict YAML
        return _parse_simple_yaml(header), body
    return (meta if isinstance(meta, dict) else {}), body


def _parse_simple_yaml(header: str) -> dict[str, object]:
    """Fallback for flat ``key: value`` front matter when PyYAML is not installed."""
    meta: dict[str, object] = {}
    for line in header.splitlines():
        if ":" in line and not line.startswith((" ", "\t", "#")):
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip("'\"")
    return meta
