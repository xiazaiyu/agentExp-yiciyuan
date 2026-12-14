"""Builders shared by the utilization and maintenance tests."""

import hashlib
import re

import numpy as np

from agentexp.model import Condition, Conditions, EvidenceRef, ExperienceUnit, Lesson, Procedure
from agentexp.organization import index_unit
from agentexp.store import SQLiteGraphStore


class FakeEmbedder:
    """Test double for the vector path: a deterministic vector per word, summed and normalized,
    so texts that share words are close. The library itself never uses it."""

    def __init__(self, dim: int = 64, name: str = "fake") -> None:
        self.dim = dim
        self.name = name

    def embed(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(self.dim)
            for word in re.findall(r"\w+", text.lower()):
                seed = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
                vec += np.random.default_rng(seed).standard_normal(self.dim)
            norm = np.linalg.norm(vec)
            out.append((vec / norm if norm else vec).tolist())
        return out


# Vector-dependent tests (duplicates, similarity links) use the fake embedder; the library
# default is no embedder, which tests reach with ``ExperienceLibrary(store)``.
EMBEDDER = FakeEmbedder()


def admit(store: SQLiteGraphStore, unit: ExperienceUnit) -> ExperienceUnit:
    unit = unit.model_copy(update={"status": "admitted"})
    store.put_unit(unit)
    index_unit(store, EMBEDDER, unit)
    return unit


def env_check_lesson(trajectory_id: str) -> ExperienceUnit:
    return ExperienceUnit(
        guidance=Lesson(
            text="Compare declared dependencies with the active environment before changing application code."
        ),
        conditions=Conditions(
            when="tests fail at import time with ModuleNotFoundError",
            items=[
                Condition(
                    kind="permission",
                    statement="can inspect the environment",
                    key="permission:read_env",
                ),
                Condition(
                    kind="environment",
                    statement="the tests run in the environment being inspected",
                    essential=False,
                ),
            ],
        ),
        evidence=[EvidenceRef(trajectory_id=trajectory_id, step_span=(0, 2))],
        types=["success"],
    )


def install_procedure(trajectory_id: str) -> ExperienceUnit:
    return ExperienceUnit(
        guidance=Procedure(
            name="install_declared_dependencies",
            description="Install the declared dependencies when ModuleNotFoundError shows one is missing.",
            steps=["pip install -r requirements.txt", "rerun the import check"],
        ),
        conditions=Conditions(
            when="ModuleNotFoundError for a declared dependency missing from the environment",
            items=[
                Condition(
                    kind="permission",
                    statement="may modify the environment",
                    key="permission:write_env",
                )
            ],
        ),
        evidence=[EvidenceRef(trajectory_id=trajectory_id, step_span=(3, 4))],
        types=["corrective"],
    )
