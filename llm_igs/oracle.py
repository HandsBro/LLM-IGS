"""LLM-based Oracle abstractions and implementations (Section 3.2, 4, 7.2 EXP-4)."""

from __future__ import annotations

import base64
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, List, Optional, Protocol, Sequence, TypeVar

from .hierarchy import normalize_label

T = TypeVar("T")

_MIME_TYPES = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "gif": "gif",
    "webp": "webp",
}

_YES_RE = re.compile(r"\byes\b", re.IGNORECASE)
_NO_RE = re.compile(r"\bno\b", re.IGNORECASE)
_NONE_RE = re.compile(r"^\s*['\"`]*none['\"`.,!\s]*$", re.IGNORECASE)
_ENGLISH_WORDS_RE = re.compile(r"\b[a-zA-Z]+\b")


class OracleAPIError(RuntimeError):
    """Raised when an LLM oracle fails after exhausting retries."""


@dataclass(frozen=True)
class Entity:
    """An entity (object) phi to be classified: either an image or a text description."""

    kind: str  # "image" or "text"
    name: str = ""
    text: Optional[str] = None
    image_base64: Optional[str] = None
    image_mime: str = "jpeg"

    @classmethod
    def from_image(cls, path: str | Path, name: Optional[str] = None) -> "Entity":
        p = Path(path)
        ext = p.suffix.lstrip(".").lower()
        mime = _MIME_TYPES.get(ext, ext or "jpeg")
        with open(p, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return cls(
            kind="image",
            name=name or p.stem,
            image_base64=encoded,
            image_mime=mime,
        )

    @classmethod
    def from_text(cls, text: str, name: str = "") -> "Entity":
        return cls(kind="text", name=name, text=text)


@dataclass(frozen=True)
class OracleResponse(Generic[T]):
    """Result returned by a single oracle interaction."""

    value: T
    tokens: int = 0
    raw_text: str = ""


class Oracle(Protocol):
    """Interface for an IGS oracle (LLM, crowdsourcing, majority-voting, or mock)."""

    def get_raw_category(self, entity: Entity) -> OracleResponse[str]:
        """Prompt the oracle for raw category description of ``entity`` (Section 4 & 5.2)."""
        ...

    def multiple_choice_query(
        self,
        entity: Entity,
        options: Sequence[str],
        is_root_selection: bool = False,
    ) -> OracleResponse[Optional[str]]:
        """Q_r(C, phi): choose one concept from ``options`` describing ``entity``, or None."""
        ...

    def verify_path(
        self,
        entity: Entity,
        concept_label: str,
        path_labels: Sequence[str],
    ) -> OracleResponse[bool]:
        """F(phi, q | pi(r, q)): verify if full root-to-q path is a valid classification."""
        ...

    def reachability_query(
        self,
        entity: Entity,
        concept_label: str,
    ) -> OracleResponse[bool]:
        """Q_r(q): boolean reachability query for conventional IGS baselines."""
        ...


def clean_raw_category(raw_text: str) -> str:
    """Extract clean lowercase English category words from raw LLM output."""
    words = _ENGLISH_WORDS_RE.findall(raw_text.lower())
    return " ".join(words) if words else raw_text.strip().lower()


def parse_yes_no(text: str) -> bool:
    """Parse a yes/no response robustly using word-boundary matching."""
    has_yes = bool(_YES_RE.search(text))
    has_no = bool(_NO_RE.search(text))
    if has_yes and not has_no:
        return True
    if has_no and not has_yes:
        return False
    # If both appear (e.g., verbose explanation), check which comes first.
    if has_yes and has_no:
        return _YES_RE.search(text).start() < _NO_RE.search(text).start()  # type: ignore[union-attr]
    return False


def match_option(raw_text: str, options: Sequence[str]) -> Optional[str]:
    """Match an LLM multiple-choice answer back to one of the provided options.

    Mitigates formatting noise (quotes, punctuation, capitalization, underscores vs spaces)
    and rejects hallucinated categories not present in ``options`` (Paper Section 8).
    """
    if not raw_text:
        return None

    cleaned = raw_text.strip().strip(" '\"`.,!?:;\n\r\t")
    if not cleaned or _NONE_RE.match(cleaned):
        return None

    norm_to_option = {normalize_label(opt): opt for opt in options}
    norm_cleaned = normalize_label(cleaned)
    if norm_cleaned in norm_to_option:
        return norm_to_option[norm_cleaned]

    # Fallback: if the model returned a short sentence containing exactly one unique option.
    # Sort longer options first to avoid substring collisions.
    matched: List[str] = []
    padded = f" {norm_cleaned} "
    for norm_opt, orig_opt in sorted(norm_to_option.items(), key=lambda x: len(x[0]), reverse=True):
        if f" {norm_opt} " in padded:
            matched.append(orig_opt)
    if len(matched) == 1:
        return matched[0]
    return None


class OpenAIOracle:
    """LLM-based oracle powered by an OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        client=None,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        if client is not None:
            self.client = client
        else:
            from openai import OpenAI

            resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
            kwargs = {"api_key": resolved_key}
            if resolved_url:
                kwargs["base_url"] = resolved_url
            self.client = OpenAI(**kwargs)

    def _build_messages(self, entity: Entity, prompt_text: str) -> List[dict]:
        if entity.kind == "image":
            if not entity.image_base64:
                raise ValueError("Image entity is missing base64 data.")
            return [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{entity.image_mime};base64,{entity.image_base64}"
                            },
                        },
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
        if entity.kind == "text":
            return [
                {
                    "role": "user",
                    "content": f"Item description: {entity.text}\n\n{prompt_text}",
                }
            ]
        raise ValueError(f"Unsupported entity kind: {entity.kind}")

    def _call_llm(self, messages: List[dict]) -> tuple[str, int]:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                )
                content = response.choices[0].message.content or ""
                usage = getattr(response, "usage", None)
                total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
                return content, total_tokens
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(self.retry_delay * (2**attempt))
        raise OracleAPIError(
            f"LLM call failed after {self.max_retries} attempts: {last_error}"
        ) from last_error

    def get_raw_category(self, entity: Entity) -> OracleResponse[str]:
        if entity.kind == "image":
            prompt = (
                "In one or two words, tell me what specific category the object "
                "in this picture belongs to."
            )
        else:
            prompt = (
                "In one or two words, describe the specific category of the input item."
            )
        raw, tokens = self._call_llm(self._build_messages(entity, prompt))
        return OracleResponse(value=clean_raw_category(raw), tokens=tokens, raw_text=raw)

    def multiple_choice_query(
        self,
        entity: Entity,
        options: Sequence[str],
        is_root_selection: bool = False,
    ) -> OracleResponse[Optional[str]]:
        if not options:
            return OracleResponse(value=None, tokens=0, raw_text="")

        options_list = list(options)
        if is_root_selection:
            prompt = (
                f"You are an expert in data labeling. Does there exist one category from "
                f"{options_list} that matches the input item? Give no explanation and "
                f"directly return the single best choice from the options, or return 'NONE' "
                f"if no option matches."
            )
        else:
            prompt = (
                f"You are an expert in data labeling. Does there exist one category from "
                f"{options_list} that matches the input item? Give no explanation and "
                f"directly return the single best choice from the options, or return 'NONE' "
                f"if there is no correct category and more generalized choices will be "
                f"offered in the next round."
            )
        raw, tokens = self._call_llm(self._build_messages(entity, prompt))
        choice = match_option(raw, options_list)
        return OracleResponse(value=choice, tokens=tokens, raw_text=raw)

    def verify_path(
        self,
        entity: Entity,
        concept_label: str,
        path_labels: Sequence[str],
    ) -> OracleResponse[bool]:
        trajectory = ", ".join(path_labels)
        item_word = "image" if entity.kind == "image" else "item"
        prompt = (
            f"Given the classification path [{trajectory}], is this a correct "
            f"hierarchical classification for this {item_word} under category "
            f"'{concept_label}'? Your answer must be one word: 'yes' or 'no'."
        )
        raw, tokens = self._call_llm(self._build_messages(entity, prompt))
        return OracleResponse(value=parse_yes_no(raw), tokens=tokens, raw_text=raw)

    def reachability_query(
        self,
        entity: Entity,
        concept_label: str,
    ) -> OracleResponse[bool]:
        prompt = (
            f"Is this item in the category of '{concept_label}'? "
            f"Your answer must contain one word 'yes' or 'no' only."
        )
        raw, tokens = self._call_llm(self._build_messages(entity, prompt))
        return OracleResponse(value=parse_yes_no(raw), tokens=tokens, raw_text=raw)


class MajorityVotingOracle:
    """Aggregates multiple oracles via majority voting (Paper Section 7.2, EXP-4).

    Ties are broken arbitrarily (or reproducibly when ``rng`` is provided).
    """

    def __init__(
        self,
        oracles: Sequence[Oracle],
        rng: Optional[random.Random] = None,
    ) -> None:
        if not oracles:
            raise ValueError("MajorityVotingOracle requires at least one oracle.")
        self.oracles = list(oracles)
        self.rng = rng or random.Random()

    def _vote(self, values: Sequence[T]) -> T:
        counts = Counter(values)
        max_count = max(counts.values())
        winners = [val for val, cnt in counts.items() if cnt == max_count]
        if len(winners) == 1:
            return winners[0]
        return self.rng.choice(winners)

    def get_raw_category(self, entity: Entity) -> OracleResponse[str]:
        responses = [oracle.get_raw_category(entity) for oracle in self.oracles]
        total_tokens = sum(r.tokens for r in responses)
        winner = self._vote([r.value for r in responses])
        return OracleResponse(value=winner, tokens=total_tokens)

    def multiple_choice_query(
        self,
        entity: Entity,
        options: Sequence[str],
        is_root_selection: bool = False,
    ) -> OracleResponse[Optional[str]]:
        responses = [
            oracle.multiple_choice_query(entity, options, is_root_selection=is_root_selection)
            for oracle in self.oracles
        ]
        total_tokens = sum(r.tokens for r in responses)
        winner = self._vote([r.value for r in responses])
        return OracleResponse(value=winner, tokens=total_tokens)

    def verify_path(
        self,
        entity: Entity,
        concept_label: str,
        path_labels: Sequence[str],
    ) -> OracleResponse[bool]:
        responses = [
            oracle.verify_path(entity, concept_label, path_labels)
            for oracle in self.oracles
        ]
        total_tokens = sum(r.tokens for r in responses)
        winner = self._vote([r.value for r in responses])
        return OracleResponse(value=winner, tokens=total_tokens)

    def reachability_query(
        self,
        entity: Entity,
        concept_label: str,
    ) -> OracleResponse[bool]:
        responses = [oracle.reachability_query(entity, concept_label) for oracle in self.oracles]
        total_tokens = sum(r.tokens for r in responses)
        winner = self._vote([r.value for r in responses])
        return OracleResponse(value=winner, tokens=total_tokens)
