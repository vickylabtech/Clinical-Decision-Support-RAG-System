"""Lightweight, deterministic intent routing for clinical drug queries.

Supported routes:
- SINGLE_DRUG_QA
- DRUG_COMPARISON
- UNKNOWN

Drug names are supplied dynamically by the application. The router does not
load models, call external APIs, access Qdrant, or perform retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class QueryIntent(str, Enum):
    """Workflow selected for a user's query."""

    SINGLE_DRUG_QA = "single_drug_qa"
    DRUG_COMPARISON = "drug_comparison"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RouteDecision:
    """Intent classification, detected drug names, and debug explanation."""

    intent: QueryIntent
    reason: str
    recognized_drugs: tuple[str, ...] = ()


class QueryRouter:
    """Classify queries using inexpensive, deterministic text rules."""

    COMPARISON_PATTERNS = (
        re.compile(r"\bcompare\b", re.IGNORECASE),
        re.compile(r"\bcomparison\b", re.IGNORECASE),
        re.compile(r"\bcontrast\b", re.IGNORECASE),
        re.compile(r"\bdifferences?\s+between\b", re.IGNORECASE),
        re.compile(r"\bversus\b|\bvs\.?\b", re.IGNORECASE),
    )

    NOT_YET_SUPPORTED_PATTERNS = (
        re.compile(r"\bsummar(?:ize|ise|y)\b", re.IGNORECASE),
        re.compile(
            r"\b(previous|prior|above)\s+(answer|response|result)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(follow[- ]?up|second drug|first drug|the other drug)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(my patient|this patient|the patient|patient's|patient has|patient is)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(cross[- ]?check|check against)\b", re.IGNORECASE),
    )

    # General clinical terminology; drug names are matched separately below.
    CLINICAL_TERMS = frozenset(
        {
            "drug", "drugs", "medicine", "medicines", "medication",
            "medications", "tablet", "tablets", "dose", "doses", "dosage",
            "contraindication", "contraindications", "adverse", "effect",
            "effects", "side", "interaction", "interactions", "warning",
            "warnings", "precaution", "precautions", "renal", "kidney",
            "hepatic", "liver", "pregnancy", "lactation", "bleeding",
            "egfr", "ckd", "inr", "pharmacokinetic", "pharmacology",
        }
    )

    def __init__(self, known_drugs: Iterable[str] | None = None) -> None:
        """Initialize with drug names supplied by the document catalogue.

        Both ingredient names and active moiety names may be supplied. The
        original display form is retained for the returned route decision.
        """

        if known_drugs is None:
            supplied_drugs: Iterable[str] = ()
        elif isinstance(known_drugs, str):
            supplied_drugs = (known_drugs,)
        else:
            supplied_drugs = known_drugs

        # Deduplicate case-insensitively while retaining a readable source name.
        unique_drugs: dict[str, str] = {}
        for drug in supplied_drugs:
            if not isinstance(drug, str) or not drug.strip():
                continue

            display_name = " ".join(drug.split())
            normalized_name = display_name.casefold()
            unique_drugs.setdefault(normalized_name, display_name)

        # Longer phrases are checked first. This helps distinguish an ingredient
        # name (e.g. "Warfarin sodium") from its shorter active-moiety alias.
        self.known_drugs = tuple(
            sorted(unique_drugs.values(), key=lambda name: (-len(name), name.casefold()))
        )

        self.drug_patterns = tuple(
            (
                drug,
                re.compile(
                    rf"(?<![a-z0-9]){re.escape(drug)}(?![a-z0-9])",
                    re.IGNORECASE,
                ),
            )
            for drug in self.known_drugs
        )

    def classify(self, query: str) -> RouteDecision:
        """Classify a query and return any catalogue drug names it mentions."""

        if not isinstance(query, str) or not query.strip():
            return RouteDecision(
                intent=QueryIntent.UNKNOWN,
                reason="The query is empty or is not a string.",
            )

        text = query.strip()
        recognized_drugs = self._find_known_drugs(text)

        if self._matches_any(self.NOT_YET_SUPPORTED_PATTERNS, text):
            return RouteDecision(
                intent=QueryIntent.UNKNOWN,
                reason=(
                    "The request needs a workflow not implemented "
                    "in the current router."
                ),
                recognized_drugs=recognized_drugs,
            )

        has_clinical_signal = self._has_clinical_signal(text, recognized_drugs)
        asks_for_comparison = self._matches_any(self.COMPARISON_PATTERNS, text)

        if asks_for_comparison and has_clinical_signal:
            return RouteDecision(
                intent=QueryIntent.DRUG_COMPARISON,
                reason=(
                    "A comparison request with a recognized drug "
                    "or clinical-domain signal was detected."
                ),
                recognized_drugs=recognized_drugs,
            )

        if has_clinical_signal:
            return RouteDecision(
                intent=QueryIntent.SINGLE_DRUG_QA,
                reason=(
                    "A recognized drug or clinical-domain term was detected "
                    "without a supported comparison request."
                ),
                recognized_drugs=recognized_drugs,
            )

        return RouteDecision(
            intent=QueryIntent.UNKNOWN,
            reason=(
                "No supported drug-information intent or "
                "clinical-domain signal was detected."
            ),
            recognized_drugs=recognized_drugs,
        )

    @staticmethod
    def _matches_any(patterns: Iterable[re.Pattern[str]], text: str) -> bool:
        return any(pattern.search(text) for pattern in patterns)

    def _find_known_drugs(self, text: str) -> tuple[str, ...]:
        """Return matched catalogue names in query order.

        When a longer ingredient name contains a shorter active-moiety name,
        prefer the longer match for that occurrence. Repeated mentions of the
        same catalogue name are returned only once.
        """

        matches: list[tuple[int, int, str]] = []

        for drug_name, pattern in self.drug_patterns:
            for match in pattern.finditer(text):
                matches.append((match.start(), match.end(), drug_name))

        if not matches:
            return ()

        # For overlapping aliases, retain the longest matching phrase.
        selected: list[tuple[int, int, str]] = []
        for candidate in sorted(
            matches,
            key=lambda item: (item[0], -(item[1] - item[0]), item[2].casefold()),
        ):
            start, end, drug_name = candidate
            is_contained_alias = any(
                existing_start <= start
                and end <= existing_end
                and (existing_end - existing_start) > (end - start)
                for existing_start, existing_end, _ in matches
            )
            if is_contained_alias:
                continue

            # Avoid returning two partial aliases for the same overlapping text.
            overlaps_selected = any(
                start < existing_end and existing_start < end
                for existing_start, existing_end, _ in selected
            )
            if not overlaps_selected:
                selected.append(candidate)

        selected.sort(key=lambda item: item[0])

        recognized: list[str] = []
        seen: set[str] = set()
        for _, _, drug_name in selected:
            key = drug_name.casefold()
            if key not in seen:
                seen.add(key)
                recognized.append(drug_name)

        return tuple(recognized)

    def _has_clinical_signal(
        self,
        text: str,
        recognized_drugs: tuple[str, ...],
    ) -> bool:
        """Check for clinical terminology or a recognized drug name."""

        words = set(re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", text.casefold()))
        return bool(words.intersection(self.CLINICAL_TERMS) or recognized_drugs)
