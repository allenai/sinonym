"""
Configuration types for Chinese name processing.

This module contains immutable configuration classes that hold all static
data structures and patterns used by the Chinese name detection system.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from sinonym.chinese_names_data import VALID_CHINESE_ONSETS
from sinonym.name_punctuation import (
    INVISIBLE_MARKUP_DELETE_TRANSLATION,
    APOSTROPHE_FOLD_TRANSLATION,
    HYPHEN_FOLD_TRANSLATION,
    NAME_JOINER_DELETE_TRANSLATION,
)
from sinonym.patterns import (
    CLEAN_PATTERN,
    COMPREHENSIVE_CJK_PATTERN,
    FORBIDDEN_PATTERNS_REGEX,
    HAN_ROMAN_SPLITTER,
)

MIN_PARSING_TOKENS = 2


@dataclass(frozen=True, slots=True)
class _FrozenTranslationTable(Mapping[int, str | None]):
    """Pickle-safe immutable mapping accepted by ``str.translate``."""

    _values: Mapping[int, str | None]

    def __init__(self, values: Mapping[int, str | None]) -> None:
        object.__setattr__(self, "_values", MappingProxyType(dict(values)))

    def __getitem__(self, key: int) -> str | None:
        return self._values[key]

    def __iter__(self) -> Iterator[int]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __reduce__(self) -> tuple[type[_FrozenTranslationTable], tuple[dict[int, str | None]]]:
        """Rebuild through the constructor because mapping proxies are not picklable."""
        return _FrozenTranslationTable, (dict(self._values),)


@dataclass(frozen=True)
class ChineseNameConfig:
    """Immutable configuration containing all static data structures - Scala case class style."""

    # Required data files
    required_files: tuple[str, ...]

    # Precompiled regex patterns (immutable)
    sep_pattern: re.Pattern[str]
    cjk_pattern: re.Pattern[str]
    digits_pattern: re.Pattern[str]
    whitespace_pattern: re.Pattern[str]
    camel_case_pattern: re.Pattern[str]
    # Pre-compiled regex patterns for mixed-token processing
    han_roman_splitter: re.Pattern[str]
    ascii_alpha_pattern: re.Pattern[str]
    clean_roman_pattern: re.Pattern[str]
    camel_case_finder: re.Pattern[str]
    clean_pattern: re.Pattern[str]
    forbidden_patterns_regex: re.Pattern[str]

    # Character translation table
    hyphens_apostrophes_tr: Mapping[int, str | None]

    # Unicode hyphen/apostrophe variants folded to their ASCII form. Without this they fall
    # outside clean_roman_pattern and are DELETED, which destroys the author-supplied syllable
    # boundary that `Cui'e` and `Ji-Ae` carry: `Cui’e` reached the splitter as `Cuie`.
    roman_punctuation_fold_tr: Mapping[int, str | None]

    # Pre-sorted Chinese onsets for phonetic validation (performance optimization)
    sorted_chinese_onsets: tuple[str, ...]

    # Log probability defaults
    default_surname_logp: float
    default_given_logp: float
    compound_penalty: float

    # Core processing constants
    max_name_length: int  # Maximum allowed name length
    min_tokens_required: int  # Minimum tokens for valid name parsing

    # Parsing scoring constants
    poor_score_threshold: float  # Score below which parsing is considered poor

    # When True, preserve clean authored Chinese and Korean given-name styling (joined forms like
    # "Peidong"/"Jinho", CamelCase like "JinHo", and lowercase post-hyphen tails like
    # "Pei-dong"/"Da-eun") instead of forcing "Pei-Dong"/"Jin-Ho".
    preserve_given_style: bool = False

    def __post_init__(self) -> None:
        """Validate scalar invariants and freeze translation mappings."""
        if (
            isinstance(self.min_tokens_required, bool)
            or not isinstance(self.min_tokens_required, int)
            or self.min_tokens_required < MIN_PARSING_TOKENS
        ):
            message = "min_tokens_required must be an integer >= 2"
            raise ValueError(message)
        if not isinstance(self.hyphens_apostrophes_tr, _FrozenTranslationTable):
            object.__setattr__(
                self,
                "hyphens_apostrophes_tr",
                _FrozenTranslationTable(self.hyphens_apostrophes_tr),
            )
        if not isinstance(self.roman_punctuation_fold_tr, _FrozenTranslationTable):
            object.__setattr__(
                self,
                "roman_punctuation_fold_tr",
                _FrozenTranslationTable(self.roman_punctuation_fold_tr),
            )

    @classmethod
    def create_default(cls) -> ChineseNameConfig:
        """Factory method to create default configuration - Scala apply() equivalent."""
        return cls(
            required_files=("familyname_orcid.csv", "givenname_orcid.csv"),
            sep_pattern=re.compile(r"[·‧.\u2011-\u2015﹘﹣－⁃₋•∙⋅˙ˑːˉˇ˘˚˛˜˝]+"),
            cjk_pattern=COMPREHENSIVE_CJK_PATTERN,
            digits_pattern=re.compile(r"\d"),
            whitespace_pattern=re.compile(r"\s+"),
            camel_case_pattern=re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z][a-z]+|[A-Z]+(?=$)"),
            # Pre-compiled regex patterns for mixed-token processing
            han_roman_splitter=HAN_ROMAN_SPLITTER,
            ascii_alpha_pattern=re.compile(r"[A-Za-z]"),
            clean_roman_pattern=re.compile(
                r"[^A-Za-z\u00C0-\u00FF\u0100-\u024F\u1E00-\u1EFF-''']",
            ),  # PRESERVE ASCII letters, Latin-1 Supplement (À-ÿ), Latin Extended-A (Ā-ſ), Latin Extended-B (ǀ-ɏ), Latin Extended Additional (Ḁ-ỿ, Vietnamese ậ/ễ/ự), hyphens and apostrophes for romanization systems
            camel_case_finder=re.compile(r"[A-Z][a-z]+"),
            clean_pattern=CLEAN_PATTERN,
            forbidden_patterns_regex=FORBIDDEN_PATTERNS_REGEX,
            hyphens_apostrophes_tr=NAME_JOINER_DELETE_TRANSLATION,
            roman_punctuation_fold_tr=APOSTROPHE_FOLD_TRANSLATION
            | HYPHEN_FOLD_TRANSLATION
            | INVISIBLE_MARKUP_DELETE_TRANSLATION,
            sorted_chinese_onsets=tuple(sorted(VALID_CHINESE_ONSETS, key=len, reverse=True)),
            default_surname_logp=-15.0,
            default_given_logp=-15.0,
            compound_penalty=0.1,
            max_name_length=100,
            min_tokens_required=2,
            poor_score_threshold=-25.0,
        )

    def with_log_probabilities(self, surname_logp: float, given_logp: float) -> ChineseNameConfig:
        """Immutable update method for log probabilities."""
        return replace(self, default_surname_logp=surname_logp, default_given_logp=given_logp)
