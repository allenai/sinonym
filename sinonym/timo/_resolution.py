"""Structured TIMO contracts and terminal author resolution.

The resolver receives structured source fields so source fallback is lossless. Scalar
and batch inference run on ``SourceAuthorFields.full_name()``, matching the
existing ``fullNameOf`` sequence and deliberately excluding suffix. Source
labels ordinarily preserve lineage rather than establish semantic roles, but
a closed set of reviewed structured shapes may use their placement as direct
evidence.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from dataclasses import replace
from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, StrictStr, root_validator

from sinonym.chinese_names_data import (
    HAN_SURNAME_POSITION_READINGS,
    NAME_ORDER_ROUTING_CANTONESE_SOUTHEAST_ASIAN_SURNAMES,
    NAME_ORDER_ROUTING_COMMON_CHINESE_SURNAMES,
    REVIEWED_ATOMIC_KOREAN_GIVEN_FORMS,
    VALID_CHINESE_ONSETS,
    VALID_CHINESE_RIMES,
    VIETNAMESE_SURNAMES,
)
from sinonym.coretypes import NameComponents, ParsedName, ParseResult
from sinonym.coretypes.routing_resolution import (
    ApplyAssignment,
    EvidenceFailure,
    HardScalarConstraint,
    HardScalarMaterializationFailure,
    PreserveBaseline,
    ResolutionAction,
    ResolutionProvenance,
    ResolutionReason,
    resolution_decision_spec,
)
from sinonym.name_punctuation import ROMAN_HYPHEN_LIKE
from sinonym.pipeline.name_order_routing import given_chain_cap_parsed, pp_abstain_parsed
from sinonym.services.compound_surnames import credential_join, fold_word, listed_compound_suffix
from sinonym.services.east_asian_name_order import JAPANESE_ML_THRESHOLD
from sinonym.services.non_person import (
    CJK_NON_PERSON_SUFFIX_MARKERS,
    REVIEWED_HANGUL_ORGANIZATION_MARKERS,
    reviewed_non_person_source_pattern,
)
from sinonym.services.order_prior import corpus_surname_for
from sinonym.services.person_name_normalization import (
    EAST_ASIAN_GIVEN_HOMOGRAPH_PARTICLES,
    EAST_ASIAN_GIVEN_SYLLABLES,
    EAST_ASIAN_SURNAMES,
    EDGE_FAMILY_PARTICLES,
    PersonNameNormalizationService,
    PersonNameOutcome,
    reviewed_closed_comma_credential_tail_head,
    reviewed_source_cleanup_pattern,
)
from sinonym.services.slavic_initials import is_digraph_initials_surname, is_dotted_initial
from sinonym.services.surname_first_words import surname_first_initials
from sinonym.services.token_order_prior import surname_first_pair, token_role
from sinonym.utils.given_name_words import is_given_name_word, is_given_name_word_before_chinese_surname
from sinonym.utils.unsplit_given_words import is_listed_unsplit_given_word, standalone_words

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sinonym.detector import ChineseNameDetector


LOGGER = logging.getLogger(__name__)

# Routed batch components must be fully Romanized. Scalar canonicals may retain
# CJK, but a CJK surname beside Latin components is an unsafe mixed-script split.
_CJK_LETTER_NAME_MARKERS = (
    "CJK UNIFIED IDEOGRAPH",
    "CJK COMPATIBILITY IDEOGRAPH",
    "HIRAGANA",
    "KATAKANA",
    "HANGUL",
    "BOPOMOFO LETTER",
    "IDEOGRAPHIC ITERATION MARK",
)
_KATAKANA_GENERATION_SUFFIXES = frozenset(
    {
        "ジュニア",
        "シニア",
        "ザサード",
        "ザセカンド",
        "ザフォース",
        "サード",
        "セカンド",
        "フォース",
    },
)
_CATALOG_SEPARATORS = frozenset({",", "\u3001", "\uff0c"})
_REVIEWED_JR_FORMS = frozenset({"Jr", "Jr.", "jr", "jr."})
_STRUCTURAL_ROMAN_HYPHEN_TRANSLATION = str.maketrans(dict.fromkeys(ROMAN_HYPHEN_LIKE, "-"))
# Spanish / Portuguese given-name phrases (María del Carmen, José de Jesús). Of ORCID people writing one in the middle field,
# 66-90% registered only the written last name as family name and 0-19% the phrase with it; da Conceição, das Dores
# and de los Santos are ambiguous or surnames and are left out.
GIVEN_NAME_PHRASES = tuple(
    tuple(phrase.split())
    for phrase in (
        "de los angeles", "de las mercedes", "del carmen", "del pilar", "de lourdes", "del rosario", "de la paz",
        "del socorro", "de la luz", "del mar", "da gloria", "de fatima", "de jesus", "das gracas",
    )
)
# Written at the start of last_name (Diana / - / del Carmen Torres Corrales), only these are mostly a given name: 73-87%
# of ORCID people registered the rest of the last name and 0-9% the phrase with it; de Jesus is a surname about half
# the time there.
LAST_FIELD_GIVEN_NAME_PHRASES = tuple(
    tuple(phrase.split())
    for phrase in ("del mar", "de lourdes", "del carmen", "del pilar", "de los angeles", "de las mercedes", "del socorro")
)
# Opening a middle field that goes on with surname words (Maria / das Graças Carvalho / Ferriani), only these are mostly
# a given name: of ORCID people whose corpus mentions have that shape, at least 80% (and at least 10 people) registered
# the phrase in the given name (das Dores qualifies in this layout, unlike as a whole middle field). de Jesus (67%),
# da Conceição (77%) and de la Cruz (51%) are left as written.
MIDDLE_HEAD_GIVEN_NAME_PHRASES = tuple(
    tuple(phrase.split())
    for phrase in (
        "de fatima", "de los angeles", "de cassia", "do socorro", "do carmo", "de lourdes", "das gracas", "del carmen",
        "de nazare", "de las mercedes", "de la caridad", "de la luz", "del pilar", "das chagas", "do rosario", "de maria",
        "de la paz", "das dores", "da graca", "da gloria", "de tarso", "de las nieves", "de los milagros", "da penha",
        "del rosario", "del mar", "de kassia", "do ceu", "de lurdes", "del rocio", "do amparo", "del socorro",
    )
)
_GIVEN_NAME_PHRASE_HEADS = frozenset(
    phrase[0] for phrase in (*GIVEN_NAME_PHRASES, *LAST_FIELD_GIVEN_NAME_PHRASES, *MIDDLE_HEAD_GIVEN_NAME_PHRASES)
)

# Georgian has no letter case: title-casing a Mkhedruli word turns its first letter into a Mtavruli capital (U+1C90..)
_MKHEDRULI = {code: ord(chr(code).lower()) for code in range(0x1C90, 0x1CC0) if chr(code).lower() != chr(code)}


_MTAVRULI_RE = re.compile("[\u1c90-\u1cbf]")


def _mkhedruli(text: str) -> str:
    return text.translate(_MKHEDRULI) if _MTAVRULI_RE.search(text) else text


def _is_initial_word(word: str) -> bool:
    """``S.`` or ``S``; a lowercase connective (``e``, ``y``) is not an initial."""
    letters = word.rstrip(".")
    return word.endswith(".") or (len(letters) == 1 and letters.isupper())


_COMMON_CHINESE_SURNAMES_NOT_LEE = NAME_ORDER_ROUTING_COMMON_CHINESE_SURNAMES - {"lee"}


def _chinese_surname_before_listed_given(first: str, last: str) -> bool:
    """``Wang / - / Lina``: a common Chinese surname, then a never-split word the corpus uses mostly as a given name.

    The never-split list keeps such names off the Chinese path, which used to put them in given-first order. Unlike the
    role prior below it also takes a two-letter surname (``Su / Anna``): among source-supplied ORCID people with this
    shape, 14 register the first field as their family name and 1 the last field.
    """
    return (
        _fold_name_word(first) in _COMMON_CHINESE_SURNAMES_NOT_LEE
        and is_listed_unsplit_given_word(last)
        and token_role(last) == "given"
    )


def _recase_upper_words(parse: NameComponents, selected: NameComponents) -> NameComponents:
    """``parse`` with each all-caps source word in the casing the normalized parse gave it (``MARIA`` -> ``Maria``)."""
    casing = {}
    for word in f"{selected.given_name} {selected.middle_name} {selected.surname}".split():
        casing.setdefault(_fold_name_word(word), word)

    def recase_word(word: str) -> str:
        if not word.isupper() or len(word) < 2:  # noqa: PLR2004
            return word
        folded = _fold_name_word(word)
        return word.lower() if folded in EDGE_FAMILY_PARTICLES else casing.get(folded, word)

    def recase(text: str) -> str:
        return " ".join(recase_word(word) for word in text.split())

    return NameComponents(
        given_name=recase(parse.given_name), middle_name=recase(parse.middle_name), surname=recase(parse.surname), suffix="",
    )


def _middle_head_given_name_phrase(
    first: list[str], middle: list[str], middle_folded: tuple[str, ...], last: list[str],
) -> NameComponents | None:
    """``Maria / das Graças Carvalho / Ferriani`` -> given ``Maria das Graças``, surname ``Carvalho Ferriani``."""
    for phrase in MIDDLE_HEAD_GIVEN_NAME_PHRASES:
        width = len(phrase)
        rest = middle[width:]
        if rest and middle_folded[:width] == phrase and not any(_is_initial_word(word) for word in rest):
            return NameComponents(
                given_name=" ".join(first + middle[:width]), middle_name="", surname=" ".join(rest + last), suffix="",
            )
    return None


def _last_field_given_name_phrase(
    first: list[str], middle: list[str], last: list[str], last_folded: tuple[str, ...],
) -> NameComponents | None:
    """``Diana / - / del Carmen Torres Corrales`` -> given ``Diana del Carmen``, surname ``Torres Corrales``."""
    if middle:
        return None
    for phrase in LAST_FIELD_GIVEN_NAME_PHRASES:
        width = len(phrase)
        if len(last) > width and last_folded[:width] == phrase:
            return NameComponents(
                given_name=" ".join(first + last[:width]), middle_name="", surname=" ".join(last[width:]), suffix="",
            )
    return None


@lru_cache(maxsize=65536)
def _fold_name_word(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", word).casefold() if not unicodedata.combining(ch))
_REVIEWED_JR_ORGANIZATION_WORDS = frozenset(
    {
        "academy",
        "board",
        "college",
        "department",
        "engineering",
        "institute",
        "laboratory",
        "school",
        "university",
    },
)
_MIDDLE_DOT = "\u00b7"
_MIDDLE_DOT_PERSON_PUNCTUATION = frozenset({"'", "\u2019", "-", "\u2010", "\u2011", "."})
_REVIEWED_JR_FAMILY_PARTICLES = frozenset(
    {
        "al",
        "ap",
        "ben",
        "bin",
        "da",
        "dal",
        "das",
        "de",
        "del",
        "della",
        "den",
        "der",
        "di",
        "dos",
        "du",
        "el",
        "ibn",
        "la",
        "las",
        "le",
        "los",
        "st",
        "ten",
        "ter",
        "ud",
        "ur",
        "van",
        "von",
        "zu",
        "zum",
        "zur",
    },
)
_UNICODE_LETTER_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_MULTI_INITIAL_TOKEN_RE = re.compile(r"(?:[^\W\d_]\.){2,}[^\W\d_]?\.?$", re.UNICODE)
_ASCII_WORD_RE = re.compile(r"[A-Za-z]+")
_ASCII_HYPHENATED_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
_ASCII_INITIAL_RE = re.compile(r"[A-Za-z]\.?")
_DOTTED_INITIAL_RE = re.compile(r"[^\W\d_]\.", re.UNICODE)
_JOINED_UPPERCASE_SURNAME_RE = re.compile(r"([A-Z]{2,})([A-Z][a-z]+(?:-[A-Za-z][a-z]+)*)")
_TITLED_GIVEN_RE = re.compile(r"(?:Dr\.|Prof\.) ([^\s]+)")
_TRAILING_AFFILIATION_SURNAME_RE = re.compile(r"[A-Z][a-z]+a")
_MIN_DOTTED_SOURCE_INITIALS = 2
_MAX_DOTTED_SOURCE_INITIALS = 3
_DETACHED_ACUTE = "\u00b4"
_DETACHED_TILDE = "\u02dc"
_DETACHED_DIACRITIC_TOKEN_RE = re.compile(rf"(?<!\S)[{_DETACHED_ACUTE}{_DETACHED_TILDE}](?!\S)")
_DETACHED_DIACRITIC_SPAN_RE = re.compile(
    rf"(?P<head>[^\W\d_]+)\s+(?P<mark>[{_DETACHED_ACUTE}{_DETACHED_TILDE}])\s+(?P<tail>[^\W\d_]+)",
    re.UNICODE,
)
_DETACHED_DIACRITIC_SPECS = {
    _DETACHED_ACUTE: ("\u0301", frozenset("aeiouy")),
    _DETACHED_TILDE: ("\u0303", frozenset("ano")),
}
_DETACHED_DIACRITIC_TRANSLITERATION_CONTROLS = frozenset(
    {
        ("cui", "e"),
        ("ma", "ayan"),
        ("o", "connor"),
        ("p", "eng"),
        ("sa", "di"),
        ("ts", "ai"),
    },
)
_REVIEWED_TRAILING_AFFILIATION_ROSTERS = frozenset(
    {
        (
            ("su-sui", "", "lina"),
            ("wei-shen", "", "taia"),
            ("kwo-ting", "", "fanga"),
        ),
        (
            ("ing", "", "zhanga"),
            ("yuan", "", "hua"),
            ("lei", "", "songa"),
            ("hongdian", "", "lua"),
            ("jian", "", "wanga"),
            ("qingqing", "", "liua"),
        ),
    },
)
_REVIEWED_TRAILING_AFFILIATION_ROSTER_SIZES = frozenset(len(roster) for roster in _REVIEWED_TRAILING_AFFILIATION_ROSTERS)
_REVIEWED_CLEANUP_PREFIX_CREDENTIAL_KEYS = frozenset({"dnb"})
_CYRILLIC_NAME_TOKEN_RE = re.compile(r"[\u0410-\u042f\u0401][\u0410-\u044f\u0401\u0451'\u2019-]+")
_FEMININE_CYRILLIC_SURNAME_SUFFIXES = (
    "\u043e\u0432\u0430",
    "\u0435\u0432\u0430",
    "\u0441\u043a\u0430\u044f",
    "\u0446\u043a\u0430\u044f",
)
_MASCULINE_CYRILLIC_SURNAME_SUFFIXES = ("\u0441\u043a\u0438\u0439", "\u0446\u043a\u0438\u0439")
_FEMININE_CYRILLIC_PATRONYMIC_SUFFIXES = ("\u043e\u0432\u043d\u0430", "\u0435\u0432\u043d\u0430")
_MASCULINE_CYRILLIC_PATRONYMIC_SUFFIXES = ("\u043e\u0432\u0438\u0447", "\u0435\u0432\u0438\u0447")
_CYRILLIC_PATRONYMIC_SUFFIXES = (
    *_FEMININE_CYRILLIC_PATRONYMIC_SUFFIXES,
    *_MASCULINE_CYRILLIC_PATRONYMIC_SUFFIXES,
)
# Exact source tuples whose scalar fallback was manually verified to split a
# compound family name. The broader initials + multi-token-last shape includes
# thousands of legitimate bundled given/surname fields and is not safe.
REVIEWED_SCALAR_COMPOUND_SURNAMES = frozenset(
    {
        ("andrigo", "", "barboza de nardi"),
        ("angélica", "", "rico alonso"),
        ("r", "f", "lai a fat"),
        ("bahareh", "", "rezaei mirghaed"),
        ("camilo", "josé", "tamayo borray"),
        ("celso", "", "cancela outeda"),
        ("cristina", "", "bastidas redin"),
        ("dayana", "", "luna reyes"),
        ("elías", "alberto", "bedoya marrugo"),
        ("fahimeh", "", "asadi amoli"),
        ("federica", "", "li pomi"),
        ("gabith", "", "quispe fernández"),
        ("j", "", "aibar manero"),
        ("karolina", "", "hoppe gromadzka"),
        ("l", "", "carreras matas"),
        ("m.", "", "olmedo negrete"),
        ("magdalena", "sofía", "paláu cardona"),
        ("marina", "", "aguilar rubio"),
        ("mónica", "", "zamora zapata"),
        ("n.m.a.", "", "nik long"),
        ("natalia", "", "agudelo sep\u00falveda"),
        ("paulo josé", "", "mata pereira"),
        ("suzan", "", "gonçalves rosa"),
        ("a", "y f", "li yim"),
        ("valerio", "antonio", "pamplona salomon"),
        ("walter", "", "cardona maya"),
    },
)
REVIEWED_TRAILING_HYPHENATED_COMPOUND_SURNAMES = frozenset({"au-yeung", "ou-yang"})
# Every occurrence of these exact normalized source tuples was reviewed in the
# full corpus. The first set only exchanges the supplied endpoint components;
# the maps below record field-sourced and literal output roles.
REVIEWED_EXACT_SOURCE_ENDPOINT_REORDERS = frozenset(
    {
        ("abramova", "", "na"),
        ("arbabi", "", "masoud"),
        ("bakulina", "", "li"),
        ("barani", "", "hossein"),
        ("batista", "", "juanize matias da silva"),
        ("boriskova", "", "pi"),
        ("cho", "", "yk"),
        ("clyman", "", "mj"),
        ("dahl", "", "mm"),
        ("firmbach", "", "f-p."),
        ("gol'dman", "", "an"),
        ("grube", "", "mr"),
        ("ha", "", "sh"),
        ("hashimoto", "", "keiichi"),
        ("ho", "", "jm"),
        ("hori", "", "maiya"),
        ("im", "", "jj"),
        ("iwasaki", "", "tohru"),
        ("khurs", "", "en"),
        ("kim", "", "jina"),
        ("kim", "", "jy"),
        ("kim", "", "namseok"),
        ("kim", "", "woansub"),
        ("kim", "", "ys"),
        ("korolev", "", "vv"),
        ("kwon", "", "yong"),
        ("lemomu", "", "km"),
        ("nishanov", "", "d.a"),
        ("pappanikou", "", "aj"),
        ("park", "", "sh"),
        ("podol'nikova", "", "np"),
        ("rorem", "", "da"),
        ("seo", "", "myeongwhoon"),
        ("sodimu", "", "isiaka"),
        ("sugino", "", "eiichi"),
        ("veselov", "", "vf"),
        ("wada", "", "shin-ichi"),
        ("\u4e2d\u5c71", "", "\u8fc5"),
        ("\u6842", "", "\u7460\u4ee5"),
        ("برخورداری،", "", "وحید"),
        ("دعایی،", "", "فریما"),
        ("昌谷", "", "忠海"),
        ("赫勒", "", "m"),
    },
)
REVIEWED_EXACT_SOURCE_ROLE_ASSIGNMENTS = {
    ("augustin", "mary", "ann"): ("middle_names", "last_name", "first_name"),
    ("choi", "seung", "wook"): ("middle_names", "last_name", "first_name"),
    ("do", "thi kim", "lanh"): ("last_name", "middle_names", "first_name"),
    ("karkabounas", "spyridon", "ch."): ("middle_names", "last_name", "first_name"),
    ("kim", "sun", "hyoung"): ("middle_names", "last_name", "first_name"),
    ("lee", "joo", "youn"): ("middle_names", "last_name", "first_name"),
    ("mai", "dac", "bien"): ("last_name", "middle_names", "first_name"),
    ("kim", "tae", "in"): ("middle_names", "last_name", "first_name"),
    ("lee", "joo", "hee"): ("middle_names", "last_name", "first_name"),
    ("tormos", "josep", "maria"): ("middle_names", "last_name", "first_name"),
    ("jidong", "", "sung"): ("first_name", "middle_names", "last_name"),
    ("mung", "", "chiang"): ("first_name", "middle_names", "last_name"),
    ("onchee", "", "yu"): ("first_name", "middle_names", "last_name"),
    ("seah", "h.", "lim"): ("first_name", "middle_names", "last_name"),
    ("seah", "h", "lim"): ("first_name", "middle_names", "last_name"),
    ("nabiev", "valery", "sharifyanovich"): ("middle_names", "last_name", "first_name"),
    ("turaxodjayeva", "moxidil", "obidjonovna"): ("middle_names", "last_name", "first_name"),
    (
        "\u0430\u043b\u0435\u043a\u0441\u0435\u0435\u0432",
        "\u0433\u0435\u043d\u043d\u0430\u0434\u0438\u0439",
        "\u0432\u0430\u043b\u0435\u043d\u0442\u0438\u043d\u043e\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u0431\u0435\u043b\u043e\u0432",
        "\u0432\u043b\u0430\u0434\u0438\u043c\u0438\u0440",
        "\u043d\u0438\u043a\u043e\u043b\u0430\u0435\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u0432\u043e\u043b\u044b\u043d\u043e\u0432",
        "\u043c\u0438\u0445\u0430\u0438\u043b",
        "\u0430\u043d\u0430\u0442\u043e\u043b\u044c\u0435\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u043a\u0438\u0440\u0441\u0430\u043d\u043e\u0432",
        "\u0430\u043d\u0434\u0440\u0435\u0439",
        "\u0440\u043e\u043c\u0430\u043d\u043e\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u043a\u0438\u0441\u0442\u0435\u0440\u0441\u043a\u0438\u0439",
        "\u0430\u043b\u0435\u043a\u0441\u0430\u043d\u0434\u0440",
        "\u043f\u0435\u0442\u0440\u043e\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u043c\u0430\u043a\u0430\u0440\u043e\u0432\u0430",
        "\u0435\u043a\u0430\u0442\u0435\u0440\u0438\u043d\u0430",
        "\u0432\u043b\u0430\u0434\u0438\u043c\u0438\u0440\u043e\u0432\u043d\u0430",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u043d\u0435\u0432\u0435\u0440\u043e\u0432\u0430",
        "\u043e\u043b\u044c\u0433\u0430",
        "\u0430\u043b\u0435\u043a\u0441\u0430\u043d\u0434\u0440\u043e\u0432\u043d\u0430",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u0441\u0432\u0438\u0434\u0443\u043d\u043e\u0432\u0438\u0447",
        "\u043d\u0438\u043a\u043e\u043b\u0430\u0439",
        "\u0430\u043b\u0435\u043a\u0441\u0430\u043d\u0434\u0440\u043e\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u0442\u0440\u043e\u0444\u0438\u043c\u043e\u0432",
        "\u0430\u0440\u0442\u0435\u043c",
        "\u0430\u043b\u0435\u043a\u0441\u0430\u043d\u0434\u0440\u043e\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u0442\u0443\u0445\u0442\u0430\u043c\u0443\u0440\u043e\u0434",
        "\u0437\u0438\u0451\u0434\u0443\u043b\u043b\u0430",
        "\u0437\u0438\u043a\u0440\u0438\u043b\u043b\u0430",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u0448\u0435\u0432\u0447\u0435\u043d\u043a\u043e",
        "\u0435\u043b\u0435\u043d\u0430",
        "\u0432\u0438\u043a\u0442\u043e\u0440\u043e\u0432\u043d\u0430",
    ): ("middle_names", "last_name", "first_name"),
    (
        "\u044f\u043c\u0430\u043b\u0434\u0438\u043d\u043e\u0432",
        "\u0442\u0438\u043c\u0443\u0440",
        "\u0440\u0438\u0444\u0430\u0442\u043e\u0432\u0438\u0447",
    ): ("middle_names", "last_name", "first_name"),
}
# Reviewed tuples whose correct output needs literal text rather than source
# field selectors.
REVIEWED_EXACT_SOURCE_LITERAL_ASSIGNMENTS = {
    ("fernando", "del.", "pulgar"): NameComponents(
        given_name="Fernando",
        surname="del Pulgar",
    ),
    ("m.", "d", "services-reginald m. atwater"): NameComponents(
        given_name="Reginald",
        middle_name="M.",
        surname="Atwater",
    ),
    ("ibschons", "", "ioanna zimianiti mbbs"): NameComponents(
        given_name="Ioanna",
        surname="Zimianiti",
    ),
    ("johannes", "k steinweg", "mbbs"): NameComponents(
        given_name="Johannes",
        middle_name="K",
        surname="Steinweg",
    ),
    ("mao", "", "kai"): NameComponents(
        given_name="Kai",
        surname="Mao",
    ),
    ("min", "-fu", "tsan"): NameComponents(
        given_name="Min-Fu",
        surname="Tsan",
    ),
    ("ms", "frcs facs", "ronnie t. p. poon mbbs"): NameComponents(
        given_name="Ronnie",
        middle_name="T. P.",
        surname="Poon",
    ),
    ("phd", "msn rn aocnp", "carolyn s. phillips"): NameComponents(
        given_name="Carolyn",
        middle_name="S.",
        surname="Phillips",
    ),
    ("\u5289\u6bb7\u4f50", "", "i-ting wang"): NameComponents(
        given_name="Yin-Zuo",
        surname="Liu",
    ),
    ("モンゴメリー\uff0c", "エイチ\uff0e", "マンニング\uff0c"): NameComponents(
        given_name="エイチ.",
        middle_name="モンゴメリー",
        surname="マンニング",
    ),
}

# Exact empty-suffix corrections found by the PR29/PR30 manual-diff audit.
# These rows need semantic fields that cannot be expressed by the older
# endpoint-only tables. Keys use the same whitespace/case contract as
# ``_source_component_key``.
REVIEWED_EXACT_EMPTY_SUFFIX_ASSIGNMENTS = {
    ("35", "", "w.m.song"): NameComponents(
        given_name="W.",
        middle_name="M.",
        surname="Song",
    ),
    ("g.", "", "d andrea"): NameComponents(
        given_name="G.",
        surname="D'Andrea",
    ),
    ("graeme", "", "woodfield (chairman)"): NameComponents(
        given_name="Graeme",
        surname="Woodfield",
    ),
    ("albert", "guillén i", "fàbregas"): NameComponents(
        given_name="Albert",
        surname="Guillén i Fàbregas",
    ),
    ("ernest", "bladé i", "castellet"): NameComponents(
        given_name="Ernest",
        surname="Bladé i Castellet",
    ),
    ("jordi", "feu i", "gelis"): NameComponents(
        given_name="Jordi",
        surname="Feu i Gelis",
    ),
    ("jaime", "lluis y", "navas"): NameComponents(
        given_name="Jaime",
        surname="Lluis y Navas",
    ),
    ("alvaro", "d' ors y", "pérez-peix"): NameComponents(
        given_name="Alvaro",
        surname="d'Ors y Pérez-Peix",
    ),
    ("b.", "ó", "fearraigh"): NameComponents(
        given_name="B.",
        surname="Ó Fearraigh",
    ),
    ("olaru", "", "c. c."): NameComponents(
        given_name="C. C.",
        surname="Olaru",
    ),
    ("tran", "d", "huong"): NameComponents(
        given_name="Huong",
        middle_name="D",
        surname="Tran",
    ),
    ("l.", "s.", "lauria de cidre"): NameComponents(
        given_name="L.",
        middle_name="S.",
        surname="Lauria de Cidre",
    ),
    ("y.", "", "pépin dubois"): NameComponents(
        given_name="Y.",
        surname="Pépin Dubois",
    ),
    ("r", "", "uribe elías"): NameComponents(
        given_name="R.",
        surname="Uribe Elías",
    ),
    ("m.", "", "ravonel salzgeber"): NameComponents(
        given_name="M.",
        surname="Ravonel Salzgeber",
    ),
    ("j", "", "robles barba"): NameComponents(
        given_name="J.",
        surname="Robles Barba",
    ),
    ("d.", "", "paredes hernandez"): NameComponents(
        given_name="D.",
        surname="Paredes Hernandez",
    ),
    ("v", "", "sánchez margalet"): NameComponents(
        given_name="V.",
        surname="Sánchez Margalet",
    ),
    ("r", "k", "chew"): NameComponents(
        given_name="R.-K.",
        surname="Chew",
    ),
    ("\u589e\u5174", "", "\u6e38"): NameComponents(
        given_name="Zeng-Xing",
        surname="You",
    ),
    ("\u5149", "", "\u5f69\u4e43"): NameComponents(
        given_name="\u5f69\u4e43",
        surname="\u5149",
    ),
    ("\u5742\u53e3", "", "\u5e73"): NameComponents(
        given_name="\u5e73",
        surname="\u5742\u53e3",
    ),
}

# Every occurrence of these compact surname-first tuples was inspected in the
# 691,008,961-author source corpus. Endpoint exchange is safe, but expanding a
# compact source form such as ``Sh`` into invented initials is not.
REVIEWED_EXACT_EMPTY_SUFFIX_ENDPOINT_REORDERS = frozenset(
    {
        ("chen", "", "mh"),
        ("chen", "", "pj"),
        ("chen", "", "xr"),
        ("chen", "", "yj"),
        ("chen", "", "zb"),
        ("chang", "", "jn"),
        ("chan", "", "mc"),
        ("chan", "", "nk"),
        ("guo", "", "wh"),
        ("kazantsev", "", "a.v."),
        ("kang", "", "s-c"),
        ("lee", "", "b"),
        ("lee", "", "ds"),
        ("lee", "", "kh"),
        ("lee", "", "ls"),
        ("lee", "", "sh"),
        ("lee", "", "sl"),
        ("lee", "", "wr"),
        ("li", "", "cl"),
        ("li", "", "sh"),
        ("li", "", "zh"),
        ("liu", "", "pt"),
        ("liu", "", "zh"),
        ("sun", "", "cy"),
        ("sun", "", "hq"),
        ("wang", "", "hl"),
        ("wang", "", "jp"),
        ("wang", "", "kq"),
        ("wang", "", "sl"),
        ("wang", "", "yy"),
        ("wang", "", "zm"),
        ("wu", "", "ch"),
        ("wu", "", "wn"),
        ("yang", "", "dx"),
        ("zhang", "", "ds"),
        ("zhang", "", "jz"),
        ("zhou", "", "xg"),
        ("xu", "", "br"),
        ("xu", "", "lz"),
    },
)

# These reviewed assignments require exact component text. They must bypass
# ordinary source-assignment initial formatting, which would add punctuation
# to semantic bare initials or repartition a deliberately grouped given name.
REVIEWED_EXACT_BARE_PERSONAL_ASSIGNMENTS = {
    ("i", "", "gedenyomanfajaranugrahwinartaputra"): NameComponents(
        given_name="I",
        surname="GedeNyomanFajarAnugrahWinartaPutra",
    ),
    ("i", "ketut", "junitha"): NameComponents(
        given_name="I",
        middle_name="Ketut",
        surname="Junitha",
    ),
    ("i", "made", "kamiana"): NameComponents(
        given_name="I",
        middle_name="Made",
        surname="Kamiana",
    ),
    ("i", "dewa putu", "pramantara"): NameComponents(
        given_name="I",
        middle_name="Dewa Putu",
        surname="Pramantara",
    ),
    ("i d g a", "", "subagia"): NameComponents(
        given_name="I",
        middle_name="D G A",
        surname="Subagia",
    ),
    ("a", "", "fernandez ajó"): NameComponents(
        given_name="A",
        surname="Fernandez Ajó",
    ),
    ("j.", "i.", "yi"): NameComponents(
        given_name="J. I.",
        surname="Yi",
    ),
}

# Exact Korean tuples manually adjudicated from frozen audit and paper-roster
# evidence. Each value is the count of leading source-middle tokens belonging
# to the given name. Zero preserves a fused source given name. Assignments take
# all spelling, case, and separators from the source.
REVIEWED_EXACT_KOREAN_GIVEN_PREFIX_PACKS = {
    ("bong", "soo", "cha"): 1,
    ("boo", "young", "ko"): 1,
    ("byoung", "yoon", "kim"): 1,
    ("chang", "hee", "lee"): 1,
    ("chang", "mo", "yang"): 1,
    ("changwoo", "", "lee"): 0,
    ("dong", "soo", "han"): 1,
    ("eun", "kee", "jeong"): 1,
    ("han", "jin", "jung"): 1,
    ("heung", "soo", "lee"): 1,
    ("hoe", "joon", "kim"): 1,
    ("hyoung", "sub", "kim"): 1,
    ("jae", "moon", "lee"): 1,
    ("jae", "won", "chung"): 1,
    ("jeong", "seon", "yeo"): 1,
    ("ji", "hyun", "moon"): 1,
    ("ji", "soo", "lee"): 1,
    ("ji", "woon", "ha"): 1,
    ("jin", "cheul", "kim"): 1,
    ("jong", "hak", "kim"): 1,
    ("jong", "ho", "kim"): 1,
    ("jong", "hoon", "kang"): 1,
    ("jong", "soo", "woo"): 1,
    ("joon", "young", "choi"): 1,
    ("kang", "ju", "kim"): 1,
    ("keum", "seok", "bae"): 1,
    ("kyeong", "ah", "kim"): 1,
    ("min", "young", "lee"): 1,
    ("minwoo", "", "lee"): 0,
    ("sang", "hoon", "han"): 1,
    ("sang", "hyub", "lee"): 1,
    ("sang", "min", "yoon"): 1,
    ("sang", "yong", "shin"): 1,
    ("sang", "yun", "han"): 1,
    ("sanghun", "", "lee"): 0,
    ("sangji", "", "lee"): 0,
    ("seok", "yong", "kang"): 1,
    ("seung", "jun", "lee"): 1,
    ("soo", "ick", "cho"): 1,
    ("su", "ja", "kim"): 1,
    ("su", "jin", "hwang"): 1,
    ("su", "jung", "choi"): 1,
    ("sumin", "", "lee"): 0,
    ("sung", "hoon", "chung"): 1,
    ("sung", "ik", "lee"): 1,
    ("sunghak", "", "lee"): 0,
    ("suji", "", "choi"): 0,
    ("weon", "ju", "lee"): 1,
    ("won", "hyung a.", "ryu"): 1,
    ("woo", "sung", "jeon"): 1,
    ("ye", "hun", "choi"): 1,
    ("yi", "ho", "lee"): 1,
    ("youme", "", "ko"): 0,
    ("young", "hee", "choi"): 1,
    ("young", "in", "shin"): 1,
    ("young", "mo", "sung"): 1,
    ("youn", "sik", "kim"): 1,
    ("yoon", "kyung", "choi"): 1,
    ("yunjin", "", "lee"): 0,
}
REVIEWED_EXACT_SOURCE_REORDER_VETOES = frozenset(
    {
        ("han", "w.", "tun"),
        ("kai", "", "zenger"),
        ("masaki", "", "morishige"),
        ("miki", "", "toyota"),
        ("shi", "(tracy)", "xu"),
        ("shinsei", "", "ryu"),
    },
)


def _source_comparison_text(value: str | None) -> str:
    """Trim source boundaries for comparisons without changing retained lineage."""
    return (value or "").strip()


def _structural_roman_hyphen_key(value: str | None) -> str:
    """Build an exact-set key using only approved structural Roman hyphens."""
    return _source_comparison_text(value).translate(_STRUCTURAL_ROMAN_HYPHEN_TRANSLATION).casefold()


def _norm_source_field_key(value: str | None) -> str:
    if not value:
        return ""
    collapsed = " ".join(value.split())
    return collapsed.lower() if collapsed.isascii() else collapsed.casefold()


def _source_component_key(source: SourceAuthorFields) -> tuple[str, str, str]:
    """Normalize one source tuple exactly as the reviewed rule inventory does."""
    return (
        _norm_source_field_key(source.first_name),
        _norm_source_field_key(source.middle_names),
        _norm_source_field_key(source.last_name),
    )


def _alnum_key(value: str) -> str:
    """Return the case-insensitive letters and digits in one endpoint.

    Unlike ``east_asian_name_order._endpoint_key`` this deliberately applies no
    NFKC or accent folding: the reviewed tables were frozen against raw surfaces.
    """
    return "".join(character.casefold() for character in value if character.isalnum())


def _has_reviewed_cleanup_surname_prefix(tokens: list[str]) -> bool:
    """Return whether cleanup put initials or a credential before a surname."""
    return any(
        _MULTI_INITIAL_TOKEN_RE.fullmatch(token) or _alnum_key(token) in _REVIEWED_CLEANUP_PREFIX_CREDENTIAL_KEYS
        for token in tokens
    )


def reviewed_cleanup_surname_expansion_prefers_scalar(
    cleanup: NameComponents,
    scalar: NameComponents,
) -> bool:
    """Keep scalar's narrower surname for the reviewed cleanup expansion shape."""
    cleanup_tokens = cleanup.surname.split()
    scalar_tokens = scalar.surname.split()
    if not scalar_tokens or len(cleanup_tokens) <= len(scalar_tokens):
        return False
    if [_alnum_key(token) for token in cleanup_tokens[-len(scalar_tokens) :]] != [_alnum_key(token) for token in scalar_tokens]:
        return False
    return _has_reviewed_cleanup_surname_prefix(cleanup_tokens[: -len(scalar_tokens)])


def _compatibility_component_key(value: str) -> str:
    """Fold width, case, and punctuation for a structured component match."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _contains_katakana(value: str) -> bool:
    """Return whether a component contains Katakana after width folding."""
    return any(
        "\u30a0" <= character <= "\u30ff" and unicodedata.category(character).startswith("L")
        for character in unicodedata.normalize("NFKC", value)
    )


def _ends_in_catalog_comma(value: str) -> bool:
    """Return whether a component ends in a catalog comma."""
    return unicodedata.normalize("NFKC", value).rstrip().endswith((",", "、"))


def _contains_katakana_generation_suffix(value: str) -> bool:
    """Return whether a component contains a complete generation-suffix token."""
    normalized = unicodedata.normalize("NFKC", value)
    return any(
        _compatibility_component_key(token) in _KATAKANA_GENERATION_SUFFIXES
        for token in re.split(r"[\s,\u3001\u30fb\uff0c]+", normalized)
    )


def _alnum_token_sequence(value: str) -> tuple[str, ...]:
    """Return NFKC/case-folded maximal alphanumeric runs."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    tokens: list[str] = []
    current: list[str] = []
    for character in normalized:
        if character.isalnum():
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


def _is_katakana_catalog_surface(value: str) -> bool:
    """Match the reviewed Katakana catalog grammar on one flattened name."""
    normalized = unicodedata.normalize("NFKC", value)
    segments = tuple(segment.strip() for segment in re.split(r"[,\u3001]", normalized) if segment.strip())
    if len(segments) < 2 or not any(separator in normalized for separator in _CATALOG_SEPARATORS):  # noqa: PLR2004
        return False
    allowed_punctuation = _CATALOG_SEPARATORS | frozenset({".", "-", "\u30fb", "(", ")", "[", "]"})
    return _contains_katakana(normalized) and all(
        _contains_katakana(character)
        or character.isspace()
        or unicodedata.category(character).startswith("M")
        or character in allowed_punctuation
        for character in normalized
    )


def reviewed_leading_jr_peer_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
    focal_index: int,
) -> NameComponents | None:
    """Copy one exact structured peer and move a reviewed leading Jr to suffix."""
    leading_jr = _source_comparison_text(source.first_name)
    if leading_jr not in _REVIEWED_JR_FORMS or source.suffix:
        return None
    remainder = f"{source.middle_names or ''} {source.last_name or ''}".strip()
    organization_surface = unicodedata.normalize("NFKC", remainder)
    organization_words = {match.group().casefold() for match in _UNICODE_LETTER_WORD_RE.finditer(organization_surface)}
    if organization_words & _REVIEWED_JR_ORGANIZATION_WORDS:
        return None

    remainder_tokens = _alnum_token_sequence(remainder)
    matches = [
        peer
        for index, peer in enumerate(paper_authors)
        if index != focal_index
        and (peer.first_name or "").strip()
        and (peer.last_name or "").strip()
        and _alnum_token_sequence(peer.full_name()) == remainder_tokens
        and not (
            not (peer.middle_names or "").strip()
            and unicodedata.normalize("NFKC", (peer.first_name or "").strip()).casefold() in _REVIEWED_JR_FAMILY_PARTICLES
        )
    ]
    if len(matches) != 1:
        return None
    peer = matches[0]
    return NameComponents(
        given_name=peer.first_name or "",
        middle_name=peer.middle_names or "",
        surname=peer.last_name or "",
        suffix=leading_jr,
    )


def reviewed_fullwidth_katakana_alias_assignment(
    source: SourceAuthorFields,
    paper_names: list[str],
    focal_index: int,
) -> NameComponents | None:
    """Split one reviewed family-first Katakana catalog alias shape."""
    if (source.first_name or "").strip() or (source.middle_names or "").strip() or source.suffix:
        return None
    raw = source.last_name or ""
    if raw.count("\uff0c") != 1 or "," in raw or "\u3001" in raw or not _is_katakana_catalog_surface(raw):
        return None
    family, given = (segment.strip() for segment in raw.split("\uff0c"))
    normalized_segments = tuple(unicodedata.normalize("NFKC", segment) for segment in (family, given))
    if not family or not given or any(marker in segment for segment in normalized_segments for marker in ("\u30fb", ".")):
        return None

    normalized_given = normalized_segments[1]
    open_index = normalized_given.find("(")
    alias = normalized_given[open_index + 1 : -1].strip()
    if not (
        normalized_given[:open_index].strip()
        and alias
        and normalized_given.endswith(")")
        and normalized_given.count("(") == normalized_given.count(")") == 1
    ):
        return None
    if any(marker in _compatibility_component_key(raw) for marker in _KATAKANA_GENERATION_SUFFIXES) or not any(
        index != focal_index and _is_katakana_catalog_surface(name) for index, name in enumerate(paper_names)
    ):
        return None
    return NameComponents(given_name=given, surname=family)


def _is_middle_dot_person_segment(segment: str) -> bool:
    """Accept one conservative authored component around U+00B7."""
    has_letter = False
    for character in segment:
        category = unicodedata.category(character)
        if category.startswith("L"):
            has_letter = True
            continue
        if category.startswith("M") or character.isspace() or character in _MIDDLE_DOT_PERSON_PUNCTUATION:
            continue
        return False
    if not has_letter:
        return False

    words = {match.group().casefold() for match in _UNICODE_LETTER_WORD_RE.finditer(segment)}
    if words & _REVIEWED_JR_ORGANIZATION_WORDS:
        return False
    organization_markers = (*CJK_NON_PERSON_SUFFIX_MARKERS, *REVIEWED_HANGUL_ORGANIZATION_MARKERS)
    return not any(marker in segment for marker in organization_markers)


def _punctuate_bare_latin_initial(segment: str) -> str:
    """Add the canonical period to a single authored Latin letter."""
    return f"{segment}." if len(segment) == 1 and _is_latin_letter(segment) else segment


def reviewed_middle_dot_packed_transliteration_assignment(
    source: SourceAuthorFields,
) -> NameComponents | None:
    """Split a guarded last-field-only CJK transliteration at U+00B7.

    A middle dot is not globally a personal-name delimiter. This rule claims
    only the reviewed two- or three-component transliteration shape. It keeps
    authored component boundaries and scripts while canonicalizing bare Latin
    initials.
    """
    if (source.first_name or "").strip() or (source.middle_names or "").strip() or (source.suffix or "").strip():
        return None

    raw = source.last_name or ""
    segments = tuple(segment.strip() for segment in raw.split(_MIDDLE_DOT))
    if (
        len(segments) not in {2, 3}
        or any(not segment for segment in segments)
        or any(not _is_middle_dot_person_segment(segment) for segment in segments)
        or not any(_is_cjk_letter(character) for segment in segments for character in segment)
    ):
        return None

    given, *remainder = (_punctuate_bare_latin_initial(segment) for segment in segments)
    if len(remainder) == 1:
        return NameComponents(given_name=given, surname=remainder[0])
    return NameComponents(given_name=given, middle_name=remainder[0], surname=remainder[1])


def _endpoint_reorder_assignment(source: SourceAuthorFields) -> NameComponents:
    """Exchange reviewed endpoints and remove an authored catalog comma."""
    return NameComponents(
        given_name=source.last_name or "",
        surname=(source.first_name or "").rstrip(",\u060c"),
    )


def reviewed_exact_source_assignment(
    source: SourceAuthorFields,
    *,
    source_key: tuple[str, str, str] | None = None,
) -> NameComponents | None:
    """Apply one manually reviewed assignment keyed to normalized source fields."""
    if source_key is None:
        source_key = _source_component_key(source)
    if not (source.suffix or "").strip():
        empty_suffix_assignment = REVIEWED_EXACT_BARE_PERSONAL_ASSIGNMENTS.get(
            source_key,
        ) or REVIEWED_EXACT_EMPTY_SUFFIX_ASSIGNMENTS.get(source_key)
        if empty_suffix_assignment is None and source_key in REVIEWED_EXACT_EMPTY_SUFFIX_ENDPOINT_REORDERS:
            empty_suffix_assignment = _endpoint_reorder_assignment(source)
        if empty_suffix_assignment is not None:
            return empty_suffix_assignment
    literal_assignment = REVIEWED_EXACT_SOURCE_LITERAL_ASSIGNMENTS.get(source_key)
    if literal_assignment is not None:
        return literal_assignment
    korean_given_prefix_length = REVIEWED_EXACT_KOREAN_GIVEN_PREFIX_PACKS.get(source_key)
    if korean_given_prefix_length is not None and not (source.suffix or "").strip():
        source_first = " ".join((source.first_name or "").split())
        source_middle_tokens = (source.middle_names or "").split()
        given_name = " ".join((source_first, *source_middle_tokens[:korean_given_prefix_length]))
        middle_name = " ".join(source_middle_tokens[korean_given_prefix_length:])
        surname = " ".join((source.last_name or "").split())
        return NameComponents(
            given_name=given_name,
            middle_name=middle_name,
            surname=surname,
        )
    if source_key in REVIEWED_EXACT_SOURCE_ENDPOINT_REORDERS:
        return _endpoint_reorder_assignment(source)

    selectors = REVIEWED_EXACT_SOURCE_ROLE_ASSIGNMENTS.get(source_key)
    if selectors is None:
        return None
    given_field, middle_field, surname_field = selectors
    return NameComponents(
        given_name=getattr(source, given_field) or "",
        middle_name=getattr(source, middle_field) or "",
        surname=getattr(source, surname_field) or "",
    )


def reviewed_cyrillic_surname_given_patronymic_assignment(
    source: SourceAuthorFields,
) -> NameComponents | None:
    """Rotate a reviewed long-suffix Cyrillic surname-given-patronymic shape."""
    surname = (source.first_name or "").strip()
    given = (source.middle_names or "").strip()
    patronymic = (source.last_name or "").strip()
    if not all(_CYRILLIC_NAME_TOKEN_RE.fullmatch(part) for part in (surname, given, patronymic)):
        return None

    surname_key = surname.casefold()
    given_key = given.casefold()
    patronymic_key = patronymic.casefold()
    if given_key.endswith(_CYRILLIC_PATRONYMIC_SUFFIXES):
        return None
    gender_concordant = (
        surname_key.endswith(_FEMININE_CYRILLIC_SURNAME_SUFFIXES)
        and patronymic_key.endswith(_FEMININE_CYRILLIC_PATRONYMIC_SUFFIXES)
    ) or (
        surname_key.endswith(_MASCULINE_CYRILLIC_SURNAME_SUFFIXES)
        and patronymic_key.endswith(_MASCULINE_CYRILLIC_PATRONYMIC_SUFFIXES)
    )
    if not gender_concordant:
        return None
    return NameComponents(given_name=given, middle_name=patronymic, surname=surname)


def reviewed_hangul_affiliation_person_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """Recover a Latin author after the complete reviewed MD/Hangul affiliation shape."""
    middle = (source.middle_names or "").strip()
    last_tokens = (source.last_name or "").split()
    if (
        (source.first_name or "").strip() != "MD"
        or (source.suffix or "").strip()
        or not middle.startswith("PhD ")
        or not any(marker in middle for marker in REVIEWED_HANGUL_ORGANIZATION_MARKERS)
        or not 2 <= len(last_tokens) <= 3  # noqa: PLR2004 - complete four-row corpus shape.
        or not all(token.isascii() and token.isalpha() for token in last_tokens)
    ):
        return None
    return NameComponents(
        given_name=" ".join(last_tokens[:-1]),
        surname=last_tokens[-1],
    )


def reviewed_katakana_middle_period_cyclic_reversal(
    source: SourceAuthorFields,
    selected: NameComponents,
) -> bool:
    """Match the reviewed catalog shape that promotes a middle token to given."""
    middle_raw = source.middle_names or ""
    if not middle_raw or middle_raw.isascii():
        return False
    source_parts = (source.first_name or "", middle_raw, source.last_name or "")
    middle = unicodedata.normalize("NFKC", source_parts[1]).strip()
    source_keys = tuple(_compatibility_component_key(part) for part in source_parts)
    selected_keys = tuple(
        _compatibility_component_key(part) for part in (selected.given_name, selected.middle_name, selected.surname)
    )
    return (
        all(source_keys)
        and all(_contains_katakana(part) for part in source_parts)
        and _ends_in_catalog_comma(source_parts[0])
        and _ends_in_catalog_comma(source_parts[2])
        and middle.endswith(".")
        and middle.count(".") == 1
        and not _contains_katakana_generation_suffix(source_parts[1])
        and selected_keys == (source_keys[1], source_keys[2], source_keys[0])
    )


def reviewed_exact_source_reversal(
    source: SourceAuthorFields,
    selected: NameComponents,
) -> bool:
    """Return whether a candidate reverses one exact reviewed given-first tuple."""
    if _source_component_key(source) not in REVIEWED_EXACT_SOURCE_REORDER_VETOES:
        return False
    return _alnum_key(source.first_name or "") == _alnum_key(selected.surname) and _alnum_key(
        source.last_name or "",
    ) == _alnum_key(selected.given_name)


def reviewed_initials_comma_reversal(
    source: SourceAuthorFields,
    selected: NameComponents,
) -> bool:
    """Return whether a candidate reverses a reviewed initials-comma source shape."""
    source_first = (source.first_name or "").rstrip()
    if (
        not source_first.endswith(",")
        or _source_comparison_text(source.middle_names)
        or not source_first.isascii()
        or source_first.count(",") != 1
    ):
        return False
    source_last = (source.last_name or "").strip()
    letter_runs = re.findall(r"[A-Za-z]+", source_first)
    if (
        not 1 <= sum(map(len, letter_runs)) <= 3  # noqa: PLR2004 - reviewed initials cap.
        or any(len(run) != 1 for run in letter_runs)
        or not source_last
    ):
        return False

    first_key = _alnum_key(source_first)
    last_key = _alnum_key(source_last)
    return bool(
        first_key
        and last_key
        and first_key != last_key
        and first_key == _alnum_key(selected.surname)
        and last_key == _alnum_key(selected.given_name),
    )


def _preserve_reviewed_atomic_korean_source_given(
    source: SourceAuthorFields,
    selected: NameComponents,
) -> NameComponents:
    """Keep source spacing/case after the shared formatter preserves atomic tokens."""
    source_given = " ".join((source.first_name or "").split())
    source_tokens = tuple(source_given.split())
    if not any(token.casefold() in REVIEWED_ATOMIC_KOREAN_GIVEN_FORMS for token in source_tokens):
        return selected
    if _alnum_key(source_given) != _alnum_key(selected.given_name):
        return selected
    return replace(selected, given_name=source_given, given_tokens=source_tokens)


def routed_components_leak_cjk(parsed) -> bool:
    """Return whether a routed answer retains an unsegmented CJK letter."""
    joined = " ".join(part for part in (parsed.given_name, parsed.middle_name, parsed.surname) if part)
    if joined.isascii():
        return False
    return any(_is_cjk_letter(character) for character in joined)


@lru_cache(maxsize=65536)
def _is_cjk_letter(character: str) -> bool:
    """Return whether one Unicode letter belongs to a routed CJK script."""
    if not unicodedata.category(character).startswith("L"):
        return False
    name = unicodedata.name(character, "")
    return any(marker in name for marker in _CJK_LETTER_NAME_MARKERS)


@lru_cache(maxsize=65536)
def _is_latin_letter(character: str) -> bool:
    """Return whether one Unicode letter belongs to the Latin script."""
    return unicodedata.category(character).startswith("L") and "LATIN" in unicodedata.name(character, "")


def _pp_only_native_abstain_prefers_scalar(
    surface: str,
    japanese_probability: Callable[[str], float],
) -> bool:
    """Return whether spaced native-script evidence overrides a PP-only abstain parse."""
    if not any(character.isspace() for character in surface):
        return False
    if not surface or any(not character.isspace() and not _is_cjk_letter(character) for character in surface):
        return False

    probability = japanese_probability(surface)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        message = f"Japanese classifier returned invalid probability {probability!r}"
        raise EvidenceFailure(message)
    return probability >= JAPANESE_ML_THRESHOLD


def _pp_parse_uses_contextual_han_surname_reading(surface: str, result: ParseResult) -> bool:
    """Return whether PP applied a reviewed reading to its assigned Han surname."""
    original = result.parsed_original_order if result.success else None
    if original is None or not original.order:
        return False

    groups = surface.split()
    if original.order[0] == "surname":
        source_surname = groups[0] if groups else ""
    elif original.order[-1] == "surname":
        source_surname = groups[-1] if groups else ""
    else:
        return False
    if len(source_surname) != len(original.surname_tokens):
        return False
    for source_character, surname_token in zip(source_surname, original.surname_tokens, strict=True):
        if any(
            mapped_character == source_character and target.casefold() == surname_token.casefold()
            for (mapped_character, _source_reading), target in HAN_SURNAME_POSITION_READINGS.items()
        ):
            return True
    return False


def canonical_name_leaks_mixed_script(canonical_name) -> bool:
    """Return whether a normalized surname retains CJK beside Latin components."""
    if canonical_name is None:
        return False
    normalized = canonical_name.normalized
    if normalized.surname.isascii():
        return False
    components = (normalized.given_name, normalized.middle_name, normalized.surname, normalized.suffix)
    return any(_is_cjk_letter(character) for character in normalized.surname) and any(
        _is_latin_letter(character) for part in components for character in part
    )


def serialize_enum_values(value):
    """Recursively convert enum instances to plain values for `.dict()` output."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, list):
        return [serialize_enum_values(item) for item in value]
    if isinstance(value, tuple):
        return tuple(serialize_enum_values(item) for item in value)
    if isinstance(value, dict):
        return {key: serialize_enum_values(item) for key, item in value.items()}
    return value


class _Model(BaseModel):
    """Strict base model for the TIMO request and response boundary."""

    class Config:
        extra = "forbid"

        @staticmethod
        def schema_extra(schema: dict[str, Any], model: type[BaseModel]) -> None:
            """Expose Pydantic-v1 nullable fields as nullable JSON Schema types."""
            properties = schema["properties"]
            for field_name, field in model.__fields__.items():
                if field.allow_none:
                    property_name = field.alias if field.alias in properties else field_name
                    property_schema = properties[property_name]
                    properties[property_name] = {
                        "anyOf": [property_schema, {"type": "null"}],
                    }

    def dict(self, *args, **kwargs):
        """Return plain Python serialization values for enum fields."""
        return serialize_enum_values(super().dict(*args, **kwargs))


class SourceAuthorFields(_Model):
    """Original fields retained losslessly for lineage and reviewed shape rules."""

    first_name: StrictStr | None = Field(default=None)
    middle_names: StrictStr | None = Field(default=None)
    last_name: StrictStr | None = Field(default=None)
    suffix: StrictStr | None = Field(default=None)

    def full_name(self) -> str:
        """Derive the current scalar/PP input; suffix is intentionally excluded.

        A comma closing a full given word before a real surname ("Thomas," / "W." / "Crowther") is field
        punctuation; flattened verbatim it would read as the surname-first "Thomas, W. Crowther". Before
        initials ("Adamu," / "D. A.") the comma is the surname-first marker and stays. When the middle field is a
        full word too ("Anih," / "David" / "Chinonso", Crossref bylines from Nigeria), or empty ("Opoku," / "Albert"),
        the comma is the marker unless the corpus knows the closed word as a given name ("Jennifer," / "Alyson" /
        "Carter"), or, with no middle, the last word as a surname ("Roshini," / "Pillay"): on every ORCID in the
        corpus the unconditional reading split 62 people for 175 united, the conditional one 0 for 138.
        """
        first, middle, last = self.first_name or "", self.middle_names or "", self.last_name or ""
        if first.endswith((" ", ",")):
            given_word = first.rstrip(" ,")
            surname_words = [token for token in last.replace(".", " ").split() if len(token) > 1]
            middle_words = [token for token in middle.replace(".", " ").split() if len(token) > 1]
            if (
                surname_words
                and len(given_word) > 1
                and given_word.isalpha()
                and (
                    (middle.strip() and not middle_words)
                    or token_role(given_word) == "given"
                    or (not middle.strip() and token_role(surname_words[-1]) == "surname")
                )
            ):
                first = given_word
        if first and not middle and last:
            return f"{first} {last}".strip()
        return " ".join(part for part in (first, middle, last) if part).strip()


def _corpus_order_prior_parsed(parsed: ParsedName | None, raw_name: str) -> ParsedName | None:
    """Flip a two-token parse to the orientation the corpus writes for that pair, when the prior is strong.

    A name written only in a CJK script is surname-first, so the romanized-pair prior never overrides it."""
    if parsed is None or parsed.middle_tokens or len(parsed.given_tokens) != 1 or len(parsed.surname_tokens) != 1:
        return None
    given, surname = parsed.given_tokens[0], parsed.surname_tokens[0]
    if "-" in given or "-" in surname or not given.isalpha() or not surname.isalpha():
        return None
    corpus_surname = corpus_surname_for(given, surname)
    if corpus_surname is None or corpus_surname == surname:
        return None
    # the per-character script scan runs last: it is the costliest check and only matters for a flip
    if any(_is_cjk_letter(character) for character in raw_name) and not any(
        character.isascii() and character.isalpha() for character in raw_name
    ):
        return None
    return ParsedName(
        surname=given,
        given_name=surname,
        surname_tokens=[given],
        given_tokens=[surname],
        middle_name="",
        middle_tokens=[],
        order=["given", "surname"],
    )


def _normalized_exact_endpoints(
    normalizer: PersonNameNormalizationService,
    *,
    given_name: str,
    surname: str,
) -> NameComponents | None:
    """Normalize two proven endpoints without permitting a role rewrite."""
    normalized = normalizer.normalize_components(first_name=given_name, last_name=surname)
    if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
        return None
    selected = normalized.canonical_name.normalized
    if (
        selected.middle_name
        or selected.suffix
        or selected.given_name.casefold() != given_name.casefold()
        or selected.surname.casefold() != surname.casefold()
    ):
        return None
    return selected


def _reviewed_repeated_full_name_row(source: SourceAuthorFields) -> NameComponents | None:
    """Remove a source-last duplicate of the two retained atomic fields."""
    first = (source.first_name or "").strip()
    surname = (source.middle_names or "").strip()
    repeated = " ".join((source.last_name or "").split())
    if (
        (source.suffix or "").strip()
        or not first.isascii()
        or not surname.isascii()
        or not first.isalpha()
        or not surname.isalpha()
        or first.casefold() == surname.casefold()
        or repeated != f"{first} {surname}"
    ):
        return None
    return NameComponents(given_name=first, surname=surname)


def _reviewed_repeated_full_name_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
) -> NameComponents | None:
    """Repair a duplicated full-name column only under complete-paper consensus."""
    selected = _reviewed_repeated_full_name_row(source)
    if selected is None or len(paper_authors) < 2:  # noqa: PLR2004
        return None
    return selected if all(_reviewed_repeated_full_name_row(peer) is not None for peer in paper_authors) else None


def _reviewed_titled_given_row(
    source: SourceAuthorFields,
    normalizer: PersonNameNormalizationService,
) -> NameComponents | None:
    """Flip one exact source-family plus dotted-title/given shape."""
    family = (source.first_name or "").strip()
    middle = (source.middle_names or "").strip()
    source_last = (source.last_name or "").strip()
    match = _TITLED_GIVEN_RE.fullmatch(source_last)
    if (
        middle
        or (source.suffix or "").strip()
        or not family
        or len(family.split()) != 1
        or family in {"Dr.", "Prof."}
        or match is None
    ):
        return None
    return _normalized_exact_endpoints(normalizer, given_name=match.group(1), surname=family)


def _reviewed_titled_given_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
    normalizer: PersonNameNormalizationService,
) -> NameComponents | None:
    """Apply titled-given inversion only when every multi-author row agrees."""
    selected = _reviewed_titled_given_row(source, normalizer)
    if selected is None or len(paper_authors) < 2:  # noqa: PLR2004
        return None
    return selected if all(_reviewed_titled_given_row(peer, normalizer) is not None for peer in paper_authors) else None


def _reviewed_dotted_surname_initial_row(source: SourceAuthorFields) -> NameComponents | None:
    """Rotate one source-family plus two-or-three separately dotted initials row."""
    family = (source.first_name or "").strip()
    initials = (source.last_name or "").split()
    if (
        (source.middle_names or "").strip()
        or (source.suffix or "").strip()
        or len(family) <= 1
        or not family.isalpha()
        or not _MIN_DOTTED_SOURCE_INITIALS <= len(initials) <= _MAX_DOTTED_SOURCE_INITIALS
        or not all(_DOTTED_INITIAL_RE.fullmatch(token) for token in initials)
    ):
        return None
    return NameComponents(
        given_name=initials[0],
        middle_name=" ".join(initials[1:]),
        surname=family,
    )


def _reviewed_paper_wide_dotted_surname_initial_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
) -> NameComponents | None:
    """Rotate dotted citation initials only under a uniform paper schema."""
    selected = _reviewed_dotted_surname_initial_row(source)
    if selected is None or len(paper_authors) < 2:  # noqa: PLR2004
        return None
    return selected if all(_reviewed_dotted_surname_initial_row(peer) is not None for peer in paper_authors) else None


def _has_trailing_affiliation_shape(source: SourceAuthorFields) -> bool:
    """Return whether one row has the fields the trailing ``a`` repair reads, before any lookup."""
    return not (
        (source.middle_names or "").strip()
        or (source.suffix or "").strip()
        or _ASCII_HYPHENATED_WORD_RE.fullmatch((source.first_name or "").strip()) is None
        or _TRAILING_AFFILIATION_SURNAME_RE.fullmatch((source.last_name or "").strip()) is None
    )


def _reviewed_trailing_affiliation_row(
    source: SourceAuthorFields,
    normalizer: PersonNameNormalizationService,
    surname_is_recognized: Callable[[str], bool],
) -> NameComponents | None:
    """Remove one paper-wide lowercase ``a`` affiliation marker."""
    if not _has_trailing_affiliation_shape(source):
        return None
    given = (source.first_name or "").strip()
    surname = (source.last_name or "").strip()[:-1]
    if not surname_is_recognized(surname):
        return None
    return _normalized_exact_endpoints(normalizer, given_name=given, surname=surname)


def _reviewed_paper_wide_trailing_affiliation_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
    normalizer: PersonNameNormalizationService,
    surname_is_recognized: Callable[[str], bool],
) -> NameComponents | None:
    """Repair a leaked trailing ``a`` only on a fully reviewed paper roster."""
    # runs once per author, so building the roster key for every author of a huge paper is quadratic
    if len(paper_authors) not in _REVIEWED_TRAILING_AFFILIATION_ROSTER_SIZES:
        return None
    # the row's own shape test, so the roster key is built only for rows the repair can change
    if not _has_trailing_affiliation_shape(source):
        return None
    roster_key = tuple(_source_component_key(peer) for peer in paper_authors)
    if roster_key not in _REVIEWED_TRAILING_AFFILIATION_ROSTERS:
        return None
    selected = _reviewed_trailing_affiliation_row(source, normalizer, surname_is_recognized)
    if selected is None:
        return None
    return (
        selected
        if all(_reviewed_trailing_affiliation_row(peer, normalizer, surname_is_recognized) is not None for peer in paper_authors)
        else None
    )


def _detached_diacritic_span_is_repairable(match: re.Match[str]) -> bool:
    """Return whether one detached marker span has the reviewed accent meaning."""
    head = match.group("head")
    mark = match.group("mark")
    tail = match.group("tail")
    if not tail[0].islower():
        return False
    if (head.casefold(), tail.casefold()) in _DETACHED_DIACRITIC_TRANSLITERATION_CONTROLS:
        return False
    _combining, allowed_next = _DETACHED_DIACRITIC_SPECS[mark]
    return tail[0].casefold() in allowed_next


def _repair_detached_diacritic_spans(value: str) -> tuple[str, int]:
    """Compose every detached marker span admitted by the reviewed grammar."""
    repair_count = 0

    def replace_span(match: re.Match[str]) -> str:
        nonlocal repair_count
        if not _detached_diacritic_span_is_repairable(match):
            return match.group(0)
        head = match.group("head")
        mark = match.group("mark")
        tail = match.group("tail")
        combining, _allowed_next = _DETACHED_DIACRITIC_SPECS[mark]
        accented = unicodedata.normalize("NFC", f"{tail[0]}{combining}")
        repair_count += 1
        return f"{head}{accented}{tail[1:]}"

    previous = None
    while previous != value:
        previous, value = value, _DETACHED_DIACRITIC_SPAN_RE.sub(replace_span, value)
    return value, repair_count


def _reviewed_detached_diacritic_row(
    source: SourceAuthorFields,
    normalizer: PersonNameNormalizationService,
) -> NameComponents | None:
    """Repair one intrinsically valid detached accent source row."""
    if (source.suffix or "").strip():
        return None
    middle = source.middle_names or ""
    if (
        not _DETACHED_DIACRITIC_TOKEN_RE.search(middle)
        or _DETACHED_DIACRITIC_TOKEN_RE.search(source.first_name or "")
        or _DETACHED_DIACRITIC_TOKEN_RE.search(source.last_name or "")
    ):
        return None
    raw_name = source.full_name()
    marker_count = len(_DETACHED_DIACRITIC_TOKEN_RE.findall(raw_name))
    matches = list(_DETACHED_DIACRITIC_SPAN_RE.finditer(raw_name))
    if (
        marker_count == 0
        or len(matches) != marker_count
        or not all(_detached_diacritic_span_is_repairable(match) for match in matches)
    ):
        return None
    repaired, repair_count = _repair_detached_diacritic_spans(raw_name)
    if repair_count != marker_count or _DETACHED_DIACRITIC_TOKEN_RE.search(repaired):
        return None
    normalized = normalizer.normalize_text(repaired)
    if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
        return None
    selected = normalized.canonical_name.normalized
    return selected if selected.surname else None


def _reviewed_detached_diacritic_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
    normalizer: PersonNameNormalizationService,
) -> NameComponents | None:
    """Repair detached accents with two independently valid paper rows."""
    selected = _reviewed_detached_diacritic_row(source, normalizer)
    if selected is None:
        return None
    valid_count = 0
    for peer in paper_authors:
        valid_count += _reviewed_detached_diacritic_row(peer, normalizer) is not None
        if valid_count >= 2:  # noqa: PLR2004
            return selected
    return None


def _reviewed_joined_uppercase_surname_assignment(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
    surname_is_recognized: Callable[[str], bool],
) -> NameComponents | None:
    """Split an uppercase surname prefix with one other recognized peer row."""
    if (source.first_name or "").strip() or (source.middle_names or "").strip() or (source.suffix or "").strip():
        return None
    focal_match = _JOINED_UPPERCASE_SURNAME_RE.fullmatch(source.last_name or "")
    if focal_match is None or not surname_is_recognized(focal_match.group(1)):
        return None
    recognized_rows = 0
    for peer in paper_authors:
        if (peer.first_name or "").strip() or (peer.middle_names or "").strip() or (peer.suffix or "").strip():
            continue
        peer_match = _JOINED_UPPERCASE_SURNAME_RE.fullmatch(peer.last_name or "")
        if peer_match is not None and surname_is_recognized(peer_match.group(1)):
            recognized_rows += 1
    if recognized_rows < 2:  # noqa: PLR2004
        return None
    surname, given = focal_match.groups()
    return NameComponents(given_name=given, surname=surname.title())


_PLAIN_SURNAME_TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)


_GLUED_SINGLE_INITIAL_SURNAME_RE = re.compile(r"([A-Z])\.([A-Z][a-z]+(?:-[A-Z][a-z]+)*)")
_SINGLE_INITIAL_RE = re.compile(r"[A-Z]\.?")


def _glued_single_initial_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """Unglue one initial written against the surname: ``- / M.Nguyen`` → ``M. / Nguyen``.

    The Chinese path already does this for its names (``Z.Li`` → ``Z. / Li``); the person-name
    path returned the glued token verbatim, with no first name. ``J / A.Minahan`` → ``J. / A. /
    Minahan``. Two or more glued initials are left to the Chinese formatter (``Z.Y.Li`` →
    ``Z.-Y. Li``).
    """
    if (source.suffix or "").strip() or (source.middle_names or "").strip():
        return None
    first = (source.first_name or "").strip()
    match = _GLUED_SINGLE_INITIAL_SURNAME_RE.fullmatch((source.last_name or "").strip())
    if match is None or (first and not _SINGLE_INITIAL_RE.fullmatch(first)):
        return None
    initial, surname = match.groups()
    if first:
        return NameComponents(given_name=first.rstrip(".") + ".", middle_name=initial + ".", surname=surname)
    return NameComponents(given_name=initial + ".", surname=surname)


_GLUED_GIVEN_INITIAL_RE = re.compile(r"([A-Z])\.([A-Z][a-z]{2,}(?:-[A-Z][a-z]+)*)")


def _glued_given_initial_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """Unglue an initial written against the next given word: ``J.Dias / - / Santos`` → ``J. / Dias / Santos``.

    The word becomes the first middle name, so a listed compound surname can then take it (``J. / Dias Santos``).
    """
    if (source.suffix or "").strip():
        return None
    match = _GLUED_GIVEN_INITIAL_RE.fullmatch((source.first_name or "").strip())
    surname = " ".join((source.last_name or "").split())
    if match is None or not surname:
        return None
    initial, word = match.groups()
    selected = NameComponents(
        given_name=initial + ".",
        middle_name=" ".join([word, *(source.middle_names or "").split()]),
        surname=surname,
    )
    if word.casefold() == surname.split()[0].casefold():
        return selected
    return _corpus_compound_extension(selected, source) or selected


def _structured_initials_surname_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """Keep a source made of dotted initials and one surname token: ``Ya. G. / Sinai``.

    Every given/middle token is a dotted initial (one letter, or a Slavic digraph such as
    ``Ya.``/``Zh.``) and the surname is a single word, so the source has exactly one reading.
    Letting it reach the Chinese parser is how ``Ya.`` (a Russian digraph initial) became the
    surname and ``Sinai`` was cut into pinyin syllables.
    """
    if (source.suffix or "").strip():
        return None
    personal = f"{source.first_name or ''} {source.middle_names or ''}".split()
    surname = (source.last_name or "").strip()
    if not is_digraph_initials_surname(personal, surname):
        return None
    first, *middle = personal
    if surname.isupper():
        surname = surname.title()
    return NameComponents(given_name=first, middle_name=" ".join(middle), surname=surname)


def _surname_first_initials_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """``Dmitrieva / - / N.M.``: a surname written first, the given-name initials after it (``surname_first_words``)."""
    selected = surname_first_initials(source.first_name, source.middle_names, source.last_name, source.suffix)
    if selected is None:
        return None
    given, middle, surname = selected
    return NameComponents(given_name=given, middle_name=middle, surname=surname)


_AMBIGUOUS_CREDENTIAL_SURNAMES = frozenset({"DO"})
_DOTTED_INITIALS_RUN_RE = re.compile(r"(?:[^\W\d_]\.){2,}", re.UNICODE)


def _structured_leading_initials_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """``M.A. / - / Medina Alcaide``: a dotted-initials run in the given field before a multi-token surname.

    Flattened, ``M.A.`` reads as the degree and is dropped, after which the surname's first word is promoted
    to the given name. Single-token surnames stay with the Chinese pipeline (``Z.Y. / Li`` -> ``Z.-Y. / Li``)
    and reviewed compound sources keep their byte-exact preservation.
    """
    if (source.suffix or "").strip():
        return None
    first = (source.first_name or "").strip()
    middle = " ".join((source.middle_names or "").split())
    surname = " ".join((source.last_name or "").split())
    if not _DOTTED_INITIALS_RUN_RE.fullmatch(first) or len(surname.split()) < 2:  # noqa: PLR2004
        return None
    if not _PLAIN_SURNAME_TOKEN_RE.fullmatch(surname.replace(" ", "")):
        return None
    if middle and not all(is_dotted_initial(token) for token in middle.split()):
        return None
    if _source_component_key(source) in REVIEWED_SCALAR_COMPOUND_SURNAMES:
        return None
    initials = [f"{letter}." for letter in first.replace(".", "")]
    return NameComponents(given_name=initials[0], middle_name=" ".join([*initials[1:], *middle.split()]), surname=surname)


def _corpus_compound_extension(selected: NameComponents, source: SourceAuthorFields) -> NameComponents | None:
    """Extend a parsed surname leftwards over a corpus-backed compound: ``Rivera / Maza`` ends as ``Rivera Maza``.

    The surface list (data/COMPOUND_SURNAMES.md) holds multi-word surnames the corpus writes as one surname and
    that ORCID people carry in both shapes; keying both shapes to the same surname is what unites those people.
    Only middle-name words move into the surname: the given name and every surname word the parse already kept
    stay, so a parse that joined more (``Silva dos Santos``) or reordered the fields is never undone. A credential or
    title from the given fields stays out (``John / MD / Smith``); a word the source wrote only in its last name is never
    checked.
    """
    middle_words = selected.middle_name.split()
    last_words = selected.surname.split()
    if not middle_words or not last_words or is_dotted_initial(last_words[-1]):
        return None
    words = [*middle_words, *last_words]
    width = listed_compound_suffix(words)
    if width <= len(last_words):
        return None
    given_words = {fold_word(word) for word in f"{source.first_name or ''} {source.middle_names or ''}".split()}
    last_only = {fold_word(word) for word in (source.last_name or "").split()} - given_words
    moved = [word for word in words[len(words) - width : len(middle_words)] if fold_word(word) not in last_only]
    if moved and credential_join(moved, words[len(words) - width :]):
        return None
    return NameComponents(
        given_name=selected.given_name,
        middle_name=" ".join(words[: len(words) - width]),
        surname=" ".join(words[len(words) - width :]),
        suffix=selected.suffix,
    )


_COMPOUND_HEAD_MIDDLE_WORDS = EAST_ASIAN_SURNAMES | EDGE_FAMILY_PARTICLES | {"san", "santa", "santo", "são"}


def _east_asian_syllable(word: str) -> bool:
    word = word.casefold()
    if word in EAST_ASIAN_GIVEN_SYLLABLES:
        return True
    return any(word[:i] in VALID_CHINESE_ONSETS and word[i:] in VALID_CHINESE_RIMES for i in range(len(word)))


def _edge_particle_extension(selected: NameComponents, source_edge: str) -> NameComponents | None:  # noqa: C901, PLR0911
    """Move a family particle left at the end of the middle field into a one-word surname.

    The hyphen glued the particle to the word before it, whose corpus role decides where that word goes: a given name
    stays in the middle (``Ana / Maria-da / Silva`` ends as ``Ana / Maria / da Silva``) and a surname word opens the
    surname with the particle (``A. / Gehrmann-De / Ridder`` as ``A. / Gehrmann-De Ridder``, how the other sources
    write it); a word the corpus uses both ways (``Martín``) is left alone. A middle written only as hyphenated
    particles moves whole (``Ana / de-la / Cruz``), and a lowercase ``do`` closing the middle moves too (the scalar
    parse already moves the other particles written apart). ``source_edge`` is the source's last middle word; the
    particles keep its spelling. The given field is never cut: hyphenated East Asian given names end in
    particle-like syllables (``Yeong-Der``, ``Jiun-De``, ``Byung-Do``).
    """
    surname = selected.surname
    if len(surname.split()) != 1 or any(ch in ROMAN_HYPHEN_LIKE for ch in surname) or selected.suffix:
        return None
    words = selected.middle_name.split()
    source_edge = source_edge.translate(_STRUCTURAL_ROMAN_HYPHEN_TRANSLATION)
    edge = words[-1].translate(_STRUCTURAL_ROMAN_HYPHEN_TRANSLATION) if words else ""
    if not edge or source_edge.isupper() or edge.casefold() != source_edge.casefold():
        return None
    parts = source_edge.split("-")
    cut = len(parts)
    while cut > 0 and parts[cut - 1].casefold() in EDGE_FAMILY_PARTICLES and parts[cut - 1][1:].islower():
        cut -= 1
    particles, head = parts[cut:], edge.split("-")[:cut]
    if not particles:
        return None
    if len(parts) == 1:
        previous = words[-2] if len(words) > 1 else selected.given_name.split()[-1]
        if particles[0] != "do" or _east_asian_syllable(previous):
            return None
    elif not head:
        if len(particles) < 2:  # noqa: PLR2004
            return None
    elif not head[-1].isalpha() or len(head[-1]) < 2 or _east_asian_syllable(head[-1]):  # noqa: PLR2004
        return None
    elif token_role(head[-1]) == "surname":
        return replace(selected, middle_name=" ".join(words[:-1]), surname=f"{'-'.join([*head, *particles])} {surname}")
    elif token_role(head[-1]) != "given":
        return None
    kept = [*words[:-1], "-".join(head)] if head else words[:-1]
    return replace(selected, middle_name=" ".join(kept), surname=" ".join([*particles, surname]))


_GIVEN_WORD_CHINESE_SURNAMES = NAME_ORDER_ROUTING_COMMON_CHINESE_SURNAMES | NAME_ORDER_ROUTING_CANTONESE_SOUTHEAST_ASIAN_SURNAMES


def given_words_kept_out_of_surname(source: SourceAuthorFields, selected: NameComponents) -> NameComponents | None:
    """``Q.`` / ``M. Jonathan`` / ``Wu``: given-name words the source wrote before its surname field stay in the middle.

    After a run of initials (``J. / Y. Richard / Liew``) or before a particle surname (``C. / Janneke / van der Woude``)
    the parse can open the surname with the source's last given word. When the parsed surname is the source's surname
    field with only such words before it, and every one of them is a word ORCID registry people use almost only as a
    given name (utils/given_name_words.py), they go back to the middle. A particle among them (``de Diego``) keeps the
    parse: those are surname phrases as often as given ones. Before a one-word common Chinese surname (``C. / L. Philip
    / Chen``) the word bars are looser, since no double surname opens with a Western given name there; a word that is
    itself a Chinese, Korean or Vietnamese syllable stays.
    """
    last_words = (source.last_name or "").split()
    surname_words = selected.surname.split()
    extra = len(surname_words) - len(last_words)
    if not last_words or extra <= 0:
        return None
    if [fold_word(word) for word in surname_words[extra:]] != [fold_word(word) for word in last_words]:
        return None
    moved = surname_words[:extra]
    source_given = {fold_word(word) for word in f"{source.first_name or ''} {source.middle_names or ''}".split()}
    chinese_surname = len(last_words) == 1 and fold_word(last_words[0]) in _GIVEN_WORD_CHINESE_SURNAMES
    if not all(
        fold_word(word) in source_given
        and fold_word(word) not in EDGE_FAMILY_PARTICLES
        and (
            is_given_name_word(word)
            or (chinese_surname and not _east_asian_syllable(word) and is_given_name_word_before_chinese_surname(word))
        )
        for word in moved
    ):
        return None
    return replace(
        selected,
        middle_name=" ".join([*selected.middle_name.split(), *moved]),
        surname=" ".join(surname_words[extra:]),
    )


def _ambiguous_credential_surname_assignment(source: SourceAuthorFields) -> NameComponents | None:
    """An all-caps ``DO`` alone in the surname field of a structured source is a surname (``Hue Thi DO``).

    Flattened, the token reads as a trailing credential and is dropped, leaving the middle name as the surname.
    """
    if (source.suffix or "").strip():
        return None
    first = (source.first_name or "").strip()
    surname = (source.last_name or "").strip()
    if not first or is_dotted_initial(first) or surname not in _AMBIGUOUS_CREDENTIAL_SURNAMES:
        return None
    return NameComponents(given_name=first, middle_name=" ".join((source.middle_names or "").split()), surname=surname.title())


def _joined_uppercase_candidate_adds_normalization(
    selected: NameComponents,
    expected: NameComponents,
) -> bool:
    """Return whether an aligned candidate adds information beyond the source split."""

    def role_key(value: str) -> str:
        return "".join(
            character.casefold() for character in value if not character.isspace() and character not in ROMAN_HYPHEN_LIKE
        )

    roles_match = role_key(f"{selected.given_name}{selected.middle_name}") == role_key(
        expected.given_name,
    ) and role_key(selected.surname) == role_key(expected.surname)
    selected_fields = (selected.given_name, selected.middle_name, selected.surname, selected.suffix)
    expected_fields = (expected.given_name, expected.middle_name, expected.surname, expected.suffix)
    return roles_match and selected_fields != expected_fields


def _south_indian_terminal_initial_row(source: SourceAuthorFields, *, focal: bool) -> bool:
    """Match one role in the reviewed three-author terminal-initial schema."""
    first = (source.first_name or "").strip()
    last_tokens = (source.last_name or "").split()
    if (
        (source.middle_names or "").strip()
        or (source.suffix or "").strip()
        or len(first) <= 1
        or _ASCII_WORD_RE.fullmatch(first) is None
    ):
        return False
    if focal:
        return (
            len(last_tokens) == 2  # noqa: PLR2004
            and len(last_tokens[0]) > 1
            and _ASCII_WORD_RE.fullmatch(last_tokens[0]) is not None
            and _ASCII_INITIAL_RE.fullmatch(last_tokens[1]) is not None
        )
    return len(last_tokens) == 1 and _ASCII_INITIAL_RE.fullmatch(last_tokens[0]) is not None


def _reviewed_south_indian_terminal_initial_context(
    source: SourceAuthorFields,
    paper_authors: list[SourceAuthorFields],
    focal_index: int,
) -> bool:
    """Identify the one closed triad where scalar should beat source repartition."""
    return (
        len(paper_authors) == 3  # noqa: PLR2004
        and _south_indian_terminal_initial_row(source, focal=True)
        and all(
            _south_indian_terminal_initial_row(peer, focal=False)
            for index, peer in enumerate(paper_authors)
            if index != focal_index
        )
    )


def _reviewed_leading_title_or_credential_assignment(  # noqa: PLR0911 - closed source grammars fail independently.
    source: SourceAuthorFields,
    normalizer: PersonNameNormalizationService,
) -> NameComponents | None:
    """Remove one exact reviewed prefix from a complete structured name."""
    first, middle, last, suffix = (
        (value or "").strip() for value in (source.first_name, source.middle_names, source.last_name, source.suffix)
    )
    if suffix:
        return None

    retained_first: str | None = None
    retained_middle: str | None = None
    if first.casefold() == "rn" and middle.casefold() == "msn":
        packed_name = last.split()
        if len(packed_name) != 2 or not all(token.isalpha() for token in packed_name):  # noqa: PLR2004
            return None
        retained_first, last = packed_name
    elif first in {"Er.", "M.Pd"} and len(middle.split()) == 1 and len(last.split()) == 1:
        retained_first = middle
    elif first.startswith("MUDr.") and first != "MUDr." and not middle and len(last.split()) == 1:
        attached_name = first.removeprefix("MUDr.")
        if len(attached_name.split()) != 1:
            return None
        retained_first = attached_name
    elif first == "Assist" and len(last.split()) == 1:
        match middle.split():
            case [".Lect.", given_name, middle_name]:
                retained_middle = f"{given_name} {middle_name}"
            case _:
                return None
    else:
        return None

    atomic = normalizer.normalize_components(
        first_name=retained_first,
        middle_name=retained_middle,
        last_name=last,
    )
    if atomic.outcome is not PersonNameOutcome.PERSON or atomic.canonical_name is None:
        return None
    selected = atomic.canonical_name.normalized
    return selected if selected.given_name and selected.surname else None


def _reviewed_closed_comma_credential_assignment(
    source: SourceAuthorFields,
    normalizer: PersonNameNormalizationService,
) -> NameComponents | None:
    """Normalize one full-corpus-reviewed closed credential tail atomically."""
    if reviewed_closed_comma_credential_tail_head(source.last_name, source.suffix) is None:
        return None
    normalized = normalizer.normalize_components(
        first_name=source.first_name,
        middle_name=source.middle_names,
        last_name=source.last_name,
        suffix=source.suffix,
    )
    if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
        return None

    selected = normalized.canonical_name.normalized
    return selected if selected.given_name and selected.surname else None


class Instance(_Model):
    """One paper and only the non-focal portion of its optional VYS pool.

    Focal names are derived from ``pp_authors`` and prepended internally.  This
    makes it impossible to supply a second focal slice that disagrees with the
    source authors.  All alignment is positional; duplicate text is valid and
    must never be joined back to authors by name.

    An omitted or empty ``vys_other_names`` list selects PP-only routing. A
    nonempty list enables PP/VYS routing.
    """

    pp_authors: list[SourceAuthorFields] = Field(
        description="paper authors; output remains aligned to this exact order",
    )
    vys_other_names: list[StrictStr] = Field(
        default_factory=list,
        description="non-focal VYS names only; an empty list selects PP-only routing",
    )

    def dict(self, *args, **kwargs):
        """Serialize the request without nullable source components."""
        kwargs.setdefault("exclude_none", True)
        return super().dict(*args, **kwargs)

    def json(self, *args, **kwargs):
        """Serialize request JSON without nullable source components."""
        kwargs.setdefault("exclude_none", True)
        return super().json(*args, **kwargs)


def merge_resolved_suffix(source_suffix: str | None, selected_suffix: str | None) -> str | None:
    """Apply the complete current fill-only suffix policy.

    A nonempty source suffix wins unchanged.  Otherwise a nonempty suffix from
    the selected semantic result fills it.  If neither is available, the exact
    source value (``None`` or ``""``) is retained.  Whitespace is nonempty and
    is therefore preserved rather than silently cleaned at this boundary.
    """
    if source_suffix:
        return source_suffix
    if selected_suffix:
        return selected_suffix
    return source_suffix


class ResolvedAuthorFields(_Model):
    """One terminal, directly writable author-field result.

    ``PRESERVE_INPUT`` means the selected policy did not flip the derived input
    order. ``SUPPRESS`` tells the writer not to emit the author while retaining
    this aligned diagnostic slot. ``SOURCE`` plus either action preserves source
    boundary text, mapping absent name components to required empty strings;
    ``SOURCE`` plus ``ASSIGN`` applies roles supported by reviewed source
    structure or one exact reviewed source tuple. Only a ``SOURCE`` result
    whose action is not ``ASSIGN`` (a passthrough) is written exactly as the
    source had it: once roles are assigned, the TIMO boundary formats the
    fields as it does for every other author (a listed Korean given name is
    hyphenated, ``Kim`` / ``Yujin`` -> ``Yu-Jin`` / ``Kim``; a generational
    suffix is moved), and the letters of the name do not change.
    PP/VYS materialization may also assign source tokens to output fields. The
    suffix is already final, so an application must not merge it again.
    ``chinese_detected`` is the per-name Chinese recognition (batch parse
    success), stamped at the TIMO boundary independently of the resolution path.
    """

    first_name: StrictStr
    middle_names: StrictStr
    last_name: StrictStr
    suffix: StrictStr | None = None
    chinese_detected: bool = False
    resolution_provenance: ResolutionProvenance
    resolution_action: ResolutionAction
    resolution_reason: ResolutionReason

    @root_validator
    def _validate_legal_decision(cls, values):  # noqa: N805
        """Reject reason/provenance/action combinations outside the closed table."""
        reason = values.get("resolution_reason")
        provenance = values.get("resolution_provenance")
        action = values.get("resolution_action")
        if reason is None or provenance is None or action is None:
            return values
        expected = resolution_decision_spec(reason)
        if provenance is not expected.provenance or action is not expected.action:
            message = (
                f"{reason.value} requires "
                f"({expected.provenance.value}, {expected.action.value}), got "
                f"({provenance.value}, {action.value})"
            )
            raise ValueError(message)
        return values

    @classmethod
    def from_selected_components(
        cls,
        *,
        source: SourceAuthorFields,
        selected: NameComponents,
        reason: ResolutionReason,
    ) -> ResolvedAuthorFields:
        """Materialize one selected result, including the final suffix and metadata."""
        decision = resolution_decision_spec(reason)
        if decision.provenance is ResolutionProvenance.SOURCE and decision.action is not ResolutionAction.ASSIGN:
            message = f"{reason.value} requires exact source materialization"
            raise ValueError(message)
        return cls.construct(
            first_name=_mkhedruli(selected.given_name),
            middle_names=_mkhedruli(selected.middle_name),
            last_name=_mkhedruli(selected.surname),
            suffix=merge_resolved_suffix(source.suffix, selected.suffix),
            chinese_detected=False,
            resolution_provenance=decision.provenance,
            resolution_action=decision.action,
            resolution_reason=reason,
        )

    @classmethod
    def from_source(
        cls,
        source: SourceAuthorFields,
        *,
        reason: ResolutionReason,
    ) -> ResolvedAuthorFields:
        """Copy source boundaries, mapping absent name components to empty strings."""
        decision = resolution_decision_spec(reason)
        if decision.provenance is not ResolutionProvenance.SOURCE or decision.action is ResolutionAction.ASSIGN:
            message = f"{reason.value} is not a SOURCE non-assignment reason"
            raise ValueError(message)
        return cls.construct(
            first_name=source.first_name or "",
            middle_names=source.middle_names or "",
            last_name=source.last_name or "",
            suffix=source.suffix,
            chinese_detected=False,
            resolution_provenance=decision.provenance,
            resolution_action=decision.action,
            resolution_reason=reason,
        )


class _Resolver:
    """Apply the terminal author policy to scalar and batch candidates."""

    def __init__(self, detector: ChineseNameDetector):
        self._detector = detector
        self._source_normalizer = PersonNameNormalizationService()

    def _is_recognized_surname(self, surname: str) -> bool:
        return self._detector._require_surname_resolver().parser_is_surname((surname,))  # noqa: SLF001

    @staticmethod
    def _source_resolution(
        source: SourceAuthorFields,
        reason: ResolutionReason,
    ) -> ResolvedAuthorFields:
        return ResolvedAuthorFields.from_source(source, reason=reason)

    @staticmethod
    def _selected_has_personal_initials(selected: NameComponents) -> bool:
        """Return whether a reviewed semantic assignment needs initial canonicalization."""

        for value in (selected.given_name, selected.middle_name):
            for token in value.split():
                parts = [part for part in re.split(r"[.-]+", token) if part]
                if parts and all(len(part) == 1 and unicodedata.name(part, "").startswith("LATIN ") for part in parts):
                    return True
        return False

    def _canonicalized_assignment(self, selected: NameComponents) -> NameComponents | None:
        """Return ``selected`` with its initials canonicalized, or None when the normalizer rejects it."""

        if not self._selected_has_personal_initials(selected):
            return selected
        normalized = self._source_normalizer.normalize_components(
            first_name=selected.given_name,
            middle_name=selected.middle_name,
            last_name=selected.surname,
            suffix=selected.suffix,
        )
        if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
            return None
        return normalized.canonical_name.normalized

    def _recased_assignment(self, selected: NameComponents | None) -> NameComponents | None:
        """``selected`` with its all-caps words in the normalizer's casing (``Jong Ho`` / ``KIM`` -> ``Kim``).

        A reviewed exact tuple matches its source case-insensitively and copies the source fields, so an all-caps
        source would otherwise be written in capitals. A word takes the casing the normalizer gave it in the same
        role (given or surname), so a surname ``DO`` is ``Do`` and initials ``DA`` stay as written.
        """
        if selected is None:
            return None
        given_words = f"{selected.given_name} {selected.middle_name}".split()
        surname_words = selected.surname.split()
        if not any(word.isupper() and len(word) > 1 for word in (*given_words, *surname_words)):
            return selected
        normalized = self._source_normalizer.normalize_components(
            first_name=selected.given_name,
            middle_name=selected.middle_name,
            last_name=selected.surname,
            suffix=selected.suffix,
        )
        if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
            return selected
        parse = normalized.canonical_name.normalized

        def casing(text: str) -> dict[str, str]:
            return {_fold_name_word(word): word for word in reversed(text.split())}

        given_casing, surname_casing = casing(f"{parse.given_name} {parse.middle_name}"), casing(parse.surname)

        def recase(text: str, own: dict[str, str], other: dict[str, str], *, particles: bool) -> str:
            words = text.split()
            recased = []
            for word in words:
                folded = _fold_name_word(word)
                new = (own.get(folded) or other.get(folded, word)) if word.isupper() and len(word) > 1 else word
                # the normalizer read the word in another role: a lower-case particle form is not a given name or a
                # whole surname
                if new.islower() and not word.islower() and not (particles and len(words) > 1):
                    new = new.capitalize() if folded not in own else new
                recased.append(new)
            return " ".join(recased)

        return NameComponents(
            given_name=recase(selected.given_name, given_casing, surname_casing, particles=False),
            middle_name=recase(selected.middle_name, given_casing, surname_casing, particles=False),
            surname=recase(selected.surname, surname_casing, given_casing, particles=True),
            suffix=selected.suffix,
        )

    def _source_assignment_resolution(
        self,
        *,
        source: SourceAuthorFields,
        selected: NameComponents,
        reason: ResolutionReason,
    ) -> ResolvedAuthorFields:
        """Canonicalize initials in a SOURCE assignment.

        SOURCE non-assignment resolutions remain byte-exact. These assignments
        already have proven semantic roles, but their source-derived components
        bypass the ordinary formatters. A terminal assignment the normalizer
        rejects (e.g. collaboration text a source put in the surname) is passed
        through as a non-person source instead of failing the whole paper; the
        reviewed-rule loop skips rejected rules instead (see
        ``_reviewed_source_rules_resolution``).
        """

        canonical = self._canonicalized_assignment(selected)
        if canonical is None:
            return self._source_resolution(source, ResolutionReason.NON_PERSON_SOURCE_PASSTHROUGH)
        return ResolvedAuthorFields.from_selected_components(source=source, selected=canonical, reason=reason)

    def _hard_scalar_resolution(
        self,
        source: SourceAuthorFields,
        constraint: HardScalarConstraint,
    ) -> ResolvedAuthorFields:
        """Materialize the one canonical value carried by a hard constraint."""
        canonical = constraint.canonical_name
        if canonical_name_leaks_mixed_script(canonical) or not canonical.normalized.surname:
            return self._source_resolution(
                source,
                ResolutionReason.HARD_SCALAR_MATERIALIZATION_FAILED,
            )
        return ResolvedAuthorFields.from_selected_components(
            source=source,
            selected=canonical.normalized,
            reason=constraint.reason,
        )

    def _scalar_repartitions_reviewed_compound_surname(
        self,
        source: SourceAuthorFields,
        selected: NameComponents,
    ) -> bool:
        """Return whether scalar parsing only breaks apart a compound surname."""
        surname = (source.last_name or "").split()
        if len(surname) <= 1:
            return False
        source_is_reviewed = _source_component_key(source) in REVIEWED_SCALAR_COMPOUND_SURNAMES
        source_is_curated = self._detector.is_curated_compound_surname(source.last_name or "")
        if not source_is_reviewed and not source_is_curated:
            return False

        given = (source.first_name or "").split()
        middle = (source.middle_names or "").split()
        selected_personal = [*selected.given_name.split(), *selected.middle_name.split()]
        source_personal = [*given, *middle, *surname[:-1]]

        def surface_key(tokens: Sequence[str]) -> str:
            return _alnum_key(" ".join(tokens))

        if (
            source_is_reviewed
            and surface_key(selected_personal) == surface_key([*given, *middle])
            and surface_key(selected.surname.split()) == surface_key(surname)
        ):
            return True

        return surface_key(selected_personal) == surface_key(source_personal) and surface_key(
            selected.surname.split(),
        ) == surface_key(surname[-1:])

    def _token_order_prior_candidate(self, source: SourceAuthorFields, selected: NameComponents) -> NameComponents | None:
        """A two-token Latin name written surname-first: ``Ferrari / Giulia`` becomes ``Giulia / Ferrari``.

        Fires only when the corpus role prior (services/token_order_prior.py) is strong on both tokens, the parse
        has no middle name, and both tokens are plain alphabetic words.
        """
        if (source.suffix or "").strip() or selected.middle_name or selected.suffix:
            return None
        given, surname = selected.given_name.strip(), selected.surname.strip()
        if " " in given or " " in surname or "-" in given or "-" in surname or not given.isalpha() or not surname.isalpha():
            return None
        if _chinese_surname_before_listed_given(given, surname):
            return NameComponents(given_name=surname, middle_name="", surname=given, suffix="")
        if len(given) < 3 or len(surname) < 3 or not surname_first_pair(given, surname):  # noqa: PLR2004
            # two-letter tokens are too often glued initials ("VV Robin") for the role prior to be trusted
            return None
        return NameComponents(given_name=surname, middle_name="", surname=given, suffix="")

    def _corpus_compound_candidate(self, source: SourceAuthorFields, selected: NameComponents) -> NameComponents | None:
        """A corpus-backed compound the scalar parse did not keep whole (data/COMPOUND_SURNAMES.md)."""
        if (source.suffix or "").strip() or not selected.given_name:
            return None
        full = f"{selected.middle_name} {selected.surname}".strip()
        if self._detector.is_curated_compound_surname(full) or self._detector.is_curated_compound_surname(selected.surname):
            return None
        middle_words = selected.middle_name.split()
        if (
            middle_words
            and middle_words[-1].casefold() in EAST_ASIAN_GIVEN_HOMOGRAPH_PARTICLES
            and selected.given_name.split()[-1].casefold() in EAST_ASIAN_GIVEN_SYLLABLES
        ):
            # ``Quan / Van / Dau``: after a Vietnamese / Korean / Cantonese given syllable the middle is a given syllable,
            # even when the corpus happens to write ``Van Dau`` whole somewhere
            return None
        normalizer = self._detector._normalizer  # noqa: SLF001
        if (
            len(middle_words) > 1
            and selected.surname.casefold() in EAST_ASIAN_SURNAMES
            and middle_words[0].casefold() not in _COMPOUND_HEAD_MIDDLE_WORDS
            and middle_words[-1].casefold() != selected.surname.casefold()
            and not any(word.casefold() in EDGE_FAMILY_PARTICLES for word in middle_words)
            and all(normalizer.is_valid_given_name_token(word) for word in middle_words)
        ):
            # ``Nike / Kwai Cheung / Lau``: Chinese syllables before a Chinese surname are a given name, not the head of a
            # compound; ones that open with a surname are a Chinese name after a Western one (``Malcolm / Ng Mou / Kehn``)
            return None
        candidate = _corpus_compound_extension(selected, source)
        if candidate is None or len(candidate.surname.split()) < len((source.last_name or "").split()):
            # never fewer surname words than the source wrote; that shape belongs to the repartition rules
            return None
        return candidate

    def _given_name_phrase_candidate(self, source: SourceAuthorFields, selected: NameComponents) -> NameComponents | None:
        """A given-name phrase the parse pulled into the surname (``Sofía / del Carmen / Jaramillo Quiroz``).

        The phrase stays with the given name it follows: in the given name when the source wrote it right after the
        first name, in the middle when it follows a middle name. The surname is the source's last name, without a
        clearly given-name phrase the source put at its start.
        """
        first, middle, last = ((value or "").split() for value in (source.first_name, source.middle_names, source.last_name))
        if (source.suffix or "").strip() or not first or not last:
            return None
        first_f, middle_f, last_f = (tuple(_fold_name_word(word) for word in words) for words in (first, middle, last))
        if not any(word in _GIVEN_NAME_PHRASE_HEADS for word in (*first_f, *middle_f, *last_f)):
            return None
        for phrase in GIVEN_NAME_PHRASES:
            width = len(phrase)
            if middle and middle_f[-width:] == phrase:
                given, rest = (first + middle, []) if len(middle) == width else (first, middle)
            elif not middle and len(first) > width and first_f[-width:] == phrase:
                given, rest = first, []
            else:
                continue
            surname = " ".join(_fold_name_word(word) for word in selected.surname.split())
            if f" {' '.join(phrase)} " not in f" {surname} ":
                return None
            return _recase_upper_words(
                NameComponents(given_name=" ".join(given), middle_name=" ".join(rest), surname=" ".join(last), suffix=""),
                selected,
            )
        phrase_parse = _middle_head_given_name_phrase(first, middle, middle_f, last) or _last_field_given_name_phrase(
            first, middle, last, last_f,
        )
        return None if phrase_parse is None else _recase_upper_words(phrase_parse, selected)

    def _edge_particle_candidate(self, source: SourceAuthorFields, selected: NameComponents) -> NameComponents | None:
        """A family particle the source left at the end of the given or middle field (``Martín-de / Blas``)."""
        if (source.suffix or "").strip() or not selected.given_name or len((source.last_name or "").split()) != 1:
            return None
        edge_field = source.middle_names if (source.middle_names or "").strip() else source.first_name
        edge_words = (edge_field or "").split()
        if not edge_words or (source.last_name or "").isupper():
            return None
        candidate = _edge_particle_extension(selected, edge_words[-1])
        if candidate is None:
            return None
        return _corpus_compound_extension(candidate, source) or candidate

    def _structured_surname_initial_tail_candidate(
        self,
        source: SourceAuthorFields,
        selected: NameComponents,
    ) -> NameComponents | None:
        """Recover surname-first initials proven by a last-name-only source field."""
        if (source.first_name or "").strip() or (source.middle_names or "").strip():
            return None
        normalized = self._source_normalizer.normalize_components(
            last_name=source.last_name,
            suffix=source.suffix,
        )
        if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
            return None
        candidate = normalized.canonical_name.normalized
        initials = [*candidate.given_name.split(), *candidate.middle_name.split()]
        is_initial = PersonNameNormalizationService._is_initial  # noqa: SLF001
        if len(initials) <= 1 or not all(is_initial(token) for token in initials):
            return None

        def folded(value: str) -> list[str]:
            return [token.casefold() for token in value.split()]

        return (
            candidate
            if folded(candidate.surname) == folded(selected.given_name)
            and [*folded(candidate.given_name), *folded(candidate.middle_name)]
            == [*folded(selected.middle_name), *folded(selected.surname)]
            and (bool((source.suffix or "").strip()) or folded(candidate.suffix) == folded(selected.suffix))
            else None
        )

    def _scalar_clean_source_surname_repartition_candidate(  # noqa: C901, PLR0911
        self,
        source: SourceAuthorFields,
        selected: NameComponents,
    ) -> NameComponents | None:
        """Return a clean structured-surname alternative to a scalar repartition."""
        source_last = (source.last_name or "").split()
        if len(source_last) < 2:  # noqa: PLR2004
            return None
        selected_surname = selected.surname.split()
        if not selected_surname or (not (source.middle_names or "").strip() and len(selected_surname) >= len(source_last)):
            return None
        normalized = self._source_normalizer.normalize_components(
            first_name=source.first_name,
            middle_name=source.middle_names,
            last_name=source.last_name,
            suffix=source.suffix,
        )
        if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
            return None
        candidate = normalized.canonical_name.normalized

        def folded(value: str) -> list[str]:
            return [token.casefold() for token in value.split()]

        selected_surname = selected.surname.split()
        candidate_surname = candidate.surname.split()
        if not selected_surname or len(selected_surname) >= len(candidate_surname):
            return None
        if folded(selected.surname) != [token.casefold() for token in candidate_surname[-len(selected_surname) :]]:
            return None
        peeled = candidate_surname[: -len(selected_surname)]
        peeled_folded = [token.casefold() for token in peeled]
        if folded(selected.middle_name)[-len(peeled) :] != peeled_folded:
            return None
        # scalar may also move a second given name into the middle field (``Martha Leonor`` -> ``Martha / Leonor``)
        selected_given = [*folded(selected.given_name), *folded(selected.middle_name)[: -len(peeled)]]
        if selected_given != [*folded(candidate.given_name), *folded(candidate.middle_name)]:
            return None
        if folded(selected.suffix) != folded(candidate.suffix):
            return None
        is_initial = PersonNameNormalizationService._is_initial  # noqa: SLF001
        if any(is_initial(token) for token in peeled):
            return None
        initial_first = any(is_initial(token) for token in (source.first_name or "").split())
        if initial_first or folded(selected.given_name) != folded(candidate.given_name):
            # beyond the evaluated rule: keep only a last name whose peeled word is a known surname, and not an East
            # Asian two-word last name after an initial, which is often given name + surname (``Ngoc Mai``)
            if any(token_role(token) != "surname" for token in peeled):
                return None
            if initial_first and any(
                word in EAST_ASIAN_GIVEN_SYLLABLES or word in VIETNAMESE_SURNAMES for word in folded(candidate.surname)
            ):
                return None
        return candidate

    def _reviewed_source_rules_resolution(  # noqa: C901, PLR0911, PLR0912
        self,
        source: SourceAuthorFields,
        paper_authors: list[SourceAuthorFields],
        focal_index: int,
    ) -> ResolvedAuthorFields | None:
        """Apply the closed reviewed-source rules in precedence order.

        Rules are evaluated lazily so a later rule never runs (or raises) on a
        row a higher-precedence rule already claims.
        """
        pattern_reason = ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT
        first = source.first_name or ""
        middle = source.middle_names or ""
        last = source.last_name or ""
        suffix = source.suffix or ""
        source_key = _source_component_key(source)
        if not suffix.strip():
            bare_personal_assignment = REVIEWED_EXACT_BARE_PERSONAL_ASSIGNMENTS.get(source_key)
            if bare_personal_assignment is not None:
                return ResolvedAuthorFields.from_selected_components(
                    source=source,
                    selected=bare_personal_assignment,
                    reason=ResolutionReason.REVIEWED_EXACT_SOURCE_ASSIGNMENT,
                )
        all_ascii = first.isascii() and middle.isascii() and last.isascii()
        if not all_ascii:
            hangul_assignment = reviewed_hangul_affiliation_person_assignment(source)
            if hangul_assignment is not None:
                canonical = self._canonicalized_assignment(hangul_assignment)
                if canonical is not None:
                    return ResolvedAuthorFields.from_selected_components(
                        source=source,
                        selected=canonical,
                        reason=pattern_reason,
                    )
            middle_dot_assignment = reviewed_middle_dot_packed_transliteration_assignment(source)
            if middle_dot_assignment is not None:
                return ResolvedAuthorFields.from_selected_components(
                    source=source,
                    selected=middle_dot_assignment,
                    reason=pattern_reason,
                )
        if (
            reviewed_non_person_source_pattern(source.first_name, source.middle_names, source.last_name, source.suffix)
            is not None
        ):
            return self._source_resolution(source, ResolutionReason.REVIEWED_NON_PERSON_PATTERN)

        def _accept(selected: NameComponents | None, reason: ResolutionReason) -> ResolvedAuthorFields | None:
            if selected is None:
                return None
            canonical = self._canonicalized_assignment(selected)
            if canonical is None:
                return None
            return ResolvedAuthorFields.from_selected_components(source=source, selected=canonical, reason=reason)

        exact_res = _accept(
            self._recased_assignment(reviewed_exact_source_assignment(source, source_key=source_key)),
            ResolutionReason.REVIEWED_EXACT_SOURCE_ASSIGNMENT,
        )
        if exact_res is not None:
            return exact_res
        has_suffix = bool(suffix.strip())
        if not has_suffix:
            has_first_dot = "." in first
            has_middle_dot = "." in middle
            has_last_dot = "." in last
            has_middle = bool(middle.strip())
            if (has_first_dot or has_middle_dot) and (
                res := _accept(
                    _structured_initials_surname_assignment(source),
                    ResolutionReason.STRUCTURED_INITIALS_SURNAME_ASSIGNMENT,
                )
            ) is not None:
                return res
            if (
                not has_middle
                and has_last_dot
                and (
                    res := _accept(
                        _glued_single_initial_assignment(source),
                        ResolutionReason.STRUCTURED_INITIALS_SURNAME_ASSIGNMENT,
                    )
                )
                is not None
            ):
                return res
            if has_first_dot and (
                res := _accept(
                    _glued_given_initial_assignment(source),
                    ResolutionReason.STRUCTURED_INITIALS_SURNAME_ASSIGNMENT,
                )
            ) is not None:
                return res
            if (
                last.strip() in _AMBIGUOUS_CREDENTIAL_SURNAMES
                and (res := _accept(_ambiguous_credential_surname_assignment(source), pattern_reason)) is not None
            ):
                return res
            if (
                has_first_dot
                and len(last.split()) > 1
                and (res := _accept(_structured_leading_initials_assignment(source), pattern_reason)) is not None
            ):
                return res
            if (
                not all_ascii
                and (_DETACHED_ACUTE in middle or _DETACHED_TILDE in middle)
                and (
                    res := _accept(
                        _reviewed_detached_diacritic_assignment(source, paper_authors, self._source_normalizer),
                        pattern_reason,
                    )
                )
                is not None
            ):
                return res
            if (
                has_middle
                and len(last.split()) > 1
                and (res := _accept(_reviewed_repeated_full_name_assignment(source, paper_authors), pattern_reason))
                is not None
            ):
                return res
            if (
                not has_middle
                and has_last_dot
                and (
                    res := _accept(
                        _reviewed_titled_given_assignment(source, paper_authors, self._source_normalizer),
                        pattern_reason,
                    )
                )
                is not None
            ):
                return res
            if (
                not has_middle
                and has_last_dot
                and (
                    res := _accept(
                        _reviewed_paper_wide_dotted_surname_initial_assignment(source, paper_authors),
                        ResolutionReason.STRUCTURED_SURNAME_INITIAL_TAIL_ASSIGNMENT,
                    )
                )
                is not None
            ):
                return res
            if (
                not has_middle
                and has_last_dot
                and (
                    res := _accept(
                        _surname_first_initials_assignment(source),
                        ResolutionReason.STRUCTURED_SURNAME_FIRST_INITIALS_ASSIGNMENT,
                    )
                )
                is not None
            ):
                return res
            if (
                res := _accept(
                    _reviewed_paper_wide_trailing_affiliation_assignment(
                        source,
                        paper_authors,
                        self._source_normalizer,
                        self._is_recognized_surname,
                    ),
                    pattern_reason,
                )
            ) is not None:
                return res
            if (
                res := _accept(
                    _reviewed_leading_title_or_credential_assignment(source, self._source_normalizer),
                    pattern_reason,
                )
            ) is not None:
                return res
        if (
            not all_ascii
            and (res := _accept(reviewed_cyrillic_surname_given_patronymic_assignment(source), pattern_reason))
            is not None
        ):
            return res
        if (
            not suffix
            and first.strip() in _REVIEWED_JR_FORMS
            and (res := _accept(reviewed_leading_jr_peer_assignment(source, paper_authors, focal_index), pattern_reason))
            is not None
        ):
            return res
        if (
            not has_suffix
            and "," in last
            and (res := _accept(_reviewed_closed_comma_credential_assignment(source, self._source_normalizer), pattern_reason))
            is not None
        ):
            return res
        return None

    def _reviewed_cleanup_resolution(
        self,
        source: SourceAuthorFields,
    ) -> tuple[ResolvedAuthorFields | None, NameComponents | None]:
        """Resolve the reviewed cleanup pattern, or defer it to a scalar tiebreak.

        Returns ``(resolved, None)`` when cleanup is terminal, ``(None, selected)``
        when cleanup expanded the surname and must be weighed against the scalar
        result, and ``(None, None)`` when the pattern does not apply.
        """
        cleanup_pattern = reviewed_source_cleanup_pattern(
            source.first_name,
            source.middle_names,
            source.last_name,
            source.suffix,
        )
        if cleanup_pattern is None:
            return None, None
        normalized = self._source_normalizer.normalize_components(
            first_name=source.first_name,
            middle_name=source.middle_names,
            last_name=source.last_name,
            suffix=source.suffix,
        )
        if normalized.outcome is not PersonNameOutcome.PERSON or normalized.canonical_name is None:
            return None, None
        selected = normalized.canonical_name.normalized
        source_suffix = (source.suffix or "").strip()
        if not normalized.dropped_tokens and selected.suffix == source_suffix:
            return None, None
        surname_tokens = selected.surname.split()
        if len(surname_tokens) <= 1 or not _has_reviewed_cleanup_surname_prefix(surname_tokens[:-1]):
            resolved = self._source_assignment_resolution(
                source=source,
                selected=selected,
                reason=ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT,
            )
            return resolved, None
        return None, selected

    def terminal_resolution(  # noqa: PLR0913
        self,
        *,
        source: SourceAuthorFields,
        paper_authors: list[SourceAuthorFields],
        raw_name: str,
        paper_names: list[str],
        focal_index: int,
        parsed,
        batch_reason: ResolutionReason,
        router_not_person: bool,
    ) -> ResolvedAuthorFields:
        """Choose and materialize exactly one operational author result."""
        with standalone_words(raw_name):
            return self._terminal_resolution_in_context(
                source=source,
                paper_authors=paper_authors,
                raw_name=raw_name,
                paper_names=paper_names,
                focal_index=focal_index,
                parsed=parsed,
                batch_reason=batch_reason,
                router_not_person=router_not_person,
            )

    def _terminal_resolution_in_context(  # noqa: C901, PLR0911, PLR0912, PLR0913
        self,
        *,
        source: SourceAuthorFields,
        paper_authors: list[SourceAuthorFields],
        raw_name: str,
        paper_names: list[str],
        focal_index: int,
        parsed,
        batch_reason: ResolutionReason,
        router_not_person: bool,
    ) -> ResolvedAuthorFields:
        """Choose and materialize exactly one operational author result."""
        reviewed_resolution = self._reviewed_source_rules_resolution(source, paper_authors, focal_index)
        if reviewed_resolution is not None:
            return reviewed_resolution
        cleanup_resolution, cleanup_selected = self._reviewed_cleanup_resolution(source)
        if cleanup_resolution is not None:
            return cleanup_resolution
        try:
            scalar_resolution = self._detector.routing_scalar_resolution(raw_name)
        except EvidenceFailure as error:
            LOGGER.warning(
                "TIMO resolution preserved source fields after evidence failure for %r: %s",
                raw_name,
                error,
            )
            return self._source_resolution(
                source,
                ResolutionReason.HANDLED_EVIDENCE_FAILURE,
            )
        except HardScalarMaterializationFailure as error:
            LOGGER.warning(
                "TIMO resolution preserved source fields after hard scalar materialization failed for %r: %s",
                raw_name,
                error,
            )
            return self._source_resolution(
                source,
                ResolutionReason.HARD_SCALAR_MATERIALIZATION_FAILED,
            )

        if cleanup_selected is not None:
            if (
                scalar_resolution is not None
                and not isinstance(scalar_resolution, ApplyAssignment | PreserveBaseline)
                and not canonical_name_leaks_mixed_script(scalar_resolution)
                and reviewed_cleanup_surname_expansion_prefers_scalar(
                    cleanup_selected,
                    scalar_resolution.normalized,
                )
            ):
                return self._materialize_selected_candidate(
                    source=source,
                    paper_authors=paper_authors,
                    raw_name=raw_name,
                    paper_names=paper_names,
                    focal_index=focal_index,
                    selected=scalar_resolution.normalized,
                    reason=ResolutionReason.SCALAR_BASELINE,
                )
            return self._source_assignment_resolution(
                source=source,
                selected=cleanup_selected,
                reason=ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT,
            )

        if isinstance(scalar_resolution, ApplyAssignment | PreserveBaseline):
            return self._hard_scalar_resolution(source, scalar_resolution)

        scalar_canonical = scalar_resolution
        scalar_is_unsafe = canonical_name_leaks_mixed_script(scalar_canonical)
        if (
            not scalar_is_unsafe
            and scalar_canonical is not None
            and scalar_canonical.normalized.surname
            and self._scalar_repartitions_reviewed_compound_surname(source, scalar_canonical.normalized)
        ):
            return self._source_resolution(
                source,
                ResolutionReason.SCALAR_KNOWN_COMPOUND_SURNAME_PRESERVE_INPUT,
            )

        if parsed is not None and routed_components_leak_cjk(parsed):
            return self._source_resolution(
                source,
                ResolutionReason.ROUTED_CJK_SAFETY_SUPPRESSION,
            )
        if batch_reason in {
            ResolutionReason.PP_ONLY_ABSTAIN_REVIEWED_COMPOUND_SURNAME,
            ResolutionReason.BATCH_ABSTAIN_MATERIALIZATION_FAILED,
        }:
            return self._source_resolution(source, batch_reason)

        selected_suffix = scalar_canonical.normalized.suffix if scalar_canonical is not None and not scalar_is_unsafe else None
        if parsed is not None and parsed.surname:
            return self._materialize_selected_candidate(
                source=source,
                paper_authors=paper_authors,
                raw_name=raw_name,
                paper_names=paper_names,
                focal_index=focal_index,
                selected=NameComponents(
                    given_name=parsed.given_name,
                    middle_name=parsed.middle_name,
                    surname=parsed.surname,
                    suffix=selected_suffix or "",
                ),
                reason=batch_reason,
            )

        if scalar_is_unsafe:
            return self._source_resolution(
                source,
                ResolutionReason.MIXED_SCRIPT_SAFETY_SUPPRESSION,
            )
        if scalar_canonical is not None and scalar_canonical.normalized.surname:
            structured_initial_tail = self._structured_surname_initial_tail_candidate(
                source,
                scalar_canonical.normalized,
            )
            if structured_initial_tail is not None:
                return self._source_assignment_resolution(
                    source=source,
                    selected=structured_initial_tail,
                    reason=ResolutionReason.STRUCTURED_SURNAME_INITIAL_TAIL_ASSIGNMENT,
                )
            given_phrase = self._given_name_phrase_candidate(source, scalar_canonical.normalized)
            if given_phrase is not None:
                return self._source_assignment_resolution(
                    source=source,
                    selected=given_phrase,
                    reason=ResolutionReason.GIVEN_NAME_PHRASE_ASSIGNMENT,
                )
            source_surname_candidate = self._scalar_clean_source_surname_repartition_candidate(
                source,
                scalar_canonical.normalized,
            )
            if source_surname_candidate is not None and not _reviewed_south_indian_terminal_initial_context(
                source,
                paper_authors,
                focal_index,
            ):
                return self._source_assignment_resolution(
                    source=source,
                    selected=source_surname_candidate,
                    reason=ResolutionReason.SCALAR_CLEAN_SOURCE_SURNAME_REPARTITION_ASSIGNMENT,
                )
            edge_particle = self._edge_particle_candidate(source, scalar_canonical.normalized)
            if edge_particle is not None:
                return self._source_assignment_resolution(
                    source=source,
                    selected=edge_particle,
                    reason=ResolutionReason.EDGE_PARTICLE_SURNAME_ASSIGNMENT,
                )
            compound = self._corpus_compound_candidate(source, scalar_canonical.normalized)
            if compound is not None:
                return self._source_assignment_resolution(
                    source=source,
                    selected=compound,
                    reason=ResolutionReason.CORPUS_COMPOUND_SURNAME_ASSIGNMENT,
                )
            surname_first = self._token_order_prior_candidate(source, scalar_canonical.normalized)
            if surname_first is not None:
                return self._source_assignment_resolution(
                    source=source,
                    selected=surname_first,
                    reason=ResolutionReason.CORPUS_TOKEN_ORDER_PRIOR_ASSIGNMENT,
                )
            return self._materialize_selected_candidate(
                source=source,
                paper_authors=paper_authors,
                raw_name=raw_name,
                paper_names=paper_names,
                focal_index=focal_index,
                selected=scalar_canonical.normalized,
                reason=ResolutionReason.SCALAR_BASELINE,
            )

        if router_not_person:
            katakana_assignment = reviewed_fullwidth_katakana_alias_assignment(source, paper_names, focal_index)
            if katakana_assignment is not None:
                return self._source_assignment_resolution(
                    source=source,
                    selected=katakana_assignment,
                    reason=ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT,
                )
        source_reason = (
            ResolutionReason.NON_PERSON_SOURCE_PASSTHROUGH if router_not_person else ResolutionReason.NO_USABLE_SEMANTIC_RESULT
        )
        return self._source_resolution(source, source_reason)

    def _materialize_selected_candidate(  # noqa: PLR0913
        self,
        *,
        source: SourceAuthorFields,
        paper_authors: list[SourceAuthorFields],
        raw_name: str,
        paper_names: list[str],
        focal_index: int,
        selected: NameComponents,
        reason: ResolutionReason,
    ) -> ResolvedAuthorFields:
        """Apply candidate-aware reorder vetoes, then materialize once."""
        if reviewed_initials_comma_reversal(source, selected) or reviewed_katakana_middle_period_cyclic_reversal(
            source,
            selected,
        ):
            return self._source_resolution(
                source,
                ResolutionReason.INITIALS_COMMA_REORDER_VETO_PRESERVE_INPUT,
            )
        if reviewed_exact_source_reversal(source, selected):
            return self._source_resolution(
                source,
                ResolutionReason.REVIEWED_EXACT_SOURCE_REORDER_VETO_PRESERVE_INPUT,
            )
        selected = given_words_kept_out_of_surname(source, selected) or selected
        selected = _preserve_reviewed_atomic_korean_source_given(source, selected)
        if (
            not (source.first_name or "").strip()
            and not (source.middle_names or "").strip()
            and not (source.suffix or "").strip()
        ):
            joined_uppercase_assignment = _reviewed_joined_uppercase_surname_assignment(
                source,
                paper_authors,
                lambda surname: self._detector._require_surname_resolver().parser_is_surname((surname,)),  # noqa: SLF001
            )
        else:
            joined_uppercase_assignment = None
        if joined_uppercase_assignment is not None and not _joined_uppercase_candidate_adds_normalization(
            selected,
            joined_uppercase_assignment,
        ):
            return self._source_assignment_resolution(
                source=source,
                selected=joined_uppercase_assignment,
                reason=ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT,
            )
        selected, conflict_reason = self._detector.routing_reorder_veto(
            raw_name,
            selected,
            paper_names=paper_names,
            focal_index=focal_index,
        )
        return ResolvedAuthorFields.from_selected_components(
            source=source,
            selected=selected,
            reason=conflict_reason or reason,
        )

    def resolve_pp_vys_author(  # noqa: PLR0913
        self,
        *,
        source: SourceAuthorFields,
        paper_authors: list[SourceAuthorFields],
        raw_name: str,
        paper_names: list[str],
        focal_index: int,
        row,
        pp_result,
        vys_result,
    ) -> ResolvedAuthorFields:
        """Resolve one author from a PP/VYS routing row."""
        decision = row["router_prediction"]
        input_order_candidate = row.get("input_order_candidate", "unknown")
        if decision == "pp":
            chosen = pp_result
            batch_reason = ResolutionReason.PP_SELECTED
        elif decision == "vys":
            chosen = vys_result
            batch_reason = ResolutionReason.VYS_SELECTED
        elif decision == "abstain":
            if input_order_candidate == "pp":
                chosen = pp_result
                batch_reason = ResolutionReason.PP_VYS_ABSTAIN_PP_INPUT
            elif input_order_candidate == "vys":
                chosen = vys_result
                batch_reason = ResolutionReason.PP_VYS_ABSTAIN_VYS_INPUT
            else:
                message = f"abstain with unexpected input_order_candidate={input_order_candidate!r} (expected 'pp'/'vys')"
                raise ValueError(message)
        elif decision == "not_person":
            chosen = None
            batch_reason = ResolutionReason.PP_SELECTED
        else:
            message = f"pp-vys router returned unexpected router_prediction={decision!r}"
            raise ValueError(message)

        parsed = chosen.parsed if chosen is not None and chosen.success else None
        if decision == "abstain" and (parsed is None or not parsed.surname):
            batch_reason = ResolutionReason.BATCH_ABSTAIN_MATERIALIZATION_FAILED
        capped = given_chain_cap_parsed(parsed, raw_name, source) if decision in ("pp", "vys") else None
        vys = decision == "vys"
        if capped is not None:
            reason = ResolutionReason.VYS_GIVEN_CHAIN_CAP_INPUT if vys else ResolutionReason.GIVEN_CHAIN_CAP_INPUT
            parsed, batch_reason = capped, reason
        return self.terminal_resolution(
            source=source,
            paper_authors=paper_authors,
            raw_name=raw_name,
            paper_names=paper_names,
            focal_index=focal_index,
            parsed=parsed,
            batch_reason=batch_reason,
            router_not_person=decision == "not_person",
        )

    def resolve_pp_author(  # noqa: PLR0913
        self,
        *,
        source: SourceAuthorFields,
        paper_authors: list[SourceAuthorFields],
        raw_name: str,
        paper_names: list[str],
        focal_index: int,
        row,
        result,
    ) -> ResolvedAuthorFields:
        """Resolve one author from a PP-only routing row."""
        decision = row["router_prediction"]
        if decision == "pp":
            parsed = result.parsed if result.success else None
            batch_reason = ResolutionReason.PP_SELECTED
            capped = given_chain_cap_parsed(parsed, raw_name, source)
            if capped is not None:
                parsed, batch_reason = capped, ResolutionReason.GIVEN_CHAIN_CAP_INPUT
        elif decision == "abstain":
            if _structural_roman_hyphen_key(source.last_name) in REVIEWED_TRAILING_HYPHENATED_COMPOUND_SURNAMES:
                parsed = None
                batch_reason = ResolutionReason.PP_ONLY_ABSTAIN_REVIEWED_COMPOUND_SURNAME
            elif (
                self._detector._ethnicity_service is not None  # noqa: SLF001
                and not _pp_parse_uses_contextual_han_surname_reading(raw_name, result)
                and _pp_only_native_abstain_prefers_scalar(
                    raw_name,
                    self._detector._ethnicity_service.japanese_probability,  # noqa: SLF001
                )
            ):
                parsed = None
                batch_reason = ResolutionReason.PP_ONLY_ABSTAIN_INPUT
            else:
                parsed = pp_abstain_parsed(result, row, raw_name, source)
                batch_reason = ResolutionReason.PP_ONLY_ABSTAIN_INPUT
                if parsed is None or not parsed.surname:
                    batch_reason = ResolutionReason.BATCH_ABSTAIN_MATERIALIZATION_FAILED
        elif decision == "not_person":
            parsed = None
            batch_reason = ResolutionReason.PP_SELECTED
        else:
            message = f"pp-abstain router returned unexpected router_prediction={decision!r}"
            raise ValueError(message)
        prior_parsed = _corpus_order_prior_parsed(parsed, raw_name) if decision == "pp" else None
        if prior_parsed is not None:
            parsed, batch_reason = prior_parsed, ResolutionReason.CORPUS_ORDER_PRIOR_ASSIGNMENT

        return self.terminal_resolution(
            source=source,
            paper_authors=paper_authors,
            raw_name=raw_name,
            paper_names=paper_names,
            focal_index=focal_index,
            parsed=parsed,
            batch_reason=batch_reason,
            router_not_person=decision == "not_person",
        )
