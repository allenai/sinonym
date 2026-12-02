"""0.7.4: a leading Jr before a rotated given name goes to the suffix field; more credential words."""

import pytest

from sinonym.coretypes.routing_resolution import ResolutionReason
from sinonym.services.source_repairs import is_credential_token, move_leading_suffix
from sinonym.timo.interface import Instance, Predictor, SourceAuthorFields

LEADING_JR_CASES = [
    (("Jr.", "James A.", "Schultz", None), ("James", "A.", "Schultz", "Jr.")),
    (("Jr", "M.", "Finger", None), ("M.", "", "Finger", "Jr")),
    (("Jr", "Floyd L.", "Wormley", None), ("Floyd", "L.", "Wormley", "Jr")),
    (("Jr", ". William H.", "Warren", None), ("William", "H.", "Warren", "Jr")),
    (("Jr.", "Henry E.", "Kyburg", None), ("Henry", "E.", "Kyburg", "Jr.")),
    (("Jr", "Jmw", "Rose", None), ("J.", "M. W.", "Rose", "Jr")),
    (("Jr", "J.", "Abel", None), ("J.", "", "Abel", "Jr")),
    (("Jr.", "James A.", "Schultz", "."), ("James", "A.", "Schultz", "Jr.")),
    (("Jr.", "James A.", "Schultz", " "), ("James", "A.", "Schultz", "Jr.")),
    (("Jr", "Mary Ann", "Smith", None), ("Mary", "Ann", "Smith", "Jr")),
    (("Jr.", "Charles E. Von", "Nostitz", None), ("Charles", "E.", "Von Nostitz", "Jr.")),
]
LEADING_JR_CONTROLS = [
    ("Jr", None, "Eduardo Mortani Barbosa", None),
    ("Jr", None, "Massyn", None),
    ("JR", None, "Puddefoot", None),
    ("JR", "Henry", "Puddefoot", None),
    ("Junior", "Cesar", "Avanzi", None),
    ("Junior", None, "Borella", None),
    ("Sr.", "Mary", "Smith", None),
    ("Jr", "Yu", "Lin", None),
    ("Jr", "Ming", "Miao", None),
    ("Jr", "ARISE", "Consortium", None),
    ("Jr", "William H.", "Warren", "III"),
    ("Jr", "Yi", "Hsieh", None),
    ("Jr", "Chun Hsien", "Tseng", None),
    ("Jr", "Yu", "Tsai", None),
    ("Jr", "Li", "Tsai", None),
    ("Jr", "Hu", "Tsai", None),
    ("Jr", "Wu", "Tsai", None),
    ("Jr", "Ming-Hsien", "Lin", None),
    ("Jr", "Wei", "Yeh", None),
    ("Jr", "Hong", "Hsiung", None),
    ("Jr", "Robert", "Kuo", None),
    ("Jr", "Jh", "Abel", None),
    ("Jr", "Jf", "Rose", None),
    ("Jr.", "Al", "Smith", None),
    ("Jr", "El", "Smith", None),
    ("Jr", "Om", "Smith", None),
    ("Jr", "Abd", "Smith", None),
    ("Jr", "An", "Smith", None),
    ("Jr.", "MD", "Smith", None),
    ("Jr.", "Dr.", "Smith", None),
    ("Jr.", "Dr. PhD", "Smith", None),
    ("Jr", "de", "Souza", None),
    ("Jr", "Da", "Silva", None),
    ("Jr", "dos", "Santos", None),
    ("Jr.", "Edward W. Henrietta", "Mallow", None),
    ("Jr.", "J. H. Mason", "Knox", None),
    ("Jr.", "Ph.D", "Douglas Goldsmith", None),
    ("Jr", "Taro", "Sato", None),
]


def _resolve(predictor: Predictor, fields: tuple) -> tuple:
    first, middle, last, suffix = fields
    source = SourceAuthorFields(first_name=first, middle_names=middle, last_name=last, suffix=suffix)
    author = predictor.predict_batch([Instance(pp_authors=[source])])[0].authors[0]
    return author.first_name, author.middle_names, author.last_name, author.suffix


@pytest.mark.parametrize(("source", "expected"), LEADING_JR_CASES)
def test_leading_jr_before_rotated_given_name_moves_to_suffix(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


@pytest.mark.parametrize("source", LEADING_JR_CONTROLS)
def test_leading_jr_left_when_ambiguous(predictor: Predictor, source: tuple) -> None:
    first, _, _, _ = source
    resolved = _resolve(predictor, source)
    assert resolved[0] == first
    assert resolved[3] != first


@pytest.mark.parametrize(
    ("first", "middle", "last", "suffix"),
    [("Jr", "Abd", "Smith", None), ("Jr", "Jmw", "Rose", None), ("Jr.", "Al", "Smith", None), ("Jr", "Yi", "Hsieh", None)],
)
def test_move_leading_suffix_guards(first: str, middle: str, last: str, suffix: str | None) -> None:
    expected = ("J.", "M. W.", "Rose Jr") if middle == "Jmw" else None
    assert move_leading_suffix(first, middle, last, suffix) == expected


def test_leading_jr_peer_rule_takes_precedence(predictor: Predictor) -> None:
    source = SourceAuthorFields(first_name="Jr.", middle_names="John B.", last_name="Cobb")
    peer = SourceAuthorFields(first_name="John", middle_names="B", last_name="Cobb")
    with_peer = predictor.predict_batch([Instance(pp_authors=[source, peer])])[0].authors[0]
    alone = predictor.predict_batch([Instance(pp_authors=[source])])[0].authors[0]
    assert with_peer.resolution_reason is ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT
    assert alone.resolution_reason is not ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT
    assert (with_peer.first_name, with_peer.suffix) == (alone.first_name, alone.suffix) == ("John", "Jr.")


@pytest.mark.parametrize("token", ["PStat", "FRCSSN", "ARRT", "DMSci", "FJSIM", "DVM", "Dvm", "MMSc", "BCPS"])
def test_added_credential_words(token: str) -> None:
    assert is_credential_token(token)


@pytest.mark.parametrize("token", ["Faan", "FAAN", "Faha", "MSN", "MSW", "Hons", "Fiss", "Fache", "D.V.M."])
def test_name_or_initials_words_are_not_credentials(token: str) -> None:
    assert not is_credential_token(token)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("BCPS", "Élisabeth Martin", "PhD", None), ("Élisabeth", "", "Martin", None)),
        (("Keith", "PStat", "Lohse", None), ("Keith", "", "Lohse", None)),
        (("Margaret", "R. DVM", "Slater", None), ("Margaret", "R.", "Slater", None)),
    ],
)
def test_added_credential_words_are_dropped(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


@pytest.mark.parametrize(
    "source",
    [
        ("Faan", "J.", "Oelofse", None),
        ("Faha", None, "Yousaf", None),
        ("Pavel", None, "Hons", None),
        ("Andrew", None, "Fiss", None),
    ],
)
def test_name_words_like_credentials_are_kept(predictor: Predictor, source: tuple) -> None:
    first, _, last, _ = source
    resolved = _resolve(predictor, source)
    assert (resolved[0], resolved[2]) == (first, last)
