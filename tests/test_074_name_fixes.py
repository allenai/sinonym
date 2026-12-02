"""0.7.4: a leading Jr before a rotated given name goes to the suffix field; more credential words."""

import pytest

from sinonym.services.source_repairs import is_credential_token
from sinonym.timo.interface import Instance, Predictor, SourceAuthorFields

LEADING_JR_CASES = [
    (("Jr.", "James A.", "Schultz", None), ("James", "A.", "Schultz", "Jr.")),
    (("Jr", "M.", "Finger", None), ("M.", "", "Finger", "Jr")),
    (("Jr", "Floyd L.", "Wormley", None), ("Floyd", "L.", "Wormley", "Jr")),
    (("Jr", ". William H.", "Warren", None), ("William", "H.", "Warren", "Jr")),
    (("Jr.", "Henry E.", "Kyburg", None), ("Henry", "E.", "Kyburg", "Jr.")),
    (("Jr", "Jh", "Abel", None), ("J.", "H.", "Abel", "Jr")),
    (("Jr", "Jf", "Rose", None), ("J.", "F.", "Rose", "Jr")),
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
    assert _resolve(predictor, source)[0] == first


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
