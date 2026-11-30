"""Inputs where a cheap pre-check must agree with the rule it guards."""

import pytest

from sinonym.services.east_asian_name_order import _normalized_surface
from sinonym.services.non_person import REVIEWED_ORGANIZATION_TOKENS, reviewed_non_person_text_pattern
from sinonym.services.source_repairs import swap_initials_surname
from sinonym.timo._resolution import _source_component_key
from sinonym.timo.interface import Instance, Predictor, SourceAuthorFields


def _resolve(predictor: Predictor, fields: tuple) -> tuple:
    source = SourceAuthorFields(first_name=fields[0], middle_names=fields[1], last_name=fields[2])
    author = predictor.predict_batch([Instance(pp_authors=[source])])[0].authors[0]
    return author.first_name, author.middle_names, author.last_name, author.resolution_reason.value


@pytest.mark.parametrize("space", [" ", " ", "\t", " ", "　"])  # noqa: RUF001
@pytest.mark.parametrize(
    ("first", "surname_words", "expected"),
    [
        ("M.A.", ("Arce", "Marañón"), ("M.", "A.", "Arce Marañón")),
        ("E.F.", ("Hoek-Van", "den", "Hil"), ("E.", "F.", "Hoek-Van den Hil")),
    ],
)
def test_leading_initials_before_surname_joined_by_any_whitespace(
    predictor: Predictor,
    space: str,
    first: str,
    surname_words: tuple,
    expected: tuple,
) -> None:
    resolved = _resolve(predictor, (first, None, space.join(surname_words)))
    assert resolved == (*expected, "reviewed_source_pattern_assignment")


@pytest.mark.parametrize("space", [" ", " ", "\t"])  # noqa: RUF001
def test_repeated_full_name_in_surname_joined_by_any_whitespace(predictor: Predictor, space: str) -> None:
    sources = [
        SourceAuthorFields(first_name=first, middle_names=last, last_name=f"{first}{space}{last}")
        for first, last in (("Maren", "Olsen"), ("Peter", "Hansen"))
    ]
    authors = predictor.predict_batch([Instance(pp_authors=sources)])[0].authors
    assert [(a.first_name, a.middle_names, a.last_name) for a in authors] == [("Maren", "", "Olsen"), ("Peter", "", "Hansen")]
    assert {a.resolution_reason.value for a in authors} == {"reviewed_source_pattern_assignment"}


@pytest.mark.parametrize("space", ["\x0b", "\x0c", "\x1c", "\x1f", "\t", "\n", "\r", "  "])
def test_ascii_whitespace_is_collapsed_in_source_keys_and_surfaces(space: str) -> None:
    source = SourceAuthorFields(first_name=f"{space}Mary", middle_names=f"Ann{space}Lee", last_name=f"Smith{space}")
    assert _source_component_key(source) == ("mary", "ann lee", "smith")
    assert _normalized_surface(f"{space}Mary{space}Smith{space}") == "Mary Smith"


@pytest.mark.parametrize(
    ("first", "expected"),
    [("Array J.", ("J.", "")), ("Array A. B.", ("A.", "B.")), ("Array John", ("John", ""))],
)
def test_leading_array_artifact_is_dropped_from_the_given_field(predictor: Predictor, first: str, expected: tuple) -> None:
    assert _resolve(predictor, (first, None, "Smith"))[:3] == (*expected, "Smith")


@pytest.mark.parametrize("space", [" ", "\t", " "])  # noqa: RUF001
def test_initials_in_the_surname_field_separated_by_any_whitespace(space: str) -> None:
    initials = space.join("ABC")
    assert swap_initials_surname("Kumar", None, initials) == (initials, None, "Kumar")


@pytest.mark.parametrize(
    "surface",
    ["Health-services Unit", "Health-SERVICES Unit", "Health-servıces Unit", "Health-SERVİCES Unit"],  # noqa: RUF001
)
def test_hyphenated_services_is_matched_as_the_regex_reads_it(surface: str) -> None:
    assert reviewed_non_person_text_pattern(surface) == "hyphenated_services"


@pytest.mark.parametrize("token", sorted(REVIEWED_ORGANIZATION_TOKENS))
def test_every_reviewed_organization_token_is_matched(token: str) -> None:
    assert reviewed_non_person_text_pattern(f"{token.title()} Sleman") == "organization_token"
