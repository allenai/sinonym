"""0.7.4: a leading Jr before a rotated given name goes to the suffix field; more credential words."""

import gzip

import pytest

from sinonym.coretypes.routing_resolution import ResolutionReason
from sinonym.resources import read_bytes
from sinonym.services.source_repairs import (
    _LATE_CREDENTIAL_WORDS,
    _LATE_SPELLED_CREDENTIAL_WORDS,
    CREDENTIAL_WORDS,
    SPELLED_CREDENTIAL_WORDS,
    is_credential_token,
    move_first_field_suffix,
    move_leading_suffix,
)
from sinonym.services.token_order_prior import token_role
from sinonym.timo.interface import Instance, Predictor, SourceAuthorFields

LEADING_JR_CASES = [
    (("Jr.", "James A.", "Schultz", None), ("James", "A.", "Schultz", "Jr.")),
    (("Jr", "M.", "Finger", None), ("M.", "", "Finger", "Jr")),
    (("Jr", "J.", "Abel", None), ("J.", "", "Abel", "Jr")),
    (("Jr.", "James A.", "Schultz", "."), ("James", "A.", "Schultz", "Jr.")),
    (("Jr.", "James A.", "Schultz", " "), ("James", "A.", "Schultz", "Jr.")),
    (("Jr", "Mary Ann", "Smith", None), ("Mary", "Ann", "Smith", "Jr")),
    (("Jr.", "Charles E. Von", "Nostitz", None), ("Charles", "E.", "Von Nostitz", "Jr.")),
    (("Jr.", "R. Del", "Valle", None), ("R.", "", "Del Valle", "Jr.")),
    (("Jr", "William", "Hunt", None), ("William", "", "Hunt", "Jr")),
    (("Jr", "Willie", "Mays", None), ("Willie", "", "Mays", "Jr")),
    (("Jr.", "Jean-Paul", "Martin", None), ("Jean-Paul", "", "Martin", "Jr.")),
    (("Jr.", "Henry E.", "Kyburg", None), ("Henry", "E.", "Kyburg", "Jr.")),
    (("Jr.", "Thomas R.", "Wheaton", None), ("Thomas", "R.", "Wheaton", "Jr.")),
    (("Jr.", "George", "McGhee", None), ("George", "", "McGhee", "Jr.")),
    (("Jr", "Floyd", "Smith", None), ("Floyd", "", "Smith", "Jr")),
    (("Jr.", "John Thomas", "Smith", None), ("John", "Thomas", "Smith", "Jr.")),
    (("Jr.", "Vicente B.", "Valdepenas", None), ("Vicente", "B.", "Valdepenas", "Jr.")),
]
# Sources 0.7.4 must resolve exactly as 0.7.3 did (full output pinned from 0.7.3): leading Jr before a middle field that
# is not a given name (Taiwanese syllables, groups, titles, credentials, abbreviations), titles in the first field,
# all-caps short credential words that can be initials, and given fields made only of credentials.
CONTROLS_AS_073 = [
    (("Jr", None, "Eduardo Mortani Barbosa", None), ("Jr", "", "Eduardo Mortani Barbosa", None)),
    (("Jr", None, "Massyn", None), ("Jr", "", "Massyn", None)),
    (("JR", None, "Puddefoot", None), ("JR", "", "Puddefoot", None)),
    (("JR", "Henry", "Puddefoot", None), ("JR", "Henry", "Puddefoot", None)),
    (("Junior", "Cesar", "Avanzi", None), ("Junior", "Cesar", "Avanzi", None)),
    (("Junior", None, "Borella", None), ("Junior", "", "Borella", None)),
    (("Sr.", "Mary", "Smith", None), ("Sr.", "Mary", "Smith", None)),
    (("Jr", "Yu", "Lin", None), ("Jr", "Yu", "Lin", None)),
    (("Jr", "Ming", "Miao", None), ("Jr", "Ming", "Miao", None)),
    (("Jr", "ARISE", "Consortium", None), ("Jr", "ARISE", "Consortium", None)),
    (("Jr", "William H.", "Warren", "III"), ("Jr", "William H.", "Warren", "III")),
    (("Jr", "Yi", "Hsieh", None), ("Jr", "Yi", "Hsieh", None)),
    (("Jr", "Chun Hsien", "Tseng", None), ("Jr", "Chun Hsien", "Tseng", None)),
    (("Jr", "Yu", "Tsai", None), ("Jr", "Yu", "Tsai", None)),
    (("Jr", "Li", "Tsai", None), ("Jr", "Li", "Tsai", None)),
    (("Jr", "Hu", "Tsai", None), ("Jr", "Hu", "Tsai", None)),
    (("Jr", "Wu", "Tsai", None), ("Jr", "Wu", "Tsai", None)),
    (("Jr", "Ming-Hsien", "Lin", None), ("Jr", "Ming-Hsien", "Lin", None)),
    (("Jr", "Wei", "Yeh", None), ("Jr", "Wei", "Yeh", None)),
    (("Jr", "Hong", "Hsiung", None), ("Jr", "Hong", "Hsiung", None)),
    (("Jr", "Robert", "Kuo", None), ("Jr", "Robert", "Kuo", None)),
    (("Jr.", "Al", "Smith", None), ("Jr.", "", "Al Smith", None)),
    (("Jr", "El", "Smith", None), ("Jr", "", "El Smith", None)),
    (("Jr", "Om", "Smith", None), ("Jr", "Om", "Smith", None)),
    (("Jr", "Abd", "Smith", None), ("Jr", "Abd", "Smith", None)),
    (("Jr", "An", "Smith", None), ("Jr", "An", "Smith", None)),
    (("Jr.", "MD", "Smith", None), ("Jr.", "MD", "Smith", None)),
    (("Jr.", "Dr.", "Smith", None), ("Jr.", "Dr.", "Smith", None)),
    (("Jr.", "Dr. PhD", "Smith", None), ("Jr.", "Dr. Phd", "Smith", None)),
    (("Jr", "de", "Souza", None), ("Jr", "", "de Souza", None)),
    (("Jr", "Da", "Silva", None), ("Jr", "", "Da Silva", None)),
    (("Jr", "dos", "Santos", None), ("Jr", "", "dos Santos", None)),
    (("Jr.", "Edward W. Henrietta", "Mallow", None), ("Jr.", "Edward W. Henrietta", "Mallow", None)),
    (("Jr.", "J. H. Mason", "Knox", None), ("Jr.", "J. H.", "Mason Knox", None)),
    (("Jr.", "Ph.D", "Douglas Goldsmith", None), ("Jr.", "", "Douglas Goldsmith", None)),
    (("Jr", "Taro", "Sato", None), ("Jr", "Taro", "Sato", None)),
    (("Jr", "Jiun", "Chern", None), ("Jr", "Jiun", "Chern", None)),
    (("Jr", "Chyi", "Twu", None), ("Jr", "Chyi", "Twu", None)),
    (("Jr", "Yuh", "Chiou", None), ("Jr", "Yuh", "Chiou", None)),
    (("Jr", "Shiun", "Luh", None), ("Jr", "Shiun", "Luh", None)),
    (("Jr", "Huei", "Lin", None), ("Jr", "Huei", "Lin", None)),
    (("Jr", "Tze", "Chern", None), ("Jr", "Tze", "Chern", None)),
    (("Jr.", "Aihara", "Tomoyasu", None), ("Jr.", "Aihara", "Tomoyasu", None)),
    (("Jr", "Research", "Group", None), ("Jr", "Research", "Group", None)),
    (("Jr", "Study", "Investigators", None), ("Jr", "Study", "Investigators", None)),
    (("Jr", "Sgt", "Pepper", None), ("Jr", "Sgt", "Pepper", None)),
    (("Jr", "Lt John", "Smith", None), ("Jr", "Lt John", "Smith", None)),
    (("Jr", "Fr John", "Smith", None), ("Jr", "Fr John", "Smith", None)),
    (("Jr", "St John", "Smith", None), ("Jr", "", "St John Smith", None)),
    (("Jr", "Sister Mary", "Smith", None), ("Jr", "Sister Mary", "Smith", None)),
    (("Sgt", None, "Pepper", None), ("Sgt", "", "Pepper", None)),
    (("Lt", "John", "Smith", None), ("Lt", "John", "Smith", None)),
    (("Fr", "John", "Smith", None), ("Fr", "John", "Smith", None)),
    (("St", "John", "Smith", None), ("St", "John", "Smith", None)),
    (("Sister", "Mary", "Smith", None), ("Sister", "Mary", "Smith", None)),
    (("Jr", "Chs", "Smith", None), ("Jr", "Chs", "Smith", None)),
    (("Chs W.", None, "Eliot", None), ("Chs", "W.", "Eliot", None)),
    (("Jr", "Sch", "Smith", None), ("Jr", "Sch", "Smith", None)),
    (("Jr", "Thr", "Smith", None), ("Jr", "Thr", "Smith", None)),
    (("Jr", "Thd", "Smith", None), ("Jr", "Thd", "Smith", None)),
    (("Jr", "Jmw", "Rose", None), ("Jr", "Jmw", "Rose", None)),
    (("Jr", ". William H.", "Warren", None), ("Jr", "William H.", "Warren", None)),
    (("Jr.", "Business", "Librarians", None), ("Jr.", "Business", "Librarians", None)),
    (("Jr", "Teaching", "Staff", None), ("Jr", "Teaching", "Staff", None)),
    (("Jr", "Thomas", "Lin", None), ("Jr", "Thomas", "Lin", None)),
    (("Jr", "Leon Thomas", "Hsieh", None), ("Jr", "Leon Thomas", "Hsieh", None)),
    (("Jr", "Wm.", "Banks", None), ("Jr", "Wm.", "Banks", None)),
    (("Frcsc", "Facog", "Fsogc", None), ("Facog", "", "Fsogc", None)),
    (("MMSc", "FRCSC", "Munir Boodhwani MD", None), ("MMSc", "", "Munir Boodhwani", None)),
    (("John", "RPN", "Smith", None), ("John", "R. P. N.", "Smith", None)),
    (("A.", "DVM", "Prasad", None), ("A.", "Dvm", "Prasad", None)),
    (("John", "ARRT", "Smith", None), ("John", "Arrt", "Smith", None)),
    (("John", "BCPS", "Smith", None), ("John", "Bcps", "Smith", None)),
    (("John", "MMSC", "Smith", None), ("John", "Mmsc", "Smith", None)),
    (("John", "PSTAT", "Smith", None), ("John", "Pstat", "Smith", None)),
    (("John", "DMSCI", "Smith", None), ("John", "Dmsci", "Smith", None)),
    (("BCPS", "Élisabeth Martin", "PhD", None), ("Bcps", "Élisabeth", "Martin", None)),
    (("Margaret", "R. DVM", "Slater", None), ("Margaret", "R.", "Dvm Slater", None)),
    (("Kenneth", "E. DVM PhD", "Nusbaum", None), ("Kenneth", "E. Dvm Phd", "Nusbaum", None)),
    (("Jane", "Dvm", "Doe", None), ("Jane", "Dvm", "Doe", None)),
    (("Jane", "Arrt", "Doe", None), ("Jane", "Arrt", "Doe", None)),
    (("Jane", "Bcps", "Doe", None), ("Jane", "Bcps", "Doe", None)),
    (("John", "Rpn", "Smith", None), ("John", "Rpn", "Smith", None)),
    (("Jane", "D.V.M.", "Doe", None), ("Jane", "D. V. M.", "Doe", None)),
    (("Jr", "Ruey", "Chern", None), ("Jr", "Ruey", "Chern", None)),
    (("Jr", "Shyh", "Twu", None), ("Jr", "Shyh", "Twu", None)),
    (("Jr", "Woei", "Liou", None), ("Jr", "Woei", "Liou", None)),
    (("Jr", "Tzyy", "Shyu", None), ("Jr", "Tzyy", "Shyu", None)),
    (("Jr", "Pyng", "Perng", None), ("Jr", "Pyng", "Perng", None)),
    (("Jr", "Kae", "Jwo", None), ("Jr", "Kae", "Jwo", None)),
    (("Jr", "Shyh-Jen", "Smith", None), ("Jr", "Shyh-Jen", "Smith", None)),
    (("Jr", "Jae", "Smith", None), ("Jr", "Jae", "Smith", None)),
    (("Jr", "Joon", "Smith", None), ("Jr", "Joon", "Smith", None)),
    (("Jr", "Kyung", "Smith", None), ("Jr", "Kyung", "Smith", None)),
    (("Jr", "Eun", "Smith", None), ("Jr", "Eun", "Smith", None)),
    (("Jr", "Tae", "Smith", None), ("Jr", "Tae", "Smith", None)),
    (("Jr", "Jae Hoon", "Park", None), ("Jr", "Jae Hoon", "Park", None)),
    (("Jr", "Juan", "Cruz", None), ("Jr", "Juan", "Cruz", None)),
    (("Jr", "W-L", "Smith", None), ("Jr", "W.-L.", "Smith", None)),
]


def _resolve_all(predictor: Predictor, authors: list[tuple]) -> tuple:
    sources = [SourceAuthorFields(first_name=f, middle_names=m, last_name=last, suffix=s) for f, m, last, s in authors]
    author = predictor.predict_batch([Instance(pp_authors=sources)])[0].authors[0]
    return author.first_name, author.middle_names, author.last_name, author.suffix


def _resolve(predictor: Predictor, fields: tuple) -> tuple:
    return _resolve_all(predictor, [fields])


@pytest.mark.parametrize(("source", "expected"), LEADING_JR_CASES)
def test_leading_jr_before_rotated_given_name_moves_to_suffix(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


@pytest.mark.parametrize(("source", "expected"), CONTROLS_AS_073)
def test_controls_resolve_as_073(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


@pytest.mark.parametrize(
    ("first", "middle", "last"),
    [
        ("Jr", "Jiun", "Chern"),
        ("Jr", "Chyi", "Twu"),
        ("Jr", "Yuh", "Chiou"),
        ("Jr", "Shiun", "Luh"),
        ("Jr", "Tze", "Chern"),
        ("Jr", "Ruey", "Chern"),
        ("Jr", "Shyh", "Twu"),
        ("Jr", "Woei", "Liou"),
        ("Jr", "Tzyy", "Shyu"),
        ("Jr", "Pyng", "Perng"),
        ("Jr", "Kae", "Jwo"),
        ("Jr", "Jae", "Smith"),
        ("Jr", "W-L", "Smith"),
        ("Jr", "Research", "Group"),
        ("Jr", "Study", "Investigators"),
        ("Jr", "Sgt", "Pepper"),
        ("Jr", "Lt John", "Smith"),
        ("Jr", "Sister Mary", "Smith"),
        ("Jr", "Chs", "Smith"),
        ("Jr", "Sch", "Smith"),
        ("Jr", "Thr", "Smith"),
        ("Jr", "Thd", "Smith"),
        ("Jr", "Jmw", "Rose"),
        ("Jr", "Abd", "Smith"),
        ("Jr.", "Al", "Smith"),
        ("Jr", "Yi", "Hsieh"),
        ("Jr", "Huei", "Lin"),
        ("Jr.", "Business", "Librarians"),
        ("Jr", ". William H.", "Warren"),
    ],
)
def test_move_leading_suffix_needs_a_western_given_name(first: str, middle: str, last: str) -> None:
    assert move_leading_suffix(first, middle, last, None) is None


def test_leading_jr_peer_rule_takes_precedence(predictor: Predictor) -> None:
    source = SourceAuthorFields(first_name="Jr.", middle_names="John B.", last_name="Cobb")
    peer = SourceAuthorFields(first_name="John", middle_names="B", last_name="Cobb")
    with_peer = predictor.predict_batch([Instance(pp_authors=[source, peer])])[0].authors[0]
    alone = predictor.predict_batch([Instance(pp_authors=[source])])[0].authors[0]
    assert with_peer.resolution_reason is ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT
    assert alone.resolution_reason is not ResolutionReason.REVIEWED_SOURCE_PATTERN_ASSIGNMENT
    assert (with_peer.first_name, with_peer.suffix) == (alone.first_name, alone.suffix) == ("John", "Jr.")


FOCAL = ("Jr.", "James A.", "Schultz", None)
AS_073 = ("Jr.", "James A.", "Schultz", None)


@pytest.mark.parametrize(
    ("peers", "expected"),
    [
        # two exact peers: the peer rule abstains, and so does the move (0.7.3 output)
        ([("James", "A.", "Schultz", None), ("James", "A.", "Schultz", None)], AS_073),
        # an initials-only peer with the same surname: left as written (0.7.3 output)
        ([("J.", None, "Schultz", None)], AS_073),
        ([("J. A.", None, "Schultz", None)], AS_073),
        # peers that only match after their own repair (credential in surname or given field): the raw-field guard and
        # the repaired-field peer rule agree, as 0.7.3
        ([("James", "A.", "Schultz MD", None)], AS_073),
        ([("James MD", "A.", "Schultz", None)], AS_073),
        # a peer whose surname is in the given field (swapped back by its own repair): left as written (0.7.3 output)
        ([("Schultz", None, "J", None)], AS_073),
        ([("Schultz", None, "K", None)], AS_073),
        # an unrelated coauthor does not stop the move
        ([("Mary", None, "Jones", None)], ("James", "A.", "Schultz", "Jr.")),
    ],
)
def test_leading_jr_with_other_authors(predictor: Predictor, peers: list[tuple], expected: tuple) -> None:
    assert _resolve_all(predictor, [FOCAL, *peers]) == expected


@pytest.mark.parametrize("token", ["PStat", "FRCSSN", "DMSci", "FJSIM", "MMSc", "BSOptom", "Facog"])
def test_added_credential_words(token: str) -> None:
    assert is_credential_token(token)


@pytest.mark.parametrize(
    "token",
    [
        "Faan",
        "FAAN",
        "Faha",
        "MSN",
        "MSW",
        "Hons",
        "Fiss",
        "Fache",
        "D.V.M.",
        "DVM",
        "Dvm",
        "RPN",
        "Rpn",
        "ARRT",
        "Arrt",
        "BCPS",
        "Bcps",
        "MMSC",
        "PSTAT",
    ],
)
def test_name_or_initials_words_are_not_credentials(token: str) -> None:
    assert not is_credential_token(token)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Keith", "PStat", "Lohse", None), ("Keith", "", "Lohse", None)),
        (("MMSc", "John L.", "Melvin", None), ("John", "L.", "Melvin", None)),
        (("Jane", "FRCSSN", "Doe", None), ("Jane", "", "Doe", None)),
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


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Robert E., Jr.", None, "Benner", None), ("Robert", "E.", "Benner", "Jr.")),
        (("Robert E., Jr", None, "Benner", None), ("Robert", "E.", "Benner", "Jr")),
        (("Robert, Jr.", None, "Benner", None), ("Robert", "", "Benner", "Jr.")),
        (("Joseph L., IV", None, "Whiting", None), ("Joseph", "L.", "Whiting", "IV")),
        (("Robert E., Jr.", None, "Benner", "."), ("Robert", "E.", "Benner", "Jr.")),
        (("Robert E., Jr.", None, "Benner", "MD"), ("Robert", "E.", "Benner", "Jr.")),
        (("Robert E., Jr.", None, "Benner", " "), ("Robert", "E.", "Benner", "Jr.")),
        (("Robert", "E. Jr.", "Benner", "."), ("Robert", "E.", "Benner", "Jr.")),
    ],
)
def test_comma_suffix_closing_the_first_field_moves_to_suffix(
    predictor: Predictor,
    source: tuple,
    expected: tuple,
) -> None:
    assert _resolve(predictor, source) == expected


# 0.7.3 output: no comma (credential and Jr), Sr (also Sister), capital JR, a given name in the surname field, a
# middle field present, a surname, credential, suffix or East Asian word before the comma, a word after an initial.
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("MA Jr", None, "Gimbrone", None), ("Jr", "", "Gimbrone", None)),
        (("Nelson, Jr.", None, "Ralph", None), ("Jr.", "Ralph", "Nelson", None)),
        (("Smith, Jr.", None, "John", None), ("Jr.", "John", "Smith", None)),
        (("Ivanov, IV", None, "Petar", None), ("IV", "Petar", "Ivanov", None)),
        (("Lee, IV", None, "Smith", None), ("IV", "Smith", "Lee", None)),
        (("Smith, John, Jr.", None, "Xavier", None), ("Smith, John, Jr.", "", "Xavier", None)),
        (("MD, Jr.", None, "Smith", None), ("Jr.", "Smith", "Md", None)),
        (("Jr., III", None, "Smith", None), ("Jr., III", "", "Smith", None)),
        (("Jr, Jr.", None, "Smith", None), ("Jr, Jr.", "", "Smith", None)),
        (("Yu, Jr.", None, "Lin", None), ("Jr.", "Lin", "Yu", None)),
        (("Walker S. Carlos, II", None, "Poston", None), ("II", "Poston", "Walker S. Carlos", None)),
        (("Wythe L., IV", None, "Whiting", None), ("IV", "Whiting", "Wythe L.", None)),
        (("Robert E. Jr.", None, "Benner", None), ("Robert", "E.", "Jr. Benner", None)),
        (("Robert E., Sr.", None, "Benner", None), ("Sr.", "Benner", "Robert E.", None)),
        (("Edward K., JR", None, "Smith", None), ("JR", "Smith", "Edward K.", None)),
        (("Nelson, Jr.", None, "Ralph M.", None), ("Jr.", "Ralph M.", "Nelson", None)),
    ],
)
def test_comma_suffix_controls_resolve_as_073(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


def test_move_first_field_suffix_fields() -> None:
    assert move_first_field_suffix("Robert E., Jr.", None, "Benner", None) == ("Robert E.", None, "Benner Jr.")
    assert move_first_field_suffix("Robert E., Jr.", "A.", "Benner", None) is None
    assert move_first_field_suffix("Robert E., Jr.", None, "Benner", "III") is None


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Jr.", None, "A. W. Castleman", None), ("A.", "W.", "Castleman", "Jr.")),
        (("Jr.", None, "William F. Buckley", None), ("William", "F.", "Buckley", "Jr.")),
        (("Jr", None, "Robert E. Smith", None), ("Robert", "E.", "Smith", "Jr")),
        (("Jr", None, "Thomas Smith", None), ("Thomas", "", "Smith", "Jr")),
        (("Jr.", "Philip", "Lord", None), ("Philip", "", "Lord", "Jr.")),
        (("Jr", None, "Philip Lord", None), ("Philip", "", "Lord", "Jr")),
    ],
)
def test_leading_jr_before_full_name_in_surname_field_moves_to_suffix(
    predictor: Predictor,
    source: tuple,
    expected: tuple,
) -> None:
    assert _resolve(predictor, source) == expected


def test_moved_leading_jr_is_undone_on_passthrough(predictor: Predictor) -> None:
    assert move_leading_suffix("Jr", None, "Thomas Editorial", None) == ("Thomas", None, "Editorial Jr")
    author = predictor.predict_batch([Instance(pp_authors=[SourceAuthorFields(first_name="Jr", last_name="Thomas Editorial")])])
    resolved = author[0].authors[0]
    assert resolved.resolution_reason is ResolutionReason.NON_PERSON_SOURCE_PASSTHROUGH
    assert (resolved.first_name, resolved.middle_names, resolved.last_name, resolved.suffix) == (
        "Jr",
        "",
        "Thomas Editorial",
        None,
    )


def test_leading_jr_after_another_author_moves(predictor: Predictor) -> None:
    # The Jr is read as this author's own: in the corpus such rows mostly omit the Jr elsewhere rather than give it to
    # the author before.
    sources = [
        SourceAuthorFields(first_name="John", middle_names="A.", last_name="Doe"),
        SourceAuthorFields(first_name="Jr", last_name="Thomas Smith"),
    ]
    first, second = predictor.predict_batch([Instance(pp_authors=sources)])[0].authors
    assert (first.first_name, first.middle_names, first.last_name, first.suffix) == ("John", "A.", "Doe", None)
    assert (second.first_name, second.middle_names, second.last_name, second.suffix) == ("Thomas", "", "Smith", "Jr")


# 0.7.3 output: no given name, a word that is not a given name (Mortani, Grant after an initial), an East Asian
# surname or given name, a group, a title, capitals.
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Jr", None, "Angus S. King", None), ("Jr", "Angus S.", "King", None)),
        (("Jr", None, "Robert Lin", None), ("Jr", "", "Robert Lin", None)),
        (("Jr", None, "Wei Tsai", None), ("Jr", "", "Wei Tsai", None)),
        (("Jr", None, "Jiun Chern", None), ("Jr", "", "Jiun Chern", None)),
        (("Jr", None, "Juan Cruz", None), ("Jr", "", "Juan Cruz", None)),
        (("Jr", None, "J. Grant Swank", None), ("Jr", "J.", "Grant Swank", None)),
        (("Jr", None, "John Van Dyke", None), ("Jr", "", "John Van Dyke", None)),
        (("Jr", None, "John Group", None), ("Jr", "", "John Group", None)),
        (("Jr", "John", "Group", None), ("Jr", "John", "Group", None)),
        (("Jr", None, "Research Group", None), ("Jr", "", "Research Group", None)),
        (("Jr", None, "Japan L. G. Valerio", None), ("Jr", "Japan L. G.", "Valerio", None)),
        (("Jr", None, "Berryhill HL", None), ("Jr", "", "Berryhill Hl", None)),
        (("Jr", None, "ROBERT E. SMITH", None), ("Jr", "Robert E.", "Smith", None)),
        (("Jr", None, "Dr. John Smith", None), ("Jr", "", "Dr. John Smith", None)),
        (("Jr", None, "Al Smith", None), ("Jr", "", "Al Smith", None)),
        (("Jr", None, "William B", None), ("Jr", "", "William B", None)),
        (("Jr", "Jr", "Paul", None), ("Jr", "", "Paul", "Jr")),
        (("Jr", "Jr", "Clayton", None), ("Jr", "", "Clayton", "Jr")),
        (("Jr", None, "Thomas Hospital", None), ("Jr", "", "Thomas Hospital", None)),
        (("Jr", None, "Douglas College", None), ("Jr", "", "Douglas College", None)),
        (("Jr", None, "Austin Health", None), ("Jr", "", "Austin Health", None)),
        (("Jr", None, "Clayton State", None), ("Jr", "", "Clayton State", None)),
        (("Jr", "Austin", "Health", None), ("Jr", "Austin", "Health", None)),
        (("Jr", None, "Thomas Times", None), ("Jr", "", "Thomas Times", None)),
        (("Jr", None, "Thomas Sentinel", None), ("Jr", "", "Thomas Sentinel", None)),
        (("Jr", None, "Robert E. Herald", None), ("Jr", "Robert E.", "Herald", None)),
        (("Jr", None, "Thomas Quarterly", None), ("Jr", "", "Thomas Quarterly", None)),
        (("Robert E., Jr.", None, "Research Group", None), ("Jr.", "Research Group", "Robert E.", None)),
    ],
)
def test_leading_jr_full_name_controls_resolve_as_073(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Jr.", "Lowell L.", "Wood", None), ("Lowell", "L.", "Wood", "Jr.")),
        (("Jr", "Amil J.", "Gerlock", None), ("Amil", "J.", "Gerlock", "Jr")),
        (("Jr.", "Milton A.", "Surles", None), ("Milton", "A.", "Surles", "Jr.")),
        (("Jr", "Douglas", "Smith", None), ("Douglas", "", "Smith", "Jr")),
        (("Jr", "Howard A.", "Smith", None), ("Howard", "A.", "Smith", "Jr")),
        (("Jr.", "Howard", "Smith", None), ("Howard", "", "Smith", "Jr.")),
        (("Jr.", "Lewis F.", "Powell", None), ("Lewis", "F.", "Powell", "Jr.")),
        (("Jr.", "Gordon", "Smith", None), ("Gordon", "", "Smith", "Jr.")),
        (("Jr", "Martin", "Smith", None), ("Martin", "", "Smith", "Jr")),
        (("Jr", "Mateo", "Smith", None), ("Mateo", "", "Smith", "Jr")),
        (("Jr", "Earl", "Smith", None), ("Earl", "", "Smith", "Jr")),
        (("Jr", "Will", "Smith", None), ("Will", "", "Smith", "Jr")),
        (("Jr", "Anna", "Smith", None), ("Anna", "", "Smith", "Jr")),
        (("Jr", "Austin", "Smith", None), ("Austin", "", "Smith", "Jr")),
    ],
)
def test_leading_jr_before_registry_given_name_moves_to_suffix(
    predictor: Predictor,
    source: tuple,
    expected: tuple,
) -> None:
    assert _resolve(predictor, source) == expected


# 0.7.3 output: titles, Junior, an East Asian surname, a given word after an initial, a given name the registry lists
# fewer than 100 times (Lyman).
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Jr", "Prince", "Smith", None), ("Jr", "Prince", "Smith", None)),
        (("Jr", "Junior", "Smith", None), ("Jr", "Junior", "Smith", None)),
        (("Jr", "Scott", "Lin", None), ("Jr", "Scott", "Lin", None)),
        (("Jr.", "J. Douglas", "Smith", None), ("Jr.", "J.", "Douglas Smith", None)),
        (("Lyman, Jr.", None, "Spitzer", None), ("Jr.", "Spitzer", "Lyman", None)),
        (("Jr", "Lyman", "Smith", None), ("Jr", "Lyman", "Smith", None)),
    ],
)
def test_leading_jr_registry_controls_resolve_as_073(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


# 0.7.3 output: the comma move and the full name in the surname field read only the common given names (the registry
# list also holds surnames: Howard, Lewis, Gordon); in the middle field the list counts only where 0.7.3 keeps the words
# as given names (``Smith Jones`` and ``Morgan Smith`` are read as surnames); words left out of the list.
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Johnson, Jr.", None, "Howard", None), ("Jr.", "Howard", "Johnson", None)),
        (("Smith, Jr.", None, "Gordon", None), ("Jr.", "Gordon", "Smith", None)),
        (("Williams, Jr.", None, "Lewis", None), ("Jr.", "", "Lewis Williams", None)),
        (("Davis, Jr.", None, "Martin", None), ("Jr.", "Martin", "Davis", None)),
        (("Jones, Jr.", None, "Douglas", None), ("Jr.", "Douglas", "Jones", None)),
        (("Miller, III", None, "Scott", None), ("III", "Scott", "Miller", None)),
        (("Garcia, Jr.", None, "Mateo", None), ("Jr.", "Mateo", "Garcia", None)),
        (("Johnson, III", None, "Earl", None), ("III", "Earl", "Johnson", None)),
        (("Clark, Jr.", None, "Lyman", None), ("Jr.", "Lyman", "Clark", None)),
        (("Rodriguez, Jr.", None, "Esteban", None), ("Jr.", "Esteban", "Rodriguez", None)),
        (("Baker, Jr.", None, "Russell", None), ("Jr.", "Russell", "Baker", None)),
        (("Khan, Jr.", None, "Imran", None), ("Jr.", "Imran", "Khan", None)),
        (("Gordon, Jr.", None, "Newkirk", None), ("Jr.", "Newkirk", "Gordon", None)),
        (("Neal J., II", None, "Evans", None), ("II", "Evans", "Neal J.", None)),
        (("Jr", None, "Garcia Martinez", None), ("Jr", "", "Garcia Martinez", None)),
        (("Jr", None, "Lopez Garcia", None), ("Jr", "", "Lopez Garcia", None)),
        (("Jr", None, "Santos Silva", None), ("Jr", "", "Santos Silva", None)),
        (("Jr", None, "Kumar Singh", None), ("Jr", "", "Kumar Singh", None)),
        (("Jr", None, "Smith Johnson", None), ("Jr", "", "Smith Johnson", None)),
        (("Jr", None, "Morgan Smith", None), ("Jr", "", "Morgan Smith", None)),
        (("Jr", None, "Douglas Smith", None), ("Jr", "", "Douglas Smith", None)),
        (("Jr", "Smith", "Jones", None), ("Jr", "", "Smith Jones", None)),
        (("Jr.", "Morgan", "Smith", None), ("Jr.", "", "Morgan Smith", None)),
        (("Jr", "Dean", "Smith", None), ("Jr", "Dean", "Smith", None)),
        (("Jr", "Hwa", "Chern", None), ("Jr", "Hwa", "Chern", None)),
        (("Jr", "Jyun", "Liou", None), ("Jr", "Jyun", "Liou", None)),
        (("Jr", "China", "Daily", None), ("Jr", "China", "Daily", None)),
        (("Jr", None, "London Press", None), ("Jr", "", "London Press", None)),
        (("Jr", "India", "Limited", None), ("Jr", "India", "Limited", None)),
        (("Jr", "Paris", "Match", None), ("Jr", "Paris", "Match", None)),
        (("Jr", "Fnu", "Smith", None), ("Jr", "Fnu", "Smith", None)),
        (("Jr", "Jordan", "Times", None), ("Jr", "Jordan", "Times", None)),
        (("Jr", "Santiago", "Times", None), ("Jr", "Santiago", "Times", None)),
        (("Jr", "Orlando", "Sentinel", None), ("Jr", "Orlando", "Sentinel", None)),
        (("Jr", "Austin", "Chronicle", None), ("Jr", "Austin", "Chronicle", None)),
    ],
)
def test_registry_given_names_controls_resolve_as_073(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


def test_registry_given_names_file_holds_only_words() -> None:
    words = gzip.decompress(read_bytes("leading_jr_given_names.txt.gz")).decode("utf-8").split("\n")
    assert words[-1] == ""
    assert all(word.isalpha() and word == word.casefold() for word in words[:-1])
    assert {"howard", "lewis", "gordon", "martin", "mateo", "earl", "anna", "anita", "aiden", "angie", "ana"} <= set(words)
    assert not {"junior", "júnior", "jr", "sr", "prince", "sister", "dr", "md", "group", "van", "xiaoming", "kim"} & set(words)
    pinyin = {"yuhua", "jiahui", "xiaoming", "wenjun", "meiling", "weiming", "yating", "peishan", "hwa", "jyun"}
    places = {"china", "india", "africa", "london", "paris", "berlin", "york"}
    assert not (pinyin | places | {"akiko", "hiroshi", "fnu", "mst", "mhd", "mohd", "aaa", "ddd", "dean"}) & set(words)
    assert not {"daily", "journal", "jyoti", "jyothi", "jyotsna", "jyrki"} & set(words)
    assert not {"okx", "ghastly", "digital", "media", "lic"} & set(words)
    assert {"moh", "muh", "fco", "akm"} <= set(words)
    fake_account_surnames = {"desrosier", "earwood", "lawver", "livers", "millsaps", "redus", "sandridge", "shofner"}
    fake_account_surnames |= {"siegal", "sumler", "tusing", "stlouis"}
    assert not (fake_account_surnames | {"ascacsaca", "xoilac", "nhà", "kèo", "revista", "jurnal"}) & set(words)
    assert not [word for word in words[:-1] if token_role(word.capitalize()) == "surname"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Jr", "J", "Widimský", None), ("J.", "", "Widimský", "Jr")),
        (("Jr", "Jw", "Clark", None), ("J.", "W.", "Clark", "Jr")),
        (("Jr.", "Jw", "Putney", None), ("J.", "W.", "Putney", "Jr.")),
        (("Jr", "Jh", "Abel", None), ("J.", "H.", "Abel", "Jr")),
        (("Jr", "Jf", "Rose", None), ("J.", "F.", "Rose", "Jr")),
    ],
)
def test_leading_jr_before_lone_or_joined_initials_moves_to_suffix(
    predictor: Predictor,
    source: tuple,
    expected: tuple,
) -> None:
    assert _resolve(predictor, source) == expected


# 0.7.3 output: vowel pairs, abbreviations and digraphs, Jd, three letters, capitals, an East Asian surname, an initial in
# the surname field.
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (("Jr", "Ja", "Collins", None), ("Jr", "Ja", "Collins", None)),
        (("Jr", "Al", "Smith", None), ("Jr", "", "Al Smith", None)),
        (("Jr", "Yh", "Smith", None), ("Jr", "Yh", "Smith", None)),
        (("Jr", "Jd", "Smith", None), ("Jr", "Jd", "Smith", None)),
        (("Jr", "Sp", "Smith", None), ("Jr", "S. P.", "Smith", None)),
        (("Jr", "Wm", "Banks", None), ("Jr", "Wm", "Banks", None)),
        (("Jr", "Md", "Smith", None), ("Jr", "Md", "Smith", None)),
        (("Jr", "Ch", "Smith", None), ("Jr", "Ch", "Smith", None)),
        (("Jr", "Kh", "Smith", None), ("Jr", "Kh", "Smith", None)),
        (("Jr", "Ng", "Smith", None), ("Jr", "Ng", "Smith", None)),
        (("Jr", "Pt", "Smith", None), ("Jr", "Pt", "Smith", None)),
        (("Jr", "Chs", "Smith", None), ("Jr", "Chs", "Smith", None)),
        (("Jr", "Sch", "Smith", None), ("Jr", "Sch", "Smith", None)),
        (("Jr", "Thr", "Smith", None), ("Jr", "Thr", "Smith", None)),
        (("Jr", "Thd", "Smith", None), ("Jr", "Thd", "Smith", None)),
        (("Jr", "JW", "Clark", None), ("Jr", "J. W.", "Clark", None)),
        (("Jr", "Jh", "Lin", None), ("Jr", "J. H.", "Lin", None)),
        (("Jr", "J", "Lin", None), ("Jr", "J.", "Lin", None)),
        (("Jr", None, "J Smith", None), ("Jr", "J.", "Smith", None)),
    ],
)
def test_leading_jr_initials_controls_resolve_as_073(predictor: Predictor, source: tuple, expected: tuple) -> None:
    assert _resolve(predictor, source) == expected


def test_late_credential_words_are_listed_once() -> None:
    assert _LATE_CREDENTIAL_WORDS <= CREDENTIAL_WORDS
    assert _LATE_SPELLED_CREDENTIAL_WORDS <= SPELLED_CREDENTIAL_WORDS
    assert not _LATE_CREDENTIAL_WORDS & _LATE_SPELLED_CREDENTIAL_WORDS


@pytest.mark.parametrize("suffix", [None, "", " ", "."])
def test_middle_suffix_replaces_an_empty_or_dot_suffix_field(predictor: Predictor, suffix: str | None) -> None:
    assert _resolve(predictor, ("Joseph", "Thomas Iii", "Bradley", suffix)) == ("Joseph", "Thomas", "Bradley", "III")


def test_peer_held_leading_jr_with_a_dot_suffix_resolves_as_073(predictor: Predictor) -> None:
    authors = [("Jr.", "James A.", "Schultz", "."), ("James A.", None, "Schultz", None)]
    assert _resolve_all(predictor, authors) == ("Jr.", "James A.", "Schultz", ".")
