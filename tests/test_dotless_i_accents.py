# ruff: noqa: RUF001, RUF003
"""A dotless i beside an accent is LaTeX's accented i; a diaeresis between two vowels goes on the right one."""

import pytest

from sinonym.name_punctuation import attach_detached_diacritics


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # spacing accent before the ı
        ("Mart´ınez", "Martínez"),
        ("Lo¨ıc", "Loïc"),
        ("Benoˆıt", "Benoît"),
        ("Gr¯uz¯ıtis", "Grūzītis"),
        ("Cem˙ıl", "Cemil"),
        # accent after the ı, spacing or combining
        ("Marı´a", "María"),
        ("Martı́nez", "Martínez"),
        ("Benoı̂t", "Benoît"),
        ("Faı¨çal", "Faïçal"),
        # accent composed onto, or combined with, the letter before the ı
        ("Rodŕıguez", "Rodríguez"),
        ("Garćıa", "García"),
        ("Mart́ınez", "Martínez"),
        ("Löıc", "Loïc"),
        ("Lemâıtre", "Lemaître"),
        ("Ŕıos", "Ríos"),
        # the caron that landed on a vowel belongs to the next consonant
        ("Jǐŕı", "Jiří"),
        ("Jirˇı´", "Jiří"),
        ("Kˇr´ıˇzek", "Křížek"),
    ],
)
def test_accent_beside_dotless_i_is_an_accented_i(raw, expected):
    assert attach_detached_diacritics(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("I¸sık", "Işık"),
        ("Yıldız", "Yıldız"),
        ("Çalı¸skan", "Çalışkan"),
        ("Çı˘g", "Çığ"),
        ("Sarı¨oz", "Sarıöz"),
        ("İsmaı̇l", "İsmail"),
        ("Trı̂mbiţaş", "Trîmbiţaş"),
    ],
)
def test_turkish_and_romanian_words_keep_their_letters(raw, expected):
    assert attach_detached_diacritics(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "Hacı́salihoğlu",  # ğ: a Turkish word, the acute is not an í
        "Oǵılbaxıt",  # a second, plain ı: the first is a real ı too
        "Şanlı`",  # a trailing quote mark after a Turkish word
        "Llüısa",  # ü keeps its diaeresis
        "KayabaÓı",  # a capital inside a word is mojibake
    ],
)
def test_real_dotless_i_is_left_alone(raw):
    assert attach_detached_diacritics(raw) == raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Rapha¨el", "Raphaël"),
        ("Ga¨etan", "Gaëtan"),
        ("Veskima¨e", "Veskimäe"),
        ("Jo¨el", "Joël"),
        ("Hasco¨et", "Hascoët"),
        ("Zo¨e", "Zoë"),
        ("Schro¨er", "Schröer"),
        ("Dani¨el", "Daniël"),
        ("Eini¨o", "Einiö"),
        ("Tai¨eb", "Taïeb"),
        ("Gy¨orgy", "György"),
        ("Y¨uksel", "Yüksel"),
        ("Gallou¨et", "Gallouët"),
        ("Argu¨elles", "Argüelles"),
        ("Ru¨egg", "Rüegg"),
        ("Ha¨usler", "Häusler"),
        ("Kilpela¨inen", "Kilpeläinen"),
        ("Ha¨ma¨la¨inen", "Hämäläinen"),
        ("M¨uller", "Müller"),
        ("Mu¨ller", "Müller"),
    ],
)
def test_diaeresis_between_two_vowels(raw, expected):
    assert attach_detached_diacritics(raw) == expected
