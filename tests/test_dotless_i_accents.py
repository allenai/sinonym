# ruff: noqa: RUF001, RUF003
"""A dotless i beside an accent is LaTeX's accented i; a diaeresis between two vowels goes on the right one."""

import pytest

from sinonym.name_punctuation import attach_detached_diacritics
from sinonym.services.person_name_normalization import PersonNameNormalizationService
from sinonym.timo.interface import Instance, SourceAuthorFields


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
        ("Meǵıas", "Megías"),
        ("Franćı", "Francí"),
        # the caron that landed on a vowel belongs to the next consonant
        ("Jǐŕı", "Jiří"),
        ("Jirˇı´", "Jiří"),
        ("Kˇr´ıˇzek", "Křížek"),
        # the breve of a transliterated Russian й, and an overline standing for a macron
        ("Zalesskiı̆", "Zalesskiĭ"),
        ("Maı̆danov", "Maĭdanov"),
        ("Kristı̅ne", "Kristīne"),
        # the acute before a word-final ıc is the c's
        ("Niḱıc", "Nikić"),
        ("Filipov́ıc", "Filipović"),
        # a stray ı elsewhere in the name is not a sign of Turkic
        ("Marı́a Zaragozı", "María Zaragozı"),
        ("Marıá-Soledad Benı´tez", "Marıá-Soledad Benítez"),
        # the same caron still a combining mark after the repaired i
        ("Posṕı̌sil", "Pospíšil"),
        ("Dermı́̌sek", "Dermíšek"),
        ("Uhĺı̌r", "Uhlíř"),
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
        ("Çı̆g", "Çığ"),
        ("Ays¸e Yı´lmaz", "Ayşe Yı´lmaz"),
        ("Tunalı̆gil", "Tunalığil"),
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
        "Šarićı",  # the -ić ending with a stray ı keeps its ć
        "Saǵınbay Qızı",  # another word of the name has a real ı
        "Oǧuz Tanŕıkulu",  # another word of the name has a Turkic letter
        "Buljubašićı",
        "KayabaO\u0301ı",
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
        ("Ma¨enpa¨a¨", "Mäenpää"),
        ("Ma¨entausta", "Mäentausta"),
        ("Ma¨eva", "Maëva"),
        ("Da¨eron", "Daëron"),
        ("Goa¨er", "Goaër"),
        ("Bo¨ettcher", "Böettcher"),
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


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # the fields are repaired before resolution, so the result is the one the clean spelling gets
        (("D", None, "Laı̈"), ("D.", "", "Laï")),
        (("V", None, "Šı́ma"), ("V.", "", "Šíma")),
        (("M.S.", None, "Ben Saı̈d"), ("M.", "S.", "Ben Saïd")),
        (("M.A.", None, "Martı́nez Maestre"), ("M.", "A.", "Martínez Maestre")),
    ],
)
def test_source_fields_are_repaired_before_resolution(predictor, source, expected):
    first, middle, last = source
    fields = SourceAuthorFields(first_name=first, middle_names=middle, last_name=last, suffix=None)
    author = predictor.predict_batch([Instance(pp_authors=[fields])])[0].authors[0]
    assert (author.first_name, author.middle_names, author.last_name) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Petrov́ıc", "Petrović"),
        ("Petrov´ıc", "Petrović"),
        ("Petrovı´c", "Petrović"),
        ("Petrovı́c", "Petrović"),
        ("Xǐnyı̄", "Xǐnyī"),
        ("Kǒćı", "Kočí"),
        ("Ko\u030cc\u0301ı", "Kočí"),
        ("Wǎnqı́", "Wǎnqí"),
        ("Zhǎngmı́n", "Zhǎngmín"),
        ("Wǎnq́ı", "Wǎnqí"),
        ("Zhǎngḿın", "Zhǎngmín"),
        ("Mǎd́ı", "Mǎdí"),
        ("Lǐsı́", "Lǐsí"),
        ("Mǎdı́", "Mǎdí"),
        ("Wǔrı́", "Wǔrí"),
        ("Lǐ Mı́ng", "Lǐ Míng"),
        ("Wǎn-Ŕıos", "Wǎn-Ríos"),
        ("Mart́ınez-Wǎn", "Martínez-Wǎn"),
        ("Šǎr-Jǐŕı", "Šǎr-Jiří"),
        ("Jǐrı́", "Jǐrí"),
        ("Kǒcı́", "Kǒcí"),
        ("Doleǰsı́", "Dolejší"),
        ("Doleǰs´ı", "Dolejší"),
        ("O'R\u0301ıordan", "O'Ríordan"),
        ("O'Ŕıordan", "O'Ríordan"),
        ("Zaj́ıc", "Zajíc"),
        ("Zaj´ıc", "Zajíc"),
        ("Zajı́c", "Zajíc"),
        ("Baj́ıc", "Bajić"),
        ("Humlı́c\u0306ek", "Humlíc\u0306ek"),
        ("Petrov́ıc-Novak", "Petrović-Novak"),
        ("Baı̆gushev", "Baĭgushev"),
        ("Sergeı̆ Baı̆gushev", "Sergeĭ Baĭgushev"),
        ("Rapha¨el-Jo¨el", "Raphaël-Joël"),
        ("Go¨ette", "Göette"),
        ("QUINTANA-ORT́ı", "QUINTANA-ORTí"),
    ],
)
def test_one_result_for_every_way_the_accent_was_extracted(raw, expected):
    assert attach_detached_diacritics(raw) == expected


def test_turkic_evidence_is_shared_across_fields():
    result = PersonNameNormalizationService().normalize_components(first_name="Oǧuz", last_name="Tanŕıkulu")
    assert "Tanríkulu" not in repr(result)
