"""Tests for opt-in Chinese given-name surface-style preservation (preserve_given_style)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sinonym.coretypes.config import ChineseNameConfig
from sinonym.detector import ChineseNameDetector
from sinonym.timo.interface import Instance, Predictor, PredictorConfig, SourceAuthorFields


@pytest.fixture(scope="module")
def default_detector() -> ChineseNameDetector:
    return ChineseNameDetector()


@pytest.fixture(scope="module")
def style_detector() -> ChineseNameDetector:
    return ChineseNameDetector(preserve_given_style=True)


@pytest.mark.parametrize(
    ("raw_name", "expected_default", "expected_preserved", "expected_given_tokens"),
    [
        # Joined Chinese given names keep joined form while preserving validated syllable tokens
        ("Peidong Fan", "Pei-Dong Fan", "Peidong Fan", ["Pei", "Dong"]),
        ("Xiaoqing Li", "Xiao-Qing Li", "Xiaoqing Li", ["Xiao", "Qing"]),
        ("Fan, Peidong", "Pei-Dong Fan", "Peidong Fan", ["Pei", "Dong"]),
        ("Fan Peidong", "Pei-Dong Fan", "Peidong Fan", ["Pei", "Dong"]),
        # ALL-CAPS and all-lowercase joined names are still repaired to Title Case
        ("PEIDONG FAN", "Pei-Dong Fan", "Peidong Fan", ["Pei", "Dong"]),
        ("peidong fan", "Pei-Dong Fan", "Peidong Fan", ["Pei", "Dong"]),
        # Intentional CamelCase preserved; non-boundary uppercase typos repaired; tone marks folded
        ("PeiDong Fan", "Pei-Dong Fan", "PeiDong Fan", ["Pei", "Dong"]),
        ("peiDong Fan", "Pei-Dong Fan", "PeiDong Fan", ["Pei", "Dong"]),
        ("PeiDōng Fan", "Pei-Dong Fan", "PeiDong Fan", ["Pei", "Dong"]),
        ("PeIdong Fan", "Pei-Dong Fan", "Peidong Fan", ["Pei", "Dong"]),
        ("LIshan Wang", "Li-Shan Wang", "Lishan Wang", ["Li", "Shan"]),
        ("ZIjiang Chen", "Zi-Jiang Chen", "Zijiang Chen", ["Zi", "Jiang"]),
        # Alias-split joined given name preserved
        ("Shugi Hsien", "Shu-Gi Hsien", "Shugi Hsien", ["Shu", "Gi"]),
        # Explicitly hyphenated names preserve lowercase tails when mixed-case (with tone folding)
        ("Pei-dong Fan", "Pei-Dong Fan", "Pei-dong Fan", ["Pei", "Dong"]),
        ("Pei-dōng Fan", "Pei-Dong Fan", "Pei-dong Fan", ["Pei", "Dong"]),
        ("Pei-lǚ Fan", "Pei-Lü Fan", "Pei-lü Fan", ["Pei", "Lü"]),
        ("Ta-tsien Li", "Ta-Tsien Li", "Ta-tsien Li", ["Ta", "Tsien"]),
        ("Pei-Dong Fan", "Pei-Dong Fan", "Pei-Dong Fan", ["Pei", "Dong"]),
        ("PEI-DONG FAN", "Pei-Dong Fan", "Pei-Dong Fan", ["Pei", "Dong"]),
        ("pei-dong fan", "Pei-Dong Fan", "Pei-Dong Fan", ["Pei", "Dong"]),
        ("P.-d. Fan", "P.-D. Fan", "P.-D. Fan", ["P.", "D."]),
        # Mixed given + middle initial preserves given style
        ("Peidong W. Fan", "Pei-Dong W. Fan", "Peidong W. Fan", ["Pei", "Dong"]),
        ("Pei-dong W. Fan", "Pei-Dong W. Fan", "Pei-dong W. Fan", ["Pei", "Dong"]),
        # Spaced Latin and native Han inputs keep existing behavior
        ("Pei Dong Fan", "Pei-Dong Fan", "Pei-Dong Fan", ["Pei", "Dong"]),
        ("张小明", "Xiao-Ming Zhang", "Xiao-Ming Zhang", ["Xiao", "Ming"]),
        ("W. M. Zhang", "W.-M. Zhang", "W.-M. Zhang", ["W.", "M."]),
    ],
)
def test_preserve_given_style_detector(  # noqa: PLR0913 - parametrized test inputs
    default_detector: ChineseNameDetector,
    style_detector: ChineseNameDetector,
    raw_name: str,
    expected_default: str,
    expected_preserved: str,
    expected_given_tokens: list[str],
) -> None:
    default_res = default_detector.normalize_name(raw_name)
    assert default_res.success
    assert default_res.result == expected_default

    preserved_res = style_detector.normalize_name(raw_name)
    assert preserved_res.success
    assert preserved_res.result == expected_preserved
    assert preserved_res.parsed is not None
    assert preserved_res.parsed.given_tokens == expected_given_tokens
    if preserved_res.canonical_name is not None:
        assert preserved_res.canonical_name.text == expected_preserved


def test_detector_respects_config_preserve_given_style() -> None:
    cfg = replace(ChineseNameConfig.create_default(), preserve_given_style=True)
    detector = ChineseNameDetector(config=cfg)
    assert detector.normalize_name("Peidong Fan").result == "Peidong Fan"

    # Explicit kwarg overrides config
    overridden = ChineseNameDetector(config=cfg, preserve_given_style=False)
    assert overridden.normalize_name("Peidong Fan").result == "Pei-Dong Fan"


def test_timo_predictor_preserve_given_style(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = Instance(
        pp_authors=[
            SourceAuthorFields(first_name="Peidong", middle_names="", last_name="Fan"),
            SourceAuthorFields(first_name="Pei-dong", middle_names="", last_name="Fan"),
            SourceAuthorFields(first_name="PEIDONG", middle_names="", last_name="FAN"),
        ],
    )

    default_pred = Predictor(PredictorConfig(parallel="never"), "").predict_batch([instance])[0]
    assert [a.first_name for a in default_pred.authors] == ["Pei-Dong", "Pei-Dong", "Pei-Dong"]

    style_pred = Predictor(PredictorConfig(parallel="never", preserve_given_style=True), "").predict_batch([instance])[0]
    assert [a.first_name for a in style_pred.authors] == ["Peidong", "Pei-dong", "Peidong"]

    monkeypatch.setenv("SINONYM_PRESERVE_GIVEN_STYLE", "true")
    env_cfg = PredictorConfig(parallel="never")
    assert env_cfg.preserve_given_style is True
    env_pred = Predictor(env_cfg, "").predict_batch([instance])[0]
    assert [a.first_name for a in env_pred.authors] == ["Peidong", "Pei-dong", "Peidong"]


def test_process_name_batch_preserve_given_style(style_detector: ChineseNameDetector) -> None:
    results = style_detector.process_name_batch(["Peidong Fan", "Pei-dong Fan", "Xiaoqing Li"])
    assert [r.result for r in results] == ["Peidong Fan", "Pei-dong Fan", "Xiaoqing Li"]
