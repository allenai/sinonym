"""Single TIMO boundary for terminal, source-shaped author resolution."""

import re

from pydantic import BaseSettings as _BaseSettings
from pydantic import Field as _Field

from sinonym.coretypes import BatchParseResult as _BatchParseResult
from sinonym.coretypes.routing_resolution import ResolutionAction as _ResolutionAction
from sinonym.coretypes.routing_resolution import ResolutionProvenance as _ResolutionProvenance
from sinonym.detector import ChineseNameDetector as _ChineseNameDetector
from sinonym.detector import ParallelMode as _ParallelMode
from sinonym.pipeline.name_order_routing import (
    build_pp_abstain_rows as _build_pp_abstain_rows,
)
from sinonym.pipeline.name_order_routing import (
    route_pp_abstain_rows as _route_pp_abstain_rows,
)
from sinonym.pipeline.name_order_routing import (
    route_pp_vys_abstain_batches as _route_pp_vys_abstain_batches,
)
from sinonym.services.batch_analysis import RelatedBatchParseResult as _RelatedBatchParseResult
from sinonym.services.non_person import reviewed_non_person_source_pattern as _reviewed_non_person_source_pattern
from sinonym.services.person_name_normalization import PersonNameNormalizationService as _PersonNameNormalizationService
from sinonym.services.person_name_normalization import reviewed_source_cleanup_pattern as _reviewed_source_cleanup_pattern
from sinonym.services.source_repairs import LEADING_SUFFIXES as _LEADING_SUFFIXES
from sinonym.services.source_repairs import clean_source_fields as _clean_source_fields
from sinonym.services.source_repairs import keep_capitals_surname as _keep_capitals_surname
from sinonym.services.source_repairs import load_glued_initial_prefixes as _load_glued_initial_prefixes
from sinonym.services.source_repairs import move_first_field_suffix as _move_first_field_suffix
from sinonym.services.source_repairs import move_leading_suffix as _move_leading_suffix
from sinonym.services.source_repairs import move_middle_suffix as _move_middle_suffix
from sinonym.services.source_repairs import repair_source_fields as _repair_source_fields
from sinonym.services.source_repairs import strip_last_field_credentials as _strip_last_field_credentials
from sinonym.services.suffix_display import clean_suffix_field as _clean_suffix_field
from sinonym.services.suffix_display import display_suffix as _display_suffix
from sinonym.timo._resolution import (
    Instance,
    ResolvedAuthorFields,
    SourceAuthorFields,
    _Model,
    _Resolver,
    _reviewed_leading_title_or_credential_assignment,
)
from sinonym.timo._resolution import reviewed_exact_source_assignment as _reviewed_exact_source_assignment
from sinonym.timo._resolution import (
    reviewed_leading_jr_peer_assignment as _reviewed_leading_jr_peer_assignment,
)
from sinonym.utils.allcaps_given_words import load_allcaps_given_words as _load_allcaps_given_words
from sinonym.utils.given_name_words import load_given_name_words as _load_given_name_words
from sinonym.utils.korean_given_names import korean_given_form as _korean_given_form
from sinonym.utils.korean_given_names import load_korean_given_words as _load_korean_given_words
from sinonym.utils.unsplit_given_words import load_unsplit_given_words as _load_unsplit_given_words

__all__ = [
    "Instance",
    "Prediction",
    "Predictor",
    "PredictorConfig",
    "ResolvedAuthorFields",
    "SourceAuthorFields",
]


def _korean_given(author: ResolvedAuthorFields, *, preserve_given_style: bool = False) -> ResolvedAuthorFields:
    """An author with a listed two-syllable Korean given name, written ``Jin-Ho`` (utils/korean_given_names.py).

    Applied to every written author, Chinese-detected or not: Korean names often parse as Chinese (``Young Hee``), and
    the word table keeps Chinese given names out. That includes source results with assigned roles, so a surname-first
    source (``Kim`` / ``Yujin``) is written like a given-first one (``Yujin`` / ``Kim``); a source passthrough is not
    parsed and stays as written.
    """
    if author.resolution_action is _ResolutionAction.SUPPRESS or _is_source_passthrough(author):
        return author
    given = _korean_given_form(
        author.first_name,
        author.middle_names,
        author.last_name,
        preserve_style=preserve_given_style,
    )
    if given is None or (given, "") == (author.first_name, author.middle_names):
        return author
    return author.copy(update={"first_name": given, "middle_names": ""})


_SOURCE_NORMALIZER = _PersonNameNormalizationService()


_NEW_REPAIR_RULES = frozenset({"repeated_particle", "title", "contributor_role", "joined_initials", "joined_middle_initials"})


def _reviewed_source(author: SourceAuthorFields) -> bool:
    """A source one of the reviewed rules reads exactly; the field cleanups and given-field rules leave it to that rule."""
    fields = (author.first_name, author.middle_names, author.last_name)
    return (
        _reviewed_exact_source_assignment(author) is not None
        or _reviewed_non_person_source_pattern(*fields, author.suffix) is not None
        or _reviewed_source_cleanup_pattern(*fields, author.suffix) is not None
        or _reviewed_leading_title_or_credential_assignment(author, _SOURCE_NORMALIZER) is not None
    )


_SURNAME_WORDS_RE = re.compile(r"[^\W\d_]+")


def _repaired_source(
    author: SourceAuthorFields,
    *,
    move_suffix: bool = True,
    peer_jr: bool = False,
    broad_jr: bool = False,
) -> tuple[SourceAuthorFields, SourceAuthorFields | None]:
    """The source with a recoverable field defect repaired (services/source_repairs.py), else unchanged, and the source
    before the given-field credential repair when that repair applied (``None`` otherwise).

    Resolution then works on the repaired fields, so source-provenance outputs carry the repaired text, including a
    surname field rewritten by ``strip_last_field_credentials``; the source before the credential repair only serves as
    the reference for ``_kept_given_words_out_of_surname``. VYS pool names are plain strings and are not repaired.
    """
    source = author
    cleaned = _clean_source_fields(author.first_name, author.middle_names, author.last_name)
    if cleaned is not None and not _reviewed_source(source):
        author = author.copy(update={"first_name": cleaned[0], "middle_names": cleaned[1], "last_name": cleaned[2] or ""})
    capitals = _keep_capitals_surname(author.first_name, author.middle_names, author.last_name, author.suffix)
    if capitals is not None and not _reviewed_source(source):
        author = author.copy(update={"last_name": capitals[2]})
    stripped = _strip_last_field_credentials(author.first_name, author.middle_names, author.last_name)
    if stripped is not None and _reviewed_exact_source_assignment(author) is None:
        author = author.copy(update={"first_name": stripped[0], "middle_names": stripped[1], "last_name": stripped[2]})
    moved = None
    if move_suffix:
        suffix = author.suffix if author.suffix and _clean_suffix_field(author.suffix) is not None else None
        moved = _move_middle_suffix(author.first_name, author.middle_names, author.last_name, suffix)
        moved = moved or _move_first_field_suffix(author.first_name, author.middle_names, author.last_name, suffix)
    if moved is not None and not _reviewed_source(source):
        suffix = None if (author.suffix or "").strip() in ("", ".") else author.suffix
        author = author.copy(
            update={"first_name": moved[0], "middle_names": moved[1], "last_name": moved[2], "suffix": suffix},
        )
    leading = None
    if move_suffix and not peer_jr:
        leading = _move_leading_suffix(
            author.first_name,
            author.middle_names,
            author.last_name,
            author.suffix,
            broad=broad_jr,
        )
    if leading is not None and not _reviewed_source(source):
        author = author.copy(
            update={"first_name": leading[0], "middle_names": leading[1], "last_name": leading[2], "suffix": None},
        )
    repaired = _repair_source_fields(author.first_name, author.middle_names, author.last_name, author.suffix)
    if repaired is None:
        return author, None
    rule, first, middle = repaired
    if rule in _NEW_REPAIR_RULES and _reviewed_source(source):
        return author, None
    return author.copy(update={"first_name": first, "middle_names": middle or None}), author if rule == "credential" else None


def _peer_surnames(peer: SourceAuthorFields) -> str:
    return f"{peer.last_name or ''} {_repaired_source(peer)[0].last_name or ''}"


def _leading_jr_with_peer(authors: list[SourceAuthorFields], index: int) -> bool:
    """A leading Jr on a paper that lists another author with the same surname (as written or after the peer's own
    field repairs) is left to the reviewed peer rule, which reads it only with exactly one exact peer; with several or
    partial peers (``J. Schultz``) it stays as written."""
    author = authors[index]
    if (author.first_name or "").strip() not in _LEADING_SUFFIXES:
        return False
    words = _SURNAME_WORDS_RE.findall((author.last_name or "").casefold())
    if words and any(
        other != index and words[-1] in _SURNAME_WORDS_RE.findall(_peer_surnames(peer).casefold())
        for other, peer in enumerate(authors)
    ):
        return True
    return _reviewed_leading_jr_peer_assignment(author, authors, index) is not None


def _is_source_passthrough(author: ResolvedAuthorFields) -> bool:
    from_source = author.resolution_provenance is _ResolutionProvenance.SOURCE
    return from_source and author.resolution_action is not _ResolutionAction.ASSIGN


def _unmoved_suffix(
    author: ResolvedAuthorFields,
    source: SourceAuthorFields,
    *,
    peer_jr: bool,
    broad_jr: bool,
) -> ResolvedAuthorFields:
    """A source passthrough (a non-person, an abstained name) is not parsed, so a suffix ``_move_middle_suffix``,
    ``_move_first_field_suffix`` or ``_move_leading_suffix`` wrote after the surname would stay in the surname field
    (``ARISE`` / ``III`` / ``Consortium``): the move is undone."""
    if not _is_source_passthrough(author):
        return author
    moved = _repaired_source(source, peer_jr=peer_jr, broad_jr=broad_jr)[0]
    unmoved = _repaired_source(source, move_suffix=False)[0]
    if moved.last_name == unmoved.last_name or author.last_name != moved.last_name:
        return author
    given = {"first_name": unmoved.first_name or "", "middle_names": unmoved.middle_names or ""}
    if moved.suffix != unmoved.suffix:
        given["suffix"] = unmoved.suffix
    return author.copy(update={**given, "last_name": unmoved.last_name})


def _source_suffix(
    author: ResolvedAuthorFields,
    source: SourceAuthorFields,
    *,
    peer_jr: bool,
    broad_jr: bool,
) -> ResolvedAuthorFields:
    """The suffix shown as the source wrote it; a source passthrough or a suppressed author keeps its suffix as is."""
    if author.resolution_action is _ResolutionAction.SUPPRESS or _is_source_passthrough(author):
        return author
    first_field = _move_first_field_suffix(source.first_name, source.middle_names, source.last_name, None)
    moved = bool(source.suffix) and (bool((source.middle_names or "").strip()) or first_field is not None)
    last = _repaired_source(source, peer_jr=peer_jr, broad_jr=broad_jr)[0].last_name if moved else source.last_name
    fields = (source.first_name, source.middle_names, last, source.suffix)
    suffix = _display_suffix(fields, author.last_name, author.suffix)
    return author if suffix == author.suffix else author.copy(update={"suffix": suffix})


_NAME_WORD_SPLIT_RE = re.compile(r"[\s.,]+")


def _words(text: str) -> list[str]:
    return [word.casefold() for word in _NAME_WORD_SPLIT_RE.split(text) if word]


def _kept_given_words_out_of_surname(
    author: ResolvedAuthorFields,
    reference: ResolvedAuthorFields,
    source: SourceAuthorFields,
) -> ResolvedAuthorFields:
    """Undo a surname that took more source words once a credential was stripped from the given or middle field.

    ``R`` / ``C M Edward Ph.D.`` / ``Udovic``: without ``Ph.D.`` the parse reads ``Edward Udovic`` as the surname. When
    the surname is the one the unrepaired source parses to with source words in front, those words go back to the
    middle (``R. | C. M. Edward | Udovic``). A surname that is the whole source surname field stays (``A.`` / ``K. M.
    PhD`` / ``Fazlul Haque``).
    """
    surname, reference_surname = author.last_name.split(), reference.last_name.split()
    extra = len(surname) - len(reference_surname)
    if (
        not reference_surname
        or extra <= 0
        or _words(author.last_name) == _words(source.last_name or "")
        or _words(" ".join(surname[extra:])) != _words(reference.last_name)
        or not set(_words(" ".join(surname[:extra])))
        <= set(_words(f"{source.first_name or ''} {source.middle_names or ''} {source.last_name or ''}"))
    ):
        return author
    return author.copy(
        update={
            "middle_names": " ".join([*author.middle_names.split(), *surname[:extra]]),
            "last_name": " ".join(surname[extra:]),
        },
    )


class Prediction(_Model):
    """One paper's positionally aligned, directly writable author fields."""

    authors: list[ResolvedAuthorFields] = _Field(default_factory=list)


def _broad_leading_jr(
    instances: list[Instance],
    repairs: list[list[tuple[SourceAuthorFields, SourceAuthorFields | None]]],
    predictions: list[Prediction],
    peer_jr: list[list[bool]],
) -> set[tuple[int, int]]:
    """Authors whose leading Jr moves only with registry given names (``broad``) and whose middle-field words the
    prediction without that move keeps as given names: ``Jr`` / ``Howard`` / ``Smith`` moves, ``Jr`` / ``Smith`` /
    ``Jones`` (read as the surname Smith Jones) stays."""
    broad = set()
    for index, instance in enumerate(instances):
        for author_index, author in enumerate(instance.pp_authors):
            if peer_jr[index][author_index] or (author.first_name or "").strip() not in _LEADING_SUFFIXES:
                continue
            moved = _repaired_source(author, broad_jr=True)[0]
            if moved == repairs[index][author_index][0]:
                continue
            given = _words(f"{moved.first_name or ''} {moved.middle_names or ''}")
            kept = predictions[index].authors[author_index]
            if not set(given) & set(_words(kept.last_name or "")) and set(given) <= set(
                _words(f"{kept.first_name or ''} {kept.middle_names or ''}"),
            ):
                broad.add((index, author_index))
    return broad


class PredictorConfig(_BaseSettings):
    """Batch execution settings for :class:`Predictor`."""

    parallel: _ParallelMode = "auto"
    mp_max_workers: int | None = None
    mp_chunk_size: int = 64
    mp_min_parallel_batches: int | None = None
    mp_start_method: str = "auto"
    preserve_given_style: bool = False

    class Config:
        env_prefix = "SINONYM_"


def _with_chinese_detected(author: ResolvedAuthorFields, *, detected: bool) -> ResolvedAuthorFields:
    if not detected or author.chinese_detected:
        return author
    return ResolvedAuthorFields.construct(
        first_name=author.first_name,
        middle_names=author.middle_names,
        last_name=author.last_name,
        suffix=author.suffix,
        chinese_detected=True,
        resolution_provenance=author.resolution_provenance,
        resolution_action=author.resolution_action,
        resolution_reason=author.resolution_reason,
    )


class Predictor:
    """Resolve each paper to one authoritative set of author fields."""

    def __init__(self, config: PredictorConfig, artifacts_dir: str):
        self._config = config
        self._artifacts_dir = artifacts_dir
        self._detector = _ChineseNameDetector(preserve_given_style=config.preserve_given_style)
        self._detector._skip_vys_if_no_focal_success = True  # noqa: SLF001
        self._resolver = _Resolver(self._detector)
        # the data tables the TIMO path reads, loaded here so no request pays for the first load
        _load_glued_initial_prefixes()
        _load_unsplit_given_words()
        _load_korean_given_words()
        _load_allcaps_given_words()
        _load_given_name_words()

    def _resolve_pp_vys_batch(
        self,
        *,
        sources: list[SourceAuthorFields],
        pp_batch: _BatchParseResult,
        pool: _BatchParseResult,
    ) -> list[ResolvedAuthorFields]:
        rows = _route_pp_vys_abstain_batches(pp_batch, pool)
        if len(rows) != len(sources):
            message = "PP/VYS router output no longer aligns with source authors"
            raise RuntimeError(message)

        return [
            _with_chinese_detected(
                self._resolver.resolve_pp_vys_author(
                    source=source,
                    paper_authors=sources,
                    raw_name=pp_batch.names[index],
                    paper_names=pp_batch.names,
                    focal_index=index,
                    row=row,
                    pp_result=pp_batch.results[index],
                    vys_result=pool.results[index],
                ),
                detected=pp_batch.results[index].success,
            )
            for index, (source, row) in enumerate(zip(sources, rows, strict=True))
        ]

    def _resolve_pp_batch(
        self,
        *,
        sources: list[SourceAuthorFields],
        pp_batch: _BatchParseResult,
    ) -> list[ResolvedAuthorFields]:
        rows = _route_pp_abstain_rows(_build_pp_abstain_rows(pp_batch, self._detector))
        if len(rows) != len(sources):
            message = "PP router output no longer aligns with source authors"
            raise RuntimeError(message)

        return [
            _with_chinese_detected(
                self._resolver.resolve_pp_author(
                    source=source,
                    paper_authors=sources,
                    raw_name=pp_batch.names[index],
                    paper_names=pp_batch.names,
                    focal_index=index,
                    row=row,
                    result=pp_batch.results[index],
                ),
                detected=pp_batch.results[index].success,
            )
            for index, (source, row) in enumerate(zip(sources, rows, strict=True))
        ]

    @staticmethod
    def _validate_batch_alignment(
        submitted_names: list[str],
        batch_result: _BatchParseResult,
        *,
        batch_index: int,
    ) -> None:
        """Reject a batch result that no longer matches its submitted slots."""
        if list(batch_result.names) != submitted_names:
            message = f"batch result {batch_index} names/order do not match the submitted batch"
            raise RuntimeError(message)

        expected = len(submitted_names)
        aligned_lengths = {
            "results": len(batch_result.results),
            "individual_analyses": len(batch_result.individual_analyses),
            "name_order_evidence": len(batch_result.name_order_evidence),
        }
        mismatched = {name: length for name, length in aligned_lengths.items() if length != expected}
        if mismatched:
            message = f"batch result {batch_index} has misaligned fields: expected {expected}, got {mismatched}"
            raise RuntimeError(message)
        if any(index < 0 or index >= expected for index in batch_result.improvements):
            message = f"batch result {batch_index} has an out-of-range improvement index"
            raise RuntimeError(message)

    def _validate_related_batch_results(
        self,
        requests: list[tuple[list[str], list[str] | None]],
        batch_results: list[_RelatedBatchParseResult],
    ) -> None:
        """Validate complete PP rows and focal VYS rows before resolution."""
        if len(batch_results) != len(requests):
            message = f"batch analysis returned the wrong number of batches: expected {len(requests)}, got {len(batch_results)}"
            raise RuntimeError(message)

        for request_index, ((pp_names, vys_pool_names), batch_result) in enumerate(
            zip(requests, batch_results, strict=True),
        ):
            self._validate_batch_alignment(pp_names, batch_result.pp_batch, batch_index=request_index * 2)
            if vys_pool_names is None:
                if batch_result.vys_batch is not None or batch_result.vys_context_names is not None:
                    message = "PP-only analysis unexpectedly returned a VYS result"
                    raise RuntimeError(message)
                continue
            if batch_result.vys_batch is None or batch_result.vys_context_names != tuple(vys_pool_names):
                message = f"batch result {request_index * 2 + 1} names/order do not match the submitted batch"
                raise RuntimeError(message)
            self._validate_batch_alignment(pp_names, batch_result.vys_batch, batch_index=request_index * 2 + 1)

    def predict_batch(self, instances: list[Instance]) -> list[Prediction]:
        """Resolve one prediction per paper, preserving paper and author order."""
        peer_jr = [[_leading_jr_with_peer(i.pp_authors, index) for index in range(len(i.pp_authors))] for i in instances]
        repairs = [
            [_repaired_source(author, peer_jr=peer) for author, peer in zip(i.pp_authors, peers, strict=True)]
            for i, peers in zip(instances, peer_jr, strict=True)
        ]
        predictions = self._predict_repaired(instances, repairs)
        broad = _broad_leading_jr(instances, repairs, predictions, peer_jr)
        if broad:
            for index, author_index in broad:
                author = instances[index].pp_authors[author_index]
                repairs[index][author_index] = _repaired_source(author, broad_jr=True)
            redone = sorted({index for index, _ in broad})
            for index, prediction in zip(
                redone,
                self._predict_repaired([instances[i] for i in redone], [repairs[i] for i in redone]),
                strict=True,
            ):
                predictions[index] = prediction
        return [
            Prediction.construct(
                authors=[
                    _source_suffix(
                        _unmoved_suffix(author, source, peer_jr=peer, broad_jr=(index, j) in broad),
                        source,
                        peer_jr=peer,
                        broad_jr=(index, j) in broad,
                    )
                    for j, (author, source, peer) in enumerate(zip(p.authors, i.pp_authors, peers, strict=True))
                ],
            )
            for index, (p, i, peers) in enumerate(zip(predictions, instances, peer_jr, strict=True))
        ]

    def _predict_repaired(
        self,
        instances: list[Instance],
        repairs: list[list[tuple[SourceAuthorFields, SourceAuthorFields | None]]],
    ) -> list[Prediction]:
        repaired_instances = [
            instance
            if all(author is orig for (author, _), orig in zip(repaired, instance.pp_authors, strict=True))
            else Instance.construct(
                pp_authors=[author for author, _ in repaired],
                vys_other_names=instance.vys_other_names,
            )
            for instance, repaired in zip(instances, repairs, strict=True)
        ]
        predictions = self._resolve_instances(repaired_instances)
        checked = [
            index
            for index, repaired in enumerate(repairs)
            if any(
                unrepaired is not None and len(author.last_name.split()) > 1
                for author, (_, unrepaired) in zip(predictions[index].authors, repaired, strict=True)
            )
        ]
        if not checked:
            return predictions
        references = self._resolve_instances(
            [
                Instance.construct(
                    pp_authors=[reference or author for author, reference in repairs[index]],
                    vys_other_names=instances[index].vys_other_names,
                )
                for index in checked
            ],
        )
        for index, reference_prediction in zip(checked, references, strict=True):
            authors = zip(predictions[index].authors, reference_prediction.authors, repairs[index], strict=True)
            predictions[index] = Prediction.construct(
                authors=[
                    author if unrepaired is None else _kept_given_words_out_of_surname(author, reference, source)
                    for author, reference, (source, unrepaired) in authors
                ],
            )
        return predictions

    def _resolve_instances(self, instances: list[Instance]) -> list[Prediction]:
        predictions: list[Prediction | None] = [None] * len(instances)
        requests: list[tuple[list[str], list[str] | None]] = []
        plans: list[tuple[int, int]] = []

        for instance_index, instance in enumerate(instances):
            pp_names = [author.full_name() for author in instance.pp_authors]
            if not pp_names:
                predictions[instance_index] = Prediction.construct(authors=[])
                continue

            vys_pool_names = [*pp_names, *instance.vys_other_names] if instance.vys_other_names else None
            plans.append((instance_index, len(requests)))
            requests.append((pp_names, vys_pool_names))

        batch_results = self._detector._analyze_related_batch_requests(  # noqa: SLF001
            requests,
            parallel=self._config.parallel,
            min_parallel_batches=self._config.mp_min_parallel_batches,
            max_workers=self._config.mp_max_workers,
            chunk_size=self._config.mp_chunk_size,
            mp_start_method=self._config.mp_start_method,
        )
        self._validate_related_batch_results(requests, batch_results)

        for instance_index, request_index in plans:
            instance = instances[instance_index]
            batch_result = batch_results[request_index]
            if requests[request_index][1] is None:
                authors = self._resolve_pp_batch(
                    sources=instance.pp_authors,
                    pp_batch=batch_result.pp_batch,
                )
            else:
                if batch_result.vys_batch is None:
                    message = "PP/VYS routing plan is missing its VYS batch result"
                    raise RuntimeError(message)
                authors = self._resolve_pp_vys_batch(
                    sources=instance.pp_authors,
                    pp_batch=batch_result.pp_batch,
                    pool=batch_result.vys_batch,
                )
            predictions[instance_index] = Prediction.construct(
                authors=[
                    _korean_given(author, preserve_given_style=self._config.preserve_given_style)
                    for author in authors
                ],
            )

        if any(prediction is None for prediction in predictions):
            message = "prediction plan did not fill every instance slot"
            raise RuntimeError(message)
        return [prediction for prediction in predictions if prediction is not None]
