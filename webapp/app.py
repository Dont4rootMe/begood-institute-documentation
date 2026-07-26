"""FastAPI application: routing, and nothing else.

Every handler here is a few lines long and delegates: persistence to `store`, file
parsing to `importers`, analysis to `protocol_quality`. That is deliberate. A route
function that also decides business rules is a route function nobody can test without
an HTTP client, and it is where a second source of truth for the score would grow. The
web layer serialises what the engine computed; it never recomputes any of it.

Three things worth knowing before reading the code:

TIER CARRY-FORWARD. `POST /api/analyze` runs exactly the tiers the caller asked for —
the server never decides that for itself. But when the caller asks for `["light"]` on a
saved protocol, the heavy tier's previous findings are carried forward from the stored
report rather than dropped. This is what makes a report whose parts have different ages
possible at all, and it is what the fresh|stale marker exists to describe: light is
fresh against the text as it stands, heavy may be describing the paragraph before last.
Dropping heavy on every debounced keystroke would make the expensive tier invisible for
all but the instant after «Проверить».

THREADPOOL. Analysis is CPU-bound and synchronous — today a stub, tomorrow an LLM call.
It is dispatched through `run_in_threadpool` so one long analysis cannot stall the event
loop for every other connected user. The remaining handlers are plain `def`, which
FastAPI already runs in a threadpool, so their (small) file I/O is off the loop too.

ONE STORE. The store is built once in the lifespan handler and reached through a
dependency, so no handler resolves a data directory for itself and a test can point the
whole app at a temporary one by setting the environment before `create_app()`.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Iterable, Mapping, Sequence

from fastapi import APIRouter, Depends, FastAPI, File, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from protocol_quality import registry, scoring
from protocol_quality.heavy import fix_advice
from protocol_quality.contracts import (
    SCHEMA_VERSION,
    AnalysisReport,
    Defect,
    Dictionary,
    ProtocolDoc,
    TierId,
    TierInfo,
)
from protocol_quality.dictionary import load_dictionary
from webapp import importers, settings
from webapp.pathway_api import router as pathway_router
from webapp.models import (
    AnalyzeRequest,
    AnalyzeResponse,
    BootstrapResponse,
    CreateProtocolRequest,
    CreateProtocolResponse,
    DeleteResponse,
    DictionaryModel,
    ErrorResponse,
    FormSchemaModel,
    ProtocolDetailResponse,
    ProtocolListResponse,
    ProtocolModel,
    ReportModel,
    SaveProtocolRequest,
    SaveProtocolResponse,
)
from webapp.store import (
    INDEX_FILENAME,
    ProtocolNotFoundError,
    StaleWriteError,
    Store,
    content_hash,
    now_iso,
)

logger = logging.getLogger(__name__)

#: Report `protocol_id` for an analysis of values that are not attached to a stored
#: protocol. A placeholder rather than "" so the value is always a usable React key and
#: always obviously not a real id.
UNSAVED_PROTOCOL_ID = "unsaved"

_TIER_ORDER: tuple[TierId, ...] = ("light", "heavy")


# --- Errors -------------------------------------------------------------------


class ApiError(Exception):
    """An error with a machine-readable slug alongside its Russian message.

    FastAPI's `HTTPException` only carries `detail`, and the API contract promises
    `{detail, code}` on every failure — a client should branch on a stable slug, never
    on message text that a translator will change.
    """

    def __init__(self, status_code: int, detail: str, code: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.code = code


def _not_found(protocol_id: str) -> ApiError:
    """The single definition of "no such protocol", reused by every route that takes
    an id. Four hand-written copies of one 404 message is four chances to drift."""
    return ApiError(404, f"Протокол «{protocol_id}» не найден.", "not_found")


def _api_error_handler(request: Request, exc: Exception) -> Response:
    err = exc if isinstance(exc, ApiError) else ApiError(500, str(exc), "internal_error")
    body = ErrorResponse(detail=err.detail, code=err.code)
    return JSONResponse(status_code=err.status_code, content=body.model_dump())


def _validation_error_handler(request: Request, exc: Exception) -> Response:
    """Reshape FastAPI's 422 into the contract's `{detail, code}`.

    The default body is a list of per-field objects, which the frontend's error path
    would render as raw JSON. One sentence naming the offending fields is more useful
    to a specialist and still debuggable from the server log.
    """
    fields: list[str] = []
    if isinstance(exc, RequestValidationError):
        for error in exc.errors():
            location = ".".join(str(part) for part in error.get("loc", ()) if part != "body")
            if location:
                fields.append(location)
    logger.warning("request validation failed: %s", fields or exc)
    detail = "Некорректное тело запроса."
    if fields:
        detail += " Проблемные поля: " + ", ".join(dict.fromkeys(fields)) + "."
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(detail=detail, code="validation_error").model_dump(),
    )


# --- Startup ------------------------------------------------------------------


def _load_dictionary_or_die() -> Dictionary:
    """Load and validate the closed dictionary, or refuse to start.

    A server running on a broken vocabulary would emit defect codes nobody can render
    and scores nobody can justify. Failing at startup, loudly, is the only honest
    option — the alternative is a demo that looks fine until the first analysis.
    """
    path = settings.dictionary_path()
    try:
        dictionary = load_dictionary(path)
    except Exception as exc:
        raise RuntimeError(f"Не удалось загрузить справочник дефектов {path}: {exc}") from exc
    try:
        DictionaryModel.model_validate(dictionary.to_dict())
    except Exception as exc:
        raise RuntimeError(f"Справочник {path} не соответствует контракту API: {exc}") from exc
    return dictionary


def _load_form_schema_or_die() -> tuple[dict[str, Any], FormSchemaModel]:
    """Load the form schema, keeping both the raw mapping and the validated model.

    The raw mapping is what importers consume: they map spreadsheet headers onto fields
    and have no business depending on pydantic. The model is what the API returns.
    """
    path = settings.form_schema_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Не удалось прочитать схему формы {path}: {exc}") from exc
    try:
        model = FormSchemaModel.model_validate(raw)
    except Exception as exc:
        raise RuntimeError(f"Схема формы {path} не соответствует контракту API: {exc}") from exc
    return raw, model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the reference data once, at startup, and hold it on `app.state`.

    Re-reading the dictionary per request would make a mid-session edit to the file take
    effect halfway through a user's work, so two protocols analysed a minute apart could
    be measured against different vocabularies.
    """
    app.state.dictionary = _load_dictionary_or_die()
    app.state.dictionary_model = DictionaryModel.model_validate(app.state.dictionary.to_dict())
    app.state.form_schema_raw, app.state.form_schema = _load_form_schema_or_die()

    protocols_dir = settings.protocols_dir()
    protocols_dir.mkdir(parents=True, exist_ok=True)
    app.state.store = Store(protocols_dir)
    # A data directory populated by hand (or restored from a backup) has protocols and
    # no index; one scan at startup costs nothing and keeps the history list honest.
    if not (protocols_dir / INDEX_FILENAME).is_file():
        app.state.store.rebuild_index()

    logger.info(
        "engines: light=%s heavy=%s; data=%s",
        _engine_name("light"),
        _engine_name("heavy"),
        settings.data_dir(),
    )
    yield


# --- Shared helpers -----------------------------------------------------------


def _get_store(request: Request) -> Store:
    return request.app.state.store


StoreDep = Annotated[Store, Depends(_get_store)]


def _dictionary(request: Request) -> Dictionary:
    return request.app.state.dictionary


def _require_protocol(store: Store, protocol_id: str) -> ProtocolDoc:
    """Load a protocol or fail with 404."""
    try:
        return store.load_protocol(protocol_id)
    except ProtocolNotFoundError:
        raise _not_found(protocol_id) from None


def _engine_name(tier: TierId) -> str:
    """Name of the engine configured for a tier, for provenance and logging.

    Wrapped because a misconfigured `BEGOOD_*_ENGINE` should surface as an unknown
    engine name in one tier's provenance, not as a failure of the whole request.
    """
    try:
        return registry.light_engine_name() if tier == "light" else registry.heavy_engine_name()
    except Exception as exc:
        logger.warning("cannot resolve %s engine name: %s", tier, exc)
        return "unknown"


# --- Analysis -----------------------------------------------------------------


def _analysis_doc(store: Store, protocol_id: str | None, values: Mapping[str, Any]) -> ProtocolDoc:
    """Build the document handed to the engines.

    The VALUES from the request always win over what is on disk: the light tier fires
    while the user is still typing, and analysing the last saved text instead of the
    text on screen would report defects the user has already fixed. The stored metadata
    (title, dates) is carried along only so an engine that wants context has it.
    """
    if protocol_id:
        try:
            doc = store.load_protocol(protocol_id)
        except ProtocolNotFoundError:
            # Deleted between the route's existence check and here. Analysing the values
            # we were given is still the right answer; only persistence is lost.
            doc = None
        if doc is not None:
            doc.values = dict(values)
            return doc
    stamp = now_iso()
    return ProtocolDoc(
        id=protocol_id or UNSAVED_PROTOCOL_ID,
        title="",
        created_at=stamp,
        updated_at=stamp,
        values=dict(values),
    )


def _stored_tier(report: AnalysisReport | None, tier: TierId) -> TierInfo | None:
    if report is None:
        return None
    return report.light if tier == "light" else report.heavy


#: Тумблер «реальное решение» → какие движки поднимать. False = заглушки (дефолт env),
#: True = реальные движки. Лёгкий тир — `light-plus` (детерминированные модули 1–2:
#: `standard_rules` + `cr_rules`). Тяжёлый тир — `rag-heavy`: LLM-выбор из словаря + RAG
#: модули 3–4 (`grls_rag` по ГРЛС + `clinical_rag`, заземлённый цитатой из КР). Это и есть
#: обещанное подсказкой тумблера «правила + RAG + LLM». Требует поднятой Ollama с
#: эмбеддером `bge-m3` и генеративной моделью (`BEGOOD_HEAVY_MODEL`), индекс — в
#: `data/knowledge/index/`; прогон занимает ~1 минуту, поэтому это НЕ per-keystroke, а
#: только по «Проверить». Если движок недоступен — `run_tier` вернёт error-тир, а лёгкий
#: тир по-прежнему покажет свои находки.
_REAL_ENGINE: dict[TierId, str] = {"light": "light-plus", "heavy": "rag-heavy"}


def _run_tier(
    tier: TierId,
    doc: ProtocolDoc,
    dictionary: Dictionary,
    current_hash: str,
    real_engines: bool = False,
) -> tuple[TierInfo, list[Defect]]:
    """Run one tier, converting a crash into an `error` tier rather than a failed request.

    A heavy tier that times out must not cost the user the light tier's findings, so the
    failure is recorded as provenance on that tier alone and the report is still built.
    """
    override = _REAL_ENGINE[tier] if real_engines else None
    try:
        defects, info = registry.run_tier(tier, doc, dictionary, engine_override=override)
    except Exception as exc:
        logger.exception("tier %s failed", tier)
        info = TierInfo(
            engine=override or _engine_name(tier),
            generated_at=now_iso(),
            content_hash=current_hash,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )
        return info, []

    if info.status == "error":
        return replace(info, content_hash=current_hash), []
    # The tier just ran against exactly these values, so it is fresh by construction.
    # Its `content_hash` is overwritten with ours on purpose: freshness is decided by
    # comparing hashes, and two hashes produced by different functions can only ever
    # compare as "different". One hash function owns that comparison — this one.
    return replace(info, content_hash=current_hash, status="fresh"), list(defects)


def _carry_tier(info: TierInfo, current_hash: str) -> TierInfo:
    """Re-date a tier carried over from a stored report against the current text."""
    if info.status == "error":
        return info
    return replace(info, status="fresh" if info.content_hash == current_hash else "stale")


def _analyze(
    store: Store,
    values: Mapping[str, Any],
    tiers: Sequence[TierId],
    protocol_id: str | None,
    dictionary: Dictionary,
    real_engines: bool = False,
) -> AnalysisReport:
    """Run the requested tiers, score the union of their defects, assemble the report.

    Synchronous and CPU-bound — call it through `run_in_threadpool`.
    """
    current_hash = content_hash(values)
    doc = _analysis_doc(store, protocol_id, values)
    stored = store.get_report(protocol_id) if protocol_id else None

    requested = {tier for tier in tiers if tier in _TIER_ORDER}
    carried = {
        tier: info
        for tier in _TIER_ORDER
        if tier not in requested and (info := _stored_tier(stored, tier)) is not None
    }
    # Every report must carry light provenance. If the caller asked for heavy alone and
    # nothing can be carried forward, light is run anyway rather than fabricated.
    if "light" not in requested and "light" not in carried:
        requested.add("light")

    infos: dict[TierId, TierInfo] = {}
    defects: list[Defect] = []
    for tier in _TIER_ORDER:
        if tier in requested:
            info, tier_defects = _run_tier(tier, doc, dictionary, current_hash, real_engines)
            infos[tier] = info
            defects.extend(tier_defects)
        elif tier in carried:
            infos[tier] = _carry_tier(carried[tier], current_hash)
            if stored is not None and infos[tier].status != "error":
                defects.extend(d for d in stored.defects if d.tier == tier)

    # The «Проверить» (heavy) path annotates every defect with an LLM «как исправить»
    # hint — cache-first, a live model only on misses. Light-only per-keystroke analysis
    # never runs it. Scoring ignores the hint, so this cannot move a single point.
    if "heavy" in requested:
        defects = fix_advice.annotate(defects, values, dictionary, run_llm=True)

    criteria, score = scoring.score(defects, dictionary)
    report = AnalysisReport(
        schema_version=SCHEMA_VERSION,
        protocol_id=protocol_id or UNSAVED_PROTOCOL_ID,
        dictionary_version=dictionary.schema_version,
        score=score,
        criteria=tuple(criteria),
        defects=tuple(defects),
        light=infos["light"],
        heavy=infos.get("heavy"),
    )
    if protocol_id:
        store.save_report(protocol_id, report)
    return report


def _freshened(report: AnalysisReport | None, current_hash: str) -> ReportModel | None:
    """Restate a stored report's tier statuses against the text as it stands now.

    The file on disk says what was true when it was written. A protocol saved after its
    last analysis must present as stale even though nothing rewrote the report.
    """
    if report is None:
        return None
    refreshed = replace(
        report,
        light=_carry_tier(report.light, current_hash),
        heavy=None if report.heavy is None else _carry_tier(report.heavy, current_hash),
    )
    return ReportModel.model_validate(refreshed.to_dict())


# --- Routes -------------------------------------------------------------------

api = APIRouter(prefix="/api")


@api.get("/bootstrap", response_model=BootstrapResponse)
def bootstrap(request: Request, store: StoreDep) -> BootstrapResponse:
    """Everything the SPA needs for its first frame, in one round trip."""
    return BootstrapResponse(
        dictionary=request.app.state.dictionary_model,
        form_schema=request.app.state.form_schema,
        protocols=store.list_protocols(),
        upload_extensions=list(importers.supported_extensions()),
    )


@api.get("/protocols", response_model=ProtocolListResponse)
def list_protocols(store: StoreDep) -> ProtocolListResponse:
    """The history list, newest first."""
    return ProtocolListResponse(protocols=store.list_protocols())


@api.post("/protocols", response_model=CreateProtocolResponse)
def create_protocol(body: CreateProtocolRequest, store: StoreDep) -> CreateProtocolResponse:
    """Create a blank protocol («создать с нуля»)."""
    doc = store.create_protocol(title=body.title)
    return CreateProtocolResponse(id=doc.id)


@api.post("/protocols/import", response_model=CreateProtocolResponse)
def import_protocol(
    request: Request, store: StoreDep, file: UploadFile = File(...)
) -> CreateProtocolResponse:
    """Create a protocol from an uploaded .json or .csv.

    The extension is checked before a single byte is read, and the read itself is capped
    — an unsupported or oversized upload must be rejected without ever being buffered
    whole.

    A parse that salvaged SOMETHING succeeds, warnings and all: landing in the form with
    six of nine fields filled is better than an error page. A parse that salvaged
    NOTHING is refused instead, because creating an empty protocol would tell the user
    the import worked when it did not.
    """
    filename = file.filename or ""
    if importers.importer_for(filename) is None:
        supported = ", ".join(importers.supported_extensions())
        raise ApiError(
            415,
            f"Формат файла не поддерживается. Допустимые форматы: {supported}.",
            "unsupported_media_type",
        )

    limit = settings.max_upload_bytes()
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise ApiError(
            413,
            f"Файл слишком большой: максимальный размер {limit // (1024 * 1024)} МБ.",
            "payload_too_large",
        )

    values, warnings = importers.parse_upload(raw, filename, request.app.state.form_schema_raw)
    for warning in warnings:
        logger.info("import %s: %s", filename, warning)
    if not values:
        raise ApiError(400, _import_failed_detail(warnings), "import_failed")

    doc = store.create_protocol(title=_imported_title(values, filename), values=values)
    return CreateProtocolResponse(id=doc.id, warnings=list(warnings))


def _import_failed_detail(warnings: Iterable[str]) -> str:
    """Explain a total import failure using what the parser actually complained about.

    The parser's warnings are already user-facing Russian; repeating the first few is
    more actionable than a generic refusal, and it is the only place they reach the
    specialist at all.
    """
    detail = "Не удалось прочитать файл: ни одно поле протокола не распознано."
    reasons = " ".join(list(warnings)[:3])
    return f"{detail} {reasons}".strip()


def _imported_title(values: Mapping[str, Any], filename: str) -> str:
    """Name an imported protocol after its patient, falling back to the file name."""
    patient = values.get("patient_fio")
    if isinstance(patient, str) and patient.strip():
        return f"{patient.strip()} — импорт"
    stem = Path(filename).stem.strip()
    return f"Импорт — {stem}" if stem else "Импортированный протокол"


@api.get("/protocols/{protocol_id}", response_model=ProtocolDetailResponse)
def get_protocol(protocol_id: str, store: StoreDep) -> ProtocolDetailResponse:
    """One protocol plus its last stored report."""
    doc = _require_protocol(store, protocol_id)
    report = store.get_report(protocol_id)
    return ProtocolDetailResponse(
        protocol=ProtocolModel.model_validate(doc.to_dict()),
        report=_freshened(report, content_hash(doc.values)),
    )


@api.put("/protocols/{protocol_id}", response_model=SaveProtocolResponse)
def save_protocol(
    protocol_id: str, body: SaveProtocolRequest, store: StoreDep
) -> SaveProtocolResponse:
    """Persist edited values under optimistic concurrency (409 on a stale token)."""
    try:
        doc = store.save_protocol(protocol_id, body.values, body.updated_at)
    except ProtocolNotFoundError:
        raise _not_found(protocol_id) from None
    except StaleWriteError as exc:
        raise ApiError(
            409,
            "Протокол изменён в другом окне. Обновите страницу, чтобы не потерять чужие правки. "
            f"Последнее сохранение: {exc.current}.",
            "conflict",
        ) from None
    return SaveProtocolResponse(
        protocol=ProtocolModel.model_validate(doc.to_dict()),
        updated_at=doc.updated_at,
    )


@api.delete("/protocols/{protocol_id}", response_model=DeleteResponse)
def delete_protocol(protocol_id: str, store: StoreDep) -> DeleteResponse:
    """Remove a protocol. Idempotent — deleting an unknown id is still `{ok: true}`."""
    store.delete_protocol(protocol_id)
    return DeleteResponse(ok=True)


@api.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, body: AnalyzeRequest, store: StoreDep) -> AnalyzeResponse:
    """Run the requested tiers over `values` and return the report.

    `async` where the rest are `def`: the engines are the one genuinely expensive thing
    in this app, so they are dispatched explicitly to a worker thread and the event loop
    stays free to serve everyone else's keystrokes meanwhile.

    A named protocol must exist. Silently analysing into the void would leave the client
    believing a report had been persisted against a document that is not there.
    """
    if body.protocol_id:
        _require_protocol(store, body.protocol_id)
    report = await run_in_threadpool(
        _analyze, store, body.values, body.tiers, body.protocol_id, _dictionary(request),
        body.real_engines,
    )
    return AnalyzeResponse(report=ReportModel.model_validate(report.to_dict()))


# --- SPA ----------------------------------------------------------------------


def _mount_spa(app: FastAPI) -> None:
    """Serve the built frontend, hashed assets included.

    `/assets` is mounted as a real static directory. Serving `index.html` for every
    non-API path WITHOUT that mount is the classic broken production build: the HTML
    arrives, every `<script src="/assets/index-abc123.js">` also arrives as that same
    HTML, and the browser reports a syntax error in what it was told was JavaScript.

    The catch-all is registered last so it can never shadow an API route, and it serves
    a real file when one exists at that path (favicon, manifest) before falling back to
    `index.html` for client-side routes.
    """
    dist = settings.frontend_dist()
    assets = dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")
    else:
        logger.warning("frontend assets not found at %s — serving API only", assets)

    # GET *and* HEAD. FastAPI's `@app.get` registers only GET — unlike a plain Starlette
    # route, it does not imply HEAD — so `curl -I /` and every uptime probe that HEADs
    # the index would get a 405 off an otherwise healthy server.
    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def spa(full_path: str) -> Response:
        if full_path == "api" or full_path.startswith("api/"):
            return JSONResponse(
                status_code=404,
                content=ErrorResponse(
                    detail="Неизвестный метод API.", code="not_found"
                ).model_dump(),
            )

        index = dist / "index.html"
        if not index.is_file():
            return JSONResponse(
                status_code=503,
                content=ErrorResponse(
                    detail=(
                        "Интерфейс не собран. Соберите фронтенд «npm run build» в "
                        f"{dist.parent} и перезапустите сервер, либо откройте dev-сервер Vite "
                        "на http://localhost:5173."
                    ),
                    code="frontend_not_built",
                ).model_dump(),
            )

        if full_path:
            candidate = (dist / full_path).resolve()
            # Containment check first: `dist/../../etc/passwd` resolves to a real file,
            # and only the relative-to test keeps it from being served.
            if candidate.is_relative_to(dist.resolve()) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index)


# --- Factory ------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build the application. Used by `webapp.server` and by tests."""
    app = FastAPI(
        title="Контроль качества медицинской документации",
        description=(
            "Двухуровневый анализ протоколов приёма: лёгкий уровень на каждое нажатие "
            "клавиши, тяжёлый — по кнопке «Проверить»."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)

    app.include_router(api)
    app.include_router(pathway_router)
    _mount_spa(app)
    return app


__all__ = ["ApiError", "UNSAVED_PROTOCOL_ID", "api", "create_app", "lifespan"]
