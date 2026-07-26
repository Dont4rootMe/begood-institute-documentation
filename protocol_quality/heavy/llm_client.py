"""Локальный инференс через Ollama: жизненный цикл сервера и клиент.

Устройство скопировано с референсного проекта (project-institute-documentation,
run_web.sh + doc_inspect/_common/settings.py), чтобы две кодовые базы вели себя
одинаково и знание переносилось:

  * модели лежат В КАТАЛОГЕ ПРОЕКТА — `.ollama.nosync/`. Суффикс `.nosync` не
    декоративный: он говорит iCloud на macOS не синхронизировать каталог, а там
    десятки гигабайт. Каталог в .gitignore;
  * `ollama serve` поднимается сам, если не запущен, и УБИВАЕТСЯ на выходе —
    но только если подняли его мы. Чужой демон не трогаем никогда;
  * настройки — функции-читатели, а не константы, чтобы env читался в момент
    вызова, а не в момент импорта.

ВАЖНО ПРО ЧУЖОЙ ДЕМОН. Если Ollama уже запущена, `OLLAMA_MODELS` на неё не
подействует — переменная читается процессом сервера при старте. Тогда модели
берутся из ЕГО каталога (обычно ~/.ollama), а наш `.ollama.nosync` не при чём.
Это не ошибка, но об этом надо знать, иначе непонятно, почему модель «уже есть»
при пустом каталоге проекта.

ПОЧЕМУ ЭТО ЖИВЁТ В research/, А НЕ В protocol_quality/heavy/
Здесь идёт R&D: замеры, сравнение промптов, подбор модели. Когда детектор
устоится, тонкий клиент переедет в движок за интерфейсом `QualityEngine`, а этот
модуль останется стендом.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
#: Каталог моделей внутри проекта — то же имя, что в референсе.
DEFAULT_OLLAMA_MODELS = str(REPO_ROOT / ".ollama.nosync")
#: Большая модель. Замер на M1 Max: 1353 мс прогретая медиана против 472 мс у 2b,
#: но 2b на задаче оценки информативности выдаёт константу «СКУДНО» на любой вход —
#: то есть не различает вовсе. Скорость без различения бесполезна.
DEFAULT_HEAVY_MODEL = "qwen3.5:35b"
#: Лёгкая модель — оставлена для задач, где хватает извлечения, а не суждения.
DEFAULT_LIGHT_MODEL = "qwen3.5:2b"
#: Эмбеддер для RAG (модули 3–4). Замер: bge-m3 даёт 1024-мерный вектор, косинус на
#: релевантной паре 0.604 против 0.357 на нерелевантной — разделяет. Тот же сервер
#: Ollama, отдельный эндпоинт `/api/embed`, поэтому второй клиент не нужен.
DEFAULT_EMBED_MODEL = "bge-m3"

DEFAULT_STARTUP_TIMEOUT = 60
DEFAULT_REQUEST_TIMEOUT = 600
OLLAMA_LOG = Path("/tmp/begood_ollama.log")
DEFAULT_VLLM_MAX_TOKENS = 16384
DEFAULT_SYSTEM_PROMPT = (
    "Отвечай на русском языке.\n\n"
    "Если запрос требует написать код, скрипт, команды, конфигурацию, YAML, "
    "Dockerfile, Helm chart или SQL, выдай полный готовый результат почти без "
    "пояснений. Не переводи имена переменных, API, JSON-поля, пути, команды и код."
)


def llm_provider() -> str:
    provider = os.environ.get("BEGOOD_LLM_PROVIDER", "ollama").strip().lower()
    if provider not in {"ollama", "vllm"}:
        raise ValueError("BEGOOD_LLM_PROVIDER должен быть ollama или vllm")
    return provider


def embed_provider() -> str:
    provider = os.environ.get("BEGOOD_EMBED_PROVIDER", "ollama").strip().lower()
    if provider not in {"ollama", "vllm"}:
        raise ValueError("BEGOOD_EMBED_PROVIDER должен быть ollama или vllm")
    return provider


def ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/")


def ollama_models_dir() -> str:
    return os.environ.get("OLLAMA_MODELS", DEFAULT_OLLAMA_MODELS)


def heavy_model() -> str:
    """Модель тяжёлого уровня — смысловые суждения, класс B, кнопка «Проверить»."""
    return os.environ.get("BEGOOD_HEAVY_MODEL", DEFAULT_HEAVY_MODEL)


def light_model() -> str:
    return os.environ.get("BEGOOD_LIGHT_MODEL", DEFAULT_LIGHT_MODEL)


def embed_model() -> str:
    """Модель-эмбеддер для RAG. Читается в момент вызова, как и остальные настройки."""
    return os.environ.get("BEGOOD_EMBED_MODEL", DEFAULT_EMBED_MODEL)


def is_up(host: str | None = None, timeout: float = 2.0) -> bool:
    """Отвечает ли Ollama на этом хосте."""
    try:
        with urllib.request.urlopen(f"{host or ollama_host()}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def installed_models(host: str | None = None) -> list[str]:
    with urllib.request.urlopen(f"{host or ollama_host()}/api/tags", timeout=10) as f:
        return [m["name"] for m in json.load(f).get("models", [])]


class OllamaError(RuntimeError):
    """Сервер не поднялся, модель не скачалась или запрос провалился."""


@dataclass
class Server:
    """Запущенный нами процесс `ollama serve`. Пустой pid — демон был чужой."""

    process: subprocess.Popen[bytes] | None
    host: str
    models_dir: str
    started_by_us: bool


def start(
    *,
    host: str | None = None,
    models_dir: str | None = None,
    timeout: int = DEFAULT_STARTUP_TIMEOUT,
) -> Server:
    """Поднять Ollama, если она не запущена. Чужой демон переиспользуем как есть."""
    host = host or ollama_host()
    models_dir = models_dir or ollama_models_dir()

    if is_up(host):
        return Server(process=None, host=host, models_dir=models_dir, started_by_us=False)

    if not shutil.which("ollama"):
        raise OllamaError(
            "ollama не установлена. Поставь её (https://ollama.com) — без неё "
            "тяжёлый уровень работать не будет."
        )

    Path(models_dir).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OLLAMA_MODELS": models_dir, "OLLAMA_HOST": host}

    # start_new_session: сервер уходит в свою группу процессов, чтобы Ctrl+C в
    # терминале не убил его раньше, чем отработает наш stop() и дождётся выхода.
    process = subprocess.Popen(
        ["ollama", "serve"],
        stdout=OLLAMA_LOG.open("wb"),
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )

    for _ in range(timeout):
        if is_up(host, timeout=1.0):
            return Server(
                process=process, host=host, models_dir=models_dir, started_by_us=True
            )
        if process.poll() is not None:
            raise OllamaError(
                f"`ollama serve` завершилась сразу (код {process.returncode}). "
                f"Лог: {OLLAMA_LOG}"
            )
        time.sleep(1)

    stop(Server(process=process, host=host, models_dir=models_dir, started_by_us=True))
    raise OllamaError(f"Ollama не ответила за {timeout} с. Лог: {OLLAMA_LOG}")


def stop(server: Server) -> None:
    """Убить сервер, если поднимали его мы. Чужой не трогаем."""
    if not server.started_by_us or server.process is None:
        return
    try:
        os.killpg(os.getpgid(server.process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        server.process.terminate()
    try:
        server.process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        # SIGKILL по группе: серверу дали 15 секунд закрыться по-хорошему.
        try:
            os.killpg(os.getpgid(server.process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            server.process.kill()


def ensure_model(name: str, *, host: str | None = None, attempts: int = 3) -> None:
    """Скачать модель, если её нет. Идемпотентно."""
    host = host or ollama_host()
    present = installed_models(host)
    if name in present or f"{name}:latest" in present:
        return
    for attempt in range(1, attempts + 1):
        result = subprocess.run(
            ["ollama", "pull", name],
            env={**os.environ, "OLLAMA_HOST": host, "OLLAMA_MODELS": ollama_models_dir()},
            capture_output=True,
        )
        if result.returncode == 0:
            return
        if attempt == attempts:
            raise OllamaError(
                f"Не удалось скачать модель {name} за {attempts} попыток: "
                f"{result.stderr.decode(errors='replace')[:400]}"
            )
        time.sleep(2 * attempt)


class OllamaProvider:
    """Тонкий клиент к /api/generate. Ничего не знает про наш домен."""

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or heavy_model()
        self.host = host or ollama_host()

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        think: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 400,
        fmt: str | dict[str, Any] | None = None,
        timeout: int = DEFAULT_REQUEST_TIMEOUT,
    ) -> tuple[str, float]:
        """Вернуть (ответ, миллисекунды).

        `think=False` гасит рассуждения — qwen3.5 по умолчанию рассуждающая, и без
        этого весь бюджет токенов уходит в размышление, а видимый ответ приходит
        пустым. Проверено: с num_predict=4 и включённым think ответ всегда ''.

        `temperature=0` — детерминированность. Вывод пойдёт эксперту, и один и тот
        же протокол обязан давать один и тот же вердикт, иначе спорить не о чем.

        `fmt` — JSON Schema для structured output; заставляет модель вернуть
        валидный JSON вместо уговоров в промпте.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": think,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system:
            body["system"] = system
        if fmt is not None:
            body["format"] = fmt

        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            raise OllamaError(
                f"Ollama вернула {error.code}: {error.read()[:300]!r}"
            ) from error
        except (urllib.error.URLError, OSError) as error:
            raise OllamaError(f"Ollama недоступна на {self.host}: {error}") from error
        return (payload.get("response") or "").strip(), (time.perf_counter() - started) * 1e3

    def json(self, prompt: str, schema: dict[str, Any], **kwargs: Any) -> tuple[Any, float]:
        """Как generate, но с разбором JSON по схеме. Возвращает (объект, мс)."""
        raw, ms = self.generate(prompt, fmt=schema, **kwargs)
        try:
            return json.loads(raw), ms
        except json.JSONDecodeError:
            salvaged = _salvage_truncated(raw)
            if salvaged is not None:
                return salvaged, ms
            raise OllamaError(f"Не JSON в ответе модели: {raw[:200]!r}") from None

    def embed(
        self,
        inputs: str | Sequence[str],
        *,
        model: str | None = None,
        timeout: int = DEFAULT_REQUEST_TIMEOUT,
    ) -> list[list[float]]:
        """Векторизовать один или несколько текстов через `/api/embed`.

        Всегда возвращает СПИСОК векторов, даже на одну строку — вызывающему не надо
        разветвлять код на «один/много». Модель-эмбеддер отдельная от генеративной
        (`bge-m3`), но сервер тот же, поэтому клиент один.

        Пустые строки Ollama не любит (может вернуть меньше векторов, чем прислали), а
        нам нужна позиционная стыковка вход↔вектор для чанков. Поэтому пустые заменяем
        на один пробел: вектор выйдет вырожденный, но количество и порядок сохранятся.
        """
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        safe = [text if text.strip() else " " for text in items]
        body = {"model": model or embed_model(), "input": safe}
        request = urllib.request.Request(
            f"{self.host}/api/embed",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            raise OllamaError(
                f"Ollama /api/embed вернула {error.code}: {error.read()[:300]!r}"
            ) from error
        except (urllib.error.URLError, OSError) as error:
            raise OllamaError(f"Ollama недоступна на {self.host}: {error}") from error

        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(safe):
            raise OllamaError(
                f"Ожидалось {len(safe)} векторов, пришло "
                f"{len(vectors) if isinstance(vectors, list) else '?'}"
            )
        return [[float(x) for x in vec] for vec in vectors]


def _salvage_truncated(raw: str) -> Any | None:
    """Спасти то, что успело прийти, если ответ оборвался на полуслове.

    Модель пишет массив объектов, и при упоре в лимит токенов строка обрывается прямо
    внутри значения. Замерено на прогоне: 8 критериев из ~350 (около 2%) терялись
    молча — а каждый такой обрыв уносит найденные дефекты целиком, хотя первые элементы
    массива пришли полностью и они валидны.

    Отрезаем по последнему закрытому объекту в массиве и закрываем скобки. Если и это не
    разбирается — сдаёмся честно, вызывающий залогирует и пропустит критерий.

    Поднять лимит токенов недостаточно: обрыв станет реже, но не исчезнет, а терять
    находки из-за длины чужого обоснования нельзя.
    """
    end = raw.rfind("},")
    if end == -1:
        end = raw.rfind("}")
    if end != -1:
        candidate = raw[: end + 1]
        for suffix in ("]}", "}]}", "]}}"):
            try:
                return json.loads(candidate + suffix)
            except json.JSONDecodeError:
                continue

    # Оборвался ПЕРВЫЙ же элемент — закрывающей скобки в ответе нет вовсе. Спасать
    # нечего, но и валить критерий не за что: возвращаем пустой массив. Пропустить
    # находку хуже, чем выдумать, поэтому это честнее, чем гадать по обрывку.
    try:
        return json.loads(raw[: raw.index("[") + 1] + "]}")
    except (ValueError, json.JSONDecodeError):
        return None


class VllmError(RuntimeError):
    """Удалённый OpenAI/vLLM-compatible endpoint нарушил ожидаемый контракт."""


class _HttpResponse:
    def __init__(self, status: int, payload: bytes) -> None:
        self.status = status
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise VllmError(
                f"vLLM вернул HTTP {self.status}: {self._payload[:300]!r}"
            )

    def json(self) -> Any:
        return json.loads(self._payload.decode("utf-8"))


class _UrllibSession:
    """Минимальная session с отключёнными env proxy, совместимая с тестовым fake."""

    def __init__(self) -> None:
        self.trust_env = False
        self.headers: dict[str, str] = {}
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, url: str, *, timeout: tuple[int, int]) -> _HttpResponse:
        return self._request("GET", url, timeout=timeout[-1])

    def post(
        self,
        url: str,
        *,
        json: Mapping[str, Any],
        timeout: tuple[int, int],
    ) -> _HttpResponse:
        return self._request("POST", url, payload=json, timeout=timeout[-1])

    def _request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout: int,
    ) -> _HttpResponse:
        request = urllib.request.Request(
            url,
            method=method,
            data=(
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if payload is not None
                else None
            ),
            headers=self.headers,
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                return _HttpResponse(response.status, response.read())
        except urllib.error.HTTPError as exc:
            return _HttpResponse(exc.code, exc.read())
        except (urllib.error.URLError, OSError) as exc:
            raise VllmError(f"vLLM недоступен на {url}: {exc}") from exc


def normalize_messages(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Добавить базовый system prompt, не мутируя список вызывающего."""
    copied = [dict(message) for message in messages]
    if copied and copied[0].get("role") == "system":
        domain = copied[0].get("content", "")
        copied[0] = {
            "role": "system",
            "content": f"{DEFAULT_SYSTEM_PROMPT}\n\n{domain}".strip(),
        }
    else:
        copied.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    return copied


class VllmProvider:
    """OpenAI-compatible chat/embeddings provider без локального lifecycle."""

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        http: Any | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        if not self.base_url:
            raise VllmError("Для BEGOOD_LLM_PROVIDER=vllm требуется LLM_BASE_URL")
        if not self.api_key:
            raise VllmError("Для BEGOOD_LLM_PROVIDER=vllm требуется LLM_API_KEY")
        self.model = model or os.environ.get("BEGOOD_HEAVY_MODEL", "").strip() or None
        self.http = http or _UrllibSession()
        self.http.trust_env = False
        self.http.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )
        self._models: list[str] | None = None

    def list_models(self) -> list[str]:
        if self._models is None:
            response = self.http.get(f"{self.base_url}/models", timeout=(5, 30))
            response.raise_for_status()
            data = response.json()
            self._models = [
                str(item["id"])
                for item in data.get("data", [])
                if isinstance(item, dict) and item.get("id")
            ]
            if not self._models:
                raise VllmError("vLLM не вернул ни одной модели")
        return list(self._models)

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_VLLM_MAX_TOKENS,
        timeout: int = 900,
    ) -> dict[str, Any]:
        selected_model = model or self.model or self.list_models()[0]
        payload = {
            "model": selected_model,
            "messages": normalize_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        started = time.perf_counter()
        response = self.http.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            timeout=(10, timeout),
        )
        response.raise_for_status()
        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VllmError(f"Неожиданный ответ vLLM: {data}") from exc
        if not isinstance(content, str):
            raise VllmError(f"Неожиданный ответ vLLM: {data}")
        elapsed = time.perf_counter() - started
        return {
            "model": selected_model,
            "content": content,
            "usage": data.get("usage", {}) or {},
            "elapsed_seconds": round(elapsed, 3),
            "raw": data,
        }

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        think: bool = False,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_VLLM_MAX_TOKENS,
        fmt: str | dict[str, Any] | None = None,
        timeout: int = 900,
    ) -> tuple[str, float]:
        del think
        if fmt is not None:
            schema = json.dumps(fmt, ensure_ascii=False)
            prompt = (
                f"{prompt}\n\nВерни только JSON без markdown, строго по JSON Schema:\n{schema}"
            )
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        result = self.chat(
            messages,
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        return result["content"].strip(), result["elapsed_seconds"] * 1000

    def json(self, prompt: str, schema: dict[str, Any], **kwargs: Any) -> tuple[Any, float]:
        raw, ms = self.generate(prompt, fmt=schema, **kwargs)
        try:
            return json.loads(raw), ms
        except json.JSONDecodeError:
            salvaged = _salvage_truncated(raw)
            if salvaged is not None:
                return salvaged, ms
            raise VllmError(f"Не JSON в ответе модели: {raw[:200]!r}") from None

    def embed(
        self,
        inputs: str | Sequence[str],
        *,
        model: str | None = None,
        timeout: int = DEFAULT_REQUEST_TIMEOUT,
    ) -> list[list[float]]:
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        selected_model = model or os.environ.get("BEGOOD_EMBED_MODEL", "").strip()
        if not selected_model:
            raise VllmError(
                "Для BEGOOD_EMBED_PROVIDER=vllm требуется BEGOOD_EMBED_MODEL"
            )
        response = self.http.post(
            f"{self.base_url}/embeddings",
            json={"model": selected_model, "input": items},
            timeout=(10, timeout),
        )
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list):
            raise VllmError("vLLM /embeddings не вернул массив data")
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors = [item.get("embedding") for item in ordered]
        if len(vectors) != len(items) or any(not isinstance(vec, list) for vec in vectors):
            raise VllmError("vLLM /embeddings вернул неожиданное число векторов")
        return [[float(value) for value in vec] for vec in vectors]


class Client:
    """Совместимый фасад: generate/json и embed могут обслуживать разные provider-ы."""

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        *,
        generation: Any | None = None,
        embedding: Any | None = None,
    ) -> None:
        if generation is None:
            generation = (
                VllmProvider(model=model)
                if llm_provider() == "vllm"
                else OllamaProvider(model=model, host=host)
            )
        if embedding is None:
            embedding = (
                VllmProvider(model=model)
                if embed_provider() == "vllm"
                else OllamaProvider(model=model, host=host)
            )
        self._generation = generation
        self._embedding = embedding
        self.model = getattr(generation, "model", model)

    def generate(self, prompt: str, **kwargs: Any) -> tuple[str, float]:
        return self._generation.generate(prompt, **kwargs)

    def json(self, prompt: str, schema: dict[str, Any], **kwargs: Any) -> tuple[Any, float]:
        return self._generation.json(prompt, schema, **kwargs)

    def embed(self, inputs: str | Sequence[str], **kwargs: Any) -> list[list[float]]:
        return self._embedding.embed(inputs, **kwargs)


def list_models() -> list[str]:
    """Список моделей выбранного генеративного provider-а."""
    if llm_provider() == "vllm":
        return VllmProvider().list_models()
    return installed_models()


class session:
    """Контекст: поднять сервер, докачать модели, убить на выходе.

        with llm.session(models=["qwen3.5:35b"]) as client:
            answer, ms = client.generate("...")

    Сервер убивается ТОЛЬКО если поднимали его мы, поэтому запуск на машине с уже
    работающей Ollama ничего чужого не сломает.
    """

    def __init__(self, models: list[str] | None = None, model: str | None = None) -> None:
        configured_remote = os.environ.get("BEGOOD_HEAVY_MODEL", "").strip() or None
        selected = model or (
            models[0]
            if models and llm_provider() == "ollama"
            else (heavy_model() if llm_provider() == "ollama" else configured_remote)
        )
        self.models = models or ([selected] if selected else [])
        self.model = selected
        self.server: Server | None = None

    def __enter__(self) -> Client:
        generation: Any
        embedding: Any
        needs_ollama = llm_provider() == "ollama" or embed_provider() == "ollama"
        if needs_ollama:
            self.server = start()
        if llm_provider() == "ollama":
            assert self.server is not None
            assert self.model is not None
            ensure_model(self.model, host=self.server.host)
            generation = OllamaProvider(model=self.model, host=self.server.host)
        else:
            generation = VllmProvider(model=self.model)

        if embed_provider() == "ollama":
            assert self.server is not None
            ensure_model(embed_model(), host=self.server.host)
            embedding = OllamaProvider(model=self.model, host=self.server.host)
        else:
            embedding = VllmProvider(model=self.model)
        return Client(model=self.model, generation=generation, embedding=embedding)

    def __exit__(self, *exc: object) -> None:
        if self.server is not None:
            stop(self.server)
            self.server = None


def main() -> int:
    print(f"хост            {ollama_host()}")
    print(f"каталог моделей {ollama_models_dir()}")
    print(f"тяжёлая модель  {heavy_model()}")
    print(f"лёгкая модель   {light_model()}")
    print(f"уже запущена?   {is_up()}")

    with session() as client:
        print(f"\nмодели на сервере: {installed_models()}")
        answer, ms = client.generate(
            "Ответь одним словом: сколько будет два плюс два?", max_tokens=16
        )
        print(f"проверка связи: {answer!r} за {ms:.0f} мс")
    print("\nсервер остановлен (если поднимали мы)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
