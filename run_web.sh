#!/bin/sh
#
# Запуск приложения одной командой.
#
#   ./run_web.sh                  бэкенд + Vite (режим разработки)
#   ./run_web.sh --build          собрать SPA и отдавать её самим бэкендом
#   ./run_web.sh --port 3000      порт фронтенда
#   ./run_web.sh --backend-port 8080
#
# Приоритет настроек: аргумент командной строки > переменная окружения > значение по
# умолчанию. Переменные: BEGOOD_PORT (бэкенд), BEGOOD_FRONTEND_PORT (Vite).
#
# Два процесса, один Ctrl+C. `trap cleanup INT TERM EXIT` гарантирует, что при любом
# выходе — по Ctrl+C, по ошибке или штатном — оба процесса будут остановлены. Без этого
# бэкенд остаётся висеть на порту, и следующий запуск падает с «address already in use»,
# причём в самый неподходящий момент.

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
FRONTEND_DIR="$ROOT/webapp/frontend"

BACKEND_PORT=${BEGOOD_PORT:-8002}
FRONTEND_PORT=${BEGOOD_FRONTEND_PORT:-5173}
BUILD=0
MODEL=''

#: Сколько секунд ждём, пока бэкенд начнёт отвечать. Он читает и валидирует справочник
#: на старте, так что «мгновенно» — это не про него.
STARTUP_TIMEOUT=30

usage() {
    cat <<'EOF'
Использование: run_web.sh [опции]

  --port PORT           порт фронтенда (по умолчанию 5173)
  --backend-port PORT   порт бэкенда (по умолчанию 8002)
  --model MODEL         модель тяжёлого тира (rag-heavy) и советника подсказок —
                        задаёт BEGOOD_HEAVY_MODEL; иначе дефолт qwen3.5:35b
  --build               собрать SPA и отдавать её бэкендом, без Vite
  -h, --help            эта справка
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --port)
            [ $# -ge 2 ] || { echo "run_web.sh: --port требует значение" >&2; exit 2; }
            FRONTEND_PORT=$2
            shift 2
            ;;
        --backend-port)
            [ $# -ge 2 ] || { echo "run_web.sh: --backend-port требует значение" >&2; exit 2; }
            BACKEND_PORT=$2
            shift 2
            ;;
        --model)
            [ $# -ge 2 ] || { echo "run_web.sh: --model требует значение" >&2; exit 2; }
            MODEL=$2
            shift 2
            ;;
        --build)
            BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "run_web.sh: неизвестный аргумент «$1»" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Флаг > env. `--model` задаёт модель тяжёлого тира (`rag-heavy`) и LLM-советника
# подсказок разом — обе читают `BEGOOD_HEAVY_MODEL`. Без него действует env, а без env —
# дефолт `qwen3.5:35b`, которого на машине может не быть.
if [ -n "$MODEL" ]; then
    export BEGOOD_HEAVY_MODEL="$MODEL"
fi

BACKEND_PID=''
VITE_PID=''

cleanup() {
    # Снимаем ловушку первым делом: без этого kill ниже повторно входит в cleanup
    # через EXIT и мы получаем рекурсию на выходе.
    trap - INT TERM EXIT
    if [ -n "$VITE_PID" ]; then
        kill "$VITE_PID" 2>/dev/null || true
    fi
    if [ -n "$BACKEND_PID" ]; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

require() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "run_web.sh: не найден «$1». $2" >&2
        exit 1
    }
}

require uv "Установка: https://docs.astral.sh/uv/getting-started/installation/"

echo "==> Синхронизация зависимостей Python"
(cd "$ROOT" && uv sync)

PY="$ROOT/.venv/bin/python"

# Какую LLM-модель РЕАЛЬНО возьмут тяжёлый тир (`rag-heavy`) и советник подсказок, и есть
# ли она в Ollama. Без этого `ensure_model` молча качает дефолтную `qwen3.5:35b`, а уже
# скачанная модель (напр. 122B под другим тегом) остаётся в стороне — ровно та ловушка,
# ради которой этот вывод и добавлен.
llm_summary() {
    "$PY" - <<'PYEOF'
try:
    from protocol_quality.heavy import llm_client as l
    prov = l.llm_provider()
    hm, em = l.heavy_model(), l.embed_model()
    print(f"==> LLM: провайдер={prov}, тяжёлая модель={hm}, эмбеддер={em}")
    if prov == "ollama":
        if l.is_up():
            have = set(l.installed_models())
            missing = [m for m in (hm, em) if m and m not in have and f"{m}:latest" not in have]
            if missing:
                print("    ВНИМАНИЕ: нет в Ollama и будут СКАЧАНЫ:", ", ".join(missing))
                print("    Если модель уже скачана под другим именем — задай точный тег:")
                print("      ./run_web.sh --model <тег из `ollama list`>")
            else:
                print(f"    Модели на месте ({l.ollama_host()}).")
        else:
            print("    Ollama не запущена — поднимется сама, каталог моделей:", l.ollama_models_dir())
            print("    (модель из ~/.ollama не подхватится, если её нет в этом каталоге —")
            print("     запусти Ollama заранее или задай OLLAMA_MODELS=~/.ollama)")
    else:
        import os
        print("    Удалённый vLLM: LLM_BASE_URL=" + (os.environ.get("LLM_BASE_URL") or "(НЕ ЗАДАН!)"))
except Exception as exc:
    print("    (конфиг LLM прочитать не удалось:", exc, ")")
PYEOF
}

echo
llm_summary || true
echo

# Ждём, пока бэкенд ОТВЕТИТ, а не просто «поспим и понадеемся». Опрашивается настоящая
# ручка API: TCP-порт открывается раньше, чем загружается и валидируется справочник, и
# Vite, стартовавший в этом промежутке, отправит первый /api/bootstrap в пустоту.
wait_for_backend() {
    waited=0
    while [ "$waited" -lt "$STARTUP_TIMEOUT" ]; do
        if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
            echo "run_web.sh: бэкенд завершился при запуске — см. сообщения выше" >&2
            return 1
        fi
        if "$PY" - "$BACKEND_PORT" <<'PYEOF' >/dev/null 2>&1
import sys, urllib.request
urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/api/bootstrap", timeout=1)
PYEOF
        then
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    echo "run_web.sh: бэкенд не ответил на порту $BACKEND_PORT за ${STARTUP_TIMEOUT}с" >&2
    return 1
}


load_nvm_if_needed() {
    if ! command -v npm >/dev/null 2>&1; then
        if [ -s "$HOME/.nvm/nvm.sh" ]; then
            . "$HOME/.nvm/nvm.sh"
        fi
    fi
}

install_node_modules() {
    load_nvm_if_needed

    require npm "Установите Node.js 18+: https://nodejs.org/"
    if [ ! -d "$FRONTEND_DIR/node_modules" ]; then
        echo "==> Установка зависимостей фронтенда"
        (cd "$FRONTEND_DIR" && npm install)
    fi
}

if [ "$BUILD" -eq 1 ]; then
    install_node_modules
    echo "==> Сборка SPA"
    (cd "$FRONTEND_DIR" && npm run build)

    echo
    echo "  Приложение: http://127.0.0.1:$BACKEND_PORT"
    echo
    # В foreground: единственный процесс, и Ctrl+C останавливает именно его.
    (cd "$ROOT" && uv run begood-web --port "$BACKEND_PORT")
    exit 0
fi

echo "==> Запуск бэкенда на порту $BACKEND_PORT"
(cd "$ROOT" && uv run begood-web --port "$BACKEND_PORT") &
BACKEND_PID=$!

wait_for_backend

install_node_modules

echo
echo "  Приложение: http://127.0.0.1:$FRONTEND_PORT"
echo "  API:        http://127.0.0.1:$BACKEND_PORT/api"
echo "  Документация API: http://127.0.0.1:$BACKEND_PORT/docs"
echo
echo "  Ctrl+C останавливает оба процесса."
echo

# BACKEND_PORT читается в vite.config.ts и подставляется в цель прокси /api. Именно
# поэтому порт бэкенда можно менять, не редактируя ни одного файла с кодом.
#
# --strictPort намеренно: если 5173 занят, Vite по умолчанию молча возьмёт следующий
# свободный порт, и напечатанный выше адрес окажется неверным. Явная ошибка честнее.
BACKEND_PORT="$BACKEND_PORT" \
    sh -c "cd '$FRONTEND_DIR' && exec npm run dev -- --port '$FRONTEND_PORT' --strictPort" &
VITE_PID=$!

# Ждём Vite: он в этом режиме главный процесс, и его завершение означает конец работы.
wait "$VITE_PID"
