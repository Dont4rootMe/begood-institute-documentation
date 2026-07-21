"""Entry point: `python -m webapp.server` or the `begood-web` console script.

Precedence for every option is CLI > environment > default. The environment layer is
`webapp.settings`, so an operator can set `BEGOOD_PORT` for a session and still override
it once with `--port` — the flag wins because it is the more specific, more recent
statement of intent.
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

from webapp import settings

#: Import string rather than an app object, because `--reload` requires one: uvicorn's
#: reloader re-imports the application in a fresh worker process and cannot pickle an
#: already-constructed FastAPI instance.
APP_FACTORY = "webapp.app:create_app"


def build_parser() -> argparse.ArgumentParser:
    """CLI definition. Defaults are read from settings so `--help` shows the values
    that would actually be used, including any set in the environment."""
    parser = argparse.ArgumentParser(
        prog="begood-web",
        description="Сервер контроля качества медицинской документации.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"Адрес прослушивания (по умолчанию {settings.host()}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Порт (по умолчанию {settings.port()}).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Перезапускать сервер при изменении кода (для разработки).",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Уровень логирования uvicorn (по умолчанию info).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the server. Returns a process exit code."""
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    uvicorn.run(
        APP_FACTORY,
        factory=True,
        host=args.host if args.host is not None else settings.host(),
        port=args.port if args.port is not None else settings.port(),
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
