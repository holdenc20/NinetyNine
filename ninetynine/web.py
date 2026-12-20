"""The game in a browser: a small local server over one `Session`.

It listens on this computer only. The page holds no rules and no secrets; it
draws the state it is sent and asks for moves, which are checked here.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .game import DEFAULT_TARGET, IllegalMove
from .session import Session

STATIC = Path(__file__).with_name("static")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/game.js": ("game.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
MAX_BODY = 10_000
LOCAL_HOSTS = ("127.0.0.1", "localhost")


class BadRequest(ValueError):
    pass


class Game:
    """The match being played, guarded so that requests take turns."""

    def __init__(self, session: Session | None = None) -> None:
        self.session = session
        self.lock = threading.Lock()

    def handle(self, action: str, data: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if action == "state":
                return self._state()
            if action == "new":
                self.session = self._new(data)
                return self._state()
            session = self.session
            if session is None:
                raise IllegalMove("Start a game first.")
            # A request made from an old state, such as a second tab or a double
            # click, changes nothing and gets the current state back.
            if data.get("version", session.version) != session.version:
                return self._state()
            if action == "bid":
                cards = data.get("cards")
                if not isinstance(cards, list) or any(type(card) is not int for card in cards):
                    raise BadRequest("cards must be a list of numbers")
                session.bid(cards)
            elif action == "play":
                if type(data.get("card")) is not int:
                    raise BadRequest("card must be a number")
                session.play(data["card"])
            elif action == "advance":
                session.advance()
            elif action == "next":
                session.next_hand()
            elif action == "hint":
                return {"hint": session.hint()}
            return self._state()

    def _state(self) -> dict[str, Any]:
        return {"game": self.session and self.session.state()}

    def _new(self, data: dict[str, Any]) -> Session:
        opponents = data.get("opponents", ["medium", "medium"])
        target = data.get("target", DEFAULT_TARGET)
        seed = data.get("seed")
        if not isinstance(opponents, list) or any(not isinstance(o, str) for o in opponents):
            raise BadRequest("opponents must be a list of levels")
        if type(target) is not int or (seed is not None and type(seed) is not int):
            raise BadRequest("target and seed must be numbers")
        try:
            return Session(opponents, target, seed)
        except ValueError as error:
            raise BadRequest(str(error)) from None


ACTIONS = frozenset({"new", "bid", "play", "advance", "next", "hint"})


class Handler(BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"
    # Don't wait forever on a connection that stops halfway through a request.
    timeout = 60

    def do_GET(self) -> None:
        if not self._local():
            return
        path = urlsplit(self.path).path
        if path == "/api/state":
            self._json(HTTPStatus.OK, self.server.game.handle("state", {}))
        elif path in FILES:
            name, kind = FILES[path]
            self._send(HTTPStatus.OK, (STATIC / name).read_bytes(), kind)
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:
        if not self._local():
            return
        # An unread body would be taken for the next request, so every refusal
        # before it is read also closes the connection.
        kind = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        length = self.headers.get("Content-Length", "")
        if kind != "application/json":
            self._refuse(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
            return
        if not length.isascii() or not length.isdigit() or int(length) > MAX_BODY:
            self._refuse(HTTPStatus.BAD_REQUEST, "Bad request length.")
            return
        body = self.rfile.read(int(length))
        action = urlsplit(self.path).path.replace("/api/", "", 1)
        if action not in ACTIONS:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        try:
            data = json.loads(body or b"{}")
            if not isinstance(data, dict):
                raise BadRequest("Send a JSON object.")
            self._json(HTTPStatus.OK, self.server.game.handle(action, data))
        except IllegalMove as error:
            self._json(HTTPStatus.CONFLICT, {"error": str(error)})
        except (ValueError, RecursionError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    def _local(self) -> bool:
        """Turn away requests that another website's page sent through the browser.

        Such a page can reach this server, but not while naming it as both the
        host and the origin.
        """
        port = self.server.server_address[1]
        allowed = {f"{host}:{port}" for host in LOCAL_HOSTS}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in allowed and (
            origin is None or origin in {f"http://{host}" for host in allowed}
        ):
            return True
        self._refuse(HTTPStatus.FORBIDDEN, "This game only answers to this computer.")
        return False

    def _refuse(self, status: HTTPStatus, message: str) -> None:
        self.close_connection = True
        self._json(status, {"error": message})

    def _json(self, status: HTTPStatus, data: dict[str, Any]) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0, session: Session | None = None) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.game = Game(session)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"


def run(port: int, open_browser: bool, session: Session | None = None) -> int:
    try:
        server = Server(port, session)
    except OSError as error:
        print(f"Can't use port {port}: {error.strerror}. Try another with --port.")
        return 1
    with server:
        print(f"Ninety-Nine is running at {server.url}\nPress Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
    return 0
