"""Local analysis API: plain functions over JSON-able dicts, plus a localhost HTTP server.

    python -m bgengine serve [--port 8765] [--model path]

Binds to 127.0.0.1 only. Stateless: every request carries the full position.
See API.md for the request/response schema. This is a local analysis tool; it
has no connection to any gaming platform (see PLATFORM_POLICY.md).
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .board import pip_counts, validate
from .cube import CubeState, CENTER, ME, OPP
from .movegen import legal_moves
from .posid import parse_position, to_position_id, to_text

API_VERSION = "1"


class ApiError(ValueError):
    pass


def _position(req):
    if "position" not in req:
        raise ApiError("missing 'position' (gnubg Position ID or 26 comma-separated integers)")
    try:
        b = parse_position(str(req["position"]))
        validate(b)
    except Exception as e:
        raise ApiError(f"bad position: {e}")
    return b


def _dice(req):
    d = req.get("dice")
    if not (isinstance(d, (list, tuple)) and len(d) == 2 and all(isinstance(x, int) and 1 <= x <= 6 for x in d)):
        raise ApiError("'dice' must be two integers 1..6")
    return int(d[0]), int(d[1])


def _cube_state(req):
    c = req.get("cube", {}) or {}
    owner = {"center": CENTER, "me": ME, "opp": OPP}.get(c.get("owner", "center"))
    if owner is None:
        raise ApiError("cube.owner must be center, me or opp")
    kw = dict(value=int(c.get("value", 1)), owner=owner, jacoby=bool(c.get("jacoby", False)),
              beavers=bool(c.get("beavers", False)))
    m = req.get("match")
    if m:
        length = int(m["length"])
        kw.update(match_length=length, my_away=length - int(m["score"][0]), opp_away=length - int(m["score"][1]),
                  crawford=bool(m.get("crawford", False)), post_crawford=bool(m.get("post_crawford", False)))
    try:
        return CubeState(**kw)
    except ValueError as e:
        raise ApiError(str(e))


def _ply(req, default=1):
    p = int(req.get("ply", default))
    if p not in (0, 1, 2):
        raise ApiError("ply must be 0, 1 or 2")
    return p


def _probs(p):
    return {"win": round(float(p[0]), 5), "win_gammon": round(float(p[1]), 5),
            "win_backgammon": round(float(p[2]), 5), "lose_gammon": round(float(p[3]), 5),
            "lose_backgammon": round(float(p[4]), 5)}


class Api:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()  # Numba code is thread-safe, but keep request order simple

    def handle(self, op, req):
        t = time.perf_counter()
        fn = {"health": self.health, "legal_moves": self.legal, "analyze_move": self.analyze_move,
              "cube": self.cube, "evaluate": self.evaluate, "convert": self.convert}.get(op)
        if fn is None:
            raise ApiError(f"unknown operation '{op}'")
        with self.lock:
            out = fn(req or {})
        out["api_version"] = API_VERSION
        out["elapsed_ms"] = round(1000 * (time.perf_counter() - t), 2)
        return out

    def health(self, req):
        return {"ok": True, "model": self.engine.model_path,
                "bearoff": self.engine.bearoff is not None}

    def convert(self, req):
        b = _position(req)
        mp, op = pip_counts(b)
        return {"position_id": to_position_id(b), "text": to_text(b), "pips": [int(mp), int(op)]}

    def legal(self, req):
        from .engine import hit_marks
        b = _position(req)
        d1, d2 = _dice(req)
        boards, moves = legal_moves(b, d1, d2)
        return {"count": len(boards),
                "plays": [{"move": hit_marks(b, m), "result_position_id": to_position_id(x)}
                          for x, m in zip(boards, moves)]}

    def evaluate(self, req):
        b = _position(req)
        ply = _ply(req)
        p = self.engine.evaluate(b, ply)
        from .nn import equity
        return {"ply": ply, "probabilities": _probs(p), "cubeless_equity": round(float(equity(p)), 5)}

    def analyze_move(self, req):
        b = _position(req)
        d1, d2 = _dice(req)
        ply = _ply(req)
        top = int(req.get("top", 5))
        cs = _cube_state(req)
        cands = self.engine.analyze_move(b, d1, d2, ply=ply, cube_state=cs)
        best = cands[0].equity
        scoring = ("match_equity_2mwc_minus_1" if cs.is_match else
                   "money_cubeful_jacoby" if cs.jacoby and cs.owner == CENTER else "cubeless_money_equity")
        return {"ply": ply, "scoring": scoring,
                "legal_plays": len(cands),
                "plays": [{"rank": i + 1, "move": c.text, "equity": round(c.equity, 5),
                           "diff": round(c.equity - best, 5), "evaluated_at_ply": c.ply,
                           "probabilities": _probs(c.probs),
                           "result_position_id": to_position_id(c.board)}
                          for i, c in enumerate(cands[:top])]}

    def cube(self, req):
        b = _position(req)
        ply = _ply(req)
        cs = _cube_state(req)
        p, d = self.engine.cube(b, cs, ply=ply)
        return {"ply": ply, "probabilities": _probs(p), "units": d.units,
                "no_double": round(d.nd, 5), "double_take": round(d.dt, 5), "double_pass": round(d.dp, 5),
                "action": d.action, "should_double": bool(d.double), "should_take": bool(d.take),
                "beaver": bool(d.beaver), "notes": d.notes,
                "method": "Janowski cube-efficiency model on cubeless network probabilities"}


def make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health", "/v1/health"):
                return self._send(200, api.handle("health", {}))
            self._send(404, {"error": "use POST /v1/<operation>"})

        def do_POST(self):
            op = self.path.strip("/").split("/")[-1]
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 100_000:
                    raise ApiError("request too large")
                req = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, api.handle(op, req))
            except (ApiError, json.JSONDecodeError, KeyError, TypeError) as e:
                self._send(400, {"error": str(e)})
            except Exception as e:  # never leak a stack trace, never die
                self._send(500, {"error": f"internal error: {type(e).__name__}"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def serve(engine, port=8765):
    api = Api(engine)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(api))
    print(f"bgengine API v{API_VERSION} on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
