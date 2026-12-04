import json
import os
import threading
import urllib.request

import pytest

from bgengine.engine import DEFAULT_MODEL

pytestmark = pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL), reason="no model")

START = "4HPwATDgc/ABMA"


@pytest.fixture(scope="module")
def api():
    from bgengine.api import Api
    from bgengine.engine import Engine
    return Api(Engine())


def test_operations(api):
    assert api.handle("health", {})["ok"]
    r = api.handle("legal_moves", {"position": START, "dice": [2, 1]})
    assert r["count"] == 15
    r = api.handle("analyze_move", {"position": START, "dice": [3, 1], "ply": 0, "top": 3})
    assert len(r["plays"]) == 3 and r["plays"][0]["diff"] == 0
    r = api.handle("cube", {"position": START, "ply": 0, "cube": {"jacoby": True}})
    assert r["action"] == "no double"
    r = api.handle("cube", {"position": START, "ply": 0, "match": {"length": 5, "score": [3, 2]}})
    assert r["units"] == "MWC"
    r = api.handle("convert", {"position": START})
    assert r["position_id"] == START and r["pips"] == [167, 167]
    r = api.handle("analyze_move", {"position": START, "dice": [6, 4], "ply": 0,
                                    "match": {"length": 7, "score": [5, 5]}})
    assert r["scoring"].startswith("match")


def test_errors(api):
    from bgengine.api import ApiError
    for op, req in [("analyze_move", {"position": START}), ("cube", {}),
                    ("legal_moves", {"position": "nonsense!!", "dice": [1, 2]}),
                    ("evaluate", {"position": START, "ply": 7}), ("nope", {})]:
        with pytest.raises(ApiError):
            api.handle(op, req)


def test_http_roundtrip(api):
    from http.server import ThreadingHTTPServer
    from bgengine.api import make_handler
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(api))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/analyze_move",
                                     data=json.dumps({"position": START, "dice": [5, 2], "ply": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.load(urllib.request.urlopen(req))
        assert out["legal_plays"] > 0
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/v1/cube", data=b"{}")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        srv.shutdown()
