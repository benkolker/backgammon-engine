# bgengine local analysis API (v1)

```powershell
.\.venv\Scripts\python.exe -m bgengine serve --port 8765
```

* Listens on **127.0.0.1 only** (not reachable from other machines).
* Stateless JSON over HTTP: `POST /v1/<operation>` with a JSON body; `GET /v1/health`.
* Errors: HTTP 400 `{"error": "..."}` for bad input, 500 for internal errors.
* Every response includes `api_version` and `elapsed_ms`.
* The same operations are available in-process: `bgengine.api.Api(Engine()).handle(op, request)`.

This is a local practice and analysis interface. It is **not** connected to
any gaming platform, and using it during live play on Backgammon-Cash.com is
against that platform's Terms of Service (see PLATFORM_POLICY.md).

## Common fields

| Field | Type | Meaning |
|---|---|---|
| `position` | string | gnubg Position ID, or 26 comma-separated integers (bgengine layout), from the view of the player on roll |
| `dice` | [int, int] | the roll, 1..6 each |
| `ply` | 0, 1, 2 | search depth (gnubg naming; default 1). Typical single-thread time per move decision on the reference laptop: 0-ply ~2 ms, 1-ply ~50 ms, 2-ply ~3 s |
| `cube` | object | `{"value": 1, "owner": "center"|"me"|"opp", "jacoby": false, "beavers": false}` |
| `match` | object or omitted | `{"length": 7, "score": [me, opp], "crawford": false, "post_crawford": false}`; omitted = money |

Probabilities are cumulative: `win_gammon` includes backgammons; all are for
the player on roll (for plays: the player who made the play).

## Operations

### `health`
`GET /v1/health` -> `{"ok": true, "model": "...", "bearoff": true}`

### `convert`
`{"position": "4HPwATDgc/ABMA"}` -> `{"position_id": "...", "text": "0,-2,...", "pips": [167, 167]}`

### `legal_moves`
`{"position": ID, "dice": [2, 1]}` -> `{"count": 15, "plays": [{"move": "13/11 6/5", "result_position_id": "..."}]}`

### `evaluate`
`{"position": ID, "ply": 1}` -> `{"probabilities": {...}, "cubeless_equity": 0.04}` (player on roll, before rolling)

### `analyze_move`
```json
{"position": "4HPwATDgc/ABMA", "dice": [3, 1], "ply": 1, "top": 5,
 "match": {"length": 7, "score": [2, 4]}}
```
Response:
```json
{"ply": 1, "scoring": "cubeless_money_equity", "legal_plays": 16,
 "plays": [{"rank": 1, "move": "8/5 6/5", "equity": 0.14, "diff": 0.0,
            "evaluated_at_ply": 1, "probabilities": {...}, "result_position_id": "..."}]}
```
In match play `scoring` is `match_equity_2mwc_minus_1` (match-winning chance
mapped to -1..+1, cube dead at its current value). Money play with
`cube.jacoby` true and a centred cube gives `money_cubeful_jacoby`.

HTTP 400 is also returned for a match longer than 25 points, a score at or
beyond the match length, a cube value that is not 1, 2, 4, ..., or a position
that cannot occur.

### `cube`
```json
{"position": ID, "ply": 1, "cube": {"value": 2, "owner": "me"}, "match": {"length": 7, "score": [4, 2]}}
```
Response: `no_double`, `double_take`, `double_pass` (points per game at the
current cube for money; match-winning chances for match play, see `units`),
`action` (e.g. `"double/take"`, `"too good to double"`, `"no cube (Crawford game)"`),
`should_double`, `should_take`, `beaver`, `probabilities`, `notes`.

## Example (PowerShell)

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/v1/analyze_move -ContentType application/json `
  -Body '{"position":"4HPwATDgc/ABMA","dice":[6,5],"ply":1,"top":3}'
```

## Accuracy notes

Recommendations come from the current champion network, plus exact bearoff
data in no-contact home-board endings. Cube numbers use Janowski's model, not
a learned cubeful evaluation. See BENCHMARKS.md for measured strength.
