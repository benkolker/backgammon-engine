# Known limitations (v0.1)

- The neural net is TD-Gammon-sized and lightly trained so far (tens of thousands of games). It beats the heuristic bot but has not yet been shown to beat gnubg.
- 1-ply search exists but has not been benchmarked yet; there's no 2-ply search and no rollouts.
- No doubling cube, no match play: games are cubeless money games, scored 1/2/3.
- No bear-off databases.
- Python move generation is ~100 games/s per core, too slow for large-scale self-play.
- The terminal `play` command is minimal: there's no undo, no cube, and the bot's moves are shown in its own point numbering.
- gnubg is used as a reference opponent through its Python bindings (GPL-3); if you distribute builds, keep it an optional, separately installed dependency.
