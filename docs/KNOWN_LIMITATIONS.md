# Known limitations (v0.1)

- The neural net is TD-Gammon-sized and lightly trained so far (tens of thousands of games). It beats the heuristic bot but has not yet been shown to beat gnubg.
- 1-ply search exists but has not been benchmarked yet; there's no 2-ply search and no rollouts.
- Doubling cube: money play only. No match play (match equity table, Crawford) yet, no Jacoby rule, no beavers.
- Cube decisions come from the net's learned probabilities through Janowski's formula (as gnubg does), not from a learned cube output. They are only as good as the probabilities: the best local net still loses −0.51 ppg to gnubg 0-ply with the cube.
- No bear-off databases.
- Python move generation is ~100 games/s per core, too slow for large-scale self-play.
- The terminal `play` command is minimal: there's no undo, no cube, and the bot's moves are shown in its own point numbering.
- gnubg is used as a reference opponent through its Python bindings (GPL-3); if you distribute builds, keep it an optional, separately installed dependency.
