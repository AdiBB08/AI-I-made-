# Legacy Python Tetris prototype

This is a historical game-specific DSL prototype, not source for the native
EvoLang compiler. `games/tetris.evoconf` specifies the board, pieces, controls,
and events; a Python interpreter turns it into an HTML game.

From `evolve_p0`, run:

```powershell
..\.venv\Scripts\python.exe -m evolang.game check ..\games\tetris.evoconf
..\.venv\Scripts\python.exe -m evolang.game build ..\games\tetris.evoconf --output ..\games\tetris.html
```

The generated page runs locally in a browser and needs no server or external
assets. It remains separate from the native EvoLang language under
`evolang_native` and is retained only as a prototype reference.
