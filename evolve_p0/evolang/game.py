"""Parser and browser runtime for the first EvoLang game profile: Tetris."""

import argparse
from dataclasses import dataclass
import html
import json
from pathlib import Path
import re


PIECES = {"I", "O", "T", "L", "J", "S", "Z"}
CONTROLS = {"left", "right", "rotate", "soft_drop", "hard_drop"}
PIECE_CELLS = {
    "I": [[0, 1], [1, 1], [2, 1], [3, 1]],
    "O": [[1, 0], [2, 0], [1, 1], [2, 1]],
    "T": [[1, 0], [0, 1], [1, 1], [2, 1]],
    "L": [[2, 0], [0, 1], [1, 1], [2, 1]],
    "J": [[0, 0], [0, 1], [1, 1], [2, 1]],
    "S": [[1, 0], [2, 0], [0, 1], [1, 1]],
    "Z": [[0, 0], [1, 0], [1, 1], [2, 1]],
}


@dataclass(frozen=True)
class GameSpec:
    name: str
    width: int = 10
    height: int = 20
    pieces: tuple[str, ...] = tuple("IOTLJSZ")
    controls: tuple[str, ...] = ("left", "right", "rotate", "soft_drop", "hard_drop")
    score_per_row: int = 100
    rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("tick", ("gravity_step down",)),
        ("piece_landed", ("lock active_piece", "clear completed_rows",
                           "score cleared_rows", "spawn next_piece", "game_over_if_blocked")),
    )


def parse_game_text(source: str) -> GameSpec:
    lines = [(n, line.split("#", 1)[0].strip())
             for n, line in enumerate(source.splitlines(), 1)]
    lines = [(n, line) for n, line in lines if line]
    if len(lines) < 2:
        raise ValueError("EvoLang-Spielbeschreibung ist leer oder unvollständig")
    header = re.fullmatch(r"game\s+([A-Za-z_][A-Za-z_0-9]*)\s*\{", lines[0][1])
    if not header:
        raise ValueError(f"Zeile {lines[0][0]}: erwartet 'game NAME {{'")
    if lines[-1][1] != "}":
        raise ValueError(f"Zeile {lines[-1][0]}: erwartet schließende Klammer '}}'")

    values = {}
    rules = {}
    active_event = None
    event_actions = []
    for line_no, line in lines[1:-1]:
        if active_event is not None:
            if line == "}":
                if not event_actions:
                    raise ValueError(f"Zeile {line_no}: Ereignis '{active_event}' braucht Anweisungen")
                rules[active_event] = tuple(event_actions)
                active_event = None
                event_actions = []
            elif line in {"gravity_step down", "lock active_piece", "clear completed_rows",
                          "score cleared_rows", "spawn next_piece", "game_over_if_blocked"}:
                event_actions.append(line)
            else:
                raise ValueError(f"Zeile {line_no}: unbekannte Spielanweisung: {line}")
            continue
        if match := re.fullmatch(r"on\s+(tick|piece_landed)\s*\{", line):
            active_event = match.group(1)
            if active_event in rules:
                raise ValueError(f"Zeile {line_no}: Ereignis '{active_event}' wurde mehrfach gesetzt")
            continue
        match = re.fullmatch(r"board\s+width\s+(\d+)\s*,\s*height\s+(\d+)", line)
        if match:
            key, value = "board", (int(match.group(1)), int(match.group(2)))
        elif match := re.fullmatch(r"piece\s+shapes\s*\[([A-Z, ]+)\]", line):
            key, value = "pieces", tuple(x.strip() for x in match.group(1).split(","))
        elif match := re.fullmatch(r"controls\s+([a-z_, ]+)", line):
            key, value = "controls", tuple(x.strip() for x in match.group(1).split(","))
        elif match := re.fullmatch(r"score\s+(\d+)\s+per\s+cleared_row", line):
            key, value = "score", int(match.group(1))
        else:
            raise ValueError(f"Zeile {line_no}: unbekannte Tetris-Anweisung: {line}")
        if key in values:
            raise ValueError(f"Zeile {line_no}: '{key}' wurde mehrfach gesetzt")
        values[key] = value

    if active_event is not None:
        raise ValueError(f"Ereignis '{active_event}' wurde nicht geschlossen")

    width, height = values.get("board", (10, 20))
    if not 6 <= width <= 30 or not 10 <= height <= 40:
        raise ValueError("Brettgröße muss 6–30 Spalten und 10–40 Zeilen haben")
    pieces = values.get("pieces", tuple("IOTLJSZ"))
    if not pieces or len(set(pieces)) != len(pieces) or set(pieces) - PIECES:
        raise ValueError("piece shapes muss gültige, eindeutige Tetris-Figuren enthalten")
    controls = values.get("controls", tuple(CONTROLS))
    if not controls or len(set(controls)) != len(controls) or set(controls) - CONTROLS:
        raise ValueError("controls enthält unbekannte oder doppelte Steuerungen")
    score = values.get("score", 100)
    if score < 0:
        raise ValueError("Punkte pro Reihe dürfen nicht negativ sein")
    expected_rules = {
        "tick": ("gravity_step down",),
        "piece_landed": ("lock active_piece", "clear completed_rows", "score cleared_rows",
                         "spawn next_piece", "game_over_if_blocked"),
    }
    for event, actions in expected_rules.items():
        if event in rules and rules[event] != actions:
            raise ValueError(f"Ereignis '{event}' braucht die Anweisungen: {'; '.join(actions)}")
    rules.setdefault("tick", expected_rules["tick"])
    rules.setdefault("piece_landed", expected_rules["piece_landed"])
    return GameSpec(header.group(1), width, height, pieces, controls, score,
                    tuple((event, actions) for event, actions in rules.items()))


def parse_game_file(path: str | Path) -> GameSpec:
    path = Path(path)
    try:
        return parse_game_text(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Kann EvoLang-Spielbeschreibung nicht lesen: {path}: {exc}") from exc


HTML_TEMPLATE = r'''<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ — EvoLang Tetris</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;background:#10131b;color:#edf2ff;font:16px system-ui;display:grid;place-items:center}
main{display:flex;gap:24px;align-items:flex-start;padding:24px}canvas{background:#090b11;border:2px solid #66708a;border-radius:8px;max-height:85vh;max-width:70vw}
aside{width:190px}h1{font-size:1.4rem;margin-top:0}.score{font-size:1.2rem;color:#9be7c4}button{padding:10px 14px;border:0;border-radius:6px;background:#86a8ff;color:#111827;font-weight:700;cursor:pointer}
.help{color:#b8c0d4;line-height:1.6;font-size:.92rem}@media(max-width:650px){main{gap:12px;padding:10px}aside{width:130px;font-size:.85rem}}
</style>
</head>
<body><main><canvas id="board" aria-label="Tetris-Spielbrett"></canvas><aside>
<h1>__TITLE__</h1><p class="score">Punkte: <span id="score">0</span></p><p id="state">Spiele bereit</p>
<button id="restart">Neustart</button><p class="help">← → bewegen<br>↑ drehen<br>↓ schneller fallen<br>Leertaste: fallen lassen<br>Enter: Neustart</p>
<p class="help">Reihe = __ROW_SCORE__ Punkte</p></aside></main>
<script>
"use strict";
const COLS=__COLS__, ROWS=__ROWS__, CELL=30, ROW_SCORE=__ROW_SCORE__;
const NAMES=__PIECES__, CONTROLS=__CONTROLS__, RULES=__RULES__;
const FORMS=__FORMS__;
const canvas=document.getElementById("board"), ctx=canvas.getContext("2d");
canvas.width=COLS*CELL; canvas.height=ROWS*CELL;
const colors={I:"#4dd0e1",O:"#ffd54f",T:"#ba68c8",L:"#ff8a65",J:"#64b5f6",S:"#81c784",Z:"#e57373"};
let grid, current, score, over, timer;
function newPiece(){const type=NAMES[Math.floor(Math.random()*NAMES.length)];return {type,cells:FORMS[type].map(([x,y])=>[x,y]),x:Math.floor(COLS/2)-2,y:0};}
function collides(piece,dx=0,dy=0,cells=piece.cells){return cells.some(([x,y])=>{const px=piece.x+x+dx,py=piece.y+y+dy;return px<0||px>=COLS||py>=ROWS||(py>=0&&grid[py][px]);});}
function paintCell(x,y,color){ctx.fillStyle=color;ctx.fillRect(x*CELL+1,y*CELL+1,CELL-2,CELL-2);}
function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);for(let y=0;y<ROWS;y++)for(let x=0;x<COLS;x++)if(grid[y][x])paintCell(x,y,grid[y][x]);
 for(const [x,y] of current.cells)if(current.y+y>=0)paintCell(current.x+x,current.y+y,colors[current.type]);
 ctx.strokeStyle="#252b39";ctx.lineWidth=1;for(let x=0;x<=COLS;x++){ctx.beginPath();ctx.moveTo(x*CELL,0);ctx.lineTo(x*CELL,canvas.height);ctx.stroke();}for(let y=0;y<=ROWS;y++){ctx.beginPath();ctx.moveTo(0,y*CELL);ctx.lineTo(canvas.width,y*CELL);ctx.stroke();}}
function runEvent(name){let cleared=0,invalidLock=false;for(const action of RULES[name]||[]){switch(action){
 case "gravity_step down":if(!collides(current,0,1))current.y++;else runEvent("piece_landed");break;
 case "lock active_piece":for(const [x,y] of current.cells){const py=current.y+y;if(py<0)invalidLock=true;else grid[py][current.x+x]=colors[current.type];}break;
 case "clear completed_rows":{const kept=grid.filter(row=>row.some(cell=>!cell));cleared=ROWS-kept.length;if(cleared)grid=Array(cleared).fill(null).map(()=>Array(COLS).fill(0)).concat(kept);break;}
 case "score cleared_rows":if(cleared){score+=cleared*ROW_SCORE;document.getElementById("score").textContent=score;}break;
 case "spawn next_piece":current=newPiece();break;
 case "game_over_if_blocked":if(invalidLock||collides(current)){finish();return;}break;
 }}draw();}
function land(){runEvent("piece_landed");}
function finish(){over=true;clearInterval(timer);document.getElementById("state").textContent="Spiel beendet — Enter oder Neustart";}
function tick(){if(over)return;runEvent("tick");}
function move(dx){if(!over&&!collides(current,dx,0))current.x+=dx;draw();}
function rotate(){if(over||!CONTROLS.includes("rotate"))return;const rotated=current.cells.map(([x,y])=>[2-y,x]);const minX=Math.min(...rotated.map(c=>c[0])),minY=Math.min(...rotated.map(c=>c[1]));const normalized=rotated.map(([x,y])=>[x-minX,y-minY]);for(const kick of [0,-1,1,-2,2])if(!collides(current,kick,0,normalized)){current.x+=kick;current.cells=normalized;break;}draw();}
function hardDrop(){if(over)return;while(!collides(current,0,1))current.y++;land();}
function start(){clearInterval(timer);grid=Array(ROWS).fill(null).map(()=>Array(COLS).fill(0));score=0;over=false;current=newPiece();document.getElementById("score").textContent="0";document.getElementById("state").textContent="Spiele bereit";draw();timer=setInterval(tick,550);}
document.addEventListener("keydown",e=>{const k=e.key.toLowerCase();if(k==="enter"&&over){start();return;}if(["arrowleft","arrowright","arrowup","arrowdown"," "].includes(k))e.preventDefault();if(CONTROLS.includes("left")&&(k==="arrowleft"||k==="a"))move(-1);if(CONTROLS.includes("right")&&(k==="arrowright"||k==="d"))move(1);if(CONTROLS.includes("rotate")&&(k==="arrowup"||k==="w"||k==="x"))rotate();if(CONTROLS.includes("soft_drop")&&(k==="arrowdown"||k==="s"))tick();if(CONTROLS.includes("hard_drop")&&k===" ")hardDrop();});
document.getElementById("restart").addEventListener("click",start);start();
</script></body></html>'''


def compile_game(spec: GameSpec) -> str:
    replacements = {
        "__TITLE__": html.escape(spec.name),
        "__COLS__": str(spec.width),
        "__ROWS__": str(spec.height),
        "__ROW_SCORE__": str(spec.score_per_row),
        "__PIECES__": json.dumps(list(spec.pieces)),
        "__CONTROLS__": json.dumps(list(spec.controls)),
        "__RULES__": json.dumps(dict(spec.rules)),
        "__FORMS__": json.dumps({key: PIECE_CELLS[key] for key in spec.pieces}),
    }
    output = HTML_TEMPLATE
    for placeholder, value in replacements.items():
        output = output.replace(placeholder, value)
    return output


def main():
    parser = argparse.ArgumentParser(description="EvoLang Tetris builder")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Spielbeschreibung prüfen")
    check.add_argument("source")
    build = sub.add_parser("build", help="Spielbeschreibung als HTML bauen")
    build.add_argument("source")
    build.add_argument("--output", default="tetris.html")
    args = parser.parse_args()
    try:
        spec = parse_game_file(args.source)
        if args.command == "check":
            print(f"EvoLang-Spiel gültig: {spec.name}, Brett {spec.width}x{spec.height}, "
                  f"{len(spec.pieces)} Figuren, {len(spec.controls)} Steuerungen")
        else:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(compile_game(spec), encoding="utf-8")
            print(f"Spiel erstellt: {target.resolve()}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
