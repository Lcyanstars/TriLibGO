# TriLibGo Rules

TriLibGo is a Go-like game played on the **vertices** of a **hexagonal**
board. Interior stones have three liberties; capture, ko, passing, and scoring
follow standard Go conventions.

## Board

- The board is a hexagonal honeycomb region with `side_length` cells per side.
- Stones are placed on vertices (corners of the hexagons), not in cells.
- For `side_length = N`, the board has `6*N*N` vertices, including `6*N`
  vertices of degree two. The rest have degree three. Only empty neighbours
  are liberties. Count each distinct liberty of a connected chain once.

## Turns

- Black plays first.
- One stone per turn.
- A move is either a **placement** on an empty vertex or a **pass**.
- Suicide (placing a stone with zero liberties that does not capture) is
  disabled by default (`allow_suicide = false`).

## Capture

- Connected stones (chains) share liberties.
- When a move causes an opponent chain to have zero liberties, that chain is
  captured and removed from the board.
- Captured stones leave the board. They carry no separate prisoner bonus.

## Ko

- Simple ko: a move that would return the board to its **immediately preceding**
  state (same stone positions) is illegal.
- This prevents immediate recapture but can allow longer cycles.

## Endgame

- Two consecutive passes trigger scoring in RL and review in the desktop app.
  The app suggests removal for chains with at most one liberty. Players can
  override these suggestions. A capturable chain may itself capture first.
- Count surviving stones and flood connected empty regions using the actual
  edges. Assign a region only when its nonempty boundary contains just one
  color. Mixed and borderless regions count for neither player. Board edges
  contribute no extra color. Add komi once to White. Higher total wins.
- The `gumbel_neutral` recipe counts the position as played without removing
  dead stones. Clearing an agreed dead chain requires recomputing regions
  after removal. The optional Python local search and simple cleanup are
  estimates. Neither establishes perfect play.
- A move budget is a training setting. The legacy runner scores the current
  board at the cap. The tensor experiment separates unresolved caps from
  ordinary results. See [the scoring audit](scoring-audit.md).

## Differences from Standard Go

| Aspect | Standard Go | TriLibGo |
|--------|------------|----------|
| Board topology | Rectangular grid | Hexagonal vertices |
| Liberties (interior) | 4 | 3 |
| Play surface | Grid intersections | Hexagon vertices |
| Scoring | Japanese or Chinese | Chinese area scoring |

The hexagonal topology means standard Go patterns (ladders, eyes, life-death
shapes) do not directly translate. The lower liberty count (3 vs. 4) makes
capture dynamics faster and groups more vulnerable.
