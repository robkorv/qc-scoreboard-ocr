#!/usr/bin/env python3
"""Extract scoreboard data from a Quake Champions screenshot using EasyOCR.

Usage:
    python extract_scoreboard.py [image.png]

Supports two layouts detected automatically:
  - Detailed  (Statistics tab, teams stacked vertically, 13 columns)
  - Normal    (Scoreboard tab, teams side by side, 5 columns)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import easyocr
import numpy as np
from PIL import Image


RANK_X_MAX = 200          # rank numbers always appear in the leftmost ~200px
DETAILED_MIN_COLS = 7     # detailed layout has 13 detected headers; normal has ~5

HEADER_ALIASES: dict[str, str] = {
    # --- shared ---
    "player":        "player",
    "plaver":        "player",
    "score":         "score",
    "assists":       "assists",
    "ping":          "ping",
    # --- detailed only ---
    "avg life time": "avg_life_time",
    "dmg":           "dmg",
    "kills":         "kills",
    "deaths":        "deaths",
    "k/d ratio":     "kd_ratio",
    "kid ratio":     "kd_ratio",
    "kd ratio":      "kd_ratio",
    "kdr":           "kd_ratio",
    "kor":           "kd_ratio",   # common OCR misread of KDR
    "k/d":           "kd_ratio",
    "mega health":   "mega_health",
    "armor":         "armor",
    "armour":        "armor",
    "pwr up":        "pick_up",
    "pir up":        "pick_up",
    "pick up":       "pick_up",
    "best weapon":   "best_weapon",
    "accuracy":      "accuracy",
    "accuragy":      "accuracy",
    "kills %":       "kills_pct",
    "kills%":        "kills_pct",
}


def match_header(text: str) -> str | None:
    return HEADER_ALIASES.get(text.lower().strip())


def fix_pct(text: str) -> str:
    """Normalise OCR-mangled percentage values (% read as 0, 9, or /)."""
    clean = re.sub(r"[/%]", "", text.strip())
    if not clean.isdigit():
        return text
    if int(clean) > 100:
        clean = clean[:-1]
    return clean + "%"


def fix_player(text: str) -> str:
    """Strip leading badge/rank numbers ('149 RobKorV' → 'RobKorV')."""
    return re.sub(r"^\d+\s+", "", text).strip()


def fix_numeric(text: str) -> str:
    """Extract the first number from a value that should be purely numeric.

    Handles OCR noise like '39 Hi' → '39' or '1,1' → '1.1'.
    """
    m = re.search(r"\d+(?:[.,]\d+)?", text)
    if not m:
        return text
    return m.group().replace(",", ".")


# ---------------------------------------------------------------------------
# Row grouping
# ---------------------------------------------------------------------------

def group_by_row(results: list, row_tolerance: int = 25) -> list[list]:
    """Group OCR detections into rows by Y proximity, sorted L→R within each row.

    Tolerance is 25px (not 18) because in the normal layout player names and
    their stat values can sit up to ~20px apart vertically.
    """
    if not results:
        return []
    sorted_r = sorted(results, key=lambda r: r[0][0][1])
    rows, current_row = [], [sorted_r[0]]
    current_y = sorted_r[0][0][0][1]
    for r in sorted_r[1:]:
        y = r[0][0][1]
        if abs(y - current_y) <= row_tolerance:
            current_row.append(r)
        else:
            rows.append(current_row)
            current_row = [r]
            current_y = y
    rows.append(current_row)
    for row in rows:
        row.sort(key=lambda r: r[0][0][0])
    return rows


# ---------------------------------------------------------------------------
# Column detection (shared)
# ---------------------------------------------------------------------------

def detect_columns(rows: list[list]) -> tuple[list[tuple[str, int, int]], int, list]:
    """Find the header row and derive column boundaries.

    Returns (columns, header_y, header_row).
    """
    best_row, best_count = None, 0
    for row in rows:
        count = sum(1 for r in row if match_header(r[1]))
        if count > best_count:
            best_count = count
            best_row = row

    if not best_row or best_count < 3:
        return [], 0, []

    # Collect (col_name, centre_x) — deduplicated, for detailed layout
    col_centers: list[tuple[str, int]] = []
    seen: set[str] = set()
    for bbox, text, _conf in best_row:
        col_name = match_header(text)
        if col_name is None or col_name in seen:
            continue
        seen.add(col_name)
        cx = int((bbox[0][0] + bbox[2][0]) / 2)
        col_centers.append((col_name, cx))

    col_centers.sort(key=lambda c: c[1])

    columns: list[tuple[str, int, int]] = []
    for i, (name, cx) in enumerate(col_centers):
        x_min = RANK_X_MAX if i == 0 else (col_centers[i - 1][1] + cx) // 2
        x_max = (cx + col_centers[i + 1][1]) // 2 if i < len(col_centers) - 1 else 999_999
        columns.append((name, x_min, x_max))

    columns.insert(0, ("rank", 0, RANK_X_MAX))

    header_y = int(best_row[0][0][0][1])
    return columns, header_y, best_row


# ---------------------------------------------------------------------------
# Shared row parser
# ---------------------------------------------------------------------------

def parse_row(row: list, columns: list[tuple[str, int, int]]) -> dict:
    """Map OCR tokens to columns by X position."""
    record: dict[str, str] = {}
    for bbox, text, _conf in row:
        x = bbox[0][0]
        for col_name, x_min, x_max in columns:
            if x_min <= x < x_max:
                record[col_name] = (record.get(col_name, "") + " " + text).strip()
                break

    if "player" in record:
        record["player"] = fix_player(record["player"])
    for pct_col in ("accuracy", "kills_pct"):
        if pct_col in record:
            record[pct_col] = fix_pct(record[pct_col])
    for num_col in ("score", "assists", "kd_ratio", "ping"):
        if num_col in record:
            record[num_col] = fix_numeric(record[num_col])

    return record


# ---------------------------------------------------------------------------
# Detailed layout extraction (teams stacked, many columns)
# ---------------------------------------------------------------------------

def _row_y(row: list) -> float:
    return row[0][0][0][1]


def _recover_rank1(
    all_rows: list[list],
    team_raw: list[list],
    columns: list[tuple[str, int, int]],
    header_y: int,
) -> list | None:
    """Find a missing rank-1 row by estimating its Y from row spacing."""
    if not team_raw:
        return None
    ys = [_row_y(r) for r in team_raw]
    spacing = (ys[-1] - ys[0]) / max(len(ys) - 1, 1)
    expected_y = ys[0] - spacing
    known_ys = {int(_row_y(r)) for r in team_raw}
    best_row, best_dist = None, spacing

    for row in all_rows:
        y = _row_y(row)
        if y <= header_y or int(y) in known_ys:
            continue
        dist = abs(y - expected_y)
        if dist < best_dist:
            record = parse_row(row, columns)
            player = record.get("player", "")
            if player and not re.fullmatch(r"[\d\s]+", player):
                best_dist = dist
                best_row = row

    return best_row


def extract_detailed_teams(
    rows: list[list],
    columns: list[tuple[str, int, int]],
    header_y: int,
) -> tuple[list[dict], list[dict]]:
    """Detailed layout: find player rows by rank number, split at the largest Y gap."""
    rank_x_max = next((x_max for name, _, x_max in columns if name == "rank"), RANK_X_MAX)

    player_rows = []
    for row in rows:
        if _row_y(row) <= header_y:
            continue
        for bbox, text, _ in row:
            if bbox[0][0] < rank_x_max and re.fullmatch(r"[1-4]", text.strip()):
                player_rows.append(row)
                break

    if not player_rows:
        return [], []

    ys = [_row_y(r) for r in player_rows]
    if len(ys) > 1:
        gaps = [(ys[i + 1] - ys[i], i) for i in range(len(ys) - 1)]
        split_at = max(gaps, key=lambda g: g[0])[1] + 1
    else:
        split_at = len(player_rows)

    raw1, raw2 = player_rows[:split_at], player_rows[split_at:]
    teams_out: list[list[dict]] = []

    for team_raw in (raw1, raw2):
        team = [parse_row(r, columns) for r in team_raw]
        if team and team[0].get("rank", "") != "1":
            recovered_row = _recover_rank1(rows, team_raw, columns, header_y)
            if recovered_row:
                recovered = parse_row(recovered_row, columns)
                recovered["rank"] = "1"
                team.insert(0, recovered)
            elif team:
                team[0]["rank"] = "1"
        teams_out.append(team)

    return teams_out[0], teams_out[1]


# ---------------------------------------------------------------------------
# Normal layout extraction (teams side by side, 5 columns)
# ---------------------------------------------------------------------------

def find_split_x(header_row: list, img_width: int) -> int | None:
    """Find the X split between the two teams.

    Uses the midpoint between the rightmost edge of all team-1 headers
    and the leftmost edge of all team-2 headers, classified by image midpoint.
    """
    mid = img_width / 2
    matched_left = [r for r in header_row if match_header(r[1]) and (r[0][0][0] + r[0][2][0]) / 2 < mid]
    matched_right = [r for r in header_row if match_header(r[1]) and (r[0][0][0] + r[0][2][0]) / 2 >= mid]

    if not matched_left or not matched_right:
        return None

    last_left_x = max(int(r[0][2][0]) for r in matched_left)
    first_right_x = min(int(r[0][0][0]) for r in matched_right)
    return (last_left_x + first_right_x) // 2


def build_team_columns(header_row: list, x_lo: int, x_hi: int) -> list[tuple[str, int, int]]:
    """Build column boundaries from header tokens within [x_lo, x_hi]."""
    col_centers: list[tuple[str, int]] = []
    seen: set[str] = set()
    for bbox, text, _ in header_row:
        cx = int((bbox[0][0] + bbox[2][0]) / 2)
        if not (x_lo <= bbox[0][0] < x_hi):
            continue
        col_name = match_header(text)
        if col_name is None or col_name in seen:
            continue
        seen.add(col_name)
        col_centers.append((col_name, cx))

    col_centers.sort(key=lambda c: c[1])

    cols: list[tuple[str, int, int]] = []
    for i, (name, cx) in enumerate(col_centers):
        lo = x_lo if i == 0 else (col_centers[i - 1][1] + cx) // 2
        hi = (cx + col_centers[i + 1][1]) // 2 if i < len(col_centers) - 1 else x_hi
        cols.append((name, lo, hi))

    return cols


def is_player_row(row: list) -> bool:
    """A player row has a non-numeric name token AND at least 2 numeric stat tokens."""
    has_name = any(
        len(t[1].strip()) >= 2 and not re.fullmatch(r"[\d\s.,:/%-]+", t[1].strip())
        for t in row
    )
    num_count = sum(1 for t in row if re.fullmatch(r"\d+(?:[.,]\d+)?", t[1].strip()))
    return has_name and num_count >= 2


def _scan_row_strip(img: np.ndarray, y_center: int, reader) -> list:
    """Re-scan a narrow horizontal strip around a single player row.

    EasyOCR's CRAFT detector misses isolated single-digit values when the
    image is tall (full screenshot).  A 80px-high strip forces CRAFT to
    focus on that row and reliably finds every character.
    """
    y1 = max(0, y_center - 40)
    y2 = min(img.shape[0], y_center + 40)
    return reader.readtext(img[y1:y2, :], detail=1)


def extract_normal_teams(
    rows: list[list],
    header_row: list,
    header_y: int,
    split_x: int,
    img: np.ndarray,
    reader,
) -> tuple[list[dict], list[dict], list, list]:
    """Normal layout: split each player row at split_x and parse each half.

    Uses a per-row rescan so that isolated single-digit values (e.g. assists=7)
    are not missed by the full-image OCR pass.
    """
    cols1 = build_team_columns(header_row, 0, split_x)
    cols2 = build_team_columns(header_row, split_x, 999_999)

    # Find player rows from the full-image pass (gives us Y positions)
    player_rows = [r for r in rows if _row_y(r) > header_y and is_player_row(r)]

    team1, team2 = [], []
    for row in player_rows:
        # Rescan this row as a narrow strip for complete token coverage
        y_center = int(_row_y(row))
        tokens = _scan_row_strip(img, y_center, reader)

        left = [t for t in tokens if t[0][0][0] < split_x]
        right = [t for t in tokens if t[0][0][0] >= split_x]

        if left:
            p = parse_row(left, cols1)
            if p.get("player"):
                team1.append(p)
        if right:
            p = parse_row(right, cols2)
            if p.get("player"):
                team2.append(p)

    # Assign rank by position (not reliably shown in this layout)
    for team in (team1, team2):
        for i, p in enumerate(team, 1):
            p["rank"] = str(i)

    return team1, team2, cols1, cols2


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_table(team_name: str, players: list[dict], columns: list[tuple[str, int, int]]) -> None:
    col_names = [c[0] for c in columns if c[0] not in ("best_weapon", "rank")]
    col_names.insert(0, "rank")
    widths = {
        c: max(len(c), max((len(str(p.get(c, ""))) for p in players), default=0))
        for c in col_names
    }
    header = "  ".join(c.upper().ljust(widths[c]) for c in col_names)
    sep = "  ".join("-" * widths[c] for c in col_names)
    print(f"\n{'=' * len(header)}")
    print(f"  {team_name}")
    print("=" * len(header))
    print(header)
    print(sep)
    for p in players:
        print("  ".join(str(p.get(c, "")).ljust(widths[c]) for c in col_names))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract scoreboard data from a Quake Champions screenshot."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=str(Path(__file__).parent / "image.png"),
        help="Path to the screenshot (default: image.png next to this script)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU mode even when a GPU is available",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    print("Initialising EasyOCR…")
    reader = easyocr.Reader(["en"], gpu=not args.cpu, verbose=False)

    print(f"Running OCR on {image_path.name}…")
    img = np.array(Image.open(image_path))
    img_width = img.shape[1]
    results = reader.readtext(img, detail=1)
    print(f"  {len(results)} text regions detected.")

    all_rows = group_by_row(results)
    columns, header_y, header_row = detect_columns(all_rows)

    if not columns:
        print("ERROR: could not detect column headers in this image.", file=sys.stderr)
        sys.exit(1)

    # Determine layout: detailed has 13 data columns, normal has ~5
    n_data_cols = len(columns) - 1  # subtract rank (added manually)
    layout = "detailed" if n_data_cols >= DETAILED_MIN_COLS else "normal"
    print(f"  Layout: {layout}  ({n_data_cols} data columns detected, header y≈{header_y})")

    if layout == "detailed":
        team1, team2 = extract_detailed_teams(all_rows, columns, header_y)
        cols1 = cols2 = columns
    else:
        split_x = find_split_x(header_row, img_width)
        if split_x is None:
            print("ERROR: could not find the team split in normal layout.", file=sys.stderr)
            sys.exit(1)
        print(f"  Team split at x≈{split_x}")
        team1, team2, cols1, cols2 = extract_normal_teams(all_rows, header_row, header_y, split_x, img, reader)

    print_table("TEAM 1", team1, cols1)
    print_table("TEAM 2", team2, cols2)

    out_path = image_path.with_suffix(".json")
    out_path.write_text(json.dumps({"layout": layout, "team1": team1, "team2": team2}, indent=2))
    print(f"\nFull data written to {out_path}")


if __name__ == "__main__":
    main()
