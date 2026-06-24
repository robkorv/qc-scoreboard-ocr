# qc-scoreboard-ocr

Extract scoreboard data from Quake Champions screenshots using OCR.

Supports two layouts detected automatically:

- **Detailed** — Statistics tab, teams stacked vertically (13 columns)
- **Normal** — Scoreboard tab, teams side by side (5 columns)

## Requirements

```
pip install easyocr numpy pillow
```

A CUDA-capable GPU is recommended but not required (use `--cpu` to force CPU mode).

## Usage

```bash
python extract_scoreboard.py image1.png
```

Output is printed as a formatted table and also written to a JSON file alongside the input image (e.g. `image1.json`).

```
python extract_scoreboard.py [image] [--cpu]

positional arguments:
  image       Path to the screenshot (default: image.png next to the script)

options:
  --cpu       Force CPU mode even when a GPU is available
```

## Output format

```json
{
  "layout": "detailed",
  "team1": [
    { "rank": "1", "player": "RobKorV", "score": "42", ... }
  ],
  "team2": [ ... ]
}
```
