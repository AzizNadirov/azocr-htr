# Labeling guide

One labeling pass produces both datasets: line crops with text for PP-OCRv6, and typed regions with
page text for PaddleOCR-VL.

## Start

```bash
uv run python -m azocr.prepare data/azocr-raw-22mart data/pages-v1 --exclude photo_263
uv run python -m azocr.labelstudio data/pages-v1 labeling/pages-v1.csv
mkdir -p data/label-studio
docker compose up -d --wait              # start the GUI
python3 labeling/setup_projects.py       # once, creates the projects
```

Open http://127.0.0.1:8089. The login is in `data/label-studio/login.env`.
Stop it with `docker compose stop`, see logs with `docker compose logs -f`. It comes back after a
reboot unless you stopped it. Without Docker, run `labeling/start.sh` instead, never both at once.

Everything stays on your machine. **Back up `data/label-studio`: it holds all the labels.**

## Checking the text

Open http://127.0.0.1:8090 (started by the same `docker compose up -d`). It shows one line at a time with
its draft text. Fix the text if needed and press Enter.

- **Can't read:** the line is left out of training.
- **Bad box:** the box cuts the line or covers two lines. Left out until the box is fixed.
- **Formulas too:** also shows formulas, written in LaTeX. They are needed only for page-level training.

Each answer is saved at once to `data/reviews-v1/reviews.jsonl`. **Back it up.** To turn it into training data:

```bash
uv run python -m azocr.export --reviews data/reviews-v1 --out data/lines-v1
```

After changing files in `data/drafts-v2`, run `docker compose restart review`.

## Reviewing drafts in Label Studio

Only needed to fix boxes or region types.


`uv run python labeling/load_drafts.py val` adds the drafts in `data/drafts-v2` as a tab named
`drafts-v2`, next to anything you already submitted. Drafts are not labels: a page counts only after
you check and submit it.

Run it with `train` for the training pages. Only some of those have drafts: open the **With drafts** view
to see them. The rest open with detected boxes and no text.

- `??` at the start means an uncertain reading or a box that needs fixing. Correct it and delete the
  `??`. Lines that keep it are not exported.
- Compare spelling letter by letter. Drafts tend to correct the writer's mistakes; we want them kept.
- Boxes marked `ignore` are mostly text cut off from the neighbouring page and table cells.

Draft files are plain text, described in `src/azocr/drafts.py`: `photo_N.txt` holds the type and text
of each numbered box, and an optional `photo_N.boxes` moves or adds boxes. To look at drafts without
the GUI, run `uv run python labeling/show_page.py OUT_DIR data/drafts-v2 photo_94`.

## Rules

1. Detected lines are already drawn. Fix, delete or add boxes so there is one per written line.
2. Type exactly what is written, **including spelling mistakes**. Don't expand abbreviations.
3. Use the real letters ə ğ ı İ ö ü ş ç, never Cyrillic lookalikes.
   If the writer leaves the tail off a ç or ş, still type ç or ş (`üçbucaq`, `birləşmə`).
4. Crossed-out text: leave it out. If a whole line is crossed out, mark it `ignore`.
5. Can't read a word: mark the line `ignore` rather than guessing.
6. Text from the neighbouring page: `ignore`. If the photo edge or the fold cuts a line of this page, type
   only the part you can see.
7. Pick the region type:

| Type | Use for | Transcription |
|---|---|---|
| `text` | ordinary line, including short inline formulas | as written |
| `title` | heading | as written |
| `formula` | formula or reaction on its own line | LaTeX |
| `figure` | drawing, graph or photo | none |
| `table` | table | rows on new lines, cells split by `\|` |
| `ignore` | anything not to train on | none |

8. Set the page status, then submit.

Label `val` first (34 pages): it is needed to compare models. Then take pages from every notebook
in `train`, because more writers help more than more pages by one writer.
