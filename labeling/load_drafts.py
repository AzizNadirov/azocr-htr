"""Show draft transcriptions in Label Studio: uv run python labeling/load_drafts.py [split] [version]

Adds them as predictions, so pages stay unlabeled until a person submits them.
Work somebody has started is kept: the drafts appear next to it in a tab of their own.
"""

import json
import sys

from setup_projects import ROOT, call

from azocr.drafts import parse
from azocr.labelstudio import prediction

split = sys.argv[1] if len(sys.argv) > 1 else "val"
VERSION = sys.argv[2] if len(sys.argv) > 2 else "drafts-v2"
pages = {
    r["page"]: r
    for r in map(json.loads, (ROOT / "data/pages-v1/pages.jsonl").read_text("utf-8").splitlines())
}
title = f"pages-v1 {split}"
[project] = [p for p in call("GET", "/api/projects?page_size=1000")["results"] if p["title"] == title]
listing = call("GET", f"/api/tasks?project={project['id']}&page_size=1000&fields=all")
loaded = skipped = missing = 0
for t in listing["tasks"]:
    page = t["data"]["page"]
    path = ROOT / "data" / VERSION / f"{page}.txt"
    if not path.exists():
        missing += 1
        continue
    if any(p["model_version"] == VERSION for p in t["predictions"]):
        skipped += 1
        continue
    result = prediction(pages[page], parse(path, pages[page]))
    call("POST", "/api/predictions", {"task": t["id"], "result": result, "model_version": VERSION})
    loaded += 1
if loaded:
    call("PATCH", f"/api/projects/{project['id']}", {"model_version": VERSION})
print(f"{title}: {loaded} pages loaded, {skipped} skipped, {missing} without drafts")
