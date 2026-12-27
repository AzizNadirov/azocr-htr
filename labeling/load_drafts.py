"""Show draft transcriptions in Label Studio: uv run python labeling/load_drafts.py [split]

Adds them as predictions, so pages stay unlabeled until a person submits them.
Pages somebody has started, and pages that already have these drafts, are skipped.
"""

import json
import sys

from setup_projects import ROOT, call

from azocr.drafts import parse
from azocr.labelstudio import prediction

VERSION = "drafts-v1"
split = sys.argv[1] if len(sys.argv) > 1 else "val"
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
    path = ROOT / "data/drafts-v1" / f"{page}.txt"
    if not path.exists():
        missing += 1
        continue
    if (
        t["annotations"]
        or t.get("drafts")
        or any(p["model_version"] == VERSION for p in t["predictions"])
    ):
        skipped += 1
        continue
    result = prediction(pages[page], parse(path, len(pages[page]["lines"])))
    call("POST", "/api/predictions", {"task": t["id"], "result": result, "model_version": VERSION})
    loaded += 1
if loaded:
    call("PATCH", f"/api/projects/{project['id']}", {"model_version": VERSION})
print(f"{title}: {loaded} pages loaded, {skipped} skipped, {missing} without drafts")
