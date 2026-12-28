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


def has_text(p):
    return any(r["type"] == "textarea" for r in p["result"])


# Label Studio shows only the project's version, so pages without drafts get their detected boxes under it.
loaded = skipped = plain = 0
for t in listing["tasks"]:
    page = t["data"]["page"]
    path = ROOT / "data" / VERSION / f"{page}.txt"
    current = [p for p in t["predictions"] if p["model_version"] == VERSION]
    if any(map(has_text, current)) or (current and not path.exists()):
        skipped += 1
        continue
    if path.exists():
        result = prediction(pages[page], parse(path, pages[page]))
        loaded += 1
    else:
        [result] = [p["result"] for p in t["predictions"] if p["model_version"] == "ppocrv6-medium-det"]
        plain += 1
    call("POST", "/api/predictions", {"task": t["id"], "result": result, "model_version": VERSION})
    for p in current:
        call("DELETE", f"/api/predictions/{p['id']}")
if loaded or plain:
    call("PATCH", f"/api/projects/{project['id']}", {"model_version": VERSION})

views = call("GET", f"/api/dm/views?project={project['id']}")
if not any(v["data"].get("title") == "With drafts" for v in views):
    drafted = {
        "filter": "filter:tasks:predictions_results",
        "operator": "contains",
        "type": "String",
        "value": "textarea",
    }
    for title_, items in (("All pages", []), ("With drafts", [drafted])):
        data = {"title": title_, "type": "list", "filters": {"conjunction": "and", "items": items}}
        call("POST", "/api/dm/views", {"project": project["id"], "data": data})
print(f"{title}: {loaded} pages loaded, {plain} with boxes only, {skipped} already done")
