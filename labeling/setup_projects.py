"""Create the train and val projects in a running Label Studio and import the pages.

Existing projects with the same title are left alone.
"""

import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("AZOCR_LS_HOME", ROOT / "data/label-studio"))
URL = f"http://127.0.0.1:{os.environ.get('AZOCR_LS_PORT', 8089)}"
login = dict(s.split("=", 1) for s in (HOME / "login.env").read_text().split())


def call(method: str, path: str, body=None):
    req = urllib.request.Request(
        URL + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Token {login['LS_TOKEN']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read() or "null")


def main() -> None:
    pages = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/pages-v1").resolve()
    existing = {p["title"] for p in call("GET", "/api/projects?page_size=1000")["results"]}
    for split in ("train", "val"):
        title = f"{pages.name} {split}"
        if title in existing:
            print(f"{title}: already exists, skipped")
            continue
        tasks = json.loads((pages / f"labelstudio-{split}.json").read_text("utf-8"))
        project = call(
            "POST",
            "/api/projects",
            {
                "title": title,
                "label_config": (ROOT / "labeling/config.xml").read_text("utf-8"),
                "show_collab_predictions": True,
                "model_version": "ppocrv6-medium-det",
            },
        )
        # A local storage must exist for Label Studio to serve files from its folder. It is not synced.
        call(
            "POST",
            "/api/storages/localfiles",
            {"project": project["id"], "path": str(pages / "images"), "use_blob_urls": True, "title": "images"},
        )
        call("POST", f"/api/projects/{project['id']}/import", tasks)
        n = call("GET", f"/api/projects/{project['id']}")["task_number"]
        if n != len(tasks):
            sys.exit(f"{title}: imported {n} of {len(tasks)} pages")
        print(f"{title}: {n} pages, {URL}/projects/{project['id']}")


if __name__ == "__main__":
    main()
