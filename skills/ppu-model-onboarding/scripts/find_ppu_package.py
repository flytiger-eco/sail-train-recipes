"""List metadata from a public Flytiger project index without fetching artifacts."""

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


INDEX = "https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple/"
MAX_BYTES = 4 * 1024 * 1024


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


class ProjectPage(HTMLParser):
    def __init__(self, project):
        super().__init__()
        self.project = project
        self.files = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag != "a" or not attrs.get("href"):
            return
        name = unquote(urlsplit(attrs["href"]).path.rsplit("/", 1)[-1])
        if not re.fullmatch(r"[A-Za-z0-9._+!-]+", name):
            return
        if name.endswith(".whl"):
            parts = name[:-4].split("-")
            if len(parts) not in (5, 6):
                return
            dist, version = parts[:2]
            kind = "wheel"
        elif name.endswith((".tar.gz", ".zip")):
            suffix = ".tar.gz" if name.endswith(".tar.gz") else ".zip"
            dist, _, version = name[:-len(suffix)].rpartition("-")
            kind = "archive"
        else:
            return
        if normalize(dist) != self.project or not version:
            return
        self.files[name] = dict(filename=name, version=version, kind=kind,
                                requires_python=attrs.get("data-requires-python"),
                                yanked="data-yanked" in attrs)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def lookup(project, version, saved_page):
    url = INDEX + project + "/"
    source = saved_page.open("rb") if saved_page else build_opener(NoRedirect).open(url, timeout=15)
    with source as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("project page exceeds the size limit")
    page = ProjectPage(project)
    page.feed(data.decode("utf-8"))
    page.close()
    if not page.files:
        raise ValueError("no recognizable project files, check access and project name")
    matches = [item for item in page.files.values()
               if not version or version in (item["version"], item["version"].split("+")[0])]
    return dict(index=url, source="saved" if saved_page else "live",
                status="listed" if matches else "no_matching_version", files=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="public distribution name, for example torch")
    parser.add_argument("--version", help="base version including all local builds, or exact full version")
    parser.add_argument("--index-file", type=Path, help="read a saved project HTML page offline")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", args.project):
        parser.error("expected a public Python distribution name")
    try:
        result = lookup(normalize(args.project), args.version, args.index_file)
    except HTTPError as error:
        print(f"Index lookup failed (HTTP {error.code}). Check the download center.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Cannot verify project index: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["files"] else 2


if __name__ == "__main__":
    sys.exit(main())
