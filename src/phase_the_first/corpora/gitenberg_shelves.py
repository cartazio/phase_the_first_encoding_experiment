#!/usr/bin/env python3
"""Library for commit-pinned GITenberg Mathematics and Science Fiction corpora.

Project Gutenberg's catalog supplies shelf membership. Book bytes come only
from shallow GITenberg Git clones. Progress files make every stage resumable.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from math import ceil
from pathlib import Path
from typing import Final, cast
from zoneinfo import ZoneInfo

CATALOG_URL: Final = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz"
GITHUB_SEARCH_URL: Final = "https://api.github.com/search/repositories"
GITENBERG_ORG_URL: Final = "https://api.github.com/orgs/GITenberg"
USER_AGENT: Final = "phase-the-first/0.1 (GITenberg corpus research)"
SHELVES: Final = ("Mathematics", "Science Fiction")
TEXT_SUFFIXES: Final = frozenset(
    {
        ".txt",
        ".tex",
        ".ltx",
        ".sty",
        ".cls",
        ".bib",
        ".bst",
        ".dtx",
        ".ins",
        ".eepic",
        ".xp",
    }
)
TEX_SUFFIXES: Final = frozenset(
    {".tex", ".ltx", ".sty", ".cls", ".bib", ".bst", ".dtx", ".ins", ".eepic", ".xp"}
)
REPO_ID = re.compile(r"(?:_|__)(\d+)$")


@dataclass(frozen=True)
class CatalogBook:
    ebook_id: int
    title: str
    language: str
    shelves: tuple[str, ...]


@dataclass(frozen=True)
class Repository:
    ebook_id: int
    full_name: str
    clone_url: str
    html_url: str


@dataclass(frozen=True)
class SourceFile:
    ebook_id: int
    shelf: str
    title: str
    repository: str
    commit: str
    git_path: str
    byte_length: int
    sha256: str


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def json_lines(records: Iterable[object]) -> bytes:
    return b"".join(
        (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode()
        for record in records
    )


def fetch(url: str) -> tuple[bytes, dict[str, str]]:
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("GITHUB_TOKEN")
    if token and urllib.parse.urlsplit(url).hostname == "api.github.com":
        headers["Authorization"] = f"Bearer {token}"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        headers = {key.casefold(): value for key, value in response.headers.items()}
        return response.read(), headers


def load_catalog_selection(
    root: Path,
    *,
    shelves: frozenset[str] | None,
    languages: frozenset[str] | None = None,
) -> tuple[list[CatalogBook], str]:
    """Load text records selected by optional shelf and language sets."""
    catalog_path = root / "catalog" / "pg_catalog.csv.gz"
    if not catalog_path.exists():
        payload, _ = fetch(CATALOG_URL)
        write_atomic(catalog_path, payload)
    payload = catalog_path.read_bytes()
    rows = csv.DictReader(gzip.decompress(payload).decode("utf-8-sig").splitlines())
    books: list[CatalogBook] = []
    for row in rows:
        if row["Type"] != "Text":
            continue
        book_shelves = tuple(
            part.strip() for part in row["Bookshelves"].split(";") if part.strip()
        )
        book_languages = frozenset(
            part.strip() for part in row["Language"].split(";") if part.strip()
        )
        if shelves is not None and not set(book_shelves).intersection(shelves):
            continue
        if languages is not None and not book_languages.intersection(languages):
            continue
        books.append(
            CatalogBook(int(row["Text#"]), row["Title"], row["Language"], book_shelves)
        )
    return books, sha256(payload)


def load_catalog(root: Path) -> tuple[list[CatalogBook], str]:
    """Load the historical Mathematics and Science Fiction shelf selection."""
    return load_catalog_selection(root, shelves=frozenset(SHELVES))


def exact_repository(
    ebook_id: int, items: Sequence[dict[str, object]]
) -> Repository | None:
    matches: list[Repository] = []
    for item in items:
        name = str(item["name"])
        match = REPO_ID.search(name)
        if match is None or int(match.group(1)) != ebook_id:
            continue
        if str(item["full_name"]).split("/", 1)[0] != "GITenberg":
            continue
        matches.append(
            Repository(
                ebook_id,
                str(item["full_name"]),
                str(item["clone_url"]),
                str(item["html_url"]),
            )
        )
    if len(matches) > 1:
        raise ValueError(
            f"multiple exact GITenberg repositories for ebook {ebook_id}: {matches}"
        )
    return matches[0] if matches else None


def search_repository(ebook_id: int) -> Repository | None:
    query = urllib.parse.urlencode(
        {"q": f"org:GITenberg {ebook_id} in:name", "per_page": "100"}
    )
    payload, headers = fetch(f"{GITHUB_SEARCH_URL}?{query}")
    result = json.loads(payload)
    repository = exact_repository(ebook_id, result["items"])
    remaining = int(headers.get("x-ratelimit-remaining", "1"))
    if remaining == 0:
        reset = int(headers["x-ratelimit-reset"])
        time.sleep(max(1.0, reset - time.time() + 1.0))
    else:
        time.sleep(2.1 if os.environ.get("GITHUB_TOKEN") else 6.2)
    return repository


def repository_from_api(item: dict[str, object]) -> Repository | None:
    name = str(item["name"])
    match = REPO_ID.search(name)
    if match is None or str(item["full_name"]).split("/", 1)[0] != "GITenberg":
        return None
    return Repository(
        int(match.group(1)),
        str(item["full_name"]),
        str(item["clone_url"]),
        str(item["html_url"]),
    )


def load_org_index(path: Path) -> dict[int, Repository]:
    if not path.exists():
        return {}
    repositories = [
        Repository(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return {repository.ebook_id: repository for repository in repositories}


def separate_repository_collisions(
    repositories: Iterable[Repository],
) -> tuple[dict[int, Repository], dict[int, list[Repository]]]:
    unique: dict[int, Repository] = {}
    collisions: dict[int, list[Repository]] = {}
    for repository in repositories:
        ebook_id = repository.ebook_id
        if ebook_id in collisions:
            collisions[ebook_id].append(repository)
        elif ebook_id in unique:
            collisions[ebook_id] = [unique.pop(ebook_id), repository]
        else:
            unique[ebook_id] = repository
    return unique, collisions


def load_collision_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {
        int(json.loads(line)["ebook_id"])
        for line in path.read_text(encoding="utf-8").splitlines()
    }


def fetch_org_page(page: int) -> list[dict[str, object]]:
    query = urllib.parse.urlencode(
        {
            "type": "public",
            "sort": "full_name",
            "direction": "asc",
            "per_page": "100",
            "page": str(page),
        }
    )
    payload, _ = fetch(f"{GITENBERG_ORG_URL}/repos?{query}")
    result = cast(object, json.loads(payload))
    if not isinstance(result, list):
        raise TypeError(f"unexpected GITenberg repository page {page}")
    typed_items: list[dict[str, object]] = []
    for item in cast(list[object], result):
        if not isinstance(item, dict):
            raise TypeError(f"non-object item on GITenberg repository page {page}")
        typed_items.append(cast(dict[str, object], item))
    return typed_items


def build_org_index(root: Path, *, workers: int = 8) -> dict[int, Repository]:
    path = root / "gitenberg_repository_index.jsonl"
    collisions_path = root / "gitenberg_repository_collisions.jsonl"
    cached = load_org_index(path)
    if cached:
        return cached
    payload, _ = fetch(GITENBERG_ORG_URL)
    public_repository_count = int(json.loads(payload)["public_repos"])
    page_count = ceil(public_repository_count / 100)
    pages: dict[int, list[dict[str, object]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(fetch_org_page, page): page
            for page in range(1, page_count + 1)
        }
        for future in as_completed(futures):
            page = futures[future]
            pages[page] = future.result()
            print(
                json.dumps(
                    {
                        "event": "indexed_org_page",
                        "page": page,
                        "pages": page_count,
                    }
                ),
                flush=True,
            )
    raw_items = [item for page in sorted(pages) for item in pages[page]]
    if len(raw_items) != public_repository_count:
        raise ValueError(
            f"GITenberg index expected {public_repository_count} repositories, "
            f"received {len(raw_items)}"
        )
    parsed = [repository_from_api(item) for item in raw_items]
    repositories, collisions = separate_repository_collisions(
        repository for repository in parsed if repository is not None
    )
    write_atomic(
        path,
        json_lines(asdict(repositories[key]) for key in sorted(repositories)),
    )
    write_atomic(
        collisions_path,
        json_lines(
            {
                "ebook_id": ebook_id,
                "repositories": [asdict(repository) for repository in candidates],
            }
            for ebook_id, candidates in sorted(collisions.items())
        ),
    )
    return repositories


def load_repository_map(path: Path) -> dict[int, Repository | None]:
    if not path.exists():
        return {}
    result: dict[int, Repository | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        ebook_id = int(record["ebook_id"])
        result[ebook_id] = (
            None if record["repository"] is None else Repository(**record["repository"])
        )
    return result


def resolve_repositories(
    root: Path, books: Sequence[CatalogBook]
) -> dict[int, Repository | None]:
    path = root / "repositories.jsonl"
    repositories = load_repository_map(path)
    if os.environ.get("GITHUB_TOKEN"):
        org_index = build_org_index(root)
        collision_ids = load_collision_ids(
            root / "gitenberg_repository_collisions.jsonl"
        )
        requested_collisions = sorted(
            book.ebook_id for book in books if book.ebook_id in collision_ids
        )
        if requested_collisions:
            raise ValueError(
                "requested Gutenberg IDs have ambiguous GITenberg repositories: "
                f"{requested_collisions}"
            )
        with path.open("ab") as stream:
            for book in books:
                if book.ebook_id in repositories:
                    continue
                repository = org_index.get(book.ebook_id)
                repositories[book.ebook_id] = repository
                record = {
                    "ebook_id": book.ebook_id,
                    "repository": None if repository is None else asdict(repository),
                }
                stream.write(json_lines([record]))
            stream.flush()
            os.fsync(stream.fileno())
        return repositories
    for index, book in enumerate(books, start=1):
        if book.ebook_id in repositories:
            continue
        try:
            repository = search_repository(book.ebook_id)
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            print(
                json.dumps(
                    {
                        "event": "resolve_retry_later",
                        "ebook_id": book.ebook_id,
                        "error": str(error),
                    }
                ),
                flush=True,
            )
            time.sleep(10.0)
            continue
        repositories[book.ebook_id] = repository
        record = {
            "ebook_id": book.ebook_id,
            "repository": None if repository is None else asdict(repository),
        }
        with path.open("ab") as stream:
            stream.write(json_lines([record]))
            stream.flush()
            os.fsync(stream.fileno())
        print(
            json.dumps(
                {
                    "event": "resolved",
                    "index": index,
                    "total": len(books),
                    "ebook_id": book.ebook_id,
                    "found": repository is not None,
                }
            ),
            flush=True,
        )
    return repositories


def run_git(arguments: Sequence[str], *, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def clone_repository(root: Path, repository: Repository) -> tuple[Path, str]:
    clone = root / "repositories" / str(repository.ebook_id)
    if not clone.exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        run_git(["clone", "--depth=1", "--no-tags", repository.clone_url, str(clone)])
    commit = run_git(["rev-parse", "HEAD"], cwd=clone)
    origin = run_git(["remote", "get-url", "origin"], cwd=clone)
    if origin != repository.clone_url:
        raise ValueError(
            f"ebook {repository.ebook_id} clone has unexpected origin {origin!r}"
        )
    return clone, commit


def clone_repositories(
    root: Path, repositories: Sequence[Repository], *, workers: int = 8
) -> tuple[dict[int, tuple[Path, str]], dict[int, str]]:
    clones: dict[int, tuple[Path, str]] = {}
    failures: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(clone_repository, root, repository): repository
            for repository in repositories
        }
        for future in as_completed(futures):
            repository = futures[future]
            try:
                clones[repository.ebook_id] = future.result()
                event = "cloned"
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                failures[repository.ebook_id] = str(error)
                event = "clone_failure"
            print(
                json.dumps(
                    {
                        "event": event,
                        "ebook_id": repository.ebook_id,
                        "repository": repository.full_name,
                    }
                ),
                flush=True,
            )
    return clones, failures


def canonical_text_path(paths: Sequence[Path], ebook_id: int) -> Path | None:
    text_paths = [
        path
        for path in paths
        if path.suffix.casefold() == ".txt"
        and "old" not in {part.casefold() for part in path.parts}
        and not any(part.startswith(".") for part in path.parts)
        and path.name.casefold() not in {"readme.txt", "license.txt"}
    ]
    preferred_names = (
        f"{ebook_id}-0.txt",
        f"{ebook_id}.txt",
        f"pg{ebook_id}.txt",
        f"{ebook_id}-8.txt",
        f"{ebook_id}-body.txt",
    )
    for name in preferred_names:
        exact = [path for path in text_paths if path.name.casefold() == name]
        if exact:
            return min(exact, key=lambda path: (len(path.parts), path.as_posix()))
    return min(
        text_paths, key=lambda path: (len(path.parts), path.as_posix()), default=None
    )


def source_paths(clone: Path, shelf: str, ebook_id: int) -> list[Path]:
    tracked = [
        Path(line) for line in run_git(["ls-files"], cwd=clone).splitlines() if line
    ]
    textual = [path for path in tracked if path.suffix.casefold() in TEXT_SUFFIXES]
    canonical = canonical_text_path(textual, ebook_id)
    selected = [] if canonical is None else [canonical]
    if shelf == "Mathematics":
        selected.extend(
            path for path in textual if path.suffix.casefold() in TEX_SUFFIXES
        )
    return sorted(set(selected), key=Path.as_posix)


def normalize_text(payload: bytes) -> bytes:
    text = payload.decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def shelf_for(book: CatalogBook, requested: str) -> str:
    if requested not in book.shelves:
        raise ValueError(
            f"ebook {book.ebook_id} is not on requested shelf {requested!r}"
        )
    return requested


def build(
    root: Path,
    books: Sequence[CatalogBook],
    repositories: dict[int, Repository | None],
    catalog_sha256: str,
) -> dict[str, object]:
    files: list[SourceFile] = []
    failures: list[dict[str, object]] = []
    corpora = {shelf: bytearray() for shelf in SHELVES}
    spans = {
        shelf: ["# body_start\tbody_end\tebook_id\tgit_path\tsha256\n"]
        for shelf in SHELVES
    }
    unique_repositories = {
        repository.ebook_id: repository
        for book in books
        if (repository := repositories.get(book.ebook_id)) is not None
    }
    clones, clone_failures = clone_repositories(
        root, list(unique_repositories.values())
    )
    for book in books:
        repository = repositories.get(book.ebook_id)
        if repository is None:
            failures.append(
                {
                    "ebook_id": book.ebook_id,
                    "reason": "no resolved GITenberg repository",
                }
            )
            continue
        if book.ebook_id in clone_failures:
            failures.append(
                {
                    "ebook_id": book.ebook_id,
                    "reason": clone_failures[book.ebook_id],
                }
            )
            continue
        try:
            clone, commit = clones[book.ebook_id]
            requested_shelves = [
                shelf_for(book, shelf) for shelf in SHELVES if shelf in book.shelves
            ]
            for shelf in requested_shelves:
                paths = source_paths(clone, shelf, book.ebook_id)
                if not paths:
                    failures.append(
                        {
                            "ebook_id": book.ebook_id,
                            "shelf": shelf,
                            "reason": "no tracked UTF-8 text source",
                        }
                    )
                    continue
                for path in paths:
                    body = normalize_text((clone / path).read_bytes())
                    digest = sha256(body)
                    record = SourceFile(
                        book.ebook_id,
                        shelf,
                        book.title,
                        repository.full_name,
                        commit,
                        path.as_posix(),
                        len(body),
                        digest,
                    )
                    envelope = (
                        "\n<<<GITENBERG_SOURCE>>>\n"
                        + json.dumps(asdict(record), ensure_ascii=False, sort_keys=True)
                        + "\n<<<BODY>>>\n"
                    ).encode()
                    corpora[shelf].extend(envelope)
                    start = len(corpora[shelf])
                    corpora[shelf].extend(body)
                    end = len(corpora[shelf])
                    spans[shelf].append(
                        f"{start}\t{end}\t{book.ebook_id}\t{path.as_posix()}\t{digest}\n"
                    )
                    files.append(record)
            print(
                json.dumps(
                    {
                        "event": "harvested",
                        "ebook_id": book.ebook_id,
                        "repository": repository.full_name,
                    }
                ),
                flush=True,
            )
        except (
            OSError,
            UnicodeDecodeError,
            subprocess.CalledProcessError,
            ValueError,
        ) as error:
            failures.append({"ebook_id": book.ebook_id, "reason": str(error)})
            print(
                json.dumps(
                    {
                        "event": "harvest_failure",
                        "ebook_id": book.ebook_id,
                        "error": str(error),
                    }
                ),
                flush=True,
            )
    output = root / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    for shelf in SHELVES:
        slug = shelf.casefold().replace(" ", "_")
        write_atomic(output / f"gitenberg_{slug}.bin", bytes(corpora[shelf]))
        write_atomic(
            output / f"gitenberg_{slug}_spans.tsv", "".join(spans[shelf]).encode()
        )
    retrieved_at = datetime.now(tz=ZoneInfo("America/New_York")).isoformat()
    manifest = {
        "catalog_url": CATALOG_URL,
        "catalog_sha256": catalog_sha256,
        "retrieved_at": retrieved_at,
        "shelves": list(SHELVES),
        "files": [asdict(item) for item in files],
        "failures": failures,
    }
    write_atomic(
        output / "manifest.json",
        (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode(),
    )
    return {
        "books": len(books),
        "resolved": sum(item is not None for item in repositories.values()),
        "source_files": len(files),
        "failures": len(failures),
        "bytes": {shelf: len(corpora[shelf]) for shelf in SHELVES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "data" / "gitenberg_shelves",
    )
    parser.add_argument("--shelf", choices=("all", "math", "scifi"), default="all")
    arguments = parser.parse_args()
    books, catalog_digest = load_catalog(arguments.root)
    selected = {
        "all": set(SHELVES),
        "math": {"Mathematics"},
        "scifi": {"Science Fiction"},
    }[arguments.shelf]
    books = [book for book in books if set(book.shelves).intersection(selected)]
    repositories = resolve_repositories(arguments.root, books)
    unresolved = [book.ebook_id for book in books if book.ebook_id not in repositories]
    if unresolved:
        raise RuntimeError(
            f"repository resolution incomplete for {len(unresolved)} ebooks; rerun to resume"
        )
    print(
        json.dumps(
            build(arguments.root, books, repositories, catalog_digest),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
