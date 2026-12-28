#!/usr/bin/env python3
"""Rebuild an Open WebUI functions bundle from a filter plugin script.

The bundle is a JSON array with exactly one function entry whose `content`
must be the complete source of the script, verbatim. The bundle's identity
(title, author, version, ...) is NOT hard-coded here: every identity field
is read from the script's own module docstring, which carries an Open WebUI
header block (title/author/version/license/description/
required_open_webui_version/requirements). Fields the header does not
declare are simply left out of the JSON -- nothing is invented.

Usage:
    python3 build_bundle.py SOURCE [-o BUNDLE]

Arguments:
    SOURCE       path to the filter script to bundle
    -o BUNDLE    output path (default: SOURCE's stem + ".json")

    --check      exit 1 instead of writing when BUNDLE differs from the
                 freshly built bundle (for CI)

If the header is missing a value Open WebUI needs to import the function
(e.g. version), the missing value is prompted for on the command line.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Identity fields the source header may declare. Anything present becomes a
# manifest field verbatim; anything absent is left out of the JSON entirely.
IDENTITY_FIELDS = (
    "title",
    "author",
    "version",
    "license",
    "summary",
    "description",
    "required_open_webui_version",
    "requirements",
)

# Fields Open WebUI needs in order to import the function. If the header
# omits one of these, prompt the operator on the command line for it.
# Fields outside this list are optional and simply stay out of the JSON.
REQUIRED_FIELDS = ("title", "version")


def parse_identity(source: str) -> dict[str, str]:
    """Extract identity from the script's leading module docstring.

    The Open WebUI header block is YAML; parse it as such when possible and
    fall back to a line-oriented scan if no YAML parser is available. Only
    fields actually declared by the header are returned.
    """
    m = re.search(r'\A"""[^\n]*\n(.*?)^"""', source, re.S | re.M)
    header_text = m.group(1) if m else ""
    header: dict[str, str] = {}
    if header_text:
        try:
            import yaml

            loaded = yaml.safe_load(header_text)
            if isinstance(loaded, dict):
                header = {str(k): "" if v is None else str(v) for k, v in loaded.items()}
        except ImportError:
            header = _parse_header_lines(header_text)
    return {k: header[k] for k in IDENTITY_FIELDS if k in header}


def _parse_header_lines(text: str) -> dict[str, str]:
    """Minimal `key: value` / `key: >\\n    continuation` header parser."""
    header: dict[str, str] = {}
    key: str | None = None
    cont: list[str] = []

    def flush() -> None:
        if key is not None:
            header[key] = " ".join(cont) if cont else ""
            key, cont[:] = None, []

    for line in text.splitlines():
        km = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if km:
            flush()
            key, rest = km.group(1), km.group(2).strip()
            if rest in ("", ">"):
                cont = []
            else:
                cont = [rest]
        elif key is not None and line.strip():
            cont.append(line.strip())
    flush()
    return header


def _stdin_is_tty() -> bool:
    return sys.stdin.isatty()


def prompt_missing(identity: dict[str, str]) -> dict[str, str]:
    """Ask on the command line for required identity fields the header lacks."""
    missing = [f for f in REQUIRED_FIELDS if not identity.get(f)]
    for field in missing:
        while True:
            try:
                value = input(f"{field} missing from source header -> ").strip()
            except EOFError:
                print(f"{field}: required, but no terminal input available", file=sys.stderr)
                return identity
            if value:
                identity[field] = value
                break
    return identity


def build_bundle(source: Path, identity: dict[str, str]) -> str:
    content = source.read_text(encoding="utf-8")
    # The UI's short description: the header's `summary` line when present,
    # otherwise a short `description`, otherwise the title. Whatever the
    # header declares lives on in the manifest regardless.
    meta_description = identity.get("summary")
    if not meta_description:
        meta_description = identity.get("description") or identity.get("title", "")
    bundle = [
        {
            "id": source.stem,
            "name": identity.get("title", source.stem),
            "meta": {
                "description": meta_description,
                "type": "filter",
                # Only fields the source header (or a prompt) provided; an
                # absent field stays absent rather than being invented.
                "manifest": {k: identity[k] for k in IDENTITY_FIELDS if k in identity},
            },
            "content": content,
        }
    ]
    # The committed bundle carries no trailing newline; write byte-for-byte.
    return json.dumps(bundle, indent=2, ensure_ascii=False)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "source",
        type=Path,
        help="filter script to bundle",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        metavar="BUNDLE",
        help="bundle output path (default: SOURCE stem + .json)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the bundle on disk differs, without writing",
    )
    args = parser.parse_args(argv[1:])
    source = args.source
    bundle_path = args.output or source.with_suffix(".json")
    if not source.exists():
        print(f"source not found: {source}", file=sys.stderr)
        return 2

    identity = parse_identity(source.read_text(encoding="utf-8"))
    if args.check:
        # --check must never prompt; a header missing required fields can
        # never match the on-disk bundle, so just fail.
        identity = prompt_missing(identity) if _stdin_is_tty() else identity
    else:
        identity = prompt_missing(identity)
    missing = [f for f in REQUIRED_FIELDS if not identity.get(f)]
    if missing:
        print(f"cannot build: missing required identity field(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    text = build_bundle(source, identity)
    if args.check:
        current = bundle_path.read_text(encoding="utf-8") if bundle_path.exists() else ""
        if current == text:
            print(f"{bundle_path.name} is up to date")
            return 0
        print(f"{bundle_path.name} is OUT OF DATE -- run: python3 build_bundle.py")
        return 1
    bundle_path.write_text(text, encoding="utf-8")
    print(f"wrote {bundle_path.name} ({bundle_path.stat().st_size} bytes, version {identity['version']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))