#!/usr/bin/env python3
"""Prepare the Qwen-tokenized Math+SciFi corpus and embedding subset.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phase_the_first.corpora.qwen_tokens import prepare_qwen_token_corpus


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--repository", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    paths = prepare_qwen_token_corpus(
        args.corpus,
        args.spans,
        args.output_directory,
        repository=args.repository,
        revision=args.revision,
    )
    print(paths.manifest)


if __name__ == "__main__":
    main()
