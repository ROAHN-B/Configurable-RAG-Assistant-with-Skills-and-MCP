import argparse
import json
import os
import sys
from dataclasses import asdict

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # noisy on Windows, harmless

from app.parsing import parse_document  # noqa: E402

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--full", action="store_true", help="show whole text, not a preview")
    parser.add_argument("--out", help="also save all blocks as JSON (UTF-8)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy codepage
    blocks = parse_document(args.path)

    for i, b in enumerate(blocks):
        text = b.text if args.full else b.text.replace("\n", " ")[:120]
        print(f"[{i:02d}] {b.kind:<5} page={b.page} heading={b.heading!r}")
        print(f"     {text}\n")
    print(f"{len(blocks)} blocks, {sum(b.kind == 'table' for b in blocks)} tables")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump([asdict(b) for b in blocks], f, ensure_ascii=False, indent=2)
        print(f"saved to {args.out}")


if __name__ == "__main__":
    main()