"""
Utility to turn a PDF into a UTF-8 text file.

The function `convert_pdf_to_text` can be imported by the agent, while the
module also exposes a small CLI (``python -m minisweagent.tools.pdf_to_text``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pdfminer.high_level import extract_text

from minisweagent.utils.log import logger


def convert_pdf_to_text(pdf_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Convert a PDF file into a UTF-8 encoded text file."""
    pdf = Path(pdf_path)
    if not pdf.exists():
        msg = f"PDF not found: {pdf}"
        raise FileNotFoundError(msg)
    if pdf.suffix.lower() != ".pdf":
        msg = f"Expected a PDF file, got '{pdf.suffix}' instead for {pdf}"
        raise ValueError(msg)

    text = extract_text(pdf)
    if not text.strip():
        logger.warning("No text extracted from %s", pdf)

    output = Path(output_path) if output_path else pdf.with_name(f"{pdf.stem}_text.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    logger.info("Wrote extracted text to %s", output)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert econ/finance PDFs into plain text.")
    parser.add_argument("pdf_path", type=str, help="Path to the input PDF file.")
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional explicit path for the resulting .txt file (defaults to <pdf>_text.txt).",
    )
    return parser


def main(args: list[str] | None = None) -> Path:
    parser = _build_parser()
    parsed = parser.parse_args(args=args)
    output = convert_pdf_to_text(parsed.pdf_path, parsed.output or None)
    print(output)
    return output


if __name__ == "__main__":
    main()
