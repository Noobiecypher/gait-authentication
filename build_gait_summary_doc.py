"""Build the downloadable Word summary from its Markdown source."""

import argparse
import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE = PROJECT_ROOT / "docs" / "Gait_Authentication_Project_Summary.md"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "Gait_Authentication_Project_Summary.docx"
INLINE_MARKUP = re.compile(r"(\[[^\]]+\]\([^)]+\)|\*\*.+?\*\*|`[^`]+`|\*[^*]+\*)")
LIST_MARKER = re.compile(r"^\s*([-*+]|\d+\.)\s+(.*)$")
TABLE_SEPARATOR = re.compile(r"^\|?[\s:|-]+\|?$")


def add_inline_text(paragraph, text):
    for part in INLINE_MARKUP.split(text):
        if not part:
            continue
        if part.startswith("["):
            label = re.match(r"\[([^\]]+)\]", part).group(1)
            paragraph.add_run(label)
        elif part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif part.startswith("*"):
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def add_table(document, lines):
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not TABLE_SEPARATOR.fullmatch(line.strip()):
            rows.append(cells)
    if not rows:
        return

    column_count = max(map(len, rows))
    table = document.add_table(rows=1, cols=column_count)
    table.style = "Table Grid"
    for row_index, cells in enumerate(rows):
        row = table.rows[0] if row_index == 0 else table.add_row()
        for column_index, cell in enumerate(cells):
            add_inline_text(row.cells[column_index].paragraphs[0], cell)
            if row_index == 0:
                for run in row.cells[column_index].paragraphs[0].runs:
                    run.bold = True


def add_text_block(document, lines):
    paragraphs = []
    for line in lines:
        match = LIST_MARKER.match(line)
        if match:
            style = "List Number" if match.group(1).endswith(".") else "List Bullet"
            paragraph = document.add_paragraph(style=style)
            add_inline_text(paragraph, match.group(2))
            paragraphs.append(paragraph)
        elif line[:1].isspace() and paragraphs:
            paragraphs[-1].add_run(" ")
            add_inline_text(paragraphs[-1], line.strip())
        else:
            if paragraphs:
                paragraphs[-1].add_run(" ")
            else:
                paragraphs.append(document.add_paragraph())
            add_inline_text(paragraphs[-1], line.strip())


def build_document(source=SOURCE, output=DEFAULT_OUTPUT):
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    document.styles["Normal"].font.name = "Aptos"
    document.styles["Normal"].font.size = Pt(10)

    lines = source.read_text(encoding="utf-8").splitlines()
    index = 0
    title_used = False
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue

        if line.startswith("```"):
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                code_lines.append(lines[index])
                index += 1
            paragraph = document.add_paragraph()
            run = paragraph.add_run("\n".join(code_lines))
            run.font.name = "Consolas"
            run.font.size = Pt(8)
            index += 1
            continue

        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            level = len(heading.group(1))
            if level == 1 and not title_used:
                paragraph = document.add_paragraph(style="Title")
                title_used = True
            else:
                paragraph = document.add_paragraph(
                    style=f"Heading {min(level, 4)}")
            add_inline_text(paragraph, heading.group(2))
            index += 1
            continue

        if "|" in line and index + 1 < len(lines) and TABLE_SEPARATOR.fullmatch(
            lines[index + 1].strip()
        ):
            table_lines = []
            while index < len(lines) and "|" in lines[index]:
                table_lines.append(lines[index])
                index += 1
            add_table(document, table_lines)
            continue

        block = []
        while index < len(lines) and lines[index].strip():
            if lines[index].startswith("```") or re.match(
                r"^#{1,6}\s+", lines[index]
            ):
                break
            if (
                "|" in lines[index]
                and index + 1 < len(lines)
                and TABLE_SEPARATOR.fullmatch(lines[index + 1].strip())
            ):
                break
            block.append(lines[index])
            index += 1
        add_text_block(document, block)

    output.parent.mkdir(parents=True, exist_ok=True)
    document.core_properties.title = "Gait Authentication Project Summary"
    document.save(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output .docx path (default: docs/Gait_Authentication_Project_Summary.docx)",
    )
    args = parser.parse_args()
    print(f"Saved {build_document(output=args.output)}")


if __name__ == "__main__":
    main()
