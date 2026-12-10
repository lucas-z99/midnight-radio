"""Offline unit tests for PDF inspection, Marker JSON cleanup/reflow, EPUB writer, and models."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from midnight_radio.models import Paragraph, ParsedBook, ParsedChapter
from midnight_radio.parsers.base import BookParseError
from midnight_radio.parsers.epub import EpubParser
from midnight_radio.parsers.epub_writer import write_parsed_book_epub
from midnight_radio.parsers.pdf import (
    PdfDocumentInfo,
    PdfParser,
    PdfTocEntry,
    build_parsed_book_from_marker_json,
    inspect_pdf,
)
from midnight_radio.parsers.pdf_models import INDRA_REQUIRED_FILES, PdfModelManager
from midnight_radio.parsers.pdf_worker import resolve_pdftext_workers


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_minimal_pdf_bytes(
    page_texts: list[str],
    *,
    title: str | None = None,
    author: str | None = None,
    toc: list[tuple[str, int]] | None = None,
    toc_dests: list[str] | None = None,
) -> bytes:
    """Build a valid multi-page PDF 1.4 byte payload with optional Info and Outlines."""
    objects: list[bytes] = []

    def add_obj(body: str | bytes) -> int:
        raw = body.encode("latin-1") if isinstance(body, str) else body
        objects.append(raw)
        return len(objects)

    catalog_id = add_obj(b"")  # 1
    pages_id = add_obj(b"")  # 2
    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")  # 3

    page_ids: list[int] = []
    for raw_text in page_texts:
        lines = [line for line in raw_text.splitlines() if line] or [""]
        commands = ["BT", "/F1 11 Tf", "72 720 Td", "14 TL"]
        for line in lines:
            commands.append(f"({_pdf_escape(line)}) Tj T*")
        commands.append("ET")
        stream_bytes = "\n".join(commands).encode("latin-1")
        content_id = add_obj(
            b"<< /Length "
            + str(len(stream_bytes)).encode("ascii")
            + b" >>\nstream\n"
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Count {len(page_ids)} /Kids [{kids_str}] >>"
    ).encode("ascii")

    outlines_ref = ""
    if toc:
        outline_item_ids: list[int] = []
        base_id = len(objects) + 1
        outlines_id = base_id
        objects.append(b"")
        for idx, (entry_title, page_idx) in enumerate(toc):
            item_id = len(objects) + 1
            outline_item_ids.append(item_id)
            target_page_id = page_ids[page_idx]
            prev_part = f"/Prev {item_id - 1} 0 R " if idx > 0 else ""
            next_part = (
                f"/Next {item_id + 1} 0 R " if idx + 1 < len(toc) else ""
            )
            dest_spec = toc_dests[idx] if toc_dests is not None else "/XYZ 0 792 0"
            objects.append(
                (
                    f"<< /Title ({_pdf_escape(entry_title)}) "
                    f"/Parent {outlines_id} 0 R "
                    f"{prev_part}{next_part}"
                    f"/Dest [{target_page_id} 0 R {dest_spec}] >>"
                ).encode("latin-1")
            )
        objects[outlines_id - 1] = (
            f"<< /Type /Outlines /First {outline_item_ids[0]} 0 R "
            f"/Last {outline_item_ids[-1]} 0 R /Count {len(outline_item_ids)} >>"
        ).encode("ascii")
        outlines_ref = f" /Outlines {outlines_id} 0 R"

    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R{outlines_ref} >>"
    ).encode("ascii")

    info_ref = ""
    if title is not None or author is not None:
        info_fields = []
        if title is not None:
            info_fields.append(f"/Title ({_pdf_escape(title)})")
        if author is not None:
            info_fields.append(f"/Author ({_pdf_escape(author)})")
        info_id = add_obj(f"<< {' '.join(info_fields)} >>")
        info_ref = f" /Info {info_id} 0 R"

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R{info_ref} >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def _page_node(
    page_idx: int,
    children: list[dict[str, Any]],
    *,
    height: float = 792.0,
) -> dict[str, Any]:
    return {
        "id": f"/page/{page_idx}/Page/1",
        "block_type": "Page",
        "bbox": [0.0, 0.0, 612.0, height],
        "children": children,
    }


def _block(
    block_type: str,
    html_text: str,
    *,
    bbox: list[float] | None = None,
    children: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"/page/0/{block_type}/1",
        "block_type": block_type,
        "html": html_text,
        "bbox": bbox or [72.0, 200.0, 500.0, 240.0],
        "polygon": [],
        "children": children,
    }


def test_inspect_pdf_digital_vs_scanned_metadata_and_errors(tmp_path: Path) -> None:
    digital_pdf = tmp_path / "digital.pdf"
    body_para = (
        "Max Weber delivered this lecture on politics as a vocation in Munich "
        "explaining state legitimacy and authority."
    )
    digital_pdf.write_bytes(
        build_minimal_pdf_bytes(
            [
                "",
                body_para,
                body_para,
                body_para,
            ],
            title="Politics as a Vocation",
            author="Max Weber",
            toc=[("Introduction", 1), ("Part Two", 3)],
        )
    )

    info = inspect_pdf(digital_pdf)
    assert info.page_count == 4
    assert info.title == "Politics as a Vocation"
    assert info.author == "Max Weber"
    assert info.recommended_mode == "no_ocr"
    assert info.avg_chars_per_page >= 80.0
    assert info.toc == [
        PdfTocEntry(level=0, page_index=1, title="Introduction"),
        PdfTocEntry(level=0, page_index=3, title="Part Two"),
    ]
    assert info.cover_bytes is not None
    assert info.cover_bytes.startswith(b"\xff\xd8\xff")
    assert info.cover_media_type == "image/jpeg"

    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(build_minimal_pdf_bytes(["", "", ""]))
    scanned_info = inspect_pdf(scanned_pdf)
    assert scanned_info.recommended_mode == "fast"
    assert scanned_info.avg_chars_per_page == 0.0

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a pdf at all")
    with pytest.raises(BookParseError):
        inspect_pdf(corrupt_pdf)

    with pytest.raises(FileNotFoundError):
        inspect_pdf(tmp_path / "missing.pdf")


def test_marker_json_cleanup_preserves_bottom_orphans_dehyphenates_and_strips_noise() -> None:
    info = PdfDocumentInfo(
        page_count=5,
        title="Sample Treatise",
        author="A. Scholar",
        toc=[
            PdfTocEntry(level=0, page_index=1, title="Chapter One"),
            PdfTocEntry(level=0, page_index=3, title="Chapter Two"),
        ],
        avg_chars_per_page=500.0,
        recommended_mode="no_ocr",
        cover_bytes=b"\xff\xd8\xffdummy",
        cover_media_type="image/jpeg",
        page0_alnum_chars=12,
    )

    marker_doc = {
        "block_type": "Document",
        "children": [
            # Page 0: low-text scanned cover noise should be dropped
            _page_node(
                0,
                [_block("Table", "<table><tr><td>BROTHERS S S</td></tr></table>")],
            ),
            # Page 1: chapter 1 with footnotes, soft hyphen, quote, list, and bottom body orphan
            _page_node(
                1,
                [
                    _block("SectionHeader", "<h1>Chapter One</h1>", bbox=[72, 120, 300, 150]),
                    _block(
                        "Text",
                        (
                            '<p block-type="Text"><span id="page-1-0"></span>'
                            "In the modern state\u00ad, power claims <i>monopoly</i>"
                            '<a href="#page-47-1"><sup>1</sup></a> '
                            "and 'strives for his work.<a href=\"#page-47-1\">'1</a>"
                            "</p>"
                        ),
                    ),
                    _block(
                        "Text",
                        "<blockquote><p>Only the state holds force.</p></blockquote>",
                    ),
                    _block(
                        "ListGroup",
                        "",
                        children=[
                            _block("ListItem", "<li>First item</li>"),
                            _block("ListItem", "<li>Second item</li>"),
                        ],
                    ),
                    _block("Figure", "<p>Diagram 1</p>"),
                    _block("Caption", "<p>Figure 1: Unused diagram caption</p>"),
                    _block("Footnote", "<p>1 Original German footnote.</p>"),
                    # Repeating footer disguised as SectionHeader
                    _block(
                        "SectionHeader",
                        "<h2>POLITICS AS A VOCATION 1</h2>",
                        bbox=[150, 745, 380, 765],
                    ),
                    # Isolated bottom-of-page body line mislabeled as PageFooter!
                    _block(
                        "PageFooter",
                        "<p>However, the lord is directing the administra-</p>",
                        bbox=[72, 705, 500, 725],
                    ),
                ],
            ),
            # Page 2: continuation of split word + compound hyphen + footer + false heading
            _page_node(
                2,
                [
                    _block(
                        "SectionHeader",
                        "<h2>POLITICS AS A VOCATION 2</h2>",
                        bbox=[150, 35, 380, 55],
                    ),
                    _block("Text", '<p class="has-continuation">tion. He acts well-</p>'),
                    _block("Text", "<p>known in the capital.</p>"),
                    _block("SectionHeader", '<h3>cocks!"</h3>'),
                    _block("PageFooter", "<p>2</p>", bbox=[280, 750, 310, 770]),
                ],
            ),
            # Page 3: Chapter Two + repeating header + normal link + end-of-page sentence split
            _page_node(
                3,
                [
                    _block(
                        "SectionHeader",
                        "<h2>POLITICS AS A VOCATION 3</h2>",
                        bbox=[150, 35, 380, 55],
                    ),
                    _block("SectionHeader", "<h2>Chapter Two</h2>", bbox=[72, 120, 300, 150]),
                    _block(
                        "Text",
                        '<p>See <a href="#page-3-0">Chapter</a> 8 for details, and I gave</p>',
                    ),
                ],
            ),
            # Page 4: top-of-page continuation + Roman numeral page footer
            _page_node(
                4,
                [
                    _block("Text", "<p>you a deck of cards.</p>"),
                    _block("PageFooter", "<p>iv</p>", bbox=[280, 750, 310, 770]),
                ],
            ),
        ],
    }

    parsed = build_parsed_book_from_marker_json(
        marker_doc,
        info=info,
        file_hash="hash-123",
        fallback_title="Fallback Title",
    )

    assert parsed.title == "Sample Treatise"
    assert parsed.author == "A. Scholar"
    assert parsed.file_hash == "hash-123"
    assert len(parsed.chapters) == 2

    ch1 = parsed.chapters[0]
    assert ch1.title == "Chapter One"
    ch1_texts = [p.text for p in ch1.paragraphs]
    joined_ch1 = "\n".join(ch1_texts)
    assert "BROTHERS S S" not in joined_ch1
    assert "POLITICS AS A VOCATION" not in joined_ch1
    assert "Diagram 1" not in joined_ch1
    assert "Unused diagram caption" not in joined_ch1
    assert "Original German footnote" not in joined_ch1
    assert "In the modern state, power claims monopoly and 'strives for his work.'" in ch1_texts
    assert any(
        p.kind == "blockquote" and p.text == "Only the state holds force."
        for p in ch1.paragraphs
    )
    assert [p.text for p in ch1.paragraphs if p.kind == "li"] == ["First item", "Second item"]
    # Bottom orphan + cross-page dehyphenation + compound hyphen preserved!
    assert any(
        "However, the lord is directing the administration. He acts well-known in the capital."
        in t
        for t in ch1_texts
    )
    # False heading demoted to body paragraph
    assert any(p.kind == "p" and p.text == 'cocks!"' for p in ch1.paragraphs)

    ch2 = parsed.chapters[1]
    assert ch2.title == "Chapter Two"
    ch2_texts = [p.text for p in ch2.paragraphs]
    assert "See Chapter 8 for details, and I gave you a deck of cards." in ch2_texts
    assert "iv" not in ch2_texts


def test_clustered_toc_falls_back_to_headings_and_notes_split() -> None:
    # Mimics Weber PDF where all bookmarks cluster on pages 0..2 out of 48 pages.
    info = PdfDocumentInfo(
        page_count=48,
        title="Politics As a Vocation",
        author="Max Weber (1864-1920)",
        toc=[
            PdfTocEntry(level=0, page_index=0, title="/"),
            PdfTocEntry(level=0, page_index=1, title="1946"),
            PdfTocEntry(level=1, page_index=2, title="in 1919 by Duncker & Humblot, Munich.)"),
        ],
        avg_chars_per_page=1200.0,
        recommended_mode="no_ocr",
    )
    marker_doc = {
        "children": [
            _page_node(1, [_block("SectionHeader", "<h2>MAX WEBER</h2>")]),
            _page_node(2, [_block("Text", "<p>Opening lecture paragraph.</p>")]),
            _page_node(
                10,
                [
                    _block(
                        "SectionHeader",
                        "<h2>POLITICS AS A VOCATION 11</h2>",
                        bbox=[150, 745, 380, 765],
                    )
                ],
            ),
            _page_node(
                11,
                [
                    _block(
                        "SectionHeader",
                        "<h2>POLITICS AS A VOCATION 12</h2>",
                        bbox=[150, 745, 380, 765],
                    )
                ],
            ),
            _page_node(
                12,
                [
                    _block(
                        "SectionHeader",
                        "<h2>POLITICS AS A VOCATION 13</h2>",
                        bbox=[150, 745, 380, 765],
                    )
                ],
            ),
            _page_node(
                20,
                [
                    _block(
                        "Text",
                        (
                            "<p>knowing all the time that having hardly closed the  "
                            "POLITICS AS A VOCATION 21</p>"
                        ),
                        bbox=[71.0, 38.7, 399.0, 769.0],
                    )
                ],
            ),
            _page_node(
                21,
                [_block("Text", "<p>door the host has to justify himself.</p>")],
            ),
            _page_node(
                47,
                [
                    _block("SectionHeader", "<h2>NOTES</h2>"),
                    _block("Text", "<p>Endnote commentary on lecture.</p>"),
                ],
            ),
        ]
    }

    parsed = build_parsed_book_from_marker_json(
        marker_doc,
        info=info,
        file_hash="weber-hash",
        fallback_title="weber",
    )
    assert [ch.title for ch in parsed.chapters] == ["Politics As a Vocation", "NOTES"]
    assert [p.text for p in parsed.chapters[0].paragraphs] == [
        "MAX WEBER",
        "Opening lecture paragraph.",
        "knowing all the time that having hardly closed the door the host has to justify himself.",
    ]
    assert parsed.chapters[1].paragraphs[1].text == "Endnote commentary on lecture."


def test_epub_writer_round_trips_through_epub_parser(tmp_path: Path) -> None:
    parsed = ParsedBook(
        title="Written From PDF",
        author="Ada Lovelace",
        file_hash="source-pdf-sha256",
        cover_bytes=b"\x89PNG\r\n\x1a\nfake-cover",
        cover_media_type="image/png",
        chapters=[
            ParsedChapter(
                chapter_index=0,
                title="Part I",
                paragraphs=[
                    Paragraph(index=0, kind="h2", text="Part I"),
                    Paragraph(index=1, kind="p", text="Opening sentence from PDF."),
                    Paragraph(index=2, kind="blockquote", text="Quoted wisdom here."),
                    Paragraph(index=3, kind="li", text="Bullet one."),
                    Paragraph(index=4, kind="li", text="Bullet two."),
                ],
            ),
            ParsedChapter(
                chapter_index=1,
                title="Part II",
                paragraphs=[
                    Paragraph(index=0, kind="h2", text="Part II"),
                    Paragraph(index=1, kind="p", text="Closing paragraph."),
                ],
            ),
        ],
    )

    out_epub = tmp_path / "vault" / "books" / "Written From PDF.epub"
    write_parsed_book_epub(parsed, out_epub, source_hash="source-pdf-sha256")
    assert out_epub.is_file()

    reparsed = EpubParser().parse(out_epub)
    assert reparsed.title == "Written From PDF"
    assert reparsed.author == "Ada Lovelace"
    assert reparsed.cover_bytes == b"\x89PNG\r\n\x1a\nfake-cover"
    assert [ch.title for ch in reparsed.chapters] == ["Part I", "Part II"]
    assert [(p.kind, p.text) for p in reparsed.chapters[0].paragraphs] == [
        ("h2", "Part I"),
        ("p", "Opening sentence from PDF."),
        ("blockquote", "Quoted wisdom here."),
        ("li", "Bullet one."),
        ("li", "Bullet two."),
    ]


def test_pdf_parser_uses_injected_marker_runner(tmp_path: Path) -> None:
    pdf_path = tmp_path / "book.pdf"
    pdf_path.write_bytes(
        build_minimal_pdf_bytes(
            [
                "Chapter One\n" + "Word " * 30,
                "Middle\n" + "Word " * 30,
                "Chapter Two\n" + "Word " * 30,
            ],
            title="Parser Test",
            author="Tester",
            toc=[("Chapter One", 0), ("Chapter Two", 2)],
        )
    )
    calls: list[str] = []

    def fake_runner(path: Path, mode: str, models_dir: Path | None) -> dict[str, Any]:
        calls.append(mode)
        return {
            "children": [
                _page_node(0, [_block("Text", "<p>Chapter one body.</p>")]),
                _page_node(1, [_block("Text", "<p>Chapter one continued.</p>")]),
                _page_node(2, [_block("Text", "<p>Chapter two body.</p>")]),
            ]
        }

    parser = PdfParser(marker_runner=fake_runner)
    parsed = parser.parse(pdf_path)
    assert calls == ["no_ocr"]
    assert parsed.title == "Parser Test"
    assert [ch.title for ch in parsed.chapters] == ["Chapter One", "Chapter Two"]


def test_pdf_model_manager_lifecycle_offline(tmp_path: Path) -> None:
    models_dir = tmp_path / "models" / "indra"

    def fake_download(target_dir: Path) -> None:
        for name in INDRA_REQUIRED_FILES:
            (target_dir / name).write_bytes(b"ok")

    manager = PdfModelManager(models_dir, downloader=fake_download)
    assert manager.model_status() == "missing_model"

    async def _run() -> None:
        first = await manager.start_download()
        assert first["status"] in {"loading", "ready"}
        resolved = await manager.ensure_downloaded()
        assert resolved == models_dir
        assert manager.model_status() == "ready"
        again = await manager.start_download()
        assert again == {"status": "ready", "started": False, "error": None}

    asyncio.run(_run())

    bad_manager = PdfModelManager(
        tmp_path / "models" / "incomplete",
        downloader=lambda target: (target / "det.onnx").write_bytes(b"partial"),
    )
    with pytest.raises(RuntimeError, match="missing"):
        bad_manager.download_models()


def test_junk_office_pdf_title_falls_back_to_filename(tmp_path: Path) -> None:
    pdf_path = tmp_path / "Destruction And Creation.pdf"
    pdf_path.write_bytes(
        build_minimal_pdf_bytes(
            ["DESTRUCTION AND CREATION\n" + "Word " * 30],
            title="Microsoft Word - DESTRUCTION AND CREATION.doc",
            author="William Dettmer",
        )
    )

    info = inspect_pdf(pdf_path)
    assert info.title is None

    parser = PdfParser(
        marker_runner=lambda _p, _m, _d: {
            "children": [_page_node(0, [_block("Text", "<p>Body text here.</p>")])]
        }
    )
    parsed = parser.parse(pdf_path)
    assert parsed.title == "Destruction And Creation"


def test_inspect_pdf_extracts_dest_y_frac_and_ignores_defaults(tmp_path: Path) -> None:
    toc_entries = [
        ("XYZ Mid", 1),
        ("FitH Lower", 1),
        ("FitBH Upper", 1),
        ("FitR Box", 1),
        ("XYZ Top Default", 2),
        ("XYZ Null", 2),
        ("XYZ Bottom Default", 2),
        ("Fit Whole", 2),
    ]
    toc_dests = [
        "/XYZ 72 396 0",
        "/FitH 198",
        "/FitBH 594",
        "/FitR 72 100 540 594",
        "/XYZ 0 792 0",
        "/XYZ null null null",
        "/XYZ 0 0 0",
        "/Fit",
    ]
    pdf_path = tmp_path / "dests.pdf"
    pdf_path.write_bytes(
        build_minimal_pdf_bytes(
            ["Cover", "Page 1 prose " * 12, "Page 2 prose " * 12],
            title="Dest Test",
            author="Author",
            toc=toc_entries,
            toc_dests=toc_dests,
        )
    )

    info = inspect_pdf(pdf_path)
    assert [(e.title, e.page_index, e.y_frac) for e in info.toc] == [
        ("XYZ Mid", 1, 0.5),
        ("FitH Lower", 1, 0.75),
        ("FitBH Upper", 1, 0.25),
        ("FitR Box", 1, 0.25),
        ("XYZ Top Default", 2, None),
        ("XYZ Null", 2, None),
        ("XYZ Bottom Default", 2, None),
        ("Fit Whole", 2, None),
    ]

    rotated_pdf = tmp_path / "rotated.pdf"
    raw_rotated = build_minimal_pdf_bytes(
        ["Cover", "Page 1 " * 12, "Page 2 " * 12],
        toc=[("Mid", 1), ("End", 2)],
        toc_dests=["/XYZ 72 396 0", "/XYZ 72 396 0"],
    ).replace(b"/MediaBox [0 0 612 792]", b"/MediaBox [0 0 612 792] /Rotate 90")
    rotated_pdf.write_bytes(raw_rotated)
    rotated_info = inspect_pdf(rotated_pdf)
    assert [e.y_frac for e in rotated_info.toc] == [None, None]


def test_toc_splits_mid_page_reflows_cross_page_sentence_and_preserves_headings() -> None:
    info = PdfDocumentInfo(
        page_count=5,
        title="The Brothers Test",
        author="F. Author",
        toc=[
            PdfTocEntry(level=0, page_index=1, title="Chapter 1 - Introduction"),
            PdfTocEntry(level=0, page_index=2, title="Chapter 2 - So Be It! So Be It!"),
            PdfTocEntry(level=0, page_index=3, title="BOOK II"),
            PdfTocEntry(level=1, page_index=3, title="Chapter 3 - Elders"),
            PdfTocEntry(level=1, page_index=4, title="The Return"),
        ],
        avg_chars_per_page=400.0,
        recommended_mode="no_ocr",
        page0_alnum_chars=5,
    )

    marker_doc = {
        "children": [
            _page_node(0, [_block("SectionHeader", "<h1>Title</h1>")]),
            _page_node(
                1,
                [
                    _block("SectionHeader", "<h2>Chapter 1</h2>"),
                    _block("SectionHeader", "<h2>Introduction</h2>"),
                    _block(
                        "Text",
                        "<p>She watched him climb over wattle fences to</p>",
                    ),
                ],
            ),
            _page_node(
                2,
                [
                    _block("Text", "<p>spend the night in gardens.</p>"),
                    _block("SectionHeader", "<h2>Chapter 2</h2>"),
                    _block("SectionHeader", "<h2>So Be It! So Be It!</h2>"),
                    _block("Text", '<p>"Elders!"</p>'),
                    _block("Text", "<p>He felt deeply unfor-</p>"),
                ],
            ),
            _page_node(
                3,
                [
                    _block("Text", "<p>tunate about the mistake.</p>"),
                    _block("SectionHeader", "<h1>BOOK II</h1>"),
                    _block("SectionHeader", "<h2>Chapter 3</h2>"),
                    _block("SectionHeader", "<h2>Elders</h2>"),
                    _block("Text", "<p>Inside the cell.</p>"),
                ],
            ),
            _page_node(
                4,
                [
                    _block("Text", "<p>Closing thought of chapter three.</p>"),
                    _block("SectionHeader", "<h2>Chapter 4</h2>"),
                    _block("SectionHeader", "<h2>The Return</h2>"),
                    _block("Text", "<p>He returned at dawn.</p>"),
                ],
            ),
        ]
    }

    parsed = build_parsed_book_from_marker_json(
        marker_doc,
        info=info,
        file_hash="karamazov-style-hash",
        fallback_title="Fallback",
    )
    assert [ch.title for ch in parsed.chapters] == [
        "Chapter 1 - Introduction",
        "Chapter 2 - So Be It! So Be It!",
        "Chapter 3 - Elders",
        "The Return",
    ]

    ch1, ch2, ch3, ch4 = parsed.chapters
    assert [(p.kind, p.text) for p in ch1.paragraphs] == [
        ("h2", "Chapter 1"),
        ("h2", "Introduction"),
        ("p", "She watched him climb over wattle fences to spend the night in gardens."),
    ]
    assert [(p.kind, p.text) for p in ch2.paragraphs] == [
        ("h2", "Chapter 2"),
        ("h2", "So Be It! So Be It!"),
        ("p", '"Elders!"'),
        ("p", "He felt deeply unfortunate about the mistake."),
    ]
    assert [(p.kind, p.text) for p in ch3.paragraphs] == [
        ("h1", "BOOK II"),
        ("h2", "Chapter 3"),
        ("h2", "Elders"),
        ("p", "Inside the cell."),
        ("p", "Closing thought of chapter three."),
    ]
    assert [(p.kind, p.text) for p in ch4.paragraphs] == [
        ("h2", "Chapter 4"),
        ("h2", "The Return"),
        ("p", "He returned at dawn."),
    ]


def test_toc_splits_mid_page_via_y_frac_and_preserves_same_page_nested_prose() -> None:
    info = PdfDocumentInfo(
        page_count=5,
        title="Textbook",
        author="Dr. Reader",
        toc=[
            PdfTocEntry(level=0, page_index=1, title="1. Introduction", y_frac=0.10),
            PdfTocEntry(level=1, page_index=1, title="1.1 Background", y_frac=0.55),
            PdfTocEntry(level=0, page_index=2, title="Chapter III", y_frac=0.47),
            PdfTocEntry(level=0, page_index=3, title="Epilogue", y_frac=0.50),
            PdfTocEntry(level=0, page_index=4, title="Appendix", y_frac=0.96),
        ],
        avg_chars_per_page=500.0,
        recommended_mode="no_ocr",
        page0_alnum_chars=8,
    )

    marker_doc = {
        "children": [
            _page_node(0, [_block("SectionHeader", "<h1>Textbook</h1>")]),
            _page_node(
                1,
                [
                    _block(
                        "SectionHeader",
                        "<h1>1. Introduction</h1>",
                        bbox=[72.0, 80.0, 300.0, 104.0],
                    ),
                    _block(
                        "Text",
                        "<p>Overview prose belonging strictly to Introduction.</p>",
                        bbox=[72.0, 120.0, 500.0, 350.0],
                    ),
                    _block(
                        "SectionHeader",
                        "<h2>1.1 Background</h2>",
                        bbox=[72.0, 430.0, 300.0, 460.0],
                    ),
                    _block(
                        "Text",
                        "<p>Detailed background text.</p>",
                        bbox=[72.0, 470.0, 500.0, 560.0],
                    ),
                ],
            ),
            _page_node(
                2,
                [
                    _block(
                        "Text",
                        "<p>More background finishing on page two.</p>",
                        bbox=[72.0, 120.0, 500.0, 380.0],
                    ),
                    _block(
                        "SectionHeader",
                        "<h2>3.</h2>",
                        bbox=[72.0, 396.0, 160.0, 428.0],
                    ),
                    _block(
                        "Text",
                        "<p>Text of section three.</p>",
                        bbox=[72.0, 440.0, 500.0, 520.0],
                    ),
                ],
            ),
            _page_node(
                3,
                [
                    _block(
                        "Text",
                        "<p>End of section three.</p>",
                        bbox=[72.0, 120.0, 500.0, 240.0],
                    ),
                    _block(
                        "Text",
                        "<p>Untitled opening paragraph of epilogue.</p>",
                        bbox=[72.0, 396.0, 500.0, 475.0],
                    ),
                ],
            ),
            _page_node(
                4,
                [
                    _block(
                        "Text",
                        "<p>Top of page four content.</p>",
                        bbox=[72.0, 120.0, 500.0, 240.0],
                    ),
                ],
            ),
        ]
    }

    parsed = build_parsed_book_from_marker_json(
        marker_doc,
        info=info,
        file_hash="textbook-yfrac-hash",
        fallback_title="Textbook",
    )
    assert [ch.title for ch in parsed.chapters] == [
        "1. Introduction",
        "1.1 Background",
        "Chapter III",
        "Epilogue",
        "Appendix",
    ]
    assert [p.text for p in parsed.chapters[0].paragraphs] == [
        "1. Introduction",
        "Overview prose belonging strictly to Introduction.",
    ]
    assert [p.text for p in parsed.chapters[1].paragraphs] == [
        "1.1 Background",
        "Detailed background text.",
        "More background finishing on page two.",
    ]
    assert [p.text for p in parsed.chapters[2].paragraphs] == [
        "3.",
        "Text of section three.",
        "End of section three.",
    ]
    assert [p.text for p in parsed.chapters[3].paragraphs] == [
        "Untitled opening paragraph of epilogue.",
    ]
    assert [p.text for p in parsed.chapters[4].paragraphs] == [
        "Top of page four content.",
    ]


def test_margin_noise_preserves_numbered_chapter_headings_while_stripping_running_headers() -> None:
    pages = [
        _page_node(0, [_block("SectionHeader", "<h1>THE NOVEL TITLE</h1>")]),
        _page_node(
            1,
            [
                _block("SectionHeader", "<h2>Chapter 1</h2>", bbox=[72.0, 70.0, 220.0, 95.0]),
                _block(
                    "Text",
                    "<p>Chapter 1 was only the beginning.</p>",
                    bbox=[72.0, 100.0, 500.0, 140.0],
                ),
            ],
        ),
        _page_node(
            2,
            [
                _block("Text", "<p>THE NOVEL TITLE</p>", bbox=[180.0, 30.0, 420.0, 50.0]),
                _block(
                    "SectionHeader",
                    "<h2>THE NOVEL TITLE 3</h2>",
                    bbox=[180.0, 745.0, 420.0, 765.0],
                ),
                _block("Text", "<p>Still in chapter one.</p>"),
            ],
        ),
        _page_node(
            3,
            [
                _block("SectionHeader", "<h2>Chapter 2</h2>", bbox=[72.0, 70.0, 220.0, 95.0]),
                _block(
                    "SectionHeader",
                    "<h2>THE NOVEL TITLE 4</h2>",
                    bbox=[180.0, 745.0, 420.0, 765.0],
                ),
                _block("Text", "<p>Opening of chapter two.</p>"),
            ],
        ),
        _page_node(
            4,
            [
                _block("Text", "<p>THE NOVEL TITLE</p>", bbox=[180.0, 30.0, 420.0, 50.0]),
                _block("Text", "<p>CHAPTER 2</p>", bbox=[220.0, 750.0, 380.0, 770.0]),
                _block(
                    "SectionHeader",
                    "<h2>THE NOVEL TITLE 5</h2>",
                    bbox=[180.0, 745.0, 420.0, 765.0],
                ),
                _block("Text", "<p>Middle of chapter two.</p>"),
            ],
        ),
        _page_node(
            5,
            [
                _block("SectionHeader", "<h2>Chapter 3</h2>", bbox=[72.0, 70.0, 220.0, 95.0]),
                _block("Text", "<p>CHAPTER 2</p>", bbox=[220.0, 750.0, 380.0, 770.0]),
                _block("Text", "<p>Opening of chapter three.</p>"),
            ],
        ),
        _page_node(
            6,
            [
                _block("Text", "<p>THE NOVEL TITLE</p>", bbox=[180.0, 30.0, 420.0, 50.0]),
                _block("Text", "<p>CHAPTER 2</p>", bbox=[220.0, 750.0, 380.0, 770.0]),
                _block(
                    "Text",
                    "<p>End of sixth page. THE NOVEL TITLE 7</p>",
                    bbox=[72.0, 685.0, 500.0, 765.0],
                ),
            ],
        ),
        _page_node(
            7,
            [
                _block("SectionHeader", "<h2>Chapter 4</h2>", bbox=[72.0, 70.0, 220.0, 95.0]),
                _block("Text", "<p>Opening of chapter four.</p>"),
            ],
        ),
        _page_node(
            8,
            [
                _block("Text", "<p>THE NOVEL TITLE</p>", bbox=[180.0, 30.0, 420.0, 50.0]),
                _block("Text", "<p>Closing of chapter four.</p>"),
            ],
        ),
        _page_node(9, [_block("Text", "<p>Final words.</p>")]),
    ]
    marker_doc = {"children": pages}

    info_with_toc = PdfDocumentInfo(
        page_count=10,
        title="The Novel Title",
        author="Novelist",
        toc=[
            PdfTocEntry(level=0, page_index=1, title="Chapter 1"),
            PdfTocEntry(level=0, page_index=3, title="Chapter 2"),
            PdfTocEntry(level=0, page_index=5, title="Chapter 3"),
            PdfTocEntry(level=0, page_index=7, title="Chapter 4"),
        ],
        avg_chars_per_page=400.0,
        recommended_mode="no_ocr",
        page0_alnum_chars=15,
    )
    parsed_with_toc = build_parsed_book_from_marker_json(
        marker_doc,
        info=info_with_toc,
        file_hash="margin-toc-hash",
        fallback_title="The Novel Title",
    )
    assert [ch.title for ch in parsed_with_toc.chapters] == [
        "Chapter 1",
        "Chapter 2",
        "Chapter 3",
        "Chapter 4",
    ]
    all_texts_toc = [p.text for ch in parsed_with_toc.chapters for p in ch.paragraphs]
    assert "Chapter 1" in all_texts_toc
    assert "Chapter 2" in all_texts_toc
    assert "Chapter 3" in all_texts_toc
    assert "Chapter 4" in all_texts_toc
    assert "Chapter 1 was only the beginning." in all_texts_toc
    assert "End of sixth page." in all_texts_toc
    assert "THE NOVEL TITLE" not in all_texts_toc
    assert "CHAPTER 2" not in all_texts_toc
    assert not any("THE NOVEL TITLE" in t for t in all_texts_toc)

    info_no_toc = PdfDocumentInfo(
        page_count=10,
        title="The Novel Title",
        author="Novelist",
        toc=[],
        avg_chars_per_page=400.0,
        recommended_mode="no_ocr",
        page0_alnum_chars=15,
    )
    parsed_no_toc = build_parsed_book_from_marker_json(
        marker_doc,
        info=info_no_toc,
        file_hash="margin-notoc-hash",
        fallback_title="The Novel Title",
    )
    assert [ch.title for ch in parsed_no_toc.chapters] == [
        "Chapter 1",
        "Chapter 2",
        "Chapter 3",
        "Chapter 4",
    ]
    all_texts_no_toc = [p.text for ch in parsed_no_toc.chapters for p in ch.paragraphs]
    assert "Chapter 1 was only the beginning." in all_texts_no_toc
    assert "End of sixth page." in all_texts_no_toc
    assert "CHAPTER 2" not in all_texts_no_toc
    assert not any("THE NOVEL TITLE" in t for t in all_texts_no_toc)


def test_pdf_worker_resolves_bounded_pdftext_workers() -> None:
    from marker.config.parser import ConfigParser

    assert resolve_pdftext_workers(1) == 1
    assert resolve_pdftext_workers(2) == 1
    assert resolve_pdftext_workers(4) == 2
    assert resolve_pdftext_workers(8) == 4
    assert resolve_pdftext_workers(16) == 4
    assert resolve_pdftext_workers(0) == 1

    cfg = ConfigParser(
        {
            "mode": "no_ocr",
            "disable_multiprocessing": False,
            "pdftext_workers": 4,
            "output_format": "json",
        }
    ).generate_config_dict()
    assert cfg["pdftext_workers"] == 4



