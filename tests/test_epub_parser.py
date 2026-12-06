"""Offline unit tests for EpubParser and BookParser conformance."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest
from ebooklib import epub

from midnight_radio.models import Paragraph
from midnight_radio.parsers import BookParseError, BookParser, EpubParser
from midnight_radio.parsers.epub import reflow_paragraphs


def _write_raw_epub(
    dest: Path,
    *,
    opf_xml: str,
    files: dict[str, bytes | str],
) -> Path:
    """Create a minimal EPUB zip archive directly for exact edge-case markup tests."""
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        for rel_path, content in files.items():
            zf.writestr(f"OEBPS/{rel_path}", content)
    return dest


def test_epub_parser_implements_book_parser_protocol() -> None:
    parser = EpubParser()
    assert isinstance(parser, BookParser)


def test_parse_spine_metadata_toc_and_cover(tmp_path: Path) -> None:
    epub_path = tmp_path / "sample.epub"
    cover_bytes = b"\x89PNG\r\n\x1a\nfake-cover-data"

    book = epub.EpubBook()
    book.set_identifier("urn:uuid:11111111-2222-3333-4444-555555555555")
    book.set_title("Midnight Test Book")
    book.set_language("en")
    book.add_author("Jane Doe")
    book.add_author("John Smith")
    book.set_cover("Images/cover.png", cover_bytes, create_page=False)

    cover_page = epub.EpubHtml(title="Cover", file_name="Text/cover_page.xhtml", lang="en")
    cover_page.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        '<body><div><img src="../Images/cover.png" alt="Cover"/></div></body>'
        "</html>"
    )

    ch2 = epub.EpubHtml(title="Second", file_name="Text/ch2.xhtml", lang="en")
    ch2.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>Head Chapter Two</title></head>"
        "<body><h2>Heading Two</h2><p>Second chapter body.</p></body>"
        "</html>"
    )

    ch1 = epub.EpubHtml(title="First", file_name="Text/ch1.xhtml", lang="en")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body><p>First chapter body.</p></body>"
        "</html>"
    )

    blank = epub.EpubHtml(title="Blank", file_name="Text/blank.xhtml", lang="en")
    blank.content = '<html xmlns="http://www.w3.org/1999/xhtml"><body>   </body></html>'

    ch3 = epub.EpubHtml(title="ch3", file_name="Text/ch3.xhtml", lang="en")
    ch3.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body><p>Third chapter without TOC, heading, or title.</p></body>"
        "</html>"
    )

    for item in (cover_page, ch1, ch2, blank, ch3):
        book.add_item(item)

    # Deliberately place ch1 after ch2 in TOC fragment vs spine order, and test fragment preference
    book.toc = (
        (
            epub.Section("Part One", href="Text/ch1.xhtml#part"),
            [
                epub.Link("Text/ch1.xhtml#sec1", "Fragment Title", "c1_frag"),
                epub.Link("Text/ch1.xhtml", "Chapter One: Arrival", "c1_exact"),
            ],
        ),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    # Spine puts nav, cover_page, ch1, blank, ch2, ch3
    book.spine = ["nav", cover_page, ch1, blank, ch2, ch3]

    epub.write_epub(
        str(epub_path),
        book,
        options={"raise_exceptions": True, "epub3_pages": False},
    )

    parsed = EpubParser().parse(epub_path)

    assert parsed.title == "Midnight Test Book"
    assert parsed.author == "Jane Doe, John Smith"
    assert parsed.file_hash == hashlib.sha256(epub_path.read_bytes()).hexdigest()
    assert parsed.cover_bytes == cover_bytes
    assert parsed.cover_media_type == "image/png"

    # nav, cover_page, and blank must be skipped; indices must be contiguous 0..2
    assert [ch.chapter_index for ch in parsed.chapters] == [0, 1, 2]
    assert [ch.title for ch in parsed.chapters] == [
        "Chapter One: Arrival",  # non-fragment TOC entry wins over #sec1
        "Heading Two",           # first heading fallback when not in TOC
        "Chapter 3",             # Chapter N fallback when no TOC, heading, or <title>
    ]
    assert parsed.chapters[0].paragraphs == [
        Paragraph(index=0, kind="p", text="First chapter body.")
    ]
    assert parsed.chapters[1].paragraphs == [
        Paragraph(index=0, kind="h2", text="Heading Two"),
        Paragraph(index=1, kind="p", text="Second chapter body."),
    ]


def test_chapter_title_head_fallback_and_generic_title_filtering(tmp_path: Path) -> None:
    epub_path = tmp_path / "titles.epub"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Titles Test</dc:title>
    <dc:identifier id="uid">id-titles</dc:identifier>
  </metadata>
  <manifest>
    <item id="c1" href="epilogue.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="section_two.xhtml" media-type="application/xhtml+xml"/>
    <item id="c3" href="section_three.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/>
    <itemref idref="c2"/>
    <itemref idref="c3"/>
  </spine>
</package>"""
    _write_raw_epub(
        epub_path,
        opf_xml=opf,
        files={
            "epilogue.xhtml": (
                '<html xmlns="http://www.w3.org/1999/xhtml">'
                "<head><title>Epilogue Title</title></head>"
                "<body><p>Body without heading.</p></body></html>"
            ),
            "section_two.xhtml": (
                '<html xmlns="http://www.w3.org/1999/xhtml">'
                "<head><title>section_two</title></head>"
                "<body><p>Filename stem title should be ignored.</p></body></html>"
            ),
            "section_three.xhtml": (
                '<html xmlns="http://www.w3.org/1999/xhtml">'
                "<head><title>Unknown</title></head>"
                "<body><p>Generic Unknown title should be ignored.</p></body></html>"
            ),
        },
    )

    parsed = EpubParser().parse(epub_path)
    assert [ch.title for ch in parsed.chapters] == [
        "Epilogue Title",
        "Chapter 2",
        "Chapter 3",
    ]


def test_parse_book_without_cover_and_with_epub2_ncx_toc(tmp_path: Path) -> None:
    epub_path = tmp_path / "epub2.epub"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>EPUB2 Classic</dc:title>
    <dc:creator>Classic Author</dc:creator>
    <dc:identifier id="uid">id-1</dc:identifier>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="c1"/>
  </spine>
</package>"""
    ncx = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="id-1"/></head>
  <docTitle><text>EPUB2 Classic</text></docTitle>
  <navMap>
    <navPoint id="np1" playOrder="1">
      <navLabel><text>Prologue (NCX)</text></navLabel>
      <content src="ch1.xhtml"/>
    </navPoint>
  </navMap>
</ncx>"""
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body><p>Opening &mdash; with&nbsp;entities.</p></body>"
        "</html>"
    )
    _write_raw_epub(epub_path, opf_xml=opf, files={"toc.ncx": ncx, "ch1.xhtml": ch1})

    parsed = EpubParser().parse(epub_path)
    assert parsed.cover_bytes is None
    assert parsed.cover_media_type is None
    assert len(parsed.chapters) == 1
    assert parsed.chapters[0].title == "Prologue (NCX)"
    assert parsed.chapters[0].paragraphs == [
        Paragraph(index=0, kind="p", text="Opening — with entities.")
    ]


def test_cover_fallback_via_opf_meta(tmp_path: Path) -> None:
    epub_path = tmp_path / "opf_cover.epub"
    img = b"\xff\xd8\xff\xe0fake-jpeg"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>OPF Cover Book</dc:title>
    <dc:identifier id="uid">id-2</dc:identifier>
    <meta name="cover" content="my-art"/>
  </metadata>
  <manifest>
    <item id="my-art" href="art.jpg" media-type="image/jpeg"/>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/>
  </spine>
</package>"""
    ch1 = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Text.</p></body></html>'
    _write_raw_epub(epub_path, opf_xml=opf, files={"art.jpg": img, "ch1.xhtml": ch1})

    parsed = EpubParser().parse(epub_path)
    assert parsed.cover_bytes == img
    assert parsed.cover_media_type == "image/jpeg"


def test_strips_non_spoken_elements_and_preserves_pagebreak_tail(tmp_path: Path) -> None:
    epub_path = tmp_path / "cleaning.epub"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Clean Test</dc:title>
    <dc:identifier id="uid">id-clean</dc:identifier>
  </metadata>
  <manifest>
    <item id="tocdoc" href="toc_manual.xhtml" media-type="application/xhtml+xml"/>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="tocdoc"/>
    <itemref idref="c1"/>
    <itemref idref="c2"/>
  </spine>
</package>"""

    # Manual TOC doc without properties="nav", containing a heading + <nav epub:type="toc">
    tocdoc = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        "<body><h1>Table of Contents</h1>"
        '<nav epub:type="toc"><ol><li><a href="ch1.xhtml">One</a></li></ol></nav>'
        "</body></html>"
    )
    # Explicit xmlns:epub on <html> with self-closing and paired pagebreaks + footnotes
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        "<body>"
        "<script>alert('ignore');</script>"
        "<style>.hidden { display: none; }</style>"
        '<nav role="doc-toc"><ol><li>Skip this nav</li></ol></nav>'
        '<p>Before self-closing <span epub:type="pagebreak" title="42"/>and trailing words.</p>'
        '<p>Before paired <span epub:type="pagebreak">43</span>after paired.</p>'
        '<p>Fact one<sup><a href="#fn1">1</a></sup> and two<a href="#fn2"><sup>2</sup></a> '
        'and note<a epub:type="noteref" href="#fn3">3</a> end.</p>'
        "<p>Keep 10<sup>6</sup> and 1<sup>st</sup> intact.</p>"
        "</body></html>"
    )
    # Missing xmlns:epub on <html>: parser must still detect epub:type="pagebreak"
    ch2 = (
        "<html><body>"
        '<p>No xmlns <span epub:type="pagebreak" title="99"/>keeps trailing text.</p>'
        "</body></html>"
    )

    _write_raw_epub(
        epub_path,
        opf_xml=opf,
        files={"toc_manual.xhtml": tocdoc, "ch1.xhtml": ch1, "ch2.xhtml": ch2},
    )

    parsed = EpubParser().parse(epub_path)
    assert len(parsed.chapters) == 2

    assert [p.text for p in parsed.chapters[0].paragraphs] == [
        "Before self-closing and trailing words.",
        "Before paired after paired.",
        "Fact one and two and note end.",
        "Keep 106 and 1st intact.",
    ]
    assert [p.text for p in parsed.chapters[1].paragraphs] == [
        "No xmlns keeps trailing text.",
    ]


def test_leaf_block_extraction_containers_inline_and_dividers(tmp_path: Path) -> None:
    epub_path = tmp_path / "blocks.epub"
    book = epub.EpubBook()
    book.set_identifier("id-blocks")
    book.set_title("Blocks")
    book.set_language("en")

    ch1 = epub.EpubHtml(title="Blocks", file_name="ch1.xhtml", lang="en")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h1>Chapter Heading</h1>"
        "<p><em>In</em>credible line one<br/>line two.</p>"
        "<blockquote><p>First quoted paragraph.</p><p>Second quoted paragraph.</p></blockquote>"
        "<blockquote>Direct blockquote text.</blockquote>"
        "<ul>"
        "  <li><p>Wrapped list item.</p></li>"
        "  <li>Plain list item<ul><li>Nested list item</li></ul></li>"
        "</ul>"
        "<p>* * *</p>"
        "<p>❦</p>"
        "</body></html>"
    )
    book.add_item(ch1)
    book.add_item(epub.EpubNcx())
    book.spine = [ch1]
    epub.write_epub(str(epub_path), book, options={"raise_exceptions": True})

    parsed = EpubParser().parse(epub_path)
    assert len(parsed.chapters) == 1
    assert parsed.chapters[0].paragraphs == [
        Paragraph(index=0, kind="h1", text="Chapter Heading"),
        Paragraph(index=1, kind="p", text="Incredible line one line two."),
        Paragraph(index=2, kind="blockquote", text="First quoted paragraph."),
        Paragraph(index=3, kind="blockquote", text="Second quoted paragraph."),
        Paragraph(index=4, kind="blockquote", text="Direct blockquote text."),
        Paragraph(index=5, kind="li", text="Wrapped list item."),
        Paragraph(index=6, kind="li", text="Plain list item"),
        Paragraph(index=7, kind="li", text="Nested list item"),
        Paragraph(index=8, kind="p", text="* * *"),
        Paragraph(index=9, kind="p", text="❦"),
    ]


def test_legacy_div_br_fallback(tmp_path: Path) -> None:
    epub_path = tmp_path / "legacy.epub"
    book = epub.EpubBook()
    book.set_identifier("id-legacy")
    book.set_title("Legacy")
    book.set_language("en")

    ch1 = epub.EpubHtml(title="Legacy", file_name="ch1.xhtml", lang="en")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<div>First legacy line.<br/>Second legacy line.</div>"
        "<div>Outer <em>inline</em><div>Nested div text.</div>Trailing text.</div>"
        "Loose body text.<br/>Final line."
        "</body></html>"
    )
    book.add_item(ch1)
    book.add_item(epub.EpubNcx())
    book.spine = [ch1]
    epub.write_epub(str(epub_path), book, options={"raise_exceptions": True})

    parsed = EpubParser().parse(epub_path)
    assert len(parsed.chapters) == 1
    assert parsed.chapters[0].paragraphs == [
        Paragraph(index=0, kind="p", text="First legacy line."),
        Paragraph(index=1, kind="p", text="Second legacy line."),
        Paragraph(index=2, kind="p", text="Outer inline"),
        Paragraph(index=3, kind="p", text="Nested div text."),
        Paragraph(index=4, kind="p", text="Trailing text."),
        Paragraph(index=5, kind="p", text="Loose body text."),
        Paragraph(index=6, kind="p", text="Final line."),
    ]


def test_parser_error_cases(tmp_path: Path) -> None:
    parser = EpubParser()

    with pytest.raises(FileNotFoundError):
        parser.parse(tmp_path / "does_not_exist.epub")

    bad_zip = tmp_path / "corrupt.epub"
    bad_zip.write_bytes(b"not a zip archive at all")
    with pytest.raises(BookParseError):
        parser.parse(bad_zip)

    empty_epub = tmp_path / "empty.epub"
    book = epub.EpubBook()
    book.set_identifier("id-empty")
    book.set_title("Empty Book")
    book.set_language("en")
    blank = epub.EpubHtml(title="Empty", file_name="blank.xhtml", lang="en")
    blank.content = '<html xmlns="http://www.w3.org/1999/xhtml"><body>  </body></html>'
    book.add_item(blank)
    book.add_item(epub.EpubNcx())
    book.spine = [blank]
    epub.write_epub(str(empty_epub), book, options={"raise_exceptions": True})

    with pytest.raises(BookParseError):
        parser.parse(empty_epub)


def test_reflow_mid_sentence_paragraph_breaks_and_boundaries(tmp_path: Path) -> None:
    epub_path = tmp_path / "reflow.epub"
    book = epub.EpubBook()
    book.set_identifier("id-reflow")
    book.set_title("Reflow Book")
    book.set_language("en")

    ch1 = epub.EpubHtml(title="Reflow", file_name="ch1.xhtml", lang="en")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h1>Chapter One</h1>"
        "<p>First fragment without ending</p>"
        "<p>continues across a bogus split,</p>"
        "<p>and finishes here.</p>"
        '<p>Quoted end.“</p>'
        "<p>Actually keep sentence end.” </p>"
        "<p>New sentence after closing quote.</p>"
        "<p>Question?</p>"
        "<p>Exclamation!)</p>"
        "<p>Colon:</p>"
        "<p>Semicolon;</p>"
        "<p>Ellipsis…</p>"
        "<p>After ellipsis.</p>"
        "<p>Ended with em-dash—</p>"
        "<p>merged cleanly.</p>"
        "<p>* * *</p>"
        "<p>After divider without ending</p>"
        "<p>❦</p>"
        "<p>After ornament.</p>"
        "<blockquote><p>Quoted fragment</p><p>never merges.</p></blockquote>"
        "<ul><li>List fragment</li><li>also separate</li></ul>"
        "</body></html>"
    )
    book.add_item(ch1)
    book.add_item(epub.EpubNcx())
    book.spine = [ch1]
    epub.write_epub(str(epub_path), book, options={"raise_exceptions": True})

    parsed = EpubParser().parse(epub_path)
    paragraphs = parsed.chapters[0].paragraphs
    assert [p.index for p in paragraphs] == list(range(len(paragraphs)))
    assert [(p.kind, p.text) for p in paragraphs] == [
        ("h1", "Chapter One"),
        (
            "p",
            "First fragment without ending continues across a bogus split, and finishes here.",
        ),
        ("p", "Quoted end.“ Actually keep sentence end.”"),
        ("p", "New sentence after closing quote."),
        ("p", "Question?"),
        ("p", "Exclamation!)"),
        ("p", "Colon:"),
        ("p", "Semicolon;"),
        ("p", "Ellipsis…"),
        ("p", "After ellipsis."),
        ("p", "Ended with em-dash— merged cleanly."),
        ("p", "* * *"),
        ("p", "After divider without ending"),
        ("p", "❦"),
        ("p", "After ornament."),
        ("blockquote", "Quoted fragment"),
        ("blockquote", "never merges."),
        ("li", "List fragment"),
        ("li", "also separate"),
    ]


def test_strip_bare_inline_footnote_links_without_touching_prose(tmp_path: Path) -> None:
    epub_path = tmp_path / "footnotes.epub"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Footnote Links</dc:title>
    <dc:identifier id="uid">id-fn-links</dc:identifier>
  </metadata>
  <manifest>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/>
  </spine>
</package>"""
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        '<h2><a href="#sec1">1</a> Prologue</h2>'
        '<p>Mid-clause;<a href="notes.xhtml#n1">1</a> continues; and '
        '<span><a href="#n2">[2]</a></span> also <a href="#n3">*</a>, '
        '<a href="#n4">†</a>, <a href="#n5">‡</a>, <a href="#n6">§</a>, '
        'and <a href="#n10">10</a>.</p>'
        '<p>Split here<a href="#fn9">9</a></p>'
        "<p>continues cleanly.</p>"
        '<p>Keep prose <a href="#y1984">1984</a> and '
        '<a href="#note">See note 1</a> and '
        '<a href="https://example.com/1">1</a> and '
        '<a>42</a> intact.</p>'
        '<ul><li><a href="ch2.xhtml">1</a></li></ul>'
        "</body></html>"
    )
    _write_raw_epub(epub_path, opf_xml=opf, files={"ch1.xhtml": ch1})

    parsed = EpubParser().parse(epub_path)
    assert [(p.kind, p.text) for p in parsed.chapters[0].paragraphs] == [
        ("h2", "1 Prologue"),
        ("p", "Mid-clause; continues; and also , , , , and ."),
        ("p", "Split here continues cleanly."),
        ("p", "Keep prose 1984 and See note 1 and 1 and 42 intact."),
        ("li", "1"),
    ]


def test_promotes_styled_chapter_subtitles_and_keeps_mid_sentence_reflow(tmp_path: Path) -> None:
    epub_path = tmp_path / "subtitles.epub"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Subtitle Promotion</dc:title>
    <dc:identifier id="uid">id-subtitles</dc:identifier>
  </metadata>
  <manifest>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/>
    <itemref idref="c2"/>
  </spine>
</package>"""
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<p><b>BOOK I: A NICE LITTLE FAMILY</b></p>"
        "<p><em>The Awakening</em></p>"
        "<p>Opening body paragraph.</p>"
        "</body></html>"
    )
    ch2 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        '<h2><span><a href="toc.xhtml"><b>Chapter 2</b></a></span></h2>'
        "<p>&#160;</p>"
        '<p><span class="subtitle-wrap"><i><b>The First Son Sent Packing</b></i></span></p>'
        "<p>&#160;</p>"
        "<p>Of course, one can imagine; he knew Proudhon</p>"
        "<p>and Bakunin personally; he recalled the February revolution in</p>"
        "<p>Paris in forty-eight.</p>"
        "</body></html>"
    )
    _write_raw_epub(epub_path, opf_xml=opf, files={"ch1.xhtml": ch1, "ch2.xhtml": ch2})

    parsed = EpubParser().parse(epub_path)
    assert len(parsed.chapters) == 2

    assert [(p.kind, p.text) for p in parsed.chapters[0].paragraphs] == [
        ("h2", "BOOK I: A NICE LITTLE FAMILY"),
        ("h3", "The Awakening"),
        ("p", "Opening body paragraph."),
    ]
    assert [(p.kind, p.text) for p in parsed.chapters[1].paragraphs] == [
        ("h2", "Chapter 2"),
        ("h3", "The First Son Sent Packing"),
        (
            "p",
            "Of course, one can imagine; he knew Proudhon and Bakunin personally; "
            "he recalled the February revolution in Paris in forty-eight.",
        ),
    ]


def test_promotes_classed_and_mid_chapter_italic_subtitles_with_guards(tmp_path: Path) -> None:
    epub_path = tmp_path / "subtitle_guards.epub"
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Subtitle Guards</dc:title>
    <dc:identifier id="uid">id-sub-guards</dc:identifier>
  </metadata>
  <manifest>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/>
    <itemref idref="c2"/>
  </spine>
</package>"""
    long_bold = "A " + " ".join(["VeryLongTitleWord"] * 12)
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        "<body>"
        '<p class="subtitle">Part One Prelude</p>'
        '<p class="chapter-subheading">The Opening Scene</p>'
        '<p epub:type="subtitle">Arrival at Dawn</p>'
        "<p><i>Verily, verily, except a grain fall and die,</i></p>"
        "<p><i>it abideth alone.</i></p>"
        "</body></html>"
    )
    ch2 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<body>"
        "<h2>Chapter 3</h2>"
        "<p>First body paragraph.</p>"
        "<p><i>(b) Of Holy Scripture in the Life of Father Zosima</i></p>"
        "<p>Section prose before the italic passage.</p>"
        "<p><i>He walked slowly toward the river and</i></p>"
        "<p><i>looked down at the dark water.</i></p>"
        "<p><i>Your slave and enemy, D. Karamazov.</i></p>"
        "<p><b>Why Is Such a Man Alive!</b></p>"
        "<p><i>The Brothers Karamazov</i> is a joyful book</p>"
        "<p>starts with lowercase continuation.</p>"
        f"<p><b>{long_bold}</b></p>"
        "<p><b>* * *</b></p>"
        "<blockquote><p><i>Quoted Subtitle</i></p></blockquote>"
        "</body></html>"
    )
    _write_raw_epub(epub_path, opf_xml=opf, files={"ch1.xhtml": ch1, "ch2.xhtml": ch2})

    parsed = EpubParser().parse(epub_path)
    assert [(p.kind, p.text) for p in parsed.chapters[0].paragraphs] == [
        ("h2", "Part One Prelude"),
        ("h3", "The Opening Scene"),
        ("h3", "Arrival at Dawn"),
        ("p", "Verily, verily, except a grain fall and die, it abideth alone."),
    ]
    assert [(p.kind, p.text) for p in parsed.chapters[1].paragraphs] == [
        ("h2", "Chapter 3"),
        ("p", "First body paragraph."),
        ("h3", "(b) Of Holy Scripture in the Life of Father Zosima"),
        ("p", "Section prose before the italic passage."),
        ("p", "He walked slowly toward the river and looked down at the dark water."),
        ("p", "Your slave and enemy, D. Karamazov."),
        ("p", "Why Is Such a Man Alive!"),
        ("p", "The Brothers Karamazov is a joyful book starts with lowercase continuation."),
        ("p", long_bold),
        ("p", "* * *"),
        ("blockquote", "Quoted Subtitle"),
    ]


def test_reflow_paragraphs_preserves_title_case_subtitles_and_merges_pdf_breaks() -> None:
    paragraphs = [
        Paragraph(index=0, kind="p", text="The First Son Sent Packing"),
        Paragraph(index=1, kind="p", text="Of course, one can imagine what sort of father."),
        Paragraph(index=2, kind="p", text="A Lady of Little Faith"),
        Paragraph(index=3, kind="p", text="“The visiting lady looked around.”"),
        Paragraph(index=4, kind="p", text="PART II: THE AWAKENING"),
        Paragraph(index=5, kind="p", text="Morning came early."),
        Paragraph(index=6, kind="p", text="both in Russia and abroad; he knew Proudhon"),
        Paragraph(index=7, kind="p", text="and Bakunin personally."),
        Paragraph(index=8, kind="p", text="the three days of the February revolution in"),
        Paragraph(index=9, kind="p", text="Paris in forty-eight."),
        Paragraph(index=10, kind="p", text="The three days of the February revolution in"),
        Paragraph(index=11, kind="p", text="Paris in forty-eight."),
        Paragraph(index=12, kind="p", text="He met his old friend"),
        Paragraph(index=13, kind="p", text="Ivan at the monastery."),
        Paragraph(index=14, kind="p", text="First Sentence. Second Fragment"),
        Paragraph(index=15, kind="p", text="Continues here."),
        Paragraph(index=16, kind="p", text="In Moscow,"),
        Paragraph(index=17, kind="p", text="Ivan waited."),
    ]

    reflowed = reflow_paragraphs(paragraphs)
    assert [p.index for p in reflowed] == list(range(len(reflowed)))
    assert [(p.kind, p.text) for p in reflowed] == [
        ("p", "The First Son Sent Packing"),
        ("p", "Of course, one can imagine what sort of father."),
        ("p", "A Lady of Little Faith"),
        ("p", "“The visiting lady looked around.”"),
        ("p", "PART II: THE AWAKENING"),
        ("p", "Morning came early."),
        ("p", "both in Russia and abroad; he knew Proudhon and Bakunin personally."),
        ("p", "the three days of the February revolution in Paris in forty-eight."),
        ("p", "The three days of the February revolution in Paris in forty-eight."),
        ("p", "He met his old friend Ivan at the monastery."),
        ("p", "First Sentence. Second Fragment Continues here."),
        ("p", "In Moscow, Ivan waited."),
    ]
