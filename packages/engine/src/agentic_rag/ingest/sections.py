"""Section tree of a document, built from the flat list of sections found while chunking."""

import re
import unicodedata
from collections.abc import Sequence

from agentic_rag.ingest.chunking.parent_child import Section
from agentic_rag.types import ParentChunk, SectionNode


def build_section_tree(root_id: str, sections: Sequence[Section]) -> list[SectionNode]:
    """Nest each section under the closest one before it with a lower level.

    Ids start with `root_id`, the document id, and depend only on the titles after it, so
    chunk sizes do not change them. A title repeated under the same section gets "-2", "-3".
    """
    nodes: list[SectionNode] = []
    ids: set[str] = set()
    next_copy: dict[str, int] = {}
    start = 0
    while start < len(sections):
        section = sections[start]
        end = start + 1
        # Text before the first heading has no title and no subsections.
        while section.title and end < len(sections) and sections[end].level > section.level:
            end += 1

        slug = _slug(section.title)
        node_id = f"{root_id}/{slug}"
        copy = next_copy.get(slug, 2)
        while node_id in ids:
            node_id = f"{root_id}/{slug}-{copy}"
            copy += 1
        next_copy[slug] = copy
        ids.add(node_id)

        pages = [item.page_end for item in sections[start:end] if item.page_end is not None]
        nodes.append(
            SectionNode(
                id=node_id,
                title=section.title,
                level=section.level,
                page_start=section.page_start,
                page_end=max(pages, default=None),
                children=build_section_tree(node_id, sections[start + 1 : end]),
                parent_ids=section.parent_ids,
            )
        )
        start = end
    return nodes


def _slug(title: str) -> str:
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", title).casefold())
    return "-".join(words) or "untitled"


def sections_from_parents(parents: Sequence[ParentChunk]) -> list[Section]:
    """Rebuild the sections of a document from its stored parents, in document order.

    Every section gets level 1, and headings without text of their own are missing.
    """
    sections: list[Section] = []
    for parent in parents:
        title = parent.section or ""
        page = parent.page or parent.slide
        if not sections or sections[-1].title != title:
            sections.append(Section(title, 1, page, page, []))
        sections[-1].parent_ids.append(parent.id)
        sections[-1].page_end = page
    return sections
