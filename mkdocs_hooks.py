"""Adds one page to the site for each public module or folder at the top of a package."""

from pathlib import Path

from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.files import File, Files


def on_files(files: Files, *, config: MkDocsConfig) -> Files:
    """Write the pages of the API reference. mkdocstrings fills them from the docstrings."""
    for path in sorted(Path(config.docs_dir).parent.glob("packages/*/src/*/*")):
        if path.name.startswith("_") or not (path.is_dir() or path.suffix == ".py"):
            continue
        content = f"::: {path.parent.name}.{path.stem}\n"
        # A folder that lists its public names would show everything twice.
        if path.is_dir() and "__all__" in (path / "__init__.py").read_text():
            content += "    options:\n      show_submodules: false\n"
        page = f"reference/{path.parent.name}/{path.stem}.md"
        files.append(File.generated(config, page, content=content))
    return files
