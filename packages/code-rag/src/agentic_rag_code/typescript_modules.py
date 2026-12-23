"""Finds the file that the name of a TypeScript module means."""

import json
import posixpath
import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from typing import Any, TypeAlias

SETTINGS = re.compile(r"(^|/)(tsconfig[^/]*|package)\.json$")

# In the order of the compiler, which takes a file before a folder.
_SUFFIXES = (".ts", ".tsx", ".d.ts", "/index.ts", "/index.tsx", "/index.d.ts")
_JAVASCRIPT = re.compile(r"\.jsx?$")
_BUILT = re.compile(r"(\.d)?\.[cm]?[jt]s$")

# The end of a string or a comment is optional, or each one left open would be read to the end.
_COMMENT = re.compile(r'("(?:\\.|[^"\\])*"?)|//[^\n]*|/\*.*?(?:\*/|\Z)', re.S)
_LAST_COMMA = re.compile(r'("(?:\\.|[^"\\])*"?)|,(?=\s*[}\]])', re.S)

# The folder where names start, and what each pattern of names leads to.
_Aliases: TypeAlias = tuple[str, dict[str, Any]]
_NO_ALIASES: _Aliases = ("", {})


class ModuleFinder:
    """Follows relative names, `tsconfig.json`, and the packages of the repository.

    It reads no file: a name can only lead to one of the paths it was given.
    """

    def __init__(self, paths: Collection[str], settings: Mapping[str, str]) -> None:
        """Take every TypeScript file, and the text of the files that match `SETTINGS`."""
        self._paths = frozenset(paths)
        self._settings = {path: _parse(text) for path, text in settings.items()}
        self._packages: dict[object, list[str]] = defaultdict(list)
        for path, data in self._settings.items():
            if posixpath.basename(path) == "package.json" and isinstance(data.get("name"), str):
                self._packages[data["name"]].append(path)
        self._aliases = {
            posixpath.dirname(path): self._read_aliases(path)
            for path in self._settings
            if posixpath.basename(path) == "tsconfig.json"
        }

    def find(self, path: str, written: str) -> str | None:
        """Return the file that a module means in the file at `path`."""
        folder = posixpath.dirname(path)
        if written.startswith("."):
            return self._file(folder, written)
        while folder and folder not in self._aliases:
            folder = posixpath.dirname(folder)
        base, patterns = self._aliases.get(folder, _NO_ALIASES)
        for name in _fill(patterns, written) or []:
            if file := self._file(base, name):
                return file
        return self._package(written)

    def _file(self, folder: str, name: str) -> str | None:
        module = posixpath.join(folder, name)
        # The compiler reads "./a.js" as "./a.ts".
        for stem in (module, _JAVASCRIPT.sub("", module)):
            for suffix in ("", *_SUFFIXES):
                file = posixpath.normpath(stem + suffix)
                if file in self._paths:
                    return file
        return None

    def _read_aliases(self, path: str) -> _Aliases:
        data = self._settings[path]
        if data.get("files") != []:
            return self._inherited(path)
        # It only lists the configurations that have files.
        found = []
        for reference in _strings(data.get("references")):
            target = posixpath.normpath(posixpath.join(posixpath.dirname(path), reference))
            for name in (target, posixpath.join(target, "tsconfig.json")):
                if (aliases := self._inherited(name))[1] and aliases not in found:
                    found.append(aliases)
        return found[0] if len(found) == 1 else _NO_ALIASES

    def _inherited(self, path: str) -> _Aliases:
        base_url = origin = None
        patterns: dict[str, Any] = {}
        waiting, seen = [path], set()
        while waiting:  # the nearest configuration first
            path = waiting.pop()
            if path in seen or path not in self._settings:
                continue
            seen.add(path)
            data, folder = self._settings[path], posixpath.dirname(path)
            options = _dict(data.get("compilerOptions"))
            if base_url is None and isinstance(options.get("baseUrl"), str):
                base_url = posixpath.join(folder, options["baseUrl"])
            if origin is None and isinstance(options.get("paths"), dict):
                origin, patterns = folder, options["paths"]
            for name in _strings(data.get("extends")):
                if name.startswith("."):
                    target = posixpath.normpath(posixpath.join(folder, name))
                    waiting += [f"{target}.json", target]
        if base_url is None:
            return origin or "", patterns
        return base_url, {"*": "*", **patterns}

    def _package(self, written: str) -> str | None:
        """Return the source of a package of this repository."""
        # shortcut: the version is not compared, do it if a package from npm has the same name.
        parts = written.split("/")
        size = 2 if written.startswith("@") else 1
        packages = self._packages.get("/".join(parts[:size]), [])
        if len(packages) != 1:
            return None
        folder, data = posixpath.dirname(packages[0]), self._settings[packages[0]]
        inside = "/".join([".", *parts[size:]])
        exports = data.get("exports")
        if exports is None:
            entry = _strings([data.get("types"), data.get("main")]) or ["index"]
            names = entry if inside == "." else [inside]
        else:
            if not any(key.startswith(".") for key in _dict(exports)):
                exports = {".": exports}
            names = _fill(exports, inside) or []
        if found := {file for name in names if (file := self._file(folder, name))}:
            return found.pop() if len(found) == 1 else None
        # The entry is often built, as "dist/index.js" from "src/index.ts" or "index.ts".
        inner = [_BUILT.sub("", posixpath.normpath(name)).partition("/")[2] for name in names]
        names = [name for name in inner if name and not name.startswith("..")]
        guesses = [guess for name in names for guess in (f"src/{name}", name)]
        found = {file for guess in guesses if (file := self._file(folder, guess))}
        return found.pop() if len(found) == 1 else None


def _fill(patterns: dict[str, Any], name: str) -> list[str] | None:
    """Return what the longest pattern that fits a name leads to, or None if none fits."""
    if name in patterns:
        return _strings(patterns[name])
    fitting = []
    for pattern in patterns:
        before, star, after = pattern.partition("*")
        fits = name.startswith(before) and name.endswith(after)
        if star and fits and len(name) >= len(before) + len(after):
            fitting.append((len(before), pattern, name[len(before) : len(name) - len(after)]))
    if not fitting:
        return None
    _, pattern, middle = max(fitting)
    return [target.replace("*", middle) for target in _strings(patterns[pattern])]


def _strings(value: object) -> list[str]:
    """Return the texts in a value, at any depth. Those of a list keep their order."""
    found = []
    waiting = [value]
    while waiting:
        value = waiting.pop()
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            waiting += value.values()
        elif isinstance(value, list):
            waiting += reversed(value)
    return found


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _parse(text: str) -> dict[str, Any]:
    """Read JSON with comments and trailing commas. A file that is not valid has no settings."""
    for extra in (_COMMENT, _LAST_COMMA):
        text = extra.sub(lambda match: match[1] or " ", text)
    try:
        return _dict(json.loads(text))
    except (ValueError, RecursionError):
        return {}
