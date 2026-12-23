import json
from collections.abc import Mapping

import pytest
from agentic_rag_code.graph import build_graph
from agentic_rag_code.parsers.typescript import extract
from agentic_rag_code.types import EdgeType
from agentic_rag_code.typescript_modules import ModuleFinder


def find(
    written: str, files: str, settings: Mapping[str, object], path: str = "web/src/a.ts"
) -> str | None:
    texts = {name: json.dumps(value) for name, value in settings.items()}
    return ModuleFinder(files.split(), texts).find(path, written)


def options(**values: object) -> dict[str, object]:
    return {"compilerOptions": values}


PATHS = {
    "@/*": ["./src/*"],
    "@/ui/*": ["./ui/*", "./src/old/*"],
    "@/ui/*.gen": ["./gen/*"],
    "lib": ["./src/lib/main"],
    "gone": ["./gone"],
    "*": ["./types/*"],
}


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("@/b", "web/src/b.ts"),
        ("@/b.js", "web/src/b.ts"),
        # The longest pattern, and its folders in order.
        ("@/ui/c", "web/ui/c.ts"),
        ("@/ui/d", "web/src/old/d.ts"),
        ("@/ui/b", None),
        ("lib", "web/src/lib/main.ts"),
        ("lib/main", None),
        ("t", "web/types/t.d.ts"),
        # A pattern that fits decides alone.
        ("gone", None),
        ("src/b", None),
        ("./b", "web/src/b.ts"),
    ],
)
def test_paths(written: str, expected: str | None) -> None:
    files = (
        "web/src/b.ts web/src/ui/b.ts web/ui/c.ts web/src/ui/c.ts web/src/old/c.ts "
        "web/src/old/d.ts web/src/lib/main.ts web/types/t.d.ts web/types/gone.ts gone.ts"
    )
    assert find(written, files, {"web/tsconfig.json": options(paths=PATHS)}) == expected


def test_the_star_can_be_in_the_middle() -> None:
    paths = {"@/*/api": ["./src/*/index.ts"], "ab*bc": ["./src/b"]}
    config = {"tsconfig.json": options(paths=paths)}
    assert find("@/user/api", "src/user/index.ts", config) == "src/user/index.ts"
    assert find("@/user/apx", "src/user/index.ts", config) is None
    assert find("abbc", "src/b.ts", config) == "src/b.ts"
    assert find("abc", "src/b.ts", config) is None


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"web/tsconfig.json": options(baseUrl="src")}, "web/src/b.ts"),
        ({"web/tsconfig.json": options(baseUrl=".")}, "web/b.ts"),
        ({"tsconfig.json": options(baseUrl="./lib")}, "lib/b.ts"),
        # The nearest configuration decides, also when it says nothing.
        ({"tsconfig.json": options(baseUrl="lib"), "web/tsconfig.json": {}}, None),
        ({"other/tsconfig.json": options(baseUrl="../lib")}, None),
        ({"web/tsconfig.build.json": options(baseUrl="src")}, None),
        ({"web/tsconfig.json": options(baseUrl="../../lib")}, None),
        ({"web/tsconfig.json": options(paths={"c": ["./c"]})}, None),
        # `paths` start from `baseUrl`, and come before it.
        ({"web/tsconfig.json": options(baseUrl="src", paths={"b": ["../b"]})}, "web/b.ts"),
        ({"web/tsconfig.json": options(baseUrl="src", paths={"c": ["../b"]})}, "web/src/b.ts"),
        ({"web/tsconfig.json": options(baseUrl="src", paths={"*": ["../*"]})}, "web/b.ts"),
    ],
)
def test_base_url(settings: dict[str, object], expected: str | None) -> None:
    assert find("b", "web/src/b.ts web/b.ts lib/b.ts b.ts", settings) == expected


@pytest.mark.parametrize(
    ("config", "others", "expected"),
    [
        # Folders start from the file that names them.
        (
            {"extends": "../tsconfig.base.json"},
            {"tsconfig.base.json": options(paths={"b": ["./lib/b"]})},
            "lib/b.ts",
        ),
        (
            {"extends": "../tsconfig.base"},
            {"tsconfig.base.json": options(baseUrl="lib")},
            "lib/b.ts",
        ),
        (
            {"extends": "../tsconfig.base", **options(baseUrl="src")},
            {"tsconfig.base.json": options(baseUrl="lib")},
            "web/src/b.ts",
        ),
        # The nearest `paths` replace the others.
        (
            {"extends": "../tsconfig.base", **options(paths={"c": ["./c"]})},
            {"tsconfig.base.json": options(paths={"b": ["./lib/b"]})},
            None,
        ),
        # The last of a list wins.
        (
            {"extends": ["../tsconfig.one.json", "../tsconfig.two.json"]},
            {
                "tsconfig.one.json": options(baseUrl="web"),
                "tsconfig.two.json": options(baseUrl="lib"),
            },
            "lib/b.ts",
        ),
        ({"extends": "./tsconfig.json"}, {}, None),
        # The name of a package, which only looks like a file.
        ({"extends": "tsconfig.base"}, {"web/tsconfig.base.json": options(baseUrl="src")}, None),
        # A configuration without files only lists the others, as Vite writes it.
        (
            {"files": [], "references": [{"path": "./tsconfig.app.json"}, {"path": "./node"}]},
            {"web/tsconfig.app.json": options(baseUrl="src"), "web/node/tsconfig.json": {}},
            "web/src/b.ts",
        ),
        (
            {"files": [], "references": [{"path": "./app"}, {"path": "./node"}]},
            {
                "web/app/tsconfig.json": options(baseUrl="../src"),
                "web/node/tsconfig.json": options(baseUrl=".."),
            },
            None,
        ),
        (
            {"files": [], "references": [{"path": "./app"}, {"path": "./node"}]},
            {
                "web/app/tsconfig.json": {"extends": "../tsconfig.base.json"},
                "web/node/tsconfig.json": {"extends": "../tsconfig.base.json"},
                "web/tsconfig.base.json": options(baseUrl="src"),
            },
            "web/src/b.ts",
        ),
        ({"references": [{"path": "../lib"}]}, {"lib/tsconfig.json": options(baseUrl=".")}, None),
    ],
)
def test_settings_from_other_files(
    config: dict[str, object], others: dict[str, object], expected: str | None
) -> None:
    files = "web/src/b.ts web/b.ts lib/b.ts b.ts"
    assert find("b", files, {"web/tsconfig.json": config, **others}) == expected


@pytest.mark.parametrize(
    ("package", "written", "files", "expected"),
    [
        ({"main": "src/main.js"}, "@x/ui", "src/main.ts src/index.ts", "src/main.ts"),
        ({"types": "a.ts", "main": "a.js"}, "@x/ui", "a.ts index.ts", "a.ts"),
        ({}, "@x/ui", "index.ts src/index.ts", "index.ts"),
        ({}, "@x/ui/src/b", "src/b.ts", "src/b.ts"),
        ({}, "@x/ui/b", "src/b.ts", None),
        ({}, "@x/uikit", "index.ts", None),
        # The source of an entry that a build writes.
        ({"types": "dist/index.d.ts"}, "@x/ui", "src/index.ts", "src/index.ts"),
        ({"main": "./dist/main.cjs"}, "@x/ui", "main.ts src/index.ts", "main.ts"),
        ({"main": "dist/index.js"}, "@x/ui", "index.ts src/index.ts", None),
        ({"main": "index.js"}, "@x/ui", "src/index.ts", None),
        ({"exports": "./src/main.ts"}, "@x/ui", "src/main.ts index.ts", "src/main.ts"),
        ({"exports": {"import": "./dist/m.mjs"}}, "@x/ui", "src/m.ts", "src/m.ts"),
        ({"exports": {".": {"import": {"types": "./src/m.ts"}}}}, "@x/ui", "src/m.ts", "src/m.ts"),
        ({"exports": {"./*": "./dist/*.js"}}, "@x/ui/b", "src/b.ts", "src/b.ts"),
        ({"exports": {"./*": "./src/*.tsx"}}, "@x/ui/b/c", "src/b/c.tsx", "src/b/c.tsx"),
        # What a package does not export, and two sources.
        ({"exports": {"./b": "./b.ts"}}, "@x/ui", "b.ts index.ts", None),
        ({"exports": {"./*": "./*.ts", "./b": None}}, "@x/ui/b", "b.ts", None),
        ({"exports": {"browser": "./a.ts", "default": "./b.ts"}}, "@x/ui", "a.ts b.ts", None),
        ({"main": "../../web/src/a.ts"}, "@x/ui", "index.ts", "web/src/a.ts"),
        ({"main": "../../../b.ts"}, "@x/ui", "b.ts", None),
    ],
)
def test_packages_of_the_repository(
    package: dict[str, object], written: str, files: str, expected: str | None
) -> None:
    paths = " ".join(f"packages/ui/{file}" for file in files.split()) + " web/src/a.ts b.ts"
    found = find(written, paths, {"packages/ui/package.json": {"name": "@x/ui", **package}})
    inside = f"packages/ui/{expected}" if expected and expected in files else expected
    assert found == inside


def test_two_packages_with_the_same_name_are_not_told_apart() -> None:
    settings: dict[str, object] = {f"{folder}/package.json": {"name": "ui"} for folder in "bc"}
    assert find("ui", "b/index.ts c/index.ts", settings) is None
    assert find("ui", "b/index.ts", {"b/package.json": {"name": "ui"}}) == "b/index.ts"


def test_json_with_comments_and_trailing_commas() -> None:
    text = """
    // "paths": {}
    { "compilerOptions": { /* one
        two */ "paths": { "@/*": ["./src/*", ], "x//y": ["./src/,]b"], }, // end
    }, }
    """
    finder = ModuleFinder(["src/b.ts", "src/,]b.ts"], {"tsconfig.json": text})
    assert finder.find("a.ts", "@/b") == "src/b.ts"
    assert finder.find("a.ts", "x//y") == "src/,]b.ts"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "[]",
        '"a"',
        "[" * 200_000,
        '"\\' * 200_000,
        "/*" * 200_000,
        '{"extends": [1, null, {}], "compilerOptions": [], "files": [], "references": 1}',
        '{"compilerOptions": {"paths": {"*": 1, "b": {"c": null}}, "baseUrl": 3}}',
        '{"compilerOptions": {"paths": "b"}}',
        '{"name": "b", "exports": [[1]], "main": 1, "types": {}}',
        '{"name": ["b"], "exports": 3}',
    ],
)
def test_settings_that_make_no_sense_find_nothing(text: str) -> None:
    finder = ModuleFinder(["c.ts"], {"tsconfig.json": text, "package.json": text})
    assert finder.find("a.ts", "b") is None


def test_configurations_that_extend_many_others_take_no_time() -> None:
    settings: dict[str, object] = {
        f"tsconfig.{i}.json": {"extends": [f"./tsconfig.{i + 1}.json"] * 2} for i in range(3000)
    }
    settings["tsconfig.json"] = {"extends": "./tsconfig.0.json"}
    settings["tsconfig.3000.json"] = options(baseUrl="lib")
    assert find("b", "lib/b.ts", settings) == "lib/b.ts"


def test_the_graph_uses_the_settings() -> None:
    files = [
        extract("web/a.ts", "import { f } from '@/b'; import { g } from 'ui'; f(); g()"),
        extract("web/src/b.ts", "export function f() {}"),
        extract("ui/index.ts", "export function g() {}"),
    ]
    settings = {
        "web/tsconfig.json": json.dumps(options(paths={"@/*": ["./src/*"]})),
        "ui/package.json": '{"name": "ui"}',
    }
    for given, expected in [
        (settings, ["r:web/src/b.ts::f", "r:ui/index.ts::g"]),
        ({}, ["f", "g"]),
    ]:
        edges = build_graph("r", files, given)["web/a.ts"][1]
        assert [edge.target for edge in edges if edge.type is EdgeType.CALLS] == expected
