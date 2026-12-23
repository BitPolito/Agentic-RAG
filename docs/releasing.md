# Releases

`agentic-rag` and `agentic-rag-code` are released together, with the same version and one tag, `engine-v<version>`. They are installed from git, not from PyPI.

## Version numbers

The version is `0.0.0` until the first release. Versions follow [Semantic Versioning](https://semver.org/). While the first number is 0:

- the second number changes when an application may have to change its code or its data;
- the third number changes for fixes and additions.

The key of every answer in `AnswerCache` contains the version of `agentic-rag`, so after an upgrade the old answers are not used. The version stays the same between two releases. An application that installs a commit instead of a tag has to put the commit in `AnswerCache.setup`, or it may get answers written by older code.

## Make a release

1. On a branch, set the version. This also updates `uv.lock`.

   ```bash
   uv version --package agentic-rag 0.1.0
   uv version --package agentic-rag-code 0.1.0
   ```

2. In `CHANGELOG.md`, rename "Unreleased" to the version with today's date, and add an empty "Unreleased" section above it. Say what an application has to change.
3. Open a pull request and merge it when `quality-gate` is green. The `install` job installs both packages from git with each of their extras, and imports them.
4. The lead maintainer tags the merge commit:

   ```bash
   git switch main && git pull
   git tag -a "engine-v$(uv version --package agentic-rag --short)" -m "agentic-rag and agentic-rag-code"
   git push origin "engine-v$(uv version --package agentic-rag --short)"
   ```

5. Install from the tag in an empty project, as below.

A tag is never moved. If a release is wrong, make a new one.

## Install a release

```bash
uv add "agentic-rag[pdf,sql] @ git+https://github.com/BitPolito/Agentic-RAG@engine-v0.1.0#subdirectory=packages/engine"
uv add "agentic-rag-code[cli] @ git+https://github.com/BitPolito/Agentic-RAG@engine-v0.1.0#subdirectory=packages/code-rag"
```

`agentic-rag-code` needs `agentic-rag`, and uv takes it from the same commit. pip does not, so with pip give both packages in the same command:

```bash
pip install \
  "agentic-rag @ git+https://github.com/BitPolito/Agentic-RAG@engine-v0.1.0#subdirectory=packages/engine" \
  "agentic-rag-code @ git+https://github.com/BitPolito/Agentic-RAG@engine-v0.1.0#subdirectory=packages/code-rag"
```

To try a version that is not released, put the full hash of a commit in place of the tag.
