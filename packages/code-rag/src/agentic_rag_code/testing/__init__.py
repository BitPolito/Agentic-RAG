"""Test support for adapter authors. Needs the `testing` extra, which installs pytest."""

import pytest

pytest.register_assert_rewrite("agentic_rag_code.testing.conformance")
