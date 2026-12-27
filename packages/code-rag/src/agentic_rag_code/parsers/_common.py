"""What the parsers of Python and TypeScript have in common."""

from tree_sitter import Node

# Without a limit a chain of n calls has n names of up to n parts. The graph does not follow a call
# inside a name, so the start of a longer one is of no use.
LONGEST_NAME = 100


def text_of(node: Node) -> str:
    """Return the source of a node."""
    return (node.text or b"").decode()
