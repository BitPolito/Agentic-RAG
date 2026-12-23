"""What the resolvers of Python and TypeScript names have in common."""

from typing import NamedTuple

MODULE = "<module>"
# Longest chain of imports or base classes to follow. Generated code can have thousands.
MAX_CHAIN = 50


class Ref(NamedTuple):
    """A symbol, or an instance of the class it names."""

    path: str
    name: str
    instance: bool = False
