"""DeclaredFamily stub for arraybridge."""

from abc import ABCMeta
from typing import TypeVar

_CapT = TypeVar("_CapT")

class FamilyMeta(ABCMeta): ...

class DeclaredFamily(metaclass=FamilyMeta):
    def __init_subclass__(
        cls,
        *,
        affix: str = ...,
        declared_name: str | None = ...,
        **kwargs: object,
    ) -> None: ...
    @classmethod
    def selection_key(cls) -> str | None: ...
    @classmethod
    def members_with(cls, capability: type[_CapT]) -> tuple[type[_CapT], ...]: ...
