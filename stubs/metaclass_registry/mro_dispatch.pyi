"""MroDispatch stub for arraybridge."""

from collections.abc import Callable
from typing import ClassVar, TypeVar

_FnT = TypeVar("_FnT", bound=Callable[..., object])

def handles(*types: type) -> Callable[[_FnT], _FnT]: ...

class MroDispatch:
    DISCARD: ClassVar[object]
    @classmethod
    def handler_for(cls, target_cls: type) -> Callable[..., object]: ...
    def dispatch_sync(self, target: object, *args: object) -> object: ...
