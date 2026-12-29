"""What arraybridge uses of metaclass-registry."""

from abc import ABCMeta
from enum import Enum

from metaclass_registry.declared_family import DeclaredFamily as DeclaredFamily
from metaclass_registry.declared_family import FamilyMeta as FamilyMeta
from metaclass_registry.mro_dispatch import MroDispatch as MroDispatch
from metaclass_registry.mro_dispatch import handles as handles

class RegistryKeyAttribute(str, Enum):
    STRATEGY_LABEL = "strategy_label"

class RegistryFamily:
    def __init__(self, key_attribute: str | RegistryKeyAttribute) -> None: ...

class AutoRegisterMeta(ABCMeta): ...
