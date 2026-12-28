import sys
from collections.abc import Generator
from contextlib import contextmanager
from types import ModuleType
from typing import ClassVar

import torch

from ...backend import DepthBackend


class SizeCastPatcher:
    """
    Keeps the image size open while a model is traced, for the families whose code would fix it.

    Depth Anything and Prompt Depth Anything cast the size of their output, computed from that of the input, to a
    Python integer, and tracing then fixes the exported model to the size of the example. ``torch.sym_int`` is the
    cast that leaves a traced size open and is ``int`` for every other value, so it stands in for the cast of the
    ``transformers`` module of the model during the trace.
    """

    CASTS: ClassVar[dict[DepthBackend, str]] = {
        DepthBackend.DEPTH_ANYTHING: "int",
        DepthBackend.PROMPT_DEPTH_ANYTHING: "torch_int",
    }
    """Name of the cast in the module of each of these families."""

    @classmethod
    @contextmanager
    def patched(cls, model: torch.nn.Module, backend: DepthBackend) -> Generator[None]:
        """
        Replace the cast in the module that defines the model until the context ends; other families are untouched.

        Parameters
        ----------
        model : torch.nn.Module
            Model of the ``transformers`` library.
        backend : DepthBackend
            Family of the model.
        """
        name: str | None = cls.CASTS.get(backend)
        if name is None:
            yield
            return
        module: ModuleType = sys.modules[type(model).__module__]
        # ``int`` is a builtin that the module does not hold itself, so it is removed again instead of restored.
        is_module_name: bool = name in vars(module)
        original: object = vars(module).get(name)
        setattr(module, name, torch.sym_int)
        try:
            yield
        finally:
            if is_module_name:
                setattr(module, name, original)
            else:
                delattr(module, name)
