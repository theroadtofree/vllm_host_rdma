# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Generator
from contextlib import contextmanager

import pytest
import torch


@pytest.fixture(autouse=True)
def _cuda_stream_stubs() -> Generator[None, None, None]:
    """The LWD input staging drives CUDA stream objects on the compute device.
    These unit tests exercise the staging logic on the device the host has;
    where that is not a CUDA device, stand in for the objects the logic
    touches."""
    if torch.cuda.is_available():
        yield
        return

    class _Stream:
        def wait_event(self, event) -> None:
            pass

    class _Event:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def record(self, stream=None) -> None:
            pass

    current_stream = _Stream()

    @contextmanager
    def stream_context(stream) -> Generator[None, None, None]:
        yield

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: _Stream())
        patch.setattr(torch.cuda, "Event", _Event)
        patch.setattr(torch.cuda, "stream", stream_context)
        patch.setattr(torch.cuda, "current_stream", lambda: current_stream)
        patch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
        yield
