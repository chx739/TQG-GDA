"""Safe serialization of tensor-only artifacts."""
from io import BytesIO

import torch


def torch_bytes(value):
    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def torch_read(data):
    return torch.load(BytesIO(data), map_location="cpu", weights_only=True)
