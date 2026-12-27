"""Frames between a verification's processes: a four-byte big-endian length, then JSON.

JSON says every value but two: bytes, which travel as `{"__bytes__": BASE64}`, and a dict with a
key that is no string or that is one of our tags, which travels as its pairs, `{"__dict__": [[KEY,
VALUE], ...]}`. So what arrives equals what was sent, a tuple being a list.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from typing import Any

MAX_FRAME_BYTES = 16 * 1024 * 1024
_BYTES, _DICT = "__bytes__", "__dict__"
_TAGS = {_BYTES, _DICT}
_PLAIN = {str, int, float, bool, type(None)}


class OversizeFrame(Exception):
    """A frame over `MAX_FRAME_BYTES`, whichever end met it."""


def _tagged(value: Any) -> Any:
    if isinstance(value, dict):
        if all(type(key) is str for key in value) and not _TAGS & value.keys():
            return {key: _tagged(item) for key, item in value.items()}
        return {_DICT: [[_tagged(key), _tagged(item)] for key, item in value.items()]}
    if isinstance(value, list | tuple):
        # Most lists are long and hold numbers alone, which need no look at each.
        return value if set(map(type, value)) <= _PLAIN else [_tagged(item) for item in value]
    if isinstance(value, bytes | bytearray | memoryview):
        return {_BYTES: base64.b64encode(value).decode("ascii")}
    return value


def _hashable(key: Any) -> Any:
    """A dict's key as it was: only a tuple, sent as a list, could have been one."""
    return tuple(map(_hashable, key)) if isinstance(key, list) else key


def _untagged(value: dict) -> Any:
    match value:
        case {"__bytes__": str(text)} if len(value) == 1:
            return base64.b64decode(text, validate=True)
        case {"__dict__": list(pairs)} if len(value) == 1:
            return {_hashable(key): item for key, item in pairs}
    return value


def send_frame(fd: Any, obj: Any) -> None:
    """Send `obj` whole over `fd`, a descriptor or a socket."""
    payload = json.dumps(_tagged(obj), separators=(",", ":")).encode("ascii")
    if len(payload) > MAX_FRAME_BYTES:
        raise OversizeFrame(f"its {len(payload):,} bytes are over {MAX_FRAME_BYTES:,}")
    number = fd if isinstance(fd, int) else fd.fileno()
    left = memoryview(struct.pack(">I", len(payload)) + payload)
    while left:
        left = left[os.write(number, left) :]


def recv_frame(fd: Any) -> Any:
    """The next frame of `fd`. EOFError once its other end is closed, and ValueError for a frame
    that says nothing we send."""
    number = fd if isinstance(fd, int) else fd.fileno()
    (length,) = struct.unpack(">I", _exactly(number, 4))
    if length > MAX_FRAME_BYTES:
        raise OversizeFrame(f"its {length:,} bytes are over {MAX_FRAME_BYTES:,}")
    payload = _exactly(number, length)
    tagged = any(b'"%b"' % tag.encode() in payload for tag in _TAGS)
    try:
        return json.loads(payload, object_hook=_untagged if tagged else None)
    except (RecursionError, TypeError) as exc:
        raise ValueError(f"no frame of ours: {exc}") from None


def _exactly(fd: int, length: int) -> bytes:
    found = bytearray()
    while len(found) < length:
        try:
            chunk = os.read(fd, length - len(found))
        except ConnectionResetError:
            chunk = b""
        if not chunk:
            raise EOFError("the other end is closed")
        found += chunk
    return bytes(found)
