from __future__ import annotations

import os
import socket
import threading

import pytest
from tasks import Scalar

from verifier.protocol import MAX_FRAME_BYTES, OversizeFrame, recv_frame, send_frame


def carried(value):
    ours, theirs = socket.socketpair()

    def send():
        with ours:  # closed even where it raises, so that nobody waits for a frame
            send_frame(ours, value)

    with theirs:
        sender = threading.Thread(target=send)
        sender.start()
        found = recv_frame(theirs.fileno())
        sender.join()
    return found


@pytest.mark.parametrize(
    "value",
    [
        None,
        [1, 2.5, "é", True, None],
        b"\x00\xff",
        {"deep": [{"er": b"bytes"}, b""]},
        {"__bytes__": "aGk="},
        {"__bytes__": b"tagged", "more": 1},
        {"__dict__": [[1, 2]]},
        {1: "one", (2, 3): b"two", None: {}},
        [b"x" * 100_000] * 3,
    ],
)
def test_what_arrives_equals_what_was_sent(value):
    assert carried(value) == value


def test_a_librarys_own_numbers_arrive_as_pythons():
    sent = {"deep": [Scalar(3), 0.5, Scalar(True)], Scalar(7): Scalar(0.25)}
    found = carried(sent)
    assert found == {"deep": [3, 0.5, True], 7: 0.25}
    assert [type(each) for each in found["deep"]] == [int, float, bool]
    # One that has no such number to give, as a wider float's `item` is itself, is refused.
    odd = Scalar(None)
    odd.value = odd
    with pytest.raises(TypeError):
        send_frame(0, [odd])


@pytest.mark.parametrize("limit", [{}, {"max_bytes": 1000}])
def test_a_frame_over_the_limit_is_refused_at_both_ends(limit):
    most = limit.get("max_bytes", MAX_FRAME_BYTES)
    read, write = os.pipe()
    with pytest.raises(OversizeFrame):
        send_frame(write, "x" * most, **limit)
    os.write(write, (most + 1).to_bytes(4, "big"))
    with pytest.raises(OversizeFrame):
        recv_frame(read, **limit)
    if limit:
        send_frame(write, "x" * (most - 2), **limit)
        assert len(recv_frame(read, **limit)) == most - 2
    os.close(read)
    os.close(write)


@pytest.mark.parametrize("sent", [b"", b"\x00\x00", b"\x00\x00\x00\x09half"])
def test_a_closed_end_is_an_end_of_file_wherever_the_frame_broke(sent):
    read, write = os.pipe()
    os.write(write, sent)
    os.close(write)
    with pytest.raises(EOFError):
        recv_frame(read)
    os.close(read)


@pytest.mark.parametrize("payload", [b"{", b"\xff\xff", b'{"__bytes__":"*"}', b"[" * 200_000])
def test_a_frame_that_says_nothing_of_ours_is_a_value_error(payload):
    ours, theirs = socket.socketpair()
    frame = len(payload).to_bytes(4, "big") + payload
    sender = threading.Thread(target=ours.sendall, args=(frame,))
    with ours, theirs:
        sender.start()
        with pytest.raises(ValueError):
            recv_frame(theirs)
        sender.join()
