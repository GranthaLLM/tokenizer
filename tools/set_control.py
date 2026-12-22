"""Mark the chat markers and reserved slots as CONTROL pieces, so raw text never encodes to their ids.

usage: python tools/set_control.py release/grantha-128k.model
Ids and every other piece are unchanged. Idempotent.
"""
import re
import sys
from pathlib import Path

from sentencepiece import sentencepiece_model_pb2 as pb

CHAT_OR_RESERVED = re.compile(r"<\|(im_start|im_end|reserved_\d+)\|>")


def set_control(model_file):
    path = Path(model_file)
    proto = pb.ModelProto()
    proto.ParseFromString(path.read_bytes())
    for p in proto.pieces:
        if CHAT_OR_RESERVED.fullmatch(p.piece):
            p.type = pb.ModelProto.SentencePiece.CONTROL
    path.write_bytes(proto.SerializeToString())


if __name__ == "__main__":
    set_control(sys.argv[1])
