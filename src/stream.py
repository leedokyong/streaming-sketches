"""MovieLens 1M ratings.dat 을 한 줄씩 읽는 스트림 생성기.

파일 형식:  UserID::MovieID::Rating::Timestamp
전체 파일을 메모리에 올리지 않고, 한 번에 한 레코드씩 yield 한다.
해시 입력으로 바로 쓰기 위해 각 필드는 bytes 그대로 돌려준다.
"""
from pathlib import Path
from typing import Iterator


def stream_ratings(path: str | Path) -> Iterator[tuple[bytes, bytes, bytes, bytes]]:
    with open(path, "rb") as f:
        for line in f:
            parts = line.rstrip(b"\r\n").split(b"::")
            if len(parts) != 4:
                continue  # 깨진 줄은 건너뜀
            yield parts[0], parts[1], parts[2], parts[3]


def pair_key(user: bytes, movie: bytes) -> bytes:
    """(사용자, 영화) 쌍을 하나의 키로: b'123:456'."""
    return user + b":" + movie
