import hashlib
import os

import pytest

from alberta_framework.benchmarks.ipmnist_provenance import sha256_file


def test_sha256_file_hashes_a_regular_file(tmp_path):
    target = tmp_path / "input.bin"
    target.write_bytes(b"abc")
    assert sha256_file(target) == hashlib.sha256(b"abc").hexdigest()


def test_sha256_file_refuses_a_directory(tmp_path):
    with pytest.raises(ValueError, match="not a regular file"):
        sha256_file(tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_sha256_file_refuses_a_fifo_instead_of_hanging(tmp_path):
    fifo = tmp_path / "input.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        sha256_file(fifo)
