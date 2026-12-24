import shutil

import pytest

from src import benchmark as bm
from src.optimizer import confirm, select_configuration


def result(median, ok=True):
    return {"ok": ok, "median": median}


def test_selects_fastest_correct_configuration():
    assert select_configuration(result(10), {2: result(6), 4: result(4), 8: result(1, ok=False)}) == 4


def test_keeps_sequential_when_parallel_is_slower():
    assert select_configuration(result(1), {2: result(2)}) == "seq"


def test_confirmation_rejects_a_lucky_run():
    assert confirm(4, lambda: result(5), lambda p: result(6))[0] == "seq"


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("kernel", bm.KERNELS)
def test_driver_builds_and_matches_reference(kernel, tmp_path):
    size = 64 if kernel == "matrix_multiply" else 5000
    for method in ("V1", "V2", "V3"):
        exe, _ = bm.build(kernel, method, tmp_path / method, threads=2)
        assert bm.measure(exe, size, 2, runs=2)["ok"]
