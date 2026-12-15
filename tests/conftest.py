import pytest

from warp_fsi.device import resolve


def pytest_addoption(parser):
    parser.addoption("--device", default="cpu")


@pytest.fixture(scope="session")
def device(request):
    return str(resolve(request.config.getoption("--device")))
