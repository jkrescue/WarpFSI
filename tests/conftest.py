import pytest

from warp_fsi.device import resolve


def pytest_addoption(parser):
    parser.addoption("--device", default="cuda:0")
    parser.addoption(
        "--long-cases",
        action="store_true",
        help="Run full cylinder and free-vibration reference cases",
    )


@pytest.fixture(scope="session")
def device(request):
    return str(resolve(request.config.getoption("--device")))
