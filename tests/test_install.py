import pytest

pytestmark = pytest.mark.unit


def test_import() -> None:
    import smoove

    assert hasattr(smoove, "__version__")


def test_version_is_string() -> None:
    from smoove import __version__

    assert isinstance(__version__, str)
