def test_import():
    import smoove

    assert hasattr(smoove, "__version__")


def test_version_is_string():
    from smoove import __version__

    assert isinstance(__version__, str)
