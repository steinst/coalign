import coalign


def test_version():
    assert coalign.__version__.count(".") == 2


def test_public_names():
    for name in coalign.__all__:
        assert hasattr(coalign, name)
