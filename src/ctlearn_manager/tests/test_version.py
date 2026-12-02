import ctlearn_manager


def test_version():
    assert isinstance(ctlearn_manager.__version__, str)
    assert len(ctlearn_manager.__version__) > 0
