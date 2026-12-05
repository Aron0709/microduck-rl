import pytest

from duck_robot.model import model_available

requires_model = pytest.mark.skipif(
    not model_available(), reason="Microduck MJCF not fetched (run scripts/fetch_model.sh)"
)
