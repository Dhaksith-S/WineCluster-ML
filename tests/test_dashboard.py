from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize(
    ("page", "heading", "plots"),
    [
        ("Overview", "Wine clustering from chemical profiles", 1),
        ("Dataset Explorer", "Dataset Explorer", 2),
        ("Model Analysis", "Model Analysis", 2),
        ("Cluster Visualization", "Cluster Visualization", 3),
        ("Cluster Prediction", "Cluster Prediction", 0),
        ("About Project", "About Project", 0),
    ],
)
def test_each_dashboard_section_loads(page, heading, plots):
    app = AppTest.from_file(str(APP), default_timeout=25).run()
    app.radio(key="page").set_value(page).run()
    assert not app.exception
    assert app.title[0].value == heading
    assert len(app.get("plotly_chart")) == plots


def test_explorer_histogram_updates_with_feature():
    app = AppTest.from_file(str(APP), default_timeout=25).run()
    app.radio(key="page").set_value("Dataset Explorer").run()
    initial = app.get("plotly_chart")[0].proto.spec
    app.selectbox[0].set_value("proline").run()
    assert not app.exception
    new = app.get("plotly_chart")[0].proto.spec
    assert new != initial
    assert "Proline" in new


def test_prediction_form_success_and_readable_validation():
    app = AppTest.from_file(str(APP), default_timeout=25).run()
    app.radio(key="page").set_value("Cluster Prediction").run()
    assert len(app.number_input) == 13
    app.button[0].click().run()
    assert not app.exception
    assert len(app.success) == 1
    assert "Predicted cluster:" in app.success[0].value
    app.number_input(key="predict_alcohol").set_value(-1.0)
    app.button[0].click().run()
    assert not app.exception
    assert "Alcohol must be between" in app.error[0].value
    assert not app.success
