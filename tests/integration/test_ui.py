import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_pages(tmp_path, monkeypatch):
    app = Path("app.py").resolve()
    for file in ["config.yaml", "dashboard/styles/theme.css"]:
        dst = tmp_path / file
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(file, dst)
    (tmp_path / "data/processed").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    a = AppTest.from_file(str(app), default_timeout=25).run()
    assert not a.exception and not a.error
    assert a.metric[1].value == "CRITICAL"
    for page in a.sidebar.radio[0].options:
        a.sidebar.radio[0].set_value(page).run()
        assert not a.exception and not a.error, (page, [e.value for e in a.error])
    a.sidebar.radio[0].set_value("Command centre").run()
    a.button[0].click().run()
    assert not a.exception and not a.error and a.session_state["running"]
    a.button[1].click().run()
    assert not a.session_state["running"]
    a.button[2].click().run()
    assert not a.session_state["feeds"]
