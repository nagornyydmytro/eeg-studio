import pytest


def pytest_configure(config):
    """Во время записи с платы набор тестов не запускается, а начатый прерывается."""
    from eeg_studio import labguard
    labguard.protect()


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    """Каждый тест работает в собственном каталоге данных; реальные данные не затрагиваются."""
    from eeg_studio import config, profiles, report_files

    monkeypatch.setattr(report_files, "AUTOSTART", False)  # фоновое рисование отчётов включают только его собственные тесты

    d = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", d)
    monkeypatch.setattr(config, "PROFILES_DIR", d / "profiles")
    monkeypatch.setattr(config, "PROFILES_INDEX", d / "profiles.json")
    # ensure_default выставит SESSIONS_DIR / MODELS_DIR / SETTINGS_FILE
    profiles.ensure_default()
    yield d


@pytest.fixture(autouse=True)
def signal_before_first_request(monkeypatch):
    """Сразу после запуска симулятор ещё не дал ни одного отсчёта, и студия законно не начинает запись. Тест с сервером начинается, когда сигнал пошёл."""
    import time

    from fastapi.testclient import TestClient

    from eeg_studio.sources.simulator import Simulator

    enter = TestClient.__enter__

    def ready(self):
        c = enter(self)
        hub, end = getattr(getattr(self.app, "state", None), "hub", None), time.monotonic() + 20
        while hub is not None and isinstance(hub.source, Simulator) and not hub.live and time.monotonic() < end:
            time.sleep(0.02)
        return c

    monkeypatch.setattr(TestClient, "__enter__", ready)
