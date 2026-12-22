import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ui.i18n as i18n_module


def test_id_en_key_parity_and_placeholders():
    id_keys = set(i18n_module.TRANSLATIONS["id"])
    en_keys = set(i18n_module.TRANSLATIONS["en"])
    assert id_keys == en_keys

    placeholder = re.compile(r"\{([^{}]+)\}")
    for key in id_keys:
        id_placeholders = set(placeholder.findall(i18n_module.TRANSLATIONS["id"][key]))
        en_placeholders = set(placeholder.findall(i18n_module.TRANSLATIONS["en"][key]))
        assert id_placeholders == en_placeholders, key


def test_missing_key_fallback():
    manager = i18n_module.I18nManager.__new__(i18n_module.I18nManager)
    manager._lang = "en"
    manager._listeners = []
    assert manager.tr("definitely_missing_key") == "definitely_missing_key"


def test_language_config_is_validated_and_persisted(tmp_path, monkeypatch):
    config_path = tmp_path / "ui_config.json"
    monkeypatch.setattr(i18n_module, "UI_CONFIG_PATH", str(config_path))
    monkeypatch.setattr(i18n_module, "CONFIG_DIR", str(tmp_path))

    config_path.write_text("[]", encoding="utf-8")
    assert i18n_module.load_saved_language() == "id"

    i18n_module.save_language_preference("en")
    assert json.loads(config_path.read_text(encoding="utf-8"))["ui_language"] == "en"
    assert i18n_module.load_saved_language() == "en"

