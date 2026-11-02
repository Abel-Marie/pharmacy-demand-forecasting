from pharmacy_demand_forecasting.config import get_settings, load_conf


def test_conf_loads() -> None:
    conf = load_conf()
    assert conf["stores"]["horizon_days"] == 42
    assert len(conf["atc_classes"]) == 8
    assert set(conf["rx_dominant"]) | set(conf["otc_dominant"]) == set(conf["atc_classes"])


def test_settings_defaults() -> None:
    s = get_settings()
    assert s.bronze_dir.name == "bronze"
