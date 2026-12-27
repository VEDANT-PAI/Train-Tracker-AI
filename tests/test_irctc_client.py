"""Unit tests for IRCTCClient validation, API parsing, and demo mode."""

from datetime import date
from unittest.mock import MagicMock

import pytest

from train_tracker_core.config import AppConfig
from train_tracker_core.irctc_client import (
    IRCTCClient,
    compute_start_day,
    parse_travel_date,
    validate_train_number,
)


def test_validate_train_number_accepts_five_digits() -> None:
    assert validate_train_number(" 12056 ") == "12056"


@pytest.mark.parametrize("bad_input", ["", "Example: 12056", "123", "123456", "12A56"])
def test_validate_train_number_rejects_invalid_values(bad_input: str) -> None:
    with pytest.raises(ValueError):
        validate_train_number(bad_input)


def test_parse_travel_date_and_start_day() -> None:
    parsed = parse_travel_date("25-12-2026")
    assert parsed == date(2026, 12, 25)
    assert compute_start_day(date(2026, 12, 25), today=date(2026, 12, 26)) == 1
    assert compute_start_day(date(2026, 12, 10), today=date(2026, 12, 26)) == 4
    assert compute_start_day(date(2026, 12, 28), today=date(2026, 12, 26)) == 0


def test_demo_fallback_when_api_key_missing() -> None:
    cfg = AppConfig(rapidapi_key="")
    client = IRCTCClient(config=cfg)
    result = client.fetch_schedule("12056", "26-12-2026")
    assert result.is_demo is True
    assert result.train_name == "DDN JAN SHATABDI EXPRESS"
    assert len(result.stops) == 7
    assert result.stops[0].station_code == "NDLS"


def test_missing_api_key_raises_when_demo_disabled() -> None:
    cfg = AppConfig(rapidapi_key="")
    client = IRCTCClient(config=cfg)
    with pytest.raises(RuntimeError, match="RAPIDAPI_KEY"):
        client.fetch_schedule("12056", "26-12-2026", allow_demo_fallback=False)


def test_fetch_schedule_parses_live_api_payload() -> None:
    cfg = AppConfig(rapidapi_key="test-key-value")
    session = MagicMock()

    schedule_resp = MagicMock()
    schedule_resp.json.return_value = {
        "status": True,
        "message": "Success",
        "data": {
            "trainName": "SHATABDI EXP",
            "route": [
                {
                    "stationCode": "NDLS",
                    "stationName": "New Delhi",
                    "arrivalTime": "Origin",
                    "departureTime": "06:00",
                    "haltTime": "--",
                    "dayCount": 1,
                    "distance": 0,
                    "platform": "1",
                },
                {
                    "stationCode": "AGC",
                    "stationName": "Agra Cantt",
                    "arrivalTime": "07:50",
                    "departureTime": "Destination",
                    "haltTime": "--",
                    "dayCount": 1,
                    "distance": 195,
                    "platform": "2",
                },
            ],
        },
    }
    live_resp = MagicMock()
    live_resp.ok = True
    live_resp.json.return_value = {
        "data": {"current_station_name": "Mathura Jn", "delay": 4}
    }
    session.get.side_effect = [schedule_resp, live_resp]

    client = IRCTCClient(config=cfg, session=session)
    result = client.fetch_schedule("12002", "26-12-2026")

    assert result.is_demo is False
    assert result.train_name == "SHATABDI EXP"
    assert len(result.stops) == 2
    assert "Mathura Jn" in result.status_message
    assert "4 min" in result.status_message
