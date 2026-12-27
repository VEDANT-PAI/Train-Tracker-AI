"""IRCTC schedule and live train status client with validation and offline demo fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

import requests

from train_tracker_core.config import AppConfig, load_config


@dataclass(frozen=True)
class StationStop:
    """Single station stop along a train's route."""

    station_code: str
    station_name: str
    arrival_time: str
    departure_time: str
    halt_minutes: str
    day: int
    distance_km: int
    platform: str = "--"


@dataclass
class TrainScheduleResult:
    """Normalized schedule & status response returned by IRCTCClient."""

    train_number: str
    train_name: str
    source_station: str
    destination_station: str
    travel_date: str
    status_message: str
    is_demo: bool = False
    stops: list[StationStop] = field(default_factory=list)
    raw_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_number": self.train_number,
            "train_name": self.train_name,
            "source_station": self.source_station,
            "destination_station": self.destination_station,
            "travel_date": self.travel_date,
            "status_message": self.status_message,
            "is_demo": self.is_demo,
            "stops": [asdict(stop) for stop in self.stops],
        }


DEMO_SCHEDULES: dict[str, TrainScheduleResult] = {
    "12056": TrainScheduleResult(
        train_number="12056",
        train_name="DDN JAN SHATABDI EXPRESS",
        source_station="NDLS (New Delhi)",
        destination_station="DDN (Dehradun)",
        travel_date="",
        status_message="Running on time • Demo dataset (set RAPIDAPI_KEY in .env for live API)",
        is_demo=True,
        stops=[
            StationStop("NDLS", "New Delhi", "Origin", "15:20", "--", 1, 0, "PF 3"),
            StationStop("GZB", "Ghaziabad", "15:56", "15:58", "2m", 1, 26, "PF 2"),
            StationStop("MTC", "Meerut City", "16:33", "16:35", "2m", 1, 73, "PF 1"),
            StationStop("MOZ", "Muzaffarnagar", "17:16", "17:18", "2m", 1, 129, "PF 1"),
            StationStop("RK", "Roorkee", "18:18", "18:20", "2m", 1, 211, "PF 2"),
            StationStop("HW", "Haridwar Jn", "19:10", "19:15", "5m", 1, 252, "PF 1"),
            StationStop("DDN", "Dehradun", "21:10", "Destination", "--", 1, 305, "PF 2"),
        ],
    ),
    "12951": TrainScheduleResult(
        train_number="12951",
        train_name="MUMBAI TEJAS RAJDHANI",
        source_station="MMCT (Mumbai Central)",
        destination_station="NDLS (New Delhi)",
        travel_date="",
        status_message="On schedule • Demo dataset (set RAPIDAPI_KEY in .env for live API)",
        is_demo=True,
        stops=[
            StationStop("MMCT", "Mumbai Central", "Origin", "17:00", "--", 1, 0, "PF 1"),
            StationStop("ST", "Surat", "19:43", "19:48", "5m", 1, 263, "PF 1"),
            StationStop("BRC", "Vadodara Jn", "21:06", "21:16", "10m", 1, 392, "PF 2"),
            StationStop("RTM", "Ratlam Jn", "00:25", "00:28", "3m", 2, 653, "PF 4"),
            StationStop("KOTA", "Kota Jn", "03:15", "03:25", "10m", 2, 920, "PF 1"),
            StationStop("NDLS", "New Delhi", "08:32", "Destination", "--", 2, 1386, "PF 3"),
        ],
    ),
    "22436": TrainScheduleResult(
        train_number="22436",
        train_name="NDLS BSB VANDE BHARAT",
        source_station="NDLS (New Delhi)",
        destination_station="BSB (Varanasi Jn)",
        travel_date="",
        status_message="On schedule • Demo dataset (set RAPIDAPI_KEY in .env for live API)",
        is_demo=True,
        stops=[
            StationStop("NDLS", "New Delhi", "Origin", "06:00", "--", 1, 0, "PF 16"),
            StationStop("CNB", "Kanpur Central", "10:08", "10:13", "5m", 1, 440, "PF 1"),
            StationStop("PRYJ", "Prayagraj Jn", "12:08", "12:10", "2m", 1, 634, "PF 6"),
            StationStop("BSB", "Varanasi Jn", "14:00", "Destination", "--", 1, 759, "PF 1"),
        ],
    ),
}


def validate_train_number(train_number: str) -> str:
    """Validate and normalize an Indian Railways 5-digit train number."""
    cleaned = train_number.strip()
    if not cleaned.isdigit() or len(cleaned) != 5:
        raise ValueError("Please enter a valid 5-digit train number (e.g. 12056).")
    return cleaned


def parse_travel_date(date_str: str) -> date:
    """Parse DD-MM-YYYY travel date."""
    cleaned = date_str.strip()
    try:
        return datetime.strptime(cleaned, "%d-%m-%Y").date()
    except ValueError as exc:
        raise ValueError(
            "Please enter a valid date in DD-MM-YYYY format (e.g. 26-12-2026)."
        ) from exc


def compute_start_day(travel_date: date, today: date | None = None) -> int:
    """Compute RapidAPI IRCTC startDay offset (0=today, 1=yesterday, clamped 0..4)."""
    ref = today or date.today()
    delta = (ref - travel_date).days
    return max(0, min(4, delta))


class IRCTCClient:
    """HTTP client for IRCTC RapidAPI v1/v2 endpoints with safe parsing & demo mode."""

    def __init__(
        self,
        config: AppConfig | None = None,
        session: requests.Session | None = None,
        timeout: float = 12.0,
    ) -> None:
        self.config = config or load_config()
        self.session = session or requests.Session()
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "x-rapidapi-key": self.config.rapidapi_key,
            "x-rapidapi-host": self.config.rapidapi_host,
        }

    def fetch_schedule(
        self,
        train_number: str,
        travel_date_str: str | None = None,
        allow_demo_fallback: bool = True,
    ) -> TrainScheduleResult:
        """Fetch train schedule (and live status when date is supplied)."""
        cleaned_train = validate_train_number(train_number)
        parsed_date = parse_travel_date(travel_date_str) if travel_date_str else date.today()
        formatted_date = parsed_date.strftime("%d-%m-%Y")

        if not self.config.has_api_key:
            if allow_demo_fallback:
                return self.get_demo_schedule(cleaned_train, formatted_date)
            raise RuntimeError("RAPIDAPI_KEY is not configured in environment or .env.")

        base_url = f"https://{self.config.rapidapi_host}"
        resp = self.session.get(
            f"{base_url}/api/v1/getTrainScheduleV2",
            headers=self._headers(),
            params={"trainNo": cleaned_train},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        schedule_payload = resp.json()

        live_payload: dict[str, Any] = {}
        try:
            start_day = compute_start_day(parsed_date)
            live_resp = self.session.get(
                f"{base_url}/api/v1/liveTrainStatus",
                headers=self._headers(),
                params={"trainNo": cleaned_train, "startDay": str(start_day)},
                timeout=self.timeout,
            )
            if live_resp.ok:
                live_payload = live_resp.json()
        except requests.RequestException:
            # Schedule is primary; live status enrichment is best-effort.
            live_payload = {}

        return self.parse_api_response(
            train_number=cleaned_train,
            travel_date=formatted_date,
            schedule_payload=schedule_payload,
            live_payload=live_payload,
        )

    @staticmethod
    def get_demo_schedule(train_number: str, formatted_date: str) -> TrainScheduleResult:
        """Return curated demo schedule when RAPIDAPI_KEY is unavailable."""
        template = DEMO_SCHEDULES.get(train_number)
        if template is not None:
            return TrainScheduleResult(
                train_number=template.train_number,
                train_name=template.train_name,
                source_station=template.source_station,
                destination_station=template.destination_station,
                travel_date=formatted_date,
                status_message=template.status_message,
                is_demo=True,
                stops=list(template.stops),
                raw_payload={"demo": True, "trainNo": train_number},
            )

        return TrainScheduleResult(
            train_number=train_number,
            train_name=f"EXPRESS SPECIAL ({train_number})",
            source_station="SRC (Origin Junction)",
            destination_station="DST (Terminal Junction)",
            travel_date=formatted_date,
            status_message=(
                "Demo preview • Add RAPIDAPI_KEY to .env for live IRCTC schedule data "
                "(try 12056, 12951, or 22436 for full sample routes)"
            ),
            is_demo=True,
            stops=[
                StationStop("SRC", "Origin Junction", "Origin", "08:00", "--", 1, 0, "PF 1"),
                StationStop("MID", "Central Division", "11:25", "11:30", "5m", 1, 210, "PF 2"),
                StationStop(
                    "DST", "Terminal Junction", "15:10", "Destination", "--", 1, 445, "PF 4"
                ),
            ],
            raw_payload={"demo": True, "trainNo": train_number},
        )

    @staticmethod
    def parse_api_response(
        train_number: str,
        travel_date: str,
        schedule_payload: dict[str, Any],
        live_payload: dict[str, Any] | None = None,
    ) -> TrainScheduleResult:
        """Normalize IRCTC RapidAPI JSON responses into a TrainScheduleResult."""
        data = schedule_payload.get("data")
        if not isinstance(data, dict):
            msg = schedule_payload.get("message") or "Unexpected response from IRCTC API."
            raise ValueError(str(msg))

        train_name = str(data.get("trainName") or data.get("train_name") or f"Train {train_number}")
        route_items = data.get("route") or data.get("stations") or []
        stops: list[StationStop] = []

        for idx, item in enumerate(route_items):
            if not isinstance(item, dict):
                continue
            code = str(item.get("stationCode") or item.get("station_code") or "--")
            name = str(item.get("stationName") or item.get("station_name") or code)
            default_arr = "Origin" if idx == 0 else "--"
            arr = str(item.get("arrivalTime") or item.get("std_min") or default_arr)
            dep = str(
                item.get("departureTime")
                or ("Destination" if idx == len(route_items) - 1 else "--")
            )
            halt = str(item.get("haltTime") or item.get("halt") or "--")
            day = int(item.get("dayCount") or item.get("day") or 1)
            dist = int(float(item.get("distance") or 0))
            platform = str(item.get("platform") or "--")
            stops.append(StationStop(code, name, arr, dep, halt, day, dist, platform))

        source_station = (
            f"{stops[0].station_code} ({stops[0].station_name})" if stops else "Unknown"
        )
        dest_station = (
            f"{stops[-1].station_code} ({stops[-1].station_name})" if stops else "Unknown"
        )

        status_message = str(schedule_payload.get("message") or "Schedule loaded")
        if live_payload and isinstance(live_payload.get("data"), dict):
            live_data = live_payload["data"]
            current = live_data.get("current_station_name") or live_data.get("currentStation")
            delay = live_data.get("delay")
            if current:
                status_message = f"Current: {current}" + (
                    f" (Delay: {delay} min)" if delay is not None else ""
                )

        return TrainScheduleResult(
            train_number=train_number,
            train_name=train_name,
            source_station=source_station,
            destination_station=dest_station,
            travel_date=travel_date,
            status_message=status_message,
            is_demo=False,
            stops=stops,
            raw_payload={"schedule": schedule_payload, "live": live_payload or {}},
        )
