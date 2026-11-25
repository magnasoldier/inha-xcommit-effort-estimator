import time
from collections.abc import Callable

import requests

USER_AGENT = "xcommit-student-project"
TIMEOUT_SECONDS = 30


class JiraClient:
    def __init__(
        self,
        base_url: str,
        session: requests.Session | None = None,
        min_interval: float = 1.0,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session if session is not None else requests.Session()
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.sleep = sleep
        self.clock = clock
        self.last_request_at: float | None = None

    def get_json(self, path: str, params: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        for attempt in range(1, self.max_retries + 2):
            self.wait_for_slot()
            try:
                response = self.session.get(url, params=params, headers=headers, timeout=TIMEOUT_SECONDS)
            except (requests.ConnectionError, requests.Timeout):
                response = None
            if response is not None:
                if response.status_code < 400:
                    return response.json()
                if response.status_code != 429 and response.status_code < 500:
                    raise RuntimeError(f"HTTP {response.status_code} for {url}")
            if attempt > self.max_retries:
                break
            self.sleep(self.retry_delay(response, attempt))
        raise RuntimeError(f"giving up on {url} after {self.max_retries} retries")

    def wait_for_slot(self) -> None:
        now = self.clock()
        if self.last_request_at is not None:
            remaining = self.min_interval - (now - self.last_request_at)
            if remaining > 0:
                self.sleep(remaining)
                now = self.clock()
        self.last_request_at = now

    @staticmethod
    def retry_delay(response: requests.Response | None, attempt: int) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return int(retry_after)
                except ValueError:
                    pass
        return min(60, 2**attempt)

    def search(self, jql: str, fields: str, start_at: int, max_results: int = 100) -> dict:
        return self.get_json(
            "/rest/api/2/search",
            {"jql": jql, "fields": fields, "startAt": start_at, "maxResults": max_results},
        )

    def worklogs(self, key: str) -> list[dict]:
        return self.get_json(f"/rest/api/2/issue/{key}/worklog")["worklogs"]
