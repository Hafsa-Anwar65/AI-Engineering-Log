"""Tiny HTTP client for the Brain API (standard library only, no extra installs)."""
import json
import urllib.error
import urllib.request


class BrainAPIError(Exception):
    pass


class BrainClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _post(self, path: str, data: dict | None = None) -> dict:
        req = urllib.request.Request(
            self.base_url + path, method="POST",
            data=json.dumps(data or {}).encode(),
            headers={"Content-Type": "application/json", "X-API-Key": self.api_key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise BrainAPIError(f"{e.code}: {e.read().decode()[:200]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise BrainAPIError(f"cannot reach {self.base_url}: {e}") from e

    def interact(self, robot_id: str, text: str, people_count: int) -> dict:
        return self._post("/v0/interact", {"robot_id": robot_id, "text": text, "people_count": people_count})

    def complete(self, visit_id: int, success: bool) -> dict:
        return self._post(f"/v0/visits/{visit_id}/complete?success={'true' if success else 'false'}")
