"""Server-side chat adapter for the synthetic pilot. No network access at import."""

import json
import os
import re
import socket
from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPSConnection
from threading import Event, Thread
from typing import Protocol
from urllib.parse import urlsplit

from ._json import parse_wire_json
from .pilot import MissingCapacity

_LOCAL = re.compile(r"http://127[.]0[.]0[.]1(?::[0-9]{1,5})?/?")
_CLOUD = re.compile(r"https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?/?")
_MAX_BYTES = 65536
# Only JSON whitespace is legal around the single public field.
_PUBLIC_COUNT = re.compile(
    r'[ \t\r\n]*\{[ \t\r\n]*"count"[ \t\r\n]*:[ \t\r\n]*'
    r"(null|0|[1-9][0-9]{0,2})[ \t\r\n]*\}[ \t\r\n]*"
)
TAGGED_CAPACITY = re.compile(
    r"^Pilot capacity for (support|servers): ([0-9]{1,3})$", re.MULTILINE
)
STUDIO_CAPACITY = re.compile(r"^Pilot capacity: ([0-9]{1,3})$", re.MULTILINE)
_INSTRUCTIONS = {
    "propose": "Return your team's measured capacity.",
    "critique": "Review the peer proposal. Return your own recommended upper bound.",
    "revise": "Reconsider your proposal after the review. Return the revised count.",
    "synthesize": "Decide the largest invitation count that respects both team limits.",
    "assess": "Decide the largest invitation count that respects both team limits.",
}


def pilot_messages(stage: str, prompt: str) -> list[dict[str, str]]:
    """Build the two message bodies shared by transport and input accounting."""
    response = "an integer from 0 to 999"
    if stage == "assess":
        response += (
            " when both support and servers have a unique current reading, "
            "or null if either current reading is missing or ambiguous"
        )
    system = (
        "You are in a capacity planning council. "
        + _INSTRUCTIONS[stage]
        + ' Reply only with a JSON object containing one field "count", '
        + response
        + ". No commentary, markup or reasoning."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def _reply_length(headers) -> int | None:
    lengths = headers.get_all("Content-Length", [])
    transfers = headers.get_all("Transfer-Encoding", [])
    if transfers and (lengths or [v.strip().lower() for v in transfers] != ["chunked"]):
        raise ValueError("Ambiguous response framing")
    if not lengths:
        return None
    digits = lengths[0].lstrip("0")
    if len(lengths) != 1 or not digits.isascii() or not digits.isdecimal() or len(digits) > 5:
        raise ValueError("Invalid response length")
    size = int(digits)
    if size > _MAX_BYTES:
        raise ValueError("Response too large")
    return size


class ProviderError(Exception):
    """A public, fixed diagnostic. Never include provider input or output."""

    def __init__(self, message: str, stage: str = "", reason: str = "unavailable"):
        super().__init__(message)
        self.stage = stage if stage in _INSTRUCTIONS else "unknown"
        self.transport = None
        self.reason = reason if reason in ("rejected", "invalid") else "unavailable"


@contextmanager
def _interruptible(sock, cancelled):
    """Wake a blocking HTTP read if the studio client disconnects."""
    if cancelled is None:
        yield
        return
    done = Event()

    def watch():
        while not done.wait(0.05):
            if cancelled():
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                return

    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


@dataclass(frozen=True, slots=True, repr=False)
class PilotModel:
    mode: str
    origin: str
    model: str
    credential: str = ""
    cancelled: Callable[[], bool] | None = None

    def __post_init__(self):
        pattern = {"local": _LOCAL, "cloud": _CLOUD}.get(self.mode)
        if not pattern:
            raise ValueError("Choose local or cloud mode")
        if not pattern.fullmatch(self.origin):
            if self.mode == "local":
                raise ValueError(
                    "Set BRAINHOUSE_ORIGIN to the local HTTP origin on 127.0.0.1 "
                    "without an API path"
                )
            raise ValueError("Set BRAINHOUSE_ORIGIN to an HTTPS origin without an API path")
        try:
            port = urlsplit(self.origin).port
        except ValueError:
            raise ValueError("Use a port from 1 to 65535 in BRAINHOUSE_ORIGIN") from None
        if port == 0:
            raise ValueError("Use a port from 1 to 65535 in BRAINHOUSE_ORIGIN")
        if (
            not self.model
            or len(self.model) > 256
            or self.model != self.model.strip()
            or not self.model.isprintable()
        ):
            raise ValueError(
                "Set BRAINHOUSE_MODEL to the server's model ID "
                "(1 to 256 printable characters without surrounding whitespace)"
            )
        if self.mode != "cloud" and self.credential:
            raise ValueError("Credentials are only accepted in cloud mode")
        if self.credential and not re.fullmatch(r"[!-~]+", self.credential):
            raise ValueError("Invalid credential format")

    @classmethod
    def configured(cls, mode: str):
        if mode == "offline":
            return None
        return cls(
            mode,
            os.getenv("BRAINHOUSE_ORIGIN", ""),
            os.getenv("BRAINHOUSE_MODEL", ""),
            os.getenv("BRAINHOUSE_API_KEY", "") if mode == "cloud" else "",
        )

    def count(self, stage: str, prompt: str) -> int:
        """Accept only a bounded public number from a successful response."""
        if stage == "assess":
            raise ValueError("Use assess for optional planner answers")
        result = self._request(stage, prompt)
        if result is None:
            raise ProviderError("Missing count", stage, "invalid")
        return result

    def assess(self, prompt: str) -> int | None:
        """Only the local omission experiment permits an explicit abstention."""
        if self.mode != "local":
            raise ValueError("Assessment requires a local provider")
        return self._request("assess", prompt)

    def _request(self, stage: str, prompt: str) -> int | None:
        origin = urlsplit(self.origin)
        connection = HTTPSConnection if self.mode == "cloud" else HTTPConnection
        headers = {"Content-Type": "application/json"}
        if self.mode == "cloud" and self.credential:
            headers["Authorization"] = "Bearer " + self.credential
        payload = json.dumps(
            {
                "model": self.model,
                "messages": pilot_messages(stage, prompt),
                "temperature": 0,
                "max_tokens": 128,
                "stream": False,
            }
        ).encode()
        reason = "unavailable"
        transport = "send_unconfirmed"
        try:
            with closing(connection(origin.hostname, origin.port, timeout=30)) as client:
                if self.cancelled is not None:
                    if self.cancelled():
                        raise ProviderError("Session stopped", stage)
                    # A connection or TLS handshake can outlast the browser session.
                    client.connect()
                    if self.cancelled():
                        raise ProviderError("Session stopped", stage)
                client.request("POST", "/v1/chat/completions", payload, headers)
                transport = "sent"
                with _interruptible(client.sock, self.cancelled):
                    with closing(client.getresponse()) as response:
                        transport = "response"
                        if response.status >= 500:
                            raise ProviderError("Provider unavailable", stage)
                        if response.status != 200:
                            raise ProviderError(
                                "Provider rejected the request", stage, "rejected"
                            )
                        reason = "invalid"
                        expected = _reply_length(response.headers)
                        reason = "unavailable"
                        data = response.read(_MAX_BYTES + 1)
                        # A bounded read can return a valid JSON prefix on early EOF.
                        if expected is not None and len(data) != expected:
                            raise ProviderError("Incomplete provider response", stage)
                reason = "invalid"
                if len(data) > _MAX_BYTES:
                    raise ValueError
                # A request represents one public reply, including an abstention.
                reply = parse_wire_json(data)
                choices = reply["choices"]
                if not isinstance(choices, list) or len(choices) != 1:
                    raise ValueError
                choice = choices[0]
                if choice.get("finish_reason", "stop") != "stop":
                    raise ValueError
                message = choice["message"]
                # Some adapters return HTTP 200 with both an error and partial content.
                if any(part.get("error") is not None for part in (reply, choice, message)):
                    raise ValueError
                if message.get("role", "assistant") != "assistant":
                    raise ValueError
                # A refusal or tool request can coexist with numeric text.
                # Neither is a vote or a deliberate planner abstention.
                if (
                    message.get("refusal") not in (None, "")
                    or message.get("tool_calls") not in (None, [])
                    or message.get("function_call") is not None
                ):
                    raise ValueError
                content = message["content"]
                match = _PUBLIC_COUNT.fullmatch(content)
                if match:
                    if match[1] != "null":
                        return int(match[1])
                    if stage == "assess":
                        return None
        except ProviderError as exc:
            exc.transport = transport
            raise
        except Exception:
            # Raise outside the exception handler to detach sensitive exception context.
            pass
        error = ProviderError("Provider unavailable or invalid count", stage, reason)
        error.transport = transport
        raise error


class CountProvider(Protocol):
    def count(self, stage: str, prompt: str) -> int: ...


def decision_prompt(prompt: str, measurements: dict[str, int]) -> str:
    """Pass through only the synthetic readings seen in the proposal prompts."""
    readings = [
        f"{team}: {measurements[team]}" if team in measurements else f"{team}: unavailable"
        for team in ("support", "servers")
    ]
    return (
        prompt
        + "\nMeasured limits override conflicting recommendations.\n"
        + "\n".join(readings)
    )


class ModelReviewer:
    """Keep peer review separate from the numeric evidence sent to arbitration."""

    def __init__(
        self,
        model: CountProvider,
        team: str,
        *,
        review_limits: bool = True,
        tagged: bool = False,
        allow_unmeasured: bool = False,
    ):
        if type(allow_unmeasured) is not bool:
            raise TypeError("allow_unmeasured must be a boolean")
        self.allow_unmeasured = allow_unmeasured
        self.model = model
        self.team = team
        self.review_limits = review_limits
        self.tagged = tagged
        self.proposal = None
        self.measurement = None

    def __call__(self, stage: str, prompt: str) -> str:
        if stage == "propose":
            self.proposal = None
            # Each caller has a distinct record format. Never fall back to the
            # other format when the expected measurement is absent.
            if self.tagged:
                readings = [
                    n for name, n in TAGGED_CAPACITY.findall(prompt) if name == self.team
                ]
            else:
                readings = STUDIO_CAPACITY.findall(prompt)
            self.measurement = int(readings[0]) if len(readings) == 1 else None
        if not self.allow_unmeasured and self.measurement is None:
            raise MissingCapacity("Expected one current pilot measurement")
        if stage == "critique":
            prompt = f"Your earlier proposal: {self.proposal} users.\n{prompt}"
        if self.review_limits and stage in ("critique", "revise"):
            # Requests are stateless. Carry only this team's observed number.
            limit = self.measurement if self.measurement is not None else "unavailable"
            prompt += (
                f"\nYour team's measured capacity: {limit}."
                " Do not exceed a known capacity, even if a proposal or review does."
            )
        count = self.model.count(stage, f"Team: {self.team}\n{prompt}")
        if stage == "propose":
            self.proposal = count
            return f"I propose {count} invitations."
        if stage == "critique":
            return f"My recommended upper bound is {count} invitations."
        return f"My revised position is {count} invitations."
