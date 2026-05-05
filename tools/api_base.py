"""Base class for REST API clients.

Provides a standardized super-class with built-in retry behavior on transient
server errors and helpers for parsing common response payloads (JSON, XML,
ZIP archives, CSV, plain text, raw bytes).
"""

from __future__ import annotations

import csv
import functools
import io
import logging
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from typing import Any, ClassVar, TypeVar

import pandas as pd
import requests

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

JSONType = dict[str, Any] | list[Any] | str | int | float | bool | None


def retry_on_server_error(
    max_retries: int = 3,
    backoff_factor: float = 0.5,
    retry_statuses: tuple[int, ...] = (500, 502, 503, 504),
    retry_exceptions: tuple[type[BaseException], ...] = (
        requests.ConnectionError,
        requests.Timeout,
    ),
) -> Callable[[F], F]:
    """Retry a request method on transient server errors.

    Retries when the response status code is in ``retry_statuses`` (typically
    5xx HTML error pages) or when the wrapped call raises one of
    ``retry_exceptions``. Uses exponential backoff: ``backoff_factor * 2**n``
    seconds between attempts.

    Args:
        max_retries (int, optional): Max retries after the first attempt.
            Defaults to 3.
        backoff_factor (float, optional): Base factor for exponential backoff.
            Defaults to 0.5.
        retry_statuses (tuple[int, ...], optional): HTTP status codes that
            trigger a retry. Defaults to (500, 502, 503, 504).
        retry_exceptions (tuple[type[BaseException], ...], optional):
            Exception types that trigger a retry.
            Defaults to (ConnectionError, Timeout).

    Returns:
        Callable[[F], F]: Decorator that wraps a method returning a
        ``requests.Response``.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: BaseException | None = None
            for attempt in range(max_retries + 1):
                try:
                    response: requests.Response = func(*args, **kwargs)
                except retry_exceptions as exc:
                    last_exc = exc
                    if attempt == max_retries:
                        raise
                    sleep = backoff_factor * (2**attempt)
                    logger.warning(
                        "Request raised %s on attempt %d/%d, retrying in %.2fs",
                        type(exc).__name__,
                        attempt + 1,
                        max_retries + 1,
                        sleep,
                    )
                    time.sleep(sleep)
                    continue

                if response.status_code in retry_statuses and attempt < max_retries:
                    sleep = backoff_factor * (2**attempt)
                    logger.warning(
                        "Got status %d on attempt %d/%d, retrying in %.2fs",
                        response.status_code,
                        attempt + 1,
                        max_retries + 1,
                        sleep,
                    )
                    time.sleep(sleep)
                    continue

                return response

            if last_exc is not None:
                raise last_exc
            raise RuntimeError("retry_on_server_error: exhausted without response")

        return wrapper  # type: ignore[return-value]

    return decorator


class APIBase:
    """Base class for REST API clients.

    Subclass this to build clients for specific APIs. Provides a configured
    ``requests.Session``, retry-protected HTTP verb helpers, and parsers for
    JSON/XML/ZIP/CSV/text/bytes payloads. Subclasses typically override
    ``base_url`` and ``default_headers`` and add endpoint-specific methods
    that delegate to ``self.get``, ``self.post`` etc.

    Attributes:
        base_url (str): Prefix prepended to relative endpoints. Subclass
            override.
        default_headers (dict[str, str]): Headers merged into every request.
            Subclass override.
        default_timeout (float): Per-request timeout in seconds.
        max_retries (int): Retries on transient server errors.
        backoff_factor (float): Exponential backoff base in seconds.
    """

    base_url: ClassVar[str] = ""
    default_headers: ClassVar[dict[str, str]] = {}
    default_timeout: ClassVar[float] = 30.0
    max_retries: ClassVar[int] = 3
    backoff_factor: ClassVar[float] = 0.5

    def __init__(
        self,
        base_url: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        backoff_factor: float | None = None,
        auth: requests.auth.AuthBase | tuple[str, str] | None = None,
    ) -> None:
        """Initialize the API client.

        Args:
            base_url (str | None, optional): Override class-level ``base_url``.
            headers (dict[str, str] | None, optional): Headers merged on top of
                ``default_headers``.
            timeout (float | None, optional): Override default request timeout.
            max_retries (int | None, optional): Override retry count.
            backoff_factor (float | None, optional): Override backoff factor.
            auth (requests.auth.AuthBase | tuple[str, str] | None, optional):
                Authentication passed to the session.
        """
        self.base_url = (base_url if base_url is not None else self.base_url).rstrip(
            "/"
        )
        self.timeout = timeout if timeout is not None else self.default_timeout
        self.max_retries = max_retries if max_retries is not None else self.max_retries
        self.backoff_factor = (
            backoff_factor if backoff_factor is not None else self.backoff_factor
        )

        self.session = requests.Session()
        merged_headers = {**self.default_headers, **(headers or {})}
        if merged_headers:
            self.session.headers.update(merged_headers)
        if auth is not None:
            self.session.auth = auth

    def __enter__(self) -> APIBase:
        """Enter context manager."""
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Close the session on exit."""
        self.close()

    def close(self) -> None:
        """Close the underlying ``requests.Session``."""
        self.session.close()

    def _build_url(self, endpoint: str) -> str:
        """Join ``base_url`` and an endpoint into a full URL.

        Args:
            endpoint (str): Absolute URL or path relative to ``base_url``.

        Returns:
            str: Full URL.
        """
        if endpoint.startswith(("http://", "https://")):
            return endpoint
        if not self.base_url:
            return endpoint
        return f"{self.base_url}/{endpoint.lstrip('/')}"

    def request(
        self,
        method: str,
        endpoint: str,
        *,
        raise_for_status: bool = True,
        **kwargs: Any,
    ) -> requests.Response:
        """Send an HTTP request with retry on transient server errors.

        Args:
            method (str): HTTP method (GET, POST, ...).
            endpoint (str): Absolute URL or path relative to ``base_url``.
            raise_for_status (bool, optional): Call ``raise_for_status`` on the
                final response. Defaults to True.
            **kwargs: Extra arguments forwarded to ``requests.Session.request``.

        Returns:
            requests.Response: The (possibly retried) response.
        """
        url = self._build_url(endpoint)
        kwargs.setdefault("timeout", self.timeout)

        @retry_on_server_error(
            max_retries=self.max_retries,
            backoff_factor=self.backoff_factor,
        )
        def _do() -> requests.Response:
            return self.session.request(method, url, **kwargs)

        response = _do()
        if raise_for_status:
            response.raise_for_status()
        return response

    def get(self, endpoint: str, **kwargs: Any) -> requests.Response:
        """Send a GET request."""
        return self.request("GET", endpoint, **kwargs)

    def post(self, endpoint: str, **kwargs: Any) -> requests.Response:
        """Send a POST request."""
        return self.request("POST", endpoint, **kwargs)

    def put(self, endpoint: str, **kwargs: Any) -> requests.Response:
        """Send a PUT request."""
        return self.request("PUT", endpoint, **kwargs)

    def patch(self, endpoint: str, **kwargs: Any) -> requests.Response:
        """Send a PATCH request."""
        return self.request("PATCH", endpoint, **kwargs)

    def delete(self, endpoint: str, **kwargs: Any) -> requests.Response:
        """Send a DELETE request."""
        return self.request("DELETE", endpoint, **kwargs)

    def head(self, endpoint: str, **kwargs: Any) -> requests.Response:
        """Send a HEAD request."""
        return self.request("HEAD", endpoint, raise_for_status=False, **kwargs)

    @staticmethod
    def parse_json(response: requests.Response) -> JSONType:
        """Parse a response body as JSON.

        Args:
            response (requests.Response): Response to decode.

        Returns:
            JSONType: Decoded JSON value.
        """
        return response.json()

    @staticmethod
    def parse_xml(response: requests.Response) -> ET.Element:
        """Parse a response body as XML.

        Args:
            response (requests.Response): Response to decode.

        Returns:
            ET.Element: Root XML element.
        """
        return ET.fromstring(response.content)

    @staticmethod
    def parse_text(response: requests.Response) -> str:
        """Return the response body as decoded text."""
        return response.text

    @staticmethod
    def parse_bytes(response: requests.Response) -> bytes:
        """Return the response body as raw bytes."""
        return response.content

    @staticmethod
    def parse_csv(
        response: requests.Response,
        **read_csv_kwargs: Any,
    ) -> pd.DataFrame:
        """Parse a response body as CSV into a DataFrame.

        Args:
            response (requests.Response): Response to decode.
            **read_csv_kwargs: Extra keyword arguments for ``pd.read_csv``.

        Returns:
            pd.DataFrame: Parsed CSV.
        """
        return pd.read_csv(io.BytesIO(response.content), **read_csv_kwargs)

    @staticmethod
    def parse_zip(response: requests.Response) -> dict[str, bytes]:
        """Extract every file from a ZIP response into memory.

        Args:
            response (requests.Response): Response containing a ZIP archive.

        Returns:
            dict[str, bytes]: Mapping of archive member name to file bytes.
                Directory entries are skipped.
        """
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            return {
                name: zf.read(name)
                for name in zf.namelist()
                if not name.endswith("/")
            }

    @staticmethod
    def parse_zip_to_dataframes(
        response: requests.Response,
        **read_csv_kwargs: Any,
    ) -> dict[str, pd.DataFrame]:
        """Parse every CSV inside a ZIP response into DataFrames.

        Members that fail to parse as CSV are skipped with a warning.

        Args:
            response (requests.Response): Response containing a ZIP archive of
                CSV files.
            **read_csv_kwargs: Extra keyword arguments for ``pd.read_csv``.

        Returns:
            dict[str, pd.DataFrame]: Mapping of archive member name to
                DataFrame.
        """
        out: dict[str, pd.DataFrame] = {}
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                with zf.open(name) as f:
                    try:
                        out[name] = pd.read_csv(f, **read_csv_kwargs)
                    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
                        logger.warning("Skipping ZIP member %s: %s", name, exc)
        return out

    @classmethod
    def parse_response(cls, response: requests.Response) -> Any:
        """Parse a response based on its ``Content-Type`` header.

        Dispatches to the matching ``parse_*`` helper. Falls back to raw bytes
        when the type is unknown.

        Args:
            response (requests.Response): Response to decode.

        Returns:
            Any: Parsed payload — type depends on ``Content-Type``.
        """
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
        ct = content_type.lower()

        if ct in {"application/json", "text/json"} or ct.endswith("+json"):
            return cls.parse_json(response)
        if ct in {"application/xml", "text/xml"} or ct.endswith("+xml"):
            return cls.parse_xml(response)
        if ct in {"application/zip", "application/x-zip-compressed"}:
            return cls.parse_zip(response)
        if ct in {"text/csv", "application/csv"}:
            return cls.parse_csv(response)
        if ct.startswith("text/"):
            return cls.parse_text(response)
        return cls.parse_bytes(response)


class _ExampleClient(APIBase):
    """Demo subclass used in ``main()``."""

    base_url = "https://httpbin.org"
    default_headers = {"User-Agent": "tools-api-base/0.1"}

    def get_ip(self) -> JSONType:
        """Return the caller's public IP via httpbin."""
        return self.parse_json(self.get("/ip"))

    def echo_xml(self) -> ET.Element:
        """Return the XML sample served by httpbin."""
        return self.parse_xml(self.get("/xml"))


def main() -> None:
    """Run a minimal smoke test against httpbin.org."""
    logging.basicConfig(level=logging.INFO)
    with _ExampleClient() as client:
        print("IP payload:", client.get_ip())
        root = client.echo_xml()
        print("XML root tag:", root.tag)

        auto = client.parse_response(client.get("/json"))
        print("Auto-parsed /json type:", type(auto).__name__)


if __name__ == "__main__":
    main()
