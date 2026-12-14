"""Typed decision model (basal via fabryka.ai), zero-shot only.

The cache format matches ``Basal.ipynb`` (sha256 of schema, base URL and payload),
so cached answers are shared between the notebook and the pipeline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from .data import TabularDataset

log = logging.getLogger(__name__)

DEFAULT_MODEL = "basal-2.0-max"
DEFAULT_BASE_URL = "https://fabryka.ai/v1"
CACHE_SCHEMA = 1
MAX_PAYLOAD_BYTES = 64 * 1024
RETRY_STATUS = {429, 500, 502, 503, 504}


class TDMError(RuntimeError):
    pass


def load_api_key(env_path: str | Path | None = None, name: str = "FABRYKA_API_KEY") -> str:
    """Process environment first, then the ``.env`` file."""
    key = os.getenv(name)
    if not key and env_path is not None and Path(env_path).is_file():
        from dotenv import dotenv_values
        key = dotenv_values(env_path).get(name)
    return (key or "").strip()


@dataclass(frozen=True)
class TDMResult:
    probabilities: np.ndarray
    latency_s: float
    cache_hit: bool


@dataclass(frozen=True)
class TDMScores:
    """TDM output for a batch of rows, in input order."""

    probabilities: np.ndarray  # (n, K)
    latency_s: np.ndarray      # (n,) request latency per row
    cache_hit: np.ndarray      # (n,) bool

    def take(self, positions: np.ndarray) -> "TDMScores":
        return TDMScores(self.probabilities[positions], self.latency_s[positions], self.cache_hit[positions])


def option_keys(options: Sequence[str], style: str) -> list[str]:
    """Keys for the ``criteria`` map: ``option_1..K`` or slugs of the option text.

    Some TDMs (e.g. Jev) weigh the key name itself, so meaningful slugs are safer.
    """
    if style == "index":
        return [f"option_{i + 1}" for i in range(len(options))]
    if style == "slug":
        keys = [re.sub(r"[^a-z0-9]+", "_", str(o).lower()).strip("_") for o in options]
        if all(keys) and len(set(keys)) == len(keys):
            return keys
        return [f"option_{i + 1}" for i in range(len(options))]
    raise ValueError(f"Unknown option key style {style!r}.")


class DecisionClient:
    """HTTP client for a typed-decision endpoint, with a file cache, retries and cost tracking.

    Both basal (fabryka.ai ``/v1/systemone``) and Jev (OpenRouter ``/api/alpha/decisions``)
    take ``model``, ``state`` and ``questions`` and return
    ``answers.<question>.probabilities``; the subclasses set the differences.
    """

    name = "tdm"
    key_env = ""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE_URL, endpoint: str = "systemone",
                 option_key_style: str = "index", extra_question_fields: dict | None = None,
                 cache_dir: str | Path | None = None, timeout: tuple[float, float] = (10, 120),
                 max_retries: int = 5, backoff_s: float = 1.0, offline: bool = False) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint.strip("/")
        self.option_key_style = option_key_style
        self.extra_question_fields = dict(extra_question_fields or {})
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.offline = offline
        self.total_cost = 0.0
        self.api_calls = 0
        self._lock = threading.Lock()
        self._local = threading.local()
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.api_key and not offline:
            raise TDMError(f"{self.key_env or 'API key'} is not set; pass offline=True to use the cache only.")

    def build_payload(self, state: str, instructions: str, options: Sequence[str]) -> dict:
        keys = option_keys(options, self.option_key_style)
        payload = {
            "model": self.model,
            "state": state,
            "questions": {
                "decision": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {k: str(o) for k, o in zip(keys, options)},
                    **self.extra_question_fields,
                }
            },
        }
        if len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise TDMError("Request exceeds the 64 KiB payload limit.")
        return payload

    def check(self) -> None:
        """One uncached request; raises TDMError at once if the service cannot answer."""
        payload = self.build_payload("Availability check.", "Is this a test request?", ["no", "yes"])
        retries, self.max_retries = self.max_retries, 0
        try:
            response, _ = self._post(payload)
        finally:
            self.max_retries = retries
        _parse_probabilities(response, list(payload["questions"]["decision"]["criteria"]))

    def decide(self, state: str, instructions: str, options: Sequence[str]) -> TDMResult:
        payload = self.build_payload(state, instructions, options)
        keys = list(payload["questions"]["decision"]["criteria"])
        spec = {"schema": CACHE_SCHEMA, "base_url": self.base_url, "payload": payload}
        cache_path = self._cache_path(spec)
        if cache_path is not None and cache_path.is_file():
            entry = json.loads(cache_path.read_text(encoding="utf-8"))
            if entry.get("request") != spec:
                raise TDMError(f"Cache entry {cache_path.name} does not match its request.")
            response = entry["response"]
            latency = entry.get("client_latency_s")
            if latency is None:  # entries written by the notebook
                latency = response.get("usage", {}).get("latency_ms", float("nan")) / 1000
            return TDMResult(_parse_probabilities(response, keys), float(latency), True)

        if self.offline:
            raise TDMError("Offline mode and the request is not cached.")
        response, elapsed = self._post(payload)
        probabilities = _parse_probabilities(response, keys)
        if cache_path is not None:  # written only after the response was validated
            text = json.dumps({"request": spec, "response": response, "client_latency_s": elapsed},
                              ensure_ascii=False)
            tmp = cache_path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(text.replace(self.api_key, "[REDACTED]"), encoding="utf-8")
            tmp.replace(cache_path)
        return TDMResult(probabilities, elapsed, False)

    def _cache_path(self, spec: dict) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _session(self):
        import requests
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def _post(self, payload: dict) -> tuple[dict, float]:
        import requests
        url = f"{self.base_url}/{self.endpoint}"
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            wait = self.backoff_s * 2 ** attempt
            try:
                response = self._session().post(url, json=payload, headers=headers,
                                                timeout=self.timeout, allow_redirects=False)
            except requests.exceptions.RequestException as exc:
                problem = f"connection error ({type(exc).__name__})"
            else:
                elapsed = time.perf_counter() - started
                if 200 <= response.status_code < 300:
                    try:
                        data = response.json()
                    except ValueError:
                        raise TDMError("API response is not valid JSON.") from None
                    if not isinstance(data, dict) or data.get("error"):
                        raise TDMError("API returned an error object.")
                    cost = (data.get("usage") or {}).get("cost") or 0.0
                    with self._lock:
                        self.api_calls += 1
                        self.total_cost += float(cost)
                    return data, elapsed
                if response.status_code not in RETRY_STATUS:
                    raise TDMError(f"HTTP {response.status_code} from {url}: {_detail(response)}")
                problem = f"HTTP {response.status_code} ({_detail(response)})"
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    wait = max(wait, float(retry_after))
            if attempt == self.max_retries:
                raise TDMError(f"Giving up after {self.max_retries + 1} attempts: {problem}.")
            log.warning("TDM request failed (%s); retrying in %.1f s.", problem, wait)
            time.sleep(wait)
        raise AssertionError("unreachable")


def _detail(response) -> str:
    """Short error text from the response body, never the request (which holds no key anyway)."""
    try:
        body = response.json()
        detail = body.get("detail") or body.get("error") or body
    except ValueError:
        detail = response.text
    return str(detail)[:200]


class BasalClient(DecisionClient):
    """basal on fabryka.ai. Cache keys match Basal.ipynb."""

    name = "basal"
    key_env = "FABRYKA_API_KEY"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, **kwargs) -> None:
        kwargs.setdefault("base_url", DEFAULT_BASE_URL)
        kwargs.setdefault("endpoint", "systemone")
        kwargs.setdefault("option_key_style", "index")
        kwargs.setdefault("extra_question_fields", {"option_keys": "hide"})
        super().__init__(api_key, model, **kwargs)


class JevClient(DecisionClient):
    """TypeSafe Jev through OpenRouter's Decisions endpoint (alpha).

    Option keys are slugs of the class names: Jev follows the key name, so
    ``option_1`` would hide the meaning of the option.
    """

    name = "jev"
    key_env = "OPENROUTER_API_KEY"

    def __init__(self, api_key: str | None = None, model: str = "typesafe/jev-1.13", **kwargs) -> None:
        kwargs.setdefault("base_url", "https://openrouter.ai/api/alpha")
        kwargs.setdefault("endpoint", "decisions")
        kwargs.setdefault("option_key_style", "slug")
        super().__init__(api_key, model, **kwargs)


TDM_CLIENTS = {"basal": BasalClient, "jev": JevClient}


def _parse_probabilities(response: dict, keys: Sequence[str]) -> np.ndarray:
    keys = list(keys)
    try:
        values = response["answers"]["decision"]["probabilities"]
        if set(values) != set(keys):
            raise ValueError
        probs = np.array([values[k] for k in keys], dtype=float)
    except (KeyError, TypeError, ValueError):
        raise TDMError("Response lacks a probability for every option.") from None
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1.0, atol=1e-4):
        raise TDMError("Response probabilities are not a valid distribution.")
    return probs / probs.sum()


class RowSerializer:
    """TabLLM text template: ``The <feature> is <value>.``; missing values are omitted."""

    def __init__(self, feature_labels: Mapping[str, str] | None = None, context: str = "",
                 template: str = "The {feature} is {value}.") -> None:
        self.feature_labels = dict(feature_labels or {})
        self.context = context.strip()
        self.template = template

    def __call__(self, row: Mapping) -> str:
        sentences = [
            self.template.format(feature=self.feature_labels.get(name, name), value=self.format_value(value))
            for name, value in row.items() if not _is_missing(value)
        ]
        return " ".join(([self.context] if self.context else []) + sentences)

    @staticmethod
    def format_value(value) -> str:
        if isinstance(value, (float, np.floating)):
            return str(int(value)) if float(value).is_integer() else f"{float(value):.6g}"
        return str(value).strip()


def _is_missing(value) -> bool:
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


class TDMProvider(Protocol):
    """Anything that returns zero-shot TDM probabilities for rows of a dataset."""

    name: str

    def scores(self, dataset: TabularDataset, split: str, positions: np.ndarray) -> TDMScores: ...


class DecisionTDM:
    """Scores dataset rows with a decision client: one zero-shot request per row, in parallel."""

    def __init__(self, client: DecisionClient, max_workers: int = 8,
                 template: str = "The {feature} is {value}.", name: str | None = None) -> None:
        self.client = client
        self.name = name or f"{client.name}:{client.model}"
        self.max_workers = max_workers
        self.template = template

    def scores(self, dataset: TabularDataset, split: str, positions: np.ndarray) -> TDMScores:
        positions = np.asarray(positions, dtype=int)
        texts = dataset.texts(split, positions)
        if texts is None:
            serializer = RowSerializer(dataset.feature_labels, dataset.context, self.template)
            X, _ = dataset.split(split)
            texts = [serializer(row) for row in X.iloc[positions].to_dict(orient="records")]
        return self.score_texts(texts, dataset.task_instructions, dataset.class_names,
                                label=f"{dataset.name}/{split}")

    def score_texts(self, texts: Sequence[str], instructions: str, class_names: Sequence[str],
                    label: str = "") -> TDMScores:
        def one(text: str) -> TDMResult:
            return self.client.decide(text, instructions, class_names)

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            results = list(pool.map(one, texts))
        hits = sum(r.cache_hit for r in results)
        log.info("TDM %s: %d rows (%d cached) in %.1f s.", label, len(results), hits,
                 time.perf_counter() - started)
        k = len(class_names)
        return TDMScores(
            probabilities=np.stack([r.probabilities for r in results]) if results else np.empty((0, k)),
            latency_s=np.array([r.latency_s for r in results], dtype=float),
            cache_hit=np.array([r.cache_hit for r in results], dtype=bool),
        )


BasalTDM = DecisionTDM  # backwards-compatible name


class PrecomputedTDM:
    """TDM probabilities computed elsewhere (or simulated in tests).

    ``probabilities[dataset_name]["train" | "test"]`` is an (n_rows, K) array
    aligned with the dataset's split.
    """

    def __init__(self, probabilities: Mapping[str, Mapping[str, np.ndarray]], name: str = "basal",
                 latency_s: float = 0.0) -> None:
        self.probabilities = probabilities
        self.name = name
        self.latency = latency_s

    def scores(self, dataset: TabularDataset, split: str, positions: np.ndarray) -> TDMScores:
        p = np.asarray(self.probabilities[dataset.name][split], dtype=float)[positions]
        n = len(p)
        return TDMScores(p, np.full(n, self.latency), np.ones(n, dtype=bool))
