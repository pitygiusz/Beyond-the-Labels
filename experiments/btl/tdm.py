"""Typed decision models (basal on fabryka.ai, Jev on OpenRouter), zero-shot only.

The cache file names match Basal.ipynb, so the notebook and the pipeline share cached answers.
"""
import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

CACHE_SCHEMA = 1
RETRY_STATUS = {429, 500, 502, 503, 504}

# basal and Jev take the same request (model, state, questions) and return
# answers.<question>.probabilities. These are the differences.
TDM_SETTINGS = {
    "basal": {"model": "basal-2.0-max", "base_url": "https://fabryka.ai/v1", "endpoint": "systemone",
              "key_env": "FABRYKA_API_KEY", "option_key_style": "index",
              "extra_question_fields": {"option_keys": "hide"}},
    # Jev pays attention to the option key names, so it gets slugs of the class names.
    "jev": {"model": "typesafe/jev-1.13", "base_url": "https://openrouter.ai/api/alpha", "endpoint": "decisions",
            "key_env": "OPENROUTER_API_KEY", "option_key_style": "slug", "extra_question_fields": {}},
}


class TDMError(RuntimeError):
    pass


def load_api_key(env_path=None, name="FABRYKA_API_KEY"):
    """Read the key from the environment, or else from the .env file."""
    key = os.getenv(name)
    if not key and env_path is not None and Path(env_path).is_file():
        from dotenv import dotenv_values
        key = dotenv_values(env_path).get(name)
    return (key or "").strip()


def option_keys(options, style):
    """Names of the answer options: option_1..K, or short slugs of the option text.

    For example "heart disease" -> "heart_disease". If the slugs are empty or not unique,
    option_1..K is used instead.
    """
    if style == "slug":
        keys = []
        for option in options:
            keys.append(re.sub(r"[^a-z0-9]+", "_", str(option).lower()).strip("_"))
        if all(keys) and len(set(keys)) == len(keys):
            return keys
    return [f"option_{i + 1}" for i in range(len(options))]


class DecisionClient:
    """Sends decision requests to basal or Jev ("name"), with a file cache and retries."""

    def __init__(self, name, api_key=None, model=None, cache_dir=None, timeout=(10, 120), max_retries=5,
                 backoff_s=1.0, offline=False):
        settings = TDM_SETTINGS[name]
        self.name = name
        self.api_key = (api_key or "").strip()
        self.model = model or settings["model"]
        self.base_url = settings["base_url"]
        self.endpoint = settings["endpoint"]
        self.key_env = settings["key_env"]
        self.option_key_style = settings["option_key_style"]
        self.extra_question_fields = settings["extra_question_fields"]
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.offline = offline
        self.total_cost = 0.0
        self.api_calls = 0
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.api_key and not offline:
            raise TDMError(f"{self.key_env} is not set; use offline=True to read only the cache.")

    def build_payload(self, state, instructions, options):
        """The request: the row as text (state), the question and the possible answers."""
        keys = option_keys(options, self.option_key_style)
        criteria = {}
        for key, option in zip(keys, options):
            criteria[key] = str(option)
        question = {"type": "choice", "instructions": instructions, "criteria": criteria}
        question.update(self.extra_question_fields)
        return {"model": self.model, "state": state, "questions": {"decision": question}}

    def check(self):
        """Send one request without retries; raises TDMError if the service does not answer."""
        payload = self.build_payload("Availability check.", "Is this a test request?", ["no", "yes"])
        response, _ = self._post(payload, retries=0)
        parse_probabilities(response, list(payload["questions"]["decision"]["criteria"]))

    def decide(self, state, instructions, options):
        """Returns the probabilities, the latency in seconds and whether the answer came from the cache."""
        payload = self.build_payload(state, instructions, options)
        keys = list(payload["questions"]["decision"]["criteria"])
        # The cache file name is a hash of the request, so the same request is never paid for twice.
        spec = {"schema": CACHE_SCHEMA, "base_url": self.base_url, "payload": payload}
        cache_path = None
        if self.cache_dir is not None:
            digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            cache_path = self.cache_dir / f"{digest}.json"

        if cache_path is not None and cache_path.is_file():
            entry = json.loads(cache_path.read_text(encoding="utf-8"))
            response = entry["response"]
            latency = entry.get("client_latency_s")
            if latency is None:  # entries written by the notebook
                latency = response.get("usage", {}).get("latency_ms", float("nan")) / 1000
            return parse_probabilities(response, keys), float(latency), True

        if self.offline:
            raise TDMError("Offline mode and the request is not in the cache.")
        response, elapsed = self._post(payload, self.max_retries)
        probabilities = parse_probabilities(response, keys)
        if cache_path is not None:
            entry = {"request": spec, "response": response, "client_latency_s": elapsed}
            cache_path.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        return probabilities, elapsed, False

    def _post(self, payload, retries):
        """Send the request. Busy or failing servers are retried, each time waiting twice as long."""
        url = f"{self.base_url}/{self.endpoint}"
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        for attempt in range(retries + 1):
            started = time.perf_counter()
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
            except requests.exceptions.RequestException as error:
                response = None
                problem = f"connection error ({type(error).__name__})"
            elapsed = time.perf_counter() - started

            if response is not None and response.ok:
                data = response.json()
                if data.get("error"):
                    raise TDMError(f"API returned an error: {data['error']}")
                self.api_calls += 1
                usage = data.get("usage") or {}
                self.total_cost += float(usage.get("cost") or 0.0)
                return data, elapsed

            if response is not None:
                if response.status_code not in RETRY_STATUS:
                    raise TDMError(f"HTTP {response.status_code} from {url}: {response.text[:200]}")
                problem = f"HTTP {response.status_code}"

            if attempt == retries:
                raise TDMError(f"Giving up after {retries + 1} attempts: {problem}.")
            wait = self.backoff_s * 2 ** attempt
            log.warning("TDM request failed (%s); retrying in %.1f s.", problem, wait)
            time.sleep(wait)


def parse_probabilities(response, keys):
    """Probabilities of the answers in the order of keys, scaled to sum to 1."""
    try:
        values = response["answers"]["decision"]["probabilities"]
        probs = np.array([values[k] for k in keys], dtype=float)
    except (KeyError, TypeError):
        raise TDMError("The response has no probability for some option.") from None
    return probs / probs.sum()


def serialize_row(row, feature_labels, context=""):
    """TabLLM text template "The <feature> is <value>."; missing values are left out."""
    sentences = []
    if context.strip():
        sentences.append(context.strip())
    for name, value in row.items():
        if is_missing(value):
            continue
        feature = feature_labels.get(name, name)
        sentences.append(f"The {feature} is {format_value(value)}.")
    return " ".join(sentences)


def format_value(value):
    """63.0 -> "63", 0.12345678 -> "0.123457", text is stripped."""
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.6g}"
    return str(value).strip()


def is_missing(value):
    if isinstance(value, str):
        return not value.strip()
    return bool(pd.isna(value))


class DecisionTDM:
    """Scores the rows of a dataset with a decision client: one zero-shot request per row, in parallel."""

    def __init__(self, client, max_workers=8, name=None):
        self.client = client
        self.name = name or f"{client.name}:{client.model}"
        self.max_workers = max_workers

    def scores(self, dataset, split, positions):
        """Probabilities (n, K) and latencies (n,) for these rows of the dataset."""
        positions = np.asarray(positions, dtype=int)
        texts = dataset.texts(split, positions)
        if texts is None:
            X, _ = dataset.split(split)
            texts = []
            for row in X.iloc[positions].to_dict(orient="records"):
                texts.append(serialize_row(row, dataset.feature_labels, dataset.context))
        return self.score_texts(texts, dataset.task_instructions, dataset.class_names,
                                label=f"{dataset.name}/{split}")

    def score_texts(self, texts, instructions, class_names, label=""):
        def ask(text):
            return self.client.decide(text, instructions, class_names)

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            results = list(pool.map(ask, texts))  # same order as texts

        probabilities = []
        latency = []
        cached = 0
        for p, seconds, cache_hit in results:
            probabilities.append(p)
            latency.append(seconds)
            cached += cache_hit
        log.info("TDM %s: %d rows (%d cached) in %.1f s.", label, len(results), cached,
                 time.perf_counter() - started)

        if not results:
            return np.empty((0, len(class_names))), np.empty(0)
        return np.stack(probabilities), np.array(latency, dtype=float)
