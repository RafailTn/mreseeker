#!/usr/bin/env python3
"""Thin, cached client for the DIANA-TarBase v9.0 REST API.

The public host ``https://dianalab.e-ce.uth.gr/tarbasev9/`` is not reachable from
every network; the paper's own alternate address ``http://62.217.122.56`` is, and
serves the identical API. Override with ``TARBASE_BASE``.

Every response is cached on disk under ``--cache`` as one JSON file per
(endpoint, payload) pair, so a crawl resumes and a re-run costs no requests.

Endpoints used (verified 2026-12-07):

  GET  api/get_mirna_name/<prefix>        -> ["kshv-miR-K12-1-3p", ...]  (capped at 20)
  POST api/get_interactions/              -> 20 gene-level pairs per page (``offset``)
  GET  api/get_interaction_setup/<ids>    -> per-experiment rows (method, cell line, PMID)
  POST api/get_interaction_site/          -> MRE coordinates for one experiment setup

**Trap.** The ``species`` and ``experimentalMethod`` fields of the POST payload are
accepted and then ignored by the backend: filtering on ``["CLASH"]``, ``["PAR-CLIP"]``
and ``["Chimeric fragments"]`` all return byte-identical results. All method and
species filtering must happen client-side, on the ``get_interaction_setup`` output.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = os.environ.get("TARBASE_BASE", "http://62.217.122.56").rstrip("/")

# The filter payload the web app posts; species/experimentalMethod are no-ops server-side
# but are sent anyway so the request matches what the browser sends.
BASE_QUERY = {
    "genes": "",
    "mirnas": "",
    "experimentalType": "-",
    "experimentalMethod": [],
    "experimentalThroughput": None,
    "species": [],
    "cellType": [],
    "cellLine": [],
    "tissue": [],
    "predictionScore": 0,
    "offset": 0,
    "sortBy": -1,
    "sortOrder": -1,
}

PAGE = 20  # the API's fixed page size for get_interactions


class Tarbase:
    def __init__(self, cache: str | Path, delay: float = 0.25, max_requests: int = 0,
                 timeout: int = 60, retries: int = 4):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.delay, self.timeout, self.retries = delay, timeout, retries
        self.max_requests = max_requests
        self.n_requests = 0
        self.n_hits = 0

    # ---------------------------------------------------------------- caching
    def _path(self, endpoint: str, payload) -> Path:
        key = endpoint + "\0" + json.dumps(payload, sort_keys=True)
        h = hashlib.sha1(key.encode()).hexdigest()
        d = self.cache / h[:2]
        d.mkdir(exist_ok=True)
        return d / f"{h}.json"

    def _fetch(self, endpoint: str, payload=None):
        """GET (payload is None) or POST, with an on-disk cache and retries."""
        p = self._path(endpoint, payload)
        if p.exists():
            self.n_hits += 1
            return json.loads(p.read_text())
        if self.max_requests and self.n_requests >= self.max_requests:
            raise RuntimeError(f"--max-requests {self.max_requests} reached")

        url = f"{BASE}/{endpoint.lstrip('/')}"
        data, headers = None, {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"

        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read().decode() or "null")
                break
            except Exception as e:                      # noqa: BLE001 - retry anything
                last = e
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"{url} failed after {self.retries} tries: {last}")

        self.n_requests += 1
        p.write_text(json.dumps(out))
        time.sleep(self.delay)
        return out

    # ---------------------------------------------------------------- queries
    def mirna_names(self, prefix: str) -> list[str]:
        """Autocomplete. Capped at 20 results, so callers must expand prefixes."""
        return self._fetch("api/get_mirna_name/" + urllib.parse.quote(prefix)) or []

    def interactions(self, mirna: str) -> list[dict]:
        """Every gene-level pair for one miRNA, paged until the API runs out."""
        out, offset = [], 0
        while True:
            q = dict(BASE_QUERY, mirnas=mirna, offset=offset)
            page = self._fetch("api/get_interactions/", q) or []
            out.extend(page)
            if len(page) < PAGE:
                return out
            offset += PAGE

    def setups(self, interaction_ids: str) -> list[dict]:
        return self._fetch("api/get_interaction_setup/" + urllib.parse.quote(interaction_ids)) or []

    def sites(self, interaction_ids: str, setup: dict) -> list[dict]:
        q = {
            "article_id": setup["article_id"],
            "interaction_ids": interaction_ids,
            "cell_line": setup["cell_line"],
            "tissue": setup["tissue"],
            "treatment": setup["treatment"],
            "method": setup["method"],
            "method_type": setup["method_type"],
        }
        return self._fetch("api/get_interaction_site/", q) or []
