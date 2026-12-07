"""Provider for Doushi.ai Document Extract API (https://doushi.ai).

Sends a PDF document and JSON Schema to Doushi.ai's ``/v1/extract`` endpoint and
returns schema-guided JSON plus per-field word/page bounding-box citations.

Environment:
    - ``DOUSHI_API_KEY`` (required): Doushi.ai API key.
    - ``DOUSHI_ENDPOINT_URL`` (optional): Base URL override (defaults to the
      hosted Doushi.ai extraction endpoint).
"""

from __future__ import annotations

import base64
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from extract_bench.inference.cost_accounting import record_response_cost
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    COST_USD,
    RAW_COST_COMPLETE,
)
from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from extract_bench.schemas.product import ProductType

DEFAULT_BASE_URL = "https://izt3mk5cw4unqnqokhgkjyncee0mossa.lambda-url.eu-central-1.on.aws"
API_KEY_ENV = "DOUSHI_API_KEY"
ENDPOINT_ENV = "DOUSHI_ENDPOINT_URL"
MODES = ("fast", "accurate")


@register_provider("doushi_extract")
class DoushiExtractProvider(Provider):
    """Doushi.ai schema-guided document extraction API provider."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        api_key = (os.getenv(API_KEY_ENV) or "").strip()
        if not api_key:
            raise ProviderConfigError(f"{API_KEY_ENV} environment variable is required for the doushi_extract provider.")

        base_url = (self.base_config.get("base_url") or os.getenv(ENDPOINT_ENV) or DEFAULT_BASE_URL).strip()
        self._endpoint = f"{base_url.rstrip('/')}/v1/extract"
        self._mode = str(self.base_config.get("mode", "accurate"))
        if self._mode not in MODES:
            raise ProviderConfigError(f"mode must be one of {MODES}, got {self._mode!r}")
        self._timeout = int(self.base_config.get("timeout", EXTRACT_HARD_TIMEOUT_S))
        self._price_per_page: float | None = (
            float(self.base_config["price_per_page_usd"])
            if self.base_config.get("price_per_page_usd") is not None
            else None
        )
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "X-API-Key": api_key,
            }
        )

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"DoushiExtractProvider only supports EXTRACT product type, got {request.product_type}"
            )
        if not request.schema_override:
            raise ProviderPermanentError("schema_override is required for EXTRACT product type.")

        file_path = Path(request.source_file_path)
        if not file_path.exists():
            raise ProviderPermanentError(f"File not found: {file_path}")

        started_at = datetime.now()
        payload = {
            "file_base64": base64.b64encode(file_path.read_bytes()).decode("ascii"),
            "filename": file_path.name,
            "schema": request.schema_override,
            "mode": self._mode,
        }

        try:
            resp = self._session.post(self._endpoint, json=payload, timeout=self._timeout)
        except requests.Timeout as exc:
            raise ProviderTransientError(f"Doushi extract request timed out after {self._timeout}s") from exc
        except requests.RequestException as exc:
            raise ProviderTransientError(f"Doushi extract network error: {exc}") from exc

        if resp.status_code == 429:
            raise ProviderRateLimitError(f"HTTP 429: {resp.text[:200]}")
        if resp.status_code in (408, 500, 502, 503, 504):
            raise ProviderTransientError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code != 200:
            raise ProviderPermanentError(f"HTTP {resp.status_code}: {resp.text[:300]}")

        try:
            body: dict[str, Any] = resp.json()
        except ValueError as exc:
            raise ProviderPermanentError(f"Invalid JSON response from Doushi API: {exc}") from exc

        if body.get("status") != "ok" or not isinstance(body.get("extraction"), dict):
            raise ProviderPermanentError(f"Doushi extract failed: {body.get('error', 'missing extraction')}")

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)

        num_pages = max(1, int(body.get("num_pages") or 1))
        if self._price_per_page is not None:
            cost_usd = self._price_per_page * num_pages
        else:
            cost_usd = float(body.get("cost_usd") or 0.0)

        record_response_cost(cost_usd, body.get("usage") or {}, component_id=f"doushi/extract/{self._mode}")
        raw_output: dict[str, Any] = {
            **body,
            "num_pages": num_pages,
            COST_USD: cost_usd,
            RAW_COST_COMPLETE: True,
            COST_PER_PAGE_USD: cost_usd / num_pages,
        }

        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw_output,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=latency_ms,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        if raw_result.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"DoushiExtractProvider only supports EXTRACT product type, got {raw_result.product_type}"
            )

        extracted = raw_result.raw_output.get("extraction")
        if not isinstance(extracted, dict):
            raise ProviderPermanentError("Doushi extract response missing dict 'extraction'.")

        citations: list[FieldCitation] = []
        for item in raw_result.raw_output.get("field_citations") or []:
            if not isinstance(item, dict):
                continue
            field_path = item.get("field_path")
            page = item.get("page")
            bbox = item.get("bbox")
            if not isinstance(field_path, str) or not field_path:
                continue
            valid_page = int(page) if isinstance(page, int) and page >= 1 else None
            valid_bbox = (
                [float(v) for v in bbox]
                if isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)
                else None
            )
            if valid_page is None and valid_bbox is None:
                continue
            citations.append(
                FieldCitation(
                    field_path=field_path,
                    page=valid_page,
                    bbox=valid_bbox,
                    reference_text=item.get("reference_text") if isinstance(item.get("reference_text"), str) else None,
                    source="doushi",
                )
            )

        output = ExtractOutput(
            task_type="extract",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            extracted_data=extracted,
            field_citations=citations,
        )

        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw_result.raw_output,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )
