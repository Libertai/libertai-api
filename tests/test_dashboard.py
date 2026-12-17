"""Guardrails for the shipped Grafana dashboard (grafana/libertai-api-dashboard.json).

The dashboard uses the dashboard.grafana.app/v2 schema. prometheus-client renders
histogram bucket bounds as floats (le="60.0"), and Prometheus label matchers compare
strings exactly, so an le selector that disagrees with the rendering (le="60") matches
no series and the affected panel silently renders "No data" or its fallback 0. This
renders the real exposition and checks every le selector in the dashboard against it.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

from src import metrics

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "grafana" / "libertai-api-dashboard.json"
LE_SELECTOR = re.compile(r'le="([^"]+)"')


def _dashboard() -> dict:
    return json.loads(DASHBOARD_PATH.read_text())


def _dashboard_expressions() -> list[str]:
    """Every panel target expression in the v2 dashboard schema."""
    dashboard = _dashboard()
    return [
        query["spec"]["query"]["spec"]["expr"]
        for element in dashboard["spec"]["elements"].values()
        if element.get("kind") == "Panel"
        for query in element["spec"]["data"]["spec"]["queries"]
        if "expr" in query["spec"]["query"]["spec"]
    ]


def _rendered_le_values() -> set[str]:
    """The le label values the real exposition renders, across all histograms.

    Each histogram needs one child series for its buckets to render; the child
    label values themselves are arbitrary.
    """
    metrics.http_request_duration_seconds.labels("chat_completions", "POST").observe(0.5)
    metrics.upstream_request_duration_seconds.labels("qwen3.8-27b", "paid").observe(0.5)
    metrics.gate_wait_seconds.labels("qwen3.8-27b").observe(0.5)
    metrics.model_request_duration_seconds.labels("qwen3.8-27b", "paid").observe(0.5)
    return set(LE_SELECTOR.findall(metrics._render_metrics().decode()))


def test_dashboard_le_selectors_match_rendered_buckets() -> None:
    expressions = _dashboard_expressions()
    assert not any("le=~" in expr for expr in expressions), (
        "regex le selectors bypass this test's exact-match validation; keep exact le selectors"
    )
    selectors = {value for expr in expressions for value in LE_SELECTOR.findall(expr)}
    assert selectors, "expected the dashboard to contain le selectors"
    rendered = _rendered_le_values()
    assert selectors <= rendered, (
        f"le selectors that match no rendered bucket: {sorted(selectors - rendered)}; rendered: {sorted(rendered)}"
    )


def _walk_json(value: object) -> Iterator[object]:
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def test_dashboard_contains_no_saved_series_hide_state() -> None:
    """Reject interactive-editor hideSeriesFrom residue without banning panel-level hideFrom defaults."""
    nodes = list(_walk_json(_dashboard()))
    assert not any(isinstance(node, dict) and "__systemRef" in node for node in nodes)
    assert not any(node == "hideSeriesFrom" for node in nodes)
    assert not any(isinstance(node, dict) and node.get("id") == "custom.hideFrom" for node in nodes)


def test_dashboard_time_range_is_relative() -> None:
    time_settings = _dashboard()["spec"]["timeSettings"]
    assert time_settings["from"].startswith("now")
    assert time_settings["to"].startswith("now")


def test_dashboard_keeps_scrape_fallbacks_and_scraper_job_variable() -> None:
    dashboard = _dashboard()
    variables = {variable["spec"]["name"]: variable for variable in dashboard["spec"]["variables"]}
    assert variables["scraper_job"]["kind"] == "ConstantVariable"
    assert variables["scraper_job"]["spec"]["query"] == "prometheus"

    expressions = _dashboard_expressions()
    assert 'count(up{job="${job}"} == 1) or vector(0)' in expressions
    assert any(
        "prometheus_remote_storage_samples_failed_total" in expr and 'job="${scraper_job}"' in expr
        for expr in expressions
    )


def test_dashboard_business_metrics_honor_model_and_payment_filters() -> None:
    dashboard = _dashboard()
    variables = {variable["spec"]["name"]: variable for variable in dashboard["spec"]["variables"]}
    assert variables["model"]["kind"] == "QueryVariable"
    assert variables["payment"]["kind"] == "QueryVariable"
    assert variables["model"]["spec"]["includeAll"] is True
    assert variables["payment"]["spec"]["includeAll"] is True
    assert variables["payment"]["spec"]["allValue"] == ".*"
    for name in ("model", "payment"):
        assert "label_values(libertai_model_responses_total" in variables[name]["spec"]["definition"]

    expressions = _dashboard_expressions()
    model_only_metrics = (
        "libertai_gate_rejections_total",
        "libertai_gate_wait_seconds_bucket",
    )
    model_and_payment_metrics = (
        "libertai_requests_total{",
        "libertai_upstream_failures_total",
        "libertai_upstream_request_duration_seconds_bucket",
        "libertai_model_responses_total",
        "libertai_model_request_duration_seconds_bucket",
    )
    for expr in expressions:
        if any(metric in expr for metric in model_only_metrics):
            assert 'model=~"${model}"' in expr, expr
        if any(metric in expr for metric in model_and_payment_metrics):
            assert 'model=~"${model}"' in expr, expr
            assert 'tier=~"${payment}"' in expr, expr

    usage_report = [expr for expr in expressions if "increase(libertai_requests_total{" in expr]
    assert usage_report, "expected a usage report panel"
