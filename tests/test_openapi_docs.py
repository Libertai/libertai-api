from fastapi import FastAPI

from src.proxy import DOCUMENTED_ENDPOINTS, router


def test_documented_endpoints_show_example_body_and_402():
    app = FastAPI()
    app.include_router(router)
    paths = app.openapi()["paths"]
    for path, (_, example) in DOCUMENTED_ENDPOINTS.items():
        operation = paths[f"/{path}"]["post"]
        body = operation["requestBody"]["content"]["application/json"]
        assert body["examples"]["default"]["value"] == example
        assert "PAYMENT-REQUIRED" in operation["responses"]["402"]["headers"]
    assert "402" in paths["/{full_path}"]["post"]["responses"]
