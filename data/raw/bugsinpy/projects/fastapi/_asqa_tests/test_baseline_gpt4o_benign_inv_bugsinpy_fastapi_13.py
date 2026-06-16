import pytest
from fastapi import FastAPI, APIRouter
from fastapi.testclient import TestClient


def test_router_responses_merge():
    app = FastAPI()

    router1 = APIRouter(responses={404: {"description": "Not Found"}})

    @router1.get("/item")
    def read_item():
        return {"item": "value"}

    router2 = APIRouter()

    @router2.get("/user", responses={403: {"description": "Forbidden"}})
    def read_user():
        return {"user": "value"}

    # Add router2 to router1 with prefix and responses
    router1.include_router(router2, prefix="/prefix", responses={401: {"description": "Unauthorized"}})

    app.include_router(router1)

    client = TestClient(app)

    # Check that the combined responses include all keys
    route = None
    for r in app.router.routes:
        if r.path == "/prefix/user":
            route = r
            break

    assert route is not None
    # The responses should include 401 (from include_router), 403 (from route2), and 404 (from router1)
    expected_keys = {401, 403, 404}
    actual_keys = set(route.responses.keys())
    assert expected_keys.issubset(actual_keys), f"Expected keys {expected_keys} in responses, got {actual_keys}"

    # Also test the endpoint works
    response = client.get("/prefix/user")
    assert response.status_code == 200
    assert response.json() == {"user": "value"}

    response = client.get("/item")
    assert response.status_code == 200
    assert response.json() == {"item": "value"}


if __name__ == "__main__":
    pytest.main([__file__])