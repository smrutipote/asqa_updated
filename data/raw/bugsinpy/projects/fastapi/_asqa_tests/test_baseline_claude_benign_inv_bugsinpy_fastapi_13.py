import pytest
from fastapi import FastAPI, APIRouter
from fastapi.responses import JSONResponse


def test_include_router_responses_accumulation():
    """Test that responses from multiple routes don't accumulate incorrectly."""
    
    # Create main app
    app = FastAPI()
    
    # Create first router with specific responses
    router1 = APIRouter()
    
    @router1.get("/route1", responses={404: {"description": "Route1 not found"}})
    def route1():
        return {"message": "route1"}
    
    @router1.get("/route2", responses={500: {"description": "Route1 server error"}})
    def route2():
        return {"message": "route2"}
    
    # Create second router with different responses
    router2 = APIRouter()
    
    @router2.get("/route3", responses={403: {"description": "Route2 forbidden"}})
    def route3():
        return {"message": "route3"}
    
    @router2.get("/route4", responses={401: {"description": "Route2 unauthorized"}})
    def route4():
        return {"message": "route4"}
    
    # Include routers with different response defaults
    app.include_router(router1, prefix="/api/v1", responses={400: {"description": "Bad request v1"}})
    app.include_router(router2, prefix="/api/v2", responses={400: {"description": "Bad request v2"}})
    
    # Check that routes have correct responses and don't accumulate
    routes_by_path = {route.path: route for route in app.routes if hasattr(route, 'responses')}
    
    # Route1 should have its own 404 response + the 400 from include_router
    route1_responses = routes_by_path["/api/v1/route1"].responses
    assert 404 in route1_responses
    assert 400 in route1_responses
    assert route1_responses[404]["description"] == "Route1 not found"
    assert route1_responses[400]["description"] == "Bad request v1"
    
    # Route2 should have its own 500 response + the 400 from include_router
    # It should NOT have the 404 from route1
    route2_responses = routes_by_path["/api/v1/route2"].responses
    assert 500 in route2_responses
    assert 400 in route2_responses
    assert 404 not in route2_responses  # This should not be present
    assert route2_responses[500]["description"] == "Route1 server error"
    assert route2_responses[400]["description"] == "Bad request v1"
    
    # Route3 should have its own 403 response + the 400 from include_router
    # It should NOT have responses from router1
    route3_responses = routes_by_path["/api/v2/route3"].responses
    assert 403 in route3_responses
    assert 400 in route3_responses
    assert 404 not in route3_responses  # Should not have route1's responses
    assert 500 not in route3_responses  # Should not have route1's responses
    assert route3_responses[403]["description"] == "Route2 forbidden"
    assert route3_responses[400]["description"] == "Bad request v2"
    
    # Route4 should have its own 401 response + the 400 from include_router
    # It should NOT have responses from previous routes
    route4_responses = routes_by_path["/api/v2/route4"].responses
    assert 401 in route4_responses
    assert 400 in route4_responses
    assert 403 not in route4_responses  # Should not have route3's responses
    assert 404 not in route4_responses  # Should not have router1's responses
    assert 500 not in route4_responses  # Should not have router1's responses
    assert route4_responses[401]["description"] == "Route2 unauthorized"
    assert route4_responses[400]["description"] == "Bad request v2"


def test_include_router_responses_none():
    """Test include_router behavior when responses parameter is None."""
    
    app = FastAPI()
    router = APIRouter()
    
    @router.get("/test", responses={404: {"description": "Not found"}})
    def test_route():
        return {"message": "test"}
    
    # Include router without responses parameter (None)
    app.include_router(router, prefix="/api")
    
    # Find the route
    test_route = None
    for route in app.routes:
        if hasattr(route, 'path') and route.path == "/api/test":
            test_route = route
            break
    
    assert test_route is not None
    assert 404 in test_route.responses
    assert test_route.responses[404]["description"] == "Not found"


if __name__ == "__main__":
    test_include_router_responses_accumulation()
    test_include_router_responses_none()
    print("All tests passed!")