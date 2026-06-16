import pytest
from fastapi import FastAPI, APIRouter


def test_include_router_responses_accumulation_bug():
    """Test that responses don't accumulate across routes when including a router."""
    
    # Create a router with multiple routes that have different responses
    router = APIRouter()
    
    @router.get("/route1", responses={404: {"description": "Route1 not found"}})
    def route1():
        return {"message": "route1"}
    
    @router.get("/route2", responses={500: {"description": "Route2 server error"}})
    def route2():
        return {"message": "route2"}
    
    @router.get("/route3", responses={403: {"description": "Route3 forbidden"}})
    def route3():
        return {"message": "route3"}
    
    # Create main app and include the router with additional responses
    app = FastAPI()
    app.include_router(
        router, 
        prefix="/api",
        responses={400: {"description": "Bad request from include"}}
    )
    
    # Get the routes from the app
    api_routes = [route for route in app.routes if hasattr(route, 'responses')]
    
    # Check that each route has only its own responses plus the include responses
    # Route1 should have: 400 (from include) + 404 (its own)
    route1_responses = next(r for r in api_routes if r.path == "/api/route1").responses
    expected_route1 = {400: {"description": "Bad request from include"}, 404: {"description": "Route1 not found"}}
    assert route1_responses == expected_route1, f"Route1 responses: {route1_responses}, expected: {expected_route1}"
    
    # Route2 should have: 400 (from include) + 500 (its own) 
    # BUT NOT 404 from route1 - this is the bug we're testing for
    route2_responses = next(r for r in api_routes if r.path == "/api/route2").responses
    expected_route2 = {400: {"description": "Bad request from include"}, 500: {"description": "Route2 server error"}}
    assert route2_responses == expected_route2, f"Route2 responses: {route2_responses}, expected: {expected_route2}"
    
    # Route3 should have: 400 (from include) + 403 (its own)
    # BUT NOT 404 from route1 or 500 from route2 - this is the bug we're testing for
    route3_responses = next(r for r in api_routes if r.path == "/api/route3").responses
    expected_route3 = {400: {"description": "Bad request from include"}, 403: {"description": "Route3 forbidden"}}
    assert route3_responses == expected_route3, f"Route3 responses: {route3_responses}, expected: {expected_route3}"


def test_include_router_responses_overwrite_bug():
    """Test that responses from later routes don't overwrite responses from earlier routes."""
    
    router = APIRouter()
    
    @router.get("/first", responses={404: {"description": "First route not found"}})
    def first_route():
        return {"message": "first"}
    
    @router.get("/second", responses={404: {"description": "Second route not found"}})
    def second_route():
        return {"message": "second"}
    
    app = FastAPI()
    app.include_router(router, prefix="/test")
    
    api_routes = [route for route in app.routes if hasattr(route, 'responses')]
    
    # First route should keep its own 404 response
    first_responses = next(r for r in api_routes if r.path == "/test/first").responses
    assert first_responses[404]["description"] == "First route not found"
    
    # Second route should keep its own 404 response, not inherit from first
    second_responses = next(r for r in api_routes if r.path == "/test/second").responses
    assert second_responses[404]["description"] == "Second route not found"