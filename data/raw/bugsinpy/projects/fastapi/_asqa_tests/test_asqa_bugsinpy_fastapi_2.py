import pytest
from fastapi import FastAPI, Depends, WebSocket
from fastapi.routing import APIRouter
from fastapi.testclient import TestClient
from unittest.mock import Mock


def test_websocket_route_dependency_overrides_provider():
    """Test that websocket routes properly use dependency_overrides_provider"""
    
    # Create a dependency that will be overridden
    def original_dependency():
        return "original"
    
    def override_dependency():
        return "overridden"
    
    # Create router with dependency overrides
    router = APIRouter()
    
    # Mock the dependency_overrides_provider
    mock_provider = Mock()
    mock_provider.dependency_overrides = {original_dependency: override_dependency}
    router.dependency_overrides_provider = mock_provider
    
    # Add websocket route that uses the dependency
    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket, dep: str = Depends(original_dependency)):
        await websocket.accept()
        await websocket.send_text(f"dependency_value: {dep}")
        await websocket.close()
    
    # Create app and include router
    app = FastAPI()
    app.include_router(router)
    
    # Test that the websocket route was created with dependency_overrides_provider
    websocket_routes = [route for route in app.routes if hasattr(route, 'endpoint') and route.path == "/ws"]
    assert len(websocket_routes) == 1
    
    websocket_route = websocket_routes[0]
    
    # This should fail if dependency_overrides_provider is not properly passed
    # The route should have the dependency_overrides_provider attribute
    assert hasattr(websocket_route, 'dependency_overrides_provider')
    assert websocket_route.dependency_overrides_provider == mock_provider


def test_websocket_route_without_dependency_overrides_provider():
    """Test websocket route creation when dependency_overrides_provider is None"""
    
    router = APIRouter()
    # Explicitly set to None to test the case where it's not provided
    router.dependency_overrides_provider = None
    
    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()
    
    app = FastAPI()
    app.include_router(router)
    
    websocket_routes = [route for route in app.routes if hasattr(route, 'endpoint') and route.path == "/ws"]
    assert len(websocket_routes) == 1
    
    websocket_route = websocket_routes[0]
    
    # Should still have the attribute, even if None
    assert hasattr(websocket_route, 'dependency_overrides_provider')
    assert websocket_route.dependency_overrides_provider is None


def test_websocket_route_dependency_override_inheritance():
    """Test that websocket routes inherit dependency overrides from router"""
    
    def get_value():
        return "router_original"
    
    def override_value():
        return "router_override"
    
    # Create router with dependency overrides
    router = APIRouter()
    router.dependency_overrides[get_value] = override_value
    
    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket, value: str = Depends(get_value)):
        await websocket.accept()
        await websocket.send_text(value)
        await websocket.close()
    
    app = FastAPI()
    app.include_router(router)
    
    # The websocket route should inherit the router's dependency overrides
    websocket_routes = [route for route in app.routes if hasattr(route, 'endpoint') and route.path == "/ws"]
    websocket_route = websocket_routes[0]
    
    # This will fail if dependency_overrides_provider is not properly set
    # because the route won't know about the router's dependency overrides
    assert websocket_route.dependency_overrides_provider is router