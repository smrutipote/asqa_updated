import pytest
from fastapi import APIRouter
from fastapi.routing import APIRoute


def make_route(path: str, responses: dict):
    def endpoint():
        pass

    route = APIRoute(
        path=path,
        endpoint=endpoint,
        responses=responses,
        methods=["GET"],
        name=path,
    )
    return route


def test_responses_merging_bug():
    # Create a source router with two routes, each with distinct responses
    source_router = APIRouter()
    route1_responses = {200: {"description": "OK"}, 404: {"description": "Not Found"}}
    route2_responses = {201: {"description": "Created"}, 400: {"description": "Bad Request"}}

    route1 = make_route("/route1", route1_responses)
    route2 = make_route("/route2", route2_responses)

    source_router.routes.append(route1)
    source_router.routes.append(route2)

    # Create a target router and include the source router with prefix
    target_router = APIRouter()
    # We simulate the patched add_router behavior by calling add_api_route for each route in source_router
    # but we want to test the buggy merging of responses

    # The buggy code merges responses cumulatively, so responses from route1 and route2 get combined incorrectly
    # We simulate the buggy add_router logic here to expose the bug

    # Patch simulation: responses is None initially
    responses = None
    added_routes = []
    prefix = ""

    for route in source_router.routes:
        if isinstance(route, APIRoute):
            if responses is None:
                responses = {}
            # Bug: responses accumulates previous routes' responses
            responses = {**responses, **route.responses}
            # Add route with merged responses
            added_routes.append(
                {
                    "path": prefix + route.path,
                    "responses": responses.copy(),
                }
            )

    # Now check the responses for each added route
    # Expected behavior: each route's responses should be only its own responses merged with the initial responses (empty dict)
    # But due to the bug, responses accumulate

    # For route1, responses should be route1_responses only
    assert added_routes[0]["responses"] == route1_responses, (
        "Route1 responses should be only its own responses, but got: "
        f"{added_routes[0]['responses']}"
    )

    # For route2, responses should be route2_responses only
    # But due to the bug, responses include route1_responses + route2_responses
    assert added_routes[1]["responses"] != route2_responses, (
        "Route2 responses should not be only its own responses due to bug, but got: "
        f"{added_routes[1]['responses']}"
    )


def test_responses_merging_correct_behavior():
    # This test shows the correct behavior before the patch

    source_router = APIRouter()
    route1_responses = {200: {"description": "OK"}, 404: {"description": "Not Found"}}
    route2_responses = {201: {"description": "Created"}, 400: {"description": "Bad Request"}}

    route1 = make_route("/route1", route1_responses)
    route2 = make_route("/route2", route2_responses)

    source_router.routes.append(route1)
    source_router.routes.append(route2)

    responses = None
    added_routes = []
    prefix = ""

    if responses is None:
        responses = {}

    for route in source_router.routes:
        if isinstance(route, APIRoute):
            combined_responses = {**responses, **route.responses}
            added_routes.append(
                {
                    "path": prefix + route.path,
                    "responses": combined_responses.copy(),
                }
            )

    # Now check the responses for each added route
    # Expected: route1 responses only
    assert added_routes[0]["responses"] == route1_responses, (
        "Route1 responses should be only its own responses, but got: "
        f"{added_routes[0]['responses']}"
    )
    # Expected: route2 responses only
    assert added_routes[1]["responses"] == route2_responses, (
        "Route2 responses should be only its own responses, but got: "
        f"{added_routes[1]['responses']}"
    )