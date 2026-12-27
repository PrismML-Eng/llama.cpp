import os
import pytest
from openai import OpenAI
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

def test_responses_completed_assistant_message():
    global server
    server.jinja = True
    server.chat_template_file = "../../../models/templates/meta-llama-Llama-3.1-8B-Instruct.jinja"
    server.start()

    messages = [
        {"role": "user", "content": "What is the best book?"},
        {"role": "assistant", "content": "The best book is the one you finish."},
    ]
    response_input = [
        messages[0],
        {
            "type": "message",
            "role": "assistant",
            "id": "msg_previous",
            "status": "completed",
            "content": [{"type": "output_text", "text": messages[1]["content"], "annotations": []}],
        },
    ]
    chat = server.make_request("POST", "/chat/completions", data={
        "messages": messages,
        "max_tokens": 8,
    })
    assert chat.status_code == 200
    chat_tokens = chat.body["usage"]["prompt_tokens"]

    for extra_params in ({"continue_final_message": True, "add_generation_prompt": False}, {}):
        data = {"input": response_input, "extra_params": extra_params}
        count = server.make_request("POST", "/responses/input_tokens", data=data)
        response = server.make_request("POST", "/responses", data={**data, "max_output_tokens": 8})
        assert count.status_code == 200
        assert response.status_code == 200
        input_tokens = count.body["input_tokens"]
        assert response.body["usage"]["input_tokens"] == input_tokens
        if extra_params:
            assert input_tokens == chat_tokens
        else:
            assert input_tokens > chat_tokens


@pytest.mark.parametrize("stream", [False, True])
def test_responses_client_tool_search(stream):
    global server
    server = ServerPreset.small_test()
    if model := os.environ.get("LLAMA_TEST_TOOL_SEARCH_MODEL"):
        server.model_file = model
        server.model_hf_repo = None
        server.chat_template_file = os.environ.get("LLAMA_TEST_TOOL_SEARCH_TEMPLATE")
    server.n_slots = 1
    server.start()

    def schema(key, value):
        return {
            "type": "object",
            "properties": {key: {"type": "string", "enum": [value]}},
            "required": [key],
            "additionalProperties": False,
        }

    def function(name, description, deferred=True):
        return {
            "type": "function",
            "name": name,
            "description": description,
            "parameters": schema("id", "T-42"),
            "defer_loading": deferred,
        }

    search = {
        "type": "tool_search",
        "execution": "client",
        "description": "Find a tool in the tickets or documents namespace.",
        "parameters": schema("group", "tickets"),
    }
    tickets = {"type": "namespace", "name": "tickets", "tools": [function("get", "Get ticket T-42.")]}
    documents = {"type": "namespace", "name": "documents", "tools": [function("get", "Get document T-42.")]}
    input_items = [{"role": "user", "content": "Find a tool to fetch ticket T-42."}]
    initial = {"input": input_items, "tools": [search, tickets, documents]}
    expanded = {**initial, "tools": [
        *initial["tools"],
        *[function(f"unrelated_{i}", f"Unrelated operation number {i}.") for i in range(300)],
    ]}

    def count(body):
        response = server.make_request("POST", "/responses/input_tokens", data=body)
        assert response.status_code == 200, response.body
        return response.body["input_tokens"]

    generation = {"max_output_tokens": 256, "temperature": 0, "parallel_tool_calls": False}
    template = {"chat_template_kwargs": {"enable_thinking": False}}
    first = {**initial, **generation, "tool_choice": "required", "extra_params": template}
    if stream:
        events = list(server.make_stream_request("POST", "/responses", data={**first, "stream": True}))
        assert all(not e["type"].startswith("response.function_call_arguments.") for e in events)
        assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
        first_response = events[-1]["response"]
    else:
        response = server.make_request("POST", "/responses", data=first)
        assert response.status_code == 200, response.body
        first_response = response.body

    call = next((item for item in first_response["output"] if item["type"] == "tool_search_call"), None)
    assert call is not None, first_response
    assert call["execution"] == "client"
    assert call["arguments"] == {"group": "tickets"}
    catalog = {group["name"]: group for group in (tickets, documents)}
    found = {
        "type": "tool_search_output", "execution": "client", "status": "completed",
        "call_id": call["call_id"], "tools": [catalog[call["arguments"]["group"]]],
    }
    replay = {**initial, "input": [*input_items, call, found]}
    if not stream:
        initial_count = count(initial)
        assert count(expanded) == initial_count
        eager = {**initial, "tools": [
            *initial["tools"],
            *[function(f"unrelated_{i}", f"Unrelated operation number {i}.", deferred=False) for i in range(300)],
        ]}
        assert count(eager) > initial_count
        replay_count = count(replay)
        assert replay_count > initial_count
        assert count({**expanded, "input": replay["input"]}) == replay_count
        no_matches = {**replay, "input": [*input_items, call, {**found, "tools": []}]}
        assert 0 < count(no_matches) < replay_count
        unrelated_output = {**replay, "input": [*input_items, call, {**found, "call_id": "unrelated"}]}
        for invalid in (
            unrelated_output,
            {**replay, "input": [*input_items, call]},
            {**replay, "input": [*input_items, call, found, call, found]},
        ):
            for endpoint in ("/responses/input_tokens", "/responses"):
                response = server.make_request("POST", endpoint, data=invalid)
                assert response.status_code == 400, response.body

        without_search = {**initial, "tools": [tickets, documents]}
        assert count(without_search) == count({
            **without_search,
            "tools": [{**group, "tools": [{**tool, "defer_loading": False} for tool in group["tools"]]}
                      for group in without_search["tools"]],
        })

    continue_input = [*replay["input"], {"role": "user", "content": "Call the ticket tool now with ID T-42."}]
    result = server.make_request("POST", "/responses", data={
        **replay, **generation, "input": continue_input,
        "tool_choice": {"type": "function", "namespace": "tickets", "name": "get"},
        "extra_params": template,
    })
    assert result.status_code == 200, result.body
    selected = next((item for item in result.body["output"] if item["type"] == "function_call"), None)
    assert selected is not None, result.body
    assert selected["namespace"] == "tickets"
    assert selected["name"] == "get"
    assert json.loads(selected["arguments"]) == {"id": "T-42"}

    fixture = {("tickets", "get", "T-42"): "T-42 is open."}
    tool_output = {
        "type": "function_call_output",
        "call_id": selected["call_id"],
        "output": fixture[selected["namespace"], selected["name"], json.loads(selected["arguments"])["id"]],
    }
    final = server.make_request("POST", "/responses", data={
        **replay, **generation, "input": [*continue_input, selected, tool_output],
        "tool_choice": "none", "extra_params": template,
    })
    assert final.status_code == 200, final.body
    assert any(item["type"] == "message" for item in final.body["output"])


def test_responses_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
    )
    assert res.id.startswith("resp_")
    assert res.output[0].id is not None
    assert res.output[0].id.startswith("msg_")
    assert match_regex("(Suddenly)+", res.output_text)

def test_responses_stream_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    stream = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
        stream=True,
    )

    gathered_text = ''
    resp_id = ''
    msg_id = ''
    for r in stream:
        if r.type == "response.created":
            assert r.response.id.startswith("resp_")
            resp_id = r.response.id
        if r.type == "response.in_progress":
            assert r.response.id == resp_id
        if r.type == "response.output_item.added":
            assert r.item.id is not None
            assert r.item.id.startswith("msg_")
            msg_id = r.item.id
        if (r.type == "response.content_part.added" or
            r.type == "response.output_text.delta" or
            r.type == "response.output_text.done" or
            r.type == "response.content_part.done"):
            assert r.item_id == msg_id
        if r.type == "response.output_item.done":
            assert r.item.id == msg_id

        if r.type == "response.output_text.delta":
            gathered_text += r.delta
        if r.type == "response.completed":
            assert r.response.id.startswith("resp_")
            assert r.response.output[0].id is not None
            assert r.response.output[0].id.startswith("msg_")
            assert gathered_text == r.response.output_text
            assert match_regex("(Suddenly)+", r.response.output_text)


def test_responses_stream_with_llama_telemetry():
    global server
    server.n_ctx = 256
    server.n_batch = 32
    server.n_slots = 1
    server.start()

    saw_progress = False
    saw_delta_timings = False
    completed = None

    res = server.make_stream_request("POST", "/responses", data={
        "input": "This is a test" * 10,
        "max_output_tokens": 8,
        "temperature": 0.8,
        "stream": True,
        "timings_per_token": True,
        "return_progress": True,
    })

    for data in res:
        if "prompt_progress" in data:
            assert data["type"] == "response.in_progress"
            assert data["prompt_progress"]["total"] > 0
            assert data["prompt_progress"]["processed"] >= data["prompt_progress"]["cache"]
            saw_progress = True
        if "timings" in data:
            assert "prompt_per_second" in data["timings"]
            assert "predicted_per_second" in data["timings"]
            if data["type"] == "response.output_text.delta":
                saw_delta_timings = True
        if data["type"] == "response.completed":
            completed = data

    assert saw_progress
    assert saw_delta_timings
    assert completed is not None
    assert "usage" in completed["response"]
    assert "timings" in completed
