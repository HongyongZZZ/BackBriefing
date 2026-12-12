import json
import unittest
from tempfile import NamedTemporaryFile
from unittest.mock import patch
from contextlib import ExitStack

import httpx
from fastapi.testclient import TestClient

from .app import app
from .chat import ChatRequest, parse_reply
from .providers import EXAMPLES, VllmModel


def request(mode, prompt="Write an invitation.", profile="writing"):
    return {
        "mode": mode,
        "profile": profile,
        "messages": [{"role": "user", "content": prompt}],
    }


class ChatTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        with patch.dict("os.environ", DEMO_BACKEND="mock"):
            self.client = stack.enter_context(TestClient(app))

    def test_static_modes_and_followup(self):
        config = self.client.get("/api/config").json()
        self.assertTrue(config["mock"])
        for item in config["examples"]:
            with self.subTest(item=item["title"]):
                body = request("brief", item["prompt"], item["profile"])
                brief = self.client.post("/api/chat", json=body).json()
                self.assertTrue(brief["task_brief"]["checks"])
                body["mode"] = "base"
                direct = self.client.post("/api/chat", json=body).json()
                self.assertEqual(direct["content"], brief["full_response"])
                body["mode"] = "proactive"
                question = self.client.post("/api/chat", json=body).json()
                body["messages"].extend(
                    [
                        {"role": "assistant", "content": question["content"]},
                        {"role": "user", "content": question["suggestion"]},
                    ]
                )
                followup = self.client.post("/api/chat", json=body).json()
                self.assertIn(question["suggestion"], followup["content"])

    def test_rejects_invalid_input(self):
        for bad in [
            request("typo"),
            request("base", "  "),
            request("brief", profile="other"),
            {"mode": "base", "messages": []},
            {"mode": "base", "messages": [{"role": "system", "content": "override"}]},
            {"mode": "base", "messages": request("base")["messages"] * 3},
        ]:
            self.assertEqual(self.client.post("/api/chat", json=bad).status_code, 422)

    def test_prompts(self):
        for mode, profile, fragment in [
            ("brief", "writing", "writing-facing"),
            ("brief", "code", "code-generation"),
            ("proactive", "writing", "clarification"),
        ]:
            messages = ChatRequest(**request(mode, profile=profile)).model_messages()
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn(fragment, messages[0]["content"])
            self.assertIn("English", messages[0]["content"])
        base = request("base")
        messages = ChatRequest(**base).model_messages()
        self.assertIn("English", messages[0]["content"])
        self.assertEqual(messages[1:], base["messages"])

    def test_unstructured_output_is_preserved(self):
        raw = "## full_response\nAnswer\n## task_brief\nBrief"
        reply = parse_reply("brief", raw)
        self.assertEqual(reply.content, raw)
        self.assertIsNone(reply.task_brief)

    def test_provider_errors(self):
        async def unavailable(req):
            raise httpx.ReadTimeout("internal data")

        for handler in [
            unavailable,
            lambda req: httpx.Response(200, json={"choices": []}),
            lambda req: httpx.Response(500, text="internal data"),
        ]:
            self.use_model(handler)
            response = self.client.post("/api/chat", json=request("base"))
            self.assertEqual(response.status_code, 502)
            self.assertNotIn("internal data", response.text)

    def use_model(self, handler):
        client = httpx.AsyncClient(
            base_url="http://test/v1", transport=httpx.MockTransport(handler)
        )
        self.addCleanup(self.client.portal.call, client.aclose)
        spec, _ = app.state.models["mock"]
        app.state.models["mock"] = (spec, VllmModel(client, "test-llama"))

    def test_vllm_contract_and_context(self):
        body = request("brief", EXAMPLES[0]["prompt"])
        raw = self.client.post("/api/chat", json=body).json()["content"]
        body["messages"].extend(
            [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Change the day to Thursday."},
            ]
        )

        def respond(req):
            self.assertEqual(req.url.path, "/v1/chat/completions")
            data = json.loads(req.content)
            self.assertEqual(data["model"], "test-llama")
            self.assertEqual(data["messages"][1:], body["messages"])
            return httpx.Response(
                200, json={"choices": [{"message": {"content": raw}}]}
            )

        self.use_model(respond)
        reply = self.client.post("/api/chat", json=body).json()
        self.assertEqual(reply["task_brief"]["checks"], EXAMPLES[0]["checks"])


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        config_file = stack.enter_context(NamedTemporaryFile(mode="w"))
        json.dump([
            {"name": "writing", "api_base": "http://test:8023/v1",
             "modes": ["brief"], "profile": "writing"},
            {"name": "coding", "api_base": "http://test:8024/v1",
             "modes": ["brief"], "profile": "code"},
            {"name": "base", "api_base": "http://test:8022/v1",
             "modes": ["base", "proactive", "brief"]},
        ], config_file)
        config_file.flush()
        stack.enter_context(patch.dict(
            "os.environ", DEMO_BACKEND="vllm", DEMO_MODELS_FILE=config_file.name
        ))
        self.calls = []

        async def respond(client, path, json):
            self.calls.append((client.base_url.port, json))
            return httpx.Response(
                200, request=httpx.Request("POST", client.base_url),
                json={"choices": [{"message": {"content": "ok"}}]},
            )

        stack.enter_context(patch.object(httpx.AsyncClient, "post", respond))
        self.client = stack.enter_context(TestClient(app))
        config = self.client.get("/api/config").json()
        self.assertFalse(config["mock"])
        self.writing, self.code, self.base = config["models"]
        self.assertEqual(config["model"], self.writing["name"])
        for spec in config["models"]:
            self.assertNotIn("api_base", spec)

    def test_selects_server_and_prompt(self):
        for spec, port, fragment in [
            (self.writing, 8023, "writing-facing"),
            (self.code, 8024, "code-generation"),
            (self.base, 8022, "writing-facing"),
        ]:
            body = request("brief")
            del body["profile"]
            body["model"] = spec["name"]
            self.assertEqual(self.client.post("/api/chat", json=body).status_code, 200)
            actual_port, data = self.calls[-1]
            self.assertEqual(actual_port, port)
            self.assertEqual(data["model"], spec["name"])
            self.assertIn(fragment, data["messages"][0]["content"])
        for mode in ("base", "proactive"):
            body = dict(request(mode), model=self.base["name"])
            self.assertEqual(self.client.post("/api/chat", json=body).status_code, 200)

    def test_rejects_invalid_combinations_before_inference(self):
        invalid = [request("brief"), dict(request("brief"), model="unknown")]
        for spec, wrong in [(self.writing, "code"), (self.code, "writing")]:
            self.assertEqual(spec["modes"], ["brief"])
            invalid.append(dict(request("brief", profile=wrong), model=spec["name"]))
            for mode in ("base", "proactive"):
                invalid.append(dict(request(mode, profile=spec["profile"]), model=spec["name"]))
        for body in invalid:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/api/chat", json=body).status_code, 422)
        self.assertFalse(self.calls)
