import json
import unittest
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
        app.state.model = VllmModel(client, "test-llama")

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
