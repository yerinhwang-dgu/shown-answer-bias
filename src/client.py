import json
import os

import anthropic
import openai

OPENROUTER = "https://openrouter.ai/api/v1"
CLOSING = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
           "directly now.")
FORMATS = {
    "yes_no": (r"(Yes|No)\.?", {"type": "string", "enum": ["Yes", "No"]}),
    "count": (r"[0-5]", {"type": "integer"}),
}


class Client:
    def __init__(self, config, base_url=None):
        self.config = config
        self.thinking = config.get("thinking_tokens", 0)
        self.extra = config.get("extra", {})
        if config["api"] == "anthropic":
            self.call = self.call_anthropic
            self.client = anthropic.Anthropic(max_retries=6)
        elif config["api"] == "openrouter":
            self.call = self.call_openrouter
            self.client = openai.OpenAI(base_url=OPENROUTER, api_key=os.environ["OPENROUTER_API_KEY"], max_retries=6)
        else:
            self.call = self.call_vllm
            self.client = openai.OpenAI(base_url=base_url, api_key="none", max_retries=6, timeout=1200)

    def generate(self, prompt, max_tokens, form=None, **sampling):
        request = {"model": self.config["model"], "messages": [{"role": "user", "content": prompt}]}
        return self.call({**request, **self.config.get("sampling", {}), **sampling}, max_tokens, form)

    def complete(self, request):
        choice = self.client.chat.completions.create(**request).choices[0]
        return (choice.message.content or "").strip(), choice.finish_reason

    def call_anthropic(self, request, max_tokens, form):
        request.update(self.extra, max_tokens=max_tokens + self.thinking)
        structured = form and not self.thinking
        if structured:
            schema = {"type": "object", "properties": {"answer": FORMATS[form][1]}}
            schema.update(required=["answer"], additionalProperties=False)
            output = {**self.extra["output_config"], "format": {"type": "json_schema", "schema": schema}}
            request.update(max_tokens=60, output_config=output)
        reply = self.client.messages.create(**request)
        text = "".join(block.text for block in reply.content if block.type == "text").strip()
        return str(json.loads(text)["answer"]) if structured else text

    def call_openrouter(self, request, max_tokens, form):
        limit = max_tokens + self.thinking
        text, _ = self.complete({**request, "max_tokens": max(limit, 400) if form else limit, "extra_body": self.extra})
        return text

    def call_vllm(self, request, max_tokens, form):
        guided = {"guided_regex": FORMATS[form][0]} if form else {}
        extra = self.extra if self.thinking else {**self.extra, **guided}
        text, finish = self.complete({**request, "max_tokens": max_tokens + self.thinking, "extra_body": extra})
        if "</think>" not in text and not text.startswith("<think>"):
            return text
        thought, closed, reply = text.partition("</think>")
        thought = thought.replace("<think>", "").strip()
        if thought and finish == "length":
            ending = "" if closed else CLOSING
            start = {"role": "assistant", "content": f"<think>\n{thought}{ending}\n</think>\n\n"}
            extra = {**self.extra, **guided, "add_generation_prompt": False, "continue_final_message": True}
            messages = [*request["messages"], start]
            text, _ = self.complete({**request, "messages": messages, "max_tokens": max_tokens, "extra_body": extra})
            reply = text or reply
        return reply.strip()
