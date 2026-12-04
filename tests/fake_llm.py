"""Scripted stand-in for a chat model so the LangGraph flow can be tested offline."""


class _Runner:
    def __init__(self, parent, model):
        self.parent, self.model = parent, model

    def invoke(self, messages):
        self.parent.prompts.append((self.model.__name__, messages[-1][1]))
        queue = self.parent.script[self.model.__name__]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item


class FakeLLM:
    def __init__(self, script: dict):
        self.script, self.prompts = script, []

    def with_structured_output(self, model, **kwargs):
        return _Runner(self, model)
