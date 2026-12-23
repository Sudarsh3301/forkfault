"""Policy and tau2 user simulator against one OpenAI-compatible endpoint (Ollama, vLLM).

Both reuse tau2: the agent's system prompt and tools come from LLMAgent, the user
simulator is tau2's UserSimulator, and every call goes through tau2's generate().
"""
import os

import litellm
from pydantic import ValidationError
from tau2.agent.base_agent import is_valid_agent_history_message
from tau2.data_model.message import AssistantMessage, SystemMessage, UserMessage
from tau2.registry import registry
from tau2.runner.build import build_agent
from tau2.user.user_simulator import UserSimulator
from tau2.utils.llm_utils import generate

TRIES = 3
litellm.suppress_debug_info = True


def endpoint(model=None, base_url=None, api_key=None, prefix="REPLAY"):
    """Arguments win over <prefix>_MODEL/_BASE_URL/_API_KEY, which win over local Ollama."""
    model = model or os.environ.get(f"{prefix}_MODEL") or os.environ.get("REPLAY_MODEL")
    if not model:
        raise ValueError("no model: pass --model or set REPLAY_MODEL")
    base_url = (base_url or os.environ.get(f"{prefix}_BASE_URL") or os.environ.get("REPLAY_BASE_URL")
                or "http://127.0.0.1:11434/v1")
    api_key = (api_key or os.environ.get(f"{prefix}_API_KEY") or os.environ.get("REPLAY_API_KEY")
               or "none")
    free = {"input_cost_per_token": 0, "output_cost_per_token": 0, "litellm_provider": "openai"}
    litellm.register_model({model: free, f"openai/{model}": free})  # silences cost lookups
    return f"openai/{model}", {"api_base": base_url, "api_key": api_key}


def _retry(call, seed):
    """Retry on unparseable tool arguments or an empty reply; None if every try fails.

    Connection and server errors are not caught.
    """
    for attempt in range(TRIES):
        try:
            message = call(seed + 7919 * attempt)
        except (ValueError, ValidationError):
            continue
        if message.has_content() or message.is_tool_call():
            return message
    return None


def make_policy(domain, model=None, base_url=None, api_key=None, max_tokens=1024, extra=None,
                plan_role="system"):
    """policy(messages, temperature, seed) -> AssistantMessage.

    engine.py injects a plan as a system message inside the history. Qwen's HF template
    (vLLM) keeps it there; Ollama's moves it into the top system prompt, which makes the
    wrong_step arm identical to plan. plan_role="user" sends it as a user-side note instead.
    """
    llm, args = endpoint(model, base_url, api_key, "REPLAY")
    agent = build_agent("llm_agent", registry.get_env_constructor(domain)(), llm=llm,
                        llm_args={**args, "max_tokens": max_tokens, **(extra or {})})
    system = agent.get_init_state().system_messages

    def policy(messages, temperature, seed):
        # the trajectory also holds the user's own tool calls, which the agent never sees;
        # system messages in it are repair plans and stay where they were inserted
        history = [m for m in messages
                   if isinstance(m, SystemMessage) or is_valid_agent_history_message(m)]
        if plan_role == "user":
            history = [UserMessage(role="user", content=f"[Note from your supervisor] {m.content}")
                       if isinstance(m, SystemMessage) else m for m in history]
        reply = _retry(lambda s: generate(
            model=agent.llm, tools=agent.tools, messages=system + history, call_name="agent_response",
            **{**agent.llm_args, "temperature": temperature, "seed": s}), seed)
        return reply or AssistantMessage(role="assistant", content="Sorry, could you say that again?")

    return policy


class _User(UserSimulator):
    def _generate_next_message(self, message, state):
        n, seed = len(state.messages), self.llm_args.get("seed", 0)
        parent = super()._generate_next_message

        def call(s):
            del state.messages[n:]  # the parent appends the incoming message before generating
            self.llm_args["seed"] = s
            return parent(message, state)

        if plan_role == "user":
            history = [UserMessage(role="user", content=f"[Note from your supervisor] {m.content}")
                       if isinstance(m, SystemMessage) else m for m in history]
        reply = _retry(call, seed)
        self.llm_args["seed"] = seed
        return reply or UserMessage(role="user", content="Sorry, can you repeat that?")


def make_user_factory(domain, model=None, base_url=None, api_key=None, temperature=0.7,
                      max_tokens=512, extra=None):
    """user_factory(task, seed) for Tau2Env. The orchestrator sets the seed on the simulator."""
    llm, args = endpoint(model, base_url, api_key, "REPLAY_USER")
    args = {**args, "temperature": temperature, "max_tokens": max_tokens, **(extra or {})}

    def user_factory(task, seed):
        env = registry.get_env_constructor(domain)()
        tools = env.get_user_tools(include=task.user_tools) if env.user_tools else None
        user = _User(llm=llm, llm_args=args, tools=tools or None,
                     instructions=str(task.user_scenario))
        return user

    return user_factory
