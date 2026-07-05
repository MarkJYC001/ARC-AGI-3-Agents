from typing import Type, cast

from dotenv import load_dotenv

from .agent import Agent, Playback
from .recorder import Recorder
from .swarm import Swarm
from .templates.langgraph_functional_agent import LangGraphFunc, LangGraphTextOnly
from .templates.langgraph_random_agent import LangGraphRandom
from .templates.langgraph_thinking import LangGraphThinking
from .templates.llm_agents import LLM, FastLLM, GuidedLLM, ReasoningLLM
from .templates.multimodal import MultiModalLLM
from .templates.dated_rule_based import (
    RuleBased20260705V1,
    RuleBased20260705V2,
    RuleBased20260705V3,
    RuleBased20260705V4,
    RuleBased20260705V5,
)
from .templates.nn_policy_agent import NeuralPolicyAgent
from .templates.rule_based_agent import RuleBased
from .templates.random_agent import Random
from .templates.reasoning_agent import ReasoningAgent
from .templates.smolagents import SmolCodingAgent, SmolVisionAgent

load_dotenv()

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    cls.__name__.lower(): cast(Type[Agent], cls)
    for cls in Agent.__subclasses__()
    if cls.__name__ != "Playback"
}

# add all the recording files as valid agent names
for rec in Recorder.list():
    AVAILABLE_AGENTS[rec] = Playback

# update the agent dictionary to include subclasses of LLM class
AVAILABLE_AGENTS["reasoningagent"] = ReasoningAgent
AVAILABLE_AGENTS["rulebased20260705v2"] = RuleBased20260705V2
AVAILABLE_AGENTS["rulebased20260705v3"] = RuleBased20260705V3
AVAILABLE_AGENTS["rulebased20260705v4"] = RuleBased20260705V4
AVAILABLE_AGENTS["rulebased20260705v5"] = RuleBased20260705V5
AVAILABLE_AGENTS["neuralpolicyagent"] = NeuralPolicyAgent

__all__ = [
    "Swarm",
    "Random",
    "LangGraphFunc",
    "LangGraphTextOnly",
    "LangGraphThinking",
    "LangGraphRandom",
    "LLM",
    "FastLLM",
    "ReasoningLLM",
    "GuidedLLM",
    "ReasoningAgent",
    "SmolCodingAgent",
    "SmolVisionAgent",
    "RuleBased",
    "RuleBased20260705V1",
    "RuleBased20260705V2",
    "RuleBased20260705V3",
    "RuleBased20260705V4",
    "RuleBased20260705V5",
    "NeuralPolicyAgent",
    "Agent",
    "Recorder",
    "Playback",
    "AVAILABLE_AGENTS",
    "MultiModalLLM",
]
