from __future__ import annotations

from typing import ClassVar

from nexus_ai_harness.plugins.models.openai_compatible import OpenAICompatibleModel


class OpenAIModel(OpenAICompatibleModel):
    provider = "openai"
    base_url = "https://api.openai.com/v1"
    api_key_env = "OPENAI_API_KEY"
    pricing: ClassVar[dict[str, tuple[float, float]]] = {
        "gpt-4.1": (2.0, 8.0),
        "gpt-4.1-mini": (0.4, 1.6),
        "gpt-4o": (2.5, 10.0),
        "gpt-4o-2024-08-06": (2.5, 10.0),
        "gpt-4o-2024-11-20": (2.5, 10.0),
        "gpt-4o-mini": (0.15, 0.6),
        "gpt-5.1": (1.25, 10.0),
        "gpt-5.2": (1.75, 14.0),
        "gpt-5.2-pro": (21.0, 168.0),
        "gpt-5.3-codex": (1.75, 14.0),
        "gpt-5.4": (2.5, 15.0),
        "gpt-5.4-mini": (0.75, 4.5),
        "gpt-5.4-nano": (0.2, 1.25),
        "gpt-5.4-pro": (30.0, 180.0),
        "gpt-5.5": (5.0, 30.0),
        "gpt-5.5-pro": (30.0, 180.0),
        "gpt-5.6": (5.0, 30.0),
        "gpt-5.6-luna": (0.2, 1.2),
        "gpt-5.6-sol": (5.0, 30.0),
        "gpt-5.6-terra": (2.0, 12.0),
        "gpt-6-astra": (10.0, 50.0),
        "gpt-6-astra-healthcare": (10.0, 50.0),
        "gpt-6-luna": (0.1, 0.5),
        "gpt-6-luna-healthcare": (0.1, 0.5),
        "gpt-6-sol": (2.0, 10.0),
        "gpt-6.1-sol": (2.0, 10.0),
        "gpt-6.1-sol-healthcare": (2.0, 10.0),
        "gpt-6.1-terra": (1.0, 5.0),
        "gpt-6.1-terra-healthcare": (1.0, 5.0),
        "gpt-6.2-astra": (8.0, 40.0),
        "gpt-6.2-astra-healthcare": (8.0, 40.0),
        "gpt-6.2-sol": (2.0, 10.0),
        "gpt-6.2-sol-healthcare": (2.0, 10.0),
        "gpt-6.3-astra": (8.0, 40.0),
        "gpt-6.3-astra-healthcare": (8.0, 40.0),
        "gpt-daybreak-blue-latest": (5.0, 30.0),
        "gpt-daybreak-red-latest": (12.5, 75.0),
    }
    descriptions: ClassVar[dict[str, str]] = {
        "gpt-4.1": "Long-lived GPT workhorse for coding, instruction following, and pr",
        "gpt-4.1-mini": "Affordable GPT-4.1 lane for fast coding help and structured e",
        "gpt-4o": "capable general-purpose model",
        "gpt-4o-2024-08-06": "GPT model for general reasoning, writing, coding, and to",
        "gpt-4o-2024-11-20": "GPT model for general reasoning, writing, coding, and to",
        "gpt-4o-mini": "fast and cheap; simple tasks",
        "gpt-5.1": "Sharper GPT-5 generation for coding, product work, and tool-assist",
        "gpt-5.2": "Reliable GPT generation for broad coding, writing, and tool-assist",
        "gpt-5.2-pro": "Higher-accuracy GPT-5.2 variant for tougher reasoning and revi",
        "gpt-5.3-codex": "Coding-optimized GPT model for repository edits, reviews, an",
        "gpt-5.4": "Agent-ready GPT for coding and computer-use workflows at a lower c",
        "gpt-5.4-mini": "Strong small GPT for coding subagents, quick tool use, and hi",
        "gpt-5.4-nano": "Cheapest GPT-5.4 lane for simple routing, extraction, and bul",
        "gpt-5.4-pro": "More exact GPT-5.4 tier for demanding professional reasoning a",
        "gpt-5.5": "Default frontier GPT for coding, computer use, research, and knowl",
        "gpt-5.5-pro": "Highest-accuracy GPT-5.5 tier for slower, precision-heavy reas",
        "gpt-5.6": "Frontier GPT-5.6 model for complex professional work, coding, and",
        "gpt-5.6-luna": "Cost-efficient GPT-5.6 model for fast, high-volume workloads",
        "gpt-5.6-sol": "Frontier GPT-5.6 model for complex professional work, coding,",
        "gpt-5.6-terra": "Balanced GPT-5.6 model for capable, cost-efficient everyday",
        "gpt-6-astra": "GPT-6 Astra is OpenAI's most capable model for complex reasoni",
        "gpt-6-astra-healthcare": "GPT-6 Astra paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-6-luna": "OpenAI's most efficient model for focused, high-volume tasks",
        "gpt-6-luna-healthcare": "GPT-6 Luna paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-6-sol": "OpenAI model for complex coding and agentic workflows",
        "gpt-6.1-sol": "Near-Astra performance for complex coding, computer use, and professional work at a lower cost.",  # noqa: E501
        "gpt-6.1-sol-healthcare": "GPT-6.1 Sol paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-6.1-terra": "Fast, efficient model for visual reasoning, precise computer use, and clear, natural writing.",  # noqa: E501
        "gpt-6.1-terra-healthcare": "GPT-6.1 Terra paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-6.2-astra": "A frontier reasoning model for coding, computer use, and professional work such as slides, spreadsheets, and documents.",  # noqa: E501
        "gpt-6.2-astra-healthcare": "GPT-6.2 Astra paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-6.2-sol": "An efficient reasoning model for everyday work, multistep agentic workflows, and coding.",  # noqa: E501
        "gpt-6.2-sol-healthcare": "GPT-6.2 Sol paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-6.3-astra": "OpenAI's flagship reasoning model for complex coding, visual design, research and professional work, with native audio understanding.",  # noqa: E501
        "gpt-6.3-astra-healthcare": "GPT-6.3 Astra paired with a harness tailored to clinical questions; its web search uses a dedicated index of medical sources.",  # noqa: E501
        "gpt-daybreak-blue-latest": "Alias for flagship general-purpose models with safeguards for defensive cybersecurity work",  # noqa: E501
        "gpt-daybreak-red-latest": "Alias for advanced cybersecurity models for authorized vulnerability research and security testing",  # noqa: E501
    }
