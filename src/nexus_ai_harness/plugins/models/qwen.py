from __future__ import annotations

from typing import ClassVar

from nexus_ai_harness.plugins.models.openai_compatible import OpenAICompatibleModel


class QwenModel(OpenAICompatibleModel):
    provider = "qwen"
    # DashScope OpenAI-compatible mode (international endpoint).
    base_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    api_key_env = "DASHSCOPE_API_KEY"
    pricing: ClassVar[dict[str, tuple[float, float]]] = {
        "ZHIPU/GLM-5.2": (1.4, 4.4),
        "ZHIPU/GLM-5.3": (1.4, 4.4),
        "deepseek-v4-flash-0731": (0.44, 1.32),
        "glm-5.2": (1.4, 4.4),
        "glm-5.3-prime": (2.8, 8.8),
        "glm-5.4": (1.4, 4.4),
        "kimi-k3": (3.0, 15.0),
        "kimi-k3.1-pro": (1.837, 9.611),
        "kimi-k3.1-pro-prime": (4.0, 20.0),
        "kimi/kimi-k3": (3.0, 15.0),
        "mindlab/macaron-v1-tall": (0.45, 2.6),
        "mindlab/macaron-v1.1-coding-venti": (1.19, 3.74),
        "mindlab/macaron-v1.1-venti": (1.19, 3.74),
        "mindlab/macaron-v1.1-venti-pro": (2.0, 10.0),
        "qwen-flash": (0.05, 0.4),
        "qwen-max": (1.6, 6.4),
        "qwen-plus": (0.4, 1.2),
        "qwen-plus-character": (0.5, 1.4),
        "qwen3-coder-flash": (0.3, 1.5),
        "qwen3-vl-30b-a3b": (0.2, 0.8),
        "qwen3-vl-plus": (0.2, 1.6),
        "qwen3.5-122b-a10b": (0.4, 3.2),
        "qwen3.5-27b": (0.3, 2.4),
        "qwen3.5-35b-a3b": (0.25, 2.0),
        "qwen3.5-397b-a17b": (0.6, 3.6),
        "qwen3.5-flash": (0.1, 0.4),
        "qwen3.5-plus": (0.4, 2.4),
        "qwen3.6-27b": (0.6, 3.6),
        "qwen3.6-35b-a3b": (0.375, 2.25),
        "qwen3.6-flash": (0.25, 1.5),
        "qwen3.6-plus": (0.5, 3.0),
        "qwen3.7-flash": (0.03, 0.13),
        "qwen3.7-max": (2.5, 7.5),
        "qwen3.7-plus": (0.276, 1.101),
        "qwen3.8-flash": (0.113, 0.382),
        "qwen3.8-max": (2.0, 6.0),
        "qwen3.8-omni-flash": (0.15, 0.47),
        "qwen4-35b-a3b": (0.06, 0.36),
        "qwen4-max": (1.413, 4.24),
    }
    descriptions: ClassVar[dict[str, str]] = {
        "ZHIPU/GLM-5.2": "Open flagship GLM for long-horizon coding agents and million-token context work",  # noqa: E501
        "ZHIPU/GLM-5.3": "Flagship GLM model for long-horizon coding, agents, and complex project delivery",  # noqa: E501
        "deepseek-v4-flash-0731": "Official DeepSeek V4 Flash release with enhanced agentic capabilities and integrated DSpark speculative decoding",  # noqa: E501
        "glm-5.2": "Open flagship GLM for long-horizon coding agents and million-token context work",  # noqa: E501
        "glm-5.3-prime": "Flagship GLM model for long-horizon coding, agents, and complex project delivery",  # noqa: E501
        "glm-5.4": "Multimodal GLM flagship model for coding, agents, and complex project delivery",  # noqa: E501
        "kimi-k3": "Multimodal Kimi model with 1M context and toggleable max-effort thinking for long-horizon agent work",  # noqa: E501
        "kimi-k3.1-pro": "Multimodal Kimi model with a 1M-token context window and always-on reasoning, for coding, 3D creation and financial research",  # noqa: E501
        "kimi-k3.1-pro-prime": "Multimodal Kimi model with a 1M-token context window and always-on reasoning, for coding, 3D creation and financial research",  # noqa: E501
        "kimi/kimi-k3": "Multimodal Kimi model with 1M context and always-on thinking for long-horizon agent work",  # noqa: E501
        "mindlab/macaron-v1-tall": "Qwen3.6-based Mixture-of-LoRA model with specialists for chat, personal agents, coding, and generative UI",  # noqa: E501
        "mindlab/macaron-v1.1-coding-venti": "GLM-5.3-based Mixture-of-LoRA model with specialists for chat, personal agents, coding, and generative UI",  # noqa: E501
        "mindlab/macaron-v1.1-venti": "GLM-5.3-based Mixture-of-LoRA model with specialists for chat, personal agents, coding, and generative UI",  # noqa: E501
        "mindlab/macaron-v1.1-venti-pro": "GLM-5.3-based Mixture-of-LoRA model with specialists for chat, personal agents, coding, and generative UI",  # noqa: E501
        "qwen-flash": "Efficient Qwen model for fast chat, extraction, and high-volume",
        "qwen-max": "Flagship Qwen model for complex reasoning, coding, and agentic wo",
        "qwen-plus": "Qwen instruction model for multilingual chat, reasoning, and too",
        "qwen-plus-character": "Qwen role-playing model for character chat with consistent personas and empathetic dialogue",  # noqa: E501
        "qwen3-coder-flash": "Qwen coding model for software agents, repository edits,",
        "qwen3-vl-30b-a3b": "Qwen vision-language model for visual reasoning, document",
        "qwen3-vl-plus": "Qwen vision-language model for visual reasoning, documents,",
        "qwen3.5-122b-a10b": "Qwen vision-language model for visual reasoning, documen",
        "qwen3.5-27b": "Qwen vision-language model for visual reasoning, documents, an",
        "qwen3.5-35b-a3b": "Qwen vision-language model for visual reasoning, documents",
        "qwen3.5-397b-a17b": "Large open Qwen multimodal MoE for visual agents and lon",
        "qwen3.5-flash": "Qwen vision-language model for visual reasoning, documents, and agent tasks",  # noqa: E501
        "qwen3.5-plus": "Qwen vision-language model for visual reasoning, documents, a",
        "qwen3.6-27b": "Qwen vision-language model for visual reasoning, documents, an",
        "qwen3.6-35b-a3b": "Open multimodal Qwen MoE for local agents that need vision",
        "qwen3.6-flash": "Qwen vision-language model for visual reasoning, documents,",
        "qwen3.6-plus": "Earlier Qwen multimodal workhorse for million-token agent and",
        "qwen3.7-flash": "Lightweight multimodal Qwen model for high-throughput text, image, and video tasks",  # noqa: E501
        "qwen3.7-max": "Qwen frontier model tuned for agent frameworks, coding assista",
        "qwen3.7-plus": "Multimodal Qwen workhorse for long-context agents, visual inp",
        "qwen3.8-flash": "Qwen vision-language model for visual reasoning, documents,",
        "qwen3.8-max": "2.4-trillion-parameter MoE flagship for coding, professional w",
        "qwen3.8-omni-flash": "Qwen omni model for text, vision, audio, and multimodal agent tasks",  # noqa: E501
        "qwen4-35b-a3b": "Qwen 4 small MoE (35B total, 3B active) with vision, tool calling and reasoning",  # noqa: E501
        "qwen4-max": "Flagship multimodal model for coding, office productivity, frontend design, and complex agentic tasks",  # noqa: E501
    }
