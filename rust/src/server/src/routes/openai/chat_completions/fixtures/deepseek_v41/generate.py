# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write the expected prompt of each request case with the official encoder.

Usage: python generate.py <path to encoding/encoding.py>

The encoder ships with the checkpoint, e.g.
https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/encoding/encoding.py
The `official_*` cases are the checkpoint's own `encoding/examples` inputs,
adapted to valid Chat Completions requests: tool-call IDs are added, image URLs
are absolute, and `official_latest_reminder` lists the tools of its
mid-conversation system message as request tools, which the encoder attaches
to the first message.
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path


def main() -> None:
    spec = importlib.util.spec_from_file_location("encoding", sys.argv[1])
    encoding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoding)

    for case in sorted(Path(__file__).parent.glob("*.json")):
        request = json.loads(case.read_text())
        messages = copy.deepcopy(request["messages"])
        if "tools" in request:
            messages[0]["tools"] = request["tools"]
        kwargs = request.get("chat_template_kwargs", {})
        prompt = encoding.encode_messages(
            messages,
            thinking_mode="chat" if kwargs.get("thinking") is False else "thinking",
            reasoning_effort=request.get("reasoning_effort"),
        )
        case.with_suffix(".txt").write_text(prompt)


if __name__ == "__main__":
    main()
