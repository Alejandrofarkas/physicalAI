"""Vision agent: classify one image as normal/defective with a confidence, via the Anthropic API."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# USD per million tokens (input, output). Source: platform.claude.com/docs/en/about-claude/pricing
PRICING_USD_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

SYSTEM_PROMPT = (
    "You are a visual quality inspector on a production line. You receive one photo of an item "
    "and must decide whether it is defective (any visible flaw, damage, contamination, missing "
    "part or deformation) or normal. Reply with ONLY a JSON object, no other text: "
    '{"label": "normal" or "defective", "confidence": a number between 0 and 1}. '
    "confidence is your probability that your label is correct."
)

# Prompt v2: typical defects per item type (vocabulary of the public VisA annotations; no
# per-image labels are used) and a fine-grained probability instead of a self-declared confidence.
DEFECT_HINTS = {
    "candle": "wax missing in a chunk, extra wax, wax melded out of the candle, foreign particles "
    "on a candle, weird or misplaced wick, a different-colour spot, "
    "damaged corner of the packaging",
    "capsules": "bubbles, discoloured capsules, scratches, leaks, misshapen capsules",
    "cashew": "burnt areas, broken corners or edges, a break through the middle, small holes, "
    "small scratches, a different-colour spot, pieces stuck together",
    "chewinggum": "a chunk of gum missing, a missing corner, small cracks, scratches, "
    "a similar-colour spot",
}

SYSTEM_PROMPT_V2 = (
    "You are an experienced visual quality inspector on a production line. You receive one photo "
    "of an item photographed under controlled lighting. Examine the whole item, especially edges, "
    "corners and surface, and estimate the probability that it has a defect. Normal items can show "
    "small natural variations in texture or shape that are NOT defects. "
    "Reply with ONLY a JSON object, no other text: "
    '{"p_defective": an integer from 0 to 100}. '
    "Use the full scale and be calibrated: 2-10 when clearly normal, 90-98 when clearly defective, "
    "and intermediate values such as 25, 40, 55, 70 when unsure. Avoid repeating the same round "
    "number out of habit."
)

MAX_EDGE_PX = 1000


@dataclass
class Decision:
    label: str | None  # "normal" | "defective" | None when unparseable or refused
    confidence: float | None
    tokens_in: int
    tokens_out: int
    latency_s: float
    cost_usd: float
    stop_reason: str | None
    error: str | None = None
    p_defective: float | None = None


def prepare_image(path: Path, max_edge: int = MAX_EDGE_PX) -> tuple[str, str]:
    """Downscale so the long edge is at most max_edge px; return (media_type, base64)."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "image/jpeg", base64.standard_b64encode(buf.getvalue()).decode("ascii")


def parse_reply(text: str) -> tuple[str | None, float | None]:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return None, None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None
    label = str(data.get("label", "")).strip().lower()
    if label not in ("normal", "defective"):
        return None, None
    try:
        conf = min(1.0, max(0.0, float(data.get("confidence"))))
    except (TypeError, ValueError):
        conf = None
    return label, conf


def parse_reply_v2(text: str) -> tuple[str | None, float | None, float | None]:
    """Return (label, confidence_in_label, p_defective) from a {"p_defective": 0-100} reply."""
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return None, None, None
    try:
        p = float(json.loads(match.group(0)).get("p_defective")) / 100.0
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, None, None
    p = min(1.0, max(0.0, p))
    label = "defective" if p >= 0.5 else "normal"
    return label, (p if label == "defective" else 1.0 - p), p


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICING_USD_PER_MTOK[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def _thinking_for(model: str) -> dict:
    # Thinking cannot be sent as "disabled" on Sonnet 5.5; "between_tools" is its off switch.
    return {"type": "between_tools"} if "sonnet" in model else {"type": "disabled"}


class VisionAgent:
    """Wraps one model. `client` is an anthropic.Anthropic (or a test double)."""

    def __init__(
        self, client, model: str, max_edge: int = MAX_EDGE_PX, prompt_version: str = "v1"
    ):
        self.client = client
        self.model = model
        self.max_edge = max_edge
        self.prompt_version = prompt_version

    def _user_text(self, object_name: str) -> str:
        text = f"Item type: {object_name}. Inspect it."
        if self.prompt_version == "v2" and object_name in DEFECT_HINTS:
            text += f" Typical defects for this item: {DEFECT_HINTS[object_name]}."
        return text

    def classify(self, image_path: Path, object_name: str) -> Decision:
        media_type, data = prepare_image(image_path, self.max_edge)
        started = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                system=SYSTEM_PROMPT_V2 if self.prompt_version == "v2" else SYSTEM_PROMPT,
                thinking=_thinking_for(self.model),
                output_config={"effort": "low"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": self._user_text(object_name)},
                        ],
                    }
                ],
            )
        except Exception as exc:  # network/API failure is recorded, not raised
            return Decision(None, None, 0, 0, time.perf_counter() - started, 0.0, None, repr(exc))
        latency = time.perf_counter() - started
        tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        if self.prompt_version == "v2":
            label, conf, p_def = parse_reply_v2(text)
        else:
            label, conf = parse_reply(text)
            p_def = None
        error = None
        if resp.stop_reason == "refusal":
            error = "refusal"
        elif label is None:
            error = f"unparseable reply: {text[:80]!r}"
        return Decision(label, conf, tin, tout, latency, cost_usd(self.model, tin, tout),
                        resp.stop_reason, error, p_def)
