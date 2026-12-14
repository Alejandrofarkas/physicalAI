"""Verifier agent: the strong model, called only for cases the router escalates."""

from __future__ import annotations

from agents.vision import VisionAgent


class VerifierAgent(VisionAgent):
    """Same inspection task as the vision agent, but backed by the strong model."""
