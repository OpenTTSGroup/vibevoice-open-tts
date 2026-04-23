"""Vendored modules that used to live in the VibeVoice submodule.

Microsoft removed the non-streaming TTS inference code from
``microsoft/VibeVoice`` in September 2025 while keeping the
``microsoft/VibeVoice-1.5B`` / ``VibeVoice-Large`` weights online.
We keep a copy of the last public revision here so that the ``tts``
engine variant can continue to drive those weights.

Everything under this package is **upstream code copied verbatim** apart
from adjusting intra-package imports to reference ``vibevoice.*`` (the
pip-installed submodule) instead of relative siblings.
"""
