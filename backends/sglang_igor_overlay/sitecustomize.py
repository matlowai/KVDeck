# SPDX-License-Identifier: Apache-2.0
"""~35-line SGLang startup overlay applying `MuseGlimmerDirectAudioOverlayMixin`
to `MuseGlimmerMultimodalProcessor` for `PlatoEar v5 (MOSS-0.6B -> Muse-Glimmer-1.5-30B)`.

Mounted read-only at `/opt/sglang/lib/python3.12/site-packages/sitecustomize.py`.
Patches `MuseGlimmerMultimodalProcessor.process_mm_data_async` in place so SGLang's
`SGLangBaseProcessor.__subclasses__()` registry sees exactly one processor class.
Zero edits to SGLang image layers; zero impact on text/image/video requests.
"""
from __future__ import annotations

import os
import sys


def _install_igor_direct_audio_overlay() -> None:
    if os.environ.get("IGOR_DISABLE_DIRECT_AUDIO_OVERLAY") == "1":
        return
    overlay_dir = os.environ.get("IGOR_OVERLAY_DIR", "/igor_overlay")
    if os.path.isdir(overlay_dir) and overlay_dir not in sys.path:
        sys.path.insert(0, overlay_dir)
    try:
        from sglang.srt.multimodal.processors.muse_glimmer import MuseGlimmerMultimodalProcessor
        from sglang_igor_direct_audio_overlay import (
            MuseGlimmerDirectAudioOverlayMixin,
            is_precomputed_audio_payload,
        )
    except Exception:
        return

    if getattr(MuseGlimmerMultimodalProcessor, "_igor_direct_audio_overlay_installed", False):
        return

    _orig_process = MuseGlimmerMultimodalProcessor.process_mm_data_async
    _mixin_process = MuseGlimmerDirectAudioOverlayMixin.process_mm_data_async

    async def _wrapped_process_mm_data_async(self, image_data, input_text, request_obj, *args, **kwargs):
        if image_data and all(is_precomputed_audio_payload(x) for x in image_data):
            return await _mixin_process(self, image_data, input_text, request_obj, *args, **kwargs)
        return await _orig_process(self, image_data, input_text, request_obj, *args, **kwargs)

    MuseGlimmerMultimodalProcessor.process_mm_data_async = _wrapped_process_mm_data_async
    MuseGlimmerMultimodalProcessor._igor_direct_audio_overlay_installed = True
    print("[IgorDirectAudioOverlay] Active on MuseGlimmerMultimodalProcessor", flush=True)


def _install_prokv_e8p_arm() -> None:
    """Opt-in Table 232 PRO-KV + E8P-18b arm (strictly OFF unless KVDECK_PROKV_E8P=1)."""
    if os.environ.get("KVDECK_PROKV_E8P", "0").strip() != "1":
        return
    overlay_dir = os.environ.get("IGOR_OVERLAY_DIR", "/igor_overlay")
    if os.path.isdir(overlay_dir) and overlay_dir not in sys.path:
        sys.path.insert(0, overlay_dir)
    try:
        from prokv_e8p_arm import install_prokv_e8p_arm_if_opted_in

        install_prokv_e8p_arm_if_opted_in()
    except Exception:
        return


_install_igor_direct_audio_overlay()
_install_prokv_e8p_arm()
