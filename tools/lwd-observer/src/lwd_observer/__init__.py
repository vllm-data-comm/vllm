"""General plugin. The default path does not import vLLM or start threads."""

import os


def register():
    if not os.getenv("LWD_OBSERVER_DIR"):
        return
    try:
        from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
            LwdCloudDPEngineCore,
            LwdCloudEngineCore,
        )

        from .capture import install

        for cls in (LwdCloudEngineCore, LwdCloudDPEngineCore):
            install(cls)
    except Exception:
        import logging

        logging.getLogger(__name__).exception(
            "LWD observer unavailable; inference unchanged"
        )
