# -*- coding: utf-8 -*-
"""Vast.ai Serverless PyWorker 入口配置。

将 Vast.ai Serverless 调度流量安全转发至本容器内的 model_server.py (127.0.0.1:8000)。
单卡 GPU 严格串行排队（allow_parallel_requests=False），防止显存溢出。
"""
from __future__ import annotations

import os
from vastai import (  # type: ignore[import-not-found]
    BenchmarkConfig,
    HandlerConfig,
    LogActionConfig,
    Worker,
    WorkerConfig,
)

MODEL_SERVER_URL = os.environ.get("MODEL_SERVER_URL", "http://127.0.0.1")
MODEL_SERVER_PORT = int(os.environ.get("MODEL_SERVER_PORT", "8000"))
MODEL_LOG_FILE = os.environ.get("MODEL_LOG_FILE", "/var/log/oneroll_model_server.log")
os.environ.setdefault("WORKER_PORT", "3000")


def _lipsync_workload(payload: dict) -> float:
    """估算单次口型推理负载权重（供 Vast.ai Serverless 自动扩缩容参考）。"""
    steps = float(payload.get("inference_steps", 20))
    duration_sec = float(payload.get("duration_sec", 60))
    return max(1.0, (duration_sec / 60.0) * (steps / 20.0) * 100.0)


def build_config() -> WorkerConfig:
    handlers = [
        HandlerConfig(
            route="/api/lipsync",
            healthcheck="/health",
            allow_parallel_requests=False,
            max_queue_time=300.0,
            workload_calculator=_lipsync_workload,
            benchmark_config=BenchmarkConfig(
                # 默认跳过启动期合成压测，避免每次冷启动额外计费
                runs=0,
            ),
        ),
    ]

    log_action_config = LogActionConfig(
        on_load=["[model_server] listening on"],
        on_error=["Traceback (most recent call last):", "CUDA out of memory"],
    )

    return WorkerConfig(
        model_server_url=MODEL_SERVER_URL,
        model_server_port=MODEL_SERVER_PORT,
        model_log_file=MODEL_LOG_FILE,
        handlers=handlers,
        log_action_config=log_action_config,
    )


if __name__ == "__main__":
    Worker(build_config()).run()
