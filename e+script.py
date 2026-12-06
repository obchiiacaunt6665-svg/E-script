from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import signal
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Coroutine, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eplus.engine")


# ---------------------------------------------------------------------------
# 1. Кольцевой буфер телеметрии и расчёт перцентилей (p50 / p95 / p99)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class LatencySample:
    operation: str
    duration_ms: float
    ok: bool
    timestamp: float = field(default_factory=time.monotonic)


class TelemetryRingBuffer:
    def __init__(self, capacity: int = 4096) -> None:
        self._buffer: deque[LatencySample] = deque(maxlen=capacity)

    def record(self, operation: str, duration_ms: float, ok: bool) -> None:
        self._buffer.append(LatencySample(operation=operation, duration_ms=duration_ms, ok=ok))

    def summary(self, operation: str | None = None) -> dict[str, Any]:
        samples = [
            s.duration_ms
            for s in self._buffer
            if operation is None or s.operation == operation
        ]
        total = len(samples)
        if total == 0:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "error_rate": 0.0}

        errors = sum(
            1
            for s in self._buffer
            if (operation is None or s.operation == operation) and not s.ok
        )
        ordered = sorted(samples)

        def pct(p: float) -> float:
            idx = min(total - 1, max(0, math.ceil(p * total) - 1))
            return round(ordered[idx], 3)

        return {
            "count": total,
            "p50_ms": pct(0.50),
            "p95_ms": pct(0.95),
            "p99_ms": pct(0.99),
            "error_rate": round(errors / total, 4),
        }


# ---------------------------------------------------------------------------
# 2. Single-Flight: коалесинг дублирующих конкурентных вычислений
# ---------------------------------------------------------------------------
class SingleFlight(Generic[T]):
    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Future[T]] = {}
        self._guard = asyncio.Lock()

    async def do(self, key: str, fn: Callable[[], Coroutine[Any, Any, T]]) -> T:
        async with self._guard:
            existing = self._inflight.get(key)
            if existing is not None:
                return await asyncio.shield(existing)

            loop = asyncio.get_running_loop()
            fut: asyncio.Future[T] = loop.create_future()
            self._inflight[key] = fut

        try:
            result = await fn()
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        else:
            if not fut.done():
                fut.set_result(result)
            return result
        finally:
            async with self._guard:
                if self._inflight.get(key) is fut:
                    del self._inflight[key]


# ---------------------------------------------------------------------------
# 3. Контракт плагинов и микроядро с контролем backpressure
# ---------------------------------------------------------------------------
class ComputePlugin(ABC):
    name: str
    version: str

    @abstractmethod
    async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class HashingPipelinePlugin(ComputePlugin):
    name = "hashing_pipeline"
    version = "1.4.0-eplus"

    async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw = str(payload.get("data", "")).encode("utf-8")
        rounds = int(payload.get("rounds", 3))
        # Имитация CPU-нагрузки в отдельном потоке, чтобы не блокировать event loop
        digest = await asyncio.to_thread(self._pbkdf2_chain, raw, rounds)
        return {"plugin": self.name, "digest": digest, "rounds": rounds}

    @staticmethod
    def _pbkdf2_chain(data: bytes, rounds: int) -> str:
        acc = data
        for _ in range(max(1, rounds)):
            acc = hashlib.blake2b(acc, digest_size=32).digest()
        return acc.hex()


class MicrokernelEngine:
    def __init__(self, max_concurrency: int = 16, telemetry_capacity: int = 8192) -> None:
        self._plugins: dict[str, ComputePlugin] = {}
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._single_flight: SingleFlight[dict[str, Any]] = SingleFlight()
        self._telemetry = TelemetryRingBuffer(capacity=telemetry_capacity)
        self._stop_event = asyncio.Event()

    def register(self, plugin: ComputePlugin) -> None:
        self._plugins[plugin.name] = plugin
        logger.info("Зарегистрирован плагин '%s' v%s", plugin.name, plugin.version)

    def unregister(self, name: str) -> None:
        if self._plugins.pop(name, None) is not None:
            logger.warning("Плагин '%s' выгружен", name)

    async def dispatch(self, plugin_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._stop_event.is_set():
            raise RuntimeError("Движок находится в режиме остановки")

        plugin = self._plugins.get(plugin_name)
        if plugin is None:
            raise KeyError(f"Плагин '{plugin_name}' не найден")

        dedup_key = f"{plugin_name}:{hashlib.sha256(repr(sorted(payload.items())).encode()).hexdigest()}"

        async def _run_guarded() -> dict[str, Any]:
            async with self._semaphore:
                start = time.perf_counter()
                ok = False
                try:
                    result = await asyncio.wait_for(plugin.execute(payload), timeout=5.0)
                    ok = True
                    return result
                finally:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    self._telemetry.record(plugin_name, elapsed_ms, ok)

        return await self._single_flight.do(dedup_key, _run_guarded)

    def metrics(self, plugin_name: str | None = None) -> dict[str, Any]:
        return self._telemetry.summary(plugin_name)

    def request_shutdown(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# 4. Нагрузочный прогон с TaskGroup и обработкой сигналов ОС
# ---------------------------------------------------------------------------
async def run_benchmark(engine: MicrokernelEngine) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, engine.request_shutdown)
        except NotImplementedError:
            # На Windows add_signal_handler может не поддерживаться для части сигналов
            pass

    logger.info("Запуск нагрузочного прогона (120 конкурентных задач, часть — дубликаты)...")
    t0 = time.perf_counter()

    async with asyncio.TaskGroup() as tg:
        tasks = [
            tg.create_task(
                engine.dispatch(
                    "hashing_pipeline",
                    # 10 уникальных ключей на 120 запросов -> проверка Single-Flight
                    {"data": f"payload-{i % 10}", "rounds": 25},
                )
            )
            for i in range(120)
        ]

    elapsed = time.perf_counter() - t0
    results = [task.result() for task in tasks]
    logger.info(
        "Готово за %.3fs | выполнено ответов: %d | метрики: %s",
        elapsed,
        len(results),
        engine.metrics("hashing_pipeline"),
    )


def main() -> None:
    engine = MicrokernelEngine(max_concurrency=8)
    engine.register(HashingPipelinePlugin())
    try:
        asyncio.run(run_benchmark(engine))
    except KeyboardInterrupt:
        logger.warning("Прервано пользователем")
        sys.exit(130)


if __name__ == "__main__":
    main()
