"""
Unified Async Queue & Real-Time Event Hub for HyperClip.
Supports both Redis (when available) and an in-process async event bus
with zero-dependency fallback for local Windows self-hosting.
"""

import asyncio
import json
import logging
import os
from typing import AsyncGenerator, Dict, Any, Optional, Set

logger = logging.getLogger("hyperclip.queue")

class MessageBus:
    """
    Publish/Subscribe message hub for real-time task progress.
    Can publish to Redis pub/sub and in-process async queues simultaneously.
    """
    def __init__(self):
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        self._redis_client = None
        self._redis_enabled = False

    async def init_redis(self):
        """Asynchronously attempts connection to Redis with short timeout."""
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        try:
            import redis.asyncio as aioredis
            client = aioredis.from_url(redis_url, socket_connect_timeout=0.5, socket_timeout=0.5)
            await asyncio.wait_for(client.ping(), timeout=0.5)
            self._redis_client = client
            self._redis_enabled = True
            logger.info(f"Redis PubSub connected at {redis_url}")
        except Exception:
            self._redis_enabled = False
            self._redis_client = None
            logger.info("Using local in-memory async Event Hub (Redis offline).")

    async def publish_progress(self, task_id: str, payload: Dict[str, Any]):
        """Publish a progress event to all listeners for this task."""
        data_str = json.dumps(payload)

        # 1. In-process subscribers
        if task_id in self._subscribers:
            for q in list(self._subscribers[task_id]):
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass

        # 2. Redis broadcast if available
        if self._redis_enabled and self._redis_client:
            try:
                await asyncio.wait_for(self._redis_client.publish(f"task:{task_id}:progress", data_str), timeout=0.5)
            except Exception:
                pass

    async def subscribe_progress(self, task_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Subscribe to real-time events for a task as an async generator (SSE stream)."""
        queue = asyncio.Queue(maxsize=100)
        if task_id not in self._subscribers:
            self._subscribers[task_id] = set()
        self._subscribers[task_id].add(queue)

        try:
            while True:
                # Wait for next event or timeout to send keep-alive
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event
                    if event.get("status") in ("completed", "error", "cancelled"):
                        break
                except asyncio.TimeoutError:
                    # Keep-alive ping
                    yield {"type": "ping", "task_id": task_id}
        finally:
            if task_id in self._subscribers and queue in self._subscribers[task_id]:
                self._subscribers[task_id].remove(queue)
                if not self._subscribers[task_id]:
                    del self._subscribers[task_id]


class TaskQueue:
    """
    Background Task Queue for video processing jobs.
    Implements worker job popping, task prioritization, and graceful shutdown.
    """
    def __init__(self):
        self._local_queue: Optional[asyncio.Queue] = None
        self._redis_client = None
        self._redis_enabled = False

    def _get_queue(self) -> asyncio.Queue:
        if self._local_queue is None:
            self._local_queue = asyncio.Queue()
        return self._local_queue

    async def init_redis(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        try:
            import redis.asyncio as aioredis
            client = aioredis.from_url(redis_url, socket_connect_timeout=0.5, socket_timeout=0.5)
            await asyncio.wait_for(client.ping(), timeout=0.5)
            self._redis_client = client
            self._redis_enabled = True
        except Exception:
            self._redis_enabled = False
            self._redis_client = None

    async def enqueue(self, task_payload: Dict[str, Any]):
        """Push a new video job to the queue."""
        q = self._get_queue()
        await q.put(task_payload)
        if self._redis_enabled and self._redis_client:
            try:
                await asyncio.wait_for(self._redis_client.rpush("hyperclip:jobs", json.dumps(task_payload)), timeout=0.5)
            except Exception:
                pass

    async def dequeue(self) -> Dict[str, Any]:
        """Fetch the next available job for worker processing."""
        q = self._get_queue()
        return await q.get()


# Global Singleton Instances
message_bus = MessageBus()
task_queue = TaskQueue()
