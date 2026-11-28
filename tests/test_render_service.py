"""RenderService 的同步计算、缓存键、LRU、调度时序与会话编排测试。

异步时序测试使用可控的假渲染/加载函数，通过 threading.Event 与
asyncio.Event 建立确定的同步点，不依赖 sleep 或机器速度。
"""

import asyncio
import hashlib
import threading
import unittest
from io import BytesIO
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
from PIL import Image

from prismtune import render_service as rs
from prismtune.image.io import decode_image, encode_image
from prismtune.image.metrics import compute_image_metrics
from prismtune.image.pipeline import render_image
from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.parameter_mapping import to_render_params
from prismtune.render_service import (
    PREVIEW_CACHE_CAPACITY,
    InvalidImageError,
    PreviewResult,
    RenderService,
    SourceImages,
    compute_render_key,
    load_source,
    render_preview_sync,
)
from prismtune.session import ProjectSession

TIMEOUT = 10.0


def _rgb8(height: int = 32, width: int = 48, seed: int = 0) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack([x / width, y / height, np.full_like(x, 0.4)], axis=-1)
    image[:, width // 2 :, 2] = 0.7
    noise = np.random.default_rng(seed).normal(0.0, 0.03, image.shape)
    return np.rint(np.clip(image + noise, 0.0, 1.0) * 255.0).astype(np.uint8)


def _png(height: int = 32, width: int = 48, seed: int = 0) -> bytes:
    with BytesIO() as buffer:
        Image.fromarray(_rgb8(height, width, seed)).save(buffer, format="PNG")
        return buffer.getvalue()


_PREVIEW = (_rgb8(4, 6).astype(np.float32) / np.float32(255.0))
_PREVIEW.flags.writeable = False
_METRICS = compute_image_metrics(_PREVIEW)


def _fake_source(
    source_hash: str = "a" * 64, preview: np.ndarray = _PREVIEW
) -> SourceImages:
    return SourceImages(
        source_hash=source_hash,
        preview_source=preview,
        original_width=preview.shape[1],
        original_height=preview.shape[0],
        original_format="PNG",
        original_metrics=_METRICS,
    )


def _params(index: int) -> ImageParameters:
    """互不相同的参数，每个 index 对应一个不同的缓存键"""
    return ImageParameters(exposure=round(-3.0 + index * 0.05, 4))


class ControlledRender:
    """在线程中运行的假渲染：记录调用顺序，未放行前阻塞，可指定失败的键"""

    def __init__(self, *, blocked: bool = False) -> None:
        self.calls: list[str] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.fail_keys: set[str] = set()
        self.wrong_key = False
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()
        if not blocked:
            self.release.set()

    def __call__(self, source: SourceImages, params) -> PreviewResult:
        key = compute_render_key(source, params)
        with self._lock:
            self.calls.append(key)
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.started.set()
        try:
            if not self.release.wait(TIMEOUT):
                raise TimeoutError("测试未放行渲染")
            if key in self.fail_keys:
                raise ValueError("render failed")
            return PreviewResult(
                render_key="wrong" if self.wrong_key else key,
                webp=b"webp:" + key.encode(),
                metrics=_METRICS,
            )
        finally:
            with self._lock:
                self.running -= 1


def _key(source: SourceImages, parameters: ImageParameters) -> str:
    return compute_render_key(source, to_render_params(parameters))


class RenderKeyTests(unittest.TestCase):
    def test_key_is_deterministic_sha256_hex(self) -> None:
        source = _fake_source()
        key = _key(source, ImageParameters(exposure=0.5))

        self.assertEqual(key, _key(source, ImageParameters(exposure=0.5)))
        self.assertRegex(key, r"^[0-9a-f]{64}$")

    def test_equivalent_execution_parameters_share_key(self) -> None:
        source = _fake_source()
        from_json = ImageParameters.model_validate_json('{"exposure": 1, "gamma": 2}')

        self.assertEqual(
            _key(source, from_json),
            _key(source, ImageParameters(exposure=1.0, gamma=2.0)),
        )
        self.assertEqual(
            _key(source, ImageParameters()),
            compute_render_key(source, rs.RenderParams()),
        )

    def test_each_public_parameter_changes_key(self) -> None:
        source = _fake_source()
        neutral = _key(source, ImageParameters())
        for name, value in (
            ("exposure", 0.5),
            ("gamma", 1.5),
            ("denoising", 0.5),
            ("sharpening", 0.5),
        ):
            with self.subTest(name=name):
                changed = _key(source, ImageParameters(**{name: value}))
                self.assertNotEqual(changed, neutral)

    def test_source_identity_and_preview_size_are_part_of_key(self) -> None:
        parameters = ImageParameters(exposure=0.5)
        base = _key(_fake_source("a" * 64), parameters)
        larger = (_rgb8(8, 12).astype(np.float32) / np.float32(255.0))

        self.assertEqual(base, _key(_fake_source("a" * 64), parameters))
        self.assertNotEqual(base, _key(_fake_source("b" * 64), parameters))
        self.assertNotEqual(base, _key(_fake_source("a" * 64, larger), parameters))

    def test_encoding_and_pipeline_version_are_part_of_key(self) -> None:
        source = _fake_source()
        parameters = ImageParameters(exposure=0.5)
        base = _key(source, parameters)

        for change in ({"quality": 81}, {"method": 6}):
            changed = MappingProxyType(dict(rs.PREVIEW_ENCODING) | change)
            with self.subTest(change=change), patch.object(
                rs, "PREVIEW_ENCODING", changed
            ):
                self.assertNotEqual(_key(source, parameters), base)
        with patch.object(rs, "PIPELINE_VERSION", rs.PIPELINE_VERSION + 1):
            self.assertNotEqual(_key(source, parameters), base)
        self.assertEqual(_key(source, parameters), base)

    def test_preview_encoding_uses_shared_webp_method(self) -> None:
        self.assertEqual(rs.PREVIEW_ENCODING["method"], rs.WEBP_METHOD)
        self.assertEqual(rs.PREVIEW_ENCODING["format"], "WEBP")

    def test_preview_encoding_is_read_only(self) -> None:
        with self.assertRaises(TypeError):
            rs.PREVIEW_ENCODING["quality"] = 50  # type: ignore[index]
        self.assertEqual(rs.PREVIEW_ENCODING["quality"], 80)


class SyncFunctionTests(unittest.TestCase):
    def test_load_source_builds_readonly_preview_and_original_metrics(self) -> None:
        data = _png(32, 48)

        source = load_source(data)

        self.assertEqual(source.source_hash, hashlib.sha256(data).hexdigest())
        self.assertEqual((source.original_width, source.original_height), (48, 32))
        self.assertEqual(source.original_format, "PNG")
        self.assertEqual(source.preview_source.shape, (32, 48, 3))
        self.assertEqual(source.preview_source.dtype, np.float32)
        np.testing.assert_array_equal(source.preview_source, decode_image(data))
        self.assertFalse(source.preview_source.flags.writeable)
        with self.assertRaises(ValueError):
            source.preview_source[0, 0, 0] = 0.0
        self.assertEqual(
            source.original_metrics, compute_image_metrics(source.preview_source)
        )

    def test_load_source_downscales_and_keeps_original_dimensions(self) -> None:
        source = load_source(_png(32, 48), max_width=12, max_height=12)

        self.assertEqual(source.preview_source.shape, (8, 12, 3))
        self.assertEqual((source.original_width, source.original_height), (48, 32))

    def test_default_preview_limit_is_1024(self) -> None:
        self.assertEqual((rs.PREVIEW_MAX_WIDTH, rs.PREVIEW_MAX_HEIGHT), (1024, 1024))

    def test_load_source_rejects_invalid_data(self) -> None:
        with self.assertRaises(ValueError):
            load_source(b"not an image")
        with self.assertRaises(TypeError):
            load_source(bytearray(_png()))  # type: ignore[arg-type]

    def test_only_decode_failures_become_invalid_image_errors(self) -> None:
        with self.assertRaises(InvalidImageError) as decoded:
            load_source(b"not an image")
        self.assertIsInstance(decoded.exception.__cause__, ValueError)
        self.assertIn("无法解码", str(decoded.exception.__cause__))

        with self.assertRaises(TypeError) as wrong_type:
            load_source(bytearray(_png()))  # type: ignore[arg-type]
        self.assertNotIsInstance(wrong_type.exception, InvalidImageError)

        for target in ("prepare_preview_source", "compute_image_metrics"):
            with (
                self.subTest(target=target),
                patch.object(rs, target, side_effect=ValueError("bug")),
                self.assertRaises(ValueError) as internal,
            ):
                load_source(_png())
            self.assertNotIsInstance(internal.exception, InvalidImageError)

    def test_render_preview_sync_matches_pipeline_metrics_and_encoding(self) -> None:
        source = load_source(_png())
        before = source.preview_source.copy()
        params = to_render_params(
            ImageParameters(exposure=0.4, gamma=1.3, denoising=0.5, sharpening=0.3)
        )

        result = render_preview_sync(source, params)
        rendered = render_image(source.preview_source, params)

        self.assertEqual(result.render_key, compute_render_key(source, params))
        self.assertEqual(result.metrics, compute_image_metrics(rendered))
        self.assertEqual(
            result.webp,
            encode_image(rendered, format="WEBP", quality=80, lossless=False),
        )
        with Image.open(BytesIO(result.webp)) as preview:
            self.assertEqual((preview.format, preview.size), ("WEBP", (48, 32)))
        np.testing.assert_array_equal(source.preview_source, before)

    def test_render_preview_sync_is_deterministic(self) -> None:
        source = load_source(_png())
        params = to_render_params(ImageParameters(denoising=0.4, sharpening=0.4))

        self.assertEqual(
            render_preview_sync(source, params), render_preview_sync(source, params)
        )

    def test_neutral_preview_metrics_equal_original_metrics(self) -> None:
        source = load_source(_png())

        result = render_preview_sync(source, to_render_params(ImageParameters()))

        self.assertEqual(result.metrics, source.original_metrics)


async def _wait_thread_event(event: threading.Event) -> None:
    if not await asyncio.to_thread(event.wait, TIMEOUT):
        raise TimeoutError("等待线程事件超时")


class AsyncServiceTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.render = ControlledRender()
        self.service = RenderService(render=self.render)
        self.source = _fake_source()

    async def asyncTearDown(self) -> None:
        self.render.release.set()
        await asyncio.wait_for(self.service.aclose(), TIMEOUT)

    def submit(self, parameters: ImageParameters):
        return self.service.submit(self.source, parameters)

    async def wait(self, awaitable):
        return await asyncio.wait_for(awaitable, TIMEOUT)


class CacheTests(AsyncServiceTestCase):
    async def test_cache_hit_returns_completed_future_without_rendering(self) -> None:
        first = await self.wait(self.submit(_params(1)))
        hit = self.submit(_params(1))

        self.assertTrue(hit.done())
        self.assertIs(hit.result(), first)
        self.assertEqual(len(self.render.calls), 1)

    async def test_capacity_and_least_recently_used_eviction(self) -> None:
        for index in range(PREVIEW_CACHE_CAPACITY):
            await self.wait(self.submit(_params(index)))
        await self.wait(self.submit(_params(0)))
        await self.wait(self.submit(_params(PREVIEW_CACHE_CAPACITY)))

        keys = self.service.cache_keys
        self.assertEqual(len(keys), PREVIEW_CACHE_CAPACITY)
        self.assertNotIn(_key(self.source, _params(1)), keys)
        self.assertIn(_key(self.source, _params(0)), keys)
        self.assertEqual(keys[-1], _key(self.source, _params(PREVIEW_CACHE_CAPACITY)))

        await self.wait(self.submit(_params(1)))
        self.assertEqual(len(self.render.calls), PREVIEW_CACHE_CAPACITY + 2)

    async def test_results_are_reused_across_revisions_and_sources(self) -> None:
        same_bytes_again = _fake_source("a" * 64)
        other_image = _fake_source("b" * 64)

        await self.wait(self.submit(_params(3)))
        reused = await self.wait(self.service.submit(same_bytes_again, _params(3)))
        other = await self.wait(self.service.submit(other_image, _params(3)))

        self.assertEqual(len(self.render.calls), 2)
        self.assertNotEqual(reused.render_key, other.render_key)

    async def test_invalid_constructor_limits_and_source_are_rejected(self) -> None:
        for name in ("capacity", "max_width", "max_height"):
            for value, error in ((0, ValueError), (-1, ValueError), (True, TypeError)):
                with self.subTest(name=name, value=value), self.assertRaises(error):
                    RenderService(**{name: value})
            with self.subTest(name=name, value=1.5), self.assertRaises(TypeError):
                RenderService(**{name: 1.5})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.service.submit(object(), ImageParameters())  # type: ignore[arg-type]


class PreviewSchedulingTests(AsyncServiceTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.render.release.clear()

    async def start_blocked(self, parameters: ImageParameters):
        future = self.submit(parameters)
        await _wait_thread_event(self.render.started)
        return future

    async def test_same_key_requests_share_one_computation(self) -> None:
        first = await self.start_blocked(_params(1))
        second = self.submit(_params(1))
        self.render.release.set()

        results = await self.wait(asyncio.gather(first, second))

        self.assertIs(results[0], results[1])
        self.assertEqual(self.render.calls, [_key(self.source, _params(1))])

    async def test_superseded_requests_skip_and_latest_runs(self) -> None:
        running = await self.start_blocked(_params(1))
        stale = [self.submit(_params(index)) for index in (2, 3, 4)]
        latest = self.submit(_params(5))
        self.render.release.set()

        results = await self.wait(asyncio.gather(running, *stale, latest))

        self.assertIsNotNone(results[0])
        self.assertEqual(results[1:4], [None, None, None])
        self.assertEqual(results[4].render_key, _key(self.source, _params(5)))
        self.assertEqual(
            self.render.calls,
            [_key(self.source, _params(1)), _key(self.source, _params(5))],
        )
        self.assertIn(_key(self.source, _params(1)), self.service.cache_keys)

    async def test_latest_cache_hit_returns_immediately_and_drops_pending(self) -> None:
        self.render.release.set()
        cached = await self.wait(self.submit(_params(9)))
        self.render.release.clear()
        self.render.started.clear()

        running = await self.start_blocked(_params(1))
        pending = self.submit(_params(2))
        hit = self.submit(_params(9))
        self.assertTrue(hit.done())
        self.assertIs(hit.result(), cached)
        self.render.release.set()

        self.assertIsNotNone(await self.wait(running))
        self.assertIsNone(await self.wait(pending))
        self.assertNotIn(_key(self.source, _params(2)), self.render.calls)

    async def test_latest_equal_to_running_key_joins_and_drops_pending(self) -> None:
        running = await self.start_blocked(_params(1))
        pending = self.submit(_params(2))
        again = self.submit(_params(1))
        self.render.release.set()

        gathered = asyncio.gather(running, pending, again)
        first, skipped, joined = await self.wait(gathered)

        self.assertIs(first, joined)
        self.assertIsNone(skipped)
        self.assertEqual(self.render.calls, [_key(self.source, _params(1))])

    async def test_burst_of_submissions_renders_only_first_and_last(self) -> None:
        running = await self.start_blocked(_params(0))
        burst = [self.submit(_params(index)) for index in range(1, 51)]
        self.render.release.set()

        results = await self.wait(asyncio.gather(running, *burst))

        self.assertEqual(sum(result is not None for result in results), 2)
        self.assertEqual(len(self.render.calls), 2)
        self.assertEqual(self.render.max_running, 1)

    async def test_cancelled_waiter_does_not_cancel_computation(self) -> None:
        future = await self.start_blocked(_params(1))
        waiter = asyncio.ensure_future(future)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter

        later = self.submit(_params(1))
        self.render.release.set()

        result = await self.wait(later)
        self.assertEqual(result.render_key, _key(self.source, _params(1)))
        self.assertEqual(len(self.render.calls), 1)

    async def test_slot_is_held_until_thread_finishes_even_if_task_cancelled(
        self,
    ) -> None:
        await self.start_blocked(_params(1))
        task = self.service._inflight[_key(self.source, _params(1))]
        task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        next_request = self.submit(_params(2))

        self.assertTrue(self.service._preview_slot.locked())
        self.assertEqual(len(self.render.calls), 1)
        self.render.release.set()

        with self.assertRaises(asyncio.CancelledError):
            await self.wait(asyncio.shield(task))
        result = await self.wait(next_request)
        self.assertEqual(result.render_key, _key(self.source, _params(2)))
        self.assertEqual(self.render.max_running, 1)

    async def test_failure_clears_inflight_and_service_recovers(self) -> None:
        self.render.release.set()
        self.render.fail_keys.add(_key(self.source, _params(1)))

        with self.assertRaisesRegex(ValueError, "render failed"):
            await self.wait(self.submit(_params(1)))
        self.assertEqual(self.service._inflight, {})

        result = await self.wait(self.submit(_params(2)))
        self.assertEqual(result.render_key, _key(self.source, _params(2)))

    async def test_mismatched_result_key_is_rejected_and_not_cached(self) -> None:
        self.render.release.set()
        self.render.wrong_key = True

        with self.assertRaisesRegex(RuntimeError, "缓存键"):
            await self.wait(self.submit(_params(1)))
        self.assertEqual(self.service.cache_keys, ())

    async def test_aclose_waits_for_running_and_skips_pending(self) -> None:
        running = await self.start_blocked(_params(1))
        pending = self.submit(_params(2))
        closing = asyncio.ensure_future(self.service.aclose())
        await asyncio.sleep(0)
        self.assertFalse(closing.done())

        with self.assertRaises(RuntimeError):
            self.submit(_params(3))
        self.render.release.set()
        await self.wait(closing)

        self.assertIsNotNone(await self.wait(running))
        self.assertIsNone(await self.wait(pending))
        self.assertEqual(len(self.render.calls), 1)


class ControlledLoad:
    def __init__(self) -> None:
        self.calls: list[bytes] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def __call__(self, data: bytes, *, max_width: int, max_height: int) -> SourceImages:
        with self._lock:
            self.calls.append(data)
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.started.set()
        try:
            if not self.release.wait(TIMEOUT):
                raise TimeoutError("测试未放行加载")
            if data == b"bad":
                raise ValueError("cannot decode")
            return _fake_source(hashlib.sha256(data).hexdigest())
        finally:
            with self._lock:
                self.running -= 1


class LoadSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.loader = ControlledLoad()
        self.service = RenderService(load=self.loader, max_width=640, max_height=480)

    async def asyncTearDown(self) -> None:
        self.loader.release.set()
        await asyncio.wait_for(self.service.aclose(), TIMEOUT)

    async def test_one_decode_at_a_time_and_superseded_loads_skip(self) -> None:
        first = asyncio.ensure_future(self.service.load(b"one"))
        await _wait_thread_event(self.loader.started)
        second = asyncio.ensure_future(self.service.load(b"two"))
        third = asyncio.ensure_future(self.service.load(b"three"))
        await asyncio.sleep(0)
        self.loader.release.set()

        results = await asyncio.wait_for(asyncio.gather(first, second, third), TIMEOUT)

        self.assertIsNotNone(results[0])
        self.assertIsNone(results[1])
        self.assertEqual(results[2].source_hash, hashlib.sha256(b"three").hexdigest())
        self.assertEqual(self.loader.calls, [b"one", b"three"])
        self.assertEqual(self.loader.max_running, 1)

    async def test_load_receives_service_preview_limits(self) -> None:
        received: dict[str, int] = {}

        def loader(data: bytes, *, max_width: int, max_height: int) -> SourceImages:
            received.update(max_width=max_width, max_height=max_height)
            return _fake_source()

        service = RenderService(load=loader, max_width=640, max_height=480)
        await asyncio.wait_for(service.load(b"x"), TIMEOUT)
        await service.aclose()
        self.assertEqual(received, {"max_width": 640, "max_height": 480})

    async def test_load_error_propagates_and_service_recovers(self) -> None:
        self.loader.release.set()

        with self.assertRaisesRegex(ValueError, "cannot decode"):
            await asyncio.wait_for(self.service.load(b"bad"), TIMEOUT)
        self.assertIsNotNone(await asyncio.wait_for(self.service.load(b"ok"), TIMEOUT))

    async def test_cancelled_load_waiter_keeps_slot_until_decode_finishes(self) -> None:
        waiter = asyncio.ensure_future(self.service.load(b"one"))
        await _wait_thread_event(self.loader.started)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter

        self.assertTrue(self.service._load_slot.locked())
        following = asyncio.ensure_future(self.service.load(b"two"))
        await asyncio.sleep(0)
        self.assertEqual(self.loader.calls, [b"one"])
        self.loader.release.set()

        self.assertIsNotNone(await asyncio.wait_for(following, TIMEOUT))
        self.assertEqual(self.loader.max_running, 1)

    async def test_aclose_waits_for_running_load_and_skips_pending(self) -> None:
        running = asyncio.ensure_future(self.service.load(b"one"))
        await _wait_thread_event(self.loader.started)
        pending = asyncio.ensure_future(self.service.load(b"two"))
        await asyncio.sleep(0)
        closing = asyncio.ensure_future(self.service.aclose())
        await asyncio.sleep(0)
        self.assertFalse(closing.done())

        self.loader.release.set()
        await asyncio.wait_for(closing, TIMEOUT)

        # 关闭前已开始的解码正常完成并返回结果；排队中的加载不再解码
        self.assertIsNotNone(await asyncio.wait_for(running, TIMEOUT))
        self.assertIsNone(await asyncio.wait_for(pending, TIMEOUT))
        self.assertEqual(self.loader.calls, [b"one"])

    async def test_load_and_submit_after_close_are_rejected(self) -> None:
        await asyncio.wait_for(self.service.aclose(), TIMEOUT)

        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            await self.service.load(b"late")
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.service.submit(_fake_source(), ImageParameters())
        self.assertEqual(self.loader.calls, [])

    async def test_aclose_is_idempotent(self) -> None:
        self.loader.release.set()
        await asyncio.wait_for(self.service.load(b"one"), TIMEOUT)

        await asyncio.wait_for(self.service.aclose(), TIMEOUT)
        await asyncio.wait_for(self.service.aclose(), TIMEOUT)

        self.assertEqual(self.service._tasks, set())


class SessionOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    """真实 RenderService + ProjectSession 的提交、渲染与安装编排"""

    async def asyncSetUp(self) -> None:
        self.session = ProjectSession()
        self.service = RenderService(max_width=24, max_height=24)

    async def asyncTearDown(self) -> None:
        await asyncio.wait_for(self.service.aclose(), TIMEOUT)

    async def upload(self, data: bytes):
        ticket = self.session.begin_upload()
        source = await asyncio.wait_for(self.service.load(data), TIMEOUT)
        snapshot = self.session.accept_source(ticket, source)
        future = self.service.submit(source, snapshot.current_parameters)
        return snapshot, future

    async def install(self, snapshot, future) -> bool:
        result = await asyncio.wait_for(future, TIMEOUT)
        return result is not None and self.session.install_preview(
            snapshot.revision, result
        )

    def commit(self, **parameters: float):
        snapshot = self.session.commit(
            ParameterUpdate(
                expected_revision=self.session.snapshot.revision, parameters=parameters
            )
        )
        source = self.session.source_images
        future = self.service.submit(source, snapshot.current_parameters)
        return snapshot, future

    async def test_upload_then_rapid_commits_end_on_latest_parameters(self) -> None:
        uploaded = await self.upload(_png())
        self.assertTrue(await self.install(*uploaded))
        version_after_upload = self.session.preview_state.preview_version

        requests = [self.commit(exposure=value) for value in (0.25, 0.5, 0.75, 1.0)]
        installed = [await self.install(*request) for request in requests]

        state = self.session.preview_state
        last_snapshot = requests[-1][0]
        self.assertEqual(installed, [False, False, False, True])
        self.assertEqual(state.rendered_revision, last_snapshot.revision)
        self.assertEqual(
            state.render_key,
            _key(self.session.source_images, ImageParameters(exposure=1.0)),
        )
        self.assertEqual(state.preview_version, version_after_upload + 1)

    async def test_undo_reuses_cached_preview_with_new_revision(self) -> None:
        await self.install(*await self.upload(_png()))
        first = self.commit(sharpening=0.5)
        await self.install(*first)
        await self.install(*self.commit(sharpening=1.0))

        undone = self.session.undo(
            RevisionRequest(expected_revision=self.session.snapshot.revision)
        )
        source = self.session.source_images
        future = self.service.submit(source, undone.current_parameters)

        self.assertTrue(future.done())
        self.assertTrue(await self.install(undone, future))
        self.assertEqual(
            self.session.preview_state.render_key,
            _key(self.session.source_images, ImageParameters(sharpening=0.5)),
        )
        self.assertEqual(self.session.preview_state.rendered_revision, undone.revision)

    async def test_result_for_old_image_cannot_install_after_new_upload(self) -> None:
        await self.install(*await self.upload(_png(seed=1)))
        old_snapshot, old_future = self.commit(gamma=1.5)
        new_snapshot, new_future = await self.upload(_png(seed=2))

        # 旧请求在新图加载前已开始计算，结果真实存在，只是不能再安装
        old_result = await asyncio.wait_for(old_future, TIMEOUT)
        self.assertIsNotNone(old_result)
        installed = self.session.install_preview(old_snapshot.revision, old_result)
        self.assertFalse(installed)
        self.assertTrue(await self.install(new_snapshot, new_future))
        self.assertEqual(
            self.session.preview_state.render_key,
            _key(self.session.source_images, ImageParameters()),
        )

    async def test_stale_upload_ticket_cannot_replace_latest_image(self) -> None:
        slow_ticket = self.session.begin_upload()
        slow_source = await asyncio.wait_for(self.service.load(_png(seed=3)), TIMEOUT)
        latest = await self.upload(_png(seed=4))

        self.assertIsNone(self.session.accept_source(slow_ticket, slow_source))
        self.assertEqual(
            self.session.source_images.source_hash,
            hashlib.sha256(_png(seed=4)).hexdigest(),
        )
        self.assertTrue(await self.install(*latest))



class SameImageStaleResultTests(unittest.IsolatedAsyncioTestCase):
    """同一张图片上，正在计算的旧结果完成后必须被会话拒绝，不能覆盖新结果"""

    async def asyncSetUp(self) -> None:
        self.render = ControlledRender(blocked=True)
        self.service = RenderService(render=self.render)
        self.session = ProjectSession()
        ticket = self.session.begin_upload()
        snapshot = self.session.accept_source(ticket, _fake_source())
        self.base_revision = snapshot.revision

    async def asyncTearDown(self) -> None:
        self.render.release.set()
        await asyncio.wait_for(self.service.aclose(), TIMEOUT)

    def commit(self, **parameters: float):
        snapshot = self.session.commit(
            ParameterUpdate(
                expected_revision=self.session.snapshot.revision, parameters=parameters
            )
        )
        source = self.session.source_images
        return snapshot, self.service.submit(source, snapshot.current_parameters)

    async def test_computed_old_result_is_rejected_and_newer_installs(self) -> None:
        old_snapshot, old_future = self.commit(exposure=0.5)
        await _wait_thread_event(self.render.started)
        new_snapshot, new_future = self.commit(exposure=1.0)
        self.render.release.set()

        old_result = await asyncio.wait_for(old_future, TIMEOUT)
        new_result = await asyncio.wait_for(new_future, TIMEOUT)

        self.assertIsNotNone(old_result)
        installed = self.session.install_preview(old_snapshot.revision, old_result)
        self.assertFalse(installed)
        self.assertIsNone(self.session.preview_state.result)
        self.assertTrue(self.session.install_preview(new_snapshot.revision, new_result))
        state = self.session.preview_state
        self.assertEqual(state.rendered_revision, new_snapshot.revision)
        self.assertEqual(
            state.render_key, _key(_fake_source(), ImageParameters(exposure=1.0))
        )
        self.assertEqual(state.preview_version, 1)
        self.assertEqual(len(self.render.calls), 2)

    async def test_late_old_result_cannot_overwrite_newer_result(self) -> None:
        old_snapshot, old_future = self.commit(exposure=0.5)
        await _wait_thread_event(self.render.started)
        new_snapshot, new_future = self.commit(exposure=1.0)
        self.render.release.set()
        new_result = await asyncio.wait_for(new_future, TIMEOUT)
        self.assertTrue(self.session.install_preview(new_snapshot.revision, new_result))
        current_state = self.session.preview_state

        old_result = await asyncio.wait_for(old_future, TIMEOUT)

        installed = self.session.install_preview(old_snapshot.revision, old_result)
        self.assertFalse(installed)
        self.assertIs(self.session.preview_state, current_state)


if __name__ == "__main__":
    unittest.main()
