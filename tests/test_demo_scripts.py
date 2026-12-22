"""Image IO 与预览演示脚本的可复现运行测试，只使用合成图像和临时目录。"""

import errno
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import imagecodecs
import numpy as np
from PIL import Image, features

from prismtune.image.io import OUTPUT_FORMATS, decode_image, encode_image
from scripts import demo_image_io, demo_preview

WEBP_AVAILABLE = features.check("webp")


@unittest.skipUnless(WEBP_AVAILABLE, "Pillow build has no WebP support")
class DemoPreviewTests(unittest.TestCase):
    def test_synthetic_preview_writes_decodable_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output_dir = Path(directory) / "preview"
            demo_preview.main(
                ["--synthetic", "--output-dir", str(output_dir), "--max-width", "240"]
            )

            for name in ("before.webp", "after.webp", "comparison.png"):
                with self.subTest(name=name):
                    self.assertTrue((output_dir / name).is_file())
            before, _ = decode_image((output_dir / "before.webp").read_bytes())
            after, _ = decode_image((output_dir / "after.webp").read_bytes())

        self.assertEqual(before.shape, (160, 240, 3))
        self.assertEqual(after.shape, before.shape)
        self.assertGreater(float(np.abs(after - before).max()), 1e-3)

    def test_synthetic_image_is_deterministic_and_valid(self) -> None:
        first = demo_preview.synthetic_image()

        np.testing.assert_array_equal(first, demo_preview.synthetic_image())
        self.assertEqual((first.shape, first.dtype), ((640, 960, 3), np.float32))
        self.assertTrue(np.all((first >= 0.0) & (first <= 1.0)))

    def test_missing_input_and_input_overwrite_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                demo_preview.main(
                    ["--input", str(root / "missing.png"), "--output-dir", str(root)]
                )
            source = root / "before.webp"
            source.write_bytes(
                encode_image(demo_preview.synthetic_image(8, 8), format="WEBP")
            )
            before = source.read_bytes()
            with self.assertRaises(ValueError):
                demo_preview.main(["--input", str(source), "--output-dir", str(root)])
            self.assertEqual(source.read_bytes(), before)


class DemoImageIoTests(unittest.TestCase):
    def _write_input(self, root: Path) -> Path:
        path = root / "input.png"
        path.write_bytes(
            encode_image(demo_preview.synthetic_image(48, 32), format="PNG")
        )
        return path

    def test_parameters_reach_rendered_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = self._write_input(root)
            neutral = root / "neutral.png"
            brighter = root / "brighter.png"
            demo_image_io.main([str(source), str(neutral), "--format", "PNG"])
            demo_image_io.main(
                [str(source), str(brighter), "--format", "PNG", "--exposure", "1"]
            )

            original, _ = decode_image(source.read_bytes())
            neutral_image, _ = decode_image(neutral.read_bytes())
            brighter_image, _ = decode_image(brighter.read_bytes())

        np.testing.assert_array_equal(neutral_image, original)
        self.assertGreater(float(brighter_image.mean()), float(original.mean()))

    def test_cli_reuses_decoded_array_and_validated_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = self._write_input(root)
            output = root / "out.png"
            with (
                patch.object(
                    demo_image_io, "render_image", wraps=demo_image_io.render_image
                ) as render,
                patch.object(
                    demo_image_io, "ImageEncoder", wraps=demo_image_io.ImageEncoder
                ) as encoder,
            ):
                demo_image_io.main([str(source), str(output), "--format", "PNG"])
            encoder.assert_called_once()
            render.assert_called_once()
            self.assertIs(render.call_args.kwargs["in_place"], True)
            self.assertTrue(output.is_file())

    def test_cli_accepts_lowercase_format_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = self._write_input(root)
            output = root / "out.jpg"
            demo_image_io.main([str(source), str(output), "--format", "jpg"])
            with Image.open(output) as image:
                self.assertEqual(image.format, "JPEG")

    def test_invalid_encoding_options_fail_before_reading_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._write_input(root)
            output = root / "out.png"
            with (
                patch.object(
                    Path, "open", side_effect=AssertionError("提前读取了原图")
                ),
                self.assertRaisesRegex(ValueError, "quality"),
            ):
                demo_image_io.main(
                    [str(source), str(output), "--format", "PNG", "--quality", "80"]
                )

    def test_oversized_input_is_rejected_before_reading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "large.png"
            output = root / "out.png"
            with source.open("wb") as file:
                file.truncate(demo_image_io.MAX_INPUT_BYTES + 1)

            # 保留真实的文件描述符，确保大小检查在任何读取和解码之前执行。
            with (
                source.open("rb") as file,
                patch.object(
                    file, "read", side_effect=AssertionError("不应读取超限文件")
                ),
                patch.object(Path, "open", return_value=file),
            ):
                with self.assertRaisesRegex(demo_image_io.ImageDecodeError, "超过限制"):
                    demo_image_io.main([str(source), str(output), "--format", "PNG"])
            self.assertFalse(output.exists())

    def test_input_growth_cannot_trigger_an_unbounded_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._write_input(root)
            output = root / "out.png"
            size = source.stat().st_size
            with source.open("rb") as file:
                # 文件打开后增长，读取仍受检查时的大小约束，且不能进入解码阶段。
                with source.open("ab") as writer:
                    writer.write("额外数据".encode())
                with (
                    patch.object(Path, "open", return_value=file),
                    patch.object(
                        demo_image_io.os,
                        "fstat",
                        return_value=os.stat_result((0,) * 6 + (size, 0, 0, 0)),
                    ),
                    patch.object(file, "read", wraps=file.read) as read,
                    patch.object(
                        demo_image_io,
                        "decode_image",
                        side_effect=AssertionError("不应解码变化的文件"),
                    ),
                ):
                    with self.assertRaisesRegex(
                        demo_image_io.ImageDecodeError, "大小发生变化"
                    ):
                        demo_image_io.main(
                            [str(source), str(output), "--format", "PNG"]
                        )
                read.assert_called_once_with(size + 1)
            self.assertFalse(output.exists())

    def test_invalid_arguments_are_rejected_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._write_input(root)
            output = root / "out.png"
            cases = (
                (FileNotFoundError, [str(root / "missing.png"), str(output)]),
                (ValueError, [str(source), str(source)]),
                (ValueError, [str(source), str(output), "--gamma", "9"]),
                (ValueError, [str(source), str(output), "--lossless"]),
            )
            for error, argv in cases:
                with self.subTest(argv=argv[2:]), self.assertRaises(error):
                    demo_image_io.main([*argv, "--format", "PNG"])
            self.assertFalse(output.exists())
            with Image.open(source) as image:
                self.assertEqual(image.size, (48, 32))

    def test_png16_contrast_and_overwrite_protection(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source_pixels = np.array(
                [
                    [[0, 257, 32768], [32769, 40000, 65535]],
                    [[1, 255, 256], [16384, 49152, 65534]],
                ],
                dtype=np.uint16,
            )
            source = root / "in16.png"
            source.write_bytes(bytes(imagecodecs.png_encode(source_pixels, level=6)))
            out16 = root / "out16.png"

            demo_image_io.main(
                [
                    str(source),
                    str(out16),
                    "--format",
                    "PNG",
                    "--bit-depth",
                    "16",
                ]
            )
            self.assertEqual(out16.read_bytes()[24], 16)
            np.testing.assert_array_equal(
                imagecodecs.png_decode(out16.read_bytes()), source_pixels
            )

            # 已有目标未经 --overwrite 不得覆盖
            with self.assertRaises(FileExistsError):
                demo_image_io.main(
                    [
                        str(source),
                        str(out16),
                        "--format",
                        "PNG",
                        "--contrast",
                        "0.4",
                    ]
                )

            # 显式 --overwrite 允许覆盖非输入文件，且对比度参数生效
            demo_image_io.main(
                [
                    str(source),
                    str(out16),
                    "--format",
                    "PNG",
                    "--bit-depth",
                    "16",
                    "--contrast",
                    "0.4",
                    "--overwrite",
                ]
            )
            contrasted = imagecodecs.png_decode(out16.read_bytes())
            self.assertEqual(contrasted.dtype, np.uint16)
            self.assertFalse(np.array_equal(contrasted, source_pixels))

            # 硬链接与符号链接指向输入文件时，即使带 --overwrite 也必须拒绝
            symlink_out = root / "link_in.png"
            symlink_out.symlink_to(source)
            with self.assertRaises(ValueError):
                demo_image_io.main(
                    [str(source), str(symlink_out), "--format", "PNG", "--overwrite"]
                )
            hardlink_out = root / "hard_in.png"
            os.link(source, hardlink_out)
            with self.assertRaises(ValueError):
                demo_image_io.main(
                    [str(source), str(hardlink_out), "--format", "PNG", "--overwrite"]
                )

            if "HEIF" in OUTPUT_FORMATS:
                heic_out = root / "out.heic"
                demo_image_io.main(
                    [str(source), str(heic_out), "--format", "HEIC", "--quality", "85"]
                )
                decoded_heic, depth = decode_image(heic_out.read_bytes())
                self.assertEqual(depth, 8)
                self.assertEqual(decoded_heic.shape, (2, 2, 3))

    def test_concurrent_file_creation_during_render_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = self._write_input(root)
            output = root / "race.png"
            sentinel = b"existing-file-created-during-render"
            original_render = demo_image_io.render_image

            def render_with_concurrent_creation(image, params, **kwargs):
                # 模拟渲染耗时期间其他进程在目标路径创建同名文件
                output.write_bytes(sentinel)
                return original_render(image, params, **kwargs)

            with patch.object(
                demo_image_io,
                "render_image",
                side_effect=render_with_concurrent_creation,
            ):
                with self.assertRaises(FileExistsError):
                    demo_image_io.main([str(source), str(output), "--format", "PNG"])

            self.assertEqual(output.read_bytes(), sentinel)
            self.assertEqual(list(root.glob("*.tmp")), [])

    def test_os_link_publish_race_and_unsupported_filesystem_are_safe(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = self._write_input(root)
            output = root / "link_race.png"
            sentinel = b"created-right-before-os-link"
            real_link = os.link

            def link_with_race(src, dst):
                # 模拟已通过第二次路径检查、恰在 os.link 发布瞬间出现同名文件
                Path(dst).write_bytes(sentinel)
                return real_link(src, dst)

            with patch.object(demo_image_io.os, "link", side_effect=link_with_race):
                with self.assertRaises(FileExistsError):
                    demo_image_io.main([str(source), str(output), "--format", "PNG"])

            self.assertEqual(output.read_bytes(), sentinel)
            self.assertEqual(list(root.glob("*.tmp")), [])

            # 文件系统不支持硬链接时明确拒绝，不直接写目标文件也不残留临时文件
            no_link_output = root / "no_link.png"
            with patch.object(
                demo_image_io.os,
                "link",
                side_effect=OSError(errno.ENOTSUP, "Operation not supported"),
            ):
                with self.assertRaisesRegex(OSError, "不支持原子无覆盖写入"):
                    demo_image_io.main(
                        [str(source), str(no_link_output), "--format", "PNG"]
                    )

            self.assertFalse(no_link_output.exists())
            self.assertEqual(list(root.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
