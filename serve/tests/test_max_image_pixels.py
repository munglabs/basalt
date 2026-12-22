"""Qwen4's native image canvas budget and server launch plumbing."""
import argparse
import unittest
from unittest import mock

from serve.config import build_parser, max_image_pixels
from serve.engine.vision import EngineVision, Vision
from serve.tests.test_config import parse


class ImagePixelLimit(unittest.TestCase):
    def test_cli_config_and_errors(self):
        self.assertIsNone(build_parser().parse_args([]).max_image_pixels)
        self.assertEqual(parse(["--max-image-pixels", "65536"])[0].max_image_pixels, 65536)
        self.assertEqual(parse([], {"server": {"max-image-pixels": 65536}})[0].max_image_pixels, 65536)
        for bad in ("0", "65535", "-1", "1.5", "bad", str(1 << 63)):
            with self.assertRaises(argparse.ArgumentTypeError):
                max_image_pixels(bad)

    def test_rejects_unsupported_models_and_engines(self):
        from serve.server import configure_image_canvas, ModelError
        known = {"--image-canvas-max-pixels"}
        for cfg, flags in (({"arch": "gemma4", "vision": {"mode": "dynamic"}, "args": []}, known),
                           ({"arch": "qwen35", "vision": {"mode": "dynamic"}, "args": []}, known),
                           ({"arch": None, "vision": {"mode": "dynamic"}, "args": []}, known),
                           ({"arch": "qwen4exp", "args": []}, known),
                           ({"arch": "qwen4exp", "vision": {"mode": "dynamic"}, "args": []}, set())):
            with self.assertRaises(ModelError):
                configure_image_canvas(cfg, 65536, None, flags)

        cfg = {"arch": "mistral5", "vision": {"mode": "dynamic"}, "args": []}
        configure_image_canvas(cfg, 65536, None, known)
        self.assertEqual(cfg["args"], ["--image-canvas-max-pixels", "65536"])
        self.assertEqual(cfg["vision"]["image_canvas_max_pixels"], 65536)

    def test_build_model_routes_native_cap_to_engine_and_sidecar(self):
        from serve import server
        known = {"--image-canvas-max-pixels"}
        a = parse(["--max-image-pixels", "65536"])[0]
        for mode in ("dynamic", "cpu"):
            with self.subTest(mode=mode):
                cfg = {"arch": "qwen4exp", "args": ["--model", "model.basalt"],
                       "engine_bin": "basalt", "model_name": "model", "items": [], "start_lines": [],
                       "tokenizer": {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"},
                       "vision": {"mode": mode, "vision_bin": "basalt-vision", "model": "model.basalt"}}
                server.configure_image_canvas(cfg, a.max_image_pixels, a.max_image_edge, known)
                engine = mock.Mock()
                with mock.patch.object(server, "ProcessEngine", return_value=engine) as process, \
                     mock.patch.object(server, "Service") as service, \
                     mock.patch.object(server, "gpus_in_play", return_value=[0]):
                    server.build_model(a, cfg, mock.Mock(), True, known)
                    vision = service.call_args.kwargs["vision"]
                    try:
                        args = process.call_args.args[1]
                        index = args.index("--image-canvas-max-pixels")
                        self.assertEqual(args[index + 1], "65536")
                        if mode == "dynamic":
                            self.assertIsInstance(vision, EngineVision)
                            self.assertIs(vision.engine, engine)
                        else:
                            self.assertIsInstance(vision, Vision)
                            sidecar = vision.spawn[0]
                            self.assertEqual(sidecar[sidecar.index("--image-canvas-max-pixels") + 1], "65536")
                    finally:
                        vision.close()


if __name__ == "__main__":
    unittest.main()
