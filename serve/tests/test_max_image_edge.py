"""Qwen4's native per-side image canvas cap: CLI, config, server launch plumbing, sidecar and its cache."""
import argparse
import unittest
from unittest import mock

from serve.config import build_parser, max_image_edge
from serve.engine.vision import EngineVision, Vision
from serve.engine.media_file import MEDIA_HEAD, MEDIA_MAGIC
from serve.tests.test_config import parse


class ImageEdgeLimit(unittest.TestCase):
    def test_cli_config_and_errors(self):
        self.assertIsNone(build_parser().parse_args([]).max_image_edge)
        self.assertEqual(parse(["--max-image-edge", "1024"])[0].max_image_edge, 1024)
        self.assertEqual(parse([], {"server": {"max-image-edge": 1024}})[0].max_image_edge, 1024)
        self.assertEqual(max_image_edge("256"), 256)
        self.assertEqual(max_image_edge(str((1 << 63) - 1)), (1 << 63) - 1)
        for bad in ("0", "255", "-1", "1.5", "bad", str(1 << 63)):
            with self.assertRaises(argparse.ArgumentTypeError):
                max_image_edge(bad)

    def test_rejects_unsupported_models_and_engines(self):
        from serve.server import configure_image_canvas, ModelError
        known = {"--image-canvas-max-edge"}
        for cfg, flags in (({"arch": "gemma4", "vision": {"mode": "dynamic"}, "args": []}, known),
                           ({"arch": "qwen4exp", "args": []}, known),
                           ({"arch": "qwen4exp", "vision": {"mode": "dynamic"}, "args": []}, set())):
            with self.assertRaises(ModelError):    # the last: an engine without the flag, rebuild it, drop no cap
                configure_image_canvas(cfg, None, 1024, flags)
        with self.assertRaises(ModelError):    # the raw engine flag beside the server's own option is refused too
            configure_image_canvas({"arch": "qwen4exp", "vision": {"mode": "dynamic"},
                                    "args": ["--image-canvas-max-edge", "1024"]}, 1024, None, known)
        cfg = {"arch": "mistral5", "vision": {"mode": "dynamic"}, "args": []}
        configure_image_canvas(cfg, None, 1024, known)
        self.assertEqual(cfg["args"], ["--image-canvas-max-edge", "1024"])
        self.assertEqual(cfg["vision"]["image_canvas_max_edge"], 1024)

    def test_build_model_routes_edge_to_engine_and_sidecar(self):
        from serve import server
        known = {"--image-canvas-max-edge"}
        a = parse(["--max-image-edge", "1024"])[0]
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
                        index = args.index("--image-canvas-max-edge")
                        self.assertEqual(args[index + 1], "1024")
                        if mode == "dynamic":
                            self.assertIsInstance(vision, EngineVision)
                            self.assertIs(vision.engine, engine)
                        else:
                            self.assertIsInstance(vision, Vision)
                            sidecar = vision.spawn[0]
                            self.assertEqual(sidecar[sidecar.index("--image-canvas-max-edge") + 1], "1024")
                    finally:
                        vision.close()

    def test_pixels_and_edge_together_reach_engine_and_sidecar(self):
        from serve import server
        known = {"--image-canvas-max-pixels", "--image-canvas-max-edge"}
        a = parse(["--max-image-pixels", "262144", "--max-image-edge", "1024"])[0]
        cfg = {"arch": "qwen4exp", "vision": {"mode": "cpu", "vision_bin": "basalt-vision", "model": "model.basalt"},
               "args": []}
        server.configure_image_canvas(cfg, a.max_image_pixels, a.max_image_edge, known)
        self.assertEqual(cfg["args"], ["--image-canvas-max-pixels", "262144", "--image-canvas-max-edge", "1024"])
        self.assertEqual(cfg["vision"]["image_canvas_max_pixels"], 262144)
        self.assertEqual(cfg["vision"]["image_canvas_max_edge"], 1024)
        v = Vision(cfg["vision"], start=False)
        try:
            spawn = v.spawn[0]
            self.assertEqual(spawn[spawn.index("--image-canvas-max-pixels") + 1], "262144")
            self.assertEqual(spawn[spawn.index("--image-canvas-max-edge") + 1], "1024")
        finally:
            v.close()

    def test_a_capped_sidecar_keeps_encoding_and_caching(self):
        v = Vision({"vision_bin": "basalt-vision", "model": "m.basalt", "image_canvas_max_edge": 1024}, start=False)
        try:
            self.assertEqual(v.spawn[0][-2:], ["--image-canvas-max-edge", "1024"])
            calls = []

            def enc(img, out):
                calls.append(img.name)
                out.write_bytes(b"sve")
                return "OK 7 2 2 5"
            v._enc = enc
            for _ in range(2):
                combined, counts = v.encode([b"img"])     # the second is a cache hit: the sidecar is not asked again
                data = combined.path.read_bytes()
                magic, parts, rows, reserved, identity = MEDIA_HEAD.unpack_from(data)
                self.assertEqual((magic, parts, rows, reserved, data[MEDIA_HEAD.size:], counts),
                                 (MEDIA_MAGIC, 1, 0, 0, b"sve", [7]))
            self.assertEqual(len(calls), 1)
        finally:
            v.close()


if __name__ == "__main__":
    unittest.main()