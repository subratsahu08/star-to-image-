"""Automated tests for the starfield engine and FastAPI endpoints."""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import star_engine
from app import app
from star_engine import generate_initial_sky, transform_image_to_stars


def _make_test_png(
    size: tuple[int, int] = (240, 180),
    mode: str = "RGB",
    draw_shape: bool = True,
) -> bytes:
    """Create an in-memory PNG test image."""
    bg = (0, 0, 0, 0) if mode == "RGBA" else (12, 12, 24)
    img = Image.new(mode, size, bg)
    if draw_shape:
        draw = ImageDraw.Draw(img)
        w, h = size
        fill = (255, 220, 140, 255) if mode == "RGBA" else (245, 210, 130)
        draw.ellipse((w * 0.25, h * 0.2, w * 0.75, h * 0.8), fill=fill)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestStarEngine(unittest.TestCase):
    def test_generate_initial_sky_schema_and_bounds(self) -> None:
        result = generate_initial_sky(star_count=2500, seed=42)
        self.assertEqual(result["count"], 2500)
        self.assertIn("moon", result)

        stars = result["stars"]
        for key in (
            "x",
            "y",
            "size",
            "alpha",
            "star_r",
            "star_g",
            "star_b",
            "img_r",
            "img_g",
            "img_b",
            "is_bg",
            "twinkle_speed",
            "twinkle_phase",
        ):
            self.assertEqual(len(stars[key]), 2500)

        xs = np.array(stars["x"])
        ys = np.array(stars["y"])
        self.assertTrue(np.all((xs >= 0.0) & (xs <= 1.0)))
        self.assertTrue(np.all((ys >= 0.0) & (ys <= 1.0)))

    def test_transform_concentrates_stars_on_bright_subject(self) -> None:
        # Image with bright center rectangle on black background
        img = Image.new("RGB", (200, 200), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle((60, 60, 140, 140), fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = transform_image_to_stars(
            buf.getvalue(),
            star_count=2000,
            detail_boost=0.2,
            bg_fraction=0.05,
            seed=7,
        )
        self.assertEqual(result["count"], 2000)
        self.assertEqual(result["image_width"], 200)
        self.assertEqual(result["image_height"], 200)
        self.assertAlmostEqual(result["aspect"], 1.0, places=3)

        stars = result["stars"]
        xs = np.array(stars["x"])
        ys = np.array(stars["y"])
        is_bg = np.array(stars["is_bg"])

        subj_mask = is_bg == 0
        self.assertEqual(int(subj_mask.sum()), 1900)
        in_center = (
            (xs[subj_mask] >= 0.25)
            & (xs[subj_mask] <= 0.75)
            & (ys[subj_mask] >= 0.25)
            & (ys[subj_mask] <= 0.75)
        )
        # Vast majority of subject stars must concentrate inside the bright square
        self.assertGreater(float(in_center.mean()), 0.85)

    def test_transform_rgba_transparency_and_uniform_images(self) -> None:
        rgba_bytes = _make_test_png(size=(160, 120), mode="RGBA", draw_shape=True)
        res_rgba = transform_image_to_stars(rgba_bytes, star_count=1200, seed=11)
        self.assertEqual(res_rgba["count"], 1200)
        self.assertAlmostEqual(res_rgba["aspect"], 160 / 120, places=3)

        # Completely uniform black image should still succeed gracefully without NaNs/zeros crash
        black_bytes = _make_test_png(size=(64, 64), mode="RGB", draw_shape=False)
        res_black = transform_image_to_stars(black_bytes, star_count=800, seed=3)
        self.assertEqual(res_black["count"], 800)

        # Invert mode
        res_inv = transform_image_to_stars(rgba_bytes, star_count=1000, invert=True, seed=5)
        self.assertEqual(res_inv["count"], 1000)

    def test_face_portrait_mode_crops_and_excludes_border_clutter(self) -> None:
        # Bright noisy borders + face region in the center
        img = Image.new("RGB", (400, 400), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.ellipse((140, 130, 260, 270), fill=(210, 165, 140))
        draw.ellipse((165, 175, 185, 190), fill=(25, 20, 25))
        draw.ellipse((215, 175, 235, 190), fill=(25, 20, 25))
        draw.arc((175, 215, 225, 245), 10, 170, fill=(140, 50, 60), width=4)
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with patch("star_engine._detect_faces", return_value=[(140, 130, 120, 140)]):
            res_photo = transform_image_to_stars(
                buf.getvalue(), star_count=1800, focus_mode="auto", star_style="auto", seed=9
            )
            res_const = transform_image_to_stars(
                buf.getvalue(), star_count=1800, focus_mode="face", star_style="constellation", seed=9
            )

        self.assertTrue(res_photo["face_mode"])
        self.assertEqual(res_photo["faces_detected"], 1)
        self.assertEqual(len(res_photo["crop_box"]), 4)
        # Cropped box must be strictly smaller than the full 0..1 image
        self.assertLess(res_photo["crop_box"][2], 0.85)
        self.assertLess(res_photo["crop_box"][3], 0.85)
        self.assertEqual(res_photo["count"], 1800)
        self.assertEqual(res_const["count"], 1800)

    def test_backlit_grabcut_removes_bright_sky_when_haar_empty(self) -> None:
        # Wide bright sky backdrop with a shadowed warm face/head on the right
        img = Image.new("RGB", (600, 400), (195, 220, 248))
        draw = ImageDraw.Draw(img)
        draw.ellipse((340, 110, 470, 270), fill=(115, 80, 65))
        draw.ellipse((375, 165, 395, 180), fill=(25, 20, 20))
        draw.ellipse((420, 165, 440, 180), fill=(25, 20, 20))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with (
            patch("star_engine._detect_faces", return_value=[]),
            patch("star_engine._get_segmentation_bundle", return_value=None),
        ):
            res = transform_image_to_stars(
                buf.getvalue(), star_count=1500, focus_mode="auto", seed=13
            )
        self.assertEqual(res["count"], 1500)
        self.assertFalse(res["face_mode"])
        self.assertTrue(res["bg_removed"])
        # GrabCut + tight subject fallback must crop tightly around the subject and exclude left sky
        self.assertGreater(res["crop_box"][0], 0.35)
        self.assertLess(res["crop_box"][2], 0.55)

        res_subj = transform_image_to_stars(
            buf.getvalue(), star_count=1500, focus_mode="subject", seed=13
        )
        self.assertEqual(res_subj["count"], 1500)
        self.assertTrue(res_subj["bg_removed"])
        self.assertFalse(res_subj["face_mode"])

    def test_serverless_fallback_without_torch_works_cleanly(self) -> None:
        # Simulate Vercel environment where PyTorch/DeepLabV3 is not installed
        img = Image.new("RGB", (320, 240), (195, 220, 248))
        draw = ImageDraw.Draw(img)
        draw.ellipse((110, 60, 210, 180), fill=(115, 80, 65))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with patch("star_engine._get_segmentation_bundle", return_value=None):
            res = transform_image_to_stars(buf.getvalue(), star_count=1200, seed=17)
        self.assertEqual(res["count"], 1200)
        self.assertTrue(res["bg_removed"])

    def test_pure_numpy_pillow_mode_without_cv2_or_scipy(self) -> None:
        # Simulate Vercel lightweight bundle with only NumPy + Pillow
        img = Image.new("RGB", (320, 240), (195, 220, 248))
        draw = ImageDraw.Draw(img)
        draw.ellipse((110, 50, 210, 175), fill=(195, 145, 120))
        draw.ellipse((135, 95, 150, 108), fill=(30, 25, 25))
        draw.ellipse((170, 95, 185, 108), fill=(30, 25, 25))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with (
            patch("star_engine.cv2", None),
            patch("star_engine.cKDTree", None),
            patch("star_engine._get_segmentation_bundle", return_value=None),
        ):
            res_face = transform_image_to_stars(buf.getvalue(), star_count=1500, focus_mode="auto", seed=21)
            res_const = transform_image_to_stars(
                buf.getvalue(), star_count=1500, focus_mode="auto", star_style="constellation", seed=21
            )
            res_full = transform_image_to_stars(buf.getvalue(), star_count=1200, focus_mode="full", seed=21)

        self.assertEqual(res_face["count"], 1500)
        self.assertTrue(res_face["bg_removed"])
        self.assertFalse(res_face["face_mode"])
        self.assertLess(res_face["crop_box"][2], 0.7)
        self.assertEqual(res_const["count"], 1500)
        self.assertEqual(res_full["count"], 1200)

    def test_get_cascade_loads_from_bundled_cascades_dir(self) -> None:
        if star_engine.cv2 is None:
            self.skipTest("opencv-python-headless not installed")
        saved_cache = dict(star_engine._CASCADE_CACHE)
        try:
            star_engine._CASCADE_CACHE.clear()
            with patch.object(star_engine.cv2, "data", None):
                for name in (
                    "haarcascade_frontalface_alt2.xml",
                    "haarcascade_frontalface_default.xml",
                    "haarcascade_profileface.xml",
                ):
                    cascade = star_engine._get_cascade(name)
                    self.assertIsNotNone(cascade, f"Expected bundled cascade {name} to load")
                    self.assertFalse(cascade.empty())
        finally:
            star_engine._CASCADE_CACHE.clear()
            star_engine._CASCADE_CACHE.update(saved_cache)

    def test_onnx_segmentation_loads_and_infers_without_torch_or_scipy(self) -> None:
        if star_engine.cv2 is None or not hasattr(star_engine.cv2, "dnn"):
            self.skipTest("opencv-python-headless DNN not installed")
        net = star_engine._get_onnx_seg_net()
        self.assertIsNotNone(net)
        sample_rgb = np.full((180, 240, 3), 0.7, dtype=np.float32)
        with (
            patch("star_engine.cKDTree", None),
            patch("star_engine._get_segmentation_bundle", return_value=None),
        ):
            # Must execute ONNX forward pass cleanly without raising
            res_mask = star_engine._predict_onnx_seg_mask(sample_rgb)
            self.assertTrue(res_mask is None or (len(res_mask) == 2 and res_mask[0].shape == (180, 240)))
            img = Image.new("RGB", (260, 200), (200, 220, 245))
            draw = ImageDraw.Draw(img)
            draw.ellipse((80, 40, 180, 160), fill=(120, 85, 70))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            res = transform_image_to_stars(buf.getvalue(), star_count=1200, seed=31)
        self.assertEqual(res["count"], 1200)
        self.assertTrue(res["bg_removed"])

    def test_invalid_image_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            transform_image_to_stars(b"not-an-image")
        with self.assertRaises(ValueError):
            transform_image_to_stars(b"")


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_and_home_page(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("sky-canvas", home.text)

    def test_sky_endpoint(self) -> None:
        resp = self.client.get("/api/sky?star_count=1500&seed=10")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 1500)
        self.assertEqual(len(data["stars"]["x"]), 1500)

    def test_transform_endpoint_valid_and_invalid(self) -> None:
        png_bytes = _make_test_png(size=(180, 120))
        resp = self.client.post(
            "/api/transform",
            files={"file": ("sample.png", png_bytes, "image/png")},
            data={
                "star_count": "1600",
                "detail_boost": "0.65",
                "invert": "false",
                "focus_mode": "auto",
                "star_style": "auto",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["count"], 1600)
        self.assertEqual(len(body["stars"]["x"]), 1600)
        self.assertIn("crop_box", body)
        self.assertIn("face_mode", body)

        bad_type = self.client.post(
            "/api/transform",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad_type.status_code, 400)

        corrupt_img = self.client.post(
            "/api/transform",
            files={"file": ("broken.png", b"corrupt-bytes", "image/png")},
        )
        self.assertEqual(corrupt_img.status_code, 400)


if __name__ == "__main__":
    unittest.main()
