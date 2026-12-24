import math
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from matplotlib import colormaps
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import read_image, show_frame
from physics import analyzer, apply_perturbation, encode

ROOT = Path(__file__).resolve().parents[1]
CUSTOM = "Пользовательские настройки"


class TestDemonstration(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25)
        self.run_app()

    def run_app(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.warning)

    def select_scenario(self, name):
        self.app.selectbox(key="scenario").select(name)
        self.run_app()
        self.assertEqual(self.app.selectbox(key="scenario").value, name)

    def click_button(self, label):
        next(button for button in self.app.button if button.label == label).click()
        self.run_app()

    def frame_metrics(self):
        return next(item.value for item in self.app.tabs[0].markdown if item.value.startswith("**MSE**"))

    def test_all_presets_apply_on_selection(self):
        self.assertNotIn("Применить", [button.label for button in self.app.button])
        presets = (
            ("Идеальное восстановление", "none", 0.0, 0, 0.0),
            ("Амплитудный шум", "amplitude", 0.15, 45, 0.0),
            ("Фазовый шум при 45°", "phase", math.pi / 4, 45, math.pi / 2),
            ("Симметричное смешение", "crosstalk", 0.20, 45, 0.0),
            ("Поворот поляризации", "rotation", 0.25, 45, 0.0),
        )
        for name, kind, level, theta, phi0 in presets:
            with self.subTest(scenario=name):
                self.select_scenario(name)
                self.assertEqual(self.app.selectbox(key="kind").value, kind)
                self.assertEqual(self.app.slider(key="theta").value, theta)
                self.assertAlmostEqual(self.app.slider(key="phi0").value, phi0)
                self.assertEqual(self.app.number_input(key="seed").value, 1)
                if kind != "none":
                    self.assertAlmostEqual(self.app.slider(key=f"level_{kind}").value, level)
                if kind == "phase":
                    captions = " ".join(caption.value for caption in self.app.sidebar.caption)
                    self.assertIn("меняют интерференционную картину", captions)
                    self.assertIn("ортогональных каналов при 0° и 90°", captions)

    def test_manual_changes_update_scenario(self):
        name = "Амплитудный шум"
        self.select_scenario(name)
        changes = (
            ("slider", "theta", 65, 45),
            ("slider", "phi0", math.pi, 0.0),
            ("slider", "level_amplitude", 0.3, 0.15),
            ("number_input", "seed", 7, 1),
        )
        for widget_type, key, custom, original in changes:
            with self.subTest(parameter=key):
                getattr(self.app, widget_type)(key=key).set_value(custom)
                self.run_app()
                self.assertEqual(self.app.selectbox(key="scenario").value, CUSTOM)
                getattr(self.app, widget_type)(key=key).set_value(original)
                self.run_app()
                self.assertEqual(self.app.selectbox(key="scenario").value, name)

        self.click_button("90°")
        self.assertEqual(self.app.slider(key="theta").value, 90)
        self.assertEqual(self.app.selectbox(key="scenario").value, CUSTOM)
        self.select_scenario(name)
        self.app.selectbox(key="kind").select("none")
        self.run_app()
        self.assertEqual(self.app.selectbox(key="scenario").value, CUSTOM)

    def test_reset_restores_defaults(self):
        self.select_scenario("Фазовый шум при 45°")
        self.app.number_input(key="seed").set_value(7)
        self.app.slider(key="theta").set_value(62)
        self.run_app()
        self.click_button("Сбросить")
        self.assertEqual(self.app.selectbox(key="scenario").value, CUSTOM)
        self.assertEqual(self.app.selectbox(key="kind").value, "none")
        self.assertEqual(self.app.slider(key="theta").value, 45)
        self.assertEqual(self.app.slider(key="phi0").value, 0.0)
        self.assertEqual(self.app.number_input(key="seed").value, 1)
        self.app.selectbox(key="kind").select("phase")
        self.run_app()
        self.assertEqual(self.app.slider(key="level_phase").value, 0.0)

    def test_analyzer_metrics_use_raw_intensities_and_peak_two(self):
        self.select_scenario("Амплитудный шум")
        self.app.slider(key="level_amplitude").set_value(0.60)
        self.app.slider(key="theta").set_value(62)
        self.run_app()

        first = read_image(None, ROOT / "assets" / "image_1_symbol.png")
        second = read_image(None, ROOT / "assets" / "image_2_landscape.png")
        ex, ey = encode(first, second)
        reference = analyzer(ex, ey, 62)
        perturbed_field = apply_perturbation(ex, ey, "amplitude", 0.60, np.random.default_rng(1))
        perturbed = analyzer(*perturbed_field, 62)
        self.assertGreater(perturbed.max(), 2.0)
        mse = np.mean((perturbed - reference) ** 2)
        psnr = 10 * math.log10(4 / mse)
        corr = np.corrcoef(reference.ravel(), perturbed.ravel())[0, 1]
        self.assertEqual(self.frame_metrics(), f"**MSE** {mse:.3g} · **PSNR** {psnr:.2f} дБ · **ρ** {corr:.4f}")

        demo = self.app.tabs[0]
        markdown = [item.value for item in demo.markdown]
        self.assertIn("#### Кадр анализатора · θ = 62°", markdown)
        self.assertTrue(any("Шкала абсолютной ошибки от 0 до 2" in text for text in markdown))
        titles = [item.value.split("  \n")[0] for item in demo.caption]
        self.assertEqual(titles[:3], ["**Идеальный**", "**После возмущения**", "**Ошибка |ΔI|**"])

    @unittest.skipUnless(hasattr(AppTest, "file_uploader"), "В этой версии AppTest нет поддержки загрузки файлов")
    def test_uploads_are_used_and_preserved_on_reset(self):
        self.select_scenario("Идеальное восстановление")
        for key, name, image_format, mime_type in (
            ("one", "first.png", "PNG", "image/png"),
            ("two", "second.jpg", "JPEG", "image/jpeg"),
        ):
            content = BytesIO()
            Image.new("RGB", (11, 17), "white").save(content, format=image_format)
            self.app.file_uploader(key=key).set_value((name, content.getvalue(), mime_type))
        self.run_app()
        self.assertFalse(self.app.error)
        self.assertEqual(self.app.selectbox(key="scenario").value, "Идеальное восстановление")

        self.click_button("Сбросить")
        self.assertEqual(self.app.file_uploader(key="one").value.name, "first.png")
        self.assertEqual(self.app.file_uploader(key="two").value.name, "second.jpg")
        self.assertIn("**MSE** 0 · **PSNR** ∞", self.frame_metrics())
        self.assertIn("не определена", self.frame_metrics())

        self.app.file_uploader(key="two").set_value(("invalid.jpg", b"invalid", "image/jpeg"))
        self.run_app()
        self.assertIn("Не удалось прочитать изображение", self.app.error[0].value)
        self.app.file_uploader(key="two").clear()
        self.run_app()
        self.assertFalse(self.app.error)
        self.assertIn("**ρ** 1.0000", self.frame_metrics())

    @unittest.skipUnless(hasattr(AppTest, "file_uploader"), "В этой версии AppTest нет поддержки загрузки файлов")
    def test_oversized_upload_shows_error_and_can_be_removed(self):
        content = BytesIO()
        Image.new("L", (3000, 3000)).save(content, format="PNG")
        self.app.file_uploader(key="one").set_value(("large.png", content.getvalue(), "image/png"))
        with patch.object(Image, "MAX_IMAGE_PIXELS", 3_000_000):
            self.run_app()
        self.assertIn("Изображение слишком большое", self.app.error[0].value)

        self.app.file_uploader(key="one").clear()
        self.run_app()
        self.assertFalse(self.app.error)
        self.assertIn("**MSE** 0 · **PSNR** ∞", self.frame_metrics())


class TestUploadedImages(unittest.TestCase):
    def test_preserves_16_bit_png_gradient(self):
        pixels = np.tile(np.linspace(0, 65535, 128, dtype=np.uint16), (128, 1))
        content = BytesIO()
        Image.fromarray(pixels).save(content, format="PNG")
        np.testing.assert_allclose(read_image(content, None), pixels / 65535.0)

    def test_uses_jpeg_exif_orientation(self):
        image = Image.new("L", (16, 8))
        image.paste(255, (0, 0, 8, 8))
        exif = image.getexif()
        exif[274] = 6  # Поворот на 90° по часовой стрелке.
        content = BytesIO()
        image.save(content, format="JPEG", exif=exif)

        pixels = read_image(content, None)
        self.assertGreater(pixels[:32, 96:].mean(), 0.95)
        self.assertLess(pixels[96:, :32].mean(), 0.05)


class TestErrorMap(unittest.TestCase):
    def test_inferno_uses_fixed_scale_and_only_clips_display(self):
        error = np.array([[0.0, 1.0, 2.0, 3.0]])
        column = Mock()
        show_frame(column, error, "Ошибка |ΔI|", 2, error=True)

        rendered = np.asarray(column.image.call_args.args[0])
        expected = colormaps["inferno"](np.array([[0.0, 0.5, 1.0, 1.0]]), bytes=True)[..., :3]
        np.testing.assert_array_equal(rendered, expected)
        np.testing.assert_array_equal(error, [[0.0, 1.0, 2.0, 3.0]])
