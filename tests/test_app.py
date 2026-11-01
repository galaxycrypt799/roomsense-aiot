import unittest
from unittest.mock import patch
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class ClassroomAppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=60).run()

    def test_navigation_only_exposes_image_and_video(self):
        app = self.app
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual([t.label for t in app.tabs], ["Ảnh", "Video"])
        self.assertEqual(app.radio[0].options[-3:], ["Ảnh mẫu", "Tải ảnh", "Chụp bằng camera"])
        self.assertIn("camera trực tiếp", " ".join(x.value for x in app.markdown))
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(len(app.sidebar.selectbox[0].options), 2)

    def test_bad_configuration_shows_a_message(self):
        with patch("model_store.settings", return_value={"threshold": 0.15}):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn("cấu hình", self.app.error[0].value)

    def test_manual_counts_stay_with_their_photo(self):
        app = self.app
        app.radio[0].set_value("Ảnh mẫu").run()
        app.selectbox[0].select("Buổi trao đổi tại NASA").run()
        app.number_input[0].set_value(17).run()
        app.selectbox[0].select("Hội trường NASA").run()
        self.assertIsNone(app.number_input[0].value)
        app.number_input[0].set_value(0).run()
        app.selectbox[0].select("Buổi trao đổi tại NASA").run()
        self.assertEqual(app.number_input[0].value, 17)
        self.assertFalse(app.exception)

    def test_camera_mode_displays_browser_camera_input(self):
        app = self.app
        app.radio[0].set_value("Chụp bằng camera").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertIn("quyền camera cho trang web", " ".join(str(x.value) for x in app.caption))

    def test_adjust_capacity_and_threshold(self):
        app = self.app
        app.sidebar.selectbox[0].select("finetuned").run()
        self.assertFalse(app.exception)
        app.radio[0].set_value("Ảnh mẫu").run()
        app.selectbox[0].select("Buổi trao đổi tại NASA").run()
        self.assertEqual(app.metric[0].value, "21")
        app.sidebar.number_input[0].set_value(60).run()
        self.assertEqual(app.metric[0].value, "21")
        self.assertEqual(app.metric[1].value, "35.0%")
        app.slider[0].set_value(0.20).run()
        self.assertEqual(app.metric[0].value, "19")
        self.assertEqual(app.metric[1].value, "31.7%")
        self.assertFalse(app.exception)
