"""Exercise Windows camera selection with fake devices and capture handles."""
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from photo_assistant.vision.camera import open_camera
from photo_assistant.client import CameraSource


def device(name, index, backend, vid=123, pid=456):
    return SimpleNamespace(name=name, index=index, backend=backend, vid=vid, pid=pid)


class CameraCaptureTests(unittest.TestCase):
    def setUp(self):
        self.devices = {cv2.CAP_DSHOW: [], cv2.CAP_MSMF: []}
        self.enumerate = Mock(side_effect=self.devices.__getitem__)
        module = SimpleNamespace(enumerate_cameras=self.enumerate)
        self.enterContext(patch.dict(sys.modules, {"cv2_enumerate_cameras": module}))
        self.capture = self.enterContext(patch.object(cv2, "VideoCapture"))
        self.enterContext(patch("photo_assistant.vision.camera.time.sleep"))
        self.image = np.ones((2, 3, 3), dtype=np.uint8)

    def test_name_selects_external_camera_after_its_index_changes(self):
        self.devices[cv2.CAP_DSHOW] = [
            device("FHD Camera", 1, cv2.CAP_DSHOW),
            device("2K USB Camera", 3, cv2.CAP_DSHOW),
        ]
        handle = self.capture.return_value
        handle.isOpened.return_value = True
        handle.read.return_value = (True, self.image)

        capture, frame, label = open_camera(701, "2k usb CAMERA")

        self.capture.assert_called_once_with(3, cv2.CAP_DSHOW)
        self.assertIs(capture, handle)
        self.assertIs(frame, self.image)
        self.assertIn("2K USB Camera", label)
        handle.release.assert_not_called()

    def test_failed_first_frame_releases_dshow_then_uses_same_camera_on_msmf(self):
        self.devices[cv2.CAP_DSHOW] = [device("2K USB Camera", 1, cv2.CAP_DSHOW)]
        self.devices[cv2.CAP_MSMF] = [
            device("FHD Camera", 1, cv2.CAP_MSMF),
            device("2K USB Camera", 4, cv2.CAP_MSMF),
        ]
        failed, working = Mock(), Mock()
        failed.isOpened.return_value = working.isOpened.return_value = True
        failed.read.return_value = (False, None)
        working.read.return_value = (True, self.image)

        def open_handle(index, backend):
            if backend == cv2.CAP_MSMF:
                failed.release.assert_called_once_with()
                return working
            return failed

        self.capture.side_effect = open_handle
        capture, frame, label = open_camera(701, "2K USB Camera")

        self.assertEqual(self.capture.call_args_list, [call(1, cv2.CAP_DSHOW), call(4, cv2.CAP_MSMF)])
        self.assertIs(capture, working)
        self.assertIs(frame, self.image)
        self.assertIn("MSMF", label)
        working.release.assert_not_called()

    def test_missing_camera_does_not_open_built_in_or_similarly_named_device(self):
        self.devices[cv2.CAP_DSHOW] = [device("FHD Camera", 1, cv2.CAP_DSHOW)]
        self.devices[cv2.CAP_MSMF] = [device("2K USB Camera Virtual", 1, cv2.CAP_MSMF)]
        with self.assertRaisesRegex(RuntimeError, "2K USB Camera"):
            open_camera(701, "2K USB Camera")
        self.capture.assert_not_called()

    def test_rejects_conflicting_identity_without_opening_a_camera(self):
        self.devices[cv2.CAP_DSHOW] = [device("2K USB Camera", 1, cv2.CAP_DSHOW)]
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            with self.subTest(backend=backend):
                self.devices[backend].append(device("2K USB Camera", 2, backend, pid=789))
                with self.assertRaisesRegex(RuntimeError, "2K USB Camera"):
                    open_camera(701, "2K USB Camera")
                self.capture.assert_not_called()
                self.devices[backend].pop()

    def test_numeric_override_skips_device_enumeration(self):
        handle = self.capture.return_value
        handle.isOpened.return_value = True
        handle.read.return_value = (True, self.image)
        capture, _, _ = open_camera(0, None)
        self.assertIs(capture, handle)
        self.capture.assert_called_once_with(0)
        self.enumerate.assert_not_called()


class CameraShutdownTests(unittest.TestCase):
    def setUp(self):
        self.source = CameraSource(0, threading.Event())
        self.frame = np.zeros((4, 4, 3), np.uint8)
        self.handle = Mock()
        self.driver_entered = threading.Event()
        self.resume_driver = threading.Event()
        self.handle_released = threading.Event()
        self.handle.release.side_effect = self.handle_released.set
        self.addCleanup(self.source.close)
        self.addCleanup(self.resume_driver.set)

    def test_stalled_open_does_not_hold_the_startup_caller_after_close(self):
        def stalled_open(*_):
            self.driver_entered.set()
            self.resume_driver.wait(5)
            return self.handle, self.frame, "camera"

        with patch("photo_assistant.client.open_camera", side_effect=stalled_open):
            starter = threading.Thread(target=self.source.start)
            starter.start()
            self.assertTrue(self.driver_entered.wait(2))
            self.source.close()
            starter.join(timeout=1)
            self.assertFalse(starter.is_alive())
            self.resume_driver.set()
            self.assertTrue(self.handle_released.wait(2))
        self.handle.read.assert_not_called()
        self.assertIsNone(self.source.latest_frame())

    def test_stalled_read_releases_only_after_read_returns_on_its_own_thread(self):
        threads = []
        def stalled_read():
            threads.append(threading.get_ident())
            self.driver_entered.set()
            self.resume_driver.wait(5)
            return True, self.frame

        def release():
            threads.append(threading.get_ident())
            self.handle_released.set()

        self.handle.read.side_effect = stalled_read
        self.handle.release.side_effect = release
        with patch("photo_assistant.client.open_camera", return_value=(self.handle, self.frame, "camera")):
            self.source.start()
            self.assertTrue(self.driver_entered.wait(2))
            self.source.close()
            self.handle.release.assert_not_called()
            self.resume_driver.set()
            self.assertTrue(self.handle_released.wait(2))
        self.assertEqual(threads[0], threads[1])

    def test_start_reports_the_original_open_error(self):
        with patch("photo_assistant.client.open_camera", side_effect=RuntimeError("driver unavailable")):
            with self.assertRaisesRegex(RuntimeError, "driver unavailable"):
                self.source.start()
