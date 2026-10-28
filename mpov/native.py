from collections import deque
import ctypes
import json
import math
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication

from .pipeline import NativePipeline


def run_native(source="0", engine="arcface", demo=False, headless=False, duration=None, on_admin=None, report=None, mirror=True, threshold=None, device="auto", inference_hz=15, screenshot=None, camera_mode="smooth"):
    pipeline = NativePipeline(source, engine, device, demo, mirror, threshold, inference_hz, camera_mode)
    notified = False
    display = {}
    pipeline.start()
    try:
        if headless:
            while not pipeline.stop.wait(0.01):
                if pipeline.admin_seen and not notified:
                    notified = True
                    if on_admin is not None:
                        on_admin()
                if pipeline.ready_at and duration is not None and time.perf_counter() - pipeline.ready_at >= duration:
                    break
                if pipeline.source_ended.is_set() and all(not thread.is_alive() for thread in pipeline.threads):
                    break
        else:
            surface = QSurfaceFormat()
            surface.setVersion(2, 1)
            surface.setSwapInterval(1)
            QSurfaceFormat.setDefaultFormat(surface)
            app = QApplication.instance() or QApplication([])
            window = CameraWindow(pipeline)
            window.resize(1100, 680)
            window.show()
            timer = QTimer()
            timer.setTimerType(Qt.TimerType.PreciseTimer)

            def tick():
                nonlocal notified
                if pipeline.admin_seen and not notified:
                    notified = True
                    if on_admin is not None:
                        on_admin()
                if screenshot and pipeline.ready_at and time.perf_counter() - pipeline.ready_at > 3 and not window.saved:
                    Path(screenshot).parent.mkdir(parents=True, exist_ok=True)
                    if not window.grabFramebuffer().save(str(screenshot)):
                        pipeline.fail(RuntimeError("Could not save requested preview"))
                    window.saved = True
                expired = pipeline.ready_at and duration is not None and time.perf_counter() - pipeline.ready_at >= duration
                ended = pipeline.source_ended.is_set() and all(not thread.is_alive() for thread in pipeline.threads)
                if pipeline.stop.is_set() or expired or ended:
                    window.close()
                else:
                    window.update()

            timer.timeout.connect(tick)
            timer.start(8)
            app.exec()
            timer.stop()
            display = window.metrics()
    finally:
        pipeline.close()
        data = {**pipeline.report(), **display, "display_fps": display.get("display_fps"), "timing_note": "Host camera read completion to render start; excludes exposure, driver buffering and screen presentation. Rates count distinct frames; headless runs do not measure display. Timing samples are bounded to the latest 3000 events."}
        if report:
            Path(report).parent.mkdir(parents=True, exist_ok=True)
            Path(report).write_text(json.dumps(data, indent=2), encoding="utf-8")
    if pipeline.error:
        raise RuntimeError(pipeline.error)
    return bool(pipeline.admin_seen)


class CameraWindow(QOpenGLWidget):
    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline
        self.setWindowTitle("THE MACHINE")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.effect = True
        self.show_metrics = False
        self.saved = False
        self.sequence = 0
        self.frame = None
        self.texture_size = None
        self.positions = {}
        self.display_times = deque(maxlen=3000)
        self.displayed_frames = 0
        self.paint_times = deque(maxlen=3000)
        self.latency_ms = deque(maxlen=3000)
        self.analysis_age_ms = deque(maxlen=3000)
        self.last_paint = time.perf_counter()
        self.gl_renderer = None
        self.program = None

    def initializeGL(self):
        from OpenGL import GL
        from OpenGL.GL.shaders import compileProgram, compileShader
        try:
            self.gl_renderer = GL.glGetString(GL.GL_RENDERER).decode()
            directory = Path(__file__).resolve().parent / "shaders"
            self.program = compileProgram(compileShader((directory / "film.vert").read_text(), GL.GL_VERTEX_SHADER), compileShader((directory / "film.frag").read_text(), GL.GL_FRAGMENT_SHADER))
            self.vertex_buffer = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vertex_buffer)
            vertices = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW)
            self.vertex = GL.glGetAttribLocation(self.program, "p")
            self.uniforms = {name: GL.glGetUniformLocation(self.program, name) for name in ("t", "glitch", "enabled", "res", "tex")}
            self.texture = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
            for option in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, option, GL.GL_LINEAR)
            for option in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, option, GL.GL_CLAMP_TO_EDGE)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        except Exception as error:
            # Qt does not propagate event-handler exceptions back to the CLI.
            self.pipeline.fail(error)

    def paintGL(self):
        if self.program is None or self.pipeline.error:
            return
        from OpenGL import GL
        now = time.perf_counter()
        self.paint_times.append(now)
        fresh = self.pipeline.frames.after(self.sequence, timeout=0)
        if fresh is not None:
            self.frame = fresh
            self.sequence = fresh.sequence
            self.display_times.append(now)
            self.displayed_frames += 1
            self.latency_ms.append((now - fresh.captured_at) * 1000)
        frame = self.frame
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, round(self.width() * dpr), round(self.height() * dpr))
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glClearColor(0.01, 0.015, 0.025, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        if frame is None:
            painter = QPainter(self)
            painter.setPen(QColor("#f2f2f2"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "ACQUIRING CAMERA…")
            painter.end()
            return
        height, width = frame.image.shape[:2]
        scale = min(self.width() / width, self.height() / height)
        rect = QRectF((self.width() - width * scale) / 2, (self.height() - height * scale) / 2, width * scale, height * scale)
        GL.glUseProgram(self.program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glPixelStorei(GL.GL_UNPACK_ROW_LENGTH, 0)
        if fresh is not None:
            if self.texture_size != (width, height):
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, width, height, 0, GL.GL_BGR, GL.GL_UNSIGNED_BYTE, frame.image)
                self.texture_size = width, height
            else:
                GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, width, height, GL.GL_BGR, GL.GL_UNSIGNED_BYTE, frame.image)
        GL.glViewport(round(rect.x() * dpr), round((self.height() - rect.bottom()) * dpr), round(rect.width() * dpr), round(rect.height() * dpr))
        GL.glUniform1i(self.uniforms["tex"], 0)
        GL.glUniform1f(self.uniforms["t"], now - self.pipeline.started_at)
        GL.glUniform1f(self.uniforms["enabled"], float(self.effect))
        GL.glUniform2f(self.uniforms["res"], rect.width() * dpr, rect.height() * dpr)
        with self.pipeline.lock:
            result = self.pipeline.result
        tracks = result["tracks"] if result and now - result["captured_at"] < 0.35 else []
        if result:
            self.analysis_age_ms.append((now - result["captured_at"]) * 1000)
        flashing = any(track["changed_at"] and now - track["changed_at"] < 0.35 for track in tracks)
        GL.glUniform1f(self.uniforms["glitch"], 0.16 if flashing else 0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vertex_buffer)
        GL.glEnableVertexAttribArray(self.vertex)
        GL.glVertexAttribPointer(self.vertex, 2, GL.GL_FLOAT, False, 0, ctypes.c_void_p(0))
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glDisableVertexAttribArray(self.vertex)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glUseProgram(0)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(rect)
        delta = now - self.last_paint
        self.last_paint = now
        active = set()
        for track in tracks:
            active.add(track["id"])
            target = np.asarray(track["box"])
            old = self.positions.get(track["id"], target)
            box = old + (target - old) * (1 - math.exp(-30 * delta))
            self.positions[track["id"]] = box
            age = track["age"] + now - result["finished_at"]
            acquire = 1 + 0.35 * max(0, 1 - age / 0.25)
            side = (box[2] - box[0]) * scale * acquire
            x = rect.x() + (box[0] + box[2]) / 2 * scale - side / 2
            y = rect.y() + (box[1] + box[3]) / 2 * scale - side / 2
            blink = track["changed_at"] and now - track["changed_at"] < 0.45 and int((now - track["changed_at"]) / 0.06) % 2 == 0
            color = QColor("#f2e02a" if track["role"] == "ADMIN" and not blink else "#f2f2f2")
            alpha = max(0, 1 - (track["missing"] + now - result["finished_at"]) / 0.3) if track["missing"] else 1
            painter.setOpacity(alpha)
            self.draw_box(painter, QRectF(x, y, side, side), color)
            if track["role"]:
                font = QFont("Century Gothic")
                font.setPixelSize(round(min(32, max(11, side * 0.095))))
                painter.setFont(font)
                label_width = painter.fontMetrics().horizontalAdvance(track["role"]) + 14
                lx = x + side * 1.12
                if lx + label_width > rect.right() - 4:
                    lx = x - side * 0.12 - label_width
                label = QRectF(lx, y + side / 2 - 12, label_width, 24)
                painter.fillRect(label, color)
                painter.setPen(QColor("#111111"))
                painter.drawText(label, Qt.AlignmentFlag.AlignCenter, track["role"])
        self.positions = {key: value for key, value in self.positions.items() if key in active}
        painter.setOpacity(1)
        admin = next((track for track in tracks if track["role"] == "ADMIN" and track["missing"] == 0), None)
        if admin and rect.width() > 650:
            card = QRectF(rect.right() - 306, rect.bottom() - 159, 280, 115)
            painter.fillRect(card, QColor(3, 5, 7, 220))
            painter.setPen(QColor("#a7acb2"))
            painter.drawRect(card)
            font = QFont("Century Gothic")
            font.setPixelSize(15)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#f2e02a"))
            painter.drawText(QPointF(card.x() + 14, card.y() + 29), "ADMIN IDENTIFIED")
            painter.fillRect(QRectF(card.x(), card.y() + 42, card.width(), 22), QColor("#d3d6d8"))
            font.setPixelSize(11)
            font.setBold(False)
            painter.setFont(font)
            painter.setPen(QColor("#111111"))
            painter.drawText(QPointF(card.x() + 14, card.y() + 57), "SUBJECT: ADMIN")
            painter.setPen(QColor("#f2f2f2"))
            painter.drawText(QPointF(card.x() + 14, card.y() + 86), f'TRACK {admin["id"]:03d}     {"FACE ACQUIRED" if admin["face"] else "TRACKING"}')
            painter.drawText(QPointF(card.x() + 14, card.y() + 105), "SIMULATED IDENTIFICATION" if self.pipeline.demo else "LOCAL IDENTITY MATCH")
        font = QFont("Lucida Console")
        font.setPixelSize(15)
        painter.setFont(font)
        painter.setPen(QColor("#f2f2f2"))
        painter.drawText(QPointF(rect.x() + 24, rect.y() + 32), "FAC ALPH 01 / DEMONSTRATION" if self.pipeline.demo else "FAC ALPH 01")
        painter.drawText(QRectF(rect.right() - 140, rect.y() + 15, 115, 24), Qt.AlignmentFlag.AlignRight, time.strftime("%H:%M:%S"))
        font.setPixelSize(10)
        painter.setFont(font)
        hint = "X · Film effect    F · Full screen    H · Performance    Q · Close"
        if self.show_metrics:
            info = self.pipeline.report()
            video_fps = (len(self.display_times) - 1) / (self.display_times[-1] - self.display_times[0]) if len(self.display_times) > 1 else 0
            provider = "CUDA" if "CUDAExecutionProvider" in self.pipeline.providers.get("body_detection", []) else "CPU"
            hint = f'Video {video_fps:.1f} fps   Inference {info["inference_hz"]:.1f} Hz ({provider})   Frame age {(now - frame.captured_at) * 1000:.0f} ms'
        painter.drawText(QPointF(rect.x() + 24, rect.bottom() - 17), hint)
        if self.pipeline.status == "initializing":
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "INITIALIZING RECOGNITION…")
        painter.end()

    def draw_box(self, painter, rect, color):
        side = rect.width()
        weight = min(4.2, max(1.4, side / 85))
        arm, tick = side * 0.11, side * 0.055
        dash, gap = max(4, side * 0.034), max(3, side * 0.022)
        x, y, right, bottom = rect.x(), rect.y(), rect.right(), rect.bottom()
        pen = QPen(color, weight)
        pen.setDashPattern([dash / weight, gap / weight])
        painter.setPen(pen)
        for a, b in [((x + arm + gap * 0.8, y), (right - arm - gap * 0.8, y)), ((x + arm + gap * 0.8, bottom), (right - arm - gap * 0.8, bottom)), ((x, y + arm + gap * 0.8), (x, bottom - arm - gap * 0.8)), ((right, y + arm + gap * 0.8), (right, bottom - arm - gap * 0.8))]:
            painter.drawLine(QPointF(*a), QPointF(*b))
        pen = QPen(color, weight * 1.7)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        for points in [[(x, y + arm), (x, y), (x + arm, y)], [(right - arm, y), (right, y), (right, y + arm)], [(right, bottom - arm), (right, bottom), (right - arm, bottom)], [(x + arm, bottom), (x, bottom), (x, bottom - arm)]]:
            path = QPainterPath(QPointF(*points[0]))
            for point in points[1:]:
                path.lineTo(QPointF(*point))
            painter.drawPath(path)
        painter.setPen(QPen(color, weight * 1.35))
        for a, b in [((x + side / 2, y), (x + side / 2, y + tick)), ((x + side / 2, bottom), (x + side / 2, bottom - tick)), ((x, y + side / 2), (x + tick, y + side / 2)), ((right, y + side / 2), (right - tick, y + side / 2))]:
            painter.drawLine(QPointF(*a), QPointF(*b))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_X:
            self.effect = not self.effect
        elif event.key() == Qt.Key.Key_H:
            self.show_metrics = not self.show_metrics
        elif event.key() == Qt.Key.Key_F:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif event.key() in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.pipeline.stop.set()
        super().closeEvent(event)

    def metrics(self):
        def rate(values):
            return (len(values) - 1) / (values[-1] - values[0]) if len(values) > 1 and values[-1] > values[0] else 0

        return {"gl_renderer": self.gl_renderer, "displayed_unique_frames": self.displayed_frames, "display_fps": rate(self.display_times), "paint_fps": rate(self.paint_times), "capture_to_paint_ms": {"median": float(np.median(self.latency_ms)) if self.latency_ms else None, "p95": float(np.percentile(self.latency_ms, 95)) if self.latency_ms else None}, "analysis_age_ms": {"median": float(np.median(self.analysis_age_ms)) if self.analysis_age_ms else None, "p95": float(np.percentile(self.analysis_age_ms, 95)) if self.analysis_age_ms else None}}
