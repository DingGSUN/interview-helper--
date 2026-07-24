#!/usr/bin/env python3
"""
面试辅助 - 桌面版 (讯飞实时语音转写)
====================================
置顶小窗口，实时捕获会议软件声音，通过讯飞实时转写识别，AI生成回答要点。
全局快捷键 Ctrl+Shift+H 呼出/隐藏窗口。

启动: python cn_interview_desktop.py

依赖: pip install PyQt5 numpy sounddevice openai websocket-client
"""

import os
import sys
import json
import re
import time
import hashlib
import hmac
import base64
import threading
import ctypes
import numpy as np
from urllib.parse import quote
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
    QLineEdit, QPushButton, QLabel, QSystemTrayIcon, QMenu,
    QAction, QDialog, QFormLayout, QComboBox, QPlainTextEdit,
    QSlider, QFrame, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QIcon, QColor, QTextCursor

# ── 配置 ──────────────────────────────────────────────────────────────────
PROVIDERS = {
    "deepseek": {
        "name": "DeepSeek",
        "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
    },
    "qwen": {
        "name": "通义千问",
        "base_url": os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key": os.environ.get("QWEN_API_KEY", ""),
        "model": os.environ.get("QWEN_MODEL", "qwen-plus"),
    },
    "openai": {
        "name": "OpenAI",
        "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.environ.get("OPENAI_API_KEY", ""),
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o"),
    },
    "ollama": {
        "name": "Ollama (本地)",
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",
        "model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
    },
}

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")


# ── 全局热键 ────────────────────────────────────────────────────────────────
class HotkeyListener(QThread):
    triggered = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = True

    def run(self):
        user32 = ctypes.windll.user32
        was_pressed = False
        while self._running:
            ctrl = user32.GetAsyncKeyState(0x11) & 0x8000
            shift = user32.GetAsyncKeyState(0x10) & 0x8000
            h_key = user32.GetAsyncKeyState(0x48) & 0x8000
            if ctrl and shift and h_key:
                if not was_pressed:
                    was_pressed = True
                    self.triggered.emit()
            else:
                was_pressed = False
            time.sleep(0.08)

    def stop(self):
        self._running = False


# ── AI 调用 ─────────────────────────────────────────────────────────────────
def call_ai(prompt, provider_key):
    from openai import OpenAI
    cfg = PROVIDERS[provider_key]
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
    response = client.chat.completions.create(
        model=cfg["model"],
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


# ── 讯飞实时语音转写 ────────────────────────────────────────────────────────
class XunfeiRTASR:
    """
    讯飞实时语音转写 WebSocket 客户端。
    持续发送 PCM 音频流，实时接收识别结果。
    当检测到一句话说完（最终结果），触发回调。
    """

    def __init__(self, appid, api_key, on_sentence_callback, on_status_callback=None):
        self.appid = appid
        self.api_key = api_key
        self.on_sentence = on_sentence_callback  # 一句话识别完成回调
        self.on_status = on_status_callback or (lambda msg: None)
        self.ws = None
        self._running = False
        self._recv_thread = None
        self._current_text = ""  # 累积中间结果

    def _build_url(self):
        ts = str(int(time.time()))
        base_str = self.appid + ts
        md5_hash = hashlib.md5(base_str.encode("utf-8")).hexdigest()
        signa = base64.b64encode(
            hmac.new(self.api_key.encode("utf-8"), md5_hash.encode("utf-8"), hashlib.sha1).digest()
        ).decode("utf-8")
        url = f"wss://rtasr.xfyun.cn/v1/ws?appid={self.appid}&ts={ts}&signa={quote(signa)}"
        return url

    def connect(self):
        """建立 WebSocket 连接"""
        import websocket
        url = self._build_url()
        print(f"[讯飞] 连接地址: wss://rtasr.xfyun.cn/v1/ws?appid={self.appid}&ts=...&signa=...")
        self.ws = websocket.create_connection(url, timeout=10)
        # 接收握手结果
        result = self.ws.recv()
        print(f"[讯飞] 握手响应: {result}")
        data = json.loads(result)
        if data.get("code") != "0":
            code = data.get("code", "?")
            desc = data.get("desc", "未知错误")
            raise RuntimeError(f"讯飞连接失败 [code={code}]: {desc}")
        self._running = True
        # 启动接收线程
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()
        self.on_status("讯飞连接成功")

    def send_audio(self, pcm_data):
        """发送 PCM 音频数据 (bytes, 16kHz 16bit mono)"""
        if self.ws and self._running:
            try:
                self.ws.send(pcm_data, opcode=0x2)  # binary frame
            except Exception:
                pass

    def _recv_loop(self):
        """持续接收识别结果"""
        while self._running:
            try:
                msg = self.ws.recv()
                if not msg:
                    continue
                data = json.loads(msg)
                action = data.get("action")

                if action == "error":
                    self.on_status(f"讯飞错误: {data.get('desc', '')}")
                    break
                elif action == "result":
                    self._handle_result(data.get("data", ""))
            except Exception as e:
                if self._running:
                    self.on_status(f"接收中断: {e}")
                break

    def _handle_result(self, data_str):
        """解析识别结果"""
        try:
            result = json.loads(data_str)
            # 讯飞返回格式: {"cn": {"st": {"type": "0/1", "rt": [...]}}}
            cn = result.get("cn", {})
            st = cn.get("st", {})
            result_type = st.get("type", "1")  # 0=最终结果, 1=中间结果
            rt_list = st.get("rt", [])

            # 拼接文字
            text = ""
            for rt in rt_list:
                for ws_item in rt.get("ws", []):
                    for cw in ws_item.get("cw", []):
                        text += cw.get("w", "")

            if result_type == "0":
                # 最终结果：一句话说完
                full_text = self._current_text + text
                self._current_text = ""
                if full_text.strip() and len(full_text.strip()) >= 2:
                    self.on_sentence(full_text.strip())
            else:
                # 中间结果：累积
                self._current_text += text

        except (json.JSONDecodeError, KeyError):
            pass

    def close(self):
        """关闭连接"""
        self._running = False
        if self.ws:
            try:
                self.ws.send(json.dumps({"end": True}).encode("utf-8"), opcode=0x2)
                time.sleep(0.5)
                self.ws.close()
            except Exception:
                pass
            self.ws = None


# ── 音频捕获（WASAPI 环回 + 讯飞流式发送）─────────────────────────────────
class AudioCapture:
    """捕获系统音频并实时发送给讯飞"""

    def __init__(self, xunfei_client):
        self.xunfei = xunfei_client
        self.running = False
        self.stream = None
        self._sample_rate = 16000

    def start(self):
        if self.running:
            return
        import sounddevice as sd

        device_idx = self._find_loopback(sd)
        if device_idx is not None:
            dev_info = sd.query_devices(device_idx)
            self._sample_rate = int(dev_info["default_samplerate"])

        self.running = True

        def callback(indata, frames, time_info, status):
            if not self.running:
                return
            # 取单声道
            data = indata[:, 0] if indata.ndim > 1 else indata.flatten()
            # 如果采样率不是 16kHz，需要重采样
            if self._sample_rate != 16000:
                # 简单线性重采样
                ratio = 16000 / self._sample_rate
                new_len = int(len(data) * ratio)
                indices = np.linspace(0, len(data) - 1, new_len)
                data = np.interp(indices, np.arange(len(data)), data)
            # float32 -> int16 PCM
            pcm = (data * 32767).astype(np.int16).tobytes()
            self.xunfei.send_audio(pcm)

        self.stream = sd.InputStream(
            device=device_idx,
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(self._sample_rate * 0.04),  # 40ms 一块，匹配讯飞推荐
            callback=callback,
        )
        self.stream.start()

    def _find_loopback(self, sd):
        try:
            default_output = sd.query_devices(kind="output")
        except Exception:
            default_output = None

        hostapis = sd.query_hostapis()
        wasapi_idx = None
        for i, api in enumerate(hostapis):
            if "WASAPI" in api["name"]:
                wasapi_idx = i
                break
        if wasapi_idx is None:
            return None

        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            if dev["hostapi"] == wasapi_idx and dev["max_input_channels"] > 0:
                if default_output and default_output["name"] in dev["name"]:
                    return i
        for i, dev in enumerate(devices):
            if (dev["hostapi"] == wasapi_idx and dev["max_input_channels"] > 0
                    and "loopback" in dev["name"].lower()):
                return i
        return None

    def stop(self):
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None


# ── 设置管理 ────────────────────────────────────────────────────────────────
def load_settings():
    defaults = {
        "provider": "deepseek",
        "api_key": "",
        "model": "",
        "base_url": "",
        "xf_appid": "",
        "xf_api_key": "",
        "position": "Go后端开发",
        "experience": "1-3年",
        "project_context": "",
        "answer_style": "keypoints",
        "custom_prompt": "",
        "opacity": 90,
        "window_width": 420,
        "window_height": 520,
    }
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            defaults.update(saved)
        except Exception:
            pass
    return defaults


def save_settings(settings):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


# ── 主窗口 ──────────────────────────────────────────────────────────────────
class InterviewHelperWindow(QWidget):
    sig_status = pyqtSignal(str)
    sig_qa = pyqtSignal(str, str)

    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.conversation_history = []
        self.audio_capture = None
        self.xunfei_client = None
        self.is_capturing = False
        self._drag_pos = None
        self._resizing = None

        # 应用 AI 设置
        if self.settings.get("api_key"):
            provider = self.settings.get("provider", "deepseek")
            if provider in PROVIDERS:
                PROVIDERS[provider]["api_key"] = self.settings["api_key"]
            if self.settings.get("model"):
                PROVIDERS[provider]["model"] = self.settings["model"]
            if self.settings.get("base_url"):
                PROVIDERS[provider]["base_url"] = self.settings["base_url"]

        self._init_ui()
        self._init_hotkey()
        self._init_tray()

        self.sig_status.connect(self._update_status)
        self.sig_qa.connect(self._append_qa)

    def _init_ui(self):
        self.setWindowTitle("面试辅助")
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, False)

        w = self.settings.get("window_width", 420)
        h = self.settings.get("window_height", 520)
        self.resize(w, h)
        self.setMinimumSize(300, 200)
        self.setMouseTracking(True)

        opacity = self.settings.get("opacity", 90) / 100.0
        self.setWindowOpacity(opacity)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(0)

        # ── 标题栏 ──
        title_bar = QFrame()
        title_bar.setFixedHeight(32)
        title_bar.setStyleSheet("background: #1e2233; border-bottom: 1px solid #2a2f45;")
        tb_layout = QHBoxLayout(title_bar)
        tb_layout.setContentsMargins(10, 0, 6, 0)
        tb_layout.setSpacing(6)

        self.title_label = QLabel("面试辅助")
        self.title_label.setStyleSheet("color: #8ba4ff; font-size: 12px; font-weight: bold;")
        tb_layout.addWidget(self.title_label)

        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("color: #6b7080; font-size: 11px;")
        tb_layout.addWidget(self.status_label)

        tb_layout.addStretch()

        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(30, 100)
        self.opacity_slider.setValue(self.settings.get("opacity", 90))
        self.opacity_slider.setFixedWidth(60)
        self.opacity_slider.setStyleSheet("""
            QSlider::groove:horizontal { height: 3px; background: #2a2f45; border-radius: 2px; }
            QSlider::handle:horizontal { width: 10px; height: 10px; margin: -4px 0; background: #6c8cff; border-radius: 5px; }
        """)
        self.opacity_slider.valueChanged.connect(self._on_opacity_change)
        tb_layout.addWidget(self.opacity_slider)

        btn_settings = QPushButton("S")
        btn_settings.setFixedSize(24, 24)
        btn_settings.setToolTip("设置")
        btn_settings.setStyleSheet("QPushButton { color: #6b7080; border: none; font-size: 12px; font-weight:bold; } QPushButton:hover { color: #8ba4ff; }")
        btn_settings.clicked.connect(self._open_settings)
        tb_layout.addWidget(btn_settings)

        btn_hide = QPushButton("X")
        btn_hide.setFixedSize(24, 24)
        btn_hide.setStyleSheet("QPushButton { color: #6b7080; border: none; font-size: 12px; font-weight:bold; } QPushButton:hover { color: #f87171; }")
        btn_hide.clicked.connect(self.hide)
        tb_layout.addWidget(btn_hide)

        layout.addWidget(title_bar)

        # ── 内容区 ──
        self.content = QTextEdit()
        self.content.setReadOnly(True)
        self.content.setStyleSheet("""
            QTextEdit {
                background: #12141d; color: #e0e2ea; border: none;
                padding: 12px; font-size: 13px;
                font-family: 'Microsoft YaHei', sans-serif;
            }
        """)
        self.content.setPlaceholderText("等待面试问题...\n\n点击「开始监听」捕获会议声音\n或在下方输入框手动输入问题")
        layout.addWidget(self.content, 1)

        # ── 底部控制栏 ──
        bottom = QFrame()
        bottom.setFixedHeight(44)
        bottom.setStyleSheet("background: #1a1d28; border-top: 1px solid #2a2f45;")
        bottom_layout = QHBoxLayout(bottom)
        bottom_layout.setContentsMargins(8, 6, 8, 6)
        bottom_layout.setSpacing(6)

        self.btn_capture = QPushButton("开始监听")
        self.btn_capture.setFixedHeight(30)
        self.btn_capture.setStyleSheet("""
            QPushButton { background: #6c8cff; color: white; border: none; border-radius: 6px; padding: 0 14px; font-size: 12px; font-weight: bold; }
            QPushButton:hover { background: #5a7af0; }
        """)
        self.btn_capture.clicked.connect(self._toggle_capture)
        bottom_layout.addWidget(self.btn_capture)

        self.input_box = QLineEdit()
        self.input_box.setFixedHeight(30)
        self.input_box.setPlaceholderText("手动输入问题，按 Enter...")
        self.input_box.setStyleSheet("""
            QLineEdit { background: #0e1018; color: #e0e2ea; border: 1px solid #2a2f45; border-radius: 6px; padding: 0 10px; font-size: 12px; }
            QLineEdit:focus { border-color: #6c8cff; }
        """)
        self.input_box.returnPressed.connect(self._send_manual)
        bottom_layout.addWidget(self.input_box, 1)

        btn_send = QPushButton("发送")
        btn_send.setFixedSize(44, 30)
        btn_send.setStyleSheet("""
            QPushButton { background: #2a2f45; color: #b0b4c4; border: none; border-radius: 6px; font-size: 12px; }
            QPushButton:hover { background: #363c58; color: #e0e2ea; }
        """)
        btn_send.clicked.connect(self._send_manual)
        bottom_layout.addWidget(btn_send)

        layout.addWidget(bottom)

        self.setObjectName("mainWindow")
        self.setStyleSheet("#mainWindow { background: #12141d; border: 1px solid #2a2f45; }")

        # 拖动
        title_bar.mousePressEvent = self._start_drag
        title_bar.mouseMoveEvent = self._do_drag
        self.title_label.mousePressEvent = self._start_drag
        self.title_label.mouseMoveEvent = self._do_drag
        self.status_label.mousePressEvent = self._start_drag
        self.status_label.mouseMoveEvent = self._do_drag

    def _start_drag(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()

    def _do_drag(self, event):
        if self._drag_pos and event.buttons() & Qt.LeftButton:
            self.move(event.globalPos() - self._drag_pos)
            event.accept()

    # ── 边缘拖拽调整大小 ──
    BORDER = 8

    def _get_resize_dir(self, pos):
        x, y = pos.x(), pos.y()
        w, h = self.width(), self.height()
        b = self.BORDER
        left = x < b
        right = x > w - b
        top = y < b
        bottom = y > h - b
        if top and left: return 'top-left'
        if top and right: return 'top-right'
        if bottom and left: return 'bottom-left'
        if bottom and right: return 'bottom-right'
        if left: return 'left'
        if right: return 'right'
        if top: return 'top'
        if bottom: return 'bottom'
        return None

    def _cursor_for_dir(self, d):
        cursor_map = {
            'left': Qt.SizeHorCursor, 'right': Qt.SizeHorCursor,
            'top': Qt.SizeVerCursor, 'bottom': Qt.SizeVerCursor,
            'top-left': Qt.SizeFDiagCursor, 'bottom-right': Qt.SizeFDiagCursor,
            'top-right': Qt.SizeBDiagCursor, 'bottom-left': Qt.SizeBDiagCursor,
        }
        return cursor_map.get(d, Qt.ArrowCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            d = self._get_resize_dir(event.pos())
            if d:
                self._resizing = d
                self._resize_start = event.globalPos()
                self._resize_geo = self.geometry()
                event.accept()
                return
        self._resizing = None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._resizing and event.buttons() & Qt.LeftButton:
            delta = event.globalPos() - self._resize_start
            geo = self._resize_geo
            x, y, w, h = geo.x(), geo.y(), geo.width(), geo.height()
            min_w, min_h = self.minimumWidth(), self.minimumHeight()
            d = self._resizing
            if 'right' in d:
                w = max(min_w, w + delta.x())
            if 'bottom' in d:
                h = max(min_h, h + delta.y())
            if 'left' in d:
                new_w = max(min_w, w - delta.x())
                x = x + (w - new_w)
                w = new_w
            if 'top' in d:
                new_h = max(min_h, h - delta.y())
                y = y + (h - new_h)
                h = new_h
            self.setGeometry(x, y, w, h)
            event.accept()
        else:
            d = self._get_resize_dir(event.pos())
            self.setCursor(self._cursor_for_dir(d) if d else Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._resizing:
            self._resizing = None
            self.settings['window_width'] = self.width()
            self.settings['window_height'] = self.height()
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event):
        if hasattr(self, 'settings'):
            self.settings['window_width'] = self.width()
            self.settings['window_height'] = self.height()
        super().resizeEvent(event)

    # ── 热键 & 托盘 ──
    def _init_hotkey(self):
        self.hotkey_thread = HotkeyListener()
        self.hotkey_thread.triggered.connect(self._toggle_visibility)
        self.hotkey_thread.start()

    def _toggle_visibility(self):
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.activateWindow()

    def _init_tray(self):
        self.tray = QSystemTrayIcon(self)
        from PyQt5.QtGui import QPixmap, QPainter
        pixmap = QPixmap(32, 32)
        pixmap.fill(QColor("#6c8cff"))
        painter = QPainter(pixmap)
        painter.setPen(QColor("white"))
        painter.setFont(QFont("Arial", 16, QFont.Bold))
        painter.drawText(pixmap.rect(), Qt.AlignCenter, "M")
        painter.end()
        self.tray.setIcon(QIcon(pixmap))
        self.tray.setToolTip("面试辅助 (Ctrl+Shift+H 呼出/隐藏)")

        menu = QMenu()
        act_show = QAction("显示/隐藏", self)
        act_show.triggered.connect(self._toggle_visibility)
        menu.addAction(act_show)
        act_settings = QAction("设置", self)
        act_settings.triggered.connect(self._open_settings)
        menu.addAction(act_settings)
        menu.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.triggered.connect(self._quit)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda r: self._toggle_visibility() if r == QSystemTrayIcon.DoubleClick else None)
        self.tray.show()

    def _on_opacity_change(self, value):
        self.setWindowOpacity(value / 100.0)
        self.settings["opacity"] = value

    # ── 监听控制 ──
    def _toggle_capture(self):
        if self.is_capturing:
            self._stop_capture()
        else:
            self._start_capture()

    def _start_capture(self):
        xf_appid = self.settings.get("xf_appid", "").strip()
        xf_api_key = self.settings.get("xf_api_key", "").strip()
        if not xf_appid or not xf_api_key:
            self.sig_status.emit("请先在设置中填写讯飞 APPID 和 API Key")
            QMessageBox.warning(self, "缺少配置", "请先打开设置，填写讯飞的 APPID 和 API Key。\n\n注意：必须是「实时语音转写」服务的凭证，\n不是「语音听写」或「方言识别」的。")
            return

        print(f"[讯飞] 使用 APPID: {xf_appid[:4]}****  (长度={len(xf_appid)})")

        try:
            self.sig_status.emit("正在连接讯飞...")
            self.xunfei_client = XunfeiRTASR(
                appid=xf_appid,
                api_key=xf_api_key,
                on_sentence_callback=self._on_sentence,
                on_status_callback=lambda msg: self.sig_status.emit(msg),
            )
            self.xunfei_client.connect()

            self.audio_capture = AudioCapture(self.xunfei_client)
            self.audio_capture.start()

            self.is_capturing = True
            self.btn_capture.setText("停止监听")
            self.btn_capture.setStyleSheet("""
                QPushButton { background: #f87171; color: white; border: none; border-radius: 6px; padding: 0 14px; font-size: 12px; font-weight: bold; }
                QPushButton:hover { background: #e05555; }
            """)
            self.sig_status.emit("监听中... (讯飞实时转写)")
        except Exception as e:
            err_msg = str(e)
            print(f"[错误] 启动监听失败: {err_msg}")
            self.sig_status.emit("启动失败（详情见弹窗）")
            QMessageBox.critical(self, "启动监听失败", err_msg)

    def _stop_capture(self):
        if self.audio_capture:
            self.audio_capture.stop()
        if self.xunfei_client:
            self.xunfei_client.close()
        self.is_capturing = False
        self.btn_capture.setText("开始监听")
        self.btn_capture.setStyleSheet("""
            QPushButton { background: #6c8cff; color: white; border: none; border-radius: 6px; padding: 0 14px; font-size: 12px; font-weight: bold; }
            QPushButton:hover { background: #5a7af0; }
        """)
        self.sig_status.emit("已停止监听")

    def _on_sentence(self, text):
        """讯飞识别出一句完整的话"""
        self.sig_status.emit(f"识别: {text[:30]}...")
        self._generate_answer(text)

    def _send_manual(self):
        text = self.input_box.text().strip()
        if not text:
            return
        self.input_box.clear()
        self._generate_answer(text)

    # ── AI 回答 ──
    def _generate_answer(self, question):
        provider = self.settings.get("provider", "deepseek")
        cfg = PROVIDERS.get(provider, PROVIDERS["deepseek"])
        if not cfg["api_key"] and provider != "ollama":
            self.sig_qa.emit(question, "[错误] 未配置 API Key，请打开设置填写")
            return

        self.conversation_history.append(question)

        def work():
            try:
                context_str = ""
                if len(self.conversation_history) > 1:
                    recent = self.conversation_history[-8:-1]
                    context_str = "\n".join(f"- {q}" for q in recent)
                    context_str = f"\n本次面试中之前的问题:\n{context_str}\n"

                project_ctx = ""
                if self.settings.get("project_context"):
                    project_ctx = f"\n【面试者的项目经历】\n{self.settings['project_context']}\n请结合以上项目经历来组织回答。\n"

                style_map = {
                    "keypoints": "用精炼的要点形式回答，每个要点1-2句话，总共3-6个要点。突出关键词和核心概念。",
                    "detailed": "给出较为详细的回答，包含原理解释和应用场景，约200-400字。",
                    "brief": "极简回答，只给2-3个关键词或一句话总结。",
                }
                style_instr = style_map.get(self.settings.get("answer_style", "keypoints"), style_map["keypoints"])

                custom_instr = ""
                if self.settings.get("custom_prompt"):
                    custom_instr = f"\n额外要求: {self.settings['custom_prompt']}\n"

                prompt = f"""你是一位资深的国内互联网技术面试辅导专家。面试者正在参加实时技术面试，需要你快速提供回答要点。

【面试岗位】{self.settings.get('position', 'Go后端开发')}（{self.settings.get('experience', '1-3年')}经验）
{project_ctx}{context_str}
【面试官的问题】
"{question}"

【回答要求】
{style_instr}
- 回答准确专业，符合国内互联网面试期望
- 八股文给标准答案要点
- 项目题引导如何展开讲述
- 系统设计给设计思路和关键考量
- 算法题给解题思路和关键步骤
- 用中文回答
{custom_instr}
直接输出回答要点，不要加前缀。"""

                answer = call_ai(prompt, provider)
                self.sig_qa.emit(question, answer)
                self.sig_status.emit("就绪")
            except Exception as e:
                self.sig_qa.emit(question, f"[错误] {e}")
                self.sig_status.emit("出错")

        threading.Thread(target=work, daemon=True).start()

    def _update_status(self, msg):
        self.status_label.setText(msg)

    def _append_qa(self, question, answer):
        cursor = self.content.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertHtml(
            f'<div style="margin-top:12px; margin-bottom:6px;">'
            f'<span style="background:#6c8cff; color:white; padding:1px 6px; border-radius:3px; font-size:11px;">Q</span> '
            f'<span style="color:#8ba4ff; font-weight:bold; font-size:13px;">{self._esc(question)}</span>'
            f'</div>'
        )
        answer_html = self._esc(answer).replace("\n", "<br>")
        cursor.insertHtml(
            f'<div style="color:#d0d4e0; font-size:13px; line-height:1.7; margin-bottom:8px; '
            f'padding:8px 10px; background:#1a1d28; border-radius:6px; border-left:3px solid #6c8cff;">'
            f'{answer_html}</div>'
        )
        cursor.insertHtml('<hr style="border:none; border-top:1px solid #2a2f45; margin:8px 0;">')
        self.content.setTextCursor(cursor)
        self.content.verticalScrollBar().setValue(self.content.verticalScrollBar().maximum())

    def _esc(self, text):
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    # ── 设置 ──
    def _open_settings(self):
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec_() == QDialog.Accepted:
            self.settings = dlg.get_settings()
            save_settings(self.settings)
            provider = self.settings.get("provider", "deepseek")
            if provider in PROVIDERS:
                if self.settings.get("api_key"):
                    PROVIDERS[provider]["api_key"] = self.settings["api_key"]
                if self.settings.get("model"):
                    PROVIDERS[provider]["model"] = self.settings["model"]
                if self.settings.get("base_url"):
                    PROVIDERS[provider]["base_url"] = self.settings["base_url"]
            self.setWindowOpacity(self.settings.get("opacity", 90) / 100.0)
            self.opacity_slider.setValue(self.settings.get("opacity", 90))

    def _quit(self):
        self._stop_capture()
        self.hotkey_thread.stop()
        self.tray.hide()
        QApplication.quit()

    def closeEvent(self, event):
        event.ignore()
        self.hide()


# ── 设置对话框 ──────────────────────────────────────────────────────────────
class SettingsDialog(QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = dict(settings)
        self.setWindowTitle("设置")
        self.setFixedSize(460, 580)
        self.setStyleSheet("""
            QDialog { background: #1a1d28; }
            QLabel { color: #b0b4c4; font-size: 12px; }
            QLineEdit, QComboBox, QPlainTextEdit {
                background: #0e1018; color: #e0e2ea; border: 1px solid #2a2f45;
                border-radius: 6px; padding: 6px 10px; font-size: 12px;
            }
            QLineEdit:focus, QPlainTextEdit:focus { border-color: #6c8cff; }
            QPushButton { background: #6c8cff; color: white; border: none; border-radius: 6px; padding: 8px 20px; font-size: 12px; font-weight: bold; }
            QPushButton:hover { background: #5a7af0; }
            QPushButton#cancel { background: #2a2f45; color: #b0b4c4; }
            QPushButton#cancel:hover { background: #363c58; }
        """)
        self._init_ui()

    def _init_ui(self):
        layout = QFormLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(20, 16, 20, 16)

        # 讯飞配置
        lbl_xf = QLabel("── 讯飞语音识别 ──")
        lbl_xf.setStyleSheet("color: #8ba4ff; font-weight: bold; font-size: 12px;")
        layout.addRow(lbl_xf)

        self.txt_xf_appid = QLineEdit()
        self.txt_xf_appid.setText(self.settings.get("xf_appid", ""))
        self.txt_xf_appid.setPlaceholderText("讯飞开放平台 APPID")
        layout.addRow("讯飞 APPID:", self.txt_xf_appid)

        self.txt_xf_key = QLineEdit()
        self.txt_xf_key.setEchoMode(QLineEdit.Password)
        self.txt_xf_key.setText(self.settings.get("xf_api_key", ""))
        self.txt_xf_key.setPlaceholderText("讯飞开放平台 APIKey")
        layout.addRow("讯飞 APIKey:", self.txt_xf_key)

        # AI 配置
        lbl_ai = QLabel("── AI 回答 ──")
        lbl_ai.setStyleSheet("color: #8ba4ff; font-weight: bold; font-size: 12px;")
        layout.addRow(lbl_ai)

        self.cmb_provider = QComboBox()
        self.cmb_provider.addItems(list(PROVIDERS.keys()))
        self.cmb_provider.setCurrentText(self.settings.get("provider", "deepseek"))
        layout.addRow("AI 提供商:", self.cmb_provider)

        self.txt_api_key = QLineEdit()
        self.txt_api_key.setEchoMode(QLineEdit.Password)
        self.txt_api_key.setText(self.settings.get("api_key", ""))
        layout.addRow("API Key:", self.txt_api_key)

        self.txt_model = QLineEdit()
        self.txt_model.setText(self.settings.get("model", ""))
        self.txt_model.setPlaceholderText("留空用默认模型")
        layout.addRow("模型:", self.txt_model)

        self.txt_base_url = QLineEdit()
        self.txt_base_url.setText(self.settings.get("base_url", ""))
        self.txt_base_url.setPlaceholderText("留空用默认地址")
        layout.addRow("API 地址:", self.txt_base_url)

        # 面试配置
        lbl_interview = QLabel("── 面试设置 ──")
        lbl_interview.setStyleSheet("color: #8ba4ff; font-weight: bold; font-size: 12px;")
        layout.addRow(lbl_interview)

        self.txt_position = QLineEdit()
        self.txt_position.setText(self.settings.get("position", "Go后端开发"))
        layout.addRow("面试岗位:", self.txt_position)

        self.txt_experience = QLineEdit()
        self.txt_experience.setText(self.settings.get("experience", "1-3年"))
        layout.addRow("经验年限:", self.txt_experience)

        self.cmb_style = QComboBox()
        self.cmb_style.addItems(["keypoints", "detailed", "brief"])
        self.cmb_style.setCurrentText(self.settings.get("answer_style", "keypoints"))
        layout.addRow("回答风格:", self.cmb_style)

        self.txt_project = QPlainTextEdit()
        self.txt_project.setPlainText(self.settings.get("project_context", ""))
        self.txt_project.setPlaceholderText("填入项目经历，AI会结合项目组织回答")
        self.txt_project.setMaximumHeight(80)
        layout.addRow("项目上下文:", self.txt_project)

        self.txt_custom = QLineEdit()
        self.txt_custom.setText(self.settings.get("custom_prompt", ""))
        self.txt_custom.setPlaceholderText("可选，额外要求")
        layout.addRow("自定义提示:", self.txt_custom)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("保存")
        btn_save.clicked.connect(self.accept)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_save)
        layout.addRow(btn_layout)

    def get_settings(self):
        self.settings["xf_appid"] = self.txt_xf_appid.text().strip()
        self.settings["xf_api_key"] = self.txt_xf_key.text().strip()
        self.settings["provider"] = self.cmb_provider.currentText()
        self.settings["api_key"] = self.txt_api_key.text().strip()
        self.settings["model"] = self.txt_model.text().strip()
        self.settings["base_url"] = self.txt_base_url.text().strip()
        self.settings["position"] = self.txt_position.text().strip()
        self.settings["experience"] = self.txt_experience.text().strip()
        self.settings["answer_style"] = self.cmb_style.currentText()
        self.settings["project_context"] = self.txt_project.toPlainText().strip()
        self.settings["custom_prompt"] = self.txt_custom.text().strip()
        return self.settings


# ── 启动 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    window = InterviewHelperWindow()
    window.show()

    print("=" * 40)
    print("  面试辅助 - 桌面版 (讯飞实时转写)")
    print("  全局快捷键: Ctrl+Shift+H 显示/隐藏")
    print("  关闭窗口会最小化到系统托盘")
    print("=" * 40)

    sys.exit(app.exec_())
