#!/usr/bin/env python3
"""
国内面试实战辅助工具
====================
实时捕获电脑声音（腾讯会议/飞书/钉钉等），语音识别转文字，
AI 生成回答要点提示 - 帮助你在面试中快速组织思路。

核心改造（相比原版 interview_helper.py）：
1. 音频捕获：WASAPI 环回录音，直接捕获会议软件声音，无需麦克风
2. 语音识别：faster-whisper 本地识别（离线可用）或 OpenAI Whisper API
3. Prompt：针对国内技术面试（八股/项目深挖/系统设计），输出精炼要点
4. UI：去掉翻译，聚焦回答要点，支持手动输入兜底

启动:  python cn_interview_helper.py
访问:  http://localhost:5001

依赖安装:
  pip install flask flask-socketio openai numpy sounddevice faster-whisper
"""

import os
import io
import json
import re
import time
import wave
import threading
import numpy as np
from flask import Flask, render_template_string
from flask_socketio import SocketIO, emit

# ── 配置 ──────────────────────────────────────────────────────────────────
DEFAULT_PORT = int(os.environ.get("PORT", 5001))

# AI 提供商配置（用于生成回答）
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
    "groq": {
        "name": "Groq (快速)",
        "base_url": os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        "api_key": os.environ.get("GROQ_API_KEY", ""),
        "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
    },
    "ollama": {
        "name": "Ollama (本地)",
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",
        "model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
    },
}

# 语音识别配置
ASR_CONFIG = {
    "method": os.environ.get("ASR_METHOD", "local"),  # "local" 或 "api"
    # faster-whisper 本地模型: tiny/base/small/medium/large-v3
    "local_model": os.environ.get("WHISPER_MODEL", "small"),
    # API 方式（OpenAI Whisper API 或兼容接口）
    "api_base_url": os.environ.get("WHISPER_API_BASE_URL", "https://api.openai.com/v1"),
    "api_key": os.environ.get("WHISPER_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
    "api_model": os.environ.get("WHISPER_API_MODEL", "whisper-1"),
}

# 音频捕获配置
AUDIO_CONFIG = {
    "silence_threshold": float(os.environ.get("SILENCE_THRESHOLD", "0.01")),
    "silence_duration": float(os.environ.get("SILENCE_DURATION", "2.0")),
    "min_speech_duration": float(os.environ.get("MIN_SPEECH_DURATION", "1.0")),
    "max_speech_duration": float(os.environ.get("MAX_SPEECH_DURATION", "30.0")),
    "sample_rate": 16000,
}

# 面试设置
interview_settings = {
    "provider": "deepseek",
    "position": os.environ.get("INTERVIEW_POSITION", "Go后端开发"),
    "experience": os.environ.get("INTERVIEW_EXPERIENCE", "1-3年"),
    "project_context": "",
    "answer_style": "keypoints",  # keypoints / detailed / brief
    "custom_prompt": "",
}

# ── Flask 应用 ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24).hex()
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── 全局状态 ────────────────────────────────────────────────────────────────
conversation_history = []
msg_counter = 0
audio_engine = None


# ── AI 调用 ─────────────────────────────────────────────────────────────────
def call_ai(prompt, provider_key):
    """统一的 AI 调用接口"""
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


def call_whisper_api(audio_data, sample_rate):
    """通过 API 进行语音识别"""
    from openai import OpenAI
    client = OpenAI(
        api_key=ASR_CONFIG["api_key"],
        base_url=ASR_CONFIG["api_base_url"],
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        int_data = (audio_data * 32767).astype(np.int16)
        wf.writeframes(int_data.tobytes())
    buf.seek(0)
    buf.name = "audio.wav"

    response = client.audio.transcriptions.create(
        model=ASR_CONFIG["api_model"],
        file=buf,
        language="zh",
    )
    return response.text.strip()


# ── 语音识别引擎 ────────────────────────────────────────────────────────────
class LocalWhisperEngine:
    """本地 faster-whisper 语音识别"""

    def __init__(self, model_size="small"):
        self.model = None
        self.model_size = model_size
        self._lock = threading.Lock()

    def load(self):
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            try:
                from faster_whisper import WhisperModel
                print(f"[ASR] 加载本地 Whisper 模型: {self.model_size} ...")
                self.model = WhisperModel(
                    self.model_size,
                    device="auto",
                    compute_type="auto",
                )
                print(f"[ASR] 模型加载完成")
            except ImportError:
                raise RuntimeError(
                    "未安装 faster-whisper，请运行: pip install faster-whisper\n"
                    "或设置环境变量 ASR_METHOD=api 使用 API 识别"
                )

    def transcribe(self, audio_data, sample_rate):
        self.load()
        segments, info = self.model.transcribe(
            audio_data,
            language="zh",
            beam_size=5,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments)
        return text.strip()


local_whisper = LocalWhisperEngine(ASR_CONFIG["local_model"])


# ── 音频捕获引擎（WASAPI 环回）─────────────────────────────────────────────
class AudioCaptureEngine:
    """
    通过 WASAPI 环回捕获系统音频输出（会议软件的声音）。
    使用能量检测做 VAD，静默超时后触发语音识别。
    """

    def __init__(self):
        self.running = False
        self.thread = None
        self.audio_buffer = []
        self.is_speaking = False
        self.silence_start = None
        self.speech_start = None
        self.stream = None
        self.device_info = None
        self._actual_sample_rate = AUDIO_CONFIG["sample_rate"]

    def find_loopback_device(self):
        """查找 WASAPI 环回设备"""
        import sounddevice as sd

        try:
            default_output = sd.query_devices(kind="output")
            print(f"[Audio] 默认输出设备: {default_output['name']}")
        except Exception:
            default_output = None

        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        wasapi_idx = None
        for i, api in enumerate(hostapis):
            if "WASAPI" in api["name"]:
                wasapi_idx = i
                break

        if wasapi_idx is None:
            raise RuntimeError("未找到 WASAPI 音频接口，请确认 Windows 音频服务正常")

        # 优先找默认输出设备对应的 loopback
        for i, dev in enumerate(devices):
            if dev["hostapi"] == wasapi_idx and dev["max_input_channels"] > 0:
                if default_output and default_output["name"] in dev["name"]:
                    self.device_info = dev
                    print(f"[Audio] 找到环回设备: {dev['name']}")
                    return i

        # 找任何包含 loopback 的 WASAPI 输入设备
        for i, dev in enumerate(devices):
            if (dev["hostapi"] == wasapi_idx
                    and dev["max_input_channels"] > 0
                    and "loopback" in dev["name"].lower()):
                self.device_info = dev
                print(f"[Audio] 找到环回设备: {dev['name']}")
                return i

        # 兜底：使用默认输入设备
        print("[Audio] 警告: 未找到 WASAPI 环回设备，将使用默认输入设备（麦克风）")
        print("[Audio] 提示: 安装 VB-Audio Virtual Cable 可获得环回捕获能力")
        return None

    def start(self):
        """开始捕获"""
        if self.running:
            return

        import sounddevice as sd

        device_idx = self.find_loopback_device()

        # 确定采样率
        if self.device_info:
            self._actual_sample_rate = int(self.device_info["default_samplerate"])
        else:
            self._actual_sample_rate = AUDIO_CONFIG["sample_rate"]

        self.running = True
        self.audio_buffer = []
        self.is_speaking = False
        self.silence_start = None
        self.speech_start = None

        def audio_callback(indata, frames, time_info, status):
            if not self.running:
                return
            data = indata[:, 0] if indata.ndim > 1 else indata.flatten()
            rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))

            now = time.time()
            threshold = AUDIO_CONFIG["silence_threshold"]

            if rms > threshold:
                if not self.is_speaking:
                    self.is_speaking = True
                    self.speech_start = now
                    self.audio_buffer = []
                    socketio.emit("status", {"state": "listening", "msg": "检测到语音..."})

                self.audio_buffer.append(data.copy())
                self.silence_start = None

                if now - self.speech_start > AUDIO_CONFIG["max_speech_duration"]:
                    self._process_speech()
            else:
                if self.is_speaking:
                    if self.silence_start is None:
                        self.silence_start = now
                    elif now - self.silence_start >= AUDIO_CONFIG["silence_duration"]:
                        self._process_speech()

        try:
            self.stream = sd.InputStream(
                device=device_idx,
                samplerate=self._actual_sample_rate,
                channels=1,
                dtype="float32",
                blocksize=int(self._actual_sample_rate * 0.1),
                callback=audio_callback,
            )
            self.stream.start()
            socketio.emit("status", {"state": "ready", "msg": "音频捕获已启动，等待语音..."})
            print(f"[Audio] 音频捕获已启动 (采样率: {self._actual_sample_rate}Hz)")
        except Exception as e:
            self.running = False
            socketio.emit("status", {"state": "error", "msg": f"音频启动失败: {str(e)}"})
            raise

    def _process_speech(self):
        """处理捕获到的语音片段"""
        if not self.audio_buffer:
            self.is_speaking = False
            return

        total_duration = len(self.audio_buffer) * 0.1
        if total_duration < AUDIO_CONFIG["min_speech_duration"]:
            self.audio_buffer = []
            self.is_speaking = False
            self.silence_start = None
            self.speech_start = None
            return

        audio_data = np.concatenate(self.audio_buffer)
        self.audio_buffer = []
        self.is_speaking = False
        self.silence_start = None
        self.speech_start = None

        socketio.emit("status", {"state": "working", "msg": "正在识别语音..."})
        thread = threading.Thread(
            target=self._transcribe_and_process,
            args=(audio_data, self._actual_sample_rate),
            daemon=True,
        )
        thread.start()

    def _transcribe_and_process(self, audio_data, sample_rate):
        """语音识别 + AI 生成回答"""
        global msg_counter
        try:
            if ASR_CONFIG["method"] == "local":
                text = local_whisper.transcribe(audio_data, sample_rate)
            else:
                text = call_whisper_api(audio_data, sample_rate)

            if not text or len(text.strip()) < 2:
                socketio.emit("status", {"state": "ready", "msg": "未识别到有效语音"})
                return

            socketio.emit("transcription", {"text": text})

            msg_counter += 1
            msg_id = msg_counter
            socketio.emit("processing", {"id": msg_id, "question": text})
            _generate_answer(text, msg_id)

        except Exception as e:
            socketio.emit("status", {"state": "error", "msg": f"识别失败: {str(e)}"})

    def stop(self):
        """停止捕获"""
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        socketio.emit("status", {"state": "stopped", "msg": "音频捕获已停止"})
        print("[Audio] 音频捕获已停止")


# ── AI 回答生成 ─────────────────────────────────────────────────────────────
def _generate_answer(question, msg_id):
    """根据面试问题生成回答要点"""
    provider = interview_settings.get("provider", "deepseek")
    cfg = PROVIDERS.get(provider, PROVIDERS["deepseek"])

    if not cfg["api_key"] and provider != "ollama":
        socketio.emit("error", {
            "id": msg_id,
            "message": f"未配置 {cfg['name']} 的 API Key，请在设置中填写"
        })
        return

    conversation_history.append({"role": "question", "text": question})

    def process():
        try:
            context_str = ""
            if len(conversation_history) > 1:
                recent = conversation_history[-8:]
                context_str = "\n".join(
                    f"- {item['text']}" for item in recent[:-1]
                )
                context_str = f"\n本次面试中之前的问题:\n{context_str}\n"

            project_ctx = ""
            if interview_settings["project_context"]:
                project_ctx = f"""
【面试者的项目经历】
{interview_settings['project_context']}
请结合以上项目经历来组织回答，尽量关联到实际项目经验。
"""

            style_map = {
                "keypoints": "用精炼的要点形式回答，每个要点1-2句话，总共3-6个要点。突出关键词和核心概念，方便快速扫读。",
                "detailed": "给出较为详细的回答，包含原理解释、实际应用场景和注意事项，约200-400字。",
                "brief": "极简回答，只给出最核心的2-3个关键词或一句话总结，用于快速回忆。",
            }
            style_instr = style_map.get(
                interview_settings["answer_style"], style_map["keypoints"]
            )

            custom_instr = ""
            if interview_settings["custom_prompt"]:
                custom_instr = f"\n额外要求: {interview_settings['custom_prompt']}\n"

            prompt = f"""你是一位资深的国内互联网技术面试辅导专家。面试者正在参加一场实时技术面试，需要你快速提供回答要点提示。

【面试岗位】{interview_settings['position']}（{interview_settings['experience']}经验）
{project_ctx}
{context_str}
【面试官刚说的问题】
"{question}"

【回答要求】
{style_instr}
- 回答要准确、专业，符合国内互联网面试的期望
- 如果是八股文类问题，给出标准答案要点
- 如果是项目相关问题，引导面试者如何展开讲述
- 如果是系统设计题，给出设计思路和关键考量
- 如果是算法题，给出解题思路和关键步骤
- 用中文回答
{custom_instr}
请直接输出回答要点，不要加"以下是回答"之类的前缀。"""

            result_text = call_ai(prompt, provider)

            socketio.emit("result", {
                "id": msg_id,
                "question": question,
                "answer": result_text,
            })
            socketio.emit("status", {"state": "ready", "msg": "回答已生成，等待下一个问题..."})

        except Exception as e:
            err_msg = str(e)
            if "api_key" in err_msg.lower() or "auth" in err_msg.lower():
                err_msg = f"认证失败 - 请检查 {cfg['name']} 的 API Key"
            elif "model" in err_msg.lower() and "not" in err_msg.lower():
                err_msg = f"模型 '{cfg['model']}' 不存在 - 请在设置中检查模型名"
            elif "connection" in err_msg.lower() or "connect" in err_msg.lower():
                err_msg = "连接失败 - 请检查网络或 API 地址"
            socketio.emit("error", {"id": msg_id, "message": err_msg})

    thread = threading.Thread(target=process, daemon=True)
    thread.start()


# ── HTML 前端 ───────────────────────────────────────────────────────────────
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>面试辅助</title>
<style>
  :root {
    --bg: #0a0b10;
    --bg2: #12141d;
    --card: #1a1d28;
    --border: #262a3a;
    --accent: #6c8cff;
    --accent2: #8ba4ff;
    --accent-glow: rgba(108,140,255,.12);
    --text: #e8eaf0;
    --text2: #b0b4c4;
    --muted: #5c6178;
    --green: #34d399;
    --green-bg: rgba(52,211,153,.08);
    --orange: #fbbf24;
    --red: #f87171;
    --radius: 12px;
    --font-size: 14px;
  }
  [data-theme="light"] {
    --bg: #f5f6fa;
    --bg2: #ebedf4;
    --card: #ffffff;
    --border: #dce0ea;
    --text: #1a1d2e;
    --text2: #4a4e62;
    --muted: #8b90a5;
    --accent-glow: rgba(108,140,255,.06);
    --green-bg: rgba(52,211,153,.05);
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: -apple-system, 'Microsoft YaHei', 'PingFang SC', sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    font-size: var(--font-size);
  }
  .header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 20px;
    background: var(--card);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { font-size: 16px; font-weight: 600; color: var(--accent); }
  .status-badge {
    font-size: 11px; padding: 3px 10px; border-radius: 20px;
    background: var(--green-bg); color: var(--green);
    border: 1px solid rgba(52,211,153,.3);
    display: flex; align-items: center; gap: 5px;
  }
  .status-badge .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--green); }
  .status-badge.idle .dot { background: var(--muted); }
  .status-badge.idle { color: var(--muted); border-color: var(--border); background: transparent; }
  .status-badge.error .dot { background: var(--red); }
  .status-badge.error { color: var(--red); border-color: rgba(248,113,113,.3); background: rgba(248,113,113,.08); }
  .status-badge.working .dot { background: var(--orange); animation: blink 1s infinite; }
  .status-badge.working { color: var(--orange); border-color: rgba(251,191,36,.3); background: rgba(251,191,36,.08); }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }
  .header-actions { display: flex; gap: 8px; }
  .btn {
    padding: 6px 14px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--bg2); color: var(--text2); cursor: pointer;
    font-size: 12px; transition: all .15s;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn-primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  .btn-primary:hover { opacity: .85; }
  .btn-danger { border-color: var(--red); color: var(--red); }
  .btn-danger:hover { background: rgba(248,113,113,.1); }
  .main {
    flex: 1; overflow-y: auto; padding: 16px 20px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .current-card {
    background: var(--card);
    border: 1px solid var(--accent);
    border-radius: var(--radius);
    padding: 16px;
    box-shadow: 0 0 20px var(--accent-glow);
  }
  .current-card .question {
    font-size: 15px; font-weight: 600; margin-bottom: 12px;
    color: var(--accent2);
    display: flex; align-items: flex-start; gap: 8px;
  }
  .current-card .question::before {
    content: "Q"; font-size: 11px; background: var(--accent); color: #fff;
    padding: 1px 6px; border-radius: 4px; flex-shrink: 0; margin-top: 2px;
  }
  .current-card .answer { color: var(--text); line-height: 1.7; white-space: pre-wrap; word-break: break-word; }
  .current-card .answer.loading { color: var(--muted); font-style: italic; }
  .history-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px; opacity: .8;
  }
  .history-card .question {
    font-size: 13px; font-weight: 500; color: var(--text2);
    margin-bottom: 8px; display: flex; align-items: flex-start; gap: 6px;
  }
  .history-card .question::before {
    content: "Q"; font-size: 10px; background: var(--muted); color: #fff;
    padding: 1px 5px; border-radius: 3px; flex-shrink: 0; margin-top: 1px;
  }
  .history-card .answer {
    font-size: 13px; color: var(--text2); line-height: 1.6;
    white-space: pre-wrap; word-break: break-word;
    max-height: 120px; overflow-y: auto;
  }
  .footer {
    padding: 12px 20px; background: var(--card);
    border-top: 1px solid var(--border);
    display: flex; align-items: center; gap: 12px; flex-shrink: 0;
  }
  .manual-input {
    flex: 1; padding: 8px 14px;
    background: var(--bg2); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text); font-size: 13px; outline: none;
  }
  .manual-input:focus { border-color: var(--accent); }
  .manual-input::placeholder { color: var(--muted); }
  .modal-overlay {
    display: none; position: fixed; inset: 0;
    background: rgba(0,0,0,.6); z-index: 1000;
    align-items: center; justify-content: center;
  }
  .modal-overlay.active { display: flex; }
  .modal {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 24px; width: 520px; max-height: 80vh;
    overflow-y: auto; box-shadow: 0 20px 60px rgba(0,0,0,.5);
  }
  .modal h2 { font-size: 16px; margin-bottom: 16px; }
  .form-group { margin-bottom: 14px; }
  .form-group label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; font-weight: 500; }
  .form-group input, .form-group select, .form-group textarea {
    width: 100%; padding: 8px 12px;
    background: var(--bg2); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text); font-size: 13px; outline: none;
  }
  .form-group textarea { min-height: 100px; resize: vertical; font-family: inherit; }
  .form-group input:focus, .form-group select:focus, .form-group textarea:focus { border-color: var(--accent); }
  .form-row { display: flex; gap: 12px; }
  .form-row .form-group { flex: 1; }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 16px; }
  .empty-state {
    flex: 1; display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    color: var(--muted); gap: 12px;
  }
  .empty-state .icon { font-size: 40px; opacity: .5; }
  .empty-state p { font-size: 13px; }
  .shortcuts {
    position: fixed; bottom: 60px; right: 20px;
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 16px;
    font-size: 11px; color: var(--muted); display: none; z-index: 50;
  }
  .shortcuts.active { display: block; }
  .shortcuts div { margin: 4px 0; }
  .shortcuts kbd {
    background: var(--bg2); padding: 1px 5px; border-radius: 3px;
    border: 1px solid var(--border); font-size: 10px;
  }
</style>
</head>
<body data-theme="dark">

<div class="header">
  <div class="brand">
    <h1>面试辅助</h1>
    <div class="status-badge idle" id="statusBadge">
      <span class="dot"></span>
      <span id="statusText">未启动</span>
    </div>
  </div>
  <div class="header-actions">
    <button class="btn" onclick="toggleShortcuts()" title="快捷键">?</button>
    <button class="btn" onclick="openSettings()">设置</button>
    <button class="btn btn-danger" onclick="clearAll()">清空</button>
  </div>
</div>

<div class="main" id="mainArea">
  <div class="empty-state" id="emptyState">
    <div class="icon">&#127919;</div>
    <p>点击「开始监听」捕获会议软件声音</p>
    <p style="font-size:11px">或在下方输入框手动粘贴面试问题</p>
  </div>
</div>

<div class="footer">
  <button class="btn btn-primary" id="startBtn" onclick="toggleCapture()">开始监听</button>
  <input class="manual-input" id="manualInput"
         placeholder="手动输入面试问题，按 Enter 发送..."
         onkeydown="if(event.key==='Enter')sendManual()">
  <button class="btn" onclick="sendManual()">发送</button>
</div>

<div class="shortcuts" id="shortcutsPanel">
  <div><kbd>Space</kbd> 开始/停止监听</div>
  <div><kbd>Ctrl+,</kbd> 打开设置</div>
  <div><kbd>Ctrl+E</kbd> 导出记录</div>
  <div><kbd>Esc</kbd> 关闭弹窗</div>
  <div><kbd>T</kbd> 切换主题</div>
</div>

<div class="modal-overlay" id="settingsModal">
  <div class="modal">
    <h2>设置</h2>
    <div class="form-group">
      <label>AI 提供商</label>
      <select id="setProvider">
        <option value="deepseek">DeepSeek</option>
        <option value="qwen">通义千问</option>
        <option value="openai">OpenAI</option>
        <option value="groq">Groq (快速)</option>
        <option value="ollama">Ollama (本地)</option>
      </select>
    </div>
    <div class="form-row">
      <div class="form-group">
        <label>API Key</label>
        <input type="password" id="setApiKey" placeholder="填入 API Key">
      </div>
      <div class="form-group">
        <label>模型</label>
        <input type="text" id="setModel" placeholder="模型名称">
      </div>
    </div>
    <div class="form-group">
      <label>API 地址（可选，留空用默认）</label>
      <input type="text" id="setBaseUrl" placeholder="https://...">
    </div>
    <hr style="border-color:var(--border);margin:16px 0">
    <div class="form-row">
      <div class="form-group">
        <label>面试岗位</label>
        <input type="text" id="setPosition" value="Go后端开发">
      </div>
      <div class="form-group">
        <label>经验年限</label>
        <input type="text" id="setExperience" value="1-3年">
      </div>
    </div>
    <div class="form-group">
      <label>回答风格</label>
      <select id="setAnswerStyle">
        <option value="keypoints">要点模式（推荐，快速扫读）</option>
        <option value="detailed">详细模式（含原理解释）</option>
        <option value="brief">极简模式（关键词提示）</option>
      </select>
    </div>
    <div class="form-group">
      <label>项目上下文（填入你的项目经历，AI 会结合项目来组织回答）</label>
      <textarea id="setProjectContext" placeholder="例如：&#10;1. GoIM即时通讯系统：Go+Gin+WebSocket+Redis+RabbitMQ，支持5万并发...&#10;2. UnichatGo AI对话平台：动态Worker池+两级缓存+SSE流式..."></textarea>
    </div>
    <div class="form-group">
      <label>自定义提示（可选）</label>
      <input type="text" id="setCustomPrompt" placeholder="例如：回答时多关联Redis和并发编程经验">
    </div>
    <hr style="border-color:var(--border);margin:16px 0">
    <div class="form-row">
      <div class="form-group">
        <label>语音识别方式</label>
        <select id="setAsrMethod">
          <option value="local">本地识别 (faster-whisper，离线可用)</option>
          <option value="api">API 识别 (Whisper API，需网络)</option>
        </select>
      </div>
      <div class="form-group">
        <label>静默触发时间（秒）</label>
        <input type="number" id="setSilenceDuration" value="2.0" step="0.5" min="0.5" max="10">
      </div>
    </div>
    <div class="modal-actions">
      <button class="btn" onclick="closeSettings()">取消</button>
      <button class="btn btn-primary" onclick="saveSettings()">保存</button>
    </div>
  </div>
</div>

<script>/*!
 * Socket.IO v4.7.4
 * (c) 2014-2024 Guillermo Rauch
 * Released under the MIT License.
 */
!function(t,e){"object"==typeof exports&&"undefined"!=typeof module?module.exports=e():"function"==typeof define&&define.amd?define(e):(t="undefined"!=typeof globalThis?globalThis:t||self).io=e()}(this,(function(){"use strict";function t(e){return t="function"==typeof Symbol&&"symbol"==typeof Symbol.iterator?function(t){return typeof t}:function(t){return t&&"function"==typeof Symbol&&t.constructor===Symbol&&t!==Symbol.prototype?"symbol":typeof t},t(e)}function e(t,e){if(!(t instanceof e))throw new TypeError("Cannot call a class as a function")}function n(t,e){for(var n=0;n<e.length;n++){var r=e[n];r.enumerable=r.enumerable||!1,r.configurable=!0,"value"in r&&(r.writable=!0),Object.defineProperty(t,(i=r.key,o=void 0,"symbol"==typeof(o=function(t,e){if("object"!=typeof t||null===t)return t;var n=t[Symbol.toPrimitive];if(void 0!==n){var r=n.call(t,e||"default");if("object"!=typeof r)return r;throw new TypeError("@@toPrimitive must return a primitive value.")}return("string"===e?String:Number)(t)}(i,"string"))?o:String(o)),r)}var i,o}function r(t,e,r){return e&&n(t.prototype,e),r&&n(t,r),Object.defineProperty(t,"prototype",{writable:!1}),t}function i(){return i=Object.assign?Object.assign.bind():function(t){for(var e=1;e<arguments.length;e++){var n=arguments[e];for(var r in n)Object.prototype.hasOwnProperty.call(n,r)&&(t[r]=n[r])}return t},i.apply(this,arguments)}function o(t,e){if("function"!=typeof e&&null!==e)throw new TypeError("Super expression must either be null or a function");t.prototype=Object.create(e&&e.prototype,{constructor:{value:t,writable:!0,configurable:!0}}),Object.defineProperty(t,"prototype",{writable:!1}),e&&a(t,e)}function s(t){return s=Object.setPrototypeOf?Object.getPrototypeOf.bind():function(t){return t.__proto__||Object.getPrototypeOf(t)},s(t)}function a(t,e){return a=Object.setPrototypeOf?Object.setPrototypeOf.bind():function(t,e){return t.__proto__=e,t},a(t,e)}function u(){if("undefined"==typeof Reflect||!Reflect.construct)return!1;if(Reflect.construct.sham)return!1;if("function"==typeof Proxy)return!0;try{return Boolean.prototype.valueOf.call(Reflect.construct(Boolean,[],(function(){}))),!0}catch(t){return!1}}function c(t,e,n){return c=u()?Reflect.construct.bind():function(t,e,n){var r=[null];r.push.apply(r,e);var i=new(Function.bind.apply(t,r));return n&&a(i,n.prototype),i},c.apply(null,arguments)}function h(t){var e="function"==typeof Map?new Map:void 0;return h=function(t){if(null===t||(n=t,-1===Function.toString.call(n).indexOf("[native code]")))return t;var n;if("function"!=typeof t)throw new TypeError("Super expression must either be null or a function");if(void 0!==e){if(e.has(t))return e.get(t);e.set(t,r)}function r(){return c(t,arguments,s(this).constructor)}return r.prototype=Object.create(t.prototype,{constructor:{value:r,enumerable:!1,writable:!0,configurable:!0}}),a(r,t)},h(t)}function f(t){if(void 0===t)throw new ReferenceError("this hasn't been initialised - super() hasn't been called");return t}function l(t){var e=u();return function(){var n,r=s(t);if(e){var i=s(this).constructor;n=Reflect.construct(r,arguments,i)}else n=r.apply(this,arguments);return function(t,e){if(e&&("object"==typeof e||"function"==typeof e))return e;if(void 0!==e)throw new TypeError("Derived constructors may only return object or undefined");return f(t)}(this,n)}}function p(){return p="undefined"!=typeof Reflect&&Reflect.get?Reflect.get.bind():function(t,e,n){var r=function(t,e){for(;!Object.prototype.hasOwnProperty.call(t,e)&&null!==(t=s(t)););return t}(t,e);if(r){var i=Object.getOwnPropertyDescriptor(r,e);return i.get?i.get.call(arguments.length<3?t:n):i.value}},p.apply(this,arguments)}function d(t,e){(null==e||e>t.length)&&(e=t.length);for(var n=0,r=new Array(e);n<e;n++)r[n]=t[n];return r}function y(t,e){var n="undefined"!=typeof Symbol&&t[Symbol.iterator]||t["@@iterator"];if(!n){if(Array.isArray(t)||(n=function(t,e){if(t){if("string"==typeof t)return d(t,e);var n=Object.prototype.toString.call(t).slice(8,-1);return"Object"===n&&t.constructor&&(n=t.constructor.name),"Map"===n||"Set"===n?Array.from(t):"Arguments"===n||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(n)?d(t,e):void 0}}(t))||e&&t&&"number"==typeof t.length){n&&(t=n);var r=0,i=function(){};return{s:i,n:function(){return r>=t.length?{done:!0}:{done:!1,value:t[r++]}},e:function(t){throw t},f:i}}throw new TypeError("Invalid attempt to iterate non-iterable instance.\nIn order to be iterable, non-array objects must have a [Symbol.iterator]() method.")}var o,s=!0,a=!1;return{s:function(){n=n.call(t)},n:function(){var t=n.next();return s=t.done,t},e:function(t){a=!0,o=t},f:function(){try{s||null==n.return||n.return()}finally{if(a)throw o}}}}var v=Object.create(null);v.open="0",v.close="1",v.ping="2",v.pong="3",v.message="4",v.upgrade="5",v.noop="6";var g=Object.create(null);Object.keys(v).forEach((function(t){g[v[t]]=t}));var m,b={type:"error",data:"parser error"},k="function"==typeof Blob||"undefined"!=typeof Blob&&"[object BlobConstructor]"===Object.prototype.toString.call(Blob),w="function"==typeof ArrayBuffer,_=function(t){return"function"==typeof ArrayBuffer.isView?ArrayBuffer.isView(t):t&&t.buffer instanceof ArrayBuffer},A=function(t,e,n){var r=t.type,i=t.data;return k&&i instanceof Blob?e?n(i):O(i,n):w&&(i instanceof ArrayBuffer||_(i))?e?n(i):O(new Blob([i]),n):n(v[r]+(i||""))},O=function(t,e){var n=new FileReader;return n.onload=function(){var t=n.result.split(",")[1];e("b"+(t||""))},n.readAsDataURL(t)};function E(t){return t instanceof Uint8Array?t:t instanceof ArrayBuffer?new Uint8Array(t):new Uint8Array(t.buffer,t.byteOffset,t.byteLength)}for(var T="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",R="undefined"==typeof Uint8Array?[]:new Uint8Array(256),C=0;C<64;C++)R[T.charCodeAt(C)]=C;var B,S="function"==typeof ArrayBuffer,N=function(t,e){if("string"!=typeof t)return{type:"message",data:x(t,e)};var n=t.charAt(0);return"b"===n?{type:"message",data:L(t.substring(1),e)}:g[n]?t.length>1?{type:g[n],data:t.substring(1)}:{type:g[n]}:b},L=function(t,e){if(S){var n=function(t){var e,n,r,i,o,s=.75*t.length,a=t.length,u=0;"="===t[t.length-1]&&(s--,"="===t[t.length-2]&&s--);var c=new ArrayBuffer(s),h=new Uint8Array(c);for(e=0;e<a;e+=4)n=R[t.charCodeAt(e)],r=R[t.charCodeAt(e+1)],i=R[t.charCodeAt(e+2)],o=R[t.charCodeAt(e+3)],h[u++]=n<<2|r>>4,h[u++]=(15&r)<<4|i>>2,h[u++]=(3&i)<<6|63&o;return c}(t);return x(n,e)}return{base64:!0,data:t}},x=function(t,e){return"blob"===e?t instanceof Blob?t:new Blob([t]):t instanceof ArrayBuffer?t:t.buffer},P=String.fromCharCode(30);function q(){return new TransformStream({transform:function(t,e){!function(t,e){k&&t.data instanceof Blob?t.data.arrayBuffer().then(E).then(e):w&&(t.data instanceof ArrayBuffer||_(t.data))?e(E(t.data)):A(t,!1,(function(t){m||(m=new TextEncoder),e(m.encode(t))}))}(t,(function(n){var r,i=n.length;if(i<126)r=new Uint8Array(1),new DataView(r.buffer).setUint8(0,i);else if(i<65536){r=new Uint8Array(3);var o=new DataView(r.buffer);o.setUint8(0,126),o.setUint16(1,i)}else{r=new Uint8Array(9);var s=new DataView(r.buffer);s.setUint8(0,127),s.setBigUint64(1,BigInt(i))}t.data&&"string"!=typeof t.data&&(r[0]|=128),e.enqueue(r),e.enqueue(n)}))}})}function j(t){return t.reduce((function(t,e){return t+e.length}),0)}function D(t,e){if(t[0].length===e)return t.shift();for(var n=new Uint8Array(e),r=0,i=0;i<e;i++)n[i]=t[0][r++],r===t[0].length&&(t.shift(),r=0);return t.length&&r<t[0].length&&(t[0]=t[0].slice(r)),n}function U(t){if(t)return function(t){for(var e in U.prototype)t[e]=U.prototype[e];return t}(t)}U.prototype.on=U.prototype.addEventListener=function(t,e){return this._callbacks=this._callbacks||{},(this._callbacks["$"+t]=this._callbacks["$"+t]||[]).push(e),this},U.prototype.once=function(t,e){function n(){this.off(t,n),e.apply(this,arguments)}return n.fn=e,this.on(t,n),this},U.prototype.off=U.prototype.removeListener=U.prototype.removeAllListeners=U.prototype.removeEventListener=function(t,e){if(this._callbacks=this._callbacks||{},0==arguments.length)return this._callbacks={},this;var n,r=this._callbacks["$"+t];if(!r)return this;if(1==arguments.length)return delete this._callbacks["$"+t],this;for(var i=0;i<r.length;i++)if((n=r[i])===e||n.fn===e){r.splice(i,1);break}return 0===r.length&&delete this._callbacks["$"+t],this},U.prototype.emit=function(t){this._callbacks=this._callbacks||{};for(var e=new Array(arguments.length-1),n=this._callbacks["$"+t],r=1;r<arguments.length;r++)e[r-1]=arguments[r];if(n){r=0;for(var i=(n=n.slice(0)).length;r<i;++r)n[r].apply(this,e)}return this},U.prototype.emitReserved=U.prototype.emit,U.prototype.listeners=function(t){return this._callbacks=this._callbacks||{},this._callbacks["$"+t]||[]},U.prototype.hasListeners=function(t){return!!this.listeners(t).length};var I="undefined"!=typeof self?self:"undefined"!=typeof window?window:Function("return this")();function F(t){for(var e=arguments.length,n=new Array(e>1?e-1:0),r=1;r<e;r++)n[r-1]=arguments[r];return n.reduce((function(e,n){return t.hasOwnProperty(n)&&(e[n]=t[n]),e}),{})}var M=I.setTimeout,V=I.clearTimeout;function H(t,e){e.useNativeTimers?(t.setTimeoutFn=M.bind(I),t.clearTimeoutFn=V.bind(I)):(t.setTimeoutFn=I.setTimeout.bind(I),t.clearTimeoutFn=I.clearTimeout.bind(I))}var K,Y=function(t){o(i,t);var n=l(i);function i(t,r,o){var s;return e(this,i),(s=n.call(this,t)).description=r,s.context=o,s.type="TransportError",s}return r(i)}(h(Error)),W=function(t){o(i,t);var n=l(i);function i(t){var r;return e(this,i),(r=n.call(this)).writable=!1,H(f(r),t),r.opts=t,r.query=t.query,r.socket=t.socket,r}return r(i,[{key:"onError",value:function(t,e,n){return p(s(i.prototype),"emitReserved",this).call(this,"error",new Y(t,e,n)),this}},{key:"open",value:function(){return this.readyState="opening",this.doOpen(),this}},{key:"close",value:function(){return"opening"!==this.readyState&&"open"!==this.readyState||(this.doClose(),this.onClose()),this}},{key:"send",value:function(t){"open"===this.readyState&&this.write(t)}},{key:"onOpen",value:function(){this.readyState="open",this.writable=!0,p(s(i.prototype),"emitReserved",this).call(this,"open")}},{key:"onData",value:function(t){var e=N(t,this.socket.binaryType);this.onPacket(e)}},{key:"onPacket",value:function(t){p(s(i.prototype),"emitReserved",this).call(this,"packet",t)}},{key:"onClose",value:function(t){this.readyState="closed",p(s(i.prototype),"emitReserved",this).call(this,"close",t)}},{key:"pause",value:function(t){}},{key:"createUri",value:function(t){var e=arguments.length>1&&void 0!==arguments[1]?arguments[1]:{};return t+"://"+this._hostname()+this._port()+this.opts.path+this._query(e)}},{key:"_hostname",value:function(){var t=this.opts.hostname;return-1===t.indexOf(":")?t:"["+t+"]"}},{key:"_port",value:function(){return this.opts.port&&(this.opts.secure&&Number(443!==this.opts.port)||!this.opts.secure&&80!==Number(this.opts.port))?":"+this.opts.port:""}},{key:"_query",value:function(t){var e=function(t){var e="";for(var n in t)t.hasOwnProperty(n)&&(e.length&&(e+="&"),e+=encodeURIComponent(n)+"="+encodeURIComponent(t[n]));return e}(t);return e.length?"?"+e:""}}]),i}(U),z="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_".split(""),J=64,$={},Q=0,X=0;function G(t){var e="";do{e=z[t%J]+e,t=Math.floor(t/J)}while(t>0);return e}function Z(){var t=G(+new Date);return t!==K?(Q=0,K=t):t+"."+G(Q++)}for(;X<J;X++)$[z[X]]=X;var tt=!1;try{tt="undefined"!=typeof XMLHttpRequest&&"withCredentials"in new XMLHttpRequest}catch(t){}var et=tt;function nt(t){var e=t.xdomain;try{if("undefined"!=typeof XMLHttpRequest&&(!e||et))return new XMLHttpRequest}catch(t){}if(!e)try{return new(I[["Active"].concat("Object").join("X")])("Microsoft.XMLHTTP")}catch(t){}}function rt(){}var it=null!=new nt({xdomain:!1}).responseType,ot=function(t){o(s,t);var n=l(s);function s(t){var r;if(e(this,s),(r=n.call(this,t)).polling=!1,"undefined"!=typeof location){var i="https:"===location.protocol,o=location.port;o||(o=i?"443":"80"),r.xd="undefined"!=typeof location&&t.hostname!==location.hostname||o!==t.port}var a=t&&t.forceBase64;return r.supportsBinary=it&&!a,r.opts.withCredentials&&(r.cookieJar=void 0),r}return r(s,[{key:"name",get:function(){return"polling"}},{key:"doOpen",value:function(){this.poll()}},{key:"pause",value:function(t){var e=this;this.readyState="pausing";var n=function(){e.readyState="paused",t()};if(this.polling||!this.writable){var r=0;this.polling&&(r++,this.once("pollComplete",(function(){--r||n()}))),this.writable||(r++,this.once("drain",(function(){--r||n()})))}else n()}},{key:"poll",value:function(){this.polling=!0,this.doPoll(),this.emitReserved("poll")}},{key:"onData",value:function(t){var e=this;(function(t,e){for(var n=t.split(P),r=[],i=0;i<n.length;i++){var o=N(n[i],e);if(r.push(o),"error"===o.type)break}return r})(t,this.socket.binaryType).forEach((function(t){if("opening"===e.readyState&&"open"===t.type&&e.onOpen(),"close"===t.type)return e.onClose({description:"transport closed by the server"}),!1;e.onPacket(t)})),"closed"!==this.readyState&&(this.polling=!1,this.emitReserved("pollComplete"),"open"===this.readyState&&this.poll())}},{key:"doClose",value:function(){var t=this,e=function(){t.write([{type:"close"}])};"open"===this.readyState?e():this.once("open",e)}},{key:"write",value:function(t){var e=this;this.writable=!1,function(t,e){var n=t.length,r=new Array(n),i=0;t.forEach((function(t,o){A(t,!1,(function(t){r[o]=t,++i===n&&e(r.join(P))}))}))}(t,(function(t){e.doWrite(t,(function(){e.writable=!0,e.emitReserved("drain")}))}))}},{key:"uri",value:function(){var t=this.opts.secure?"https":"http",e=this.query||{};return!1!==this.opts.timestampRequests&&(e[this.opts.timestampParam]=Z()),this.supportsBinary||e.sid||(e.b64=1),this.createUri(t,e)}},{key:"request",value:function(){var t=arguments.length>0&&void 0!==arguments[0]?arguments[0]:{};return i(t,{xd:this.xd,cookieJar:this.cookieJar},this.opts),new st(this.uri(),t)}},{key:"doWrite",value:function(t,e){var n=this,r=this.request({method:"POST",data:t});r.on("success",e),r.on("error",(function(t,e){n.onError("xhr post error",t,e)}))}},{key:"doPoll",value:function(){var t=this,e=this.request();e.on("data",this.onData.bind(this)),e.on("error",(function(e,n){t.onError("xhr poll error",e,n)})),this.pollXhr=e}}]),s}(W),st=function(t){o(i,t);var n=l(i);function i(t,r){var o;return e(this,i),H(f(o=n.call(this)),r),o.opts=r,o.method=r.method||"GET",o.uri=t,o.data=void 0!==r.data?r.data:null,o.create(),o}return r(i,[{key:"create",value:function(){var t,e=this,n=F(this.opts,"agent","pfx","key","passphrase","cert","ca","ciphers","rejectUnauthorized","autoUnref");n.xdomain=!!this.opts.xd;var r=this.xhr=new nt(n);try{r.open(this.method,this.uri,!0);try{if(this.opts.extraHeaders)for(var o in r.setDisableHeaderCheck&&r.setDisableHeaderCheck(!0),this.opts.extraHeaders)this.opts.extraHeaders.hasOwnProperty(o)&&r.setRequestHeader(o,this.opts.extraHeaders[o])}catch(t){}if("POST"===this.method)try{r.setRequestHeader("Content-type","text/plain;charset=UTF-8")}catch(t){}try{r.setRequestHeader("Accept","*/*")}catch(t){}null===(t=this.opts.cookieJar)||void 0===t||t.addCookies(r),"withCredentials"in r&&(r.withCredentials=this.opts.withCredentials),this.opts.requestTimeout&&(r.timeout=this.opts.requestTimeout),r.onreadystatechange=function(){var t;3===r.readyState&&(null===(t=e.opts.cookieJar)||void 0===t||t.parseCookies(r)),4===r.readyState&&(200===r.status||1223===r.status?e.onLoad():e.setTimeoutFn((function(){e.onError("number"==typeof r.status?r.status:0)}),0))},r.send(this.data)}catch(t){return void this.setTimeoutFn((function(){e.onError(t)}),0)}"undefined"!=typeof document&&(this.index=i.requestsCount++,i.requests[this.index]=this)}},{key:"onError",value:function(t){this.emitReserved("error",t,this.xhr),this.cleanup(!0)}},{key:"cleanup",value:function(t){if(void 0!==this.xhr&&null!==this.xhr){if(this.xhr.onreadystatechange=rt,t)try{this.xhr.abort()}catch(t){}"undefined"!=typeof document&&delete i.requests[this.index],this.xhr=null}}},{key:"onLoad",value:function(){var t=this.xhr.responseText;null!==t&&(this.emitReserved("data",t),this.emitReserved("success"),this.cleanup())}},{key:"abort",value:function(){this.cleanup()}}]),i}(U);if(st.requestsCount=0,st.requests={},"undefined"!=typeof document)if("function"==typeof attachEvent)attachEvent("onunload",at);else if("function"==typeof addEventListener){addEventListener("onpagehide"in I?"pagehide":"unload",at,!1)}function at(){for(var t in st.requests)st.requests.hasOwnProperty(t)&&st.requests[t].abort()}var ut="function"==typeof Promise&&"function"==typeof Promise.resolve?function(t){return Promise.resolve().then(t)}:function(t,e){return e(t,0)},ct=I.WebSocket||I.MozWebSocket,ht="undefined"!=typeof navigator&&"string"==typeof navigator.product&&"reactnative"===navigator.product.toLowerCase(),ft=function(t){o(i,t);var n=l(i);function i(t){var r;return e(this,i),(r=n.call(this,t)).supportsBinary=!t.forceBase64,r}return r(i,[{key:"name",get:function(){return"websocket"}},{key:"doOpen",value:function(){if(this.check()){var t=this.uri(),e=this.opts.protocols,n=ht?{}:F(this.opts,"agent","perMessageDeflate","pfx","key","passphrase","cert","ca","ciphers","rejectUnauthorized","localAddress","protocolVersion","origin","maxPayload","family","checkServerIdentity");this.opts.extraHeaders&&(n.headers=this.opts.extraHeaders);try{this.ws=ht?new ct(t,e,n):e?new ct(t,e):new ct(t)}catch(t){return this.emitReserved("error",t)}this.ws.binaryType=this.socket.binaryType,this.addEventListeners()}}},{key:"addEventListeners",value:function(){var t=this;this.ws.onopen=function(){t.opts.autoUnref&&t.ws._socket.unref(),t.onOpen()},this.ws.onclose=function(e){return t.onClose({description:"websocket connection closed",context:e})},this.ws.onmessage=function(e){return t.onData(e.data)},this.ws.onerror=function(e){return t.onError("websocket error",e)}}},{key:"write",value:function(t){var e=this;this.writable=!1;for(var n=function(){var n=t[r],i=r===t.length-1;A(n,e.supportsBinary,(function(t){try{e.ws.send(t)}catch(t){}i&&ut((function(){e.writable=!0,e.emitReserved("drain")}),e.setTimeoutFn)}))},r=0;r<t.length;r++)n()}},{key:"doClose",value:function(){void 0!==this.ws&&(this.ws.close(),this.ws=null)}},{key:"uri",value:function(){var t=this.opts.secure?"wss":"ws",e=this.query||{};return this.opts.timestampRequests&&(e[this.opts.timestampParam]=Z()),this.supportsBinary||(e.b64=1),this.createUri(t,e)}},{key:"check",value:function(){return!!ct}}]),i}(W),lt=function(t){o(i,t);var n=l(i);function i(){return e(this,i),n.apply(this,arguments)}return r(i,[{key:"name",get:function(){return"webtransport"}},{key:"doOpen",value:function(){var t=this;"function"==typeof WebTransport&&(this.transport=new WebTransport(this.createUri("https"),this.opts.transportOptions[this.name]),this.transport.closed.then((function(){t.onClose()})).catch((function(e){t.onError("webtransport error",e)})),this.transport.ready.then((function(){t.transport.createBidirectionalStream().then((function(e){var n=function(t,e){B||(B=new TextDecoder);var n=[],r=0,i=-1,o=!1;return new TransformStream({transform:function(s,a){for(n.push(s);;){if(0===r){if(j(n)<1)break;var u=D(n,1);o=128==(128&u[0]),i=127&u[0],r=i<126?3:126===i?1:2}else if(1===r){if(j(n)<2)break;var c=D(n,2);i=new DataView(c.buffer,c.byteOffset,c.length).getUint16(0),r=3}else if(2===r){if(j(n)<8)break;var h=D(n,8),f=new DataView(h.buffer,h.byteOffset,h.length),l=f.getUint32(0);if(l>Math.pow(2,21)-1){a.enqueue(b);break}i=l*Math.pow(2,32)+f.getUint32(4),r=3}else{if(j(n)<i)break;var p=D(n,i);a.enqueue(N(o?p:B.decode(p),e)),r=0}if(0===i||i>t){a.enqueue(b);break}}}})}(Number.MAX_SAFE_INTEGER,t.socket.binaryType),r=e.readable.pipeThrough(n).getReader(),i=q();i.readable.pipeTo(e.writable),t.writer=i.writable.getWriter();!function e(){r.read().then((function(n){var r=n.done,i=n.value;r||(t.onPacket(i),e())})).catch((function(t){}))}();var o={type:"open"};t.query.sid&&(o.data='{"sid":"'.concat(t.query.sid,'"}')),t.writer.write(o).then((function(){return t.onOpen()}))}))})))}},{key:"write",value:function(t){var e=this;this.writable=!1;for(var n=function(){var n=t[r],i=r===t.length-1;e.writer.write(n).then((function(){i&&ut((function(){e.writable=!0,e.emitReserved("drain")}),e.setTimeoutFn)}))},r=0;r<t.length;r++)n()}},{key:"doClose",value:function(){var t;null===(t=this.transport)||void 0===t||t.close()}}]),i}(W),pt={websocket:ft,webtransport:lt,polling:ot},dt=/^(?:(?![^:@\/?#]+:[^:@\/]*@)(http|https|ws|wss):\/\/)?((?:(([^:@\/?#]*)(?::([^:@\/?#]*))?)?@)?((?:[a-f0-9]{0,4}:){2,7}[a-f0-9]{0,4}|[^:\/?#]*)(?::(\d*))?)(((\/(?:[^?#](?![^?#\/]*\.[^?#\/.]+(?:[?#]|$)))*\/?)?([^?#\/]*))(?:\?([^#]*))?(?:#(.*))?)/,yt=["source","protocol","authority","userInfo","user","password","host","port","relative","path","directory","file","query","anchor"];function vt(t){var e=t,n=t.indexOf("["),r=t.indexOf("]");-1!=n&&-1!=r&&(t=t.substring(0,n)+t.substring(n,r).replace(/:/g,";")+t.substring(r,t.length));for(var i,o,s=dt.exec(t||""),a={},u=14;u--;)a[yt[u]]=s[u]||"";return-1!=n&&-1!=r&&(a.source=e,a.host=a.host.substring(1,a.host.length-1).replace(/;/g,":"),a.authority=a.authority.replace("[","").replace("]","").replace(/;/g,":"),a.ipv6uri=!0),a.pathNames=function(t,e){var n=/\/{2,9}/g,r=e.replace(n,"/").split("/");"/"!=e.slice(0,1)&&0!==e.length||r.splice(0,1);"/"==e.slice(-1)&&r.splice(r.length-1,1);return r}(0,a.path),a.queryKey=(i=a.query,o={},i.replace(/(?:^|&)([^&=]*)=?([^&]*)/g,(function(t,e,n){e&&(o[e]=n)})),o),a}var gt=function(n){o(a,n);var s=l(a);function a(n){var r,o=arguments.length>1&&void 0!==arguments[1]?arguments[1]:{};return e(this,a),(r=s.call(this)).binaryType="arraybuffer",r.writeBuffer=[],n&&"object"===t(n)&&(o=n,n=null),n?(n=vt(n),o.hostname=n.host,o.secure="https"===n.protocol||"wss"===n.protocol,o.port=n.port,n.query&&(o.query=n.query)):o.host&&(o.hostname=vt(o.host).host),H(f(r),o),r.secure=null!=o.secure?o.secure:"undefined"!=typeof location&&"https:"===location.protocol,o.hostname&&!o.port&&(o.port=r.secure?"443":"80"),r.hostname=o.hostname||("undefined"!=typeof location?location.hostname:"localhost"),r.port=o.port||("undefined"!=typeof location&&location.port?location.port:r.secure?"443":"80"),r.transports=o.transports||["polling","websocket","webtransport"],r.writeBuffer=[],r.prevBufferLen=0,r.opts=i({path:"/engine.io",agent:!1,withCredentials:!1,upgrade:!0,timestampParam:"t",rememberUpgrade:!1,addTrailingSlash:!0,rejectUnauthorized:!0,perMessageDeflate:{threshold:1024},transportOptions:{},closeOnBeforeunload:!1},o),r.opts.path=r.opts.path.replace(/\/$/,"")+(r.opts.addTrailingSlash?"/":""),"string"==typeof r.opts.query&&(r.opts.query=function(t){for(var e={},n=t.split("&"),r=0,i=n.length;r<i;r++){var o=n[r].split("=");e[decodeURIComponent(o[0])]=decodeURIComponent(o[1])}return e}(r.opts.query)),r.id=null,r.upgrades=null,r.pingInterval=null,r.pingTimeout=null,r.pingTimeoutTimer=null,"function"==typeof addEventListener&&(r.opts.closeOnBeforeunload&&(r.beforeunloadEventListener=function(){r.transport&&(r.transport.removeAllListeners(),r.transport.close())},addEventListener("beforeunload",r.beforeunloadEventListener,!1)),"localhost"!==r.hostname&&(r.offlineEventListener=function(){r.onClose("transport close",{description:"network connection lost"})},addEventListener("offline",r.offlineEventListener,!1))),r.open(),r}return r(a,[{key:"createTransport",value:function(t){var e=i({},this.opts.query);e.EIO=4,e.transport=t,this.id&&(e.sid=this.id);var n=i({},this.opts,{query:e,socket:this,hostname:this.hostname,secure:this.secure,port:this.port},this.opts.transportOptions[t]);return new pt[t](n)}},{key:"open",value:function(){var t,e=this;if(this.opts.rememberUpgrade&&a.priorWebsocketSuccess&&-1!==this.transports.indexOf("websocket"))t="websocket";else{if(0===this.transports.length)return void this.setTimeoutFn((function(){e.emitReserved("error","No transports available")}),0);t=this.transports[0]}this.readyState="opening";try{t=this.createTransport(t)}catch(t){return this.transports.shift(),void this.open()}t.open(),this.setTransport(t)}},{key:"setTransport",value:function(t){var e=this;this.transport&&this.transport.removeAllListeners(),this.transport=t,t.on("drain",this.onDrain.bind(this)).on("packet",this.onPacket.bind(this)).on("error",this.onError.bind(this)).on("close",(function(t){return e.onClose("transport close",t)}))}},{key:"probe",value:function(t){var e=this,n=this.createTransport(t),r=!1;a.priorWebsocketSuccess=!1;var i=function(){r||(n.send([{type:"ping",data:"probe"}]),n.once("packet",(function(t){if(!r)if("pong"===t.type&&"probe"===t.data){if(e.upgrading=!0,e.emitReserved("upgrading",n),!n)return;a.priorWebsocketSuccess="websocket"===n.name,e.transport.pause((function(){r||"closed"!==e.readyState&&(f(),e.setTransport(n),n.send([{type:"upgrade"}]),e.emitReserved("upgrade",n),n=null,e.upgrading=!1,e.flush())}))}else{var i=new Error("probe error");i.transport=n.name,e.emitReserved("upgradeError",i)}})))};function o(){r||(r=!0,f(),n.close(),n=null)}var s=function(t){var r=new Error("probe error: "+t);r.transport=n.name,o(),e.emitReserved("upgradeError",r)};function u(){s("transport closed")}function c(){s("socket closed")}function h(t){n&&t.name!==n.name&&o()}var f=function(){n.removeListener("open",i),n.removeListener("error",s),n.removeListener("close",u),e.off("close",c),e.off("upgrading",h)};n.once("open",i),n.once("error",s),n.once("close",u),this.once("close",c),this.once("upgrading",h),-1!==this.upgrades.indexOf("webtransport")&&"webtransport"!==t?this.setTimeoutFn((function(){r||n.open()}),200):n.open()}},{key:"onOpen",value:function(){if(this.readyState="open",a.priorWebsocketSuccess="websocket"===this.transport.name,this.emitReserved("open"),this.flush(),"open"===this.readyState&&this.opts.upgrade)for(var t=0,e=this.upgrades.length;t<e;t++)this.probe(this.upgrades[t])}},{key:"onPacket",value:function(t){if("opening"===this.readyState||"open"===this.readyState||"closing"===this.readyState)switch(this.emitReserved("packet",t),this.emitReserved("heartbeat"),this.resetPingTimeout(),t.type){case"open":this.onHandshake(JSON.parse(t.data));break;case"ping":this.sendPacket("pong"),this.emitReserved("ping"),this.emitReserved("pong");break;case"error":var e=new Error("server error");e.code=t.data,this.onError(e);break;case"message":this.emitReserved("data",t.data),this.emitReserved("message",t.data)}}},{key:"onHandshake",value:function(t){this.emitReserved("handshake",t),this.id=t.sid,this.transport.query.sid=t.sid,this.upgrades=this.filterUpgrades(t.upgrades),this.pingInterval=t.pingInterval,this.pingTimeout=t.pingTimeout,this.maxPayload=t.maxPayload,this.onOpen(),"closed"!==this.readyState&&this.resetPingTimeout()}},{key:"resetPingTimeout",value:function(){var t=this;this.clearTimeoutFn(this.pingTimeoutTimer),this.pingTimeoutTimer=this.setTimeoutFn((function(){t.onClose("ping timeout")}),this.pingInterval+this.pingTimeout),this.opts.autoUnref&&this.pingTimeoutTimer.unref()}},{key:"onDrain",value:function(){this.writeBuffer.splice(0,this.prevBufferLen),this.prevBufferLen=0,0===this.writeBuffer.length?this.emitReserved("drain"):this.flush()}},{key:"flush",value:function(){if("closed"!==this.readyState&&this.transport.writable&&!this.upgrading&&this.writeBuffer.length){var t=this.getWritablePackets();this.transport.send(t),this.prevBufferLen=t.length,this.emitReserved("flush")}}},{key:"getWritablePackets",value:function(){if(!(this.maxPayload&&"polling"===this.transport.name&&this.writeBuffer.length>1))return this.writeBuffer;for(var t,e=1,n=0;n<this.writeBuffer.length;n++){var r=this.writeBuffer[n].data;if(r&&(e+="string"==typeof(t=r)?function(t){for(var e=0,n=0,r=0,i=t.length;r<i;r++)(e=t.charCodeAt(r))<128?n+=1:e<2048?n+=2:e<55296||e>=57344?n+=3:(r++,n+=4);return n}(t):Math.ceil(1.33*(t.byteLength||t.size))),n>0&&e>this.maxPayload)return this.writeBuffer.slice(0,n);e+=2}return this.writeBuffer}},{key:"write",value:function(t,e,n){return this.sendPacket("message",t,e,n),this}},{key:"send",value:function(t,e,n){return this.sendPacket("message",t,e,n),this}},{key:"sendPacket",value:function(t,e,n,r){if("function"==typeof e&&(r=e,e=void 0),"function"==typeof n&&(r=n,n=null),"closing"!==this.readyState&&"closed"!==this.readyState){(n=n||{}).compress=!1!==n.compress;var i={type:t,data:e,options:n};this.emitReserved("packetCreate",i),this.writeBuffer.push(i),r&&this.once("flush",r),this.flush()}}},{key:"close",value:function(){var t=this,e=function(){t.onClose("forced close"),t.transport.close()},n=function n(){t.off("upgrade",n),t.off("upgradeError",n),e()},r=function(){t.once("upgrade",n),t.once("upgradeError",n)};return"opening"!==this.readyState&&"open"!==this.readyState||(this.readyState="closing",this.writeBuffer.length?this.once("drain",(function(){t.upgrading?r():e()})):this.upgrading?r():e()),this}},{key:"onError",value:function(t){a.priorWebsocketSuccess=!1,this.emitReserved("error",t),this.onClose("transport error",t)}},{key:"onClose",value:function(t,e){"opening"!==this.readyState&&"open"!==this.readyState&&"closing"!==this.readyState||(this.clearTimeoutFn(this.pingTimeoutTimer),this.transport.removeAllListeners("close"),this.transport.close(),this.transport.removeAllListeners(),"function"==typeof removeEventListener&&(removeEventListener("beforeunload",this.beforeunloadEventListener,!1),removeEventListener("offline",this.offlineEventListener,!1)),this.readyState="closed",this.id=null,this.emitReserved("close",t,e),this.writeBuffer=[],this.prevBufferLen=0)}},{key:"filterUpgrades",value:function(t){for(var e=[],n=0,r=t.length;n<r;n++)~this.transports.indexOf(t[n])&&e.push(t[n]);return e}}]),a}(U);gt.protocol=4,gt.protocol;var mt="function"==typeof ArrayBuffer,bt=function(t){return"function"==typeof ArrayBuffer.isView?ArrayBuffer.isView(t):t.buffer instanceof ArrayBuffer},kt=Object.prototype.toString,wt="function"==typeof Blob||"undefined"!=typeof Blob&&"[object BlobConstructor]"===kt.call(Blob),_t="function"==typeof File||"undefined"!=typeof File&&"[object FileConstructor]"===kt.call(File);function At(t){return mt&&(t instanceof ArrayBuffer||bt(t))||wt&&t instanceof Blob||_t&&t instanceof File}function Ot(e,n){if(!e||"object"!==t(e))return!1;if(Array.isArray(e)){for(var r=0,i=e.length;r<i;r++)if(Ot(e[r]))return!0;return!1}if(At(e))return!0;if(e.toJSON&&"function"==typeof e.toJSON&&1===arguments.length)return Ot(e.toJSON(),!0);for(var o in e)if(Object.prototype.hasOwnProperty.call(e,o)&&Ot(e[o]))return!0;return!1}function Et(t){var e=[],n=t.data,r=t;return r.data=Tt(n,e),r.attachments=e.length,{packet:r,buffers:e}}function Tt(e,n){if(!e)return e;if(At(e)){var r={_placeholder:!0,num:n.length};return n.push(e),r}if(Array.isArray(e)){for(var i=new Array(e.length),o=0;o<e.length;o++)i[o]=Tt(e[o],n);return i}if("object"===t(e)&&!(e instanceof Date)){var s={};for(var a in e)Object.prototype.hasOwnProperty.call(e,a)&&(s[a]=Tt(e[a],n));return s}return e}function Rt(t,e){return t.data=Ct(t.data,e),delete t.attachments,t}function Ct(e,n){if(!e)return e;if(e&&!0===e._placeholder){if("number"==typeof e.num&&e.num>=0&&e.num<n.length)return n[e.num];throw new Error("illegal attachments")}if(Array.isArray(e))for(var r=0;r<e.length;r++)e[r]=Ct(e[r],n);else if("object"===t(e))for(var i in e)Object.prototype.hasOwnProperty.call(e,i)&&(e[i]=Ct(e[i],n));return e}var Bt,St=["connect","connect_error","disconnect","disconnecting","newListener","removeListener"];!function(t){t[t.CONNECT=0]="CONNECT",t[t.DISCONNECT=1]="DISCONNECT",t[t.EVENT=2]="EVENT",t[t.ACK=3]="ACK",t[t.CONNECT_ERROR=4]="CONNECT_ERROR",t[t.BINARY_EVENT=5]="BINARY_EVENT",t[t.BINARY_ACK=6]="BINARY_ACK"}(Bt||(Bt={}));var Nt=function(){function t(n){e(this,t),this.replacer=n}return r(t,[{key:"encode",value:function(t){return t.type!==Bt.EVENT&&t.type!==Bt.ACK||!Ot(t)?[this.encodeAsString(t)]:this.encodeAsBinary({type:t.type===Bt.EVENT?Bt.BINARY_EVENT:Bt.BINARY_ACK,nsp:t.nsp,data:t.data,id:t.id})}},{key:"encodeAsString",value:function(t){var e=""+t.type;return t.type!==Bt.BINARY_EVENT&&t.type!==Bt.BINARY_ACK||(e+=t.attachments+"-"),t.nsp&&"/"!==t.nsp&&(e+=t.nsp+","),null!=t.id&&(e+=t.id),null!=t.data&&(e+=JSON.stringify(t.data,this.replacer)),e}},{key:"encodeAsBinary",value:function(t){var e=Et(t),n=this.encodeAsString(e.packet),r=e.buffers;return r.unshift(n),r}}]),t}();function Lt(t){return"[object Object]"===Object.prototype.toString.call(t)}var xt=function(t){o(i,t);var n=l(i);function i(t){var r;return e(this,i),(r=n.call(this)).reviver=t,r}return r(i,[{key:"add",value:function(t){var e;if("string"==typeof t){if(this.reconstructor)throw new Error("got plaintext data when reconstructing a packet");var n=(e=this.decodeString(t)).type===Bt.BINARY_EVENT;n||e.type===Bt.BINARY_ACK?(e.type=n?Bt.EVENT:Bt.ACK,this.reconstructor=new Pt(e),0===e.attachments&&p(s(i.prototype),"emitReserved",this).call(this,"decoded",e)):p(s(i.prototype),"emitReserved",this).call(this,"decoded",e)}else{if(!At(t)&&!t.base64)throw new Error("Unknown type: "+t);if(!this.reconstructor)throw new Error("got binary data when not reconstructing a packet");(e=this.reconstructor.takeBinaryData(t))&&(this.reconstructor=null,p(s(i.prototype),"emitReserved",this).call(this,"decoded",e))}}},{key:"decodeString",value:function(t){var e=0,n={type:Number(t.charAt(0))};if(void 0===Bt[n.type])throw new Error("unknown packet type "+n.type);if(n.type===Bt.BINARY_EVENT||n.type===Bt.BINARY_ACK){for(var r=e+1;"-"!==t.charAt(++e)&&e!=t.length;);var o=t.substring(r,e);if(o!=Number(o)||"-"!==t.charAt(e))throw new Error("Illegal attachments");n.attachments=Number(o)}if("/"===t.charAt(e+1)){for(var s=e+1;++e;){if(","===t.charAt(e))break;if(e===t.length)break}n.nsp=t.substring(s,e)}else n.nsp="/";var a=t.charAt(e+1);if(""!==a&&Number(a)==a){for(var u=e+1;++e;){var c=t.charAt(e);if(null==c||Number(c)!=c){--e;break}if(e===t.length)break}n.id=Number(t.substring(u,e+1))}if(t.charAt(++e)){var h=this.tryParse(t.substr(e));if(!i.isPayloadValid(n.type,h))throw new Error("invalid payload");n.data=h}return n}},{key:"tryParse",value:function(t){try{return JSON.parse(t,this.reviver)}catch(t){return!1}}},{key:"destroy",value:function(){this.reconstructor&&(this.reconstructor.finishedReconstruction(),this.reconstructor=null)}}],[{key:"isPayloadValid",value:function(t,e){switch(t){case Bt.CONNECT:return Lt(e);case Bt.DISCONNECT:return void 0===e;case Bt.CONNECT_ERROR:return"string"==typeof e||Lt(e);case Bt.EVENT:case Bt.BINARY_EVENT:return Array.isArray(e)&&("number"==typeof e[0]||"string"==typeof e[0]&&-1===St.indexOf(e[0]));case Bt.ACK:case Bt.BINARY_ACK:return Array.isArray(e)}}}]),i}(U),Pt=function(){function t(n){e(this,t),this.packet=n,this.buffers=[],this.reconPack=n}return r(t,[{key:"takeBinaryData",value:function(t){if(this.buffers.push(t),this.buffers.length===this.reconPack.attachments){var e=Rt(this.reconPack,this.buffers);return this.finishedReconstruction(),e}return null}},{key:"finishedReconstruction",value:function(){this.reconPack=null,this.buffers=[]}}]),t}(),qt=Object.freeze({__proto__:null,protocol:5,get PacketType(){return Bt},Encoder:Nt,Decoder:xt});function jt(t,e,n){return t.on(e,n),function(){t.off(e,n)}}var Dt=Object.freeze({connect:1,connect_error:1,disconnect:1,disconnecting:1,newListener:1,removeListener:1}),Ut=function(t){o(a,t);var n=l(a);function a(t,r,o){var s;return e(this,a),(s=n.call(this)).connected=!1,s.recovered=!1,s.receiveBuffer=[],s.sendBuffer=[],s._queue=[],s._queueSeq=0,s.ids=0,s.acks={},s.flags={},s.io=t,s.nsp=r,o&&o.auth&&(s.auth=o.auth),s._opts=i({},o),s.io._autoConnect&&s.open(),s}return r(a,[{key:"disconnected",get:function(){return!this.connected}},{key:"subEvents",value:function(){if(!this.subs){var t=this.io;this.subs=[jt(t,"open",this.onopen.bind(this)),jt(t,"packet",this.onpacket.bind(this)),jt(t,"error",this.onerror.bind(this)),jt(t,"close",this.onclose.bind(this))]}}},{key:"active",get:function(){return!!this.subs}},{key:"connect",value:function(){return this.connected||(this.subEvents(),this.io._reconnecting||this.io.open(),"open"===this.io._readyState&&this.onopen()),this}},{key:"open",value:function(){return this.connect()}},{key:"send",value:function(){for(var t=arguments.length,e=new Array(t),n=0;n<t;n++)e[n]=arguments[n];return e.unshift("message"),this.emit.apply(this,e),this}},{key:"emit",value:function(t){if(Dt.hasOwnProperty(t))throw new Error('"'+t.toString()+'" is a reserved event name');for(var e=arguments.length,n=new Array(e>1?e-1:0),r=1;r<e;r++)n[r-1]=arguments[r];if(n.unshift(t),this._opts.retries&&!this.flags.fromQueue&&!this.flags.volatile)return this._addToQueue(n),this;var i={type:Bt.EVENT,data:n,options:{}};if(i.options.compress=!1!==this.flags.compress,"function"==typeof n[n.length-1]){var o=this.ids++,s=n.pop();this._registerAckCallback(o,s),i.id=o}var a=this.io.engine&&this.io.engine.transport&&this.io.engine.transport.writable;return this.flags.volatile&&(!a||!this.connected)||(this.connected?(this.notifyOutgoingListeners(i),this.packet(i)):this.sendBuffer.push(i)),this.flags={},this}},{key:"_registerAckCallback",value:function(t,e){var n,r=this,i=null!==(n=this.flags.timeout)&&void 0!==n?n:this._opts.ackTimeout;if(void 0!==i){var o=this.io.setTimeoutFn((function(){delete r.acks[t];for(var n=0;n<r.sendBuffer.length;n++)r.sendBuffer[n].id===t&&r.sendBuffer.splice(n,1);e.call(r,new Error("operation has timed out"))}),i);this.acks[t]=function(){r.io.clearTimeoutFn(o);for(var t=arguments.length,n=new Array(t),i=0;i<t;i++)n[i]=arguments[i];e.apply(r,[null].concat(n))}}else this.acks[t]=e}},{key:"emitWithAck",value:function(t){for(var e=this,n=arguments.length,r=new Array(n>1?n-1:0),i=1;i<n;i++)r[i-1]=arguments[i];var o=void 0!==this.flags.timeout||void 0!==this._opts.ackTimeout;return new Promise((function(n,i){r.push((function(t,e){return o?t?i(t):n(e):n(t)})),e.emit.apply(e,[t].concat(r))}))}},{key:"_addToQueue",value:function(t){var e,n=this;"function"==typeof t[t.length-1]&&(e=t.pop());var r={id:this._queueSeq++,tryCount:0,pending:!1,args:t,flags:i({fromQueue:!0},this.flags)};t.push((function(t){if(r===n._queue[0]){if(null!==t)r.tryCount>n._opts.retries&&(n._queue.shift(),e&&e(t));else if(n._queue.shift(),e){for(var i=arguments.length,o=new Array(i>1?i-1:0),s=1;s<i;s++)o[s-1]=arguments[s];e.apply(void 0,[null].concat(o))}return r.pending=!1,n._drainQueue()}})),this._queue.push(r),this._drainQueue()}},{key:"_drainQueue",value:function(){var t=arguments.length>0&&void 0!==arguments[0]&&arguments[0];if(this.connected&&0!==this._queue.length){var e=this._queue[0];e.pending&&!t||(e.pending=!0,e.tryCount++,this.flags=e.flags,this.emit.apply(this,e.args))}}},{key:"packet",value:function(t){t.nsp=this.nsp,this.io._packet(t)}},{key:"onopen",value:function(){var t=this;"function"==typeof this.auth?this.auth((function(e){t._sendConnectPacket(e)})):this._sendConnectPacket(this.auth)}},{key:"_sendConnectPacket",value:function(t){this.packet({type:Bt.CONNECT,data:this._pid?i({pid:this._pid,offset:this._lastOffset},t):t})}},{key:"onerror",value:function(t){this.connected||this.emitReserved("connect_error",t)}},{key:"onclose",value:function(t,e){this.connected=!1,delete this.id,this.emitReserved("disconnect",t,e)}},{key:"onpacket",value:function(t){if(t.nsp===this.nsp)switch(t.type){case Bt.CONNECT:t.data&&t.data.sid?this.onconnect(t.data.sid,t.data.pid):this.emitReserved("connect_error",new Error("It seems you are trying to reach a Socket.IO server in v2.x with a v3.x client, but they are not compatible (more information here: https://socket.io/docs/v3/migrating-from-2-x-to-3-0/)"));break;case Bt.EVENT:case Bt.BINARY_EVENT:this.onevent(t);break;case Bt.ACK:case Bt.BINARY_ACK:this.onack(t);break;case Bt.DISCONNECT:this.ondisconnect();break;case Bt.CONNECT_ERROR:this.destroy();var e=new Error(t.data.message);e.data=t.data.data,this.emitReserved("connect_error",e)}}},{key:"onevent",value:function(t){var e=t.data||[];null!=t.id&&e.push(this.ack(t.id)),this.connected?this.emitEvent(e):this.receiveBuffer.push(Object.freeze(e))}},{key:"emitEvent",value:function(t){if(this._anyListeners&&this._anyListeners.length){var e,n=y(this._anyListeners.slice());try{for(n.s();!(e=n.n()).done;){e.value.apply(this,t)}}catch(t){n.e(t)}finally{n.f()}}p(s(a.prototype),"emit",this).apply(this,t),this._pid&&t.length&&"string"==typeof t[t.length-1]&&(this._lastOffset=t[t.length-1])}},{key:"ack",value:function(t){var e=this,n=!1;return function(){if(!n){n=!0;for(var r=arguments.length,i=new Array(r),o=0;o<r;o++)i[o]=arguments[o];e.packet({type:Bt.ACK,id:t,data:i})}}}},{key:"onack",value:function(t){var e=this.acks[t.id];"function"==typeof e&&(e.apply(this,t.data),delete this.acks[t.id])}},{key:"onconnect",value:function(t,e){this.id=t,this.recovered=e&&this._pid===e,this._pid=e,this.connected=!0,this.emitBuffered(),this.emitReserved("connect"),this._drainQueue(!0)}},{key:"emitBuffered",value:function(){var t=this;this.receiveBuffer.forEach((function(e){return t.emitEvent(e)})),this.receiveBuffer=[],this.sendBuffer.forEach((function(e){t.notifyOutgoingListeners(e),t.packet(e)})),this.sendBuffer=[]}},{key:"ondisconnect",value:function(){this.destroy(),this.onclose("io server disconnect")}},{key:"destroy",value:function(){this.subs&&(this.subs.forEach((function(t){return t()})),this.subs=void 0),this.io._destroy(this)}},{key:"disconnect",value:function(){return this.connected&&this.packet({type:Bt.DISCONNECT}),this.destroy(),this.connected&&this.onclose("io client disconnect"),this}},{key:"close",value:function(){return this.disconnect()}},{key:"compress",value:function(t){return this.flags.compress=t,this}},{key:"volatile",get:function(){return this.flags.volatile=!0,this}},{key:"timeout",value:function(t){return this.flags.timeout=t,this}},{key:"onAny",value:function(t){return this._anyListeners=this._anyListeners||[],this._anyListeners.push(t),this}},{key:"prependAny",value:function(t){return this._anyListeners=this._anyListeners||[],this._anyListeners.unshift(t),this}},{key:"offAny",value:function(t){if(!this._anyListeners)return this;if(t){for(var e=this._anyListeners,n=0;n<e.length;n++)if(t===e[n])return e.splice(n,1),this}else this._anyListeners=[];return this}},{key:"listenersAny",value:function(){return this._anyListeners||[]}},{key:"onAnyOutgoing",value:function(t){return this._anyOutgoingListeners=this._anyOutgoingListeners||[],this._anyOutgoingListeners.push(t),this}},{key:"prependAnyOutgoing",value:function(t){return this._anyOutgoingListeners=this._anyOutgoingListeners||[],this._anyOutgoingListeners.unshift(t),this}},{key:"offAnyOutgoing",value:function(t){if(!this._anyOutgoingListeners)return this;if(t){for(var e=this._anyOutgoingListeners,n=0;n<e.length;n++)if(t===e[n])return e.splice(n,1),this}else this._anyOutgoingListeners=[];return this}},{key:"listenersAnyOutgoing",value:function(){return this._anyOutgoingListeners||[]}},{key:"notifyOutgoingListeners",value:function(t){if(this._anyOutgoingListeners&&this._anyOutgoingListeners.length){var e,n=y(this._anyOutgoingListeners.slice());try{for(n.s();!(e=n.n()).done;){e.value.apply(this,t.data)}}catch(t){n.e(t)}finally{n.f()}}}}]),a}(U);function It(t){t=t||{},this.ms=t.min||100,this.max=t.max||1e4,this.factor=t.factor||2,this.jitter=t.jitter>0&&t.jitter<=1?t.jitter:0,this.attempts=0}It.prototype.duration=function(){var t=this.ms*Math.pow(this.factor,this.attempts++);if(this.jitter){var e=Math.random(),n=Math.floor(e*this.jitter*t);t=0==(1&Math.floor(10*e))?t-n:t+n}return 0|Math.min(t,this.max)},It.prototype.reset=function(){this.attempts=0},It.prototype.setMin=function(t){this.ms=t},It.prototype.setMax=function(t){this.max=t},It.prototype.setJitter=function(t){this.jitter=t};var Ft=function(n){o(s,n);var i=l(s);function s(n,r){var o,a;e(this,s),(o=i.call(this)).nsps={},o.subs=[],n&&"object"===t(n)&&(r=n,n=void 0),(r=r||{}).path=r.path||"/socket.io",o.opts=r,H(f(o),r),o.reconnection(!1!==r.reconnection),o.reconnectionAttempts(r.reconnectionAttempts||1/0),o.reconnectionDelay(r.reconnectionDelay||1e3),o.reconnectionDelayMax(r.reconnectionDelayMax||5e3),o.randomizationFactor(null!==(a=r.randomizationFactor)&&void 0!==a?a:.5),o.backoff=new It({min:o.reconnectionDelay(),max:o.reconnectionDelayMax(),jitter:o.randomizationFactor()}),o.timeout(null==r.timeout?2e4:r.timeout),o._readyState="closed",o.uri=n;var u=r.parser||qt;return o.encoder=new u.Encoder,o.decoder=new u.Decoder,o._autoConnect=!1!==r.autoConnect,o._autoConnect&&o.open(),o}return r(s,[{key:"reconnection",value:function(t){return arguments.length?(this._reconnection=!!t,this):this._reconnection}},{key:"reconnectionAttempts",value:function(t){return void 0===t?this._reconnectionAttempts:(this._reconnectionAttempts=t,this)}},{key:"reconnectionDelay",value:function(t){var e;return void 0===t?this._reconnectionDelay:(this._reconnectionDelay=t,null===(e=this.backoff)||void 0===e||e.setMin(t),this)}},{key:"randomizationFactor",value:function(t){var e;return void 0===t?this._randomizationFactor:(this._randomizationFactor=t,null===(e=this.backoff)||void 0===e||e.setJitter(t),this)}},{key:"reconnectionDelayMax",value:function(t){var e;return void 0===t?this._reconnectionDelayMax:(this._reconnectionDelayMax=t,null===(e=this.backoff)||void 0===e||e.setMax(t),this)}},{key:"timeout",value:function(t){return arguments.length?(this._timeout=t,this):this._timeout}},{key:"maybeReconnectOnOpen",value:function(){!this._reconnecting&&this._reconnection&&0===this.backoff.attempts&&this.reconnect()}},{key:"open",value:function(t){var e=this;if(~this._readyState.indexOf("open"))return this;this.engine=new gt(this.uri,this.opts);var n=this.engine,r=this;this._readyState="opening",this.skipReconnect=!1;var i=jt(n,"open",(function(){r.onopen(),t&&t()})),o=function(n){e.cleanup(),e._readyState="closed",e.emitReserved("error",n),t?t(n):e.maybeReconnectOnOpen()},s=jt(n,"error",o);if(!1!==this._timeout){var a=this._timeout,u=this.setTimeoutFn((function(){i(),o(new Error("timeout")),n.close()}),a);this.opts.autoUnref&&u.unref(),this.subs.push((function(){e.clearTimeoutFn(u)}))}return this.subs.push(i),this.subs.push(s),this}},{key:"connect",value:function(t){return this.open(t)}},{key:"onopen",value:function(){this.cleanup(),this._readyState="open",this.emitReserved("open");var t=this.engine;this.subs.push(jt(t,"ping",this.onping.bind(this)),jt(t,"data",this.ondata.bind(this)),jt(t,"error",this.onerror.bind(this)),jt(t,"close",this.onclose.bind(this)),jt(this.decoder,"decoded",this.ondecoded.bind(this)))}},{key:"onping",value:function(){this.emitReserved("ping")}},{key:"ondata",value:function(t){try{this.decoder.add(t)}catch(t){this.onclose("parse error",t)}}},{key:"ondecoded",value:function(t){var e=this;ut((function(){e.emitReserved("packet",t)}),this.setTimeoutFn)}},{key:"onerror",value:function(t){this.emitReserved("error",t)}},{key:"socket",value:function(t,e){var n=this.nsps[t];return n?this._autoConnect&&!n.active&&n.connect():(n=new Ut(this,t,e),this.nsps[t]=n),n}},{key:"_destroy",value:function(t){for(var e=0,n=Object.keys(this.nsps);e<n.length;e++){var r=n[e];if(this.nsps[r].active)return}this._close()}},{key:"_packet",value:function(t){for(var e=this.encoder.encode(t),n=0;n<e.length;n++)this.engine.write(e[n],t.options)}},{key:"cleanup",value:function(){this.subs.forEach((function(t){return t()})),this.subs.length=0,this.decoder.destroy()}},{key:"_close",value:function(){this.skipReconnect=!0,this._reconnecting=!1,this.onclose("forced close"),this.engine&&this.engine.close()}},{key:"disconnect",value:function(){return this._close()}},{key:"onclose",value:function(t,e){this.cleanup(),this.backoff.reset(),this._readyState="closed",this.emitReserved("close",t,e),this._reconnection&&!this.skipReconnect&&this.reconnect()}},{key:"reconnect",value:function(){var t=this;if(this._reconnecting||this.skipReconnect)return this;var e=this;if(this.backoff.attempts>=this._reconnectionAttempts)this.backoff.reset(),this.emitReserved("reconnect_failed"),this._reconnecting=!1;else{var n=this.backoff.duration();this._reconnecting=!0;var r=this.setTimeoutFn((function(){e.skipReconnect||(t.emitReserved("reconnect_attempt",e.backoff.attempts),e.skipReconnect||e.open((function(n){n?(e._reconnecting=!1,e.reconnect(),t.emitReserved("reconnect_error",n)):e.onreconnect()})))}),n);this.opts.autoUnref&&r.unref(),this.subs.push((function(){t.clearTimeoutFn(r)}))}}},{key:"onreconnect",value:function(){var t=this.backoff.attempts;this._reconnecting=!1,this.backoff.reset(),this.emitReserved("reconnect",t)}}]),s}(U),Mt={};function Vt(e,n){"object"===t(e)&&(n=e,e=void 0);var r,i=function(t){var e=arguments.length>1&&void 0!==arguments[1]?arguments[1]:"",n=arguments.length>2?arguments[2]:void 0,r=t;n=n||"undefined"!=typeof location&&location,null==t&&(t=n.protocol+"//"+n.host),"string"==typeof t&&("/"===t.charAt(0)&&(t="/"===t.charAt(1)?n.protocol+t:n.host+t),/^(https?|wss?):\/\//.test(t)||(t=void 0!==n?n.protocol+"//"+t:"https://"+t),r=vt(t)),r.port||(/^(http|ws)$/.test(r.protocol)?r.port="80":/^(http|ws)s$/.test(r.protocol)&&(r.port="443")),r.path=r.path||"/";var i=-1!==r.host.indexOf(":")?"["+r.host+"]":r.host;return r.id=r.protocol+"://"+i+":"+r.port+e,r.href=r.protocol+"://"+i+(n&&n.port===r.port?"":":"+r.port),r}(e,(n=n||{}).path||"/socket.io"),o=i.source,s=i.id,a=i.path,u=Mt[s]&&a in Mt[s].nsps;return n.forceNew||n["force new connection"]||!1===n.multiplex||u?r=new Ft(o,n):(Mt[s]||(Mt[s]=new Ft(o,n)),r=Mt[s]),i.query&&!n.query&&(n.query=i.queryKey),r.socket(i.path,n)}return i(Vt,{Manager:Ft,Socket:Ut,io:Vt,connect:Vt}),Vt}));
//# sourceMappingURL=socket.io.min.js.map
</script>
<script>
const socket = io();
let isCapturing = false;
let cards = [];

socket.on('status', (data) => { updateStatus(data.state, data.msg); });
socket.on('transcription', (data) => { console.log('[ASR]', data.text); });
socket.on('processing', (data) => { addCard(data.id, data.question, '正在生成回答...', true); });
socket.on('result', (data) => { updateCard(data.id, data.answer); });
socket.on('error', (data) => { updateCard(data.id, '\u26a0\ufe0f ' + data.message); updateStatus('error', data.message); });

function updateStatus(state, msg) {
  const badge = document.getElementById('statusBadge');
  const text = document.getElementById('statusText');
  badge.className = 'status-badge';
  if (state === 'idle' || state === 'stopped') badge.className = 'status-badge idle';
  else if (state === 'error') badge.className = 'status-badge error';
  else if (state === 'working' || state === 'recognizing') badge.className = 'status-badge working';
  text.textContent = msg || state;
}

function addCard(id, question, answer, loading) {
  document.getElementById('emptyState').style.display = 'none';
  const main = document.getElementById('mainArea');
  const prev = main.querySelector('.current-card');
  if (prev) prev.className = 'history-card';
  const div = document.createElement('div');
  div.className = 'current-card';
  div.id = 'card-' + id;
  div.innerHTML = '<div class="question">' + escapeHtml(question) + '</div><div class="answer ' + (loading?'loading':'') + '">' + escapeHtml(answer) + '</div>';
  main.appendChild(div);
  main.scrollTop = main.scrollHeight;
  cards.push({id, question, answer});
}

function updateCard(id, answer) {
  const div = document.getElementById('card-' + id);
  if (div) { const a = div.querySelector('.answer'); a.textContent = answer; a.className = 'answer'; }
  const card = cards.find(c => c.id === id);
  if (card) card.answer = answer;
}

function escapeHtml(t) { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; }

function toggleCapture() {
  if (isCapturing) {
    socket.emit('stop_capture');
    isCapturing = false;
    document.getElementById('startBtn').textContent = '开始监听';
    document.getElementById('startBtn').className = 'btn btn-primary';
  } else {
    socket.emit('start_capture');
    isCapturing = true;
    document.getElementById('startBtn').textContent = '停止监听';
    document.getElementById('startBtn').className = 'btn btn-danger';
  }
}

function sendManual() {
  const input = document.getElementById('manualInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  socket.emit('manual_question', {text: text});
}

function clearAll() {
  document.getElementById('mainArea').innerHTML = '<div class="empty-state" id="emptyState"><div class="icon">&#127919;</div><p>点击「开始监听」捕获会议软件声音</p><p style="font-size:11px">或在下方输入框手动粘贴面试问题</p></div>';
  cards = [];
  socket.emit('clear_history');
}

function openSettings() {
  socket.emit('get_settings', {}, (data) => {
    document.getElementById('setProvider').value = data.provider || 'deepseek';
    document.getElementById('setApiKey').value = data.api_key || '';
    document.getElementById('setModel').value = data.model || '';
    document.getElementById('setBaseUrl').value = data.base_url || '';
    document.getElementById('setPosition').value = data.position || 'Go后端开发';
    document.getElementById('setExperience').value = data.experience || '1-3年';
    document.getElementById('setAnswerStyle').value = data.answer_style || 'keypoints';
    document.getElementById('setProjectContext').value = data.project_context || '';
    document.getElementById('setCustomPrompt').value = data.custom_prompt || '';
    document.getElementById('setAsrMethod').value = data.asr_method || 'local';
    document.getElementById('setSilenceDuration').value = data.silence_duration || 2.0;
    document.getElementById('settingsModal').classList.add('active');
  });
}

function closeSettings() { document.getElementById('settingsModal').classList.remove('active'); }

function saveSettings() {
  socket.emit('update_settings', {
    provider: document.getElementById('setProvider').value,
    api_key: document.getElementById('setApiKey').value,
    model: document.getElementById('setModel').value,
    base_url: document.getElementById('setBaseUrl').value,
    position: document.getElementById('setPosition').value,
    experience: document.getElementById('setExperience').value,
    answer_style: document.getElementById('setAnswerStyle').value,
    project_context: document.getElementById('setProjectContext').value,
    custom_prompt: document.getElementById('setCustomPrompt').value,
    asr_method: document.getElementById('setAsrMethod').value,
    silence_duration: parseFloat(document.getElementById('setSilenceDuration').value),
  });
  closeSettings();
}

function exportTranscript() {
  if (cards.length === 0) return;
  let md = '# 面试记录\n\n> 导出时间: ' + new Date().toLocaleString('zh-CN') + '\n\n';
  cards.forEach((c, i) => { md += '## Q' + (i+1) + ': ' + c.question + '\n\n' + c.answer + '\n\n---\n\n'; });
  const blob = new Blob([md], {type: 'text/markdown'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = '面试记录_' + new Date().toISOString().slice(0,10) + '.md';
  a.click();
}

function toggleTheme() {
  const b = document.body;
  b.dataset.theme = b.dataset.theme === 'dark' ? 'light' : 'dark';
}

function toggleShortcuts() { document.getElementById('shortcutsPanel').classList.toggle('active'); }

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') {
    if (e.key === 'Escape') e.target.blur();
    return;
  }
  if (e.key === ' ') { e.preventDefault(); toggleCapture(); }
  if (e.key === 'Escape') { closeSettings(); document.getElementById('shortcutsPanel').classList.remove('active'); }
  if (e.ctrlKey && e.key === ',') { e.preventDefault(); openSettings(); }
  if (e.ctrlKey && e.key === 'e') { e.preventDefault(); exportTranscript(); }
  if (e.key === 't' || e.key === 'T') toggleTheme();
});
</script>
</body>
</html>
"""


# ── Flask 路由 ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)





# ── Socket 事件处理 ─────────────────────────────────────────────────────────
@socketio.on("start_capture")
def handle_start_capture():
    global audio_engine
    try:
        if audio_engine is None:
            audio_engine = AudioCaptureEngine()
        audio_engine.start()
    except Exception as e:
        emit("status", {"state": "error", "msg": f"启动失败: {str(e)}"})


@socketio.on("stop_capture")
def handle_stop_capture():
    global audio_engine
    if audio_engine:
        audio_engine.stop()


@socketio.on("manual_question")
def handle_manual_question(data):
    global msg_counter
    text = data.get("text", "").strip()
    if not text:
        return
    msg_counter += 1
    msg_id = msg_counter
    emit("processing", {"id": msg_id, "question": text})
    _generate_answer(text, msg_id)


@socketio.on("clear_history")
def handle_clear():
    global conversation_history
    conversation_history = []


@socketio.on("get_settings")
def handle_get_settings():
    provider = interview_settings.get("provider", "deepseek")
    cfg = PROVIDERS.get(provider, PROVIDERS["deepseek"])
    return {
        "provider": provider,
        "api_key": cfg.get("api_key", ""),
        "model": cfg.get("model", ""),
        "base_url": cfg.get("base_url", ""),
        "position": interview_settings.get("position", "Go后端开发"),
        "experience": interview_settings.get("experience", "1-3年"),
        "answer_style": interview_settings.get("answer_style", "keypoints"),
        "project_context": interview_settings.get("project_context", ""),
        "custom_prompt": interview_settings.get("custom_prompt", ""),
        "asr_method": ASR_CONFIG.get("method", "local"),
        "silence_duration": AUDIO_CONFIG.get("silence_duration", 2.0),
    }


@socketio.on("update_settings")
def handle_update_settings(data):
    provider = data.get("provider", "deepseek")
    interview_settings["provider"] = provider

    if provider in PROVIDERS:
        api_key = data.get("api_key")
        if api_key:
            PROVIDERS[provider]["api_key"] = api_key
        base_url = data.get("base_url")
        if base_url:
            PROVIDERS[provider]["base_url"] = base_url
        model = data.get("model")
        if model:
            PROVIDERS[provider]["model"] = model

    interview_settings["position"] = data.get("position", interview_settings["position"])
    interview_settings["experience"] = data.get("experience", interview_settings["experience"])
    interview_settings["answer_style"] = data.get("answer_style", interview_settings["answer_style"])
    interview_settings["project_context"] = data.get("project_context", interview_settings["project_context"])
    interview_settings["custom_prompt"] = data.get("custom_prompt", interview_settings["custom_prompt"])

    asr_method = data.get("asr_method")
    if asr_method:
        ASR_CONFIG["method"] = asr_method

    silence = data.get("silence_duration")
    if silence:
        AUDIO_CONFIG["silence_duration"] = float(silence)

    print(f"[Settings] 已更新: provider={provider}, style={interview_settings['answer_style']}")


# ── 启动 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  国内面试实战辅助工具")
    print("=" * 50)
    print(f"  访问地址: http://localhost:{DEFAULT_PORT}")
    print(f"  AI 提供商: {', '.join(PROVIDERS.keys())}")
    print(f"  语音识别: {ASR_CONFIG['method']} ({ASR_CONFIG['local_model']})")
    print(f"  按 Ctrl+C 退出")
    print("=" * 50)

    if ASR_CONFIG["method"] == "local":
        def preload():
            try:
                local_whisper.load()
            except Exception as e:
                print(f"[ASR] 预加载失败: {e}")
                print("[ASR] 提示: pip install faster-whisper 或设置 ASR_METHOD=api")
        threading.Thread(target=preload, daemon=True).start()

    socketio.run(app, host="0.0.0.0", port=DEFAULT_PORT, debug=False)
