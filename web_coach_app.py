from __future__ import annotations

import base64
import json
import os
import socket
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request

from coach_feedback import ERROR_COACHING, build_tts_message, detailed_coach_feedback
from exercise_expert import SampleExerciseHead, build_live_sample_exercise_feature
from experiment_config import PROJECT_ROOT
from press_specialist import (
    PRESS_CLASSES,
    PRESS_FEATURE_VERSION,
    PUSH_JERK_CLASSES,
    PUSH_JERK_FEATURE_VERSION,
    PressSpecialistHead,
    extract_press_features,
    extract_push_jerk_features,
)
from pose_runtime import create_pose_runtime
from realtime_coach import (
    AIHUB_JOINT_NAMES,
    DEFAULT_SAMPLE_ERROR_HEAD_PATH,
    PredictionSmoother,
    load_label_maps,
    load_live_sample_error_head,
    load_model,
    load_torch_checkpoint,
    mediapipe_to_aihub_coords,
    predict,
    prepare_window,
)


CHECKPOINT_CANDIDATES = [
    PROJECT_ROOT / "runs" / "sttr_sample_supervised" / "best_model.pt",
    PROJECT_ROOT / "runs" / "sttr" / "best_model.pt",
]
SAMPLE_ERROR_HEAD_PATH = PROJECT_ROOT / "runs" / "sample_error_head" / "best_model.pt"
SAMPLE_EXERCISE_HEAD_PATH = PROJECT_ROOT / "runs" / "sample_exercise_head" / "best_model.pt"
PUSH_JERK_SAMPLE_HEAD_PATH = PROJECT_ROOT / "runs" / "push_jerk_sample_head" / "best_model.pt"
PRESS_SPECIALIST_PATH = PROJECT_ROOT / "runs" / "press_specialist" / "best_model.pt"
PUSH_JERK_SPECIALIST_PATH = PROJECT_ROOT / "runs" / "push_jerk_specialist" / "best_model.pt"
WINDOW_SIZE = 64
ANGLE_DIM = 10
MIN_VISIBILITY = 0.35
UPPER_BODY_MIN_VISIBILITY = 0.42
PREDICT_EVERY_N_FRAMES = 8
MOTION_EXECUTION_THRESHOLD = 0.14
MOTION_IDLE_THRESHOLD = 0.06
MOTION_ACTIVE_VOTES = 3
MOTION_IDLE_VOTES = 6
POSE_COORD_SMOOTH_ALPHA = 0.72
POSE_OVERLAY_SMOOTH_ALPHA = 0.80
FOOT_JITTER_THRESHOLD = 0.075
HEEL_ERROR_MIN_CONFIDENCE = 0.58
NORMAL_ERROR_MIN_CONFIDENCE = 0.86
PRESS_ACTIVE_THRESHOLD = 1.55
PRESS_IDLE_THRESHOLD = 0.45
PRESS_OVERRIDE_THRESHOLD = 2.85
PRESS_SPECIALIST_MIN_CONF = 0.62
PUSH_JERK_SPECIALIST_MIN_CONF = 0.72
PUSH_JERK_SAMPLE_MIN_CONF = 0.72
PRESS_FAMILY_LABELS = {"숄더프레스", "푸쉬프레스", "저크프레스"}
PUSH_JERK_LABELS = {"푸쉬프레스", "저크프레스"}
SQUAT_LABELS = {"에어스쿼트", "프런트스쿼트", "오버헤드스쿼트"}
DEADLIFT_LABELS = {"데드리프트", "스모데드리프트하이풀"}
DEADLIFT_ALLOWED_ERRORS = {"정상", "가슴및고관절오류", "고관절이동오류", "팔자세오류"}
SUMO_DEADLIFT_HIGH_PULL_ALLOWED_ERRORS = {"정상", "어깨오류", "팔꿈치오류"}


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


ENABLE_WEB_EXERCISE_OVERRIDE = env_flag("WEB_COACH_EXERCISE_OVERRIDE", False)
ENABLE_LOWER_BODY_EXERCISE_OVERRIDE = env_flag("WEB_COACH_LOWER_BODY_OVERRIDE", True)
ENABLE_PRESS_EXERCISE_OVERRIDE = env_flag("WEB_COACH_PRESS_OVERRIDE", ENABLE_WEB_EXERCISE_OVERRIDE)
ENABLE_SEATED_PRESS_OVERRIDE = env_flag("WEB_COACH_SEATED_PRESS_OVERRIDE", True)
ENABLE_SAMPLE_EXERCISE_HEAD = env_flag("WEB_COACH_SAMPLE_EXERCISE_HEAD", True)
ENABLE_PRESS_SPECIALIST = env_flag("WEB_COACH_PRESS_SPECIALIST", False)
ENABLE_PUSH_JERK_SAMPLE_HEAD = env_flag("WEB_COACH_PUSH_JERK_SAMPLE_HEAD", False)
ENABLE_PUSH_JERK_SPECIALIST = env_flag("WEB_COACH_PUSH_JERK_SPECIALIST", False)


def is_press_family_label(label: str) -> bool:
    return label in PRESS_FAMILY_LABELS or any(token in label for token in ["프레스", "저크"])


def is_push_jerk_label(label: str) -> bool:
    return label in PUSH_JERK_LABELS


def select_web_checkpoint() -> Path:
    for checkpoint_path in CHECKPOINT_CANDIDATES:
        if checkpoint_path.exists():
            return checkpoint_path
    return CHECKPOINT_CANDIDATES[-1]


INDEX_HTML = r"""
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CrossFit AI Coach</title>
  <style>
    :root {
      --ink: #172033;
      --muted: #657084;
      --line: #d8dee8;
      --blue: #2f6fbd;
      --teal: #0f9f8f;
      --amber: #d98b22;
      --red: #c94a4a;
      --bg: #f4f7fb;
      --panel: #ffffff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "NanumSquare Neo", "Segoe UI", Arial, sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    .shell {
      min-height: 100vh;
      display: grid;
      grid-template-columns: minmax(560px, 1.48fr) minmax(320px, 0.72fr);
      gap: 10px;
      padding: 10px 12px;
      align-items: stretch;
    }
    .stage, .side {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
      box-shadow: 0 3px 8px rgba(23, 32, 51, 0.06);
    }
    .stage {
      position: relative;
      overflow: hidden;
      min-height: 640px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #eef2f6;
    }
    video {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
      transform: scaleX(-1);
    }
    .pose-overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 1;
    }
    .topbar {
      position: absolute;
      left: 14px;
      top: 14px;
      right: 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      z-index: 2;
    }
    .brand {
      padding: 7px 12px;
      border-radius: 6px;
      background: rgba(255,255,255,0.96);
      font-weight: 800;
      font-size: 14px;
      box-shadow: 0 1px 4px rgba(15, 23, 36, 0.08);
    }
    .status {
      padding: 7px 11px;
      border-radius: 999px;
      background: rgba(48, 56, 68, 0.88);
      color: white;
      font-size: 12px;
      font-weight: 700;
    }
    .controls {
      position: absolute;
      left: 12px;
      bottom: 12px;
      display: flex;
      gap: 8px;
      z-index: 2;
    }
    button {
      border: 0;
      border-radius: 5px;
      padding: 8px 12px;
      font-weight: 800;
      font-size: 12px;
      cursor: pointer;
      color: white;
      background: var(--blue);
      box-shadow: 0 2px 6px rgba(23, 32, 51, 0.15);
    }
    button.secondary { background: #4c596e; }
    .side {
      padding: 14px 14px 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-height: 640px;
    }
    h1 {
      margin: 0 0 2px 0;
      font-size: 24px;
      letter-spacing: 0;
    }
    .sub {
      margin: 0;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 10px 12px 12px;
      background: #fbfcff;
    }
    .metric-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }
    .metric-title {
      font-size: 11px;
      color: var(--muted);
      font-weight: 800;
    }
    .metric-value {
      font-size: 28px;
      font-weight: 900;
      line-height: 1.15;
    }
    .conf {
      font-size: 11px;
      color: var(--muted);
      font-weight: 800;
      white-space: nowrap;
    }
    .bar {
      height: 6px;
      border-radius: 999px;
      background: #e6ebf2;
      overflow: hidden;
    }
    .fill {
      height: 100%;
      width: 0%;
      background: var(--teal);
      transition: width 180ms ease;
    }
    .phase .fill { background: var(--blue); }
    .error .fill { background: var(--amber); }
    .feedback {
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 12px 14px;
      background: #fff;
      flex: 1;
    }
    .feedback h2 {
      margin: 0 0 10px 0;
      font-size: 14px;
    }
    .feedback-line {
      padding: 8px 0;
      border-top: 1px solid #edf1f6;
      color: #273247;
      font-size: 12px;
      line-height: 1.45;
      font-weight: 700;
      min-height: 28px;
    }
    .feedback-line:first-of-type { border-top: 0; }
    .foot {
      font-size: 10px;
      color: var(--muted);
      line-height: 1.45;
      margin-top: auto;
    }
    #canvas { display: none; }
    @media (max-width: 960px) {
      .shell { grid-template-columns: 1fr; padding: 12px; }
      .stage { min-height: 420px; }
      .side { min-height: auto; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <section class="stage">
      <video id="video" autoplay playsinline muted></video>
      <canvas id="canvas"></canvas>
      <canvas id="overlay" class="pose-overlay"></canvas>
      <div class="topbar">
        <div class="brand">CrossFit AI Coach</div>
        <div class="status" id="status">대기 중</div>
      </div>
      <div class="controls">
        <button id="startBtn">카메라 시작</button>
        <button class="secondary" id="resetBtn">초기화</button>
      </div>
    </section>
    <aside class="side">
      <div>
        <h1>실시간 자세 코칭</h1>
        <p class="sub">몸 전체가 화면에 들어오게 서면 64프레임 누적 후 코칭이 시작됨</p>
      </div>
      <div class="metric">
        <div class="metric-head">
          <div class="metric-title">Exercise Class</div>
          <div class="conf" id="exerciseConf">0%</div>
        </div>
        <div class="metric-value" id="exercise">-</div>
        <div class="bar"><div class="fill" id="exerciseBar"></div></div>
      </div>
      <div class="metric phase">
        <div class="metric-head">
          <div class="metric-title">Phase Class</div>
          <div class="conf" id="phaseConf">0%</div>
        </div>
        <div class="metric-value" id="phase">-</div>
        <div class="bar"><div class="fill" id="phaseBar"></div></div>
      </div>
      <div class="metric error">
        <div class="metric-head">
          <div class="metric-title">Error Type</div>
          <div class="conf" id="errorConf">0%</div>
        </div>
        <div class="metric-value" id="error">-</div>
        <div class="bar"><div class="fill" id="errorBar"></div></div>
      </div>
      <div class="feedback">
        <h2>Coach Feedback</h2>
        <div class="feedback-line" id="coach1">카메라를 시작하고 화면 중앙에 서기</div>
        <div class="feedback-line" id="coach2">정면 또는 약간 측면에서 전신이 보이게 조정</div>
        <div class="feedback-line" id="coach3">반복 동작을 천천히 수행</div>
        <div class="feedback-line" id="coach4">-</div>
        <div class="feedback-line" id="coach5">-</div>
      </div>
      <div class="foot" id="modelInfo">Model loading...</div>
    </aside>
  </main>
  <script>
    const video = document.getElementById("video");
    const canvas = document.getElementById("canvas");
    const overlay = document.getElementById("overlay");
    const statusEl = document.getElementById("status");
    let running = false;
    let busy = false;
    let timer = null;
    let voiceEnabled = true;
    let lastSpokenKey = "";
    let lastSpokenAt = 0;
    let speakingNow = false;
    const speechCooldownMs = 4200;
    const POSE_CONNECTIONS = [
      [0, 1], [1, 2], [2, 3], [3, 7],
      [0, 4], [4, 5], [5, 6], [6, 8],
      [9, 10], [0, 9], [0, 10],
      [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21],
      [17, 19], [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
      [11, 23], [12, 24], [23, 24],
      [23, 25], [25, 27], [27, 29], [27, 31],
      [24, 26], [26, 28], [28, 30], [28, 32],
      [29, 31], [30, 32]
    ];

    function pct(value) {
      return `${Math.round(Math.max(0, Math.min(1, value || 0)) * 100)}%`;
    }

    function setMetric(name, value, conf) {
      document.getElementById(name).textContent = value || "-";
      document.getElementById(`${name}Conf`).textContent = pct(conf);
      document.getElementById(`${name}Bar`).style.width = pct(conf);
    }

    function clearMetric(name) {
      document.getElementById(name).textContent = "";
      document.getElementById(`${name}Conf`).textContent = "";
      document.getElementById(`${name}Bar`).style.width = "0%";
    }

    function isInactivePhase(phase) {
      return /준비|복귀|Preparation|Recovery/.test(String(phase || ""));
    }

    function shouldHideTaskOutputs(data) {
      const phase = data?.prediction?.phase || "";
      return isInactivePhase(phase) || data.motion_active === false;
    }

    function resizeOverlay() {
      const ratio = window.devicePixelRatio || 1;
      const width = overlay.clientWidth;
      const height = overlay.clientHeight;
      if (overlay.width !== Math.round(width * ratio) || overlay.height !== Math.round(height * ratio)) {
        overlay.width = Math.round(width * ratio);
        overlay.height = Math.round(height * ratio);
      }
      const ctx = overlay.getContext("2d");
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      return {ctx, width, height};
    }

    function videoCoverBox(width, height) {
      const vw = video.videoWidth || 16;
      const vh = video.videoHeight || 9;
      const videoAspect = vw / vh;
      const boxAspect = width / height;
      if (boxAspect > videoAspect) {
        const renderWidth = width;
        const renderHeight = width / videoAspect;
        return {renderWidth, renderHeight, offsetX: 0, offsetY: (height - renderHeight) / 2};
      }
      const renderHeight = height;
      const renderWidth = height * videoAspect;
      return {renderWidth, renderHeight, offsetX: (width - renderWidth) / 2, offsetY: 0};
    }

    function drawPose(points) {
      const {ctx, width, height} = resizeOverlay();
      ctx.clearRect(0, 0, width, height);
      if (!points || points.length === 0 || !video.videoWidth) return;
      const box = videoCoverBox(width, height);
      const mapped = points.map((lm) => ({
        x: box.offsetX + (1 - lm.x) * box.renderWidth,
        y: box.offsetY + lm.y * box.renderHeight,
        visibility: lm.v ?? 1,
        visible: (lm.v ?? 1) >= 0.03
      }));
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.lineWidth = 4;
      ctx.strokeStyle = "rgba(47, 111, 189, 0.92)";
      for (const [a, b] of POSE_CONNECTIONS) {
        const pa = mapped[a];
        const pb = mapped[b];
        if (!pa || !pb || !pa.visible || !pb.visible) continue;
        ctx.globalAlpha = Math.max(0.25, Math.min(0.95, (pa.visibility + pb.visibility) / 2));
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      for (const point of mapped) {
        if (!point.visible) continue;
        ctx.beginPath();
        ctx.arc(point.x, point.y, point.visibility >= 0.35 ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.lineWidth = point.visibility >= 0.35 ? 3 : 2;
        ctx.strokeStyle = point.visibility >= 0.35 ? "#0f9f8f" : "#d98b22";
        ctx.stroke();
      }
    }

    function updateUI(data) {
      statusEl.textContent = data.status || "분석 중";
      if (data.prediction) {
        setMetric("phase", data.prediction.phase, data.prediction.phase_conf);
        if (shouldHideTaskOutputs(data)) {
          clearMetric("exercise");
          clearMetric("error");
        } else {
          setMetric("exercise", data.prediction.exercise, data.prediction.exercise_conf);
          setMetric("error", data.prediction.error, data.prediction.error_conf);
        }
      }
      const feedback = data.feedback || [];
      document.getElementById("coach1").textContent = feedback[0] || "-";
      document.getElementById("coach2").textContent = feedback[1] || "-";
      document.getElementById("coach3").textContent = feedback[2] || "-";
      document.getElementById("coach4").textContent = feedback[3] || "-";
      document.getElementById("coach5").textContent = feedback[4] || "-";
      drawPose(data.pose || []);
      if (data.model) {
        document.getElementById("modelInfo").textContent = data.model;
      }
      maybeSpeak(data);
    }

    function maybeSpeak(data) {
      if (!voiceEnabled || !data || !data.prediction || !("speechSynthesis" in window)) return;
      if (shouldHideTaskOutputs(data)) return;
      if (speakingNow || window.speechSynthesis.speaking || window.speechSynthesis.pending) return;
      const feedback = data.feedback || [];
      const lead = (feedback[0] || "").trim();
      const exercise = String(data.prediction.exercise || "").trim();
      const error = String(data.prediction.error || "").trim();
      if (!lead || !exercise || !error) return;
      const text = error === "정상"
        ? `${exercise} 동작입니다. 자세가 안정적입니다.`
        : `${exercise} 동작입니다. ${lead}`;
      const now = Date.now();
      const speakKey = `${exercise}|${error}|${lead}`;
      if (speakKey === lastSpokenKey && now - lastSpokenAt < speechCooldownMs) return;
      lastSpokenKey = speakKey;
      lastSpokenAt = now;
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = "ko-KR";
      utterance.rate = 0.98;
      utterance.pitch = 1.0;
      utterance.onstart = () => { speakingNow = true; };
      utterance.onend = () => { speakingNow = false; };
      utterance.onerror = () => { speakingNow = false; };
      window.speechSynthesis.speak(utterance);
    }

    async function sendFrame() {
      if (!running || busy || video.videoWidth === 0) return;
      busy = true;
      const scale = Math.min(1, 480 / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = canvas.toDataURL("image/jpeg", 0.62);
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({image})
        });
        const data = await res.json();
        updateUI(data);
      } catch (err) {
        statusEl.textContent = "서버 연결 확인";
        document.getElementById("coach1").textContent = "PowerShell 서버 창이 실행 중인지 확인";
        document.getElementById("coach2").textContent = "http://127.0.0.1:7860 주소로 접속했는지 확인";
        document.getElementById("coach3").textContent = String(err);
      } finally {
        busy = false;
      }
    }

    async function startCamera() {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {width: {ideal: 640}, height: {ideal: 480}},
        audio: false
      });
      video.srcObject = stream;
      running = true;
      statusEl.textContent = "프레임 수집 중";
      if (timer) clearInterval(timer);
      timer = setInterval(sendFrame, 110);
    }

    document.getElementById("startBtn").addEventListener("click", startCamera);
    document.getElementById("resetBtn").addEventListener("click", async () => {
      await fetch("/api/reset", {method: "POST"});
      setMetric("exercise", "-", 0);
      setMetric("phase", "-", 0);
      setMetric("error", "-", 0);
      updateUI({status: "초기화 완료", feedback: ["다시 동작을 시작하기", "전신이 보이게 위치 조정", "64프레임 수집 후 분석"]});
      drawPose([]);
    });

    fetch("/api/health").then(r => r.json()).then(updateUI).catch(err => {
      statusEl.textContent = "서버 연결 확인";
      document.getElementById("coach1").textContent = "PowerShell 서버 창 확인";
      document.getElementById("coach2").textContent = String(err);
    });
  </script>
</body>
</html>
"""


NORMAL_ERROR_LABELS = {"정상", "-", "Rule only", "Model not loaded"}
INACTIVE_PHASE_LABELS = {"준비", "복귀", "Preparation", "Recovery"}


def pose_landmark_payload(landmark_list: Any) -> list[dict[str, float]]:
    return [
        {
            "x": float(landmark.x),
            "y": float(landmark.y),
            "v": float(getattr(landmark, "visibility", 1.0)),
        }
        for landmark in landmark_list.landmark
    ]


def smooth_pose_payload(
    previous: list[dict[str, float]],
    current: list[dict[str, float]],
    alpha: float = POSE_OVERLAY_SMOOTH_ALPHA,
) -> list[dict[str, float]]:
    if not previous or len(previous) != len(current):
        return current
    smoothed: list[dict[str, float]] = []
    for prev, cur in zip(previous, current):
        prev_v = float(prev.get("v", 0.0) or 0.0)
        cur_v = float(cur.get("v", 0.0) or 0.0)
        if cur_v < 0.35 and prev_v >= cur_v:
            alpha_here = 0.45
        else:
            alpha_here = alpha
        smoothed.append(
            {
                "x": float(prev["x"] * (1.0 - alpha_here) + cur["x"] * alpha_here),
                "y": float(prev["y"] * (1.0 - alpha_here) + cur["y"] * alpha_here),
                "v": cur_v,
            }
        )
    return smoothed


def smooth_coords(previous: np.ndarray | None, current: np.ndarray, alpha: float = POSE_COORD_SMOOTH_ALPHA) -> np.ndarray:
    if previous is None or previous.shape != current.shape:
        return current.astype(np.float32, copy=True)
    current = current.astype(np.float32, copy=False)
    previous = previous.astype(np.float32, copy=False)
    smoothed = previous * (1.0 - alpha) + current * alpha
    return np.where(np.isfinite(current), smoothed, previous).astype(np.float32)


def upper_body_visibility(landmark_list: Any) -> float:
    indexes = [0, 11, 12, 13, 14, 15, 16]
    values = [float(getattr(landmark_list.landmark[index], "visibility", 1.0)) for index in indexes]
    return float(np.mean(values))


def should_suppress_error_label(prediction: dict[str, Any], label: str, confidence: float) -> bool:
    if label != "발뒤꿈치오류":
        return False
    if bool(prediction.get("suppress_heel_error", False)):
        return True
    return confidence < HEEL_ERROR_MIN_CONFIDENCE


def allowed_error_labels_for_exercise(exercise: Any) -> set[str] | None:
    label = str(exercise)
    if label == "데드리프트":
        return DEADLIFT_ALLOWED_ERRORS
    if label == "스모데드리프트하이풀":
        return SUMO_DEADLIFT_HIGH_PULL_ALLOWED_ERRORS
    return None


def is_error_allowed_for_exercise(prediction: dict[str, Any], error_label: str) -> bool:
    if error_label in NORMAL_ERROR_LABELS:
        return True
    allowed = allowed_error_labels_for_exercise(prediction.get("exercise", "-"))
    return allowed is None or error_label in allowed


def suppress_unstable_heel_error(prediction: dict[str, Any]) -> dict[str, Any]:
    error = str(prediction.get("error", "-"))
    confidence = float(prediction.get("error_conf", 0.0) or 0.0)
    if not should_suppress_error_label(prediction, error, confidence):
        return prediction
    refined = dict(prediction)
    refined["error"] = "정상"
    refined["error_conf"] = max(0.51, 1.0 - confidence)
    refined["error_source"] = "heel_jitter_filter"
    return refined


def candidate_error_messages(prediction: dict[str, Any], max_errors: int = 3) -> list[str]:
    messages: list[str] = []
    seen: set[str] = set()

    primary_error = str(prediction.get("error", "-"))
    primary_conf = float(prediction.get("error_conf", 0.0) or 0.0)
    if (
        primary_error not in NORMAL_ERROR_LABELS
        and primary_conf >= 0.18
        and is_error_allowed_for_exercise(prediction, primary_error)
        and not should_suppress_error_label(prediction, primary_error, primary_conf)
    ):
        seen.add(primary_error)
        messages.append(ERROR_COACHING.get(primary_error, f"{primary_error}: 자세 확인"))

    probs = prediction.get("error_probs")
    classes = prediction.get("error_classes")
    if not isinstance(probs, list) or not isinstance(classes, list):
        return messages[:max_errors]

    ranked = sorted(
        (
            (str(label), float(prob))
            for label, prob in zip(classes, probs)
            if str(label) not in NORMAL_ERROR_LABELS
            and is_error_allowed_for_exercise(prediction, str(label))
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    for label, prob in ranked:
        if len(messages) >= max_errors:
            break
        if should_suppress_error_label(prediction, label, prob):
            continue
        if label in seen:
            continue
        if prob < 0.12 and len(messages) > 0:
            continue
        seen.add(label)
        messages.append(ERROR_COACHING.get(label, f"{label}: 자세 확인"))
    return messages[:max_errors]


def is_inactive_phase_label(phase: Any) -> bool:
    return str(phase) in INACTIVE_PHASE_LABELS


def execution_phase_label(label_maps: dict[str, Any]) -> str:
    phase_map = label_maps.get("idx_to_phase_class", {})
    for value in phase_map.values():
        label = str(value)
        if "수행" in label or "Execution" in label:
            return label
    return "수행"


def motion_execution_score(coords_window: np.ndarray) -> float:
    if coords_window.shape[0] < 24:
        return 0.0
    names = [
        "LElbow",
        "RElbow",
        "LWrist",
        "RWrist",
        "LKnee",
        "RKnee",
        "LAnkle",
        "RAnkle",
    ]
    indexes = [AIHUB_JOINT_NAMES.index(name) for name in names if name in AIHUB_JOINT_NAMES]
    recent = coords_window[-24:].astype(np.float32)
    if recent.shape[0] < 24 or not indexes:
        return 0.0

    l_hip = recent[:, AIHUB_JOINT_NAMES.index("LHip"), :2]
    r_hip = recent[:, AIHUB_JOINT_NAMES.index("RHip"), :2]
    l_shoulder = recent[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = recent[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    hip_center = (l_hip + r_hip) / 2.0
    shoulder_center = (l_shoulder + r_shoulder) / 2.0
    torso_scale = float(np.nanmedian(np.linalg.norm(shoulder_center - hip_center, axis=1)))
    torso_scale = max(torso_scale, 0.12)

    stabilized = (recent[:, indexes, :2] - hip_center[:, None, :]) / torso_scale
    early = np.nanmedian(stabilized[:8], axis=0)
    late = np.nanmedian(stabilized[-8:], axis=0)
    displacement = np.linalg.norm(late - early, axis=1)
    return float(np.nanpercentile(displacement, 75))


def apply_motion_phase_override(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    label_maps: dict[str, Any],
    motion_active: bool,
) -> dict[str, Any]:
    score = motion_execution_score(coords_window)
    phase = str(prediction.get("phase", "-"))
    phase_conf = float(prediction.get("phase_conf", 0.0) or 0.0)
    if motion_active and score >= MOTION_EXECUTION_THRESHOLD and (is_inactive_phase_label(phase) or phase_conf < 0.65):
        prediction = dict(prediction)
        prediction["phase"] = execution_phase_label(label_maps)
        prediction["phase_conf"] = max(phase_conf, min(0.92, 0.55 + score * 2.0))
        prediction["phase_source"] = "motion_override"
        prediction["motion_score"] = score
    return prediction


def _angle_deg_window(angles: np.ndarray, index: int) -> np.ndarray:
    if angles.ndim != 2 or angles.shape[1] <= index:
        return np.zeros((0,), dtype=np.float32)
    values = angles[:, index].astype(np.float32) * 180.0
    return values[np.isfinite(values)]


def _joint_angle_2d(coords_window: np.ndarray, a: str, b: str, c: str) -> np.ndarray:
    ia = AIHUB_JOINT_NAMES.index(a)
    ib = AIHUB_JOINT_NAMES.index(b)
    ic = AIHUB_JOINT_NAMES.index(c)
    p1 = coords_window[:, ia, :2].astype(np.float32)
    p2 = coords_window[:, ib, :2].astype(np.float32)
    p3 = coords_window[:, ic, :2].astype(np.float32)
    v1 = p1 - p2
    v2 = p3 - p2
    denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    denom = np.maximum(denom, 1e-8)
    cos = np.sum(v1 * v2, axis=1) / denom
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).astype(np.float32)


def squat_motion_score(coords_window: np.ndarray, angles: np.ndarray) -> tuple[float, dict[str, float]]:
    if coords_window.shape[0] < 24:
        return 0.0, {}

    left_knee = _angle_deg_window(angles, 0)
    right_knee = _angle_deg_window(angles, 1)
    direct_left_knee = _joint_angle_2d(coords_window, "LHip", "LKnee", "LAnkle")
    direct_right_knee = _joint_angle_2d(coords_window, "RHip", "RKnee", "RAnkle")
    knee_parts = [arr for arr in [left_knee, right_knee, direct_left_knee, direct_right_knee] if arr.size]
    knees = np.concatenate(knee_parts) if knee_parts else np.asarray([], dtype=np.float32)
    knee_min = float(np.nanpercentile(knees, 10)) if knees.size else 180.0
    knee_range = float(np.nanpercentile(knees, 90) - np.nanpercentile(knees, 10)) if knees.size else 0.0

    l_hip = coords_window[:, AIHUB_JOINT_NAMES.index("LHip"), :2]
    r_hip = coords_window[:, AIHUB_JOINT_NAMES.index("RHip"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    hip_center = (l_hip + r_hip) / 2.0
    shoulder_center = (l_shoulder + r_shoulder) / 2.0
    torso_scale = float(np.nanmedian(np.linalg.norm(shoulder_center - hip_center, axis=1)))
    torso_scale = max(torso_scale, 0.12)
    hip_y_range = float((np.nanpercentile(hip_center[:, 1], 90) - np.nanpercentile(hip_center[:, 1], 10)) / torso_scale)
    ankle_center = (
        coords_window[:, AIHUB_JOINT_NAMES.index("LAnkle"), :2]
        + coords_window[:, AIHUB_JOINT_NAMES.index("RAnkle"), :2]
    ) / 2.0
    hip_to_ankle_range = float(
        (
            np.nanpercentile(ankle_center[:, 1] - hip_center[:, 1], 90)
            - np.nanpercentile(ankle_center[:, 1] - hip_center[:, 1], 10)
        )
        / torso_scale
    )

    score = 0.0
    if knee_min <= 160.0:
        score += 1.0
    if knee_min <= 142.0:
        score += 0.8
    if knee_range >= 14.0:
        score += 0.8
    if hip_y_range >= 0.09:
        score += 0.9
    if hip_y_range >= 0.16:
        score += 0.5
    if hip_to_ankle_range >= 0.08:
        score += 0.6

    return score, {
        "knee_min": knee_min,
        "knee_range": knee_range,
        "hip_y_range": hip_y_range,
        "hip_to_ankle_range": hip_to_ankle_range,
    }


def choose_squat_variant(coords_window: np.ndarray, current: str = "") -> str:
    l_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("LWrist"), :2]
    r_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("RWrist"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    wrist_y_seq = (l_wrist[:, 1] + r_wrist[:, 1]) / 2.0
    shoulder_y_seq = (l_shoulder[:, 1] + r_shoulder[:, 1]) / 2.0
    wrist_rel = wrist_y_seq - shoulder_y_seq
    wrist_rel_median = float(np.nanmedian(wrist_rel))
    wrist_overhead_ratio = float(np.mean(wrist_rel < -0.12))
    wrist_front_rack_ratio = float(np.mean((wrist_rel >= -0.12) & (wrist_rel < 0.18)))
    if wrist_overhead_ratio >= 0.70 and wrist_rel_median < -0.14:
        return "오버헤드스쿼트"
    if current in {"에어스쿼트", "프런트스쿼트"}:
        return current
    if wrist_front_rack_ratio >= 0.55:
        return "프런트스쿼트"
    return "에어스쿼트"


def press_motion_score(coords_window: np.ndarray, angles: np.ndarray) -> tuple[float, dict[str, float]]:
    if coords_window.shape[0] < 24:
        return 0.0, {}
    l_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("LWrist"), :2]
    r_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("RWrist"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    wrist_y = (l_wrist[:, 1] + r_wrist[:, 1]) / 2.0
    shoulder_y = (l_shoulder[:, 1] + r_shoulder[:, 1]) / 2.0
    wrist_above_shoulder = float(np.mean(wrist_y < shoulder_y - 0.06))
    wrist_y_range = float(np.nanpercentile(wrist_y, 90) - np.nanpercentile(wrist_y, 10))
    wrist_high_reached = float(np.nanmin(wrist_y - shoulder_y))
    elbow_left = _joint_angle_2d(coords_window, "LShoulder", "LElbow", "LWrist")
    elbow_right = _joint_angle_2d(coords_window, "RShoulder", "RElbow", "RWrist")
    elbows = np.concatenate([elbow_left, elbow_right])
    elbow_range = float(np.nanpercentile(elbows, 90) - np.nanpercentile(elbows, 10))
    has_press_motion = wrist_y_range >= 0.06 or elbow_range >= 14.0
    score = 0.0
    if wrist_above_shoulder >= 0.18 and has_press_motion:
        score += 1.0
    if wrist_y_range >= 0.08:
        score += 1.0
    if wrist_high_reached <= -0.03 and wrist_y_range >= 0.08:
        score += 0.8
    if elbow_range >= 18.0:
        score += 0.8
    return score, {
        "wrist_above_shoulder": wrist_above_shoulder,
        "wrist_y_range": wrist_y_range,
        "wrist_high_reached": wrist_high_reached,
        "elbow_range": elbow_range,
    }


def lower_body_motion_score(coords_window: np.ndarray) -> float:
    if coords_window.shape[0] < 24:
        return 0.0
    names = ["LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle"]
    indexes = [AIHUB_JOINT_NAMES.index(name) for name in names]
    recent = coords_window[-24:].astype(np.float32)
    l_shoulder = recent[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = recent[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    l_hip = recent[:, AIHUB_JOINT_NAMES.index("LHip"), :2]
    r_hip = recent[:, AIHUB_JOINT_NAMES.index("RHip"), :2]
    shoulder_center = (l_shoulder + r_shoulder) / 2.0
    hip_center = (l_hip + r_hip) / 2.0
    torso_scale = float(np.nanmedian(np.linalg.norm(shoulder_center - hip_center, axis=1)))
    torso_scale = max(torso_scale, 0.12)
    points = recent[:, indexes, :2] / torso_scale
    early = np.nanmedian(points[:8], axis=0)
    late = np.nanmedian(points[-8:], axis=0)
    return float(np.nanpercentile(np.linalg.norm(late - early, axis=1), 75))


def foot_jitter_score(coords_window: np.ndarray) -> tuple[float, dict[str, float]]:
    if coords_window.shape[0] < 12:
        return 0.0, {}
    names = ["LAnkle", "RAnkle", "LHeel", "RHeel", "LBigToe", "RBigToe", "LSmallToe", "RSmallToe"]
    indexes = [AIHUB_JOINT_NAMES.index(name) for name in names if name in AIHUB_JOINT_NAMES]
    if not indexes:
        return 0.0, {}
    recent = coords_window[-24:].astype(np.float32)
    l_shoulder = recent[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = recent[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    l_hip = recent[:, AIHUB_JOINT_NAMES.index("LHip"), :2]
    r_hip = recent[:, AIHUB_JOINT_NAMES.index("RHip"), :2]
    shoulder_center = (l_shoulder + r_shoulder) / 2.0
    hip_center = (l_hip + r_hip) / 2.0
    torso_scale = float(np.nanmedian(np.linalg.norm(shoulder_center - hip_center, axis=1)))
    torso_scale = max(torso_scale, 0.12)
    stabilized = (recent[:, indexes, :2] - hip_center[:, None, :]) / torso_scale
    diffs = np.linalg.norm(np.diff(stabilized, axis=0), axis=2)
    jitter = float(np.nanpercentile(diffs, 85))
    drift = float(np.nanpercentile(np.linalg.norm(stabilized - np.nanmedian(stabilized, axis=0), axis=2), 85))
    return jitter, {"foot_jitter": jitter, "foot_drift": drift}


def hinge_motion_score(coords_window: np.ndarray, angles: np.ndarray) -> tuple[float, dict[str, float]]:
    if coords_window.shape[0] < 24:
        return 0.0, {}

    l_hip = coords_window[:, AIHUB_JOINT_NAMES.index("LHip"), :2]
    r_hip = coords_window[:, AIHUB_JOINT_NAMES.index("RHip"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    l_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("LWrist"), :2]
    r_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("RWrist"), :2]
    hip_center = (l_hip + r_hip) / 2.0
    shoulder_center = (l_shoulder + r_shoulder) / 2.0
    wrist_center = (l_wrist + r_wrist) / 2.0

    torso = shoulder_center - hip_center
    torso_scale = float(np.nanmedian(np.linalg.norm(torso, axis=1)))
    torso_scale = max(torso_scale, 0.12)
    torso_lean = np.abs(torso[:, 0]) / torso_scale
    torso_vertical = np.abs(torso[:, 1]) / torso_scale
    torso_lean_median = float(np.nanmedian(torso_lean))
    torso_lean_peak = float(np.nanpercentile(torso_lean, 85))
    torso_vertical_median = float(np.nanmedian(torso_vertical))
    torso_vertical_min = float(np.nanpercentile(torso_vertical, 15))
    torso_collapse_ratio = float(np.mean(torso_vertical < 0.84))
    torso_forward_range = float(
        (np.nanpercentile(np.abs(torso[:, 0]), 90) - np.nanpercentile(np.abs(torso[:, 0]), 10)) / torso_scale
    )
    shoulder_y_range = float(
        (np.nanpercentile(shoulder_center[:, 1], 90) - np.nanpercentile(shoulder_center[:, 1], 10)) / torso_scale
    )
    hip_y_range = float((np.nanpercentile(hip_center[:, 1], 90) - np.nanpercentile(hip_center[:, 1], 10)) / torso_scale)
    wrist_y_range = float((np.nanpercentile(wrist_center[:, 1], 90) - np.nanpercentile(wrist_center[:, 1], 10)) / torso_scale)
    wrist_low_ratio = float(np.mean(wrist_center[:, 1] > hip_center[:, 1] - 0.05))
    wrist_very_low_ratio = float(np.mean(wrist_center[:, 1] > hip_center[:, 1] + 0.12))
    wrist_to_hip_y_max = float(np.nanpercentile(wrist_center[:, 1] - hip_center[:, 1], 90) / torso_scale)

    left_knee = _angle_deg_window(angles, 0)
    right_knee = _angle_deg_window(angles, 1)
    knees = np.concatenate([arr for arr in [left_knee, right_knee] if arr.size]) if left_knee.size or right_knee.size else np.asarray([], dtype=np.float32)
    knee_min = float(np.nanpercentile(knees, 10)) if knees.size else 180.0

    score = 0.0
    if torso_lean_median >= 0.14:
        score += 0.8
    if torso_lean_peak >= 0.24:
        score += 0.6
    if torso_vertical_min <= 0.86:
        score += 0.8
    if torso_collapse_ratio >= 0.22:
        score += 0.7
    if torso_forward_range >= 0.06:
        score += 0.4
    if shoulder_y_range >= 0.06:
        score += 0.5
    if hip_y_range >= 0.06:
        score += 0.6
    if wrist_low_ratio >= 0.30:
        score += 0.8
    if wrist_very_low_ratio >= 0.16:
        score += 0.6
    if wrist_to_hip_y_max >= 0.08:
        score += 0.4
    if knee_min >= 118.0:
        score += 0.3
    if wrist_y_range >= 0.10:
        score += 0.6

    return score, {
        "torso_lean_median": torso_lean_median,
        "torso_lean_peak": torso_lean_peak,
        "torso_vertical_median": torso_vertical_median,
        "torso_vertical_min": torso_vertical_min,
        "torso_collapse_ratio": torso_collapse_ratio,
        "torso_forward_range": torso_forward_range,
        "shoulder_y_range": shoulder_y_range,
        "hip_y_range": hip_y_range,
        "wrist_y_range": wrist_y_range,
        "wrist_low_ratio": wrist_low_ratio,
        "wrist_very_low_ratio": wrist_very_low_ratio,
        "wrist_to_hip_y_max": wrist_to_hip_y_max,
        "knee_min": knee_min,
    }


def choose_deadlift_variant(coords_window: np.ndarray, angles: np.ndarray) -> str:
    l_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("LWrist"), :2]
    r_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("RWrist"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    wrist_y = (l_wrist[:, 1] + r_wrist[:, 1]) / 2.0
    shoulder_y = (l_shoulder[:, 1] + r_shoulder[:, 1]) / 2.0
    wrist_range = float(np.nanpercentile(wrist_y, 90) - np.nanpercentile(wrist_y, 10))
    wrist_near_shoulder = float(np.mean(wrist_y < shoulder_y + 0.20))
    elbow_left = _joint_angle_2d(coords_window, "LShoulder", "LElbow", "LWrist")
    elbow_right = _joint_angle_2d(coords_window, "RShoulder", "RElbow", "RWrist")
    elbows = np.concatenate([elbow_left, elbow_right])
    elbow_range = float(np.nanpercentile(elbows, 90) - np.nanpercentile(elbows, 10))
    if wrist_range >= 0.10 and wrist_near_shoulder >= 0.25 and elbow_range >= 10.0:
        return "스모데드리프트하이풀"
    return "데드리프트"


def choose_press_variant(coords_window: np.ndarray, lower_motion_score: float) -> str:
    if lower_motion_score >= 0.36:
        return "저크프레스"
    if lower_motion_score >= 0.20:
        return "푸쉬프레스"
    return "숄더프레스"


def keep_original_exercise(current: str, current_conf: float, press_score: float) -> bool:
    if is_press_family_label(current):
        return True
    if current == "스모데드리프트하이풀" and current_conf >= 0.45:
        return True
    if press_score >= 1.4:
        return True
    return False


def apply_seated_press_override(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
    motion_active: bool,
) -> dict[str, Any]:
    if not ENABLE_SEATED_PRESS_OVERRIDE:
        return prediction
    if not motion_active or is_inactive_phase_label(prediction.get("phase", "-")):
        return prediction

    current = str(prediction.get("exercise", "-"))
    current_conf = float(prediction.get("exercise_conf", 0.0) or 0.0)
    press_score, press_details = press_motion_score(coords_window, angles)
    squat_score, squat_details = squat_motion_score(coords_window, angles)
    hinge_score, _ = hinge_motion_score(coords_window, angles)
    lower_motion = lower_body_motion_score(coords_window)

    strong_upper_press = (
        press_score >= 2.05
        and press_details.get("wrist_above_shoulder", 0.0) >= 0.28
        and press_details.get("wrist_y_range", 0.0) >= 0.07
        and press_details.get("elbow_range", 0.0) >= 14.0
    )
    not_lower_body_lift = (
        lower_motion <= 0.22
        and hinge_score < 2.0
        and not (
            squat_score >= 3.0
            and squat_details.get("knee_min", 180.0) <= 145.0
            and squat_details.get("hip_y_range", 0.0) >= 0.12
        )
    )
    if not strong_upper_press or not not_lower_body_lift:
        return prediction
    if current in DEADLIFT_LABELS and current_conf >= 0.72:
        return prediction

    refined = dict(prediction)
    refined["exercise"] = "숄더프레스"
    refined["exercise_conf"] = max(current_conf, min(0.91, 0.58 + press_score * 0.10))
    refined["exercise_source"] = "webcam_seated_press_override"
    refined["press_score"] = press_score
    refined["press_features"] = press_details
    refined["lower_motion_score"] = lower_motion
    return refined


def apply_upper_press_override(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
    motion_active: bool,
) -> dict[str, Any]:
    if not motion_active or is_inactive_phase_label(prediction.get("phase", "-")):
        return prediction

    current = str(prediction.get("exercise", "-"))
    current_conf = float(prediction.get("exercise_conf", 0.0) or 0.0)
    press_score, press_details = press_motion_score(coords_window, angles)
    squat_score, squat_details = squat_motion_score(coords_window, angles)
    hinge_score, hinge_details = hinge_motion_score(coords_window, angles)
    lower_motion = lower_body_motion_score(coords_window)

    strong_press = (
        press_score >= 2.25
        and press_details.get("wrist_above_shoulder", 0.0) >= 0.30
        and press_details.get("wrist_y_range", 0.0) >= 0.075
        and press_details.get("elbow_range", 0.0) >= 15.0
    )
    looks_like_hinge = (
        hinge_score >= 1.75
        and hinge_details.get("torso_lean_median", 0.0) >= 0.16
        and hinge_details.get("wrist_low_ratio", 0.0) >= 0.28
    )
    looks_like_deep_squat = (
        squat_score >= 3.2
        and squat_details.get("knee_min", 180.0) <= 142.0
        and squat_details.get("hip_y_range", 0.0) >= 0.13
    )
    if not strong_press or looks_like_hinge or looks_like_deep_squat:
        return prediction
    if current in DEADLIFT_LABELS and current_conf >= 0.70:
        return prediction

    refined = dict(prediction)
    if lower_motion <= 0.30:
        label = "숄더프레스"
    elif lower_motion <= 0.55:
        label = "푸쉬프레스"
    else:
        label = "저크프레스"
    refined["exercise"] = label
    refined["exercise_conf"] = max(current_conf, min(0.92, 0.58 + press_score * 0.10))
    refined["exercise_source"] = "webcam_upper_press_override"
    refined["press_score"] = press_score
    refined["press_features"] = press_details
    refined["lower_motion_score"] = lower_motion
    return refined


def suppress_false_overhead_squat(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
) -> dict[str, Any]:
    current = str(prediction.get("exercise", "-"))
    if current != "오버헤드스쿼트":
        return prediction

    l_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("LWrist"), :2]
    r_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("RWrist"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    wrist_y = (l_wrist[:, 1] + r_wrist[:, 1]) / 2.0
    shoulder_y = (l_shoulder[:, 1] + r_shoulder[:, 1]) / 2.0
    wrist_rel = wrist_y - shoulder_y
    overhead_ratio = float(np.mean(wrist_rel < -0.14))
    overhead_median = float(np.nanmedian(wrist_rel))
    true_overhead = overhead_ratio >= 0.82 and overhead_median < -0.18
    if true_overhead:
        return prediction

    squat_score, _ = squat_motion_score(coords_window, angles)
    hinge_score, hinge_details = hinge_motion_score(coords_window, angles)
    press_score, _ = press_motion_score(coords_window, angles)
    refined = dict(prediction)
    if (
        hinge_score >= 1.55
        and (
            hinge_details.get("torso_lean_median", 0.0) >= 0.14
            or hinge_details.get("torso_vertical_min", 1.0) <= 0.86
            or hinge_details.get("torso_collapse_ratio", 0.0) >= 0.22
        )
    ):
        refined["exercise"] = choose_deadlift_variant(coords_window, angles)
        refined["exercise_source"] = "overhead_squat_suppressed_to_deadlift"
    elif press_score >= 2.0:
        refined["exercise"] = "숄더프레스"
        refined["exercise_source"] = "overhead_squat_suppressed_to_press"
    elif squat_score >= 2.6:
        refined["exercise"] = "에어스쿼트"
        refined["exercise_source"] = "overhead_squat_suppressed_to_air_squat"
    else:
        refined["exercise"] = "에어스쿼트"
        refined["exercise_source"] = "overhead_squat_suppressed"
    refined["exercise_conf"] = min(float(refined.get("exercise_conf", 0.0) or 0.0), 0.82)
    refined["overhead_ratio"] = overhead_ratio
    refined["overhead_median"] = overhead_median
    return refined


def apply_webcam_exercise_override(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
    motion_active: bool,
) -> dict[str, Any]:
    if not ENABLE_LOWER_BODY_EXERCISE_OVERRIDE and not ENABLE_PRESS_EXERCISE_OVERRIDE:
        return prediction
    if not motion_active or is_inactive_phase_label(prediction.get("phase", "-")):
        return prediction

    current = str(prediction.get("exercise", "-"))
    current_conf = float(prediction.get("exercise_conf", 0.0) or 0.0)
    score, details = squat_motion_score(coords_window, angles)
    hinge_score, hinge_details = hinge_motion_score(coords_window, angles)
    press_score, press_details = press_motion_score(coords_window, angles)

    strong_press_motion = (
        press_score >= PRESS_OVERRIDE_THRESHOLD
        and press_details.get("wrist_above_shoulder", 0.0) >= 0.45
        and press_details.get("wrist_high_reached", 0.0) <= -0.08
        and press_details.get("elbow_range", 0.0) >= 20.0
    )
    if ENABLE_PRESS_EXERCISE_OVERRIDE and strong_press_motion and not is_press_family_label(current) and current_conf < 0.58:
        prediction = dict(prediction)
        lower_motion_score = lower_body_motion_score(coords_window)
        prediction["exercise"] = choose_press_variant(coords_window, lower_motion_score)
        prediction["exercise_conf"] = max(current_conf, min(0.93, 0.60 + press_score * 0.10))
        prediction["exercise_source"] = "webcam_press_override"
        prediction["press_score"] = press_score
        prediction["press_features"] = press_details
        return prediction

    if not ENABLE_LOWER_BODY_EXERCISE_OVERRIDE:
        return prediction

    hinge_torso_signal = (
        hinge_details.get("torso_lean_median", 0.0) >= 0.12
        or hinge_details.get("torso_lean_peak", 0.0) >= 0.24
        or hinge_details.get("torso_vertical_min", 1.0) <= 0.86
        or hinge_details.get("torso_collapse_ratio", 0.0) >= 0.22
    )
    strong_hinge = (
        hinge_score >= 1.65
        and hinge_torso_signal
        and (
            hinge_details.get("wrist_low_ratio", 0.0) >= 0.22
            or hinge_details.get("wrist_to_hip_y_max", 0.0) >= 0.05
            or hinge_details.get("torso_vertical_min", 1.0) <= 0.82
        )
        and hinge_details.get("wrist_y_range", 0.0) >= 0.06
        and details.get("knee_min", 180.0) >= 70.0
        and score < 4.8
        and press_details.get("wrist_above_shoulder", 0.0) < 0.30
    )
    if strong_hinge and (
        current_conf < 0.88
        or current in (SQUAT_LABELS | {"메디신볼클린"})
        or (is_press_family_label(current) and press_score < 1.2)
    ):
        prediction = dict(prediction)
        prediction["exercise"] = choose_deadlift_variant(coords_window, angles)
        prediction["exercise_conf"] = max(current_conf, min(0.93, 0.60 + hinge_score * 0.09))
        prediction["exercise_source"] = "webcam_deadlift_override"
        prediction["hinge_score"] = hinge_score
        prediction["hinge_features"] = hinge_details
        prediction["press_score"] = press_score
        prediction["press_features"] = press_details
        return prediction

    strong_squat = (
        score >= 3.0
        and details.get("knee_min", 180.0) <= 145.0
        and details.get("hip_y_range", 0.0) >= 0.12
        and press_score < PRESS_ACTIVE_THRESHOLD
        and hinge_details.get("torso_lean_median", 0.0) < 0.18
        and hinge_details.get("torso_lean_peak", 0.0) < 0.32
        and hinge_details.get("torso_vertical_min", 1.0) > 0.78
        and hinge_details.get("torso_collapse_ratio", 0.0) < 0.34
        and hinge_details.get("wrist_very_low_ratio", 0.0) < 0.45
        and hinge_details.get("wrist_to_hip_y_max", 0.0) < 0.16
    )
    if strong_squat and (
        current_conf < 0.86
        or current in (DEADLIFT_LABELS | {"메디신볼클린"})
        or (is_press_family_label(current) and press_score < 1.2)
    ):
        prediction = dict(prediction)
        prediction["exercise"] = choose_squat_variant(coords_window, current)
        prediction["exercise_conf"] = max(current_conf, min(0.94, 0.62 + score * 0.08))
        prediction["exercise_source"] = "webcam_squat_override"
        prediction["squat_score"] = score
        prediction["squat_features"] = details
        prediction["press_score"] = press_score
        prediction["press_features"] = press_details
        return prediction

    return prediction


def top_non_normal_error(prediction: dict[str, Any], allowed: set[str] | None = None) -> tuple[str, float] | None:
    probs = prediction.get("error_probs")
    classes = prediction.get("error_classes")
    if not isinstance(probs, list) or not isinstance(classes, list):
        return None
    candidates = [
        (str(label), float(prob))
        for label, prob in zip(classes, probs)
        if str(label) not in NORMAL_ERROR_LABELS
        and (allowed is None or str(label) in allowed)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[1])


def geometry_error_candidate(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
) -> tuple[str, float] | None:
    exercise = str(prediction.get("exercise", "-"))
    squat_score, squat_details = squat_motion_score(coords_window, angles)
    hinge_score, hinge_details = hinge_motion_score(coords_window, angles)
    press_score, press_details = press_motion_score(coords_window, angles)

    torso_folded = (
        hinge_details.get("torso_vertical_min", 1.0) <= 0.78
        or hinge_details.get("torso_collapse_ratio", 0.0) >= 0.36
        or hinge_details.get("torso_lean_peak", 0.0) >= 0.34
    )
    knees_deep = squat_details.get("knee_min", 180.0) <= 82.0
    wrists_low = (
        hinge_details.get("wrist_low_ratio", 0.0) >= 0.34
        or hinge_details.get("wrist_to_hip_y_max", 0.0) >= 0.12
    )

    if exercise in DEADLIFT_LABELS:
        if knees_deep and hinge_details.get("torso_vertical_min", 1.0) <= 0.70:
            return "고관절이동오류", 0.66
        if (
            hinge_details.get("torso_vertical_min", 1.0) <= 0.58
            and hinge_details.get("torso_collapse_ratio", 0.0) >= 0.52
            and wrists_low
        ):
            return "가슴및고관절오류", 0.64
        return None

    if hinge_score >= 1.8 and torso_folded and wrists_low:
        if knees_deep:
            return "고관절오류", 0.68
        return "가슴및고관절오류", 0.66

    if exercise in SQUAT_LABELS:
        if torso_folded and press_details.get("wrist_above_shoulder", 0.0) < 0.55:
            return "가슴기울임오류", 0.66
        if squat_score >= 3.2 and squat_details.get("knee_min", 180.0) <= 58.0:
            return "엉덩이하방오류", 0.62

    if is_press_family_label(exercise) or press_score >= 2.0:
        if press_details.get("wrist_above_shoulder", 0.0) < 0.35:
            return "팔동작오류", 0.64
        if press_details.get("elbow_range", 0.0) < 10.0 and press_details.get("wrist_y_range", 0.0) >= 0.06:
            return "팔꿈치비활성화오류", 0.62

    return None


def guard_normal_error_prediction(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
) -> dict[str, Any]:
    if is_inactive_phase_label(prediction.get("phase", "-")) or prediction.get("motion_active") is False:
        return prediction
    if str(prediction.get("error", "-")) != "정상":
        return prediction

    current_conf = float(prediction.get("error_conf", 0.0) or 0.0)
    geometry = geometry_error_candidate(prediction, coords_window, angles)
    allowed = allowed_error_labels_for_exercise(prediction.get("exercise", "-"))
    top_model_error = top_non_normal_error(prediction, allowed)

    chosen: tuple[str, float, str] | None = None
    if geometry is not None:
        label, conf = geometry
        chosen = (label, conf, "geometry_error_guard")
    elif top_model_error is not None and current_conf < NORMAL_ERROR_MIN_CONFIDENCE:
        label, conf = top_model_error
        if conf >= 0.14:
            chosen = (label, max(conf, 1.0 - current_conf), "uncertain_normal_guard")

    if chosen is None:
        return prediction

    label, conf, source = chosen
    refined = dict(prediction)
    refined["error"] = label
    refined["error_conf"] = min(0.82, max(float(refined.get("error_conf", 0.0) or 0.0), conf))
    refined["error_source"] = source
    refined["normal_guard_previous_conf"] = current_conf
    return refined


def filter_impossible_error_for_exercise(prediction: dict[str, Any]) -> dict[str, Any]:
    error = str(prediction.get("error", "-"))
    if is_error_allowed_for_exercise(prediction, error):
        return prediction

    allowed = allowed_error_labels_for_exercise(prediction.get("exercise", "-"))
    replacement = top_non_normal_error(prediction, allowed)
    refined = dict(prediction)
    if replacement is not None:
        label, confidence = replacement
        if confidence >= 0.18:
            refined["error"] = label
            refined["error_conf"] = min(0.80, max(float(refined.get("error_conf", 0.0) or 0.0), confidence))
            refined["error_source"] = "exercise_allowed_error_filter"
            refined["filtered_error"] = error
            return refined

    refined["error"] = "정상"
    refined["error_conf"] = max(0.58, 1.0 - float(refined.get("error_conf", 0.0) or 0.0))
    refined["error_source"] = "exercise_impossible_error_filter"
    refined["filtered_error"] = error
    return refined


def multi_error_feedback(
    norm_coords: np.ndarray,
    angle_features: np.ndarray,
    prediction: dict[str, Any],
    max_messages: int = 5,
) -> list[str]:
    if is_inactive_phase_label(prediction.get("phase", "-")):
        return ["준비/복귀 구간은 오류 판정을 보류함", "수행 구간에서 자세 오류를 판단함"]
    if prediction.get("motion_active") is False:
        return ["운동 시작 전 대기 중", "동작을 시작하면 운동 종류와 오류를 판단함"]

    messages: list[str] = []
    for message in candidate_error_messages(prediction, max_errors=3):
        if message not in messages:
            messages.append(message)
    for message in detailed_coach_feedback(
        norm_coords,
        angle_features,
        AIHUB_JOINT_NAMES,
        prediction,
        max_messages=max_messages,
    ):
        if message not in messages:
            messages.append(message)
    return messages[:max_messages]


def build_tts_payload(
    prediction: dict[str, Any],
    feedback: list[str],
    geometry: dict[str, Any] | None = None,
) -> dict[str, str]:
    text = build_tts_message(prediction, feedback, None)
    if geometry and text and prediction.get("error") in NORMAL_ERROR_LABELS:
        view_label = str(geometry.get("camera_view_label", "") or "")
        if view_label and view_label not in text:
            text = f"{view_label} 시점 기준입니다. {text}"
    key = f"{prediction.get('exercise', '')}|{prediction.get('error', '')}|{feedback[0] if feedback else ''}"
    return {"text": text, "key": key}


class LivePressSpecialist:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
        class_names = [str(value) for value in checkpoint.get("class_names", PRESS_CLASSES)]
        input_dim = int(checkpoint["input_dim"])
        hidden_dim = int(checkpoint.get("hidden_dim", 96))
        self.model = PressSpecialistHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=len(class_names),
            dropout=0.0,
        ).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.class_names = class_names
        self.feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.maximum(np.asarray(checkpoint["feature_std"], dtype=np.float32), 1e-6)
        self.feature_version = str(checkpoint.get("feature_version", PRESS_FEATURE_VERSION))
        self.checkpoint_path = checkpoint_path
        self.device = device

    def refine(
        self,
        prediction: dict[str, Any],
        norm_coords: np.ndarray,
        angle_features: np.ndarray,
        press_score: float,
    ) -> dict[str, Any]:
        current = str(prediction.get("exercise", ""))
        press_like = current in self.class_names or is_press_family_label(current)
        strong_press_signal = press_score >= 2.45
        if not press_like and not strong_press_signal:
            return prediction

        feature = extract_press_features(norm_coords, angle_features, AIHUB_JOINT_NAMES)
        feature = ((feature[None, :] - self.feature_mean) / self.feature_std).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feature).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(probs.argmax())
        label = self.class_names[pred_idx]
        conf = float(probs[pred_idx])

        if not press_like and conf < 0.74:
            return prediction
        if conf < PRESS_SPECIALIST_MIN_CONF:
            return prediction

        refined = dict(prediction)
        refined["exercise"] = label
        refined["exercise_conf"] = max(float(refined.get("exercise_conf", 0.0) or 0.0), conf)
        refined["exercise_source"] = "press_specialist"
        refined["press_specialist_conf"] = conf
        refined["press_specialist_probs"] = {
            class_name: float(probs[idx]) for idx, class_name in enumerate(self.class_names)
        }
        return refined


def load_live_press_specialist(checkpoint_path: Path, device: torch.device) -> LivePressSpecialist | None:
    if not checkpoint_path.exists():
        return None
    return LivePressSpecialist(checkpoint_path, device)


class LivePushJerkSpecialist:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
        class_names = [str(value) for value in checkpoint.get("class_names", PUSH_JERK_CLASSES)]
        input_dim = int(checkpoint["input_dim"])
        hidden_dim = int(checkpoint.get("hidden_dim", 80))
        self.model = PressSpecialistHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=len(class_names),
            dropout=0.0,
        ).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.class_names = class_names
        self.feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.maximum(np.asarray(checkpoint["feature_std"], dtype=np.float32), 1e-6)
        self.feature_version = str(checkpoint.get("feature_version", PUSH_JERK_FEATURE_VERSION))
        self.checkpoint_path = checkpoint_path
        self.device = device

    def refine(
        self,
        prediction: dict[str, Any],
        norm_coords: np.ndarray,
        angle_features: np.ndarray,
        press_score: float,
    ) -> dict[str, Any]:
        current = str(prediction.get("exercise", ""))
        press_probs = prediction.get("press_specialist_probs", {})
        if not isinstance(press_probs, dict):
            press_probs = {}
        shoulder_prob = float(press_probs.get("숄더프레스", 0.0) or 0.0)
        push_prob = float(press_probs.get("푸쉬프레스", 0.0) or 0.0)
        jerk_prob = float(press_probs.get("저크프레스", 0.0) or 0.0)
        pair_prob = push_prob + jerk_prob

        pair_candidate = is_push_jerk_label(current)
        pair_candidate = pair_candidate or (
            is_press_family_label(current)
            and shoulder_prob < 0.45
            and pair_prob >= 0.70
            and press_score >= 1.6
        )
        pair_candidate = pair_candidate or (press_score >= 2.85 and pair_prob >= 0.65)
        if not pair_candidate:
            return prediction

        feature = extract_push_jerk_features(norm_coords, angle_features, AIHUB_JOINT_NAMES)
        feature = ((feature[None, :] - self.feature_mean) / self.feature_std).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feature).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(probs.argmax())
        label = self.class_names[pred_idx]
        conf = float(probs[pred_idx])

        if not is_push_jerk_label(current) and conf < 0.78:
            return prediction
        if conf < PUSH_JERK_SPECIALIST_MIN_CONF:
            return prediction

        refined = dict(prediction)
        refined["exercise"] = label
        refined["exercise_conf"] = max(float(refined.get("exercise_conf", 0.0) or 0.0), conf)
        refined["exercise_source"] = "push_jerk_specialist"
        refined["push_jerk_specialist_conf"] = conf
        refined["push_jerk_specialist_probs"] = {
            class_name: float(probs[idx]) for idx, class_name in enumerate(self.class_names)
        }
        return refined


def load_live_push_jerk_specialist(checkpoint_path: Path, device: torch.device) -> LivePushJerkSpecialist | None:
    if not checkpoint_path.exists():
        return None
    return LivePushJerkSpecialist(checkpoint_path, device)


class LiveSampleExerciseHead:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
        input_dim = int(checkpoint["input_dim"])
        hidden_dim = int(checkpoint.get("hidden_dim", 128))
        class_names = [str(value) for value in checkpoint["class_names"]]
        self.model = SampleExerciseHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=len(class_names),
            dropout=0.0,
        ).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.class_names = class_names
        self.feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.maximum(np.asarray(checkpoint["feature_std"], dtype=np.float32), 1e-6)
        self.phase_execution_index = int(checkpoint.get("phase_execution_index", 1))
        self.checkpoint_path = checkpoint_path
        self.device = device

    def refine(self, prediction: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        if prediction.get("motion_active") is False or is_inactive_phase_label(prediction.get("phase", "-")):
            return prediction
        feature = build_live_sample_exercise_feature(history, self.phase_execution_index)
        if feature is None:
            return prediction
        feature = ((feature[None, :] - self.feature_mean) / self.feature_std).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feature).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(probs.argmax())
        label = self.class_names[pred_idx]
        conf = float(probs[pred_idx])
        current_conf = float(prediction.get("exercise_conf", 0.0) or 0.0)
        if conf < 0.52 and current_conf >= 0.60:
            return prediction

        refined = dict(prediction)
        refined["exercise"] = label
        refined["exercise_conf"] = max(current_conf, conf)
        refined["exercise_source"] = "sample_exercise_head"
        refined["sample_exercise_head_conf"] = conf
        refined["sample_exercise_head_probs"] = {
            class_name: float(probs[idx]) for idx, class_name in enumerate(self.class_names)
        }
        return refined


def load_live_sample_exercise_head(checkpoint_path: Path, device: torch.device) -> LiveSampleExerciseHead | None:
    if not checkpoint_path.exists():
        return None
    return LiveSampleExerciseHead(checkpoint_path, device)


class LivePushJerkSampleHead:
    def __init__(self, checkpoint_path: Path, device: torch.device) -> None:
        checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
        input_dim = int(checkpoint["input_dim"])
        hidden_dim = int(checkpoint.get("hidden_dim", 64))
        class_names = [str(value) for value in checkpoint["class_names"]]
        self.model = SampleExerciseHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=len(class_names),
            dropout=0.0,
        ).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.class_names = class_names
        self.feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.maximum(np.asarray(checkpoint["feature_std"], dtype=np.float32), 1e-6)
        self.phase_execution_index = int(checkpoint.get("phase_execution_index", 1))
        self.checkpoint_path = checkpoint_path
        self.device = device

    def refine(self, prediction: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        if prediction.get("motion_active") is False or is_inactive_phase_label(prediction.get("phase", "-")):
            return prediction

        current = str(prediction.get("exercise", ""))
        sample_probs = prediction.get("sample_exercise_head_probs", {})
        press_probs = prediction.get("press_specialist_probs", {})
        if not isinstance(sample_probs, dict):
            sample_probs = {}
        if not isinstance(press_probs, dict):
            press_probs = {}

        sample_pair_prob = sum(float(sample_probs.get(name, 0.0) or 0.0) for name in self.class_names)
        press_pair_prob = sum(float(press_probs.get(name, 0.0) or 0.0) for name in self.class_names)
        pair_candidate = is_push_jerk_label(current) or sample_pair_prob >= 0.70 or press_pair_prob >= 0.70
        if not pair_candidate:
            return prediction

        feature = build_live_sample_exercise_feature(history, self.phase_execution_index)
        if feature is None:
            return prediction
        feature = ((feature[None, :] - self.feature_mean) / self.feature_std).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feature).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        pred_idx = int(probs.argmax())
        label = self.class_names[pred_idx]
        conf = float(probs[pred_idx])
        current_conf = float(prediction.get("exercise_conf", 0.0) or 0.0)
        sample_pair_label = ""
        if sample_probs:
            sample_pair_label = max(self.class_names, key=lambda name: float(sample_probs.get(name, 0.0) or 0.0))
        min_conf = PUSH_JERK_SAMPLE_MIN_CONF if is_push_jerk_label(current) else 0.78
        if sample_pair_label and sample_pair_label == label:
            min_conf = min(min_conf, 0.70)
        if is_push_jerk_label(current) and current != label and conf < 0.74:
            return prediction
        if sample_pair_label and sample_pair_label != label and conf < 0.72:
            return prediction
        if conf < min_conf:
            return prediction

        refined = dict(prediction)
        refined["exercise"] = label
        refined["exercise_conf"] = max(current_conf, conf)
        refined["exercise_source"] = "push_jerk_sample_head"
        refined["push_jerk_sample_head_conf"] = conf
        refined["push_jerk_sample_head_probs"] = {
            class_name: float(probs[idx]) for idx, class_name in enumerate(self.class_names)
        }
        return refined


def load_live_push_jerk_sample_head(checkpoint_path: Path, device: torch.device) -> LivePushJerkSampleHead | None:
    if not checkpoint_path.exists():
        return None
    return LivePushJerkSampleHead(checkpoint_path, device)


class WebCoachState:
    def __init__(self) -> None:
        self.label_maps = load_label_maps()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.checkpoint_path, self.model_kind = load_model(
            select_web_checkpoint(),
            "auto",
            self.label_maps,
            self.device,
            ensemble_report_path=None,
            task_hybrid_report_path=None,
        )
        self.sample_error_head = load_live_sample_error_head(
            SAMPLE_ERROR_HEAD_PATH if SAMPLE_ERROR_HEAD_PATH.exists() else DEFAULT_SAMPLE_ERROR_HEAD_PATH,
            self.label_maps,
            self.device,
            disabled=False,
        )
        if self.sample_error_head is not None:
            self.model_kind = f"{self.model_kind}+sample_error_head"
        self.sample_exercise_head = (
            load_live_sample_exercise_head(SAMPLE_EXERCISE_HEAD_PATH, self.device)
            if ENABLE_SAMPLE_EXERCISE_HEAD
            else None
        )
        if self.sample_exercise_head is not None:
            self.model_kind = f"{self.model_kind}+sample_exercise_head"
        self.push_jerk_sample_head = (
            load_live_push_jerk_sample_head(PUSH_JERK_SAMPLE_HEAD_PATH, self.device)
            if ENABLE_PUSH_JERK_SAMPLE_HEAD
            else None
        )
        if self.push_jerk_sample_head is not None:
            self.model_kind = f"{self.model_kind}+push_jerk_sample_head"
        self.press_specialist = (
            load_live_press_specialist(PRESS_SPECIALIST_PATH, self.device)
            if ENABLE_PRESS_SPECIALIST
            else None
        )
        if self.press_specialist is not None:
            self.model_kind = f"{self.model_kind}+press_specialist"
        self.push_jerk_specialist = (
            load_live_push_jerk_specialist(PUSH_JERK_SPECIALIST_PATH, self.device)
            if ENABLE_PUSH_JERK_SPECIALIST
            else None
        )
        if self.push_jerk_specialist is not None:
            self.model_kind = f"{self.model_kind}+push_jerk_specialist"
        self.pose = create_pose_runtime(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.55,
        )
        self.buffer: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self.smoother = PredictionSmoother(maxlen=24)
        self.lock = threading.Lock()
        self.last_prediction: dict[str, Any] = {
            "exercise": "-",
            "exercise_conf": 0.0,
            "phase": "-",
            "phase_conf": 0.0,
            "error": "-",
            "error_conf": 0.0,
        }
        self.last_feedback = ["카메라를 시작하고 화면 중앙에 서기", "전신이 보이게 거리 조정", "천천히 반복 동작 수행"]
        self.last_geometry: dict[str, Any] = {}
        self.last_tts = {"text": "", "key": ""}
        self.last_pose: list[dict[str, float]] = []
        self.prev_coords: np.ndarray | None = None
        self.frame_count = 0
        self.last_inference_frame = -PREDICT_EVERY_N_FRAMES
        self.inference_running = False
        self.motion_scores: deque[float] = deque(maxlen=10)
        self.press_scores: deque[float] = deque(maxlen=10)
        self.motion_active = False

    @property
    def model_label(self) -> str:
        checkpoint = str(self.checkpoint_path) if self.checkpoint_path else "rule"
        return f"Model: {self.model_kind or 'rule'} | {Path(checkpoint).name}"

    def reset(self) -> None:
        with self.lock:
            self.buffer.clear()
            self.smoother = PredictionSmoother(maxlen=24)
            self.last_prediction = {
                "exercise": "-",
                "exercise_conf": 0.0,
                "phase": "-",
                "phase_conf": 0.0,
                "error": "-",
                "error_conf": 0.0,
            }
            self.last_feedback = ["초기화 완료", "전신이 보이게 위치 조정", "64프레임 수집 후 분석"]
            self.last_geometry = {}
            self.last_tts = {"text": "", "key": ""}
            self.last_pose = []
            self.prev_coords = None
            self.frame_count = 0
            self.last_inference_frame = -PREDICT_EVERY_N_FRAMES
            self.inference_running = False
            self.motion_scores.clear()
            self.press_scores.clear()
            self.motion_active = False

    def clear_exercise_cycle(self, clear_buffer: bool = True) -> None:
        if clear_buffer:
            self.buffer.clear()
            self.prev_coords = None
        self.smoother = PredictionSmoother(maxlen=24)
        self.last_inference_frame = self.frame_count
        self.inference_running = False
        self.motion_scores.clear()
        self.press_scores.clear()

    @staticmethod
    def decode_image(data_url: str) -> np.ndarray:
        payload = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(payload)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Cannot decode frame.")
        return frame

    def process(self, data_url: str) -> dict[str, Any]:
        frame = self.decode_image(data_url)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self.lock:
            results = self.pose.process(rgb)
            if not results.pose_landmarks:
                self.last_pose = []
                self.prev_coords = None
                return self.response("사람 인식 대기")
            self.last_pose = smooth_pose_payload(self.last_pose, pose_landmark_payload(results.pose_landmarks))

            coords, visibility = mediapipe_to_aihub_coords(results, use_world_landmarks=False)
            upper_visibility = upper_body_visibility(results.pose_landmarks)
            if visibility < MIN_VISIBILITY and upper_visibility < UPPER_BODY_MIN_VISIBILITY:
                return self.response("전신 또는 상체 인식 부족")
            coords = smooth_coords(self.prev_coords, coords)
            self.prev_coords = coords.copy()

            self.buffer.append(coords)
            self.frame_count += 1
            if len(self.buffer) < WINDOW_SIZE:
                return self.response(f"프레임 수집 {len(self.buffer)}/{WINDOW_SIZE}")

            coords_window = np.stack(list(self.buffer), axis=0).copy()
            motion_score = motion_execution_score(coords_window)
            press_score, _ = press_motion_score(coords_window, np.zeros((coords_window.shape[0], ANGLE_DIM), dtype=np.float32))
            self.motion_scores.append(motion_score)
            self.press_scores.append(press_score)
            active_votes = sum(score >= MOTION_EXECUTION_THRESHOLD for score in self.motion_scores)
            press_active_votes = sum(score >= PRESS_ACTIVE_THRESHOLD for score in self.press_scores)
            idle_votes = sum(
                motion <= MOTION_IDLE_THRESHOLD and press <= PRESS_IDLE_THRESHOLD
                for motion, press in zip(self.motion_scores, self.press_scores)
            )
            was_motion_active = self.motion_active
            if active_votes >= MOTION_ACTIVE_VOTES:
                self.motion_active = True
            elif press_active_votes >= MOTION_ACTIVE_VOTES:
                self.motion_active = True
            elif idle_votes >= MOTION_IDLE_VOTES:
                if was_motion_active:
                    self.clear_exercise_cycle(clear_buffer=True)
                self.motion_active = False

            if not self.motion_active:
                self.last_prediction = {
                    "exercise": "",
                    "exercise_conf": 0.0,
                    "phase": "준비",
                    "phase_conf": 1.0,
                    "error": "",
                    "error_conf": 0.0,
                    "motion_active": False,
                    "motion_score": motion_score,
                    "press_score": press_score,
                }
                self.last_feedback = ["운동 시작 전 대기 중", "정자세로 서 있으면 오류 판정을 보류함", "동작을 시작하면 분석을 시작함"]
                return self.response("대기 중")

            should_predict = (
                not self.inference_running
                and (
                    self.frame_count - self.last_inference_frame >= PREDICT_EVERY_N_FRAMES
                    or str(self.last_prediction.get("phase", "-")) == "-"
                )
            )
            if should_predict:
                self.inference_running = True
                self.last_inference_frame = self.frame_count
                threading.Thread(target=self._run_inference, args=(coords_window, self.motion_active), daemon=True).start()

            return self.response("자세 추적 중" if self.inference_running else "실시간 코칭 중")

    def _run_inference(self, coords_window: np.ndarray, motion_active: bool) -> None:
        try:
            x, angles, norm_coords, angle_features = prepare_window(coords_window, WINDOW_SIZE, ANGLE_DIM)
            raw_prediction = predict(self.model, x, angles, self.label_maps, self.device)
            raw_prediction = apply_motion_phase_override(raw_prediction, coords_window, self.label_maps, motion_active)
            with self.lock:
                prediction = self.smoother.update(raw_prediction)
                prediction = apply_motion_phase_override(prediction, coords_window, self.label_maps, self.motion_active)
                prediction = apply_seated_press_override(prediction, coords_window, angle_features, self.motion_active)
                prediction = apply_upper_press_override(prediction, coords_window, angle_features, self.motion_active)
                prediction = apply_webcam_exercise_override(prediction, coords_window, angle_features, self.motion_active)
                prediction = suppress_false_overhead_squat(prediction, coords_window, angle_features)
                prediction["motion_active"] = bool(self.motion_active)
                prediction["motion_score"] = motion_execution_score(coords_window)
                prediction["press_score"] = press_motion_score(coords_window, angle_features)[0]
                if self.sample_exercise_head is not None and self.motion_active:
                    prediction = self.sample_exercise_head.refine(prediction, list(self.smoother.history))
                    prediction = apply_seated_press_override(
                        prediction,
                        coords_window,
                        angle_features,
                        self.motion_active,
                    )
                    prediction = apply_upper_press_override(
                        prediction,
                        coords_window,
                        angle_features,
                        self.motion_active,
                    )
                    prediction = apply_webcam_exercise_override(
                        prediction,
                        coords_window,
                        angle_features,
                        self.motion_active,
                    )
                    prediction = suppress_false_overhead_squat(prediction, coords_window, angle_features)
                if self.press_specialist is not None and self.motion_active:
                    prediction = self.press_specialist.refine(
                        prediction,
                        norm_coords,
                        angle_features,
                        float(prediction.get("press_score", 0.0) or 0.0),
                    )
                if self.push_jerk_sample_head is not None and self.motion_active:
                    prediction = self.push_jerk_sample_head.refine(prediction, list(self.smoother.history))
                if self.push_jerk_specialist is not None and self.motion_active:
                    prediction = self.push_jerk_specialist.refine(
                        prediction,
                        norm_coords,
                        angle_features,
                        float(prediction.get("press_score", 0.0) or 0.0),
                    )
                if self.sample_error_head is not None and not is_inactive_phase_label(prediction.get("phase", "-")):
                    prediction = self.sample_error_head.refine(prediction, list(self.smoother.history))
                    prediction["motion_active"] = bool(self.motion_active)
                    prediction["press_score"] = press_motion_score(coords_window, angle_features)[0]
                foot_jitter, foot_metrics = foot_jitter_score(coords_window)
                prediction["foot_jitter_score"] = foot_jitter
                prediction["foot_stability"] = foot_metrics
                prediction["suppress_heel_error"] = bool(foot_jitter >= FOOT_JITTER_THRESHOLD)
                prediction = suppress_unstable_heel_error(prediction)
                prediction = guard_normal_error_prediction(prediction, coords_window, angle_features)
                prediction = filter_impossible_error_for_exercise(prediction)
                feedback = multi_error_feedback(norm_coords, angle_features, prediction)
                self.last_prediction = prediction
                self.last_feedback = feedback
        except Exception as exc:
            with self.lock:
                self.last_feedback = [f"모델 추론 오류: {exc}", "웹캠은 계속 추적 중"]
        finally:
            with self.lock:
                self.inference_running = False

    def response(self, status: str) -> dict[str, Any]:
        return {
            "status": status,
            "prediction": self.last_prediction,
            "feedback": self.last_feedback,
            "pose": self.last_pose,
            "motion_active": self.motion_active,
            "motion_score": self.motion_scores[-1] if self.motion_scores else 0.0,
            "press_score": self.press_scores[-1] if self.press_scores else 0.0,
            "model": self.model_label,
            "frames": len(self.buffer),
            "timestamp": time.time(),
        }


app = Flask(__name__)
STATE: WebCoachState | None = None


def get_state() -> WebCoachState:
    global STATE
    if STATE is None:
        STATE = WebCoachState()
    return STATE


@app.get("/")
def index() -> str:
    return INDEX_HTML


@app.get("/api/health")
def health():
    try:
        state = get_state()
        return jsonify(state.response("준비 완료"))
    except Exception as exc:
        return jsonify(
            {
                "status": "서버 초기화 오류",
                "error": str(exc),
                "prediction": {
                    "exercise": "-",
                    "exercise_conf": 0.0,
                    "phase": "-",
                    "phase_conf": 0.0,
                    "error": "-",
                    "error_conf": 0.0,
                },
                "feedback": [str(exc), "PowerShell 오류 로그 확인", "패키지와 모델 파일 확인"],
                "model": "Model loading failed",
            }
        ), 500


@app.post("/api/reset")
def reset():
    try:
        state = get_state()
        state.reset()
        return jsonify(state.response("초기화 완료"))
    except Exception as exc:
        return jsonify({"status": "초기화 오류", "error": str(exc), "feedback": [str(exc)]}), 500


@app.post("/api/predict")
def api_predict():
    try:
        state = get_state()
        payload = request.get_json(force=True)
        image = str(payload.get("image", ""))
        if not image:
            return jsonify({"status": "이미지 없음", "feedback": ["카메라 프레임을 확인하기"]}), 400
        return jsonify(state.process(image))
    except Exception as exc:
        return jsonify({"status": "오류", "error": str(exc), "feedback": [str(exc)]}), 500


def local_ipv4_addresses() -> list[str]:
    addresses: list[str] = []
    try:
        hostname = socket.gethostname()
        for item in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = item[4][0]
            if ip.startswith("127.") or ip.startswith("169.254."):
                continue
            if ip not in addresses:
                addresses.append(ip)
    except OSError:
        pass
    return addresses


def main() -> None:
    host = os.environ.get("WEB_COACH_HOST", "127.0.0.1")
    port = int(os.environ.get("WEB_COACH_PORT", "7860"))
    ssl_mode = os.environ.get("WEB_COACH_SSL", "").strip().lower()
    ssl_context = "adhoc" if ssl_mode in {"1", "true", "adhoc", "https"} else None
    scheme = "https" if ssl_context else "http"

    if host in {"0.0.0.0", "::"}:
        print(f"Open {scheme}://127.0.0.1:{port} on this computer")
        for ip in local_ipv4_addresses():
            print(f"Open {scheme}://{ip}:{port} from another computer on the same network")
    else:
        print(f"Open {scheme}://{host}:{port} in your browser")

    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False, ssl_context=ssl_context)


if __name__ == "__main__":
    main()
