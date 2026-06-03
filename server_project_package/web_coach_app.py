from __future__ import annotations

import base64
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request

from coach_feedback import ERROR_COACHING, detailed_coach_feedback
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
PRESS_ACTIVE_THRESHOLD = 1.55
PRESS_IDLE_THRESHOLD = 0.45
PRESS_SPECIALIST_MIN_CONF = 0.44
PUSH_JERK_SPECIALIST_MIN_CONF = 0.52
PUSH_JERK_SAMPLE_MIN_CONF = 0.58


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
      grid-template-columns: minmax(520px, 1.35fr) minmax(360px, 0.65fr);
      gap: 18px;
      padding: 20px;
    }
    .stage, .side {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 14px 34px rgba(23, 32, 51, 0.08);
    }
    .stage {
      position: relative;
      overflow: hidden;
      min-height: 620px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #0f1724;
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
      left: 18px;
      top: 18px;
      right: 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      z-index: 2;
    }
    .brand {
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(255,255,255,0.92);
      font-weight: 800;
      font-size: 18px;
    }
    .status {
      padding: 9px 12px;
      border-radius: 999px;
      background: rgba(15, 23, 36, 0.72);
      color: white;
      font-size: 13px;
      font-weight: 700;
    }
    .controls {
      position: absolute;
      left: 18px;
      bottom: 18px;
      display: flex;
      gap: 10px;
      z-index: 2;
    }
    button {
      border: 0;
      border-radius: 8px;
      padding: 12px 16px;
      font-weight: 800;
      cursor: pointer;
      color: white;
      background: var(--blue);
    }
    button.secondary { background: #4c596e; }
    .side {
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-height: 620px;
    }
    h1 {
      margin: 0 0 2px 0;
      font-size: 24px;
      letter-spacing: 0;
    }
    .sub {
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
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
      font-size: 13px;
      color: var(--muted);
      font-weight: 800;
    }
    .metric-value {
      font-size: 20px;
      font-weight: 900;
      line-height: 1.25;
    }
    .conf {
      font-size: 12px;
      color: var(--muted);
      font-weight: 800;
      white-space: nowrap;
    }
    .bar {
      height: 8px;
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
      border-radius: 8px;
      padding: 14px;
      background: #fff;
      flex: 1;
    }
    .feedback h2 {
      margin: 0 0 10px 0;
      font-size: 16px;
    }
    .feedback-line {
      padding: 10px 0;
      border-top: 1px solid #edf1f6;
      color: #273247;
      font-size: 15px;
      line-height: 1.45;
      font-weight: 700;
    }
    .feedback-line:first-of-type { border-top: 0; }
    .foot {
      font-size: 12px;
      color: var(--muted);
      line-height: 1.45;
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
        visible: (lm.v ?? 1) >= 0.08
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
    }

    async function sendFrame() {
      if (!running || busy || video.videoWidth === 0) return;
      busy = true;
      const scale = Math.min(1, 480 / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = canvas.toDataURL("image/jpeg", 0.52);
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
        video: {width: {ideal: 1280}, height: {ideal: 720}},
        audio: false
      });
      video.srcObject = stream;
      running = true;
      statusEl.textContent = "프레임 수집 중";
      if (timer) clearInterval(timer);
      timer = setInterval(sendFrame, 70);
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


def upper_body_visibility(landmark_list: Any) -> float:
    indexes = [0, 11, 12, 13, 14, 15, 16]
    values = [float(getattr(landmark_list.landmark[index], "visibility", 1.0)) for index in indexes]
    return float(np.mean(values))


def candidate_error_messages(prediction: dict[str, Any], max_errors: int = 3) -> list[str]:
    messages: list[str] = []
    seen: set[str] = set()

    primary_error = str(prediction.get("error", "-"))
    primary_conf = float(prediction.get("error_conf", 0.0) or 0.0)
    if primary_error not in NORMAL_ERROR_LABELS and primary_conf >= 0.18:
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
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    for label, prob in ranked:
        if len(messages) >= max_errors:
            break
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


def choose_squat_variant(coords_window: np.ndarray) -> str:
    l_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("LWrist"), :2]
    r_wrist = coords_window[:, AIHUB_JOINT_NAMES.index("RWrist"), :2]
    l_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("LShoulder"), :2]
    r_shoulder = coords_window[:, AIHUB_JOINT_NAMES.index("RShoulder"), :2]
    wrist_y = np.nanmedian((l_wrist[:, 1] + r_wrist[:, 1]) / 2.0)
    shoulder_y = np.nanmedian((l_shoulder[:, 1] + r_shoulder[:, 1]) / 2.0)
    if wrist_y < shoulder_y - 0.10:
        return "오버헤드스쿼트"
    if wrist_y < shoulder_y + 0.14:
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


def choose_press_variant(coords_window: np.ndarray, lower_motion_score: float) -> str:
    if lower_motion_score >= 0.36:
        return "저크프레스"
    if lower_motion_score >= 0.20:
        return "푸쉬프레스"
    return "숄더프레스"


def keep_original_exercise(current: str, current_conf: float, press_score: float) -> bool:
    if any(token in current for token in ["프레스", "저크"]):
        return True
    if current == "스모데드리프트하이풀" and current_conf >= 0.45:
        return True
    if press_score >= 1.4:
        return True
    return False


def apply_webcam_exercise_override(
    prediction: dict[str, Any],
    coords_window: np.ndarray,
    angles: np.ndarray,
    motion_active: bool,
) -> dict[str, Any]:
    if not motion_active or is_inactive_phase_label(prediction.get("phase", "-")):
        return prediction

    current = str(prediction.get("exercise", "-"))
    current_conf = float(prediction.get("exercise_conf", 0.0) or 0.0)
    score, details = squat_motion_score(coords_window, angles)
    press_score, press_details = press_motion_score(coords_window, angles)

    if press_score >= PRESS_ACTIVE_THRESHOLD and not any(token in current for token in ["프레스", "저크"]):
        prediction = dict(prediction)
        lower_motion_score = lower_body_motion_score(coords_window)
        prediction["exercise"] = choose_press_variant(coords_window, lower_motion_score)
        prediction["exercise_conf"] = max(current_conf, min(0.93, 0.60 + press_score * 0.10))
        prediction["exercise_source"] = "webcam_press_override"
        prediction["press_score"] = press_score
        prediction["press_features"] = press_details
        return prediction

    if keep_original_exercise(current, current_conf, press_score):
        return prediction

    looks_like_hinge = current == "데드리프트" or current == "메디신볼클린"
    strong_squat = (
        score >= 3.0
        and details.get("knee_min", 180.0) <= 145.0
        and details.get("hip_y_range", 0.0) >= 0.12
    )
    should_override_to_squat = strong_squat and looks_like_hinge
    if not should_override_to_squat:
        return prediction

    prediction = dict(prediction)
    prediction["exercise"] = choose_squat_variant(coords_window)
    prediction["exercise_conf"] = max(current_conf, min(0.94, 0.62 + score * 0.08))
    prediction["exercise_source"] = "webcam_squat_override"
    prediction["squat_score"] = score
    prediction["squat_features"] = details
    prediction["press_score"] = press_score
    prediction["press_features"] = press_details
    return prediction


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
        press_like = current in self.class_names or any(token in current for token in ["프레스", "저크"])
        if not press_like and press_score < 1.0:
            return prediction

        feature = extract_press_features(norm_coords, angle_features, AIHUB_JOINT_NAMES)
        feature = ((feature[None, :] - self.feature_mean) / self.feature_std).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feature).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(probs.argmax())
        label = self.class_names[pred_idx]
        conf = float(probs[pred_idx])

        if conf < PRESS_SPECIALIST_MIN_CONF and not press_like:
            return prediction
        if conf < 0.38 and current in self.class_names:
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

        pair_candidate = current in self.class_names
        pair_candidate = pair_candidate or (
            any(token in current for token in ["프레스", "저크"])
            and shoulder_prob < 0.70
            and press_score >= 1.0
        )
        pair_candidate = pair_candidate or (press_score >= 1.8 and pair_prob >= 0.45)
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

        if conf < PUSH_JERK_SPECIALIST_MIN_CONF and current not in self.class_names:
            return prediction
        if conf < 0.50 and current in self.class_names:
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
        pair_candidate = current in self.class_names or sample_pair_prob >= 0.25 or press_pair_prob >= 0.35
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
        min_conf = PUSH_JERK_SAMPLE_MIN_CONF if current in self.class_names else 0.66
        if sample_pair_label and sample_pair_label == label:
            min_conf = min(min_conf, 0.54)
        if current in self.class_names and current != label and conf < 0.68:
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
        import mediapipe as mp

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
            version = getattr(mp, "__version__", "unknown")
            raise RuntimeError(
                "MediaPipe Pose API not found. "
                f"Installed mediapipe={version}. "
                "Run fix_local_realtime_packages.ps1 to install mediapipe==0.10.21."
            )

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
        self.sample_exercise_head = load_live_sample_exercise_head(SAMPLE_EXERCISE_HEAD_PATH, self.device)
        if self.sample_exercise_head is not None:
            self.model_kind = f"{self.model_kind}+sample_exercise_head"
        self.push_jerk_sample_head = load_live_push_jerk_sample_head(PUSH_JERK_SAMPLE_HEAD_PATH, self.device)
        if self.push_jerk_sample_head is not None:
            self.model_kind = f"{self.model_kind}+push_jerk_sample_head"
        self.press_specialist = load_live_press_specialist(PRESS_SPECIALIST_PATH, self.device)
        if self.press_specialist is not None:
            self.model_kind = f"{self.model_kind}+press_specialist"
        self.push_jerk_specialist = load_live_push_jerk_specialist(PUSH_JERK_SPECIALIST_PATH, self.device)
        if self.push_jerk_specialist is not None:
            self.model_kind = f"{self.model_kind}+push_jerk_specialist"
        self.pose = mp.solutions.pose.Pose(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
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
        self.last_pose: list[dict[str, float]] = []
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
            self.last_pose = []
            self.frame_count = 0
            self.last_inference_frame = -PREDICT_EVERY_N_FRAMES
            self.inference_running = False
            self.motion_scores.clear()
            self.press_scores.clear()
            self.motion_active = False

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
                return self.response("사람 인식 대기")
            self.last_pose = pose_landmark_payload(results.pose_landmarks)

            coords, visibility = mediapipe_to_aihub_coords(results, use_world_landmarks=False)
            upper_visibility = upper_body_visibility(results.pose_landmarks)
            if visibility < MIN_VISIBILITY and upper_visibility < UPPER_BODY_MIN_VISIBILITY:
                return self.response("전신 또는 상체 인식 부족")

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
            if active_votes >= MOTION_ACTIVE_VOTES:
                self.motion_active = True
            elif press_active_votes >= MOTION_ACTIVE_VOTES:
                self.motion_active = True
            elif idle_votes >= MOTION_IDLE_VOTES:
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
            raw_prediction = apply_webcam_exercise_override(raw_prediction, coords_window, angle_features, motion_active)
            if self.press_specialist is not None and motion_active:
                raw_prediction = self.press_specialist.refine(
                    raw_prediction,
                    norm_coords,
                    angle_features,
                    float(raw_prediction.get("press_score", 0.0) or 0.0),
                )
            if self.push_jerk_specialist is not None and motion_active:
                raw_prediction = self.push_jerk_specialist.refine(
                    raw_prediction,
                    norm_coords,
                    angle_features,
                    float(raw_prediction.get("press_score", 0.0) or 0.0),
                )
            with self.lock:
                prediction = self.smoother.update(raw_prediction)
                prediction = apply_motion_phase_override(prediction, coords_window, self.label_maps, self.motion_active)
                prediction = apply_webcam_exercise_override(prediction, coords_window, angle_features, self.motion_active)
                prediction["motion_active"] = bool(self.motion_active)
                prediction["motion_score"] = motion_execution_score(coords_window)
                prediction["press_score"] = press_motion_score(coords_window, angle_features)[0]
                if self.sample_exercise_head is not None and self.motion_active:
                    prediction = self.sample_exercise_head.refine(prediction, list(self.smoother.history))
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
                    prediction = apply_webcam_exercise_override(prediction, coords_window, angle_features, self.motion_active)
                    if self.sample_exercise_head is not None and self.motion_active:
                        prediction = self.sample_exercise_head.refine(prediction, list(self.smoother.history))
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


def main() -> None:
    print("Open http://127.0.0.1:7860 in your browser")
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
