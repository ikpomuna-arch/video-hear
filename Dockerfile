# syntax=docker/dockerfile:1
# Video Hear — durable jobs, reconnectable REST/MCP polling, quota enforcement,
# and verified Stripe/Paystack subscription execution.
# One Dockerfile contains the complete application.

# Build-time-only conversion of the small CC-BY watermark detector to ONNX.
# PyTorch/Ultralytics are not copied into the production image.
FROM python:3.11-slim AS watermark-model-build
ENV DEBIAN_FRONTEND=noninteractive OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.5.1+cpu" "torchvision==0.20.1+cpu"
RUN pip install --no-cache-dir "numpy==1.26.4"
RUN pip install --no-cache-dir "ultralytics==8.3.0" "onnx==1.17.0" "onnxruntime==1.20.1"
RUN mkdir -p /models \
    && curl -fL --retry 4 --retry-delay 2 \
       https://huggingface.co/mnemic/watermarks_yolov8/resolve/main/watermarks_s_yolov8_v1.pt \
       -o /models/watermark_detector.pt \
    && echo "234f6ab07701dcc45127758b2e111e6c288f2fdcf6c96438ec508297b4264a49  /models/watermark_detector.pt" | sha256sum -c - \
    && curl -fL --retry 4 --retry-delay 2 \
       https://huggingface.co/andraniksargsyan/migan/resolve/1538c135034b8cfe7a8472f34d09c8a5a45b17a7/migan_pipeline_v2.onnx \
       -o /models/migan_pipeline_v2.onnx \
    && echo "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b  /models/migan_pipeline_v2.onnx" | sha256sum -c - \
    && cat > /models/WATERMARK-MODEL-NOTICES.txt <<'NOTICE_EOF'
Watermark detection model:
  mnemic/watermarks_yolov8, watermarks_s_yolov8_v1.pt
  License: Creative Commons Attribution 4.0 International (CC BY 4.0)
  Original weights are converted to ONNX for CPU inference in Video Hear.
  Source: https://huggingface.co/mnemic/watermarks_yolov8
  License: https://creativecommons.org/licenses/by/4.0/

Inpainting model:
  MI-GAN, migan_pipeline_v2.onnx, Picsart AI Research
  Source: https://huggingface.co/andraniksargsyan/migan
  Algorithm: MI-GAN: A Simple Baseline for Image Inpainting on Mobile Devices.

MIT License

Copyright (c) 2024 Picsart AI Research (PAIR)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
NOTICE_EOF
RUN python - <<'PY'
from pathlib import Path
import onnxruntime as ort
from ultralytics import YOLO

model = YOLO("/models/watermark_detector.pt")
exported = Path(model.export(format="onnx", imgsz=640, opset=17,
                              simplify=False, dynamic=False, half=False, device="cpu"))
target = Path("/models/watermark_detector.onnx")
if exported != target:
    exported.replace(target)

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
detector = ort.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])
inp = detector.get_inputs()[0]
assert len(inp.shape) == 4 and inp.shape[1] == 3, (inp.name, inp.shape)
shape = [1, 3, 640, 640]
out = detector.run(None, {inp.name: __import__("numpy").zeros(shape, dtype="float32")})
assert out and out[0].ndim == 3, [x.shape for x in out]

inpaint = ort.InferenceSession("/models/migan_pipeline_v2.onnx",
                               sess_options=options, providers=["CPUExecutionProvider"])
names = {item.name for item in inpaint.get_inputs()}
assert {"image", "mask"}.issubset(names), names
import numpy as np
image = np.full((1, 3, 512, 512), 128, dtype=np.uint8)
mask = np.full((1, 1, 512, 512), 255, dtype=np.uint8)
mask[:, :, 220:292, 220:292] = 0
inpainted = inpaint.run(None, {"image": image, "mask": mask})[0]
assert inpainted.shape == image.shape, (inpainted.shape, image.shape)
assert inpainted.dtype == image.dtype, (inpainted.dtype, image.dtype)
print("Watermark AI models passed ONNX CPU inference smoke checks.")
print("Detector output:", out[0].shape)
print("Inpainting output:", inpainted.shape)
print("Inpainting inputs:", [(x.name, x.type, x.shape) for x in inpaint.get_inputs()])
PY

FROM public.ecr.aws/docker/library/python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    WHISPER_MODEL=small \
    WHISPER_DEVICE=cpu \
    DATA_DIR=/data \
    DATABASE_PATH=/data/video_hear.db \
    JOBS_DIR=/data/jobs \
    TMP_DIR=/data/tmp \
    JOB_MAX_ATTEMPTS=3 \
    ALLOW_DEMO_BILLING=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg ca-certificates curl fonts-inter libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/models
COPY --from=watermark-model-build /models/watermark_detector.onnx /app/models/watermark_detector.onnx
COPY --from=watermark-model-build /models/migan_pipeline_v2.onnx /app/models/migan_pipeline_v2.onnx
COPY --from=watermark-model-build /models/WATERMARK-MODEL-NOTICES.txt /app/models/WATERMARK-MODEL-NOTICES.txt

RUN pip install --no-cache-dir \
    "fastapi>=0.115,<1" \
    "uvicorn[standard]>=0.30,<1" \
    "fastmcp>=2.0,<3" \
    "faster-whisper>=1.0" \
    "yt-dlp[default]==2026.12.06" \
    "python-multipart>=0.0.9" \
    "pydantic>=2.6,<3" \
    "requests>=2.31" \
    "numpy>=1.26,<2" \
    "opencv-python-headless>=4.10,<5" \
    "onnxruntime==1.20.1" \
    "librosa>=0.10" \
    "soundfile>=0.12" \
    "openai>=1.30" \
    "PyJWT>=2.8" \
    "bcrypt>=4.1" \
    "stripe>=8"

RUN mkdir -p /app/static/fonts \
    && cp /usr/share/fonts/opentype/inter/Inter-Regular.otf /app/static/fonts/inter-regular.otf \
    && cp /usr/share/fonts/opentype/inter/Inter-Medium.otf /app/static/fonts/inter-medium.otf \
    && cp /usr/share/fonts/opentype/inter/Inter-SemiBold.otf /app/static/fonts/inter-semibold.otf \
    && cp /usr/share/fonts/opentype/inter/Inter-Bold.otf /app/static/fonts/inter-bold.otf

RUN cat > /app/server.py <<'SERVER_PY_EOF'
import os
import re
import uuid
import json
import time
import hmac
import math
import hashlib
import secrets
import sqlite3
import asyncio
import logging
import mimetypes
import socket
import ipaddress
import threading
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlparse, urljoin
from html.parser import HTMLParser

import bcrypt
import jwt
import requests
from fastapi import FastAPI, Request, Response, UploadFile, File, Form, Depends, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("video-hear")

SECRET_KEY = os.getenv("SECRET_KEY", "")
if len(SECRET_KEY) < 32:
    raise RuntimeError("SECRET_KEY is required and must be at least 32 characters. Configure a stable secret in Modal before starting Video Hear.")

JWT_ALGORITHM = "HS256"
JWT_DAYS = int(os.getenv("JWT_DAYS", "14"))
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
DB_PATH = Path(os.getenv("DATABASE_PATH", str(DATA_DIR / "video_hear.db")))
JOBS_DIR = Path(os.getenv("JOBS_DIR", str(DATA_DIR / "jobs")))
TMP_DIR = Path(os.getenv("TMP_DIR", str(DATA_DIR / "tmp")))
WATERMARK_DIR = JOBS_DIR / "watermark"
IMAGE_DIR = JOBS_DIR / "images"
for directory in (DB_PATH.parent, JOBS_DIR, TMP_DIR, WATERMARK_DIR, IMAGE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_OPENAI = os.getenv("USE_OPENAI", "false").lower() == "true"

STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_PUBLISHABLE_KEY = os.getenv("STRIPE_PUBLISHABLE_KEY", "")
STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "")
STRIPE_PRICE_PRO = os.getenv("STRIPE_PRICE_PRO", "")
STRIPE_PRICE_SCALE = os.getenv("STRIPE_PRICE_SCALE", "")

PAYSTACK_SECRET_KEY = os.getenv("PAYSTACK_SECRET_KEY", "")
PAYSTACK_WEBHOOK_SECRET = os.getenv("PAYSTACK_WEBHOOK_SECRET", "")
PAYSTACK_PUBLIC_KEY = os.getenv("PAYSTACK_PUBLIC_KEY", "")
# Enable only after Paystack confirms USD currency activation for this merchant.
PAYSTACK_USD_ENABLED = os.getenv("PAYSTACK_USD_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
PAYSTACK_PLAN_PRO = os.getenv("PAYSTACK_PLAN_PRO", "")
PAYSTACK_PLAN_SCALE = os.getenv("PAYSTACK_PLAN_SCALE", "")
FRONTEND_URL = os.getenv("FRONTEND_URL", "").rstrip("/")
ALLOW_DEMO_BILLING = os.getenv("ALLOW_DEMO_BILLING", "false").lower() == "true"

PLANS = {
    "free": {
        "name": "Free", "price_usd": 0, "price_ngn": 0,
        "billing_period": "month", "videos_per_month": 5, "max_minutes": 10,
        "max_upload_mb": 100, "api_keys": 1, "concurrent_jobs": 1,
        "label": "Starter",
    },
    "pro": {
        "name": "Pro", "price_usd": 19, "price_ngn": 25000,
        "billing_period": "month", "videos_per_month": 100, "max_minutes": 60,
        "max_upload_mb": 500, "api_keys": 10, "concurrent_jobs": 3,
        "label": "Most Popular",
    },
    "scale": {
        "name": "Scale", "price_usd": 49, "price_ngn": 65000,
        "billing_period": "month", "videos_per_month": 500, "max_minutes": 180,
        "max_upload_mb": 1000, "api_keys": 25, "concurrent_jobs": 10,
        "label": "For Teams",
    },
}

ACTIVE_STATUSES = ("queued", "downloading", "extracting_audio", "transcribing", "analyzing_sounds")
TERMINAL_STATUSES = ("completed", "failed", "cancelled")
MODEL_LOCK = threading.Lock()
PAYSTACK_PLAN_LOCK = threading.Lock()
GEO_CACHE = {}
GEO_CACHE_LOCK = threading.Lock()
GEO_CACHE_TTL = 3600
WHISPER_MODEL = None
WATERMARK_AI_LOCK = threading.Lock()
WATERMARK_DETECTOR_SESSION = None
WATERMARK_INPAINTER_SESSION = None


# ---------------------------------------------------------------------------
# SQLite: WAL mode, migration-safe columns, durable job records
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(str(DB_PATH), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def ensure_columns(conn, table, definitions):
    present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, definition in definitions.items():
        if name not in present:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def init_db():
    conn = get_db()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            name TEXT DEFAULT '',
            password_hash TEXT NOT NULL,
            plan TEXT DEFAULT 'free',
            stripe_customer_id TEXT,
            paystack_customer_code TEXT,
            subscription_status TEXT DEFAULT 'free',
            subscription_end REAL,
            created_at REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS api_keys (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            name TEXT DEFAULT 'Default Key',
            key_hash TEXT NOT NULL,
            prefix TEXT,
            last_used_at REAL,
            created_at REAL,
            revoked INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            status TEXT NOT NULL,
            url TEXT,
            filename TEXT,
            transcript TEXT,
            language TEXT,
            duration REAL,
            segments TEXT,
            sound_events TEXT,
            timeline TEXT,
            stats TEXT,
            heard_summary TEXT,
            error TEXT,
            progress REAL DEFAULT 0,
            created_at REAL,
            updated_at REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS payments (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            provider TEXT,
            plan TEXT,
            amount INTEGER,
            currency TEXT,
            status TEXT,
            reference TEXT,
            created_at REAL
        )
    """)
    ensure_columns(conn, "users", {
        "pending_plan": "TEXT",
        "stripe_subscription_id": "TEXT",
        "paystack_subscription_code": "TEXT",
        "paystack_email_token": "TEXT",
        "cancel_at_period_end": "INTEGER DEFAULT 0",
        "password_changed_at": "REAL",
        "billing_currency": "TEXT DEFAULT 'NGN'",
        "billing_country_code": "TEXT DEFAULT 'NG'",
    })
    ensure_columns(conn, "jobs", {
        "source_type": "TEXT DEFAULT 'url'",
        "media_path": "TEXT",
        "language_requested": "TEXT",
        "include_sound_events": "INTEGER DEFAULT 1",
        "stage": "TEXT DEFAULT 'queued'",
        "progress_message": "TEXT DEFAULT 'Queued'",
        "progress_updated_at": "REAL",
        "heartbeat_at": "REAL",
        "started_at": "REAL",
        "completed_at": "REAL",
        "attempts": "INTEGER DEFAULT 0",
        "worker_id": "TEXT",
        "reserved_seconds": "REAL DEFAULT 0",
        "cancel_requested": "INTEGER DEFAULT 0",
        "billed_seconds": "REAL DEFAULT 0",
        "max_duration_seconds": "REAL DEFAULT 0",
    })
    conn.execute("""
        CREATE TABLE IF NOT EXISTS payment_events (
            provider TEXT NOT NULL,
            event_id TEXT NOT NULL,
            processed_at REAL NOT NULL,
            PRIMARY KEY(provider, event_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS billing_checkouts (
            reference TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            plan TEXT NOT NULL,
            amount INTEGER NOT NULL,
            currency TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at REAL NOT NULL
        )
    """)
    ensure_columns(conn, "billing_checkouts", {
        "country_code": "TEXT",
    })
    conn.execute("""
        CREATE TABLE IF NOT EXISTS billing_provider_plans (
            provider TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            provider_plan_code TEXT NOT NULL,
            amount INTEGER NOT NULL,
            currency TEXT NOT NULL,
            key_fingerprint TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY(provider, plan_id, amount, currency, key_fingerprint)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS watermark_jobs (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, status TEXT NOT NULL,
            input_path TEXT, output_path TEXT, filename TEXT, masks_json TEXT NOT NULL,
            duration REAL DEFAULT 0, width INTEGER DEFAULT 0, height INTEGER DEFAULT 0,
            progress REAL DEFAULT 0, progress_message TEXT DEFAULT 'Waiting for a worker',
            error TEXT, cancel_requested INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL, started_at REAL, completed_at REAL,
            quota_consumed INTEGER DEFAULT 0
        )
    """)
    ensure_columns(conn, "watermark_jobs", {"quota_consumed": "INTEGER DEFAULT 0"})
    conn.execute("""CREATE TABLE IF NOT EXISTS image_retrievals (
        id TEXT PRIMARY KEY, user_id TEXT NOT NULL, source_url TEXT NOT NULL,
        image_url TEXT NOT NULL, file_path TEXT NOT NULL, filename TEXT NOT NULL,
        mime_type TEXT NOT NULL, size_bytes INTEGER NOT NULL, created_at REAL NOT NULL
    )""")
    ensure_columns(conn, "image_retrievals", {"sha256": "TEXT"})
    conn.execute("CREATE INDEX IF NOT EXISTS idx_image_user_created ON image_retrievals(user_id, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_watermark_user_created ON watermark_jobs(user_id, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_watermark_queue ON watermark_jobs(status, created_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_user_created ON jobs(user_id, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_queue ON jobs(status, created_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_keys_hash ON api_keys(key_hash)")
    conn.commit()
    conn.close()


init_db()


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


def make_token(user):
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["id"], "email": user["email"],
        "iat": now, "exp": now + timedelta(days=JWT_DAYS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_token(token):
    return jwt.decode(token, SECRET_KEY, algorithms=[JWT_ALGORITHM])


def get_user_by_id(user_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_email(email):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_from_api_key(raw_key):
    if not raw_key:
        return None
    raw_key = raw_key.strip()
    if raw_key.lower().startswith("bearer "):
        raw_key = raw_key[7:].strip()
    digest = hashlib.sha256(raw_key.encode()).hexdigest()
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM api_keys WHERE key_hash=? AND revoked=0", (digest,)
    ).fetchone()
    if not row:
        conn.close()
        return None
    conn.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (time.time(), row["id"]))
    conn.commit()
    user = conn.execute("SELECT * FROM users WHERE id=?", (row["user_id"],)).fetchone()
    conn.close()
    return dict(user) if user else None


async def get_current_user(request: Request):
    auth = request.headers.get("Authorization", "")
    x_key = request.headers.get("X-API-Key", "")
    raw = x_key or (auth[7:].strip() if auth.lower().startswith("bearer ") else "")
    if raw.startswith("vh_live_"):
        user = get_user_from_api_key(raw)
        if user:
            return user
        raise HTTPException(401, "Invalid or revoked API key.")
    token = raw or request.cookies.get("vh_token")
    if token:
        try:
            payload = decode_token(token)
            user = get_user_by_id(payload.get("sub"))
            if user:
                return user
        except Exception:
            pass
    raise HTTPException(401, "Not authenticated. Sign in or provide an API key.")


def user_plan(user):
    plan_id = user.get("plan") or "free"
    if plan_id not in PLANS:
        return "free"
    expires = user.get("subscription_end")
    if plan_id != "free" and expires and float(expires) <= time.time():
        conn = get_db()
        conn.execute(
            "UPDATE users SET plan='free',subscription_status='expired',stripe_subscription_id=NULL "
            "WHERE id=? AND subscription_end<=?",
            (user.get("id"), time.time()),
        )
        conn.commit()
        conn.close()
        return "free"
    return plan_id


def user_public(user):
    plan_id = user_plan(user)
    latest = get_user_by_id(user["id"]) or user
    return {
        "id": latest["id"], "email": latest["email"], "name": latest.get("name") or "",
        "plan": plan_id, "plan_details": PLANS[plan_id],
        "subscription_status": latest.get("subscription_status") or "free",
        "subscription_end": latest.get("subscription_end"),
        "cancel_at_period_end": bool(latest.get("cancel_at_period_end") or 0),
        "created_at": latest.get("created_at"),
    }


# ---------------------------------------------------------------------------
# Usage, quotas and admission control
# ---------------------------------------------------------------------------
def month_start_timestamp():
    now = datetime.now(timezone.utc)
    return datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp()


def usage_snapshot(user_id):
    user = get_user_by_id(user_id)
    plan_id = user_plan(user or {})
    plan = PLANS[plan_id]
    start = month_start_timestamp()
    conn = get_db()
    completed = conn.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(billed_seconds),0) AS seconds "
        "FROM jobs WHERE user_id=? AND created_at>=? AND status='completed'",
        (user_id, start),
    ).fetchone()
    active = conn.execute(
        f"SELECT COUNT(*) AS n, COALESCE(SUM(reserved_seconds),0) AS seconds "
        f"FROM jobs WHERE user_id=? AND created_at>=? AND status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
        (user_id, start, *ACTIVE_STATUSES),
    ).fetchone()
    total = int(completed["n"] or 0) + int(active["n"] or 0)
    limit = int(plan["videos_per_month"])
    conn.close()
    return {
        "plan": plan_id,
        "period": "UTC calendar month",
        "used": int(completed["n"] or 0),
        "reserved": int(active["n"] or 0),
        "effective_used": total,
        "limit": limit,
        "remaining": max(0, limit - total),
        "percent": round(min(100, total / limit * 100), 1) if limit else 0,
        "minutes_processed": round(float(completed["seconds"] or 0) / 60, 1),
        "minutes_reserved": round(float(active["seconds"] or 0) / 60, 1),
        "max_minutes_per_job": plan["max_minutes"],
        "max_upload_mb": plan["max_upload_mb"],
        "job_slots": plan["concurrent_jobs"],
        "concurrent_jobs": plan["concurrent_jobs"],
        "active_jobs": int(active["n"] or 0),
        "api_key_limit": plan["api_keys"],
        "prices": {"usd_month": plan["price_usd"], "ngn_month": plan["price_ngn"]},
    }


def watermark_usage_snapshot(user):
    plan_id = user_plan(user)
    now = datetime.now(timezone.utc)
    if plan_id == "free":
        period_start = datetime(now.year, now.month, now.day, tzinfo=timezone.utc).timestamp()
        limit, period, reset_label = 1, "UTC day", "tomorrow at 00:00 UTC"
    else:
        period_start = month_start_timestamp()
        limit, period, reset_label = int(PLANS[plan_id]["videos_per_month"]), "UTC month", "the first day of next month (UTC)"
    conn = get_db()
    used = conn.execute(
        """SELECT COUNT(*) AS n FROM watermark_jobs WHERE user_id=? AND created_at>=?
           AND (quota_consumed=1 OR status IN ('uploading','queued','processing'))""",
        (user["id"], period_start),
    ).fetchone()["n"]
    active = conn.execute(
        "SELECT COUNT(*) AS n FROM watermark_jobs WHERE user_id=? AND status IN ('uploading','queued','processing')",
        (user["id"],),
    ).fetchone()["n"]
    conn.close()
    return {"plan": plan_id, "used": int(used), "limit": limit, "remaining": max(0, limit-int(used)),
            "active": int(active), "period": period, "reset_label": reset_label}


def reserve_watermark_job(user, masks):
    plan_id, now = user_plan(user), time.time()
    current = datetime.fromtimestamp(now, timezone.utc)
    if plan_id == "free":
        period_start, limit = datetime(current.year, current.month, current.day, tzinfo=timezone.utc).timestamp(), 1
    else:
        period_start, limit = month_start_timestamp(), int(PLANS[plan_id]["videos_per_month"])
    max_active, job_id = int(PLANS[plan_id]["concurrent_jobs"]), str(uuid.uuid4())
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    used = conn.execute(
        """SELECT COUNT(*) AS n FROM watermark_jobs WHERE user_id=? AND created_at>=?
           AND (quota_consumed=1 OR status IN ('uploading','queued','processing'))""",
        (user["id"], period_start),
    ).fetchone()["n"]
    active = conn.execute(
        "SELECT COUNT(*) AS n FROM watermark_jobs WHERE user_id=? AND status IN ('uploading','queued','processing')",
        (user["id"],),
    ).fetchone()["n"]
    if int(used) >= limit:
        conn.rollback()
        conn.close()
        period_label = "per day" if plan_id == "free" else "per month"
        raise HTTPException(402, f"Watermark removal limit reached ({limit} {period_label} on your {PLANS[plan_id]['name']} plan).")
    if int(active) >= max_active:
        conn.rollback()
        conn.close()
        raise HTTPException(429, f"Your {PLANS[plan_id]['name']} plan allows {max_active} active media job(s). Wait for one to finish.")
    conn.execute(
        """INSERT INTO watermark_jobs (id,user_id,status,masks_json,created_at,updated_at,progress,progress_message)
           VALUES (?,?,?,?,?,?,0,'Receiving video upload')""",
        (job_id, user["id"], "uploading", json.dumps(masks), now, now),
    )
    conn.commit()
    conn.close()
    return job_id


def parse_watermark_masks(raw_masks):
    try:
        items = json.loads(raw_masks)
    except Exception:
        raise HTTPException(400, "Watermark areas are invalid. Draw the areas again and retry.")
    if not isinstance(items, list) or not items or len(items) > 20:
        raise HTTPException(400, "Mark between 1 and 20 watermark areas.")
    clean = []
    for item in items:
        if not isinstance(item, dict):
            raise HTTPException(400, "A watermark area is invalid.")
        try:
            x, y, w, h = (float(item[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, "A watermark area is invalid.")
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise HTTPException(400, "A watermark area contains invalid coordinates.")
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > 1.00001 or y+h > 1.00001:
            raise HTTPException(400, "A watermark area must stay inside the video preview.")
        if w < 0.004 or h < 0.004:
            raise HTTPException(400, "Each watermark area must be larger. Draw around the full visible mark.")
        clean.append({"x": x, "y": y, "w": w, "h": h})
    return clean


def probe_watermark_video(path):
    try:
        result = subprocess.run(
            ["ffprobe","-v","error","-select_streams","v:0",
             "-show_entries","stream=width,height:format=duration","-of","json",str(path)],
            capture_output=True,text=True,timeout=45,check=True,
        )
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams") or []
        if not streams:
            raise RuntimeError("The uploaded file does not contain a video stream.")
        width, height = int(streams[0].get("width") or 0), int(streams[0].get("height") or 0)
        duration = float((payload.get("format") or {}).get("duration") or streams[0].get("duration") or 0)
        if width < 16 or height < 16 or duration <= 0:
            raise RuntimeError("Video dimensions or duration could not be read.")
        return width, height, duration
    except subprocess.TimeoutExpired:
        raise RuntimeError("The uploaded video took too long to inspect.")
    except subprocess.CalledProcessError:
        raise RuntimeError("Video inspection failed. Upload a standard MP4, MOV, MKV or WebM video.")
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("Video metadata could not be read.")


def update_watermark_job(job_id, **fields):
    allowed = {"status","input_path","output_path","filename","duration","width","height","progress",
               "progress_message","error","cancel_requested","attempts","started_at","completed_at","quota_consumed"}
    fields = {key:value for key,value in fields.items() if key in allowed}
    if not fields:
        return
    fields["updated_at"] = time.time()
    assignments = ", ".join(key+"=?" for key in fields)
    conn = get_db()
    conn.execute("UPDATE watermark_jobs SET "+assignments+" WHERE id=?", (*fields.values(),job_id))
    conn.commit()
    conn.close()


def watermark_job_payload(row):
    item = dict(row)
    output_path = Path(item.get("output_path") or "")
    try:
        output_path.resolve().relative_to(WATERMARK_DIR.resolve())
        available = bool(output_path.is_file())
    except (ValueError,OSError):
        available = False
    return {"job_id":item["id"],"filename":item.get("filename") or "video","status":item["status"],
            "progress":100.0 if item["status"]=="completed" and available else round(float(item.get("progress") or 0),1),
            "progress_message":item.get("progress_message") or "","error":item.get("error"),
            "download_available":available,"created_at":item.get("created_at"),
            "completed_at":item.get("completed_at"),"duration":round(float(item.get("duration") or 0),2)}


def check_watermark_cancelled(job_id):
    conn = get_db()
    row = conn.execute("SELECT status,cancel_requested FROM watermark_jobs WHERE id=?",(job_id,)).fetchone()
    conn.close()
    if not row or row["status"]=="cancelled" or int(row["cancel_requested"] or 0):
        raise JobCancelled("Watermark removal was cancelled.")


def claim_next_watermark_job():
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    row = conn.execute("SELECT id FROM watermark_jobs WHERE status='queued' ORDER BY created_at ASC LIMIT 1").fetchone()
    if not row:
        conn.commit()
        conn.close()
        return None
    job_id, now = row["id"], time.time()
    conn.execute(
        """UPDATE watermark_jobs SET status='processing',progress=2,
           progress_message='Preparing video reconstruction',started_at=COALESCE(started_at,?),updated_at=?,
           attempts=COALESCE(attempts,0)+1 WHERE id=? AND status='queued'""",
        (now,now,job_id),
    )
    changed = conn.execute("SELECT changes()").fetchone()[0]
    conn.commit()
    conn.close()
    return job_id if changed else None


def recover_interrupted_watermark_jobs():
    conn = get_db()
    rows = conn.execute("SELECT id,status,input_path,attempts,cancel_requested FROM watermark_jobs WHERE status IN ('uploading','processing')").fetchall()
    for row in rows:
        if int(row["cancel_requested"] or 0):
            conn.execute("UPDATE watermark_jobs SET status='cancelled',progress_message='Cancelled',completed_at=?,updated_at=? WHERE id=?",
                         (time.time(),time.time(),row["id"]))
        elif row["status"]=="processing" and row["input_path"] and Path(row["input_path"]).is_file() and int(row["attempts"] or 0)<3:
            conn.execute("UPDATE watermark_jobs SET status='queued',progress_message='Requeued after service restart',updated_at=? WHERE id=?",
                         (time.time(),row["id"]))
        else:
            conn.execute("UPDATE watermark_jobs SET status='failed',error='The upload or processing was interrupted. Please upload the video again.',progress_message='Processing failed',completed_at=?,updated_at=? WHERE id=?",
                         (time.time(),time.time(),row["id"]))
    conn.commit()
    conn.close()
    if rows:
        log.warning("Recovered %s interrupted watermark removal job(s).",len(rows))


def load_watermark_ai_models():
    """Load the small local ONNX detector and inpainting model once per server process."""
    global WATERMARK_DETECTOR_SESSION, WATERMARK_INPAINTER_SESSION
    if WATERMARK_DETECTOR_SESSION is not None and WATERMARK_INPAINTER_SESSION is not None:
        return WATERMARK_DETECTOR_SESSION, WATERMARK_INPAINTER_SESSION
    with WATERMARK_AI_LOCK:
        if WATERMARK_DETECTOR_SESSION is not None and WATERMARK_INPAINTER_SESSION is not None:
            return WATERMARK_DETECTOR_SESSION, WATERMARK_INPAINTER_SESSION
        import onnxruntime as ort
        detector_path = Path("/app/models/watermark_detector.onnx")
        inpaint_path = Path("/app/models/migan_pipeline_v2.onnx")
        if not detector_path.is_file() or not inpaint_path.is_file():
            raise RuntimeError("The local watermark AI models are missing from this deployment. Redeploy Video Hear.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        WATERMARK_DETECTOR_SESSION = ort.InferenceSession(
            str(detector_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        WATERMARK_INPAINTER_SESSION = ort.InferenceSession(
            str(inpaint_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        detector_input = WATERMARK_DETECTOR_SESSION.get_inputs()[0]
        if detector_input.type != "tensor(float)" or len(detector_input.shape) != 4:
            raise RuntimeError("The local watermark detector has an unsupported ONNX input format.")
        inpaint_inputs = {item.name: item for item in WATERMARK_INPAINTER_SESSION.get_inputs()}
        if not {"image", "mask"}.issubset(inpaint_inputs):
            raise RuntimeError("The local MI-GAN model has an unsupported ONNX input format.")
        return WATERMARK_DETECTOR_SESSION, WATERMARK_INPAINTER_SESSION


def _box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1.0, area_a + area_b - intersection)


def detect_watermark_boxes(detector, frame, confidence=0.22):
    """Run the watermark-specific YOLOv8s detector on one BGR frame."""
    import cv2
    import numpy as np

    original_h, original_w = frame.shape[:2]
    model_input = detector.get_inputs()[0]
    input_h = int(model_input.shape[2]) if isinstance(model_input.shape[2], int) else 640
    input_w = int(model_input.shape[3]) if isinstance(model_input.shape[3], int) else 640
    scale = min(input_w / max(1, original_w), input_h / max(1, original_h))
    resized_w = max(1, int(round(original_w * scale)))
    resized_h = max(1, int(round(original_h * scale)))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (input_w - resized_w) // 2
    pad_y = (input_h - resized_h) // 2
    canvas = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y+resized_h, pad_x:pad_x+resized_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    raw = detector.run(None, {model_input.name: blob})[0]
    predictions = np.asarray(raw)
    if predictions.ndim == 3:
        predictions = predictions[0]
    if predictions.ndim != 2:
        raise RuntimeError("The watermark detector returned an unexpected tensor shape.")
    if predictions.shape[0] < predictions.shape[1] and predictions.shape[0] <= 128:
        predictions = predictions.T
    if predictions.shape[1] < 5:
        raise RuntimeError("The watermark detector returned no class confidence values.")

    scores = predictions[:, 4:].max(axis=1)
    selected = np.where(scores >= float(confidence))[0]
    if selected.size == 0:
        return []
    candidates = []
    frame_area = float(original_w * original_h)
    for index in selected:
        cx, cy, bw, bh = (float(v) for v in predictions[index, :4])
        x1 = int(round((cx - bw / 2 - pad_x) / scale))
        y1 = int(round((cy - bh / 2 - pad_y) / scale))
        x2 = int(round((cx + bw / 2 - pad_x) / scale))
        y2 = int(round((cy + bh / 2 - pad_y) / scale))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(original_w, x2), min(original_h, y2)
        area = max(0, x2-x1) * max(0, y2-y1)
        if x2-x1 < 5 or y2-y1 < 5 or area < frame_area * 0.00001 or area > frame_area * 0.40:
            continue
        candidates.append((x1, y1, x2, y2, float(scores[index])))

    candidates.sort(key=lambda item: item[4], reverse=True)
    kept = []
    for candidate in candidates:
        if all(_box_iou(candidate[:4], other[:4]) < 0.45 for other in kept):
            kept.append(candidate)
        if len(kept) >= 20:
            break
    return kept


def detect_persistent_watermark_regions(video_path, duration, job_id, detector):
    """Find fixed overlays from sampled frames; frame-level detection also catches moving marks."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("The automatic watermark scan could not open this video.")
    fractions = (0.07, 0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90)
    sample_times = sorted(set(min(max(duration*f, 0.0), max(duration-0.02, 0.0)) for f in fractions))
    groups = []
    try:
        for index, seconds in enumerate(sample_times):
            check_watermark_cancelled(job_id)
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            update_watermark_job(
                job_id, progress=1.0 + (index + 1) * 0.45,
                progress_message="AI watermark detector scanning video frames",
            )
            detections = detect_watermark_boxes(detector, frame)
            for detection in detections:
                match = None
                for group in groups:
                    if _box_iou(detection[:4], group["box"]) >= 0.25:
                        match = group
                        break
                if match is None:
                    groups.append({
                        "box": list(detection[:4]), "boxes": [detection[:4]],
                        "scores": [detection[4]], "samples": {index},
                    })
                else:
                    match["boxes"].append(detection[:4])
                    match["scores"].append(detection[4])
                    match["samples"].add(index)
                    values = np.asarray(match["boxes"], dtype=np.float32)
                    median = np.median(values, axis=0).astype(int).tolist()
                    match["box"] = median
    finally:
        cap.release()

    persistent = []
    minimum_votes = 2 if len(sample_times) >= 3 else 1
    for group in groups:
        if len(group["samples"]) < minimum_votes:
            continue
        values = np.asarray(group["boxes"], dtype=np.float32)
        x1, y1, x2, y2 = np.median(values, axis=0).astype(int).tolist()
        persistent.append((x1, y1, x2, y2, float(np.mean(group["scores"]))))
    return persistent[:20]


def inpaint_watermark_frame(inpainter, frame, boxes):
    """Use MI-GAN's mobile ONNX pipeline; its mask uses 0=erase and 255=keep."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    if not boxes:
        return frame
    mask = np.full((height, width), 255, dtype=np.uint8)
    padding = max(3, int(min(width, height) * 0.004))
    for box in boxes:
        left = max(0, int(box[0]) - padding)
        top = max(0, int(box[1]) - padding)
        right = min(width, int(box[2]) + padding)
        bottom = min(height, int(box[3]) + padding)
        if right > left and bottom > top:
            cv2.rectangle(mask, (left, top), (right, bottom), 0, thickness=-1)

    if not np.any(mask == 0):
        return frame
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_input = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.uint8)
    mask_input = np.ascontiguousarray(mask[None, None, :, :], dtype=np.uint8)
    output = inpainter.run(None, {"image": image_input, "mask": mask_input})[0]
    result = np.asarray(output)
    if result.ndim == 4 and result.shape[1] == 3:
        result = result[0].transpose(1, 2, 0)
    elif result.ndim == 4 and result.shape[-1] == 3:
        result = result[0]
    else:
        raise RuntimeError("The local MI-GAN model returned an unexpected image shape.")
    if result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)
    restored = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    # Preserve original pixels outside the model's removal mask.
    removed = mask == 0
    merged = frame.copy()
    merged[removed] = restored[removed]
    return merged


def process_watermark_job(job_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM watermark_jobs WHERE id=?", (job_id,)).fetchone()
    conn.close()
    if not row:
        return

    job = dict(row)
    process = None
    encoder_log = None
    capture = None
    detected_count = 0
    processed_frames = 0
    try:
        import cv2

        check_watermark_cancelled(job_id)
        source = Path(job.get("input_path") or "")
        output = Path(job.get("output_path") or "")
        source.resolve().relative_to(WATERMARK_DIR.resolve())
        output.resolve().relative_to(WATERMARK_DIR.resolve())
        if not source.is_file():
            raise RuntimeError("The uploaded video is no longer available. Please upload it again.")

        width = int(job["width"])
        height = int(job["height"])
        duration = float(job["duration"])
        detector, inpainter = load_watermark_ai_models()

        update_watermark_job(job_id, progress=0.5,
            progress_message="Loading local watermark AI models")
        persistent_boxes = detect_persistent_watermark_regions(source, duration, job_id, detector)
        update_watermark_job(job_id, progress=5,
            progress_message="AI scan complete · analysing every video section")

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError("The video could not be decoded for AI processing.")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps < 1.0 or fps > 240.0:
            fps = 30.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            total_frames = max(1, int(round(duration * fps)))

        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            raise RuntimeError("The video contains no readable frames.")
        actual_height, actual_width = first_frame.shape[:2]
        width, height = actual_width, actual_height

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}",
            "-framerate", f"{fps:.6f}", "-i", "pipe:0",
            "-i", str(source),
            "-map", "0:v:0", "-map", "1:a?",
            "-map_metadata", "1", "-map_chapters", "1",
            # Pad an early-ending source audio stream so -shortest follows the
            # processed video pipe instead of closing it before all frames arrive.
            "-af", "apad",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-shortest", str(output),
        ]
        # Drain FFmpeg stderr continuously so it cannot block the encoder,
        # while retaining the final diagnostics even when FFmpeg exits early.
        encoder_stderr = bytearray()
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            bufsize=1024 * 1024,
        )
        def drain_encoder_stderr():
            try:
                while True:
                    chunk = process.stderr.read(4096)
                    if not chunk:
                        break
                    encoder_stderr.extend(chunk)
                    if len(encoder_stderr) > 65536:
                        del encoder_stderr[:-65536]
            except (OSError, ValueError):
                pass
        stderr_thread = threading.Thread(
            target=drain_encoder_stderr,
            name="watermark-ffmpeg-stderr",
            daemon=True,
        )
        stderr_thread.start()

        # The compact detector scans four times per second. Persistent boxes
        # are applied to every frame between scans for consistent reconstruction.
        detector_stride = max(1, int(round(fps * 0.25)))
        cached_detections = []
        last_saved_progress = 0.0
        last_cancel_check = 0
        frame = first_frame

        while frame is not None:
            if processed_frames % 5 == 0:
                check_watermark_cancelled(job_id)

            if processed_frames % detector_stride == 0:
                cached_detections = detect_watermark_boxes(detector, frame)

            # Merge persistent clip-level matches with current local AI detections.
            merged_boxes = [tuple(box[:4]) for box in persistent_boxes]
            for detection in cached_detections:
                current = tuple(detection[:4])
                overlapping = next(
                    (index for index, existing in enumerate(merged_boxes)
                     if _box_iou(current, existing) >= 0.25),
                    None,
                )
                if overlapping is None:
                    merged_boxes.append(current)
                else:
                    existing = merged_boxes[overlapping]
                    merged_boxes[overlapping] = (
                        min(existing[0], current[0]),
                        min(existing[1], current[1]),
                        max(existing[2], current[2]),
                        max(existing[3], current[3]),
                    )

            if merged_boxes:
                processed = inpaint_watermark_frame(inpainter, frame, merged_boxes)
                detected_count += len(merged_boxes)
            else:
                processed = frame

            try:
                process.stdin.write(processed.tobytes())
            except (BrokenPipeError, OSError) as exc:
                # FFmpeg has closed its input pipe. Wait for its exit and surface
                # the actual diagnostic instead of hiding the encoder failure.
                try:
                    process.stdin.close()
                except Exception:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if process.stderr:
                    process.stderr.close()
                stderr_thread.join(timeout=3)
                encoder_error = bytes(encoder_stderr).decode("utf-8", "replace").strip()
                detail = encoder_error[-3000:] if encoder_error else (
                    "FFmpeg produced no stderr. Exit status: "
                    + str(process.returncode)
                    + "; source: " + str(source.name)
                    + "; dimensions: " + str(width) + "x" + str(height)
                    + "; fps: " + str(round(fps, 3))
                    + "; frames written: " + str(processed_frames)
                )
                raise RuntimeError(
                    f"Video encoder exited early (code {process.returncode}). {detail}"
                ) from exc

            processed_frames += 1
            if processed_frames % 5 == 0:
                progress = min(98.0, 5.0 + (processed_frames / max(1, total_frames)) * 93.0)
                if progress - last_saved_progress >= 1.0:
                    update_watermark_job(
                        job_id, progress=progress,
                        progress_message="Local AI detection and inpainting · "
                            + str(round(progress)) + "%",
                    )
                    last_saved_progress = progress

            ok, next_frame = capture.read()
            frame = next_frame if ok else None

        capture.release()
        capture = None
        process.stdin.close()
        while process.poll() is None:
            check_watermark_cancelled(job_id)
            time.sleep(0.5)
        return_code = process.wait()
        stderr_thread.join(timeout=3)
        encoder_error = bytes(encoder_stderr).decode("utf-8", "replace").strip()
        if process.stderr:
            process.stderr.close()
        if return_code != 0:
            detail = encoder_error[-3000:] if encoder_error else (
                "FFmpeg produced no stderr. Exit status: "
                + str(return_code)
                + "; source: " + str(source.name)
                + "; dimensions: " + str(width) + "x" + str(height)
                + "; fps: " + str(round(fps, 3))
                + "; frames written: " + str(processed_frames)
            )
            raise RuntimeError("The processed video could not be encoded. " + detail)

        check_watermark_cancelled(job_id)
        if processed_frames == 0:
            raise RuntimeError("The video contained no frames to process.")
        if detected_count == 0:
            try:
                if output.is_file():
                    output.unlink()
            except OSError:
                pass
            raise RuntimeError(
                "The local AI detector did not find a watermark with sufficient confidence. "
                "No cleaned video was saved and your free creation was not used."
            )
        if not output.is_file() or output.stat().st_size < 1024:
            raise RuntimeError("The AI-processed video could not be created.")

        update_watermark_job(
            job_id, status="completed", progress=100,
            progress_message="Local AI watermark removal completed",
            error=None, completed_at=time.time(), cancel_requested=0,
            quota_consumed=1,
        )
        log.info(
            "Watermark job %s completed with local ONNX AI (%s frames, %s frame-level detections).",
            job_id, processed_frames, detected_count,
        )

    except JobCancelled:
        if capture is not None:
            capture.release()
        if process and process.poll() is None:
            try:
                if process.stdin:
                    process.stdin.close()
            except Exception:
                pass
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        try:
            partial = Path(job.get("output_path") or "")
            if partial.is_file():
                partial.unlink()
        except OSError:
            pass
        update_watermark_job(
            job_id, status="cancelled", progress_message="Cancelled by user",
            completed_at=time.time(), cancel_requested=0, error=None,
        )
    except Exception as exc:
        if capture is not None:
            capture.release()
        if process and process.poll() is None:
            try:
                if process.stdin:
                    process.stdin.close()
            except Exception:
                pass
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        try:
            partial = Path(job.get("output_path") or "")
            if partial.is_file():
                partial.unlink()
        except OSError:
            pass
        if encoder_log is not None:
            encoder_log.close()
            encoder_log = None
        update_watermark_job(
            job_id, status="failed", progress_message="Watermark removal failed",
            error=str(exc)[:1500], completed_at=time.time(),
        )
        log.exception("Watermark removal job %s failed", job_id)


def assert_can_submit(user_id):
    user = get_user_by_id(user_id)
    plan = PLANS[user_plan(user or {})]
    start = month_start_timestamp()
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    completed = conn.execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE user_id=? AND created_at>=? AND status='completed'",
        (user_id, start),
    ).fetchone()["n"]
    active = conn.execute(
        f"SELECT COUNT(*) AS n FROM jobs WHERE user_id=? AND created_at>=? AND status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
        (user_id, start, *ACTIVE_STATUSES),
    ).fetchone()["n"]
    conn.close()
    if int(completed) + int(active) >= int(plan["videos_per_month"]):
        raise HTTPException(402, f"Monthly job quota reached ({plan['videos_per_month']}). Upgrade your plan.")
    if int(active) >= int(plan["concurrent_jobs"]):
        raise HTTPException(429, f"Your {plan['name']} plan allows {plan['concurrent_jobs']} queued or running job slot(s). Try again when one finishes.")


def reserve_duration(job_id, duration):
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not job:
        conn.close()
        raise RuntimeError("Job disappeared while processing.")
    user = conn.execute("SELECT * FROM users WHERE id=?", (job["user_id"],)).fetchone()
    plan = PLANS[user_plan(dict(user) if user else {})]
    max_seconds = float(job["max_duration_seconds"] or plan["max_minutes"] * 60)
    if duration > max_seconds:
        conn.close()
        raise RuntimeError(f"Media is {duration/60:.1f} minutes; this plan allows up to {max_seconds/60:.0f} minutes per job.")
    start = month_start_timestamp()
    used = conn.execute(
        "SELECT COALESCE(SUM(billed_seconds),0) AS s FROM jobs WHERE user_id=? AND created_at>=? AND status='completed'",
        (job["user_id"], start),
    ).fetchone()["s"] or 0
    reserved = conn.execute(
        f"SELECT COALESCE(SUM(reserved_seconds),0) AS s FROM jobs WHERE user_id=? AND created_at>=? AND status IN ({','.join('?' for _ in ACTIVE_STATUSES)}) AND id<>?",
        (job["user_id"], start, *ACTIVE_STATUSES, job_id),
    ).fetchone()["s"] or 0
    # The plan's per-job duration cap is also the maximum media duration used
    # to reserve this job. Video count remains the monthly quota.
    conn.execute(
        "UPDATE jobs SET duration=?, reserved_seconds=?, max_duration_seconds=?, updated_at=? WHERE id=?",
        (duration, duration, max_seconds, time.time(), job_id),
    )
    conn.commit()
    conn.close()


def create_job(user, source_type, url=None, media_path=None, filename=None, language=None, include_sounds=True, job_id=None):
    plan = PLANS[user_plan(user)]
    job_id = job_id or str(uuid.uuid4())
    now = time.time()
    conn = get_db()
    # Reserve quota and insert the job under one write lock. This prevents two
    # simultaneous requests from spending the same final quota slot.
    conn.execute("BEGIN IMMEDIATE")
    start = month_start_timestamp()
    completed = conn.execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE user_id=? AND created_at>=? AND status='completed'",
        (user["id"], start),
    ).fetchone()["n"]
    active = conn.execute(
        f"SELECT COUNT(*) AS n FROM jobs WHERE user_id=? AND created_at>=? AND status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
        (user["id"], start, *ACTIVE_STATUSES),
    ).fetchone()["n"]
    if int(completed) + int(active) >= int(plan["videos_per_month"]):
        conn.rollback()
        conn.close()
        raise HTTPException(402, f"Monthly job quota reached ({plan['videos_per_month']}). Upgrade your plan.")
    if int(active) >= int(plan["concurrent_jobs"]):
        conn.rollback()
        conn.close()
        raise HTTPException(429, f"Your {plan['name']} plan allows {plan['concurrent_jobs']} queued or running job slot(s). Try again when one finishes.")
    conn.execute("""
        INSERT INTO jobs (
            id,user_id,status,url,filename,created_at,updated_at,progress,
            source_type,media_path,language_requested,include_sound_events,
            stage,progress_message,progress_updated_at,heartbeat_at,max_duration_seconds
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        job_id, user["id"], "queued", url, filename, now, now, 0.0,
        source_type, media_path, language, 1 if include_sounds else 0,
        "queued", "Waiting for a worker", now, now, float(plan["max_minutes"] * 60),
    ))
    conn.commit()
    conn.close()
    return job_id


# ---------------------------------------------------------------------------
# Job state, progress and serialization
# ---------------------------------------------------------------------------
class JobCancelled(Exception):
    """Raised inside a worker when a user asks to stop a job."""


def check_job_cancelled(job_id):
    conn = get_db()
    row = conn.execute(
        "SELECT status,cancel_requested FROM jobs WHERE id=?", (job_id,)
    ).fetchone()
    conn.close()
    if not row or row["status"] == "cancelled" or int(row["cancel_requested"] or 0):
        raise JobCancelled("This job was cancelled by the user.")


def update_job(job_id, **fields):
    allowed = {
        "status", "url", "filename", "transcript", "language", "duration",
        "segments", "sound_events", "timeline", "stats", "heard_summary",
        "error", "progress", "source_type", "media_path", "stage",
        "progress_message", "progress_updated_at", "heartbeat_at", "started_at",
        "completed_at", "attempts", "worker_id", "reserved_seconds", "cancel_requested",
        "billed_seconds", "max_duration_seconds",
    }
    fields = {key: value for key, value in fields.items() if key in allowed}
    if not fields:
        return
    fields["updated_at"] = time.time()
    placeholders = ", ".join(f"{key}=?" for key in fields)
    conn = get_db()
    conn.execute(f"UPDATE jobs SET {placeholders} WHERE id=?", (*fields.values(), job_id))
    conn.commit()
    conn.close()


def set_progress(job_id, progress, stage=None, message=None, status=None):
    conn = get_db()
    row = conn.execute("SELECT progress,status,cancel_requested FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        conn.close()
        return
    if row["status"] in TERMINAL_STATUSES:
        conn.close()
        return
    if int(row["cancel_requested"] or 0):
        conn.close()
        raise JobCancelled("This job was cancelled by the user.")
    now = time.time()
    saved = float(row["progress"] or 0)
    touched_row = conn.execute("SELECT progress_updated_at FROM jobs WHERE id=?", (job_id,)).fetchone()
    touched = float(touched_row["progress_updated_at"] or now) if touched_row else now
    interpolated_floor = min(99.9, saved + max(0, now - touched) * 0.1)
    value = round(max(interpolated_floor, min(99.9, float(progress))), 1)
    data = {
        "progress": value, "progress_updated_at": now,
        "heartbeat_at": now, "updated_at": now,
    }
    if stage is not None:
        data["stage"] = stage
    if message is not None:
        data["progress_message"] = message
    if status is not None:
        data["status"] = status
    assignments = ", ".join(f"{k}=?" for k in data)
    conn.execute(f"UPDATE jobs SET {assignments} WHERE id=?", (*data.values(), job_id))
    conn.commit()
    conn.close()


def job_payload(row):
    d = dict(row)
    for key in ("segments", "sound_events", "timeline", "stats"):
        try:
            d[key] = json.loads(d.get(key) or ("{}" if key == "stats" else "[]"))
        except Exception:
            d[key] = {} if key == "stats" else []
    base = float(d.get("progress") or 0)
    status = d.get("status")
    # Interpolate the display value between real worker updates. This is an
    # estimate, never a completion signal; only a successful job reports 100%.
    if status not in TERMINAL_STATUSES and status != "queued":
        touched = float(d.get("progress_updated_at") or d.get("updated_at") or time.time())
        base = min(99.9, base + max(0, time.time() - touched) * 0.1)
    d["progress"] = 100.0 if status == "completed" else round(min(99.9, base), 1)
    d["job_id"] = d.get("id")
    d["cancel_requested"] = bool(d.get("cancel_requested") or 0)
    d["progress_is_estimated"] = status not in TERMINAL_STATUSES and status != "queued"
    d["poll_after_ms"] = 2500 if status not in TERMINAL_STATUSES else None
    media_path = Path(d.get("media_path") or "")
    try:
        media_path.resolve().relative_to((JOBS_DIR / str(d.get("id") or "")).resolve())
        d["media_available"] = bool(media_path.is_file() and media_path.suffix.lower() in
            (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp"))
    except (ValueError, OSError):
        d["media_available"] = False
    d["media_url"] = f"/api/jobs/{d['id']}/media" if d["media_available"] else None
    for private_field in ("worker_id", "user_id", "media_path", "password_hash", "reserved_seconds", "max_duration_seconds", "attempts"):
        d.pop(private_field, None)
    return d


def get_owned_job(user_id, job_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM jobs WHERE id=? AND user_id=?", (job_id, user_id)).fetchone()
    conn.close()
    return row


def claim_next_job():
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    row = conn.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at ASC LIMIT 1").fetchone()
    if not row:
        conn.commit()
        conn.close()
        return None
    job_id = row["id"]
    now = time.time()
    conn.execute("""
        UPDATE jobs SET status='downloading',stage='downloading',
            progress_message='Worker started',started_at=COALESCE(started_at,?),
            heartbeat_at=?,progress_updated_at=?,updated_at=?,
            attempts=COALESCE(attempts,0)+1,worker_id=?
        WHERE id=? AND status='queued'
    """, (now, now, now, now, f"{os.getpid()}-{threading.get_ident()}", job_id))
    changed = conn.execute("SELECT changes()").fetchone()[0]
    conn.commit()
    conn.close()
    return job_id if changed else None


def recover_interrupted_jobs():
    conn = get_db()
    rows = conn.execute(
        f"SELECT id,attempts,cancel_requested FROM jobs WHERE status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
        ACTIVE_STATUSES,
    ).fetchall()
    max_attempts = int(os.getenv("JOB_MAX_ATTEMPTS", "3"))
    for row in rows:
        if int(row["cancel_requested"] or 0):
            conn.execute("""
                UPDATE jobs SET status='cancelled',stage='cancelled',
                    progress_message='Cancelled by user',cancel_requested=0,
                    completed_at=?,updated_at=?,reserved_seconds=0,worker_id=NULL
                WHERE id=?
            """, (time.time(), time.time(), row["id"]))
        elif int(row["attempts"] or 0) < max_attempts:
            conn.execute("""
                UPDATE jobs SET status='queued',stage='queued',
                    progress_message='Requeued after service restart',
                    heartbeat_at=?,progress_updated_at=?,updated_at=?,worker_id=NULL
                WHERE id=?
            """, (time.time(), time.time(), time.time(), row["id"]))
        else:
            conn.execute("""
                UPDATE jobs SET status='failed',stage='failed',
                    progress_message='Worker restart retry limit reached',
                    error='The service restarted repeatedly while processing this job. Please retry.',
                    completed_at=?,updated_at=?,worker_id=NULL
                WHERE id=?
            """, (time.time(), time.time(), row["id"]))
    conn.commit()
    conn.close()
    if rows:
        log.warning("Recovered %s interrupted job(s) on startup.", len(rows))


# ---------------------------------------------------------------------------
# Media pipeline
# ---------------------------------------------------------------------------
YOUTUBE_BLOCKED_DOMAINS = (
    "youtube.com", "youtu.be", "youtube-nocookie.com",
    "youtube.googleapis.com", "youtubei.googleapis.com",
    "googlevideo.com", "youtubeeducation.com",
)


def is_youtube_host(hostname):
    host = (hostname or "").lower().rstrip(".")
    return any(host == domain or host.endswith("." + domain) for domain in YOUTUBE_BLOCKED_DOMAINS)


def validate_media_url(url):
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(400, "Enter a valid http or https media URL.")
    hostname = parsed.hostname.lower().rstrip(".")
    if is_youtube_host(hostname):
        raise HTTPException(
            400,
            "YouTube is no longer a supported source in Video Hear. Use a public link from "
            "Vimeo, Dailymotion, TikTok, Instagram, Facebook, X, Reddit, Twitch, Rumble, "
            "PeerTube, SoundCloud or Internet Archive, or upload an audio/video file directly. "
            "The media must be publicly accessible and permitted for processing."
        )
    if hostname in ("localhost", "localhost.localdomain") or hostname.endswith(".local"):
        raise HTTPException(400, "Local or private network URLs are not accepted.")
    import ipaddress
    try:
        address = ipaddress.ip_address(hostname)
        if not address.is_global:
            raise HTTPException(400, "Private and non-public IP addresses are not accepted.")
    except ValueError:
        try:
            resolved = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for item in resolved:
                resolved_ip = ipaddress.ip_address(item[4][0])
                if not resolved_ip.is_global:
                    raise HTTPException(400, "URLs resolving to private or non-public IP addresses are not accepted.")
        except socket.gaierror:
            raise HTTPException(400, "The media host could not be resolved. Check the URL and try again.")
    return url.strip()


def user_facing_download_error(exc):
    """
    Convert known upstream access challenges into actionable job errors.
    Do not retry or attempt to bypass provider verification challenges.
    """
    # FastAPI/Starlette HTTPException stores its message in .detail and may
    # stringify to an empty string. Preserve validation messages in worker errors.
    message = str(getattr(exc, "detail", None) or exc)
    lowered = message.lower().replace("’", "'")
    if "sign in to confirm" in lowered and "not a bot" in lowered:
        return (
            "YouTube is no longer a supported source in Video Hear. Use a public media link from "
            "one of the supported providers, a direct media URL, or upload an audio/video file "
            "you are authorised to process."
        )
    return message[:1500]


def download_video(url, job_id, plan):
    import yt_dlp
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(job_dir / "source.%(ext)s")

    def progress_hook(info):
        check_job_cancelled(job_id)
        if info.get("status") == "downloading":
            total = info.get("total_bytes") or info.get("total_bytes_estimate") or 0
            downloaded = info.get("downloaded_bytes") or 0
            if total:
                ratio = max(0.0, min(1.0, downloaded / total))
                set_progress(job_id, 2 + ratio * 16, "downloading", f"Downloading media ({ratio*100:.1f}%)", "downloading")
            else:
                set_progress(job_id, 3, "downloading", "Downloading media", "downloading")
        elif info.get("status") == "finished":
            set_progress(job_id, 18, "downloading", "Download complete", "extracting_audio")

    opts = {
        # Preserve the original video as well as its audio for the user's library.
        "format": "bestvideo+bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "max_filesize": int(plan["max_upload_mb"]) * 1024 * 1024,
        "socket_timeout": 30,
        "retries": 3,
        "fragment_retries": 3,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [progress_hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = [p for p in job_dir.glob("source.*") if p.is_file() and p.suffix.lower() not in (".part", ".ytdl")]
    if not files:
        raise RuntimeError("The media provider did not produce a downloadable file.")
    return files[0]


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None:
        with MODEL_LOCK:
            if WHISPER_MODEL is None:
                from faster_whisper import WhisperModel
                compute = "int8" if WHISPER_DEVICE == "cpu" else "float16"
                WHISPER_MODEL = WhisperModel(WHISPER_MODEL_NAME, device=WHISPER_DEVICE, compute_type=compute)
    return WHISPER_MODEL


def extract_audio(source_path, job_id):
    audio_path = JOBS_DIR / job_id / "audio.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    set_progress(job_id, 20, "extracting_audio", "Extracting audio track", "extracting_audio")
    command = [
        "ffmpeg", "-nostdin", "-y", "-i", str(source_path),
        "-vn", "-ac", "1", "-ar", "16000", str(audio_path),
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 1800
    while process.poll() is None:
        try:
            check_job_cancelled(job_id)
        except JobCancelled:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            raise
        if time.time() >= deadline:
            process.kill()
            process.wait(timeout=5)
            raise RuntimeError("Audio extraction timed out.")
        time.sleep(0.35)
    stderr = process.communicate()[1] or ""
    if process.returncode != 0 or not audio_path.exists():
        raise RuntimeError("Audio extraction failed: " + (stderr or "unknown ffmpeg error")[-500:])
    return audio_path


def media_duration(audio_path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        capture_output=True, text=True, timeout=30,
    )
    try:
        return max(0.0, float(result.stdout.strip()))
    except Exception:
        return 0.0


def transcribe_audio(audio_path, job_id, language, duration):
    set_progress(job_id, 24, "transcribing", "Loading speech recognition model", "transcribing")
    if OPENAI_API_KEY and USE_OPENAI:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        with open(audio_path, "rb") as audio_file:
            result = client.audio.transcriptions.create(
                model="whisper-1", file=audio_file, language=language,
                response_format="verbose_json", timestamp_granularities=["segment"],
            )
        segments = []
        for item in result.segments or []:
            segment = {"start": round(item.start, 2), "end": round(item.end, 2),
                       "text": item.text.strip(), "speaker": "SPEAKER_00", "type": "speech"}
            segments.append(segment)
            ratio = min(1.0, segment["end"] / duration) if duration else 0.5
            set_progress(job_id, 24 + ratio * 64, "transcribing", "Transcribing speech", "transcribing")
        return {"language": result.language, "transcript": result.text, "segments": segments}

    model = get_whisper_model()
    segments_iter, info = model.transcribe(
        str(audio_path), language=language, beam_size=5, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    segments, text_parts = [], []
    for item in segments_iter:
        segment = {
            "start": round(float(item.start), 2), "end": round(float(item.end), 2),
            "text": item.text.strip(), "speaker": "SPEAKER_00", "type": "speech",
        }
        segments.append(segment)
        text_parts.append(segment["text"])
        ratio = min(1.0, segment["end"] / duration) if duration else min(0.95, len(segments) / 100)
        set_progress(job_id, 24 + ratio * 64, "transcribing", "Transcribing speech", "transcribing")
    return {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
        "transcript": " ".join(text_parts),
        "segments": segments,
    }


def analyze_sounds(audio_path, segments, duration):
    # Existing sound-event output is a heuristic based on speech gaps and
    # energy peaks. It is not represented as a semantic sound classifier.
    events, cursor = [], 0.0
    for segment in sorted(segments, key=lambda x: x["start"]):
        gap = segment["start"] - cursor
        if gap > 1.0:
            label = "intro_music_or_sound" if cursor < 2 else ("pause_or_sound_effect" if gap < 5 else "music_or_background_sound")
            events.append({"start": round(cursor, 2), "end": round(segment["start"], 2),
                           "label": label, "confidence": 0.6, "type": "sound"})
        cursor = max(cursor, segment["end"])
    if duration - cursor > 1.0:
        events.append({"start": round(cursor, 2), "end": round(duration, 2),
                       "label": "outro_music_or_sound", "confidence": 0.6, "type": "sound"})
    try:
        import librosa
        import numpy as np
        waveform, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
        rms = librosa.feature.rms(y=waveform, frame_length=2048, hop_length=512)[0]
        threshold = float(np.percentile(rms, 92)) if len(rms) else 0.0
        frame_times = librosa.frames_to_time(range(len(rms)), sr=sample_rate, hop_length=512)
        for index, value in enumerate(rms):
            if threshold > 0 and value > threshold * 1.8 and index % 20 == 0:
                start = float(frame_times[index])
                events.append({"start": round(start, 2), "end": round(min(duration, start + 1.0), 2),
                               "label": "loud_moment_applause_or_laughter_or_music_peak",
                               "confidence": 0.55, "type": "sound"})
    except Exception as exc:
        log.debug("Optional RMS sound analysis unavailable: %s", exc)
    return sorted(events, key=lambda x: x["start"])[:100]


def process_job(job_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    conn.close()
    if not row:
        return
    job = dict(row)
    user = get_user_by_id(job["user_id"])
    plan = PLANS[user_plan(user or {})]
    try:
        check_job_cancelled(job_id)
        set_progress(job_id, max(2, float(job.get("progress") or 0)), "downloading", "Preparing media", "downloading")
        if job["source_type"] == "url":
            source = download_video(validate_media_url(job["url"]), job_id, plan)
            update_job(job_id, media_path=str(source))
        else:
            source = Path(job["media_path"] or "")
            if not source.is_file():
                raise RuntimeError("Uploaded media is no longer available. Please upload it again.")
        check_job_cancelled(job_id)
        set_progress(job_id, 19, "extracting_audio", "Extracting audio track", "extracting_audio")
        audio = extract_audio(source, job_id)
        duration = media_duration(audio)
        if duration <= 0:
            raise RuntimeError("Could not determine the media duration.")
        max_seconds = float(job.get("max_duration_seconds") or plan["max_minutes"] * 60)
        if duration > max_seconds:
            raise RuntimeError(f"Media is {duration/60:.1f} minutes; this plan allows up to {max_seconds/60:.0f} minutes per job.")
        reserve_duration(job_id, duration)
        check_job_cancelled(job_id)
        result = transcribe_audio(audio, job_id, job.get("language_requested"), duration)
        check_job_cancelled(job_id)
        sounds = []
        if int(job.get("include_sound_events", 1)):
            set_progress(job_id, 90, "analyzing_sounds", "Analysing pauses and audio energy", "analyzing_sounds")
            sounds = analyze_sounds(audio, result["segments"], duration)
        check_job_cancelled(job_id)
        timeline = sorted(result["segments"] + sounds, key=lambda x: x["start"])
        speech_seconds = sum(max(0, x["end"] - x["start"]) for x in result["segments"])
        stats = {
            "word_count": len(result["transcript"].split()),
            "speech_seconds": round(speech_seconds, 2),
            "speech_ratio": round(speech_seconds / duration, 3) if duration else 0,
            "segment_count": len(result["segments"]),
            "sound_event_count": len(sounds),
            "duration_minutes": round(duration / 60, 2),
        }
        summary = f"Heard {len(result['segments'])} speech segments in {result['language']}."
        if sounds:
            summary += f" Returned {len(sounds)} estimated non-speech sound intervals."
        check_job_cancelled(job_id)
        update_job(
            job_id, status="completed", stage="completed", progress=100.0,
            progress_message="Completed", progress_updated_at=time.time(),
            heartbeat_at=time.time(), completed_at=time.time(), error=None,
            transcript=result["transcript"], language=result["language"],
            segments=json.dumps(result["segments"]), sound_events=json.dumps(sounds),
            timeline=json.dumps(timeline), stats=json.dumps(stats),
            heard_summary=summary, billed_seconds=duration, reserved_seconds=0,
            worker_id=None,
        )
        log.info("Job %s completed (%.1f seconds).", job_id, duration)
    except JobCancelled:
        update_job(
            job_id, status="cancelled", stage="cancelled",
            progress_message="Cancelled by user", error=None, cancel_requested=0,
            completed_at=time.time(), heartbeat_at=time.time(),
            reserved_seconds=0, worker_id=None,
        )
        log.info("Job %s cancelled by user.", job_id)
    except Exception as exc:
        user_error = user_facing_download_error(exc)
        if "YouTube is no longer a supported source" in user_error:
            log.info("Job %s rejected because YouTube is not a supported source.", job_id)
            failure_message = "Unsupported source · choose another provider or upload a file"
        else:
            log.exception("Job %s failed", job_id)
            failure_message = "Processing failed"
        latest = get_owned_job(job["user_id"], job_id)
        failure_progress = job_payload(latest)["progress"] if latest else 0.0
        update_job(
            job_id, status="failed", stage="failed", progress=failure_progress,
            progress_message=failure_message, error=user_error,
            completed_at=time.time(), heartbeat_at=time.time(),
            reserved_seconds=0, worker_id=None,
        )
    finally:
        # Keep downloaded/uploaded media for a short recovery window. Old files
        # are removed by the startup cleanup after seven days.
        pass


def cleanup_expired_media():
    cutoff = time.time() - 7 * 86400
    conn = get_db()
    rows = conn.execute(
        "SELECT id,status,media_path FROM jobs WHERE status IN ('completed','failed','cancelled') AND completed_at IS NOT NULL AND completed_at<?",
        (cutoff,),
    ).fetchall()
    conn.close()
    removed = 0
    for row in rows:
        folder = JOBS_DIR / row["id"]
        if not folder.exists():
            continue
        import shutil
        retained_video = None
        if row["status"] == "completed" and row["media_path"]:
            candidate = Path(row["media_path"])
            try:
                candidate.resolve().relative_to(folder.resolve())
                if candidate.is_file() and candidate.suffix.lower() in (
                    ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp"
                ):
                    retained_video = candidate
            except (ValueError, OSError):
                pass
        if retained_video:
            for child in folder.iterdir():
                if child != retained_video:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        try:
                            child.unlink()
                        except OSError:
                            pass
        else:
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    if removed:
        log.info("Removed %s expired media work folders; retained completed video files.", removed)
    wm_conn = get_db()
    expired_watermark_jobs = wm_conn.execute(
        "SELECT id FROM watermark_jobs WHERE status IN ('completed','failed','cancelled') AND completed_at IS NOT NULL AND completed_at<?",
        (cutoff,),
    ).fetchall()
    for wm_row in expired_watermark_jobs:
        import shutil
        shutil.rmtree(WATERMARK_DIR / wm_row["id"], ignore_errors=True)
        wm_conn.execute(
            "UPDATE watermark_jobs SET status='expired',input_path=NULL,output_path=NULL,progress_message='Stored output expired after 7 days',updated_at=? WHERE id=?",
            (time.time(),wm_row["id"]),
        )
    wm_conn.commit()
    wm_conn.close()


async def worker_loop():
    log.info("Video Hear durable worker started.")
    last_cleanup = 0.0
    watermark_turn = True
    while True:
        if time.time() - last_cleanup > 3600:
            await asyncio.to_thread(cleanup_expired_media)
            last_cleanup = time.time()
        if watermark_turn:
            watermark_job_id = claim_next_watermark_job()
            if watermark_job_id:
                await asyncio.to_thread(process_watermark_job, watermark_job_id)
                watermark_turn = False
                continue
            job_id = claim_next_job()
            if job_id:
                await asyncio.to_thread(process_job, job_id)
                watermark_turn = True
                continue
        else:
            job_id = claim_next_job()
            if job_id:
                await asyncio.to_thread(process_job, job_id)
                watermark_turn = True
                continue
            watermark_job_id = claim_next_watermark_job()
            if watermark_job_id:
                await asyncio.to_thread(process_watermark_job, watermark_job_id)
                watermark_turn = False
                continue
        await asyncio.sleep(0.8)


# ---------------------------------------------------------------------------
# Billing: verified provider webhooks only
# ---------------------------------------------------------------------------
def record_payment(user_id, provider, plan, amount, currency, status, reference):
    conn = get_db()
    conn.execute("""
        INSERT INTO payments (id,user_id,provider,plan,amount,currency,status,reference,created_at)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (str(uuid.uuid4()), user_id, provider, plan, amount, currency, status, reference, time.time()))
    conn.commit()
    conn.close()


def activate_plan(user_id, plan, provider, reference, customer_id=None, subscription_id=None,
                  paystack_subscription_code=None, paystack_email_token=None, period_end=None,
                  amount=None, currency=None, billing_country_code=None):
    if plan not in ("pro", "scale"):
        return
    end = float(period_end or (time.time() + 32 * 86400))
    normalized_currency = str(currency or ("NGN" if provider == "paystack" else "USD")).upper()
    country_code = (str(billing_country_code or "").upper() or
                    ("NG" if normalized_currency == "NGN" else None))
    conn = get_db()
    existing = conn.execute(
        "SELECT id FROM payments WHERE provider=? AND reference=? AND status='success'",
        (provider, reference),
    ).fetchone()
    if provider == "stripe":
        conn.execute("""
            UPDATE users SET plan=?,pending_plan=NULL,subscription_status='active',
                subscription_end=?,stripe_customer_id=COALESCE(?,stripe_customer_id),
                stripe_subscription_id=COALESCE(?,stripe_subscription_id),
                billing_currency=?,billing_country_code=COALESCE(?,billing_country_code),
                cancel_at_period_end=0
            WHERE id=?
        """, (plan, end, customer_id, subscription_id, normalized_currency, country_code, user_id))
    else:
        conn.execute("""
            UPDATE users SET plan=?,pending_plan=NULL,subscription_status='active',
                subscription_end=?,paystack_subscription_code=COALESCE(?,paystack_subscription_code),
                paystack_email_token=COALESCE(?,paystack_email_token),
                billing_currency=?,billing_country_code=COALESCE(?,billing_country_code),
                cancel_at_period_end=0
            WHERE id=?
        """, (plan, end, paystack_subscription_code, paystack_email_token,
              normalized_currency, country_code, user_id))
    if not existing:
        conn.execute("""
            INSERT INTO payments (id,user_id,provider,plan,amount,currency,status,reference,created_at)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (str(uuid.uuid4()), user_id, provider, plan,
              int(amount if amount is not None else
                  (PLANS[plan]["price_ngn"] * 100 if normalized_currency == "NGN"
                   else PLANS[plan]["price_usd"] * 100)),
              normalized_currency, "success", reference, time.time()))
    conn.execute(
        "UPDATE billing_checkouts SET status='success' WHERE reference=?",
        (reference,),
    )
    conn.commit()
    conn.close()


def event_was_processed(provider, event_id):
    if not event_id:
        return False
    conn = get_db()
    row = conn.execute(
        "SELECT 1 FROM payment_events WHERE provider=? AND event_id=?",
        (provider, str(event_id)),
    ).fetchone()
    conn.close()
    return bool(row)


def store_event_once(provider, event_id):
    if not event_id:
        return True
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO payment_events (provider,event_id,processed_at) VALUES (?,?,?)",
            (provider, str(event_id), time.time()),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False


def create_stripe_checkout(user, plan_id, base_url):
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    plan = PLANS[plan_id]
    price_id = STRIPE_PRICE_PRO if plan_id == "pro" else STRIPE_PRICE_SCALE
    metadata = {"user_id": user["id"], "plan": plan_id}
    args = {
        "mode": "subscription",
        "customer_email": user["email"],
        "success_url": f"{base_url}/?billing=success&session_id={{CHECKOUT_SESSION_ID}}",
        "cancel_url": f"{base_url}/?billing=cancelled",
        "metadata": metadata,
        "subscription_data": {"metadata": metadata},
    }
    if price_id:
        args["line_items"] = [{"price": price_id, "quantity": 1}]
    else:
        args["line_items"] = [{
            "price_data": {
                "currency": "usd",
                "unit_amount": int(plan["price_usd"] * 100),
                "recurring": {"interval": "month"},
                "product_data": {"name": f"Video Hear {plan['name']}"},
            },
            "quantity": 1,
        }]
    session = stripe.checkout.Session.create(**args)
    conn = get_db()
    conn.execute("""
        INSERT OR REPLACE INTO billing_checkouts
        (reference,user_id,provider,plan,amount,currency,status,created_at)
        VALUES (?,?,?,?,?,?,?,?)
    """, (session.id, user["id"], "stripe", plan_id, int(plan["price_usd"] * 100), "USD", "pending", time.time()))
    conn.execute("UPDATE users SET pending_plan=? WHERE id=?", (plan_id, user["id"]))
    conn.commit()
    conn.close()
    return {"provider": "stripe", "checkout_url": session.url, "reference": session.id}


def get_request_client_ip(request):
    """Get the client IP forwarded by the hosting proxy for country-only lookup."""
    forwarded = request.headers.get("x-forwarded-for", "")
    candidates = []
    for raw in forwarded.split(","):
        value = raw.strip().strip('"')
        if value.startswith("[") and "]" in value:
            value = value[1:value.index("]")]
        elif value.count(":") == 1 and "." in value:
            value = value.rsplit(":", 1)[0]
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            continue
        if address.is_global:
            candidates.append(str(address))
    # Modal's edge proxy appends the address it observed to the forwarded chain.
    if candidates:
        return candidates[-1]
    if request.client:
        try:
            address = ipaddress.ip_address(request.client.host)
            if address.is_global:
                return str(address)
        except ValueError:
            pass
    return None


def detect_billing_region(request):
    """Resolve an approximate ISO country from the public client IP; never infer from locale."""
    client_ip = get_request_client_ip(request)
    if not client_ip:
        return {"detected": False, "country_code": None, "currency": None}
    cache_key = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()
    now = time.time()
    with GEO_CACHE_LOCK:
        cached = GEO_CACHE.get(cache_key)
        if cached and now - cached[0] < GEO_CACHE_TTL:
            return dict(cached[1])
    try:
        response = requests.get(f"https://api.country.is/{client_ip}", timeout=4)
        payload = response.json()
        country_code = str(payload.get("country") or "").upper()
        if response.status_code >= 400 or not re.fullmatch(r"[A-Z]{2}", country_code) or country_code == "XX":
            raise ValueError("Country lookup returned no usable country code.")
        result = {
            "detected": True,
            "country_code": country_code,
            "currency": "NGN" if country_code == "NG" else "USD",
        }
    except Exception as exc:
        log.warning("Billing country lookup failed: %s", exc)
        result = {"detected": False, "country_code": None, "currency": None}
    with GEO_CACHE_LOCK:
        if len(GEO_CACHE) > 2048:
            GEO_CACHE.clear()
        GEO_CACHE[cache_key] = (now, result)
    return dict(result)


def get_paystack_plan_code(plan_id, currency):
    """Return a verified monthly Paystack plan in the requested NGN or USD currency."""
    currency = str(currency or "").upper()
    if currency not in ("NGN", "USD"):
        raise HTTPException(400, "Video Hear supports Paystack billing in NGN or USD.")
    if not PAYSTACK_SECRET_KEY:
        raise HTTPException(503, "Paystack is not configured. Add PAYSTACK_SECRET_KEY to the Modal secret.")

    plan = PLANS[plan_id]
    amount_major = int(plan["price_ngn"] if currency == "NGN" else plan["price_usd"])
    expected_amount = amount_major * 100
    override_name = f"PAYSTACK_PLAN_{plan_id.upper()}_{currency}"
    override_code = os.getenv(override_name, "").strip()
    if currency == "NGN" and not override_code:
        override_code = os.getenv(f"PAYSTACK_PLAN_{plan_id.upper()}", "").strip()
    headers = {"Authorization": f"Bearer {PAYSTACK_SECRET_KEY}"}

    def fetch_and_validate(code):
        try:
            response = requests.get(f"https://api.paystack.co/plan/{code}", headers=headers, timeout=25)
            payload = response.json()
        except Exception:
            raise HTTPException(502, "Paystack could not validate the configured subscription plan.")
        if response.status_code >= 400 or not payload.get("status"):
            raise HTTPException(503, f"Paystack plan {code} could not be retrieved. Check the plan code and API key mode.")
        data = payload.get("data") or {}
        if (int(data.get("amount") or 0) != expected_amount
                or str(data.get("currency") or "").upper() != currency
                or str(data.get("interval") or "").lower() != "monthly"):
            symbol = "₦" if currency == "NGN" else "$"
            raise HTTPException(
                503,
                f"{override_name} must be a monthly {currency} plan for {symbol}{amount_major:,}. "
                "Correct the plan in Paystack or remove the plan-code override to let Video Hear create it."
            )
        return code

    if override_code:
        return fetch_and_validate(override_code)

    key_fingerprint = hashlib.sha256(PAYSTACK_SECRET_KEY.encode()).hexdigest()[:24]
    with PAYSTACK_PLAN_LOCK:
        conn = get_db()
        saved = conn.execute(
            """SELECT provider_plan_code FROM billing_provider_plans
               WHERE provider='paystack' AND plan_id=? AND amount=? AND currency=?
                 AND key_fingerprint=?""",
            (plan_id, expected_amount, currency, key_fingerprint),
        ).fetchone()
        conn.close()
        if saved:
            return saved["provider_plan_code"]

        try:
            response = requests.post(
                "https://api.paystack.co/plan",
                headers={**headers, "Content-Type": "application/json"},
                json={
                    "name": f"Video Hear {plan['name']} Monthly ({currency})",
                    "description": f"Video Hear {plan['name']} monthly subscription",
                    "amount": expected_amount,
                    "currency": currency,
                    "interval": "monthly",
                    "send_invoices": True,
                    "send_sms": False,
                },
                timeout=25,
            )
            payload = response.json()
        except Exception:
            raise HTTPException(502, "Paystack could not create the monthly subscription plan.")
        if response.status_code >= 400 or not payload.get("status"):
            message = str(payload.get("message") or "provider error")
            raise HTTPException(502, "Paystack plan creation failed: " + message)
        data = payload.get("data") or {}
        code = str(data.get("plan_code") or "").strip()
        if (not code or int(data.get("amount") or 0) != expected_amount
                or str(data.get("currency") or "").upper() != currency
                or str(data.get("interval") or "").lower() != "monthly"):
            raise HTTPException(502, "Paystack returned a plan that does not match the Video Hear price configuration.")

        conn = get_db()
        conn.execute(
            """INSERT OR REPLACE INTO billing_provider_plans
               (provider,plan_id,provider_plan_code,amount,currency,key_fingerprint,created_at)
               VALUES ('paystack',?,?,?,?,?,?)""",
            (plan_id, code, expected_amount, currency, key_fingerprint, time.time()),
        )
        conn.commit()
        conn.close()
        log.info("Created Paystack monthly %s plan for %s.", currency, plan_id)
        return code


def create_paystack_checkout(user, plan_id, base_url, currency, country_code):
    if not PAYSTACK_SECRET_KEY:
        raise HTTPException(503, "Paystack is not configured.")
    currency = str(currency or "").upper()
    plan = PLANS[plan_id]
    if currency not in ("NGN", "USD"):
        raise HTTPException(400, "Unsupported Video Hear billing currency.")
    amount_major = int(plan["price_ngn"] if currency == "NGN" else plan["price_usd"])
    amount_subunits = amount_major * 100
    plan_code = get_paystack_plan_code(plan_id, currency)
    reference = "vh_" + secrets.token_urlsafe(18)
    response = requests.post(
        "https://api.paystack.co/transaction/initialize",
        headers={"Authorization": f"Bearer {PAYSTACK_SECRET_KEY}", "Content-Type": "application/json"},
        json={
            "email": user["email"], "amount": amount_subunits, "currency": currency,
            "reference": reference, "plan": plan_code,
            "callback_url": f"{base_url}/?billing=paystack&reference={reference}",
            "metadata": {
                "user_id": user["id"], "plan": plan_id,
                "billing_currency": currency, "billing_country": country_code,
            },
        }, timeout=25,
    )
    payload = response.json()
    if response.status_code >= 400 or not payload.get("status"):
        raise HTTPException(502, "Paystack could not initialise checkout: " + str(payload.get("message", "provider error")))
    conn = get_db()
    conn.execute("""
        INSERT INTO billing_checkouts
        (reference,user_id,provider,plan,amount,currency,status,created_at,country_code)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (reference, user["id"], "paystack", plan_id, amount_subunits,
          currency, "pending", time.time(), country_code))
    conn.execute("UPDATE users SET pending_plan=? WHERE id=?", (plan_id, user["id"]))
    conn.commit()
    conn.close()
    return {
        "provider": "paystack", "checkout_url": payload["data"]["authorization_url"],
        "reference": reference, "currency": currency, "country_code": country_code,
    }


def verify_paystack_reference(reference):
    response = requests.get(
        f"https://api.paystack.co/transaction/verify/{reference}",
        headers={"Authorization": f"Bearer {PAYSTACK_SECRET_KEY}"},
        timeout=25,
    )
    payload = response.json()
    if response.status_code >= 400 or not payload.get("status"):
        raise HTTPException(502, "Could not verify Paystack transaction.")
    transaction = payload.get("data") or {}
    if transaction.get("status") != "success":
        raise HTTPException(402, "Paystack transaction is not successful.")
    conn = get_db()
    checkout = conn.execute("SELECT * FROM billing_checkouts WHERE reference=?", (reference,)).fetchone()
    conn.close()
    customer = transaction.get("customer") or {}
    authorization = transaction.get("authorization") or {}
    if checkout:
        checkout = dict(checkout)
        user_id, plan_id = checkout["user_id"], checkout["plan"]
        expected_amount, expected_currency = int(checkout["amount"]), checkout["currency"]
    else:
        # Recurring Paystack invoices use new transaction references. Match the
        # stored subscription code or verified customer email and check the
        # charged amount against that account's active plan.
        subscription_code = transaction.get("subscription_code") or authorization.get("subscription_code")
        conn = get_db()
        saved_user = None
        if subscription_code:
            saved_user = conn.execute(
                "SELECT * FROM users WHERE paystack_subscription_code=?", (subscription_code,)
            ).fetchone()
        if not saved_user and customer.get("email"):
            saved_user = conn.execute(
                "SELECT * FROM users WHERE email=? AND paystack_subscription_code IS NOT NULL",
                (customer["email"].lower(),),
            ).fetchone()
        conn.close()
        if not saved_user:
            raise HTTPException(404, "Paystack reference is not linked to a Video Hear subscription.")
        saved_user = dict(saved_user)
        user_id, plan_id = saved_user["id"], user_plan(saved_user)
        expected_currency = str(saved_user.get("billing_currency") or "NGN").upper()
        if expected_currency not in ("NGN", "USD"):
            raise HTTPException(400, "The saved subscription billing currency is unsupported.")
        amount_major = PLANS[plan_id]["price_ngn"] if expected_currency == "NGN" else PLANS[plan_id]["price_usd"]
        expected_amount = int(amount_major * 100)
    if int(transaction.get("amount") or 0) != expected_amount:
        raise HTTPException(400, "Verified payment amount does not match the subscription price.")
    if str(transaction.get("currency", "")).upper() != expected_currency:
        raise HTTPException(400, "Verified payment currency does not match the subscription price.")
    billing_country_code = (checkout.get("country_code") if checkout else
                            (saved_user.get("billing_country_code") if saved_user else None))
    activate_plan(
        user_id, plan_id, "paystack", reference,
        paystack_subscription_code=transaction.get("subscription_code") or authorization.get("subscription_code"),
        paystack_email_token=authorization.get("email_token"),
        amount=transaction.get("amount"), currency=transaction.get("currency"),
        billing_country_code=billing_country_code,
    )
    return {"verified": True, "plan": plan_id, "customer_email": customer.get("email")}


# ---------------------------------------------------------------------------
# API models and application routes
# ---------------------------------------------------------------------------
class SignupRequest(BaseModel):
    email: str
    password: str
    name: str = ""


class LoginRequest(BaseModel):
    email: str
    password: str


class UrlJobRequest(BaseModel):
    url: str
    language: Optional[str] = None
    include_sound_events: bool = True


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


class KeyRequest(BaseModel):
    name: str = Field(default="Default Key", max_length=80)


class CheckoutRequest(BaseModel):
    plan: str
    provider: str = "stripe"


mcp = FastMCP("video-hear-platform")


@mcp.tool()
def hear_from_url(url: str, api_key: str, language: Optional[str] = None,
                  include_sound_events: bool = True) -> dict:
    """Queue media transcription and return a job_id immediately. Poll get_job_status with that ID."""
    user = get_user_from_api_key(api_key)
    if not user:
        return {"status": "unauthorized", "error": "Invalid API key. Create an API key in Video Hear."}
    try:
        safe_url = validate_media_url(url)
        job_id = create_job(user, "url", url=safe_url, language=language, include_sounds=include_sound_events)
        return {
            "job_id": job_id, "status": "queued", "progress": 0.0,
            "poll_url": f"/v1/jobs/{job_id}",
            "message": "Job accepted. You can disconnect and poll this job later using the same API key.",
        }
    except HTTPException as exc:
        return {"status": "rejected", "error": exc.detail, "http_status": exc.status_code}


@mcp.tool()
def get_job_status(job_id: str, api_key: str) -> dict:
    """Reconnect to a previously submitted job and retrieve its progress or completed transcript."""
    user = get_user_from_api_key(api_key)
    if not user:
        return {"status": "unauthorized", "error": "Invalid API key."}
    row = get_owned_job(user["id"], job_id)
    if not row:
        return {"job_id": job_id, "status": "not_found"}
    return job_payload(row)


@mcp.tool()
def get_usage(api_key: str) -> dict:
    """Return current plan, monthly usage, reserved jobs, quota and concurrency limit."""
    user = get_user_from_api_key(api_key)
    if not user:
        return {"status": "unauthorized", "error": "Invalid API key."}
    return usage_snapshot(user["id"])


mcp_app = mcp.http_app(path="/")


@asynccontextmanager
async def app_lifespan(app):
    recover_interrupted_jobs()
    recover_interrupted_watermark_jobs()
    async with mcp_app.lifespan(app):
        worker = asyncio.create_task(worker_loop(), name="video-hear-job-worker")
        try:
            yield
        finally:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass



class SharedImageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.images=[]
    def handle_starttag(self,tag,attrs):
        values={str(k).lower():(v or "") for k,v in attrs}
        if tag.lower()=="meta":
            key=(values.get("property") or values.get("name") or "").lower()
            if key in ("og:image","og:image:url","og:image:secure_url","twitter:image","twitter:image:src"):
                self.images.append(values.get("content",""))
        elif tag.lower() in ("img","source"):
            for key in ("src","data-src","data-original","data-lazy-src"):
                if values.get(key): self.images.append(values[key])
            for item in values.get("srcset","").split(","):
                candidate=item.strip().split(" ")[0]
                if candidate: self.images.append(candidate)

def _public_http_url(raw_url):
    value=str(raw_url or "").strip();parsed=urlparse(value)
    if parsed.scheme not in ("http","https") or not parsed.hostname or parsed.username or parsed.password or len(value)>4096:
        raise HTTPException(400,"Enter a valid public HTTP or HTTPS link.")
    try:
        addresses=socket.getaddrinfo(parsed.hostname,parsed.port or (443 if parsed.scheme=="https" else 80),type=socket.SOCK_STREAM)
        if not addresses: raise ValueError("No DNS records")
        for item in addresses:
            if not ipaddress.ip_address(item[4][0].split("%")[0]).is_global: raise ValueError("Private address")
    except Exception: raise HTTPException(400,"This link does not resolve to a safe public internet address.")
    return value

def _safe_get(url,stream=False,max_bytes=5*1024*1024):
    current=url
    headers={"User-Agent":"facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)",
             "Accept":"text/html,application/xhtml+xml,image/avif,image/webp,image/apng,image/*,*/*;q=0.8"}
    for _ in range(5):
        _public_http_url(current)
        try: response=requests.get(current,headers=headers,timeout=(8,25),allow_redirects=False,stream=stream)
        except requests.RequestException as exc: raise HTTPException(502,"The source website could not be reached: "+str(exc)[:180])
        if response.is_redirect or response.is_permanent_redirect:
            location=response.headers.get("Location");response.close()
            if not location: raise HTTPException(502,"The source website returned an invalid redirect.")
            current=urljoin(current,location);continue
        length=response.headers.get("Content-Length")
        if length and length.isdigit() and int(length)>max_bytes:
            response.close();raise HTTPException(413,"The source page or image exceeds the retrieval size limit.")
        return response,current
    raise HTTPException(502,"The source website redirected too many times.")

def _image_extension(content_type,data):
    mime=(content_type or "").split(";")[0].strip().lower()
    if data.startswith(b"\xff\xd8\xff"): return ".jpg","image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"): return ".png","image/png"
    if data.startswith((b"GIF87a",b"GIF89a")): return ".gif","image/gif"
    if data.startswith(b"RIFF") and data[8:12]==b"WEBP": return ".webp","image/webp"
    if len(data)>12 and data[4:8]==b"ftyp" and data[8:12] in (b"avif",b"avis"): return ".avif","image/avif"
    allowed={"image/jpeg":".jpg","image/png":".png","image/gif":".gif","image/webp":".webp","image/avif":".avif"}
    return (allowed[mime],mime) if mime in allowed else (None,None)

def _extract_image_candidates(page_url,html):
    parser=SharedImageParser()
    try: parser.feed(html)
    except Exception: pass
    candidates=list(parser.images)
    decoded=html.replace("\\/","/").replace("\\u0026","&").replace("&amp;","&")
    for match in re.findall(r'https?://[^\s"\'<>\\]+',decoded):
        candidate=match.rstrip("),;]");host=(urlparse(candidate).hostname or "").lower();path=urlparse(candidate).path.lower()
        if host.endswith(("fbcdn.net","fbsbx.com","cdninstagram.com")) or re.search(r"\.(jpe?g|png|webp|gif|avif)$",path):
            candidates.append(candidate)
    result=[];seen=set()
    for candidate in candidates:
        candidate=urljoin(page_url,str(candidate).strip())
        if candidate.startswith("data:") or candidate in seen or urlparse(candidate).scheme not in ("http","https"): continue
        seen.add(candidate);result.append(candidate)
        if len(result)>=20: break
    return result

def _image_access_url(row_id,user_id,scope):
    expires=datetime.now(timezone.utc)+timedelta(hours=12)
    signed=jwt.encode({"sub":user_id,"image":row_id,"scope":scope,"exp":expires},SECRET_KEY,algorithm=JWT_ALGORITHM)
    return f"/api/images/{row_id}/{scope}?token={signed}"


app = FastAPI(
    title="Video Hear API",
    description="Durable media transcription with reconnectable REST jobs, developer API and MCP.",
    version="3.0.0",
    lifespan=app_lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "Last-Event-ID"],
)


@app.get("/")
def root():
    return FileResponse("/app/static/index.html")


app.mount("/assets/fonts", StaticFiles(directory="/app/static/fonts"), name="font-assets")


@app.get("/health")
def health():
    conn = get_db()
    queued = conn.execute("SELECT COUNT(*) n FROM jobs WHERE status='queued'").fetchone()["n"]
    active = conn.execute(
        f"SELECT COUNT(*) n FROM jobs WHERE status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
        ACTIVE_STATUSES,
    ).fetchone()["n"]
    watermark_queued = conn.execute("SELECT COUNT(*) n FROM watermark_jobs WHERE status='queued'").fetchone()["n"]
    watermark_active = conn.execute("SELECT COUNT(*) n FROM watermark_jobs WHERE status='processing'").fetchone()["n"]
    conn.close()
    return {
        "status": "ok", "ok": True, "version": "3.3.0",
        "model": WHISPER_MODEL_NAME, "plans": list(PLANS.keys()),
        "queue": {"queued": int(queued), "active": int(active)},
        "watermark_queue": {"queued": int(watermark_queued), "active": int(watermark_active)},
        "watermark_ai": {
            "detector": "YOLOv8s watermarks (ONNX CPU)",
            "inpainting": "MI-GAN mobile (ONNX CPU)",
            "local_models_ready": (Path("/app/models/watermark_detector.onnx").is_file()
                                   and Path("/app/models/migan_pipeline_v2.onnx").is_file()),
            "external_inference_api": False,
        },
        "stripe_configured": bool(STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET),
        "paystack_configured": bool(PAYSTACK_SECRET_KEY),
        "mcp_endpoint": "/mcp/",
    }


@app.get("/api/plans")
def plans(request: Request):
    region = detect_billing_region(request)
    currency = region["currency"]
    prices = None if not currency else {
        "pro": {"amount": PLANS["pro"]["price_ngn"] if currency == "NGN" else PLANS["pro"]["price_usd"], "currency": currency},
        "scale": {"amount": PLANS["scale"]["price_ngn"] if currency == "NGN" else PLANS["scale"]["price_usd"], "currency": currency},
    }
    return {
        "plans": PLANS, "currency_options": ["NGN", "USD"], "billing_period": "monthly",
        "country_detected": region["detected"], "country_code": region["country_code"],
        "currency": currency, "prices": prices,
    }


@app.post("/api/auth/signup")
def signup(req: SignupRequest, response: Response):
    email = req.email.lower().strip()
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        raise HTTPException(400, "Enter a valid email address.")
    if len(req.password) < 8:
        raise HTTPException(400, "Password must contain at least 8 characters.")
    if get_user_by_email(email):
        raise HTTPException(409, "This email is already registered. Log in instead.")
    user_id = str(uuid.uuid4())
    now = time.time()
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (id,email,name,password_hash,plan,subscription_status,created_at) VALUES (?,?,?,?,?,?,?)",
            (user_id, email, req.name.strip()[:100], hash_password(req.password), "free", "free", now),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(409, "This email is already registered.")
    conn.close()
    user = get_user_by_id(user_id)
    token = make_token(user)
    response.set_cookie("vh_token", token, httponly=True, secure=True, samesite="lax", max_age=JWT_DAYS * 86400, path="/")
    return {"user": user_public(user), "token": token}


@app.post("/api/auth/login")
def login(req: LoginRequest, response: Response):
    user = get_user_by_email(req.email)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(401, "Invalid email or password.")
    token = make_token(user)
    response.set_cookie("vh_token", token, httponly=True, secure=True, samesite="lax", max_age=JWT_DAYS * 86400, path="/")
    return {"user": user_public(user), "token": token}


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie("vh_token", path="/")
    return {"ok": True}


@app.get("/api/auth/me")
async def me(user=Depends(get_current_user)):
    return {"user": user_public(user), "usage": usage_snapshot(user["id"])}


@app.post("/api/auth/password")
async def change_password(req: ChangePasswordRequest, request: Request, response: Response,
                          user=Depends(get_current_user)):
    auth = request.headers.get("Authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else request.cookies.get("vh_token", "")
    if not token or token.startswith("vh_live_"):
        raise HTTPException(403, "Password changes require an account session. Sign in with your email and password.")
    try:
        claims = decode_token(token)
    except Exception:
        raise HTTPException(401, "Your session has expired. Sign in again.")
    if claims.get("sub") != user["id"]:
        raise HTTPException(403, "The account session does not match.")
    if not verify_password(req.current_password, user["password_hash"]):
        raise HTTPException(400, "Your current password is incorrect.")
    if len(req.new_password) < 8:
        raise HTTPException(400, "The new password must contain at least 8 characters.")
    if verify_password(req.new_password, user["password_hash"]):
        raise HTTPException(400, "Choose a password different from your current password.")
    conn = get_db()
    conn.execute("UPDATE users SET password_hash=?,password_changed_at=? WHERE id=?",
                 (hash_password(req.new_password), time.time(), user["id"]))
    conn.commit()
    conn.close()
    updated = get_user_by_id(user["id"])
    new_token = make_token(updated)
    response.set_cookie("vh_token", new_token, httponly=True, secure=True, samesite="lax",
                        max_age=JWT_DAYS * 86400, path="/")
    return {"ok": True, "token": new_token, "message": "Password updated successfully."}


@app.get("/api/keys")
async def list_keys(user=Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        "SELECT id,name,prefix,last_used_at,created_at,revoked FROM api_keys WHERE user_id=? ORDER BY created_at DESC",
        (user["id"],),
    ).fetchall()
    conn.close()
    return {"keys": [dict(row) for row in rows], "limit": PLANS[user_plan(user)]["api_keys"]}


@app.post("/api/keys")
async def create_key(req: KeyRequest, user=Depends(get_current_user)):
    limit = PLANS[user_plan(user)]["api_keys"]
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    count = conn.execute(
        "SELECT COUNT(*) n FROM api_keys WHERE user_id=? AND revoked=0", (user["id"],)
    ).fetchone()["n"]
    if count >= limit:
        conn.rollback()
        conn.close()
        raise HTTPException(402, f"Your plan allows {limit} active API key(s).")
    raw = "vh_live_" + secrets.token_urlsafe(36)
    key_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO api_keys (id,user_id,name,key_hash,prefix,created_at,revoked) VALUES (?,?,?,?,?,?,0)",
        (key_id, user["id"], req.name.strip() or "Default Key",
         hashlib.sha256(raw.encode()).hexdigest(), raw[:15] + "..." + raw[-4:], time.time()),
    )
    conn.commit()
    conn.close()
    return {"id": key_id, "name": req.name, "key": raw, "warning": "Copy this key now. It cannot be displayed again."}


@app.delete("/api/keys/{key_id}")
async def revoke_key(key_id: str, user=Depends(get_current_user)):
    conn = get_db()
    conn.execute("UPDATE api_keys SET revoked=1 WHERE id=? AND user_id=?", (key_id, user["id"]))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/billing/providers")
async def billing_providers(request: Request, user=Depends(get_current_user)):
    region = detect_billing_region(request)
    if not region["detected"]:
        return {
            "providers": [], "default_provider": None, "billing_ready": False,
            "country_detected": False, "country_code": None, "currency": None,
            "message": "We could not verify your country. Refresh and try again before starting checkout.",
        }
    currency = region["currency"]
    providers = []
    if PAYSTACK_SECRET_KEY and (currency == "NGN" or PAYSTACK_USD_ENABLED):
        mode = "Live" if "live" in PAYSTACK_SECRET_KEY[:12].lower() else ("Test" if "test" in PAYSTACK_SECRET_KEY[:12].lower() else "Configured")
        providers.append({"id": "paystack", "label": f"Paystack · {currency} · {mode}"})
    if currency == "USD" and STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET:
        mode = "Live" if "live" in STRIPE_SECRET_KEY[:12].lower() else ("Test" if "test" in STRIPE_SECRET_KEY[:12].lower() else "Configured")
        providers.append({"id": "stripe", "label": f"Stripe · USD · {mode}"})
    prices = {
        "pro": {"amount": PLANS["pro"]["price_ngn"] if currency == "NGN" else PLANS["pro"]["price_usd"], "currency": currency},
        "scale": {"amount": PLANS["scale"]["price_ngn"] if currency == "NGN" else PLANS["scale"]["price_usd"], "currency": currency},
    }
    return {
        "providers": providers,
        "default_provider": "paystack" if any(p["id"] == "paystack" for p in providers) else ("stripe" if providers else None),
        "billing_ready": bool(providers), "country_detected": True,
        "country_code": region["country_code"], "currency": currency, "prices": prices,
        "message": (
            "Nigeria detected. Prices are displayed in NGN."
            if currency == "NGN"
            else (
                f"Country {region['country_code']} detected. Prices are displayed in USD."
                if (PAYSTACK_USD_ENABLED or (STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET))
                else f"Country {region['country_code']} detected. USD pricing is selected, but USD checkout is awaiting Paystack merchant approval."
            )
        ),
    }


@app.get("/api/billing/subscription")
async def billing_subscription(user=Depends(get_current_user)):
    current = get_user_by_id(user["id"])
    return {
        "plan": user_plan(current), "plan_details": PLANS[user_plan(current)],
        "subscription_status": current.get("subscription_status"),
        "subscription_end": current.get("subscription_end"),
        "cancel_at_period_end": bool(current.get("cancel_at_period_end") or 0),
        "stripe_configured": bool(STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET),
        "paystack_configured": bool(PAYSTACK_SECRET_KEY),
        "usage": usage_snapshot(user["id"]),
    }


@app.get("/api/billing/usage")
async def billing_usage(user=Depends(get_current_user)):
    return usage_snapshot(user["id"])


@app.post("/api/billing/checkout")
async def billing_checkout(req: CheckoutRequest, request: Request, user=Depends(get_current_user)):
    if req.plan not in ("pro", "scale"):
        raise HTTPException(400, "Choose Pro or Scale.")
    region = detect_billing_region(request)
    if not region["detected"]:
        raise HTTPException(503, "We could not verify your country. Refresh the billing page and try again.")
    currency = region["currency"]
    base_url = FRONTEND_URL or str(request.base_url).rstrip("/")
    if req.provider == "stripe":
        if currency != "USD":
            raise HTTPException(400, "Stripe checkout is only available for international USD billing. Nigerian customers use Paystack NGN.")
        if not STRIPE_SECRET_KEY or not STRIPE_WEBHOOK_SECRET:
            raise HTTPException(503, "Stripe subscriptions require STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET in the Modal secret.")
        return create_stripe_checkout(user, req.plan, base_url)
    if req.provider == "paystack":
        if currency == "USD" and not PAYSTACK_USD_ENABLED:
            raise HTTPException(
                503,
                "USD checkout is not enabled for this Paystack business yet. "
                "Ask Paystack to activate USD for your merchant account, then enable "
                "PAYSTACK_USD_ENABLED in the Video Hear Modal secret."
            )
        return create_paystack_checkout(user, req.plan, base_url, currency, region["country_code"])
    raise HTTPException(400, "Provider must be paystack or stripe.")


@app.post("/api/billing/verify/paystack/{reference}")
async def billing_verify_paystack(reference: str, user=Depends(get_current_user)):
    if not PAYSTACK_SECRET_KEY:
        raise HTTPException(503, "Paystack is not configured.")
    conn = get_db()
    checkout = conn.execute("SELECT * FROM billing_checkouts WHERE reference=? AND user_id=?", (reference, user["id"])).fetchone()
    conn.close()
    if not checkout:
        raise HTTPException(404, "Payment reference not found for this account.")
    return verify_paystack_reference(reference)


@app.post("/api/billing/verify/stripe/{session_id}")
async def billing_verify_stripe(session_id: str, user=Depends(get_current_user)):
    if not STRIPE_SECRET_KEY:
        raise HTTPException(503, "Stripe is not configured.")
    import stripe
    stripe.api_key = STRIPE_SECRET_KEY
    conn = get_db()
    checkout = conn.execute(
        "SELECT * FROM billing_checkouts WHERE reference=? AND user_id=? AND provider='stripe'",
        (session_id, user["id"]),
    ).fetchone()
    conn.close()
    if not checkout:
        raise HTTPException(404, "Stripe checkout session was not created for this account.")
    try:
        session = stripe.checkout.Session.retrieve(session_id)
    except Exception:
        raise HTTPException(502, "Stripe could not verify this checkout session.")
    if session.get("status") != "complete" or session.get("payment_status") not in ("paid", "no_payment_required"):
        raise HTTPException(402, "Stripe has not confirmed a successful payment yet.")
    metadata = session.get("metadata") or {}
    plan = metadata.get("plan")
    if metadata.get("user_id") != user["id"] or plan not in ("pro", "scale"):
        raise HTTPException(403, "Checkout metadata does not match this account.")
    subscription_id = session.get("subscription")
    activate_plan(
        user["id"], plan, "stripe", session_id,
        customer_id=session.get("customer"), subscription_id=subscription_id,
        period_end=time.time() + 32 * 86400,
        amount=PLANS[plan]["price_usd"] * 100, currency="USD",
    )
    return {"verified": True, "plan": plan}


@app.post("/api/billing/cancel")
async def billing_cancel(user=Depends(get_current_user)):
    current = get_user_by_id(user["id"])
    plan = user_plan(current)
    if plan == "free":
        return {"ok": True, "plan": "free", "message": "You are already on Free."}
    if current.get("stripe_subscription_id") and STRIPE_SECRET_KEY:
        import stripe
        stripe.api_key = STRIPE_SECRET_KEY
        stripe.Subscription.modify(current["stripe_subscription_id"], cancel_at_period_end=True)
        conn = get_db()
        conn.execute("UPDATE users SET cancel_at_period_end=1 WHERE id=?", (user["id"],))
        conn.commit()
        conn.close()
        return {"ok": True, "cancel_at_period_end": True}
    if current.get("paystack_subscription_code") and current.get("paystack_email_token") and PAYSTACK_SECRET_KEY:
        result = requests.post(
            "https://api.paystack.co/subscription/disable",
            headers={"Authorization": f"Bearer {PAYSTACK_SECRET_KEY}"},
            json={"code": current["paystack_subscription_code"], "token": current["paystack_email_token"]},
            timeout=25,
        ).json()
        if not result.get("status"):
            raise HTTPException(502, "Paystack could not cancel the subscription.")
        conn = get_db()
        conn.execute("UPDATE users SET cancel_at_period_end=1 WHERE id=?", (user["id"],))
        conn.commit()
        conn.close()
        return {"ok": True, "cancel_requested": True}
    raise HTTPException(409, "No provider subscription reference is stored. Contact support to cancel this plan.")


@app.post("/api/billing/webhook/stripe")
async def stripe_webhook(request: Request):
    if not STRIPE_WEBHOOK_SECRET:
        raise HTTPException(503, "Stripe webhook secret is not configured.")
    import stripe
    payload = await request.body()
    signature = request.headers.get("stripe-signature", "")
    try:
        event = stripe.Webhook.construct_event(payload, signature, STRIPE_WEBHOOK_SECRET)
    except Exception:
        raise HTTPException(400, "Invalid Stripe webhook signature.")
    if event_was_processed("stripe", event.get("id")):
        return {"received": True, "duplicate": True}
    event_type = event.get("type")
    obj = event.get("data", {}).get("object", {})
    metadata = obj.get("metadata") or {}
    if event_type == "checkout.session.completed":
        user_id, plan = metadata.get("user_id"), metadata.get("plan")
        if user_id and plan in ("pro", "scale") and obj.get("payment_status") in ("paid", "no_payment_required"):
            activate_plan(
                user_id, plan, "stripe", obj.get("id"),
                customer_id=obj.get("customer"), subscription_id=obj.get("subscription"),
                period_end=time.time() + 32 * 86400,
                amount=PLANS[plan]["price_usd"] * 100, currency="USD",
            )
    elif event_type in ("customer.subscription.updated", "customer.subscription.deleted"):
        customer_id = obj.get("customer")
        conn = get_db()
        row = conn.execute("SELECT id,plan FROM users WHERE stripe_customer_id=?", (customer_id,)).fetchone()
        if row:
            if event_type.endswith(".deleted") or obj.get("status") in ("canceled", "unpaid", "incomplete_expired"):
                conn.execute("UPDATE users SET plan='free',subscription_status='cancelled',subscription_end=NULL,stripe_subscription_id=NULL WHERE id=?", (row["id"],))
            else:
                period_end = float(obj.get("current_period_end") or (time.time() + 32 * 86400))
                conn.execute("UPDATE users SET subscription_status=?,subscription_end=? WHERE id=?",
                             (obj.get("status", "active"), period_end, row["id"]))
        conn.commit()
        conn.close()
    elif event_type == "invoice.paid":
        customer_id = obj.get("customer")
        conn = get_db()
        saved_user = conn.execute("SELECT * FROM users WHERE stripe_customer_id=?", (customer_id,)).fetchone()
        conn.close()
        if saved_user:
            saved_user = dict(saved_user)
            plan_id = saved_user.get("pending_plan") or user_plan(saved_user)
            period_end = None
            lines = (obj.get("lines") or {}).get("data") or []
            if lines:
                period_end = (lines[0].get("period") or {}).get("end")
            activate_plan(
                saved_user["id"], plan_id, "stripe", obj.get("id"),
                customer_id=customer_id, subscription_id=obj.get("subscription"),
                period_end=period_end, amount=obj.get("amount_paid"),
                currency=str(obj.get("currency") or "usd").upper(),
            )
    elif event_type == "invoice.payment_failed":
        customer_id = obj.get("customer")
        conn = get_db()
        conn.execute("UPDATE users SET subscription_status='past_due' WHERE stripe_customer_id=?", (customer_id,))
        conn.commit()
        conn.close()
    store_event_once("stripe", event.get("id"))
    return {"received": True}


@app.post("/api/billing/webhook/paystack")
async def paystack_webhook(request: Request):
    if not PAYSTACK_SECRET_KEY:
        raise HTTPException(503, "Paystack Live Secret Key is not configured.")
    raw = await request.body()

    # Prefer Paystack's current timestamped signing-secret header. Keep the
    # legacy X-Paystack-Signature check while Paystack transitions the account.
    signed_header = request.headers.get("paystack-signature", "")
    if signed_header:
        if not PAYSTACK_WEBHOOK_SECRET:
            raise HTTPException(503, "PAYSTACK_WEBHOOK_SECRET is required for Paystack-Signature webhooks.")
        timestamp = None
        signatures = []
        for part in signed_header.split(","):
            key, sep, value = part.partition("=")
            if not sep:
                continue
            key, value = key.strip(), value.strip()
            if key == "t":
                if timestamp is not None or not re.fullmatch(r"[0-9]+", value):
                    raise HTTPException(400, "Invalid Paystack webhook timestamp.")
                timestamp = int(value)
            elif key == "v1":
                key_id, colon, signature = value.partition(":")
                if colon and re.fullmatch(r"[0-9a-f]{128}", signature):
                    signatures.append((key_id, signature))
        if timestamp is None or not signatures or abs(int(time.time()) - timestamp) > 300:
            raise HTTPException(400, "Invalid or expired Paystack webhook signature.")
        message = str(timestamp).encode("ascii") + b"." + raw
        expected = hmac.new(PAYSTACK_WEBHOOK_SECRET.encode(), message, hashlib.sha512).hexdigest()
        if not any(hmac.compare_digest(expected, signature) for _, signature in signatures):
            raise HTTPException(400, "Invalid Paystack webhook signature.")
    else:
        supplied = request.headers.get("x-paystack-signature", "")
        expected = hmac.new(PAYSTACK_SECRET_KEY.encode(), raw, hashlib.sha512).hexdigest()
        if not supplied or not hmac.compare_digest(expected, supplied):
            raise HTTPException(400, "Invalid Paystack webhook signature.")
    try:
        event = json.loads(raw.decode("utf-8"))
    except Exception:
        raise HTTPException(400, "Invalid Paystack webhook payload.")
    event_id = event.get("data", {}).get("id") or event.get("data", {}).get("reference")
    if event_was_processed("paystack", event_id):
        return {"received": True, "duplicate": True}
    if event.get("event") == "charge.success":
        reference = (event.get("data") or {}).get("reference")
        if reference:
            # Verify with Paystack's API and compare amount/currency to the
            # checkout record before granting plan access.
            verify_paystack_reference(reference)
    elif event.get("event") == "subscription.create":
        data = event.get("data") or {}
        customer_email = ((data.get("customer") or {}).get("email") or "").lower()
        if customer_email and data.get("subscription_code"):
            conn = get_db()
            conn.execute(
                "UPDATE users SET paystack_subscription_code=?,paystack_email_token=? WHERE email=?",
                (data.get("subscription_code"), data.get("email_token"), customer_email),
            )
            conn.commit()
            conn.close()
    elif event.get("event") in ("subscription.disable", "subscription.not_renew"):
        data = event.get("data") or {}
        customer_email = ((data.get("customer") or {}).get("email") or "").lower()
        if customer_email:
            conn = get_db()
            conn.execute(
                "UPDATE users SET subscription_status='cancelled',cancel_at_period_end=1 WHERE email=?",
                (customer_email,),
            )
            conn.commit()
            conn.close()
    elif event.get("event") == "invoice.payment_failed":
        data = event.get("data") or {}
        customer_email = ((data.get("customer") or {}).get("email") or "").lower()
        if customer_email:
            conn = get_db()
            conn.execute("UPDATE users SET subscription_status='past_due' WHERE email=?", (customer_email,))
            conn.commit()
            conn.close()
    store_event_once("paystack", event_id)
    return {"received": True}


# ---------------------------------------------------------------------------
# Durable REST jobs: disconnect, reconnect, poll or long-poll by job_id
# ---------------------------------------------------------------------------
@app.post("/api/transcribe/url")
@app.post("/v1/jobs")
@app.post("/api/developer/jobs")
async def submit_url_job(req: UrlJobRequest, user=Depends(get_current_user)):
    safe_url = validate_media_url(req.url)
    job_id = create_job(user, "url", url=safe_url, language=req.language, include_sounds=req.include_sound_events)
    return {
        "job_id": job_id, "status": "queued", "progress": 0.0,
        "poll_url": f"/v1/jobs/{job_id}",
        "message": "Accepted. Processing continues on the server if you close the browser or disconnect.",
    }


@app.post("/api/transcribe/upload")
@app.post("/v1/jobs/upload")
async def submit_upload_job(
    file: UploadFile = File(...),
    language: Optional[str] = Query(None),
    include_sound_events: bool = Query(True),
    user=Depends(get_current_user),
):
    plan = PLANS[user_plan(user)]
    max_bytes = int(plan["max_upload_mb"]) * 1024 * 1024
    job_id = str(uuid.uuid4())
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "upload.bin").suffix[:12]
    saved_path = job_dir / ("upload" + suffix)
    total = 0
    try:
        with open(saved_path, "wb") as destination:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"Upload exceeds your plan limit of {plan['max_upload_mb']} MB.")
                destination.write(chunk)
        if total == 0:
            raise HTTPException(400, "The uploaded file is empty.")
        created_id = create_job(
            user, "upload", media_path=str(saved_path),
            filename=Path(file.filename or "upload").name[:200],
            language=language, include_sounds=include_sound_events, job_id=job_id,
        )
        return {
            "job_id": created_id, "status": "queued", "progress": 0.0,
            "poll_url": f"/v1/jobs/{created_id}",
            "message": "Upload saved. Processing continues on the server after you disconnect.",
        }
    except Exception:
        try:
            import shutil
            shutil.rmtree(job_dir, ignore_errors=True)
        except Exception:
            pass
        raise
    finally:
        await file.close()



@app.post("/api/images/retrieve")
async def retrieve_images(payload: dict,user=Depends(get_current_user)):
    source_url=_public_http_url(payload.get("url"))
    page,final_url=_safe_get(source_url,max_bytes=25*1024*1024)
    try:
        page_type=page.headers.get("Content-Type","").lower()
        if page_type.startswith("image/"):
            direct_data=page.content
            ext,mime=_image_extension(page_type,direct_data)
            if not ext: raise HTTPException(415,"This image format is not supported. Use JPEG, PNG, GIF, WebP or AVIF.")
            digest=hashlib.sha256(direct_data).hexdigest()
            conn=get_db()
            duplicate=conn.execute("SELECT id FROM image_retrievals WHERE user_id=? AND sha256=? LIMIT 1",(user["id"],digest)).fetchone()
            conn.close()
            if duplicate:
                return {"source_url":source_url,"count":0,"duplicate_count":1,"images":[],"message":"This exact image is already in your image history."}
            image_id=uuid.uuid4().hex;image_dir=IMAGE_DIR/user["id"];image_dir.mkdir(parents=True,exist_ok=True)
            file_path=image_dir/(image_id+ext);file_path.write_bytes(direct_data)
            filename="video-hear-image-"+image_id[:8]+ext
            conn=get_db()
            conn.execute("INSERT INTO image_retrievals (id,user_id,source_url,image_url,file_path,filename,mime_type,size_bytes,created_at,sha256) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (image_id,user["id"],source_url,final_url,str(file_path),filename,mime,len(direct_data),time.time(),digest))
            conn.commit();conn.close()
            item={"id":image_id,"filename":filename,"mime_type":mime,"size_bytes":len(direct_data),
                "preview_url":_image_access_url(image_id,user["id"],"preview"),
                "download_url":_image_access_url(image_id,user["id"],"download")}
            return {"source_url":source_url,"count":1,"images":[item],"message":"Retrieved 1 image."}
        if "html" not in page_type:
            raise HTTPException(400,"Paste a public webpage or a direct image URL.")
        html=page.content[:5*1024*1024].decode(page.encoding or "utf-8",errors="replace")
    finally: page.close()
    candidates=_extract_image_candidates(final_url,html)
    if not candidates:
        raise HTTPException(422,"No public image was exposed by this page. It may require sign-in or load media only inside a protected app session.")
    saved=[];duplicate_count=0;seen_hashes=set()
    for image_url in candidates[:10]:
        try:
            response,resolved_url=_safe_get(image_url,stream=True,max_bytes=25*1024*1024)
            try:
                content_type=response.headers.get("Content-Type","")
                if not content_type.lower().startswith("image/"): continue
                chunks=[];total=0
                for chunk in response.iter_content(256*1024):
                    if not chunk: continue
                    total+=len(chunk)
                    if total>25*1024*1024: raise HTTPException(413,"An image exceeds the 25 MB per-image limit.")
                    chunks.append(chunk)
                data=b"".join(chunks)
            finally: response.close()
            ext,mime=_image_extension(content_type,data)
            if not ext or not data: continue
            digest=hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                duplicate_count+=1
                continue
            seen_hashes.add(digest)
            conn=get_db()
            duplicate=conn.execute("SELECT id FROM image_retrievals WHERE user_id=? AND sha256=? LIMIT 1",(user["id"],digest)).fetchone()
            conn.close()
            if duplicate:
                duplicate_count+=1
                continue
            image_id=uuid.uuid4().hex;image_dir=IMAGE_DIR/user["id"];image_dir.mkdir(parents=True,exist_ok=True)
            file_path=image_dir/(image_id+ext);file_path.write_bytes(data)
            filename="video-hear-image-"+image_id[:8]+ext
            conn=get_db()
            conn.execute("""INSERT INTO image_retrievals
                (id,user_id,source_url,image_url,file_path,filename,mime_type,size_bytes,created_at,sha256)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (image_id,user["id"],source_url,resolved_url,str(file_path),filename,mime,len(data),time.time(),digest))
            conn.commit();conn.close()
            saved.append({"id":image_id,"filename":filename,"mime_type":mime,"size_bytes":len(data),
                "preview_url":_image_access_url(image_id,user["id"],"preview"),
                "download_url":_image_access_url(image_id,user["id"],"download")})
        except Exception: continue
    if not saved and duplicate_count==0: raise HTTPException(422,"The page did not expose a downloadable image. It may block automated retrieval.")
    message=f"Retrieved {len(saved)} new image(s)."
    if duplicate_count: message+=f" Skipped {duplicate_count} duplicate(s)."
    return {"source_url":source_url,"count":len(saved),"duplicate_count":duplicate_count,"images":saved,"message":message}


@app.delete("/api/images/{image_id}")
async def delete_image(image_id: str,user=Depends(get_current_user)):
    conn=get_db()
    row=conn.execute("SELECT file_path FROM image_retrievals WHERE id=? AND user_id=?",(image_id,user["id"])).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404,"Image not found in your account.")
    path=Path(row["file_path"])
    try:
        path.resolve().relative_to((IMAGE_DIR/user["id"]).resolve())
    except (ValueError,OSError):
        conn.close()
        raise HTTPException(404,"Image file is unavailable.")
    try:
        if path.exists(): path.unlink()
        conn.execute("DELETE FROM image_retrievals WHERE id=? AND user_id=?",(image_id,user["id"]))
        conn.commit()
    except Exception:
        conn.rollback();conn.close()
        raise HTTPException(500,"Could not permanently delete this image. Please retry.")
    conn.close()
    return {"deleted":True,"id":image_id,"message":"Image permanently deleted."}

@app.get("/api/images/recent")
async def recent_images(user=Depends(get_current_user)):
    conn=get_db()
    rows=conn.execute("SELECT id,filename,mime_type,size_bytes,created_at FROM image_retrievals WHERE user_id=? ORDER BY created_at DESC LIMIT 30",(user["id"],)).fetchall()
    conn.close()
    return {"images":[{"id":r["id"],"filename":r["filename"],"mime_type":r["mime_type"],"size_bytes":r["size_bytes"],
        "preview_url":_image_access_url(r["id"],user["id"],"preview"),
        "download_url":_image_access_url(r["id"],user["id"],"download")} for r in rows]}

@app.get("/api/images/{image_id}/preview")
@app.get("/api/images/{image_id}/download")
async def image_file(request: Request,image_id: str,token: str=Query(...)):
    try: claims=jwt.decode(token,SECRET_KEY,algorithms=[JWT_ALGORITHM])
    except Exception: raise HTTPException(401,"This image link has expired. Retrieve it again.")
    scope="preview" if request.url.path.endswith("/preview") else "download"
    if claims.get("scope")!=scope or claims.get("image")!=image_id or not claims.get("sub"):
        raise HTTPException(403,"This image link is not valid.")
    conn=get_db();row=conn.execute("SELECT * FROM image_retrievals WHERE id=? AND user_id=?",(image_id,claims["sub"])).fetchone();conn.close()
    if not row: raise HTTPException(404,"Image not found.")
    path=Path(row["file_path"])
    try: path.resolve().relative_to((IMAGE_DIR/claims["sub"]).resolve())
    except (ValueError,OSError): raise HTTPException(404,"Image unavailable.")
    if not path.is_file() or time.time()-float(row["created_at"])>86400:
        raise HTTPException(410,"This retrieved image has expired. Paste the source link again.")
    if scope=="preview":
        return FileResponse(path,media_type=row["mime_type"],headers={"Cache-Control":"private, max-age=300","X-Content-Type-Options":"nosniff"})
    return FileResponse(path,media_type=row["mime_type"],filename=row["filename"],headers={"Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff"})

@app.get("/api/watermark/usage")
async def watermark_usage(user=Depends(get_current_user)):
    return watermark_usage_snapshot(user)


@app.get("/api/watermark/jobs")
async def list_watermark_jobs(user=Depends(get_current_user)):
    conn=get_db()
    rows=conn.execute("SELECT * FROM watermark_jobs WHERE user_id=? AND status!='deleted' ORDER BY created_at DESC LIMIT 12",(user["id"],)).fetchall()
    conn.close()
    return {"jobs":[watermark_job_payload(row) for row in rows]}


@app.post("/api/watermark/remove")
async def submit_watermark_removal(
    file: UploadFile = File(...),
    rights_confirmed: str = Form("false"), user=Depends(get_current_user),
):
    if str(rights_confirmed).strip().lower() not in ("true","1","yes","on"):
        raise HTTPException(400,"Confirm that you own this video or have permission to edit it.")
    clean_masks=[]
    filename=Path(file.filename or "video.mp4").name[:180]
    suffix=Path(filename).suffix.lower()
    allowed_extensions={".mp4",".m4v",".mov",".mkv",".webm",".avi",".mpeg",".mpg",".3gp",".ts",".m2ts"}
    if suffix not in allowed_extensions:
        raise HTTPException(400,"Upload a supported video file: MP4, MOV, MKV, WebM, AVI or M4V.")
    plan=PLANS[user_plan(user)]
    max_bytes=int(plan["max_upload_mb"])*1024*1024
    try:
        job_id=reserve_watermark_job(user,clean_masks)
    except Exception:
        await file.close()
        raise
    job_dir=WATERMARK_DIR/job_id
    input_path=job_dir/("original"+suffix)
    output_path=job_dir/"watermark-removed.mp4"
    total=0
    try:
        job_dir.mkdir(parents=True,exist_ok=True)
        with open(input_path,"wb") as destination:
            while True:
                chunk=await file.read(1024*1024)
                if not chunk: break
                total+=len(chunk)
                if total>max_bytes:
                    raise HTTPException(413,f"Upload exceeds your plan limit of {plan['max_upload_mb']} MB.")
                destination.write(chunk)
        if total==0: raise HTTPException(400,"The uploaded video is empty.")
        width,height,duration=probe_watermark_video(input_path)
        max_duration=float(plan["max_minutes"])*60
        if duration>max_duration:
            raise HTTPException(413,f"This plan allows videos up to {plan['max_minutes']} minutes. Your video is {duration/60:.1f} minutes.")
        update_watermark_job(job_id,status="queued",input_path=str(input_path),output_path=str(output_path),
            filename=filename,duration=duration,width=width,height=height,progress=0,
            progress_message="Upload received · Waiting for a worker")
        return {"job_id":job_id,"status":"queued",
            "message":"Video uploaded. Watermark removal will continue on the server.",
            "usage":watermark_usage_snapshot(user)}
    except HTTPException:
        import shutil
        shutil.rmtree(job_dir,ignore_errors=True)
        conn=get_db()
        conn.execute("DELETE FROM watermark_jobs WHERE id=? AND user_id=?",(job_id,user["id"]))
        conn.commit()
        conn.close()
        raise
    except Exception as exc:
        import shutil
        shutil.rmtree(job_dir,ignore_errors=True)
        conn=get_db()
        conn.execute("DELETE FROM watermark_jobs WHERE id=? AND user_id=?",(job_id,user["id"]))
        conn.commit()
        conn.close()
        raise HTTPException(400,str(exc)[:800])
    finally:
        await file.close()


@app.get("/api/watermark/jobs/{job_id}")
async def read_watermark_job(job_id: str,user=Depends(get_current_user)):
    conn=get_db()
    row=conn.execute("SELECT * FROM watermark_jobs WHERE id=? AND user_id=?",(job_id,user["id"])).fetchone()
    conn.close()
    if not row: raise HTTPException(404,"Watermark removal job not found.")
    return watermark_job_payload(row)


@app.post("/api/watermark/jobs/{job_id}/cancel")
async def cancel_watermark_job(job_id: str,user=Depends(get_current_user)):
    conn=get_db()
    row=conn.execute("SELECT * FROM watermark_jobs WHERE id=? AND user_id=?",(job_id,user["id"])).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404,"Watermark removal job not found.")
    if row["status"] in ("completed","failed","cancelled","expired"):
        conn.close()
        return {"status":row["status"]}
    if row["status"]=="queued":
        conn.execute("UPDATE watermark_jobs SET status='cancelled',cancel_requested=0,progress_message='Cancelled by user',completed_at=?,updated_at=? WHERE id=?",
                     (time.time(),time.time(),job_id))
        result="cancelled"
    else:
        conn.execute("UPDATE watermark_jobs SET cancel_requested=1,progress_message='Cancellation requested',updated_at=? WHERE id=?",
                     (time.time(),job_id))
        result="cancelling"
    conn.commit()
    conn.close()
    return {"status":result}


@app.delete("/api/watermark/jobs/{job_id}")
async def delete_watermark_job(job_id: str,user=Depends(get_current_user)):
    conn=get_db()
    row=conn.execute("SELECT status FROM watermark_jobs WHERE id=? AND user_id=?",(job_id,user["id"])).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404,"Watermark removal job not found.")
    if row["status"] in ("uploading","queued","processing"):
        conn.close()
        raise HTTPException(409,"Cancel this removal and wait for it to stop before deleting it.")
    conn.execute("UPDATE watermark_jobs SET status='deleted',input_path=NULL,output_path=NULL,progress_message='Deleted by user',updated_at=? WHERE id=? AND user_id=?",
                 (time.time(),job_id,user["id"]))
    conn.commit()
    conn.close()
    import shutil
    shutil.rmtree(WATERMARK_DIR/job_id,ignore_errors=True)
    return {"deleted":True}


@app.get("/api/watermark/jobs/{job_id}/download-access")
async def watermark_download_access(job_id: str,user=Depends(get_current_user)):
    conn=get_db()
    row=conn.execute("SELECT status,output_path FROM watermark_jobs WHERE id=? AND user_id=?",(job_id,user["id"])).fetchone()
    conn.close()
    if not row or row["status"]!="completed": raise HTTPException(404,"The cleaned video is not ready.")
    path=Path(row["output_path"] or "")
    try: path.resolve().relative_to((WATERMARK_DIR/job_id).resolve())
    except (ValueError,OSError): raise HTTPException(404,"The cleaned video is unavailable.")
    if not path.is_file(): raise HTTPException(404,"The cleaned video has expired.")
    expires=datetime.now(timezone.utc)+timedelta(hours=12)
    access_token=jwt.encode({"sub":user["id"],"job":job_id,"scope":"watermark-output","exp":expires},
                            SECRET_KEY,algorithm=JWT_ALGORITHM)
    return {"download_url":f"/api/watermark/jobs/{job_id}/download?token={access_token}"}


@app.get("/api/watermark/jobs/{job_id}/download")
async def download_watermark_output(job_id: str,token: str=Query(...)):
    try: claims=jwt.decode(token,SECRET_KEY,algorithms=[JWT_ALGORITHM])
    except Exception: raise HTTPException(401,"This download link has expired. Refresh the job and try again.")
    if claims.get("scope")!="watermark-output" or claims.get("job")!=job_id or not claims.get("sub"):
        raise HTTPException(403,"This download link is not valid for this video.")
    conn=get_db()
    row=conn.execute("SELECT status,output_path,filename FROM watermark_jobs WHERE id=? AND user_id=?",
                     (job_id,claims["sub"])).fetchone()
    conn.close()
    if not row or row["status"]!="completed": raise HTTPException(404,"The cleaned video is no longer available.")
    path=Path(row["output_path"] or "")
    try: path.resolve().relative_to((WATERMARK_DIR/job_id).resolve())
    except (ValueError,OSError): raise HTTPException(404,"The cleaned video is unavailable.")
    if not path.is_file(): raise HTTPException(404,"The cleaned video has expired.")
    stem=Path(row["filename"] or "video").stem[:100]
    return FileResponse(path,media_type="video/mp4",filename=stem+"_watermark_removed.mp4",
        headers={"Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff"})


@app.get("/api/jobs")
@app.get("/v1/jobs")
async def list_jobs(user=Depends(get_current_user)):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM jobs WHERE user_id=? ORDER BY created_at DESC LIMIT 100",
        (user["id"],),
    ).fetchall()
    conn.close()
    return {"jobs": [job_payload(row) for row in rows]}


@app.delete("/api/jobs/history")
async def delete_job_history(user=Depends(get_current_user)):
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    rows = conn.execute(
        "SELECT id FROM jobs WHERE user_id=? AND status IN ('completed','failed','cancelled')",
        (user["id"],),
    ).fetchall()
    job_ids = [row["id"] for row in rows]
    if job_ids:
        conn.executemany("DELETE FROM jobs WHERE id=? AND user_id=?",
                         [(job_id, user["id"]) for job_id in job_ids])
    active_count = conn.execute(
        f"SELECT COUNT(*) n FROM jobs WHERE user_id=? AND status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
        (user["id"], *ACTIVE_STATUSES),
    ).fetchone()["n"]
    conn.commit()
    conn.close()
    import shutil
    for job_id in job_ids:
        shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    return {"ok": True, "deleted": len(job_ids), "active_preserved": int(active_count)}


@app.get("/api/jobs/{job_id}/media-access")
async def create_job_media_access(job_id: str, user=Depends(get_current_user)):
    row = get_owned_job(user["id"], job_id)
    if not row:
        raise HTTPException(404, "Job not found.")
    if row["status"] != "completed":
        raise HTTPException(409, "The media is available after the job completes.")
    path = Path(row["media_path"] or "")
    try:
        path.resolve().relative_to((JOBS_DIR / job_id).resolve())
    except (ValueError, OSError):
        raise HTTPException(404, "Video file not found.")
    if not path.is_file() or path.suffix.lower() not in (
        ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp"
    ):
        raise HTTPException(404, "No downloadable video is stored for this job.")

    issued = datetime.now(timezone.utc)
    media_token = jwt.encode({
        "sub": user["id"], "job_id": job_id, "scope": "job-media",
        "iat": issued, "exp": issued + timedelta(hours=12),
    }, SECRET_KEY, algorithm=JWT_ALGORITHM)
    media_url = f"/api/jobs/{job_id}/media?media_token={media_token}"
    return {
        "media_url": media_url,
        "download_url": media_url + "&download=1",
        "expires_in": 43200,
    }


@app.get("/api/jobs/{job_id}/media")
async def stream_job_media(
    job_id: str, request: Request, download: bool = Query(False),
    media_token: str = Query(""),
):
    if media_token:
        try:
            payload = decode_token(media_token)
        except Exception:
            raise HTTPException(401, "The video link has expired. Refresh the job list to get a new one.")
        if payload.get("scope") != "job-media" or payload.get("job_id") != job_id:
            raise HTTPException(403, "This video link is not valid for this job.")
        user = get_user_by_id(payload.get("sub"))
        if not user:
            raise HTTPException(401, "The video link is no longer valid.")
    else:
        user = await get_current_user(request)

    row = get_owned_job(user["id"], job_id)
    if not row:
        raise HTTPException(404, "Job not found.")
    if row["status"] != "completed":
        raise HTTPException(409, "The media is available after the job completes.")
    path = Path(row["media_path"] or "")
    try:
        path.resolve().relative_to((JOBS_DIR / job_id).resolve())
    except (ValueError, OSError):
        raise HTTPException(404, "Video file not found.")
    if not path.is_file() or path.suffix.lower() not in (
        ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp"
    ):
        raise HTTPException(404, "No downloadable video is stored for this job.")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    disposition = "attachment" if download else "inline"
    safe_name = re.sub(r'[^A-Za-z0-9._-]', '_', path.name)[:180] or "video"
    return FileResponse(
        path, media_type=media_type,
        headers={
            "Content-Disposition": f'{disposition}; filename="{safe_name}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/jobs/{job_id}")
@app.get("/v1/jobs/{job_id}")
@app.get("/api/developer/jobs/{job_id}")
async def read_job(job_id: str, user=Depends(get_current_user)):
    row = get_owned_job(user["id"], job_id)
    if not row:
        raise HTTPException(404, "Job not found.")
    return job_payload(row)


@app.get("/api/jobs/{job_id}/wait")
@app.get("/v1/jobs/{job_id}/wait")
async def wait_for_job_update(
    job_id: str,
    after_progress: float = Query(-1),
    timeout: int = Query(20, ge=1, le=25),
    user=Depends(get_current_user),
):
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = get_owned_job(user["id"], job_id)
        if not row:
            raise HTTPException(404, "Job not found.")
        payload = job_payload(row)
        if payload["status"] in TERMINAL_STATUSES or payload["progress"] != after_progress:
            return payload
        await asyncio.sleep(0.6)
    row = get_owned_job(user["id"], job_id)
    if not row:
        raise HTTPException(404, "Job not found.")
    return job_payload(row)


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, user=Depends(get_current_user)):
    conn = get_db()
    row = conn.execute("SELECT status FROM jobs WHERE id=? AND user_id=?",
                       (job_id, user["id"])).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "Job not found.")
    if row["status"] not in TERMINAL_STATUSES:
        conn.close()
        raise HTTPException(409, "Cancel this job first. It can be deleted after processing has stopped.")
    conn.execute("DELETE FROM jobs WHERE id=? AND user_id=?", (job_id, user["id"]))
    conn.commit()
    conn.close()
    import shutil
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    return {"ok": True, "deleted": job_id}


@app.post("/api/jobs/{job_id}/cancel")
@app.post("/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, user=Depends(get_current_user)):
    conn = get_db()
    conn.execute("BEGIN IMMEDIATE")
    row = conn.execute("SELECT status,cancel_requested FROM jobs WHERE id=? AND user_id=?",
                       (job_id, user["id"])).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "Job not found.")
    if row["status"] in TERMINAL_STATUSES:
        conn.close()
        raise HTTPException(409, "This job has already finished.")
    now = time.time()
    if row["status"] == "queued":
        conn.execute(
            "UPDATE jobs SET status='cancelled',stage='cancelled',cancel_requested=0,"
            "progress_message='Cancelled by user',completed_at=?,reserved_seconds=0,updated_at=? "
            "WHERE id=? AND user_id=? AND status='queued'",
            (now, now, job_id, user["id"]),
        )
        status = "cancelled"
    elif row["status"] in ACTIVE_STATUSES:
        conn.execute(
            "UPDATE jobs SET cancel_requested=1,progress_message='Cancellation requested; stopping the worker safely',"
            "updated_at=? WHERE id=? AND user_id=?",
            (now, job_id, user["id"]),
        )
        status = "cancellation_requested"
    else:
        conn.rollback()
        conn.close()
        raise HTTPException(409, "This job cannot be cancelled in its current state.")
    conn.commit()
    conn.close()
    return {"ok": True, "status": status}


@app.get("/api/developer/usage")
@app.get("/v1/usage")
async def developer_usage(user=Depends(get_current_user)):
    return usage_snapshot(user["id"])


@app.get("/api/developer")
def developer_info(request: Request):
    base = str(request.base_url).rstrip("/")
    return {
        "name": "Video Hear Developer API",
        "base_url": base,
        "authentication": "X-API-Key: vh_live_... or Authorization: Bearer vh_live_...",
        "submit_url_job": "POST /v1/jobs",
        "submit_upload_job": "POST /v1/jobs/upload",
        "poll_job": "GET /v1/jobs/{job_id}",
        "long_poll": "GET /v1/jobs/{job_id}/wait?after_progress=10.0&timeout=20",
        "usage": "GET /v1/usage",
        "mcp": base + "/mcp/",
        "docs": base + "/docs",
        "supported_public_sources": [
            "Vimeo", "Dailymotion", "TikTok", "Instagram", "Facebook",
            "X", "Reddit", "Twitch", "Rumble", "PeerTube",
            "SoundCloud", "Bandcamp", "Mixcloud", "TED", "Internet Archive",
            "direct public audio/video media URLs",
        ],
        "unsupported_sources": ["YouTube"],
        "upload_formats": [
            "MP4", "MOV", "MKV", "WEBM", "AVI", "M4V", "MP3", "WAV",
            "M4A", "AAC", "FLAC", "OGG", "OPUS",
        ],
        "note": "Only public, accessible media that the user is authorised to process is supported. Provider availability can change; private, login-only, live or DRM-protected media may not work. Job execution is server-side; clients may disconnect and reconnect later with the same job_id.",
    }


# Public pricing/billing status
@app.get("/api/billing/public")
def public_billing(request: Request):
    region = detect_billing_region(request)
    currency = region["currency"]
    return {
        "plans": PLANS,
        "providers": {
            "stripe": bool(currency == "USD" and STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET),
            "paystack": bool(PAYSTACK_SECRET_KEY and (currency == "NGN" or PAYSTACK_USD_ENABLED)),
        },
        "country_detected": region["detected"], "country_code": region["country_code"],
        "currency": currency,
        "paystack_usd_enabled": PAYSTACK_USD_ENABLED,
        "payment_activation": "Paid access is granted only by verified provider events or transaction verification.",
    }


# Demo upgrades are disabled by default and never enabled in production accidentally.
@app.post("/api/billing/demo-upgrade")
async def demo_upgrade_disabled(user=Depends(get_current_user)):
    if not ALLOW_DEMO_BILLING or os.getenv("APP_ENV", "production").lower() == "production":
        raise HTTPException(410, "Demo upgrades are disabled. Use a verified Stripe or Paystack checkout.")
    raise HTTPException(410, "Demo upgrades are not implemented in this production build.")


# MCP endpoint redirects root without creating a nested /mcp/mcp path.
@app.get("/mcp", include_in_schema=False)
def mcp_root_redirect():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/mcp/", status_code=307)


# FastMCP is mounted at the advertised route. The inner app uses path="/" so
# the public endpoint is /mcp/ rather than the accidental /mcp/mcp/.
app.mount("/mcp", mcp_app)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), workers=1)
SERVER_PY_EOF

RUN python -m py_compile /app/server.py

RUN cat > /app/static/index.html <<'INDEX_HTML_EOF'
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Video Hear — Hear Everything</title>
<meta name="description" content="Transcribe video and audio with persistent jobs, API and MCP access.">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@phosphor-icons/web@2.1.2/src/regular/style.css">
<style>
@font-face{font-family:"Video Hear Inter";src:url("/assets/fonts/inter-regular.otf") format("opentype");font-style:normal;font-weight:400;font-display:swap}
@font-face{font-family:"Video Hear Inter";src:url("/assets/fonts/inter-medium.otf") format("opentype");font-style:normal;font-weight:500;font-display:swap}
@font-face{font-family:"Video Hear Inter";src:url("/assets/fonts/inter-semibold.otf") format("opentype");font-style:normal;font-weight:600;font-display:swap}
@font-face{font-family:"Video Hear Inter";src:url("/assets/fonts/inter-bold.otf") format("opentype");font-style:normal;font-weight:700;font-display:swap}
:root{color-scheme:dark;--bg:#050505;--panel:rgba(255,255,255,.055);--line:rgba(255,255,255,.12);--muted:#a1a1aa;--white:#fff}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%;text-size-adjust:100%;scroll-behavior:smooth}body{margin:0;overflow-x:hidden;background:#050505;color:var(--white);font-family:"Video Hear Inter",Inter,sans-serif;font-size:15px;line-height:1.55;min-height:100vh}
#ambientBackdrop{position:fixed;inset:0;z-index:0;overflow:hidden;pointer-events:none;background:#050505}
.ambient-shot{position:absolute;inset:-6%;background-size:cover;background-position:center;opacity:0;filter:saturate(.72) contrast(1.06);will-change:transform,opacity;animation:ambientCrossfade 36s linear infinite,ambientDrift 36s ease-in-out infinite}
.ambient-shot:nth-child(1){background-image:url("https://images.unsplash.com/photo-1451187580459-43490279c0fa?auto=format&fit=crop&w=2400&q=85");animation-delay:0s,0s}
.ambient-shot:nth-child(2){background-image:url("https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=2400&q=85");animation-delay:-12s,-12s}
.ambient-shot:nth-child(3){background-image:url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=2400&q=85");animation-delay:-24s,-24s}
#ambientBackdrop:after{content:"";position:absolute;inset:0;background:linear-gradient(180deg,rgba(5,5,5,.72),rgba(5,5,5,.80) 45%,rgba(5,5,5,.91)),radial-gradient(ellipse at 50% 0,rgba(255,255,255,.10),transparent 62%);z-index:2}
body > header,body > main,body > footer{position:relative;z-index:1}
@keyframes ambientCrossfade{0%,2%{opacity:0}7%,27%{opacity:.42}33%,100%{opacity:0}}
@keyframes ambientDrift{0%,100%{transform:scale(1.04) translate3d(-.6%,0,0)}50%{transform:scale(1.14) translate3d(.8%,.6%,0)}}
button,input,select,textarea{font:inherit}button{cursor:pointer;min-height:44px}a{color:#fff}
.wrap{width:min(1120px,calc(100% - 34px));margin:0 auto}.top{min-height:76px;display:flex;align-items:center;justify-content:space-between;gap:14px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:11px;font-weight:800;letter-spacing:.15em;font-size:14px;white-space:nowrap}.brandmark{width:34px;height:34px;flex:0 0 34px;border:1px solid #fff;border-radius:11px;display:grid;place-items:center;background:linear-gradient(145deg,#fff,#777);color:#050505;font-weight:900}
.actions{display:flex;gap:10px;flex-wrap:wrap}.btn{border:1px solid var(--line);background:rgba(255,255,255,.07);color:#fff;padding:11px 16px;border-radius:999px;font-weight:700;white-space:normal}.btn.primary{background:#fff;color:#050505;border-color:#fff}.btn.danger{border-color:rgba(255,125,125,.38);color:#ffc0c0;background:rgba(255,80,80,.08)}.btn:disabled{opacity:.5;cursor:wait}
.hero{padding:70px 0 44px;text-align:center}.eyebrow{font-size:11px;letter-spacing:.24em;color:#bbb;font-weight:800;text-transform:uppercase}.hero h1{font-size:clamp(36px,7vw,68px);letter-spacing:-.055em;line-height:1.02;margin:17px auto;max-width:850px}.hero p{color:#aaa;max-width:650px;margin:0 auto;font-size:17px}
.glass{background:linear-gradient(145deg,rgba(255,255,255,.085),rgba(255,255,255,.025));border:1px solid var(--line);border-radius:23px;box-shadow:0 25px 65px rgba(0,0,0,.3);backdrop-filter:blur(20px)}
.panel{min-width:0;padding:24px;margin:20px 0}.panel h2{margin:0 0 5px;font-size:20px;letter-spacing:-.03em}.muted{color:var(--muted)}.small{font-size:12px;color:var(--muted)}
.field{display:block;width:100%;min-width:0;min-height:48px;background:#080808;border:1px solid #333;color:white;padding:14px 15px;border-radius:13px;outline:none}.field:focus{border-color:#aaa}.row{display:flex;gap:12px;align-items:center;min-width:0}.row>*{min-width:0}.grow{flex:1}
.tabs{display:flex;gap:8px;flex-wrap:nowrap;overflow-x:auto;overscroll-behavior-x:contain;margin:22px 0;padding:2px 0 8px;scrollbar-width:thin}.tab{flex:0 0 auto;padding:10px 15px;border-radius:999px;border:1px solid var(--line);color:#ccc;background:transparent;white-space:nowrap}.tab.active{background:#fff;color:#050505;border-color:#fff}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.stat{min-width:0;padding:18px;border:1px solid var(--line);border-radius:17px;background:rgba(0,0,0,.28)}.stat strong{display:block;font-size:25px;letter-spacing:-.04em;overflow-wrap:anywhere}.bar{height:8px;border-radius:99px;background:#333;overflow:hidden}.bar>i{display:block;height:100%;width:0;background:#fff;border-radius:99px;transition:width .35s ease}
.job{min-width:0;border:1px solid var(--line);background:rgba(0,0,0,.28);border-radius:17px;padding:17px;margin-top:12px}.jobhead{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;flex-wrap:wrap}.jobhead .grow{overflow-wrap:anywhere}.job-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}.status{font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:.07em;color:#ddd}.pill{border:1px solid var(--line);border-radius:99px;padding:5px 9px;white-space:normal;overflow-wrap:anywhere}.transcript-trigger{display:inline-flex;align-items:center;gap:9px;margin-top:12px}.transcript-trigger .ph{font-size:18px}
.transcript-modal{position:fixed;inset:0;z-index:30;display:grid;place-items:center;overflow-y:auto;overflow-x:hidden;overscroll-behavior-y:contain;-webkit-overflow-scrolling:touch;touch-action:pan-y;padding:max(14px,env(safe-area-inset-top)) 14px max(14px,env(safe-area-inset-bottom))}
.transcript-backdrop{position:absolute;inset:0;background:rgba(0,0,0,.78);backdrop-filter:blur(18px)}
.transcript-dialog{position:relative;z-index:1;width:min(920px,100%);height:min(820px,calc(100dvh - 28px));max-height:calc(100dvh - 28px);display:flex;flex-direction:column;overflow:hidden;padding:clamp(18px,3.5vw,32px);animation:transcriptEnter .24s ease-out}
.transcript-topbar{display:flex;align-items:flex-start;gap:18px;justify-content:space-between;padding-bottom:18px;border-bottom:1px solid var(--line)}
.transcript-heading{min-width:0}.transcript-heading h2{margin:7px 0 4px;font-size:clamp(20px,3vw,27px);letter-spacing:-.04em}.transcript-meta{max-width:72ch;overflow-wrap:anywhere}
.transcript-close{width:46px;height:46px;min-width:46px;padding:0;display:grid;place-items:center;border:1px solid var(--line);border-radius:50%;color:#fff;background:rgba(255,255,255,.08);transition:background .18s ease,border-color .18s ease,transform .18s ease}
.transcript-close:hover{background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.35);transform:rotate(90deg)}
.transcript-close .ph{font-size:23px;line-height:1}
.transcript-content{flex:1 1 auto;min-height:0;max-height:100%;overflow-x:hidden;overflow-y:auto;-webkit-overflow-scrolling:touch;overscroll-behavior-y:contain;touch-action:pan-y;scrollbar-gutter:stable;margin-top:18px;padding:20px;border:1px solid var(--line);border-radius:16px;background:rgba(0,0,0,.34);color:#e9e9ec;font-size:14px;line-height:1.85;white-space:pre-wrap;overflow-wrap:anywhere}
body.transcript-open{overflow:hidden}
@keyframes transcriptEnter{from{opacity:0;transform:translateY(12px) scale(.985)}to{opacity:1;transform:translateY(0) scale(1)}}
.plan{min-width:0;padding:19px;border:1px solid var(--line);border-radius:18px;background:#090909}.price{font-size:28px;font-weight:800;letter-spacing:-.05em;margin:8px 0}.modal{position:fixed;inset:0;background:rgba(0,0,0,.8);backdrop-filter:blur(12px);display:grid;place-items:center;overflow-y:auto;padding:max(12px,env(safe-area-inset-top)) 12px max(12px,env(safe-area-inset-bottom));z-index:5}.modalbox{width:min(430px,100%);max-height:calc(100dvh - 24px);overflow-y:auto;padding:24px}.hidden{display:none!important}.error{color:#ff9f9f}.success{color:#c9f7d2}.code{font:12px ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere;background:#080808;border:1px solid #333;border-radius:12px;padding:12px}
footer{padding:40px 0 55px;color:#777;text-align:center;font-size:12px}
@media(max-width:720px){.wrap{width:min(100% - 24px,1120px)}.grid{grid-template-columns:1fr}.hero{padding-top:48px}.panel{padding:17px}.top{min-height:66px}.row.mobilecol{align-items:stretch;flex-direction:column}.row.mobilecol .btn{width:100%}.jobhead{align-items:flex-start}.stat{padding:16px}.modalbox{padding:19px}}
@media(prefers-reduced-motion:reduce){.ambient-shot{animation:none;opacity:.22}.transcript-dialog{animation:none}.transcript-close{transition:none}}
 @media(max-width:480px){body{font-size:14px}.wrap{width:calc(100% - 20px)}.top{gap:8px}.brand{font-size:11px;letter-spacing:.11em;gap:7px}.brandmark{width:30px;height:30px;flex-basis:30px}.actions{gap:6px}.actions .btn{padding:9px 10px;font-size:12px}.hero h1{font-size:clamp(34px,11vw,48px)}.hero p{font-size:15px}.panel{padding:15px;border-radius:18px}.tabs{margin:16px 0}.tab{padding:9px 12px;font-size:12px}.job{padding:14px}.job-actions .btn{flex:1 1 120px}.jobhead .pill{max-width:100%}.modalbox{padding:16px}}
</style>
</head>
<body>
<div id="ambientBackdrop" aria-hidden="true"><div class="ambient-shot"></div><div class="ambient-shot"></div><div class="ambient-shot"></div></div>
<header class="wrap top">
  <div class="brand"><span class="brandmark">VH</span><span>VIDEO HEAR</span></div>
  <div class="actions" id="topActions"><button class="btn" onclick="showAuth('login')">Log in</button><button class="btn primary" onclick="showAuth('signup')">Create account</button></div>
</header>

<main class="wrap">
<section id="landing">
  <div class="hero">
    <div class="eyebrow">Audio intelligence infrastructure</div>
    <h1>Hear everything.<br><span style="color:#999">Keep every task moving.</span></h1>
    <p>Transcribe videos and audio, track every job independently, and reconnect whenever you need to — through the website, developer API or MCP.</p>
  </div>
  <div class="glass panel">
    <h2>Transcribe from a supported source</h2>
    <p class="muted">Use public media links from Vimeo, Dailymotion, TikTok, Instagram, Facebook, X, Reddit, Twitch, Rumble, PeerTube, SoundCloud, Bandcamp, Mixcloud, TED or Internet Archive. YouTube is not supported. Direct MP4, MOV, WebM, MP3, WAV and M4A media URLs are also accepted. Private, login-only or DRM-protected media may not be available.</p>
    <div class="row mobilecol" style="margin-top:16px"><input id="landingUrl" class="field grow" placeholder="Paste a supported video or audio URL"><button class="btn primary" onclick="startFromLanding()">Transcribe link</button></div>
    <div style="height:1px;background:var(--line);margin:18px 0"></div>
    <label class="small" for="landingFile">Or upload an audio/video file directly</label>
    <div class="row mobilecol" style="margin-top:8px"><input id="landingFile" type="file" class="field grow" accept="audio/*,video/*,.mp3,.wav,.m4a,.aac,.flac,.ogg,.opus,.mp4,.mov,.mkv,.webm,.avi,.m4v,.mpeg,.mpg,.3gp"><button class="btn" onclick="startUploadFromLanding()">Upload & transcribe</button></div>
    <p id="landingMessage" class="small" role="status" aria-live="polite">Sign in to submit. Once accepted, processing continues if you disconnect.</p>
  </div>
  <div class="grid">
    <div class="glass panel"><div class="eyebrow">Persistent jobs</div><h2>Disconnect without losing progress</h2><p class="muted">Every task receives a job ID and is stored in the database. Log in later and reconnect to it.</p></div>
    <div class="glass panel"><div class="eyebrow">Built for agents</div><h2>REST API + MCP</h2><p class="muted">Submit a job, receive its ID immediately, and poll until the transcript is ready.</p></div>
  </div>
</section>

<section id="dashboard" class="hidden">
  <div class="hero" style="padding:42px 0 22px;text-align:left">
    <div class="eyebrow">Workspace</div><h1 style="font-size:clamp(30px,5vw,46px);margin:8px 0">Your Video Hear</h1>
    <div class="row mobilecol"><div class="grow muted" id="userLine"></div><button class="btn" onclick="logout()">Log out</button></div>
  </div>
  <div class="grid" id="usageCards">
    <div class="stat"><span class="small">Monthly jobs used</span><strong id="usageCount">—</strong><div class="bar"><i id="usageBar"></i></div><div class="small" id="usageHint">Loading quota…</div></div>
    <div class="stat"><span class="small">Current plan</span><strong id="planName">—</strong><div class="small" id="planLimits">Loading limits…</div></div>
  </div>
  <nav class="tabs">
    <button class="tab active" data-tab="transcribe" onclick="switchTab('transcribe')">Transcribe</button>
    <button class="tab" data-tab="watermark" onclick="switchTab('watermark')">Watermark remover</button>
    <button class="tab" data-tab="images" onclick="switchTab('images')">Image downloader</button>
    <button class="tab" data-tab="jobs" onclick="switchTab('jobs')">My jobs</button>
    <button class="tab" data-tab="account" onclick="switchTab('account')">Account</button>
    <button class="tab" data-tab="developer" onclick="switchTab('developer')">Developer</button>
    <button class="tab" data-tab="billing" onclick="switchTab('billing')">Plans & billing</button>
  </nav>

  <section id="tab-transcribe" class="glass panel">
    <h2>New transcription</h2><p class="muted">Use public links from Vimeo, Dailymotion, TikTok, Instagram, Facebook, X, Reddit, Twitch, Rumble, PeerTube, SoundCloud, Bandcamp, Mixcloud, TED or Internet Archive. YouTube is not supported. Direct MP4, MOV, WebM, MP3, WAV and M4A media URLs are also accepted. Private, login-only or DRM-protected media may not work.</p>
    <label class="small">Supported video or audio URL</label><div class="row mobilecol" style="margin-top:7px"><input id="videoUrl" class="field grow" placeholder="Paste a public media URL (not YouTube)"><button class="btn primary" onclick="submitUrl()">Start job</button></div>
    <div style="height:1px;background:var(--line);margin:22px 0"></div>
    <label class="small" for="mediaFile">Upload video or audio directly</label><div class="row mobilecol" style="margin-top:7px"><input id="mediaFile" type="file" class="field grow" accept="audio/*,video/*,.mp3,.wav,.m4a,.aac,.flac,.ogg,.opus,.mp4,.mov,.mkv,.webm,.avi,.m4v,.mpeg,.mpg,.3gp"><button class="btn" onclick="submitUpload()">Upload & transcribe</button></div>
    <p class="small">Private, login-only and DRM-protected sources may not be accessible. Upload media you have permission to process.</p>
    <p id="submitMessage" class="small" style="margin-top:12px"></p>
  </section>

  <section id="tab-watermark" class="glass panel hidden">
    <div class="row mobilecol" style="align-items:flex-start">
      <div class="grow">
        <div class="eyebrow">Video editing</div>
        <h2>Watermark remover</h2>
        <p class="muted">Upload your video. Video Hear uses a compact AI detector to locate watermark overlays and a local AI inpainting model to reconstruct those pixels automatically.</p>
      </div>
      <div class="stat" style="min-width:170px">
        <span class="small">Your allowance</span>
        <strong id="watermarkUsageCount">—</strong>
        <div class="small" id="watermarkUsageHint">Checking your plan…</div>
      </div>
    </div>
    <label class="small" for="watermarkFile">Choose a video you own or are authorised to edit</label>
    <input id="watermarkFile" type="file" class="field" style="margin:7px 0 12px" accept="video/mp4,video/quicktime,video/x-matroska,video/webm,video/x-msvideo,.mp4,.m4v,.mov,.mkv,.webm,.avi,.mpeg,.mpg,.3gp" onchange="loadWatermarkPreview()">
    <div id="watermarkPreviewPanel" class="hidden">
      <video id="watermarkPreview" controls muted playsinline preload="metadata" style="display:block;width:100%;max-width:760px;max-height:420px;aspect-ratio:16/9;object-fit:contain;background:#080d0a;border-radius:14px;margin:12px auto"></video>
      <p class="small muted">Automatic local AI detection is enabled. No drawing, selecting or manual marking is required. Both models run on Video Hear's CPU servers; your video is not sent to a paid AI inference API.</p>
    </div>
    <label class="row" style="align-items:flex-start;gap:10px;margin:16px 0">
      <input id="watermarkRights" type="checkbox" style="width:auto;margin-top:3px" onchange="updateWatermarkSubmitState()">
      <span class="small">I own this video or have permission from the rights holder to remove its watermark(s).</span>
    </label>
    <button id="watermarkSubmit" class="btn primary" type="button" onclick="submitWatermarkRemoval()" disabled>Remove watermarks</button>
    <p id="watermarkMessage" class="small" role="status" aria-live="polite" style="margin-top:12px"></p>
    <div style="height:1px;background:var(--line);margin:20px 0"></div>
    <h3>Recent watermark removals</h3>
    <div id="watermarkJobsList"><p class="small muted">Your processed videos will appear here.</p></div>
    <p class="small muted" style="margin-top:14px">Free: one successful removal per UTC day. Pro: 100 per month. Scale: 500 per month. Completed files are kept for 7 days. Detection can miss unusual overlays, and visual artifacts may remain; output is re-encoded as MP4.</p>
    <p class="small muted">Model credits: <a href="https://huggingface.co/mnemic/watermarks_yolov8" target="_blank" rel="noopener">mnemic's YOLOv8 watermark detector</a> (CC BY 4.0, converted to ONNX) and <a href="https://huggingface.co/andraniksargsyan/migan" target="_blank" rel="noopener">MI-GAN by Picsart AI Research</a> (MIT). The models are bundled locally; no paid AI inference API is required.</p>
  </section>


  <section id="tab-images" class="glass panel hidden">
    <div class="eyebrow">Image retrieval</div><h2>Image downloader</h2>
    <p class="muted">Paste a public shared-page link or direct image URL. Video Hear finds publicly exposed images, previews them and prepares downloads.</p>
    <label class="small" for="imageSourceUrl">Image or shared-page link</label>
    <div class="row mobilecol" style="margin-top:7px"><input id="imageSourceUrl" class="field grow" type="url" placeholder="Paste a Meta AI, Facebook, Pinterest or image link"><button id="imageRetrieveButton" class="btn primary" type="button" onclick="retrieveImages()">Find images</button></div>
    <p class="small muted">Public pages only. Login-only or protected content cannot be accessed. Up to 10 images per page; 25 MB per image. Files are kept for 24 hours.</p>
    <p id="imageMessage" class="small" role="status" aria-live="polite"></p><div id="imageResults" class="grid"></div>
    <div style="height:1px;background:var(--line);margin:22px 0"></div>
    <div class="row mobilecol"><h3 class="grow">Recent image downloads</h3><button class="btn" type="button" onclick="loadRecentImages()">Refresh</button></div>
    <div id="recentImages" class="grid"><p class="small muted">Your retrieved images will appear here.</p></div>
  </section>

  <section id="tab-jobs" class="glass panel hidden">
    <div class="row mobilecol"><div class="grow"><h2>My jobs</h2><p class="muted">Jobs remain here when you sign out, close the app or reconnect from another device.</p></div><div class="row"><button class="btn" onclick="loadJobs()">Refresh</button><button class="btn danger" onclick="deleteHistory()">Delete history</button></div></div>
    <p id="jobsMessage" class="small" role="status" aria-live="polite"></p>
    <div id="jobsList"><p class="muted">Loading jobs…</p></div>
  </section>

  <section id="tab-account" class="glass panel hidden">
    <h2>Account details</h2><p class="muted">Your sign-in email and password controls.</p>
    <div class="grid" style="margin-top:16px">
      <div><label class="small" for="accountEmail">Email address</label><input id="accountEmail" class="field" type="email" readonly aria-readonly="true"></div>
      <div><label class="small" for="maskedPassword">Password</label><input id="maskedPassword" class="field" type="password" value="••••••••••••" readonly aria-readonly="true" autocomplete="off"><p class="small">Your existing password is hashed and cannot be viewed. You can change it below.</p></div>
    </div>
    <div style="height:1px;background:var(--line);margin:20px 0"></div>
    <h2>Change password</h2>
    <label class="small" for="currentPassword">Current password</label><input id="currentPassword" class="field" style="margin:6px 0 12px" type="password" autocomplete="current-password" placeholder="Enter current password">
    <label class="small" for="newPassword">New password (8+ characters)</label><input id="newPassword" class="field" style="margin:6px 0 12px" type="password" autocomplete="new-password" placeholder="Enter new password">
    <label class="small" for="confirmPassword">Confirm new password</label><input id="confirmPassword" class="field" style="margin:6px 0 12px" type="password" autocomplete="new-password" placeholder="Enter new password again">
    <button class="btn primary" onclick="changePassword()">Update password</button><p id="accountMessage" class="small" role="status" aria-live="polite"></p>
  </section>

  <section id="tab-developer" class="glass panel hidden">
    <h2>Developer access</h2><p class="muted">Use one API key for REST and MCP. Never expose a key in public client-side code.</p>
    <div class="code" id="endpointInfo"></div>
    <div class="row mobilecol" style="margin-top:14px"><input id="keyName" class="field grow" placeholder="API key name"><button class="btn primary" onclick="createKey()">Create API key</button></div>
    <div id="newKey" style="margin-top:12px"></div><div id="keysList" style="margin-top:12px"></div>
    <p class="small">REST: POST /v1/jobs, GET /v1/jobs/{job_id}, GET /v1/usage. MCP: /mcp/. Tools: hear_from_url, get_job_status, get_usage.</p>
  </section>

  <section id="tab-billing" class="glass panel hidden">
    <h2>Plans & billing</h2><p class="muted">Prices are monthly. Paid access is activated only after payment is verified by the provider.</p>
    <div class="row mobilecol" style="margin:14px 0"><label class="small" for="provider">Payment provider</label><select id="provider" class="field" style="max-width:260px"><option value="paystack">Paystack · NGN</option><option value="stripe">Stripe · USD</option></select></div>
    <p id="billingProviderHint" class="small" role="status" aria-live="polite">Checking connected payment providers…</p>
    <div class="grid">
      <article class="plan"><div class="eyebrow">Starter</div><h2>Free</h2><div class="price">$0</div><p class="small">5 jobs / month · 10 min maximum per job · 1 API key · 1 watermark removal / day</p><p class="small">No payment required.</p></article>
      <article class="plan"><div class="eyebrow">Most popular</div><h2>Pro</h2><div class="price" id="proPrice">Detecting price…</div><p class="small" id="proPlanLimits">100 jobs / month · 60 min max per job · 10 API keys · 3 queued or running job slots · 100 watermark removals / month</p><button id="proCheckoutButton" data-checkout-plan="pro" class="btn primary" style="width:100%" onclick="checkout('pro')" disabled>Choose Pro</button></article>
      <article class="plan"><div class="eyebrow">For teams</div><h2>Scale</h2><div class="price" id="scalePrice">Detecting price…</div><p class="small" id="scalePlanLimits">500 jobs / month · 180 min max per job · 25 API keys · 10 queued or running job slots · 500 watermark removals / month</p><button id="scaleCheckoutButton" data-checkout-plan="scale" class="btn primary" style="width:100%" onclick="checkout('scale')" disabled>Choose Scale</button></article>
      <p class="small muted" style="grid-column:1/-1">Your billing currency is selected automatically from your approximate connection country. Nigeria is billed in NGN; other supported countries are billed in USD. VPNs or network routing can affect country detection.</p>
    </div>
    <p id="billingMessage" class="small" style="margin-top:14px"></p>
    <button class="btn" onclick="cancelPlan()">Cancel subscription renewal</button>
  </section>
</section>
</main>

<div id="authModal" class="modal hidden">
  <div class="glass modalbox">
    <div class="row"><h2 class="grow" id="authHeading">Create account</h2><button class="transcript-close" type="button" aria-label="Close sign in dialog" onclick="hideAuth()"><i class="ph ph-x" aria-hidden="true"></i></button></div>
    <label class="small">Name</label><input id="authName" class="field" style="margin:5px 0 12px" placeholder="Your name">
    <label class="small">Email</label><input id="authEmail" class="field" style="margin:5px 0 12px" type="email" placeholder="you@example.com">
    <label class="small">Password (8+ characters)</label><input id="authPassword" class="field" style="margin:5px 0 12px" type="password" placeholder="Password">
    <button id="authSubmit" class="btn primary" style="width:100%" onclick="submitAuth()">Create account</button>
    <button class="btn" style="width:100%;margin-top:9px" onclick="toggleAuthMode()" id="authToggle">Already have an account? Log in</button>
    <p id="authMessage" class="small"></p>
  </div>
</div>

<div id="transcriptModal" class="transcript-modal hidden" aria-hidden="true">
  <div class="transcript-backdrop"></div>
  <section class="glass transcript-dialog" role="dialog" aria-modal="true" aria-labelledby="transcriptHeading">
    <div class="transcript-topbar">
      <div class="transcript-heading">
        <div class="eyebrow">Transcript viewer</div>
        <h2 id="transcriptHeading">Full transcript</h2>
        <p id="transcriptMeta" class="small transcript-meta"></p>
      </div>
      <button id="closeTranscriptButton" class="transcript-close" type="button" aria-label="Close transcript" onclick="closeTranscript()"><i class="ph ph-x" aria-hidden="true"></i></button>
    </div>
    <div id="transcriptContent" class="transcript-content" tabindex="0"></div>
  </section>
</div>

<footer class="wrap">Video Hear · Durable transcription jobs · REST API · Model Context Protocol</footer>

<script>
let token=localStorage.getItem('vh_token')||'',currentUser=null,authMode='signup',activeTab='transcribe',pollTimer=null,lastJobs=[],transcriptReturnFocus=null;
let watermarkPollTimer=null,watermarkPreviewObjectUrl=null,watermarkRemaining=0;
const $=id=>document.getElementById(id);
function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function notify(id,msg,cls=''){const el=$(id);if(el){el.textContent=msg;el.className='small '+cls;}}
async function api(path,options={}){const headers=Object.assign({},options.headers||{});if(token)headers.Authorization='Bearer '+token;if(!(options.body instanceof FormData)&&options.body!==undefined)headers['Content-Type']='application/json';const response=await fetch(path,{...options,headers});const data=await response.json().catch(()=>({detail:'Invalid server response'}));if(!response.ok)throw new Error(data.detail||`Request failed (${response.status})`);return data;}
function showAuth(mode){authMode=mode;$('authHeading').textContent=mode==='signup'?'Create account':'Welcome back';$('authSubmit').textContent=mode==='signup'?'Create account':'Log in';$('authToggle').textContent=mode==='signup'?'Already have an account? Log in':'Need an account? Sign up';$('authModal').classList.remove('hidden');}
function hideAuth(){$('authModal').classList.add('hidden');}
function toggleAuthMode(){showAuth(authMode==='signup'?'login':'signup');}
async function submitAuth(){const email=$('authEmail').value.trim(),password=$('authPassword').value,name=$('authName').value.trim();try{const path=authMode==='signup'?'/api/auth/signup':'/api/auth/login';const data=await api(path,{method:'POST',body:JSON.stringify({email,password,name})});token=data.token;localStorage.setItem('vh_token',token);hideAuth();await loadWorkspace();}catch(e){notify('authMessage',e.message,'error');}}
async function logout(){try{await api('/api/auth/logout',{method:'POST'});}catch(e){}localStorage.removeItem('vh_token');token='';currentUser=null;if(pollTimer)clearInterval(pollTimer);if(watermarkPollTimer)clearInterval(watermarkPollTimer);$('dashboard').classList.add('hidden');$('landing').classList.remove('hidden');$('topActions').classList.remove('hidden');}
async function loadWorkspace(){try{const me=await api('/api/auth/me');currentUser=me.user;$('landing').classList.add('hidden');$('dashboard').classList.remove('hidden');$('topActions').classList.add('hidden');$('userLine').textContent='Signed in as '+currentUser.email;$('accountEmail').value=currentUser.email;$('endpointInfo').textContent=`REST base: ${location.origin}/v1\nMCP endpoint: ${location.origin}/mcp/\nAuthentication: X-API-Key: vh_live_… or Authorization: Bearer vh_live_…\nSubmit: POST /v1/jobs  { "url": "https://…" }\nPoll: GET /v1/jobs/{job_id}\nLong poll: GET /v1/jobs/{job_id}/wait?after_progress=…&timeout=20\nUsage: GET /v1/usage`;await Promise.all([loadUsage(),loadJobs(),loadKeys(),loadBillingProviders(),loadWatermarkUsage(),loadWatermarkJobs()]);if(pollTimer)clearInterval(pollTimer);pollTimer=setInterval(()=>{if(token)refreshActiveJobs();},2800);checkPaystackReturn();}catch(e){token='';localStorage.removeItem('vh_token');$('landing').classList.remove('hidden');$('dashboard').classList.add('hidden');$('topActions').classList.remove('hidden');}}
function switchTab(name){activeTab=name;document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active',t.dataset.tab===name));['transcribe','watermark','images','jobs','account','developer','billing'].forEach(n=>$('tab-'+n).classList.toggle('hidden',n!==name));if(name==='jobs')loadJobs();if(name==='watermark'){loadWatermarkUsage();loadWatermarkJobs();}if(name==='images')loadRecentImages();}
function applyBillingPrices(data){
  const currency=data.currency;
  const prices=data.prices||{};
  if(!currency||!prices.pro||!prices.scale){
    $('proPrice').textContent='Price unavailable';
    $('scalePrice').textContent='Price unavailable';
    return;
  }
  const symbol=currency==='NGN'?'₦':'$';
  const format=(value)=>currency==='NGN'?Number(value).toLocaleString('en-NG'):Number(value).toLocaleString('en-US');
  $('proPrice').innerHTML=esc(symbol+format(prices.pro.amount))+' <span class="small">/ month</span>';
  $('scalePrice').innerHTML=esc(symbol+format(prices.scale.amount))+' <span class="small">/ month</span>';
}
async function loadBillingProviders(){
  try{
    const data=await api('/api/billing/providers');
    const select=$('provider');
    const buttons=document.querySelectorAll('[data-checkout-plan]');
    applyBillingPrices(data);
    select.innerHTML='';
    if(!data.country_detected){
      const option=document.createElement('option');option.value='';option.textContent='Country detection unavailable';select.appendChild(option);
      select.disabled=true;buttons.forEach(button=>button.disabled=true);
      $('billingProviderHint').textContent=data.message||'We could not verify your country. Refresh and try again.';
      $('billingProviderHint').className='small error';
      $('proPrice').textContent='Unavailable';$('scalePrice').textContent='Unavailable';
      return;
    }
    if(data.providers&&data.providers.length){
      data.providers.forEach(p=>{const option=document.createElement('option');option.value=p.id;option.textContent=p.label;select.appendChild(option);});
      select.value=data.default_provider||data.providers[0].id;select.disabled=data.providers.length<2;
      buttons.forEach(button=>button.disabled=false);
      $('billingProviderHint').textContent=data.message+' Payment provider connected. Paid access is activated only after server-side payment verification.';
      $('billingProviderHint').className='small success';
    }else{
      const option=document.createElement('option');option.value='';option.textContent='No live payment provider configured';select.appendChild(option);
      select.disabled=true;buttons.forEach(button=>button.disabled=true);
      $('billingProviderHint').textContent=data.message;
      $('billingProviderHint').className='small error';
    }
  }catch(e){
    $('billingProviderHint').textContent='Could not check payment provider configuration: '+e.message;
    $('billingProviderHint').className='small error';
    document.querySelectorAll('[data-checkout-plan]').forEach(button=>button.disabled=true);
  }
}
async function loadUsage(){try{const u=await api('/api/billing/usage');$('usageCount').textContent=`${u.used} / ${u.limit}`;$('usageBar').style.width=u.percent+'%';$('usageHint').textContent=`${u.remaining} jobs available · ${u.reserved} queued or processing · ${u.minutes_processed} media minutes processed this month`;$('planName').textContent=u.plan.toUpperCase();$('planLimits').textContent=`${u.max_minutes_per_job} min max per job · ${u.job_slots} queued/running job slots · ${u.api_key_limit} API keys`;}catch(e){notify('submitMessage',e.message,'error');}}

function imageCardMarkup(item){
 const name=esc(item.filename||'Retrieved image'),size=(Number(item.size_bytes||0)/1024/1024).toFixed(2)+' MB';
 return '<article class="job image-card" data-image-id="'+esc(item.id||'')+'"><img src="'+esc(item.preview_url||'')+'" alt="'+name+'" loading="lazy" style="width:100%;max-height:340px;object-fit:contain;background:#101712;border-radius:12px"><div class="jobhead" style="margin-top:10px"><div class="grow"><b>'+name+'</b><div class="small">'+size+'</div></div></div><div class="row"><a class="btn primary" href="'+esc(item.download_url||'')+'" download="'+name+'">Download image</a><button class="btn" type="button" onclick="deleteImage(\''+esc(item.id||'')+'\')">Delete permanently</button></div></article>';
}
async function retrieveImages(){
 const url=$('imageSourceUrl').value.trim();if(!url)return notify('imageMessage','Paste a public webpage or image URL first.','error');
 const button=$('imageRetrieveButton');button.disabled=true;button.textContent='Finding images…';$('imageResults').innerHTML='';
 notify('imageMessage','Checking the page and retrieving available images…');
 try{
  const data=await api('/api/images/retrieve',{method:'POST',body:JSON.stringify({url})});
  $('imageResults').innerHTML=(data.images||[]).map(imageCardMarkup).join('');
  notify('imageMessage',data.message+' Preview and download are ready.','success');await loadRecentImages();
 }catch(e){notify('imageMessage',e.message,'error');}
 finally{button.disabled=false;button.textContent='Find images';}
}
async function loadRecentImages(){
 try{const data=await api('/api/images/recent');$('recentImages').innerHTML=(data.images||[]).map(imageCardMarkup).join('')||'<p class="small muted">No retrieved images yet.</p>';}
 catch(e){$('recentImages').textContent=e.message;}
}
async function deleteImage(imageId){
 if(!imageId||!confirm('Permanently delete this image from Video Hear? This cannot be undone.'))return;
 try{
  await api('/api/images/'+encodeURIComponent(imageId),{method:'DELETE'});
  document.querySelectorAll('.image-card').forEach(card=>{if(card.dataset.imageId===imageId)card.remove();});
  await loadRecentImages();
  notify('imageMessage','Image permanently deleted.','success');
 }catch(e){notify('imageMessage','Delete failed: '+e.message,'error');}
}

async function loadWatermarkUsage(){
  try{
    const data=await api('/api/watermark/usage');
    $('watermarkUsageCount').textContent=data.used+' / '+data.limit;
    watermarkRemaining=Number(data.remaining||0);
    $('watermarkUsageHint').textContent=data.plan==='free'?'Free · resets '+data.reset_label:data.plan.toUpperCase()+' · '+data.period;
    updateWatermarkSubmitState();
  }catch(e){$('watermarkUsageHint').textContent=e.message;}
}
function loadWatermarkPreview(){
  const file=$('watermarkFile').files[0],video=$('watermarkPreview');
  if(watermarkPreviewObjectUrl)URL.revokeObjectURL(watermarkPreviewObjectUrl);
  if(!file){
    video.removeAttribute('src');
    $('watermarkPreviewPanel').classList.add('hidden');
    updateWatermarkSubmitState();
    return;
  }
  watermarkPreviewObjectUrl=URL.createObjectURL(file);
  video.src=watermarkPreviewObjectUrl;
  $('watermarkPreviewPanel').classList.remove('hidden');
  video.onloadedmetadata=()=>{video.style.aspectRatio=video.videoWidth+' / '+video.videoHeight;};
  video.onerror=()=>notify('watermarkMessage','This browser cannot preview the selected format. The server may still be able to process it.','error');
  updateWatermarkSubmitState();
}
function updateWatermarkSubmitState(){
  const file=$('watermarkFile')&&$('watermarkFile').files[0];
  const agreed=$('watermarkRights')&&$('watermarkRights').checked;
  const valid=!!(file&&agreed&&watermarkRemaining>0);
  if($('watermarkSubmit'))$('watermarkSubmit').disabled=!valid;
}
async function loadWatermarkJobs(){
  try{
    const data=await api('/api/watermark/jobs');
    const jobs=data.jobs||[];
    $('watermarkJobsList').innerHTML=jobs.length?jobs.map(j=>{
      const id=esc(j.job_id),name=esc(j.filename||'Video');
      const state=esc(j.status)+' · '+Number(j.progress||0).toFixed(0)+'%';
      let controls='';
      if(j.status==='completed'&&j.download_available)controls+='<button class="btn primary" type="button" onclick="downloadWatermarkJob(\''+id+'\')">Download cleaned video</button>';
      if(['queued','processing','uploading'].includes(j.status))controls+='<button class="btn danger" type="button" onclick="cancelWatermarkJob(\''+id+'\')">Cancel</button>';
      if(['completed','failed','cancelled','expired'].includes(j.status))controls+='<button class="btn" type="button" onclick="deleteWatermarkJob(\''+id+'\')">Delete</button>';
      return '<div class="job" style="margin:10px 0"><div class="jobhead"><div class="grow"><b>'+name+'</b><div class="small">'+esc(j.progress_message||'')+'</div></div><span class="pill status">'+state+'</span></div>'+(j.error?'<p class="small error">'+esc(j.error)+'</p>':'')+'<div class="row job-actions">'+controls+'</div></div>';
    }).join(''):'<p class="small muted">No watermark removals yet.</p>';
    const active=jobs.some(j=>['uploading','queued','processing'].includes(j.status));
    if(active&&!watermarkPollTimer)watermarkPollTimer=setInterval(()=>{loadWatermarkJobs();loadWatermarkUsage();},2500);
    if(!active&&watermarkPollTimer){clearInterval(watermarkPollTimer);watermarkPollTimer=null;}
  }catch(e){$('watermarkJobsList').textContent=e.message;}
}
async function downloadWatermarkJob(id){
  try{
    const data=await api('/api/watermark/jobs/'+encodeURIComponent(id)+'/download-access');
    const link=document.createElement('a');link.href=data.download_url;link.download='watermark_removed.mp4';
    document.body.appendChild(link);link.click();link.remove();
  }catch(e){notify('watermarkMessage',e.message,'error');}
}
async function cancelWatermarkJob(id){
  try{await api('/api/watermark/jobs/'+encodeURIComponent(id)+'/cancel',{method:'POST'});await loadWatermarkJobs();}
  catch(e){notify('watermarkMessage',e.message,'error');}
}
async function deleteWatermarkJob(id){
  if(!confirm('Delete this watermark-removal result and its stored video?'))return;
  try{await api('/api/watermark/jobs/'+encodeURIComponent(id),{method:'DELETE'});await loadWatermarkJobs();await loadWatermarkUsage();}
  catch(e){notify('watermarkMessage',e.message,'error');}
}
async function pollWatermarkJob(id){
  const check=async()=>{
    try{
      const job=await api('/api/watermark/jobs/'+encodeURIComponent(id));
      notify('watermarkMessage',job.progress_message+' · '+Number(job.progress||0).toFixed(0)+'%');
      await loadWatermarkJobs();await loadWatermarkUsage();
      if(job.status==='completed')notify('watermarkMessage','Watermark removal completed. Download your cleaned MP4 below.','success');
      else if(job.status==='failed')notify('watermarkMessage',job.error||'Watermark removal failed.','error');
    }catch(e){notify('watermarkMessage',e.message,'error');}
  };
  await check();
  if(!watermarkPollTimer)watermarkPollTimer=setInterval(()=>{loadWatermarkJobs();loadWatermarkUsage();},2500);
}
async function submitWatermarkRemoval(){
  const file=$('watermarkFile').files[0];
  if(!file)return notify('watermarkMessage','Choose a video first.','error');
  if(!$('watermarkRights').checked)return notify('watermarkMessage','Confirm that you own or are authorised to edit this video.','error');
  const body=new FormData();body.append('file',file);
  body.append('rights_confirmed','true');
  const button=$('watermarkSubmit');button.disabled=true;button.textContent='Uploading video…';
  notify('watermarkMessage','Uploading video. Automatic watermark detection will run on the server…');
  try{
    const data=await api('/api/watermark/remove',{method:'POST',body});
    notify('watermarkMessage','Upload complete. Watermark removal is queued.','success');
    await loadWatermarkUsage();await loadWatermarkJobs();button.textContent='Remove watermarks';updateWatermarkSubmitState();
    pollWatermarkJob(data.job_id);
  }catch(e){notify('watermarkMessage',e.message,'error');button.textContent='Remove watermarks';updateWatermarkSubmitState();}
}
async function startFromLanding(){const url=$('landingUrl').value.trim();if(!url)return notify('landingMessage','Paste a supported public media URL first.','error');if(!token){showAuth('signup');$('authMessage').textContent='Create an account to submit this job. Your task will continue on the server.';return;}await loadWorkspace();$('videoUrl').value=url;switchTab('transcribe');await submitUrl();}
async function startUploadFromLanding(){const file=$('landingFile').files[0];if(!file)return notify('landingMessage','Choose a video or audio file first.','error');if(!token){showAuth('signup');$('authMessage').textContent='Create an account to upload and transcribe this file. Your selected file will remain on this page while you sign in.';return;}await loadWorkspace();switchTab('transcribe');await submitUpload(file);}
async function submitUrl(){const url=$('videoUrl').value.trim();if(!url)return notify('submitMessage','Paste a URL first.','error');$('submitMessage').textContent='Submitting job…';try{const data=await api('/api/transcribe/url',{method:'POST',body:JSON.stringify({url})});notify('submitMessage',`Accepted · Job ID ${data.job_id}. You can close this page; the server will keep processing.`,'success');switchTab('jobs');await loadJobs();await loadUsage();}catch(e){notify('submitMessage',e.message,'error');}}
async function submitUpload(sourceFile){const file=sourceFile||$('mediaFile').files[0];if(!file)return notify('submitMessage','Choose an audio or video file.','error');const body=new FormData();body.append('file',file);notify('submitMessage','Uploading media…');try{const data=await api('/api/transcribe/upload',{method:'POST',body});notify('submitMessage',`Upload accepted · Job ID ${data.job_id}. Processing continues after you disconnect.`,'success');switchTab('jobs');await loadJobs();await loadUsage();}catch(e){notify('submitMessage',e.message,'error');}}
function renderJob(j){const terminal=['completed','failed','cancelled'].includes(j.status);const progress=Number(j.progress||0).toFixed(1);const title=esc(j.url||j.filename||'Media job');const text=j.transcript?'<button class="btn transcript-trigger" type="button" onclick="openTranscript(\''+esc(j.id)+'\')"><i class="ph ph-text-align-left" aria-hidden="true"></i><span>View full transcript</span></button>':'';const segs=(j.segments||[]).slice(0,5).map(s=>'<div class="small">'+Number(s.start).toFixed(1)+'s–'+Number(s.end).toFixed(1)+'s · '+esc(s.text)+'</div>').join('');const actions=terminal?'<button class="btn danger" onclick="deleteJob(\''+esc(j.id)+'\')">Delete job</button>':(j.cancel_requested?'<button class="btn" disabled>Cancellation requested</button>':'<button class="btn danger" onclick="cancelJob(\''+esc(j.id)+'\')">Cancel job</button>');const media=j.media_available&&j.media_url?'<section class="job-media"><div class="small">Downloaded video</div><video data-media-player="'+esc(j.id)+'" controls playsinline preload="metadata" style="display:block;width:100%;max-height:420px;aspect-ratio:16/9;object-fit:contain;background:#080d0a;border-radius:14px;margin:9px 0"></video><a class="btn" data-media-download="'+esc(j.id)+'" href="#" download>Download video</a></section>':'';return '<article class="job" data-id="'+esc(j.id)+'"><div class="jobhead"><div class="grow"><b>'+title+'</b><div class="small">'+esc(j.progress_message||j.stage||'')+'</div></div><span class="pill status">'+esc(j.status)+(j.cancel_requested?' · cancelling':'')+' · '+progress+'%</span></div><div class="bar" style="margin-top:12px"><i style="width:'+progress+'%"></i></div><div class="row job-actions"><button class="btn" onclick="reconnectJob(\''+esc(j.id)+'\')">Refresh status</button>'+actions+'</div>'+(j.error?'<p class="error small">'+esc(j.error)+'</p>':'')+media+segs+text+'</article>';}
function openTranscript(jobId){const job=lastJobs.find(item=>item.id===jobId);if(!job||typeof job.transcript!=='string'||!job.transcript)return;transcriptReturnFocus=document.activeElement;$('transcriptHeading').textContent='Full transcript';$('transcriptMeta').textContent=job.url||job.filename||'Completed media';$('transcriptContent').textContent=job.transcript;const modal=$('transcriptModal');modal.classList.remove('hidden');modal.setAttribute('aria-hidden','false');document.body.classList.add('transcript-open');$('closeTranscriptButton').focus();}
function closeTranscript(){const modal=$('transcriptModal');if(modal.classList.contains('hidden'))return;modal.classList.add('hidden');modal.setAttribute('aria-hidden','true');document.body.classList.remove('transcript-open');if(transcriptReturnFocus&&document.contains(transcriptReturnFocus))transcriptReturnFocus.focus();transcriptReturnFocus=null;}
const mediaAccessCache=new Map(),mediaAccessPending=new Set();
function jobRenderSignature(j){return JSON.stringify([j.status,j.progress,j.progress_message,j.stage,j.cancel_requested,j.error,!!j.media_available,j.media_url,j.segments||[],j.transcript||'']);}
async function ensureMediaAccess(jobId){
  if(mediaAccessCache.has(jobId)){applyMediaAccess(jobId,mediaAccessCache.get(jobId));return;}
  if(mediaAccessPending.has(jobId))return;
  mediaAccessPending.add(jobId);
  try{
    const access=await api('/api/jobs/'+encodeURIComponent(jobId)+'/media-access');
    mediaAccessCache.set(jobId,access);
    applyMediaAccess(jobId,access);
  }catch(e){
    const card=[...$('jobsList').querySelectorAll('.job[data-id]')].find(el=>el.dataset.id===jobId);
    const note=card&&card.querySelector('.job-media .small');
    if(note)note.textContent='Video unavailable: '+e.message;
  }finally{mediaAccessPending.delete(jobId);}
}
function applyMediaAccess(jobId,access){
  const card=[...$('jobsList').querySelectorAll('.job[data-id]')].find(el=>el.dataset.id===jobId);
  if(!card)return;
  const player=card.querySelector('video[data-media-player]');
  const download=card.querySelector('a[data-media-download]');
  if(player&&player.dataset.mediaReady!=='1'){
    player.src=access.media_url;
    player.dataset.mediaReady='1';
    player.load();
  }
  if(download)download.href=access.download_url;
}
function renderJobsList(){
  const root=$('jobsList');
  if(!lastJobs.length){root.innerHTML='<p class="muted">No jobs yet. Start a transcription above.</p>';return;}
  const existing=new Map([...root.querySelectorAll(':scope > .job[data-id]')].map(el=>[el.dataset.id,el]));
  const keep=new Set();
  lastJobs.forEach((j,index)=>{
    const id=String(j.id);
    const signature=jobRenderSignature(j);
    let card=existing.get(id);
    if(!card||card.dataset.renderSignature!==signature){
      // Completed video cards are deliberately left in place across polls so the
      // browser's active media element and playback position are never reset.
      if(!(card&&card.querySelector('video[data-media-player]'))){
        const holder=document.createElement('div');
        holder.innerHTML=renderJob(j).trim();
        const next=holder.firstElementChild;
        next.dataset.renderSignature=signature;
        if(card)card.replaceWith(next);
        else root.insertBefore(next,root.children[index]||null);
        card=next;
      }else{
        card.dataset.renderSignature=signature;
      }
    }
    keep.add(id);
    const target=root.children[index];
    if(card&&card.parentNode===root&&card!==target){
      const player=card.querySelector('video[data-media-player]');
      if(!player||player.paused)root.insertBefore(card,target||null);
    }
    if(j.media_available)ensureMediaAccess(id);
  });
  [...root.querySelectorAll(':scope > .job[data-id]')].forEach(card=>{
    if(!keep.has(card.dataset.id))card.remove();
  });
  [...root.children].forEach(child=>{
    if(!child.matches('.job[data-id]'))child.remove();
  });
}
async function loadJobs(){try{const data=await api('/api/jobs');lastJobs=data.jobs||[];renderJobsList();}catch(e){$('jobsList').textContent=e.message;}}
async function refreshActiveJobs(){try{const data=await api('/api/jobs');lastJobs=data.jobs||[];renderJobsList();}catch(e){}}
async function reconnectJob(id){try{const j=await api('/api/jobs/'+encodeURIComponent(id));const index=lastJobs.findIndex(x=>x.id===id);if(index>=0)lastJobs[index]=j;else lastJobs.unshift(j);renderJobsList();notify('jobsMessage','Reconnected to job '+id+' · '+j.status+' · '+Number(j.progress).toFixed(1)+'%','success');switchTab('jobs');}catch(e){notify('submitMessage',e.message,'error');}}
async function cancelJob(id){if(!confirm('Cancel this transcription job? A running job will stop at the next safe processing checkpoint.'))return;try{const d=await api('/api/jobs/'+encodeURIComponent(id)+'/cancel',{method:'POST'});notify('jobsMessage',d.status==='cancelled'?'Job cancelled.':'Cancellation requested. The worker is stopping safely.','success');await loadJobs();await loadUsage();}catch(e){notify('submitMessage',e.message,'error');}}
async function deleteJob(id){if(!confirm('Permanently delete this job and its stored media/transcript?'))return;try{await api('/api/jobs/'+encodeURIComponent(id),{method:'DELETE'});notify('jobsMessage','Job deleted.','success');await loadJobs();}catch(e){notify('submitMessage',e.message,'error');}}
async function deleteHistory(){if(!confirm('Permanently delete all completed, failed and cancelled jobs in your history? Active jobs will be kept.'))return;try{const d=await api('/api/jobs/history',{method:'DELETE'});notify('jobsMessage',d.deleted+' history item(s) deleted. '+d.active_preserved+' active job(s) kept.','success');await loadJobs();}catch(e){notify('submitMessage',e.message,'error');}}
async function changePassword(){const current=$('currentPassword').value,newValue=$('newPassword').value,confirmValue=$('confirmPassword').value;if(!current||!newValue)return notify('accountMessage','Enter your current and new password.','error');if(newValue!==confirmValue)return notify('accountMessage','The new passwords do not match.','error');try{const d=await api('/api/auth/password',{method:'POST',body:JSON.stringify({current_password:current,new_password:newValue})});if(d.token){token=d.token;localStorage.setItem('vh_token',token);}['currentPassword','newPassword','confirmPassword'].forEach(id=>$(id).value='');notify('accountMessage','Password updated successfully.','success');}catch(e){notify('accountMessage',e.message,'error');}}
async function loadKeys(){try{const data=await api('/api/keys');$('keysList').innerHTML=(data.keys||[]).map(k=>`<div class="job row"><div class="grow"><b>${esc(k.name)}</b><div class="small">${esc(k.prefix||'')} · ${k.revoked?'Revoked':'Active'}</div></div>${k.revoked?'':`<button class="btn" onclick="revokeKey('${esc(k.id)}')">Revoke</button>`}</div>`).join('')||'<p class="small">No API keys created.</p>';}catch(e){$('keysList').textContent=e.message;}}
async function createKey(){try{const data=await api('/api/keys',{method:'POST',body:JSON.stringify({name:$('keyName').value.trim()||'Default Key'})});$('newKey').innerHTML=`<div class="code"><b>Copy this key now. It will not be shown again:</b><br>${esc(data.key)}<br><button class="btn" style="margin-top:9px" onclick="navigator.clipboard.writeText('${esc(data.key)}')">Copy key</button></div>`;loadKeys();}catch(e){$('newKey').textContent=e.message;}}
async function revokeKey(id){if(!confirm('Revoke this API key?'))return;try{await api('/api/keys/'+id,{method:'DELETE'});loadKeys();}catch(e){alert(e.message);}}
async function checkout(plan){const provider=$('provider').value;if(!provider)return notify('billingMessage','No payment provider is connected yet.','error');notify('billingMessage','Creating secure checkout…');try{const data=await api('/api/billing/checkout',{method:'POST',body:JSON.stringify({plan,provider})});location.href=data.checkout_url;}catch(e){notify('billingMessage',e.message,'error');}}
async function cancelPlan(){if(!confirm('Request cancellation of subscription renewal?'))return;try{const d=await api('/api/billing/cancel',{method:'POST'});notify('billingMessage',d.cancel_at_period_end?'Cancellation scheduled at the end of the billing period.':'Cancellation requested.','success');}catch(e){notify('billingMessage',e.message,'error');}}
async function checkPaystackReturn(){const params=new URLSearchParams(location.search);try{if(params.get('billing')==='paystack'&&params.get('reference')){const data=await api('/api/billing/verify/paystack/'+encodeURIComponent(params.get('reference')),{method:'POST'});notify('billingMessage',`Payment verified. ${data.plan.toUpperCase()} is active.`,'success');history.replaceState({},'',location.pathname);await loadUsage();}else if(params.get('billing')==='success'&&params.get('session_id')){const data=await api('/api/billing/verify/stripe/'+encodeURIComponent(params.get('session_id')),{method:'POST'});notify('billingMessage',`Payment verified. ${data.plan.toUpperCase()} is active.`,'success');history.replaceState({},'',location.pathname);await loadUsage();}}catch(e){notify('billingMessage',e.message,'error');}}
if(token)loadWorkspace();
</script>
</body>
</html>
INDEX_HTML_EOF

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=8)"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
