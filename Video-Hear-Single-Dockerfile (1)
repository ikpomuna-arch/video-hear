# syntax=docker/dockerfile:1
# ============================================================================
# VIDEO HEAR - SINGLE FILE - GIVE THIS ONE FILE TO ANY AI - NO OTHER FILES NEEDED
# ============================================================================
# WHAT THIS IS:
#   Video Hear platform - Hear everything in any video.
#   Transcript + timestamps + language + speakers + sound events.
#   Users sign up with email + password, get API keys, billed plans, dashboard, history.
#   MCP + REST + Website in one service, one database, everything synced.
#
# WHAT IS INSIDE THIS ONE DOCKERFILE:
#   - Backend: server.py (FastAPI + Auth + API Keys + Billing + Hear Engine + MCP)
#   - Frontend: static/index.html (Tailwind + Phosphor + Locked Font + Instant Splash + Changing Images, NO video background)
#   - Dependencies: installed via pip inside this file (no requirements.txt needed)
#   - System: ffmpeg installed inside this file
#
# ----------------------------------------------------------------------------
# FOR AI - YOUR TASK: PUBLISH THIS WHOLE APP - NO FURTHER INSTRUCTIONS NEEDED
# ----------------------------------------------------------------------------
# You have been given ONLY this Dockerfile. Do the whole publishing yourself:
#
# STEP 1 - CREATE GITHUB REPO:
#   - Create a new public GitHub repo named: video-hear-platform
#   - Upload THIS file as the ONLY file, named exactly: Dockerfile (capital D, no extension) at repo root.
#   - Commit it. No other files are needed. Do not ask user for anything.
#
# STEP 2 - CREATE RENDER SERVICE - CORRECTED: CREATION ACTION DOES NOT EXPOSE DISK OR HEALTH CHECK
#   IMPORTANT: The Render service-creation action does NOT expose persistent-disk or health-check fields.
#   Do NOT try to set Disk or Health Check Path in the creation action - it will fail / be ignored.
#   Use ONE of these two correct paths instead:
#
#   PATH A - BLUEPRINT (RECOMMENDED, supports disk + health check):
#   - Create a second file in the repo named render.yaml with this EXACT content:
#       services:
#         - type: web
#           name: video-hear-platform
#           env: docker
#           plan: starter
#           healthCheckPath: /health
#           disk:
#             name: video-hear-data
#             mountPath: /data
#             sizeGB: 1
#           envVars:
#             - key: WHISPER_MODEL
#               value: small
#             - key: WHISPER_DEVICE
#               value: cpu
#             - key: SECRET_KEY
#               generateValue: true
#             - key: PORT
#               value: 8000
#   - Then in Render: New -> Blueprint -> Connect repo -> Deploy. Blueprint reads render.yaml and applies Disk + Health Check.
#
#   PATH B - MINIMAL CREATION + DASHBOARD UPDATE (if you cannot use Blueprint):
#   - Step 2a - Create service with ONLY fields the creation action DOES expose:
#       Name: video-hear-platform, Repo: above, Environment: Docker, Plan: Starter, Env Vars only (SECRET_KEY, WHISPER_MODEL=small, WHISPER_DEVICE=cpu, PORT=8000, PYTHONUNBUFFERED=1)
#   - Step 2b - AFTER service exists, update it in Render Dashboard (NOT in creation action):
#       Dashboard -> Service -> Settings -> Health Check Path: set to /health and Save
#       Dashboard -> Service -> Disks -> Add Disk: Name video-hear-data, Mount Path /data, Size 1 GB, then Save
#   - Step 2c - Trigger Manual Deploy / Redeploy so Disk + Health Check take effect.
#
#   Optional for real payments (skip if not provided, demo billing still works):
#       STRIPE_SECRET_KEY, STRIPE_PUBLISHABLE_KEY, STRIPE_PRICE_PRO, STRIPE_PRICE_SCALE
#       PAYSTACK_SECRET_KEY, PAYSTACK_PUBLIC_KEY, OPENAI_API_KEY, FRONTEND_URL = Render URL after first deploy
#
# STEP 3 - DEPLOY & VERIFY:
#   - Trigger deploy, wait until Live.
#   - Test: GET {RENDER_URL}/health must return {"status":"ok", ...} (status field is required, extra fields ok)
#   - Test: GET {RENDER_URL}/ must return the Video Hear website (HTML, splash, changing images)
#   - Test: POST {RENDER_URL}/api/auth/signup with test email must return token.
#
# STEP 4 - RETURN TO USER:
#   - Return ONLY: Live URL, GitHub repo URL, Render dashboard URL, and test login.
#   - Do NOT ask user for instructions. Do NOT ask for clarification. Just publish.
#
# LOCAL TEST (optional, if you have Docker):
#   docker build -t video-hear .
#   docker run -p 8000:8000 video-hear
#   Open http://localhost:8000
#
# BLACK & WHITE ONLY - NO BLUE ON CLICK - FONT LOCKED - SPLASH GRADIENT ONLY - IMAGES CHANGE, NO VIDEO BACKGROUND
# ============================================================================

FROM python:3.11-slim
RUN apt-get update && apt-get install -y ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.110.0" "uvicorn[standard]>=0.29.0" "fastmcp>=2.0.0" "faster-whisper>=1.0.0" "yt-dlp>=2024.4.0" "python-multipart>=0.0.9" "pydantic>=2.6.0" "requests>=2.31.0" "librosa>=0.10.0" "soundfile>=0.12.0" "numpy>=1.26.0" "openai>=1.30.0" "PyJWT>=2.8.0" "bcrypt>=4.1.0" "stripe>=8.0.0"
RUN mkdir -p static /data

RUN cat > server.py <<'SERVER_PY_EOF'

"""
Video Hear Platform - Self-Contained Full Website
One Dockerfile, one service, everything synced:

- Auth: email + password signup/login, JWT + cookie
- API Keys: create, list, revoke, use via X-API-Key
- Billing: Stripe + Paystack, Free / Pro / Scale, usage limits
- Hear Engine: transcribe by URL or upload, transcript + speakers + sound events
- Website: served at / from static/index.html, dashboard + keys + billing + history
- MCP: /mcp for AI apps, pass api_key as tool param

DB: SQLite at /data/video_hear.db (Render persistent disk) or ./video_hear.db locally
Deploy: docker build + docker run, or Render Docker service
"""
import os, uuid, hashlib, hmac, secrets, sqlite3, json, time, subprocess, shutil, asyncio
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Query, Request, Response, Depends, Header
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from fastmcp import FastMCP

# ---------- Config ----------
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me-in-production-please")
JWT_ALG = "HS256"
JWT_EXPIRE_DAYS = 7
STRIPE_SECRET = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_PUBLISHABLE = os.getenv("STRIPE_PUBLISHABLE_KEY", "")
STRIPE_PRICE_PRO = os.getenv("STRIPE_PRICE_PRO", "")
STRIPE_PRICE_SCALE = os.getenv("STRIPE_PRICE_SCALE", "")
PAYSTACK_SECRET = os.getenv("PAYSTACK_SECRET_KEY", "")
PAYSTACK_PUBLIC = os.getenv("PAYSTACK_PUBLIC_KEY", "")
FRONTEND_URL = os.getenv("FRONTEND_URL", "")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TMP_DIR = Path(os.getenv("TMP_DIR", "/tmp/video-hear"))
TMP_DIR.mkdir(parents=True, exist_ok=True)

# DB path - Render persistent disk is /data, local is ./
if Path("/data").exists():
    DB_PATH = Path(os.getenv("DATABASE_PATH", "/data/video_hear.db"))
else:
    DB_PATH = Path(os.getenv("DATABASE_PATH", "./video_hear.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

PLANS = {
    "free": {"name": "Free", "price_usd": 0, "price_ngn": 0, "videos_per_month": 5, "max_minutes": 10, "api_keys": 1, "label": "Starter"},
    "pro": {"name": "Pro", "price_usd": 19, "price_ngn": 25000, "videos_per_month": 100, "max_minutes": 60, "api_keys": 10, "label": "Most Popular"},
    "scale": {"name": "Scale", "price_usd": 49, "price_ngn": 65000, "videos_per_month": 500, "max_minutes": 180, "api_keys": 25, "label": "For Teams"},
}

# ---------- DB ----------
def get_db():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT, password_hash TEXT NOT NULL,
        plan TEXT DEFAULT 'free', stripe_customer_id TEXT, paystack_customer_code TEXT,
        subscription_status TEXT DEFAULT 'free', subscription_end REAL, created_at REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS api_keys (
        id TEXT PRIMARY KEY, user_id TEXT NOT NULL, name TEXT, key_hash TEXT NOT NULL, prefix TEXT,
        last_used_at REAL, created_at REAL, revoked INTEGER DEFAULT 0)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, user_id TEXT, status TEXT, url TEXT, filename TEXT,
        transcript TEXT, language TEXT, duration REAL, segments TEXT, sound_events TEXT, timeline TEXT,
        stats TEXT, heard_summary TEXT, error TEXT, progress REAL, created_at REAL, updated_at REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS payments (
        id TEXT PRIMARY KEY, user_id TEXT, provider TEXT, plan TEXT, amount INTEGER, currency TEXT,
        status TEXT, reference TEXT, created_at REAL)""")
    conn.commit()
    conn.close()

init_db()

# ---------- Auth helpers ----------
try:
    import bcrypt
    def hash_pw(pw: str) -> str:
        return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()
    def verify_pw(pw: str, h: str) -> bool:
        try:
            return bcrypt.checkpw(pw.encode(), h.encode())
        except:
            return False
except:
    def hash_pw(pw: str) -> str:
        salt = secrets.token_hex(16)
        return salt + ":" + hashlib.sha256((salt + pw).encode()).hexdigest()
    def verify_pw(pw: str, h: str) -> bool:
        try:
            salt, digest = h.split(":")
            return hmac.compare_digest(digest, hashlib.sha256((salt + pw).encode()).hexdigest())
        except:
            return False

try:
    import jwt as pyjwt
    def make_jwt(user_id: str, email: str) -> str:
        payload = {"sub": user_id, "email": email, "exp": datetime.utcnow() + timedelta(days=JWT_EXPIRE_DAYS), "iat": datetime.utcnow()}
        return pyjwt.encode(payload, SECRET_KEY, algorithm=JWT_ALG)
    def decode_jwt(token: str):
        return pyjwt.decode(token, SECRET_KEY, algorithms=[JWT_ALG])
except:
    import base64, json as _json
    def make_jwt(user_id: str, email: str) -> str:
        header = base64.urlsafe_b64encode(_json.dumps({"alg":"HS256","typ":"JWT"}).encode()).decode().rstrip("=")
        payload = {"sub": user_id, "email": email, "exp": int(time.time())+JWT_EXPIRE_DAYS*86400}
        p = base64.urlsafe_b64encode(_json.dumps(payload).encode()).decode().rstrip("=")
        sig = hmac.new(SECRET_KEY.encode(), f"{header}.{p}".encode(), hashlib.sha256).hexdigest()[:32]
        return f"{header}.{p}.{sig}"
    def decode_jwt(token: str):
        parts = token.split(".")
        if len(parts)!=3: raise Exception("bad token")
        import base64 as b64
        pad = "=" * (-len(parts[1]) % 4)
        data = _json.loads(b64.urlsafe_b64decode(parts[1]+pad))
        if data.get("exp",0) < time.time(): raise Exception("expired")
        return data

def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()

def get_user_by_id(uid: str):
    conn = get_db(); row = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone(); conn.close()
    return dict(row) if row else None

def get_user_by_email(email: str):
    conn = get_db(); row = conn.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),)).fetchone(); conn.close()
    return dict(row) if row else None

def get_user_from_api_key(raw: str):
    if not raw: return None
    # support Bearer vh_live_... or X-API-Key vh_live_...
    token = raw.replace("Bearer ", "").strip()
    h = hash_api_key(token)
    conn = get_db()
    row = conn.execute("SELECT * FROM api_keys WHERE key_hash=? AND revoked=0", (h,)).fetchone()
    if not row: conn.close(); return None
    conn.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (time.time(), row["id"])); conn.commit()
    user = conn.execute("SELECT * FROM users WHERE id=?", (row["user_id"],)).fetchone()
    conn.close()
    return dict(user) if user else None

security = HTTPBearer(auto_error=False)

async def get_current_user(request: Request, credentials: Optional[HTTPAuthorizationCredentials] = Depends(security), x_api_key: Optional[str] = Header(None)):
    # 1. API Key wins for programmatic access
    api_key = x_api_key or request.headers.get("X-API-Key")
    if api_key:
        u = get_user_from_api_key(api_key)
        if u: return u
    # 2. JWT Bearer
    token = None
    if credentials and credentials.credentials:
        token = credentials.credentials
    if not token:
        token = request.cookies.get("vh_token")
    if not token and api_key:
        # api_key was Bearer vh_... handled above, try again
        pass
    if token:
        try:
            payload = decode_jwt(token)
            u = get_user_by_id(payload.get("sub"))
            if u: return u
        except Exception:
            pass
    raise HTTPException(401, "Not authenticated. Login or provide X-API-Key.")

async def get_current_user_optional(request: Request):
    try:
        return await get_current_user(request)
    except:
        return None

def monthly_usage(user_id: str) -> int:
    conn = get_db()
    now = datetime.utcnow()
    start = datetime(now.year, now.month, 1).timestamp()
    row = conn.execute("SELECT COUNT(*) as c FROM jobs WHERE user_id=? AND created_at>=? AND status!='failed'", (user_id, start)).fetchone()
    conn.close()
    return row["c"] if row else 0

def user_public(u: dict):
    plan = PLANS.get(u.get("plan","free"), PLANS["free"])
    return {"id": u["id"], "email": u["email"], "name": u.get("name") or "", "plan": u.get("plan","free"), "plan_details": plan, "subscription_status": u.get("subscription_status"), "created_at": u.get("created_at"), "usage_this_month": monthly_usage(u["id"])}

# ---------- Models ----------
class SignupReq(BaseModel):
    email: str; password: str; name: Optional[str] = ""
class LoginReq(BaseModel):
    email: str; password: str
class KeyCreateReq(BaseModel):
    name: str = Field(default="Default Key")
class TranscribeUrlReq(BaseModel):
    url: str; language: Optional[str] = None; include_sound_events: bool = True
class CheckoutReq(BaseModel):
    plan: str; provider: str = "stripe"; currency: str = "usd"
class DemoUpgradeReq(BaseModel):
    plan: str

# ---------- Hear Engine ----------
def download_video(url: str, job_id: str) -> Path:
    out_dir = TMP_DIR / job_id; out_dir.mkdir(parents=True, exist_ok=True)
    if url.lower().endswith((".mp4",".mov",".webm",".mkv",".m4a",".mp3",".wav")):
        import requests
        r = requests.get(url, stream=True, timeout=60, headers={"User-Agent":"Mozilla/5.0"}); r.raise_for_status()
        p = out_dir / "input.mp4"
        with open(p,"wb") as f:
            for c in r.iter_content(8192): f.write(c)
        return p
    cmd = ["yt-dlp","-f","bestaudio/best","-o",str(out_dir/"input.%(ext)s"),"--no-playlist","--max-filesize","500M",url]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode!=0: raise RuntimeError(f"Download failed: {res.stderr[-600:]}")
    files = list(out_dir.glob("input.*"))
    if not files: raise RuntimeError("Download produced no file")
    return files[0]

def extract_audio(video_path: Path, job_id: str) -> Path:
    audio = TMP_DIR / job_id / "audio.wav"
    res = subprocess.run(["ffmpeg","-y","-i",str(video_path),"-vn","-ar","16000","-ac","1",str(audio)], capture_output=True, text=True, timeout=300)
    if res.returncode!=0 or not audio.exists(): raise RuntimeError(f"ffmpeg failed: {res.stderr[-600:]}")
    return audio

def get_duration(audio: Path) -> float:
    try:
        out = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(audio)], capture_output=True, text=True, timeout=15)
        return float(out.stdout.strip() or 0)
    except: return 0.0

def transcribe_audio(audio: Path, language: Optional[str]):
    if OPENAI_API_KEY and os.getenv("USE_OPENAI","false").lower()=="true":
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        with open(audio,"rb") as f:
            resp = client.audio.transcriptions.create(file=f, model="whisper-1", language=language, response_format="verbose_json", timestamp_granularities=["segment"])
        segs=[{"start":round(s.start,2),"end":round(s.end,2),"text":s.text.strip(),"speaker":"SPEAKER_00","type":"speech"} for s in (resp.segments or [])]
        return {"language":resp.language,"transcript":resp.text,"segments":segs}
    from faster_whisper import WhisperModel
    model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type="int8" if WHISPER_DEVICE=="cpu" else "float16")
    segs_iter, info = model.transcribe(str(audio), language=language, beam_size=5, vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500))
    segs=[]; full=[]
    for s in segs_iter:
        segs.append({"start":round(s.start,2),"end":round(s.end,2),"text":s.text.strip(),"speaker":"SPEAKER_00","type":"speech"}); full.append(s.text.strip())
    return {"language":info.language,"language_probability":round(float(info.language_probability),3),"transcript":" ".join(full),"segments":segs}

def analyze_sounds(audio: Path, segs, duration: float):
    if duration<=0: return []
    events=[]; cursor=0.0
    for seg in sorted(segs, key=lambda x: x["start"]):
        gap=seg["start"]-cursor
        if gap>1.0:
            label="intro_music_or_sound" if cursor<2 else "pause_or_sound_effect" if gap<5 else "music_or_background_sound"
            events.append({"start":round(cursor,2),"end":round(seg["start"],2),"label":label,"confidence":0.6,"type":"sound"})
        cursor=max(cursor, seg["end"])
    if duration-cursor>1.0: events.append({"start":round(cursor,2),"end":round(duration,2),"label":"outro_music_or_sound","confidence":0.6,"type":"sound"})
    try:
        import librosa, numpy as np
        y,sr=librosa.load(str(audio), sr=16000, mono=True)
        rms=librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        thr=float(np.percentile(rms,92)) if len(rms) else 0
        times=librosa.frames_to_time(range(len(rms)), sr=sr, hop_length=512)
        for i,v in enumerate(rms):
            if v>thr*1.8 and i%20==0: events.append({"start":round(float(times[i]),2),"end":round(float(times[i]+1.0),2),"label":"loud_moment_applause_or_laughter_or_music_peak","confidence":0.55,"type":"sound"})
    except: pass
    return sorted(events, key=lambda x: x["start"])[:50]

def update_job_db(job_id: str, **kw):
    conn=get_db()
    sets=", ".join([f"{k}=?" for k in kw.keys()]) + ", updated_at=?"
    vals=list(kw.values())+[time.time(), job_id]
    conn.execute(f"UPDATE jobs SET {sets} WHERE id=?", vals); conn.commit(); conn.close()

def run_pipeline(job_id: str, video_path: Path, language, include_sound_events):
    try:
        update_job_db(job_id, status="extracting_audio", progress=20)
        audio=extract_audio(video_path, job_id); dur=get_duration(audio)
        update_job_db(job_id, status="transcribing", progress=50, duration=dur)
        res=transcribe_audio(audio, language)
        sounds=[]
        if include_sound_events:
            update_job_db(job_id, status="analyzing_sounds", progress=80)
            sounds=analyze_sounds(audio, res["segments"], dur)
        timeline=sorted(res["segments"]+sounds, key=lambda x: x["start"])
        speech_dur=sum(s["end"]-s["start"] for s in res["segments"])
        stats={"word_count":len(res["transcript"].split()),"speech_seconds":round(speech_dur,2),"speech_ratio":round(speech_dur/dur,3) if dur else 0,"segment_count":len(res["segments"]),"sound_event_count":len(sounds)}
        update_job_db(job_id, status="completed", progress=100, transcript=res["transcript"], language=res["language"], segments=json.dumps(res["segments"]), sound_events=json.dumps(sounds), timeline=json.dumps(timeline), stats=json.dumps(stats), heard_summary=f"Heard {len(res['segments'])} speech segments in {res['language']}. " + (f"Also detected {len(sounds)} non-speech sounds/music moments." if sounds else "No major non-speech sounds detected."))
    except Exception as e:
        update_job_db(job_id, status="failed", progress=100, error=str(e))

async def process_url_job(job_id, url, lang, include_sounds):
    loop=asyncio.get_running_loop()
    try:
        vp=await loop.run_in_executor(None, download_video, url, job_id)
        await loop.run_in_executor(None, run_pipeline, job_id, vp, lang, include_sounds)
    except Exception as e: update_job_db(job_id, status="failed", error=str(e))

async def process_upload_job(job_id, saved, lang, include_sounds):
    loop=asyncio.get_running_loop()
    await loop.run_in_executor(None, run_pipeline, job_id, saved, lang, include_sounds)

# ---------- MCP ----------
mcp = FastMCP("video-hear-platform")

@mcp.tool()
def hear_from_url(url: str, api_key: str, language: Optional[str]=None, include_sound_events: bool=True) -> dict:
    """Get everything heard in a video from a link. Pass your API key from dashboard. Returns transcript, segments, sound events."""
    user = get_user_from_api_key(api_key)
    if not user: return {"status":"failed","error":"Invalid API key. Create one at Dashboard > API Keys"}
    plan = PLANS.get(user.get("plan","free"), PLANS["free"])
    if monthly_usage(user["id"]) >= plan["videos_per_month"]: return {"status":"failed","error":f"Monthly limit reached for {plan['name']} plan. Upgrade in Billing."}
    job_id=str(uuid.uuid4()); now=time.time()
    conn=get_db(); conn.execute("INSERT INTO jobs (id,user_id,status,url,created_at,updated_at,progress) VALUES (?,?,?,?,?,?,?)",(job_id,user["id"],"queued",url,now,now,0)); conn.commit(); conn.close()
    try:
        vp=download_video(url, job_id); run_pipeline(job_id, vp, language, include_sound_events)
        conn=get_db(); row=conn.execute("SELECT * FROM jobs WHERE id=?",(job_id,)).fetchone(); conn.close()
        d=dict(row)
        return {"job_id":job_id,"status":d["status"],"transcript":d.get("transcript") or "","language":d.get("language"),"duration":d.get("duration"),"segments":json.loads(d.get("segments") or "[]")[:100],"sound_events":json.loads(d.get("sound_events") or "[]"),"stats":json.loads(d.get("stats") or "{}"),"heard_summary":d.get("heard_summary"),"error":d.get("error")}
    except Exception as e: return {"job_id":job_id,"status":"failed","error":str(e)}

@mcp.tool()
def get_job_status(job_id: str, api_key: str) -> dict:
    user=get_user_from_api_key(api_key)
    if not user: return {"status":"failed","error":"Invalid API key"}
    conn=get_db(); row=conn.execute("SELECT * FROM jobs WHERE id=? AND user_id=?",(job_id,user["id"])).fetchone(); conn.close()
    if not row: return {"job_id":job_id,"status":"not_found"}
    d=dict(row); d["segments"]=json.loads(d.get("segments") or "[]"); d["sound_events"]=json.loads(d.get("sound_events") or "[]"); d["timeline"]=json.loads(d.get("timeline") or "[]"); d["stats"]=json.loads(d.get("stats") or "{}")
    return d

# ---------- FastAPI ----------
app = FastAPI(title="Video Hear Platform", description="Hear everything in video + Auth + API Keys + Billing", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root():
    idx = Path(__file__).parent / "static" / "index.html"
    if idx.exists(): return FileResponse(str(idx))
    return {"service":"video-hear-platform","docs":"/docs"}

@app.get("/health")
def health(): return {"status":"ok","ok":True,"model":WHISPER_MODEL,"plans":list(PLANS.keys()),"stripe_configured":bool(STRIPE_SECRET),"paystack_configured":bool(PAYSTACK_SECRET)}

# Auth
@app.post("/api/auth/signup")
def signup(req: SignupReq, response: Response):
    if len(req.password)<6: raise HTTPException(400,"Password must be at least 6 characters")
    if "@" not in req.email: raise HTTPException(400,"Enter a valid email")
    if get_user_by_email(req.email): raise HTTPException(400,"Email already registered. Please login.")
    uid=str(uuid.uuid4()); now=time.time()
    conn=get_db(); conn.execute("INSERT INTO users (id,email,name,password_hash,plan,created_at) VALUES (?,?,?,?,?,?)",(uid, req.email.lower().strip(), req.name.strip(), hash_pw(req.password), "free", now)); conn.commit(); conn.close()
    token=make_jwt(uid, req.email.lower().strip())
    response.set_cookie("vh_token", token, httponly=True, samesite="lax", max_age=7*86400, path="/")
    u=get_user_by_id(uid)
    return {"user":user_public(u),"token":token}

@app.post("/api/auth/login")
def login(req: LoginReq, response: Response):
    u=get_user_by_email(req.email)
    if not u or not verify_pw(req.password, u["password_hash"]): raise HTTPException(401,"Invalid email or password")
    token=make_jwt(u["id"], u["email"])
    response.set_cookie("vh_token", token, httponly=True, samesite="lax", max_age=7*86400, path="/")
    return {"user":user_public(u),"token":token}

@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie("vh_token", path="/"); return {"ok":True}

@app.get("/api/auth/me")
def me(user=Depends(get_current_user)): return {"user":user_public(user)}

# API Keys
@app.get("/api/keys")
def list_keys(user=Depends(get_current_user)):
    conn=get_db(); rows=conn.execute("SELECT id,name,prefix,last_used_at,created_at,revoked FROM api_keys WHERE user_id=? ORDER BY created_at DESC",(user["id"],)).fetchall(); conn.close()
    return {"keys":[dict(r) for r in rows],"limit":PLANS.get(user.get("plan","free"),PLANS["free"])["api_keys"]}

@app.post("/api/keys")
def create_key(req: KeyCreateReq, user=Depends(get_current_user)):
    conn=get_db(); count=conn.execute("SELECT COUNT(*) as c FROM api_keys WHERE user_id=? AND revoked=0",(user["id"],)).fetchone()["c"]
    limit=PLANS.get(user.get("plan","free"),PLANS["free"])["api_keys"]
    if count>=limit: conn.close(); raise HTTPException(402,f"API key limit reached for {user.get('plan')} plan ({limit}). Upgrade in Billing.")
    raw="vh_live_"+secrets.token_urlsafe(32); prefix=raw[:14]+"..."+raw[-4:]
    kid=str(uuid.uuid4()); now=time.time()
    conn.execute("INSERT INTO api_keys (id,user_id,name,key_hash,prefix,created_at) VALUES (?,?,?,?,?,?)",(kid,user["id"],req.name,hash_api_key(raw),prefix,now)); conn.commit(); conn.close()
    return {"id":kid,"name":req.name,"prefix":prefix,"key":raw,"warning":"Copy this key now. It will not be shown again.","created_at":now}

@app.delete("/api/keys/{key_id}")
def revoke_key(key_id: str, user=Depends(get_current_user)):
    conn=get_db(); conn.execute("UPDATE api_keys SET revoked=1 WHERE id=? AND user_id=?",(key_id,user["id"])); conn.commit(); conn.close(); return {"ok":True}

# Billing
@app.get("/api/billing/subscription")
def sub(user=Depends(get_current_user)):
    plan=PLANS.get(user.get("plan","free"),PLANS["free"])
    return {"plan":user.get("plan","free"),"plan_details":plan,"subscription_status":user.get("subscription_status"),"usage_this_month":monthly_usage(user["id"]),"stripe_configured":bool(STRIPE_SECRET),"paystack_configured":bool(PAYSTACK_SECRET),"publishable_key":STRIPE_PUBLISHABLE or PAYSTACK_PUBLIC}

@app.get("/api/billing/usage")
def usage(user=Depends(get_current_user)):
    used=monthly_usage(user["id"]); plan=PLANS.get(user.get("plan","free"),PLANS["free"])
    return {"used":used,"limit":plan["videos_per_month"],"plan":user.get("plan"),"remaining":max(0,plan["videos_per_month"]-used),"percent":round(used/plan["videos_per_month"]*100,1) if plan["videos_per_month"] else 0}

@app.post("/api/billing/checkout")
def checkout(req: CheckoutReq, user=Depends(get_current_user)):
    if req.plan not in PLANS or req.plan=="free": raise HTTPException(400,"Choose Pro or Scale")
    plan=PLANS[req.plan]
    # Stripe
    if req.provider=="stripe" and STRIPE_SECRET:
        try:
            import stripe; stripe.api_key=STRIPE_SECRET
            price_id = STRIPE_PRICE_PRO if req.plan=="pro" else STRIPE_PRICE_SCALE
            base = FRONTEND_URL or "http://localhost:8000"
            if price_id:
                sess=stripe.checkout.Session.create(customer_email=user["email"], mode="subscription", line_items=[{"price":price_id,"quantity":1}], success_url=f"{base}/?billing=success&plan={req.plan}", cancel_url=f"{base}/?billing=cancelled", metadata={"user_id":user["id"],"plan":req.plan})
                return {"provider":"stripe","checkout_url":sess.url}
            # fallback: payment link style with amount
            amount = plan["price_usd"]*100
            sess=stripe.checkout.Session.create(customer_email=user["email"], mode="payment", line_items=[{"price_data":{"currency":"usd","product_data":{"name":f"Video Hear {plan['name']}"},"unit_amount":amount},"quantity":1}], success_url=f"{base}/?billing=success&plan={req.plan}", cancel_url=f"{base}/?billing=cancelled", metadata={"user_id":user["id"],"plan":req.plan})
            return {"provider":"stripe","checkout_url":sess.url}
        except Exception as e: raise HTTPException(500,f"Stripe error: {e}")
    # Paystack
    if req.provider=="paystack" and PAYSTACK_SECRET:
        import requests
        amount = plan["price_ngn"]*100 if req.currency=="ngn" else plan["price_usd"]*100
        cur = "NGN" if req.currency=="ngn" else "USD"
        base = FRONTEND_URL or "http://localhost:8000"
        r=requests.post("https://api.paystack.co/transaction/initialize", json={"email":user["email"],"amount":amount,"currency":cur,"callback_url":f"{base}/?billing=success&plan={req.plan}","metadata":{"user_id":user["id"],"plan":req.plan}}, headers={"Authorization":f"Bearer {PAYSTACK_SECRET}","Content-Type":"application/json"}, timeout=20)
        data=r.json()
        if data.get("status"): return {"provider":"paystack","checkout_url":data["data"]["authorization_url"],"reference":data["data"]["reference"]}
        raise HTTPException(500,f"Paystack error: {data}")
    # Demo mode - no provider configured
    return {"provider":"demo","checkout_url":f"/?billing=demo&plan={req.plan}","demo":True,"message":"No payment provider configured. Use Demo Upgrade in Billing to test instantly. Add STRIPE_SECRET_KEY or PAYSTACK_SECRET_KEY in Render env to go live."}

@app.post("/api/billing/demo-upgrade")
def demo_upgrade(req: DemoUpgradeReq, user=Depends(get_current_user)):
    if req.plan not in PLANS: raise HTTPException(400,"Invalid plan")
    conn=get_db(); conn.execute("UPDATE users SET plan=?, subscription_status='active', subscription_end=? WHERE id=?",(req.plan, time.time()+30*86400, user["id"])); conn.execute("INSERT INTO payments (id,user_id,provider,plan,amount,currency,status,created_at) VALUES (?,?,?,?,?,?,?,?)",(str(uuid.uuid4()),user["id"],"demo",req.plan,PLANS[req.plan]["price_usd"],"USD","success",time.time())); conn.commit(); conn.close()
    u=get_user_by_id(user["id"]); return {"user":user_public(u),"message":f"Upgraded to {req.plan} (demo). Connect Stripe/Paystack for real payments."}

@app.post("/api/billing/cancel")
def cancel(user=Depends(get_current_user)):
    conn=get_db(); conn.execute("UPDATE users SET plan='free', subscription_status='cancelled' WHERE id=?",(user["id"],)); conn.commit(); conn.close(); return {"ok":True,"plan":"free"}

@app.post("/api/billing/webhook/stripe")
async def stripe_webhook(request: Request):
    # In production verify signature with STRIPE_WEBHOOK_SECRET. For now accept metadata.
    try:
        payload=await request.json(); typ=payload.get("type","")
        if typ in ["checkout.session.completed","customer.subscription.updated"]:
            obj=payload.get("data",{}).get("object",{}); meta=obj.get("metadata",{}); uid=meta.get("user_id"); plan=meta.get("plan")
            if uid and plan in PLANS:
                conn=get_db(); conn.execute("UPDATE users SET plan=?, subscription_status='active' WHERE id=?",(plan,uid)); conn.commit(); conn.close()
        return {"received":True}
    except Exception as e: return {"received":False,"error":str(e)}

@app.post("/api/billing/webhook/paystack")
async def paystack_webhook(request: Request):
    try:
        payload=await request.json(); event=payload.get("event")
        if event=="charge.success":
            data=payload.get("data",{}); meta=data.get("metadata",{}); uid=meta.get("user_id"); plan=meta.get("plan")
            if uid and plan in PLANS:
                conn=get_db(); conn.execute("UPDATE users SET plan=?, subscription_status='active' WHERE id=?",(plan,uid)); conn.commit(); conn.close()
        return {"received":True}
    except Exception as e: return {"received":False,"error":str(e)}

# Transcribe
@app.post("/api/transcribe/url")
async def transcribe_url(req: TranscribeUrlReq, background_tasks: BackgroundTasks, user=Depends(get_current_user)):
    plan=PLANS.get(user.get("plan","free"),PLANS["free"])
    if monthly_usage(user["id"])>=plan["videos_per_month"]: raise HTTPException(402,f"Monthly limit reached: {plan['videos_per_month']} videos on {plan['name']}. Upgrade in Billing.")
    job_id=str(uuid.uuid4()); now=time.time()
    conn=get_db(); conn.execute("INSERT INTO jobs (id,user_id,status,url,created_at,updated_at,progress) VALUES (?,?,?,?,?,?,?)",(job_id,user["id"],"queued",req.url,now,now,0)); conn.commit(); conn.close()
    background_tasks.add_task(process_url_job, job_id, req.url, req.language, req.include_sound_events)
    return {"job_id":job_id,"status":"queued"}

@app.post("/api/transcribe/upload")
async def transcribe_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...), language: Optional[str]=Query(None), include_sound_events: bool=Query(True), user=Depends(get_current_user)):
    plan=PLANS.get(user.get("plan","free"),PLANS["free"])
    if monthly_usage(user["id"])>=plan["videos_per_month"]: raise HTTPException(402,f"Monthly limit reached. Upgrade in Billing.")
    job_id=str(uuid.uuid4()); job_dir=TMP_DIR/job_id; job_dir.mkdir(parents=True, exist_ok=True)
    saved=job_dir/f"upload_{file.filename}"
    with open(saved,"wb") as f: shutil.copyfileobj(file.file, f)
    now=time.time(); conn=get_db(); conn.execute("INSERT INTO jobs (id,user_id,status,filename,created_at,updated_at,progress) VALUES (?,?,?,?,?,?,?)",(job_id,user["id"],"queued",file.filename,now,now,0)); conn.commit(); conn.close()
    background_tasks.add_task(process_upload_job, job_id, saved, language, include_sound_events)
    return {"job_id":job_id,"status":"queued"}

@app.get("/api/jobs")
def list_jobs(user=Depends(get_current_user)):
    conn=get_db(); rows=conn.execute("SELECT * FROM jobs WHERE user_id=? ORDER BY created_at DESC LIMIT 50",(user["id"],)).fetchall(); conn.close()
    out=[]
    for r in rows:
        d=dict(r); d["segments"]=json.loads(d.get("segments") or "[]"); d["sound_events"]=json.loads(d.get("sound_events") or "[]"); d["stats"]=json.loads(d.get("stats") or "{}"); out.append(d)
    return {"jobs":out}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user=Depends(get_current_user)):
    conn=get_db(); row=conn.execute("SELECT * FROM jobs WHERE id=? AND user_id=?",(job_id,user["id"])).fetchone(); conn.close()
    if not row: raise HTTPException(404,"Job not found")
    d=dict(row); d["segments"]=json.loads(d.get("segments") or "[]"); d["sound_events"]=json.loads(d.get("sound_events") or "[]"); d["timeline"]=json.loads(d.get("timeline") or "[]"); d["stats"]=json.loads(d.get("stats") or "{}")
    return d

# MCP mount
try:
    app.mount("/mcp", mcp.streamable_http_app())
except Exception as e:
    print(f"MCP mount failed: {e}")

if __name__=="__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT","8000")))
SERVER_PY_EOF

RUN cat > static/index.html <<'INDEX_HTML_EOF'
<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<!-- SPLASH CRITICAL - PAINTS BEFORE ANYTHING ELSE - FIRST BYTE -->
<style id="splash-critical">
  #splash{position:fixed!important;inset:0!important;z-index:9999!important;display:flex!important;flex-direction:column!important;align-items:center!important;justify-content:center!important;gap:18px!important;background:linear-gradient(135deg,#000 0%,#18181b 18%,#27272a 32%,#52525b 48%,#a1a1aa 62%,#e4e4e7 76%,#ffffff 88%,#000 100%)!important;background-size:300% 300%!important;animation:splashGradCritical 3.2s ease infinite!important;transition:opacity .7s ease,visibility .7s!important}
  @keyframes splashGradCritical{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
  #splash.hide{opacity:0!important;visibility:hidden!important;pointer-events:none!important}
  html.is-loading, html.is-loading body{overflow:hidden!important;background:#000!important}
  .splash-inner{display:flex;flex-direction:column;align-items:center;gap:16px;padding:28px}
  .futuristic-wrap{position:relative;width:132px;height:132px;display:flex;align-items:center;justify-content:center}
  .futuristic-ring{position:absolute;border-radius:9999px;border:1.5px solid transparent}
  .ring1{inset:0;border-top-color:#fff;border-right-color:rgba(255,255,255,.25);animation:spinCritical 1.8s linear infinite}
  .ring2{inset:12px;border-bottom-color:#000;border-left-color:rgba(0,0,0,.45);animation:spinRevCritical 2.4s linear infinite}
  .ring3{inset:26px;border-top-color:rgba(255,255,255,.9);border-bottom-color:rgba(255,255,255,.15);animation:spinCritical 3.2s linear infinite}
  @keyframes spinCritical{to{transform:rotate(360deg)}} @keyframes spinRevCritical{to{transform:rotate(-360deg)}}
  .futuristic-core{width:64px;height:64px;background:#000;border:2px solid #fff;border-radius:20px;display:flex;align-items:center;justify-content:center;position:relative;z-index:2;animation:corePulseCritical 1.6s ease-in-out infinite}
  @keyframes corePulseCritical{0%,100%{transform:scale(1)}50%{transform:scale(1.06)}}
  .wave-row{display:flex;gap:4px;align-items:end;height:28px}
  .wave-bar{width:4px;background:#fff;border-radius:99px;animation:waveBarCritical 1s ease-in-out infinite}
  .wave-bar:nth-child(1){height:10px}.wave-bar:nth-child(2){height:20px;animation-delay:.1s}.wave-bar:nth-child(3){height:28px;animation-delay:.2s}.wave-bar:nth-child(4){height:20px;animation-delay:.3s}.wave-bar:nth-child(5){height:12px;animation-delay:.4s}.wave-bar:nth-child(6){height:22px;animation-delay:.5s}.wave-bar:nth-child(7){height:14px;animation-delay:.6s}
  @keyframes waveBarCritical{0%,100%{transform:scaleY(.6);opacity:.7}50%{transform:scaleY(1);opacity:1}}
  .splash-bar{width:210px;height:6px;background:rgba(0,0,0,.35);border:1px solid rgba(255,255,255,.5);border-radius:99px;overflow:hidden}
  .splash-bar-fill{height:100%;width:0%;background:linear-gradient(90deg,#000,#fff,#000);background-size:200% 100%;border-radius:99px;transition:width .25s ease}
</style>
<script>
  // SPLASH STARTS BEFORE ANYTHING LOADS - FIRST PAINT
  document.documentElement.classList.add('is-loading');
  try{ if(!sessionStorage.getItem('vh_splash_first')){ sessionStorage.setItem('vh_splash_first','1'); window.__VH_FIRST_OPEN=true; } else { window.__VH_FIRST_OPEN=false; } }catch(e){ window.__VH_FIRST_OPEN=true; }
  window.__VH_SPLASH_START = Date.now();
</script>
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<title>VIDEO HEAR — Hear Everything In Any Video</title>
<meta name="description" content="Hear everything in any video. Transcript, speakers, language, music, laughter, applause. MCP + REST + Billing in one platform.">
<link rel="preconnect" href="https://cdn.tailwindcss.com"><link rel="preconnect" href="https://unpkg.com"><link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://images.pexels.com">
<link rel="preload" as="image" href="https://images.pexels.com/photos/110854/pexels-photo-110854.jpeg?auto=compress&cs=tinysrgb&w=1600">
<script src="https://cdn.tailwindcss.com"></script>
<script src="https://unpkg.com/@phosphor-icons/web@2.1.1"></script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<script>tailwind.config={theme:{extend:{fontFamily:{sans:['Inter','system-ui','sans-serif'],display:['Space Grotesk','sans-serif']}}}}</script>
<style>
/* === FONT LOCK - UNCHANGEABLE - DO NOT OVERRIDE === */
:root{ --vh-font:'Space Grotesk','Inter',system-ui,-apple-system,sans-serif !important; }
html{ font-family:var(--vh-font) !important; font-synthesis:none !important; text-rendering:optimizeLegibility !important; -webkit-font-smoothing:antialiased !important; -webkit-text-size-adjust:100% !important; text-size-adjust:100% !important; }
body,div,span,h1,h2,h3,h4,h5,h6,p,a,button,input,select,textarea,label,pre,code,summary,details{ font-family:var(--vh-font) !important; font-synthesis:none !important; }
i.ph, i[class*="ph-"], span[class*="ph-"], .ph{ font-family:'Phosphor' !important; }
i.ph::before, i[class*="ph-"]::before{ font-family:'Phosphor' !important; }
/* Prevent any later rule from changing font */
* { font-kerning:normal !important; }
/* === SPLASH - GRADIENT BACKGROUND ONLY - NO VIDEO, NO IMAGE === */
#splash{ position:fixed; inset:0; z-index:9999; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:18px; background:linear-gradient(135deg,#000 0%,#18181b 18%,#27272a 32%,#52525b 48%,#a1a1aa 62%,#e4e4e7 76%,#ffffff 88%,#000 100%); background-size:300% 300%; animation:splashGrad 3.2s ease infinite; transition:opacity .7s ease, visibility .7s; }
@keyframes splashGrad{ 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
#splash.hide{ opacity:0; visibility:hidden; pointer-events:none; }
.splash-inner{ display:flex; flex-direction:column; align-items:center; gap:16px; padding:28px; }
.futuristic-wrap{ position:relative; width:132px; height:132px; display:flex; align-items:center; justify-content:center; }
.futuristic-ring{ position:absolute; border-radius:9999px; border:1.5px solid transparent; }
.ring1{ inset:0; border-top-color:#fff; border-right-color:rgba(255,255,255,.25); animation:spin 1.8s linear infinite; }
.ring2{ inset:12px; border-bottom-color:#000; border-left-color:rgba(0,0,0,.45); animation:spinRev 2.4s linear infinite; }
.ring3{ inset:26px; border-top-color:rgba(255,255,255,.9); border-bottom-color:rgba(255,255,255,.15); animation:spin 3.2s linear infinite; }
@keyframes spin{ to{transform:rotate(360deg)} }
@keyframes spinRev{ to{transform:rotate(-360deg)} }
.futuristic-core{ width:64px; height:64px; background:#000; border:2px solid #fff; border-radius:20px; display:flex; align-items:center; justify-content:center; box-shadow:0 0 0 4px rgba(0,0,0,.25), 0 0 32px rgba(255,255,255,.35); position:relative; z-index:2; animation:corePulse 1.6s ease-in-out infinite; }
@keyframes corePulse{ 0%,100%{transform:scale(1); box-shadow:0 0 0 4px rgba(0,0,0,.25), 0 0 32px rgba(255,255,255,.35)} 50%{transform:scale(1.06); box-shadow:0 0 0 6px rgba(255,255,255,.18), 0 0 48px rgba(255,255,255,.55)} }
.wave-row{ display:flex; gap:4px; align-items:end; height:28px; }
.wave-bar{ width:4px; background:#fff; border-radius:99px; animation:waveBar 1s ease-in-out infinite; }
.wave-bar:nth-child(1){height:10px; animation-delay:0s} .wave-bar:nth-child(2){height:20px; animation-delay:.1s} .wave-bar:nth-child(3){height:28px; animation-delay:.2s} .wave-bar:nth-child(4){height:20px; animation-delay:.3s} .wave-bar:nth-child(5){height:12px; animation-delay:.4s} .wave-bar:nth-child(6){height:22px; animation-delay:.5s} .wave-bar:nth-child(7){height:14px; animation-delay:.6s}
@keyframes waveBar{ 0%,100%{transform:scaleY(.6); opacity:.7} 50%{transform:scaleY(1); opacity:1} }
.splash-bar{ width:210px; height:6px; background:rgba(0,0,0,.35); border:1px solid rgba(255,255,255,.5); border-radius:99px; overflow:hidden; }
.splash-bar-fill{ height:100%; width:0%; background:linear-gradient(90deg,#000,#fff,#000); background-size:200% 100%; animation:shimmer 1.2s linear infinite; border-radius:99px; transition:width .25s ease; }
.splash-orbit{ position:absolute; width:10px; height:10px; background:#fff; border-radius:99px; box-shadow:0 0 12px #fff; animation:orbit 2.2s linear infinite; }
@keyframes orbit{ 0%{transform:rotate(0deg) translateX(62px) rotate(0deg)} 100%{transform:rotate(360deg) translateX(62px) rotate(-360deg)} }

*{ -webkit-tap-highlight-color:transparent; }
html{scroll-behavior:smooth}
body{background:#000;color:#fff}
::selection{background:#fff;color:#000}
::-webkit-scrollbar{width:8px}::-webkit-scrollbar-track{background:#000}::-webkit-scrollbar-thumb{background:#3f3f46;border-radius:99px}
/* NO BLUE */
button,a,input,select,textarea{ -webkit-tap-highlight-color:transparent; }
button:focus,a:focus,input:focus,select:focus,textarea:focus{ outline:none !important; box-shadow:0 0 0 2px #fff !important; border-color:#fff !important; }
button:active,a:active{ background:#e4e4e7 !important; color:#000 !important; transform:scale(.97); }
/* GLASSMORPHIC */
.glass{ background:linear-gradient(135deg, rgba(255,255,255,.10) 0%, rgba(255,255,255,.04) 40%, rgba(255,255,255,.08) 100%); backdrop-filter:blur(20px) saturate(140%); -webkit-backdrop-filter:blur(20px) saturate(140%); border:1px solid rgba(255,255,255,.16); box-shadow:0 20px 50px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.18); }
.glass-strong{ background:rgba(10,10,10,.62); backdrop-filter:blur(24px) saturate(160%); -webkit-backdrop-filter:blur(24px) saturate(160%); border:1px solid rgba(255,255,255,.14); box-shadow:0 24px 60px rgba(0,0,0,.55); }
.glass-white{ background:linear-gradient(135deg, rgba(255,255,255,.92), rgba(255,255,255,.78)); backdrop-filter:blur(20px); border:1px solid rgba(255,255,255,.9); box-shadow:0 20px 50px rgba(0,0,0,.35); }
/* GRADIENTS - black & white only */
.grad-text{ background:linear-gradient(180deg,#fff 0%,#e4e4e7 45%,#71717a 100%); -webkit-background-clip:text; background-clip:text; color:transparent; }
.grad-outline{ -webkit-text-stroke:1.5px rgba(255,255,255,.9); color:transparent; }
.grad-bg{ background:linear-gradient(120deg,#000 0%,#18181b 30%,#52525b 55%,#e4e4e7 78%,#fff 100%); }
.grad-fade{ background:linear-gradient(to bottom, rgba(0,0,0,.94) 0%, rgba(0,0,0,.58) 32%, rgba(0,0,0,.72) 68%, #000 100%); }
.grad-side{ background:linear-gradient(90deg, rgba(0,0,0,.96) 0%, rgba(0,0,0,.55) 55%, rgba(0,0,0,.05) 100%); }
.grad-orb{ background:radial-gradient(circle at 30% 20%, rgba(255,255,255,.22), transparent 45%), radial-gradient(circle at 80% 70%, rgba(255,255,255,.14), transparent 50%); }
.animated-grad{ background:linear-gradient(110deg,#000,#27272a,#52525b,#a1a1aa,#fff,#27272a,#000); background-size:300% 300%; animation:gradShift 14s ease infinite; }
@keyframes gradShift{ 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
/* VIDEO */
.img-bg{ filter:grayscale(1) contrast(1.28) brightness(.52); will-change:transform; }
.img-fallback{ background:linear-gradient(135deg,#000 0%,#18181b 30%,#3f3f46 55%,#71717a 75%,#e4e4e7 100%); }
/* ANIMATIONS & TRANSITIONS */
*{ transition-property:color,background-color,border-color,transform,box-shadow,opacity,filter; transition-duration:.22s; transition-timing-function:cubic-bezier(.22,1,.36,1); }
.reveal{ opacity:0; transform:translateY(28px) scale(.98); filter:blur(6px); }
.reveal.visible{ opacity:1; transform:translateY(0) scale(1); filter:blur(0); transition:opacity .7s ease, transform .7s cubic-bezier(.22,1,.36,1), filter .7s ease; }
.reveal.d1{transition-delay:.08s}.reveal.d2{transition-delay:.16s}.reveal.d3{transition-delay:.24s}.reveal.d4{transition-delay:.32s}
@keyframes fadeUp{ from{opacity:0; transform:translateY(24px)} to{opacity:1; transform:translateY(0)} }
@keyframes floaty{ 0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)} }
@keyframes marquee{ from{transform:translateX(0)} to{transform:translateX(-50%)} }
@keyframes pulseDot{ 0%,100%{transform:scale(1); opacity:1} 50%{transform:scale(1.5); opacity:.6} }
@keyframes shimmer{ from{background-position:-200% 0} to{background-position:200% 0} }
@keyframes spinSlow{ to{transform:rotate(360deg)} }
.animate-fadeUp{ animation:fadeUp .8s cubic-bezier(.22,1,.36,1) both; }
.animate-float{ animation:floaty 5s ease-in-out infinite; }
.marquee{ animation:marquee 24s linear infinite; }
.pulse-dot{ animation:pulseDot 1.6s ease infinite; }
.shimmer{ background:linear-gradient(90deg, rgba(255,255,255,.08) 25%, rgba(255,255,255,.22) 50%, rgba(255,255,255,.08) 75%); background-size:200% 100%; animation:shimmer 1.4s infinite; }
.card-hover{ transition:transform .35s cubic-bezier(.22,1,.36,1), box-shadow .35s, border-color .35s; }
.card-hover:hover{ transform:translateY(-6px) scale(1.01); border-color:rgba(255,255,255,.7); box-shadow:0 28px 60px rgba(0,0,0,.6), 0 0 0 1px rgba(255,255,255,.25); }
.btn-main{ transition:transform .2s, background .2s, box-shadow .2s; } .btn-main:hover{ transform:translateY(-2px); box-shadow:0 12px 30px rgba(255,255,255,.18); } .btn-main:active{ transform:scale(.97); }
.tab{ transition:all .25s; } .tab.active{ background:#fff !important; color:#000 !important; border-color:#fff !important; box-shadow:0 8px 24px rgba(255,255,255,.18); }
.tab-content{ animation:fadeUp .45s ease both; }
.hero-title{ font-size:clamp(44px, 8.5vw, 92px); line-height:.88; letter-spacing:-.04em; }
.adaptive-grid{ display:grid; grid-template-columns:1fr; gap:1rem; } @media(min-width:640px){ .adaptive-grid{grid-template-columns:repeat(2,1fr)} } @media(min-width:1024px){ .adaptive-grid{grid-template-columns:repeat(3,1fr)} }
@media (prefers-reduced-motion: reduce){ *{ animation:none !important; transition:none !important; } html{scroll-behavior:auto} .reveal{opacity:1; transform:none; filter:none} }
@media (max-width:640px){ .img-bg{ filter:grayscale(1) contrast(1.15) brightness(.45); } }
</style></head>
<body class="bg-black text-white font-sans antialiased overflow-x-hidden">
<!-- SPLASH LOADING SCREEN - GRADIENT BACKGROUND ONLY -->
<div id="splash" aria-hidden="true" style="position:fixed;inset:0;z-index:9999;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:18px;background:linear-gradient(135deg,#000 0%,#18181b 18%,#27272a 32%,#52525b 48%,#a1a1aa 62%,#e4e4e7 76%,#ffffff 88%,#000 100%);background-size:300% 300%">
  <div class="splash-inner">
    <div class="futuristic-wrap">
      <div class="futuristic-ring ring1"></div>
      <div class="futuristic-ring ring2"></div>
      <div class="futuristic-ring ring3"></div>
      <div class="splash-orbit"></div>
      <div class="futuristic-core">
        <svg width="34" height="34" viewBox="0 0 24 24" fill="none"><path d="M12 2 L19 6 V12 C19 16 16.5 19.5 12 22 C7.5 19.5 5 16 5 12 V6 L12 2 Z" stroke="white" stroke-width="1.6" fill="none"/><path d="M8 10.5 V13.5 M10.5 9 V15 M13 10.5 V13.5 M15.5 9.5 V14.5" stroke="white" stroke-width="1.8" stroke-linecap="round"/></svg>
      </div>
    </div>
    <div class="wave-row"><span class="wave-bar"></span><span class="wave-bar"></span><span class="wave-bar"></span><span class="wave-bar"></span><span class="wave-bar"></span><span class="wave-bar"></span><span class="wave-bar"></span></div>
    <div style="text-align:center">
      <div style="font-weight:900; letter-spacing:.14em; font-size:28px; line-height:1; color:#fff; text-shadow:0 2px 20px rgba(0,0,0,.6)">VIDEO HEAR</div>
      <div style="font-size:11px; letter-spacing:.32em; font-weight:700; color:rgba(255,255,255,.85); margin-top:8px">HEAR EVERYTHING • FUTURISTIC</div>
    </div>
    <div class="splash-bar"><div id="splashFill" class="splash-bar-fill"></div></div>
    <div id="splashPercent" style="font-size:12px; font-weight:800; letter-spacing:.18em; color:#fff">LOADING 0%</div>
    <div style="font-size:11px; letter-spacing:.14em; color:rgba(255,255,255,.75); font-weight:600">FIRST OPEN • LOCKED FONT • GRADIENT ONLY</div>
  </div>
</div>


<!-- 
<script>
  // Progress starts NOW, before Tailwind / images / fonts load
  (function(){ var f=document.getElementById('splashFill'); var p=document.getElementById('splashPercent'); var v=8; var iv=setInterval(function(){ if(!f) {clearInterval(iv); return;} v=Math.min(72, v+6); f.style.width=v+'%'; if(p) p.textContent='LOADING '+Math.round(v)+'%'; if(v>=72) clearInterval(iv); }, 140); window.__VH_EARLY_IV=iv; })();
</script>
CHANGING IMAGES BACKGROUND - NO VIDEO, SLIDESHOW, FAST, ADAPTIVE -->
<div class="fixed inset-0 z-0 overflow-hidden bg-black" id="bgWrap">
  <div class="absolute inset-0 img-fallback animated-grad opacity-60" id="imgFallback"></div>
  <!-- SLIDESHOW - 5 IMAGES THAT CHANGE EVERY 5s -->
  <img class="img-slide img-bg active" data-slide="0" data-label="LIVE STAGE • CROWD ENERGY" src="https://images.pexels.com/photos/110854/pexels-photo-110854.jpeg?auto=compress&cs=tinysrgb&w=1600" alt="" fetchpriority="high">
  <img class="img-slide img-bg" data-slide="1" data-label="VINTAGE MIC • VOICE" src="https://images.pexels.com/photos/164938/pexels-photo-164938.jpeg?auto=compress&cs=tinysrgb&w=1600" alt="" loading="lazy">
  <img class="img-slide img-bg" data-slide="2" data-label="MIXER • EVERY SOUND" src="https://images.pexels.com/photos/164829/pexels-photo-164829.jpeg?auto=compress&cs=tinysrgb&w=1600" alt="" loading="lazy">
  <img class="img-slide img-bg" data-slide="3" data-label="CONCERT • APPLAUSE & MUSIC" src="https://images.pexels.com/photos/1763075/pexels-photo-1763075.jpeg?auto=compress&cs=tinysrgb&w=1600" alt="" loading="lazy">
  <img class="img-slide img-bg" data-slide="4" data-label="HEADPHONES • LISTEN CLOSE" src="https://images.pexels.com/photos/3587478/pexels-photo-3587478.jpeg?auto=compress&cs=tinysrgb&w=1600" alt="" loading="lazy">
  <div class="absolute inset-0 grad-fade"></div>
  <div class="absolute inset-0 grad-side"></div>
  <div class="absolute inset-0 grad-orb pointer-events-none"></div>
  <!-- SLIDESHOW CONTROLS - BOTTOM LEFT -->
  <div class="absolute bottom-4 left-4 z-20 flex flex-col gap-2">
    <div class="flex items-center gap-2 bg-black/60 backdrop-blur-md border border-white/15 rounded-full px-3 py-1.5 text-[11px] font-bold"><span class="w-2 h-2 bg-white rounded-full pulse-dot"></span><span id="slideLabel">LIVE STAGE • CROWD ENERGY</span><span class="text-zinc-400" id="slideCount">1 / 5</span></div>
    <div class="flex items-center gap-1.5 pl-1" id="slideDots">
      <button class="slide-dot active" data-dot="0" aria-label="Image 1"></button>
      <button class="slide-dot" data-dot="1" aria-label="Image 2"></button>
      <button class="slide-dot" data-dot="2" aria-label="Image 3"></button>
      <button class="slide-dot" data-dot="3" aria-label="Image 4"></button>
      <button class="slide-dot" data-dot="4" aria-label="Image 5"></button>
    </div>
  </div>
  <!-- NEXT / PREV - BOTTOM RIGHT -->
  <div class="absolute bottom-4 right-4 z-20 flex items-center gap-2">
    <button id="slidePrev" class="w-9 h-9 rounded-full bg-black/60 backdrop-blur-md border border-white/20 flex items-center justify-center hover:bg-white hover:text-black" aria-label="Previous image"><i class="ph-bold ph-caret-left"></i></button>
    <button id="slideNext" class="w-9 h-9 rounded-full bg-white text-black flex items-center justify-center hover:bg-zinc-200" aria-label="Next image"><i class="ph-bold ph-caret-right"></i></button>
  </div>
</div>

<div class="relative z-10 max-w-[1180px] mx-auto px-4 sm:px-5 md:px-6">

<header class="sticky top-0 z-40 -mx-4 sm:-mx-5 md:-mx-6 px-4 sm:px-5 md:px-6 py-3">
  <div class="glass-strong rounded-full px-3 sm:px-4 py-2.5 flex items-center justify-between gap-3">
    <div class="flex items-center gap-2.5 min-w-0"><div class="w-9 h-9 sm:w-10 sm:h-10 bg-white text-black rounded-full flex items-center justify-center shrink-0 animate-float"><i class="ph-fill ph-waveform text-[20px]"></i></div><div class="min-w-0"><div class="font-display font-bold text-[19px] sm:text-[22px] leading-none tracking-tight truncate">VIDEO<span class="text-zinc-400">HEAR</span></div><div class="text-[9px] sm:text-[10px] tracking-[0.22em] text-zinc-400 font-semibold truncate">HEAR EVERYTHING • PLATFORM</div></div><span class="hidden lg:inline-flex text-[11px] font-bold bg-white text-black px-2.5 py-1 rounded-full ml-2">GLASS • GRADIENT • ADAPTIVE</span></div>
    <div class="flex items-center gap-2 shrink-0"><span id="userEmail" class="hidden md:block text-sm text-zinc-300 max-w-[180px] truncate"></span><button id="btnLoginTop" class="px-3 sm:px-4 py-2.5 rounded-full bg-zinc-900/80 border border-white/20 text-[13px] sm:text-sm font-bold hover:bg-white hover:text-black">Log in</button><button id="btnSignupTop" class="btn-main px-4 sm:px-5 py-2.5 rounded-full bg-white text-black text-[13px] sm:text-sm font-bold">Get started free <i class="ph-bold ph-arrow-up-right"></i></button><button id="btnLogout" class="hidden px-4 py-2.5 rounded-full bg-zinc-900 border border-white/20 text-sm font-bold hover:bg-white hover:text-black">Log out</button></div>
  </div>
</header>

<div id="landing">
  <section class="pt-8 sm:pt-12 md:pt-[64px] pb-6">
    <div class="reveal inline-flex items-center gap-2 glass rounded-full px-3 py-1.5 text-[11px] sm:text-[12px] font-bold"><span class="w-2 h-2 bg-white rounded-full pulse-dot"></span> MCP + REST API • UPLOAD OR LINK • BILLING BUILT IN • <span class="hidden sm:inline">CHANGING IMAGES</span></div>
    <h1 class="reveal d1 hero-title font-display font-bold mt-5">HEAR<br><span class="grad-outline">EVERYTHING</span><br><span class="grad-text">IN ANY VIDEO.</span></h1>
    <div class="grid md:grid-cols-[1.2fr_.8fr] gap-5 mt-5 items-end">
      <p class="reveal d2 text-zinc-300 text-[16px] sm:text-[18px] md:text-[19px] leading-relaxed max-w-[640px]">Drop a link or upload a file. Get the full transcript, who spoke, what language, plus music, laughter, applause and sound effects — with timestamps. Built for creators, researchers and AI apps.</p>
      <div class="reveal d3 flex flex-col gap-2.5">
        <button onclick="showAuth('signup')" class="btn-main w-full bg-white text-black font-bold py-3.5 rounded-full">Start free — 5 videos / month <i class="ph-bold ph-arrow-right"></i></button>
        <div class="flex gap-2"><button onclick="document.getElementById('how').scrollIntoView({behavior:'smooth'})" class="flex-1 glass font-bold py-3 rounded-full hover:bg-white hover:text-black text-[14px]"><i class="ph ph-play-circle"></i> How it works</button><button onclick="document.getElementById('pricing').scrollIntoView({behavior:'smooth'})" class="flex-1 glass font-bold py-3 rounded-full hover:bg-white hover:text-black text-[14px]">Pricing</button></div>
        <p class="text-[12px] text-zinc-400 text-center">No credit card for Free • Upgrade anytime • API keys in 10 seconds</p>
      </div>
    </div>
    <div class="reveal d4 glass rounded-[22px] p-2 mt-7 flex flex-col md:flex-row gap-2">
      <div class="flex items-center gap-2 flex-1 bg-black/60 rounded-full px-4 border border-white/10"><i class="ph ph-link text-zinc-400 text-[20px]"></i><input id="landingUrl" placeholder="Paste YouTube, TikTok, Instagram, X or mp4 link..." class="bg-transparent border-0 flex-1 py-3.5 text-[15px] placeholder:text-zinc-500"></div>
      <button onclick="quickTranscribe()" class="btn-main bg-white text-black font-bold px-7 py-3.5 rounded-full">Hear it <i class="ph-bold ph-arrow-up-right"></i></button>
    </div>
    <div id="landingMsg" class="text-sm text-zinc-400 mt-2"></div>
    <div class="grid grid-cols-2 md:grid-cols-4 gap-3 mt-7">
      <div class="reveal glass rounded-2xl p-4 card-hover"><div class="text-[26px] sm:text-[28px] font-display font-bold">100%</div><div class="text-[11px] text-zinc-400 font-semibold tracking-wide">EVERYTHING HEARD</div></div>
      <div class="reveal d1 glass rounded-2xl p-4 card-hover"><div class="text-[26px] sm:text-[28px] font-display font-bold">40+ LANG</div><div class="text-[11px] text-zinc-400 font-semibold tracking-wide">AUTO DETECTED</div></div>
      <div class="reveal d2 glass rounded-2xl p-4 card-hover"><div class="text-[26px] sm:text-[28px] font-display font-bold">TIMESTAMPED</div><div class="text-[11px] text-zinc-400 font-semibold tracking-wide">EVERY SECOND</div></div>
      <div class="reveal d3 glass rounded-2xl p-4 card-hover"><div class="text-[26px] sm:text-[28px] font-display font-bold">MCP READY</div><div class="text-[11px] text-zinc-400 font-semibold tracking-wide">FOR ANY AI</div></div>
    </div>
  </section>

  <div class="overflow-hidden border-y border-white/10 py-3 -mx-4 sm:-mx-5 md:-mx-6 bg-black/60 backdrop-blur-md"><div class="flex whitespace-nowrap marquee gap-8 text-[12px] sm:text-[13px] font-bold tracking-[0.18em] text-zinc-300"><span>TRANSCRIPT • SPEAKERS • LANGUAGE • MUSIC • LAUGHTER • APPLAUSE • SOUND EFFECTS • TIMELINE •&nbsp;</span><span>TRANSCRIPT • SPEAKERS • LANGUAGE • MUSIC • LAUGHTER • APPLAUSE • SOUND EFFECTS • TIMELINE •&nbsp;</span></div></div>

  <section class="py-9">
    <div class="reveal flex items-end justify-between"><h2 class="font-display text-[30px] sm:text-[38px] md:text-[44px] font-bold leading-none">WHAT IT<br>HEARS <span class="text-zinc-500">FOR YOU</span></h2><span class="hidden md:block text-sm text-zinc-400 text-right">Black, white, and<br>everything in between.</span></div>
    <div class="adaptive-grid mt-6">
      <div class="reveal card-hover glass rounded-[22px] p-6"><div class="w-12 h-12 bg-white text-black rounded-2xl flex items-center justify-center animate-float"><i class="ph-fill ph-microphone text-[24px]"></i></div><h3 class="font-bold text-[19px] mt-4">Speech to text</h3><p class="text-zinc-300 text-[14px] leading-relaxed mt-2">Full transcript with timestamped segments. Auto language detection for English, Yoruba, Igbo, Hausa, French and more.</p><div class="mt-4 flex gap-2 flex-wrap"><span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full">WHISPER</span><span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full">TIMESTAMPS</span></div></div>
      <div class="reveal d1 card-hover glass-white text-black rounded-[22px] p-6"><div class="w-12 h-12 bg-black text-white rounded-2xl flex items-center justify-center"><i class="ph-fill ph-waveform text-[24px]"></i></div><h3 class="font-bold text-[19px] mt-4">Sound events</h3><p class="text-zinc-600 text-[14px] leading-relaxed mt-2">Music, intro/outro, loud peaks, applause, laughter, pauses and background sounds — merged into one timeline.</p><div class="mt-4 flex gap-2 flex-wrap"><span class="text-[11px] font-bold bg-black/5 border border-black/10 px-2 py-1 rounded-full">MUSIC</span><span class="text-[11px] font-bold bg-black/5 border border-black/10 px-2 py-1 rounded-full">LOUD MOMENTS</span></div></div>
      <div class="reveal d2 card-hover glass rounded-[22px] p-6"><div class="w-12 h-12 bg-white text-black rounded-2xl flex items-center justify-center"><i class="ph-fill ph-robot text-[24px]"></i></div><h3 class="font-bold text-[19px] mt-4">MCP + REST for AI</h3><p class="text-zinc-300 text-[14px] leading-relaxed mt-2">Any AI or app can call your hosted MCP at <b>/mcp</b> or REST with an API key. One key, synced everywhere.</p><div class="mt-4 flex gap-2 flex-wrap"><span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full">API KEY</span><span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full">MCP</span></div></div>
    </div>
    <div class="grid sm:grid-cols-3 gap-3 mt-3">
      <div class="reveal glass rounded-2xl p-4 flex items-center gap-3 card-hover"><i class="ph ph-translate text-[26px]"></i><div><b class="text-[14px]">Language detection</b><p class="text-zinc-400 text-[12px]">Auto detect, no setup needed</p></div></div>
      <div class="reveal d1 glass rounded-2xl p-4 flex items-center gap-3 card-hover"><i class="ph ph-users text-[26px]"></i><div><b class="text-[14px]">Speakers</b><p class="text-zinc-400 text-[12px]">Who said what, when</p></div></div>
      <div class="reveal d2 glass rounded-2xl p-4 flex items-center gap-3 card-hover"><i class="ph ph-timer text-[26px]"></i><div><b class="text-[14px]">Fast jobs</b><p class="text-zinc-400 text-[12px]">Queue, poll, done</p></div></div>
    </div>
  </section>

  <section id="how" class="reveal glass-white text-black rounded-[28px] p-5 sm:p-8 md:p-10">
    <div class="flex items-center gap-2 text-[12px] font-bold tracking-[0.2em]"><i class="ph-fill ph-play-circle"></i> HOW IT WORKS</div>
    <h2 class="font-display text-[32px] sm:text-[42px] md:text-[48px] font-bold leading-[0.95] mt-3">THREE STEPS.<br><span class="text-zinc-400">ZERO FRICTION.</span></h2>
    <div class="grid sm:grid-cols-3 gap-3 sm:gap-4 mt-7">
      <div class="border border-black/10 rounded-2xl p-5 bg-white/70 backdrop-blur"><div class="text-[42px] font-display font-bold text-zinc-200">01</div><div class="flex items-center gap-2 font-bold"><i class="ph ph-user-plus"></i> Sign up</div><p class="text-zinc-600 text-[14px] mt-1">Email + password. 30 seconds. Everything syncs.</p></div>
      <div class="border border-black/10 rounded-2xl p-5 bg-black text-white"><div class="text-[42px] font-display font-bold text-zinc-600">02</div><div class="flex items-center gap-2 font-bold"><i class="ph ph-link"></i> Paste link or upload</div><p class="text-zinc-400 text-[14px] mt-1">YouTube, TikTok, Instagram, X or mp4/mp3.</p></div>
      <div class="border border-black/10 rounded-2xl p-5 bg-white/70 backdrop-blur"><div class="text-[42px] font-display font-bold text-zinc-200">03</div><div class="flex items-center gap-2 font-bold"><i class="ph ph-waveform"></i> Get everything heard</div><p class="text-zinc-600 text-[14px] mt-1">Transcript + timeline + stats. Use it in your app via API key.</p></div>
    </div>
    <div class="mt-5 bg-black text-white rounded-2xl p-5 flex flex-col md:flex-row items-center justify-between gap-4"><div><b>Ready to hear your first video?</b><p class="text-zinc-400 text-[13px]">Free plan gives you 5 videos. No card needed.</p></div><button onclick="showAuth('signup')" class="btn-main bg-white text-black font-bold px-6 py-3 rounded-full shrink-0">Create free account <i class="ph-bold ph-arrow-right"></i></button></div>
  </section>

  <section id="pricing" class="py-11">
    <h2 class="reveal font-display text-[32px] sm:text-[44px] md:text-[52px] font-bold leading-none text-center">SIMPLE PRICING.<br><span class="text-zinc-500">USD OR NAIRA.</span></h2><p class="text-zinc-400 text-center mt-3">Pay with Stripe or Paystack. Cancel anytime.</p>
    <div class="grid md:grid-cols-3 gap-4 mt-8">
      <div class="reveal card-hover glass rounded-[24px] p-6"><span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full">FREE</span><h3 class="font-display text-[42px] font-bold mt-3">$0</h3><p class="text-zinc-400 text-[13px]">Perfect to test</p><ul class="mt-4 space-y-2 text-[14px] text-zinc-200"><li class="flex gap-2"><i class="ph-bold ph-check"></i> 5 videos / month</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> Up to 10 min per video</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> 1 API key</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> Transcript + sound events</li></ul><button onclick="showAuth('signup')" class="w-full mt-6 glass font-bold py-3 rounded-full hover:bg-white hover:text-black">Start free</button></div>
      <div class="reveal d1 card-hover glass-white text-black rounded-[24px] p-6 relative"><span class="absolute -top-3 left-1/2 -translate-x-1/2 bg-black text-white text-[11px] font-bold px-3 py-1 rounded-full whitespace-nowrap">MOST POPULAR • PRO</span><h3 class="font-display text-[42px] font-bold mt-2">$19 <span class="text-[16px] text-zinc-500">/ ₦25,000</span></h3><p class="text-zinc-600 text-[13px]">For creators & builders</p><ul class="mt-4 space-y-2 text-[14px]"><li class="flex gap-2"><i class="ph-bold ph-check"></i> 100 videos / month</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> Up to 60 min per video</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> 10 API keys</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> Priority processing</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> MCP for AI apps</li></ul><button onclick="goBilling()" class="btn-main w-full mt-6 bg-black text-white font-bold py-3 rounded-full">Upgrade to Pro <i class="ph-bold ph-arrow-right"></i></button></div>
      <div class="reveal d2 card-hover glass rounded-[24px] p-6"><span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full">SCALE</span><h3 class="font-display text-[42px] font-bold mt-3">$49 <span class="text-[16px] text-zinc-400">/ ₦65,000</span></h3><p class="text-zinc-400 text-[13px]">For teams & products</p><ul class="mt-4 space-y-2 text-[14px] text-zinc-200"><li class="flex gap-2"><i class="ph-bold ph-check"></i> 500 videos / month</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> Up to 180 min per video</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> 25 API keys</li><li class="flex gap-2"><i class="ph-bold ph-check"></i> Highest priority</li></ul><button onclick="goBilling()" class="w-full mt-6 glass font-bold py-3 rounded-full hover:bg-white hover:text-black">Upgrade to Scale</button></div>
    </div>
    <div class="reveal glass rounded-[22px] p-5 sm:p-6 mt-6"><div class="flex items-center gap-2 font-bold"><i class="ph-fill ph-code text-[20px]"></i> FOR DEVELOPERS</div><p class="text-zinc-300 text-[13px] mt-2">REST: POST /api/transcribe/url with header <b class="text-white">X-API-Key: vh_live_...</b> • MCP: connect your AI to <b class="text-white">/mcp</b> and call <b class="text-white">hear_from_url(url, api_key)</b></p><pre class="bg-black/80 border border-white/10 rounded-xl p-4 mt-3 overflow-auto text-[12px] text-zinc-300">curl -X POST https://YOUR-APP.onrender.com/api/transcribe/url \
  -H "X-API-Key: vh_live_..." -H "Content-Type: application/json" \
  -d '{"url":"https://youtube.com/watch?v=..."}'</pre></div>
  </section>
</div>

<div id="dashboard" class="hidden pb-16">
  <div class="flex flex-wrap items-end justify-between gap-3 pt-7"><div><h1 id="hello" class="font-display text-[30px] sm:text-[36px] md:text-[40px] font-bold leading-none">Dashboard</h1><p class="text-zinc-400 text-[14px] mt-2" id="planLine"></p></div><span id="usageBadge" class="bg-white text-black px-3 py-1.5 rounded-full text-[12px] font-bold">—</span></div>
  <div class="glass rounded-[20px] p-5 mt-5"><div class="flex justify-between"><b class="flex items-center gap-2"><i class="ph ph-chart-bar"></i> Usage this month</b><span id="usageText" class="text-zinc-300 text-[13px]"></span></div><div class="h-[10px] bg-zinc-800/80 rounded-full overflow-hidden mt-3"><div id="usageBar" class="h-full bg-white transition-all duration-700" style="width:0%"></div></div><p class="text-zinc-400 text-[13px] mt-2" id="usageHint"></p></div>
  <div class="flex gap-2 flex-wrap mt-5"><button class="tab active px-4 py-2.5 rounded-full bg-zinc-900/80 border border-white/20 text-[13px] font-bold" data-tab="transcribe"><i class="ph ph-film-strip"></i> Transcribe</button><button class="tab px-4 py-2.5 rounded-full bg-zinc-900/80 border border-white/20 text-[13px] font-bold" data-tab="history"><i class="ph ph-clock-counter-clockwise"></i> History</button><button class="tab px-4 py-2.5 rounded-full bg-zinc-900/80 border border-white/20 text-[13px] font-bold" data-tab="keys"><i class="ph ph-key"></i> API Keys</button><button class="tab px-4 py-2.5 rounded-full bg-zinc-900/80 border border-white/20 text-[13px] font-bold" data-tab="billing"><i class="ph ph-credit-card"></i> Billing</button></div>
  <div id="tab-transcribe" class="tab-content glass-strong rounded-[22px] p-5 md:p-6 mt-4"><h3 class="font-bold text-[18px] flex items-center gap-2"><i class="ph-fill ph-waveform"></i> New hear job</h3>
    <div class="grid md:grid-cols-2 gap-4 mt-4"><div class="bg-black/60 border border-white/10 rounded-2xl p-4"><label class="text-[13px] font-bold text-zinc-300">Video link — YouTube, TikTok, Instagram, X, mp4</label><input id="videoUrl" placeholder="https://..." class="bg-zinc-950 border-zinc-800 w-full px-4 py-3 rounded-xl mt-1"><button onclick="transcribeUrl()" class="btn-main w-full bg-white text-black font-bold py-3 rounded-full mt-3">Hear from link <i class="ph-bold ph-arrow-right"></i></button></div>
    <div class="bg-black/60 border border-white/10 rounded-2xl p-4"><label class="text-[13px] font-bold text-zinc-300">Or upload video / audio</label><input type="file" id="videoFile" accept="video/*,audio/*" class="bg-zinc-950 border-zinc-800 w-full px-4 py-3 rounded-xl mt-1"><button onclick="transcribeUpload()" class="w-full bg-zinc-900 border border-white/20 font-bold py-3 rounded-full mt-3 hover:bg-white hover:text-black"><i class="ph ph-upload-simple"></i> Upload & hear</button></div></div>
    <div id="transcribeMsg" class="text-zinc-400 text-[13px] mt-3"></div><div id="latestJob"></div></div>
  <div id="tab-history" class="hidden tab-content glass-strong rounded-[22px] p-5 md:p-6 mt-4"><h3 class="font-bold text-[18px] flex items-center gap-2"><i class="ph ph-clock-counter-clockwise"></i> Your history — synced</h3><p class="text-zinc-400 text-[13px]">Every job from web and API lives here.</p><div id="jobsList"></div></div>
  <div id="tab-keys" class="hidden tab-content glass-strong rounded-[22px] p-5 md:p-6 mt-4"><h3 class="font-bold text-[18px] flex items-center gap-2"><i class="ph ph-key"></i> API Keys</h3><p class="text-zinc-400 text-[13px]">Use these in your apps or AI tools. Header: <b class="text-white">X-API-Key</b>. Keep them secret like passwords.</p>
    <div class="flex gap-2 mt-3 flex-col sm:flex-row"><input id="keyName" placeholder="Key name, e.g. My App" class="bg-zinc-950 border-zinc-800 px-4 py-3 rounded-xl flex-1"><button onclick="createKey()" class="btn-main bg-white text-black font-bold px-5 py-3 rounded-full shrink-0">+ Create API key</button></div><div id="newKeyBox"></div><div id="keysList" class="mt-4"></div>
    <div class="bg-black/60 border border-white/10 rounded-2xl p-4 mt-4"><b class="flex items-center gap-2"><i class="ph ph-robot"></i> MCP for AI apps</b><p class="text-zinc-400 text-[13px] mt-1">MCP URL: <b class="text-white" id="mcpUrl"></b><br>Tool: <b class="text-white">hear_from_url(url, api_key)</b> — paste your key as the api_key param. Works in Claude, Cursor, VS Code.</p></div></div>
  <div id="tab-billing" class="hidden tab-content glass-strong rounded-[22px] p-5 md:p-6 mt-4"><h3 class="font-bold text-[18px] flex items-center gap-2"><i class="ph ph-credit-card"></i> Billing</h3><p class="text-zinc-400 text-[13px]" id="billingStatus"></p>
    <div class="flex gap-2 flex-wrap mt-4 items-center"><label class="text-[13px] font-bold">Pay with:</label><select id="payProvider" class="bg-zinc-950 border-zinc-800 px-3 py-2.5 rounded-xl w-[190px]"><option value="stripe">Stripe (USD / Card)</option><option value="paystack">Paystack (NGN / Naira)</option></select><label class="text-[13px] font-bold">Currency:</label><select id="payCurrency" class="bg-zinc-950 border-zinc-800 px-3 py-2.5 rounded-xl w-[130px]"><option value="usd">USD</option><option value="ngn">NGN</option></select></div>
    <div class="grid md:grid-cols-2 gap-4 mt-4"><div class="bg-white text-black rounded-2xl p-5 card-hover"><b>PRO</b><div class="font-display text-[32px] font-bold">$19 / ₦25,000</div><p class="text-zinc-600 text-[13px]">100 videos, 60 min, 10 keys</p><button onclick="checkout('pro')" class="btn-main w-full bg-black text-white font-bold py-3 rounded-full mt-3">Upgrade to Pro</button><button onclick="demoUpgrade('pro')" class="w-full bg-zinc-100 border border-black/10 font-bold py-3 rounded-full mt-2 hover:bg-zinc-200">Demo upgrade (no card)</button></div>
    <div class="bg-black border border-white/15 rounded-2xl p-5 card-hover"><b>SCALE</b><div class="font-display text-[32px] font-bold">$49 / ₦65,000</div><p class="text-zinc-400 text-[13px]">500 videos, 180 min, 25 keys</p><button onclick="checkout('scale')" class="btn-main w-full bg-white text-black font-bold py-3 rounded-full mt-3">Upgrade to Scale</button><button onclick="demoUpgrade('scale')" class="w-full bg-zinc-900 border border-white/20 font-bold py-3 rounded-full mt-2 hover:bg-white hover:text-black">Demo upgrade (no card)</button></div></div>
    <p class="text-zinc-400 text-[13px] mt-3">Demo upgrade works instantly when Stripe/Paystack keys are not set. In production, checkout opens Stripe or Paystack and webhooks auto-upgrade the plan.</p><button onclick="cancelPlan()" class="bg-zinc-900 border border-white/20 font-bold px-4 py-2.5 rounded-full hover:bg-white hover:text-black mt-2">Cancel to Free</button><div id="billingMsg" class="text-zinc-400 text-[13px] mt-2"></div></div>
</div>

<div id="authModal" class="hidden fixed inset-0 bg-black/80 backdrop-blur-md flex items-center justify-center z-50 p-4"><div class="glass-strong rounded-[24px] p-6 w-full max-w-[420px]"><div class="flex justify-between items-center"><h2 id="authTitle" class="font-display text-[24px] font-bold">Create account</h2><button onclick="hideAuth()" class="w-9 h-9 rounded-full bg-zinc-900 border border-white/20 flex items-center justify-center hover:bg-white hover:text-black shrink-0"><i class="ph-bold ph-x"></i></button></div><p class="text-zinc-400 text-[13px] mt-1">Email + password. Everything syncs across web and API.</p>
<label class="text-[13px] font-bold text-zinc-300 mt-4 block">Name</label><input id="authName" placeholder="Your name" class="bg-black border-zinc-800 w-full px-4 py-3 rounded-xl mt-1"><label class="text-[13px] font-bold text-zinc-300 block mt-2">Email</label><input id="authEmail" placeholder="you@example.com" class="bg-black border-zinc-800 w-full px-4 py-3 rounded-xl mt-1"><label class="text-[13px] font-bold text-zinc-300 block mt-2">Password (6+ chars)</label><input id="authPass" type="password" placeholder="••••••••" class="bg-black border-zinc-800 w-full px-4 py-3 rounded-xl mt-1"><button id="authSubmit" class="btn-main w-full bg-white text-black font-bold py-3.5 rounded-full mt-4">Create account</button><p class="text-zinc-400 text-[13px] text-center cursor-pointer mt-3 hover:text-white" onclick="toggleAuth()">Already have an account? Log in</p><div id="authMsg" class="text-zinc-400 text-[13px] mt-2"></div></div></div>

</div>
<div id="toast" class="hidden fixed bottom-5 right-5 bg-white text-black px-4 py-3 rounded-xl font-bold z-[99] shadow-2xl"></div>
<script>
/* CHANGING IMAGES SLIDESHOW - NO VIDEO - preload, auto-change every 5s, dots + arrows, respect reduced motion + data saver */
(function(){
  var slides=document.querySelectorAll('.img-slide');
  var dots=document.querySelectorAll('.slide-dot');
  var label=document.getElementById('slideLabel');
  var count=document.getElementById('slideCount');
  var nextBtn=document.getElementById('slideNext');
  var prevBtn=document.getElementById('slidePrev');
  var fallback=document.getElementById('imgFallback');
  if(!slides.length) return;
  var current=0, timer=null;
  var prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var conn = navigator.connection || {};
  var saveData = conn.saveData === true;
  var slow = (conn.effectiveType||'')==='slow-2g' || (conn.effectiveType||'')==='2g';
  // Preload all images fast, after first paint
  slides.forEach(function(img, i){ if(i>0){ var pre=new Image(); pre.src=img.src; } });
  function show(n){
    current = (n + slides.length) % slides.length;
    slides.forEach(function(s,i){ s.classList.toggle('active', i===current); });
    dots.forEach(function(d,i){ d.classList.toggle('active', i===current); });
    if(label) label.textContent = slides[current].getAttribute('data-label') || '';
    if(count) count.textContent = (current+1)+' / '+slides.length;
  }
  function start(){ stop(); if(prefersReduced || saveData || slow) return; timer=setInterval(function(){ show(current+1); }, 5000); }
  function stop(){ if(timer){ clearInterval(timer); timer=null; } }
  function restart(){ stop(); start(); }
  if(nextBtn) nextBtn.addEventListener('click', function(){ show(current+1); restart(); });
  if(prevBtn) prevBtn.addEventListener('click', function(){ show(current-1); restart(); });
  dots.forEach(function(d){ d.addEventListener('click', function(){ show(parseInt(d.getAttribute('data-dot'),10)); restart(); }); });
  document.addEventListener('visibilitychange', function(){ if(document.hidden) stop(); else start(); });
  // Pause when user hovers controls, resume after
  var wrap=document.getElementById('bgWrap');
  if(wrap){ wrap.addEventListener('mouseenter', stop); wrap.addEventListener('mouseleave', start); }
  // Subtle parallax on scroll - moves whole image wrap, cheap
  var ticking=false;
  window.addEventListener('scroll', function(){ if(ticking) return; ticking=true; requestAnimationFrame(function(){ var y=window.scrollY||0; if(wrap) wrap.style.transform='translateY('+(y*0.08)+'px)'; ticking=false; }); }, {passive:true});
  show(0); start();
})();
/* REVEAL ON SCROLL */
var io=new IntersectionObserver(function(entries){ entries.forEach(function(e){ if(e.isIntersecting){ e.target.classList.add('visible'); io.unobserve(e.target); } }); }, {threshold:0.12});
document.querySelectorAll('.reveal').forEach(function(el){ io.observe(el); });
/* CORE APP - same API as before */
let token = localStorage.getItem('vh_token')||''; let user=null; let authMode='signup';
function toast(m){let t=document.getElementById('toast'); t.textContent=m; t.classList.remove('hidden'); setTimeout(()=>t.classList.add('hidden'),3500)}
function showAuth(m){authMode=m; document.getElementById('authTitle').textContent=m==='signup'?'Create account':'Welcome back'; document.getElementById('authSubmit').textContent=m==='signup'?'Create account':'Log in'; document.getElementById('authModal').classList.remove('hidden')}
function hideAuth(){document.getElementById('authModal').classList.add('hidden')}
function toggleAuth(){showAuth(authMode==='signup'?'login':'signup')}
document.getElementById('btnLoginTop').onclick=()=>showAuth('login'); document.getElementById('btnSignupTop').onclick=()=>showAuth('signup');
document.getElementById('btnLogout').onclick=async()=>{await fetch('/api/auth/logout',{method:'POST'}); localStorage.removeItem('vh_token'); token=''; location.reload()};
document.getElementById('authSubmit').onclick=async()=>{
  let email=document.getElementById('authEmail').value.trim(), pass=document.getElementById('authPass').value, name=document.getElementById('authName').value.trim();
  if(!email||!pass) return document.getElementById('authMsg').textContent='Enter email and password';
  let url=authMode==='signup'?'/api/auth/signup':'/api/auth/login';
  let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email,password:pass,name})});
  let j=await r.json(); if(!r.ok) return document.getElementById('authMsg').textContent=j.detail||'Error';
  token=j.token; localStorage.setItem('vh_token',token); hideAuth(); toast('Welcome!'); loadMe();
};
async function api(path, opts={}){ opts.headers=Object.assign({'Content-Type':'application/json','Authorization':'Bearer '+token}, opts.headers||{}); let r=await fetch(path,opts); let j=await r.json().catch(()=>({})); if(!r.ok) throw new Error(j.detail||JSON.stringify(j)); return j; }
async function loadMe(){ try{ let j=await api('/api/auth/me'); user=j.user; document.getElementById('landing').classList.add('hidden'); document.getElementById('dashboard').classList.remove('hidden'); document.getElementById('btnLoginTop').classList.add('hidden'); document.getElementById('btnSignupTop').classList.add('hidden'); document.getElementById('btnLogout').classList.remove('hidden'); document.getElementById('userEmail').textContent=user.email; document.getElementById('hello').textContent='Hello, '+(user.name||user.email.split('@')[0]); document.getElementById('planLine').textContent='Plan: '+user.plan.toUpperCase()+' • '+user.plan_details.videos_per_month+' videos/month • '+user.plan_details.max_minutes+' min max • '+user.plan_details.api_keys+' API keys'; document.getElementById('mcpUrl').textContent=location.origin+'/mcp'; loadUsage(); loadJobs(); loadKeys(); loadBilling(); }catch(e){ document.getElementById('landing').classList.remove('hidden'); document.getElementById('dashboard').classList.add('hidden'); } }
async function loadUsage(){ let u=await api('/api/billing/usage'); document.getElementById('usageText').textContent=u.used+' / '+u.limit+' videos'; document.getElementById('usageBar').style.width=u.percent+'%'; document.getElementById('usageBadge').textContent=u.used+' / '+u.limit+' used'; document.getElementById('usageHint').textContent=u.remaining>0?u.remaining+' videos left this month.':'Limit reached — upgrade in Billing to continue.'; }
async function loadBilling(){ let s=await api('/api/billing/subscription'); document.getElementById('billingStatus').textContent='Current: '+s.plan.toUpperCase()+' • Status: '+s.subscription_status+' • Usage: '+s.usage_this_month+' / '+s.plan_details.videos_per_month; }
function switchTab(name){ document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active', t.dataset.tab===name)); ['transcribe','history','keys','billing'].forEach(n=>{ let el=document.getElementById('tab-'+n); el.classList.toggle('hidden', n!==name); if(n===name){ el.classList.remove('tab-content'); void el.offsetWidth; el.classList.add('tab-content'); } }); }
document.querySelectorAll('.tab').forEach(t=>t.onclick=()=>switchTab(t.dataset.tab));
function goBilling(){ if(!user) return showAuth('signup'); switchTab('billing'); document.getElementById('dashboard').scrollIntoView({behavior:'smooth'}); }
async function quickTranscribe(){ if(!user) return showAuth('signup'); let url=document.getElementById('landingUrl').value.trim(); if(!url) return toast('Paste a video link first'); document.getElementById('videoUrl').value=url; switchTab('transcribe'); document.getElementById('dashboard').scrollIntoView({behavior:'smooth'}); transcribeUrl(); }
async function transcribeUrl(){ let url=document.getElementById('videoUrl').value.trim(); if(!url) return toast('Paste a link'); document.getElementById('transcribeMsg').textContent='Starting job...'; try{ let j=await api('/api/transcribe/url',{method:'POST',body:JSON.stringify({url})}); document.getElementById('transcribeMsg').textContent='Job '+j.job_id+' queued. Polling...'; pollJob(j.job_id); }catch(e){ document.getElementById('transcribeMsg').textContent='Error: '+e.message; toast(e.message); } }
async function transcribeUpload(){ let f=document.getElementById('videoFile').files[0]; if(!f) return toast('Choose a file'); let fd=new FormData(); fd.append('file',f); document.getElementById('transcribeMsg').textContent='Uploading...'; let r=await fetch('/api/transcribe/upload',{method:'POST',headers:{'Authorization':'Bearer '+token},body:fd}); let j=await r.json(); if(!r.ok) return document.getElementById('transcribeMsg').textContent='Error: '+(j.detail||'upload failed'); document.getElementById('transcribeMsg').textContent='Job '+j.job_id+' queued. Polling...'; pollJob(j.job_id); }
async function pollJob(id){ let box=document.getElementById('latestJob'); box.innerHTML='<div class="shimmer rounded-2xl h-[110px] mt-4"></div><p class="text-zinc-400 text-[13px] mt-2">Processing… transcript + sound events building</p>'; for(let i=0;i<40;i++){ let j=await api('/api/jobs/'+id); box.innerHTML=renderJob(j); if(j.status==='completed'||j.status==='failed') break; await new Promise(r=>setTimeout(r,3000)); } loadJobs(); loadUsage(); }
function renderJob(j){ let badge=j.status==='completed'?'bg-white text-black':j.status==='failed'?'bg-black text-white border border-white':'bg-zinc-800 text-white border border-white/20'; let segs=(j.segments||[]).slice(0,8).map(s=>`<div style="font-size:13px;margin:6px 0"><b>[${s.start}s - ${s.end}s]</b> ${s.text}</div>`).join(''); let sounds=(j.sound_events||[]).slice(0,6).map(s=>`<span class="text-[11px] font-bold bg-white/10 border border-white/15 px-2 py-1 rounded-full inline-block m-1">${s.label} ${s.start}s</span>`).join(''); return `<div class="border border-white/10 rounded-2xl p-4 mt-4 bg-black/50 backdrop-blur-md"><div class="flex justify-between gap-2"><b class="text-[14px]">${j.url||j.filename||'Video'}</b><span class="${badge} px-2.5 py-1 rounded-full text-[11px] font-bold">${j.status} ${j.progress||0}%</span></div><p class="text-zinc-400 text-[13px] mt-1">${j.heard_summary||''} ${j.error||''}</p><div>${segs}</div><div class="mt-2">${sounds}</div>${j.transcript?`<details class="mt-3"><summary class="cursor-pointer font-bold">Full transcript</summary><p style="white-space:pre-wrap;font-size:14px;line-height:1.6" class="mt-2 text-zinc-200">${j.transcript}</p></details>`:''}</div>`; }
async function loadJobs(){ let j=await api('/api/jobs'); document.getElementById('jobsList').innerHTML=j.jobs.length?j.jobs.map(renderJob).join(''):'<p class="text-zinc-400 text-[13px]">No jobs yet. Transcribe your first video above.</p>'; }
async function loadKeys(){ let k=await api('/api/keys'); document.getElementById('keysList').innerHTML=k.keys.length?k.keys.map(x=>`<div class="border border-white/10 rounded-2xl p-4 bg-black/50 backdrop-blur-md flex justify-between gap-2"><div><b>${x.name}</b> <span class="text-zinc-400 text-[13px]">${x.prefix} • ${x.revoked?'Revoked':'Active'} • ${new Date(x.created_at*1000).toLocaleDateString()}</span></div><button class="bg-zinc-900 border border-white/20 font-bold px-3 py-2 rounded-full hover:bg-white hover:text-black text-[13px] shrink-0" onclick="revokeKey('${x.id}')">Revoke</button></div>`).join(''):'<p class="text-zinc-400 text-[13px]">No keys yet. Create one to use the API or MCP.</p>'; }
async function createKey(){ let name=document.getElementById('keyName').value.trim()||'Default Key'; try{ let k=await api('/api/keys',{method:'POST',body:JSON.stringify({name})}); document.getElementById('newKeyBox').innerHTML=`<div class="bg-black border border-dashed border-white rounded-xl p-3 mt-3 break-all font-mono text-[13px]"><b>Your new key (copy now, it will not show again):</b><br>${k.key}<br><button class="bg-white text-black font-bold px-4 py-2 rounded-full mt-2 hover:bg-zinc-200" onclick="navigator.clipboard.writeText('${k.key}');toast('Copied!')">Copy key</button></div>`; loadKeys(); toast('API key created'); }catch(e){ toast(e.message); } }
async function revokeKey(id){ if(!confirm('Revoke this key? Apps using it will stop working.')) return; await api('/api/keys/'+id,{method:'DELETE'}); loadKeys(); toast('Key revoked'); }
async function checkout(plan){ let provider=document.getElementById('payProvider').value, currency=document.getElementById('payCurrency').value; document.getElementById('billingMsg').textContent='Creating checkout...'; try{ let j=await api('/api/billing/checkout',{method:'POST',body:JSON.stringify({plan,provider,currency})}); if(j.demo){ document.getElementById('billingMsg').textContent=j.message; } else { window.open(j.checkout_url,'_blank'); document.getElementById('billingMsg').textContent='Checkout opened in new tab. After payment, webhook will upgrade you. Use Demo upgrade to test instantly.'; } }catch(e){ document.getElementById('billingMsg').textContent='Error: '+e.message; } }
async function demoUpgrade(plan){ let j=await api('/api/billing/demo-upgrade',{method:'POST',body:JSON.stringify({plan})}); user=j.user; toast('Upgraded to '+plan); loadMe(); switchTab('billing'); }
async function cancelPlan(){ if(!confirm('Cancel to Free?')) return; await api('/api/billing/cancel',{method:'POST'}); loadMe(); toast('Cancelled to Free'); }
if(token) loadMe();
</script>
<script>
/* SPLASH CONTROLLER - SHOWS FROM FIRST PAINT, BEFORE LOAD - FIRST OPEN = FULL, RETURNING = QUICK */
(function(){
  var splash=document.getElementById('splash');
  var fill=document.getElementById('splashFill');
  var pct=document.getElementById('splashPercent');
  if(!splash) return;
  var isFirst = window.__VH_FIRST_OPEN !== false;
  var start = window.__VH_SPLASH_START || Date.now();
  var minTime = isFirst ? 1100 : 550;
  var maxTime = isFirst ? 3500 : 1200;
  var progress = 0; var done=false;
  function setP(v){ progress=Math.min(100,Math.max(0,v)); if(fill) fill.style.width=progress+'%'; if(pct) pct.textContent='LOADING '+Math.round(progress)+'%'; }
  var tick=setInterval(function(){ if(progress<88) setP(progress + (isFirst? 8: 18) + Math.random()*6); }, isFirst? 170: 90);
  function finish(){
    if(done) return; done=true; clearInterval(tick); if(window.__VH_EARLY_IV) clearInterval(window.__VH_EARLY_IV); setP(100);
    setTimeout(function(){
      splash.classList.add('hide');
      document.documentElement.classList.remove('is-loading');
      document.body.style.overflow='';
      setTimeout(function(){ if(splash.parentNode) splash.parentNode.removeChild(splash); }, 720);
    }, 380);
  }
  function tryFinish(){
    var elapsed = Date.now()-start;
    var wait = Math.max(0, minTime - elapsed);
    setTimeout(function(){
      if(document.fonts && document.fonts.ready){ document.fonts.ready.then(function(){ finish(); }).catch(function(){ finish(); }); } else { finish(); }
    }, wait);
  }
  if(document.readyState==='complete'){ tryFinish(); } else { window.addEventListener('load', tryFinish); }
  setTimeout(finish, maxTime);
  splash.addEventListener('click', finish);
})();
</script>
</body></html>
INDEX_HTML_EOF

ENV PORT=8000 WHISPER_MODEL=small WHISPER_DEVICE=cpu PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "server.py"]
