# SolarScope — Production & Deployment Guide

## 1. System Requirements & Architecture
- **Runtime**: Python 3.10 to 3.14 (64-bit)
- **Framework**: FastAPI (ASGI backend) served via Uvicorn
- **Frontend**: Lightweight vanilla HTML5 / CSS3 / ES6 (no Node.js build step required)
- **Memory Recommendation**: 4 GB RAM minimum (8 GB recommended for full parallel training)
- **Disk Space**: ~350 MB including dataset and pre-trained joblib bundles

---

## 2. Environment Configuration
Copy `.env.example` to `.env` if environment customization is desired:
```bash
PORT=8000
HOST=127.0.0.1
DEBUG=False
DATASET_PATH=backend/Solar Cell data set.csv
```

---

## 3. Production Launch with Uvicorn
```bash
# Development (hot reload)
uvicorn backend.main:app --reload --port 8000

# Production (multi-worker)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## 4. Reverse Proxy (Nginx) Configuration
```nginx
server {
    listen 80;
    server_name solarscope.example.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

---

## 5. Automated Health & Integration Monitoring
- Health endpoint: `GET /api/health`
- API documentation: `GET /docs` (Swagger UI) and `GET /redoc`
- Full test suite: `pytest tests/`
