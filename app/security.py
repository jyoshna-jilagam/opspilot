"""Hardening: security headers, per-IP rate limiting of write/chat endpoints, JSON error pages for /api."""
import hmac, time
from collections import defaultdict, deque
from flask import jsonify, request

LIMITS = {("POST", "/api/actions"): 20, ("PATCH", "/api/actions"): 40, ("POST", "/api/assistant/chat"): 30, ("POST", "/api/investigations"): 20, ("POST", "/api/ml/delivery/predict"): 60}  # requests / minute / IP
_hits = defaultdict(deque)

def init_security(app):
    app.config.setdefault("RATE_LIMIT", True)

    @app.before_request
    def basic_auth():
        """Optional: set OPSPILOT_USER and OPSPILOT_PASSWORD to require HTTP Basic auth (health stays open)."""
        user, pw = app.config["CFG"].get("AUTH_USER"), app.config["CFG"].get("AUTH_PASSWORD")
        if not (user and pw) or request.path == "/api/health": return None
        a = request.authorization
        if a and a.type == "basic" and hmac.compare_digest((a.username or "").encode(), user.encode()) & hmac.compare_digest((a.password or "").encode(), pw.encode()):
            return None
        return jsonify({"error": "Authentication required"}), 401, {"WWW-Authenticate": 'Basic realm="OpsPilot"'}

    @app.before_request
    def rate_limit():
        if not app.config["RATE_LIMIT"] or request.method == "GET":
            return None
        path = "/api/actions" if request.path.startswith("/api/actions") else request.path
        limit = LIMITS.get((request.method, path))
        if not limit:
            return None
        q = _hits[(request.remote_addr, request.method, path)]; now = time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return jsonify({"error": "Too many requests. Please slow down."}), 429
        q.append(now)

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        return resp

    def _err(msg, code):
        return jsonify({"error": msg}), code
    app.register_error_handler(404, lambda e: _err("Not found", 404))
    app.register_error_handler(405, lambda e: _err("Method not allowed", 405))
    app.register_error_handler(413, lambda e: _err("Request too large", 413))
    app.register_error_handler(500, lambda e: _err("Internal server error", 500))
