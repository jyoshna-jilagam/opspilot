import logging
from flask import Flask
from .config import get_config
from .models import make_engine, make_session_factory
from .rag import PolicyIndex

def create_app(overrides=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = get_config(overrides)
    app = Flask(__name__)
    engine = make_engine(cfg["DATABASE_URL"])
    app.config.update(CFG=cfg, ENGINE=engine, SESSION=make_session_factory(engine), RAG=PolicyIndex(cfg["DOCS_DIR"], cfg["KNOWLEDGE_FILE"]))
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # reject oversized request bodies
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)  # correct client IP behind a hosting proxy
    from .security import init_security
    init_security(app)
    from .routes import bp
    app.register_blueprint(bp)
    return app
