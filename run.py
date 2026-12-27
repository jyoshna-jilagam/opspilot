import os, threading
from app import create_app
from app import ml_service
from app.config import get_config

app = create_app()

def _warm():  # load model + features once so the first prediction is fast
    d = app.config["CFG"]["ARTIFACT_DIR"]
    try:
        ml_service.load_artifacts(d)
        ml_service._order_features(app.config["ENGINE"], "warmup", d)
    except Exception:  # OrderNotFound is expected for the dummy id; missing model is reported by the API
        pass
threading.Thread(target=_warm, daemon=True).start()

if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1", port=int(os.getenv("PORT", 5000)))
