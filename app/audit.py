import json, logging
from .models import EventLog, PredictionLog
log = logging.getLogger("opspilot.audit")

def event(session_factory, name, **detail):
    log.info("%s %s", name, detail)
    with session_factory() as s:
        s.add(EventLog(event=name, detail=json.dumps(detail, default=str)[:2000])); s.commit()

def prediction(session_factory, p):
    with session_factory() as s:
        s.add(PredictionLog(order_id=p["order_id"], probability=p["risk_probability"], category=p["risk_category"], model_version=p["model_version"])); s.commit()
