from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey, Float, inspect, text
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()
STATUSES = ("Open", "In Progress", "Resolved")
PRIORITIES = ("Low", "Medium", "High")

def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Action(Base):
    __tablename__ = "actions"
    id = Column(Integer, primary_key=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, default="")
    priority = Column(String(10), default="Medium")
    owner = Column(String(80), default="")
    source = Column(String(40), default="manual")  # manual | assistant | anomaly | prediction
    status = Column(String(20), default="Open")
    created_at = Column(DateTime, default=now)
    updated_at = Column(DateTime, default=now)
    history = relationship("ActionHistory", back_populates="action", order_by="ActionHistory.id")

    def to_dict(self, with_history=False):
        d = {"id": self.id, "title": self.title, "description": self.description, "priority": self.priority,
             "owner": self.owner, "source": self.source, "status": self.status,
             "created_at": self.created_at.isoformat(), "updated_at": self.updated_at.isoformat()}
        if with_history:
            d["history"] = [h.to_dict() for h in self.history]
        return d

class ActionHistory(Base):
    __tablename__ = "action_history"
    id = Column(Integer, primary_key=True)
    action_id = Column(Integer, ForeignKey("actions.id"), nullable=False)
    event = Column(String(200))
    at = Column(DateTime, default=now)
    action = relationship("Action", back_populates="history")
    def to_dict(self):
        return {"event": self.event, "at": self.at.isoformat()}

class Investigation(Base):
    __tablename__ = "investigations"
    id = Column(Integer, primary_key=True)
    question = Column(Text, nullable=False)
    seller_id = Column(String(32), nullable=False)
    report = Column(Text, nullable=False)          # JSON; the proposed action is read from here, never from the client
    status = Column(String(12), default="pending")  # pending | approved | rejected
    decided_by = Column(String(80))
    decided_at = Column(DateTime)
    action_id = Column(Integer, ForeignKey("actions.id"))
    created_at = Column(DateTime, default=now)

class PredictionLog(Base):
    __tablename__ = "prediction_log"
    id = Column(Integer, primary_key=True)
    order_id = Column(String(32), nullable=False)
    probability = Column(Float)
    category = Column(String(10))
    model_version = Column(String(16))
    at = Column(DateTime, default=now)

class EventLog(Base):
    __tablename__ = "event_log"
    id = Column(Integer, primary_key=True)
    event = Column(String(60), nullable=False)
    detail = Column(Text)
    at = Column(DateTime, default=now)

INDEXES = (("orders", "order_id"), ("orders", "seller_id"), ("actions", "status"), ("action_history", "action_id"))

def make_engine(url):
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    tables = inspect(engine).get_table_names()
    with engine.begin() as c:
        for t, col in INDEXES:
            if t in tables: c.execute(text(f"create index if not exists ix_{t}_{col} on {t} ({col})"))
    return engine

def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
