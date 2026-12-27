"""Split the pickled pipeline into portable parts: XGBoost native model + sklearn preprocessor. No retraining."""
from pathlib import Path
import joblib

def export(model, art):
    clf = model.named_steps["clf"]
    if not hasattr(clf, "get_booster"): 
        for n in ("delivery_booster.ubj", "delivery_preprocessor.joblib"): (art / n).unlink(missing_ok=True)
        return
    clf.save_model(art / "delivery_booster.ubj")
    joblib.dump(model.named_steps["pre"], art / "delivery_preprocessor.joblib")

if __name__ == "__main__":
    art = Path(__file__).resolve().parent.parent / "ml" / "artifacts"
    export(joblib.load(art / "delivery_model.joblib"), art)
