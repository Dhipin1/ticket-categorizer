import argparse
import joblib
from utils import routing_decision

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["pipeline"]
    threshold = args.threshold if args.threshold is not None else float(bundle.get("threshold", 0.60))

    print("Enter ticket text. Ctrl+C to stop.\n")
    while True:
        text = input("Ticket> ").strip()
        if not text:
            continue

        prob = model.predict_proba([text])[0]
        pred = model.classes_[prob.argmax()]
        conf = float(prob.max())

        route, prio = routing_decision(pred, conf, threshold, text)

        print(f"Predicted: {pred} | confidence={conf:.2f}")
        print(f"Route:     {route} (threshold={threshold:.2f})")
        print(f"Priority:  {prio}\n")

if __name__ == "__main__":
    main()