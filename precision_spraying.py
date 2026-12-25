
import argparse
import json

from pathlib import Path
from datetime import datetime
from pest_detection import detect_pest

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results"

CONFIDENCE_THRESHOLD = 0.80

PEST_CLASSES = [
    "aphids",
    "caterpillars",
    "whiteflies",
    "beetles"
]

# Precision spraying decision simulation
def spraying_decision(pest_class, confidence):

    if confidence < CONFIDENCE_THRESHOLD:

        action = "MANUAL REVIEW REQUIRED"
        spray_status = "OFF"
        reason = "Low prediction confidence"

    elif pest_class == "healthy":

        action = "NO SPRAYING REQUIRED"
        spray_status = "OFF"
        reason = "Healthy crop predicted"

    elif pest_class in PEST_CLASSES:

        action = "SIMULATED SPRAY REQUEST"
        spray_status = "SIMULATED ON"
        reason = "Pest category predicted"

    else:

        action = "UNKNOWN CLASS"
        spray_status = "OFF"
        reason = "Manual inspection required"

    result = {
        "timestamp": datetime.now().isoformat(),
        "predicted_class": pest_class,
        "confidence": round(confidence, 4),
        "action": action,
        "spray_status": spray_status,
        "reason": reason,
        "simulation_only": True
    }

    return result


# Save simulation results
def save_results(result):

    RESULTS_PATH.mkdir(exist_ok=True)

    output_file = RESULTS_PATH / "spraying_log.json"

    with open(output_file, "w") as file:
        json.dump(result, file, indent=4)

    print("Simulation log saved:", output_file)


# Display simulation results
def display_results(result):

    print("\nPRECISION SPRAYING SIMULATION")
    print("--------------------------------")
    print("Pest Class:", result["predicted_class"])

    print(
        "Confidence:",
        f'{result["confidence"] * 100:.2f}%'
    )

    print("Action:", result["action"])
    print("Sprayer Status:", result["spray_status"])
    print("Reason:", result["reason"])

    print("\nSimulation only.")
    print("No physical spraying equipment is activated.")


# Main program
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Precision Spraying Simulation"
    )

    parser.add_argument(
        "image",
        help="Path to agricultural input image"
    )

    args = parser.parse_args()

    pest_class, confidence = detect_pest(args.image)

    result = spraying_decision(
        pest_class, confidence
    )

    display_results(result)
    save_results(result)
