
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

from sklearn.model_selection import train_test_split


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
DATASET_PATH = PROJECT_ROOT / "datasets" / "ai4i2020.csv"

BROKER_HOST = "localhost"
BROKER_PORT = 1883

TELEMETRY_TOPIC = "factory/machine/+/telemetry"
STATUS_TOPIC = "factory/system/status"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


# ==================================================
# 2. LOAD TRAINED AI MODELS
# ==================================================

print("Loading trained AI models...")

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

random_forest = joblib.load(
    MODEL_DIR / "optimized_random_forest.pkl"
)

isolation_forest = joblib.load(
    MODEL_DIR / "isolation_forest.pkl"
)

with open(MODEL_DIR / "optimal_threshold.json", "r") as file:
    threshold_info = json.load(file)

FAILURE_THRESHOLD = float(
    threshold_info.get(
        "optimal_threshold",
        threshold_info.get("threshold", 0.33)
    )
)

print("AI models loaded successfully.")
print(
    f"Failure probability threshold: {FAILURE_THRESHOLD:.2f}"
)


# ==================================================
# 3. CALIBRATE ANOMALY SEVERITY
# ==================================================

print("Preparing anomaly score reference...")

dataset = pd.read_csv(DATASET_PATH)

X = dataset[FEATURES]
y = dataset["Machine failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

normal_training_data = X_train.loc[y_train == 0]

# Preserve feature names after preprocessing
normal_transformed = pd.DataFrame(
    preprocessor.transform(normal_training_data),
    columns=preprocessor.get_feature_names_out()
)

normal_scores = isolation_forest.score_samples(
    normal_transformed
)

LOW_SCORE_LIMIT = float(
    np.percentile(normal_scores, 1)
)

HIGH_SCORE_LIMIT = float(
    np.percentile(normal_scores, 95)
)

if HIGH_SCORE_LIMIT <= LOW_SCORE_LIMIT:
    raise ValueError(
        "Invalid anomaly score calibration limits."
    )

print("Anomaly reference prepared successfully.")


# ==================================================
# 4. MACHINE HEALTH CATEGORY
# ==================================================

def get_health_category(score):

    if score >= 80:
        return "Healthy"

    elif score >= 60:
        return "Good"

    elif score >= 40:
        return "Warning"

    elif score >= 20:
        return "Poor"

    else:
        return "Critical"


# ==================================================
# 5. MAINTENANCE PRIORITY
# ==================================================

def get_maintenance_priority(
    health_category,
    failure_probability,
    anomaly_severity
):

    if (
        health_category == "Critical"
        or failure_probability >= 70
    ):
        return "Urgent"

    elif (
        health_category == "Poor"
        or failure_probability >= 33
        or anomaly_severity >= 70
    ):
        return "High"

    elif (
        health_category == "Warning"
        or anomaly_severity >= 40
    ):
        return "Medium"

    return "Routine"


def get_recommendation(priority):

    recommendations = {

        "Urgent": (
            "Arrange immediate inspection. "
            "Assess whether the machine should be stopped."
        ),

        "High": (
            "Schedule priority maintenance and inspect "
            "temperature, speed, torque and tool wear."
        ),

        "Medium": (
            "Monitor the machine closely and plan "
            "a maintenance check."
        ),

        "Routine": (
            "Continue normal monitoring and follow "
            "the maintenance schedule."
        )
    }

    return recommendations[priority]


# ==================================================
# 6. PROCESS SENSOR DATA USING AI MODELS
# ==================================================

def process_sensor_data(sensor_data):

    machine_id = sensor_data["machine_id"]

    # Convert incoming MQTT data into a DataFrame
    input_data = pd.DataFrame([{

        "Type": sensor_data["machine_type"],

        "Air temperature [K]": float(
            sensor_data["air_temperature"]
        ),

        "Process temperature [K]": float(
            sensor_data["process_temperature"]
        ),

        "Rotational speed [rpm]": float(
            sensor_data["rotational_speed"]
        ),

        "Torque [Nm]": float(
            sensor_data["torque"]
        ),

        "Tool wear [min]": float(
            sensor_data["tool_wear"]
        )

    }])

    # Apply the original training preprocessor
    # Preserve transformed feature names
    transformed_data = pd.DataFrame(
        preprocessor.transform(input_data),
        columns=preprocessor.get_feature_names_out()
    )

    # Random Forest failure prediction
    failure_probability = float(
        random_forest.predict_proba(
            transformed_data
        )[0][1]
    )

    failure_risk = failure_probability * 100

    predicted_failure = (
        failure_probability >= FAILURE_THRESHOLD
    )

    # Isolation Forest anomaly detection
    raw_anomaly_score = float(
        isolation_forest.score_samples(
            transformed_data
        )[0]
    )

    anomaly_severity = np.clip(
        (
            HIGH_SCORE_LIMIT - raw_anomaly_score
        ) / (
            HIGH_SCORE_LIMIT - LOW_SCORE_LIMIT
        ) * 100,
        0,
        100
    )

    # Project-defined machine health score
    health_score = 100 - (
        0.70 * failure_risk
        + 0.30 * anomaly_severity
    )

    health_score = float(
        np.clip(health_score, 0, 100)
    )

    health_category = get_health_category(
        health_score
    )

    # Determine maintenance priority
    priority = get_maintenance_priority(
        health_category,
        failure_risk,
        float(anomaly_severity)
    )

    recommendation = get_recommendation(
        priority
    )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    # Prepare final health result
    health_result = {

        "machine_id": machine_id,

        "timestamp": timestamp,

        "health_score": round(
            health_score, 2
        ),

        "health_category": health_category,

        "failure_probability": round(
            failure_probability, 4
        ),

        "failure_risk_percent": round(
            failure_risk, 2
        ),

        "predicted_failure": bool(
            predicted_failure
        ),

        "anomaly_severity": round(
            float(anomaly_severity), 2
        ),

        "maintenance_priority": priority,

        "recommendation": recommendation,

        "sensor_data": sensor_data
    }

    return health_result


# ==================================================
# 7. MQTT CONNECTION CALLBACK
# ==================================================

def on_connect(
    client,
    userdata,
    flags,
    reason_code,
    properties
):

    if reason_code == 0:

        print("\nConnected to MQTT broker!")

        client.subscribe(
            TELEMETRY_TOPIC,
            qos=1
        )

        client.publish(
            STATUS_TOPIC,
            json.dumps({

                "service": "AI inference engine",

                "status": "online",

                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat()

            }),
            qos=1
        )

        print(
            f"Subscribed to: {TELEMETRY_TOPIC}"
        )

    else:

        print(
            f"MQTT connection failed: {reason_code}"
        )


# ==================================================
# 8. PROCESS INCOMING MQTT MESSAGES
# ==================================================

def on_message(client, userdata, message):

    try:

        # Decode incoming MQTT JSON message
        sensor_data = json.loads(
            message.payload.decode("utf-8")
        )

        if "machine_id" not in sensor_data:
            raise ValueError(
                "Missing machine_id"
            )

        # Run AI prediction
        result = process_sensor_data(
            sensor_data
        )

        machine_id = result["machine_id"]

        # Machine-specific MQTT topics
        health_topic = (
            f"factory/machine/{machine_id}/health"
        )

        alert_topic = (
            f"factory/machine/{machine_id}/alerts"
        )

        maintenance_topic = (
            f"factory/machine/{machine_id}/maintenance"
        )

        # Publish health result
        client.publish(
            health_topic,
            json.dumps(result),
            qos=1
        )

        # Prepare maintenance information
        maintenance_result = {

            "machine_id": machine_id,

            "timestamp": result["timestamp"],

            "priority": result["maintenance_priority"],

            "recommendation": result["recommendation"],

            "health_category": result["health_category"]

        }

        client.publish(
            maintenance_topic,
            json.dumps(maintenance_result),
            qos=1
        )

        # Generate alert for non-routine conditions
        if result["maintenance_priority"] != "Routine":

            alert_result = {

                "machine_id": machine_id,

                "timestamp": result["timestamp"],

                "priority": result["maintenance_priority"],

                "health_score": result["health_score"],

                "failure_risk_percent": (
                    result["failure_risk_percent"]
                ),

                "anomaly_severity": (
                    result["anomaly_severity"]
                ),

                "message": result["recommendation"]

            }

            client.publish(
                alert_topic,
                json.dumps(alert_result),
                qos=1
            )

        # Display results
        print("\n" + "=" * 60)

        print(
            f"MACHINE: {machine_id}"
        )

        print(
            f"HEALTH SCORE: "
            f"{result['health_score']}/100"
        )

        print(
            f"HEALTH STATUS: "
            f"{result['health_category']}"
        )

        print(
            f"FAILURE RISK: "
            f"{result['failure_risk_percent']}%"
        )

        print(
            f"ANOMALY SEVERITY: "
            f"{result['anomaly_severity']}%"
        )

        print(
            f"MAINTENANCE PRIORITY: "
            f"{result['maintenance_priority']}"
        )

        print(
            f"RECOMMENDATION: "
            f"{result['recommendation']}"
        )

        print("=" * 60)

    except Exception as error:

        print(
            f"Error processing MQTT message: {error}"
        )


# ==================================================
# 9. CREATE MQTT CLIENT
# ==================================================

client = mqtt.Client(
    callback_api_version=(
        mqtt.CallbackAPIVersion.VERSION2
    ),
    client_id="industrial_ai_inference_engine"
)

client.on_connect = on_connect
client.on_message = on_message


# ==================================================
# 10. START AI INFERENCE ENGINE
# ==================================================

print(
    f"\nConnecting to MQTT broker at {BROKER_HOST}..."
)

try:

    client.connect(
        BROKER_HOST,
        BROKER_PORT,
        keepalive=60
    )

    print(
        "AI inference engine is running."
    )

    print(
        "Waiting for machine sensor readings..."
    )

    print(
        "Press CTRL + C to stop.\n"
    )

    client.loop_forever()

except KeyboardInterrupt:

    print(
        "\nStopping AI inference engine..."
    )

finally:

    client.disconnect()

    print(
        "AI inference engine disconnected."
    )
