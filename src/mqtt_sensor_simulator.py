
import json
import time
from datetime import datetime, timezone

import pandas as pd
import paho.mqtt.client as mqtt


# ============================================================
# INDUSTRIAL MACHINE HEALTH SCORING
# MQTT SENSOR SIMULATOR - FIVE MACHINES
# ============================================================

BROKER_HOST = "localhost"
BROKER_PORT = 1883

PUBLISH_INTERVAL = 10

MACHINE_IDS = [
    "M001",
    "M002",
    "M0003",
    "M004",
    "M005",
]

DATASET_PATH = "datasets/ai4i2020.csv"

TOPIC_TEMPLATE = "factory/machine/{}/telemetry"


def load_dataset():
    """Load the AI4I 2020 dataset."""

    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Dataset not found. Check that ai4i2020.csv "
            "is inside the datasets folder."
        )

    required_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    return df


def make_mqtt_client():
    """Create an MQTT client compatible with Paho MQTT 2.x."""

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="industrial_machine_sensor_simulator",
    )

    client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
    client.loop_start()

    return client


def create_machine_positions(df):
    """
    Give every simulated machine its own dataset row sequence.
    Each machine uses a different starting position.
    """

    positions = {}

    for index, machine_id in enumerate(MACHINE_IDS):
        positions[machine_id] = index

    return positions


def create_telemetry(row, machine_id):
    """Convert one dataset row into the MQTT telemetry format."""

    return {
        "machine_id": machine_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine_type": str(row["Type"]),
        "air_temperature": round(
            float(row["Air temperature [K]"]), 2
        ),
        "process_temperature": round(
            float(row["Process temperature [K]"]), 2
        ),
        "rotational_speed": int(
            row["Rotational speed [rpm]"]
        ),
        "torque": round(float(row["Torque [Nm]"]), 2),
        "tool_wear": int(row["Tool wear [min]"]),
    }


def main():

    print("=" * 60)
    print("INDUSTRIAL MACHINE HEALTH SCORING")
    print("FIVE-MACHINE MQTT SENSOR SIMULATOR")
    print("=" * 60)

    df = load_dataset()

    print(f"Dataset loaded: {len(df)} records")
    print("Machines:", ", ".join(MACHINE_IDS))
    print(f"Publishing interval: {PUBLISH_INTERVAL} seconds")

    client = make_mqtt_client()

    positions = create_machine_positions(df)

    print("\nMQTT connected.")
    print("Publishing sensor readings...\n")

    try:
        while True:

            for machine_id in MACHINE_IDS:

                position = positions[machine_id] % len(df)
                row = df.iloc[position]

                telemetry = create_telemetry(
                    row,
                    machine_id
                )

                topic = TOPIC_TEMPLATE.format(machine_id)

                payload = json.dumps(telemetry)

                result = client.publish(
                    topic,
                    payload,
                    qos=1
                )

                result.wait_for_publish()

                print(
                    f'{machine_id} | '
                    f'Air: {telemetry["air_temperature"]} K | '
                    f'Process: {telemetry["process_temperature"]} K | '
                    f'RPM: {telemetry["rotational_speed"]} | '
                    f'Torque: {telemetry["torque"]} Nm | '
                    f'Tool wear: {telemetry["tool_wear"]} min'
                )

                # Move to another dataset record next time.
                positions[machine_id] += len(MACHINE_IDS)

            print(
                f"\nNext readings in {PUBLISH_INTERVAL} seconds...\n"
            )

            time.sleep(PUBLISH_INTERVAL)

    except KeyboardInterrupt:
        print("\nSensor simulator stopped.")

    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
