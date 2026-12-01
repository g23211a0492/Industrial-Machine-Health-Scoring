# Industrial Machine Health Scoring

An AI-based industrial machine health monitoring and predictive maintenance system using Machine Learning, MQTT and Streamlit.

## Project Overview

This project monitors industrial machine operating conditions, predicts potential failures and identifies abnormal operating patterns using machine learning algorithms.

It provides a real-time dashboard displaying machine telemetry, health scores, failure risk, anomaly detection results and maintenance recommendations.

**Note:** This is a software-based simulation project. It uses the AI4I 2020 Predictive Maintenance synthetic benchmark dataset and simulated sensor telemetry. No physical industrial sensors are connected.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- Logistic Regression
- Isolation Forest
- Streamlit
- MQTT
- Mosquitto Broker
- Paho-MQTT
- Matplotlib, Seaborn and Plotly
- Joblib


## System Architecture

```mermaid
flowchart TD
    A["Simulated Industrial Sensors"] --> B["MQTT Sensor Simulator"]
    B --> C["Mosquitto MQTT Broker"]
    C --> D["MQTT AI Subscriber"]
    D --> E["Random Forest - Failure Risk Prediction"]
    D --> F["Isolation Forest - Anomaly Detection"]
    E --> G["Machine Health Scoring"]
    F --> G
    G --> H["Maintenance Priority and Recommendations"]
    G --> I["MQTT Health and Alert Topics"]
    H --> I
    C --> J["Streamlit Dashboard"]
    I --> J
    J --> K["Machine Monitoring, Health Scores, Charts and Alerts"]
```

## Dashboard Screenshots

### 1. Machine Monitoring Overview

![Dashboard Overview](screenshots/01-dashboard-overview.png)

### 2. Sensor Monitoring

![Sensor Monitoring](screenshots/02-sensor-monitoring-top.png)

![Sensor Monitoring Details](screenshots/03-sensor-monitoring-details.png)

### 3. Equipment Health Scoring

![Equipment Health M001](screenshots/04-equipment-health-m001.png)

![Equipment Health M002](screenshots/05-equipment-health-m002.png)

![Equipment Health M003](screenshots/06-equipment-health-m003.png)

![Equipment Health M004](screenshots/07-equipment-health-m004.png)

![Equipment Health M005](screenshots/08-equipment-health-m005.png)

### 4. Health Score History

![Health Score History](screenshots/09-health-score-history.png)

### 5. Alerts and Maintenance

![Alerts and Maintenance](screenshots/10-alerts-maintenance.png)

![Maintenance Alerts](screenshots/11-alerts-maintenance-more.png)

### 6. Analytics and Reports

![Analytics and Reports](screenshots/12-analytics-reports.png)



## Machine Learning Models

- Random Forest – Machine failure prediction.
- Logistic Regression – Comparative classification model.
- Isolation Forest – Unsupervised anomaly detection.

### Random Forest Evaluation

Optimized classification threshold: 0.33

| Metric | Result |
|---|---:|
| Accuracy | 98.2% |
| Precision | 79.63% |
| Recall | 63.24% |
| F1-score | 70.49% |
| ROC-AUC | 96.61% |
| Average Precision | 78.02% |

These results are from the held-out test set of the AI4I 2020 dataset.

## Health Scoring

The project combines:
- 70% failure-risk contribution
- 30% anomaly-severity contribution

The resulting project-defined score categorizes machines as Healthy, Good, Warning, Poor or Critical.

This is an experimental project metric, not a certified industrial safety indicator.

## Project Structure

```text
Industrial-Machine-Health-Scoring/
├── dashboard/
│   └── app.py
├── datasets/
│   └── ai4i2020.csv
├── models/
│   ├── isolation_forest.pkl
│   ├── logistic_regression.pkl
│   ├── optimized_random_forest.pkl
│   ├── random_forest.pkl
│   └── preprocessor.pkl
├── notebooks/
├── results/
├── src/
│   ├── anomaly_detection.py
│   ├── data_analysis.py
│   ├── health_score.py
│   ├── maintenance_recommendation.py
│   ├── mqtt_ai_subscriber.py
│   ├── mqtt_sensor_simulator.py
│   ├── optimize_model.py
│   ├── preprocess_data.py
│   └── train_model.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/g23211a0492/Industrial-Machine-Health-Scoring.git
cd Industrial-Machine-Health-Scoring
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Mosquitto

Install the Mosquitto MQTT broker and ensure that it is running on localhost port 1883.

## Running the Project

Open three separate terminals from the project directory.

**Terminal 1 – Sensor Simulator**

```bash
python src/mqtt_sensor_simulator.py
```

**Terminal 2 – AI Subscriber**

```bash
python src/mqtt_ai_subscriber.py
```

**Terminal 3 – Streamlit Dashboard**

```bash
python -m streamlit run dashboard/app.py
```

Open:

http://localhost:8501

## Dataset

This project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

Dataset source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Future Enhancements

- Integration with physical industrial sensors.
- Cloud-based machine monitoring.
- Advanced predictive maintenance models.
- Improved anomaly detection.
- Historical health trend analysis.

## Author

GitHub: https://github.com/g23211a0492