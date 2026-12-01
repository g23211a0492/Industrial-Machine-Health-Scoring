
import hashlib
import json
import threading
from collections import deque

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import paho.mqtt.client as mqtt


# ============================================================
# INDUSTRIAL MACHINE HEALTH SCORING
# ============================================================

BROKER, PORT = "localhost", 1883

MACHINE_ORDER = ["M001", "M002", "M0003", "M004", "M005"]

TOPICS = [
    (f"factory/machine/+/{k}", 1)
    for k in ("telemetry", "health", "alerts", "maintenance")
]

SENSORS = {
    "air_temperature": ("Air temperature", "K", "#8FB8FF"),
    "process_temperature": ("Process temperature", "K", "#5FD0C0"),
    "rotational_speed": ("Rotational speed", "RPM", "#C3A6FF"),
    "torque": ("Torque", "Nm", "#E9B949"),
    "tool_wear": ("Tool wear", "min", "#E8833A"),
}

REFERENCE = {
    "air_temperature": (297.10, 303.50),
    "process_temperature": (307.80, 312.50),
    "rotational_speed": (1339, 1864),
    "torque": (23.60, 55.00),
    "tool_wear": (10, 204),
}

OK, WATCH, HIGH, CRIT, MUTED, BLUE = (
    "#6FCF97",
    "#E9B949",
    "#E8833A",
    "#E5484D",
    "#868B94",
    "#8FB8FF",
)

PRI = {
    "Urgent": CRIT,
    "High": HIGH,
    "Medium": WATCH,
    "Routine": BLUE,
}

PAGES = ["Overview", "Sensors", "Health", "Alerts", "Analytics"]

WINDOWS = {
    "30 s": 30,
    "5 min": 300,
    "1 h": 3600,
    "Session": None,
}

TIMEZONE = "Asia/Kolkata"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Industrial Machine Health Scoring",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# ORIGINAL DASHBOARD DESIGN
# ============================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root{
--bg:#0F1114;
--pn:#15181C;
--ln:#262A30;
--tx:#E8E6E1;
--mu:#868B94
}

.stApp{
background:var(--bg);
color:var(--tx);
font-family:'IBM Plex Sans',sans-serif
}

#MainMenu,footer,[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebar"]{
display:none
}

.block-container{
max-width:1400px;
padding:26px 40px 60px
}

h1,h2,h3,p,label,span{
font-family:'IBM Plex Sans',sans-serif
}

.brand{
display:flex;
align-items:baseline;
gap:12px;
padding-bottom:4px
}

.brand b{
font-size:20px;
letter-spacing:.14em;
font-weight:600
}

.brand span{
color:var(--mu);
font-size:12px;
letter-spacing:.08em
}

.eyebrow{
font:500 11px 'IBM Plex Mono',monospace;
letter-spacing:.14em;
color:var(--mu);
text-transform:uppercase
}

.sec{
display:flex;
align-items:baseline;
gap:14px;
margin:34px 0 14px;
padding-top:14px;
border-top:1px solid var(--ln)
}

.sec em{
font:400 12px 'IBM Plex Mono',monospace;
color:var(--mu);
font-style:normal
}

.sec h2{
font-size:21px;
font-weight:500;
margin:0;
padding:0
}

.sec p{
margin:0 0 0 auto;
color:var(--mu);
font-size:12px
}

.strip{
display:grid;
grid-template-columns:repeat(4,1fr);
border-top:1px solid var(--ln);
border-bottom:1px solid var(--ln)
}

.strip>div{
padding:18px 22px;
border-left:1px solid var(--ln)
}

.strip>div:first-child{
border-left:0;
padding-left:0
}

.strip span{
display:block;
font:500 10px 'IBM Plex Mono',monospace;
letter-spacing:.14em;
color:var(--mu);
text-transform:uppercase
}

.strip b{
display:block;
font:500 34px 'IBM Plex Mono',monospace;
margin:6px 0 2px;
letter-spacing:-.02em
}

.strip i{
font-style:normal;
color:var(--mu);
font-size:12px
}

.ring{
position:relative;
margin:6px 0
}

.ring svg{
transform:rotate(-90deg)
}

.ring .t{
fill:none;
stroke:#23272D;
stroke-width:5
}

.ring .v{
fill:none;
stroke-width:5;
stroke-linecap:round
}

.ring .m{
position:absolute;
inset:0;
display:grid;
place-content:center;
text-align:center
}

.ring .m b{
font:400 50px 'IBM Plex Mono',monospace;
letter-spacing:-.04em;
line-height:1
}

.ring .m span{
font-size:11px;
letter-spacing:.14em;
color:var(--mu);
text-transform:uppercase;
margin-top:6px
}

.fl{
display:grid;
grid-template-columns:110px 90px 1fr 52px;
gap:14px;
align-items:center;
padding:14px 0;
border-bottom:1px solid var(--ln)
}

.fl b{
font:500 14px 'IBM Plex Mono',monospace
}

.fl .tg{
font-size:12px
}

.fl em{
font:500 15px 'IBM Plex Mono',monospace;
font-style:normal;
text-align:right
}

.bar{
height:4px;
background:#23272D;
border-radius:4px;
overflow:hidden
}

.bar i{
display:block;
height:100%
}

.rd{
display:grid;
grid-template-columns:repeat(5,1fr);
gap:0;
border:1px solid var(--ln);
border-radius:4px
}

.rd div{
padding:12px 16px;
border-left:1px solid var(--ln)
}

.rd div:first-child{
border-left:0
}

.rd span{
font-size:11px;
color:var(--mu)
}

.rd b{
display:block;
font:500 20px 'IBM Plex Mono',monospace;
margin-top:2px
}

.sh{
display:flex;
justify-content:space-between;
align-items:flex-end;
margin-top:10px
}

.sh b{
font:400 34px 'IBM Plex Mono',monospace;
letter-spacing:-.03em
}

.sh b small{
font-size:13px;
color:var(--mu);
margin-left:6px
}

.mm{
display:flex;
gap:18px;
font:400 11px 'IBM Plex Mono',monospace;
color:var(--mu);
margin:-4px 0 6px
}

.tk{
display:grid;
grid-template-columns:170px 1fr 130px;
gap:16px;
align-items:center;
padding:11px 0;
border-bottom:1px solid var(--ln);
font-size:13px
}

.rail{
position:relative;
height:6px;
background:#1C2025;
border-radius:3px
}

.rail u{
position:absolute;
top:0;
bottom:0;
background:#2C3A33;
border-radius:3px
}

.rail s{
position:absolute;
top:-4px;
width:3px;
height:14px;
border-radius:2px;
transform:translateX(-50%)
}

.tk .rv{
text-align:right;
font:500 13px 'IBM Plex Mono',monospace
}

.al{
border-left:3px solid;
padding:10px 16px;
margin:10px 0 4px;
background:var(--pn);
border-radius:0 4px 4px 0
}

.al.done{
opacity:.4
}

.al b{
font:500 13px 'IBM Plex Mono',monospace
}

.al .pr{
font-size:11px;
letter-spacing:.1em;
text-transform:uppercase;
margin-left:10px
}

.al p{
margin:4px 0 2px;
font-size:14px
}

.al small{
color:var(--mu);
font-size:12px
}

.note{
color:var(--mu);
font-size:12px;
margin-top:8px
}

.stButton>button,.stDownloadButton>button{
background:transparent;
color:var(--tx);
border:1px solid #343A42;
border-radius:4px;
font-size:12px;
padding:4px 14px
}

.stButton>button:hover,.stDownloadButton>button:hover{
border-color:var(--tx);
color:var(--tx);
background:#1B1F24
}

[data-testid="stPlotlyChart"]{
margin-top:-4px
}

@media(max-width:900px){
.block-container{padding:18px}
.strip{grid-template-columns:1fr 1fr}
.rd{grid-template-columns:1fr 1fr}
.tk{grid-template-columns:1fr}
.fl{grid-template-columns:80px 70px 1fr 44px}
}
"""

st.markdown(
    "<style>" + CSS + "</style>",
    unsafe_allow_html=True
)


def H(s):
    st.markdown(
        " ".join(line.strip() for line in s.splitlines()),
        unsafe_allow_html=True
    )


# ============================================================
# MQTT DATA STORE
# ============================================================

class Store:

    def __init__(self):
        self.lock = threading.Lock()

        self.connected = False
        self.error = None
        self.count = 0

        self.telemetry = {}
        self.health = {}

        self.tel_hist = deque(maxlen=5000)
        self.health_hist = deque(maxlen=5000)

        self.alerts = deque(maxlen=1000)
        self.maintenance = deque(maxlen=1000)

    def on_connect(self, client, userdata, flags, rc, properties=None):

        self.connected = not rc.is_failure

        if self.connected:
            client.subscribe(TOPICS)

    def on_disconnect(self, client, userdata, flags, rc, properties=None):
        self.connected = False

    def on_message(self, client, userdata, msg):

        try:
            p = json.loads(msg.payload.decode())
            mid = str(p.get("machine_id", "Unknown"))

            with self.lock:

                self.count += 1

                if msg.topic.endswith("/telemetry"):
                    self.telemetry[mid] = p
                    self.tel_hist.append(p)

                elif msg.topic.endswith("/health"):
                    self.health[mid] = p
                    self.health_hist.append(p)

                elif msg.topic.endswith("/alerts"):
                    self.alerts.appendleft(p)

                elif msg.topic.endswith("/maintenance"):
                    self.maintenance.appendleft(p)

        except Exception as e:
            self.error = str(e)


@st.cache_resource
def connect():

    store = Store()

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="industrial_machine_health_ui"
    )

    client.on_connect = store.on_connect
    client.on_disconnect = store.on_disconnect
    client.on_message = store.on_message

    try:
        client.connect_async(BROKER, PORT, keepalive=60)
        client.loop_start()

    except Exception as e:
        store.error = str(e)

    return store


STORE = connect()


def snapshot():

    with STORE.lock:

        return dict(
            connected=STORE.connected,
            count=STORE.count,
            error=STORE.error,
            telemetry=dict(STORE.telemetry),
            health=dict(STORE.health),
            tel_hist=list(STORE.tel_hist),
            health_hist=list(STORE.health_hist),
            alerts=list(STORE.alerts),
            maintenance=list(STORE.maintenance)
        )


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def getv(d, *keys, default=None):

    for k in keys:
        if d.get(k) is not None:
            return d[k]

    return default


def num(x):

    try:
        return float(x)

    except (TypeError, ValueError):
        return None


def health_of(h):

    risk = num(
        getv(
            h,
            "failure_risk_percent",
            "failure_risk",
            "failure_probability"
        )
    )

    if risk is not None and 0 <= risk <= 1:
        risk *= 100

    return dict(
        score=num(h.get("health_score")),
        risk=risk,
        anomaly=num(h.get("anomaly_severity")),
        status=str(
            getv(
                h,
                "health_status",
                "health_category",
                "status",
                default="Waiting"
            )
        ),
        priority=str(
            getv(
                h,
                "maintenance_priority",
                "priority",
                default="Waiting"
            )
        ),
        rec=str(
            getv(
                h,
                "recommendation",
                "maintenance_recommendation",
                default="No recommendation received yet."
            )
        )
    )


def tone(score):

    if score is None:
        return MUTED

    return (
        OK if score >= 80
        else WATCH if score >= 60
        else HIGH if score >= 40
        else CRIT
    )


def status_color(s):

    s = s.lower()

    if s in ("healthy", "good", "normal", "routine"):
        return OK

    if s in ("warning", "watch", "medium"):
        return WATCH

    if s == "high":
        return HIGH

    if s in ("poor", "critical", "urgent", "failure"):
        return CRIT

    return MUTED


def fmt(x, d=1, unit=""):
    return "—" if x is None else f"{x:.{d}f}{unit}"


# ============================================================
# TIMESTAMP CONVERSION - UTC TO INDIAN STANDARD TIME
# ============================================================

def frame(records, machine=None, window=None):

    df = pd.DataFrame(records)

    if df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()

    if machine:
        df = df[df["machine_id"].astype(str) == machine]

    # Parse incoming MQTT timestamps as UTC.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    df = df.dropna(subset=["timestamp"])

    # Convert UTC timestamps to Indian Standard Time.
    df["timestamp"] = df["timestamp"].dt.tz_convert(TIMEZONE)

    df = df.sort_values("timestamp")

    # Apply selected time window using the current IST time.
    if window:

        current_time = pd.Timestamp.now(tz=TIMEZONE)

        df = df[
            df["timestamp"] >=
            current_time - pd.Timedelta(seconds=window)
        ]

    return df


def section(no, title, hint=""):

    H(
        f'<div class="sec"><em>{no}</em>'
        f'<h2>{title}</h2><p>{hint}</p></div>'
    )


def strip(items):

    H(
        '<div class="strip">' +
        "".join(
            f'<div><span>{k}</span>'
            f'<b style="color:{c}">{v}</b>'
            f'<i>{s}</i></div>'
            for k, v, s, c in items
        ) +
        "</div>"
    )


def ring(score, label="health", size=190):

    r = 54
    c = 2 * 3.14159 * r
    col = tone(score)

    H(
        f'<div class="ring" style="width:{size}px;height:{size}px">'
        f'<svg viewBox="0 0 140 140" width="{size}" height="{size}">'
        f'<circle class="t" cx="70" cy="70" r="{r}"/>'
        f'<circle class="v" cx="70" cy="70" r="{r}" stroke="{col}" '
        f'stroke-dasharray="{c:.1f}" '
        f'stroke-dashoffset="{c * (1 - max(0, min(100, score)) / 100):.1f}"/>'
        f'</svg>'
        f'<div class="m"><b>{score:.0f}</b>'
        f'<span>{label}</span></div></div>'
    )


def style_fig(fig, h):

    fig.update_layout(
        height=h,
        margin=dict(l=0, r=0, t=6, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        hovermode="x unified",
        font=dict(
            family="IBM Plex Mono",
            color="#868B94",
            size=10
        ),
        hoverlabel=dict(
            bgcolor="#1B1F24",
            bordercolor="#343A42",
            font=dict(color="#E8E6E1")
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#262A30",
        tickformat="%H:%M:%S",
        hoverformat="%Y-%m-%d %H:%M:%S"
    )

    fig.update_yaxes(
        gridcolor="#1E2227",
        zeroline=False
    )

    return fig


def sensor_line(df, field, n, key, h=220):

    name, unit, color = SENSORS[field]
    v = df.tail(n)

    lo, hi = REFERENCE[field]

    fig = go.Figure()

    fig.add_hrect(
        y0=lo,
        y1=hi,
        fillcolor="rgba(111,207,151,.06)",
        line_width=0
    )

    fig.add_trace(
        go.Scatter(
            x=v["timestamp"],
            y=pd.to_numeric(v[field], errors="coerce"),
            mode="lines",
            line=dict(
                color=color,
                width=1.8,
                shape="spline",
                smoothing=.5
            ),
            name=name,
            hovertemplate=(
                "%{x|%d %b %Y %H:%M:%S IST}<br>"
                "%{y:.2f} " + unit + "<extra></extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=v["timestamp"].tail(1),
            y=pd.to_numeric(v[field], errors="coerce").tail(1),
            mode="markers",
            marker=dict(
                color=color,
                size=8,
                line=dict(color="#0F1114", width=2)
            ),
            hoverinfo="skip"
        )
    )

    st.plotly_chart(
        style_fig(fig, h),
        use_container_width=True,
        config={"displayModeBar": False},
        key=key
    )


# ============================================================
# OVERVIEW PAGE
# ============================================================

def page_overview(D, ids, sel, window):

    hs = {
        m: health_of(D["health"].get(m, {}))
        for m in D["health"]
    }

    scores = [
        hs[m]["score"]
        for m in ids
        if m in hs and hs[m]["score"] is not None
    ]

    risks = [
        hs[m]["risk"]
        for m in ids
        if m in hs and hs[m]["risk"] is not None
    ]

    open_alerts = [
        a for a in D["alerts"]
        if akey(a) not in st.session_state.acked
    ]

    avg = sum(scores) / len(scores) if scores else None
    peak = max(risks) if risks else None

    strip([
        (
            "Fleet health",
            fmt(avg),
            "average of selected machines",
            tone(avg)
        ),
        (
            "Peak failure risk",
            fmt(peak, 1, "%"),
            "highest in selection",
            CRIT if (peak or 0) > 50
            else WATCH if (peak or 0) > 25
            else OK
        ),
        (
            "Open alerts",
            str(len(open_alerts)),
            "not yet acknowledged",
            CRIT if open_alerts else OK
        ),
        (
            "Broker link",
            "Online" if D["connected"] else "Offline",
            f'{D["count"]:,} messages received',
            OK if D["connected"] else WATCH
        )
    ])

    if not ids:
        st.info("No machine data yet. Start your MQTT sensor simulator.")
        return

    section("01", "Live overview", "click Focus to isolate one machine")

    left, right = st.columns([1, 1.7], gap="large")

    with left:

        H(
            f'<div class="eyebrow">'
            f'{sel if sel != "All" else "Fleet average"}'
            f'</div>'
        )

        if avg is not None:

            ring(avg)

            worst = min(
                ids,
                key=lambda m:
                hs[m]["score"]
                if m in hs and hs[m]["score"] is not None
                else 999
            )

            w = hs.get(worst)

            if w:
                H(
                    f'<div class="note">'
                    f'<span style="color:{status_color(w["status"])}">●</span> '
                    f'{worst} · {w["status"]} · priority {w["priority"]}'
                    f'<br>{w["rec"]}</div>'
                )

        else:
            st.info("Waiting for AI health results.")

    with right:

        H('<div class="eyebrow">Equipment</div>')

        all_machines = sorted(
            set(D["health"].keys()) |
            set(D["telemetry"].keys())
        )

        all_machines = [
            m for m in MACHINE_ORDER if m in all_machines
        ] + sorted(set(all_machines) - set(MACHINE_ORDER))

        for m in all_machines:

            s = hs.get(m, health_of({}))
            sc = s["score"]

            a, b = st.columns([8, 1])

            with a:

                H(
                    f'<div class="fl"><b>{m}</b>'
                    f'<span class="tg" style="color:{status_color(s["status"])}">'
                    f'{s["status"]}</span>'
                    f'<div class="bar"><i style="width:{sc or 0}%;'
                    f'background:{tone(sc)}"></i></div>'
                    f'<em>{fmt(sc)}</em></div>'
                )

            b.button(
                "Focus",
                key=f"focus_{m}",
                on_click=lambda m=m:
                st.session_state.update(machine=m)
            )

    if sel != "All":

        t = D["telemetry"].get(sel, {})

        if t:

            H(
                '<div class="eyebrow" '
                'style="margin:22px 0 8px">Latest readings</div>'
            )

            H(
                '<div class="rd">' +
                "".join(
                    f'<div><span>{SENSORS[k][0]}</span>'
                    f'<b>{fmt(num(t.get(k)), 1)} '
                    f'<small style="color:#868B94;font-size:11px">'
                    f'{SENSORS[k][1]}</small></b></div>'
                    for k in SENSORS
                ) +
                "</div>"
            )


# ============================================================
# SENSOR MONITORING PAGE
# ============================================================

def page_sensors(D, sel, window, n):

    section(
        "02",
        "Sensor monitoring",
        "shaded band = normal training range"
    )

    df = frame(
        D["tel_hist"],
        None if sel == "All" else sel,
        window
    )

    if df.empty:
        st.info("Waiting for sensor history.")
        return

    fields = list(SENSORS)

    for i in range(0, len(fields), 2):

        cols = st.columns(2, gap="large")

        for col, f in zip(cols, fields[i:i + 2]):

            name, unit, color = SENSORS[f]

            v = pd.to_numeric(
                df[f],
                errors="coerce"
            ).dropna()

            if v.empty:
                continue

            with col:

                H(
                    f'<div class="sh"><span class="eyebrow">{name}</span>'
                    f'<b style="color:{color}">{v.iloc[-1]:.1f}'
                    f'<small>{unit}</small></b></div>'
                )

                H(
                    f'<div class="mm">'
                    f'<span>MIN {v.min():.1f}</span>'
                    f'<span>AVG {v.mean():.1f}</span>'
                    f'<span>MAX {v.max():.1f}</span>'
                    f'</div>'
                )

                sensor_line(df, f, n, f"sl_{f}")


# ============================================================
# HEALTH TREND CHART
# ============================================================

def health_trend(hh, key):

    fig = go.Figure()

    for m, g in hh.groupby(hh["machine_id"].astype(str)):

        fig.add_trace(
            go.Scatter(
                x=g["timestamp"],
                y=pd.to_numeric(
                    g["health_score"],
                    errors="coerce"
                ),
                name=m,
                mode="lines",
                line=dict(
                    width=1.8,
                    shape="spline",
                    smoothing=.4
                ),
                hovertemplate=(
                    "%{x|%d %b %Y %H:%M:%S IST}<br>"
                    "Health: %{y:.1f}/100<extra></extra>"
                )
            )
        )

    style_fig(fig, 260)

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            y=1.15,
            x=0
        )
    )

    fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key=key
    )


# ============================================================
# EQUIPMENT HEALTH PAGE
# ============================================================

def page_health(D, ids, sel):

    section(
        "03",
        "Equipment health",
        "random forest risk + isolation forest anomaly"
    )

    if not ids:
        st.info("No equipment data received.")
        return

    for mid in ids:

        s = health_of(D["health"].get(mid, {}))
        t = D["telemetry"].get(mid, {})

        H(
            f'<div class="eyebrow" '
            f'style="margin-top:18px">{mid}</div>'
        )

        a, b = st.columns([1, 1.8], gap="large")

        with a:

            if s["score"] is not None:
                ring(s["score"], s["status"])
            else:
                st.info("Waiting for health score.")

        with b:

            strip([
                (
                    "Failure probability",
                    fmt(s["risk"], 2, "%"),
                    "model output",
                    CRIT if (s["risk"] or 0) > 50 else OK
                ),
                (
                    "Anomaly severity",
                    fmt(s["anomaly"], 2, "%"),
                    "isolation forest",
                    WATCH if (s["anomaly"] or 0) > 30 else OK
                ),
                (
                    "Priority",
                    s["priority"],
                    "maintenance",
                    status_color(s["priority"])
                ),
                (
                    "Remaining life",
                    "n/a",
                    "not estimated",
                    MUTED
                )
            ])

            rows = ""

            for f, (name, unit, _) in SENSORS.items():

                v = num(t.get(f))

                if v is None:
                    continue

                lo, hi = REFERENCE[f]

                span = hi - lo
                mn, mx = lo - span * .5, hi + span * .5

                pos = max(
                    0,
                    min(1, (v - mn) / (mx - mn))
                ) * 100

                ok = lo <= v <= hi

                rows += (
                    f'<div class="tk"><span>{name}</span>'
                    f'<div class="rail"><u '
                    f'style="left:{(lo - mn) / (mx - mn) * 100:.1f}%;'
                    f'width:{span / (mx - mn) * 100:.1f}%"></u>'
                    f'<s style="left:{pos:.1f}%;'
                    f'background:{OK if ok else CRIT}"></s></div>'
                    f'<span class="rv">{v:.1f} {unit}</span></div>'
                )

            if rows:
                H(rows)

                H(
                    '<div class="note">Green band is the normal training '
                    'range, not a certified safety limit.</div>'
                )

        with st.expander(f"Why this score · {mid}"):

            st.write(s["rec"])

            st.caption(
                "Experimental project index - not a certified safety rating."
            )

    hh = frame(
        D["health_hist"],
        None if sel == "All" else sel
    )

    if not hh.empty and "health_score" in hh:

        H(
            '<div class="eyebrow" '
            'style="margin:26px 0 4px">Health score history</div>'
        )

        health_trend(hh, "ht")


# ============================================================
# ALERTS AND MAINTENANCE
# ============================================================

def akey(a):

    raw = (
        f'{a.get("machine_id")}|'
        f'{a.get("timestamp")}|'
        f'{getv(a, "message", "recommendation", default="")}'
    )

    return hashlib.md5(raw.encode()).hexdigest()[:12]


def page_alerts(D, sel):

    section(
        "04",
        "Alerts & maintenance",
        "acknowledge to clear from the open count"
    )

    alerts = (
        D["alerts"]
        if sel == "All"
        else [
            a for a in D["alerts"]
            if str(a.get("machine_id")) == sel
        ]
    )

    pick = st.segmented_control(
        "Priority",
        ["All"] + list(PRI),
        default="All",
        key="pf",
        label_visibility="collapsed"
    ) or "All"

    shown = 0

    for a in alerts:

        p = str(
            getv(
                a,
                "priority",
                "maintenance_priority",
                default="Medium"
            )
        ).title()

        if pick != "All" and p != pick:
            continue

        k = akey(a)
        done = k in st.session_state.acked

        shown += 1

        H(
            f'<div class="al {"done" if done else ""}" '
            f'style="border-color:{PRI.get(p, MUTED)}">'
            f'<b>{a.get("machine_id", "Unknown")}</b>'
            f'<span class="pr" style="color:{PRI.get(p, MUTED)}">'
            f'{p}</span>'
            f'<p>{getv(a, "message", "recommendation", default="Maintenance alert received.")}</p>'
            f'<small>→ {getv(a, "recommended_action", "recommendation", default="Inspect machine condition.")}</small>'
            f'</div>'
        )

        if not done:

            st.button(
                "Acknowledge",
                key=f"ack_{k}",
                on_click=lambda k=k:
                st.session_state.acked.add(k)
            )

    if not shown:
        st.info("No alerts to show.")

    H(
        '<div class="eyebrow" '
        'style="margin:28px 0 8px">Maintenance messages</div>'
    )

    if D["maintenance"]:

        st.dataframe(
            pd.DataFrame(D["maintenance"]),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.caption("No separate maintenance messages received yet.")


# ============================================================
# ANALYTICS AND REPORTS
# ============================================================

def page_analytics(D, sel, window):

    section(
        "05",
        "Analytics & reports",
        "export what you see"
    )

    df = frame(
        D["tel_hist"],
        None if sel == "All" else sel,
        window
    )

    hh = frame(
        D["health_hist"],
        None if sel == "All" else sel
    )

    if df.empty:
        st.info("No data for the selected period.")
        return

    left, right = st.columns([1.6, 1], gap="large")

    with left:

        H('<div class="eyebrow">Health trend</div>')

        if not hh.empty and "health_score" in hh:
            health_trend(hh, "ht2")
        else:
            st.caption("Waiting for health results.")

    with right:

        H('<div class="eyebrow">Latest score by machine</div>')

        rows = [
            (m, health_of(h)["score"])
            for m, h in D["health"].items()
            if health_of(h)["score"] is not None
        ]

        if rows:

            rows.sort(key=lambda r: r[1])

            fig = go.Figure(
                go.Bar(
                    x=[r[1] for r in rows],
                    y=[r[0] for r in rows],
                    orientation="h",
                    marker_color=[
                        tone(r[1]) for r in rows
                    ],
                    text=[
                        f"{r[1]:.0f}" for r in rows
                    ],
                    textposition="outside"
                )
            )

            style_fig(fig, 260).update_xaxes(range=[0, 112])

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False},
                key="cmp"
            )

    H(
        '<div class="eyebrow" '
        'style="margin:18px 0 6px">Sensor statistics</div>'
    )

    cols = [
        f for f in SENSORS
        if f in df.columns
    ]

    st.dataframe(
        df[cols].apply(
            pd.to_numeric,
            errors="coerce"
        ).describe().T.round(2),
        use_container_width=True
    )

    c1, c2, _ = st.columns([1, 1, 3])

    c1.download_button(
        "Sensor report (CSV)",
        df.to_csv(index=False).encode(),
        "industrial_machine_sensors.csv",
        "text/csv"
    )

    if not hh.empty:

        c2.download_button(
            "Health report (CSV)",
            hh.to_csv(index=False).encode(),
            "industrial_machine_health.csv",
            "text/csv"
        )

    st.caption(
        "Downtime and MTBF are not estimated - "
        "the stream has no operating-time or failure-event data."
    )


# ============================================================
# MAIN APPLICATION
# ============================================================

st.session_state.setdefault("acked", set())
st.session_state.setdefault("machine", "All")
st.session_state.setdefault("page", "Overview")
st.session_state.setdefault("frozen", None)


def toggle_hold():

    st.session_state.frozen = (
        snapshot()
        if st.session_state.get("hold")
        else None
    )


@st.fragment(run_every=10)
def app():

    D = st.session_state.frozen or snapshot()

    # Machine discovery with fixed order.
    discovered = (
        set(D["telemetry"].keys()) |
        set(D["health"].keys())
    )

    machines = [
        m for m in MACHINE_ORDER
        if m in discovered
    ]

    machines += sorted(
        discovered - set(MACHINE_ORDER)
    )

    h1, h2 = st.columns(
        [1, 2.2],
        vertical_alignment="center"
    )

    with h1:

        H(
            '<div class="brand">'
            '<b>◈ INDUSTRIAL MACHINE HEALTH SCORING</b>'
            '<span>CONDITION MONITORING</span>'
            '</div>'
        )

    with h2:

        st.segmented_control(
            "Page",
            PAGES,
            key="page",
            label_visibility="collapsed"
        )

    r1, r2, r3, r4 = st.columns(
        [3, 1.6, 1, 1.2],
        vertical_alignment="center"
    )

    opts = ["All"] + machines

    if st.session_state.machine not in opts:
        st.session_state.machine = "All"

    r1.pills(
        "Machine",
        opts,
        key="machine",
        label_visibility="collapsed"
    )

    wlabel = r2.segmented_control(
        "Window",
        list(WINDOWS),
        default="5 min",
        key="win",
        label_visibility="collapsed"
    ) or "5 min"

    n = r3.select_slider(
        "Points",
        [20, 60, 100, 200, 500],
        value=100,
        label_visibility="collapsed"
    )

    r4.toggle(
        "Hold display",
        key="hold",
        on_change=toggle_hold
    )

    sel = st.session_state.machine or "All"

    ids = machines if sel == "All" else [sel]

    window = WINDOWS[wlabel]

    page = st.session_state.page or "Overview"

    if page == "Overview":
        page_overview(D, ids, sel, window)

    elif page == "Sensors":
        page_sensors(D, sel, window, n)

    elif page == "Health":
        page_health(D, ids, sel)

    elif page == "Alerts":
        page_alerts(D, sel)

    else:
        page_analytics(D, sel, window)

    if D["error"]:
        st.error(D["error"])


app()
