# KTAEO — Kinetic Threat & Asset Evacuation Optimizer
### FAR AWAY 2026 Hackathon | Logistics & Transit + Agentic & Autonomous Systems

---

## 🎯 What It Does

KTAEO is an AI-powered tactical routing system that finds the **lowest-risk path** for moving high-value assets (personnel, supplies, equipment) through conflict zones. It doesn't just find the fastest route — it calculates the path with the **lowest probability of detection and interception**.

### The Core Problem
Standard route optimizers minimize distance or time. In conflict zones, the fastest route = the most exposed route. Moving through an open road at full speed is suicidal if enemy surveillance is active. KTAEO solves this by treating **risk as the primary cost function**, not distance.

---

## 🧠 Technical Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   KTAEO System                          │
│                                                         │
│  ┌──────────────┐    ┌──────────────────────────────┐  │
│  │ Tactical Grid│    │  GNN Safety Scorer           │  │
│  │ Engine       │───▶│  (MLP + Neighborhood Agg.)   │  │
│  │              │    │  - 2-hop message passing     │  │
│  │  15×15 graph │    │  - 13 node features          │  │
│  │  225 nodes   │    │  - Trained on 8000 samples   │  │
│  └──────┬───────┘    └────────────┬─────────────────┘  │
│         │                         │                     │
│         ▼                         ▼                     │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Dijkstra Pathfinder (risk-weighted graph)       │  │
│  │  + Dynamic recalculation on strike events        │  │
│  └──────────────────────────────────────────────────┘  │
│         │                                               │
│         ▼                                               │
│  ┌──────────────────────────────────────────────────┐  │
│  │  FastAPI Backend + WebSocket live updates        │  │
│  └──────────────────────────────────────────────────┘  │
│         │                                               │
│         ▼                                               │
│  ┌──────────────────────────────────────────────────┐  │
│  │  React-like HTML5 Dashboard                      │  │
│  │  - Live canvas grid (15×15)                      │  │
│  │  - Risk heatmap overlay                          │  │
│  │  - Animated path visualization                   │  │
│  │  - Strike simulator                              │  │
│  │  - AI reasoning panel                            │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### The GNN Explained
Our GNN-inspired model uses **neighborhood aggregation** (like GraphSAGE):
1. For each node, collect features from all 8 neighbors
2. Aggregate using mean + max pooling
3. Concatenate with node's own features (13 total)
4. Pass through MLP(128→64→32) to predict safety score

This captures the idea that **a node's danger isn't just its own — it's also influenced by what surrounds it**. A safe node next to 5 strike zones is more dangerous than it appears.

### Features Ingested
- Terrain type (one-hot encoded)
- Elevation
- Base risk score  
- Strike count & recency
- Blocked status
- Weather visibility modifier
- Neighbor aggregations (mean risk, max risk, avg terrain, avg strikes)
- 2-hop neighborhood risk

---

## 🚀 Setup & Run

### Option 1: Full Stack (Backend + Frontend)

```bash
# 1. Install dependencies
cd backend
pip install -r requirements.txt

# 2. Start backend
python main.py
# Server starts at http://localhost:8000

# 3. Open frontend
# Open frontend/index.html in your browser
# OR serve it:
cd frontend && python -m http.server 3000
# Visit http://localhost:3000
```

### Option 2: Frontend-Only Demo
Just open `frontend/index.html` in a browser. It runs in **demo mode** with a local JavaScript simulation — no Python needed. Perfect for quick demos.

---

## 📁 Project Structure

```
threat-evac-optimizer/
├── backend/
│   ├── main.py          # FastAPI server, REST + WebSocket
│   ├── grid_engine.py   # 15×15 tactical grid, terrain, strikes, Dijkstra
│   ├── gnn_scorer.py    # GNN-inspired safety scorer (sklearn MLP)
│   └── requirements.txt
├── frontend/
│   └── index.html       # Full dashboard (self-contained)
└── README.md
```

---

## 🖥️ Dashboard Guide

| Feature | How to Use |
|---|---|
| **Set Path** | Click "Set Waypoints" mode → click grid for Source (green S) → click for Target (blue T) |
| **Trigger Strike** | Click "Strike Sim" mode → click any grid cell OR use "Trigger Random Strike" |
| **Change Weather** | Click weather buttons — risk scores update instantly |
| **Heatmap** | Red = dangerous, green = safe. Toggle with button |
| **Route Intelligence** | AI explains why each path was chosen |

---

## 🔑 Key Demo Points for Judges

1. **Click on a node near a past strike** — watch the risk score (hover tooltip shows GNN %)
2. **Set a Source and Target** — path avoids red zones automatically
3. **Trigger a Strike on the path** — path INSTANTLY recalculates around the new threat
4. **Switch weather to Night/Storm** — risk scores drop (cover aids concealment)
5. **Read the AI reasoning panel** — explains every routing decision in plain English

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/state` | Full grid state with GNN scores |
| POST | `/api/path` | Find safest path between two points |
| POST | `/api/strike` | Simulate a kinetic strike |
| POST | `/api/weather` | Change weather conditions |
| POST | `/api/auto-strike` | Random strike for demo |
| POST | `/api/reset` | Reset to fresh grid |
| WS | `/ws` | Live updates (strike events, path changes) |

---

## 🏆 Why This Wins (Judging Criteria)

| Criterion | Our Edge |
|---|---|
| **Innovation** | GNN message-passing for route safety is novel — no existing open-source tool does this |
| **Technical Depth** | Real graph algorithm + neural network + real-time WebSocket updates |
| **Real-World Impact** | Directly applicable to humanitarian logistics, defense, disaster relief |
| **Scalability** | Grid size is configurable; model retrains in seconds on larger data |
| **Design & UX** | Professional tactical dashboard, live animation, explainable AI |
| **Execution** | Fully working demo, no PowerPoint-only submission |

---

## 👥 Team Roles
- **Member 1**: GNN model + risk scoring (`gnn_scorer.py`)
- **Member 2**: Grid engine + pathfinding (`grid_engine.py`)  
- **Member 3**: FastAPI backend + WebSocket (`main.py`)
- **Member 4**: Frontend dashboard (`index.html`)

---

## 🔮 Future Scope
- Real satellite imagery integration via GDAL
- Multi-asset convoy routing (vehicle fleet pathfinding)
- Temporal prediction: "where will the next strike be?"
- 3D terrain visualization with Three.js
- Mobile app for field deployment
