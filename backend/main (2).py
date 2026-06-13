"""
FastAPI Backend — Kinetic Threat & Asset Evacuation Optimizer
Serves the grid state, path-finding, strike simulation, and live WebSocket updates.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import asyncio
import json
import random
from datetime import datetime

from grid_engine import TacticalGrid
from gnn_scorer import GNNSafetyScorer

app = FastAPI(title="Kinetic Threat Evacuation Optimizer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
grid = TacticalGrid(seed=42)
scorer = GNNSafetyScorer()
active_connections: List[WebSocket] = []

# Train GNN on startup
print("Initializing GNN model...")
train_result = scorer.train()
print(f"GNN ready. {train_result}")


# ──── Request Models ────────────────────────────────────────────────────────

class PathRequest(BaseModel):
    source_x: int
    source_y: int
    target_x: int
    target_y: int

class StrikeRequest(BaseModel):
    x: int
    y: int
    intensity: float = 0.8

class WeatherRequest(BaseModel):
    condition: str

class ResetRequest(BaseModel):
    seed: Optional[int] = None


# ──── WebSocket Manager ──────────────────────────────────────────────────────

async def broadcast(event_type: str, data: dict):
    """Send update to all connected WebSocket clients."""
    message = json.dumps({"type": event_type, "data": data, "ts": datetime.now().isoformat()})
    dead = []
    for ws in active_connections:
        try:
            await ws.send_text(message)
        except:
            dead.append(ws)
    for ws in dead:
        active_connections.remove(ws)


# ──── REST Endpoints ─────────────────────────────────────────────────────────

@app.get("/api/state")
async def get_state():
    """Full grid state including all node data."""
    state = grid.get_full_state()
    gnn_scores = scorer.score_nodes(state)
    
    # Enrich nodes with GNN scores
    for node in state["nodes"]:
        node["gnn_risk"] = round(gnn_scores.get(node["id"], node["risk"]), 3)
    
    state["gnn_trained"] = scorer.is_trained
    return state


@app.post("/api/path")
async def find_path(req: PathRequest):
    """Find the safest path between two points."""
    source_id = req.source_y * grid.size + req.source_x
    target_id = req.target_y * grid.size + req.target_x

    if source_id not in grid.nodes or target_id not in grid.nodes:
        raise HTTPException(status_code=400, detail="Invalid coordinates")

    result = grid.find_safest_path(source_id, target_id)
    
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    # GNN analysis
    state = grid.get_full_state()
    gnn_scores = scorer.score_nodes(state)
    analysis = scorer.get_path_analysis(result["path"], gnn_scores, state)
    result["gnn_analysis"] = analysis

    await broadcast("path_updated", {
        "path": result["path"],
        "path_coords": result["path_coords"],
        "avg_risk": result["avg_risk"],
        "gnn_analysis": analysis,
    })

    return result


@app.post("/api/strike")
async def add_strike(req: StrikeRequest):
    """Simulate a kinetic strike and trigger path recalculation."""
    if not (0 <= req.x < grid.size and 0 <= req.y < grid.size):
        raise HTTPException(status_code=400, detail="Coordinates out of bounds")
    
    result = grid.add_strike(req.x, req.y, req.intensity)
    
    # Get updated path if one exists
    path_update = None
    if grid.source is not None and grid.target is not None:
        path_result = grid.find_safest_path(grid.source, grid.target)
        state = grid.get_full_state()
        gnn_scores = scorer.score_nodes(state)
        analysis = scorer.get_path_analysis(path_result.get("path", []), gnn_scores, state)
        path_update = {
            "path": path_result.get("path", []),
            "path_coords": path_result.get("path_coords", []),
            "avg_risk": path_result.get("avg_risk", 0),
            "gnn_analysis": analysis,
            "explanation": path_result.get("explanation", []),
        }

    await broadcast("strike_occurred", {
        "strike": result,
        "path_update": path_update,
    })

    return {**result, "path_update": path_update}


@app.post("/api/weather")
async def set_weather(req: WeatherRequest):
    """Change weather conditions and update risk scores."""
    result = grid.set_weather(req.condition)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    
    await broadcast("weather_changed", {"weather": req.condition})
    return result


@app.post("/api/reset")
async def reset_grid(req: ResetRequest):
    """Reset the grid to a new random state."""
    global grid
    seed = req.seed or random.randint(1, 9999)
    grid = TacticalGrid(seed=seed)
    
    await broadcast("grid_reset", {"seed": seed})
    return {"message": "Grid reset", "seed": seed}


@app.post("/api/auto-strike")
async def auto_strike():
    """Trigger a random strike for demo purposes."""
    x = random.randint(1, grid.size - 2)
    y = random.randint(1, grid.size - 2)
    intensity = random.uniform(0.5, 1.0)
    return await add_strike(StrikeRequest(x=x, y=y, intensity=intensity))


@app.get("/api/stats")
async def get_stats():
    """Mission statistics and model info."""
    state = grid.get_full_state()
    gnn_scores = scorer.score_nodes(state)
    all_risks = [v for v in gnn_scores.values()]
    
    high_risk = sum(1 for r in all_risks if r > 0.65)
    medium_risk = sum(1 for r in all_risks if 0.35 <= r <= 0.65)
    safe = sum(1 for r in all_risks if r < 0.35)
    
    path_info = {}
    if grid.current_path and grid.source is not None:
        path_analysis = scorer.get_path_analysis(grid.current_path, gnn_scores, state)
        path_info = path_analysis

    return {
        "grid_size": grid.size,
        "total_nodes": len(grid.nodes),
        "total_strikes": len(grid.strike_history),
        "blocked_nodes": len([n for n in grid.nodes.values() if n.is_blocked]),
        "risk_distribution": {"high": high_risk, "medium": medium_risk, "safe": safe},
        "current_weather": grid.weather,
        "path_active": len(grid.current_path) > 0,
        "current_path_stats": path_info,
        "gnn_model": {"trained": scorer.is_trained, "architecture": "MLP(128,64,32) + Neighborhood Aggregation"},
    }


# ──── WebSocket ───────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    
    # Send initial state
    state = grid.get_full_state()
    gnn_scores = scorer.score_nodes(state)
    for node in state["nodes"]:
        node["gnn_risk"] = round(gnn_scores.get(node["id"], node["risk"]), 3)
    
    await websocket.send_text(json.dumps({
        "type": "init",
        "data": state,
        "ts": datetime.now().isoformat()
    }))
    
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        active_connections.remove(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
