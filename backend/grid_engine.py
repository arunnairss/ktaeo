"""
Grid Map Engine — generates a weighted tactical grid with terrain, weather,
strike history, and dynamic safety score computation.
"""

import numpy as np
import networkx as nx
import random
import math
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta

GRID_SIZE = 15  # 15x15 grid

TERRAIN_TYPES = {
    "open":       {"base_risk": 0.7,  "speed": 1.0,  "color": "#4a7c59"},
    "forest":     {"base_risk": 0.3,  "speed": 0.7,  "color": "#2d5a27"},
    "urban":      {"base_risk": 0.6,  "speed": 0.8,  "color": "#8b7355"},
    "mountain":   {"base_risk": 0.4,  "speed": 0.4,  "color": "#6b7280"},
    "water":      {"base_risk": 0.9,  "speed": 0.2,  "color": "#1e40af"},
    "road":       {"base_risk": 0.8,  "speed": 1.5,  "color": "#92400e"},
    "checkpoint": {"base_risk": 0.95, "speed": 0.5,  "color": "#dc2626"},
}

WEATHER_CONDITIONS = {
    "clear":    {"visibility": 1.0, "risk_modifier": 1.2},
    "fog":      {"visibility": 0.3, "risk_modifier": 0.6},
    "rain":     {"visibility": 0.6, "risk_modifier": 0.8},
    "storm":    {"visibility": 0.2, "risk_modifier": 0.5},
    "night":    {"visibility": 0.4, "risk_modifier": 0.7},
}


@dataclass
class StrikeEvent:
    node_id: int
    x: int
    y: int
    timestamp: datetime
    intensity: float  # 0-1
    radius: int       # blast/impact radius in grid cells


@dataclass
class GridNode:
    node_id: int
    x: int
    y: int
    terrain: str
    elevation: float
    base_risk: float
    current_risk: float = 0.0
    strike_count: int = 0
    last_strike: Optional[datetime] = None
    is_blocked: bool = False


class TacticalGrid:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        self.size = GRID_SIZE
        self.nodes: Dict[int, GridNode] = {}
        self.graph = nx.Graph()
        self.strike_history: List[StrikeEvent] = []
        self.weather = "clear"
        self.current_path: List[int] = []
        self.source: Optional[int] = None
        self.target: Optional[int] = None
        self._generate_terrain()
        self._build_graph()
        self._seed_initial_strikes()

    def _node_id(self, x: int, y: int) -> int:
        return y * self.size + x

    def _coords(self, node_id: int) -> Tuple[int, int]:
        return node_id % self.size, node_id // self.size

    def _generate_terrain(self):
        """Generate a realistic-looking terrain map using noise-like patterns."""
        elevation_map = np.zeros((self.size, self.size))
        
        # Add several "hills"
        for _ in range(5):
            cx, cy = random.randint(2, 12), random.randint(2, 12)
            h = random.uniform(0.5, 1.0)
            for y in range(self.size):
                for x in range(self.size):
                    d = math.sqrt((x - cx)**2 + (y - cy)**2)
                    elevation_map[y][x] += h * math.exp(-d**2 / 8)

        elevation_map = (elevation_map - elevation_map.min()) / (elevation_map.max() - elevation_map.min())

        # Assign terrain based on elevation bands + randomness
        for y in range(self.size):
            for x in range(self.size):
                nid = self._node_id(x, y)
                elev = elevation_map[y][x]
                r = random.random()

                if elev > 0.75:
                    terrain = "mountain"
                elif elev > 0.6:
                    terrain = "forest" if r > 0.4 else "open"
                elif elev > 0.4:
                    terrain = "open" if r > 0.3 else "forest"
                elif elev > 0.25:
                    terrain = "urban" if r > 0.6 else "road"
                else:
                    terrain = "water" if r > 0.5 else "open"

                # Scatter checkpoints
                if r < 0.04:
                    terrain = "checkpoint"

                base_risk = TERRAIN_TYPES[terrain]["base_risk"]
                noise = random.uniform(-0.1, 0.1)

                self.nodes[nid] = GridNode(
                    node_id=nid,
                    x=x, y=y,
                    terrain=terrain,
                    elevation=float(elev),
                    base_risk=min(1.0, max(0.0, base_risk + noise)),
                    current_risk=0.0,
                )

        self._recompute_all_risks()

    def _build_graph(self):
        """Build graph with edges between adjacent (non-water-blocked) cells."""
        for nid, node in self.nodes.items():
            self.graph.add_node(nid, **{
                "x": node.x, "y": node.y,
                "terrain": node.terrain,
                "risk": node.current_risk
            })

        for nid, node in self.nodes.items():
            for dx, dy in [(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)]:
                nx_, ny_ = node.x + dx, node.y + dy
                if 0 <= nx_ < self.size and 0 <= ny_ < self.size:
                    neighbor_id = self._node_id(nx_, ny_)
                    neighbor = self.nodes[neighbor_id]
                    # Water is impassable
                    if node.terrain == "water" or neighbor.terrain == "water":
                        continue
                    weight = self._edge_weight(node, neighbor)
                    self.graph.add_edge(nid, neighbor_id, weight=weight)

    def _edge_weight(self, a: GridNode, b: GridNode) -> float:
        """Higher weight = more dangerous/slower."""
        risk = (a.current_risk + b.current_risk) / 2
        terrain_speed = TERRAIN_TYPES[b.terrain]["speed"]
        weather_mod = WEATHER_CONDITIONS[self.weather]["risk_modifier"]
        elev_penalty = abs(a.elevation - b.elevation) * 0.3
        return max(0.01, risk * weather_mod + elev_penalty + (1 / terrain_speed) * 0.2)

    def _recompute_all_risks(self):
        """Recompute dynamic risk scores based on strike history and terrain."""
        now = datetime.now()
        weather_vis = WEATHER_CONDITIONS[self.weather]["visibility"]

        for nid, node in self.nodes.items():
            risk = node.base_risk
            
            # Strike decay: recent strikes increase risk, old ones fade
            for strike in self.strike_history:
                dist = math.sqrt((node.x - strike.x)**2 + (node.y - strike.y)**2)
                if dist <= strike.radius + 2:
                    hours_ago = (now - strike.timestamp).total_seconds() / 3600
                    decay = math.exp(-hours_ago / 6)  # half-life ~6 hours
                    proximity_factor = max(0, 1 - dist / (strike.radius + 2))
                    risk += strike.intensity * decay * proximity_factor * 0.5

            # Weather affects detection risk
            risk *= (1 + weather_vis * 0.2)
            
            # Strike count accumulates
            risk += node.strike_count * 0.05

            node.current_risk = min(1.0, max(0.0, risk))

    def _update_graph_weights(self):
        for u, v in self.graph.edges():
            a, b = self.nodes[u], self.nodes[v]
            if not a.is_blocked and not b.is_blocked:
                self.graph[u][v]["weight"] = self._edge_weight(a, b)

    def _seed_initial_strikes(self):
        """Place some historical strikes to make the map interesting."""
        now = datetime.now()
        for _ in range(8):
            x = random.randint(1, self.size - 2)
            y = random.randint(1, self.size - 2)
            nid = self._node_id(x, y)
            hours_back = random.uniform(1, 24)
            strike = StrikeEvent(
                node_id=nid, x=x, y=y,
                timestamp=now - timedelta(hours=hours_back),
                intensity=random.uniform(0.4, 1.0),
                radius=random.randint(1, 3),
            )
            self.strike_history.append(strike)
            self.nodes[nid].strike_count += 1

        self._recompute_all_risks()
        self._update_graph_weights()

    def add_strike(self, x: int, y: int, intensity: float = 0.8) -> Dict:
        """Simulate a new kinetic strike at (x, y)."""
        nid = self._node_id(x, y)
        node = self.nodes.get(nid)
        if not node:
            return {"error": "Invalid coordinates"}

        strike = StrikeEvent(
            node_id=nid, x=x, y=y,
            timestamp=datetime.now(),
            intensity=intensity,
            radius=random.randint(1, 3),
        )
        self.strike_history.append(strike)
        node.strike_count += 1
        node.last_strike = datetime.now()

        # Chance to block the node
        if intensity > 0.7:
            node.is_blocked = True

        self._recompute_all_risks()
        self._update_graph_weights()

        # Recalculate path if active
        if self.source is not None and self.target is not None:
            self.find_safest_path(self.source, self.target)

        affected = []
        for nid2, n in self.nodes.items():
            d = math.sqrt((n.x - x)**2 + (n.y - y)**2)
            if d <= strike.radius + 1:
                affected.append(nid2)

        return {
            "strike_id": len(self.strike_history),
            "location": {"x": x, "y": y},
            "intensity": intensity,
            "radius": strike.radius,
            "affected_nodes": affected,
            "path_recalculated": len(self.current_path) > 0,
        }

    def find_safest_path(self, source: int, target: int) -> Dict:
        """Find the lowest-risk path using Dijkstra on risk-weighted graph."""
        self.source = source
        self.target = target

        # Remove blocked nodes temporarily
        subgraph = self.graph.copy()
        blocked = [nid for nid, n in self.nodes.items() if n.is_blocked]
        # Don't block source/target even if hit
        blocked = [b for b in blocked if b != source and b != target]
        subgraph.remove_nodes_from(blocked)

        try:
            path = nx.dijkstra_path(subgraph, source, target, weight="weight")
            path_length = nx.dijkstra_path_length(subgraph, source, target, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            self.current_path = []
            return {"error": "No safe path found", "path": [], "risk_score": 1.0}

        self.current_path = path

        # Compute path stats
        path_risks = [self.nodes[n].current_risk for n in path]
        avg_risk = sum(path_risks) / len(path_risks)
        max_risk = max(path_risks)

        # Compare with shortest (fastest) path for explanation
        try:
            fast_path = nx.shortest_path(subgraph, source, target)
            fast_risks = [self.nodes[n].current_risk for n in fast_path]
            fast_avg = sum(fast_risks) / len(fast_risks)
            risk_reduction = max(0, (fast_avg - avg_risk) / fast_avg * 100) if fast_avg > 0 else 0
        except:
            risk_reduction = 0

        # Build explanation
        hotspots = [(self.nodes[n].x, self.nodes[n].y, self.nodes[n].current_risk)
                    for n in path if self.nodes[n].current_risk > 0.6]
        explanation = self._generate_explanation(path, avg_risk, risk_reduction, hotspots)

        return {
            "path": path,
            "path_coords": [{"x": self.nodes[n].x, "y": self.nodes[n].y, "risk": self.nodes[n].current_risk} for n in path],
            "length": len(path),
            "total_weight": round(path_length, 3),
            "avg_risk": round(avg_risk, 3),
            "max_risk": round(max_risk, 3),
            "risk_reduction_vs_fastest": round(risk_reduction, 1),
            "explanation": explanation,
            "weather": self.weather,
        }

    def _generate_explanation(self, path, avg_risk, risk_reduction, hotspots):
        reasons = []
        if risk_reduction > 10:
            reasons.append(f"Route avoids high-risk corridors — {risk_reduction:.0f}% safer than fastest path")
        if hotspots:
            reasons.append(f"Navigating around {len(hotspots)} active threat zone(s)")
        
        strike_nearby = sum(1 for s in self.strike_history 
                            if any(abs(self.nodes[n].x - s.x) + abs(self.nodes[n].y - s.y) <= 2 for n in path))
        if strike_nearby:
            reasons.append(f"{strike_nearby} recent strike(s) accounted for in routing")
        
        terrain_used = set(self.nodes[n].terrain for n in path)
        if "forest" in terrain_used:
            reasons.append("Forest cover utilized for concealment")
        if "mountain" in terrain_used:
            reasons.append("Elevation used as natural barrier")
        
        weather_note = f"Current weather: {self.weather} — {'detection risk elevated' if self.weather == 'clear' else 'reduced visibility aids concealment'}"
        reasons.append(weather_note)

        return reasons

    def set_weather(self, condition: str) -> Dict:
        if condition not in WEATHER_CONDITIONS:
            return {"error": f"Unknown weather: {condition}"}
        self.weather = condition
        self._recompute_all_risks()
        self._update_graph_weights()
        if self.source and self.target:
            self.find_safest_path(self.source, self.target)
        return {"weather": condition, "visibility": WEATHER_CONDITIONS[condition]["visibility"]}

    def get_full_state(self) -> Dict:
        """Serialize full grid state for frontend."""
        nodes_data = []
        for nid, node in self.nodes.items():
            nodes_data.append({
                "id": nid,
                "x": node.x,
                "y": node.y,
                "terrain": node.terrain,
                "elevation": round(node.elevation, 3),
                "risk": round(node.current_risk, 3),
                "strike_count": node.strike_count,
                "is_blocked": node.is_blocked,
                "color": TERRAIN_TYPES[node.terrain]["color"],
            })

        strikes_data = []
        for s in self.strike_history[-20:]:  # last 20
            age_h = (datetime.now() - s.timestamp).total_seconds() / 3600
            strikes_data.append({
                "x": s.x, "y": s.y,
                "intensity": s.intensity,
                "radius": s.radius,
                "age_hours": round(age_h, 2),
            })

        return {
            "grid_size": self.size,
            "nodes": nodes_data,
            "strikes": strikes_data,
            "current_path": self.current_path,
            "path_coords": [{"x": self.nodes[n].x, "y": self.nodes[n].y} for n in self.current_path],
            "source": self.source,
            "target": self.target,
            "weather": self.weather,
            "weather_options": list(WEATHER_CONDITIONS.keys()),
            "total_strikes": len(self.strike_history),
            "blocked_nodes": [nid for nid, n in self.nodes.items() if n.is_blocked],
        }
