"""
GNN-Inspired Safety Scorer
Simulates message-passing from Graph Neural Networks using neighborhood
aggregation. Each node aggregates features from its neighbors (terrain, 
elevation, strike history) to produce a refined safety score.

For hackathon: uses sklearn MLPRegressor trained on synthetic data to 
mimic GNN behavior without full PyTorch Geometric setup overhead.
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from typing import Dict, List
import warnings
warnings.filterwarnings("ignore")

TERRAIN_ENCODING = {
    "open": 0, "forest": 1, "urban": 2, "mountain": 3,
    "water": 4, "road": 5, "checkpoint": 6
}

WEATHER_ENCODING = {
    "clear": 0, "fog": 1, "rain": 2, "storm": 3, "night": 4
}


class GNNSafetyScorer:
    """
    Message-Passing Neural Network (simplified GNN) for node safety scoring.
    
    Architecture mirrors a 2-layer GNN:
      Layer 1: Aggregate neighbor features → node embedding
      Layer 2: MLP maps embedding → safety score
    """

    def __init__(self):
        self.model = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            max_iter=1000,
            random_state=42,
            learning_rate_init=0.001,
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def _extract_node_features(self, node_data: Dict, neighbor_data: List[Dict], weather: str) -> np.ndarray:
        """
        Extract features for a single node, including neighborhood aggregation.
        This is the core GNN message-passing step.
        """
        # Node-level features
        terrain_enc = TERRAIN_ENCODING.get(node_data["terrain"], 0) / 6.0
        elevation = node_data["elevation"]
        base_risk = node_data["risk"]
        strike_count = min(node_data["strike_count"], 10) / 10.0
        is_blocked = float(node_data["is_blocked"])
        weather_enc = WEATHER_ENCODING.get(weather, 0) / 4.0

        # Neighborhood aggregation (GNN message passing)
        if neighbor_data:
            neighbor_risks = [n["risk"] for n in neighbor_data]
            neighbor_terrains = [TERRAIN_ENCODING.get(n["terrain"], 0) / 6.0 for n in neighbor_data]
            neighbor_strikes = [min(n["strike_count"], 10) / 10.0 for n in neighbor_data]
            neighbor_blocked = [float(n["is_blocked"]) for n in neighbor_data]
            
            # Aggregation: mean + max (like GraphSAGE)
            agg_risk_mean = np.mean(neighbor_risks)
            agg_risk_max = np.max(neighbor_risks)
            agg_terrain_mean = np.mean(neighbor_terrains)
            agg_strike_mean = np.mean(neighbor_strikes)
            agg_blocked_sum = np.sum(neighbor_blocked) / max(len(neighbor_data), 1)
            num_neighbors = len(neighbor_data) / 8.0
        else:
            agg_risk_mean = base_risk
            agg_risk_max = base_risk
            agg_terrain_mean = terrain_enc
            agg_strike_mean = strike_count
            agg_blocked_sum = 0.0
            num_neighbors = 0.0

        # 2-hop: average of neighbor-of-neighbor risk (simplified)
        second_hop_risk = (agg_risk_mean + base_risk) / 2

        return np.array([
            terrain_enc, elevation, base_risk, strike_count, is_blocked,
            weather_enc, agg_risk_mean, agg_risk_max, agg_terrain_mean,
            agg_strike_mean, agg_blocked_sum, num_neighbors, second_hop_risk,
        ])

    def generate_training_data(self, n_samples: int = 5000):
        """Generate synthetic training data based on domain rules."""
        X, y = [], []
        
        terrains = list(TERRAIN_ENCODING.keys())
        weathers = list(WEATHER_ENCODING.keys())
        
        for _ in range(n_samples):
            terrain = np.random.choice(terrains)
            weather = np.random.choice(weathers)
            elevation = np.random.uniform(0, 1)
            base_risk = np.random.uniform(0, 1)
            strike_count = np.random.randint(0, 10)
            is_blocked = float(np.random.random() < 0.05)
            
            # Synthetic neighbors
            n_neighbors = np.random.randint(2, 8)
            neighbors = []
            for _ in range(n_neighbors):
                neighbors.append({
                    "terrain": np.random.choice(terrains),
                    "risk": np.random.uniform(0, 1),
                    "strike_count": np.random.randint(0, 5),
                    "is_blocked": np.random.random() < 0.05,
                    "elevation": np.random.uniform(0, 1),
                })

            node_data = {
                "terrain": terrain,
                "elevation": elevation,
                "risk": base_risk,
                "strike_count": strike_count,
                "is_blocked": is_blocked,
            }
            
            features = self._extract_node_features(node_data, neighbors, weather)
            
            # Ground truth: rule-based safety score (0=safe, 1=dangerous)
            true_risk = base_risk * 0.4
            terrain_factor = {"open": 0.7, "road": 0.8, "checkpoint": 0.95,
                              "urban": 0.6, "forest": 0.3, "mountain": 0.4, "water": 0.9}
            true_risk += terrain_factor.get(terrain, 0.5) * 0.3
            true_risk += (strike_count / 10.0) * 0.2
            true_risk += is_blocked * 0.1
            weather_bonus = {"fog": -0.15, "storm": -0.2, "night": -0.1, "rain": -0.1, "clear": 0.05}
            true_risk += weather_bonus.get(weather, 0)
            # Neighbor influence
            true_risk += np.mean([n["risk"] for n in neighbors]) * 0.1
            
            X.append(features)
            y.append(np.clip(true_risk + np.random.normal(0, 0.03), 0, 1))

        return np.array(X), np.array(y)

    def train(self):
        """Train the GNN-inspired model on synthetic data."""
        print("Training GNN Safety Scorer...")
        X, y = self.generate_training_data(8000)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        # Quick eval
        X_test, y_test = self.generate_training_data(500)
        X_test_scaled = self.scaler.transform(X_test)
        preds = self.model.predict(X_test_scaled)
        mae = np.mean(np.abs(preds - y_test))
        print(f"GNN Model trained. MAE: {mae:.4f}")
        return {"mae": round(float(mae), 4), "samples": 8000}

    def score_nodes(self, grid_state: Dict) -> Dict[int, float]:
        """
        Score all nodes in the grid using the trained GNN model.
        Returns dict of {node_id: refined_safety_score}
        """
        if not self.is_trained:
            self.train()

        nodes = {n["id"]: n for n in grid_state["nodes"]}
        weather = grid_state["weather"]
        
        # Build adjacency for neighborhood aggregation
        node_scores = {}
        features_list = []
        node_ids = []

        for node in grid_state["nodes"]:
            nid = node["id"]
            x, y = node["x"], node["y"]
            
            # Find neighbors (adjacent cells)
            neighbors = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    nx_, ny_ = x + dx, y + dy
                    grid_size = grid_state["grid_size"]
                    if 0 <= nx_ < grid_size and 0 <= ny_ < grid_size:
                        neighbor_id = ny_ * grid_size + nx_
                        if neighbor_id in nodes:
                            neighbors.append(nodes[neighbor_id])

            features = self._extract_node_features(node, neighbors, weather)
            features_list.append(features)
            node_ids.append(nid)

        X = np.array(features_list)
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        for nid, score in zip(node_ids, predictions):
            node_scores[nid] = float(np.clip(score, 0, 1))

        return node_scores

    def get_path_analysis(self, path: List[int], node_scores: Dict[int, float], 
                          grid_state: Dict) -> Dict:
        """Deep analysis of a path with GNN-derived scores."""
        if not path:
            return {}

        nodes_map = {n["id"]: n for n in grid_state["nodes"]}
        path_scores = [node_scores.get(nid, 0.5) for nid in path]
        
        # Risk profile along path
        risk_profile = []
        for i, nid in enumerate(path):
            node = nodes_map.get(nid, {})
            risk_profile.append({
                "step": i,
                "x": node.get("x", 0),
                "y": node.get("y", 0),
                "gnn_risk": round(node_scores.get(nid, 0.5), 3),
                "terrain": node.get("terrain", "unknown"),
                "strike_count": node.get("strike_count", 0),
            })

        avg_gnn_risk = np.mean(path_scores)
        max_gnn_risk = np.max(path_scores)
        danger_zones = [p for p in risk_profile if p["gnn_risk"] > 0.65]

        # Safety grade
        if avg_gnn_risk < 0.3:
            grade = "A"
        elif avg_gnn_risk < 0.45:
            grade = "B"
        elif avg_gnn_risk < 0.6:
            grade = "C"
        else:
            grade = "D"

        return {
            "avg_gnn_risk": round(float(avg_gnn_risk), 3),
            "max_gnn_risk": round(float(max_gnn_risk), 3),
            "safety_grade": grade,
            "danger_zones": danger_zones,
            "risk_profile": risk_profile,
            "path_length": len(path),
        }
