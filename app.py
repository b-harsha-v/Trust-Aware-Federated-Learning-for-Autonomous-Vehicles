import os
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

import numpy as np
from sklearn.model_selection import train_test_split

# Import our custom modules
from data_preprocessor import load_and_preprocess_data, partition_data
from fl_core import FLClient, FLServer

app = FastAPI(title="Federated Learning CAV GPS Spoofing Detection Dashboard")

# Paths
CWD = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(CWD, "static")
CSV_PATH = os.path.join(CWD, "data", "AV-GPS-Dataset-1.csv")

# Create static directory if it doesn't exist
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

# Simulation Config Model
class SimConfig(BaseModel):
    num_clients: int = Field(default=10, ge=2, le=50)
    learning_rate: float = Field(default=0.1, gt=0.0, le=5.0)
    local_epochs: int = Field(default=1, ge=1, le=20)
    batch_size: int = Field(default=64, ge=8, le=512)
    attacker_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    attack_type: str = Field(default="noise")  # 'noise', 'sign_flip', 'label_flip'
    partition_mode: str = Field(default="iid")  # 'iid', 'non_iid'
    num_rounds: int = Field(default=40, ge=5, le=200)

# Global Simulation State
class SimulationState:
    def __init__(self):
        self.config: Optional[SimConfig] = None
        self.server: Optional[FLServer] = None
        self.clients: List[FLClient] = []
        self.current_round: int = 0
        self.history: List[Dict[str, Any]] = []
        self.is_initialized: bool = False
        self.is_running: bool = False
        
        # Globally prepared dataset
        self.X_global_test: Optional[np.ndarray] = None
        self.y_global_test: Optional[np.ndarray] = None

state = SimulationState()

@app.post("/api/configure")
def configure_simulation(config: SimConfig):
    """
    Initializes/Resets the FL environment with new parameters.
    """
    try:
        state.is_running = False
        state.config = config
        state.current_round = 0
        state.history = []
        
        # 1. Load and Preprocess dataset
        if not os.path.exists(CSV_PATH):
            raise HTTPException(status_code=404, detail="Dataset file not found. Run clone_dataset.py first.")
            
        X, y, scaler = load_and_preprocess_data(CSV_PATH)
        
        # 2. Split into client partition and global validation test set
        # We hold out 20% of the entire dataset globally for server evaluation
        X_train_val, X_global_test, y_train_val, y_global_test = train_test_split(
            X, y, test_size=0.16, random_state=42, stratify=y
        )
        
        state.X_global_test = X_global_test
        state.y_global_test = y_global_test
        
        # 3. Partition remaining data into client local datasets
        client_partitions = partition_data(
            X_train_val, y_train_val, 
            num_clients=config.num_clients, 
            mode=config.partition_mode
        )
        
        # 4. Instantiate clients and designate attackers
        # Determine how many clients are attackers based on the ratio
        num_attackers = int(np.round(config.num_clients * config.attacker_ratio))
        
        # Randomly choose which client indices are attackers
        attacker_indices = np.random.choice(config.num_clients, num_attackers, replace=False)
        
        state.clients = []
        for k in range(config.num_clients):
            # Split client's partition 80-20 locally for local training and local evaluation
            c_X, c_y = client_partitions[k]['X'], client_partitions[k]['y']
            
            if len(c_y) > 5:
                # Stratified split if there are enough classes
                try:
                    c_X_train, c_X_test, c_y_train, c_y_test = train_test_split(
                        c_X, c_y, test_size=0.20, random_state=42, stratify=c_y
                    )
                except ValueError:
                    # Fallback to random split if stratification is not possible
                    c_X_train, c_X_test, c_y_train, c_y_test = train_test_split(
                        c_X, c_y, test_size=0.20, random_state=42
                    )
            else:
                c_X_train, c_X_test, c_y_train, c_y_test = c_X, c_X, c_y, c_y
                
            is_attacker = k in attacker_indices
            
            client = FLClient(
                client_id=k,
                X_train=c_X_train,
                y_train=c_y_train,
                X_test=c_X_test,
                y_test=c_y_test,
                is_attacker=is_attacker,
                attack_type=config.attack_type if is_attacker else None
            )
            state.clients.append(client)
            
        # 5. Initialize the Central Server
        state.server = FLServer(
            num_features=X.shape[1], 
            global_test_X=state.X_global_test, 
            global_test_y=state.y_global_test
        )
        
        # Synchronize clients with the initial global weights (zeros)
        for client in state.clients:
            client.update_local_model(state.server.global_weights, state.server.global_bias)
            
        state.is_initialized = True
        return {"status": "success", "message": "Simulation initialized successfully."}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def run_round_sync():
    """
    Executes a single communication round of Federated Learning.
    """
    if not state.is_initialized:
        raise ValueError("Simulation is not initialized.")
        
    state.current_round += 1
    
    # 1. Broad Cast & Local Training
    client_updates = []
    client_metrics = []
    
    for client in state.clients:
        # Client updates local model with current global parameters
        client.update_local_model(state.server.global_weights, state.server.global_bias)
        
        # Train locally
        client.train(
            lr=state.config.learning_rate, 
            epochs=state.config.local_epochs, 
            batch_size=state.config.batch_size
        )
        
        # Collect updates
        weights, bias, count = client.get_parameters()
        client_updates.append((weights, bias, count))
        
        # Evaluate locally
        metrics = client.evaluate()
        client_metrics.append({
            "client_id": client.client_id,
            "is_attacker": client.is_attacker,
            "size": len(client.y_train),
            **metrics
        })
        
    # 2. Server Aggregation
    state.server.aggregate_fedavg(client_updates)
    
    # 3. Global Server Evaluation
    global_metrics = state.server.evaluate_global()
    
    # Save to history
    round_record = {
        "round": state.current_round,
        "global_metrics": global_metrics,
        "client_metrics": client_metrics
    }
    state.history.append(round_record)
    return round_record

@app.post("/api/step")
def step_simulation():
    """
    Executes exactly one round of federated training.
    """
    if not state.is_initialized:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")
    if state.current_round >= state.config.num_rounds:
        return {"status": "finished", "message": "Completed all rounds."}
        
    try:
        record = run_round_sync()
        return {"status": "success", "data": record}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def run_simulation_loop():
    """
    Runs the FL rounds loop in the background.
    """
    state.is_running = True
    while state.is_running and state.current_round < state.config.num_rounds:
        run_round_sync()
        # Add a tiny delay between rounds to show animations on the UI
        await asyncio.sleep(0.3)
    state.is_running = False

@app.post("/api/run")
def run_simulation():
    """
    Asynchronously runs the simulation loop.
    """
    if not state.is_initialized:
        raise HTTPException(status_code=400, detail="Simulation not initialized.")
    if state.is_running:
        return {"status": "running", "message": "Simulation is already running."}
        
    asyncio.create_task(run_simulation_loop())
    return {"status": "started", "message": "Simulation started in background."}

@app.post("/api/pause")
def pause_simulation():
    """
    Pauses the running simulation loop.
    """
    state.is_running = False
    return {"status": "paused", "message": "Simulation paused."}

@app.get("/api/status")
def get_status():
    """
    Returns current training status, configurations, client list and training history.
    """
    if not state.is_initialized:
        return {"is_initialized": False}
        
    # Get details of current clients (to show status of each vehicle)
    client_infos = []
    for c in state.clients:
        client_infos.append({
            "client_id": c.client_id,
            "is_attacker": c.is_attacker,
            "attack_type": c.attack_type,
            "size": len(c.y_train)
        })
        
    return {
        "is_initialized": True,
        "is_running": state.is_running,
        "config": state.config,
        "current_round": state.current_round,
        "history": state.history,
        "clients": client_infos
    }

# Serving the static UI files
@app.get("/")
def serve_home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

# Fallback to serve static files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
