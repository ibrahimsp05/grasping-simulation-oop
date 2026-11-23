"""PyBullet grasp simulation (model layer, no Qt imports).

Typical use from the controller:

    from model.simulation import SimulationService, SimulationRequest
    service = SimulationService()
    dataset = service.run_collection(SimulationRequest("pr2", "cube", n_grasps=140))
    df = dataset.training_frame()          # x, y, z, roll, pitch, yaw, success
"""

from .config import SimulationConfig
from .data_collector import CollectionProgress, GraspDataCollector
from .dataset import SEED_COLUMN, GraspDataset
from .environment import SimulationEnvironment
from .exceptions import (AssetNotFoundError, InvalidParameterError, PhysicsConnectionError,
                         SeedReuseWarning, SimulationCancelled, SimulationError,
                         UnknownComponentError)
from .grasp_executor import GraspExecutor
from .grasp_types import (LABEL_COLUMN, POSE_FEATURES_6D, POSE_FEATURES_7D, GraspCandidate,
                          GraspResult)
from .simulation_service import DEFAULT_EVALUATION_SEED, SimulationRequest, SimulationService

__all__ = [
    "SimulationConfig", "SimulationEnvironment", "SimulationService", "SimulationRequest",
    "GraspExecutor", "GraspDataCollector", "CollectionProgress", "GraspDataset",
    "GraspCandidate", "GraspResult", "POSE_FEATURES_6D", "POSE_FEATURES_7D", "LABEL_COLUMN",
    "SimulationError", "PhysicsConnectionError", "AssetNotFoundError", "UnknownComponentError",
    "InvalidParameterError", "SimulationCancelled", "SeedReuseWarning", "SEED_COLUMN",
    "DEFAULT_EVALUATION_SEED",
]
