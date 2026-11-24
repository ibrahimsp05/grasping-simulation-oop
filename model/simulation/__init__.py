"""PyBullet grasp simulation (model layer, no Qt imports).

Typical use from the controller:

    from model.simulation import SimulationService, SimulationRequest
    service = SimulationService()
    dataset = service.run_collection(SimulationRequest("robotiq", "cube", n_grasps=140))
    df = dataset.training_frame()          # planned_x ... planned_yaw, success
"""

from .config import SimulationConfig
from .data_collector import CollectionProgress, GraspDataCollector
from .dataset import SEED_COLUMN, GraspDataset
from .environment import SimulationEnvironment
from .exceptions import (AssetNotFoundError, InvalidParameterError, PhysicsConnectionError,
                         SeedReuseWarning, SimulationCancelled, SimulationError,
                         UnknownComponentError)
from .grasp_executor import GraspExecutor
from .grasp_types import (LABEL_COLUMN, PLANNED_POSE_FEATURES_6D, PLANNED_POSE_FEATURES_7D,
                          POSE_FEATURES_6D, POSE_FEATURES_7D, GraspCandidate, GraspResult)
from .simulation_service import DEFAULT_EVALUATION_SEED, SimulationRequest, SimulationService

__all__ = [
    "SimulationConfig", "SimulationEnvironment", "SimulationService", "SimulationRequest",
    "GraspExecutor", "GraspDataCollector", "CollectionProgress", "GraspDataset",
    "GraspCandidate", "GraspResult", "POSE_FEATURES_6D", "POSE_FEATURES_7D", "LABEL_COLUMN",
    "PLANNED_POSE_FEATURES_6D", "PLANNED_POSE_FEATURES_7D",
    "SimulationError", "PhysicsConnectionError", "AssetNotFoundError", "UnknownComponentError",
    "InvalidParameterError", "SimulationCancelled", "SeedReuseWarning", "SEED_COLUMN",
    "DEFAULT_EVALUATION_SEED",
]
