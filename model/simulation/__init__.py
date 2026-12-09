"""PyBullet grasp simulation (model layer, no Qt imports).

Typical use:

    from model.simulation import SimulationService, SimulationRequest
    service = SimulationService()
    dataset = service.run_collection(SimulationRequest("robotiq", "cube", n_grasps=140, seed=0))
    df = dataset.training_frame()          # planned_x ... planned_yaw, success
"""

from .config import SimulationConfig
from .contacts import CONTACT_FEATURES, ContactPoint, ContactSummary
from .data_collector import CollectionProgress, GraspDataCollector
from .dataset import SEED_COLUMN, GraspDataset
from .environment import SimulationEnvironment
from .exceptions import (InvalidParameterError, SeedReuseWarning, SimulationCancelled,
                         SimulationError, UnknownComponentError)
from .grasp_executor import GraspExecutor
from .grasp_types import (LABEL_COLUMN, PLANNED_POSE_FEATURES_6D, PLANNED_POSE_FEATURES_7D,
                          POSE_FEATURES_6D, POSE_FEATURES_7D, GraspCandidate, GraspResult)
from .sampler import BaseSampler, SphereSampler
from .simulation_service import (DATASET_GRIPPERS, DATASET_OBJECTS, DEFAULT_EVALUATION_SEED,
                                 SimulationRequest, SimulationService)
