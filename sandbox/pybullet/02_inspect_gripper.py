"""Exercise 2: load a gripper, print its joints, move them with sliders."""

import time

import pybullet as p
import pybullet_data

# Swap this for a Moodle gripper path once you have it, e.g. "assets/urdf/xxx.urdf"
GRIPPER_URDF = "pr2_gripper.urdf"

JOINT_TYPES = {
    p.JOINT_REVOLUTE: "REVOLUTE",
    p.JOINT_PRISMATIC: "PRISMATIC",
    p.JOINT_SPHERICAL: "SPHERICAL",
    p.JOINT_PLANAR: "PLANAR",
    p.JOINT_FIXED: "FIXED",
}


def print_joint_table(body_id):
    print(
        f"{'idx':>3}  {'joint name':<30} {'type':<10} {'lower':>8} {'upper':>8} {'maxForce':>9}  link name"
    )
    for i in range(p.getNumJoints(body_id)):
        info = p.getJointInfo(body_id, i)
        name = info[1].decode()
        jtype = JOINT_TYPES.get(info[2], str(info[2]))
        lower, upper, max_force = info[8], info[9], info[10]
        link = info[12].decode()
        print(
            f"{i:>3}  {name:<30} {jtype:<10} {lower:>8.3f} {upper:>8.3f} {max_force:>9.1f}  {link}"
        )


def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # Fixed base so it hangs in the air while we inspect it
    gripper_id = p.loadURDF(GRIPPER_URDF, basePosition=[0, 0, 0.5], useFixedBase=True)
    print_joint_table(gripper_id)

    # One slider per movable joint
    sliders = {}
    for i in range(p.getNumJoints(gripper_id)):
        info = p.getJointInfo(gripper_id, i)
        if info[2] == p.JOINT_FIXED:
            continue
        lower, upper = info[8], info[9]
        if lower >= upper:  # some URDFs have no limits set
            lower, upper = -1.0, 1.0
        sliders[i] = p.addUserDebugParameter(info[1].decode(), lower, upper, 0.0)

    print("\nMove the sliders in the GUI panel. Close the window to stop.")
    while p.isConnected():
        for joint_idx, slider_id in sliders.items():
            target = p.readUserDebugParameter(slider_id)
            p.setJointMotorControl2(
                gripper_id,
                joint_idx,
                p.POSITION_CONTROL,
                targetPosition=target,
                force=50,
            )
        p.stepSimulation()
        time.sleep(1 / 240)


if __name__ == "__main__":
    main()
