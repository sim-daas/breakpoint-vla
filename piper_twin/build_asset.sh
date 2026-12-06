#!/usr/bin/env bash
# Build the PiPER twin USD from AgileX's description (pinned commit).
# The URDF is the arm plus the AgileX gripper xacro, with two changes so Isaac Lab's
# stack task works: the massless virtual `gripper` joint and the mimic tags are removed,
# so both fingers are driven directly, and gripper_joint2 is flipped to open positive
# (same motion), because the task compares every finger to one `gripper_open_val`.
set -euo pipefail
cd "$(dirname "$0")"

AGX_REV=680fa92
ISAACLAB="${ISAACLAB:-$HOME/IsaacLab-Arena/submodules/IsaacLab}"
PY="${PY:-$HOME/miniconda3/envs/env_arena/bin/python}"
OUT=assets/piper

[ -d assets/agx_arm_urdf ] || git clone -q https://github.com/agilexrobotics/agx_arm_urdf.git assets/agx_arm_urdf
git -C assets/agx_arm_urdf checkout -q "$AGX_REV"
mkdir -p "$OUT"

"$PY" - "$PWD/assets/agx_arm_urdf" "$OUT/piper.urdf" <<'EOF'
import sys
import xml.etree.ElementTree as ET

src, out = sys.argv[1], sys.argv[2]
robot = ET.parse(f"{src}/piper/urdf/piper_description.urdf").getroot()
gripper = ET.parse(f"{src}/piper/urdf/piper_with_gripper_description.xacro").getroot()

for el in gripper:
    if el.tag in ("link", "joint") and el.get("name") not in ("gripper", "gripper_link"):
        robot.append(el)
for el in list(robot):
    if el.get("name") == "world" or (el.tag == "joint" and el.find("parent").get("link") == "world"):
        robot.remove(el)
for joint in robot.iter("joint"):
    if (mimic := joint.find("mimic")) is not None:
        joint.remove(mimic)
    if joint.get("name") == "gripper_joint2":
        joint.find("axis").set("xyz", "0 0 1")
        joint.find("limit").attrib.update(lower="0", upper="0.05")
for mesh in robot.iter("mesh"):
    mesh.set("filename", mesh.get("filename").replace("package://agx_arm_description/agx_arm_urdf", src))
ET.ElementTree(robot).write(out)
print("joints:", [(j.get("name"), j.get("type")) for j in robot.iter("joint") if j.get("type") != "fixed"])
EOF

OMNI_KIT_ACCEPT_EULA=YES "$PY" "$ISAACLAB/scripts/tools/convert_urdf.py" "$OUT/piper.urdf" "$OUT/piper.usd" --fix_base
