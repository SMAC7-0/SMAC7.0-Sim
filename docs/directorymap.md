| Directory     | Desc. |
|---------------|-------|
| assets/    | contains the raw resources: meshes, textures, etc. |
| docs/ | design documentation |
| inchworm_sim/bridge/   | Coordinate transformations and data conversions |
| inchworm_sim/control/  | Movement logic, IK and motion planning |
| inchworm_sim/core/ | Shared types, robot config and state definitions |
| inchworm_sim/physics/  | MuJoCo-specific implementation |
| inchworm_sim/interfaces/   | Defines the API both backends must implement |
| models/   | MuJoCo XML model and scene descriptions |
| scripts/  | executable demos and sim launchers |
| tests/    | automated tests |


Notes:
- I think we should move scene_builder.py to physics