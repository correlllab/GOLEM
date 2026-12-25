# Policies: one per robot

Each robot has one folder, and it holds exactly one policy: the iteration in use.

| Folder | What it holds |
|---|---|
| `h12/` | the H1-2's policy: `h12.yaml` (the deploy config), `export.yaml` (what the run trained with; its `source` names the run and checkpoint), `legs.pt`, `arms.pt`, `arm_goal_pool.npz` (the run's arm goal pool) |
| `g1/` | the G1's policy, the same files with `g1.yaml`; empty until there is one |

**Keep only one iteration at a time; delete old ones.** A new export replaces the robot's
folder: delete the old files and export into it (`export_marl.py --out .../policies/h12`, see
`../README.md` "Exporting a checkpoint"). Do not add folders beside it for older or candidate
iterations. Candidates live in Locomanipulation_game's `logs/`, and an older iteration comes
back from git history or by re-exporting the checkpoint its `export.yaml` names.

An export does not carry the blocks added to the deploy config by hand (`config/example.yaml` marks
them). Put them back, with this run's own values: without `prepose_ranges` the policy takes the robot
over only with every joint within 0.15 rad, which a loaded robot's ankles miss.

The launches take the robot's folder; there is no `policy:=` to choose between iterations. The
`.pt` and `.npz` files are in Git LFS (`.gitattributes`).
