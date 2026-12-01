# Running Tests

Run every command from the repository root.

## Unit tests

```powershell
python -m unittest tests/test_comm.py      # one file
python -m unittest discover -s tests       # everything under tests/
```

The tests use the built-in `unittest` module, so nothing extra needs installing. They also run under `pytest` if you have it (`pytest tests`).

`tests/test_comm.py` covers the simulated UART layer: framing, checksum failure and resend, the block placement handshake, and change flooding. It never imports MuJoCo.

If you get `ModuleNotFoundError: No module named 'inchworm_sim'`, you're not in the repository root. Either `cd` there or install the package with `pip install -e .`.

## Demos

Some behavior is still only checked by running a demo in the viewer:

| Change touches | Run |
| --- | --- |
| Grab, release, welds, alignment | `python scripts/demo_grab_multi.py` |
| Placement rules, interactive build | `python scripts/test_build_goal_struct.py` |
| Block/inchworm UART comms | `python scripts/demo_comm_mujoco.py` |
| UDP mirroring of physical blocks | `python scripts/udp_receiving_mode.py --self-test` |
| Scene generation | `python scripts/generate_multi_block_scene.py` |

## Comms demos

Both open a MuJoCo viewer and colour each block by its communication state:
grey = supply, yellow = held, blue = placing, green = part of the structure.
A brief white flash means the block just sent a message.

**Simulated handoff:** the arm picks up block5, the inchworm and block run the UART handshake, and the arm places it. Block5 should end up green, and the terminal prints each step (`COMM: 0xFA ...`, `COMM: 0xFB ...`, `COMM STATES: {...}`).

```powershell
python scripts/demo_comm_mujoco.py
```

**UDP mirror of real blocks:** listens on UDP port 5005 for state reports from physical Picos and recolours the matching blocks. `--self-test` sends fake Pico traffic so you can try it without hardware. Block5 cycles grey → yellow → blue → green.

```powershell
python scripts/udp_receiving_mode.py --self-test   # no hardware
python scripts/udp_receiving_mode.py --port 5005   # real Picos on the same network
```
