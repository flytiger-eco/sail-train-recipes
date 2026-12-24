# PhysX drop and contact regression

Use these checks to separate free fall, first contact and later trajectory differences in paired rigid-body drop recordings. Python 3.10+ and NumPy are sufficient. The synthetic unit tests exercise the checker on CPU. They do not launch PhysX or certify a device.

From the repository root, run

```bash
suite=best_practice/embodied_ai/tests/physx
python3 -B -m unittest discover -s "$suite" -p 'test_*.py'
python3 -B "$suite/check_physx.py" paired.npz --require-flight > report.json
```

For an acceptance run, set both tolerances **before** collecting results, using the downstream task requirements. For example, given two environment variables containing the approved limits, run

```bash
python3 -B "$suite/check_physx.py" paired.npz --require-flight \
  --max-mm "${POSITION_LIMIT_MM:?set a position limit}" \
  --max-deg "${ROTATION_LIMIT_DEG:?set a rotation limit}" > report.json
```

The exit code is 0 for the requested checks passing, 1 for a failed check and 2 for invalid input. A missing tolerance leaves that quantity diagnostic. Check the two limit fields in the output before interpreting a pass. Each layout reports its seed, first contact updates, first differing count update, reset equality, free-fall statistics, maximum position and rotation differences and final center difference. Position and angle limits apply to **all** recorded poses, including reset. Peak frame and body are zero-based and locate the largest center separation.

## Paired recording format

Use a numeric NumPy archive created with `numpy.savez`. No pickle or vendor files are required. Keep body order, scene, shape, material, mass, inertia, time step, solver, offsets, reset inputs and reporting filters fixed when recording both runs. Confirm these settings and the loaded physics backend separately. The compact arrays alone cannot prove identical authored inputs.

| Array | Shape | Meaning |
| --- | --- | --- |
| `seed` | (L,) | Distinct integer layout identifiers |
| `baseline_pose`, `candidate_pose` | (L, S, B, 7) | Reset followed by S−1 updates. XYZ position in meters and a unit quaternion in the same component order on both sides |
| `baseline_velocity`, `candidate_velocity` | (L, B, 6) | Reset linear velocity in m/s followed by angular velocity in rad/s |
| `baseline_counts`, `candidate_counts` | (L, W+S−1, B, B+1) | Nonnegative integer counts per update. The first B columns are symmetric body pairs with zero diagonal. The last column denotes ground |

W is the number of warmup updates before pose zero. Defaults are `--warmups 2 --hz 60 --gravity 9.81 --gravity-tol 0.0001`. Gravity and tolerance use m/s². Specify `--candidate PREFIX` to read a different candidate array prefix. Only use trusted recordings. Extra arrays are ignored.

- Each layout must report contact on both sides. First contact is the first nonempty count matrix, using one-based updates including warmups. The first update and the entire matrix at that update must match. Later count differences are reported separately.
- If neither run contacts during warmup, reset velocities and pre-contact poses must agree exactly, allowing opposite quaternion signs. With three or more pre-contact poses, the checker also requires zero horizontal motion and tests each body's time-mean downward acceleration from second differences. Both platforms are checked individually. Only use gravity-only drops with no drag, controller or horizontal velocity. A time mean can hide transient errors.
- A warmup collision can already change reset. Such layouts retain the reset difference and all pose metrics but contribute no free-fall evidence. `--require-flight` rejects archives without a qualifying control. Always inspect the number of controls.
- Equal counts can hide different contact points, forces and torques. Two runs can also agree on an incorrect result. Compare reported impulses and support bodies separately when contact response matters. This module does not validate camera output, friction accuracy or task success.

## Related upstream checks

In a prepared, isolated IsaacLab environment, use the project's own Kit-enabled test runner. The following selectors were identified in IsaacLab revision `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` under `source/isaaclab_physx/test/sensors/test_contact_sensor.py`. Verify the names against the installed version.

- `test_cube_stack_contact_filtering` and `test_nested_rigid_body_hierarchy` exercise force filtering and body association.
- `test_first_transition_with_aged_clock` and `test_lazy_sensor_reports_contact_loss` cover sensor state transitions.
- Run `test_sphere_contact_time[cuda-mesh]` separately for mesh timing. A plane control cannot cover the mesh path.

For PhysX tensor bindings, the mesh tests in `omni/ovruntime/source/omni.physx.tensors/tests/python/testContacts.py` include `test_rigid_contacts_gg`, `test_rigid_contact_matrix_gg` and `test_raw_contact_data_gg`. Keep the original assertions. Record the loaded plugin version, device, first attempt, skip reasons, overflow messages and final process status. A retry, a device error or a crash during teardown must remain visible even when a later assertion passes. These upstream checks need their native dependencies and are outside CPU discovery.
