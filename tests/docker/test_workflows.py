"""Check the Docker wrappers, launchers and compose files on the host, with a stub docker and no GPU."""
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]


class Workflows(unittest.TestCase):
    """Run the wrappers in a fixture checkout against a stub docker that logs its calls."""

    def setUp(self):
        """Copy docker/ into a fixture checkout with stand-in files and put the stub docker on PATH.

        The stub logs every call, answers `inspect` (EXISTING set: the container exists; it is
        printed as whether it runs, and EXISTING_ENV as its environment) and runs the real `docker compose config`.
        """
        self.tmp = tempfile.TemporaryDirectory(prefix='golem test ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(REPO / 'docker', self.root / 'docker', ignore=shutil.ignore_patterns('.env', '__pycache__'))
        for name in ('unitree_sdk2_python/setup.py', *self.H12_MODEL, *self.G1_MODEL,
                     'CL_isaaclab_sim/sim_main.py', 'golem_robocasa/golem_sim.py',
                     'core_ws/src/magpie_msgs/package.xml', 'core_ws/src/custom_ros_messages/package.xml',
                     'core_ws/src/livox_ros_driver2/package_ROS2.xml', 'core_ws/cyclonedds.xml',
                     'core_ws/src/golem_bringup/package.xml'):
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('fixture')
        for name in ('CL_Assets/graspgenx/assets/magpie', 'CL_Assets/graspgenx/assets/meshes/magpie',
                     'tools'):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        docker = self.bin / 'docker'
        docker.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['CALLS'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1] == 'inspect':
    if os.environ.get('EXISTING'):
        env = 'Config.Env' in ' '.join(sys.argv)
        print(os.environ.get('EXISTING_ENV', 'ROS_DOMAIN_ID=1') if env else os.environ['EXISTING'])
    else:
        sys.exit(1)
if 'config' in sys.argv:
    os.execv('/usr/bin/docker', ['docker'] + sys.argv[1:])
''')
        docker.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('GOLEM_', 'ROS_', 'G1_'))}
        self.env.update(PATH=str(self.bin) + ':' + os.environ['PATH'], CALLS=str(self.root / 'calls'), DISPLAY='')
        # The host's own CPUs must not change what a test sees; the pinning tests turn it on.
        self.env['GOLEM_CPU_PINNING'] = '0'
        # Nor the host's platform: every test runs the Linux path but the Mac ones, which
        # set GOLEM_PLATFORM=mac.
        self.env['GOLEM_PLATFORM'] = 'linux'

    def run_script(self, path, *args, **env):
        """Run a script of the fixture checkout with `env` added to the environment."""
        return subprocess.run(['bash', str(self.root / path), *args], cwd='/tmp',
                              env=dict(self.env, **env), text=True, capture_output=True)

    def calls(self):
        """Return the stub docker's calls so far, each as its argument list."""
        p = self.root / 'calls'
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def test_pull_refreshes_upstream_base_without_pulling_local_child_base(self):
        """--pull refreshes the upstream base image but not golem_base, the local base of the child image."""
        r = self.run_script('docker/scripts/docker_build.sh', '--pull', '--no-cache', 'robocasa')
        self.assertEqual(r.returncode, 0, r.stderr)
        builds = [c for c in self.calls() if 'build' in c]
        self.assertEqual(len(builds), 2)
        self.assertIn('--pull', builds[0])
        self.assertNotIn('--pull', builds[1])
        self.assertTrue(all('--no-cache' in c for c in builds))

    def test_run_never_force_removes_existing_container(self):
        """docker_run.sh without --restart never force-removes a container."""
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', '--headless')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(any(c[:2] == ['rm', '-f'] for c in self.calls()))

    def test_zero_with_leading_zeros_is_rejected(self):
        """ROS_DOMAIN_ID=00, domain 0 spelled with a leading zero, is refused for a sim."""
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', ROS_DOMAIN_ID='00')
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(any('run' in c for c in self.calls()))

    def test_missing_source_fails_before_container_creation(self):
        """A missing sim source fails, naming the file, before any container is created."""
        (self.root / 'golem_robocasa/golem_sim.py').unlink()
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('golem_sim.py', r.stderr)
        self.assertFalse(any('run' in c for c in self.calls()))

    def test_isaac_launcher_forwards_options_without_a_terminal(self):
        """launch_isaac.sh forwards --task and the options after --, adds --headless, and passes the domain."""
        interpreter = self.root / 'isaac lab/_isaac_sim/python.sh'
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text("#!/usr/bin/env python3\nimport json, os, sys\nprint(json.dumps({'args':sys.argv[1:],'domain':os.environ['ROS_DOMAIN_ID']}))\n")
        interpreter.chmod(0o755)
        # mkdir and ln are stubbed so that the launcher's compatibility symlink touches nothing on the host.
        for tool in ('mkdir', 'ln'):
            stub = self.bin / tool
            stub.write_text('#!/bin/sh\nexit 0\n')
            stub.chmod(0o755)
        r = self.run_script('docker/scripts/launch_isaac.sh', '--task', 'custom', '--',
                            '--rendering_mode', 'balanced', ROS_DOMAIN_ID='7',
                            ISAACLAB_PATH=str(interpreter.parent.parent))
        self.assertEqual(r.returncode, 0, r.stderr)
        result = json.loads(r.stdout.splitlines()[-1])
        self.assertEqual(result['domain'], '7')
        self.assertIn('--headless', result['args'])
        self.assertEqual(result['args'][-2:], ['--rendering_mode', 'balanced'])
        self.assertEqual(result['args'][result['args'].index('--task') + 1], 'custom')

    def test_lfs_pointer_is_not_accepted_as_an_asset(self):
        """A Git LFS pointer in place of a required file is refused, naming LFS."""
        asset = self.root / 'golem_robocasa/golem_sim.py'
        asset.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:123\nsize 10\n')
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('LFS', r.stderr)
        self.assertFalse(any('run' in c for c in self.calls()))

    def test_ros_checks_h12_model_for_both_robots(self):
        """Every ros container, whatever GOLEM_ROBOT, refuses missing or LFS-pointer H1-2 model files; the sim needs none of them."""
        # golem_ros2_models installs both robots' models in every ros container; the sims
        # read none of CL_Assets/ros_assets.
        for name in self.H12_MODEL:
            for label, content in (('missing', None), ('LFS pointer', self.LFS_POINTER)):
                for robot in ('h12', 'g1'):
                    with self.subTest(label, name=name, robot=robot):
                        (self.root / 'calls').unlink(missing_ok=True)
                        path = self.root / name
                        if content is None:
                            path.unlink()
                        else:
                            path.write_text(content)
                        try:
                            r = self.run_script('docker/scripts/docker_run.sh', 'ros',
                                                GOLEM_ROBOT=robot)
                        finally:
                            path.write_text('fixture')
                        self.assertNotEqual(r.returncode, 0)
                        reported = name if content or name.endswith(('.urdf', '.srdf')) \
                            else str(Path(name).parent)
                        self.assertIn(reported, r.stderr)
                        self.assertIn(self.LFS_HINT, r.stderr)
                        self.assertFalse(self.compose_calls())
        shutil.rmtree(self.root / 'CL_Assets/ros_assets')
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa')
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_shell_domain_overrides_env_file(self):
        """A ROS_DOMAIN_ID in the shell wins over docker/.env's."""
        (self.root / 'docker/.env').write_text('ROS_DOMAIN_ID=0\n')
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', ROS_DOMAIN_ID='7')
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_headless_compose_has_no_desktop_mounts_and_uses_asset_override(self):
        """The headless robocasa service mounts no X11 files and mounts GOLEM_ASSETS_DIR without creating it."""
        assets = self.root / 'external assets'
        assets.mkdir()
        r = subprocess.run(['/usr/bin/docker', 'compose', '--env-file', '/dev/null', '-f',
                            str(self.root / 'docker/docker-compose.yml'), '--profile', 'robocasa',
                            'config', '--format', 'json'], env=dict(self.env, GOLEM_ASSETS_DIR=str(assets)),
                           text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        service = json.loads(r.stdout)['services']['robocasa']
        mounts = {v['target']: v for v in service['volumes']}
        self.assertNotIn('/root/.Xauthority', mounts)
        self.assertNotIn('/tmp/.X11-unix', mounts)
        self.assertEqual(mounts['/home/code/CL_Assets']['source'], str(assets))
        self.assertFalse(mounts['/home/code/CL_Assets'].get('bind', {}).get('create_host_path', False))

    def test_stack_warms_ros_before_starting_pair(self):
        """docker_stack.sh builds the ros container once before it starts both services together."""
        r = self.run_script('docker/scripts/docker_stack.sh', 'up', 'robocasa', '--headless')
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self.calls()
        warm = next(i for i, c in enumerate(calls) if 'run' in c and '/bin/true' in c)
        start = next(i for i, c in enumerate(calls) if 'up' in c)
        self.assertLess(warm, start)
        self.assertIn('ros', calls[start])
        self.assertIn('robocasa', calls[start])

    def test_existing_container_requires_explicit_restart(self):
        """An existing container refuses a new run without --restart and is not removed."""
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', EXISTING='true')
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(any(c[0] == 'rm' or 'run' in c for c in self.calls()))

    def test_explicit_restart_removes_only_selected_container(self):
        """--restart removes only the selected service's container."""
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', '--restart', EXISTING='true')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(['rm', '-f', 'golem_sim_robocasa'], self.calls())

    def test_asset_and_cache_paths_with_spaces(self):
        """Asset and cache directories with spaces in their paths work, and the Isaac cache goes under GOLEM_CACHE_DIR."""
        assets = self.root / 'asset disk'
        shutil.copytree(self.root / 'CL_Assets', assets)
        cache = self.root / 'cache disk'
        r = self.run_script('docker/scripts/docker_run.sh', 'isaac', '--headless',
                            GOLEM_ASSETS_DIR=str(assets), GOLEM_CACHE_DIR=str(cache))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((cache / 'isaac/nvidia').is_dir())
        self.assertFalse((self.root / 'CL_isaaclab_sim/.isaac_cache').exists())

    def test_runtime_sim_domain_guard_applies_without_wrapper(self):
        """runtime_common.sh's validate_sim_domain refuses domain 0 and invalid domains in the container too."""
        script = self.root / 'docker/scripts/runtime_common.sh'
        for domain in ('0', '00', '-1', '233', 'invalid'):
            with self.subTest(domain=domain):
                r = subprocess.run(['bash', '-c', 'source "$1"; validate_sim_domain', 'bash', str(script)],
                                   env=dict(self.env, ROS_DOMAIN_ID=domain), capture_output=True)
                self.assertNotEqual(r.returncode, 0)

    def test_stack_restart_replaces_single_service_containers(self):
        """docker_stack.sh restart removes both single-service containers before it starts the pair."""
        r = self.run_script('docker/scripts/docker_stack.sh', 'restart', 'robocasa', EXISTING='true')
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self.calls()
        for name in ('golem_ros', 'golem_sim_robocasa'):
            self.assertIn(['rm', '-f', name], calls)
        first_run = next(i for i, c in enumerate(calls) if 'run' in c)
        self.assertTrue(all(i < first_run for i, c in enumerate(calls) if c[:2] == ['rm', '-f']))

    def test_stack_stop_does_not_require_display_or_mounted_assets(self):
        """docker_stack.sh stop needs neither a display nor the mounted assets, and starts nothing."""
        shutil.rmtree(self.root / 'CL_Assets')
        r = self.run_script('docker/scripts/docker_stack.sh', 'stop', 'robocasa', GOLEM_DISPLAY='gui')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(any('run' in c or 'up' in c for c in self.calls()))

    # every way to end an existing ros container: script, arguments, docker's subcommand
    ENDS_ROS = (('docker/scripts/docker_stack.sh', ('stop', 'robocasa'), 'stop'),
                ('docker/scripts/docker_stack.sh', ('restart', 'robocasa'), 'rm'),
                ('docker/scripts/docker_run.sh', ('ros', '--restart'), 'rm'))

    def test_a_running_domain0_container_ends_only_after_a_yes(self):
        """SAFETY: from a simulation domain's shell, no wrapper ends the real robot's container unasked.

        An environment without ROS_DOMAIN_ID is domain 0 too.
        """
        for script, args, verb in self.ENDS_ROS:
            for env in ('PATH=/bin\nROS_DOMAIN_ID=0', 'PATH=/bin'):
                for reply in ('n\n', '', 'y\n'):
                    with self.subTest(args=args, env=env, reply=reply):
                        (self.root / 'calls').unlink(missing_ok=True)
                        # a second y for docker_stack.sh's simulator, which the stub gives the same environment
                        r = self.run_with_input(script, *args, stdin=reply * 2, EXISTING='true', EXISTING_ENV=env)
                        self.assertIn('golem_ros is running on domain 0', r.stderr)
                        self.assertEqual(r.returncode == 0, reply == 'y\n', r.stderr)
                        self.assertEqual(any(c[0] == verb for c in self.calls()), reply == 'y\n')

    def test_no_prompt_for_simulation_or_stopped_containers(self):
        """A container on a simulation domain, or one that no longer runs, ends without a question."""
        for script, args, verb in self.ENDS_ROS:
            for running, env in (('true', 'ROS_DOMAIN_ID=42'), ('false', 'ROS_DOMAIN_ID=0')):
                with self.subTest(args=args, running=running, env=env):
                    (self.root / 'calls').unlink(missing_ok=True)
                    r = self.run_with_input(script, *args, EXISTING=running, EXISTING_ENV=env)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertNotIn('REAL ROBOT', r.stderr)
                    self.assertTrue(any(c[0] == verb for c in self.calls()))

    # The CL_Assets/g1 files the wrappers check: every ros container builds both robots'
    # models (golem_ros2_models), so setUp gives every fixture them; the G1 sim reads the MJCF.
    G1_XML = 'CL_Assets/g1/g1_description/g1_29dof_with_hand_rev_1_0.xml'
    G1_MESH = 'CL_Assets/g1/g1_description/meshes/pelvis.STL'
    G1_MODEL = (
        'CL_Assets/g1/g1_description/g1_29dof_with_hand_rev_1_0.urdf', G1_XML, G1_MESH,
        'CL_Assets/g1/g1_sphere.urdf', 'CL_Assets/g1/g1_sphere_collision.srdf',
        'CL_Assets/g1/LICENSE.unitree_ros',
    )
    # The CL_Assets files of the H1-2 that golem_ros2_models installs in every ros container.
    H12_MODEL = (
        'CL_Assets/ros_assets/h1_2_magpie.urdf', 'CL_Assets/ros_assets/h1_2_magpie_sphere.urdf',
        'CL_Assets/ros_assets/h1_2_magpie_sphere_collision.srdf',
        'CL_Assets/meshes/h1_2/pelvis.STL', 'CL_Assets/meshes/magpie/mount.stl',
    )
    LFS_HINT = 'lfs pull'
    LFS_POINTER = 'version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n'

    def overlay(self):
        """Return the fixture's G1 compose overlay path."""
        return str(self.root / 'docker/docker-compose.g1.yml')

    @staticmethod
    def compose_files(argv):
        """Return the -f files of a compose call."""
        return [b for a, b in zip(argv, argv[1:]) if a == '-f']

    def compose_calls(self):
        """Return the stub's compose calls."""
        return [c for c in self.calls() if c[0] == 'compose']

    def run_calls(self):
        """Return the stub's compose run calls."""
        return [c for c in self.calls() if c[0] == 'compose' and 'run' in c]

    def run_with_input(self, path, *args, stdin='', **env):
        """Run a script of the fixture checkout with `stdin` as its input."""
        return subprocess.run(['bash', str(self.root / path), *args], cwd='/tmp', input=stdin,
                              env=dict(self.env, **env), text=True, capture_output=True)

    def test_default_robot_compose_unchanged(self):
        """With no robot selected the run uses the base compose file alone; sims print robot: h12, ros prints no robot."""
        base = ['compose', '--env-file', '/dev/null', '-f', str(self.root / 'docker/docker-compose.yml')]
        for service, name in (('robocasa', 'golem_sim_robocasa'), ('ros', 'golem_ros')):
            with self.subTest(service=service):
                r = self.run_script('docker/scripts/docker_run.sh', service)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.run_calls()[-1], base + ['run', '--rm', '--name', name, service])
                self.assertFalse(any(self.overlay() in c for c in self.calls()))
                if service == 'ros':
                    self.assertNotIn('robot:', r.stderr)
                else:
                    self.assertIn('robot: h12', r.stderr)

    def test_g1_flag_adds_overlay(self):
        """--g1 adds the G1 compose overlay to the sim's run and prints robot: g1 once."""
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', '--g1')
        self.assertEqual(r.returncode, 0, r.stderr)
        run = self.run_calls()[-1]
        self.assertIn(self.overlay(), self.compose_files(run))
        self.assertEqual(run[run.index('run'):], ['run', '--rm', '--name', 'golem_sim_robocasa', 'robocasa'])
        self.assertEqual(r.stderr.count('robot: g1'), 1)

    def test_robot_flags_are_stripped_wherever_they_appear(self):
        """A robot flag anywhere in the arguments selects the robot and is not passed on to the container."""
        cases = (
            (('robocasa', '--g1', '--headless'), 'g1', ['launch_robocasa.sh', '--headless']),
            (('robocasa', '--headless', '--g1'), 'g1', ['launch_robocasa.sh', '--headless']),
            (('--g1', 'robocasa', '--headless'), 'g1', ['launch_robocasa.sh', '--headless']),
            (('robocasa', '--h12', '--headless'), 'h12', ['launch_robocasa.sh', '--headless']),
        )
        for args, robot, tail in cases:
            with self.subTest(args=args):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_script('docker/scripts/docker_run.sh', *args)
                self.assertEqual(r.returncode, 0, r.stderr)
                run = self.run_calls()[-1]
                self.assertEqual(self.overlay() in self.compose_files(run), robot == 'g1')
                got = run[len(run) - len(tail):]
                self.assertTrue(got[0].endswith(tail[0]), run)
                self.assertEqual(got[1:], tail[1:])
                self.assertFalse({'--g1', '--h12'} & set(run), run)

    def test_ros_rejects_robot_flags(self):
        """docker_run.sh ros refuses --g1 and --h12 anywhere in its arguments."""
        for args in (('ros', '--g1'), ('--g1', 'ros'), ('ros', '--h12'), ('ros', 'bash', '--g1')):
            with self.subTest(args=args):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_script('docker/scripts/docker_run.sh', *args)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('takes no --', r.stderr)
                self.assertFalse(self.compose_calls())

    def test_robot_flag_composes_with_restart_in_either_order(self):
        """--g1 and --restart work together in either order."""
        for args in (('robocasa', '--g1', '--restart'), ('robocasa', '--restart', '--g1')):
            with self.subTest(args=args):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_script('docker/scripts/docker_run.sh', *args, EXISTING='true')
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn(['rm', '-f', 'golem_sim_robocasa'], self.calls())
                self.assertIn(self.overlay(), self.compose_files(self.run_calls()[-1]))

    def test_quoted_command_containing_robot_flag_is_left_alone(self):
        """A robot flag inside a quoted container command is passed on unchanged and selects nothing."""
        r = self.run_script('docker/scripts/docker_run.sh', 'ros', 'bash', '-lc', 'echo --g1')
        self.assertEqual(r.returncode, 0, r.stderr)
        run = self.run_calls()[-1]
        self.assertEqual(run[-3:], ['bash', '-lc', 'echo --g1'])
        self.assertNotIn(self.overlay(), self.compose_files(run))

    def test_robot_precedence_flag_over_shell_over_env_file(self):
        """The robot is the flag, else the shell's GOLEM_ROBOT, else docker/.env's, case-insensitively."""
        (self.root / 'docker/.env').write_text('GOLEM_ROBOT=g1\n')
        cases = (
            ((), {}, True),                                   # .env alone
            ((), {'GOLEM_ROBOT': 'h12'}, False),              # shell beats .env
            (('--h12',), {}, False),                          # flag beats .env
            (('--h12',), {'GOLEM_ROBOT': 'g1'}, False),       # flag beats shell
            (('--g1',), {'GOLEM_ROBOT': 'h12'}, True),        # flag beats shell
            ((), {'GOLEM_ROBOT': 'G1'}, True),                # case-insensitive
        )
        for args, env, g1 in cases:
            with self.subTest(args=args, env=env):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', *args, **env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.overlay() in self.compose_files(self.run_calls()[-1]), g1)
                self.assertIn('robot: g1' if g1 else 'robot: h12', r.stderr)

    def test_env_robot_g1_adds_overlay_for_sim_only(self):
        """GOLEM_ROBOT=g1 in docker/.env adds the overlay to the sim's run and not to ros's."""
        (self.root / 'docker/.env').write_text('GOLEM_ROBOT=g1\n')
        r = self.run_script('docker/scripts/docker_run.sh', 'robocasa')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(self.overlay(), self.compose_files(self.run_calls()[-1]))
        r = self.run_script('docker/scripts/docker_run.sh', 'ros')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(self.overlay(), self.compose_files(self.run_calls()[-1]))

    def test_invalid_or_conflicting_robot_is_rejected(self):
        """An unknown GOLEM_ROBOT, or both robot flags, is refused before compose runs."""
        for args, env in ((('robocasa',), {'GOLEM_ROBOT': 'h1'}),
                          (('robocasa', '--g1', '--h12'), {})):
            with self.subTest(args=args, env=env):
                r = self.run_script('docker/scripts/docker_run.sh', *args, **env)
                self.assertNotEqual(r.returncode, 0)
                self.assertFalse(self.compose_calls())

    def install_copy(self, name):
        """Copy a file of the real checkout into the fixture."""
        dest = self.root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / name, dest)

    def run_sim_test(self, out, script):
        """Source tests/sim/common.sh, run `script`, then its EXIT cleanup, under the stub docker."""
        return subprocess.run(['bash', '-c', f'set -eo pipefail; source "$1"; {script}',
                               'bash', str(self.root / 'tests/sim/common.sh')], cwd='/tmp',
                              env=dict(self.env, OUT=str(out)), text=True, capture_output=True)

    def test_sim_test_setup_for_g1_cleans_up_containers(self):
        """sim_test_setup for the G1 adds the G1 overlay to every run, removes every container the test's runs create on exit, and records the robot in run.json."""
        self.install_copy('tests/sim/common.sh')
        out = self.root / 'g1 out'
        r = self.run_sim_test(out, 'sim_test_setup g1 g1 t bringup arm 195')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((out / 'cyclonedds_local.xml').exists())
        # Every container the G1 test's runs create is removed on exit, the build's too.
        removed = next(c for c in self.calls() if c[:2] == ['rm', '-f'])
        self.assertTrue(any(n.endswith('-ros-build') for n in removed), removed)
        self.assertTrue(any(n.startswith('golem-g1-bringup-195-') for n in removed), removed)
        self.assertEqual(json.loads((out / 'run.json').read_text())['robot'], 'g1')
        self.assertTrue(all(self.overlay() in self.compose_files(c) for c in self.run_calls()))

    def test_sim_test_setup_runs_the_h12_without_the_g1_overlay(self):
        """sim_test_setup for the H1-2 uses no G1 overlay, even with GOLEM_ROBOT=g1 in docker/.env, and mounts the tests read-only."""
        # A G1 selection left in docker/.env must not reach an H1-2 run.
        (self.root / 'docker/.env').write_text('GOLEM_ROBOT=g1\n')
        self.install_copy('tests/sim/common.sh')
        out = self.root / 'sim out'
        r = self.run_sim_test(out, 'sim_test_setup h12 sim t stack-h12 stack 199')
        self.assertEqual(r.returncode, 0, r.stderr)
        removed = next(c for c in self.calls() if c[:2] == ['rm', '-f'])
        self.assertTrue(any(n.startswith('golem-sim-stack-h12-199-') for n in removed), removed)
        self.assertTrue(self.run_calls())
        self.assertFalse(any(self.overlay() in self.compose_files(c) for c in self.calls()))
        self.assertEqual(json.loads((out / 'run.json').read_text())['robot'], 'h12')
        compose = (out / 'test_compose.yml').read_text()
        self.assertIn('target: /home/code/tests/g1, read_only: true', compose)
        self.assertIn('target: /home/code/tests/sim, read_only: true', compose)
        self.assertIn(str(self.root / 'container_cache/sim_tests/build'), compose)

    def hybrid_sysfs(self):
        """Write a fake sysfs of a hybrid CPU (P-cores 0-15, E-cores 16-27); return its root."""
        sysfs = self.root / 'sysfs'
        for path, cpus in (('sys/devices/cpu_core/cpus', '0-15'), ('sys/devices/cpu_atom/cpus', '16-27'),
                           ('sys/devices/system/cpu/online', '0-27')):
            (sysfs / path).parent.mkdir(parents=True, exist_ok=True)
            (sysfs / path).write_text(cpus + '\n')
        return str(sysfs)

    def pin_overlays(self, argv):
        """Return the names of the CPU pinning overlays among a compose call's -f files."""
        return sorted(Path(f).name for f in self.compose_files(argv) if 'cpus' in Path(f).name)

    def test_wrappers_pin_robocasa_and_ros_on_a_hybrid_cpu(self):
        """docker_run.sh robocasa and ros and docker_stack.sh up robocasa add both pinning overlays to every compose call."""
        pinned = ['docker-compose.cpus-ros.yml', 'docker-compose.cpus-sim.yml']
        env = dict(GOLEM_CPU_PINNING='1', GOLEM_SYSFS_ROOT=self.hybrid_sysfs())
        for args in (('docker/scripts/docker_run.sh', 'robocasa', '--headless'),
                     ('docker/scripts/docker_run.sh', 'ros'),
                     ('docker/scripts/docker_stack.sh', 'up', 'robocasa', '--headless'),
                     ('docker/scripts/docker_stack.sh', 'restart', 'robocasa', '--g1', '--headless')):
            with self.subTest(args=args):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_script(*args, **env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn('cpus: sim 0-15, ros 16-27', r.stderr)
                calls = [c for c in self.compose_calls() if 'config' not in c]
                self.assertTrue(calls)
                for call in calls:
                    self.assertEqual(self.pin_overlays(call), pinned, call)

    def test_wrappers_do_not_pin_isaac_or_domain_zero(self):
        """The Isaac simulator and the real robots' domain 0 get no pinning overlay."""
        env = dict(GOLEM_CPU_PINNING='1', GOLEM_SYSFS_ROOT=self.hybrid_sysfs())
        cases = ((('docker/scripts/docker_run.sh', 'isaac', '--headless'), {}, ''),
                 (('docker/scripts/docker_stack.sh', 'up', 'isaac', '--headless'), {}, ''),
                 (('docker/scripts/docker_run.sh', 'ros'), {'ROS_DOMAIN_ID': '0'}, 'y\n'))
        for args, extra, stdin in cases:
            with self.subTest(args=args):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_with_input(*args, stdin=stdin, **env, **extra)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertNotIn('sim 0-15', r.stderr)
                calls = [c for c in self.compose_calls() if 'config' not in c]
                self.assertTrue(calls)
                self.assertEqual([self.pin_overlays(c) for c in calls], [[]] * len(calls))

    def test_domain_zero_refuses_an_explicit_ros_cpuset_before_any_container(self):
        """docker_run.sh ros on domain 0 with GOLEM_ROS_CPUSET fails, naming the knob, before the prompt and any container."""
        r = self.run_with_input('docker/scripts/docker_run.sh', 'ros', stdin='y\n', ROS_DOMAIN_ID='0',
                                GOLEM_CPU_PINNING='1', GOLEM_ROS_CPUSET='16-27', GOLEM_SYSFS_ROOT=self.hybrid_sysfs())
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('GOLEM_ROS_CPUSET', r.stderr)
        self.assertNotIn('Proceed? [y/N]', r.stderr)
        self.assertFalse(self.run_calls())

    def test_sim_test_setup_pins_both_containers(self):
        """sim_test_setup adds the pinning overlays, so every container of a closed-loop test is pinned."""
        self.install_copy('tests/sim/common.sh')
        out = self.root / 'pinned out'
        r = subprocess.run(['bash', '-c', 'set -eo pipefail; source "$1"; sim_test_setup h12 sim t pin pin 199; '
                            'sim_test_build_ros', 'bash', str(self.root / 'tests/sim/common.sh')], cwd='/tmp',
                           env=dict(self.env, OUT=str(out), GOLEM_CPU_PINNING='1',
                                    GOLEM_SYSFS_ROOT=self.hybrid_sysfs()), text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        runs = self.run_calls()
        self.assertTrue(runs)
        for call in runs:
            self.assertEqual(self.pin_overlays(call), ['docker-compose.cpus-ros.yml', 'docker-compose.cpus-sim.yml'])

    def test_sim_test_setup_refuses_domain_zero_and_unknown_robots(self):
        """sim_test_setup exits 2 for domain 0 or an unknown robot, before compose runs."""
        self.install_copy('tests/sim/common.sh')
        for n, (script, domain) in enumerate((('sim_test_setup h12 sim t stack-h12 stack 199', '0'),
                                             ('sim_test_setup h1 sim t stack-h1 stack 199', None))):
            with self.subTest(script=script, domain=domain):
                (self.root / 'calls').unlink(missing_ok=True)
                env = {} if domain is None else {'ROS_DOMAIN_ID': domain}
                r = subprocess.run(['bash', '-c', f'set -eo pipefail; source "$1"; {script}',
                                    'bash', str(self.root / 'tests/sim/common.sh')], cwd='/tmp',
                                   env=dict(self.env, OUT=str(self.root / f'out {n}'), **env),
                                   text=True, capture_output=True)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertFalse(self.compose_calls())

    def test_sim_test_start_sim_gives_each_robot_its_knobs(self):
        """sim_test_start_sim passes each robot's own knobs, and prepares the H1-2 sim's messages."""
        # Only the G1 overlay passes GOLEM_CMD_TIMEOUT through from the shell, so only the
        # G1's run blanks it; either sim reads an empty one as its default.
        self.install_copy('tests/sim/common.sh')
        for robot in ('h12', 'g1'):
            with self.subTest(robot=robot):
                (self.root / 'calls').unlink(missing_ok=True)
                # The stub sim never comes up, so start_sim stops the run.
                self.run_sim_test(self.root / f'{robot} out', f'sim_test_setup {robot} sim t stack-{robot} stack 199; '
                                  'SIM_ENV=(-e GOLEM_SIM_RATE=2); sim_test_start_sim x.py "${SIM_ENV[@]}"')
                run = next(c for c in self.run_calls() if '-d' in c)
                env = [b for a, b in zip(run, run[1:]) if a == '-e']
                self.assertIn(f'GOLEM_ROBOT={robot}', env)
                self.assertIn('GOLEM_SIM_RATE=2', env)
                self.assertEqual('GOLEM_CMD_TIMEOUT=' in env, robot == 'g1')
                self.assertFalse(any(e.startswith('GOLEM_CMD_TIMEOUT') for e in env if e != 'GOLEM_CMD_TIMEOUT='))
                self.assertEqual('GOLEM_LIDAR_SELF_FILTER=' in env, robot == 'h12')
                self.assertEqual(self.overlay() in self.compose_files(run), robot == 'g1')
                self.assertIn('/home/code/tests/sim/x.py sim --out /out', run[-1])
                # The H1-2 sim imports magpie_msgs, which launch_robocasa.sh builds into msgs_ws.
                prepares = 'GOLEM_PREPARE_ONLY=1 /home/code/h12_sim_scripts/launch_robocasa.sh' in run[-1]
                self.assertEqual(prepares, robot == 'h12')
                self.assertEqual('source /home/code/msgs_ws/install/setup.bash' in run[-1], robot == 'h12')

    def test_stack_wrappers_ignore_golem_robot(self):
        """The H1-2 test wrappers run the H1-2 even with GOLEM_ROBOT=g1 in docker/.env."""
        # A G1 selection left in docker/.env must not reach the H1-2 test wrappers.
        (self.root / 'docker/.env').write_text('GOLEM_ROBOT=g1\n')
        for name in ('tests/stack/run.sh', 'tests/robocasa/run_in_container.sh'):
            dest = self.root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, dest)
        cases = (('tests/stack/run.sh', ('robocasa', 'arms')), ('tests/robocasa/run_in_container.sh', ()))
        for name, args in cases:
            with self.subTest(wrapper=name):
                (self.root / 'calls').unlink(missing_ok=True)
                self.run_script(name, *args)
                # Reaching compose without the overlay proves the H1-2 was selected.
                self.assertTrue(self.run_calls(), f'{name} never reached its compose run')
                self.assertFalse(any(self.overlay() in c for c in self.calls()))

    def test_g1_sim_checks_its_model_files(self):
        """The G1 sim refuses a missing or LFS-pointer MJCF and missing or LFS-pointer meshes, naming them."""
        meshes = str(Path(self.G1_MESH).parent)
        cases = (('missing', self.G1_XML, None, self.G1_XML),
                 ('no meshes', self.G1_MESH, None, meshes),
                 ('LFS pointer', self.G1_XML, self.LFS_POINTER, self.G1_XML),
                 ('LFS pointer', self.G1_MESH, self.LFS_POINTER, self.G1_MESH))
        for label, name, content, reported in cases:
            with self.subTest(label, name=name):
                (self.root / 'calls').unlink(missing_ok=True)
                path = self.root / name
                if content is None:
                    path.unlink()
                else:
                    path.write_text(content)
                try:
                    r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', '--g1')
                finally:
                    path.write_text('fixture')
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(reported, r.stderr)
                self.assertIn(self.LFS_HINT, r.stderr)
                self.assertFalse(self.compose_calls())

    def test_no_container_needs_the_leg_policies(self):
        """No wrapper checks the leg policies: golem_lowerbody_rl installs its own weights."""
        # The fixture has no core_ws/src/golem_lowerbody_rl at all.
        self.assertFalse((self.root / 'core_ws/src/golem_lowerbody_rl').exists())
        for profile, args in (('ros', ()), ('robocasa', ('--g1',)), ('robocasa', ('--h12',))):
            with self.subTest(profile=profile, args=args):
                (self.root / 'calls').unlink(missing_ok=True)
                r = self.run_script('docker/scripts/docker_run.sh', profile, *args)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertTrue(self.run_calls())

    def test_h12_sim_ignores_missing_g1_model(self):
        """The H1-2 sim runs without CL_Assets/g1."""
        shutil.rmtree(self.root / 'CL_Assets/g1')
        for args in ((), ('--h12',)):
            with self.subTest(args=args):
                r = self.run_script('docker/scripts/docker_run.sh', 'robocasa', *args)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertTrue(self.run_calls())

    def test_ros_checks_g1_model_for_both_robots(self):
        """Every ros container, whatever GOLEM_ROBOT, refuses a missing or LFS-pointer G1 sphere model."""
        # golem_ros2_models installs both robots' models in every ros container.
        sphere = 'CL_Assets/g1/g1_sphere.urdf'
        for label, content in (('missing', None), ('LFS pointer', self.LFS_POINTER)):
            for robot in ('h12', 'g1'):
                with self.subTest(label, robot=robot):
                    (self.root / 'calls').unlink(missing_ok=True)
                    path = self.root / sphere
                    if content is None:
                        path.unlink()
                    else:
                        path.write_text(content)
                    try:
                        r = self.run_script('docker/scripts/docker_run.sh', 'ros', GOLEM_ROBOT=robot)
                    finally:
                        path.write_text('fixture')
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(sphere, r.stderr)
                    self.assertIn(self.LFS_HINT, r.stderr)
                    self.assertFalse(self.compose_calls())
        r = self.run_script('docker/scripts/docker_run.sh', 'ros', GOLEM_ROBOT='h12')
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_g1_rejected_with_isaac(self):
        """The G1 is refused with the Isaac sim, before compose runs."""
        cases = (
            ('docker/scripts/docker_run.sh', ('isaac', '--g1'), {}),
            ('docker/scripts/docker_run.sh', ('isaac',), {'GOLEM_ROBOT': 'g1'}),
            ('docker/scripts/docker_stack.sh', ('up', 'isaac', '--g1'), {}),
        )
        for path, args, env in cases:
            with self.subTest(path=path, args=args, env=env):
                r = self.run_script(path, *args, **env)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('G1', r.stderr)
                self.assertFalse(self.compose_calls())

    def domain0_prompt(self, r):
        """Return the domain-0 confirmation the wrapper printed, from its first line to the question."""
        start = 'Domain 0 is the REAL ROBOT bus.'
        self.assertIn(start, r.stderr)
        prompt = r.stderr[r.stderr.index(start):]
        self.assertIn('Proceed? [y/N]', prompt)
        return prompt[:prompt.index('Proceed? [y/N]')]

    def test_domain0_needs_no_interface(self):
        """Domain 0 asks for confirmation for ros only, without naming an interface; the sims refuse it outright."""
        r = self.run_with_input('docker/scripts/docker_run.sh', 'ros', stdin='n\n', ROS_DOMAIN_ID='0')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('Real-robot launch cancelled', r.stderr)
        prompt = self.domain0_prompt(r)
        self.assertNotIn('interface', prompt)
        r = self.run_with_input('docker/scripts/docker_run.sh', 'ros', stdin='y\n', ROS_DOMAIN_ID='0')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(self.overlay(), self.compose_files(self.run_calls()[-1]))
        for script, args in (('docker/scripts/docker_run.sh', ('robocasa',)),
                             ('docker/scripts/docker_run.sh', ('robocasa', '--g1')),
                             ('docker/scripts/docker_stack.sh', ('up', 'robocasa', '--g1'))):
            with self.subTest(script=script, args=args):
                r = self.run_with_input(script, *args, stdin='y\n', ROS_DOMAIN_ID='0')
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('reserved for the real robot', r.stderr)

    def install_env_recording_docker(self):
        """Make the stub docker also log the GOLEM_ROBOT and GOLEM_BRINGUP_LAUNCH of each call."""
        docker = self.bin / 'docker'
        docker.write_text(docker.read_text().replace(
            "if sys.argv[1] == 'inspect':",
            "with open(os.environ['CALLS'] + '.env', 'a') as f:\n"
            "    f.write(json.dumps({k: os.environ.get(k) for k in ('GOLEM_ROBOT',"
            " 'GOLEM_BRINGUP_LAUNCH')}) + '\\n')\n"
            "if sys.argv[1] == 'inspect':", 1))

    def stack_up_env(self):
        """Return the environment the stack's `up` call was made with."""
        calls = self.calls()
        envs = [json.loads(x) for x in (self.root / 'calls.env').read_text().splitlines()]
        return envs[next(i for i, c in enumerate(calls) if 'up' in c)]

    def test_stack_g1_selects_the_g1_sim_launch(self):
        """docker_stack.sh up --g1 uses the overlay throughout and starts g1_sim.launch.py."""
        self.install_env_recording_docker()
        r = self.run_script('docker/scripts/docker_stack.sh', 'up', 'robocasa', '--g1', '--headless')
        self.assertEqual(r.returncode, 0, r.stderr)
        for call in self.compose_calls():
            self.assertIn(self.overlay(), self.compose_files(call))
        self.assertEqual(self.stack_up_env(), {'GOLEM_ROBOT': 'g1',
                                               'GOLEM_BRINGUP_LAUNCH': 'g1_sim.launch.py'})
        self.assertEqual(r.stderr.count('robot: g1'), 1)

    def mac_overlay(self):
        """Return the fixture's Mac compose overlay path."""
        return str(self.root / 'docker/docker-compose.mac.yml')

    def test_linux_never_adds_the_mac_overlay(self):
        """On Linux no wrapper adds docker-compose.mac.yml."""
        for args in (('docker/scripts/docker_run.sh', 'robocasa'), ('docker/scripts/docker_run.sh', 'ros'),
                     ('docker/scripts/docker_stack.sh', 'up', 'robocasa', '--headless'),
                     ('docker/scripts/docker_build.sh', 'robocasa', 'ros')):
            with self.subTest(args=args):
                r = self.run_script(*args)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertFalse(any(self.mac_overlay() in c for c in self.calls()))

    def test_mac_adds_the_mac_overlay_to_every_compose_call(self):
        """On the Mac every compose call of docker_run.sh carries docker-compose.mac.yml, after the base file."""
        for service in ('robocasa', 'ros'):
            with self.subTest(service=service):
                r = self.run_script('docker/scripts/docker_run.sh', service, GOLEM_PLATFORM='mac')
                self.assertEqual(r.returncode, 0, r.stderr)
                files = self.compose_files(self.run_calls()[-1])
                self.assertEqual(files[:2], [str(self.root / 'docker/docker-compose.yml'), self.mac_overlay()])

    def test_mac_detected_from_the_host(self):
        """Without GOLEM_PLATFORM the wrappers pick mac on Darwin arm64 and linux elsewhere."""
        uname = self.bin / 'uname'
        uname.write_text('#!/bin/sh\ncase "$1" in -s) echo "$FAKE_S";; -m) echo "$FAKE_M";; esac\n')
        uname.chmod(0o755)
        env = {k: v for k, v in self.env.items() if k != 'GOLEM_PLATFORM'}
        for system, machine, mac in (('Darwin', 'arm64', True), ('Darwin', 'x86_64', False),
                                     ('Linux', 'x86_64', False), ('Linux', 'aarch64', False)):
            with self.subTest(system=system, machine=machine):
                (self.root / 'calls').unlink(missing_ok=True)
                r = subprocess.run(['bash', str(self.root / 'docker/scripts/docker_run.sh'), 'ros'],
                                   cwd='/tmp', env=dict(env, FAKE_S=system, FAKE_M=machine),
                                   text=True, capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.mac_overlay() in self.compose_files(self.run_calls()[-1]), mac)

    def test_mac_refuses_isaac(self):
        """The Mac refuses the Isaac sim in every wrapper, before compose or a build runs."""
        for args in (('docker/scripts/docker_run.sh', 'isaac'),
                     ('docker/scripts/docker_stack.sh', 'up', 'isaac', '--headless'),
                     ('docker/scripts/docker_build.sh', 'isaac')):
            with self.subTest(args=args):
                r = self.run_script(*args, GOLEM_PLATFORM='mac')
                self.assertNotEqual(r.returncode, 0)
                self.assertIn('Isaac', r.stderr)
                self.assertFalse(self.calls())

    def test_mac_builds_the_arm64_base_and_no_isaac(self):
        """docker_build.sh on the Mac builds golem_base:arm64 from docker/mac/ and, by default, robocasa and ros only."""
        r = self.run_script('docker/scripts/docker_build.sh', GOLEM_PLATFORM='mac')
        self.assertEqual(r.returncode, 0, r.stderr)
        builds = [c for c in self.calls() if 'build' in c]
        self.assertIn('linux/arm64', builds[0])
        self.assertIn('golem_base:arm64', builds[0])
        self.assertIn('docker/mac/BaseDockerfile', builds[0])
        self.assertEqual(builds[-1][-2:], ['robocasa', 'ros'])
        self.assertIn(self.mac_overlay(), self.compose_files(builds[-1]))

    def test_mac_stack_starts_the_mac_bringups(self):
        """docker_stack.sh on the Mac starts h12_mac_sim.launch.py, or g1_mac_sim.launch.py with --g1."""
        self.install_env_recording_docker()
        for flag, robot in (('--h12', 'h12'), ('--g1', 'g1')):
            with self.subTest(robot=robot):
                for name in ('calls', 'calls.env'):
                    (self.root / name).unlink(missing_ok=True)
                r = self.run_script('docker/scripts/docker_stack.sh', 'up', 'robocasa', flag,
                                    GOLEM_PLATFORM='mac', GOLEM_BRINGUP_LAUNCH='h12_sim.launch.py')
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.stack_up_env(), {'GOLEM_ROBOT': robot,
                                                       'GOLEM_BRINGUP_LAUNCH': f'{robot}_mac_sim.launch.py'})
                for call in self.compose_calls():
                    self.assertIn(self.mac_overlay(), self.compose_files(call))

    def test_bad_platform_is_refused(self):
        """A GOLEM_PLATFORM other than linux or mac is refused before compose runs."""
        r = self.run_script('docker/scripts/docker_run.sh', 'ros', GOLEM_PLATFORM='windows')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('GOLEM_PLATFORM must be linux or mac', r.stderr)
        self.assertFalse(self.calls())

    def test_stack_g1_overrides_leftover_bringup_selection(self):
        """--g1 starts g1_sim.launch.py even when the shell and docker/.env name the H1-2's launch."""
        self.install_env_recording_docker()
        (self.root / 'docker/.env').write_text('GOLEM_BRINGUP_LAUNCH=h12_sim.launch.py\n')
        r = self.run_script('docker/scripts/docker_stack.sh', 'up', 'robocasa', '--g1', '--headless',
                            GOLEM_BRINGUP_LAUNCH='h12_sim.launch.py')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.stack_up_env(), {'GOLEM_ROBOT': 'g1',
                                               'GOLEM_BRINGUP_LAUNCH': 'g1_sim.launch.py'})

    def test_stack_default_robot_leaves_bringup_to_compose_defaults(self):
        """Without a robot the stack uses no overlay and leaves the bringup to the compose default."""
        self.install_env_recording_docker()
        r = self.run_script('docker/scripts/docker_stack.sh', 'up', 'robocasa', '--headless')
        self.assertEqual(r.returncode, 0, r.stderr)
        for call in self.compose_calls():
            self.assertNotIn(self.overlay(), self.compose_files(call))
        self.assertEqual(self.stack_up_env(), {'GOLEM_ROBOT': 'h12', 'GOLEM_BRINGUP_LAUNCH': None})

    def test_stack_stop_and_logs_do_not_need_the_robot_selection(self):
        """docker_stack.sh stop and logs work with an invalid GOLEM_ROBOT."""
        (self.root / 'docker/.env').write_text('GOLEM_ROBOT=nonsense\n')
        for action in ('stop', 'logs'):
            with self.subTest(action=action):
                r = self.run_script('docker/scripts/docker_stack.sh', action, 'robocasa')
                self.assertEqual(r.returncode, 0, r.stderr)

    def compose_config(self, *files, profile, **env):
        """Return the services of the real `docker compose config` of the fixture's compose files."""
        r = subprocess.run(['/usr/bin/docker', 'compose', '--env-file', '/dev/null',
                            *[a for f in files for a in ('-f', str(self.root / 'docker' / f))],
                            '--profile', profile, 'config', '--format', 'json'],
                           env=dict(self.env, **env), text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)['services']

    def test_base_robocasa_service_has_no_cmd_timeout(self):
        """The base robocasa service passes neither GOLEM_CMD_TIMEOUT nor GOLEM_ROBOT."""
        # The H1-2 sim keeps its own default; only the G1 overlay passes the knob.
        env = self.compose_config('docker-compose.yml', profile='robocasa')['robocasa']['environment']
        self.assertNotIn('GOLEM_CMD_TIMEOUT', env)
        self.assertNotIn('GOLEM_ROBOT', env)

    def test_base_robocasa_service_passes_rate_and_lidar_knobs_empty(self):
        """The base robocasa service passes the rate and lidar self-filter knobs, empty unless set."""
        # Empty: the sim's own defaults (real time, self-filter on).
        env = self.compose_config('docker-compose.yml', profile='robocasa')['robocasa']['environment']
        for key in ('GOLEM_SIM_RATE', 'GOLEM_LIDAR_SELF_FILTER'):
            self.assertEqual(env[key], '', key)
        env = self.compose_config('docker-compose.yml', profile='robocasa',
                                  GOLEM_SIM_RATE='2')['robocasa']['environment']
        self.assertEqual(env['GOLEM_SIM_RATE'], '2')

    def test_robocasa_service_keeps_the_images_egl_and_its_gpu(self):
        """The robocasa service runs on the NVIDIA runtime and leaves MUJOCO_GL to the image's egl, whatever the shell says."""
        # The sims render through EGL on the GPU and stop at start otherwise.
        service = self.compose_config('docker-compose.yml', profile='robocasa', MUJOCO_GL='glfw')['robocasa']
        self.assertEqual(service['runtime'], 'nvidia')
        self.assertEqual(service['environment']['NVIDIA_VISIBLE_DEVICES'], 'all')
        self.assertNotIn('MUJOCO_GL', service['environment'])

    def test_robocasa_service_passes_the_sim_rate_empty_unless_set(self):
        """The robocasa service passes GOLEM_SIM_RATE, empty (the sims' real time) unless set."""
        env = self.compose_config('docker-compose.yml', profile='robocasa')['robocasa']['environment']
        self.assertEqual(env['GOLEM_SIM_RATE'], '')
        env = self.compose_config('docker-compose.yml', profile='robocasa', GOLEM_SIM_RATE='max')['robocasa']['environment']
        self.assertEqual(env['GOLEM_SIM_RATE'], 'max')

    def test_closed_loop_tests_forward_the_sim_rate_from_the_shell(self):
        """Every closed-loop test script hands GOLEM_SIM_RATE to sim_test_shell_knobs (the shell's value, never docker/.env's)."""
        for script in ('tests/sim/test_sim_stack.sh', 'tests/sim/test_lmg_explore.sh', 'tests/g1/test_sim_bringup.sh',
                       'tests/g1/test_sim_nav.sh', 'tests/g1/test_sim_explore.sh'):
            with self.subTest(script=script):
                text = (REPO / script).read_text()
                calls = re.findall(r'^\s*sim_test_shell_knobs ((?:[^\n]*\\\n)*[^\n]*)', text, re.M)
                self.assertTrue(calls, script)
                for call in calls:
                    self.assertIn('GOLEM_SIM_RATE', call.split(), call)
                self.assertLess(text.index('sim_test_shell_knobs '), text.index('sim_test_setup '))

    def test_stack_tests_run_the_sim_at_real_time(self):
        """tests/stack/run.sh clears GOLEM_SIM_RATE for its containers: its checks are gates at real time."""
        self.assertIn('-e GOLEM_SIM_RATE=)', (REPO / 'tests/stack/run.sh').read_text())

    def test_g1_overlay_compose_contents(self):
        """The G1 overlay sets GOLEM_ROBOT=g1 and the G1 sim knobs, empty, and touches neither ros nor the policy."""
        services = self.compose_config('docker-compose.yml', 'docker-compose.g1.yml', profile='robocasa')
        sim = services['robocasa']['environment']
        self.assertEqual(sim['GOLEM_ROBOT'], 'g1')
        # Empty: the sim's own defaults (g1_sensors.py), e.g. camera scale 0.5.
        for key in ('GOLEM_CMD_TIMEOUT', 'GOLEM_LIDAR', 'GOLEM_LIDAR_POINTS', 'GOLEM_LIDAR_HZ',
                    'GOLEM_CAMERA_HZ', 'GOLEM_CAMERA_SCALE'):
            self.assertEqual(sim[key], '', key)
        self.assertNotIn('G1_DDS_INTERFACE', sim)
        self.assertNotIn('GOLEM_ARM_SDK_TIMEOUT', sim)
        overlay = (self.root / 'docker/docker-compose.g1.yml').read_text()
        self.assertNotIn('ros:', overlay)
        self.assertNotIn('cyclonedds_local.xml', overlay)
        self.assertNotIn('homie', overlay)
        self.assertNotIn('/home/code/tools', overlay)
        self.assertFalse([v for v in services['robocasa']['volumes'] if 'homie' in v['source']])
        # The G1's model comes from the base file's CL_Assets mount.
        mounts = {v['target']: v['source'] for v in services['robocasa']['volumes']}
        self.assertEqual(mounts['/home/code/CL_Assets'], str(self.root / 'CL_Assets'))
        self.assertFalse([s for s in mounts.values() if 'third_party' in s])

    def test_claude_login_outlives_the_ros_container(self):
        """Claude's whole configuration directory is a host directory under the cache, made before the start for this user only."""
        ros = self.compose_config('docker-compose.yml', profile='ros', GOLEM_CACHE_DIR='/cache')['ros']
        target = ros['environment']['CLAUDE_CONFIG_DIR']
        self.assertEqual([v['source'] for v in ros['volumes'] if v['target'] == target], ['/cache/claude'])
        cache = self.root / 'a cache'
        for _ in range(2):   # the second start keeps what the first one saved
            r = self.run_script('docker/scripts/docker_run.sh', 'ros', GOLEM_CACHE_DIR=str(cache))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((cache / 'claude').stat().st_mode & 0o777, 0o700)
            (cache / 'claude/login').touch()
        self.assertTrue((cache / 'claude/login').exists())

    def test_base_ros_service_mounts_both_robots(self):
        """The base ros service mounts tools/ read-only, without creating it, and no policy; nor does the sim."""
        # Every ros container, the H1-2's included, runs either robot's bringup: tools/ comes
        # from the base file, and the leg policies from golem_lowerbody_rl's install.
        ros = self.compose_config('docker-compose.yml', profile='ros')['ros']
        mounts = {v['target']: v for v in ros['volumes']}
        tools = mounts['/home/code/tools']
        self.assertEqual(tools['source'], str(self.root / 'tools'))
        self.assertTrue(tools['read_only'])
        self.assertFalse(tools.get('bind', {}).get('create_host_path', False))
        self.assertNotIn('GOLEM_ROBOT', ros['environment'])
        sim = self.compose_config('docker-compose.yml', profile='robocasa')['robocasa']
        for service in (ros, sim):
            self.assertFalse([v for v in service['volumes'] if 'homie' in v['source']])

    def test_stack_compose_bringup_defaults_and_overrides(self):
        """The stack overlay starts h12_sim.launch.py by default and the launch GOLEM_BRINGUP_LAUNCH names."""
        files = ('docker-compose.yml', 'docker-compose.stack.yml')
        ros = self.compose_config(*files, profile='ros')['ros']
        self.assertEqual(ros['environment']['GOLEM_ROBOT'], 'h12')
        self.assertEqual(ros['command'][1:5], ['ros2', 'launch', 'golem_bringup', 'h12_sim.launch.py'])
        ros = self.compose_config(*files, profile='ros', GOLEM_ROBOT='g1',
                                  GOLEM_BRINGUP_LAUNCH='g1_sim.launch.py')['ros']
        self.assertEqual(ros['environment']['GOLEM_ROBOT'], 'g1')
        self.assertEqual(ros['command'][1:5], ['ros2', 'launch', 'golem_bringup', 'g1_sim.launch.py'])


if __name__ == '__main__':
    unittest.main()
