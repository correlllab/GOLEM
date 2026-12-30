#!/usr/bin/env bash
# Shared host-side helpers for the wrappers (docker_build.sh, docker_run.sh,
# docker_stack.sh). Sourced, not run.
#
# Environment read:
#   ROS_DOMAIN_ID      0..232, 1 when unset; 0 is the real robots' bus
#   GOLEM_ROBOT        h12 (default) or g1, for the simulator services
#   GOLEM_ASSETS_DIR   host CL_Assets (default: the checkout's)
#   GOLEM_CACHE_DIR    host cache root (default: the checkout's container_cache)
#   GOLEM_DISPLAY      auto (default), gui or headless
#   DISPLAY, XAUTHORITY  the X server for gui mode
#   GOLEM_CPU_PINNING  1 (default) or 0: 0 pins no container, explicit lists too
#   GOLEM_SIM_CPUSET, GOLEM_ROS_CPUSET  CPUs the robocasa and ros containers may
#                      use, as docker's --cpuset-cpus lists (0-15, 0,2,4-5);
#                      default on a hybrid CPU: the performance cores for the
#                      sim and the efficiency cores for ros; unset otherwise
#   GOLEM_SYSFS_ROOT   prefix of the /sys files configure_cpus reads (default
#                      empty; the host-script tests set it)
#   GOLEM_PLATFORM     linux or mac (default: mac on Darwin arm64, else linux);
#                      mac runs the arm64 images of docker/mac/ (docs/MAC.md)
#   docker/.env        any of the above; exported shell values win
# Globals set: GOLEM_ROOT, COMPOSE (the docker compose command line, extended
# by configure_platform, configure_robot, configure_display and
# configure_cpus), GOLEM_PLATFORM, ENV_FILE,
# ROBOT_FLAG, WRAPPER_ARGS; GOLEM_SIM_CPUSET and GOLEM_ROS_CPUSET are set or
# unset by configure_cpus.
# Every check fails through fail(): an "ERROR:" line on stderr and exit 1.
GOLEM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

# Print an error and exit 1.
fail() { echo "ERROR: $*" >&2; exit 1; }
# Fail unless file $1 exists and is not a Git LFS pointer.
require_file() {
    [ -f "$1" ] || fail "Missing $1. Initialize submodules and fetch Git LFS assets (see docs/SETUP.md)."
    local first_line
    IFS= read -r first_line < "$1" || true
    [ "$first_line" != 'version https://git-lfs.github.com/spec/v1' ] || fail "$1 is a Git LFS pointer; fetch its LFS contents before launching."
}
# Fail unless directory $1 exists.
require_dir() { [ -d "$1" ] || fail "Missing mount directory: $1"; }

# Load docker/.env, resolve the mount roots and the domain, and start the
# compose command line. Changes into the checkout.
load_config() {
    cd "$GOLEM_ROOT"
    # Values exported in the shell win over docker/.env, as in Compose: save
    # them, source the file, then restore them.
    local saved_env
    saved_env=$(export -p | sed 's/^declare -x /export /')
    if [ -f docker/.env ]; then
        set -a
        source docker/.env
        set +a
        eval "$saved_env"
    fi
    export GOLEM_ASSETS_DIR="${GOLEM_ASSETS_DIR:-$GOLEM_ROOT/CL_Assets}"
    export GOLEM_CACHE_DIR="${GOLEM_CACHE_DIR:-$GOLEM_ROOT/container_cache}"
    # Relative paths are relative to the checkout.
    case "$GOLEM_ASSETS_DIR" in /*) ;; *) GOLEM_ASSETS_DIR="$GOLEM_ROOT/$GOLEM_ASSETS_DIR";; esac
    case "$GOLEM_CACHE_DIR" in /*) ;; *) GOLEM_CACHE_DIR="$GOLEM_ROOT/$GOLEM_CACHE_DIR";; esac
    # The domain: at most three decimal digits, read base 10 (bash would read
    # 08 as invalid octal), at most 232. 00 is domain 0.
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-1}"
    case "$ROS_DOMAIN_ID" in ''|*[!0-9]*) fail 'ROS_DOMAIN_ID must be an integer from 0 to 232.';; esac
    [ "${#ROS_DOMAIN_ID}" -le 3 ] || fail 'ROS_DOMAIN_ID must be from 0 to 232.'
    ROS_DOMAIN_ID=$((10#$ROS_DOMAIN_ID))
    [ "$ROS_DOMAIN_ID" -le 232 ] || fail 'ROS_DOMAIN_ID must be from 0 to 232.'
    # Compose gets the same env file explicitly (/dev/null when there is none).
    ENV_FILE="$GOLEM_ROOT/docker/.env"
    [ -f "$ENV_FILE" ] || ENV_FILE=/dev/null
    COMPOSE=(docker compose --env-file "$ENV_FILE" -f "$GOLEM_ROOT/docker/docker-compose.yml")
    configure_platform
}

# Select the host platform and export it as GOLEM_PLATFORM: the shell's or
# docker/.env's GOLEM_PLATFORM, else mac on Darwin arm64 (Apple Silicon), else
# linux. linux leaves COMPOSE as load_config made it (the x86 / NVIDIA images).
# mac adds docker-compose.mac.yml (the arm64 images of docker/mac/, no NVIDIA
# runtime, the sims on CPU rendering) and exports headless unless GOLEM_DISPLAY
# is set (there is no X server). Called by load_config.
configure_platform() {
    local platform=${GOLEM_PLATFORM:-}
    if [ -z "$platform" ]; then
        if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then platform=mac; else platform=linux; fi
    fi
    case "$platform" in
        linux) ;;
        mac)
            COMPOSE+=(-f "$GOLEM_ROOT/docker/docker-compose.mac.yml")
            export GOLEM_DISPLAY="${GOLEM_DISPLAY:-headless}"
            ;;
        *) fail "GOLEM_PLATFORM must be linux or mac, not '$platform'.";;
    esac
    export GOLEM_PLATFORM=$platform
}

# Fail unless $1 is a service: robocasa, ros or isaac (not isaac on the Mac,
# which has no NVIDIA GPU). Call it after load_config.
validate_service() {
    case "$1" in
        robocasa|ros|isaac) ;;
        *) fail "Unknown service '$1'; use robocasa, ros, or isaac.";;
    esac
    [ "$1" != isaac ] || [ "${GOLEM_PLATFORM:-linux}" != mac ] || fail 'The Isaac simulator needs an NVIDIA GPU and does not run on the Mac; use robocasa.'
}

# Split the robot selectors --g1 / --h12 out of the arguments, wherever they
# appear: ROBOT_FLAG is the selector (empty if none), WRAPPER_ARGS the rest.
# Fails on both selectors at once.
parse_robot_flags() {
    ROBOT_FLAG=
    WRAPPER_ARGS=()
    local arg
    for arg in "$@"; do
        case "$arg" in
            --g1|--h12)
                [ -z "$ROBOT_FLAG" ] || [ "$ROBOT_FLAG" = "${arg#--}" ] || fail 'Choose one robot: --g1 or --h12.'
                ROBOT_FLAG=${arg#--}
                ;;
            *) WRAPPER_ARGS+=("$arg");;
        esac
    done
}

# Select the robot of simulator service $1 and export it as GOLEM_ROBOT (h12 or
# g1): ROBOT_FLAG, else the shell's or docker/.env's GOLEM_ROBOT, else h12. The
# G1 adds docker-compose.g1.yml and runs only with RoboCasa. On the Mac it also
# exports the robot's GOLEM_LIDAR_POINTS default.
configure_robot() {
    local service=$1 robot
    robot=$(printf '%s' "${ROBOT_FLAG:-${GOLEM_ROBOT:-h12}}" | tr '[:upper:]' '[:lower:]')
    case "$robot" in
        h12) ;;
        g1)
            [ "$service" != isaac ] || fail 'G1 is not available with the Isaac simulator; use robocasa.'
            COMPOSE+=(-f "$GOLEM_ROOT/docker/docker-compose.g1.yml")
            ;;
        *) fail "GOLEM_ROBOT must be h12 or g1, not '$robot'.";;
    esac
    export GOLEM_ROBOT=$robot
    # The Mac casts the MID-360 on the CPU: fewer points than the real 20,000 a
    # frame keep the sim and the navigation stack at real time on an 8-core M3
    # (docs/MAC.md). A shell or docker/.env value wins.
    if [ "${GOLEM_PLATFORM:-linux}" = mac ]; then
        if [ "$robot" = g1 ]; then
            export GOLEM_LIDAR_POINTS=${GOLEM_LIDAR_POINTS:-10000}
        else
            export GOLEM_LIDAR_POINTS=${GOLEM_LIDAR_POINTS:-6000}
        fi
    fi
}

# SAFETY: domain 0 is the real robots' command bus. Refuse it for every service
# but the workspace container, and for that one ask on stdin. The prompt
# goes to stderr whether or not stdin is a terminal, so a log shows that
# domain 0 was confirmed.
check_domain() {
    if [ "$ROS_DOMAIN_ID" = 0 ]; then
        [ "$1" = ros ] || fail 'Domain 0 is reserved for the real robot.'
        local reply
        {
            echo 'Domain 0 is the REAL ROBOT bus.'
            printf 'Proceed? [y/N] '
        } >&2
        read -r reply
        case "$reply" in y|Y|yes|YES) ;; *) fail 'Real-robot launch cancelled.';; esac
    fi
}

# SAFETY: a running container on domain 0 may be the real robot's safety node and leg
# policy, whatever domain this shell selects. Ask on stdin before one of the containers
# named in the arguments is stopped or replaced; call it before touching any of them. The
# domain is read from the container; one that shows none counts as 0, ROS's default.
confirm_stopping() {
    local name domain reply
    for name in "$@"; do
        [ "$(docker inspect --type container -f '{{.State.Running}}' "$name" 2>/dev/null || true)" = true ] || continue
        domain=$(docker inspect --type container -f '{{range .Config.Env}}{{println .}}{{end}}' "$name" |
            sed -n 's/^ROS_DOMAIN_ID=//p')
        [[ ${domain:-0} =~ ^0+$ ]] || continue
        {
            echo "$name is running on domain 0, the REAL ROBOT bus. Stopping it can leave the robot"
            echo 'without its safety node and leg policy: support the robot first.'
            printf 'Stop it? [y/N] '
        } >&2
        read -r reply || true
        case "$reply" in y|Y|yes|YES) ;; *) fail "$name left running.";; esac
    done
}

# Resolve GOLEM_DISPLAY (auto: gui when DISPLAY is set) and, for gui, check
# the X socket and Xauthority file and add docker-compose.gui.yml; headless
# clears DISPLAY.
configure_display() {
    local mode=${GOLEM_DISPLAY:-auto}
    [ "$mode" != auto ] || { if [ -n "${DISPLAY:-}" ]; then mode=gui; else mode=headless; fi; }
    case "$mode" in
        headless) export DISPLAY= ;;
        gui)
            [ -n "${DISPLAY:-}" ] || fail 'GUI mode needs DISPLAY. Use GOLEM_DISPLAY=headless.'
            export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
            require_file "$XAUTHORITY"
            require_dir /tmp/.X11-unix
            COMPOSE+=(-f "$GOLEM_ROOT/docker/docker-compose.gui.yml")
            ;;
        *) fail 'GOLEM_DISPLAY must be auto, gui, or headless.';;
    esac
}

# Print the CPU numbers in the list $1 (docker's cpuset syntax: 0-3,8), one per
# line, and fail on any other syntax (an empty item, a trailing comma included).
# Ranges are capped at CPU 65535 so a typo cannot loop for long.
expand_cpu_list() {
    local items item
    # read drops a trailing empty field, so a trailing comma is refused here.
    [[ $1 != *, ]] || return 1
    IFS=, read -ra items <<< "$1"
    [ "${#items[@]}" -gt 0 ] || return 1
    for item in "${items[@]}"; do
        [[ $item =~ ^([0-9]+)(-([0-9]+))?$ ]] || return 1
        local lo=$((10#${BASH_REMATCH[1]})) hi=$((10#${BASH_REMATCH[3]:-${BASH_REMATCH[1]}}))
        { [ "$lo" -le "$hi" ] && [ "$hi" -le 65535 ]; } || return 1
        seq "$lo" "$hi"
    done
}

# Fail unless every CPU of list $2 is in the online list $3, naming its source
# $1: the knob that set it, or the sysfs file it was detected from.
check_cpuset() {
    local knob=$1 list=$2 online=$3 cpus cpu
    cpus=$(expand_cpu_list "$list") || fail "$knob='$list' is not a CPU list such as 0-15 or 0,2,4-5."
    [ -n "$online" ] || return 0
    online=" $(expand_cpu_list "$online" | tr '\n' ' ') "
    for cpu in $cpus; do
        case "$online" in
            *" $cpu "*) ;;
            *) fail "$knob='$list' names CPU $cpu, which is not online (online: ${online# }).";;
        esac
    done
}

# Choose the CPUs the simulator and ros containers are pinned to and export them
# as GOLEM_SIM_CPUSET and GOLEM_ROS_CPUSET, or unset them; add the compose
# overlay of each one that is set, so an unpinned run has no cpuset key. Then
# print `cpus: sim <list>, ros <list>` (or `cpus: not pinned`) on stderr.
#   - On a hybrid CPU (cpu_core and cpu_atom both in sysfs) the sim gets the
#     performance cores and ros the efficiency cores: the sim's physics thread
#     otherwise lands on an efficiency core about half the time.
#   - An explicit GOLEM_SIM_CPUSET or GOLEM_ROS_CPUSET wins over that detection
#     and pins without a hybrid CPU; GOLEM_CPU_PINNING=0 pins nothing at all.
#   - Every set list is checked against the online CPUs before any container
#     starts.
# SAFETY: domain 0 is the real robots' bus and pins nothing: the real G1's ros
# container keeps every core, so an explicit GOLEM_ROS_CPUSET there is refused,
# not applied. No simulator runs on domain 0.
# Call it after load_config, for the robocasa and ros services only (the Isaac
# simulator is not pinned); docker_run.sh calls it before check_domain's prompt.
configure_cpus() {
    local sim=${GOLEM_SIM_CPUSET:-} ros=${GOLEM_ROS_CPUSET:-}
    local sim_from=GOLEM_SIM_CPUSET ros_from=GOLEM_ROS_CPUSET
    local root=${GOLEM_SYSFS_ROOT:-} core atom online=''
    unset GOLEM_SIM_CPUSET GOLEM_ROS_CPUSET
    if [ "$ROS_DOMAIN_ID" = 0 ]; then
        [ -z "$ros" ] || fail "GOLEM_ROS_CPUSET='$ros' is set on domain 0, the real robot's bus, where the ros container keeps every core. Unset GOLEM_ROS_CPUSET."
        echo 'cpus: not pinned (domain 0)' >&2
        return 0
    fi
    case "${GOLEM_CPU_PINNING:-1}" in
        1) ;;
        0) echo 'cpus: not pinned (GOLEM_CPU_PINNING=0)' >&2; return 0;;
        *) fail "GOLEM_CPU_PINNING must be 0 or 1, not '$GOLEM_CPU_PINNING'.";;
    esac
    if [ -r "$root/sys/devices/cpu_core/cpus" ] && [ -r "$root/sys/devices/cpu_atom/cpus" ] \
            && IFS= read -r core < "$root/sys/devices/cpu_core/cpus" \
            && IFS= read -r atom < "$root/sys/devices/cpu_atom/cpus" \
            && [ -n "$core" ] && [ -n "$atom" ]; then
        # A detected list is checked as an explicit one is, named by its sysfs file.
        [ -n "$sim" ] || { sim=$core; sim_from='sysfs cpu_core/cpus (detected)'; }
        [ -n "$ros" ] || { ros=$atom; ros_from='sysfs cpu_atom/cpus (detected)'; }
    fi
    if [ -r "$root/sys/devices/system/cpu/online" ]; then
        IFS= read -r online < "$root/sys/devices/system/cpu/online" || online=''
    fi
    if [ -z "$sim$ros" ]; then
        echo 'cpus: not pinned' >&2
        return 0
    fi
    if [ -n "$sim" ]; then
        check_cpuset "$sim_from" "$sim" "$online"
        export GOLEM_SIM_CPUSET=$sim
        COMPOSE+=(-f "$GOLEM_ROOT/docker/docker-compose.cpus-sim.yml")
    fi
    if [ -n "$ros" ]; then
        check_cpuset "$ros_from" "$ros" "$online"
        export GOLEM_ROS_CPUSET=$ros
        COMPOSE+=(-f "$GOLEM_ROOT/docker/docker-compose.cpus-ros.yml")
    fi
    echo "cpus: sim ${sim:-all}, ros ${ros:-all}" >&2
}

# Fail unless the CL_Assets/g1 files service $1 reads exist and are not Git LFS
# pointers: the G1 sim builds its robot from the MJCF and URDF, and every ros
# container builds golem_ros2_models, which installs the G1's URDF, sphere
# model and SRDF. Other services read none.
require_g1_model() {
    local service=$1
    local g1="$GOLEM_ASSETS_DIR/g1"
    local hint="Fetch the G1 model: git -C $GOLEM_ASSETS_DIR lfs pull (CL_Assets is a submodule: git submodule update --init CL_Assets first)"
    local files first_line path
    case "$service" in
        robocasa) files=(g1_description/g1_29dof_with_hand_rev_1_0.urdf g1_description/g1_29dof_with_hand_rev_1_0.xml) ;;
        ros) files=(g1_description/g1_29dof_with_hand_rev_1_0.urdf g1_sphere.urdf g1_sphere_collision.srdf LICENSE.unitree_ros) ;;
        *) return 0 ;;
    esac
    files=("${files[@]/#/$g1/}")
    for path in "${files[@]}"; do
        [ -f "$path" ] || fail "Missing $path. $hint"
    done
    local meshes=("$g1"/g1_description/meshes/*.STL)
    [ -f "${meshes[0]}" ] || fail "No meshes in $g1/g1_description/meshes. $hint"
    for path in "${files[@]}" "${meshes[@]}"; do
        IFS= read -r first_line < "$path" || true
        [ "$first_line" != 'version https://git-lfs.github.com/spec/v1' ] || fail "$path is a Git LFS pointer. $hint"
    done
}

# Fail unless the H1-2 files golem_ros2_models installs in every ros container
# (its URDF, sphere model and SRDF, and the body and Magpie gripper meshes)
# exist and are not Git LFS pointers.
require_h12_model() {
    local hint="Fetch the H1-2 model: git -C $GOLEM_ASSETS_DIR lfs pull (CL_Assets is a submodule: git submodule update --init CL_Assets first)"
    local files=(h1_2_magpie.urdf h1_2_magpie_sphere.urdf h1_2_magpie_sphere_collision.srdf)
    local first_line path dir
    files=("${files[@]/#/$GOLEM_ASSETS_DIR/ros_assets/}")
    for path in "${files[@]}"; do
        [ -f "$path" ] || fail "Missing $path. $hint"
    done
    local meshes=()
    for dir in h1_2 magpie; do
        local found=("$GOLEM_ASSETS_DIR/meshes/$dir"/*.[sS][tT][lL])
        [ -f "${found[0]}" ] || fail "No meshes in $GOLEM_ASSETS_DIR/meshes/$dir. $hint"
        meshes+=("${found[@]}")
    done
    for path in "${files[@]}" "${meshes[@]}"; do
        IFS= read -r first_line < "$path" || true
        [ "$first_line" != 'version https://git-lfs.github.com/spec/v1' ] || fail "$path is a Git LFS pointer. $hint"
    done
}

# Check the bind sources service $1 needs, before any container starts, and
# create the cache directories it mounts (Compose never creates a bind source).
prepare_mounts() {
    local service=$1
    # The robot models each service reads.
    case "$service" in
        ros)
            require_h12_model
            require_g1_model ros
            ;;
        robocasa) [ "${GOLEM_ROBOT:-h12}" != g1 ] || require_g1_model robocasa ;;
    esac
    # The service's own sources and caches.
    case "$service" in
        isaac)
            require_file "$GOLEM_ROOT/CL_isaaclab_sim/sim_main.py"
            mkdir -p "$GOLEM_CACHE_DIR/isaac/ov" "$GOLEM_CACHE_DIR/isaac/nvidia" \
                     "$GOLEM_CACHE_DIR/isaac/local_share_ov" "$GOLEM_CACHE_DIR/isaac/isaacsim"
            ;;
        robocasa)
            require_file "$GOLEM_ROOT/golem_robocasa/golem_sim.py"
            require_file "$GOLEM_ROOT/core_ws/src/magpie_msgs/package.xml"
            require_file "$GOLEM_ROOT/core_ws/src/custom_ros_messages/package.xml"
            # Mount points of the two read-only package mounts inside msgs_ws.
            mkdir -p "$GOLEM_CACHE_DIR/msgs_ws/src/magpie_msgs" "$GOLEM_CACHE_DIR/msgs_ws/src/custom_ros_messages"
            ;;
        ros)
            require_file "$GOLEM_ROOT/core_ws/src/golem_bringup/package.xml"
            require_file "$GOLEM_ROOT/core_ws/cyclonedds.xml"
            require_dir "$GOLEM_ASSETS_DIR/graspgenx/assets/magpie"
            require_dir "$GOLEM_ASSETS_DIR/graspgenx/assets/meshes/magpie"
            # Claude Code's login, readable by the container's root and this user only.
            [ -d "$GOLEM_CACHE_DIR/claude" ] || mkdir -p -m 700 "$GOLEM_CACHE_DIR/claude"
            ;;
    esac
}

# Print the container name of service $1: golem_ros, or golem_sim_<service>.
container_name() {
    if [ "$1" = ros ]; then echo golem_ros; else echo "golem_sim_$1"; fi
}
