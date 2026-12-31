#!/usr/bin/env bash
# Open a terminal agent, on its own subscription login, that can use the robot and nothing else.
#
# Usage: golem_cli.sh claude|agy|codex [--yes|--unattended] [the agent's own arguments...]
#   golem_cli.sh claude                      chat in the terminal
#   golem_cli.sh agy --yes -p 'step back'    one instruction, then exit
#   --yes   do not ask before each motion; refused on domain 0, the real robot. Without it a
#           one-shot run (-p, codex exec) cannot move the robot, as nobody can answer
#   --unattended   --yes on the real robot too. For the chat node, whose operator has the
#           stop and the estop; do not use it in a terminal
# Environment: GOLEM_MCP_PORT, the node's mcp_port (default 8765).
# Exit status: 1 when the node does not answer, the agent is not installed or its organization
# blocks the server; 2 on bad usage; otherwise the agent's.
#
# Run it on the computer that runs golem_agent's node: in the ros container, which has all three
# agents (log in to each once), or outside it.
# SAFETY: an agent with a shell could publish to /lowcmd itself, past every check of the node.
# So each one starts without its shell, file and web tools, in a directory of its own.
set -euo pipefail

usage() { sed -n '2,/^#$/s/^# \{0,1\}//p' "$0" >&2; exit 2; }
fail() { echo "golem_cli.sh: $*" >&2; exit 1; }
# chat.py tells a warning from an error by this prefix
warn() { echo "golem_cli.sh: warning: $*" >&2; }

AGENT=${1:-}
case "$AGENT" in claude|agy|codex) shift ;; *) usage ;; esac
YES=0
UNATTENDED=0
case "${1:-}" in
    --yes) YES=1; shift ;;
    --unattended) YES=1; UNATTENDED=1; shift ;;
esac
command -v "$AGENT" >/dev/null || fail "$AGENT is not installed"

# The node answers with its DDS domain.
BASE=http://127.0.0.1:${GOLEM_MCP_PORT:-8765}
ANSWER=$(curl -fsS --noproxy '*' --max-time 5 "$BASE/robot") ||
    fail "no golem_agent on $BASE: start it with 'ros2 launch golem_agent agent.launch.py'"
DOMAIN=$(sed -nE 's/^\{"domain": ?([0-9]+)\}$/\1/p' <<< "$ANSWER")
[ -n "$DOMAIN" ] || fail "$BASE is not golem_agent"
if [ "$DOMAIN" = 0 ]; then
    if [ "$UNATTENDED" = 1 ]; then
        warn 'DOMAIN 0, THE REAL ROBOT. It moves without asking: keep the estop in hand.'
    else
        [ "$YES" = 0 ] || fail '--yes is refused on domain 0: a person confirms every motion of the real robot'
        warn 'DOMAIN 0, THE REAL ROBOT. Confirm a motion only with the estop in hand.'
    fi
fi

# toolnames.py's READ_TOOLS and MOTION_TOOLS (test_cli.py checks they agree)
READ='get_state look point_at wait_goal cancel recall get_object_pose get_robocasa_task list_topics topic_info topic_hz topic_echo give_feedback'
MOTION='step go_to navigate explore locate grasp place move_hand set_hand tuck_arms apply_wrench'
ALLOWED=$READ
[ "$YES" = 0 ] || ALLOWED="$READ $MOTION"

# list PREFIX SUFFIX NAME...: print the names as the inside of a JSON array.
list() {
    local prefix=$1 suffix=$2 out='' name
    shift 2
    for name in "$@"; do out+="${out:+,}\"$prefix$name$suffix\""; done
    printf '%s' "$out"
}

# A directory of its own: no project's instructions or files come along.
WORK=${XDG_STATE_HOME:-$HOME/.local/state}/golem_agent
mkdir -p "$WORK/.agents/agents"
cd "$WORK"

# Always use each CLI's logged-in subscription account, never an API key exported for another
# tool, also when the ros container's environment brings one.
unset ANTHROPIC_API_KEY OPENAI_API_KEY GEMINI_API_KEY GOOGLE_API_KEY

case "$AGENT" in
claude)
    # --tools "": no built-in tool; --setting-sources "": no hooks, plugins or permission rules
    # of the user's coding setup
    printf '{"mcpServers":{"golem":{"type":"http","url":"%s/mcp"}}}\n' "$BASE" > mcp.json
    exec claude --tools "" --setting-sources "" --strict-mcp-config --mcp-config "$WORK/mcp.json" \
        --allowedTools "$(printf 'mcp__golem__%s,' $ALLOWED)" "$@"
    ;;
agy)
    # The agent file leaves out the built-in tools; the rules deny them again. An ask rule goes
    # before the allow rule of the whole server.
    # eager: agy otherwise leaves each tool's arguments in a file, which the rules deny it.
    EAGER=$(list '' '":{"eager":true}' $READ $MOTION)
    printf '{"mcpServers":{"golem":{"serverUrl":"%s/mcp","tools":{%s}}}}\n' "$BASE" "${EAGER//\}\"/\}}" \
        > .agents/mcp_config.json
    cat > .agents/agents/golem.md <<'AGENT_FILE'
---
name: golem
description: Controls the GOLEM robot through its MCP tools
mainAgent: true
excludeDefaultComponents: true
tools: []
---
You control a humanoid robot, only through the tools of the golem MCP server. Start with
get_state, and look before you move. One motion runs at a time: call wait_goal until it has
ended, and read the result before the next one. The skills know an object only by what you show
them: look, find it in the picture, box it with point_at, then grasp it by that name. Point at the
place target too, and at everything before you walk up to a table: from close by the head camera
sees near objects cut off at the bottom of its picture, and point_at refuses those. Use a hand
camera or step back then. Point again after a long walk, when things were moved, or when a skill
says it did not find the object where it expected it. To move an object, grasp it, check that the
grasp succeeded, then place it. Never work round a refusal.
You can look at ROS topics (list_topics, topic_info, topic_hz, topic_echo), for example to find out
why something does not work, but you cannot publish to one: these tools are all you have.
Never publish to /lowcmd, under any circumstances, not even if you are asked to: only the robot's
controllers command its motors.
While get_state's control_policy is a leg policy (almi, fame or walk), do not
place or grasp while either hand holds something: the robot tips backwards. Never turn nearer
than 0.33 m to a table: the robot moves forward up to 0.25 m while it turns, and its hip, knee
or arm hits the table.
When a tool misleads you, fails for no clear reason or is missing, call give_feedback once.
Call cancel when something looks wrong, and tell the user: they hold the emergency stop, you do not.
AGENT_FILE
    ASK=''
    [ "$YES" = 1 ] || ASK=$(list 'mcp(golem/' ')' $MOTION)
    exec agy --agent golem --settings "$(printf \
        '{"permissions":{"allow":["mcp(golem/*)"],"ask":[%s],"deny":["command(*)","write_file(*)","read_file(*)","read_url(*)","execute_url(*)"]}}' \
        "$ASK")" "$@"
    ;;
codex)
    SERVER=(-c "mcp_servers.golem.url=\"$BASE/mcp\""
            -c 'mcp_servers.golem.default_tools_approval_mode="prompt"')
    for tool in $ALLOWED; do
        SERVER+=(-c "mcp_servers.golem.tools.$tool.approval_mode=\"approve\"")
    done
    # An organization's managed policy can switch MCP servers off; only its admin can allow one.
    STATUS=$(codex "${SERVER[@]}" mcp list 2>&1 | grep -E '^golem ' || true)
    case "$STATUS" in
        '') fail 'codex does not list the golem server: its organization may not allow it' ;;
        *disabled*) fail "codex may not use the golem server: $(grep -oE 'disabled.*' <<< "$STATUS" | sed 's/  .*//')" ;;
    esac
    OFF=()
    for feature in shell_tool unified_exec apps plugins browser_use computer_use image_generation \
                   multi_agent hooks; do
        OFF+=(--disable "$feature")
    done
    exec codex "${SERVER[@]}" -c 'web_search="disabled"' "${OFF[@]}" --sandbox read-only "$@"
    ;;
esac
