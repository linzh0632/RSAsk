#!/usr/bin/env bash
# Start, stop or check RSAsk's two model services on the GPU server (written by
# Claude, AI). Each service runs in its own window of the tmux session "rsask" and
# appends what it prints to outputs/logs/<name>.log.
#
#   bash services/ctl.sh start    # start what is not running, then wait until both answer
#   bash services/ctl.sh stop     # stop both, which frees their GPUs
#   bash services/ctl.sh status
#
# The Mac runs these over ssh: python scripts/rsask.py up, down and status. Settings are
# environment variables; the defaults match docs/guide.md:
#   RSASK_CONDA_DIR      ~/miniforge3, which holds the envs sam3 and remotesam
#   RSASK_SAM3_GPU       0               RSASK_SAM3_PORT        8101
#   RSASK_REMOTESAM_GPU  1               RSASK_REMOTESAM_PORT   8102
#   RSASK_TMUX_SESSION   rsask           RSASK_START_TIMEOUT    300 seconds
# RSASK_REMOTESAM_DIR, if set, is passed on to the RemoteSAM service.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1 # the project root, where uvicorn finds services/

CONDA_DIR=${RSASK_CONDA_DIR:-$HOME/miniforge3}
SESSION=${RSASK_TMUX_SESSION:-rsask}
TIMEOUT=${RSASK_START_TIMEOUT:-300}
LOG_DIR=$PWD/outputs/logs
ME=$(id -un)

# name|conda env|GPU|port|app|FastAPI title, which tells what answers on a port
SERVICES=(
  "sam3|sam3|${RSASK_SAM3_GPU:-0}|${RSASK_SAM3_PORT:-8101}|services.sam3.app:app|RSAsk SAM 3 service"
  "remotesam|remotesam|${RSASK_REMOTESAM_GPU:-1}|${RSASK_REMOTESAM_PORT:-8102}|services.remotesam.app:app|RSAsk RemoteSAM service"
)

# The title of the FastAPI app answering on 127.0.0.1:$1; empty if nothing answers.
title_on() {
  curl -fsS -m 3 --noproxy '*' "http://127.0.0.1:$1/openapi.json" 2>/dev/null |
    grep -o '"title":"[^"]*"' | head -n 1 | cut -d '"' -f 4
}

# Whether anything listens on port $1, whoever owns it.
listening() {
  [[ -n $(ss -Hltn "sport = :$1" 2>/dev/null) ]]
}

# PIDs of this user's uvicorn serving app $1 on port $2. The pattern has to start with
# python, which leaves out the shell that tmux runs around it.
service_pids() {
  pgrep -u "$ME" -f "^[^ ]*python[^ ]* .*uvicorn $1 --host 127.0.0.1 --port $2( |$)"
}

running() {
  [[ -n $(service_pids "$1" "$2") ]]
}

# One line on how full GPU $1 is: the server is shared.
gpu_line() {
  local used total query=memory.used,memory.total
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  IFS=', ' read -r used total < <(
    nvidia-smi -i "$1" --query-gpu=$query --format=csv,noheader,nounits 2>/dev/null
  ) || return 0
  echo "  GPU $1：已用 $used / $total MiB"
}

start_one() { # name, conda env, GPU, port, app
  local name=$1 conda_env=$2 gpu=$3 port=$4 app=$5 python extra="" command
  python=$CONDA_DIR/envs/$conda_env/bin/python
  if [[ ! -x $python ]]; then
    echo "$name：找不到 $python（conda 装在别处就设 RSASK_CONDA_DIR）" >&2
    return 1
  fi
  mkdir -p "$LOG_DIR"
  echo "==== $(date '+%F %T') 启动：GPU $gpu，端口 $port" >>"$LOG_DIR/$name.log"
  # A tmux window gets the tmux server's environment, not this script's, so whatever
  # the service needs goes into the command itself.
  if [[ $name == remotesam && -n ${RSASK_REMOTESAM_DIR:-} ]]; then
    printf -v extra 'RSASK_REMOTESAM_DIR=%q ' "$RSASK_REMOTESAM_DIR"
  fi
  # tee -i: Ctrl+C in the window stops the service but not its log.
  printf -v command '%sCUDA_VISIBLE_DEVICES=%q PYTHONUNBUFFERED=1 %q -m uvicorn %q --host 127.0.0.1 --port %q 2>&1 | tee -ai %q' \
    "$extra" "$gpu" "$python" "$app" "$port" "$LOG_DIR/$name.log"
  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    tmux new-window -d -t "=$SESSION:" -n "$name" -c "$PWD" "$command"
  else
    tmux new-session -d -s "$SESSION" -n "$name" -c "$PWD" "$command"
  fi
}

wait_ready() { # name, port, app, title
  local name=$1 port=$2 app=$3 title=$4 waited=0
  while [[ $(title_on "$port") != "$title" ]]; do
    # A few seconds' grace: tmux starts the window in the background.
    if ((waited >= 4)) && ! running "$app" "$port"; then
      echo "$name：没起来。outputs/logs/$name.log 最后 30 行：" >&2
      tail -n 30 "$LOG_DIR/$name.log" >&2
      return 1
    fi
    if ((waited >= TIMEOUT)); then
      echo "$name：等了 $TIMEOUT 秒还没好，看 outputs/logs/$name.log" >&2
      return 1
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "$name：好了（端口 $port，等了 $waited 秒）"
}

cmd_start() {
  local spec name conda_env gpu port app title status=0 starting=()
  for spec in "${SERVICES[@]}"; do
    IFS='|' read -r name conda_env gpu port app title <<<"$spec"
    if [[ $(title_on "$port") == "$title" ]]; then
      echo "$name：已经在跑（端口 $port）"
    elif running "$app" "$port"; then
      echo "$name：正在启动（端口 $port）"
      starting+=("$spec")
    elif listening "$port"; then
      echo "$name：端口 $port 被别的程序占着：" >&2
      ss -Hltnp "sport = :$port" >&2
      status=1
    else
      gpu_line "$gpu"
      if start_one "$name" "$conda_env" "$gpu" "$port" "$app"; then
        echo "$name：启动中（GPU $gpu，端口 $port，日志 outputs/logs/$name.log）"
        starting+=("$spec")
      else
        status=1
      fi
    fi
  done
  # Both load at once, one per GPU; then wait for each.
  for spec in "${starting[@]}"; do
    IFS='|' read -r name conda_env gpu port app title <<<"$spec"
    wait_ready "$name" "$port" "$app" "$title" || status=1
  done
  return $status
}

stop_one() { # name, port, app
  local name=$1 port=$2 app=$3 pids waited=0
  pids=$(service_pids "$app" "$port")
  if [[ -z $pids ]]; then
    if listening "$port"; then
      echo "$name：没在跑；端口 $port 上是别的程序，没动它"
    else
      echo "$name：没在跑"
    fi
    tmux kill-window -t "=$SESSION:=$name" 2>/dev/null # a pane kept by remain-on-exit
    return 0
  fi
  # uvicorn shuts down cleanly on SIGTERM; one still loading its model exits once loaded.
  kill -TERM $pids 2>/dev/null
  while running "$app" "$port" && ((waited < 30)); do
    sleep 1
    waited=$((waited + 1))
  done
  if running "$app" "$port"; then
    kill -KILL $(service_pids "$app" "$port") 2>/dev/null
    sleep 1
  fi
  tmux kill-window -t "=$SESSION:=$name" 2>/dev/null
  if running "$app" "$port"; then
    echo "$name：停不下来（PID $(echo $(service_pids "$app" "$port"))）" >&2
    return 1
  fi
  echo "$name：停了（PID $(echo $pids)，用了 $waited 秒）"
}

cmd_stop() {
  local spec name conda_env gpu port app title status=0
  for spec in "${SERVICES[@]}"; do
    IFS='|' read -r name conda_env gpu port app title <<<"$spec"
    stop_one "$name" "$port" "$app" || status=1
  done
  for spec in "${SERVICES[@]}"; do
    IFS='|' read -r name conda_env gpu port app title <<<"$spec"
    gpu_line "$gpu"
  done
  return $status
}

cmd_status() {
  local spec name conda_env gpu port app title status=0
  for spec in "${SERVICES[@]}"; do
    IFS='|' read -r name conda_env gpu port app title <<<"$spec"
    if [[ $(title_on "$port") == "$title" ]]; then
      echo "$name：在跑（GPU $gpu，端口 $port，PID $(echo $(service_pids "$app" "$port"))）"
    elif running "$app" "$port"; then
      echo "$name：正在启动（端口 $port）"
      status=1
    elif listening "$port"; then
      echo "$name：没在跑；端口 $port 被别的程序占着"
      status=1
    else
      echo "$name：没在跑"
      status=1
    fi
    gpu_line "$gpu"
  done
  return $status
}

case ${1:-} in
start) cmd_start ;;
stop) cmd_stop ;;
status) cmd_status ;;
*)
  echo "用法：bash services/ctl.sh start|stop|status" >&2
  exit 2
  ;;
esac
