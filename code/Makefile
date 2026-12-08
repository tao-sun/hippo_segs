# Remote runs made boring.  `make` (no args) shows all commands.
#
#   make use SERVER=gpu1            pick default server (profile in servers/gpu1.mk)
#   make run [TAG=lr3e4] [CMD=...]  sync code, snapshot it, start a run
#   make submit JOB=train.sbatch    same, but sbatch your own job file as-is
#   make runs | logs | attach | stop | fetch | status | shell
#
# Works with the GNU make 3.81 that ships with macOS. Needs rsync (brew install rsync).

.DEFAULT_GOAL := help
.PHONY: help use check sync run submit runs logs attach stop fetch status shell reconnect _profile _run _snap _job

# ---- server profile ---------------------------------------------------------
SERVER ?= $(shell cat .mk/server 2>/dev/null || echo gpu1)
-include servers/$(SERVER).mk

# Defaults; each servers/<name>.mk overrides what it needs.
#   HOST       ssh alias from ~/.ssh/config
#   REMOTE     project folder, relative to remote $HOME or absolute (code goes to REMOTE/code)
#   RUNS       where run folders go
#   MODE       tmux (plain GPU server) or slurm
#   SETUP      shell lines run before CMD (module load, venv activate, ...)
#   SBATCH     extra sbatch flags (slurm mode)
#   CMD        what a run executes, from inside its code snapshot
#   DATA_DIR   exported to the run as $DATA_DIR
#   NTFY_TOPIC optional: phone notification via ntfy.sh when a run ends
#   SNAPSHOT   1 = each run gets its own frozen copy of the code; 0 = runs use the live code folder
HOST       ?= $(SERVER)
REMOTE     ?= projects/myproj
RUNS       ?= $(REMOTE)/runs
MODE       ?= tmux
SETUP      ?= true
SBATCH     ?=
CMD        ?= python train.py
DATA_DIR   ?=
NTFY_TOPIC ?=
SNAPSHOT   ?= 0
SNAP       := $(filter 1 yes true on,$(strip $(SNAPSHOT)))

comma := ,

# ---- ssh: one shared connection, kept alive on flaky networks ---------------
SSH_OPTS = -o ControlMaster=auto -o ControlPath=~/.ssh/cm-%C -o ControlPersist=10m \
           -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ConnectTimeout=15
SSH   = ssh $(SSH_OPTS) $(HOST)
SSHT  = ssh -t $(SSH_OPTS) $(HOST)
# rsync on the server may live in your home folder (pixi, conda, ~/bin): look there too
RPATH = PATH=$$HOME/.pixi/bin:$$HOME/.local/bin:$$HOME/bin:$$PATH
RSYNC = rsync -az --partial -e "ssh $(SSH_OPTS)" --rsync-path='$(RPATH) rsync'

# ---- run names --------------------------------------------------------------
# a new name each time, waiting a second if the last run took this one
NAME := $(shell n=$$(date +%m%d-%H%M%S); while [ -e .mk/runs/$$n$(if $(TAG),-$(TAG)) ]; do sleep 1; n=$$(date +%m%d-%H%M%S); done; echo $$n)$(if $(TAG),-$(TAG))
LRUN := .mk/runs/$(NAME)
RUN  ?= $(shell cat .mk/last-$(SERVER) 2>/dev/null)

# ---- script executed on the server for every run -----------------------------
define RUN_BODY
set -o pipefail
cd "$${SLURM_SUBMIT_DIR:-$$PWD}"
export RUN_NAME RUN_DIR="$$PWD" OUTPUT_DIR="$$PWD/outputs"
export UV_PROJECT_ENVIRONMENT="$${UV_PROJECT_ENVIRONMENT:-$$LIVE_CODE/.venv}"
mkdir -p "$$OUTPUT_DIR"
exec > >(tee -a "$$RUN_DIR/train.log") 2>&1
echo "== $$RUN_NAME | start $$(date '+%F %T') | $$(hostname)"
CODE_DIR="$$LIVE_CODE"; [ -n "$$USE_SNAPSHOT" ] && CODE_DIR="$$RUN_DIR/code"
if setup; then cd "$$CODE_DIR" && main; status=$$?; else echo "== setup failed"; status=1; fi
echo "== $$RUN_NAME | end $$(date '+%F %T') | exit $$status"
echo "$$status" > "$$RUN_DIR/exit_code"
if [ -n "$$NTFY_TOPIC" ]; then
  curl -s -m 10 -d "$$RUN_NAME on $$(hostname): exit $$status" "https://ntfy.sh/$$NTFY_TOPIC" >/dev/null || true
fi
exit $$status
endef

# ---- run list with live state, executed on the server ------------------------
define RUNS_SH
cd "$$1" 2>/dev/null || { echo "no runs yet"; exit 0; }
for r in $$(ls -1t | head -n 20); do
  if [ -f "$$r/exit_code" ]; then s="finished (exit $$(cat "$$r/exit_code"))"
  elif [ -f "$$r/jobid" ]; then j=$$(cat "$$r/jobid"); s=$$(squeue -h -j "$$j" -o %T 2>/dev/null)
    [ -n "$$s" ] || s=$$(sacct -n -X -j "$$j" -o State 2>/dev/null | head -n 1 | tr -d ' ')
    s=$${s:-ended (see log)}
  elif tmux has-session -t "$$r" 2>/dev/null; then s=RUNNING
  else s=stopped/died; fi
  printf '  %-28s %s\n' "$$r" "$$s"
done
endef

export CMD SETUP DATA_DIR NTFY_TOPIC RUN_BODY RUNS_SH

# ---- commands -----------------------------------------------------------------
help: ## show this help
	@awk 'BEGIN{FS=":.*## "} /^[a-z-]+:.*## /{printf "  \033[36m%-11s\033[0m %s\n",$$1,$$2}' $(firstword $(MAKEFILE_LIST))
	@echo ""
	@echo "  server: $(SERVER) -> $(HOST)   mode: $(MODE)   last run: $(if $(RUN),$(RUN),none)"

use: ## set default server: make use SERVER=name
	@test -f servers/$(SERVER).mk || { echo "missing servers/$(SERVER).mk"; exit 1; }
	@mkdir -p .mk && echo $(SERVER) > .mk/server && echo "default server: $(SERVER)"

check: _profile ## test the connection and show disk space
	@$(SSH) 'echo "connected to $$(hostname) as $$USER"; df -h ~ | tail -n 1'

sync: _profile ## push code changes only (DRY=1 to preview what would be sent)
	@$(SSH) 'mkdir -p $(REMOTE)/code'
	@$(RSYNC) --delete --exclude-from=.syncignore $(if $(DRY),-n -i,) ./ $(HOST):$(REMOTE)/code/ \
	  || { s=$$?; [ $$s = 127 ] && echo "rsync is not installed on $(HOST): install it with pixi, see setup step 4 in the guide"; exit $$s; }
	@$(if $(DRY),,echo "synced -> $(HOST):$(REMOTE)/code")

_snap: sync
	@rm -rf $(LRUN) && mkdir -p $(LRUN)
	@git rev-parse HEAD > $(LRUN)/git_commit 2>/dev/null || true
	@git diff HEAD > $(LRUN)/git.diff 2>/dev/null || true
	@$(SSH) 'mkdir -p $(RUNS)/$(NAME)/outputs$(if $(SNAP), && src=$$(cd $(REMOTE)/code && pwd) && \
	  $(RPATH) rsync -a --link-dest="$$src" --exclude-from="$$src/.syncignore" "$$src/" $(RUNS)/$(NAME)/code/)'

run: _snap ## sync and start a run (TAG=..., CMD="...")
	@printf '%s\n' "$$CMD" > $(LRUN)/cmd
	@{ printf '#!/bin/bash -l\n# generated by make run\n'; \
	   printf 'RUN_NAME=%s\nNTFY_TOPIC=%s\nexport DATA_DIR=%s\n' '$(NAME)' "$$NTFY_TOPIC" "$$DATA_DIR"; \
	   printf 'LIVE_CODE=$$(cd ~ && cd %s/code && pwd)\nUSE_SNAPSHOT=%s\n' '$(REMOTE)' '$(SNAP)'; \
	   printf 'setup() {\n%s\n}\n' "$${SETUP:-true}"; \
	   printf 'main() {\n%s\n}\n' "$${CMD:-true}"; \
	   printf '%s\n' "$$RUN_BODY"; } > $(LRUN)/run.sh
	@$(RSYNC) $(LRUN)/ $(HOST):$(RUNS)/$(NAME)/
ifeq ($(strip $(MODE)),slurm)
	@$(SSH) 'cd $(RUNS)/$(NAME) && sbatch --parsable --job-name=$(NAME) --output=slurm.log $(SBATCH) run.sh > jobid && echo "submitted slurm job $$(cat jobid)"'
else
	@$(SSH) 'cd $(RUNS)/$(NAME) && tmux new-session -d -s $(NAME) "bash -l run.sh"'
endif
	@echo $(NAME) > .mk/last-$(SERVER)
	@echo "started $(NAME) on $(SERVER)   ->  make logs | make runs | make stop"

submit: _job _snap ## sync and sbatch your own job file (JOB=train.sbatch, FLAGS="--time=1:00:00")
	@printf 'sbatch %s %s\n' '$(FLAGS)' '$(JOB)' > $(LRUN)/cmd
	@$(RSYNC) $(LRUN)/ $(HOST):$(RUNS)/$(NAME)/
	@$(SSH) 'live=$$(cd $(REMOTE)/code && pwd) && d=$$(cd $(RUNS)/$(NAME) && pwd) || exit 1; \
	  cd $(if $(SNAP),"$$d/code","$$live") || exit 1; \
	  test -f $(JOB) || { echo "$(JOB) did not reach the server: is it in .syncignore?"; exit 1; }; \
	  sbatch --parsable --job-name=$(NAME) --output="$$d/train.log" --error="$$d/train.log" \
	  --export=ALL,RUN_NAME=$(NAME),RUN_DIR=$$d,OUTPUT_DIR=$$d/outputs,UV_PROJECT_ENVIRONMENT=$${UV_PROJECT_ENVIRONMENT:-$$live/.venv}$(if $(strip $(DATA_DIR)),$(comma)DATA_DIR=$(strip $(DATA_DIR))) \
	  $(FLAGS) $(JOB) > "$$d/jobid" && echo "submitted slurm job $$(cat "$$d/jobid")"'
	@echo $(NAME) > .mk/last-$(SERVER)
	@echo "started $(NAME) on $(SERVER)   ->  make logs | make runs | make stop"

runs: _profile ## list recent runs and their state
	@printf '%s\n' "$$RUNS_SH" | $(SSH) 'bash -s -- $(RUNS)'

logs: _run ## follow the log of the last run (RUN=name for another)
	@$(SSHT) 'test -d $(RUNS)/$(RUN) || { echo "no run $(RUN) on $(SERVER): see make runs"; exit 1; }; tail -n 200 -F $(RUNS)/$(RUN)/train.log'

attach: _run ## open the live tmux session of the last run (Ctrl+B D to leave)
	@$(SSHT) 'tmux attach -t $(RUN)'

stop: _run ## stop the last run (RUN=name for another)
	@$(SSH) 'cd $(RUNS)/$(RUN) && if [ -f jobid ]; then scancel $$(cat jobid); else tmux kill-session -t $(RUN); fi' && echo "stopped $(RUN)"

fetch: _run ## download a run's results to runs/ (FULL=1 to include checkpoints)
	@mkdir -p runs/$(RUN)
	@$(RSYNC) --exclude=code/ $(if $(FULL),,--exclude=checkpoints/ --exclude='*.pt' --exclude='*.ckpt' --exclude='*.safetensors') \
	  $(HOST):$(RUNS)/$(RUN)/ runs/$(RUN)/
	@echo "fetched -> runs/$(RUN)"

status: _profile ## queue/sessions and GPU usage on the server
	@$(SSH) 'echo "== $$(hostname)"; squeue -u $$USER 2>/dev/null; tmux ls 2>/dev/null; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(no GPU visible here)"'

shell: _profile ## open a shell in the remote code folder
	@$(SSHT) 'cd $(REMOTE)/code 2>/dev/null; exec $$SHELL -l'

reconnect: _profile ## fresh ssh connection, when commands hang after a VPN drop or sleep
	@-ssh -O exit $(SSH_OPTS) $(HOST) 2>/dev/null; echo "closed old connection to $(HOST)"
	@$(SSH) 'echo "connected to $$(hostname) as $$USER"'

_profile:
	@test -f servers/$(SERVER).mk || { echo "no profile servers/$(SERVER).mk: see the profile builder in the guide"; exit 1; }

_job: _profile
	@test -n "$(JOB)" || { echo "pass your job file: make submit JOB=path/to/job.sbatch"; exit 1; }
	@test -f "$(JOB)" || { echo "no such file here: $(JOB)"; exit 1; }

_run: _profile
	@test -n "$(RUN)" || { echo "no run yet on $(SERVER); pass RUN=name"; exit 1; }


