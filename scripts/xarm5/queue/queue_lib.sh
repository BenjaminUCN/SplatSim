# Funciones comunes de las colas de entrenamiento y evaluación (lab1 y lab2). Se carga con source:
#
#   #!/bin/bash
#   EXP=$HOME/data/experiments/261203_algo          # carpeta del experimento (plan.log, logs/)
#   source ~/fork-splatsim/scripts/xarm5/queue/queue_lib.sh
#   m=cut_a4rscdmm_s1_30k_1203
#   lock "train $m"
#   TRAIN_EXTRA="--color-augmentation --relative-actions" train $m $DS_M87 1 "descripción corta"
#   std_evals $m $DS_M87                              # vel, pos8, pos8 con cada base en negro, creal
#   unlock
#
# Variables que se pueden fijar antes del source: EXP (obligatoria), REPO (~/fork-splatsim), ARR (3cam), ROBOT
# (escena de evaluación), GPU_LOCK, WORKERS (20), MIN_FREE_GB (25). Cada entrenamiento terminado se anota en
# $REPO/docs/experiments/modelos.md y se refrescan configs/registry.yaml y docs/experiments/catalogo_modelos.md
# (update_models.sh); std_evals agrega
# sus conteos a modelos.md (tally_trials.py). Así «docs» no necesita que se le avise.
: "${EXP:?fija EXP antes de cargar queue_lib.sh}"
REPO=${REPO:-$HOME/fork-splatsim}
mkdir -p $EXP/logs
cd $REPO
export PATH=~/miniconda3/envs/fork-splatsim/bin:$PATH DISPLAY=${DISPLAY:-:0} PYTHONUNBUFFERED=1 WANDB_MODE=offline
[ -d ~/fork-splatsim-jobs ] && export PYTHONPATH=$REPO
LOG=$EXP/plan.log
TRIALS=~/data/policy_trials
MODELS=~/lerobot/examples/tutorial/diffusion/outputs/robot_learning_tutorial
DATA=~/lerobot/splatsim_test_data
GPU_LOCK=${GPU_LOCK:-$([ -d ~/fork-splatsim-jobs ] && echo ~/data/experiments/.gpu_lock || echo ~/data/experiments/261118_cut_train/.lock)}
ARR=${ARR:-3cam}
ROBOT=${ROBOT:-xarm5_realscan_v1w100_m87}
WORKERS=${WORKERS:-20}
MIN_FREE_GB=${MIN_FREE_GB:-25}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
MODELS_MD=$REPO/docs/experiments/modelos.md

# datasets y opciones de uso frecuente
DS_M87=$DATA/splatsim_xarm5_lite_10fps_261127_cutr3hb3_m87_3cam_joints
DS_T3=$DATA/splatsim_xarm5_lite_10fps_261201_cutr3hb3_m87t3_3cam_joints
DS_C20=$DATA/splatsim_xarm5_lite_10fps_261201_cutr3hb3_m87t3c20_3cam_joints
D="--noise_scheduler DDIM --num_inference_steps 16"
D8="--noise_scheduler DDIM --num_inference_steps 8"
EVAL="--occlusion_targets 0 --trials_per_position 4 --hold_while_closing --latch_closed"
CREAL="--color_shift 0.81 0.92 1.06 0.6"
DET_A4="--close_detector $HOME/data/experiments/261127_home/entrega/detector_a4rscdm --detector_threshold 0.9 --detector_consecutive 2"
MIRROR="--mirror-cameras base_left_rgb base_right_rgb"

log() { echo "=== $(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
wait_disk() {
    local free
    while free=$(df -BG --output=avail ~ $([ -d /mnt/d ] && echo /mnt/d) | tail -n +2 | tr -dc '0-9\n' | sort -n | head -1); [ "$free" -lt $MIN_FREE_GB ]; do
        log "disco: quedan ${free} GB (< $MIN_FREE_GB): limpieza y espero 10 min"
        bash $REPO/scripts/xarm5/upkeep/disk_upkeep.sh >> $EXP/logs/upkeep.log 2>&1
        sleep 600
    done
}
lock() { exec 9>>$GPU_LOCK; log "$1: espero la GPU"; flock 9; log "$1: GPU libre"; }
unlock() { flock -u 9; }

register() {   # $1 modelo, $2 descripción: una línea en modelos.md y registry.yaml al día
    [ -f $MODELS_MD ] || printf '# Modelos entrenados (lo escriben las colas, queue_lib.sh)\n\n| fecha | modelo | dataset | arreglo | opciones | descripción |\n|---|---|---|---|---|---|\n' > $MODELS_MD
    grep -q "| $1 |" $MODELS_MD 2>/dev/null || \
        echo "| $(date '+%Y-%m-%d %H:%M') | $1 | $(basename $3) | $ARR | ${TRAIN_EXTRA:-—} | ${2:-} |" >> $MODELS_MD
    [ -d ~/fork-splatsim-jobs ] || PY=python bash scripts/xarm5/dataset/update_models.sh >> $EXP/logs/registry.log 2>&1 \
        || log "registry/catálogo: falló (ver logs/registry.log)"
}

train() {   # $1 modelo, $2 dataset, $3 semilla, $4 descripción (opcional)
    local name=$1 ds=$2 seed=$3 desc=${4:-} accum=2 workers=$WORKERS attempt rc
    [ -f $MODELS/$name/model.safetensors ] && return 0
    for attempt in 1 2 3 4 5; do
        wait_disk
        log "train $name (s$seed) intento $attempt: acumulación $accum, workers $workers"
        python scripts/xarm5/training/train_diffusion.py --config configs/train/diffusion.yaml \
            --dataset-id local/$(basename $ds) --dataset-root $ds --arrangement $ARR \
            --model-name $name --training-steps 30000 --save-freq 30000 --resume-every 1000 \
            --pretrained-backbone None --group-norm --lr-scheduler --ema --image-augmentation \
            --horizon 16 --n-action-steps 8 --seed $seed --torch-compile \
            --batch-size 32 --grad-accumulation $accum --num-workers $workers \
            --no-push-to-hub --wandb-mode offline $TRAIN_EXTRA < /dev/null >> $EXP/logs/train_$name.log 2>&1
        rc=$?
        if [ $rc = 0 ] && [ -f $MODELS/$name/model.safetensors ]; then
            log "train $name: listo"; register $name "$desc" $ds; return 0
        fi
        if tail -200 $EXP/logs/train_$name.log | grep -q "CUDA out of memory\|OutOfMemoryError"; then
            accum=$((accum * 2)); log "train $name: sin VRAM (exit $rc); acumulación $accum"
        elif [ $rc = 137 ] || [ $rc = 247 ] || tail -50 $EXP/logs/train_$name.log | grep -q "Killed\|DataLoader worker.*killed"; then
            workers=$((workers / 2)); [ $workers -lt 2 ] && workers=2; log "train $name: sin RAM (exit $rc); workers $workers"
        else
            log "train $name: falló (exit $rc); reintento en 2 min desde el último estado"; sleep 120
        fi
    done
    log "train $name: falló 5 veces, sigo"; return 1
}

done_run() { local f; for f in $TRIALS/$1/*/trials.csv; do [ -f "$f" ] && [ $(($(wc -l < "$f") - 1)) -ge $2 ] && return 0; done; return 1; }

# Si la cola muere (kill, Ctrl-C) con una evaluación en curso, cierra su servidor de simulación.
_QSRV=
_queue_cleanup() { [ -n "$_QSRV" ] && kill $_QSRV 2>/dev/null; }
trap _queue_cleanup EXIT
trap '_queue_cleanup; exit 143' TERM INT

evaluate() {   # $1 corrida, $2 modelo, $3 dataset, resto: opciones de run_policy_trials.py. CTRL=position, ROBOT=escena,
               # SERVER_EXTRA=opciones de launch_nodes.py (p. ej. "--flex_base_hz 4.5 --shaper_hz 4.5")
    local run=$1 name=$2 ds=$3 srv rc; shift 3
    done_run $run ${DONE_N:-64} && return 0
    wait_disk
    rm -rf "${TRIALS:?}/${run:?}"
    log "eval $run"
    pkill -f "[l]aunch_nodes.py.*--robot_port 6031" 2>/dev/null; sleep 2   # [l]: no coincide con su propia línea
    # 9>&-: el servidor y la evaluación no heredan el descriptor del lock de la GPU (lock()). Si la cola muere y
    # quedan huérfanos, no retienen la GPU (8-dic: un servidor huérfano bloqueó q18_lab1 toda la noche).
    SPLATSIM_HEADLESS=1 python scripts/launch_nodes.py --robot sim_xarm5 --robot_name $ROBOT \
        --arrangement 3cam --hz 10 --control_mode ${CTRL:-velocity} --gui none --robot_port 6031 --panel_port 8097 \
        ${SERVER_EXTRA:-} > $EXP/logs/server_$run.log 2>&1 9>&- &
    srv=$!; _QSRV=$srv
    until grep -q "Ready to serve" $EXP/logs/server_$run.log; do
        sleep 2; kill -0 $srv 2>/dev/null || { log "eval $run: el servidor murió"; return 1; }
    done
    python scripts/xarm5/trials/run_policy_trials.py --checkpoint $MODELS/$name --dataset_root $ds --run_name $run \
        --robot_port 6031 --grid_path configs/eval_grid_4x4.yaml "$@" > $EXP/logs/eval_$run.log 2>&1 9>&-
    rc=$?
    kill $srv 2>/dev/null; wait $srv 2>/dev/null; _QSRV=
    # la escena, para regenerar las imágenes si se podan (scripts/xarm5/upkeep/prune_trial_images.py)
    [ -d "$TRIALS/$run" ] && printf 'robot_name: %s\nserver_extra: "%s"\n' "$ROBOT" "${SERVER_EXTRA:-}" > "$TRIALS/$run/sim_scene.yaml"
    log "eval $run: fin (exit $rc)"
}
evaluate_n() { local n=$1; shift; DONE_N=$n evaluate "$@"; }

std_evals() {   # $1 modelo, $2 dataset: las evaluaciones de siempre en $ROBOT, y sus conteos a modelos.md
    local m=$1 ds=$2 runs
    evaluate full_noocc_$m $m $ds $D $EVAL
    CTRL=position evaluate pos8_noocc_$m $m $ds $D8 $EVAL
    CTRL=position evaluate pos8blankbase_left_noocc_$m $m $ds $D8 $EVAL --blank_cameras base_left_rgb
    CTRL=position evaluate pos8blankbase_right_noocc_$m $m $ds $D8 $EVAL --blank_cameras base_right_rgb
    evaluate creal_noocc_$m $m $ds $D $EVAL $CREAL
    runs="full_noocc_$m pos8_noocc_$m pos8blankbase_left_noocc_$m pos8blankbase_right_noocc_$m creal_noocc_$m"
    { echo; echo "Evaluaciones de $m ($(date '+%Y-%m-%d'), escena $ROBOT; full = velocidad DDIM 16, pos8 = posición DDIM 8, creal = color real):"
      echo; python scripts/xarm5/analysis/tally_trials.py $runs --pos 4-15 2>/dev/null; } >> $MODELS_MD
}

# lab2 por el cable directo
H2=(-o BatchMode=yes -o HostKeyAlias=172.16.34.166 usuario@169.254.137.206)
R_MODELS=/home/usuario/lerobot/examples/tutorial/diffusion/outputs/robot_learning_tutorial
R_DATA=/home/usuario/lerobot/splatsim_test_data
fetch_dir() {   # $1 carpeta remota (lab2), $2 carpeta local de destino
    ssh "${H2[@]}" "wsl -d Ubuntu -- bash -c \"cd $(dirname $1) && tar -cf - --exclude=wandb --exclude=resume --exclude=checkpoints $(basename $1)\"" \
        | tar -C $2 -xf -
}
fetch_model() {   # $1 modelo entrenado en lab2: lo trae cuando exista (espera)
    until ssh "${H2[@]}" "wsl -d Ubuntu -- test -f $R_MODELS/$1/model.safetensors"; do sleep 600; done
    [ -f $MODELS/$1/model.safetensors ] || { fetch_dir $R_MODELS/$1 $MODELS; log "fetch $1: traído de lab2"; }
}
