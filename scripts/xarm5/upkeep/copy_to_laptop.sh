#!/bin/bash
# Copia modelos a HP-OMEN (laptop del robot real) y verifica sha256. Copia también meta/ del dataset del modelo
# si el laptop no la tiene (el agente normaliza con sus estadísticas). Salta wandb/, checkpoints/ y resume/.
#   bash scripts/xarm5/upkeep/copy_to_laptop.sh MODELO [MODELO...]
# El laptop solo se alcanza con ssh.exe de Windows (WSL no tiene ruta), así que se pasa por una carpeta en C:.
set -u
KEY='C:\Users\Magister\.ssh\id_wsl_laptop'; DEST=doctoradoia@172.16.32.195
MODELS=~/lerobot/examples/tutorial/diffusion/outputs/robot_learning_tutorial
RM=lerobot/examples/tutorial/diffusion/outputs/robot_learning_tutorial
TMP=/mnt/c/Users/Magister/AppData/Local/Temp/copy_to_laptop
rssh() { (cd /mnt/c && ssh.exe -i "$KEY" -o BatchMode=yes $DEST "$1") | tr -d '\r'; }
rscp() { (cd "$TMP" && scp.exe -q -i "$KEY" -o BatchMode=yes -r "$1" "$DEST:$2"); }
sums() { (cd "$1" && find . -type f -exec sha256sum {} + | sort -k2); }
rc=0
for N in "$@"; do
    src=$MODELS/$N; [ -f $src/model.safetensors ] || { echo "$N: no existe"; rc=1; continue; }
    rm -rf "${TMP:?}"; mkdir -p $TMP/$N
    find $src -maxdepth 1 -type f -exec cp {} $TMP/$N/ \;
    rscp $N $RM/ && diff -q <(rssh "cd ~/$RM/$N && find . -maxdepth 1 -type f -exec sha256sum {} + | sort -k2") \
        <(cd $TMP/$N && find . -type f -exec sha256sum {} + | sort -k2) >/dev/null \
        && echo "$N: copiado, sha256 OK" || { echo "$N: FALLÓ"; rc=1; continue; }
    ds=$(sed -n 's/^dataset_root: *//p' $src/train_config.yaml); ds=${ds/#\~/$HOME}; d=$(basename "$ds")
    if [ -n "$d" ] && [ "$(rssh "[ -f ~/lerobot/splatsim_test_data/$d/meta/info.json ] && echo si")" != si ]; then
        rm -rf "${TMP:?}"; mkdir -p $TMP/$d && cp -rL "$ds/meta" $TMP/$d/
        rssh "mkdir -p ~/lerobot/splatsim_test_data/$d" && rscp $d/meta lerobot/splatsim_test_data/$d/
        diff -q <(rssh "cd ~/lerobot/splatsim_test_data/$d/meta && find . -type f -exec sha256sum {} + | sort -k2") \
            <(sums "$ds/meta") >/dev/null && echo "  meta/ de $d copiada, OK" || { echo "  meta/ de $d FALLÓ"; rc=1; }
    else
        echo "  meta/ de $d ya está"
    fi
done
rm -rf "${TMP:?}"
exit $rc
