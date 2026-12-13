#!/bin/bash
# Copia a lab2 (~/fork-splatsim-jobs, copia sin git) archivos del repo de lab1 y verifica md5.
#   bash scripts/xarm5/upkeep/sync_lab2.sh                  # los modificados y nuevos según git (sin borrar nada)
#   bash scripts/xarm5/upkeep/sync_lab2.sh ARCHIVO [...]    # solo esos
# Por el cable directo (lab-cable): ssh a Windows de lab2 y de ahí a WSL.
set -u
cd "$(dirname "$0")/../../.."
H=(ssh -o BatchMode=yes -o HostKeyAlias=172.16.34.166 usuario@169.254.137.206 'wsl -d Ubuntu -- bash -s')
files=("$@")
[ ${#files[@]} -eq 0 ] && mapfile -t files < <(git status --porcelain -- splatsim scripts configs | awk '{print $2}' | grep -v '/$')
[ ${#files[@]} -eq 0 ] && { echo "nada que copiar"; exit 0; }
tar czf - "${files[@]}" | base64 -w0 > /tmp/sync_lab2.b64
{ echo "cd ~/fork-splatsim-jobs && base64 -d <<'B64' | tar xzf -"; cat /tmp/sync_lab2.b64; echo; echo B64
  echo "md5sum ${files[*]}"; } | "${H[@]}" | tr -d '\r' > /tmp/sync_lab2.remote
md5sum "${files[@]}" | diff - /tmp/sync_lab2.remote && echo "lab2: ${#files[@]} archivos, md5 OK" || { echo "lab2: diferencias"; exit 1; }
rm -f /tmp/sync_lab2.b64 /tmp/sync_lab2.remote
