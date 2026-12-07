# shared env for the geoprior feasibility launches (sourced by stage1.sh / phaseA.sh)
# usage: scripts take the GPU index as $1 (CUDA_VISIBLE_DEVICES), nothing is hardcoded.
REPO=/root/storage/implementation/shared_audio/hear360
cd "$REPO" || exit 1
# node-local lite copy if this node has one, else the (identical, md5-verified) NFS render
if [ -d /root/local1/changwoo/replica_0422_lite/apartment_0/audio_wav ]; then
  export REPLICA_ROOT=/root/local1/changwoo/replica_0422_lite
else
  export REPLICA_ROOT=/root/storage/replica_0422
fi
# off3 needs all 18 scenes (train = 12 remainder, val/test = 3+3); a partial copy trains a
# different split silently, so require one scene from each group: train room_2, val apartment_1, test office_4
for _sc in room_2 apartment_1 office_4 office_3; do
  [ -d "$REPLICA_ROOT/$_sc/erp_depth" ] || { echo "REPLICA_ROOT incomplete (missing $_sc): $REPLICA_ROOT"; exit 1; }
done
export DATA_MODULE=data_0422
export OMP_NUM_THREADS=4
# A6000 shared-encoder overflow guard at B*nviews>16 (bit-equivalent split+cat; see train_oaa.py ENC_CHUNK note)
export ENC_CHUNK=16
export CUDA_VISIBLE_DEVICES="${1:?usage: script.sh <gpu-index> [...]}"
mkdir -p "$REPO/hq_launch/logs"
PY=/opt/conda/bin/python
[ -x "$PY" ] || PY=python
