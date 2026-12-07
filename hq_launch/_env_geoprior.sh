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
[ -d "$REPLICA_ROOT/office_3/erp_depth" ] || { echo "REPLICA_ROOT broken: $REPLICA_ROOT"; exit 1; }
export DATA_MODULE=data_0422
export OMP_NUM_THREADS=4
# A6000 shared-encoder overflow guard at B*nviews>16 (bit-equivalent split+cat; see train_oaa.py ENC_CHUNK note)
export ENC_CHUNK=16
export CUDA_VISIBLE_DEVICES="${1:?usage: script.sh <gpu-index> [...]}"
mkdir -p "$REPO/hq_launch/logs"
PY=/opt/conda/bin/python
[ -x "$PY" ] || PY=python
