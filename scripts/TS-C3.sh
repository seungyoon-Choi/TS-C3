datadir="datasets/processed"

if [ $# -lt 4 ]; then
  echo "Usage: bash TS-C3.sh <GPUS> <data> <config> <threshold>"
  exit 1
fi

GPUS=$1
data=$2
config=$3
threshold=$4

if [ -z "$5" ]; then
  python TS-C3.py \
    --gpus $GPUS \
    --datapath $datadir \
    --data $data \
    --task "classification" \
    --config_file $config \
    --threshold $threshold
fi



