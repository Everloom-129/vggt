MODE="offline"
DATA_ROOT="/mnt/sda/edward/projects/aawr/data/${MODE}_data"

SCENE="complex"
SET="data_hard_pineapple_clean"

OBJECT="pineapple"
# OBJECT="duck"

DATA_ROOT="$DATA_ROOT/$SCENE/$SET"

set -e

echo "Processing VGGT for $DATA_ROOT"
read -p "Press Enter to continue"

# conda acitivate sam2 
python wrist2scene.py $DATA_ROOT 
