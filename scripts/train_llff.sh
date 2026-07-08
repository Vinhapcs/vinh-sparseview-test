exp_name='llff3'
scenes=("fern" "flower" "fortress" "horns" "leaves" "orchids" "room" "trex")
dataset_path='dataset/nerf_llff_data'
n_views=3
resolution=8

# Set SKIP_NORMALS=1 to skip normal extraction (e.g. if normals already exist)
SKIP_NORMALS=${SKIP_NORMALS:-0}

for scene in "${scenes[@]}"
do
  echo "=== Scene: $scene ==="

  if [ "$SKIP_NORMALS" -eq 0 ]; then
    echo "Extracting normals for $scene..."
    python normal.py -s $dataset_path/$scene -r $resolution
  else
    echo "Skipping normal extraction (SKIP_NORMALS=1)."
  fi

  echo "Training on $scene..."
  python train.py -s $dataset_path/$scene/ \
    -m output/$exp_name/$scene \
    --eval -r $resolution \
    --n_views $n_views

  echo "Rendering $scene..."
  python render.py -m output/$exp_name/$scene -r $resolution
done

# Compute metrics for all scenes
python metric.py --path output/$exp_name
