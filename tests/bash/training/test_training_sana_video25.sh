#!/bin/bash
set -e

MODEL_PATH=${MODEL_PATH:-hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5.safetensors}
WORK_DIR=output/test_sana_video25_ci

echo "Setting up test data..."
hf download Efficient-Large-Model/Sana-assets --repo-type dataset --include "Video25/av_toy_data/*" --local-dir data
VAE_DIR=$(python -c "import yaml; print(yaml.safe_load(open('configs/sana_video25/SanaVideo25_768p.yaml'))['vae']['vae_pretrained'])")
hf download Efficient-Large-Model/$(basename $VAE_DIR) --include "vae/*" --local-dir $VAE_DIR

echo "Testing SANA-Video 2.5 LoRA training"
torchrun --nproc_per_node=2 --master_port=$((RANDOM % 10000 + 20000)) \
    train_video_scripts/train_sana_video25.py \
    --config_path=configs/sana_video25/SanaVideo25_768p.yaml \
    --model.load_from=$MODEL_PATH \
    --data.manifest=data/Video25/av_toy_data/metadata.jsonl \
    --data.height=256 --data.width=448 --data.duration=1 \
    --train.max_steps=2 --train.save_every=2 --train.log_every=1 \
    --work_dir=$WORK_DIR

echo "Testing SANA-Video 2.5 inference with the trained LoRA"
python inference_video_scripts/inference_sana_video25.py \
    --config=configs/sana_video25/SanaVideo25_768p.yaml \
    --model_path=$MODEL_PATH \
    --lora_path=$WORK_DIR/checkpoints/lora_step_000002.safetensors \
    --txt_file=asset/samples/sana_video25_demo.txt \
    --prompt_mode=fast \
    --height=256 --width=448 --duration=1 --steps=2 \
    --work_dir=$WORK_DIR/samples
test -f $WORK_DIR/samples/0001_seed42.mp4
