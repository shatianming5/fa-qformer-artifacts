torchrun --nproc_per_node=9 \
    --master_port=34655 \
    train.py \
    --cfg-path lavis/projects/malmm/cls_breakfast.yaml \
    --options \
    model.arch blip2_vicuna_instruct \
    model.model_type vicuna7b \
    model.load_finetuned False \
    model.load_pretrained True \
    model.num_query_token 32 \
    model.vit_precision fp16 \
    model.freeze_vit True \
    model.memory_bank_length 20 \
    model.num_frames 100 \
    model.use_flash_attention True \
    model.tie_word_embeddings True \
    model.reduce_unembed True \
    run.init_lr 1e-4 \
    run.max_epoch 20 \
    run.num_beams 5 \
    run.batch_size_train 1 \
    run.batch_size_eval 1 \
    run.accum_grad_iters 8 \
    run.num_workers 32 \
    run.pin_memory True \
    run.persistent_workers True \
    run.prefetch_factor 8 \
    run.seed 42 \
    run.evaluate False \
    run.report_metric True \
    run.precision amp \
    run.prefix train \
    run.compile True \
    run.cache_dir ./data_cache \
    run.use_webdataset True \
    run.preprocess_on_gpu True \
    run.dataloader_drop_last True \
    run.webdataset_shuffle_buffer 10000 \
    run.shard_size 2000 \
    run.preload_data True \
    run.cache_mode "low_latency" \
    run.non_blocking_transfer True \
    run.use_webdataset_tar True \
    run.webdataset_num_prepro_workers 16 \
    run.webdataset_batch_size 16 \
    run.webdataset_shardshuffle True
    # run.resume_ckpt_path
