import os
import json
import random
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import DDIMScheduler, UNet2DConditionModel
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from sample import do_sample

from tqdm import tqdm
from models import MyCoolDiffusionModel
from dataset import ImageDataset, TRANSFORM_OUT

def train(
        model: MyCoolDiffusionModel,
        dataloader: torch.utils.data.DataLoader,
        n_epochs=3,
        optimizer=None,
        loss_fn=None,
        seed=42,
        save_checkpoints_every=100,
        generate_samples_every=100,
    ):
    losses = []
    for epoch in range(n_epochs):
        model.train()
        batch_losses = []
        print(f'Epoch {epoch+1}/{n_epochs}')
        for batch in tqdm(dataloader):
            images, labels = batch  # images: (B, C, H, W), labels: tuple[str]

            images: torch.Tensor = images.to(model.device)

            # no cfg dropout for now, since we have a small dataset and want to learn something
            text_embeddings = model.encode_prompts(list(labels))  # (B, 77, 512)

            # encode RGB images → latents with frozen VAE
            latents = model.encode_latents(images)  # (B, 4, 32, 32)

            # Sample random timesteps for each image in the batch
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, model.scheduler.config.num_train_timesteps, (latents.shape[0],)).long().to(model.device)
            noisy_latents = model.scheduler.add_noise(latents, noise, timesteps)

            # Get model predictions
            predicted_noise = model(noisy_latents, timesteps, text_embeddings)

            # Loss: predicted noise vs actual noise in latent space
            loss = loss_fn(predicted_noise, noise)

            # Backpropagation and optimization step
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.unet.parameters(), 1.0)
            optimizer.step()

            losses.append(loss.item())
            batch_losses.append(loss.item())

        # saving checkpoint every epoch
        avg_loss = sum(batch_losses) / len(batch_losses)

        if (epoch + 1) % save_checkpoints_every == 0:
            print(f'Saving model checkpoint at epoch {epoch+1}... - loss: {avg_loss:.4f}')
            checkpoint_path = f"models/unet_epoch{epoch+1}.pth"
            torch.save(model.unet.state_dict(), checkpoint_path)
            print(f'Saved checkpoint: {checkpoint_path}')

        if (epoch + 1) % generate_samples_every == 0:
            print(f'Generating sample images at epoch {epoch+1}...')
            model.eval()
            sample_latents = do_sample(
                num_inference_steps=50,
                labels=list(labels),
                model=model,
                seed=seed,
            )  # (B, 4, 32, 32)

            decoded = model.decode_latents(sample_latents)  # (B, 3, 256, 256)
            for i, img_tensor in enumerate(decoded):
                image = TRANSFORM_OUT(img_tensor)
                image.save(f'models/sample_epoch{epoch+1}_{i}.png')

        print(f'Average loss for epoch {epoch+1}: {avg_loss:.4f}')

        # back to train
        model.train()
    return losses

if __name__ == "__main__":
    # ── Single source of truth ────────────────────────────────────────────────
    CONFIG = {
        # Training
        "epochs": 2000,
        "learning_rate": 1e-4,
        "batch_size": 8,
        "seed": 42,
        "save_checkpoints_every": 100,
        "generate_samples_every": 10,
        "image_resolution": 256,        # input/output RGB resolution
        "trigger_word": "bgmum",        # prepended to all captions
        # Pretrained components
        "pretrained": {
            "text_encoder": "openai/clip-vit-base-patch32",
            "vae": "stabilityai/sd-vae-ft-mse",
        },
        # UNet architecture
        "unet_config": {
            "sample_size": 64,  # the UNet operates on 64x64 feature maps (after 2x downsampling from 128x128 latents)
            "in_channels": 4,
            "out_channels": 4,
            "layers_per_block": 2,
            "block_out_channels": [256, 512, 512, 512],
            "cross_attention_dim": 512,
            "down_block_types": [
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "DownBlock2D",
            ],
            "up_block_types": [
                "UpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
            ],
            "attention_head_dim": 8,
        },
        # Noise scheduler
        "scheduler_config": {
            "num_train_timesteps": 1000,
            "beta_schedule": "squaredcos_cap_v2",
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "clip_sample": False,
            "prediction_type": "epsilon",
        },
    }

    DEVICE = torch.device("mps" if torch.mps.is_available() else "cpu")

    os.makedirs("models", exist_ok=True)

    # set global seed for reproducibility
    torch.manual_seed(CONFIG['seed'])

    print(f'Using device: {DEVICE}, seed: {CONFIG["seed"]}')

    # Dataloader
    dataset = ImageDataset(folder_path='data', trigger_word=CONFIG['trigger_word'], resolution=CONFIG['image_resolution'])
    dataloader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True)

    # Build MyCoolDiffusionModel from CONFIG
    uc = CONFIG['unet_config']
    sc = CONFIG['scheduler_config']
    pc = CONFIG['pretrained']

    tokenizer = CLIPTokenizer.from_pretrained(pc['text_encoder'])
    clip_text_encoder = CLIPTextModel.from_pretrained(pc['text_encoder'])
    vae_model = AutoencoderKL.from_pretrained(pc['vae'])
    unet = UNet2DConditionModel(
        sample_size=uc['sample_size'],
        in_channels=uc['in_channels'],
        out_channels=uc['out_channels'],
        layers_per_block=uc['layers_per_block'],
        block_out_channels=uc['block_out_channels'],
        cross_attention_dim=uc['cross_attention_dim'],
        down_block_types=uc['down_block_types'],
        up_block_types=uc['up_block_types'],
        attention_head_dim=uc['attention_head_dim'],
    )
    scheduler = DDIMScheduler(
        num_train_timesteps=sc['num_train_timesteps'],
        beta_schedule=sc['beta_schedule'],
        beta_start=sc['beta_start'],
        beta_end=sc['beta_end'],
        clip_sample=sc['clip_sample'],
        prediction_type=sc['prediction_type'],
    )
    model = MyCoolDiffusionModel(
        tokenizer=tokenizer,
        text_encoder=clip_text_encoder,
        vae=vae_model,
        unet=unet,
        scheduler=scheduler,
        device=DEVICE,
    )

    # save config for reproducibility and future sampling
    with open("models/config.json", "w") as f:
        json.dump(CONFIG, f, indent=4)
    print('Saved config: models/config.json')

    print(f'{len(dataset.prompts)} images in total')
    print(f"Epochs: {CONFIG['epochs']}, Total training steps: {sc['num_train_timesteps']}")

    # Train the model
    train(
        model=model,
        dataloader=dataloader,
        n_epochs=CONFIG['epochs'],
        optimizer=torch.optim.AdamW(model.unet.parameters(), lr=CONFIG['learning_rate']),
        loss_fn=nn.MSELoss(),
        seed=CONFIG['seed'],
        save_checkpoints_every=CONFIG['save_checkpoints_every'],
        generate_samples_every=CONFIG['generate_samples_every'],
    )

    print('Training complete!')
    print('Saving the model...')
    # Save only the UNet weights (frozen components are not trained)
    torch.save(model.unet.state_dict(), "models/unet.pth")