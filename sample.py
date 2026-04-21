import os
import json
import torch

from diffusers import DDIMScheduler, UNet2DConditionModel
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel
from models import MyCoolDiffusionModel
from dataset import TRANSFORM_OUT

import numpy as np
from PIL import Image

from tqdm import tqdm

def save_image(tensor, filename):
    tensor = tensor * 0.5 + 0.5
    tensor = tensor.clamp(0, 1)
    array = tensor.cpu().numpy().squeeze()
    array = (array * 255).astype(np.uint8)
    image = Image.fromarray(array)
    image.save(filename)
    
def do_sample(
    num_inference_steps: int,
    labels: list[str],
    model: MyCoolDiffusionModel = None,
    seed: int = None,
) -> torch.Tensor:
    """Returns denoised latents (B, 4, 32, 32). Decode with model.decode_latents() to get RGB images."""
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()
    model.scheduler.set_timesteps(num_inference_steps)

    c = model.encode_prompts(labels)  # (B, 77, 512)
    # start from random noise in latent space
    z = torch.randn(c.shape[0], model.latents_channels, 32, 32).to(model.device)

    for t in tqdm(model.scheduler.timesteps, desc='Sampling'):
        with torch.no_grad():
            predicted_noise = model(z, t, c)
        z = model.scheduler.step(predicted_noise, t, z).prev_sample
    print(f'Latent stats — min: {z.min():.4f}, max: {z.max():.4f}, mean: {z.mean():.4f}')
    return z

if __name__ == "__main__":
    model_path = "models/unet_epoch100.pth"  # Path to your trained UNet weights
    config_path = "models/config.json"

    DEVICE = torch.device("mps" if torch.mps.is_available() else "cpu")

    # load config
    with open(config_path, 'r') as f:
        config = json.load(f)

    unet_cfg = config['unet_config']
    pretrained_cfg = config.get('pretrained', {
        'text_encoder': 'openai/clip-vit-base-patch32',
        'vae': 'stabilityai/sd-vae-ft-mse',
    })

    tokenizer = CLIPTokenizer.from_pretrained(pretrained_cfg['text_encoder'])
    clip_text_encoder = CLIPTextModel.from_pretrained(pretrained_cfg['text_encoder'])
    vae_model = AutoencoderKL.from_pretrained(pretrained_cfg['vae'])
    unet = UNet2DConditionModel(
        sample_size=unet_cfg['sample_size'],
        in_channels=unet_cfg['in_channels'],
        out_channels=unet_cfg['out_channels'],
        layers_per_block=unet_cfg['layers_per_block'],
        block_out_channels=unet_cfg['block_out_channels'],
        cross_attention_dim=unet_cfg['cross_attention_dim'],
        down_block_types=unet_cfg['down_block_types'],
        up_block_types=unet_cfg['up_block_types'],
        attention_head_dim=unet_cfg['attention_head_dim'],
    )
    unet.load_state_dict(torch.load(model_path, map_location='cpu'))

    scheduler = DDIMScheduler(
        num_train_timesteps=config['scheduler_config']['num_train_timesteps'],
        beta_schedule=config['scheduler_config']['beta_schedule'],
        beta_start=config['scheduler_config']['beta_start'],
        beta_end=config['scheduler_config']['beta_end'],
        clip_sample=config['scheduler_config']['clip_sample'],
        prediction_type=config['scheduler_config']['prediction_type'],
    )

    model = MyCoolDiffusionModel(
        tokenizer=tokenizer,
        text_encoder=clip_text_encoder,
        vae=vae_model,
        unet=unet,
        scheduler=scheduler,
        device=DEVICE,
    )

    labels = [
        "cat",
        "blue fluffy creature",
        "red fluffy creature",
        "bgmum",
        "bgmum with a hat",
        "bgmum red fluffy standing on two legs",
        "bgmum blue fluffy sitting on the ground",
    ]

    # Use the training seed for reproducibility, or None for a random sample
    training_seed = config.get('seed', None)
    sample_seed = training_seed  # set to None to use a random seed

    latents = do_sample(
        50,  # num_inference_steps — DDIM is fast, 50 is plenty
        labels=labels,
        model=model,
        seed=sample_seed,
    )  # (B, 4, 32, 32)

    images = model.decode_latents(latents)  # (B, 3, 256, 256) in [-1, 1]
    print(f'Generated images shape: {images.shape}')

    os.makedirs('results', exist_ok=True)

    for i, img in enumerate(images):
        image = TRANSFORM_OUT(img)
        image.save(f'results/generated_image_{i}.png')