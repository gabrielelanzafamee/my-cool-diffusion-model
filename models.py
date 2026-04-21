import torch
from torch import nn
from diffusers import UNet2DConditionModel
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import DDIMScheduler


class MyCoolDiffusionModel(nn.Module):
    def __init__(
        self,
        tokenizer: CLIPTokenizer,
        text_encoder: CLIPTextModel,
        vae: AutoencoderKL,
        unet: UNet2DConditionModel,
        scheduler: DDIMScheduler,
        device: torch.device = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.vae = vae
        self.unet = unet
        self.scheduler = scheduler

        self.device = device or torch.device("cpu")
        
        self.scaling_factor = self.vae.config.scaling_factor
        self.latents_channels = self.vae.config.latent_channels

        self.to(self.device)
        # freeze text encoder and VAE — only unet trains
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # keep frozen components in eval regardless of training mode
        self.text_encoder.eval()
        self.vae.eval()
        return self

    def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(prompts, padding="longest", return_tensors="pt").input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
            text_input_ids, untruncated_ids
        ):
            removed_text = self.tokenizer.batch_decode(
                untruncated_ids[:, self.tokenizer.model_max_length - 1 : -1]
            )
            print(f"The following part of your input was truncated because CLIP can only handle sequences up to {self.tokenizer.model_max_length} tokens: {removed_text}")

        text_input_ids = text_input_ids.to(self.device)
        # attention_mask = text_inputs.attention_mask.to(self.device)
        with torch.no_grad():
            prompt_embeds = self.text_encoder(text_input_ids.to(self.device), attention_mask=None)
            prompt_embeds = prompt_embeds[0]

        return prompt_embeds

    def encode_latents(self, images: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            latents = self.vae.encode(images).latent_dist.sample()
        return latents * self.scaling_factor  # scale into unit-ish variance for diffusion

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            out = self.vae.decode(latents / self.scaling_factor).sample
        return out

    def forward(self, z: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.unet(z, t, encoder_hidden_states=c).sample