import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os

import diffusion
import unet
import train
import sample

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOAD_PATH = os.path.join(BASE_DIR, "unet_cfg.pth")

def main(batch_size = 128,image_size = 32,t_len = 1000,device = "cuda",beta_start=0.0001, beta_end=0.02,w=1,p_uncond=0.1):
    mode="sample"
    alphas,betas=diffusion.alpha_create(t_len,beta_start,beta_end)
    alphas = alphas.to(device)
    betas = betas.to(device)
    sigma = torch.sqrt(betas).clone()
    sigma[0] = 0
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    agent=unet.Unet_with_time_and_number(in_channels=1, 
        channels0=64, 
        channels1=128, 
        channels2=256, 
        channels3=512, 
        emb_dim=256
        ).to(device)
    if mode=="train":
        optimizer = torch.optim.Adam(agent.parameters(), lr=2e-4)
        train.train_loop_cfg(dataloader, agent, optimizer, alphas, device,p_uncond)
    elif mode=="sample":
        agent.load_state_dict(torch.load(LOAD_PATH, weights_only=True))
        agent.eval()
        ans=sample.sample_cfg(agent, t_len, batch_size, image_size, alphas, betas, sigma,device,8,w)
        ans = (ans + 1) / 2
        torchvision.utils.save_image(ans, f"output_cfg_w={w}_y=8.png")
    print("finished!")

if __name__ == "__main__":
    main()
