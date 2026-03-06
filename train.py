import torch
import diffusion
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(BASE_DIR, "unet_cfg.pth")

def train_loop(dataloader, agent, optimizer, alphas_cumprod, device):
    agent.train()
    for epoch in range(100):
        for batch_x0,_ in dataloader:
            batch_x0 = batch_x0.to(device)
            loss=diffusion.loss_backward(batch_x0,alphas_cumprod,agent,optimizer)
        print(f"Epoch {epoch} finished! Loss: {loss.item():.4f}")

def train_loop_cfg(dataloader, agent, optimizer, alphas_cumprod, device,p_uncond):
    agent.train()
    for epoch in range(100):
        for batch_x0,batch_y in dataloader:
            mask=torch.rand_like(batch_y.float())>p_uncond
            batch_y = torch.where(mask, batch_y, torch.tensor(10, device=batch_y.device))
            batch_x0 = batch_x0.to(device)
            batch_y = batch_y.to(device)
            loss=diffusion.loss_backward_cfg(batch_x0,batch_y,alphas_cumprod,agent,optimizer)
        if epoch%10==0:
            torch.save(agent.state_dict(), SAVE_PATH)
        print(f"Epoch {epoch} finished! Loss: {loss.item():.4f}")
    torch.save(agent.state_dict(), SAVE_PATH)
    print("finished!")
