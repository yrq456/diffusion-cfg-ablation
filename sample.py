import torch
import torch.nn as nn

@torch.no_grad()
def sample_ddpm(agent, iter_times, batch_size, image_size, alphas, betas, sigma,device):
    x=torch.randn(batch_size, 1, image_size, image_size, device=device)
    sigma[0]=0
    for iter in reversed(range(iter_times)):
        t = torch.full((batch_size,),iter, device=device, dtype=torch.long)
        x=torch.sqrt(1/(1-betas[iter]))*(x-betas[iter]*agent(x,t)/torch.sqrt(1-alphas[t].view(-1, 1, 1, 1)))+sigma[iter]*torch.randn_like(x,device=device)
    return x

@torch.no_grad()
def sample_ddim(agent, iter_times, batch_size, image_size, alphas, betas, sigma, device, steps):
    t_now=torch.full((batch_size,),iter_times-1, device=device, dtype=torch.long)
    x_hat=torch.randn(batch_size, 1, image_size, image_size, device=device)/torch.sqrt(alphas[iter_times-1].view(-1, 1, 1, 1))
    sigma[0]=0
    for iter in reversed(range(iter_times//steps)):
        t = torch.full((batch_size,),iter*steps, device=device, dtype=torch.long)
        x_hat=x_hat+(torch.sqrt((1-alphas[t].view(-1, 1, 1, 1))/alphas[t].view(-1, 1, 1, 1))-torch.sqrt((1-alphas[t_now].view(-1, 1, 1, 1))/alphas[t_now].view(-1, 1, 1, 1)))*agent(x_hat*torch.sqrt(alphas[t_now].view(-1, 1, 1, 1)),t_now)
        t_now=t
    return x_hat*torch.sqrt(alphas[0].view(-1, 1, 1, 1))

@torch.no_grad()
def sample_cfg(agent, iter_times, batch_size, image_size, alphas, betas, sigma,device,y,w):
    x=torch.randn(batch_size, 1, image_size, image_size, device=device)
    sigma[0]=0
    for iter in reversed(range(iter_times)):
        t = torch.full((batch_size,),iter, device=device, dtype=torch.long)
        noise_with_y=agent(x,t,torch.full((batch_size,),y, device=device, dtype=torch.long))
        noise_without_y=agent(x,t,torch.full((batch_size,),10, device=device, dtype=torch.long))
        noise=(w+1)*noise_with_y-w*noise_without_y
        x=torch.sqrt(1/(1-betas[iter]))*(x-betas[iter]*noise/torch.sqrt(1-alphas[t].view(-1, 1, 1, 1)))+sigma[iter]*torch.randn_like(x,device=device)
    return x
