import torch

# 这里的alpha是原文中的alpha_hat

def alpha_create(t_len,beta_start,beta_end):
    d=(beta_end-beta_start)/(t_len-1)
    betas=beta_start+d*torch.arange(t_len)
    alphas=torch.cumprod(input=1-betas, dim=0)
    return alphas,betas

def forward_image(x,alphas,t):
    alphas=alphas.to(x.device)
    noise=torch.randn_like(x)
    a_t=alphas[t].view(-1, 1, 1, 1)
    return x*torch.sqrt(a_t)+noise*torch.sqrt(1-a_t),noise

def loss_backward(x,alphas,agent,optimizer):
    size=x.shape[0]
    t=torch.randint(0,len(alphas),(size,),device=x.device)
    x_t,noise=forward_image(x,alphas,t)
    loss=torch.mean((noise-agent(x_t,t))**2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss

def loss_backward_cfg(x,y,alphas,agent,optimizer):
    size=x.shape[0]
    t=torch.randint(0,len(alphas),(size,),device=x.device)
    x_t,noise=forward_image(x,alphas,t)
    loss=torch.mean((noise-agent(x_t,t,y))**2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss
