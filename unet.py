import torch
import math
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, time_emb_dim):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

    def forward(self, t):
        half_dim = self.time_emb_dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=t.device) * -embeddings)
        args = t[:, None] * freqs[None, :] 
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        time_emb = self.mlp(embedding)
        return time_emb
    
class NumEmbedding(nn.Module):
    def __init__(self, num_emb_dim):
        super().__init__()
        self.num_emb_dim = num_emb_dim
        self.dictionary=nn.Embedding(11,num_emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(num_emb_dim, num_emb_dim),
            nn.SiLU(),
            nn.Linear(num_emb_dim, num_emb_dim)
        )

    def forward(self, num):
        embedding=self.dictionary(num)
        num_emb = self.mlp(embedding)
        return num_emb


class Resblock(nn.Module):
    def __init__(self,in_channels,out_channels,time_emb_dim):
        super().__init__()

        self.in_channels=in_channels
        self.out_channels=out_channels

        self.down1=nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels,out_channels, kernel_size=3, padding=1)
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        self.down2=nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels,out_channels, kernel_size=3, padding=1)
        )
        if in_channels!=out_channels:
            self.x_res=nn.Conv2d(in_channels,out_channels, kernel_size=1)


    
    def forward(self,x,t_emb):
        if self.in_channels!=self.out_channels:
            xx=self.x_res(x)
        else:
            xx=x
        x1=xx+self.down2(self.down1(x)+self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1))
        return x1
    
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=4, batch_first=True)
        self.norm = nn.GroupNorm(32, channels)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.view(B, C, H * W).transpose(1, 2)
        attn_output, _ = self.attn(h, h, h)
        attn_output = attn_output.transpose(1, 2).view(B, C, H, W)
        return x + attn_output
    
class Unet_with_time(nn.Module):
    def __init__(self,in_channels,channels0,channels1,channels2,channels3,time_emb_dim):
        super().__init__()
        self.x_in_res=nn.Conv2d(in_channels,channels0,kernel_size=3, padding=1)
        self.down1=Resblock(channels0,channels0,time_emb_dim)
        self.compress1=nn.Conv2d(channels0,channels1, kernel_size=3, padding=1,stride=2)
        self.down2=Resblock(channels1,channels1,time_emb_dim)
        self.compress2=nn.Conv2d(channels1,channels2, kernel_size=3, padding=1,stride=2)
        self.down3=Resblock(channels2,channels2,time_emb_dim)
        self.compress3=nn.Conv2d(channels2,channels3, kernel_size=3, padding=1,stride=2)
        self.time_emb=TimeEmbedding(time_emb_dim)
        self.mid1 = Resblock(channels3, channels3, time_emb_dim)
        self.attention=AttentionBlock(channels3)
        self.mid2 = Resblock(channels3, channels3, time_emb_dim)
        self.expand3=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels3,channels2,kernel_size=3,padding=1)
            )
        self.up3=Resblock(2*channels2,channels2,time_emb_dim)
        self.expand2=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels2,channels1,kernel_size=3,padding=1)
            )
        self.up2=Resblock(2*channels1,channels1,time_emb_dim)
        self.expand1=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels1,channels0,kernel_size=3,padding=1)
            )
        self.up1=Resblock(2*channels0,channels0,time_emb_dim)
        self.x_out_res=nn.Conv2d(channels0,in_channels,kernel_size=3, padding=1)

    def forward(self,x_t,t):
        t_emb=self.time_emb(t)
        xx=self.x_in_res(x_t)
        x1=self.down1(xx,t_emb)
        xx=self.compress1(x1)
        x2=self.down2(xx,t_emb)
        xx=self.compress2(x2)
        x3=self.down3(xx,t_emb)
        xx=self.compress3(x3)
        xx=self.mid1(xx,t_emb)
        xx=self.attention(xx)
        xx=self.mid2(xx,t_emb)
        xx=torch.cat([self.expand3(xx),x3],dim=1)
        xx=self.up3(xx,t_emb)
        xx=torch.cat([self.expand2(xx),x2],dim=1)
        xx=self.up2(xx,t_emb)
        xx=torch.cat([self.expand1(xx),x1],dim=1)
        xx=self.up1(xx,t_emb)
        x_out=self.x_out_res(xx)
        return x_out

class Unet_with_time_and_number(nn.Module):
    def __init__(self,in_channels,channels0,channels1,channels2,channels3,emb_dim):
        super().__init__()
        self.time_emb=TimeEmbedding(emb_dim)
        self.num_emb=NumEmbedding(emb_dim)
        self.x_in_res=nn.Conv2d(in_channels,channels0,kernel_size=3, padding=1)
        self.down1=Resblock(channels0,channels0,emb_dim)
        self.compress1=nn.Conv2d(channels0,channels1, kernel_size=3, padding=1,stride=2)
        self.down2=Resblock(channels1,channels1,emb_dim)
        self.compress2=nn.Conv2d(channels1,channels2, kernel_size=3, padding=1,stride=2)
        self.down3=Resblock(channels2,channels2,emb_dim)
        self.compress3=nn.Conv2d(channels2,channels3, kernel_size=3, padding=1,stride=2)
        self.mid1 = Resblock(channels3, channels3, emb_dim)
        self.attention=AttentionBlock(channels3)
        self.mid2 = Resblock(channels3, channels3, emb_dim)
        self.expand3=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels3,channels2,kernel_size=3,padding=1)
            )
        self.up3=Resblock(2*channels2,channels2,emb_dim)
        self.expand2=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels2,channels1,kernel_size=3,padding=1)
            )
        self.up2=Resblock(2*channels1,channels1,emb_dim)
        self.expand1=nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels1,channels0,kernel_size=3,padding=1)
            )
        self.up1=Resblock(2*channels0,channels0,emb_dim)
        self.x_out_res=nn.Conv2d(channels0,in_channels,kernel_size=3, padding=1)

    def forward(self,x_t,t,num):
        t_emb=self.time_emb(t)+self.num_emb(num)
        xx=self.x_in_res(x_t)
        x1=self.down1(xx,t_emb)
        xx=self.compress1(x1)
        x2=self.down2(xx,t_emb)
        xx=self.compress2(x2)
        x3=self.down3(xx,t_emb)
        xx=self.compress3(x3)
        xx=self.mid1(xx,t_emb)
        xx=self.attention(xx)
        xx=self.mid2(xx,t_emb)
        xx=torch.cat([self.expand3(xx),x3],dim=1)
        xx=self.up3(xx,t_emb)
        xx=torch.cat([self.expand2(xx),x2],dim=1)
        xx=self.up2(xx,t_emb)
        xx=torch.cat([self.expand1(xx),x1],dim=1)
        xx=self.up1(xx,t_emb)
        x_out=self.x_out_res(xx)
        return x_out
