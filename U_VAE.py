import torch
import torch.nn as nn
from torch.nn import functional as F

class ResBlock1D(nn.Module):
    def __init__(self, channels, hidden=None, dilation=1, groups=8):
        super().__init__()
        hidden = hidden or channels
        self.conv1 = nn.Conv1d(channels, hidden, 3, padding=dilation, dilation=dilation)
        self.gn1   = nn.GroupNorm(groups, hidden)
        self.conv2 = nn.Conv1d(hidden, channels, 3, padding=dilation, dilation=dilation)
        self.gn2   = nn.GroupNorm(groups, channels)

        # # Squeeze-and-Excitation
        # self.se = nn.Sequential(
        #     nn.AdaptiveAvgPool1d(1),
        #     nn.Conv1d(channels, channels // 4, 1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv1d(channels // 4, channels, 1),
        #     nn.Sigmoid()
        # )

    def forward(self, x):
        y = F.gelu(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        # y = self.se(y) * y
        return F.gelu(x + y)               



class Encoder(nn.Module):
    def __init__(self, nc, z_dim):
        super().__init__()
        self.l1 = nn.Conv1d(nc, 64, 3, padding=1)  
        self.l2 =nn.Sequential(   
            ResBlock1D(64, 128, dilation=1),
            ResBlock1D(64, 128, dilation=2),
            nn.Conv1d(64, 128, 4, 2, 1),  
        )
        self.l3 = nn.Sequential(
            ResBlock1D(128, 256, dilation=1),
            ResBlock1D(128, 256, dilation=2),
            nn.Conv1d(128, 256, 4, 2, 1), 
        )
        self.l4 = nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1)
        self.fc   = nn.Linear(256 * 9, z_dim * 2)

    def forward(self,x):
        f1 = F.gelu(self.l1(x))
        f2 = F.gelu(self.l2(f1))
        f3 = F.gelu(self.l3(f2))
        f4 = F.gelu(self.fc(self.l4(f3).flatten(1)))
        return f1, f2, f3, f4
    
class Decoder(nn.Module):
    def __init__(self, nc, z_dim, final_act=""):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 256 * 9),
            nn.ReLU(True)
        )
        self.up1 = nn.ConvTranspose1d(256, 256, kernel_size=3, stride=2,padding=1, output_padding=1)    # ↑2
        self.up2 = nn.Sequential(
            nn.ConvTranspose1d(512, 256, kernel_size=3, stride=2,
                               padding=1, output_padding=1), 
            nn.ConvTranspose1d(256, 128, 3,1,1), 
            ResBlock1D(128, 128),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=3, stride=2,
                               padding=1, output_padding=1), 
            nn.ConvTranspose1d(128, 64, 3,1,1), 
            ResBlock1D(64, 64),
        )
        self.up4 =nn.Sequential(
            nn.ConvTranspose1d(128, 64, 3,1,1),
            nn.ConvTranspose1d(64, nc, 3,1,1),
            )
        self.act  = nn.Tanh() if final_act=="tanh" else nn.Sigmoid()
    
    
    def forward(self, f1, f2, f3, z):
        h4 = self.fc(z).view(z.size(0),256,9)
        h3 = self.up1(h4)
        h3 = torch.cat([f3,h3],1)
        h2 = self.up2(h3)
        h2 = torch.cat([f2,h2],1)
        h1 = self.up3(h2)
        h0 = torch.cat([f1,h1],1)
        x_rec = self.act(self.up4(h0))
        return x_rec


class U_VAE(nn.Module):
    def __init__(self, nc=8, z_dim=32, final_act=""):
        super().__init__()

        self.enc = Encoder(nc, z_dim)
        self.dec = Decoder(nc, z_dim, final_act)
        self.proj_head = nn.Sequential(
            nn.Linear(72*nc, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(self, x):
        f1,f2,f3,f4  = self.enc(x)
        mu, logv = f4.chunk(2, dim=1)
        z = self.reparam(mu, logv)
        x_rec   = self.dec(f1,f2,f3,z)
        n1, n2, n3 = [torch.randn_like(f) * f.std(dim=(2,), keepdim=True) for f in (f1, f2, f3)]
        x_rec_noise = self.dec(n1, n2, n3, z)
        
        return z, x_rec, x_rec_noise, mu, logv

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        return mu + torch.randn_like(std) * std

    def encode(self,x):
        f1,f2,f3,f4  = self.enc(x)
        mu, logv = f4.chunk(2, dim=1)
        z = self.reparam(mu, logv)
        return f1,f2,f3,z
    
    def decode(self, z, f1,f2,f3):
        x_rec  = self.dec(f1,f2,f3,z)
        return x_rec
# if __name__ == "__main__":


#     model = U_VAE()
#     x = torch.randn(32, 8, 72)
#     model(x)