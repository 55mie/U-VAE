# import torch
# import torch.nn as nn
# from torch.nn import functional as F

# class ResBlock1D(nn.Module):
#     def __init__(self, channels, hidden=None, dilation=1, groups=8):
#         super().__init__()
#         hidden = hidden or channels
#         self.conv1 = nn.Conv1d(channels, hidden, 3, padding=dilation, dilation=dilation)
#         self.gn1   = nn.GroupNorm(groups, hidden)
#         self.conv2 = nn.Conv1d(hidden, channels, 3, padding=dilation, dilation=dilation)
#         self.gn2   = nn.GroupNorm(groups, channels)

#         # # Squeeze-and-Excitation
#         # self.se = nn.Sequential(
#         #     nn.AdaptiveAvgPool1d(1),
#         #     nn.Conv1d(channels, channels // 4, 1),
#         #     nn.ReLU(inplace=True),
#         #     nn.Conv1d(channels // 4, channels, 1),
#         #     nn.Sigmoid()
#         # )

#     def forward(self, x):
#         y = F.gelu(self.gn1(self.conv1(x)))
#         y = self.gn2(self.conv2(y))
#         # y = self.se(y) * y
#         return F.gelu(x + y)               



# class Encoder(nn.Module):
#     def __init__(self, nc, z_dim):
#         super().__init__()
#         self.l1 = nn.Conv1d(nc, 64, 3, padding=1)  
#         self.l2 =nn.Sequential(   
#             ResBlock1D(64, 128, dilation=1),
#             ResBlock1D(64, 128, dilation=2),
#             nn.Conv1d(64, 128, 4, 2, 1),  
#         )
#         self.l3 = nn.Sequential(
#             ResBlock1D(128, 256, dilation=1),
#             ResBlock1D(128, 256, dilation=2),
#             nn.Conv1d(128, 256, 4, 2, 1), 
#         )
#         self.l4 = nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1)
#         self.out = nn.Conv1d(704, 256, 1) 
#         self.fc = nn.Linear(256 * 9, z_dim * 2)

#     def forward(self,x):
#         f1 = F.gelu(self.l1(x))
#         f2 = F.gelu(self.l2(f1))
#         f3 = F.gelu(self.l3(f2))
#         f4 = F.gelu(self.l4(f3))
#         f = torch.cat([F.adaptive_max_pool1d(f1, 9), F.adaptive_max_pool1d(f2, 9), F.adaptive_max_pool1d(f3, 9), F.adaptive_max_pool1d(f4, 9)], dim=1)
#         h = self.out(f).flatten(1)
#         return self.fc(h)  
    
# class Decoder(nn.Module):
#     def __init__(self, nc, z_dim, final_act=""):
#         super().__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(z_dim, 256 * 9),
#             nn.ReLU(True)
#         )
#         self.unpool = nn.Sequential(                  
#             nn.ConvTranspose1d(256, 256, kernel_size=3, stride=2,
#                                padding=1, output_padding=1),     # ↑2
            
#             nn.ConvTranspose1d(256,128,4,2,1), 
#             ResBlock1D(128,128),
#             nn.ConvTranspose1d(128,64,4,2,1),         # ↑2
#             ResBlock1D(64,64),
#         )
#         act_out = nn.Tanh() if final_act=="tanh" else nn.Sigmoid()
#         self.head = nn.Conv1d(64, nc, 3, padding=1)
#         self.act  = act_out

#     def forward(self, z):
#         h = self.fc(z).view(z.size(0),256,9)
#         h = self.unpool(h)
#         return self.act(self.head(h))


# class U_VAE2(nn.Module):
#     def __init__(self, nc=8, z_dim=32, final_act=""):
#         super().__init__()

#         self.enc = Encoder(nc, z_dim)
#         self.dec = Decoder(nc, z_dim, final_act)
#         self.proj_head = nn.Sequential(
#             nn.Linear(72*nc, 256),
#             nn.ReLU(),
#             nn.Linear(256, 128),
#         )

#     def forward(self, x):
#         stats  = self.enc(x)
#         mu, logv = stats.chunk(2, dim=1)
#         z = self.reparam(mu, logv)
#         x_rec   = self.dec(z)
        
#         return z, x_rec, mu, logv

#     def reparam(self, mu, logvar):
#         std = (0.5 * logvar).exp()
#         return mu + torch.randn_like(std) * std

# # if __name__ == "__main__":


# #     model = U_VAE()
# #     x = torch.randn(32, 8, 72)
# #     model(x)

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

        # Squeeze-and-Excitation
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = F.gelu(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        y = self.se(y) * y
        return F.gelu(x + y)               



class Encoder(nn.Module):
    def __init__(self, nc, z_dim):
        super().__init__()
        self.l1 = nn.Conv1d(nc, 64, 3, padding=1)  
        self.l2 =nn.Sequential(   
            ResBlock1D(64, 128, dilation=1),
            nn.Conv1d(64, 128, 4, 2, 1),  
            ResBlock1D(128, 256, dilation=1),
            nn.Conv1d(128, 256, 4, 2, 1), 
            nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1)
        )
        # self.l3 = nn.Sequential(
        #     ResBlock1D(128, 256, dilation=1),
        #     ResBlock1D(128, 256, dilation=2),
        #     nn.Conv1d(128, 256, 4, 2, 1), 
        # )
        # self.l4 = nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1)
        self.fc   = nn.Linear(256 * 9, z_dim * 2)

    def forward(self,x):
        f1 = F.gelu(self.l1(x))
        f2 = F.gelu(self.fc(self.l2(f1).flatten(1)))
        # f3 = F.gelu(self.l3(f2))
        # f4 = F.gelu(self.fc(self.l4(f3).flatten(1)))
        return f1, f2
    
class Decoder(nn.Module):
    def __init__(self, nc, z_dim, final_act=""):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 256 * 9),
            nn.ReLU(True)
        )
        # self.up1 = nn.ConvTranspose1d(256, 256, kernel_size=3, stride=2,padding=1, output_padding=1)    # ↑2
        self.up1 = nn.Sequential(
            nn.ConvTranspose1d(256, 256, kernel_size=3, stride=2,padding=1, output_padding=1),
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2,
                               padding=1), 
            ResBlock1D(128, 256, dilation=1),
            nn.ConvTranspose1d(128, 64, 4,2,1), 
            ResBlock1D(64, 128, dilation=1),
            # ResBlock1D(128, 128),
        )
        self.up2 = nn.Sequential(
        nn.ConvTranspose1d(128, 64, 3,1,1),
        nn.ConvTranspose1d(64, nc, 3,1,1),
        )
        # self.up3 = nn.Sequential(
        #     nn.ConvTranspose1d(256, 128, kernel_size=3, stride=2,
        #                        padding=1, output_padding=1), 
        #     nn.ConvTranspose1d(128, 64, 3,1,1), 
        #     ResBlock1D(64, 64),
        # )
        # self.up4 =nn.Sequential(
        #     nn.ConvTranspose1d(128, 64, 3,1,1),
        #     nn.ConvTranspose1d(64, nc, 3,1,1),
        #     )
        self.act  = nn.Tanh() if final_act=="tanh" else nn.Sigmoid()
    
    
    def forward(self, z, f1=None):
        h = self.fc(z).view(z.size(0),256,9)
        h = self.up1(h)
        if f1!=None:
            h = torch.cat([h,h],1)
        else:
            h = torch.cat([f1,h],1)
        # x = self.act(self.up2(h))
        x = self.up2(h)
        # h3 = self.up1(h4)
        # h3 = torch.cat([f3,h3],1)
        # h2 = self.up2(h3)
        # h2 = torch.cat([f2,h2],1)
        # h1 = self.up3(h2)
        # h0 = torch.cat([f1,h1],1)
        # x_rec = self.act(self.up4(h0))
        return x


class U_VAE2(nn.Module):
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
        f1,f2  = self.enc(x)
        mu, logv = f2.chunk(2, dim=1)
        z = self.reparam(mu, logv)
        x_rec   = self.dec(z,f1)
        # n1 =  torch.randn_like(f1) * f1.std(dim=(2,), keepdim=True) 
        x_rec_noise = self.dec(z)
        
        return z, x_rec, x_rec_noise, mu, logv

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        return mu + torch.randn_like(std) * std

# if __name__ == "__main__":


#     model = U_VAE()
#     x = torch.randn(32, 8, 72)
#     model(x)