# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '4'
# import sys
# sys.path.append('/media/sda5/xsh-workspace/sepsis/compare_method/ours')
# from torch.utils.data import DataLoader, Dataset
# import pickle
# import numpy as np
# from sklearn.model_selection import train_test_split
# import torch

# from dataset.data import load_data
# from U_VAE2 import U_VAE2
# import random
# from torch import nn, optim
# from utilsd.earlystop import EarlyStop, EarlyStopStatus
# from pathlib import Path
# from torch.utils.tensorboard.writer import SummaryWriter
# import copy
# from utils.utils import get_loss_fn, get_metric_fn, AverageMeter, GlobalTracker, to_torch, printt
# import time
# from tqdm import tqdm
# import torch.nn.functional as F
# import math
# import matplotlib.pyplot as plt
# class MimicDataset(Dataset):
#     def __init__(self, path, split):
#         x_train, mask_train, y_train, x_val, mask_val, y_val, x_test, mask_test, y_test, zscore  = load_data(path)
#         if split == 'train':
#             self.X_time = torch.tensor(x_train, dtype=torch.float32)
#             self.X_mask = torch.tensor(mask_train, dtype=torch.float32)
#             self.y = torch.tensor(y_train, dtype=torch.float32)
#         elif split == 'val':
#             self.X_time = torch.tensor(x_val, dtype=torch.float32)
#             self.X_mask = torch.tensor(mask_val, dtype=torch.float32)
#             self.y = torch.tensor(y_val, dtype=torch.float32)
#         elif split == 'test':
#             self.X_time = torch.tensor(x_test, dtype=torch.float32)
#             self.X_mask = torch.tensor(mask_test, dtype=torch.float32)
#             self.y = torch.tensor(y_test, dtype=torch.float32)
#         self.zscore = zscore
#     def __len__(self):
#         return len(self.X_time)
    
#     def __getitem__(self, index):
#         return self.X_time[index], self.X_mask[index], self.y[index], self.zscore
    
# def set_seed(seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed) 
#     torch.backends.cudnn.deterministic = True  
#     torch.backends.cudnn.benchmark = False   


# def reconstruction_loss(x, x_recon, mask, zscore, delta=0, eps=1e-8):
#     mse_val = ((x_recon - x) ** 2) * mask
#     mse_val = mse_val.sum() / (mask.sum() + eps)
    
#     dx      = x[..., 1:] - x[..., :-1]
#     dx_hat  = x_recon[..., 1:] - x_recon[..., :-1]
#     l1_val = F.l1_loss(dx_hat, dx, reduction="mean")
    
#     loss = mse_val + 0.5 * l1_val
#     return loss

# def kl_divergence(mu, logvar):
#     batch_size = mu.size(0)
#     assert batch_size != 0
#     if mu.data.ndimension() == 4:
#         mu = mu.view(mu.size(0), mu.size(1))
#     if logvar.data.ndimension() == 4:
#         logvar = logvar.view(logvar.size(0), logvar.size(1))

#     klds = -0.5*(1 + logvar - mu.pow(2) - logvar.exp())
#     total_kld = klds.sum(1).mean(0, True)
#     dimension_wise_kld = klds.mean(0)
#     mean_kld = klds.mean(1).mean(0, True)

#     return total_kld, dimension_wise_kld, mean_kld

# def recon_contrastive_loss(
#     rec_clean: torch.Tensor,
#     rec_noise: torch.Tensor,
#     temperature: float = 0.07,
#     symmetrize: bool = True,
# ) -> torch.Tensor:
#     B, D = rec_clean.shape
#     device = rec_clean.device
#     p = F.normalize(rec_clean, dim=1)      
#     k = F.normalize(rec_noise, dim=1)     
#     logits = (p @ k.T) / temperature 
#     target = torch.arange(B, device=device) 
#     loss   = F.cross_entropy(logits, target)

#     if symmetrize:                          
#         logits_t = (k @ p.T) / temperature
#         loss = 0.5 * (loss + F.cross_entropy(logits_t, target))

#     return loss
# class VAESolver(nn.Module):
#     def __init__(self, output_dir):
#         super().__init__()
#         self.model = U_VAE2(z_dim=32, nc=8).cuda()
        
#         self.beta  = 0
#         self.__init_optimization(
#             early_stop = 50,
#             lower_is_better = True,
#             max_epochs = 1000,
#             batch_size = 128,
#             lr =0.0001,
#             weight_decay = 0,
#         )
#         self._init_logger(output_dir)
#         self.checkpoint_dir = Path(output_dir) / "checkpoints"
#         self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

#     def __init_optimization(
#             self,
#             early_stop,
#             lower_is_better,
#             max_epochs,
#             batch_size,
#             lr,
#             weight_decay,
#     ):
        
#         if early_stop is not None:
#             self.early_stop = EarlyStop(patience=early_stop, mode="min" if lower_is_better else "max")
#         else:
#             self.early_stop = EarlyStop(patience=max_epochs, mode="min" if lower_is_better else "max")
#         self.max_epochs = max_epochs
#         self.batch_size = batch_size
#         self.lr = lr
#         self.weight_decay = weight_decay
#         self.optimizer =  optim.Adam(self.model.parameters(), lr=lr,weight_decay=weight_decay)
#     def _init_logger(self, log_dir: Path) -> None:
#         """initilize the tensorboard writer

#         Args:
#             log_dir (str): The log directory.
#         """
#         self.writer = SummaryWriter(log_dir)
#         self.writer.flush()
#     def _resume(self):
#         if (self.checkpoint_dir / "resume.pth").exists():
#             print(f"Resume from {self.checkpoint_dir / 'resume.pth'}", __name__)
#             checkpoint = torch.load(self.checkpoint_dir / "resume.pth")
#             self.early_stop.load_state_dict(checkpoint["earlystop"])
#             self.model.load_state_dict(checkpoint["model"])
#             self.optimizer.load_state_dict(checkpoint["optim"])
#             self.best_params = checkpoint["best_params"]
#             return checkpoint["epoch"], checkpoint["best_res"]

#         print(f"No checkpoint found in {self.checkpoint_dir}", __name__)
#         return 0, {}
    

#     def _checkpoint(self, cur_epoch, best_res):
#         torch.save(
#             {
#                 "earlystop": self.early_stop.state_dict(),
#                 "model": self.model.state_dict(),
#                 "optim": self.optimizer.state_dict(),
#                 "epoch": cur_epoch,
#                 "best_res": best_res,
#                 "best_params": self.best_params,
#             },
#             self.checkpoint_dir / "resume.pth",
#         )
#         print(
#             f"Checkpoint saved to {self.checkpoint_dir / 'resume.pth'}",
#             __name__,
#         )
    
#     def train(self, train_loader, val_loader, test_loader):
#         print('Start training...')
#         self.best_params = copy.deepcopy(self.model.state_dict())
#         iterations = 0
#         start_epoch = 0
#         # start_epoch, best_res = self._resume()
#         # best_epoch = best_res.pop("best_epoch", 0)
#         # best_score = self.early_stop.best

#         for epoch in range(start_epoch, self.max_epochs):
#             self.model.train()
#             train_loss = AverageMeter()
#             start_time = time.time()
#             if epoch >20:
#                 self.beta = 1
#             for _, (x_time, x_mask, label, zscore) in tqdm(enumerate(train_loader), total=len(train_loader)):
#                 x_time, x_mask, label = to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda")
#                 x_time = x_time.permute(0, 2, 1)
#                 x_mask = x_mask.permute(0, 2, 1)
#                 z, x_recon, mu, logvar = self.model(x_time)
#                 recon_loss = reconstruction_loss(x_time, x_recon, x_mask, zscore) 
#                 total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
#                 # contrast_loss = recon_contrastive_loss(self.model.proj_head(x_recon.flatten(1)), self.model.proj_head(x_recon_noise.flatten(1)))
#                 beta_vae_loss = recon_loss + self.beta*total_kld 
#                 self.optimizer.zero_grad()
#                 beta_vae_loss.backward()
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
#                 self.optimizer.step()
#                 train_loss.update(beta_vae_loss.item(), np.prod(label.shape))
#                 iterations += 1
#             train_time = time.time() - start_time
#             loss = train_loss.performance()
#             start_time = time.time()
#             printt(f"{epoch}\t'train'\tTime:{train_time:.2f}")
            
#             printt(f"loss: {loss:.4f}")
#             self.writer.add_scalar(f"loss/train", loss, epoch)
#             self.writer.flush()
#             if val_loader is not None:
#                 with torch.no_grad():
#                     eval_loss = self.evaluate(val_loader, epoch)
#                 es = self.early_stop.step(eval_loss)
#                 if es == EarlyStopStatus.BEST:
#                     best_score = eval_loss
#                     best_epoch = epoch
#                     self.best_params = copy.deepcopy(self.model.state_dict())
#                     best_res = {"train": loss, "valid": eval_loss}
#                     torch.save(self.best_params, f"{self.checkpoint_dir}/model_best.pkl")
#                 elif es == EarlyStopStatus.STOP:
#                     break
#             # self._checkpoint(epoch, {**best_res, "best_epoch": best_epoch})
#         self.model.load_state_dict(self.best_params) 
#         if test_loader is not None:
#             print("Begin evaluate on testset ...")
#             with torch.no_grad():
#                 test_loss = self.evaluate(test_loader, epoch)
#             print(f"test")
#             print(f"loss: {test_loss:.4f}")

#     def evaluate(self, val_loader, epoch):
#         self.model.eval()
#         eval_loss = AverageMeter()
#         start_time = time.time()
#         with torch.no_grad():
#             for _, (x_time, x_mask, label, zscore) in enumerate(val_loader):
#                 x_time, x_mask, label = to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda")
        
#                 x_time = x_time.permute(0, 2, 1)
#                 x_mask = x_mask.permute(0, 2, 1)
                
#                 z, x_recon, mu, logvar = self.model(x_time)
#                 self.plot(x_time, x_recon, epoch, zscore)
#                 recon_loss = reconstruction_loss(x_time, x_recon, x_mask, zscore) 
#                 # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)

#                 # beta_vae_loss = recon_loss + self.beta*total_kld
#                 beta_vae_loss = recon_loss 
#                 eval_loss.update(beta_vae_loss.item(), np.prod(label.shape))
#         eval_time = time.time() - start_time
#         loss = eval_loss.performance() 
#         if epoch is not None:
#             print(f"{epoch}\t'valid'\tTime:{eval_time:.2f}")
#             print(f"loss: {loss:.4f}")
#             self.writer.add_scalar(f"{loss}/valid", loss, epoch)
#         return loss
#     def plot(self, real, recon,  epoch, zscore):
#         i = 8
#         variable_names  = [ 'gcs', 'sofa','heart_rate', 'sbp', 'dbp', 'mbp', 'resp_rate', 'temperature', ]
#         mins, maxs = zscore
#         mins = mins.to(real.device)
#         maxs = maxs.to(real.device)
#         denom = maxs - mins
#         x_time = real*denom[..., None] + mins[..., None]
#         x_recon = recon*denom[..., None] + mins[..., None]
#         x_time = x_time[i].squeeze(0).cpu().detach().numpy()
#         x_recon = x_recon[i].squeeze(0).cpu().detach().numpy()
       
#         n_vars, seq_len = x_time.shape
#         t = range(seq_len)
#         fig, axes = plt.subplots(n_vars, 1, figsize=(10, 2 * n_vars), sharex=True)
#         if n_vars == 1:
#             axes = [axes]

#         for i, ax in enumerate(axes):
#             ax.plot(t, x_time[i], label="Original")
#             ax.plot(t, x_recon[i], label="Reconstructed")
           
#             if variable_names:
#                 ax.set_ylabel(variable_names[i], fontsize=8)
#             ax.legend(loc="upper right", fontsize="x-small")

#         axes[-1].set_xlabel("Time step")
#         plt.tight_layout()
#         plt.savefig(f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/test_VAE/U/plot2/{epoch}.png')
#         plt.close()
# def main():
#     set_seed(777)
#     data_path = '/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/output/mimic/Use_72_hours_predict_intime_plus_7_days_for_24_hours_before_end_0.8.pkl'
#     bs = 128
#     nw = 4
#     train_loader = DataLoader(
#             MimicDataset(data_path, 'train'),
#             batch_size=bs,
#             shuffle=True,
#             pin_memory=True,
#             num_workers=nw,
#         )
#     val_loader = DataLoader(
#             MimicDataset(data_path, 'val'),
#             batch_size=bs,
#             shuffle=False,
#             pin_memory=True,
#             num_workers=nw,
#         )
#     test_loader = DataLoader(
#             MimicDataset(data_path, 'test'),
#             batch_size=bs,
#             shuffle=False,
#             pin_memory=True,
#             num_workers=nw,
#         )
    
#     solver = VAESolver(output_dir ='/media/sda5/xsh-workspace/sepsis/compare_method/ours/test_VAE/U/output2')
    
#     solver.train(train_loader, val_loader, test_loader)
#     print('finish')


# if __name__ == "__main__":
#     main()
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '5'
import sys
sys.path.append('/media/sda5/xsh-workspace/sepsis/compare_method/ours')
from torch.utils.data import DataLoader, Dataset
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
import torch

from dataset.data import load_data
from U_VAE2 import U_VAE2
import random
from torch import nn, optim
from utilsd.earlystop import EarlyStop, EarlyStopStatus
from pathlib import Path
from torch.utils.tensorboard.writer import SummaryWriter
import copy
from utils.utils import get_loss_fn, get_metric_fn, AverageMeter, GlobalTracker, to_torch, printt
import time
from tqdm import tqdm
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
class MimicDataset(Dataset):
    def __init__(self, path, split):
        x_train, mask_train, y_train, x_val, mask_val, y_val, x_test, mask_test, y_test, zscore  = load_data(path)
        if split == 'train':
            self.X_time = torch.tensor(x_train, dtype=torch.float32)
            self.X_mask = torch.tensor(mask_train, dtype=torch.float32)
            self.y = torch.tensor(y_train, dtype=torch.float32)
        elif split == 'val':
            self.X_time = torch.tensor(x_val, dtype=torch.float32)
            self.X_mask = torch.tensor(mask_val, dtype=torch.float32)
            self.y = torch.tensor(y_val, dtype=torch.float32)
        elif split == 'test':
            self.X_time = torch.tensor(x_test, dtype=torch.float32)
            self.X_mask = torch.tensor(mask_test, dtype=torch.float32)
            self.y = torch.tensor(y_test, dtype=torch.float32)
        self.zscore = zscore
    def __len__(self):
        return len(self.X_time)
    
    def __getitem__(self, index):
        return self.X_time[index], self.X_mask[index], self.y[index], self.zscore
    
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False   


def reconstruction_loss(x, x_recon, mask, zscore, delta=0, eps=1e-8):
    mse_val = ((x_recon - x) ** 2) * mask
    mse_val = mse_val.sum() / (mask.sum() + eps)
    
    # dx      = x[..., 1:] - x[..., :-1]
    # dx_hat  = x_recon[..., 1:] - x_recon[..., :-1]
    # l1_val = F.l1_loss(dx_hat, dx, reduction="mean")
    
    loss = mse_val #+ 0.5 * l1_val
    return loss

def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5*(1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld

def recon_contrastive_loss(
    rec_clean: torch.Tensor,
    rec_noise: torch.Tensor,
    temperature: float = 0.07,
    symmetrize: bool = True,
) -> torch.Tensor:
    B, D = rec_clean.shape
    device = rec_clean.device
    p = F.normalize(rec_clean, dim=1)      
    k = F.normalize(rec_noise, dim=1)     
    logits = (p @ k.T) / temperature 
    target = torch.arange(B, device=device) 
    loss   = F.cross_entropy(logits, target)

    if symmetrize:                          
        logits_t = (k @ p.T) / temperature
        loss = 0.5 * (loss + F.cross_entropy(logits_t, target))

    return loss
class VAESolver(nn.Module):
    def __init__(self, output_dir):
        super().__init__()
        self.model = U_VAE2(z_dim=32, nc=8).cuda()
        
        self.beta  = 0
        self.__init_optimization(
            early_stop = 50,
            lower_is_better = True,
            max_epochs = 1000,
            batch_size = 128,
            lr =0.0001,
            weight_decay = 0,
        )
        self._init_logger(output_dir)
        self.checkpoint_dir = Path(output_dir) / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def __init_optimization(
            self,
            early_stop,
            lower_is_better,
            max_epochs,
            batch_size,
            lr,
            weight_decay,
    ):
        
        if early_stop is not None:
            self.early_stop = EarlyStop(patience=early_stop, mode="min" if lower_is_better else "max")
        else:
            self.early_stop = EarlyStop(patience=max_epochs, mode="min" if lower_is_better else "max")
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.optimizer =  optim.Adam(self.model.parameters(), lr=lr,weight_decay=weight_decay)
    def _init_logger(self, log_dir: Path) -> None:
        """initilize the tensorboard writer

        Args:
            log_dir (str): The log directory.
        """
        self.writer = SummaryWriter(log_dir)
        self.writer.flush()
    def _resume(self):
        if (self.checkpoint_dir / "resume.pth").exists():
            print(f"Resume from {self.checkpoint_dir / 'resume.pth'}", __name__)
            checkpoint = torch.load(self.checkpoint_dir / "resume.pth")
            self.early_stop.load_state_dict(checkpoint["earlystop"])
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optim"])
            self.best_params = checkpoint["best_params"]
            return checkpoint["epoch"], checkpoint["best_res"]

        print(f"No checkpoint found in {self.checkpoint_dir}", __name__)
        return 0, {}
    

    def _checkpoint(self, cur_epoch, best_res):
        torch.save(
            {
                "earlystop": self.early_stop.state_dict(),
                "model": self.model.state_dict(),
                "optim": self.optimizer.state_dict(),
                "epoch": cur_epoch,
                "best_res": best_res,
                "best_params": self.best_params,
            },
            self.checkpoint_dir / "resume.pth",
        )
        print(
            f"Checkpoint saved to {self.checkpoint_dir / 'resume.pth'}",
            __name__,
        )
    
    def train(self, train_loader, val_loader, test_loader):
        print('Start training...')
        self.best_params = copy.deepcopy(self.model.state_dict())
        iterations = 0
        start_epoch = 0
        # start_epoch, best_res = self._resume()
        # best_epoch = best_res.pop("best_epoch", 0)
        # best_score = self.early_stop.best

        for epoch in range(start_epoch, self.max_epochs):
            self.model.train()
            train_loss = AverageMeter()
            start_time = time.time()
            # if epoch >20:
            #     self.beta = 1
            for _, (x_time, x_mask, label, zscore) in tqdm(enumerate(train_loader), total=len(train_loader)):
                x_time, x_mask, label = to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda")
                x_time = x_time.permute(0, 2, 1)
                x_mask = x_mask.permute(0, 2, 1)
                z, x_recon, x_recon_noise, mu, logvar = self.model(x_time)
                recon_loss = reconstruction_loss(x_time, x_recon, x_mask, zscore) #+ 0.5*reconstruction_loss(x_time, x_recon_noise, x_mask, zscore)
                total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
                # contrast_loss = recon_contrastive_loss(self.model.proj_head(x_recon.flatten(1)), self.model.proj_head(x_recon_noise.flatten(1)))
                beta_vae_loss = recon_loss + self.beta*total_kld #+ 0.1*contrast_loss
                self.optimizer.zero_grad()
                beta_vae_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
                self.optimizer.step()
                train_loss.update(beta_vae_loss.item(), np.prod(label.shape))
                iterations += 1
            train_time = time.time() - start_time
            loss = train_loss.performance()
            start_time = time.time()
            printt(f"{epoch}\t'train'\tTime:{train_time:.2f}")
            
            printt(f"loss: {loss:.4f}")
            self.writer.add_scalar(f"loss/train", loss, epoch)
            self.writer.flush()
            if val_loader is not None:
                with torch.no_grad():
                    eval_loss = self.evaluate(val_loader, epoch)
                es = self.early_stop.step(eval_loss)
                if es == EarlyStopStatus.BEST:
                    best_score = eval_loss
                    best_epoch = epoch
                    self.best_params = copy.deepcopy(self.model.state_dict())
                    best_res = {"train": loss, "valid": eval_loss}
                    torch.save(self.best_params, f"{self.checkpoint_dir}/model_best.pkl")
                elif es == EarlyStopStatus.STOP:
                    break
            # self._checkpoint(epoch, {**best_res, "best_epoch": best_epoch})
        self.model.load_state_dict(self.best_params) 
        if test_loader is not None:
            print("Begin evaluate on testset ...")
            with torch.no_grad():
                test_loss = self.evaluate(test_loader, epoch)
            print(f"test")
            print(f"loss: {test_loss:.4f}")

    def evaluate(self, val_loader, epoch):
        self.model.eval()
        eval_loss = AverageMeter()
        start_time = time.time()
        with torch.no_grad():
            for _, (x_time, x_mask, label, zscore) in enumerate(val_loader):
                x_time, x_mask, label = to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda")
        
                x_time = x_time.permute(0, 2, 1)
                x_mask = x_mask.permute(0, 2, 1)
                
                z, x_recon, x_recon_noise, mu, logvar = self.model(x_time)
                self.plot(x_time, x_recon, x_recon_noise, epoch, zscore)
                recon_loss = reconstruction_loss(x_time, x_recon_noise, x_mask, zscore) 
                # total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)

                # beta_vae_loss = recon_loss + self.beta*total_kld
                beta_vae_loss = recon_loss 
                eval_loss.update(beta_vae_loss.item(), np.prod(label.shape))
        eval_time = time.time() - start_time
        loss = eval_loss.performance() 
        if epoch is not None:
            print(f"{epoch}\t'valid'\tTime:{eval_time:.2f}")
            print(f"loss: {loss:.4f}")
            self.writer.add_scalar(f"{loss}/valid", loss, epoch)
        return loss
    def plot(self, real, recon, recon_noise,  epoch, zscore):
        i = 8
        variable_names  = [ 'gcs', 'sofa','heart_rate', 'sbp', 'dbp', 'mbp', 'resp_rate', 'temperature', ]
        mins, maxs = zscore
        mins = mins.to(real.device)
        maxs = maxs.to(real.device)
        denom = maxs - mins
        x_time = real*denom[..., None] + mins[..., None]
        x_recon = recon*denom[..., None] + mins[..., None]
        x_recon_noise = recon_noise*denom[..., None] + mins[..., None]
        x_time = x_time[i].squeeze(0).cpu().detach().numpy()
        x_recon = x_recon[i].squeeze(0).cpu().detach().numpy()
        x_recon_noise = x_recon_noise[i].squeeze(0).cpu().detach().numpy()
        n_vars, seq_len = x_time.shape
        t = range(seq_len)
        fig, axes = plt.subplots(n_vars, 1, figsize=(10, 2 * n_vars), sharex=True)
        if n_vars == 1:
            axes = [axes]

        for i, ax in enumerate(axes):
            ax.plot(t, x_time[i], label="Original")
            ax.plot(t, x_recon[i], label="Reconstructed")
            ax.plot(t, x_recon_noise[i], label="Reconstructed with noise")
            if variable_names:
                ax.set_ylabel(variable_names[i], fontsize=8)
            ax.legend(loc="upper right", fontsize="x-small")

        axes[-1].set_xlabel("Time step")
        plt.tight_layout()
        plt.savefig(f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/test_VAE/U/plot2/{epoch}.png')
        plt.close()
def main():
    set_seed(777)
    data_path = '/media/sda5/xsh-workspace/sepsis/compare_method/ours/data/output/mimic/Use_72_hours_predict_intime_plus_7_days_for_24_hours_before_end_0.8.pkl'
    bs = 128
    nw = 4
    train_loader = DataLoader(
            MimicDataset(data_path, 'train'),
            batch_size=bs,
            shuffle=True,
            pin_memory=True,
            num_workers=nw,
        )
    val_loader = DataLoader(
            MimicDataset(data_path, 'val'),
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            num_workers=nw,
        )
    test_loader = DataLoader(
            MimicDataset(data_path, 'test'),
            batch_size=bs,
            shuffle=False,
            pin_memory=True,
            num_workers=nw,
        )
    
    solver = VAESolver(output_dir ='/media/sda5/xsh-workspace/sepsis/compare_method/ours/test_VAE/U/output2')
    
    solver.train(train_loader, val_loader, test_loader)
    print('finish')


if __name__ == "__main__":
    main()
