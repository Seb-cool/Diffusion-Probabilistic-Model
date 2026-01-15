import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
import os

def get_beta_schedule(timesteps):
    return torch.linspace(0.0001, 0.02, timesteps)

class Diffusion:
    def __init__(self, timesteps=1000):
        self.timesteps = timesteps
        self.betas = get_beta_schedule(timesteps)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        
    def forward_noise(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        
        # move alphas to the same device as the image
        device = x_0.device
        alphas_cumprod = self.alphas_cumprod.to(device)
        
        sqrt_alpha_cumprod = torch.sqrt(alphas_cumprod[t])[:, None, None, None]
        sqrt_one_minus_alpha_cumprod = torch.sqrt(1 - alphas_cumprod[t])[:, None, None, None]
        
        return sqrt_alpha_cumprod * x_0 + sqrt_one_minus_alpha_cumprod * noise, noise

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp =  nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv2d(2*in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU()
    def forward(self, x, t):
        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))
        return self.transform(h)

class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        image_channels = 3
        down_channels = (64, 128, 256, 512, 1024)
        up_channels = (1024, 512, 256, 128, 64)
        out_dim = 3 
        time_emb_dim = 32
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)
        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i+1], time_emb_dim) for i in range(len(down_channels)-1)])
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True) for i in range(len(up_channels)-1)])
        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)
    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        x = self.conv0(x)
        residual_inputs = []
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)
        for up in self.ups:
            residual_x = residual_inputs.pop()
            x = torch.cat((x, residual_x), dim=1)           
            x = up(x, t)
        return self.output(x)

def sample_image(model, diffusion, device, step_count):
    print(f"Sampling image at step {step_count}...")
    model.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64).to(device)
        
        # ensure schedules are on the correct device
        alphas = diffusion.alphas.to(device)
        alphas_cumprod = diffusion.alphas_cumprod.to(device)
        betas = diffusion.betas.to(device)
        
        for i in reversed(range(diffusion.timesteps)):
            t = torch.tensor([i]).to(device)
            predicted_noise = model(x, t)
            
            alpha = alphas[t][:, None, None, None]
            alpha_hat = alphas_cumprod[t][:, None, None, None]
            beta = betas[t][:, None, None, None]
            
            if i > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)
            
            x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
            
    model.train()
    x = (x.clamp(-1, 1) + 1) / 2
    save_image(x, f"generated_step_{step_count}.png")
    print(f"Saved generated_step_{step_count}.png")

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")
    
    batch_size = 12 
    image_size = 64
    epochs = 100 # increased epochs since we can now resume
    lr = 3e-4
    
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    model = SimpleUNet().to(device)
    diffusion = Diffusion(timesteps=1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    if os.path.exists("ddpm_checkpoint.pth"):
        print("Loading previous checkpoint...")
        model.load_state_dict(torch.load("ddpm_checkpoint.pth", map_location=device))
        print("Loaded! Resuming training.")
    else:
        print("No checkpoint found. Starting fresh.")
    
    global_step = 0
    
    for epoch in range(epochs):
        print(f"Starting Epoch {epoch+1}...")
        for step, (images, labels) in enumerate(dataloader):
            optimizer.zero_grad()
            images = images.to(device)
            t = torch.randint(0, diffusion.timesteps, (images.shape[0],)).long().to(device)
            noise = torch.randn_like(images)
            noisy_images, _ = diffusion.forward_noise(images, t, noise)
            predicted_noise = model(noisy_images, t)
            loss = loss_fn(predicted_noise, noise)
            loss.backward()
            optimizer.step()
            
            global_step += 1
            
            if step % 100 == 0:
                print(f"Epoch {epoch+1} | Step {step} | Loss: {loss.item():.4f}")
            
            if global_step % 500 == 0:
                sample_image(model, diffusion, device, global_step)
                torch.save(model.state_dict(), "ddpm_checkpoint.pth")
                print("Checkpoint saved!")
                
    print("Training finished!")
    torch.save(model.state_dict(), "ddpm_final.pth")

if __name__ == "__main__":
    train()